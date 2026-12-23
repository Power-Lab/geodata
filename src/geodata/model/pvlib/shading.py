"""Row-to-row shading for long parallel rows (fixed tilt or single-axis trackers)."""

from __future__ import annotations

import numpy as np
from pvlib import irradiance
from pvlib.bifacial import infinite_sheds
from pvlib.modelchain import ModelChain
from pvlib.shading import shaded_fraction1d

HEIGHT_TO_PITCH = 0.25  # row centre height over row spacing; only affects ground-reflected light
NPOINTS = 40


def row_shading_factors(
    tilt, azimuth, zenith, solar_azimuth, gcr: float, ghi, dhi, dni, albedo
):
    """Factors by which neighbouring rows reduce direct, sky-diffuse and ground-reflected light.

    Interior row of an infinite field on flat ground. Direct light: shaded share of the
    row's width (output falls with the shaded area, no extra electrical mismatch;
    :func:`pvlib.shading.shaded_fraction1d`). Diffuse and reflected light:
    ratio of the view-factor model :mod:`pvlib.bifacial.infinite_sheds` at ``gcr`` to
    the same model with the rows very far apart, so the transposition model of the run
    (e.g. Perez) keeps setting the unshaded level.

    Args:
        tilt, azimuth: Surface tilt and azimuth (degrees), scalar or per time step.
        zenith, solar_azimuth: Apparent solar zenith and azimuth (degrees).
        gcr: Ground coverage ratio, row width over row spacing.
        ghi, dhi, dni: Horizontal global and diffuse and direct normal irradiance (W/m2).
        albedo: Ground albedo.

    Returns:
        tuple of arrays (direct, sky, ground), each between 0 and 1.
    """
    zenith, solar_azimuth = np.asarray(zenith, float), np.asarray(solar_azimuth, float)
    tilt = np.broadcast_to(np.asarray(tilt, float), zenith.shape)
    azimuth = np.broadcast_to(np.asarray(azimuth, float), zenith.shape)
    tilt = np.where(np.isfinite(tilt), tilt, 0.0)
    azimuth = np.where(np.isfinite(azimuth), azimuth, 180.0)
    up = zenith < 89.9

    with np.errstate(all="ignore"):
        frac = shaded_fraction1d(
            zenith, solar_azimuth, azimuth - 90.0, tilt, collector_width=gcr, pitch=1.0
        )
    frac = np.where(up & np.isfinite(frac), np.clip(frac, 0.0, 1.0), 0.0)

    def view(g):
        return infinite_sheds.get_irradiance_poa(
            tilt, azimuth, zenith, solar_azimuth, g, HEIGHT_TO_PITCH, 1.0,
            np.asarray(ghi, float), np.asarray(dhi, float), np.asarray(dni, float),
            np.asarray(albedo, float), model="isotropic", npoints=NPOINTS, vectorize=False,
        )

    def ratio(name, near, far):
        a, b = np.asarray(near[name], float), np.asarray(far[name], float)
        with np.errstate(all="ignore"):
            r = np.where(b > 1e-6, a / b, 1.0)
        return np.where(np.isfinite(r), np.clip(r, 0.0, 1.0), 1.0)

    with np.errstate(all="ignore"):
        near, far = view(gcr), view(1e-3)
    return (
        1.0 - frac,
        ratio("poa_sky_diffuse", near, far),
        ratio("poa_ground_diffuse", near, far),
    )


class RowShadingModelChain(ModelChain):
    """ModelChain whose plane-of-array irradiance includes shading by neighbouring rows."""

    row_gcr = 0.4

    def prepare_inputs(self, weather):
        super().prepare_inputs(weather)
        w, sun, irr = self.results.weather, self.results.solar_position, self.results.total_irrad.copy()
        mount = self.system.arrays[0].mount
        pose = mount.get_orientation(sun["apparent_zenith"], sun["azimuth"])
        direct, sky, ground = row_shading_factors(
            pose["surface_tilt"], pose["surface_azimuth"], sun["apparent_zenith"], sun["azimuth"],
            self.row_gcr, w["ghi"], w["dhi"], w["dni"], self.results.albedo,
        )
        # Diffuse light from around the sun is blocked like direct light, the rest of
        # the sky by the share of it the rows in front hide.
        near_sun = self._circumsolar(pose, sun, w).clip(0.0, irr["poa_sky_diffuse"])
        irr["poa_direct"] = irr["poa_direct"] * direct
        irr["poa_sky_diffuse"] = near_sun * direct + (irr["poa_sky_diffuse"] - near_sun) * sky
        irr["poa_ground_diffuse"] = irr["poa_ground_diffuse"] * ground
        irr["poa_diffuse"] = irr["poa_sky_diffuse"] + irr["poa_ground_diffuse"]
        irr["poa_global"] = irr["poa_direct"] + irr["poa_diffuse"]
        self.results.total_irrad = irr
        return self

    def _circumsolar(self, pose, sun, w):
        """Circumsolar part of the sky diffuse light, 0 for models without one."""
        args = (
            pose["surface_tilt"], pose["surface_azimuth"], w["dhi"], w["dni"],
            irradiance.get_extra_radiation(w.index), sun["apparent_zenith"], sun["azimuth"],
        )
        if self.transposition_model == "perez":
            parts = irradiance.perez(
                *args, self.results.airmass["airmass_relative"], return_components=True
            )
        elif self.transposition_model == "haydavies":
            parts = irradiance.haydavies(*args, return_components=True)
        else:
            return 0.0 * w["dhi"]
        name = "poa_circumsolar" if "poa_circumsolar" in parts else "circumsolar"
        return parts[name].fillna(0.0)
