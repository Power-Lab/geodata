"""Row-to-row shading of PV rows."""

import numpy as np
import pandas as pd
import pytest
from pvlib.location import Location
from pvlib.modelchain import ModelChain

from geodata.model.pvlib import Pvlib
from geodata.model.pvlib.shading import RowShadingModelChain, row_shading_factors

T = pd.date_range("2019-03-21", periods=48, freq="30min", tz="UTC")
LAT, LON = 35.0, -80.0


def factors(gcr, tilt=25.0, azimuth=180.0):
    sun = Location(LAT, LON).get_solarposition(T)
    one = np.ones(len(T))
    out = row_shading_factors(
        tilt, azimuth, sun.apparent_zenith, sun.azimuth, gcr, 600 * one, 200 * one, 500 * one, 0.2 * one
    )
    return sun, out


def test_factors_are_bounded_and_grow_with_gcr():
    _, far = factors(0.01)
    _, mid = factors(0.3)
    _, near = factors(0.6)
    for a, b, c in zip(far, mid, near):
        assert np.all((c >= 0) & (a <= 1))
        assert np.all(c <= b + 1e-9) and np.all(b <= a + 1e-9)
    np.testing.assert_allclose(far[0], 1.0, atol=1e-2)
    assert np.all(far[1] > 0.99)


def test_direct_shading_only_at_low_sun():
    sun, (direct, _, _) = factors(0.5, tilt=30.0)
    high = sun.apparent_elevation > 45
    np.testing.assert_allclose(direct[high.to_numpy()], 1.0)


def test_flat_rows_lose_nothing():
    _, (direct, sky, _) = factors(0.5, tilt=0.0)
    np.testing.assert_allclose(direct, 1.0, atol=1e-9)
    np.testing.assert_allclose(sky, 1.0, atol=1e-6)


def run(mount, transposition, shade, **kw):
    model = Pvlib.__new__(Pvlib)
    module = pd.Series({"STC": 1.0, "pdc0": 1.0, "gamma_pdc": -0.0037, "V_mp_ref": 1.0, "V_oc_ref": 1.0, "Technology": "Mono-c-Si"}, name="m")
    inverter = pd.Series({"Paco": 1e4, "Pdco": 1.04e4, "Pso": 0.0, "Pnt": 0.0, "C0": -1e-9, "Vdcmax": 1e6, "pdc0": 1.04e4, "eta_inv_nom": 0.96}, name="i")
    spec = model.init_plant(module, inverter, mount=mount, modules_per_string=1, inverter_scale=1.0, row_shading=shade, **kw)
    location = Location(LAT, LON)
    weather = location.get_clearsky(T, model="haurwitz").assign(dni=0.0, dhi=0.0)
    sun = location.get_solarposition(T)
    weather["dhi"] = 0.25 * weather.ghi
    weather["dni"] = np.where(sun.apparent_elevation > 3, 0.75 * weather.ghi / np.sin(np.radians(sun.apparent_elevation.clip(3))), 0)
    weather = weather.assign(temp_air=15.0, wind_speed=3.0, precipitable_water=1.5, albedo=0.2)
    args = dict(transposition_model=transposition, dc_model="pvwatts", ac_model="pvwatts", aoi_model="physical", spectral_model="no_loss", temperature_model="sapm", clearsky_model="haurwitz")
    mc = (RowShadingModelChain if shade else ModelChain)(spec.system_for(LAT), location, **args)
    if shade:
        mc.row_gcr = spec.gcr
    return mc.run_model(weather).results, spec


@pytest.mark.parametrize("transposition", ["perez", "haydavies", "isotropic"])
def test_model_chain_loses_a_little_when_fixed(transposition):
    off, _ = run("fixed", transposition, False, tilt=25.0, gcr=0.4)
    on, spec = run("fixed", transposition, True, tilt=25.0, gcr=0.4)
    assert np.all(on.total_irrad.fillna(0) <= off.total_irrad.fillna(0) + 1e-9)
    assert 0.97 < on.ac.sum() / off.ac.sum() < 1.0
    assert spec.describe()["row_shading"] == 1 and spec.describe()["gcr"] == 0.4


def test_backtracking_avoids_direct_shading():
    off, _ = run("single_axis", "perez", False, gcr=0.4)
    back, _ = run("single_axis", "perez", True, gcr=0.4)
    np.testing.assert_allclose(back.total_irrad.poa_direct.fillna(0), off.total_irrad.poa_direct.fillna(0), rtol=1e-6)
    none, _ = run("single_axis", "perez", False, gcr=0.4, backtrack=False)
    shade, _ = run("single_axis", "perez", True, gcr=0.4, backtrack=False)
    assert shade.total_irrad.poa_direct.sum() < 0.99 * none.total_irrad.poa_direct.sum()


def test_bad_gcr_is_refused():
    with pytest.raises(ValueError, match="gcr"):
        run("fixed", "perez", True, gcr=1.5)
