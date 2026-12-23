# Copyright 2026 Power Lab (UCSD)

# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU General Public License as
# published by the Free Software Foundation; either version 3 of the
# License, or (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.

"""Cell temperature by the Fuentes heat balance (the model SAM PVWatts uses).

Measured back-sheet temperatures (NIST Gaithersburg, 2017) show that SAPM's
exponential wind term gives too little cooling in wind; the Fuentes heat balance
follows the measured response more closely.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pvlib import temperature

# Installed NOCT (deg C) as in PVWatts: rack-mounted arrays, and mounts with little air behind.
INOCT_OPEN_RACK = 45.0
INOCT_CLOSE_MOUNT = 49.0
# Height (m) of the cooling wind: ERA5 10 m wind, or model level 137 (about 10 m).
WIND_HEIGHT = 10.0


def fuentes_parameters(racking_model: str = "open_rack") -> dict:
    """Default parameters for :func:`fuentes_cell_temperature`."""
    inoct = INOCT_OPEN_RACK if racking_model == "open_rack" else INOCT_CLOSE_MOUNT
    return {"noct_installed": inoct, "wind_height": WIND_HEIGHT}


def fuentes_cell_temperature(poa, temp_air, wind_speed, **parameters) -> pd.Series:
    """Cell temperature (deg C) from ``pvlib.temperature.fuentes``.

    Three differences from calling pvlib directly:

    - each hour starts from the temperature of the hour before, so one missing input
      would make every later hour NaN. Here only the hours with missing input are NaN.
    - in the dark the module is at air temperature, as in SAM; the balance is solved
      only for sunlit hours and the hour before each sunrise.
    - the first hour is started warm, so running month by month matches a whole year.
    """
    known = poa.notna() & temp_air.notna() & wind_speed.notna()
    lit = known & (poa > 0)
    use = lit | (known & lit.shift(-1, fill_value=False))
    out = temp_air.where(known).astype(float).rename("cell_temperature")
    if use.sum() < 2:
        return out
    inputs = pd.DataFrame(
        {"poa": poa[use].clip(lower=0), "air": temp_air[use], "wind": wind_speed[use].clip(lower=0)}
    )
    # A run (one month) can start in daylight: repeat the first hour before it, so the
    # module starts warm instead of at pvlib's fixed 20 deg C without sun.
    first = inputs.iloc[[0]].set_axis(inputs.index[[0]] - pd.Timedelta(hours=1))
    inputs = pd.concat([first, inputs])
    solved = temperature.fuentes(inputs["poa"], inputs["air"], inputs["wind"], **parameters)
    out[lit] = solved.iloc[1:][lit[use]]
    return out


def fuentes_model(mc):
    """``temperature_model`` function for :class:`pvlib.modelchain.ModelChain`."""
    # Same irradiance as ModelChain uses for its own temperature models.
    poa, weather = mc.results.total_irrad["poa_global"], mc.results.weather
    mc.results.cell_temperature = fuentes_cell_temperature(
        poa, weather["temp_air"], weather["wind_speed"],
        **mc.system.arrays[0].temperature_model_parameters,
    )
    return mc
