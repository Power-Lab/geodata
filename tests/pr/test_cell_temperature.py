"""Fuentes cell temperature in the PV plant path."""

import numpy as np
import pandas as pd
import pytest
from pvlib import temperature

from geodata.model.pvlib.cell_temperature import fuentes_cell_temperature, fuentes_parameters
from geodata.model.pvlib.plant import PlantSpec

T = pd.date_range("2019-06-01", periods=96, freq="h", tz="UTC")
MODULE = {"STC": 400.0, "V_mp_ref": 40.0, "V_oc_ref": 48.0}
INVERTER = pd.Series({"Paco": 1e4, "Pdco": 1.04e4, "Pso": 0.0, "Pnt": 0.0, "C0": -1e-9, "Vdcmax": 1000.0}, name="i")


def weather(wind=3.0):
    poa = pd.Series(np.clip(900 * np.sin((T.hour - 6) * np.pi / 12), 0, None), T)
    poa[poa < 1e-6] = 0.0
    air = pd.Series(20 + 5 * np.sin((T.hour - 9) * np.pi / 12), T)
    return poa, air, pd.Series(float(wind), T)


def test_matches_pvlib_in_daylight_and_air_temperature_in_the_dark():
    poa, air, wind = weather()
    par = fuentes_parameters()
    ours = fuentes_cell_temperature(poa, air, wind, **par)
    full = temperature.fuentes(poa, air, wind, **par)
    lit = poa > 0
    np.testing.assert_allclose(ours[lit], full[lit], atol=0.02)
    np.testing.assert_allclose(ours[~lit], air[~lit])


def test_missing_hour_stays_one_hour():
    poa, air, wind = weather()
    base = fuentes_cell_temperature(poa, air, wind, **fuentes_parameters())
    hole = air.copy()
    hole.iloc[12] = np.nan
    ours = fuentes_cell_temperature(poa, hole, wind, **fuentes_parameters())
    assert ours.isna().sum() == 1 and np.isnan(ours.iloc[12])
    np.testing.assert_allclose(ours.iloc[24:], base.iloc[24:], atol=1e-6)


def test_series_starting_in_daylight_matches_the_longer_one():
    poa, air, wind = weather()
    par = fuentes_parameters()
    full = fuentes_cell_temperature(poa, air, wind, **par)
    part = fuentes_cell_temperature(poa[36:], air[36:], wind[36:], **par)
    np.testing.assert_allclose(part, full[36:], atol=0.5)


def test_more_wind_is_cooler_and_dark_series_works():
    par = fuentes_parameters()
    calm = fuentes_cell_temperature(*weather(1), **par)
    windy = fuentes_cell_temperature(*weather(6), **par)
    assert (calm - windy).max() > 5
    poa, air, wind = weather()
    np.testing.assert_allclose(fuentes_cell_temperature(poa * 0, air, wind, **par), air)


def test_spec_options():
    kw = dict(module_parameters=MODULE, inverter_parameters=INVERTER)
    assert PlantSpec(**kw).temperature_model == "sapm"
    spec = PlantSpec(**kw, temperature_model="fuentes")
    assert spec.temperature_model_parameters == {"noct_installed": 45.0, "wind_height": 10.0}
    assert spec.describe()["temperature_model"] == "fuentes"
    assert fuentes_parameters("close_mount")["noct_installed"] == 49.0
    with pytest.raises(ValueError):
        PlantSpec(**kw, temperature_model="other")
