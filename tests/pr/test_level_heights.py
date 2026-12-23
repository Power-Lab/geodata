"""Height of ERA5's model levels: fixed (standard atmosphere) or following air temperature."""

import glob
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from geodata.model.wind import level_temperature, surface_pressure_temperature
from geodata.model.wind.interpolate import LEVEL_TO_HEIGHT, T_STD, WindInterpolationModel

FIXTURE_SL = "tests/fixtures/era5/wind_solar_hourly_test/2016/*.nc"
XS, YS = slice(100, 104), slice(30, 34)
TURBINE = {"specific_power": 250, "hub_height": 90}


@pytest.fixture(scope="module")
def model():
    from geodata.datasets import load_dataset

    ds = load_dataset("wind_3d_hourly_test")(years=slice(2016, 2016), months=slice(1, 1))
    m = WindInterpolationModel(ds)
    m.prepare()
    return m


def _temp(speed, value):
    return xr.full_like(speed, value).transpose("time", "y", "x")


def test_standard_temperature_changes_nothing(model):
    fixed = model.estimate(height=90, xs=XS, ys=YS)
    same = model.estimate(height=90, xs=XS, ys=YS, air_temperature=_temp(fixed, T_STD))
    assert same.dims == fixed.dims
    np.testing.assert_allclose(same.values, fixed.values, rtol=1e-6)
    assert "fixed" in fixed.attrs["level_heights"]
    assert "follow" in same.attrs["level_heights"]


@pytest.mark.parametrize("t", [250.0, 305.0])
def test_equals_reading_the_spline_at_the_equivalent_height(model, t):
    fixed = model.estimate(height=90 * T_STD / t, xs=XS, ys=YS)
    out = model.estimate(height=90, xs=XS, ys=YS, air_temperature=_temp(fixed, t))
    np.testing.assert_allclose(out.values, fixed.values, rtol=1e-6)


def test_temperature_varies_by_hour_and_cell(model):
    fixed = model.estimate(height=90, xs=XS, ys=YS)
    rng = np.random.default_rng(0)
    t = _temp(fixed, 0.0) + rng.uniform(250, 310, _temp(fixed, 0.0).shape)
    out = model.estimate(height=90, xs=XS, ys=YS, air_temperature=t).compute()
    for i, j, k in [(0, 0, 0), (1, 1, 1), (-1, -1, -1)]:
        cell = t.transpose(*out.dims)[i, j, k]
        ref = model.estimate(height=float(90 * T_STD / cell), xs=XS, ys=YS)[i, j, k]
        assert float(out[i, j, k]) == pytest.approx(float(ref), rel=1e-6)


def test_virtual_temperature():
    # 30 C, saturated, sea level: q about 0.027, Tv about 1.6% above T
    met = xr.Dataset({"sp": 101325.0, "t2m": 303.15, "d2m": 303.15})
    assert float(level_temperature(met)) == pytest.approx(303.15 * 1.0165, abs=0.3)
    assert float(level_temperature(met[["t2m"]])) == pytest.approx(303.15)


def test_turbine_uses_it_and_records_it(model):
    speed = model.estimate(height=90, xs=XS, ys=YS)
    cold = _temp(speed, 255.0)
    raw = model.estimate(turbine=TURBINE, xs=XS, ys=YS)
    adj = model.estimate(turbine=TURBINE, xs=XS, ys=YS, air_temperature=cold)
    assert "fixed" in raw.attrs["level_heights"] and "follow" in adj.attrs["level_heights"]
    ref = model.estimate(
        turbine=dict(TURBINE, hub_height=90 * T_STD / 255.0), xs=XS, ys=YS
    )
    np.testing.assert_allclose(adj.values, ref.values, atol=1e-6)


def test_missing_time_stamps_raise(model):
    speed = model.estimate(height=90, xs=XS, ys=YS)
    with pytest.raises(ValueError, match="time stamps"):
        model.estimate(height=90, xs=XS, ys=YS,
                       air_temperature=_temp(speed, 280.0).isel(time=slice(1, None)))


@pytest.mark.skipif(not glob.glob(FIXTURE_SL), reason="no single-level fixture")
def test_fixture_single_level_files(model):
    met = surface_pressure_temperature(FIXTURE_SL, xs=XS, ys=YS)
    out = model.estimate(turbine=TURBINE, xs=XS, ys=YS, air_density=met, air_temperature=met)
    assert np.isfinite(out.values).all()
    assert LEVEL_TO_HEIGHT[137] == 10.0


def test_only_for_era5():
    hrrr = SimpleNamespace(source=SimpleNamespace(module="hrrr"))
    with pytest.raises(ValueError, match="ERA5 model levels only"):
        WindInterpolationModel._estimate_dataset(
            hrrr, None, height=90, air_temperature=xr.DataArray(280.0)
        )


def test_warns_when_cold_air_puts_the_hub_above_the_top_level(model, monkeypatch):
    from geodata.model.wind import interpolate

    seen = []
    monkeypatch.setattr(interpolate.logger, "warning", lambda m, *a: seen.append(str(m)))
    speed = model.estimate(height=140, xs=XS, ys=YS)
    model.estimate(height=140, xs=XS, ys=YS, air_temperature=_temp(speed, 285.0))
    assert not any("extrapolated" in m for m in seen)
    model.estimate(height=140, xs=XS, ys=YS, air_temperature=_temp(speed, 230.0))
    assert any("100.00%" in m and "extrapolated" in m for m in seen)
