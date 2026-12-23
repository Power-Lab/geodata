"""Downloading is its own step: nothing else contacts the data server, and an
interrupted download is not taken for a finished file."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import geodata.datasets.era5._base as era5_base
from geodata.datasets import MissingDataError, load_dataset
from geodata.model.pvlib import Pvlib


class NoServer:
    """Stands in for cdsapi: any use of the CDS client fails the test."""

    @staticmethod
    def Client(**kwargs):
        raise AssertionError("the CDS server was contacted")


@pytest.fixture
def solar(tmp_path, monkeypatch):
    monkeypatch.setattr(era5_base, "cdsapi", NoServer)

    def make(months=(1, 3)):
        ds = load_dataset("wind_solar_hourly")(years=slice(2019, 2019), months=slice(*months))
        ds.storage_root = tmp_path / "wind_solar_hourly"
        return ds

    return make


def write(path, value=1.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset(
        {"t2m": (("time", "latitude", "longitude"), np.full((2, 2, 2), value))},
        coords={"time": pd.date_range("2019-01-01", periods=2, freq="h"),
                "latitude": [31.0, 30.0], "longitude": [100.0, 101.0]},
    ).to_netcdf(path, engine="h5netcdf")


def test_files_on_disk_need_no_server(solar):
    for m in (1, 2, 3):
        write(solar().storage_root / "2019" / f"{m:02d}.nc")
    ds = solar()
    assert ds.missing_files() == []
    ds.require_files()
    ds.download()  # nothing to do
    Pvlib(ds)


def test_missing_month_is_reported_not_downloaded(solar):
    for m in (1, 3):
        write(solar().storage_root / "2019" / f"{m:02d}.nc")
    ds = solar()
    assert [(f.year, f.month) for f in ds.missing_files()] == [(2019, 2)]
    for call in (ds.require_files, lambda: Pvlib(ds)):
        with pytest.raises(MissingDataError) as e:
            call()
        assert "1 of 3 files" in str(e.value) and "2019-02" in str(e.value)
        assert str(ds.storage_root) in str(e.value)


def test_interrupted_download_leaves_no_file(solar, monkeypatch):
    ds = solar((1, 1))
    path = ds.storage_root / "2019" / "01.nc"

    def cut_off(self, file):
        file.path.write_bytes(b"half a file")
        raise KeyboardInterrupt

    monkeypatch.setattr(type(ds), "_download_file", cut_off)
    with pytest.raises(KeyboardInterrupt):
        ds.download()
    assert not ds.downloaded and list(path.parent.iterdir()) == []

    monkeypatch.setattr(type(ds), "_download_file", lambda self, file: write(file.path))
    ds.download()
    assert ds.downloaded and [f.name for f in path.parent.iterdir()] == ["01.nc"]
    with xr.open_dataset(path, engine="h5netcdf") as d:
        assert {"x", "y"} <= set(d.coords)


def test_failed_replacement_keeps_the_old_file(solar, monkeypatch):
    ds = solar((1, 1))
    path = ds.storage_root / "2019" / "01.nc"
    write(path, 7.0)

    def fail(self, file):
        file.path.write_bytes(b"half a file")
        raise OSError("connection lost")

    monkeypatch.setattr(type(ds), "_download_file", fail)
    with pytest.raises(OSError):
        ds.download(force=True)
    with xr.open_dataset(path, engine="h5netcdf") as d:
        assert float(d.t2m.mean()) == 7.0
