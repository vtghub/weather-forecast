import numpy as np
import pandas as pd
import pytest
import xarray as xr

from weather_forecast.climatology import Climatology


@pytest.fixture(scope="module")
def clim_and_data():
    # two years of data with a known (month, hour) structure plus noise
    times = pd.date_range("2022-01-01", "2023-12-31 23:00", freq="1h")
    rng = np.random.default_rng(0)
    signal = 10 + 3 * np.cos(2 * np.pi * (times.month.values - 7) / 12) \
        + 2 * np.cos(2 * np.pi * (times.hour.values - 15) / 24)
    data = signal[:, None] + rng.normal(0, 0.4, size=(len(times), 2))
    ds = xr.Dataset(
        {"t2m": (("time", "station"), data)},
        coords={"time": times, "station": ["a", "b"]},
    )
    return Climatology.fit(ds, "t2m"), ds, signal


def test_mean_recovers_known_signal(clim_and_data):
    clim, ds, signal = clim_and_data
    probe = pd.DatetimeIndex(["2024-07-15 15:00", "2024-01-15 03:00"])  # unseen year
    got = clim.mean_at(probe)
    assert got.dims == ("time", "station")
    # July 15:00 is the joint maximum of both cycles: 10 + 3 + 2 = 15
    assert abs(float(got.isel(time=0).mean()) - 15.0) < 0.2
    expected_jan = 10 + 3 * np.cos(2 * np.pi * (1 - 7) / 12) + 2 * np.cos(2 * np.pi * (3 - 15) / 24)
    assert abs(float(got.isel(time=1).mean()) - expected_jan) < 0.2


def test_std_close_to_noise_level(clim_and_data):
    clim, _, _ = clim_and_data
    probe = pd.DatetimeIndex(["2024-04-01 12:00"])
    # within-bin signal variation (hours pooled exactly, months exactly) is 0;
    # remaining spread ≈ noise std = 0.4
    assert abs(float(clim.std_at(probe).mean()) - 0.4) < 0.1


def test_lookup_2d_times(clim_and_data):
    clim, _, _ = clim_and_data
    init = pd.DatetimeIndex(["2024-03-01 00:00", "2024-03-02 00:00"])
    lead = pd.timedelta_range("1h", "4h", freq="1h")
    valid = xr.DataArray(
        init.values[:, None] + lead.values[None, :],
        dims=("init_time", "lead_time"),
        coords={"init_time": init, "lead_time": lead},
    )
    got = clim.mean_at(valid)
    assert got.dims == ("init_time", "lead_time", "station")
    # same (month, hour) -> identical climatology regardless of init day
    np.testing.assert_allclose(
        got.isel(init_time=0).values, got.isel(init_time=1).values
    )


def test_grid_data_supported():
    times = pd.date_range("2023-01-01", periods=24 * 40, freq="1h")
    rng = np.random.default_rng(1)
    ds = xr.Dataset(
        {"t2m": (("time", "y", "x"), rng.normal(5, 1, size=(len(times), 4, 4)))},
        coords={"time": times},
    )
    clim = Climatology.fit(ds, "t2m")
    got = clim.mean_at(pd.DatetimeIndex(["2023-02-01 06:00"]))
    assert got.dims == ("time", "y", "x")
    assert abs(float(got.mean()) - 5.0) < 0.5
