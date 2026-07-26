import numpy as np
import pandas as pd
import pytest

from weather_forecast.data.synthetic import SyntheticSource
from weather_forecast.physics import GridSpec, pde_residual
from weather_forecast.types import validate_dataset


@pytest.fixture(scope="module")
def station_year():
    src = SyntheticSource(mode="station", n_stations=4, seed=7)
    return src.load("2023-01-01", "2023-12-31", freq="1h")


def test_station_layout_and_reproducibility(station_year):
    assert validate_dataset(station_year) == "station"
    assert station_year.sizes["station"] == 4
    again = SyntheticSource(mode="station", n_stations=4, seed=7).load(
        "2023-01-01", "2023-12-31", freq="1h"
    )
    np.testing.assert_array_equal(station_year["t2m"].values, again["t2m"].values)
    different = SyntheticSource(mode="station", n_stations=4, seed=8).load(
        "2023-01-01", "2023-01-10", freq="1h"
    )
    assert not np.array_equal(
        different["t2m"].values, station_year["t2m"].values[: different.sizes["time"]]
    )


def test_station_seasonal_cycle(station_year):
    t2m = station_year["t2m"]
    july = t2m.sel(time=slice("2023-07-01", "2023-07-31")).mean()
    january = t2m.sel(time=slice("2023-01-01", "2023-01-31")).mean()
    assert float(july - january) > 10.0  # ~2 * seasonal_amp


def test_station_diurnal_cycle(station_year):
    df = station_year["t2m"].to_dataframe()["t2m"].reset_index()
    by_hour = df.groupby(df["time"].dt.hour).mean(numeric_only=True)["t2m"]
    assert by_hour.idxmax() in range(13, 18)  # afternoon peak
    assert by_hour.idxmin() in (0, 1, 2, 3, 4, 5, 6, 23)
    assert by_hour.max() - by_hour.min() > 4.0


def test_station_noise_is_autocorrelated(station_year):
    resid = station_year["t2m"] - station_year["t2m"].rolling(time=25, center=True).mean()
    r = resid.isel(station=0).dropna("time").values
    lag1 = np.corrcoef(r[:-1], r[1:])[0, 1]
    assert lag1 > 0.6  # AR(1) with 12h decorrelation → strong hourly persistence


def test_station_spatial_correlation_decays_with_distance():
    # many stations in a wide box so distances vary a lot
    src = SyntheticSource(mode="station", n_stations=8, seed=3)
    ds = src.load("2023-01-01", "2023-03-31", freq="1h")
    anom = ds["t2m"] - ds["t2m"].mean("time")
    vals = anom.values
    lat, lon = ds["lat"].values, ds["lon"].values
    corrs, dists = [], []
    for i in range(vals.shape[1]):
        for j in range(i + 1, vals.shape[1]):
            corrs.append(np.corrcoef(vals[:, i], vals[:, j])[0, 1])
            dists.append(np.hypot((lat[i] - lat[j]) * 111.0, (lon[i] - lon[j]) * 71.0))
    corrs, dists = np.asarray(corrs), np.asarray(dists)
    near = corrs[dists < np.median(dists)].mean()
    far = corrs[dists >= np.median(dists)].mean()
    assert near > far  # closer stations more correlated
    assert corrs.min() > 0.3  # everything shares the seasonal/diurnal signal


def test_grid_mode_obeys_its_own_pde():
    grid = GridSpec(nx=24, ny=24, dx=1.0)
    src = SyntheticSource(mode="grid", grid=grid, seed=5)
    ds = src.load("2023-06-01", "2023-06-04", freq="1h")
    assert validate_dataset(ds) == "grid"
    assert ds.sizes == {"time": 73, "y": 24, "x": 24}

    # Reconstruct anomaly (remove base + diurnal), check the PDE residual of the
    # trajectory is small relative to the residual of a shuffled trajectory.
    times = pd.DatetimeIndex(ds["time"].values)
    hod = times.hour.values + times.minute.values / 60.0
    diurnal = src.diurnal_amp * np.cos(2 * np.pi * (hod - 15) / 24.0)
    anomaly = ds["t2m"].values - src.base_temp - diurnal[:, None, None]

    u, v = grid.smooth_wind(seed=5)
    res = pde_residual(anomaly, u, v, src.kappa, grid.dx, 1.0)
    rng = np.random.default_rng(0)
    res_shuffled = pde_residual(anomaly[rng.permutation(len(anomaly))], u, v,
                                src.kappa, grid.dx, 1.0)
    # residual isn't exactly zero (stochastic forcing is unknown to the check),
    # but physics explains most of the tendency
    assert np.abs(res).mean() < 0.25 * np.abs(res_shuffled).mean()


def test_grid_anomaly_stays_bounded():
    src = SyntheticSource(mode="grid", grid=GridSpec(nx=16, ny=16), seed=11)
    ds = src.load("2023-01-01", "2023-01-21", freq="1h")
    anom_std = float(ds["t2m"].std("time").mean())
    assert 0.05 < anom_std < 20.0  # neither collapsed to zero nor blown up


def test_degenerate_range_rejected():
    with pytest.raises(ValueError):
        SyntheticSource().load("2023-01-01", "2023-01-01", freq="1h")
