import numpy as np
import pandas as pd
import pytest
import xarray as xr

from tests.conftest import make_deterministic_forecast
from weather_forecast.types import (
    DataConventionError,
    Forecast,
    ForecastTask,
    align_truth,
    validate_dataset,
)


def _forecast_shell(task, init_times, extra_dim=None, extra_coord=None):
    lead = pd.TimedeltaIndex(task.lead_times)
    coords = {"init_time": init_times, "lead_time": lead}
    dims = ["init_time", "lead_time"]
    shape = [len(init_times), len(lead)]
    if extra_dim:
        coords[extra_dim] = extra_coord
        dims.append(extra_dim)
        shape.append(len(extra_coord))
    return coords, tuple(dims), tuple(shape)


def test_task_validation():
    with pytest.raises(ValueError):
        ForecastTask(lead_times=())
    with pytest.raises(ValueError):
        ForecastTask(lead_times=(pd.Timedelta("-1h"),))
    task = ForecastTask(lead_times=(pd.Timedelta("2h"), pd.Timedelta("1h")))
    assert task.max_lead == pd.Timedelta("2h")
    assert task.steps(pd.Timedelta("2h")) == 2
    with pytest.raises(ValueError):
        task.steps(pd.Timedelta("90min"))


def test_validate_dataset_layouts():
    times = pd.date_range("2024-01-01", periods=4, freq="1h")
    station = xr.Dataset(
        {"t2m": (("time", "station"), np.zeros((4, 2)))},
        coords={"time": times, "station": ["a", "b"]},
    )
    grid = xr.Dataset(
        {"t2m": (("time", "y", "x"), np.zeros((4, 3, 3)))},
        coords={"time": times},
    )
    bad = xr.Dataset({"t2m": (("time",), np.zeros(4))}, coords={"time": times})
    assert validate_dataset(station) == "station"
    assert validate_dataset(grid) == "grid"
    with pytest.raises(DataConventionError):
        validate_dataset(bad)


def test_deterministic_forecast_mean_and_valid_times(task):
    init = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
    coords, dims, shape = _forecast_shell(task, init)
    ds = xr.Dataset({"t2m": (dims, np.full(shape, 3.0))}, coords=coords)
    fc = Forecast(data=ds, kind="deterministic", task=task)
    assert float(fc.mean().mean()) == 3.0
    vt = fc.valid_times()
    assert vt.sel(init_time=init[0], lead_time=pd.Timedelta("2h")) == pd.Timestamp(
        "2024-01-02 02:00"
    )
    assert float(fc.spread().sum()) == 0.0


def test_ensemble_forecast_mean_quantile_spread(task):
    init = pd.DatetimeIndex(["2024-01-02"])
    members = np.arange(4)
    coords, dims, shape = _forecast_shell(task, init, "member", members)
    rng = np.random.default_rng(1)
    vals = rng.normal(0, 1, size=shape)
    ds = xr.Dataset({"t2m": (dims, vals)}, coords=coords)
    fc = Forecast(data=ds, kind="ensemble", task=task)
    np.testing.assert_allclose(fc.mean().values, vals.mean(axis=-1))
    np.testing.assert_allclose(fc.spread().values, vals.std(axis=-1, ddof=1))
    assert fc.n_members == 4
    med = fc.quantile(0.5)
    np.testing.assert_allclose(med.values, np.quantile(vals, 0.5, axis=-1))


def test_gaussian_forecast_quantiles(task):
    init = pd.DatetimeIndex(["2024-01-02"])
    coords, dims, shape = _forecast_shell(task, init)
    ds = xr.Dataset(
        {
            "t2m_mean": (dims, np.full(shape, 10.0)),
            "t2m_std": (dims, np.full(shape, 2.0)),
        },
        coords=coords,
    )
    fc = Forecast(data=ds, kind="gaussian", task=task)
    assert float(fc.mean().mean()) == 10.0
    # 97.72% quantile of N(10, 2) is ~14 (mu + 2 sigma)
    q = float(fc.quantile(0.9772498680518208).mean())
    assert abs(q - 14.0) < 1e-6


def test_kind_validation_errors(task):
    init = pd.DatetimeIndex(["2024-01-02"])
    coords, dims, shape = _forecast_shell(task, init)
    ds = xr.Dataset({"t2m": (dims, np.zeros(shape))}, coords=coords)
    with pytest.raises(DataConventionError):
        Forecast(data=ds, kind="ensemble", task=task)  # no member dim
    with pytest.raises(DataConventionError):
        Forecast(data=ds, kind="gaussian", task=task)  # no mean/std vars
    with pytest.raises(DataConventionError):
        Forecast(data=ds.rename(t2m="other"), kind="deterministic", task=task)


def test_align_truth_matches_valid_times(task, station_truth):
    init = pd.DatetimeIndex(["2024-01-02 00:00", "2024-01-02 12:00"])
    fc = make_deterministic_forecast(task, station_truth, init)
    aligned = align_truth(fc, station_truth)
    # forecast was constructed to equal truth exactly
    np.testing.assert_allclose(fc.data["t2m"].values, aligned.values)
    # spot check one (init, lead) pair against direct indexing
    direct = station_truth["t2m"].sel(time="2024-01-02 03:00")
    picked = aligned.sel(init_time="2024-01-02 00:00", lead_time=pd.Timedelta("3h"))
    np.testing.assert_allclose(direct.values, picked.values)


def test_align_truth_missing_valid_times_are_nan(task, station_truth):
    init = pd.DatetimeIndex([station_truth.time.values[-1]])  # leads run past the data
    fc = make_deterministic_forecast(task, station_truth, init)
    aligned = align_truth(fc, station_truth)
    assert aligned.isnull().all()
