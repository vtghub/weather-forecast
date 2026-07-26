"""Deep-model tests — skipped wholesale when torch isn't installed."""

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from weather_forecast.data.synthetic import SyntheticSource  # noqa: E402
from weather_forecast.evaluation import Evaluator  # noqa: E402
from weather_forecast.features import TimeSplit  # noqa: E402
from weather_forecast.physics import GridSpec  # noqa: E402
from weather_forecast.registry import MODELS  # noqa: E402
from weather_forecast.types import ForecastTask  # noqa: E402


@pytest.fixture(scope="module")
def station_setting():
    ds = SyntheticSource(mode="station", n_stations=3, seed=21).load(
        "2023-01-01", "2023-04-30", freq="1h"
    )
    task = ForecastTask(target="t2m",
                        lead_times=tuple(pd.Timedelta(hours=h) for h in (1, 6, 12)))
    train, _, test = TimeSplit(train=0.75, val=0.05).split(ds)
    init_times = TimeSplit.init_times(test, task.max_lead, every="12h")
    return ds, task, train, init_times


@pytest.fixture(scope="module")
def grid_setting():
    grid = GridSpec(nx=16, ny=16, dx=1.0)
    ds = SyntheticSource(mode="grid", grid=grid, seed=13).load(
        "2023-03-01", "2023-03-28", freq="1h"
    )
    task = ForecastTask(target="t2m",
                        lead_times=tuple(pd.Timedelta(hours=h) for h in (1, 3, 6)))
    train, _, test = TimeSplit(train=0.75, val=0.05).split(ds)
    init_times = TimeSplit.init_times(test, task.max_lead, every="12h")
    return ds, task, train, init_times


def test_deep_models_registered():
    for name in ("mlp", "lstm", "grid_pinn"):
        assert name in MODELS


def test_mlp_quantile_forecast(station_setting):
    ds, task, train, init_times = station_setting
    model = MODELS.create("mlp", task=task, epochs=15, seed=0).fit(train)
    fc = model.predict(ds, init_times)
    assert fc.kind == "quantile"
    da = fc.data["t2m"]
    assert list(da["quantile"].values) == [0.1, 0.25, 0.5, 0.75, 0.9]
    # monotone quantiles
    diffs = da.diff("quantile").values
    assert (diffs >= -1e-9).all()
    # sane values: within a broad band around the observed range
    assert float(da.min()) > -40 and float(da.max()) < 60


def test_mlp_beats_persistence(station_setting):
    ds, task, train, init_times = station_setting
    mlp = MODELS.create("mlp", task=task, epochs=25, seed=0).fit(train)
    persistence = MODELS.create("persistence", task=task).fit(train)
    forecasts = {
        "mlp": mlp.predict(ds, init_times),
        "persistence": persistence.predict(ds, init_times),
    }
    rmse = Evaluator(metrics=["rmse"]).evaluate(forecasts, ds).table("rmse")
    late = [c for c in rmse.columns if float(c.strip("+h")) >= 6]
    assert (rmse.loc["mlp", late] < rmse.loc["persistence", late]).all()


def test_lstm_deterministic_forecast(station_setting):
    ds, task, train, init_times = station_setting
    model = MODELS.create("lstm", task=task, epochs=10, seed=0).fit(train)
    fc = model.predict(ds, init_times)
    assert fc.kind == "deterministic"
    assert fc.data["t2m"].dims == ("init_time", "lead_time", "station")
    rmse = Evaluator(metrics=["rmse"]).evaluate({"lstm": fc}, ds).table("rmse")
    # loose sanity bound: an LSTM that learned anything beats sigma=8 noise
    assert rmse.values.mean() < 8.0


def test_lstm_requires_window(station_setting):
    ds, task, train, init_times = station_setting
    model = MODELS.create("lstm", task=task, epochs=1, seed=0).fit(train)
    short = ds.isel(time=slice(0, 10))
    with pytest.raises(ValueError, match="window"):
        model.predict(short, pd.DatetimeIndex([short["time"].values[5]]))


def test_pinn_physics_constraint_reduces_residual(grid_setting):
    """The PINN promise: lambda>0 yields more physics-consistent rollouts."""
    ds, task, train, init_times = grid_setting
    common = dict(task=task, k=3, channels=12, epochs=15, seed=0)
    constrained = MODELS.create("grid_pinn", lambda_phys=1.0, **common).fit(train)
    unconstrained = MODELS.create("grid_pinn", lambda_phys=0.0, **common).fit(train)
    r_con = constrained.rollout_residual(ds, init_times)
    r_unc = unconstrained.rollout_residual(ds, init_times)
    assert r_con < r_unc


def test_pinn_forecast_shape_and_skill(grid_setting):
    ds, task, train, init_times = grid_setting
    model = MODELS.create("grid_pinn", task=task, epochs=20, seed=0).fit(train)
    fc = model.predict(ds, init_times)
    assert fc.kind == "deterministic"
    assert fc.data["t2m"].dims == ("init_time", "lead_time", "y", "x")
    persistence = MODELS.create("persistence", task=task).fit(train)
    forecasts = {"grid_pinn": fc, "persistence": persistence.predict(ds, init_times)}
    rmse = Evaluator(metrics=["rmse"]).evaluate(forecasts, ds).table("rmse")
    late = [c for c in rmse.columns if float(c.strip("+h")) >= 3]
    assert (rmse.loc["grid_pinn", late] < rmse.loc["persistence", late]).all()


def test_pinn_estimated_params_physical(grid_setting):
    ds, task, train, _ = grid_setting
    model = MODELS.create("grid_pinn", task=task, epochs=1, seed=0).fit(train)
    assert model.kappa_ > 0
    assert abs(model.u_) < 2 and abs(model.v_) < 2


def test_deep_models_in_cli_listing(capsys):
    from weather_forecast.cli import main

    main(["list-plugins"])
    out = capsys.readouterr().out
    for name in ("mlp", "lstm", "grid_pinn"):
        assert name in out
