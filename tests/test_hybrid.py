import numpy as np
import pandas as pd
import pytest

from weather_forecast.data.synthetic import SyntheticSource
from weather_forecast.evaluation import Evaluator
from weather_forecast.features import TimeSplit
from weather_forecast.physics import GridSpec
from weather_forecast.registry import MODELS
from weather_forecast.types import ForecastTask


@pytest.fixture(scope="module")
def grid_setting():
    grid = GridSpec(nx=24, ny=24, dx=1.0)
    src = SyntheticSource(mode="grid", grid=grid, seed=9)
    ds = src.load("2023-03-01", "2023-04-15", freq="1h")
    task = ForecastTask(
        target="t2m", lead_times=tuple(pd.timedelta_range("1h", "12h", freq="1h"))
    )
    train, _, test = TimeSplit(train=0.75, val=0.05).split(ds)
    init_times = TimeSplit.init_times(test, task.max_lead, every="6h")
    return src, ds, task, train, init_times


def test_fitted_parameters_are_physical(grid_setting):
    src, ds, task, train, _ = grid_setting
    model = MODELS.create("hybrid_physics", task=task, output="deterministic").fit(train)
    grid = src.grid
    u_true, v_true = grid.smooth_wind(seed=src.seed)
    # effective advection speeds land near the generator's mean wind
    assert abs(model.u_ - u_true.mean()) < 0.25
    assert abs(model.v_ - v_true.mean()) < 0.25
    assert model.kappa_ > 0


def test_deterministic_and_ensemble_output_shapes(grid_setting):
    src, ds, task, train, init_times = grid_setting
    det = MODELS.create("hybrid_physics", task=task, output="deterministic").fit(train)
    fc = det.predict(ds, init_times)
    assert fc.kind == "deterministic"
    assert fc.data["t2m"].dims == ("init_time", "lead_time", "y", "x")

    ens = MODELS.create("hybrid_physics", task=task, output="ensemble", n_members=5).fit(train)
    fce = ens.predict(ds, init_times)
    assert fce.kind == "ensemble" and fce.n_members == 5
    # control member 0 is the unperturbed rollout
    np.testing.assert_allclose(
        fce.data["t2m"].isel(member=0).values, fc.data["t2m"].values, atol=1e-10
    )
    # perturbed members actually differ, and stochastic physics keeps spread
    # growing with lead instead of diffusing away
    spread_by_lead = fce.spread().mean(["init_time", "y", "x"])
    assert float(spread_by_lead.isel(lead_time=0)) > 0
    assert float(spread_by_lead.isel(lead_time=-1)) > 2 * float(
        spread_by_lead.isel(lead_time=0)
    )


def test_hybrid_beats_persistence_on_grid(grid_setting):
    src, ds, task, train, init_times = grid_setting
    hybrid = MODELS.create("hybrid_physics", task=task, output="deterministic").fit(train)
    persistence = MODELS.create("persistence", task=task).fit(train)
    forecasts = {
        "hybrid_physics": hybrid.predict(ds, init_times),
        "persistence": persistence.predict(ds, init_times),
    }
    report = Evaluator(metrics=["rmse"]).evaluate(forecasts, ds)
    rmse = report.table("rmse")
    late = [c for c in rmse.columns if float(c.strip("+h")) >= 3]
    assert (rmse.loc["hybrid_physics", late] < rmse.loc["persistence", late]).all()


def test_correction_beats_pure_physics_core(grid_setting):
    src, ds, task, train, init_times = grid_setting
    with_corr = MODELS.create("hybrid_physics", task=task, output="deterministic",
                              correction=True).fit(train)
    without = MODELS.create("hybrid_physics", task=task, output="deterministic",
                            correction=False).fit(train)
    forecasts = {
        "corrected": with_corr.predict(ds, init_times),
        "pure_physics": without.predict(ds, init_times),
    }
    rmse = Evaluator(metrics=["rmse"]).evaluate(forecasts, ds).table("rmse")
    assert rmse.loc["corrected"].mean() < rmse.loc["pure_physics"].mean()


def test_rejects_station_data(grid_setting):
    _, _, task, _, _ = grid_setting
    station = SyntheticSource(mode="station", n_stations=2, seed=0).load(
        "2023-01-01", "2023-01-10"
    )
    with pytest.raises(ValueError, match="grid model"):
        MODELS.create("hybrid_physics", task=task).fit(station)


def test_requires_fit_before_predict(grid_setting):
    _, ds, task, _, init_times = grid_setting
    with pytest.raises(RuntimeError, match="fit"):
        MODELS.create("hybrid_physics", task=task).predict(ds, init_times)
