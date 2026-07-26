import numpy as np
import pandas as pd
import pytest

from weather_forecast.data.synthetic import SyntheticSource
from weather_forecast.evaluation import Evaluator
from weather_forecast.features import TimeSplit
from weather_forecast.climatology import Climatology
from weather_forecast.registry import MODELS
from weather_forecast.types import ForecastTask


@pytest.fixture(scope="module")
def setting():
    """Six months of 3-station synthetic data, split chronologically."""
    ds = SyntheticSource(mode="station", n_stations=3, seed=42).load(
        "2023-01-01", "2023-06-30", freq="1h"
    )
    task = ForecastTask(
        target="t2m", lead_times=tuple(pd.timedelta_range("1h", "24h", freq="1h"))
    )
    train, val, test = TimeSplit(train=0.7, val=0.1).split(ds)
    init_times = TimeSplit.init_times(test, task.max_lead, every="6h")
    # history = everything up to the end of the test period (models only look back)
    return ds, task, train, test, init_times


def test_registry_has_builtin_models():
    for name in ("persistence", "climatology", "ridge_ar"):
        assert name in MODELS


def test_persistence_exactness(setting):
    ds, task, train, test, init_times = setting
    model = MODELS.create("persistence", task=task).fit(train)
    fc = model.predict(ds, init_times)
    assert fc.kind == "deterministic"
    at_init = ds["t2m"].sel(time=init_times).values
    for j in range(len(task.lead_times)):
        np.testing.assert_array_equal(fc.data["t2m"].values[:, j, :], at_init)
    # coords preserved for downstream metrics
    assert "lat" in fc.data.coords


def test_climatology_gaussian_and_ensemble(setting):
    ds, task, train, test, init_times = setting
    gauss = MODELS.create("climatology", task=task).fit(train)
    fc = gauss.predict(ds, init_times)
    assert fc.kind == "gaussian"
    clim = Climatology.fit(train, "t2m")
    expected = clim.mean_at(fc.valid_times()).transpose("init_time", "lead_time", "station")
    np.testing.assert_allclose(fc.mean().values, expected.values)

    ens = MODELS.create("climatology", task=task, output="ensemble", n_members=15).fit(train)
    fce = ens.predict(ds, init_times)
    assert fce.kind == "ensemble" and fce.n_members == 15
    # ensemble mean approaches the climatological mean
    err = np.abs(fce.mean().values - expected.values)
    assert err.mean() < clim.std_.values.mean()


def test_climatology_requires_fit(setting):
    ds, task, _, _, init_times = setting
    with pytest.raises(RuntimeError, match="fit"):
        MODELS.create("climatology", task=task).predict(ds, init_times)


def test_ridge_fits_and_predicts_gaussian(setting):
    ds, task, train, test, init_times = setting
    model = MODELS.create("ridge_ar", task=task, alpha=1.0).fit(train)
    fc = model.predict(ds, init_times)
    assert fc.kind == "gaussian"
    assert fc.data["t2m_mean"].shape == (len(init_times), len(task.lead_times), 3)
    # sigma grows (or at least doesn't shrink much) with lead time
    sig = np.array([model.sigmas_[lt] for lt in task.lead_times])
    assert sig[-1] > sig[0]
    assert np.all(sig > 0)


def test_ridge_rejects_grid_data():
    grid = SyntheticSource(mode="grid", seed=0).load("2023-01-01", "2023-01-05")
    task = ForecastTask(lead_times=(pd.Timedelta("1h"),))
    with pytest.raises(ValueError, match="station model"):
        MODELS.create("ridge_ar", task=task).fit(grid)


def test_ridge_requires_spinup_history(setting):
    ds, task, train, test, init_times = setting
    model = MODELS.create("ridge_ar", task=task).fit(train)
    # history starting exactly at the first init leaves no room for 24h lags
    short_history = ds.sel(time=slice(init_times[0], None))
    with pytest.raises(ValueError, match="spin-up"):
        model.predict(short_history, init_times)


def test_ridge_beats_persistence_and_climatology(setting):
    """The core skill check: learned model wins at 6-24h leads on synthetic data."""
    ds, task, train, test, init_times = setting
    clim = Climatology.fit(train, "t2m")
    models = {
        name: MODELS.create(name, task=task).fit(train)
        for name in ("persistence", "climatology", "ridge_ar")
    }
    forecasts = {name: m.predict(ds, init_times) for name, m in models.items()}
    report = Evaluator(metrics=["rmse", "crps"], climatology=clim).evaluate(forecasts, ds)

    rmse = report.table("rmse")
    mid_leads = [c for c in rmse.columns if float(c.strip("+h")) >= 6]
    assert (rmse.loc["ridge_ar", mid_leads] < rmse.loc["persistence", mid_leads]).all()
    assert (rmse.loc["ridge_ar", mid_leads] < rmse.loc["climatology", mid_leads]).all()
    # and probabilistically: ridge's gaussian CRPS beats persistence's degenerate CRPS
    crps = report.table("crps")
    assert crps.loc["ridge_ar", mid_leads].mean() < crps.loc["persistence", mid_leads].mean()


def test_model_save_load_roundtrip(tmp_path, setting):
    ds, task, train, test, init_times = setting
    from weather_forecast.models import RidgeARModel

    model = RidgeARModel(task=task).fit(train)
    path = tmp_path / "ridge.pkl"
    model.save(path)
    loaded = RidgeARModel.load(path)
    fc1 = model.predict(ds, init_times)
    fc2 = loaded.predict(ds, init_times)
    np.testing.assert_array_equal(fc1.data["t2m_mean"].values, fc2.data["t2m_mean"].values)

    from weather_forecast.models import PersistenceModel

    with pytest.raises(TypeError, match="not a"):
        PersistenceModel.load(path)
