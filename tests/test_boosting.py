"""GBM tests — skipped when lightgbm isn't installed."""

import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from weather_forecast.data.synthetic import SyntheticSource  # noqa: E402
from weather_forecast.evaluation import Evaluator  # noqa: E402
from weather_forecast.features import TimeSplit  # noqa: E402
from weather_forecast.registry import MODELS  # noqa: E402
from weather_forecast.types import ForecastTask  # noqa: E402


@pytest.fixture(scope="module")
def setting():
    # 13 months so the training window has seen a full seasonal cycle: GBM
    # trees cannot extrapolate beyond the training range, and a train period
    # that never saw the test season collapses quantile coverage (~46%).
    ds = SyntheticSource(mode="station", n_stations=3, seed=33).load(
        "2022-06-01", "2023-06-30", freq="1h"
    )
    task = ForecastTask(target="t2m",
                        lead_times=tuple(pd.Timedelta(hours=h) for h in (1, 6, 12)))
    train, _, test = TimeSplit(train=0.75, val=0.05).split(ds)
    init_times = TimeSplit.init_times(test, task.max_lead, every="12h")
    return ds, task, train, init_times


def test_gbm_registered():
    assert "gbm" in MODELS


def test_gbm_quantile_forecast_and_skill(setting):
    ds, task, train, init_times = setting
    model = MODELS.create("gbm", task=task, n_estimators=60).fit(train)
    fc = model.predict(ds, init_times)
    assert fc.kind == "quantile"
    assert list(fc.data["t2m"]["quantile"].values) == [0.1, 0.5, 0.9]
    diffs = fc.data["t2m"].diff("quantile").values
    assert (diffs >= -1e-9).all()

    persistence = MODELS.create("persistence", task=task).fit(train)
    forecasts = {"gbm": fc, "persistence": persistence.predict(ds, init_times)}
    rmse = Evaluator(metrics=["rmse", "crps"]).evaluate(forecasts, ds).table("rmse")
    late = [c for c in rmse.columns if float(c.strip("+h")) >= 6]
    assert (rmse.loc["gbm", late] < rmse.loc["persistence", late]).all()


def test_gbm_interval_coverage(setting):
    """The 10-90 band should cover most observations (calibration sanity)."""
    from weather_forecast.types import align_truth

    ds, task, train, init_times = setting
    model = MODELS.create("gbm", task=task, n_estimators=60).fit(train)
    fc = model.predict(ds, init_times)
    obs = align_truth(fc, ds)
    lo = fc.data["t2m"].sel(quantile=0.1)
    hi = fc.data["t2m"].sel(quantile=0.9)
    covered = float(((obs >= lo) & (obs <= hi)).mean())
    assert 0.6 < covered <= 1.0
