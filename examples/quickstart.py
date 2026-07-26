"""Quickstart: the library API in ~40 lines.

Generates synthetic station data, trains three models, evaluates them
WeatherBench-style, and prints comparison tables.

    python examples/quickstart.py
"""

import pandas as pd

from weather_forecast import MODELS
from weather_forecast.climatology import Climatology
from weather_forecast.data.synthetic import SyntheticSource
from weather_forecast.evaluation import Evaluator
from weather_forecast.features import TimeSplit
from weather_forecast.types import ForecastTask

# 1. Data: any registered DataSource works here (synthetic needs no network).
data = SyntheticSource(mode="station", n_stations=5, seed=42).load(
    "2023-01-01", "2023-06-30", freq="1h"
)

# 2. Task: forecast 2m temperature out to 24 hours.
task = ForecastTask(
    target="t2m",
    lead_times=tuple(pd.Timedelta(hours=h) for h in (1, 3, 6, 12, 24)),
)

# 3. Chronological split; forecasts are issued every 6h inside the test period.
train, val, test = TimeSplit(train=0.7, val=0.1).split(data)
init_times = TimeSplit.init_times(test, task.max_lead, every="6h")

# 4. Models: anything in the MODELS registry, all with the same contract.
forecasts = {}
for name in ("persistence", "climatology", "ridge_ar"):
    model = MODELS.create(name, task=task).fit(train)
    forecasts[name] = model.predict(data, init_times)

# 5. Evaluate against held-out observations (climatology fit on train only).
report = Evaluator(
    metrics=["rmse", "mae", "acc", "crps"],
    climatology=Climatology.fit(train, "t2m"),
).evaluate(forecasts, test)

print(report.summary())
print("== skill vs climatology (positive = better) ==")
print(report.skill("rmse", reference="climatology").round(3))
