"""Gradient-boosting forecaster — requires the ``[boosting]`` extra (lightgbm).

Same tabular features and per-lead structure as ridge_ar, but nonlinear.
Quantile output: one small LightGBM quantile regressor per (lead, quantile).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from weather_forecast.compat import require
from weather_forecast.features import FeatureConfig, build_features, make_supervised
from weather_forecast.models.base import Model, forecast_shell
from weather_forecast.registry import MODELS
from weather_forecast.types import Forecast

require("lightgbm", extra="boosting")

import lightgbm as lgb  # noqa: E402


@MODELS.register("gbm")
class GBMForecaster(Model):
    """LightGBM quantile regressors on the leakage-safe feature pipeline."""

    name = "gbm"
    output_kind = "quantile"

    def __init__(self, task=None, quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
                 n_estimators: int = 120, learning_rate: float = 0.08,
                 num_leaves: int = 15, features: FeatureConfig | None = None,
                 seed: int = 0, **kwargs):
        super().__init__(task, **kwargs)
        if not all(0 < q < 1 for q in quantiles):
            raise ValueError("quantiles must be strictly between 0 and 1")
        self.quantiles = tuple(sorted(quantiles))
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.features = features or FeatureConfig()
        self.seed = seed
        self.models_: dict[tuple[pd.Timedelta, float], lgb.Booster] = {}
        self.columns_: list[str] | None = None

    def fit(self, train: xr.Dataset) -> GBMForecaster:
        if "station" not in train[self.task.target].dims:
            raise ValueError("gbm is a station model; use grid models for (y, x) data")
        for lead in self.task.lead_times:
            X, y = make_supervised(train, self.task.target,
                                   self.task.steps(lead), self.features)
            if self.columns_ is None:
                self.columns_ = list(X.columns)
            X = X[self.columns_]
            for q in self.quantiles:
                # native lgb.train API: the sklearn wrapper would pull in
                # scikit-learn, which the [boosting] extra deliberately avoids
                params = {
                    "objective": "quantile",
                    "alpha": q,
                    "learning_rate": self.learning_rate,
                    "num_leaves": self.num_leaves,
                    "seed": self.seed,
                    "verbose": -1,
                }
                self.models_[(lead, q)] = lgb.train(
                    params,
                    lgb.Dataset(X.values, label=y.values),
                    num_boost_round=self.n_estimators,
                )
        return self

    def predict(self, history: xr.Dataset, init_times: pd.DatetimeIndex) -> Forecast:
        if not self.models_:
            raise RuntimeError("call fit() before predict()")
        target = self.task.target
        X = build_features(history, target, self.features)[self.columns_]
        missing = init_times.difference(X.index.get_level_values("time").unique())
        if len(missing):
            raise ValueError(f"history lacks feature spin-up for init times {list(missing[:3])}")
        rows = X.loc[X.index.get_level_values("time").isin(init_times)]

        n_init, n_station = len(init_times), history.sizes["station"]
        n_leads, n_q = len(self.task.lead_times), len(self.quantiles)
        vals = np.empty((n_init, n_station, n_leads, n_q))
        for j, lead in enumerate(self.task.lead_times):
            for m, q in enumerate(self.quantiles):
                pred = self.models_[(lead, q)].predict(rows.values)
                vals[:, :, j, m] = pred.reshape(n_init, n_station)
        vals = np.sort(vals, axis=-1)  # enforce quantile monotonicity

        shell = forecast_shell(self.task, init_times, history,
                               extra_dim="quantile", extra_size=n_q)
        shell = shell.assign_coords(quantile=list(self.quantiles))
        dims = shell["__dims__"].dims
        data = shell.drop_vars("__dims__")
        data[target] = (dims, vals.transpose(0, 2, 1, 3))
        return Forecast(data=data, kind="quantile", task=self.task, model_name=self.name)
