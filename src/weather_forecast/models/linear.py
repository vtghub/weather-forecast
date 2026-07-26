"""Closed-form ridge autoregression — the classical-statistics reference model.

One ridge regression per lead time on the leakage-safe feature pipeline
(lags, rolling means, calendar harmonics). No sklearn: standardized features,
intercept unpenalized, normal-equations solve. Output is gaussian, with the
per-lead residual std estimated on a held-out chronological tail of the
training data (not on the fitting rows, which would understate it).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from weather_forecast.features import FeatureConfig, build_features, make_supervised
from weather_forecast.models.base import Model, forecast_shell
from weather_forecast.registry import MODELS
from weather_forecast.types import Forecast


def _ridge_solve(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """[intercept, coefs] with the intercept unpenalized."""
    n, p = X.shape
    Xa = np.hstack([np.ones((n, 1)), X])
    penalty = alpha * np.eye(p + 1)
    penalty[0, 0] = 0.0
    return np.linalg.solve(Xa.T @ Xa + penalty, Xa.T @ y)


@MODELS.register("ridge_ar")
class RidgeARModel(Model):
    """Per-lead-time ridge regression on lagged/rolling/calendar features."""

    name = "ridge_ar"
    output_kind = "gaussian"

    def __init__(self, task=None, alpha: float = 1.0,
                 features: FeatureConfig | None = None,
                 sigma_holdout: float = 0.25, **kwargs):
        super().__init__(task, **kwargs)
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        if not 0.05 <= sigma_holdout <= 0.5:
            raise ValueError("sigma_holdout must be in [0.05, 0.5]")
        self.alpha = alpha
        self.features = features or FeatureConfig()
        self.sigma_holdout = sigma_holdout
        self.coefs_: dict[pd.Timedelta, np.ndarray] = {}
        self.sigmas_: dict[pd.Timedelta, float] = {}
        self.scaler_: tuple[np.ndarray, np.ndarray] | None = None
        self.columns_: list[str] | None = None

    def _scale(self, X: pd.DataFrame) -> np.ndarray:
        mean, std = self.scaler_
        return (X.values - mean) / std

    def fit(self, train: xr.Dataset) -> "RidgeARModel":
        if "station" not in train[self.task.target].dims:
            raise ValueError("ridge_ar is a station model; use grid models for (y, x) data")
        first = True
        for lead in self.task.lead_times:
            steps = self.task.steps(lead)
            X, y = make_supervised(train, self.task.target, steps, self.features)
            if first:
                self.columns_ = list(X.columns)
                mean = X.values.mean(axis=0)
                std = X.values.std(axis=0)
                std[std < 1e-9] = 1.0
                self.scaler_ = (mean, std)
                first = False
            X = X[self.columns_]
            # chronological sigma holdout: fit on head, measure spread on tail
            times = X.index.get_level_values("time")
            cutoff = times.unique().sort_values()[
                int(len(times.unique()) * (1 - self.sigma_holdout))
            ]
            head, tail = times < cutoff, times >= cutoff
            beta_head = _ridge_solve(self._scale(X[head]), y[head].values, self.alpha)
            resid = y[tail].values - self._predict_matrix(X[tail], beta_head)
            sigma = float(np.std(resid, ddof=1)) if len(resid) > 3 else float("nan")
            # final coefficients use all training rows
            self.coefs_[lead] = _ridge_solve(self._scale(X), y.values, self.alpha)
            self.sigmas_[lead] = sigma if np.isfinite(sigma) else float(np.std(y.values))
        return self

    def _predict_matrix(self, X: pd.DataFrame, beta: np.ndarray) -> np.ndarray:
        return beta[0] + self._scale(X) @ beta[1:]

    def predict(self, history: xr.Dataset, init_times: pd.DatetimeIndex) -> Forecast:
        if not self.coefs_:
            raise RuntimeError("call fit() before predict()")
        target = self.task.target
        X = build_features(history, target, self.features)
        X = X[self.columns_]
        available = X.index.get_level_values("time")
        missing = init_times.difference(available.unique())
        if len(missing):
            raise ValueError(
                f"history lacks feature spin-up for init times {list(missing[:3])}..."
                " (need max-lag/rolling window of prior data)"
            )
        rows = X.loc[X.index.get_level_values("time").isin(init_times)]
        # rows are (time, station) sorted row-major by construction
        n_init, n_station = len(init_times), history.sizes["station"]

        shell = forecast_shell(self.task, init_times, history)
        dims = shell["__dims__"].dims
        mean = np.empty((n_init, len(self.task.lead_times), n_station))
        std = np.empty_like(mean)
        for j, lead in enumerate(self.task.lead_times):
            pred = self._predict_matrix(rows, self.coefs_[lead])
            mean[:, j, :] = pred.reshape(n_init, n_station)
            std[:, j, :] = self.sigmas_[lead]
        data = shell.drop_vars("__dims__")
        data[f"{target}_mean"] = (dims, mean)
        data[f"{target}_std"] = (dims, std)
        return Forecast(data=data, kind="gaussian", task=self.task, model_name=self.name)
