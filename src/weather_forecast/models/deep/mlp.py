"""MLP forecaster with quantile heads (pinball loss) on the tabular features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch import nn

from weather_forecast.features import FeatureConfig, build_features, make_supervised
from weather_forecast.models.base import Model, forecast_shell
from weather_forecast.models.deep.nn_common import (
    pinball_loss,
    seed_everything,
    to_tensor,
    train_loop,
)
from weather_forecast.registry import MODELS
from weather_forecast.types import Forecast


@MODELS.register("mlp")
class MLPForecaster(Model):
    """One network, all lead times and quantiles at once.

    Input: the leakage-safe feature vector at the issue time. Output:
    ``n_leads × n_quantiles`` values trained jointly with pinball loss —
    quantile forecasts are first-class, not a deterministic afterthought.
    """

    name = "mlp"
    output_kind = "quantile"

    def __init__(self, task=None, quantiles: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9),
                 hidden: int = 64, epochs: int = 40, lr: float = 1e-3,
                 features: FeatureConfig | None = None, seed: int = 0, **kwargs):
        super().__init__(task, **kwargs)
        if not all(0 < q < 1 for q in quantiles):
            raise ValueError("quantiles must be strictly between 0 and 1")
        self.quantiles = tuple(sorted(quantiles))
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.features = features or FeatureConfig()
        self.seed = seed
        self.net_: nn.Module | None = None
        self.scaler_: tuple[np.ndarray, np.ndarray] | None = None
        self.y_scale_: tuple[float, float] | None = None
        self.columns_: list[str] | None = None

    def _build_xy(self, train: xr.Dataset) -> tuple[pd.DataFrame, np.ndarray]:
        """X plus a (rows, n_leads) target matrix on the common row index."""
        ys = {}
        index = None
        for lead in self.task.lead_times:
            X_l, y_l = make_supervised(train, self.task.target,
                                       self.task.steps(lead), self.features)
            ys[lead] = y_l
            index = y_l.index if index is None else index.intersection(y_l.index)
        X = X_l.loc[index]
        y = np.column_stack([ys[lead].loc[index].values for lead in self.task.lead_times])
        return X, y

    def fit(self, train: xr.Dataset) -> MLPForecaster:
        if "station" not in train[self.task.target].dims:
            raise ValueError("mlp is a station model; use grid models for (y, x) data")
        X, y = self._build_xy(train)
        self.columns_ = list(X.columns)
        mean, std = X.values.mean(axis=0), X.values.std(axis=0)
        std[std < 1e-9] = 1.0
        self.scaler_ = (mean, std)
        y_mean, y_std = float(y.mean()), float(y.std()) or 1.0
        self.y_scale_ = (y_mean, y_std)

        n_leads, n_q = len(self.task.lead_times), len(self.quantiles)
        seed_everything(self.seed)
        self.net_ = nn.Sequential(
            nn.Linear(len(self.columns_), self.hidden),
            nn.ReLU(),
            nn.Linear(self.hidden, self.hidden),
            nn.ReLU(),
            nn.Linear(self.hidden, n_leads * n_q),
        )
        Xt = to_tensor((X.values - mean) / std)
        yt = to_tensor((y - y_mean) / y_std)
        q = to_tensor(self.quantiles)

        def loss_fn(net, xb, yb):
            out = net(xb).reshape(-1, n_leads, n_q)
            return pinball_loss(out, yb, q)

        train_loop(self.net_, loss_fn, torch.utils.data.TensorDataset(Xt, yt),
                   epochs=self.epochs, lr=self.lr, seed=self.seed)
        return self

    def predict(self, history: xr.Dataset, init_times: pd.DatetimeIndex) -> Forecast:
        if self.net_ is None:
            raise RuntimeError("call fit() before predict()")
        target = self.task.target
        X = build_features(history, target, self.features)[self.columns_]
        available = X.index.get_level_values("time").unique()
        missing = init_times.difference(available)
        if len(missing):
            raise ValueError(f"history lacks feature spin-up for init times {list(missing[:3])}")
        rows = X.loc[X.index.get_level_values("time").isin(init_times)]
        mean, std = self.scaler_
        y_mean, y_std = self.y_scale_
        with torch.no_grad():
            out = self.net_(to_tensor((rows.values - mean) / std))
        n_leads, n_q = len(self.task.lead_times), len(self.quantiles)
        vals = out.reshape(-1, n_leads, n_q).numpy() * y_std + y_mean
        vals = np.sort(vals, axis=-1)  # enforce quantile monotonicity

        n_init, n_station = len(init_times), history.sizes["station"]
        shell = forecast_shell(self.task, init_times, history,
                               extra_dim="quantile", extra_size=n_q)
        shell = shell.assign_coords(quantile=list(self.quantiles))
        dims = shell["__dims__"].dims
        data = shell.drop_vars("__dims__")
        # rows are (time, station) row-major; reshape to (init, station, lead, q)
        data[target] = (dims, vals.reshape(n_init, n_station, n_leads, n_q)
                        .transpose(0, 2, 1, 3))
        return Forecast(data=data, kind="quantile", task=self.task, model_name=self.name)
