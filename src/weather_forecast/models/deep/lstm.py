"""LSTM sequence forecaster over per-station history windows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch import nn

from weather_forecast.models.base import Model, fill_target, forecast_shell
from weather_forecast.models.deep.nn_common import seed_everything, to_tensor, train_loop
from weather_forecast.registry import MODELS
from weather_forecast.types import Forecast


class _LSTMNet(nn.Module):
    def __init__(self, n_features: int, hidden: int, n_leads: int):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_leads)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


@MODELS.register("lstm")
class LSTMForecaster(Model):
    """Deterministic multi-lead forecasts from a window of past observations.

    Input sequence per sample: ``window`` steps of (standardized target,
    hour/day-of-year harmonics); output: all lead times at once.
    """

    name = "lstm"
    output_kind = "deterministic"

    def __init__(self, task=None, window: int = 48, hidden: int = 32,
                 epochs: int = 30, lr: float = 1e-3, seed: int = 0, **kwargs):
        super().__init__(task, **kwargs)
        if window < 2:
            raise ValueError("window must be >= 2 steps")
        self.window = window
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.net_: nn.Module | None = None
        self.y_scale_: tuple[float, float] | None = None

    # sequence features: value + calendar harmonics at each step
    def _sequences(self, ds: xr.Dataset, end_indices: np.ndarray) -> np.ndarray:
        target = self.task.target
        vals = ds[target].transpose("time", "station").values  # (T, S)
        times = pd.DatetimeIndex(ds["time"].values)
        y_mean, y_std = self.y_scale_
        scaled = (vals - y_mean) / y_std
        hod = times.hour.values + times.minute.values / 60.0
        doy = times.dayofyear.values + hod / 24.0
        cal = np.stack([
            np.sin(2 * np.pi * hod / 24.0), np.cos(2 * np.pi * hod / 24.0),
            np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
        ], axis=1)  # (T, 4)
        n_stations = vals.shape[1]
        seqs = []
        for t_end in end_indices:
            window = slice(t_end - self.window + 1, t_end + 1)
            for s in range(n_stations):
                features = np.column_stack([scaled[window, s], cal[window]])
                seqs.append(features)
        return np.stack(seqs)  # (n_samples*S, window, 5)

    def fit(self, train: xr.Dataset) -> LSTMForecaster:
        target = self.task.target
        if "station" not in train[target].dims:
            raise ValueError("lstm is a station model; use grid models for (y, x) data")
        vals = train[target].transpose("time", "station").values
        self.y_scale_ = (float(vals.mean()), float(vals.std()) or 1.0)
        max_steps = self.task.steps(self.task.max_lead)
        n_time = vals.shape[0]
        ends = np.arange(self.window - 1, n_time - max_steps)
        if len(ends) < 10:
            raise ValueError("training data too short for window + max lead")

        X = self._sequences(train, ends)
        y_mean, y_std = self.y_scale_
        lead_cols = []
        for lead in self.task.lead_times:
            k = self.task.steps(lead)
            lead_cols.append(((vals[ends + k] - y_mean) / y_std).reshape(-1))
        y = np.column_stack(lead_cols)  # rows ordered (t, station) row-major

        seed_everything(self.seed)
        self.net_ = _LSTMNet(X.shape[-1], self.hidden, len(self.task.lead_times))
        mse = nn.MSELoss()

        def loss_fn(net, xb, yb):
            return mse(net(xb), yb)

        train_loop(self.net_, loss_fn,
                   torch.utils.data.TensorDataset(to_tensor(X), to_tensor(y)),
                   epochs=self.epochs, lr=self.lr, seed=self.seed, batch_size=128)
        return self

    def predict(self, history: xr.Dataset, init_times: pd.DatetimeIndex) -> Forecast:
        if self.net_ is None:
            raise RuntimeError("call fit() before predict()")
        target = self.task.target
        times = pd.DatetimeIndex(history["time"].values)
        positions = times.get_indexer(init_times)
        if (positions < 0).any() or (positions < self.window - 1).any():
            raise ValueError("history lacks a full window before some init times")
        X = self._sequences(history, positions)
        with torch.no_grad():
            out = self.net_(to_tensor(X)).numpy()
        y_mean, y_std = self.y_scale_
        vals = out * y_std + y_mean  # (n_init*S, n_leads)

        n_init, n_station = len(init_times), history.sizes["station"]
        shell = forecast_shell(self.task, init_times, history)
        values = vals.reshape(n_init, n_station, -1).transpose(0, 2, 1)
        data = fill_target(shell, target, values)
        return Forecast(data=data, kind="deterministic", task=self.task, model_name=self.name)
