"""Physics-informed CNN grid forecaster (PINN-style soft constraint).

A small CNN maps the last ``k`` anomaly fields to the next one and is rolled
out autoregressively. The training loss is

    MSE(pred, truth) + lambda_phys * mean(residual(pred, last)^2)

where the residual is the framework's advection–diffusion PDE evaluated with
differentiable torch finite-difference ops (periodic boundaries via
``torch.roll`` — the exact torch mirror of ``physics/advection.py``), and the
effective (u, v, kappa) are estimated from training tendencies exactly like
the hybrid model does. With ``lambda_phys=0`` this is a plain data-driven
CNN; the test suite asserts the soft constraint measurably reduces the
physics residual of held-out rollouts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch import nn

from weather_forecast.models.base import Model, fill_target, forecast_shell, hourly_climatology
from weather_forecast.models.deep.nn_common import seed_everything, to_tensor, train_loop
from weather_forecast.physics.advection import laplacian
from weather_forecast.registry import MODELS
from weather_forecast.types import Forecast


# ---- differentiable torch mirrors of physics/advection.py ------------------
def laplacian_t(field: torch.Tensor, dx: float) -> torch.Tensor:
    return (
        torch.roll(field, 1, dims=-1) + torch.roll(field, -1, dims=-1)
        + torch.roll(field, 1, dims=-2) + torch.roll(field, -1, dims=-2)
        - 4.0 * field
    ) / (dx * dx)


def advect_t(field: torch.Tensor, u: float, v: float, dx: float) -> torch.Tensor:
    ddx_back = (field - torch.roll(field, 1, dims=-1)) / dx
    ddx_fwd = (torch.roll(field, -1, dims=-1) - field) / dx
    ddy_back = (field - torch.roll(field, 1, dims=-2)) / dx
    ddy_fwd = (torch.roll(field, -1, dims=-2) - field) / dx
    dtdx = ddx_back if u > 0 else ddx_fwd
    dtdy = ddy_back if v > 0 else ddy_fwd
    return u * dtdx + v * dtdy


def pde_residual_t(pred: torch.Tensor, last: torch.Tensor,
                   u: float, v: float, kappa: float, dx: float, dt: float) -> torch.Tensor:
    return (pred - last) / dt + advect_t(last, u, v, dx) - kappa * laplacian_t(last, dx)


class _CNN(nn.Module):
    def __init__(self, k: int, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(k, channels, 3, padding=1, padding_mode="circular"),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, padding_mode="circular"),
            nn.ReLU(),
            nn.Conv2d(channels, 1, 3, padding=1, padding_mode="circular"),
        )

    def forward(self, x):  # x: (batch, k, ny, nx) -> next-anomaly delta
        return x[:, -1:] + self.net(x)  # residual connection off the last field


@MODELS.register("grid_pinn")
class GridPINNModel(Model):
    """CNN one-step model + PDE-residual soft constraint, autoregressive rollout."""

    name = "grid_pinn"
    output_kind = "deterministic"

    def __init__(self, task=None, k: int = 3, channels: int = 16,
                 lambda_phys: float = 1.0, epochs: int = 25, lr: float = 2e-3,
                 seed: int = 0, **kwargs):
        super().__init__(task, **kwargs)
        if k < 1:
            raise ValueError("k (input history length) must be >= 1")
        if lambda_phys < 0:
            raise ValueError("lambda_phys must be >= 0")
        self.k = k
        self.channels = channels
        self.lambda_phys = lambda_phys
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.net_: nn.Module | None = None
        self.hour_clim_: np.ndarray | None = None
        self.u_: float | None = None
        self.v_: float | None = None
        self.kappa_: float | None = None
        self.dx_: float = 1.0
        self.dt_: float = 1.0
        self.anom_scale_: float = 1.0

    def _anomalies(self, ds: xr.Dataset) -> np.ndarray:
        hours = pd.DatetimeIndex(ds["time"].values).hour.values
        return ds[self.task.target].values - self.hour_clim_[hours]

    def _estimate_params(self, anom: np.ndarray) -> None:
        now, nxt = anom[:-1], anom[1:]
        tendency = ((nxt - now) / self.dt_).reshape(-1)
        ddx = (np.roll(now, -1, axis=-1) - np.roll(now, 1, axis=-1)) / (2 * self.dx_)
        ddy = (np.roll(now, -1, axis=-2) - np.roll(now, 1, axis=-2)) / (2 * self.dx_)
        lap = laplacian(now, self.dx_)
        design = np.stack([-ddx.reshape(-1), -ddy.reshape(-1), lap.reshape(-1)], axis=1)
        params, *_ = np.linalg.lstsq(design, tendency, rcond=None)
        self.u_, self.v_ = float(params[0]), float(params[1])
        self.kappa_ = float(max(params[2], 1e-6))

    def fit(self, train: xr.Dataset) -> GridPINNModel:
        target = self.task.target
        if not {"y", "x"} <= set(train[target].dims):
            raise ValueError("grid_pinn is a grid model; needs (time, y, x) data")
        self.dx_ = float(train.attrs.get("dx", 1.0))
        self.dt_ = float(pd.Timedelta(self.task.freq) / pd.Timedelta("1h"))
        self.hour_clim_ = hourly_climatology(train, target)
        anom = self._anomalies(train)
        self._estimate_params(anom)
        self.anom_scale_ = float(anom.std()) or 1.0
        scaled = anom / self.anom_scale_

        # one-step samples: (k past fields) -> next field
        n = scaled.shape[0]
        idx = np.arange(self.k, n)
        X = np.stack([scaled[i - self.k:i] for i in idx])  # (samples, k, ny, nx)
        y = scaled[idx][:, None]                            # (samples, 1, ny, nx)

        seed_everything(self.seed)
        self.net_ = _CNN(self.k, self.channels)
        mse = nn.MSELoss()
        # PDE parameters in scaled units: dividing T by a constant leaves u, v,
        # kappa unchanged, so only dt/dx matter — pass them through as-is.
        u, v, kappa, dx, dt = self.u_, self.v_, self.kappa_, self.dx_, self.dt_
        lam = self.lambda_phys

        def loss_fn(net, xb, yb):
            pred = net(xb)
            loss = mse(pred, yb)
            if lam > 0:
                res = pde_residual_t(pred[:, 0], xb[:, -1], u, v, kappa, dx, dt)
                loss = loss + lam * (res**2).mean()
            return loss

        train_loop(self.net_, loss_fn,
                   torch.utils.data.TensorDataset(to_tensor(X), to_tensor(y)),
                   epochs=self.epochs, lr=self.lr, seed=self.seed, batch_size=64)
        return self

    def predict(self, history: xr.Dataset, init_times: pd.DatetimeIndex) -> Forecast:
        if self.net_ is None:
            raise RuntimeError("call fit() before predict()")
        target = self.task.target
        times = pd.DatetimeIndex(history["time"].values)
        positions = times.get_indexer(init_times)
        if (positions < 0).any() or (positions < self.k - 1).any():
            raise ValueError("history lacks k prior fields before some init times")

        anom = self._anomalies(history) / self.anom_scale_
        state = np.stack([anom[p - self.k + 1: p + 1] for p in positions])  # (init, k, ny, nx)
        state_t = to_tensor(state)
        init_hours = init_times.hour.values

        lead_steps = {self.task.steps(lt): j for j, lt in enumerate(self.task.lead_times)}
        n_steps = max(lead_steps)
        out = np.empty((len(init_times), len(self.task.lead_times)) + anom.shape[1:])
        with torch.no_grad():
            for step in range(1, n_steps + 1):
                nxt = self.net_(state_t)  # (init, 1, ny, nx)
                state_t = torch.cat([state_t[:, 1:], nxt], dim=1)
                if step in lead_steps:
                    j = lead_steps[step]
                    valid_hours = ((init_hours + step * self.dt_) % 24).astype(int)
                    fields = nxt[:, 0].numpy() * self.anom_scale_
                    out[:, j] = fields + self.hour_clim_[valid_hours]

        shell = forecast_shell(self.task, init_times, history)
        data = fill_target(shell, target, out)
        return Forecast(data=data, kind="deterministic", task=self.task, model_name=self.name)

    def rollout_residual(self, history: xr.Dataset, init_times: pd.DatetimeIndex) -> float:
        """Mean squared PDE residual of this model's own rollout (diagnostic;
        used to verify the physics constraint actually constrains)."""
        fc = self.predict(history, init_times)
        fields = fc.data[self.task.target].values  # (init, lead, ny, nx)
        hours = ((init_times.hour.values[:, None]
                  + np.arange(1, fields.shape[1] + 1)[None, :] * self.dt_) % 24).astype(int)
        anoms = fields - self.hour_clim_[hours]
        total, count = 0.0, 0
        for i in range(fields.shape[0]):
            seq = anoms[i]
            res = ((seq[1:] - seq[:-1]) / self.dt_
                   + advect_t(to_tensor(seq[:-1]), self.u_, self.v_, self.dx_).numpy()
                   - self.kappa_ * laplacian(seq[:-1], self.dx_))
            total += float((res**2).sum())
            count += res.size
        return total / count
