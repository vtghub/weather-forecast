"""Hybrid physics + learned-correction grid model (no torch required).

The NeuralGCM pattern at toy scale: a physics core — the framework's
advection–diffusion step, with effective global parameters (u, v, kappa)
estimated from training tendencies by least squares — plus a learned
correction applied inside the autoregressive rollout. The correction is a
per-cell ridge fit of wind-parameter deltas (Δu(y,x), Δv(y,x)) against the
one-step residual: it learns exactly the structure the global-parameter core
cannot represent (spatially varying advection), which is what makes it help
at every lead instead of compounding noise. Ensembles combine perturbed
initial conditions with stochastic physics: every rollout step injects smooth
noise scaled to the fitted one-step residual, so spread keeps growing with
lead time instead of diffusing away (member 0 stays the unperturbed control).

The model works on anomalies from a per-(hour, cell) climatology, mirroring
how the synthetic generator composes its field (base + diurnal + PDE anomaly).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from weather_forecast.models.base import Model, fill_target, forecast_shell
from weather_forecast.physics.advection import laplacian, step_advection_diffusion
from weather_forecast.registry import MODELS
from weather_forecast.types import Forecast


def _central_gradients(fields: np.ndarray, dx: float) -> tuple[np.ndarray, np.ndarray]:
    ddx = (np.roll(fields, -1, axis=-1) - np.roll(fields, 1, axis=-1)) / (2 * dx)
    ddy = (np.roll(fields, -1, axis=-2) - np.roll(fields, 1, axis=-2)) / (2 * dx)
    return ddx, ddy




@MODELS.register("hybrid_physics")
class HybridPhysicsModel(Model):
    """Physics core with fitted (u, v, kappa) + ridge stencil correction."""

    name = "hybrid_physics"

    def __init__(self, task=None, correction: bool = True, alpha: float = 1.0,
                 output: str = "ensemble", n_members: int = 8,
                 perturbation: float = 0.15, seed: int = 0, **kwargs):
        super().__init__(task, **kwargs)
        if output not in ("deterministic", "ensemble"):
            raise ValueError("output must be 'deterministic' or 'ensemble'")
        self.correction = correction
        self.alpha = alpha
        self.output = output
        self.n_members = n_members
        self.perturbation = perturbation
        self.seed = seed
        self.u_: float | None = None
        self.v_: float | None = None
        self.kappa_: float | None = None
        self.du_: np.ndarray | None = None  # per-cell wind corrections (ny, nx)
        self.dv_: np.ndarray | None = None
        self.residual_std_: float = 0.0
        self.hour_clim_: np.ndarray | None = None  # (24, ny, nx)
        self.dx_: float = 1.0
        self.dt_: float = 1.0

    @property
    def output_kind(self):  # type: ignore[override]
        return self.output

    # ------------------------------------------------------------------- fit
    def _anomalies(self, ds: xr.Dataset) -> np.ndarray:
        hours = pd.DatetimeIndex(ds["time"].values).hour.values
        return ds[self.task.target].values - self.hour_clim_[hours]

    def fit(self, train: xr.Dataset) -> "HybridPhysicsModel":
        target = self.task.target
        if not {"y", "x"} <= set(train[target].dims):
            raise ValueError("hybrid_physics is a grid model; needs (time, y, x) data")
        self.dx_ = float(train.attrs.get("dx", 1.0))
        self.dt_ = float(pd.Timedelta(self.task.freq) / pd.Timedelta("1h"))

        # per-(hour, cell) climatology separates the diurnal cycle from dynamics
        hours = pd.DatetimeIndex(train["time"].values).hour.values
        vals = train[target].values
        self.hour_clim_ = np.stack([vals[hours == h].mean(axis=0) for h in range(24)])

        anom = self._anomalies(train)

        # effective PDE parameters from the tendency budget:
        #   (T_{t+1}-T_t)/dt ≈ -u dT/dx - v dT/dy + kappa lap(T)
        now, nxt = anom[:-1], anom[1:]
        tendency = ((nxt - now) / self.dt_).reshape(-1)
        ddx, ddy = _central_gradients(now, self.dx_)
        lap = laplacian(now, self.dx_)
        design = np.stack([-ddx.reshape(-1), -ddy.reshape(-1), lap.reshape(-1)], axis=1)
        params, *_ = np.linalg.lstsq(design, tendency, rcond=None)
        self.u_, self.v_ = float(params[0]), float(params[1])
        self.kappa_ = float(max(params[2], 1e-6))  # diffusion must not be negative

        if self.correction:
            # Per-cell wind deltas: residual_t ≈ dt * (-Δu ddx - Δv ddy) of the
            # stepped state. A vectorized 2x2 ridge solve per grid cell.
            stepped = np.stack([self._physics_step(f) for f in now])
            residual = (nxt - stepped) / self.dt_
            gx, gy = _central_gradients(stepped, self.dx_)
            f1, f2 = -gx, -gy
            a11 = (f1 * f1).sum(axis=0) + self.alpha
            a12 = (f1 * f2).sum(axis=0)
            a22 = (f2 * f2).sum(axis=0) + self.alpha
            b1 = (f1 * residual).sum(axis=0)
            b2 = (f2 * residual).sum(axis=0)
            det = a11 * a22 - a12 * a12
            self.du_ = (a22 * b1 - a12 * b2) / det
            self.dv_ = (a11 * b2 - a12 * b1) / det

        # one-step residual scale after correction -> stochastic-physics amplitude
        final = np.stack([self._step(f) for f in now])
        self.residual_std_ = float((nxt - final).std())
        return self

    # --------------------------------------------------------------- predict
    def _physics_step(self, anom: np.ndarray) -> np.ndarray:
        return step_advection_diffusion(
            anom,
            np.asarray(self.u_), np.asarray(self.v_),
            self.kappa_, self.dx_, self.dt_,
        )

    def _step(self, anom: np.ndarray) -> np.ndarray:
        stepped = self._physics_step(anom)
        if self.correction and self.du_ is not None:
            gx, gy = _central_gradients(stepped, self.dx_)
            stepped = stepped + self.dt_ * (-self.du_ * gx - self.dv_ * gy)
        return stepped

    def _smooth_noise(self, rng: np.random.Generator, shape: tuple[int, ...],
                      amplitude: float) -> np.ndarray:
        noise = rng.normal(0, 1.0, size=shape)
        for _ in range(4):  # a few diffusion sweeps -> spatially smooth perturbations
            noise = noise + 0.5 * laplacian(noise, 1.0)
        return amplitude * noise / (noise.std() + 1e-12)

    def predict(self, history: xr.Dataset, init_times: pd.DatetimeIndex) -> Forecast:
        if self.hour_clim_ is None:
            raise RuntimeError("call fit() before predict()")
        target = self.task.target
        hours_all = pd.DatetimeIndex(history["time"].values)
        missing = init_times.difference(hours_all)
        if len(missing):
            raise ValueError(f"init times missing from history: {list(missing[:3])}")

        at_init = history[target].sel(time=init_times).values  # (n_init, ny, nx)
        init_hours = init_times.hour.values
        anom0 = at_init - self.hour_clim_[init_hours]

        ensemble = self.output == "ensemble"
        n_mem = self.n_members if ensemble else 1
        rng = np.random.default_rng(self.seed)
        state = np.repeat(anom0[:, None, :, :], n_mem, axis=1)  # (init, member, ny, nx)
        if ensemble:
            state = state + self._smooth_noise(rng, state.shape, self.perturbation)
            state[:, 0] = anom0  # keep the control member unperturbed

        lead_steps = {self.task.steps(lt): j for j, lt in enumerate(self.task.lead_times)}
        n_steps = max(lead_steps)
        out = np.empty(state.shape[:2] + (len(self.task.lead_times),) + state.shape[2:])
        step_h = self.dt_
        # Stochastic physics as an AR(1)-in-time smooth forcing (decorrelation
        # ~1 day, like real forcing errors): temporally coherent kicks make
        # ensemble spread grow with lead time; white-in-time kicks would be
        # dissipated by diffusion as fast as they are injected.
        rho = float(np.exp(-step_h / 24.0))
        forcing = np.zeros_like(state)
        for step in range(1, n_steps + 1):
            state = self._step(state)
            if ensemble and self.residual_std_ > 0:
                innovation = self._smooth_noise(rng, state.shape, 1.0)
                forcing = rho * forcing + np.sqrt(1 - rho**2) * innovation
                kick = self.residual_std_ * forcing
                kick[:, 0] = 0.0  # control member stays deterministic
                state = state + kick
            if step in lead_steps:
                j = lead_steps[step]
                valid_hours = ((init_hours + step * step_h) % 24).astype(int)
                out[:, :, j] = state + self.hour_clim_[valid_hours][:, None, :, :]

        if ensemble:
            shell = forecast_shell(self.task, init_times, history,
                                   extra_dim="member", extra_size=n_mem)
            values = out.transpose(0, 2, 3, 4, 1)  # (init, lead, y, x, member)
            data = fill_target(shell, target, values)
            return Forecast(data=data, kind="ensemble", task=self.task, model_name=self.name)
        shell = forecast_shell(self.task, init_times, history)
        data = fill_target(shell, target, out[:, 0])
        return Forecast(data=data, kind="deterministic", task=self.task, model_name=self.name)
