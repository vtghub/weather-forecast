"""The two mandatory WeatherBench baselines: persistence and climatology.

Any model that can't beat these isn't forecasting; the evaluator's skill
scores are computed relative to climatology by default.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from weather_forecast.climatology import Climatology
from weather_forecast.models.base import Model, fill_target, forecast_shell
from weather_forecast.registry import MODELS
from weather_forecast.types import Forecast


@MODELS.register("persistence")
class PersistenceModel(Model):
    """Forecast at every lead = the observation at the init time."""

    name = "persistence"
    output_kind = "deterministic"

    def fit(self, train: xr.Dataset) -> "PersistenceModel":
        return self  # nothing to learn

    def predict(self, history: xr.Dataset, init_times: pd.DatetimeIndex) -> Forecast:
        target = self.task.target
        at_init = history[target].sel(time=init_times).rename(time="init_time")
        shell = forecast_shell(self.task, init_times, history)
        values = np.broadcast_to(
            at_init.transpose("init_time", ...).values[:, None, ...],
            shell["__dims__"].shape,
        )
        data = fill_target(shell, target, values.copy())
        return Forecast(data=data, kind="deterministic", task=self.task, model_name=self.name)


@MODELS.register("climatology")
class ClimatologyModel(Model):
    """Forecast = the (month, hour) climatology at each valid time.

    ``output="gaussian"`` (default) emits the climatological mean/std;
    ``output="ensemble"`` draws ``n_members`` Gaussian samples from them —
    useful for exercising ensemble metrics end to end.
    """

    name = "climatology"

    def __init__(self, task=None, output: str = "gaussian", n_members: int = 20,
                 seed: int = 0, **kwargs):
        super().__init__(task, **kwargs)
        if output not in ("gaussian", "ensemble"):
            raise ValueError("output must be 'gaussian' or 'ensemble'")
        self.output = output
        self.n_members = n_members
        self.seed = seed
        self.climatology_: Climatology | None = None

    @property
    def output_kind(self):  # type: ignore[override]
        return self.output

    def fit(self, train: xr.Dataset) -> "ClimatologyModel":
        self.climatology_ = Climatology.fit(train, self.task.target)
        return self

    def predict(self, history: xr.Dataset, init_times: pd.DatetimeIndex) -> Forecast:
        if self.climatology_ is None:
            raise RuntimeError("call fit() before predict()")
        target = self.task.target
        shell = forecast_shell(self.task, init_times, history)
        valid = (shell["init_time"] + shell["lead_time"]).rename("valid_time")
        mean = self.climatology_.mean_at(valid)
        std = self.climatology_.std_at(valid)
        # order dims like the shell (init_time, lead_time, *space)
        dims = shell["__dims__"].dims
        mean = mean.transpose(*[d for d in dims if d in mean.dims])
        std = std.transpose(*[d for d in dims if d in std.dims])

        if self.output == "gaussian":
            data = shell.drop_vars("__dims__")
            data[f"{target}_mean"] = (dims, mean.values)
            data[f"{target}_std"] = (dims, std.values)
            return Forecast(data=data, kind="gaussian", task=self.task, model_name=self.name)

        rng = np.random.default_rng(self.seed)
        draws = rng.normal(
            mean.values[..., None], std.values[..., None],
            size=mean.shape + (self.n_members,),
        )
        shell = forecast_shell(self.task, init_times, history,
                               extra_dim="member", extra_size=self.n_members)
        data = fill_target(shell, target, draws)
        return Forecast(data=data, kind="ensemble", task=self.task, model_name=self.name)
