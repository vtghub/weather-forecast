"""Model plugin interface and forecast-construction helpers."""

from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import xarray as xr

from weather_forecast.types import Forecast, ForecastKind, ForecastTask


class Model(ABC):
    """A forecast model. Register implementations with ``@MODELS.register("name")``.

    The contract: ``fit(train)`` learns whatever the model needs;
    ``predict(history, init_times)`` issues forecasts from each init time,
    where ``history`` contains observations up to (at least) each init time —
    models must only look backward from each init.
    """

    name: ClassVar[str] = "abstract"
    output_kind: ClassVar[ForecastKind] = "deterministic"

    def __init__(self, task: ForecastTask | None = None, **_):
        self.task = task or ForecastTask()

    @abstractmethod
    def fit(self, train: xr.Dataset) -> Model: ...

    @abstractmethod
    def predict(self, history: xr.Dataset, init_times: pd.DatetimeIndex) -> Forecast: ...

    def save(self, path: str | Path) -> None:
        Path(path).write_bytes(pickle.dumps(self))

    @classmethod
    def load(cls, path: str | Path) -> Model:
        model = pickle.loads(Path(path).read_bytes())
        if not isinstance(model, cls):
            raise TypeError(f"{path} holds a {type(model).__name__}, not a {cls.__name__}")
        return model


def space_dims(ds: xr.Dataset, target: str) -> tuple[str, ...]:
    return tuple(d for d in ds[target].dims if d != "time")


def hourly_climatology(ds: xr.Dataset, target: str) -> np.ndarray:
    """Per-(hour-of-day, cell) mean, shape (24, *space) — separates the diurnal
    cycle from the dynamics for anomaly-space grid models."""
    hours = pd.DatetimeIndex(ds["time"].values).hour.values
    vals = ds[target].values
    return np.stack([vals[hours == h].mean(axis=0) for h in range(24)])


def forecast_shell(
    task: ForecastTask,
    init_times: pd.DatetimeIndex,
    template: xr.Dataset,
    extra_dim: str | None = None,
    extra_size: int = 0,
) -> xr.Dataset:
    """An empty forecast dataset with conventional dims and space coords copied
    from ``template`` (an observational dataset containing the target)."""
    target = task.target
    sdims = space_dims(template, target)
    lead = pd.TimedeltaIndex(task.lead_times)
    coords: dict = {"init_time": init_times, "lead_time": lead}
    for d in sdims:
        if d in template.coords:
            coords[d] = template[d]
    for name, coord in template.coords.items():
        if name not in coords and set(coord.dims) <= set(sdims):
            coords[name] = coord  # carries lat/lon riding on the station dim
    dims: tuple[str, ...] = ("init_time", "lead_time", *sdims)
    shape = [len(init_times), len(lead)] + [template.sizes[d] for d in sdims]
    if extra_dim is not None:
        dims = dims + (extra_dim,)
        shape.append(extra_size)
        coords[extra_dim] = np.arange(extra_size)
    shell = xr.Dataset(coords=coords)
    shell["__dims__"] = (dims, np.full(shape, np.nan))
    return shell


def fill_target(shell: xr.Dataset, name: str, values: np.ndarray) -> xr.Dataset:
    """Replace the placeholder variable with ``name`` holding ``values``."""
    dims = shell["__dims__"].dims
    out = shell.drop_vars("__dims__")
    out[name] = (dims, values)
    return out
