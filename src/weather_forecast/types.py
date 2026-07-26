"""Core types and data conventions.

Dataset conventions (enforced by :func:`validate_dataset`):

- The canonical container everywhere is :class:`xarray.Dataset`.
- Station data has dims ``("time", "station")`` with ``lat``/``lon`` coords on
  the ``station`` dim. Grid data has dims ``("time", "y", "x")``.
- Forecast data is indexed by ``init_time`` and ``lead_time`` (a timedelta
  coord); the verifying time is always ``valid_time = init_time + lead_time``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr

ForecastKind = Literal["deterministic", "gaussian", "quantile", "ensemble"]

#: Dims a forecast dataset may carry beyond (init_time, lead_time, space...).
KIND_DIMS: dict[str, str | None] = {
    "deterministic": None,
    "gaussian": None,  # encoded as <target>_mean / <target>_std variables
    "quantile": "quantile",
    "ensemble": "member",
}


class DataConventionError(ValueError):
    """Raised when a dataset violates the framework's dim/coord conventions."""


def validate_dataset(ds: xr.Dataset) -> Literal["station", "grid"]:
    """Check observational data conventions; return the layout kind."""
    if "time" not in ds.dims:
        raise DataConventionError(f"expected a 'time' dim, got dims {tuple(ds.dims)}")
    if "station" in ds.dims:
        return "station"
    if "y" in ds.dims and "x" in ds.dims:
        return "grid"
    raise DataConventionError(
        f"expected ('time','station') or ('time','y','x') dims, got {tuple(ds.dims)}"
    )


@dataclass(frozen=True)
class ForecastTask:
    """What to forecast: the target variable, at which lead times, from what inputs."""

    target: str = "t2m"
    lead_times: tuple[pd.Timedelta, ...] = field(
        default_factory=lambda: tuple(pd.timedelta_range("1h", "24h", freq="1h"))
    )
    freq: str = "1h"
    covariates: tuple[str, ...] = ()

    def __post_init__(self):
        lead_times = tuple(pd.Timedelta(lt) for lt in self.lead_times)
        if not lead_times:
            raise ValueError("lead_times must be non-empty")
        if any(lt <= pd.Timedelta(0) for lt in lead_times):
            raise ValueError("lead_times must be positive")
        object.__setattr__(self, "lead_times", lead_times)

    @property
    def max_lead(self) -> pd.Timedelta:
        return max(self.lead_times)

    def steps(self, lead: pd.Timedelta) -> int:
        """Number of base-frequency steps to reach `lead` (must divide evenly)."""
        step = pd.Timedelta(self.freq)
        n, rem = divmod(lead, step)
        if rem != pd.Timedelta(0):
            raise ValueError(f"lead {lead} is not a multiple of freq {self.freq}")
        return int(n)


@dataclass
class Forecast:
    """A set of forecasts of one variable, of any output kind.

    ``data`` dims: ``(init_time, lead_time, ...space)`` plus, per kind:

    - ``deterministic``: variable named after the target.
    - ``gaussian``: variables ``<target>_mean`` and ``<target>_std``.
    - ``quantile``: target variable with an extra ``quantile`` dim/coord.
    - ``ensemble``: target variable with an extra ``member`` dim.
    """

    data: xr.Dataset
    kind: ForecastKind
    task: ForecastTask
    model_name: str = "unknown"

    def __post_init__(self):
        for dim in ("init_time", "lead_time"):
            if dim not in self.data.dims:
                raise DataConventionError(f"forecast data missing dim {dim!r}")
        target = self.task.target
        if self.kind == "gaussian":
            missing = {f"{target}_mean", f"{target}_std"} - set(self.data.data_vars)
            if missing:
                raise DataConventionError(f"gaussian forecast missing variables {missing}")
        else:
            if target not in self.data.data_vars:
                raise DataConventionError(f"forecast missing target variable {target!r}")
            extra_dim = KIND_DIMS[self.kind]
            if extra_dim is not None and extra_dim not in self.data[target].dims:
                raise DataConventionError(f"{self.kind} forecast missing dim {extra_dim!r}")

    def mean(self) -> xr.DataArray:
        """Central (point) forecast, whatever the kind."""
        target = self.task.target
        if self.kind == "deterministic":
            return self.data[target]
        if self.kind == "gaussian":
            return self.data[f"{target}_mean"]
        if self.kind == "ensemble":
            return self.data[target].mean("member")
        # quantile: median if present, else mean over quantiles as a fallback
        da = self.data[target]
        qs = da["quantile"].values
        if 0.5 in qs:
            return da.sel(quantile=0.5, drop=True)
        return da.mean("quantile")

    def quantile(self, q: float) -> xr.DataArray:
        """Forecast at quantile ``q`` (0 < q < 1)."""
        target = self.task.target
        if self.kind == "deterministic":
            return self.data[target]
        if self.kind == "gaussian":
            from weather_forecast.metrics._math import norm_ppf

            return self.data[f"{target}_mean"] + self.data[f"{target}_std"] * norm_ppf(q)
        if self.kind == "ensemble":
            return self.data[target].quantile(q, dim="member").drop_vars("quantile")
        da = self.data[target]
        if q in da["quantile"].values:
            return da.sel(quantile=q, drop=True)
        return da.interp(quantile=q).drop_vars("quantile")

    def valid_times(self) -> xr.DataArray:
        """``valid_time[init_time, lead_time] = init_time + lead_time``."""
        init = self.data["init_time"]
        lead = self.data["lead_time"]
        return (init + lead).rename("valid_time")

    def spread(self) -> xr.DataArray:
        """Ensemble/gaussian spread (std); zero for deterministic forecasts."""
        target = self.task.target
        if self.kind == "ensemble":
            return self.data[target].std("member", ddof=1)
        if self.kind == "gaussian":
            return self.data[f"{target}_std"]
        return xr.zeros_like(self.mean())

    @property
    def n_members(self) -> int | None:
        if self.kind == "ensemble":
            return int(self.data.sizes["member"])
        return None


def align_truth(forecast: Forecast, truth: xr.Dataset) -> xr.DataArray:
    """Observed target values arranged on the forecast's (init_time, lead_time) grid.

    Verifying observations are looked up at ``valid_time = init_time + lead_time``;
    (init, lead) pairs whose valid time is missing from ``truth`` come back NaN.
    """
    target = forecast.task.target
    obs = truth[target]
    valid = forecast.valid_times()
    flat = valid.values.reshape(-1)
    # reindex (not sel) so missing valid times yield NaN instead of KeyError
    picked = obs.reindex(time=pd.DatetimeIndex(np.unique(flat))).sel(time=flat)
    picked = picked.rename(time="sample").drop_vars("sample", errors="ignore")
    midx = pd.MultiIndex.from_product(
        [valid["init_time"].values, valid["lead_time"].values],
        names=("init_time", "lead_time"),
    )
    stacked = picked.assign_coords(xr.Coordinates.from_pandas_multiindex(midx, "sample"))
    return stacked.unstack("sample").transpose("init_time", "lead_time", ...)
