"""Deterministic verification metrics (applied to any forecast's central value).

Every metric has the same signature and returns one value per ``lead_time``,
averaged over init times and space — the WeatherBench 2 reporting convention.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from weather_forecast.climatology import Climatology
from weather_forecast.registry import METRICS
from weather_forecast.types import Forecast, align_truth


def reduce_dims(da: xr.DataArray) -> list[str]:
    return [d for d in da.dims if d != "lead_time"]


def prepare(forecast: Forecast, truth: xr.Dataset) -> tuple[xr.DataArray, xr.DataArray]:
    """(central forecast, aligned observations), both (init_time, lead_time, ...)."""
    return forecast.mean(), align_truth(forecast, truth)


@METRICS.register("rmse")
def rmse(forecast: Forecast, truth: xr.Dataset, **_) -> xr.DataArray:
    f, o = prepare(forecast, truth)
    err2 = (f - o) ** 2
    return np.sqrt(err2.mean(reduce_dims(err2), skipna=True)).rename("rmse")


@METRICS.register("mae")
def mae(forecast: Forecast, truth: xr.Dataset, **_) -> xr.DataArray:
    f, o = prepare(forecast, truth)
    err = abs(f - o)
    return err.mean(reduce_dims(err), skipna=True).rename("mae")


@METRICS.register("bias")
def bias(forecast: Forecast, truth: xr.Dataset, **_) -> xr.DataArray:
    f, o = prepare(forecast, truth)
    err = f - o
    return err.mean(reduce_dims(err), skipna=True).rename("bias")


@METRICS.register("acc")
def acc(forecast: Forecast, truth: xr.Dataset, *,
        climatology: Climatology | None = None, **_) -> xr.DataArray:
    """Anomaly correlation coefficient vs. a fitted climatology.

    Anomalies are deviations from the climatological mean at each valid time;
    correlating them (rather than raw values) stops the seasonal/diurnal cycle
    from flattering a forecast that only knows the calendar.
    """
    if climatology is None:
        raise ValueError("acc requires a fitted climatology (fit it on training data)")
    f, o = prepare(forecast, truth)
    clim = climatology.mean_at(forecast.valid_times())
    fa = f - clim
    oa = o - clim
    fa = fa.where(o.notnull())
    dims = reduce_dims(fa)
    num = (fa * oa).sum(dims, skipna=True)
    den = np.sqrt((fa**2).sum(dims, skipna=True) * (oa**2).sum(dims, skipna=True))
    return (num / den.where(den > 0)).rename("acc")
