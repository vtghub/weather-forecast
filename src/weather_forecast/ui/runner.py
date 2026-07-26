"""Turn a JSON-shaped request into a forecast run, and the result into JSON.

Reuses the exact same objects the CLI does — ``ExperimentConfig``,
``Experiment``, ``Evaluator`` — so the dashboard is a thin view over the
library, not a parallel code path. The only UI-specific work here is
reducing a run down to one plottable time series (a chosen station, or the
domain mean for grid data) and making everything JSON-safe (NaN -> null,
numpy/pandas scalars -> native types).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from weather_forecast.compat import has_lightgbm, has_torch
from weather_forecast.config import ExperimentConfig
from weather_forecast.pipeline import Experiment, ExperimentRun
from weather_forecast.registry import DATA_SOURCES, METRICS, MODELS
from weather_forecast.types import Forecast, validate_dataset

DEFAULT_HISTORY_POINTS = 72


class RunError(ValueError):
    """A request that reached the framework but couldn't be satisfied
    (bad plugin name, too little data, etc.) — reported as a 400, not a 500."""


def list_plugins() -> dict[str, Any]:
    return {
        "data_sources": DATA_SOURCES.available(),
        "models": MODELS.available(),
        "metrics": METRICS.available(),
        "extras": {"deep": has_torch(), "boosting": has_lightgbm()},
    }


def _clean(value: Any) -> Any:
    """Recursively make a value JSON-safe: NaN/Inf -> None, numpy -> native."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _series(da: xr.DataArray) -> list:
    return _clean(np.asarray(da.values).reshape(-1).tolist())


def _reduce_space(da: xr.DataArray, layout: str, station: str | None) -> xr.DataArray:
    if layout == "station":
        return da.sel(station=station)
    return da.mean([d for d in ("y", "x") if d in da.dims])


def _band(forecast: Forecast) -> tuple[float | None, float | None]:
    """Names of the two quantile/std-based bounds to draw around the mean,
    or (None, None) for a forecast kind with no useful spread."""
    if forecast.kind in ("gaussian", "ensemble"):
        return 0.05, 0.95
    if forecast.kind == "quantile":
        qs = forecast.data[forecast.task.target]["quantile"].values
        return float(qs.min()), float(qs.max())
    return None, None


def _chart_payload(run: ExperimentRun, target: str, station: str | None,
                   init_time: pd.Timestamp | None) -> dict[str, Any]:
    layout = validate_dataset(run.dataset)
    stations = list(run.dataset["station"].values) if layout == "station" else None
    if layout == "station" and station is None:
        station = stations[0]

    available_inits = pd.DatetimeIndex(run.init_times)
    chosen = pd.Timestamp(init_time) if init_time is not None else available_inits[-1]
    if chosen not in available_inits:
        raise RunError(f"init_time {chosen} was not one of this run's forecast issue times")

    full_series = _reduce_space(run.dataset[target], layout, station)
    pos = int(np.searchsorted(run.dataset["time"].values, np.datetime64(chosen)))
    start = max(0, pos - DEFAULT_HISTORY_POINTS)
    history = full_series.isel(time=slice(start, pos + 1))

    lead_hours = [lt / pd.Timedelta("1h") for lt in run.forecasts[next(iter(run.forecasts))].task.lead_times]
    valid_times = [chosen + lt for lt in run.forecasts[next(iter(run.forecasts))].task.lead_times]
    observed_future = []
    for vt in valid_times:
        matches = full_series.where(full_series["time"] == np.datetime64(vt), drop=True)
        observed_future.append(float(matches.values[0]) if matches.sizes.get("time", 0) else None)

    forecasts_out = {}
    for label, forecast in run.forecasts.items():
        mean = _reduce_space(forecast.mean(), layout, station).sel(init_time=chosen)
        lo_q, hi_q = _band(forecast)
        lo = hi = None
        if lo_q is not None:
            lo = _reduce_space(forecast.quantile(lo_q), layout, station).sel(init_time=chosen)
            hi = _reduce_space(forecast.quantile(hi_q), layout, station).sel(init_time=chosen)
        forecasts_out[label] = {
            "mean": _series(mean),
            "lo": _series(lo) if lo is not None else None,
            "hi": _series(hi) if hi is not None else None,
            "kind": forecast.kind,
        }

    return _clean({
        "target": target,
        "layout": layout,
        "station": station,
        "stations": stations,
        "init_time": chosen.isoformat(),
        "available_init_times": [t.isoformat() for t in available_inits],
        "history": {
            "times": [pd.Timestamp(t).isoformat() for t in history["time"].values],
            "values": _series(history),
        },
        "lead_hours": lead_hours,
        "observed_future": observed_future,
        "forecasts": forecasts_out,
    })


def _tables(run: ExperimentRun, metrics: list[str]) -> dict[str, Any]:
    from weather_forecast.evaluation import Evaluator

    evaluator = Evaluator(metrics=metrics, climatology=run.climatology)
    report = evaluator.evaluate(run.forecasts, run.test)
    frame = report.to_frame()
    lead_hours = sorted(frame["lead_time"].unique() / pd.Timedelta("1h"))

    tables = {}
    for metric in frame["metric"].unique():
        table = report.table(metric)
        tables[metric] = {model: _clean(row.tolist()) for model, row in table.iterrows()}

    skill = None
    if "rmse" in tables and "climatology" in tables["rmse"]:
        try:
            skill_table = report.skill("rmse", reference="climatology")
            skill = {model: _clean(row.tolist()) for model, row in skill_table.iterrows()}
        except KeyError:
            skill = None

    return {"lead_hours": lead_hours, "tables": tables, "skill": skill}


def run_experiment(payload: dict[str, Any]) -> dict[str, Any]:
    """The full request handler for POST /api/run: config -> run -> JSON."""
    try:
        config = ExperimentConfig.from_dict(payload)
    except (KeyError, ValueError) as exc:
        raise RunError(str(exc)) from exc

    try:
        run = Experiment(config).build()
    except Exception as exc:  # plugin/data errors surface as a 400, not a 500
        raise RunError(str(exc)) from exc

    if not run.forecasts:
        raise RunError("no models produced a forecast")

    station = payload.get("station")
    init_time = payload.get("init_time")
    chart = _chart_payload(run, config.task.target, station, init_time)
    tables = _tables(run, config.metrics)
    return {
        "target": config.task.target,
        "models": list(run.forecasts),
        "chart": chart,
        **tables,
    }
