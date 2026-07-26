"""File IO: forecasts and observational datasets on disk.

Forecast files: ``.nc`` (NetCDF via the ``[io]`` extra's h5netcdf engine — the
interchange format) or ``.pkl`` (stdlib pickle — zero-dependency fallback,
Python-only). The forecast's kind/task/model_name ride along in attrs for
NetCDF so a file is self-describing.

Observation files: ``.nc``, or the long-format ``.csv`` written by
``weather-forecast generate`` (columns ``time, station, lat, lon, <vars>`` or
``time, y, x, <vars>``).
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd
import xarray as xr

from weather_forecast.compat import has_module
from weather_forecast.types import Forecast, ForecastTask

_ATTR_PREFIX = "weather_forecast_"


def _require_engine() -> None:
    if not has_module("h5netcdf"):
        from weather_forecast.compat import MissingDependencyError

        raise MissingDependencyError("h5netcdf", extra="io")


# ------------------------------------------------------------------ forecasts
def save_forecast(forecast: Forecast, path: str | Path) -> Path:
    """Write a forecast to ``.nc`` (self-describing NetCDF) or ``.pkl``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".pkl":
        path.write_bytes(pickle.dumps(forecast))
        return path
    if path.suffix != ".nc":
        raise ValueError(f"unsupported forecast format {path.suffix!r} (use .nc or .pkl)")
    _require_engine()
    data = forecast.data.copy()
    task = forecast.task
    data.attrs[f"{_ATTR_PREFIX}kind"] = forecast.kind
    data.attrs[f"{_ATTR_PREFIX}model_name"] = forecast.model_name
    data.attrs[f"{_ATTR_PREFIX}task"] = json.dumps(
        {
            "target": task.target,
            "lead_hours": [lt / pd.Timedelta("1h") for lt in task.lead_times],
            "freq": task.freq,
            "covariates": list(task.covariates),
        }
    )
    data.to_netcdf(path, engine="h5netcdf")
    return path


def load_forecast(path: str | Path) -> Forecast:
    path = Path(path)
    if path.suffix == ".pkl":
        forecast = pickle.loads(path.read_bytes())
        if not isinstance(forecast, Forecast):
            raise TypeError(f"{path} does not hold a Forecast (got {type(forecast).__name__})")
        return forecast
    if path.suffix != ".nc":
        raise ValueError(f"unsupported forecast format {path.suffix!r} (use .nc or .pkl)")
    _require_engine()
    data = xr.load_dataset(path, engine="h5netcdf")
    try:
        kind = data.attrs.pop(f"{_ATTR_PREFIX}kind")
        model_name = data.attrs.pop(f"{_ATTR_PREFIX}model_name")
        task_raw = json.loads(data.attrs.pop(f"{_ATTR_PREFIX}task"))
    except KeyError as exc:
        raise ValueError(f"{path} is not a weather-forecast forecast file") from exc
    task = ForecastTask(
        target=task_raw["target"],
        lead_times=tuple(pd.Timedelta(hours=h) for h in task_raw["lead_hours"]),
        freq=task_raw["freq"],
        covariates=tuple(task_raw["covariates"]),
    )
    return Forecast(data=data, kind=kind, task=task, model_name=model_name)


def default_forecast_suffix() -> str:
    """.nc when the engine is available, else the pickle fallback."""
    return ".nc" if has_module("h5netcdf") else ".pkl"


# --------------------------------------------------------------- observations
def load_dataset(path: str | Path) -> xr.Dataset:
    """Load an observations file: ``.nc``, or generate's long-format ``.csv``."""
    path = Path(path)
    if path.suffix == ".nc":
        _require_engine()
        return xr.load_dataset(path, engine="h5netcdf")
    if path.suffix != ".csv":
        raise ValueError(f"unsupported dataset format {path.suffix!r} (use .csv or .nc)")
    frame = pd.read_csv(path)
    if "time" not in frame.columns:
        raise ValueError(f"{path} has no 'time' column")
    # explicit mixed-format parse: pandas' to_csv date formatting is chunked,
    # so a file can legitimately contain both '2023-01-03' and
    # '2023-01-03 00:00:00' — parse_dates= silently gives up on that mix
    frame["time"] = pd.to_datetime(frame["time"], format="mixed")
    if "station" in frame.columns:
        index_cols = ["time", "station"]
    elif {"y", "x"} <= set(frame.columns):
        index_cols = ["time", "y", "x"]
    else:
        raise ValueError(f"{path} has neither 'station' nor 'y'/'x' columns")
    coord_cols = [c for c in ("lat", "lon") if c in frame.columns]
    ds = frame.set_index(index_cols).to_xarray()
    # lat/lon vary only along station: reduce them from data vars to coords
    for c in coord_cols:
        ds = ds.set_coords(c)
        ds[c] = ds[c].isel(time=0, drop=True)
    return ds
