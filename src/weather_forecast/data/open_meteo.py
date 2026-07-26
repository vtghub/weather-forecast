"""Open-Meteo connector (https://open-meteo.com — free, keyless).

Network access is isolated behind an injectable ``transport`` callable so the
URL building and response parsing are pure, unit-testable functions; tests
inject recorded JSON fixtures and never touch the network. The default
transport uses stdlib ``urllib`` (honors ``HTTPS_PROXY`` etc.).
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
import xarray as xr

from weather_forecast.data.base import DataSource
from weather_forecast.registry import DATA_SOURCES

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

#: framework variable name -> Open-Meteo hourly field
VARIABLE_MAP = {
    "t2m": "temperature_2m",
    "rh2m": "relative_humidity_2m",
    "wind_speed": "wind_speed_10m",
    "precip": "precipitation",
    "pressure": "surface_pressure",
}
_REVERSE_MAP = {v: k for k, v in VARIABLE_MAP.items()}

Transport = Callable[[str], dict]


def _urllib_transport(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.load(resp)


def build_url(
    latitude: float,
    longitude: float,
    start: str,
    end: str,
    variables: Sequence[str],
    endpoint: str = "archive",
) -> str:
    """Pure function producing the request URL (unit-tested directly)."""
    unknown = [v for v in variables if v not in VARIABLE_MAP]
    if unknown:
        raise ValueError(f"no Open-Meteo mapping for variables {unknown}; "
                         f"known: {sorted(VARIABLE_MAP)}")
    base = {"archive": ARCHIVE_URL, "forecast": FORECAST_URL}[endpoint]
    params = {
        "latitude": f"{latitude:.4f}",
        "longitude": f"{longitude:.4f}",
        "start_date": pd.Timestamp(start).strftime("%Y-%m-%d"),
        "end_date": pd.Timestamp(end).strftime("%Y-%m-%d"),
        "hourly": ",".join(VARIABLE_MAP[v] for v in variables),
        "timezone": "UTC",
    }
    return f"{base}?{urllib.parse.urlencode(params)}"


def parse_response(payload: dict, station: str = "station0") -> xr.Dataset:
    """Convert an Open-Meteo JSON payload to a conventions-conforming Dataset."""
    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        raise ValueError("malformed Open-Meteo response: missing 'hourly.time'")
    times = pd.DatetimeIndex(pd.to_datetime(hourly["time"]))
    data_vars = {}
    for om_name, values in hourly.items():
        if om_name == "time":
            continue
        name = _REVERSE_MAP.get(om_name, om_name)
        arr = np.asarray([np.nan if v is None else float(v) for v in values])
        if arr.shape != times.shape:
            raise ValueError(f"variable {om_name!r} length {arr.size} != time length {times.size}")
        data_vars[name] = (("time", "station"), arr[:, None])
    if not data_vars:
        raise ValueError("Open-Meteo response contains no data variables")
    return xr.Dataset(
        data_vars,
        coords={
            "time": times,
            "station": [station],
            "lat": ("station", [float(payload["latitude"])]),
            "lon": ("station", [float(payload["longitude"])]),
        },
        attrs={"source": f"open-meteo/{payload.get('generationtime_ms', 0):.1f}ms"},
    )


@DATA_SOURCES.register("open_meteo")
class OpenMeteoSource(DataSource):
    """Single-location Open-Meteo source (archive = ERA5-backed history)."""

    name = "open_meteo"

    def __init__(
        self,
        latitude: float,
        longitude: float,
        endpoint: str = "archive",
        station: str | None = None,
        transport: Transport | None = None,
    ):
        if endpoint not in ("archive", "forecast"):
            raise ValueError("endpoint must be 'archive' or 'forecast'")
        self.latitude = latitude
        self.longitude = longitude
        self.endpoint = endpoint
        self.station = station or f"{latitude:.2f}N_{longitude:.2f}E"
        self.transport = transport or _urllib_transport

    def load(self, start, end, variables: Sequence[str] = ("t2m",), freq: str = "1h") -> xr.Dataset:
        if pd.Timedelta(freq) != pd.Timedelta("1h"):
            raise ValueError("Open-Meteo hourly endpoints only support freq='1h'")
        url = build_url(self.latitude, self.longitude, start, end, variables, self.endpoint)
        ds = parse_response(self.transport(url), station=self.station)
        return ds.sel(time=slice(pd.Timestamp(start), pd.Timestamp(end)))
