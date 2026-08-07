"""Low-latency single-location "what's the weather right now" queries.

``pipeline.Experiment`` is backtesting-shaped (load -> chronological split ->
fit -> predict -> evaluate) — the wrong tool for "what's the forecast at this
zip code right now," which needs exactly one HTTP round trip and no model
fitting. This module is that other path: a thin, pure-dataclass wrapper
around :class:`~weather_forecast.data.open_meteo.OpenMeteoSource` that a
product surface (CLI, dashboard, or an external service like a WhatsApp bot)
can call directly.

Deliberately does not reuse :mod:`weather_forecast.types` (``Forecast``,
``kind``) — there's no ensemble/quantile/deterministic distinction here, just
"the numbers Open-Meteo returned for these hours." No synthetic fallback on
failure: a live-conditions query that can't reach the network should surface
a clean "unavailable" error, not fabricated numbers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import pandas as pd

from weather_forecast.data.open_meteo import OpenMeteoSource, Transport
from weather_forecast.geocoding import GeocodeError
from weather_forecast.geocoding import Transport as GeocodeTransport

DEFAULT_VARIABLES = ("t2m", "rh2m", "wind_speed", "precip", "pressure")


class ServiceError(RuntimeError):
    """A location/forecast lookup failed (bad location, network, or parsing)."""


@dataclass(frozen=True)
class HourlyPoint:
    time: pd.Timestamp
    values: dict[str, float | None]


@dataclass(frozen=True)
class DailySummary:
    date: str  # YYYY-MM-DD, local calendar day
    high: dict[str, float | None]
    low: dict[str, float | None]
    precip_total: float | None


@dataclass(frozen=True)
class LocationForecast:
    latitude: float
    longitude: float
    place_name: str | None
    timezone: str | None
    generated_at: pd.Timestamp
    current: HourlyPoint
    hourly: list[HourlyPoint] = field(default_factory=list)
    daily: list[DailySummary] = field(default_factory=list)
    model: str | None = None
    source: str = "open-meteo"


def _row_values(row: pd.Series, columns: Sequence[str]) -> dict[str, float | None]:
    return {col: (None if pd.isna(row[col]) else float(row[col])) for col in columns}


def get_location_forecast(
    *,
    latitude: float | None = None,
    longitude: float | None = None,
    zip_code: str | None = None,
    country: str | None = None,
    variables: Sequence[str] = DEFAULT_VARIABLES,
    hours_ahead: int = 168,
    model: str | None = None,
    transport: Transport | None = None,
    geocode_transport: GeocodeTransport | None = None,
    now: pd.Timestamp | None = None,
) -> LocationForecast:
    """Fetch current conditions + an hourly/daily forecast for one location.

    Accepts either ``(latitude, longitude)`` or ``(zip_code, country)`` — same
    contract as :class:`OpenMeteoSource`. ``transport``/``geocode_transport``
    pass straight through, so callers (and tests) never touch the network.
    Raises :class:`ServiceError` on any resolution/fetch/parse failure —
    there is no synthetic fallback for a live-conditions query.
    """
    if hours_ahead < 1:
        raise ValueError("hours_ahead must be >= 1")

    try:
        source = OpenMeteoSource(
            latitude=latitude,
            longitude=longitude,
            zip_code=zip_code,
            country=country,
            endpoint="forecast",
            model=model,
            timezone="auto",
            transport=transport,
            geocode_transport=geocode_transport,
        )
    except (ValueError, GeocodeError, OSError) as exc:
        raise ServiceError(f"could not resolve location: {exc}") from exc

    now_utc = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if now_utc.tzinfo is None:
        now_utc = now_utc.tz_localize("UTC")

    start = now_utc.strftime("%Y-%m-%d")
    end = (now_utc + pd.Timedelta(hours=hours_ahead) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    try:
        ds = source.load(start, end, variables=list(variables))
    except (ValueError, OSError) as exc:
        raise ServiceError(f"could not fetch forecast: {exc}") from exc

    utc_offset = ds.attrs.get("utc_offset_seconds")
    now_local = (now_utc + pd.Timedelta(seconds=utc_offset)) if utc_offset is not None else now_utc
    now_local = now_local.tz_localize(None)

    frame = (
        ds.to_dataframe()
        .reset_index()
        .drop(columns=["station", "lat", "lon"], errors="ignore")
        .sort_values("time")
        .reset_index(drop=True)
    )
    if frame.empty:
        raise ServiceError("Open-Meteo response contained no data")
    value_cols = [c for c in frame.columns if c != "time"]

    horizon_end = now_local + pd.Timedelta(hours=hours_ahead)
    hourly_frame = frame[(frame["time"] >= now_local.floor("h")) & (frame["time"] <= horizon_end)]
    if hourly_frame.empty:
        raise ServiceError("Open-Meteo response contained no data in the requested window")

    hourly_points = [
        HourlyPoint(time=row["time"], values=_row_values(row, value_cols))
        for _, row in hourly_frame.iterrows()
    ]

    nearest_idx = (hourly_frame["time"] - now_local).abs().idxmin()
    current_row = hourly_frame.loc[nearest_idx]
    current = HourlyPoint(time=current_row["time"], values=_row_values(current_row, value_cols))

    daily_summaries = []
    for date, group in frame.groupby(frame["time"].dt.date):
        high = {c: (None if group[c].isna().all() else float(group[c].max())) for c in value_cols}
        low = {c: (None if group[c].isna().all() else float(group[c].min())) for c in value_cols}
        precip_total = (
            float(group["precip"].sum())
            if "precip" in group.columns and not group["precip"].isna().all()
            else None
        )
        daily_summaries.append(
            DailySummary(date=str(date), high=high, low=low, precip_total=precip_total)
        )

    return LocationForecast(
        latitude=source.latitude,
        longitude=source.longitude,
        place_name=source.place_name,
        timezone=ds.attrs.get("timezone"),
        generated_at=now_utc,
        current=current,
        hourly=hourly_points,
        daily=daily_summaries,
        model=model,
    )
