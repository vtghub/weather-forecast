import json
from pathlib import Path

import pandas as pd
import pytest

from weather_forecast.service import ServiceError, get_location_forecast

FIXTURES = Path(__file__).parent / "fixtures"


def fixture_transport(name: str):
    payload = json.loads((FIXTURES / name).read_text())

    def transport(url: str) -> dict:
        transport.last_url = url
        return payload

    transport.last_url = None
    return transport


def test_get_location_forecast_local_timezone_bucketing():
    now = pd.Timestamp("2024-04-10T17:00:00Z")  # 13:00 local (UTC-4)
    result = get_location_forecast(
        latitude=40.7128,
        longitude=-74.006,
        hours_ahead=24,
        transport=fixture_transport("open_meteo_forecast_local_tz.json"),
        now=now,
    )
    assert result.timezone == "America/New_York"
    assert result.current.time == pd.Timestamp("2024-04-10T13:00:00")
    assert result.current.values["t2m"] == pytest.approx(11.391304, abs=1e-5)
    assert len(result.hourly) == 25  # 13:00 day0 .. 13:00 day1, inclusive, hourly

    today = next(d for d in result.daily if d.date == "2024-04-10")
    assert today.high["t2m"] == pytest.approx(14.0)
    assert today.low["t2m"] == pytest.approx(8.0)
    assert today.high["rh2m"] == pytest.approx(70)
    assert today.low["rh2m"] == pytest.approx(47)
    assert today.precip_total == pytest.approx(2.0)


def test_get_location_forecast_daily_buckets_span_multiple_days():
    now = pd.Timestamp("2024-04-09T00:00:00Z")  # UTC timezone fixture, so local == UTC
    result = get_location_forecast(
        latitude=51.5072,
        longitude=-0.1276,
        hours_ahead=48,
        transport=fixture_transport("open_meteo_forecast_shortrange.json"),
        now=now,
    )
    assert result.timezone is None  # fixture's timezone is UTC -> not stashed in attrs
    assert result.current.time == pd.Timestamp("2024-04-09T00:00:00")
    assert result.current.values["t2m"] == pytest.approx(10.0)
    assert len(result.hourly) == 49  # Apr9 00:00 .. Apr11 00:00 inclusive

    by_date = {d.date: d for d in result.daily}
    assert by_date["2024-04-09"].high["t2m"] == pytest.approx(14.0)
    assert by_date["2024-04-09"].low["t2m"] == pytest.approx(10.0)
    assert by_date["2024-04-09"].precip_total == pytest.approx(1.0)
    assert by_date["2024-04-10"].high["t2m"] == pytest.approx(24.0)
    assert by_date["2024-04-10"].low["t2m"] == pytest.approx(20.0)
    assert by_date["2024-04-11"].high["t2m"] == pytest.approx(34.0)
    assert by_date["2024-04-11"].low["t2m"] == pytest.approx(30.0)


def test_get_location_forecast_zip_and_country_geocodes_first():
    result = get_location_forecast(
        zip_code="90210",
        country="US",
        hours_ahead=24,
        transport=fixture_transport("open_meteo_forecast_local_tz.json"),
        geocode_transport=fixture_transport("zippopotam_us_90210.json"),
        now=pd.Timestamp("2024-04-10T17:00:00Z"),
    )
    assert result.place_name == "Beverly Hills"
    assert result.latitude == pytest.approx(34.103)


def test_get_location_forecast_rejects_bad_hours_ahead():
    with pytest.raises(ValueError, match="hours_ahead"):
        get_location_forecast(latitude=0, longitude=0, hours_ahead=0)


def test_get_location_forecast_wraps_bad_location_as_service_error():
    with pytest.raises(ServiceError, match="could not resolve location"):
        get_location_forecast(zip_code="90210")  # missing country


def test_get_location_forecast_wraps_transport_failure_as_service_error():
    def failing_transport(url: str) -> dict:
        raise OSError("network unreachable")

    with pytest.raises(ServiceError, match="could not fetch forecast"):
        get_location_forecast(latitude=0, longitude=0, transport=failing_transport)
