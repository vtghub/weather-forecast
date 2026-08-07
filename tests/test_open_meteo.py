import json
from pathlib import Path

import numpy as np
import pytest

from weather_forecast.data.open_meteo import (
    OpenMeteoSource,
    build_url,
    parse_response,
)
from weather_forecast.types import validate_dataset

FIXTURES = Path(__file__).parent / "fixtures"


def fixture_transport(name: str):
    payload = json.loads((FIXTURES / name).read_text())

    def transport(url: str) -> dict:
        transport.last_url = url
        return payload

    transport.last_url = None
    return transport


def test_build_url_archive():
    url = build_url(52.52, 13.41, "2024-01-01", "2024-01-02", ["t2m", "wind_speed"])
    assert url.startswith("https://archive-api.open-meteo.com/v1/archive?")
    assert "latitude=52.5200" in url
    assert "start_date=2024-01-01" in url
    assert "hourly=temperature_2m%2Cwind_speed_10m" in url


def test_build_url_forecast_endpoint():
    url = build_url(1.0, 2.0, "2024-01-01", "2024-01-02", ["t2m"], endpoint="forecast")
    assert url.startswith("https://api.open-meteo.com/v1/forecast?")


def test_build_url_unknown_variable():
    with pytest.raises(ValueError, match="no Open-Meteo mapping"):
        build_url(0, 0, "2024-01-01", "2024-01-02", ["vorticity_500"])


def test_build_url_default_timezone_is_utc():
    url = build_url(0, 0, "2024-01-01", "2024-01-02", ["t2m"])
    assert "timezone=UTC" in url
    assert "models=" not in url


def test_build_url_with_model_and_timezone_auto():
    url = build_url(
        52.52, 13.41, "2024-01-01", "2024-01-02", ["t2m"],
        endpoint="forecast", model="ecmwf_ifs025", timezone="auto",
    )
    assert "models=ecmwf_ifs025" in url
    assert "timezone=auto" in url


def test_parse_response_layout_and_values():
    payload = json.loads((FIXTURES / "open_meteo_archive.json").read_text())
    ds = parse_response(payload)
    assert validate_dataset(ds) == "station"
    assert set(ds.data_vars) == {"t2m", "wind_speed"}
    assert ds.sizes == {"time": 12, "station": 1}
    assert ds["t2m"].isel(time=0).item() == 4.1
    assert ds["lat"].item() == 52.52


def test_parse_response_nulls_become_nan():
    payload = json.loads((FIXTURES / "open_meteo_missing.json").read_text())
    ds = parse_response(payload)
    vals = ds["t2m"].values.ravel()
    assert np.isnan(vals[1]) and not np.isnan(vals[0])


def test_parse_response_malformed():
    with pytest.raises(ValueError, match="missing 'hourly.time'"):
        parse_response({"latitude": 0, "longitude": 0})
    with pytest.raises(ValueError, match="length"):
        parse_response({
            "latitude": 0, "longitude": 0,
            "hourly": {"time": ["2024-01-01T00:00"], "temperature_2m": [1.0, 2.0]},
        })


def test_source_end_to_end_with_fixture_transport():
    transport = fixture_transport("open_meteo_archive.json")
    src = OpenMeteoSource(52.52, 13.41, transport=transport)
    ds = src.load("2024-01-01", "2024-01-01 05:00", variables=["t2m", "wind_speed"])
    assert transport.last_url.startswith("https://archive-api.open-meteo.com")
    assert ds.sizes["time"] == 6  # sliced to the requested window
    assert ds["station"].values[0] == "52.52N_13.41E"


def test_source_threads_model_and_timezone_into_request():
    transport = fixture_transport("open_meteo_forecast_local_tz.json")
    src = OpenMeteoSource(
        40.7128, -74.006, endpoint="forecast",
        model="ecmwf_ifs025", timezone="auto", transport=transport,
    )
    src.load("2024-04-10", "2024-04-11", variables=["t2m"])
    assert "models=ecmwf_ifs025" in transport.last_url
    assert "timezone=auto" in transport.last_url


def test_source_rejects_non_hourly_freq():
    src = OpenMeteoSource(0, 0, transport=fixture_transport("open_meteo_archive.json"))
    with pytest.raises(ValueError, match="freq='1h'"):
        src.load("2024-01-01", "2024-01-02", freq="3h")


# ------------------------------------------------------------ zip/country geocoding

def test_source_from_zip_code_geocodes_and_loads():
    geo_transport = fixture_transport("zippopotam_us_90210.json")
    weather_transport = fixture_transport("open_meteo_archive.json")
    src = OpenMeteoSource(
        zip_code="90210", country="US",
        transport=weather_transport, geocode_transport=geo_transport,
    )
    assert geo_transport.last_url == "https://api.zippopotam.us/US/90210"
    assert src.latitude == pytest.approx(34.103)
    assert src.longitude == pytest.approx(-118.4065)
    assert src.place_name == "Beverly Hills"
    assert src.station == "Beverly Hills"

    ds = src.load("2024-01-01", "2024-01-01 05:00")
    assert weather_transport.last_url.startswith("https://archive-api.open-meteo.com")
    assert "latitude=34.1030" in weather_transport.last_url
    assert ds.attrs["place_name"] == "Beverly Hills"
    assert ds.attrs["zip_code"] == "90210"
    assert ds.attrs["country"] == "US"


def test_source_explicit_station_name_overrides_geocoded_place():
    src = OpenMeteoSource(
        zip_code="10115", country="DE", station="berlin-office",
        transport=fixture_transport("open_meteo_archive.json"),
        geocode_transport=fixture_transport("zippopotam_de_10115.json"),
    )
    assert src.station == "berlin-office"
    assert src.place_name == "Berlin Mitte"  # still recorded, just not used as station id


def test_source_rejects_both_latlon_and_zip():
    with pytest.raises(ValueError, match="not both"):
        OpenMeteoSource(52.52, 13.41, zip_code="90210", country="US")


def test_source_rejects_neither_latlon_nor_zip():
    with pytest.raises(ValueError, match="give either"):
        OpenMeteoSource()


def test_source_rejects_partial_latlon():
    with pytest.raises(ValueError, match="both be given"):
        OpenMeteoSource(latitude=52.52)


def test_source_rejects_partial_zip():
    with pytest.raises(ValueError, match="both be given"):
        OpenMeteoSource(zip_code="90210")


def test_source_registered_creatable_via_registry_with_zip():
    from weather_forecast.registry import DATA_SOURCES

    src = DATA_SOURCES.create(
        "open_meteo", zip_code="90210", country="US",
        geocode_transport=fixture_transport("zippopotam_us_90210.json"),
        transport=fixture_transport("open_meteo_archive.json"),
    )
    assert isinstance(src, OpenMeteoSource)
    assert src.place_name == "Beverly Hills"
