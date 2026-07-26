import json
from pathlib import Path

import pytest

from weather_forecast.geocoding import (
    GeocodeError,
    Geocoder,
    build_url,
    parse_response,
)

FIXTURES = Path(__file__).parent / "fixtures"


def fixture_transport(name: str):
    payload = json.loads((FIXTURES / name).read_text())

    def transport(url: str) -> dict:
        transport.last_url = url
        return payload

    transport.last_url = None
    return transport


def test_build_url():
    url = build_url("90210", "us")
    assert url == "https://api.zippopotam.us/US/90210"


def test_build_url_strips_and_uppercases_country():
    url = build_url(" 10115 ", " de ")
    assert url == "https://api.zippopotam.us/DE/10115"


def test_build_url_rejects_bad_country():
    with pytest.raises(GeocodeError, match="2-letter ISO"):
        build_url("90210", "USA")
    with pytest.raises(GeocodeError, match="2-letter ISO"):
        build_url("90210", "1U")


def test_build_url_rejects_empty_zip():
    with pytest.raises(GeocodeError, match="empty"):
        build_url("", "US")
    with pytest.raises(GeocodeError, match="empty"):
        build_url("   ", "US")


def test_parse_response_us():
    payload = json.loads((FIXTURES / "zippopotam_us_90210.json").read_text())
    result = parse_response(payload)
    assert result.zip_code == "90210"
    assert result.country_code == "US"
    assert result.place_name == "Beverly Hills"
    assert result.state == "California"
    assert result.latitude == pytest.approx(34.103)
    assert result.longitude == pytest.approx(-118.4065)


def test_parse_response_de():
    payload = json.loads((FIXTURES / "zippopotam_de_10115.json").read_text())
    result = parse_response(payload)
    assert result.place_name == "Berlin Mitte"
    assert result.latitude == pytest.approx(52.5333)
    assert result.longitude == pytest.approx(13.3833)


def test_parse_response_no_places():
    with pytest.raises(GeocodeError, match="no places"):
        parse_response({"post code": "00000", "places": []})
    with pytest.raises(GeocodeError, match="no places"):
        parse_response({"post code": "00000"})


def test_parse_response_malformed():
    with pytest.raises(GeocodeError, match="malformed"):
        parse_response({"post code": "1", "country abbreviation": "US",
                        "places": [{"place name": "X"}]})  # missing lat/lon


def test_geocoder_lookup_with_fixture_transport():
    transport = fixture_transport("zippopotam_us_90210.json")
    geocoder = Geocoder(transport=transport)
    result = geocoder.lookup("90210", "US")
    assert transport.last_url == "https://api.zippopotam.us/US/90210"
    assert result.place_name == "Beverly Hills"


def test_geocoder_default_transport_is_urllib_based():
    geocoder = Geocoder()
    from weather_forecast.geocoding import _urllib_transport

    assert geocoder.transport is _urllib_transport


def test_urllib_transport_404_becomes_geocode_error(monkeypatch):
    import urllib.error

    from weather_forecast.geocoding import _urllib_transport

    def raise_404(*_args, **_kwargs):
        raise urllib.error.HTTPError("url", 404, "Not Found", hdrs=None, fp=None)

    monkeypatch.setattr("urllib.request.urlopen", raise_404)
    with pytest.raises(GeocodeError, match="no location found"):
        _urllib_transport("https://api.zippopotam.us/US/00000")


def test_urllib_transport_other_http_errors_propagate(monkeypatch):
    import urllib.error

    def raise_500(*_args, **_kwargs):
        raise urllib.error.HTTPError("url", 500, "Server Error", hdrs=None, fp=None)

    monkeypatch.setattr("urllib.request.urlopen", raise_500)
    from weather_forecast.geocoding import _urllib_transport

    with pytest.raises(urllib.error.HTTPError):
        _urllib_transport("https://api.zippopotam.us/US/00000")
