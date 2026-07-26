"""Zip/postal code -> (latitude, longitude) via Zippopotam.us.

https://zippopotam.us — free, keyless, purpose-built for exactly this lookup
(postal code + ISO country code -> place name + coordinates), matching the
framework's no-API-key convention (see ``data/open_meteo.py``). Same pattern
as that module: pure ``build_url``/``parse_response`` functions, an
injectable ``transport``, unit-tested against recorded fixtures — never the
live network, which this sandbox's proxy blocks anyway (verified: both
Zippopotam and Open-Meteo's own geocoding API return a 403 CONNECT here).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

BASE_URL = "https://api.zippopotam.us"

Transport = Callable[[str], dict]


class GeocodeError(ValueError):
    """A zip/postal code that couldn't be validated, looked up, or parsed."""


@dataclass(frozen=True)
class GeocodeResult:
    zip_code: str
    country_code: str
    place_name: str
    state: str | None
    latitude: float
    longitude: float


def _urllib_transport(url: str) -> dict:
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise GeocodeError(
                "no location found for that zip/postal code and country"
            ) from exc
        raise


def build_url(zip_code: str, country: str) -> str:
    """Pure function producing the request URL (unit-tested directly).

    ``country`` is a 2-letter ISO 3166-1 alpha-2 code (e.g. ``"US"``, ``"DE"``).
    """
    zip_code = str(zip_code).strip()
    if not zip_code:
        raise GeocodeError("zip_code must not be empty")
    country = str(country).strip().upper()
    if len(country) != 2 or not country.isalpha():
        raise GeocodeError(
            f"country must be a 2-letter ISO 3166-1 code (e.g. 'US', 'DE'), got {country!r}"
        )
    return f"{BASE_URL}/{urllib.parse.quote(country)}/{urllib.parse.quote(zip_code)}"


def parse_response(payload: dict) -> GeocodeResult:
    """Convert a Zippopotam.us JSON payload to a :class:`GeocodeResult`.

    A zip/postal code can map to several places (e.g. a large city split
    across neighborhoods); the first entry is used as the representative
    point, matching what most single-point weather queries need.
    """
    places = payload.get("places")
    if not places:
        raise GeocodeError("geocoding response contained no places")
    place = places[0]
    try:
        return GeocodeResult(
            zip_code=payload["post code"],
            country_code=payload["country abbreviation"],
            place_name=place["place name"],
            state=place.get("state"),
            latitude=float(place["latitude"]),
            longitude=float(place["longitude"]),
        )
    except (KeyError, ValueError) as exc:
        raise GeocodeError(f"malformed geocoding response: {exc}") from exc


class Geocoder:
    """Looks up a zip/postal code; injectable transport for offline tests."""

    def __init__(self, transport: Transport | None = None):
        self.transport = transport or _urllib_transport

    def lookup(self, zip_code: str, country: str) -> GeocodeResult:
        url = build_url(zip_code, country)
        return parse_response(self.transport(url))
