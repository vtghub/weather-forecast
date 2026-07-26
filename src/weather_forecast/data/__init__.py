"""Data sources. Importing this package registers the built-in sources."""

from weather_forecast.data.base import DataSource
from weather_forecast.data.file import FileSource
from weather_forecast.data.open_meteo import OpenMeteoSource
from weather_forecast.data.synthetic import SyntheticSource

__all__ = ["DataSource", "FileSource", "OpenMeteoSource", "SyntheticSource"]
