"""weather-forecast: a modular, plug-and-play weather forecasting framework.

Pluggable data sources, models (baselines through physics-informed ML), and
WeatherBench-style probabilistic evaluation. See docs/RESEARCH.md for the
literature this design draws on and MEMORY.md for the running decision log.
"""

from weather_forecast.registry import DATA_SOURCES, METRICS, MODELS, Registry
from weather_forecast.types import Forecast, ForecastKind, ForecastTask

__version__ = "0.1.0"

__all__ = [
    "DATA_SOURCES",
    "METRICS",
    "MODELS",
    "Forecast",
    "ForecastKind",
    "ForecastTask",
    "Registry",
    "__version__",
]


def load_builtin_plugins() -> None:
    """Import built-in plugin modules so they self-register.

    Importing :mod:`weather_forecast.data`, :mod:`weather_forecast.models` and
    :mod:`weather_forecast.metrics` triggers the ``@REGISTRY.register`` decorators.
    Called lazily (from the CLI and registries) rather than at package import so
    that ``import weather_forecast`` stays cheap.
    """
    import weather_forecast.data  # noqa: F401
    import weather_forecast.metrics  # noqa: F401
    import weather_forecast.models  # noqa: F401
