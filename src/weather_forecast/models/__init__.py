"""Forecast models. Importing this package registers the built-in models."""

from weather_forecast.models.base import Model
from weather_forecast.models.baselines import ClimatologyModel, PersistenceModel
from weather_forecast.models.hybrid import HybridPhysicsModel
from weather_forecast.models.linear import RidgeARModel

__all__ = [
    "ClimatologyModel",
    "HybridPhysicsModel",
    "Model",
    "PersistenceModel",
    "RidgeARModel",
]

try:  # deep models register only when the [deep] extra (torch) is installed
    from weather_forecast.models import deep as _deep  # noqa: F401
except ImportError:
    pass

try:  # gbm registers only when the [boosting] extra (lightgbm) is installed
    from weather_forecast.models import boosting as _boosting  # noqa: F401
except ImportError:
    pass
