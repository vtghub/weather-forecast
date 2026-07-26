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
