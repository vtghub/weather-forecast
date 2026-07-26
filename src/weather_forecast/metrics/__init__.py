"""Evaluation metrics. Importing this package registers the built-in metrics."""

from weather_forecast.metrics import deterministic, probabilistic  # noqa: F401
from weather_forecast.metrics.deterministic import acc, bias, mae, rmse
from weather_forecast.metrics.probabilistic import crps, spread_skill

__all__ = ["acc", "bias", "crps", "mae", "rmse", "spread_skill"]
