"""Deep-learning models — requires the ``[deep]`` extra (PyTorch).

Importing this package without torch raises a MissingDependencyError with
install instructions; ``models/__init__`` catches it so the core install
simply doesn't list these models.
"""

from weather_forecast.compat import require

require("torch", extra="deep")

from weather_forecast.models.deep.lstm import LSTMForecaster  # noqa: E402
from weather_forecast.models.deep.mlp import MLPForecaster  # noqa: E402
from weather_forecast.models.deep.pinn import GridPINNModel  # noqa: E402

__all__ = ["GridPINNModel", "LSTMForecaster", "MLPForecaster"]
