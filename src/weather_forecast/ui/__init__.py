"""A stdlib-only local web dashboard for day-to-day use of the framework.

No new dependency: ``http.server`` + hand-rolled inline SVG charts, so the
dashboard works in every install tier, including a bare ``pip install -e .``.
Launch with ``weather-forecast serve``.
"""

from weather_forecast.ui.server import run_server

__all__ = ["run_server"]
