"""DataSource plugin interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar

import xarray as xr


class DataSource(ABC):
    """Loads observational/reanalysis data as a conventions-conforming Dataset.

    Implementations return station data ``(time, station)`` or grid data
    ``(time, y, x)`` — see :func:`weather_forecast.types.validate_dataset`.
    Register implementations with ``@DATA_SOURCES.register("name")``.
    """

    name: ClassVar[str] = "abstract"

    @abstractmethod
    def load(
        self,
        start: str,
        end: str,
        variables: Sequence[str] = ("t2m",),
        freq: str = "1h",
    ) -> xr.Dataset:
        """Load ``variables`` covering ``[start, end]`` at frequency ``freq``."""
