"""File-backed data source: replay saved observations through the registry.

Closes the loop with ``weather-forecast generate`` (and any ``.nc`` written by
other tools): a config can point at a file instead of a live source, so
experiments are reproducible from artifacts.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
import xarray as xr

from weather_forecast.data.base import DataSource
from weather_forecast.registry import DATA_SOURCES
from weather_forecast.types import validate_dataset


@DATA_SOURCES.register("file")
class FileSource(DataSource):
    """Serve a saved dataset (.csv from ``generate``, or .nc)."""

    name = "file"

    def __init__(self, path: str):
        self.path = path

    def load(self, start, end, variables: Sequence[str] = ("t2m",), freq: str = "1h") -> xr.Dataset:
        from weather_forecast.io import load_dataset

        ds = load_dataset(self.path)
        validate_dataset(ds)
        missing = [v for v in variables if v not in ds.data_vars]
        if missing:
            raise ValueError(f"{self.path} lacks variables {missing}; has {list(ds.data_vars)}")
        out = ds[list(variables)].sel(time=slice(pd.Timestamp(start), pd.Timestamp(end)))
        if out.sizes["time"] < 2:
            raise ValueError(f"{self.path} has no data in {start}..{end}")
        step = pd.Timedelta(out["time"].values[1] - out["time"].values[0])
        if step != pd.Timedelta(freq):
            raise ValueError(f"{self.path} is sampled at {step}, requested freq={freq}")
        return out
