"""Chronological train/validation/test splitting (never shuffled)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import xarray as xr


@dataclass(frozen=True)
class TimeSplit:
    """Split a dataset into contiguous chronological fractions."""

    train: float = 0.7
    val: float = 0.15  # test gets the remainder

    def __post_init__(self):
        if not (0 < self.train < 1 and 0 <= self.val < 1 and self.train + self.val < 1):
            raise ValueError(
                f"fractions must satisfy 0<train, 0<=val, train+val<1; "
                f"got train={self.train}, val={self.val}"
            )

    def split(self, ds: xr.Dataset) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset]:
        n = ds.sizes["time"]
        i_train = int(n * self.train)
        i_val = int(n * (self.train + self.val))
        if i_train < 2 or i_val <= i_train or n - i_val < 2:
            raise ValueError(f"dataset too short ({n} steps) for split {self}")
        return (
            ds.isel(time=slice(0, i_train)),
            ds.isel(time=slice(i_train, i_val)),
            ds.isel(time=slice(i_val, n)),
        )

    @staticmethod
    def init_times(
        test: xr.Dataset,
        max_lead: pd.Timedelta,
        every: str | pd.Timedelta = "6h",
    ) -> pd.DatetimeIndex:
        """Forecast issue times inside the test period, spaced ``every`` apart,
        leaving room so every lead time still verifies inside the test data."""
        times = pd.DatetimeIndex(test["time"].values)
        last_valid_init = times[-1] - max_lead
        candidates = pd.date_range(times[0], last_valid_init, freq=every)
        candidates = candidates[candidates.isin(times)]
        if len(candidates) == 0:
            raise ValueError("test period too short for the requested lead times")
        return candidates
