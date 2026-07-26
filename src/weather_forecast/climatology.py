"""(month, hour) climatology, shared by the ACC metric and the climatology model.

WeatherBench 2 uses a day-of-year climatology pooled over a sliding window and
many years of data. At this framework's scale (typically months of hourly
data) day-of-year × hour bins would hold ~1 sample each, so we pool by
``(month, hour-of-day)`` instead — same idea, statistically stable bins. The
binning is an implementation detail behind :meth:`mean_at`/:meth:`std_at`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr


def _clim_key(index: pd.DatetimeIndex) -> np.ndarray:
    return (index.month.values * 24 + index.hour.values).astype(np.int64)


@dataclass
class Climatology:
    """Fitted per-(month, hour) mean/std of one variable, per spatial location."""

    target: str
    mean_: xr.DataArray  # dims: (clim_key, *space)
    std_: xr.DataArray

    @classmethod
    def fit(cls, ds: xr.Dataset, target: str) -> "Climatology":
        da = ds[target]
        keys = _clim_key(pd.DatetimeIndex(ds["time"].values))
        by_key = da.assign_coords(clim_key=("time", keys)).groupby("clim_key")
        mean = by_key.mean("time")
        # ddof=0 keeps single-sample bins finite; std floor avoids zero spread
        std = by_key.std("time", ddof=0).clip(min=1e-6)
        return cls(target=target, mean_=mean, std_=std)

    def _lookup(self, table: xr.DataArray, times: xr.DataArray | pd.DatetimeIndex) -> xr.DataArray:
        if not isinstance(times, xr.DataArray):
            index = pd.DatetimeIndex(times)
            times = xr.DataArray(index.values, dims=("time",), coords={"time": index})
        dims, coords, values = times.dims, times.coords, times.values
        keys = _clim_key(pd.DatetimeIndex(values.reshape(-1)))
        # nearest-key reindex so unseen (month, hour) bins fall back gracefully
        available = table["clim_key"].values
        nearest = available[np.abs(available[:, None] - keys[None, :]).argmin(axis=0)]
        picked = table.sel(clim_key=xr.DataArray(nearest, dims="_flat"))
        picked = picked.drop_vars("clim_key")
        space_dims = [d for d in table.dims if d != "clim_key"]
        space_shape = [table.sizes[d] for d in space_dims]
        out = xr.DataArray(
            picked.values.reshape([values.size, *space_shape]).reshape(
                list(values.shape) + space_shape
            ),
            dims=list(dims) + space_dims,
        )
        out = out.assign_coords({k: v for k, v in coords.items() if set(v.dims) <= set(out.dims)})
        for d in space_dims:
            if d in table.coords:
                out = out.assign_coords({d: table[d]})
        return out

    def mean_at(self, times: xr.DataArray | pd.DatetimeIndex) -> xr.DataArray:
        """Climatological mean at each time; output dims = times.dims + space dims."""
        return self._lookup(self.mean_, times)

    def std_at(self, times: xr.DataArray | pd.DatetimeIndex) -> xr.DataArray:
        return self._lookup(self.std_, times)
