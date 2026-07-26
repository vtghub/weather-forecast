import numpy as np
import pandas as pd
import pytest
import xarray as xr

from weather_forecast.types import Forecast, ForecastTask


@pytest.fixture
def task() -> ForecastTask:
    return ForecastTask(
        target="t2m",
        lead_times=tuple(pd.timedelta_range("1h", "6h", freq="1h")),
        freq="1h",
    )


@pytest.fixture
def station_truth() -> xr.Dataset:
    """Tiny deterministic station dataset: t2m(time, station) with known values."""
    times = pd.date_range("2024-01-01", periods=240, freq="1h")
    stations = ["s0", "s1"]
    rng = np.random.default_rng(0)
    base = 10 + 5 * np.sin(2 * np.pi * (times.hour.values / 24.0))
    data = base[:, None] + rng.normal(0, 0.5, size=(len(times), len(stations)))
    return xr.Dataset(
        {"t2m": (("time", "station"), data)},
        coords={
            "time": times,
            "station": stations,
            "lat": ("station", [52.5, 48.1]),
            "lon": ("station", [13.4, 11.6]),
        },
    )


def make_deterministic_forecast(task: ForecastTask, truth: xr.Dataset,
                                init_times: pd.DatetimeIndex,
                                offset: float = 0.0) -> Forecast:
    """Forecast that equals the truth at each valid time plus a constant offset."""
    from weather_forecast.types import align_truth

    lead = pd.TimedeltaIndex(task.lead_times)
    shell = xr.Dataset(
        coords={
            "init_time": init_times,
            "lead_time": lead,
            **{k: v for k, v in truth.coords.items() if k != "time"},
        }
    )
    dims = ("init_time", "lead_time") + tuple(d for d in truth[task.target].dims if d != "time")
    shape = tuple(shell.sizes[d] if d in shell.sizes else truth.sizes[d] for d in dims)
    shell[task.target] = (dims, np.zeros(shape))
    fc = Forecast(data=shell, kind="deterministic", task=task, model_name="stub")
    perfect = align_truth(fc, truth)
    fc.data[task.target] = perfect + offset
    return fc
