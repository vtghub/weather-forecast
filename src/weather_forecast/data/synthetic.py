"""Physically plausible synthetic weather data — a real data source, not a mock.

Station mode: per-station seasonal + diurnal temperature cycles, AR(1)
(discretized Ornstein–Uhlenbeck) noise, and cross-station correlation from a
distance kernel — so statistical models have real structure to learn.

Grid mode: integrates the framework's toy 2D advection–diffusion PDE
(:mod:`weather_forecast.physics`) with smooth prescribed winds, a diurnal
forcing cycle, and stochastic low-wavenumber forcing that keeps the anomaly
field statistically stationary. The grid data therefore *genuinely obeys* the
physics that the hybrid and PINN models are told about.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import xarray as xr

from weather_forecast.data.base import DataSource
from weather_forecast.physics import GridSpec, step_advection_diffusion
from weather_forecast.registry import DATA_SOURCES


def _time_index(start: str, end: str, freq: str) -> pd.DatetimeIndex:
    times = pd.date_range(start, end, freq=freq)
    if len(times) < 2:
        raise ValueError(f"empty/degenerate time range {start}..{end} at freq {freq}")
    return times


def _seasonal_diurnal(times: pd.DatetimeIndex, mean: float, seasonal_amp: float,
                      diurnal_amp: float, phase: float = 0.0) -> np.ndarray:
    doy = times.dayofyear.values + times.hour.values / 24.0
    hod = times.hour.values + times.minute.values / 60.0
    seasonal = seasonal_amp * np.cos(2 * np.pi * (doy - 196) / 365.25)  # peak mid-July
    diurnal = diurnal_amp * np.cos(2 * np.pi * (hod - 15) / 24.0 + phase)  # peak ~15:00
    return mean + seasonal + diurnal


@DATA_SOURCES.register("synthetic")
class SyntheticSource(DataSource):
    """Synthetic station or grid data with a fixed random seed."""

    name = "synthetic"

    def __init__(
        self,
        mode: str = "station",
        n_stations: int = 5,
        grid: GridSpec | None = None,
        seed: int = 0,
        base_temp: float = 12.0,
        seasonal_amp: float = 9.0,
        diurnal_amp: float = 4.0,
        noise_std: float = 1.5,
        noise_corr_hours: float = 12.0,
        station_corr_km: float = 300.0,
        kappa: float = 0.08,
        forcing_std: float = 0.02,
    ):
        if mode not in ("station", "grid"):
            raise ValueError(f"mode must be 'station' or 'grid', got {mode!r}")
        self.mode = mode
        self.n_stations = n_stations
        self.grid = grid or GridSpec()
        self.seed = seed
        self.base_temp = base_temp
        self.seasonal_amp = seasonal_amp
        self.diurnal_amp = diurnal_amp
        self.noise_std = noise_std
        self.noise_corr_hours = noise_corr_hours
        self.station_corr_km = station_corr_km
        self.kappa = kappa
        self.forcing_std = forcing_std

    # ------------------------------------------------------------------ station
    def _load_station(self, times: pd.DatetimeIndex, variables: Sequence[str]) -> xr.Dataset:
        rng = np.random.default_rng(self.seed)
        n = self.n_stations
        lat = rng.uniform(45.0, 55.0, size=n)
        lon = rng.uniform(5.0, 15.0, size=n)

        # cross-station correlation from a squared-exponential distance kernel
        km_per_deg = 111.0
        d2 = (
            ((lat[:, None] - lat[None, :]) * km_per_deg) ** 2
            + ((lon[:, None] - lon[None, :]) * km_per_deg * 0.64) ** 2
        )
        cov = np.exp(-0.5 * d2 / self.station_corr_km**2) + 1e-9 * np.eye(n)
        chol = np.linalg.cholesky(cov)

        # AR(1) / discrete OU noise, correlated across stations
        step_hours = (times[1] - times[0]) / pd.Timedelta("1h")
        rho = float(np.exp(-step_hours / self.noise_corr_hours))
        innovation_scale = self.noise_std * np.sqrt(1.0 - rho**2)
        noise = np.empty((len(times), n))
        state = chol @ rng.normal(0, self.noise_std, size=n)
        for i in range(len(times)):
            noise[i] = state
            state = rho * state + innovation_scale * (chol @ rng.normal(0, 1, size=n))

        # per-station climate: cooler at higher latitude, small random offsets
        mean = self.base_temp - 0.6 * (lat - 50.0) + rng.normal(0, 0.5, size=n)
        amp_d = self.diurnal_amp * (1 + rng.normal(0, 0.1, size=n))
        cycles = np.stack(
            [
                _seasonal_diurnal(times, mean[s], self.seasonal_amp, amp_d[s])
                for s in range(n)
            ],
            axis=1,
        )
        t2m = cycles + noise

        ds = xr.Dataset(
            {"t2m": (("time", "station"), t2m)},
            coords={
                "time": times,
                "station": [f"s{i}" for i in range(n)],
                "lat": ("station", lat),
                "lon": ("station", lon),
            },
            attrs={"source": "synthetic", "units": "degC"},
        )
        if "wind_speed" in variables:
            wind = np.abs(2.5 + 0.35 * noise + rng.normal(0, 0.8, size=noise.shape))
            ds["wind_speed"] = (("time", "station"), wind)
        return ds

    # --------------------------------------------------------------------- grid
    def _load_grid(self, times: pd.DatetimeIndex, variables: Sequence[str]) -> xr.Dataset:
        rng = np.random.default_rng(self.seed)
        grid = self.grid
        ny, nx = grid.shape
        u, v = grid.smooth_wind(seed=self.seed)
        dt = float((times[1] - times[0]) / pd.Timedelta("1h"))  # hours as time unit

        # stochastic forcing lives on low-wavenumber Fourier modes (OU in time)
        n_modes = 6
        ky = 2 * np.pi * rng.integers(1, 3, size=n_modes) / (ny * grid.dx)
        kx = 2 * np.pi * rng.integers(1, 3, size=n_modes) / (nx * grid.dx)
        phases = rng.uniform(0, 2 * np.pi, size=n_modes)
        y, x = grid.coords()
        yy, xx = np.meshgrid(y, x, indexing="ij")
        modes = np.stack(
            [np.sin(ky[m] * yy + kx[m] * xx + phases[m]) for m in range(n_modes)]
        )  # (n_modes, ny, nx)
        mode_rho = float(np.exp(-dt / 24.0))  # forcing decorrelates over ~a day
        mode_amp = np.zeros(n_modes)

        # spin-up from a random smooth anomaly so t=0 is already "in regime"
        anomaly = (modes.T @ rng.normal(0, 1.0, size=n_modes)).T
        hod = times.hour.values + times.minute.values / 60.0
        diurnal = self.diurnal_amp * np.cos(2 * np.pi * (hod - 15) / 24.0)

        fields = np.empty((len(times), ny, nx))
        for i in range(len(times)):
            fields[i] = anomaly
            mode_amp = mode_rho * mode_amp + np.sqrt(1 - mode_rho**2) * rng.normal(
                0, self.forcing_std, size=n_modes
            )
            forcing = (modes.T @ mode_amp).T
            anomaly = step_advection_diffusion(
                anomaly, u, v, self.kappa, grid.dx, dt, forcing=forcing
            )

        t2m = self.base_temp + diurnal[:, None, None] + fields
        return xr.Dataset(
            {"t2m": (("time", "y", "x"), t2m)},
            coords={"time": times, "y": y, "x": x},
            attrs={
                "source": "synthetic-grid",
                "units": "degC",
                "kappa": self.kappa,
                "dx": grid.dx,
                "u_mean": float(u.mean()),
                "v_mean": float(v.mean()),
            },
        )

    def load(self, start, end, variables: Sequence[str] = ("t2m",), freq: str = "1h") -> xr.Dataset:
        times = _time_index(start, end, freq)
        if self.mode == "station":
            return self._load_station(times, variables)
        return self._load_grid(times, variables)
