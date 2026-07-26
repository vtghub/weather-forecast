"""Supervised feature/target construction for station (tabular) models.

Leakage rules, enforced by construction and by tests:

- every feature at row time ``t`` is a function of data at times ``<= t``
  (lags shift backward, rolling windows end at and include ``t``);
- the target is the variable at ``t + lead`` and appears nowhere in the
  features.

Grid models consume raw fields directly and don't come through here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import xarray as xr


@dataclass(frozen=True)
class FeatureConfig:
    """Which features to build (all windows/lags in base-frequency steps)."""

    lags: tuple[int, ...] = (0, 1, 2, 3, 6, 12, 24)
    rolling: tuple[int, ...] = (3, 24)
    calendar: bool = True
    covariates: tuple[str, ...] = ()

    def __post_init__(self):
        if any(k < 0 for k in self.lags):
            raise ValueError("lags must be >= 0 (0 = current value)")
        if any(w < 2 for w in self.rolling):
            raise ValueError("rolling windows must be >= 2 steps")
        if 0 not in self.lags:
            raise ValueError("lag 0 (the current value) must be included")


def _wide(ds: xr.Dataset, var: str) -> pd.DataFrame:
    """Variable as a (time × station) frame; single-column for stationless data."""
    da = ds[var]
    if "station" in da.dims:
        return da.transpose("time", "station").to_pandas()
    return da.to_pandas().to_frame(name="__series__")


def _stack(frame: pd.DataFrame) -> pd.Series:
    # manual row-major stack: stable across pandas' stack() API changes
    idx = pd.MultiIndex.from_product([frame.index, frame.columns], names=["time", "station"])
    return pd.Series(frame.values.reshape(-1), index=idx)


def build_features(
    ds: xr.Dataset,
    target: str,
    config: FeatureConfig | None = None,
) -> pd.DataFrame:
    """Design matrix X indexed by ``(time, station)``; ``time`` is the issue time.

    Rows with NaN (lag/rolling spin-up) are dropped. Usable at predict time —
    it never looks past the issue time, so no targets are involved.
    """
    config = config or FeatureConfig()
    wide = _wide(ds, target)
    features: dict[str, pd.DataFrame] = {}
    for k in config.lags:
        features[f"{target}_lag{k}"] = wide.shift(k)
    for w in config.rolling:
        features[f"{target}_roll{w}"] = wide.rolling(w, min_periods=w).mean()
    for cov in config.covariates:
        features[f"{cov}_lag0"] = _wide(ds, cov)

    X = pd.DataFrame({name: _stack(frame) for name, frame in features.items()})

    if config.calendar:
        times = X.index.get_level_values("time")
        hod = times.hour + times.minute / 60.0
        doy = times.dayofyear + hod / 24.0
        X["hour_sin"] = np.sin(2 * np.pi * hod / 24.0)
        X["hour_cos"] = np.cos(2 * np.pi * hod / 24.0)
        X["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        X["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    return X.loc[X.notna().all(axis=1)]


def make_supervised(
    ds: xr.Dataset,
    target: str,
    lead_steps: int,
    config: FeatureConfig | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build the design matrix X and target y for one lead time.

    Returns ``X`` indexed by ``(time, station)`` — ``time`` is the *issue*
    time — and ``y`` holding the target at ``time + lead_steps``. Rows with
    any NaN (window spin-up, series end) are dropped from both.
    """
    if lead_steps < 1:
        raise ValueError("lead_steps must be >= 1")
    X = build_features(ds, target, config)
    y = _stack(_wide(ds, target).shift(-lead_steps)).rename(target)
    y = y.loc[X.index]
    keep = y.notna()
    return X.loc[keep], y.loc[keep]
