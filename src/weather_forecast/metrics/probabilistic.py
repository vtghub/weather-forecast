"""Probabilistic verification: CRPS and spread–skill.

``crps`` dispatches on the forecast kind so every model gets a comparable
score: the Hersbach ensemble estimator for ensembles, the Gaussian closed
form for gaussian output, a quantile-decomposition approximation for quantile
output, and the degenerate case (CRPS = MAE) for deterministic forecasts.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from weather_forecast.metrics import _math
from weather_forecast.metrics.deterministic import prepare, reduce_dims
from weather_forecast.registry import METRICS
from weather_forecast.types import Forecast, align_truth


def crps_ensemble(members: xr.DataArray, obs: xr.DataArray, dim: str = "member") -> xr.DataArray:
    """Hersbach/energy-form estimator: E|X-y| - 0.5 E|X-X'| (pointwise)."""
    term1 = abs(members - obs).mean(dim)
    m2 = members.rename({dim: f"{dim}2"})
    term2 = 0.5 * abs(members - m2).mean([dim, f"{dim}2"])
    return term1 - term2


def crps_gaussian(mu: xr.DataArray, sigma: xr.DataArray, obs: xr.DataArray) -> xr.DataArray:
    """Closed form for N(mu, sigma^2) (pointwise)."""
    sigma = sigma.where(sigma > 0)
    z = (obs - mu) / sigma
    z_vals = z.values
    cdf = xr.DataArray(_math.norm_cdf(z_vals), coords=z.coords, dims=z.dims)
    pdf = xr.DataArray(_math.norm_pdf(z_vals), coords=z.coords, dims=z.dims)
    return sigma * (z * (2 * cdf - 1) + 2 * pdf - 1.0 / np.sqrt(np.pi))


def crps_quantile(qforecast: xr.DataArray, obs: xr.DataArray) -> xr.DataArray:
    """Approximate CRPS as twice the mean pinball loss over the quantile levels."""
    q = qforecast["quantile"]
    err = obs - qforecast
    pinball = xr.where(err >= 0, q * err, (q - 1) * err)
    return 2.0 * pinball.mean("quantile")


@METRICS.register("crps")
def crps(forecast: Forecast, truth: xr.Dataset, **_) -> xr.DataArray:
    obs = align_truth(forecast, truth)
    target = forecast.task.target
    if forecast.kind == "ensemble":
        pointwise = crps_ensemble(forecast.data[target], obs)
    elif forecast.kind == "gaussian":
        pointwise = crps_gaussian(
            forecast.data[f"{target}_mean"], forecast.data[f"{target}_std"], obs
        )
    elif forecast.kind == "quantile":
        pointwise = crps_quantile(forecast.data[target], obs)
    else:  # deterministic: CRPS degenerates to absolute error
        pointwise = abs(forecast.mean() - obs)
    pointwise = pointwise.where(obs.notnull())
    return pointwise.mean(reduce_dims(pointwise), skipna=True).rename("crps")


@METRICS.register("spread_skill")
def spread_skill(forecast: Forecast, truth: xr.Dataset, **_) -> xr.DataArray:
    """Spread/skill ratio per lead time (≈1 for a reliable ensemble).

    Spread is the ensemble/gaussian standard deviation (with the (n+1)/n
    small-ensemble inflation for ensembles); skill is the RMSE of the central
    forecast. Deterministic forecasts score 0 by definition.
    """
    f, o = prepare(forecast, truth)
    dims = reduce_dims(f)
    rmse = np.sqrt(((f - o) ** 2).mean(dims, skipna=True))
    var = (forecast.spread() ** 2).where(o.notnull()).mean(dims, skipna=True)
    if forecast.kind == "ensemble" and forecast.n_members:
        n = forecast.n_members
        var = var * (n + 1) / n
    return (np.sqrt(var) / rmse.where(rmse > 0)).fillna(0.0).rename("spread_skill")
