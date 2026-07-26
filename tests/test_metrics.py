import math

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from tests.conftest import make_deterministic_forecast
from weather_forecast.climatology import Climatology
from weather_forecast.evaluation import Evaluator
from weather_forecast.metrics import _math
from weather_forecast.metrics.probabilistic import crps_ensemble, crps_gaussian, crps_quantile
from weather_forecast.registry import METRICS
from weather_forecast.types import Forecast

INIT = pd.DatetimeIndex(["2024-01-05 00:00", "2024-01-06 12:00"])


# ---------------------------------------------------------------- math helpers
def test_erf_matches_stdlib():
    xs = np.linspace(-4, 4, 101)
    np.testing.assert_allclose(_math.erf(xs), [math.erf(x) for x in xs], rtol=0, atol=1e-15)


def test_norm_cdf_reference_values():
    assert _math.norm_cdf(0.0) == pytest.approx(0.5)
    assert float(_math.norm_cdf(1.959963984540054)) == pytest.approx(0.975, abs=1e-12)


def test_norm_ppf_roundtrip_and_references():
    ps = np.linspace(0.001, 0.999, 199)
    np.testing.assert_allclose(_math.norm_cdf(_math.norm_ppf(ps)), ps, atol=1e-12)
    assert _math.norm_ppf(0.5) == pytest.approx(0.0, abs=1e-15)
    assert _math.norm_ppf(0.975) == pytest.approx(1.959963984540054, abs=1e-9)
    assert _math.norm_ppf(0.0) == -math.inf and _math.norm_ppf(1.0) == math.inf
    with pytest.raises(ValueError):
        _math.norm_ppf(-0.1)


# ------------------------------------------------------------- deterministic
def test_rmse_mae_bias_of_constant_offset(task, station_truth):
    fc = make_deterministic_forecast(task, station_truth, INIT, offset=2.0)
    for name, expected in [("rmse", 2.0), ("mae", 2.0), ("bias", 2.0)]:
        values = METRICS.get(name)(fc, station_truth)
        assert values.dims == ("lead_time",)
        np.testing.assert_allclose(values.values, expected, rtol=1e-12)
    fc_neg = make_deterministic_forecast(task, station_truth, INIT, offset=-1.5)
    np.testing.assert_allclose(METRICS.get("bias")(fc_neg, station_truth).values, -1.5)


def test_acc_perfect_forecast_is_one(task, station_truth):
    clim = Climatology.fit(station_truth, "t2m")
    fc = make_deterministic_forecast(task, station_truth, INIT)
    values = METRICS.get("acc")(fc, station_truth, climatology=clim)
    np.testing.assert_allclose(values.values, 1.0, atol=1e-10)


def test_acc_requires_climatology(task, station_truth):
    fc = make_deterministic_forecast(task, station_truth, INIT)
    with pytest.raises(ValueError, match="climatology"):
        METRICS.get("acc")(fc, station_truth)


# -------------------------------------------------------------------- CRPS
def test_crps_ensemble_hand_computed():
    members = xr.DataArray([0.0, 2.0], dims="member")
    obs = xr.DataArray(1.0)
    # E|X-y| = 1; 0.5 E|X-X'| = 0.5 * (0+2+2+0)/4 = 0.5
    assert float(crps_ensemble(members, obs)) == pytest.approx(0.5)
    # perfectly sharp and correct ensemble scores 0
    sharp = xr.DataArray([1.0, 1.0], dims="member")
    assert float(crps_ensemble(sharp, obs)) == pytest.approx(0.0)


def test_crps_gaussian_reference_value():
    # CRPS(N(0,1), y=0) = (sqrt(2)-1)/sqrt(pi)
    mu = xr.DataArray(0.0)
    sigma = xr.DataArray(1.0)
    obs = xr.DataArray(0.0)
    expected = (math.sqrt(2) - 1) / math.sqrt(math.pi)
    assert float(crps_gaussian(mu, sigma, obs)) == pytest.approx(expected, abs=1e-12)
    # scale equivariance: CRPS(N(0, s), 0) = s * CRPS(N(0,1), 0)
    assert float(crps_gaussian(mu, xr.DataArray(3.0), obs)) == pytest.approx(3 * expected)


def test_crps_quantile_approximates_gaussian_crps():
    qs = np.linspace(0.01, 0.99, 99)
    qf = xr.DataArray(_math.norm_ppf(qs), dims="quantile", coords={"quantile": qs})
    obs = xr.DataArray(0.7)
    approx = float(crps_quantile(qf, obs))
    exact = float(crps_gaussian(xr.DataArray(0.0), xr.DataArray(1.0), obs))
    assert approx == pytest.approx(exact, abs=0.02)


def test_crps_deterministic_equals_mae(task, station_truth):
    fc = make_deterministic_forecast(task, station_truth, INIT, offset=1.2)
    crps_v = METRICS.get("crps")(fc, station_truth)
    mae_v = METRICS.get("mae")(fc, station_truth)
    np.testing.assert_allclose(crps_v.values, mae_v.values)


def _ensemble_forecast(task, truth, init, spread_sigma, n_members=51, seed=0):
    base = make_deterministic_forecast(task, truth, init)
    rng = np.random.default_rng(seed)
    center = base.data["t2m"].values[..., None]
    members = center + rng.normal(0, spread_sigma, size=center.shape[:-1] + (n_members,))
    ds = base.data.copy()
    ds["t2m"] = (
        base.data["t2m"].dims + ("member",),
        members,
    )
    ds = ds.assign_coords(member=np.arange(n_members))
    return Forecast(data=ds, kind="ensemble", task=task, model_name="ens")


def test_crps_ensemble_via_registry_beats_wide_ensemble(task, station_truth):
    """A sharp centered ensemble must out-CRPS a needlessly wide one."""
    sharp = _ensemble_forecast(task, station_truth, INIT, spread_sigma=0.3)
    wide = _ensemble_forecast(task, station_truth, INIT, spread_sigma=3.0)
    crps_sharp = METRICS.get("crps")(sharp, station_truth).values
    crps_wide = METRICS.get("crps")(wide, station_truth).values
    assert (crps_sharp < crps_wide).all()


def test_spread_skill_reliable_ensemble_near_one(task, station_truth):
    """Ensemble whose spread equals its error distribution → ratio ≈ 1."""
    rng = np.random.default_rng(3)
    # many init times: the per-lead RMSE needs a decent sample to be stable
    inits = pd.date_range("2024-01-01 06:00", "2024-01-09 00:00", freq="3h")
    base = make_deterministic_forecast(task, station_truth, inits)
    sigma = 1.0
    center = base.data["t2m"].values + rng.normal(0, sigma, base.data["t2m"].shape)
    n = 41
    members = center[..., None] + rng.normal(0, sigma, size=center.shape + (n,))
    ds = base.data.copy()
    ds["t2m"] = (base.data["t2m"].dims + ("member",), members)
    ds = ds.assign_coords(member=np.arange(n))
    fc = Forecast(data=ds, kind="ensemble", task=task, model_name="ens")
    ratio = METRICS.get("spread_skill")(fc, station_truth).values
    assert 0.7 < ratio.mean() < 1.3


def test_spread_skill_deterministic_is_zero(task, station_truth):
    fc = make_deterministic_forecast(task, station_truth, INIT, offset=1.0)
    np.testing.assert_allclose(METRICS.get("spread_skill")(fc, station_truth).values, 0.0)


# ---------------------------------------------------------------- evaluator
def test_evaluator_report_tables_and_skill(task, station_truth):
    clim_model_fc = make_deterministic_forecast(task, station_truth, INIT, offset=4.0)
    good_fc = make_deterministic_forecast(task, station_truth, INIT, offset=1.0)
    clim = Climatology.fit(station_truth, "t2m")
    ev = Evaluator(metrics=["rmse", "mae", "bias", "acc", "crps"], climatology=clim)
    report = ev.evaluate({"climatology": clim_model_fc, "good": good_fc}, station_truth)

    frame = report.to_frame()
    assert set(frame.columns) == {"model", "metric", "lead_time", "value"}
    assert len(frame) == 2 * 5 * len(task.lead_times)

    table = report.table("rmse")
    assert list(table.index) == ["climatology", "good"]
    assert table.shape == (2, len(task.lead_times))
    np.testing.assert_allclose(table.loc["good"].values, 1.0, rtol=1e-10)

    skill = report.skill("rmse", reference="climatology")
    np.testing.assert_allclose(skill.loc["good"].values, 0.75, rtol=1e-10)
    np.testing.assert_allclose(skill.loc["climatology"].values, 0.0, atol=1e-12)

    text = report.summary()
    assert "== rmse ==" in text and "good" in text


def test_evaluator_unknown_metric_fails_fast():
    with pytest.raises(KeyError):
        Evaluator(metrics=["not_a_metric"])


def test_evaluator_save(tmp_path, task, station_truth):
    fc = make_deterministic_forecast(task, station_truth, INIT, offset=1.0)
    report = Evaluator(metrics=["rmse"]).evaluate({"m": fc}, station_truth)
    path = report.save(tmp_path)
    saved = pd.read_csv(path)
    assert set(saved.columns) == {"model", "metric", "lead_hours", "value"}
    assert len(saved) == len(task.lead_times)
