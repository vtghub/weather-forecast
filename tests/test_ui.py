"""Dashboard tests: the runner directly (fast), plus one real-HTTP smoke test."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from weather_forecast.ui.runner import RunError, list_plugins, run_experiment
from weather_forecast.ui.server import _Handler


def station_payload(**overrides):
    payload = {
        "source": {"name": "synthetic", "params": {"mode": "station", "n_stations": 3, "seed": 1}},
        "data": {"start": "2023-01-01", "end": "2023-03-31"},
        "task": {"target": "t2m", "lead_hours": [1, 6, 24]},
        "split": {"train": 0.7, "val": 0.1, "init_every": "12h"},
        "models": ["persistence", "climatology", "ridge_ar"],
        "metrics": ["rmse", "mae", "acc", "crps"],
    }
    payload.update(overrides)
    return payload


def test_list_plugins_shape():
    plugins = list_plugins()
    assert {"data_sources", "models", "metrics", "extras"} <= set(plugins)
    for name in ("persistence", "ridge_ar", "hybrid_physics"):
        assert name in plugins["models"]
    assert set(plugins["extras"]) == {"deep", "boosting"}
    json.dumps(plugins)  # must be JSON-safe


def test_run_experiment_station_end_to_end():
    result = run_experiment(station_payload())
    json.dumps(result)  # no NaN/numpy leakage
    assert result["models"] == ["persistence", "climatology", "ridge_ar"]
    assert set(result["tables"]) == {"rmse", "mae", "acc", "crps"}
    assert result["lead_hours"] == [1.0, 6.0, 24.0]
    # ridge should out-RMSE persistence at the 24h lead on synthetic data
    rmse = result["tables"]["rmse"]
    assert rmse["ridge_ar"][2] < rmse["persistence"][2]
    assert result["skill"] is not None and "ridge_ar" in result["skill"]

    chart = result["chart"]
    assert chart["layout"] == "station"
    assert chart["station"] in chart["stations"]
    assert len(chart["history"]["values"]) == len(chart["history"]["times"])
    assert len(chart["observed_future"]) == 3
    for label in result["models"]:
        f = chart["forecasts"][label]
        assert len(f["mean"]) == 3
        assert f["kind"] in ("deterministic", "gaussian", "ensemble", "quantile")


def test_run_experiment_gaussian_band_present():
    result = run_experiment(station_payload(models=["ridge_ar"]))
    f = result["chart"]["forecasts"]["ridge_ar"]
    assert f["kind"] == "gaussian"
    assert f["lo"] is not None and f["hi"] is not None
    assert all(lo <= hi for lo, hi in zip(f["lo"], f["hi"], strict=True))


def test_run_experiment_deterministic_has_no_band():
    result = run_experiment(station_payload(models=["persistence"]))
    f = result["chart"]["forecasts"]["persistence"]
    assert f["kind"] == "deterministic"
    assert f["lo"] is None and f["hi"] is None


def test_run_experiment_grid_ensemble():
    payload = {
        "source": {"name": "synthetic", "params": {"mode": "grid", "seed": 5}},
        "data": {"start": "2023-03-01", "end": "2023-04-10"},
        "task": {"target": "t2m", "lead_hours": [1, 6]},
        "split": {"train": 0.75, "val": 0.05, "init_every": "12h"},
        "models": [{"name": "persistence"},
                   {"name": "hybrid_physics", "params": {"output": "ensemble", "n_members": 5}}],
        "metrics": ["rmse", "crps", "spread_skill"],
    }
    result = run_experiment(payload)
    json.dumps(result)
    chart = result["chart"]
    assert chart["layout"] == "grid"
    assert chart["station"] is None and chart["stations"] is None
    hyb = chart["forecasts"]["hybrid_physics"]
    assert hyb["kind"] == "ensemble"
    assert hyb["lo"] is not None and hyb["hi"] is not None


def test_run_experiment_station_selection_and_init_time():
    result = run_experiment(station_payload())
    stations = result["chart"]["stations"]
    other = next(s for s in stations if s != result["chart"]["station"])
    result2 = run_experiment(station_payload(station=other))
    assert result2["chart"]["station"] == other

    earlier_init = result["chart"]["available_init_times"][0]
    result3 = run_experiment(station_payload(init_time=earlier_init))
    assert result3["chart"]["init_time"] == earlier_init


def test_run_experiment_unknown_model_raises_run_error():
    with pytest.raises(RunError, match="Unknown model"):
        run_experiment(station_payload(models=["not_a_real_model"]))


def test_run_experiment_bad_init_time_raises_run_error():
    with pytest.raises(RunError, match="init_time"):
        run_experiment(station_payload(init_time="1999-01-01T00:00:00"))


def test_run_experiment_missing_data_raises_run_error():
    with pytest.raises(RunError, match="data"):
        run_experiment({"models": ["persistence"]})


def test_run_experiment_no_models_selected_raises_run_error():
    with pytest.raises(RunError):
        run_experiment(station_payload(models=[]))


@pytest.mark.parametrize("has_lgb", [True])
def test_run_experiment_quantile_gbm(has_lgb):
    pytest.importorskip("lightgbm")
    payload = station_payload(
        source={"name": "synthetic", "params": {"mode": "station", "n_stations": 2, "seed": 33}},
        data={"start": "2022-06-01", "end": "2023-06-30"},
        models=[{"name": "gbm", "params": {"n_estimators": 40}}],
        metrics=["rmse"],
    )
    result = run_experiment(payload)
    f = result["chart"]["forecasts"]["gbm"]
    assert f["kind"] == "quantile"
    assert f["lo"] is not None and f["hi"] is not None


def test_server_http_end_to_end():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_port}"
    try:
        with urllib.request.urlopen(f"{base}/") as resp:
            assert resp.status == 200
            assert b"weather-forecast dashboard" in resp.read()

        with urllib.request.urlopen(f"{base}/health") as resp:
            assert json.load(resp) == {"status": "ok"}

        with urllib.request.urlopen(f"{base}/api/plugins") as resp:
            plugins = json.load(resp)
            assert "models" in plugins

        req = urllib.request.Request(
            f"{base}/api/run",
            data=json.dumps(station_payload(models=["persistence"])).encode(),
            headers={"content-type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            result = json.load(resp)
            assert result["models"] == ["persistence"]

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/no-such-route")
        assert exc_info.value.code == 404

        bad_req = urllib.request.Request(
            f"{base}/api/run", data=b'{"models": ["nope"]}',
            headers={"content-type": "application/json"}, method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req)
        assert exc_info.value.code == 400
        body = json.loads(exc_info.value.read())
        assert "error" in body
    finally:
        httpd.shutdown()
        httpd.server_close()
