import json

import numpy as np
import pandas as pd
import pytest

from weather_forecast.cli import main
from weather_forecast.data.synthetic import SyntheticSource
from weather_forecast.io import load_dataset, load_forecast, save_forecast
from weather_forecast.registry import DATA_SOURCES, MODELS
from weather_forecast.types import ForecastTask, validate_dataset


@pytest.fixture(scope="module")
def fitted_forecast():
    ds = SyntheticSource(mode="station", n_stations=2, seed=4).load(
        "2023-01-01", "2023-02-15", freq="1h"
    )
    task = ForecastTask(target="t2m",
                        lead_times=tuple(pd.Timedelta(hours=h) for h in (1, 6)))
    model = MODELS.create("ridge_ar", task=task).fit(ds)
    init_times = pd.DatetimeIndex(["2023-02-10 00:00", "2023-02-10 12:00"])
    return ds, model.predict(ds, init_times)


def test_pickle_roundtrip(tmp_path, fitted_forecast):
    _, fc = fitted_forecast
    path = save_forecast(fc, tmp_path / "fc.pkl")
    loaded = load_forecast(path)
    assert loaded.kind == fc.kind and loaded.model_name == fc.model_name
    assert loaded.task == fc.task
    np.testing.assert_allclose(loaded.mean().values, fc.mean().values)


def test_netcdf_roundtrip(tmp_path, fitted_forecast):
    pytest.importorskip("h5netcdf")
    _, fc = fitted_forecast
    path = save_forecast(fc, tmp_path / "fc.nc")
    loaded = load_forecast(path)
    assert loaded.kind == "gaussian" and loaded.model_name == "ridge_ar"
    assert loaded.task.lead_times == fc.task.lead_times
    np.testing.assert_allclose(loaded.mean().values, fc.mean().values)
    np.testing.assert_allclose(loaded.spread().values, fc.spread().values)


def test_bad_formats_rejected(tmp_path, fitted_forecast):
    _, fc = fitted_forecast
    with pytest.raises(ValueError, match="unsupported forecast format"):
        save_forecast(fc, tmp_path / "fc.zarr")
    with pytest.raises(ValueError, match="unsupported forecast format"):
        load_forecast(tmp_path / "fc.zarr")
    (tmp_path / "junk.pkl").write_bytes(b"\x80\x04N.")  # pickled None
    with pytest.raises(TypeError, match="does not hold a Forecast"):
        load_forecast(tmp_path / "junk.pkl")


def test_plain_netcdf_is_not_a_forecast(tmp_path, fitted_forecast):
    pytest.importorskip("h5netcdf")
    ds, _ = fitted_forecast
    ds.to_netcdf(tmp_path / "obs.nc", engine="h5netcdf")
    with pytest.raises(ValueError, match="not a weather-forecast forecast file"):
        load_forecast(tmp_path / "obs.nc")


def test_load_dataset_csv_roundtrip(tmp_path):
    ds = SyntheticSource(mode="station", n_stations=3, seed=2).load(
        "2023-01-01", "2023-01-05", freq="1h"
    )
    csv = tmp_path / "obs.csv"
    ds.to_dataframe().reset_index().to_csv(csv, index=False)
    loaded = load_dataset(csv)
    assert validate_dataset(loaded) == "station"
    np.testing.assert_allclose(
        loaded["t2m"].transpose("time", "station").values,
        ds["t2m"].transpose("time", "station").values,
    )
    assert "lat" in loaded.coords and loaded["lat"].dims == ("station",)


def test_load_dataset_grid_csv(tmp_path):
    ds = SyntheticSource(mode="grid", seed=2).load("2023-01-01", "2023-01-03", freq="1h")
    csv = tmp_path / "grid.csv"
    ds.to_dataframe().reset_index().to_csv(csv, index=False)
    loaded = load_dataset(csv)
    assert validate_dataset(loaded) == "grid"
    np.testing.assert_allclose(
        loaded["t2m"].transpose("time", "y", "x").values,
        ds["t2m"].transpose("time", "y", "x").values,
    )


def test_file_source_registered_and_validates(tmp_path):
    assert "file" in DATA_SOURCES
    ds = SyntheticSource(mode="station", n_stations=2, seed=6).load(
        "2023-01-01", "2023-01-10", freq="1h"
    )
    csv = tmp_path / "obs.csv"
    ds.to_dataframe().reset_index().to_csv(csv, index=False)
    src = DATA_SOURCES.create("file", path=str(csv))
    out = src.load("2023-01-02", "2023-01-05")
    assert out["time"].values[0] == np.datetime64("2023-01-02T00:00")
    with pytest.raises(ValueError, match="lacks variables"):
        src.load("2023-01-02", "2023-01-05", variables=["no_such_var"])
    with pytest.raises(ValueError, match="sampled at"):
        src.load("2023-01-02", "2023-01-05", freq="3h")


def test_cli_generate_run_evaluate_loop(tmp_path, capsys):
    """The full artifact loop: generate -> run(file source) -> evaluate."""
    data_csv = tmp_path / "obs.csv"
    assert main(["generate", "--start", "2023-01-01", "--end", "2023-03-31",
                 "--seed", "3", "--out", str(data_csv)]) == 0

    config = tmp_path / "exp.json"
    config.write_text(json.dumps({
        "source": {"name": "file", "params": {"path": str(data_csv)}},
        "data": {"start": "2023-01-01", "end": "2023-03-31"},
        "task": {"target": "t2m", "lead_hours": [1, 6]},
        "split": {"train": 0.7, "val": 0.1, "init_every": "12h"},
        "models": ["persistence", "climatology"],
        "metrics": ["rmse", "crps"],
    }))
    out_dir = tmp_path / "run"
    assert main(["run", str(config), "--output", str(out_dir)]) == 0
    saved = sorted(p.name for p in out_dir.glob("forecast_*"))
    assert len(saved) == 2 and saved[0].startswith("forecast_climatology")

    forecast_files = [str(p) for p in sorted(out_dir.glob("forecast_*"))]
    capsys.readouterr()
    assert main(["evaluate", *forecast_files,
                 "--truth", str(data_csv), "--train", str(data_csv),
                 "--metrics", "rmse,acc,crps",
                 "--output", str(tmp_path / "eval")]) == 0
    out = capsys.readouterr().out
    assert "== rmse ==" in out and "== acc ==" in out
    assert "climatology" in out and "persistence" in out
    assert (tmp_path / "eval" / "evaluation.csv").exists()


def test_cli_evaluate_without_train_skips_acc(tmp_path, capsys, fitted_forecast):
    ds, fc = fitted_forecast
    fc_path = save_forecast(fc, tmp_path / "fc.pkl")
    truth_csv = tmp_path / "truth.csv"
    ds.to_dataframe().reset_index().to_csv(truth_csv, index=False)
    assert main(["evaluate", str(fc_path), "--truth", str(truth_csv),
                 "--metrics", "rmse,acc"]) == 0
    out = capsys.readouterr().out
    assert "acc skipped" in out and "== rmse ==" in out
