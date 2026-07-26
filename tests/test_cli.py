import json
from pathlib import Path

import pandas as pd
import pytest

from weather_forecast.cli import main
from weather_forecast.config import ExperimentConfig
from weather_forecast.pipeline import Experiment

EXAMPLES = Path(__file__).parent.parent / "examples"


def small_config_dict(tmp_path=None, mode="station"):
    return {
        "source": {"name": "synthetic",
                   "params": {"mode": mode, "n_stations": 3, "seed": 1}},
        "data": {"start": "2023-01-01", "end": "2023-02-28"},
        "task": {"target": "t2m", "lead_hours": [1, 6]},
        "split": {"train": 0.7, "val": 0.1, "init_every": "12h"},
        "models": ["persistence", "climatology"],
        "metrics": ["rmse", "crps"],
        **({"output_dir": str(tmp_path)} if tmp_path else {}),
    }


def test_config_from_toml_file():
    config = ExperimentConfig.from_file(EXAMPLES / "experiment.toml")
    assert config.source.name == "synthetic"
    assert config.source.params["n_stations"] == 5
    assert [m.name for m in config.models] == ["persistence", "climatology", "ridge_ar"]
    assert config.models[2].params == {"alpha": 1.0}
    assert config.task.lead_times[-1] == pd.Timedelta("24h")


def test_config_validation_errors(tmp_path):
    with pytest.raises(ValueError, match="start and end"):
        ExperimentConfig.from_dict({"source": "synthetic", "models": ["persistence"]})
    with pytest.raises(ValueError, match="models"):
        ExperimentConfig.from_dict(
            {"source": "synthetic", "data": {"start": "a", "end": "b"}}
        )
    bad = tmp_path / "config.yaml"
    bad.write_text("nope")
    with pytest.raises(ValueError, match="unsupported config format"):
        ExperimentConfig.from_file(bad)


def test_experiment_runs_and_saves(tmp_path):
    config = ExperimentConfig.from_dict(small_config_dict(tmp_path))
    report = Experiment(config).run()
    frame = report.to_frame()
    assert set(frame["model"]) == {"persistence", "climatology"}
    assert set(frame["metric"]) == {"rmse", "crps"}
    assert (tmp_path / "evaluation.csv").exists()


def test_cli_list_plugins(capsys):
    assert main(["list-plugins"]) == 0
    out = capsys.readouterr().out
    for expected in ("synthetic", "open_meteo", "persistence", "ridge_ar",
                     "hybrid_physics", "rmse", "crps"):
        assert expected in out


def test_cli_generate(tmp_path, capsys):
    out_file = tmp_path / "data.csv"
    code = main(["generate", "--start", "2023-01-01", "--end", "2023-01-03",
                 "--out", str(out_file)])
    assert code == 0
    frame = pd.read_csv(out_file)
    assert {"time", "station", "t2m"} <= set(frame.columns)
    assert len(frame) == 49 * 5  # hourly inclusive range x default 5 stations


def test_cli_run_json_config(tmp_path, capsys):
    config_path = tmp_path / "exp.json"
    config_path.write_text(json.dumps(small_config_dict()))
    assert main(["run", str(config_path), "--output", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "== rmse ==" in out
    assert "persistence" in out
    assert (tmp_path / "out" / "evaluation.csv").exists()


def test_cli_demo_station(capsys):
    assert main(["demo", "--kind", "station", "--seed", "7"]) == 0
    out = capsys.readouterr().out
    assert "station demo" in out
    assert "ridge_ar" in out
    assert "== skill" in out


def test_cli_serve_arg_parsing():
    from weather_forecast.cli import build_parser

    args = build_parser().parse_args(["serve"])
    assert (args.host, args.port, args.no_browser) == ("127.0.0.1", 8765, False)
    args = build_parser().parse_args(["serve", "--host", "0.0.0.0", "--port", "9000", "--no-browser"])
    assert (args.host, args.port, args.no_browser) == ("0.0.0.0", 9000, True)
