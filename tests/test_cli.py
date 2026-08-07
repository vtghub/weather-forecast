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


def _fixture_payload(name):
    return json.loads((Path(__file__).parent / "fixtures" / name).read_text())


def test_cli_geocode(monkeypatch, capsys):
    import weather_forecast.geocoding as geocoding

    monkeypatch.setattr(geocoding, "_urllib_transport",
                        lambda url: _fixture_payload("zippopotam_us_90210.json"))
    assert main(["geocode", "90210", "US"]) == 0
    out = capsys.readouterr().out
    assert "Beverly Hills" in out and "34.1030" in out


def test_cli_lookup_by_zip(monkeypatch, capsys, tmp_path):
    import weather_forecast.data.open_meteo as open_meteo
    import weather_forecast.geocoding as geocoding

    monkeypatch.setattr(geocoding, "_urllib_transport",
                        lambda url: _fixture_payload("zippopotam_us_90210.json"))
    monkeypatch.setattr(open_meteo, "_urllib_transport",
                        lambda url: _fixture_payload("open_meteo_archive.json"))

    out_csv = tmp_path / "lookup.csv"
    assert main(["lookup", "--zip", "90210", "--country", "US", "--endpoint", "archive",
                 "--start", "2024-01-01", "--end", "2024-01-01 05:00",
                 "--out", str(out_csv)]) == 0
    out = capsys.readouterr().out
    assert "Beverly Hills" in out
    assert out_csv.exists()
    assert len(pd.read_csv(out_csv)) == 6


def test_cli_lookup_by_latlon(monkeypatch, capsys):
    import weather_forecast.data.open_meteo as open_meteo

    monkeypatch.setattr(open_meteo, "_urllib_transport",
                        lambda url: _fixture_payload("open_meteo_archive.json"))
    assert main(["lookup", "--latitude", "52.52", "--longitude", "13.41",
                 "--endpoint", "archive", "--start", "2024-01-01",
                 "--end", "2024-01-01 05:00"]) == 0
    assert "52.5200" in capsys.readouterr().out


def test_cli_lookup_requires_zip_xor_latlon():
    with pytest.raises(SystemExit):
        main(["lookup"])
    with pytest.raises(SystemExit):
        main(["lookup", "--zip", "90210", "--latitude", "1", "--longitude", "2"])
    with pytest.raises(SystemExit):
        main(["lookup", "--zip", "90210"])
    with pytest.raises(SystemExit):
        main(["lookup", "--latitude", "1"])


def test_cli_conditions_arg_parsing():
    from weather_forecast.cli import build_parser

    args = build_parser().parse_args(["conditions", "--zip", "90210", "--country", "US"])
    assert (args.zip, args.country, args.hours) == ("90210", "US", 48)

    args = build_parser().parse_args([
        "conditions", "--latitude", "1", "--longitude", "2",
        "--hours", "12", "--model", "ecmwf_ifs025",
    ])
    assert (args.latitude, args.longitude, args.hours, args.model) == (1.0, 2.0, 12, "ecmwf_ifs025")


def test_cli_conditions_requires_zip_xor_latlon():
    with pytest.raises(SystemExit):
        main(["conditions"])
    with pytest.raises(SystemExit):
        main(["conditions", "--zip", "90210", "--latitude", "1", "--longitude", "2"])
    with pytest.raises(SystemExit):
        main(["conditions", "--zip", "90210"])
    with pytest.raises(SystemExit):
        main(["conditions", "--latitude", "1"])


def test_cli_conditions_by_latlon(monkeypatch, capsys):
    import weather_forecast.data.open_meteo as open_meteo

    monkeypatch.setattr(open_meteo, "_urllib_transport",
                        lambda url: _fixture_payload("open_meteo_forecast_local_tz.json"))
    monkeypatch.setattr(pd.Timestamp, "now",
                        classmethod(lambda cls, tz=None: pd.Timestamp("2024-04-10T17:00:00Z")))

    assert main(["conditions", "--latitude", "40.7128", "--longitude", "-74.006",
                 "--hours", "24"]) == 0
    out = capsys.readouterr().out
    assert "America/New_York" in out
    assert "daily summaries" in out


def test_cli_conditions_reports_service_error(monkeypatch, capsys):
    import weather_forecast.data.open_meteo as open_meteo

    def failing_transport(url):
        raise OSError("network unreachable")

    monkeypatch.setattr(open_meteo, "_urllib_transport", failing_transport)
    assert main(["conditions", "--latitude", "0", "--longitude", "0"]) == 1
    assert "error:" in capsys.readouterr().err
