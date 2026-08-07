"""Command-line interface.

Commands: ``list-plugins``, ``generate``, ``run <config>``, ``demo``,
``evaluate`` (saved forecast files vs. an observations file), ``serve``
(local web dashboard for day-to-day use), ``geocode`` and ``lookup``
(zip/postal-code-based location and weather lookup via Open-Meteo), and
``conditions`` (low-latency current + hourly/daily forecast via
:mod:`weather_forecast.service`).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import weather_forecast
from weather_forecast.compat import has_lightgbm, has_torch
from weather_forecast.config import ExperimentConfig, PluginSpec
from weather_forecast.registry import DATA_SOURCES, METRICS, MODELS


def _cmd_list_plugins(_args) -> int:
    for title, registry in (
        ("data sources", DATA_SOURCES),
        ("models", MODELS),
        ("metrics", METRICS),
    ):
        print(f"{title}:")
        for name in registry.available():
            print(f"  - {name}")
    if not has_torch():
        print('\n(deep-learning models hidden: pip install "weather-forecast[deep]")')
    return 0


def _cmd_generate(args) -> int:
    source = DATA_SOURCES.create("synthetic", mode=args.mode, seed=args.seed)
    ds = source.load(args.start, args.end, freq=args.freq)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame = ds.to_dataframe().reset_index()
    frame.to_csv(out, index=False, date_format="%Y-%m-%d %H:%M:%S")
    print(f"wrote {len(frame)} rows ({args.mode} mode) to {out}")
    return 0


def _cmd_run(args) -> int:
    from weather_forecast.pipeline import Experiment

    config = ExperimentConfig.from_file(args.config)
    if args.output:
        config.output_dir = Path(args.output)
    report = Experiment(config).run()
    print(report.summary())
    _print_skill(report)
    return 0


def _cmd_evaluate(args) -> int:
    from weather_forecast.climatology import Climatology
    from weather_forecast.evaluation import Evaluator
    from weather_forecast.io import load_dataset, load_forecast

    truth = load_dataset(args.truth)
    forecasts = {}
    for path in args.forecasts:
        forecast = load_forecast(path)
        label = forecast.model_name
        if label in forecasts:  # same model evaluated twice -> disambiguate
            label = f"{label}:{Path(path).stem}"
        forecasts[label] = forecast

    metrics = args.metrics.split(",")
    climatology = None
    if args.train:
        target = next(iter(forecasts.values())).task.target
        climatology = Climatology.fit(load_dataset(args.train), target)
    elif "acc" in metrics:
        print("note: acc skipped (pass --train <file> to fit a climatology)")
        metrics = [m for m in metrics if m != "acc"]

    report = Evaluator(metrics=metrics, climatology=climatology).evaluate(forecasts, truth)
    print(report.summary())
    _print_skill(report)
    if args.output:
        print(f"saved {report.save(args.output)}")
    return 0


def _print_skill(report, reference: str = "climatology") -> None:
    frame = report.to_frame()
    if "rmse" in frame["metric"].values and reference in frame["model"].values:
        print(f"== skill (1 - rmse/rmse[{reference}]; positive = better) ==")
        print(report.skill("rmse", reference=reference).to_string(
            float_format=lambda v: f"{v:8.3f}"))
        print()


def _demo_config(kind: str, seed: int, output_dir: str | None) -> ExperimentConfig:
    if kind == "station":
        models = [
            PluginSpec("persistence"),
            PluginSpec("climatology"),
            PluginSpec("ridge_ar"),
        ]
        if has_torch():
            models.append(PluginSpec("mlp"))
        if has_lightgbm():
            models.append(PluginSpec("gbm"))
        source = PluginSpec("synthetic", {"mode": "station", "n_stations": 5, "seed": seed})
        start, end = "2022-07-01", "2023-06-30"  # full seasonal cycle in training
    else:
        models = [
            PluginSpec("persistence"),
            PluginSpec("climatology"),
            PluginSpec("hybrid_physics", {"output": "ensemble", "n_members": 8}),
        ]
        if has_torch():
            models.append(PluginSpec("grid_pinn"))
        source = PluginSpec("synthetic", {"mode": "grid", "seed": seed})
        start, end = "2023-03-01", "2023-04-30"
    raw = {
        "source": {"name": source.name, "params": source.params},
        "data": {"start": start, "end": end},
        "task": {"target": "t2m", "lead_hours": [1, 3, 6, 12, 24]},
        "split": {"train": 0.7, "val": 0.1, "init_every": "6h"},
        "models": [{"name": m.name, "params": m.params} for m in models],
        "metrics": ["rmse", "mae", "bias", "acc", "crps", "spread_skill"],
    }
    config = ExperimentConfig.from_dict(raw)
    if output_dir:
        config.output_dir = Path(output_dir) / kind
    return config


def _cmd_geocode(args) -> int:
    from weather_forecast.geocoding import Geocoder

    result = Geocoder().lookup(args.zip, args.country)
    state = f", {result.state}" if result.state else ""
    print(
        f"{result.zip_code}, {result.country_code}: {result.place_name}{state} "
        f"({result.latitude:.4f}, {result.longitude:.4f})"
    )
    return 0


def _cmd_lookup(args) -> int:
    import pandas as pd

    if (args.zip is None) == (args.latitude is None):
        raise SystemExit("lookup needs either --zip and --country, or --latitude and --longitude")
    if args.zip is not None and args.country is None:
        raise SystemExit("--zip requires --country")
    if args.latitude is not None and args.longitude is None:
        raise SystemExit("--latitude requires --longitude")

    params = (
        {"zip_code": args.zip, "country": args.country}
        if args.zip is not None
        else {"latitude": args.latitude, "longitude": args.longitude}
    )
    source = DATA_SOURCES.create("open_meteo", endpoint=args.endpoint, **params)

    today = pd.Timestamp.now().normalize()
    if args.endpoint == "forecast":
        default_start = today - pd.Timedelta(days=1)
        default_end = today + pd.Timedelta(days=args.days)
    else:  # the archive lags real time by several days
        default_end = today - pd.Timedelta(days=6)
        default_start = default_end - pd.Timedelta(days=args.days)
    start = args.start or default_start.strftime("%Y-%m-%d")
    end = args.end or default_end.strftime("%Y-%m-%d")

    ds = source.load(start, end, variables=args.variables.split(","))
    where = f"{source.place_name} " if source.place_name else ""
    print(f"{args.endpoint} for {where}({source.latitude:.4f}, {source.longitude:.4f}), "
         f"{start}..{end}:\n")
    frame = ds.to_dataframe().reset_index().drop(columns=["station", "lat", "lon"], errors="ignore")
    print(frame.to_string(index=False))

    if args.out:
        frame.to_csv(args.out, index=False, date_format="%Y-%m-%d %H:%M:%S")
        print(f"\nwrote {len(frame)} rows to {args.out}")
    return 0


def _cmd_conditions(args) -> int:
    from weather_forecast.service import ServiceError, get_location_forecast

    if (args.zip is None) == (args.latitude is None):
        raise SystemExit("conditions needs either --zip and --country, or --latitude and --longitude")
    if args.zip is not None and args.country is None:
        raise SystemExit("--zip requires --country")
    if args.latitude is not None and args.longitude is None:
        raise SystemExit("--latitude requires --longitude")

    params = (
        {"zip_code": args.zip, "country": args.country}
        if args.zip is not None
        else {"latitude": args.latitude, "longitude": args.longitude}
    )
    try:
        forecast = get_location_forecast(
            **params,
            variables=args.variables.split(","),
            hours_ahead=args.hours,
            model=args.model,
        )
    except ServiceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    where = f"{forecast.place_name} " if forecast.place_name else ""
    tz = f" ({forecast.timezone})" if forecast.timezone else ""
    print(f"conditions for {where}({forecast.latitude:.4f}, {forecast.longitude:.4f}){tz}\n")
    print(f"now ({forecast.current.time}):")
    for name, value in forecast.current.values.items():
        print(f"  {name}: {value}")
    print(f"\n{len(forecast.hourly)}h hourly forecast, {len(forecast.daily)} daily summaries:")
    for day in forecast.daily:
        print(f"  {day.date}: high={day.high} low={day.low} precip_total={day.precip_total}")
    return 0


def _cmd_serve(args) -> int:
    from weather_forecast.ui import run_server

    run_server(host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


def _cmd_demo(args) -> int:
    from weather_forecast.pipeline import Experiment

    kinds = ["station", "grid"] if args.kind == "both" else [args.kind]
    for kind in kinds:
        print(f"\n########## {kind} demo (synthetic data, seed={args.seed}) ##########\n")
        config = _demo_config(kind, args.seed, args.output)
        report = Experiment(config).run()
        print(report.summary())
        _print_skill(report)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="weather-forecast",
        description="Modular, plug-and-play weather forecasting framework.",
    )
    parser.add_argument("--version", action="version", version=weather_forecast.__version__)
    parser.add_argument("-v", "--verbose", action="store_true", help="info-level logging")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list-plugins", help="show registered sources, models, metrics")

    p_gen = sub.add_parser("generate", help="write synthetic data to CSV")
    p_gen.add_argument("--mode", choices=["station", "grid"], default="station")
    p_gen.add_argument("--start", default="2023-01-01")
    p_gen.add_argument("--end", default="2023-03-31")
    p_gen.add_argument("--freq", default="1h")
    p_gen.add_argument("--seed", type=int, default=0)
    p_gen.add_argument("--out", default="synthetic.csv")

    p_run = sub.add_parser("run", help="run an experiment from a TOML/JSON config")
    p_run.add_argument("config")
    p_run.add_argument("--output", help="directory for evaluation.csv")

    p_demo = sub.add_parser("demo", help="self-contained comparison on synthetic data")
    p_demo.add_argument("--kind", choices=["station", "grid", "both"], default="both")
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--output", help="directory for evaluation CSVs + forecast files")

    p_eval = sub.add_parser("evaluate", help="score saved forecast files against observations")
    p_eval.add_argument("forecasts", nargs="+", help="forecast files (.nc or .pkl)")
    p_eval.add_argument("--truth", required=True, help="observations file (.csv or .nc)")
    p_eval.add_argument("--train", help="training-period observations to fit the acc/skill climatology")
    p_eval.add_argument("--metrics", default="rmse,mae,bias,crps")
    p_eval.add_argument("--output", help="directory for evaluation.csv")

    p_serve = sub.add_parser("serve", help="launch the local web dashboard for daily use")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--no-browser", action="store_true", help="don't auto-open a browser tab")

    p_geo = sub.add_parser("geocode", help="resolve a zip/postal code to coordinates")
    p_geo.add_argument("zip", help="zip/postal code, e.g. 90210")
    p_geo.add_argument("country", help="2-letter ISO country code, e.g. US")

    p_lookup = sub.add_parser(
        "lookup", help="fetch real Open-Meteo data for a zip code or lat/lon (needs network)"
    )
    p_lookup.add_argument("--zip", help="zip/postal code, e.g. 90210")
    p_lookup.add_argument("--country", help="2-letter ISO country code, required with --zip")
    p_lookup.add_argument("--latitude", type=float)
    p_lookup.add_argument("--longitude", type=float)
    p_lookup.add_argument("--endpoint", choices=["forecast", "archive"], default="forecast")
    p_lookup.add_argument("--days", type=int, default=7,
                          help="how many days ahead (forecast) or back (archive)")
    p_lookup.add_argument("--start", help="override the computed start date (YYYY-MM-DD)")
    p_lookup.add_argument("--end", help="override the computed end date (YYYY-MM-DD)")
    p_lookup.add_argument("--variables", default="t2m",
                          help="comma-separated: t2m,rh2m,wind_speed,precip,pressure")
    p_lookup.add_argument("--out", help="also write the result to this CSV path")

    p_cond = sub.add_parser(
        "conditions", help="low-latency current + hourly/daily forecast for one location (needs network)"
    )
    p_cond.add_argument("--zip", help="zip/postal code, e.g. 90210")
    p_cond.add_argument("--country", help="2-letter ISO country code, required with --zip")
    p_cond.add_argument("--latitude", type=float)
    p_cond.add_argument("--longitude", type=float)
    p_cond.add_argument("--hours", type=int, default=48, help="how many hours ahead")
    p_cond.add_argument("--model", help="Open-Meteo model, e.g. ecmwf_ifs025")
    p_cond.add_argument("--variables", default="t2m,rh2m,wind_speed,precip,pressure",
                        help="comma-separated: t2m,rh2m,wind_speed,precip,pressure")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    handlers = {
        "list-plugins": _cmd_list_plugins,
        "generate": _cmd_generate,
        "run": _cmd_run,
        "demo": _cmd_demo,
        "evaluate": _cmd_evaluate,
        "serve": _cmd_serve,
        "geocode": _cmd_geocode,
        "lookup": _cmd_lookup,
        "conditions": _cmd_conditions,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
