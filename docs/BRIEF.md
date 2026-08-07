# Repo Brief

One page to orient a new reader. For depth, follow the links at the bottom.

## What

`weather-forecast` is a modular Python framework for building, running, and
evaluating weather forecasting experiments: pluggable data sources →
leakage-safe features → interchangeable models → WeatherBench-2-style
probabilistic evaluation, driven by a CLI, TOML/JSON configs, the library
API, or a local web dashboard (`weather-forecast serve`).

## Why

The 2023–2026 ML-weather wave (GraphCast, GenCast, Aurora, ECMWF AIFS,
NeuralGCM — see [RESEARCH.md](RESEARCH.md)) settled three things this repo
bakes in as architecture rather than afterthoughts:

1. **Probabilistic forecasts are first-class** — every model emits a
   `Forecast` of kind deterministic / gaussian / quantile / ensemble, and
   CRPS scores all four comparably.
2. **Physics and ML compose** — one advection–diffusion PDE is integrated by
   the synthetic generator, stepped by the hybrid model, and enforced as a
   soft constraint in the PINN, all with the same discretization.
3. **Everything is a swappable component** — three registries
   (`DATA_SOURCES`, `MODELS`, `METRICS`) plus a
   `weather_forecast.plugins` entry-point group for third-party packages,
   modeled on ECMWF's Anemoi decomposition.

## Status

- 16 milestones, **158 tests**, ruff-clean; CI covers core-only and
  full-extras builds. Everything runs offline on CPU in minutes.
- This repo is now also consumed as an installed "engine" dependency by a
  separate product repo (`weather-platform`: web UI + WhatsApp bot), pinned
  to tagged releases (starting `v0.2.0`) rather than a moving branch.
- Dependency tiers: core = numpy/pandas/xarray; extras `[deep]` (torch),
  `[boosting]` (lightgbm), `[io]` (h5netcdf). The dashboard needs none of
  these — it's stdlib-only and works in every tier.
- Branch model: feature branches → `develop` (integration) → `main`
  (release), merged with `--no-ff`.

## Repo map

| Path | What it is |
|---|---|
| `src/weather_forecast/registry.py` | plugin registries + entry-point discovery |
| `src/weather_forecast/types.py` | `Forecast`, `ForecastTask`, verification alignment |
| `src/weather_forecast/data/` | synthetic, open_meteo (lat/lon or zip+country, selectable model/timezone), file sources |
| `src/weather_forecast/geocoding.py` | zip/postal code + country → coordinates (Zippopotam.us, keyless) |
| `src/weather_forecast/service.py` | low-latency single-location current + hourly/daily forecast (no model fitting) |
| `src/weather_forecast/features/` | leakage-safe feature pipeline, chronological splits |
| `src/weather_forecast/physics/` | the shared advection–diffusion FD ops |
| `src/weather_forecast/models/` | baselines, ridge, hybrid, gbm, `deep/` (mlp/lstm/pinn) |
| `src/weather_forecast/metrics/` + `evaluation/` | WB2 metrics, Evaluator, reports |
| `src/weather_forecast/pipeline/` + `cli.py` + `config.py` | orchestrator, CLI, configs |
| `src/weather_forecast/io.py` | forecast/dataset file IO |
| `src/weather_forecast/ui/` | `weather-forecast serve` — stdlib-only local dashboard |
| `tests/` | 145 offline tests incl. skill assertions, fixtures, one real-HTTP test |
| `examples/` | quickstart script + sample experiment config |
| `docs/plans/` | archived, approved planning documents, one per milestone/cycle |
| `deploy/render/` | free public hosting (current default): lite Dockerfile + `render.yaml` + guide |
| `deploy/huggingface/` | hosting on HF Spaces — needs a paid plan since a July 2026 policy change |

## Living documents (and when to update each)

| Document | Purpose | Update when… |
|---|---|---|
| [README](../README.md) | install, quickstart, component tables | user-facing behavior changes |
| **BRIEF** (this file) | one-page orientation | status/structure shifts |
| [ARCHITECTURE](ARCHITECTURE.md) | architecture / feature / request-flow diagrams | in the same commit as any structural change |
| [MEMORY](../MEMORY.md) | append-only decision & lesson log | every milestone |
| [RESEARCH](RESEARCH.md) | literature review grounding the design | new relevant literature |
| [plans/](plans/README.md) | archived approved plans | one file per planning cycle, committed as work begins |

## Roadmap (from MEMORY.md)

1. Live Open-Meteo end-to-end run, now including a geocoded zip/country
   lookup (needs a networked machine — this dev sandbox blocks both
   api.zippopotam.us and open-meteo.com).
2. Ensemble calibration for hybrid/PINN at long leads (underdispersive).
3. ERA5/WeatherBench-Zarr source; graph models; hard-constraint layers.
4. Multi-variable tasks (covariates are plumbed, barely exercised).
5. Dashboard follow-ups: background/async runs so slow deep models don't
   block the request thread; multi-station overlay on one chart.
