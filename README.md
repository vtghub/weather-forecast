# weather-forecast

> A modular, plug-and-play Python framework for weather forecasting — from
> synthetic and real data through baseline, statistical, physics-informed,
> and deep-learning models to WeatherBench-2-style probabilistic evaluation,
> usable from the CLI, the library API, or a local web dashboard.

A modular, plug-and-play weather forecasting framework in Python: pluggable
data sources → leakage-safe features → interchangeable models (baselines,
classical statistics, physics-informed, deep learning) → WeatherBench-2-style
probabilistic evaluation.

Built after a review of the 2023–2026 ML-weather literature (GraphCast,
GenCast, Aurora, ECMWF AIFS/Anemoi, NeuralGCM, PINNs — see
[docs/RESEARCH.md](docs/RESEARCH.md)), it adopts the field's three big
lessons at library scale: **probabilistic forecasts are first-class**,
**physics and ML compose**, and **everything is a swappable component**.
The running design log lives in [MEMORY.md](MEMORY.md).

## Install

```bash
pip install -e ".[dev]"          # core: numpy, pandas, xarray (nothing else)
pip install -e ".[deep]"  --extra-index-url https://download.pytorch.org/whl/cpu
                                 # optional: torch models (mlp, lstm, grid_pinn)
pip install -e ".[boosting]"     # optional: lightgbm model
pip install -e ".[io]"           # optional: NetCDF forecast/observation files
```

The core install has **no** scipy/sklearn/torch — deep-learning models appear
in the registry only when torch is installed, and everything else works
without it.

## Quickstart

```bash
weather-forecast demo            # station + grid comparison on synthetic data
weather-forecast list-plugins    # what's registered
weather-forecast run examples/experiment.toml
python examples/quickstart.py    # the library API in 40 lines

# the artifact loop: data file -> experiment -> saved forecasts -> re-scoring
weather-forecast generate --out obs.csv
weather-forecast run my_experiment.toml --output runs/exp1   # writes forecast_*.nc too
weather-forecast evaluate runs/exp1/forecast_*.nc --truth obs.csv --train obs.csv
```

The demo trains persistence, climatology, ridge autoregression and a hybrid
physics model (plus MLP/PINN when torch is present and GBM when lightgbm is),
evaluates them on held-out data, and prints model × lead-time tables:

```
== rmse ==
                 +1h      +3h      +6h     +12h     +24h
model
ridge_ar       0.579    0.933    1.262    1.495    1.581
gbm            0.602    0.982    1.360    1.873    1.786
mlp            0.747    1.052    1.336    1.638    1.664
persistence    0.926    2.348    4.174    5.835    1.919
climatology    6.461    6.626    7.321    7.308    7.284

== skill (1 - rmse/rmse[climatology]; positive = better) ==
ridge_ar       0.910    0.859    0.828    0.795    0.783
```

No network needed: the synthetic source generates physically plausible data
(seasonal/diurnal cycles, correlated noise; the grid mode *integrates* a real
advection–diffusion PDE). The Open-Meteo connector fetches real observations
when you do have network access.

## Real locations: zip/postal code lookup

```bash
weather-forecast geocode 90210 US        # -> Beverly Hills (34.1030, -118.4065)
weather-forecast lookup --zip 10115 --country DE --days 5   # live forecast, needs network
weather-forecast lookup --latitude 52.52 --longitude 13.41 --endpoint archive --days 30
```

`geocode` resolves a zip/postal code + 2-letter country code to coordinates
via the free, keyless [Zippopotam.us](https://zippopotam.us) API — the same
no-API-key convention as the Open-Meteo connector itself. `lookup` chains
that into a direct Open-Meteo fetch and prints the raw data — a quick,
model-free "what's the weather at my zip code" check, separate from the
framework's model-comparison machinery.

`OpenMeteoSource` (the registered `open_meteo` data source) accepts either
`(latitude, longitude)` or `(zip_code, country)`, so any config file, the
library API, or the web dashboard can use a zip code directly:

```python
from weather_forecast.data.open_meteo import OpenMeteoSource
source = OpenMeteoSource(zip_code="90210", country="US", endpoint="archive")
```

or as a config file — see [examples/experiment_zip_code.toml](examples/experiment_zip_code.toml).

For "what's the weather right now" rather than a backtesting-style
comparison, `weather_forecast.service.get_location_forecast(...)` (also
exposed as `weather-forecast conditions --zip ... --country ...`) does one
Open-Meteo forecast fetch and returns current conditions plus an
hourly/daily breakdown — no model fitting, and it raises `ServiceError`
rather than fabricating data if the fetch fails:

```bash
weather-forecast conditions --zip 90210 --country US --hours 48
weather-forecast conditions --latitude 52.52 --longitude 13.41 --model ecmwf_ifs025
```

**Coverage, honestly:** Open-Meteo itself serves the whole globe, and this
geocoding step is the missing piece that makes a zip code usable — but there
is still no region/country-wide search (one point at a time), and neither
the geocoder nor the weather API has been exercised against the live network
from this development sandbox (its proxy blocks both hosts). Both are
fixture-tested the same way the rest of the offline-first suite is; they
should work as soon as you run them somewhere with real network access.

## Daily usage: the web dashboard

```bash
weather-forecast serve                 # opens http://127.0.0.1:8765 in a browser
```

A local, single-user dashboard for the day-to-day loop of "configure a run,
compare models, look at a forecast" without writing a config file each time:

- **Station or grid presets** fill in a sensible synthetic setup in one click.
- **Model and metric checklists** are populated live from the plugin
  registries — whatever `weather-forecast list-plugins` shows is what you can
  select (deep/boosting models only appear when those extras are installed).
- **A zip code + country** works as a data source too — select `open_meteo`
  and the form switches to zip/country/endpoint fields (needs network access
  to open-meteo.com).
- **Metric tables and skill scores** render the same `EvaluationReport` the
  CLI prints, as HTML tables.
- **An inline SVG chart** shows recent history plus each model's forecast
  from a chosen issue time, with a shaded uncertainty band for
  gaussian/ensemble/quantile models — station and issue-time are switchable
  without re-filling the form.

It needs **no new dependency**: the server is stdlib `http.server`, and the
page is a single self-contained HTML file with inline CSS/JS and hand-rolled
SVG charts — no CDN calls, consistent with the framework's offline-first
guarantee. Under the hood `ui/runner.py` builds the request into the same
`ExperimentConfig`/`Experiment` the CLI uses, so the dashboard is a thin view
over the library, not a second implementation.

## Architecture

```mermaid
graph LR
    SRC["DataSource<br/>(registry)"] -->|xr.Dataset<br/>time,station / time,y,x| SPLIT["TimeSplit<br/>train / val / test"]
    SPLIT -->|train| FIT["Model.fit(train)<br/>(registry)"]
    FIT --> PRED["Model.predict(history, init_times)"]
    PRED --> FC["Forecast<br/>kind ∈ deterministic · gaussian<br/>· quantile · ensemble"]
    CLIM["Climatology<br/>(train-fitted)"] --> EV
    FC --> EV["Evaluator<br/>rmse mae bias acc crps spread_skill<br/>(registry)"]
    EV --> REP["EvaluationReport<br/>tables · skill scores · CSV"]
```

Three registries — `DATA_SOURCES`, `MODELS`, `METRICS` — drive everything.
Components self-register with a decorator; external packages plug in through
the `weather_forecast.plugins` entry-point group with zero framework changes.
Full diagrams (layered architecture, feature map, request-flow sequences)
live in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

### Built-in components

| | name | notes |
|---|---|---|
| source | `synthetic` | station mode (cycles + correlated AR(1) noise) and grid mode (integrates 2D advection–diffusion with stochastic forcing) |
| source | `open_meteo` | free/keyless API; ERA5-backed archive; accepts `(lat, lon)` or `(zip_code, country)`; fixture-tested offline |
| utility | `geocoding.py` (`weather-forecast geocode`/`lookup`) | zip/postal code + country → coordinates via Zippopotam.us, keyless; `lookup` is a model-free raw-data check |
| utility | `service.py` (`weather-forecast conditions`) | low-latency single-location current + hourly/daily forecast, no model fitting; raises rather than fabricates on failure |
| source | `file` | replay saved observations (.csv from `generate`, or .nc) for reproducible experiments |
| model | `persistence`, `climatology` | the two mandatory WeatherBench baselines |
| model | `ridge_ar` | closed-form ridge per lead on lag/rolling/calendar features; gaussian output |
| model | `hybrid_physics` | NeuralGCM pattern at toy scale: fitted advection–diffusion core + learned per-cell wind correction; stochastic-physics ensembles |
| model | `gbm` *(boosting)* | LightGBM quantile regressors per (lead, quantile), native API (no sklearn) |
| model | `mlp`, `lstm` *(deep)* | quantile-head MLP (pinball loss), sequence LSTM |
| model | `grid_pinn` *(deep)* | CNN rollout trained with MSE + λ·‖PDE residual‖² (differentiable torch physics ops) |
| metric | `rmse mae bias acc` | deterministic, per lead time, ACC vs train-fitted climatology |
| metric | `crps`, `spread_skill` | CRPS dispatches on forecast kind (ensemble/gaussian/quantile/deterministic) |
| interface | `ui/` (`weather-forecast serve`) | stdlib-only local dashboard; thin view over `Experiment.build()`, no new dependency |

### The physics thread

One PDE — 2D advection–diffusion on a periodic grid — appears three times,
discretized identically (`physics/advection.py` and its torch mirror):
the synthetic grid generator **integrates** it, the hybrid model **steps** it
and learns corrections to it, and the PINN is **penalized** for violating it.
So the physics constraint is meaningful (the data really obeys the equation),
while everything trains in seconds-to-minutes on a laptop CPU.

## Writing a plugin

```python
from weather_forecast import MODELS
from weather_forecast.models.base import Model

@MODELS.register("my_model")
class MyModel(Model):
    output_kind = "gaussian"
    def fit(self, train): ...
    def predict(self, history, init_times): ...
```

Ship it in your own package by pointing an entry point at the module:

```toml
[project.entry-points."weather_forecast.plugins"]
my_plugin = "my_package.models"
```

`weather-forecast list-plugins` will pick it up automatically.

## Documentation

| Document | Purpose |
|---|---|
| [docs/BRIEF.md](docs/BRIEF.md) | one-page repo orientation |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | architecture, feature, and request-flow diagrams (updated with the code) |
| [docs/RESEARCH.md](docs/RESEARCH.md) | the 2023–2026 literature review grounding the design |
| [docs/plans/](docs/plans/README.md) | archived, approved planning documents — one per milestone/cycle |
| [MEMORY.md](MEMORY.md) | append-only decision & lesson log, one entry per milestone |
| [deploy/render/DEPLOYING.md](deploy/render/DEPLOYING.md) | hosting the dashboard for free on Render (current default; lite build) |
| [deploy/huggingface/DEPLOYING.md](deploy/huggingface/DEPLOYING.md) | hosting on Hugging Face Spaces (needs a paid HF plan since July 2026) |

## Hosting the dashboard publicly

`weather-forecast serve` is a persistent process doing real per-request CPU
work (torch/LightGBM models can take tens of seconds), so it needs a real
host, not static hosting or a serverless function. **GitHub Pages** and
**Supabase** can't run it at all (static-only, and Deno-only compute,
respectively); **Vercel**'s free tier is serverless-only with a 10-second
cap that the heavier models would exceed. **Hugging Face Spaces** used to
be the free option here, but as of a policy change in July 2026 its
Docker/Gradio SDKs now require a paid plan (see
[deploy/huggingface/DEPLOYING.md](deploy/huggingface/DEPLOYING.md), which
still applies if you're on that plan). The current free, no-card path is
**Render.com**'s free web service tier, with a "lite" build (no
`[deep]`/`[boosting]` extras — everything else, including real Open-Meteo/
zip-code lookups, works) — see
[deploy/render/DEPLOYING.md](deploy/render/DEPLOYING.md) for a ready-to-use
`Dockerfile`/`render.yaml` and step-by-step setup. This whole area moves
fast; treat both guides' free-tier specifics as "true when written."

## Development

```bash
pip install -e ".[dev]"
pytest -q            # offline, no network needed; deep tests skip without torch
ruff check src tests
```

Branching: feature branches merge into `develop` (integration), and `develop`
is promoted to `main` (release) — merges use `--no-ff` so milestones stay
visible in history. Conventions: append a `MEMORY.md` entry per milestone,
and update `docs/ARCHITECTURE.md` in the same commit as any structural
change.
