# Project Memory

Running log of design decisions, rationale, and progress. Appended at every
milestone — newest entries at the bottom. Read this first when picking the
project back up.

---

## 2026-07-26 — M1: Foundations & scaffolding

**What exists now:** package skeleton (`src/weather_forecast/`), plugin
registry, core types (`Forecast`, `ForecastTask`), optional-dependency guards,
pyproject with extras, CI workflow, this file, `docs/RESEARCH.md`.

**Foundational decisions:**

1. **Registry/plugin architecture** (`registry.py`). Data sources, models, and
   metrics are all plugins: built-ins self-register via decorators, third
   parties hook in through the `weather_forecast.plugins` entry-point group
   without touching this repo. Inspired by ECMWF's Anemoi decomposition of the
   forecasting workflow into composable packages.
2. **`xarray.Dataset` is the canonical container everywhere.** One type covers
   both station data `(time, station)` and gridded data `(time, y, x)` — which
   is exactly the split between statistical/point models and physics-informed
   grid models. Tabular matrices exist only transiently inside the feature
   pipeline.
3. **Probabilistic output is first-class** (`Forecast.kind ∈ {deterministic,
   gaussian, quantile, ensemble}`). GenCast beating ECMWF ENS made ensembles
   the frontier; a deterministic-only API would be designing for 2022.
4. **Dependency discipline:** core = numpy + pandas + xarray, nothing else.
   torch behind `[deep]`, lightgbm behind `[boosting]`. Deliberately no scipy
   (hand-rolled, tested erf/norm_ppf in `metrics/_math.py`), no sklearn
   (closed-form ridge), no PyYAML (stdlib `tomllib`/JSON configs).
5. **Offline-first.** The dev sandbox blocks live weather APIs, and a
   framework testable without network is simply better engineering: the
   synthetic generator is a real data source (not a mock), and the Open-Meteo
   connector is tested against recorded JSON fixtures via an injectable
   transport.
6. **Forecast indexing convention:** `(init_time, lead_time)` with
   `valid_time = init_time + lead_time` — WeatherBench 2's verification
   layout, adopted wholesale.

**Open questions:** none blocking; lightgbm model is a stretch goal at the end.

---
