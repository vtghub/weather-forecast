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

## 2026-07-26 — M2: Data layer (physics ops, synthetic source, Open-Meteo, climatology)

**What exists now:** `physics/` (GridSpec + upwind advection–diffusion FD ops),
`data/synthetic.py` (station + grid modes), `data/open_meteo.py` (fixture-tested
connector), `climatology.py`. 40 tests green.

**Decisions:**

1. **One discretization to rule them all.** `physics/advection.py` (upwind
   advection + 5-point Laplacian, periodic via `np.roll`, CFL sub-stepping) is
   used by the synthetic grid generator, will be the hybrid model's core, and
   will be mirrored in torch for the PINN residual — so "the physics" means one
   consistent thing everywhere. Upwind chosen over central differencing for
   monotone stability (verified: a translated blob never goes negative).
2. **The synthetic grid data genuinely obeys the PDE it claims to.** Grid mode
   *integrates* advection–diffusion with OU-in-time low-wavenumber stochastic
   forcing; the test suite verifies the trajectory's PDE residual is ≪ that of
   a shuffled trajectory. This makes physics-informed losses meaningful later.
3. **Station mode is statistically honest:** seasonal + diurnal cycles,
   AR(1)/OU temporal noise (lag-1 autocorrelation asserted), distance-kernel
   cross-station correlation (near-vs-far correlation asserted). Statistical
   models will have real structure to learn, and leakage bugs will show.
4. **Open-Meteo transport injection.** `build_url`/`parse_response` are pure
   functions; the source takes `transport: Callable[[url], dict]`. Tests use
   recorded JSON fixtures — zero network in the suite (sandbox blocks it anyway).
5. **Climatology bins by (month, hour)** rather than WB2's day-of-year window:
   with months (not decades) of data, day-of-year × hour bins would hold ~1
   sample. Documented as the intentional small-data trade-off; `mean_at` also
   accepts 2-D `(init_time, lead_time)` valid-time arrays for the ACC metric.
6. **Test math fixes worth remembering:** advective-form (non-flux) upwind with
   *spatially varying* wind does not conserve the domain mean exactly — the
   conservation test uses uniform wind, where the one-sided differences
   telescope to exact conservation. And modern xarray forbids `float()` on
   size-1 (but 1-D) arrays — use `.item()`.

---
