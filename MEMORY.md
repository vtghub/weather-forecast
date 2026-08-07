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

## 2026-07-26 — M3: Feature pipeline & chronological splits

**What exists now:** `features/pipeline.py` (`FeatureConfig`, `make_supervised`),
`features/splits.py` (`TimeSplit`). 49 tests green.

**Decisions:**

1. **Leakage rules enforced by construction and by test.** Every feature at
   issue time `t` uses data `<= t` (lags shift backward, rolling windows end
   at `t`); the target is the value at `t + lead`. The leakage test tampers
   with all data after a cutoff and asserts feature rows at/before the cutoff
   are bit-identical.
2. **X is a `(time, station)`-indexed DataFrame; y a Series** — tabular data
   exists only in this transient form for statistical models; grid models
   never come through here.
3. **Per-lead-time supervised sets** (`lead_steps` argument) rather than one
   multi-output set: matches the per-lead model fitting the ridge/boosting
   models use, and keeps the target definition unambiguous.
4. **Avoided `DataFrame.stack()`** (API churn across pandas 2→3): manual
   row-major reshape with a `MultiIndex.from_product`.
5. `TimeSplit.init_times` picks forecast issue times spaced `every` apart and
   guarantees every lead still verifies inside the test period — evaluation
   never runs off the end of the data.

---

## 2026-07-26 — M4: Metrics & evaluator

**What exists now:** `metrics/deterministic.py` (rmse, mae, bias, acc),
`metrics/probabilistic.py` (crps, spread_skill), `evaluation/evaluator.py`
(`Evaluator` → `EvaluationReport` with tables, skill scores, CSV export).
65 tests green.

**Decisions:**

1. **`crps` is one metric that dispatches on forecast kind** — Hersbach
   estimator for ensembles, closed form for gaussian, 2×mean-pinball for
   quantile output, plain absolute error for deterministic. Every model gets
   a comparable probabilistic score instead of per-kind metric names.
2. **All metrics reduce to one value per `lead_time`** (mean over init times
   and space, NaN-safe) — WB2's reporting convention; the report reshapes
   from there (model × lead tables, skill vs any reference model).
3. **ACC refuses to run without a climatology** rather than silently
   correlating raw values — the seasonal cycle would flatter calendar-aware
   models. Climatology is fit on *training* data and passed in.
4. **Hand-computed references in tests:** CRPS(N(0,1), y=0) = (√2−1)/√π;
   two-member ensemble {0,2} vs y=1 → 0.5; quantile-CRPS of 99 Gaussian
   quantiles matches the closed form to 0.02; erf vs `math.erf` at atol 1e-15;
   `norm_ppf` round-trips through `norm_cdf` at 1e-12.
5. **Lesson: spread–skill needs samples.** With 2 init times × 2 stations the
   per-lead RMSE estimate is so noisy the "reliable ensemble ⇒ ratio ≈ 1"
   test failed spuriously; fixed by evaluating over ~60 init times, not by
   loosening the assertion.

---

## 2026-07-26 — M5: Baselines & ridge autoregression

**What exists now:** `models/base.py` (Model ABC + forecast-shell helpers),
`models/baselines.py` (persistence, climatology), `models/linear.py`
(RidgeAR). 74 tests green, including the first end-to-end skill comparison.

**Decisions:**

1. **`predict(history, init_times)` as the universal inference contract**:
   history contains data up to each init; models only look backward. This one
   signature covers persistence (reads the init-time obs), feature models
   (build lags from history) and later autoregressive grid rollouts.
2. **Feature pipeline refactor:** `build_features` (X only, usable at predict
   time) split out of `make_supervised` (X, y for training) so inference
   never constructs targets. RidgeAR raises a clear "spin-up" error if
   history is too short for its lags.
3. **RidgeAR is scipy/sklearn-free:** standardized features + unpenalized
   intercept + normal-equations solve. Gaussian output; per-lead residual σ
   estimated on a chronological 25% tail of training (fit on head, measure on
   tail, then refit coefficients on everything) — training-row residuals
   would understate σ.
4. **ClimatologyModel defaults to gaussian output** (deterministic mean/std
   from the fitted bins) with an ensemble option (Gaussian draws) to exercise
   ensemble metrics end to end.
5. **Verified skill ordering on synthetic data:** ridge < persistence and
   ridge < climatology (RMSE) at every lead ≥ 6h, and ridge's gaussian CRPS
   beats persistence's degenerate CRPS. σ grows with lead, as it must.

---

## 2026-07-26 — M6: Hybrid physics model (NeuralGCM at toy scale, torch-free)

**What exists now:** `models/hybrid.py` (`hybrid_physics`). 80 tests green.

**Design:** per-(hour, cell) climatology separates the diurnal cycle; the
physics core steps the anomaly with effective global (u, v, κ) estimated from
the training tendency budget by least squares (test verifies they land near
the generator's true mean wind); ensembles from smooth perturbed initial
conditions with an unperturbed control member.

**The important lesson (first attempt failed and was redesigned):** the
learned correction was initially a translation-invariant 3×3-stencil ridge
mapping the stepped state to the one-step residual. It won at short leads but
*lost to the pure physics core beyond ~6h* — the stencil can only express
position-independent corrections, so what it actually fit was stochastic
forcing noise, which compounds over an autoregressive rollout. The systematic
error of the core is *spatially varying advection* (the generator's wind
field varies ±30% across the domain; the core's u, v are global scalars).
Redesigned correction: **per-cell wind deltas** Δu(y,x), Δv(y,x), a
vectorized 2×2 ridge solve per cell against the one-step residual, applied as
an extra advection term inside the rollout. Physics-motivated correction of
exactly what the core can't represent → beats pure physics at *every* lead.
General principle recorded: correct a physics core in *parameter space*, not
in raw state space, unless you have position-aware capacity and lots of data.

---

## 2026-07-26 — M7: Orchestrator, CLI, demo (+ ensemble stochastic physics)

**What exists now:** `config.py` (TOML/JSON → dataclasses), `pipeline/
orchestrator.py` (`Experiment.run()`), `cli.py` (`list-plugins | generate |
run | demo`), `examples/quickstart.py`, `examples/experiment.toml`. 87 tests
green; `weather-forecast demo` runs both a station and a grid comparison.

**Decisions:**

1. **Configs are TOML (stdlib `tomllib`) or JSON**, parsed into dataclasses;
   models/sources are `PluginSpec {name, params}` resolved through the
   registries — a config file can reference third-party plugins with zero
   framework changes.
2. **Protocol in the orchestrator:** fit on train only; forecast from init
   times inside test; evaluate against test; ACC/skill climatology fit on
   train. Models receive full history at predict time (contract says they
   only look backward).
3. **`evaluate` CLI subcommand deferred**: it needs a serialized-Forecast
   file format (and an xarray IO engine dependency) — out of scope for now;
   `EvaluationReport.save` CSV covers persistence of results.
4. **Ensemble spread fix:** demo revealed hybrid ensemble spread *collapsing*
   with lead (IC perturbations diffuse away; spread/skill 0.002 at +24h).
   First fix (white-in-time per-step kicks scaled by the fitted one-step
   residual) didn't work — diffusion dissipates white noise as fast as it's
   injected, spread stayed flat. Correct fix: **AR(1)-in-time smooth forcing**
   (decorrelation ~1 day, mirroring how forcing errors actually behave);
   temporally coherent kicks accumulate and spread now grows with lead.
   Still underdispersive at +24h (~0.07 spread/skill) since true long-lead
   error is dominated by unpredictable large-scale forcing — recorded as a
   known limitation, not hidden.
5. **Demo results are physically sensible** (worth remembering as sanity
   anchors): station ridge skill ≈ 0.75–0.91 vs climatology; grid persistence
   catastrophic at 6–12h but *recovers at +24h* (same hour of day → diurnal
   cycle cancels); climatology's ACC is NaN by construction (its anomalies
   are identically zero).

---

## 2026-07-26 — M8: Deep extra (MLP, LSTM, PINN) + boosting extra (GBM)

**What exists now:** `models/deep/` (`mlp`, `lstm`, `grid_pinn` behind the
`[deep]` extra), `models/boosting.py` (`gbm` behind `[boosting]`). 100 tests
green with all extras; 88 pass + deep/boosting skip cleanly without them.

**Decisions & lessons:**

1. **Import-guard pattern works as designed:** `models/deep/__init__` calls
   `require("torch", extra="deep")`; `models/__init__` catches ImportError.
   Verified both directions — with torch absent the CLI lists no deep models
   and prints the install hint; with torch present all three register.
2. **MLP outputs joint quantiles** (one net → n_leads × n_quantiles heads,
   pinball loss, monotonicity by sorting at predict). LSTM is the sequence
   baseline (deterministic). Both standardize inputs/targets.
3. **PINN promise is now a regression test:** identical CNNs trained with
   `lambda_phys=1` vs `0`; the constrained one has a measurably lower PDE
   residual on held-out autoregressive rollouts (torch physics ops are exact
   mirrors of `physics/advection.py`, periodic BC via `torch.roll` and
   circular conv padding). grid_pinn also beats persistence at ≥3h leads and
   slightly beats the hybrid at short leads in the demo.
4. **LightGBM without sklearn:** the familiar `LGBMRegressor` wrapper
   secretly requires scikit-learn; the native `lgb.train`/`lgb.Dataset` API
   does not — used the native API to keep the extra's footprint honest.
5. **GBM coverage lesson (kept as a test comment too):** quantile trees
   cannot extrapolate beyond the training range. Trained on Jan–Mar and
   verified on April, the 10–90 band covered only 46% of observations; with
   a 13-month window (full seasonal cycle seen) coverage is healthy. Generic
   caution for tree models on trending/seasonal data.
6. Sandbox note: plain `pip install torch` resolved to a CUDA build
   (2.13+cu130) that runs fine on CPU; the README documents the
   `--extra-index-url .../whl/cpu` route for a lean install.

---

## 2026-07-26 — M9: Wrap-up

**Final state:** 100 tests green with all extras (88 + skips without),
`ruff check` clean, README rewritten with real demo output, `gbm` added to
the station demo roster (now 5 models), demo training window widened to 12
months so tree/NN models see a full seasonal cycle.

**Delivered:** registry-driven framework (3 registries + entry-point group);
2 data sources; 8 models spanning baselines → statistics → boosting → deep →
physics-informed; 7 metrics; evaluator with skill scores; TOML/JSON-config
orchestrator; CLI; examples; CI for core-only and deep builds.

**Where to take it next (in rough priority order):**
1. Real-data end-to-end run with `open_meteo` from a networked machine
   (connector is fixture-tested but has never touched the live API from
   this sandbox — the proxy blocks it).
2. Forecast serialization (NetCDF/zarr engine choice) to enable the deferred
   `evaluate` CLI subcommand and forecast archiving.
3. Hybrid/PINN ensemble calibration: both are underdispersive at long leads;
   candidates are inflation tuning, CRPS-trained spread, or turning the PINN
   into a proper probabilistic model (quantile or diffusion head).
4. More plugins: an ERA5/WeatherBench-Zarr source, a graph model over
   stations, hard-constraint (conservation-projection) layers.
5. Multi-variable tasks (`covariates` is plumbed through configs but only
   the synthetic wind covariate exercises it).

---

## 2026-07-26 — M10: Forecast serialization, file source, `evaluate` CLI

**What exists now:** `io.py` (`save_forecast`/`load_forecast`/`load_dataset`),
`data/file.py` (`file` source), `Experiment.run()` saves `forecast_<label>.nc`
alongside `evaluation.csv` when `output_dir` is set, and the previously
deferred `weather-forecast evaluate` subcommand. New `[io]` extra
(h5netcdf). 109 tests green, ruff clean. This closes roadmap item 2 from M9.

**Decisions:**

1. **Two forecast formats:** `.nc` (interchange; kind/task/model_name stored
   in self-describing attrs, requires the `[io]` extra) and `.pkl` (stdlib
   fallback so serialization works in a core-only install). The orchestrator
   picks `.nc` when the engine is present, `.pkl` otherwise.
2. **The artifact loop is a test**: generate → run (via the new `file`
   source) → evaluate saved forecasts against the CSV, with ACC from a
   `--train` climatology — the whole workflow runs headless from files.
3. **Pandas CSV datetime pitfall (cost a debugging round):** `to_csv` decides
   date-only-vs-full formatting *per write chunk*, so one file contained both
   `2023-01-03` and `2023-01-03 00:00:00`; `parse_dates=` silently keeps such
   a mixed column as strings (pandas 3). Fix on both sides: write with an
   explicit `date_format`, and parse with `pd.to_datetime(..., format="mixed")`.
4. `evaluate` skips ACC with a printed note when no `--train` file is given
   rather than erroring — the metric is impossible without a climatology and
   the rest of the report is still useful.

---

## 2026-07-26 — M11: Diagrams, repo brief, branch model

**What exists now:** `docs/ARCHITECTURE.md` (three Mermaid diagrams:
layered architecture, feature mindmap, request-flow sequences for `run` and
`evaluate`), `docs/BRIEF.md` (one-page orientation with repo map and the
living-documents table), README refreshed (Mermaid pipeline diagram, docs
index, branching note). Branch structure: feature branch →
`develop` (integration) → `main` (release), merged `--no-ff`.

**Decisions:**

1. **Diagrams are code (Mermaid), not images** — they render on GitHub,
   diff in review, and can honor the same incremental-update convention as
   this file. The rule is written into ARCHITECTURE.md itself: update the
   diagrams *in the same commit* as the structural change they describe.
2. **Four living documents with distinct jobs** (README = user-facing,
   BRIEF = orientation, ARCHITECTURE = diagrams, MEMORY = decisions/lessons);
   BRIEF.md carries the when-to-update table so the set stays coherent.
3. **Branch model matches the mcp-native-core convention** the user already
   uses: features land on `develop`, `develop` promotes to `main`; `--no-ff`
   merges keep milestone boundaries visible in `git log --graph`.

---

## 2026-07-26 — M12: Plan archive, repo description, daily-usage web UI

**What exists now:** `docs/plans/` (archive of approved plans, incl.
backfilled M1–M9 and M11 docs, plus this milestone's own plan, with a
`README.md` index mapping plans to their MEMORY.md outcomes);
`src/weather_forecast/ui/` (`weather-forecast serve` — a stdlib-only local
dashboard); `ARCHITECTURE.md`/`README.md`/`BRIEF.md` updated for the UI.
122 tests green (109 → 122; 12 new UI tests + 1 CLI arg-parsing test), ruff
clean.

**Decisions:**

1. **Plan archive is a historical record, not a living doc** — files are
   named `YYYY-MM-DD-<slug>.md`, committed as work begins, and never
   rewritten after the fact; divergences from a plan belong in MEMORY.md,
   which the archive's README explicitly cross-references per plan.
2. **No GitHub tool for the "About" description field.** Checked the
   available GitHub MCP tools (`create_or_update_file`,
   `update_pull_request`, `create_repository`, `fork_repository`,
   `list_repository_collaborators`, plus the issue/PR/actions/search set) —
   none expose repository-metadata editing (that's a `PATCH
   /repos/{owner}/{repo}` call, not present in this toolset), and this
   session's rules forbid direct API/gh-CLI calls. Landed on: put the
   one-line summary at the very top of the README (what GitHub uses for
   social previews and the first thing most readers see), and hand the user
   exact text to paste into the repo's About settings themselves — flagged
   as a gap rather than silently skipped or faked.
3. **Dashboard architecture: reuse over rebuild.** Refactored
   `Experiment.run()` into `Experiment.build()` (load → split → fit →
   predict, returns an `ExperimentRun` with the intermediate dataset/train/
   test/forecasts) + a thin `run()` that evaluates and saves. `ui/runner.py`
   calls the *same* `build()` the CLI's `run`/`demo` use — the dashboard is
   a view over the library, not a parallel code path. This was a deliberate
   refactor rather than duplicating the load/split/fit loop, per the
   "reuse existing functions" convention already established in this repo.
4. **Stdlib-only UI, no new extra.** A Flask/FastAPI app would need its own
   dependency tier; `http.server.ThreadingHTTPServer` plus a single
   self-contained HTML/CSS/vanilla-JS file (hand-rolled inline SVG line
   charts, no CDN fetch) needs nothing beyond the core install — the
   dashboard is now the framework's most accessible interface, working even
   in a bare `pip install -e .`.
5. **Chart reduction rule:** station-mode data plots a selectable single
   station; grid-mode data plots the domain (spatial) mean. Bands are drawn
   from `Forecast.quantile()` at (0.05, 0.95) for gaussian/ensemble kinds,
   and at the model's own min/max quantile levels for quantile-kind models
   (deterministic forecasts get no band) — all via the existing `Forecast`
   API, no new statistics code.
6. **JSON-safety is centralized** in one `_clean()` helper (NaN/Inf → `null`,
   numpy scalars → native) applied once at the response boundary, rather
   than scattered through the chart/table builders.

**Repo description — action needed from the user** (no tool available to
set it directly): paste into the repo's *About* settings on GitHub —

> Modular, plug-and-play Python framework for weather forecasting: pluggable data sources, models from statistical baselines to physics-informed and deep learning, WeatherBench-2-style evaluation, CLI + web dashboard.

Suggested topics: `weather-forecasting`, `machine-learning`,
`physics-informed-ml`, `python`, `xarray`, `pytorch`, `forecasting`.

---

## 2026-07-26 — M13: Zip/country geocoding for Open-Meteo

**Prompted by a user question:** "does it cover the entire Earth? Can I
search weather forecast for a given zip code in a given country?" — answer
at the time was no: `OpenMeteoSource` only took raw lat/lon, no geocoding
step existed anywhere. This milestone closes that gap.

**What exists now:** `geocoding.py` (`Geocoder`, `build_url`, `parse_response`,
`GeocodeResult`, `GeocodeError`); `OpenMeteoSource` accepts `(zip_code,
country)` as an alternative to `(latitude, longitude)`; CLI `geocode` (resolve
only) and `lookup` (fetch real Open-Meteo data by zip or lat/lon, no model
training — a model-free "what's the weather here" check); dashboard's
`open_meteo` source option now has zip/country/endpoint fields. 145 tests
(122 → 145: 12 geocoding + 8 OpenMeteoSource + 5 CLI), ruff clean.

**Decisions:**

1. **Zippopotam.us over Open-Meteo's own geocoding API.** Open-Meteo's
   geocoding endpoint is name/city based; Zippopotam.us
   (`api.zippopotam.us/{country}/{zip}`) is purpose-built for exactly
   "postal code + ISO country code → coordinates," free, keyless — same
   no-API-key convention as the weather connector itself. Verified both are
   blocked by this sandbox's proxy (403 CONNECT), same as open-meteo.com
   originally; built the same way regardless — pure `build_url`/
   `parse_response` functions, injectable transport, fixture-tested, never
   the live network in tests.
2. **Geocoding lives at the `OpenMeteoSource` boundary, not as a separate
   registered data source.** `__init__` accepts either coordinate pair or
   zip+country (mutually exclusive, validated), resolves once at
   construction via `Geocoder`, and everything downstream — `load()`, the
   registry, configs, the dashboard — only ever sees `self.latitude`/
   `self.longitude`. No special-casing needed anywhere else in the pipeline;
   `DATA_SOURCES.create("open_meteo", zip_code=..., country=...)` just works
   because the registry always passes config params through as kwargs.
3. **`lookup` is deliberately model-free.** The framework's `Experiment`
   pipeline is a backtesting tool (chronological train/val/test split,
   fit-then-score) — not naturally suited to "just show me next week's
   forecast." Added a separate, simple CLI path: geocode (if needed) →
   `OpenMeteoSource.load()` → print/save the raw table. `geocode` alone
   (coordinates only, no data fetch) is the fastest sanity check.
4. **Dashboard: reused the existing `open_meteo` registry entry** (previously
   deliberately excluded from the source dropdown as "not useful in a local
   demo" — see M12) rather than adding a parallel lookup UI. Selecting it
   swaps the synthetic mode/seed/stations fields for zip/country/endpoint via
   the same `updateSourceFields()` toggle used for the `file` source; the
   payload flows through the unchanged `/api/run` → `Experiment.build()`
   path. Verified in a real browser (Playwright): field toggling is correct,
   and a run attempt against the blocked network surfaces as a clean
   `Error: <urlopen error ...>` in the status box rather than crashing
   anything — the existing `RunError` wrapping in `ui/runner.py` (added in
   M12) covers this without any changes.
5. **Honest scope, restated in the README:** Open-Meteo covers the globe and
   this closes the zip-code gap, but there is still no region/country-wide
   search — one point at a time — and neither API has actually been
   exercised against the live network from this sandbox. Documented as
   "should work, unverified here," not claimed as tested.

---

## 2026-07-26 — M14: Hugging Face Spaces deployment (free public hosting)

**Prompted by a user question:** "Can we host on free public spaces like
GitHub, Vercel, Supabase?" Researched current (2026) free-tier specifics
for GitHub Pages, Vercel, Supabase, Hugging Face Spaces, Render, Fly.io,
Railway, PythonAnywhere before answering — see the comparison table this
produced in-conversation; not duplicated here in full, but the verdict:

- **GitHub Pages**: static-only, no server-side Python at all — can't run
  `/api/run`. (Could serve periodically-refreshed static snapshots via a
  scheduled Action, which is a different architecture than the live
  dashboard.)
- **Vercel**: Python only as serverless Functions, no persistent process;
  Hobby tier's 10-second execution cap and function-size limits make the
  torch/LightGBM models a bad fit; would need `ui/server.py`'s routes
  rewritten as individual `api/*.py` functions even for the lightweight
  models alone.
- **Supabase**: free compute is Deno/TypeScript Edge Functions — not a
  Python host at all. DB/Auth/Storage backend a separately-hosted Python
  app could use, not a place to run this app's compute.
- **Hugging Face Spaces**: the actual fit. Free "CPU Basic" is a real,
  always-listening Docker container (2 vCPU / 16GB RAM), no per-request
  timeout, torch/lightgbm install without issue. Chosen over Render (free
  tier only 512MB RAM / 0.1 CPU — tight-to-insufficient with torch loaded)
  and Fly.io/Railway (both dropped meaningful free tiers by 2026).

**What exists now:** `deploy/huggingface/` — `Dockerfile` (thin: installs
`weather-forecast[deep,boosting]` straight from GitHub via `pip install
"pkg[extras] @ git+https://..."`, then runs `weather-forecast serve --host
0.0.0.0 --port 7860 --no-browser`), `README.md` (the Space's own
HF-frontmatter README — deliberately a *different* file from the framework's
root README, to avoid metadata/purpose collision if this repo is ever pushed
directly as a Space), `DEPLOYING.md` (the actual how-to, plus the
comparison rationale above).

**Decisions:**

1. **Thin wrapper over vendored source.** The Dockerfile `pip install`s from
   GitHub rather than `COPY`ing this repo's source in, so the Space and the
   framework repo version independently — no need to keep a full copy of
   this repo's history inside a separate Space git remote.
2. **Caught in review, not by a live build (network-limited here): the
   `python:3.11-slim` base image lacks `git`**, which pip's `git+https://`
   installer shells out to — added an `apt-get install git` layer before
   the pip install. Would have been a silent build failure on HF otherwise.
3. **Verification was necessarily partial.** This sandbox blocks Docker
   Hub's registry CDN (`production.cloudfront.docker.com` → 403, the same
   restrictive-proxy pattern as every other external host touched this
   session: Open-Meteo, Zippopotam, Hugging Face itself), so no full
   container build was possible here. What *was* verified offline: the
   exact `pip` requirement string (`"weather-forecast[deep,boosting] @
   git+https://..."`) parses correctly via `packaging.requirements.Requirement`
   (confirms valid PEP 508 syntax pip will accept); the Dockerfile was
   manually reviewed line by line; `--host 0.0.0.0`/`--no-browser` were
   already exercised extensively in M12/M13's browser testing. Documented
   plainly in `DEPLOYING.md` that this is untested end-to-end — a real
   deploy is the only way to close that gap.
4. **`main` is currently behind the feature branch.** As of this milestone,
   `main`/`develop` hold M1–M12 (dashboard, no zip/country geocoding); M13
   is still on `claude/weather-forecasting-system-pltmjj`, unmerged (no
   merge was requested this round). Flagged explicitly in `DEPLOYING.md` so
   a deploy from `@main` isn't mistaken for including the zip-lookup UI.

---

## 2026-07-27 — M15: Hugging Face went paid — corrected guidance, Render fallback

**Prompted by the user attempting the actual deploy**: "HuggingFace SDK:
Docker is no longer in free tier." This was checked and confirmed, not
assumed — the M14 recommendation was accurate when researched but the
underlying platform changed underneath it within about a week.

**What was confirmed:** a Hugging Face policy change dated **~July 21,
2026** (HF's own `hub-docs` repo, commit updating
`docs/hub/spaces-overview.md` to read *"Gradio and Docker Spaces run on
compute and require a paid plan to create: PRO for personal accounts, Team
or Enterprise for organizations"*), corroborated by multiple simultaneous
Hugging Face forum threads from the same window (users blindsided, no
changelog/blog announcement). Streamlit was already removed as a native
Space SDK back in July 2025 (folded into Docker templates, so it inherits
the same paid gate). The only Space type left free with no restriction is
static HTML; free accounts get a narrow 2-Space allowance on Gradio, but
only on ZeroGPU hardware (a quota/queue GPU-function model, not a
persistent CPU listener) — no help for this app. Re-checked at the same
time: Render's free web service tier still needs no card, still runs
persistent Docker processes with real outbound network — that finding held
up, so it became the new target.

**What exists now:** `deploy/huggingface/DEPLOYING.md` gained a correction
notice at the top (not deleted — still valid on a paid plan, and HF's own
community is loudly pushing back on the change, so a reversal isn't
implausible). `deploy/render/` is new: `Dockerfile` (installs
`weather-forecast` **without** `[deep,boosting]` — core-only, so no torch —
to fit comfortably in Render's free 512MB RAM; shell-form `CMD` so
`$PORT` expands, with a `${PORT:-10000}` fallback for local testing),
`render.yaml` (Blueprint spec for one-step repo-connect deploys),
`DEPLOYING.md` (both deploy paths, the explicit tradeoff: no deep/boosting
models and ~15-minute idle sleep, in exchange for genuinely free/card-free
hosting with working real-location lookups). README/BRIEF updated to lead
with Render as the current free default and HF as the paid alternative.

**Decisions:**

1. **Corrected the record rather than silently swapping it.** The HF guide
   stays, marked, instead of being deleted — deleting it would erase the
   history of what changed and why, and it's still directly useful to
   anyone on a paid plan.
2. **"Lite" build for Render wasn't a new capability to build — it already
   existed.** The framework's extras architecture (`[deep]`/`[boosting]`
   optional, everything else pure numpy/pandas) meant the free-tier-fitting
   deploy was just "don't install the extras," not new code. This is the
   same design property M8's import-guard pattern was built for, now paying
   off in an unrelated context (hosting cost) it wasn't originally aimed at.
3. **Named the honest limit of the research itself**: this whole hosting
   landscape has moved fast enough this year that even same-day
   verification wasn't durable. Both `DEPLOYING.md` files now say plainly
   to re-check current specifics before relying on them, rather than
   presenting last week's confirmed facts as permanent ones.

---

## 2026-08-07 — M16: Phase 0 for the "weather platform" build — `service.py`

**Prompted by**: the user's decision to grow this repo into a much bigger
product — a web dashboard with maps/alerts plus a WhatsApp bot, backed by
this repo as an installed "engine" dependency (see `docs/plans/` for the
full plan). That's a separate repo (`weather-platform`, Phase 1). This repo
only had one real gap blocking it: a backtesting-shaped pipeline
(`Experiment`: load -> chronological split -> fit -> predict -> evaluate)
has no low-latency "what's the weather right now at this one location"
path. Phase 0 closes that gap here, before Phase 1 depends on it.

**What exists now:**

- `src/weather_forecast/service.py` (new): `get_location_forecast(...)`,
  a plain-dataclass (`HourlyPoint`, `DailySummary`, `LocationForecast`) path
  that does exactly one `OpenMeteoSource(endpoint="forecast",
  timezone="auto").load()` call, then pure-pandas nearest-hour ("current")
  and `groupby(date)` ("daily") derivation — no model fitting, no
  synthetic fallback. Raises `ServiceError` on any resolution/network/parse
  failure so a live-conditions caller can show a clean "unavailable"
  message instead of fabricated numbers. Accepts `zip_code`/`country` or
  `latitude`/`longitude`, `model` (Open-Meteo's `models=` param), and
  `transport`/`geocode_transport` pass-through — the same injectable-network
  seam `OpenMeteoSource` already uses, so Phase 1's entire bot/web test
  suite can call this with zero real network.
- `data/open_meteo.py`: `build_url`/`OpenMeteoSource` gained `model` (maps
  to Open-Meteo's `models=` param — e.g. `ecmwf_ifs025` — the pragmatic way
  this framework gets "ECMWF" without parsing raw GRIB2) and `timezone`
  (default unchanged `"UTC"`; `"auto"` makes Open-Meteo return local-time-
  naive timestamps plus `timezone`/`utc_offset_seconds`, stashed into
  `ds.attrs`). This fixes a real correctness gap `service.py` depends on:
  hardcoded UTC would bucket "today"/"tomorrow" wrong for most users
  relative to their own local day.
- `cli.py`: new `weather-forecast conditions --zip/--latitude ...
  [--hours] [--model]` subcommand — a thin manual sanity check over
  `service.py`, same pattern as the existing `lookup` command.
- New fixtures (`open_meteo_forecast_local_tz.json`,
  `open_meteo_forecast_shortrange.json`) and tests: `test_service.py`
  (timezone bucketing, multi-day daily summaries, zip+country geocoding,
  `ServiceError` wrapping), extended `test_open_meteo.py`/`test_cli.py`.
  158 tests total, ruff-clean.
- Version bumped to `0.2.0` — tagged after merge so `weather-platform`'s
  dependency pins a fixed ref (`weather-forecast @ git+...@v0.2.0`) rather
  than tracking a moving `@main`, now that a second repo depends on this
  one.

**Decisions:**

1. **`service.py` doesn't reuse `Forecast`/`kind`.** Those model backtesting
   concepts (deterministic/gaussian/quantile/ensemble) that don't apply to
   "the numbers Open-Meteo returned for these hours." Plain dataclasses
   instead, matching what a bot/web caller actually needs to format.
2. **No synthetic fallback in `service.py`, unlike some existing paths.** A
   live-conditions query that can't reach the network should say so, not
   silently substitute fabricated numbers a user might act on (e.g. an
   alert threshold check).
3. **`+1 day` padding on the fetch window compensates for date-granularity
   slicing.** `OpenMeteoSource.load()` slices on the exact `start`/`end`
   date strings passed in (a pre-existing, unchanged behavior), so an
   `end` date with no padding would clip off nearly the entire final day.
   Documented inline in `service.py` rather than changed in `open_meteo.py`,
   since `load()`'s slicing contract is unrelated call sites still depend
   on.
4. **The platform repo build (Phase 1) is tracked separately** and depends
   on the `v0.2.0` tag this milestone produces — see that repo's own
   `MEMORY.md` once it exists.

---
