# Weather Forecasting System — Final Plan (approved 2026-07-26)

> Archived planning document for milestones M1–M9. Outcomes and divergences
> are logged in `MEMORY.md` (M1–M9 entries).

## Context

The `vtghub/weather-forecast` repo is empty (README stub). The user wants to (1) review the latest weather-forecasting literature including physics-informed ML, and (2) build a robust, modular, flexible, extendable, plug-and-play forecasting system, with an in-repo memory file updated incrementally as work progresses.

**Confirmed scope (user answered):** end-to-end Python framework (data sources → features → models → evaluation → CLI); PyTorch behind an optional extra; no MCP server this phase. Develop on branch `claude/weather-forecasting-system-pltmjj`, commit per milestone, push at the end. No PR unless asked.

**Verified sandbox constraints:** live weather APIs blocked by proxy (Open-Meteo → 403); PyPI works; Python 3.11, no numpy/pandas/xarray installed → start with venv + `pip install -e ".[dev]"`. Everything must be runnable and testable fully offline.

## Literature review → design inputs (goes into docs/RESEARCH.md)

- **Global AI models:** GraphCast (GNN, Science 2023), GenCast (diffusion ensembles, Nature 2024 — beat ECMWF ENS on 97% of targets → probabilistic output must be first-class), Pangu-Weather, FourCastNet/SFNO, Aurora (foundation model, Nature 2025), ECMWF AIFS (operational since Feb 2025) built on the **Anemoi** framework — its decomposition into composable dataset-gen/training/inference packages is the precedent for our registry/plugin architecture.
- **Physics-informed:** NeuralGCM (differentiable dynamical core + learned physics, Nature 2024) → our toy-scale hybrid model; ClimODE/WeatherODE (physics-informed neural ODEs); PINN soft constraints (PDE residual losses) → our GridPINN.
- **Evaluation:** WeatherBench 2 protocol — RMSE/MAE/bias/ACC/CRPS/spread-skill per variable & lead time, always vs persistence + climatology baselines.
- **Data:** Open-Meteo (free, no key; forecast + ERA5 archive endpoints) as the live connector target.

## Architecture

Distribution `weather-forecast`, import package `weather_forecast`, src layout, setuptools backend.

**Dependencies:** core = numpy, pandas, xarray only. Extras: `deep` (torch≥2.2), `boosting` (lightgbm, stretch goal), `dev` (pytest, ruff). Deliberately **no scipy** (hand-rolled vectorized erf for Gaussian CRPS, tested vs `math.erf`), **no sklearn** (closed-form ridge), **no PyYAML** (TOML via stdlib `tomllib` / JSON configs).

**Canonical data container:** `xarray.Dataset` everywhere — station data dims `(time, station)`, grid data dims `(time, y, x)`; conventions documented and validated in `types.py`.

### Module tree (src/weather_forecast/)
- `registry.py` — generic `Registry[T]`: decorator registration + entry-point discovery (`weather_forecast.plugins` group) for third-party plug-and-play. Instances: `DATA_SOURCES`, `MODELS`, `METRICS`.
- `types.py` — `ForecastTask` (target, lead_times, freq, covariates); `Forecast` dataclass wrapping an xr.Dataset with `kind ∈ {deterministic, gaussian, quantile, ensemble}`, `.mean()`, `.quantile(q)`, `.valid_times()`.
- `config.py` — `ExperimentConfig` dataclasses + TOML/JSON loader.
- `compat.py` — optional-dep guards (`has_torch()`, helpful ImportError pointing at the extra).
- `data/` — `DataSource` ABC (`load(start, end, variables, freq) -> xr.Dataset`); `SyntheticSource` (station mode: seasonal+diurnal sinusoids + AR(1) noise + spatially correlated stations; grid mode: integrates the real advection–diffusion PDE with stochastic forcing); `OpenMeteoSource` (stdlib urllib with injectable `transport` — unit-tested against recorded JSON fixtures, never the network).
- `features/` — leakage-safe `make_supervised()` (lags, rolling, calendar), chronological `TimeSplit`.
- `climatology.py` — day-of-year/hour climatology shared by the ACC metric and the climatology model.
- `physics/` — `GridSpec` + pure-numpy FD ops (`laplacian`, `advect`, `step`, `pde_residual`), standalone-tested (blob advects at prescribed speed; diffusion variance grows ≈2κt).
- `models/` — `Model` ABC (`fit(train)`, `predict(history, init_times) -> Forecast`, save/load). Roster:
  - `baselines.py`: Persistence (deterministic), Climatology (ensemble/gaussian) — WeatherBench discipline.
  - `linear.py`: RidgeAR, closed-form per lead time, gaussian output via validation residual σ.
  - `hybrid.py`: **HybridPhysicsModel (no torch)** — NeuralGCM at toy scale: FD physics core with (κ, u, v) least-squares-estimated from training tendencies + ridge-learned 3×3-stencil correction inside the rollout; perturbed-IC ensemble.
  - `deep/` (torch extra, import-guarded): MLP with quantile heads (pinball loss), LSTM, and **GridPINNModel** — small CNN rollout with loss = MSE + λ·(PDE residual)² via differentiable torch FD ops (periodic BC via `torch.roll`).
- `metrics/` — registered callables: rmse, mae, bias, acc (needs climatology), crps_ensemble (Hersbach estimator), crps_gaussian (closed form), spread_skill; validated against hand-computed values.
- `evaluation/evaluator.py` — model × lead_time × metric tidy DataFrame, skill vs climatology, table printer.
- `pipeline/orchestrator.py` — `Experiment.run()`: config → load → split → fit → predict → evaluate → report.
- `cli.py` — argparse: `list-plugins | generate | run <config.toml> | demo | evaluate`.

**The shared toy PDE** (makes physics-informed pieces meaningful, not decorative): 2D advection–diffusion of temperature anomaly on a periodic 32×32 grid — the synthetic grid generator *integrates* it, the PINN is *constrained* by it, the hybrid model *steps* it and learns the residual correction.

### Repo-level files
`MEMORY.md` (decision/progress log — created at M1 with foundational decisions, **appended at every milestone**, per explicit user request), `docs/RESEARCH.md`, `README.md` (rewrite: quickstart, architecture, plugin-authoring guide), `examples/quickstart.py` + `examples/experiment.toml`, `.github/workflows/ci.yml` (core-only + deep jobs), `LICENSE` (MIT), `.gitignore`, `tests/` (pytest, fixtures for Open-Meteo JSON; deep tests behind `pytest.importorskip("torch")`).

## Milestones (each: pytest green → commit → append MEMORY.md)

1. **Scaffolding** — venv, pyproject, skeleton, registry, types, compat, MEMORY.md, RESEARCH.md, CI yml.
2. **Data layer** — climatology, physics ops, SyntheticSource (both modes), OpenMeteoSource + fixtures.
3. **Features + splits** — make_supervised (with leakage tests), TimeSplit.
4. **Metrics + Evaluator** — all 7 metrics with hand-computed reference tests; erf-vs-math.erf test.
5. **Baselines + RidgeAR** — persistence exactness test; ridge beats persistence at 6–24h leads.
6. **Hybrid physics model** — beats persistence on grid data; correction beats pure physics core.
7. **Orchestrator + CLI + demo** — config, Experiment, CLI smoke tests (in-process `main([...])`).
8. **Deep extra** — best-effort CPU torch install (`--extra-index-url https://download.pytorch.org/whl/cpu`); MLP/LSTM/PINN; PINN test: λ>0 reduces physics residual vs λ=0; verify core-only path still green with torch absent. *Fallback:* if torch won't install through the proxy, code ships behind the guard, deep tests skip, demo runs the 4 non-torch models — torch-optionality still verifiably holds.
9. **Polish + push** — README rewrite, optional lightgbm model (cut first if time-tight), ruff check, MEMORY.md wrap-up, `git push -u origin claude/weather-forecasting-system-pltmjj` (retry w/ backoff on network failure). No PR.

Cut order if time runs short: boosting → LSTM → hybrid ensemble mode (keep deterministic).

## Verification

```bash
cd /home/user/weather-forecast
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                      # core tests pass; deep tests SKIPPED
weather-forecast list-plugins
weather-forecast demo --seed 42                # synthetic → train 4 models → RMSE/MAE/bias/ACC/CRPS table + skill vs climatology
weather-forecast run examples/experiment.toml
pip install -e ".[deep]" --extra-index-url https://download.pytorch.org/whl/cpu   # best effort
pytest -q                                      # deep + PINN tests run (<~1 min CPU each)
python examples/quickstart.py
ruff check src tests
git push -u origin claude/weather-forecasting-system-pltmjj
```

Embedded acceptance checks: zero network access in tests; ridge & hybrid beat persistence; PINN residual demonstrably constrained; metrics match hand-computed values; core install works with torch entirely absent.
