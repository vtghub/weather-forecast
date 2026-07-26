# Literature Review: ML Weather Forecasting (2023–2026)

A survey of the work this framework's design draws on, and what each strand
contributed to the architecture.

## 1. Global data-driven weather models

The 2023–2025 wave proved that models trained on reanalysis (ERA5) can match
or beat operational numerical weather prediction (NWP) at a tiny fraction of
the inference cost:

| Model | Org | Core idea | Significance |
|---|---|---|---|
| **GraphCast** (Science 2023) | DeepMind | GNN on an icosahedral mesh, autoregressive | First to broadly beat ECMWF HRES deterministic; 10-day global forecast in ~60 s on one GPU |
| **Pangu-Weather** (Nature 2023) | Huawei | 3D Earth-specific Swin transformer, hierarchical lead-time models | First AI model integrated into operational workflows |
| **FourCastNet / SFNO** | NVIDIA | Fourier/spherical neural operators | Operator-learning route; basis of NVIDIA Earth-2 |
| **GenCast** (Nature 2024) | DeepMind | Conditional **diffusion** ensemble | Beat ECMWF ENS on 97.2% of 1,320 targets — made probabilistic forecasting the frontier |
| **Aurora** (Nature 2025) | Microsoft | Foundation model, pretrain → fine-tune | One backbone across atmosphere tasks (weather, air quality, waves) |
| **AIFS** | ECMWF | GNN/transformer, built on **Anemoi** | Operational at ECMWF since Feb 2025, run 24/7 beside the physics-based IFS |
| FuXi, FengWu, Stormer | various | cascaded / multi-timescale transformers | Pushed skillful lead times past 10 days |

**Design takeaways for this framework:**
- *Probabilistic output is first-class* (`Forecast.kind`: deterministic /
  gaussian / quantile / ensemble). GenCast settled this.
- *Composability wins*: ECMWF moved AIFS onto Anemoi precisely because
  dataset generation, training, and inference decompose into swappable
  packages. Our registry + entry-point plugin system is the same idea at
  library scale.
- *Autoregressive rollout* is the dominant inference pattern — our grid
  models (hybrid, PINN) roll a one-step core out over lead times.

## 2. Physics-informed and hybrid approaches

Pure data-driven models can drift, blur, and violate conservation. The
responses in the literature form a spectrum:

- **NeuralGCM** (Google, Nature 2024): a *differentiable dynamical core*
  solves the resolved equations while a neural network learns the unresolved
  physics (parameterizations), trained end-to-end through the solver. Keeps
  geostrophic balance, wave propagation, and stable multi-decade climate
  statistics. → Our `HybridPhysicsModel` is this pattern at toy scale: a
  finite-difference advection–diffusion core with parameters fit from data,
  plus a learned correction applied inside the rollout.
- **ClimODE / WeatherODE**: physics-informed neural ODEs built around
  advection/continuity structure with learned source terms.
- **PINN-style soft constraints**: add `λ · ‖PDE residual‖²` to the training
  loss so the network is penalized for violating known dynamics. → Our
  `GridPINNModel` does exactly this with a differentiable
  advection–diffusion residual.
- **Hard constraints**: conservation enforced by construction (projection
  layers, flux-form outputs). Out of scope here, noted as an extension point.
- **DYffusion** and dynamics-informed diffusion: couple the generative
  process itself to temporal dynamics.

**Why our toy PDE is meaningful:** the synthetic grid generator *integrates*
2D advection–diffusion with stochastic forcing, the PINN is *constrained* by
the same equation, and the hybrid model *steps* it and learns the residual.
The physics term therefore describes the true data-generating process — the
constraint is real, not decorative — while everything stays CPU-trainable in
minutes.

## 3. Evaluation: the WeatherBench 2 discipline

WeatherBench 2 (Rasp et al., 2024) standardized how data-driven models are
compared: headline deterministic metrics **RMSE** and **ACC** (anomaly
correlation vs. a day-of-year climatology), **bias**, and for ensembles
**CRPS** and **spread–skill**; always scored per variable and lead time; and
always against the two mandatory baselines, **persistence** and
**climatology** — a model that can't beat those isn't forecasting.

This framework adopts all of it: the metric registry ships exactly those
metrics, the evaluator reports model × lead-time tables with skill scores
relative to climatology, and persistence/climatology are built-in models, not
afterthoughts.

## 4. Data access landscape

- **Open-Meteo**: free, keyless APIs aggregating 30+ operational models
  (GFS, HRRR, ICON, AROME, …) plus an ERA5 archive back to 1940 and a
  historical-forecast archive — ideal for training post-processing/station
  models. → `OpenMeteoSource` connector (fixture-tested; live use requires
  network).
- **ERA5** (ECMWF reanalysis): the de-facto training corpus for the global
  models above, via the CDS API or WeatherBench 2's cloud-optimized Zarr
  mirrors.
- **NOAA NOMADS / AWS Open Data**: raw GRIB feeds of GFS/HRRR runs.

## 5. Where this framework sits

This is not an attempt to reproduce GraphCast. It is the *scaffolding* those
systems taught the community to want: pluggable sources → leakage-safe
feature pipeline → interchangeable models spanning the
statistical ↔ physics-informed ↔ deep spectrum → WeatherBench-style
probabilistic evaluation — small enough to run offline on a laptop CPU,
structured so that any piece (a real ERA5 source, a graph model, a diffusion
ensemble) plugs in without touching the core.

## References

- Lam et al., *Learning skillful medium-range global weather forecasting*, Science (2023) — GraphCast
- Price et al., *Probabilistic weather forecasting with machine learning*, Nature (2024) — GenCast
- Bi et al., *Accurate medium-range global weather forecasting with 3D neural networks*, Nature (2023) — Pangu-Weather
- Pathak et al., *FourCastNet* (2022); Bonev et al., *Spherical Fourier Neural Operators* (2023)
- Bodnar et al., *Aurora: a foundation model for the Earth system*, Nature (2025)
- Lang et al., *AIFS — ECMWF's data-driven forecasting system* (2024; operational 2025); Anemoi framework, ECMWF
- Kochkov et al., *Neural general circulation models for weather and climate*, Nature (2024) — NeuralGCM
- Verma et al., *ClimODE* (ICLR 2024); *WeatherODE* (2024)
- Cachay et al., *DYffusion: dynamics-informed diffusion* (NeurIPS 2023)
- Rasp et al., *WeatherBench 2*, JAMES (2024)
