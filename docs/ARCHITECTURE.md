# Architecture, Features & Request Flow

Living diagrams for the framework, written as Mermaid so they render on
GitHub and diff like source code.

> **Maintenance rule:** these diagrams are updated *in the same commit* as
> the structural change they describe — exactly like `MEMORY.md` gets its
> entry per milestone. If you add a registry, model family, CLI command, or
> pipeline stage, touch this file in that commit.

---

## 1. Architecture diagram

Layered component view. Solid boxes ship in the core install
(numpy/pandas/xarray only); dashed boxes need an optional extra. The
entry-point group on the left is the third-party extension seam — external
packages register plugins there without touching this repo.

```mermaid
graph TB
    subgraph interface["Interface layer"]
        CLI["cli.py<br/>list-plugins | generate | run | demo | evaluate | serve"]
        CFG["config.py<br/>ExperimentConfig (TOML/JSON)"]
        QS["examples/quickstart.py<br/>(library API)"]
        UI["ui/server.py<br/>stdlib http.server dashboard<br/>GET / · /api/plugins · POST /api/run"]
    end

    subgraph orchestration["Orchestration"]
        EXP["pipeline/orchestrator.py<br/>Experiment.build() / .run()"]
        RUNNER["ui/runner.py<br/>request → Experiment.build() → chart JSON"]
    end

    subgraph registries["Plugin registries (registry.py)"]
        DSR["DATA_SOURCES"]
        MR["MODELS"]
        MTR["METRICS"]
    end

    EP(["entry-point group<br/>weather_forecast.plugins<br/>(third-party plugins)"]) -.registers into.-> registries

    subgraph sources["Data sources"]
        SYN["synthetic<br/>station + grid modes"]
        OM["open_meteo<br/>(lat/lon or zip+country;<br/>fixture-tested connector)"]
        FILE["file<br/>(.csv / .nc replay)"]
    end

    GEO["geocoding.py<br/>zip/postal + country -&gt; lat/lon<br/>(Zippopotam.us, keyless)"] -- resolves location for --> OM

    subgraph models["Models"]
        BASE["persistence · climatology<br/>(WeatherBench baselines)"]
        RIDGE["ridge_ar<br/>(closed-form, gaussian)"]
        HYB["hybrid_physics<br/>PDE core + learned Δu,Δv<br/>+ stochastic-physics ensemble"]
        GBM["gbm (quantile trees)"]:::extra
        DEEP["mlp · lstm · grid_pinn<br/>(PINN: MSE + λ·PDE residual²)"]:::extra
    end

    subgraph metrics["Metrics"]
        DET["rmse · mae · bias · acc"]
        PROB["crps (kind-dispatching)<br/>spread_skill"]
    end

    subgraph core["Core services"]
        TYPES["types.py<br/><b>Forecast</b> kind ∈ {deterministic,<br/>gaussian, quantile, ensemble}<br/>ForecastTask · align_truth"]
        FEAT["features/<br/>build_features · make_supervised<br/>TimeSplit (leakage-safe)"]
        CLIM["climatology.py<br/>(month, hour) bins"]
        PHYS["physics/<br/>advection–diffusion FD ops<br/>(+ torch mirror in deep/pinn)"]
        IO["io.py<br/>forecast .nc/.pkl · dataset .csv/.nc"]:::extra
        EVAL["evaluation/<br/>Evaluator → EvaluationReport"]
    end

    CLI --> CFG --> EXP
    CLI --> UI --> RUNNER --> EXP
    QS --> registries
    EXP --> DSR & MR & MTR
    DSR --> SYN & OM & FILE
    MR --> BASE & RIDGE & HYB & GBM & DEEP
    MTR --> DET & PROB
    SYN -- integrates PDE --> PHYS
    HYB -- steps PDE --> PHYS
    DEEP -- residual penalty --> PHYS
    RIDGE & GBM & DEEP --> FEAT
    BASE & DET --> CLIM
    models -- produce --> TYPES
    EVAL --> MTR
    EVAL --> TYPES
    EXP --> EVAL
    EXP --> IO

    classDef extra stroke-dasharray: 5 5;
```

Key structural facts the diagram encodes:

- **Everything routes through the three registries** — the orchestrator
  never imports a concrete source/model/metric class.
- **`Forecast` is the lingua franca**: every model emits one, every metric
  consumes one, and `align_truth` pins verification to
  `valid_time = init_time + lead_time`.
- **One PDE, three consumers**: `physics/` is shared by the synthetic grid
  generator (integrates it), the hybrid model (steps it), and the PINN
  (penalizes violating it) — same discretization everywhere.
- **Extras degrade cleanly**: dashed components exist only when their extra
  is installed; the registries simply don't list them otherwise.
- **The dashboard is a thin view, not a parallel implementation**:
  `ui/runner.py` builds an `ExperimentConfig` from the request body and
  calls the same `Experiment.build()` the CLI's `run`/`demo` commands call;
  the only UI-specific code is picking one plottable series (a station, or
  the domain mean for grid data) and JSON-safety (NaN → `null`).
- **Geocoding is a location resolver, not a data source**: it plugs into
  `OpenMeteoSource.__init__` only, so every caller — a config file, the CLI's
  `run`/`lookup`, the dashboard — gets zip-code support for free without any
  special-casing elsewhere; the registry never needs to know coordinates were
  resolved from a zip code rather than typed in directly.

---

## 2. Feature diagram

Capability map of what the framework offers today.

```mermaid
mindmap
  root((weather-forecast))
    Data
      Synthetic station<br/>cycles + AR1 + spatial corr
      Synthetic grid<br/>true advection–diffusion PDE
      Open-Meteo connector<br/>keyless, ERA5 archive
      Zip/postal code geocoding<br/>Zippopotam.us, keyless
      File replay .csv/.nc
    Models
      Baselines
        Persistence
        Climatology
      Statistical
        Ridge AR closed-form
      Boosting extra
        LightGBM quantile trees
      Deep extra
        MLP quantile heads
        LSTM sequences
        Grid PINN soft constraint
      Physics-informed
        Hybrid PDE core + learned correction
        Stochastic-physics ensembles
    Probabilistic output
      deterministic
      gaussian μ σ
      quantile
      ensemble members
    Evaluation
      RMSE MAE bias
      ACC vs climatology
      CRPS kind-dispatching
      Spread–skill
      Skill scores vs reference
    Workflow
      TOML JSON experiment configs
      CLI generate run demo evaluate serve geocode lookup
      Forecast files .nc .pkl
      Plugin authoring via entry points
    Daily-usage UI
      weather-forecast serve
      Local browser dashboard
      Station or grid presets
      Interactive station and issue-time picker
      Metric tables and skill scores
      Inline SVG forecast chart with spread band
      Zero extra dependency stdlib only
    Guarantees
      Offline-first no network in tests
      Leakage-safe features
      Core install numpy pandas xarray only
      145 tests CI core+deep
```

---

## 3. Request flow diagram

The `weather-forecast run <config>` lifecycle (the `demo` command builds the
same config in code; `quickstart.py` drives the same calls directly).

```mermaid
sequenceDiagram
    actor U as User
    participant CLI as cli.py
    participant CFG as ExperimentConfig
    participant EXP as Experiment
    participant DS as DATA_SOURCES → DataSource
    participant SPL as TimeSplit
    participant CL as Climatology
    participant M as MODELS → Model (×N)
    participant EV as Evaluator
    participant IO as io.py

    U->>CLI: weather-forecast run exp.toml --output runs/
    CLI->>CFG: from_file(exp.toml)
    CLI->>EXP: Experiment(config).run()
    EXP->>DS: create(name, **params)
    Note over DS: open_meteo only: if zip_code/country were given<br/>instead of lat/lon, Geocoder.lookup() resolves them here
    EXP->>DS: .load(start, end, vars, freq)
    DS-->>EXP: xr.Dataset (time, station) | (time, y, x)
    EXP->>SPL: split(ds) → train / val / test
    EXP->>SPL: init_times(test, max_lead, every)
    EXP->>CL: Climatology.fit(train, target)   %% train only — no leakage
    loop each model in config
        EXP->>M: create(name, task, **params)
        EXP->>M: fit(train)
        EXP->>M: predict(history=ds, init_times)
        M-->>EXP: Forecast(kind, data[init_time, lead_time, …])
    end
    EXP->>EV: evaluate({label: Forecast}, truth=test)
    Note over EV: align_truth: obs at valid_time = init + lead<br/>crps dispatches on forecast kind<br/>acc uses train-fitted climatology
    EV-->>EXP: EvaluationReport (model × metric × lead)
    EXP->>IO: save_forecast(each) + report.save(csv)
    EXP-->>CLI: report
    CLI-->>U: summary tables + skill vs climatology
```

Offline re-scoring path (`evaluate` on saved artifacts):

```mermaid
sequenceDiagram
    actor U as User
    participant CLI as cli.py
    participant IO as io.py
    participant CL as Climatology
    participant EV as Evaluator

    U->>CLI: weather-forecast evaluate fc_*.nc --truth obs.csv --train obs.csv
    CLI->>IO: load_forecast(each .nc/.pkl) → Forecast (self-describing attrs)
    CLI->>IO: load_dataset(truth), load_dataset(train)
    CLI->>CL: Climatology.fit(train)      %% enables acc + skill
    CLI->>EV: evaluate({model_name: Forecast}, truth)
    EV-->>CLI: EvaluationReport
    CLI-->>U: tables (+ evaluation.csv with --output)
```

Daily-usage dashboard path (`weather-forecast serve`, browser-driven):

```mermaid
sequenceDiagram
    actor U as User (browser)
    participant SRV as ui/server.py (http.server)
    participant RUN as ui/runner.py
    participant EXP as Experiment
    participant EV as Evaluator

    U->>SRV: weather-forecast serve → GET /
    SRV-->>U: dashboard_html.py (inline CSS/JS, no CDN)
    U->>SRV: GET /api/plugins
    SRV->>RUN: list_plugins()
    RUN-->>U: sources · models · metrics · extras available
    U->>SRV: POST /api/run {source, task, split, models, metrics}
    SRV->>RUN: run_experiment(payload)
    RUN->>RUN: ExperimentConfig.from_dict(payload)
    RUN->>EXP: Experiment(config).build()  %% same call the CLI uses
    EXP-->>RUN: ExperimentRun(dataset, train, test, init_times, climatology, forecasts)
    RUN->>EV: Evaluator(metrics, climatology).evaluate(forecasts, test)
    EV-->>RUN: EvaluationReport
    Note over RUN: reduce to one station (or grid domain mean),<br/>slice history + forecast means/bands at the chosen init_time,<br/>sanitize NaN/Inf → null
    RUN-->>SRV: JSON {tables, skill, chart}
    SRV-->>U: 200 application/json
    Note over U: vanilla-JS renders metric tables +<br/>an inline SVG line chart client-side
    U->>SRV: (station/init-time dropdown change) → POST /api/run again
```

Zip-code lookup path (`geocode` and `lookup`, model-free — no `Experiment` involved):

```mermaid
sequenceDiagram
    actor U as User
    participant CLI as cli.py
    participant GEO as Geocoder (geocoding.py)
    participant OM as OpenMeteoSource

    U->>CLI: weather-forecast geocode 90210 US
    CLI->>GEO: lookup("90210", "US")
    GEO->>GEO: build_url + Zippopotam.us request
    GEO-->>CLI: GeocodeResult(place_name, lat, lon, ...)
    CLI-->>U: "90210, US: Beverly Hills (34.1030, -118.4065)"

    U->>CLI: weather-forecast lookup --zip 10115 --country DE --days 5
    CLI->>OM: DATA_SOURCES.create("open_meteo", zip_code, country, endpoint)
    OM->>GEO: lookup(zip_code, country)   %% same resolver as above
    GEO-->>OM: GeocodeResult
    CLI->>OM: load(start, end, variables)
    OM-->>CLI: xr.Dataset (single station)
    CLI-->>U: printed table (+ optional --out CSV)
```


