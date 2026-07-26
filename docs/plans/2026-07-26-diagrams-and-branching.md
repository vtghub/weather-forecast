# Diagrams, README/Brief, and Branch Promotion — Plan (approved 2026-07-26)

> Archived planning document for milestone M11. Outcomes are logged in
> `MEMORY.md` (M11 entry).

## Context

The weather-forecast framework is complete on the feature branch
`claude/weather-forecasting-system-pltmjj` (11 commits: registries, data
sources, 8 models, metrics/evaluator, orchestrator/CLI, serialization; 109
tests green). The user now wants (1) three diagrams — architecture, feature,
and request-flow — (2) a proper README and a repo brief, (3) the memory file
and diagrams maintained incrementally like MEMORY.md already is, and (4) a
real branch structure: feature → develop → main merges (the same convention
as their mcp-native-core repo: features land on develop, develop promotes to
main).

## Deliverables

### 1. Diagrams — `docs/ARCHITECTURE.md` (Mermaid, versioned as text)

Mermaid because it renders natively on GitHub and diffs/updates incrementally
like any source file (matching the "update incrementally" requirement).
One file, three sections, each with a short prose explanation:

1. **Architecture diagram** (`graph TB`): layered component view — CLI/config
   layer → orchestrator → the three registries (DATA_SOURCES, MODELS,
   METRICS) with their plugins → core services (features, climatology,
   physics ops shared by synthetic/hybrid/PINN, io) → the `Forecast` type at
   the center; extras (`[deep]`, `[boosting]`, `[io]`) marked with dashed
   borders; `weather_forecast.plugins` entry-point group shown as the
   third-party extension seam.
2. **Feature diagram** (`mindmap`): capability map — data (synthetic
   station/grid, open-meteo, file replay), models (baselines → statistical →
   boosting → deep → physics-informed), probabilistic output kinds,
   evaluation (WB2 metrics, skill, spread-skill), workflow (generate/run/
   demo/evaluate, TOML/JSON configs, plugin authoring), guarantees
   (offline-first, leakage-safe, core-only install).
3. **Request flow diagram** (`sequenceDiagram`): the `weather-forecast run`
   lifecycle — CLI → ExperimentConfig.from_file → Experiment.run →
   DATA_SOURCES.create/load → TimeSplit.split/init_times → Climatology.fit
   (train only) → per-model MODELS.create/fit(train)/predict(history, inits)
   → Evaluator.evaluate (align_truth at valid_time = init + lead; crps
   dispatch on forecast kind) → report tables/CSV + forecast_*.nc artifacts.
   A short second sequence for the offline `evaluate` path (load_forecast /
   load_dataset → Evaluator).

A maintenance note at the top: "update these diagrams in the same commit as
the structural change they describe" — mirroring the MEMORY.md convention.

### 2. Repo brief — `docs/BRIEF.md`

One-page orientation for a new reader: what the repo is (2 sentences), why it
exists (literature → three design lessons), status (branch model, test count,
extras), repo map (top-level dirs/files with one-liners), the four living
documents (README, BRIEF, ARCHITECTURE, MEMORY, RESEARCH) and when to update
each, and the roadmap snapshot from MEMORY.md M9/M10.

### 3. README refresh

Keep the current content (install/quickstart/tables/plugin guide are good);
changes:
- replace the ASCII architecture sketch with the Mermaid architecture diagram
  (GitHub renders it) and link to `docs/ARCHITECTURE.md` for the other two;
- add a "Documentation" section listing README / BRIEF / ARCHITECTURE /
  RESEARCH / MEMORY with one-line purposes;
- add a short "Branching" note: `develop` is the integration branch, `main`
  is release, features merge feature → develop → main.

### 4. MEMORY.md — M11 entry

Append: what was added (diagrams, brief, branch structure), the decision that
diagrams are Mermaid-as-code updated in the same commit as the change they
describe, and the branch-promotion convention now in effect.

### 5. Branch structure and merges

Current state: feature branch has everything; `main` = initial commit;
no `develop`. Steps (all on vtghub/weather-forecast):

1. Commit the docs work on the **feature branch** (develop-on-designated-
   branch rule) and push it.
2. `git checkout -b develop origin/main` → `git merge --no-ff
   claude/weather-forecasting-system-pltmjj` (no conflicts possible: main
   only has the initial commit, whose README the feature branch already
   rewrote — but verify) → `git push -u origin develop`.
3. `git checkout main` (tracking origin/main) → `git merge --no-ff develop`
   → `git push -u origin main`. Direct merges as requested; no PRs (none
   asked for).
4. Return to the feature branch afterward so future work continues there.
   Merge commit messages follow the repo's style with the standard
   attribution footer.

## Files

- `docs/ARCHITECTURE.md` (new — 3 Mermaid diagrams + maintenance note)
- `docs/BRIEF.md` (new)
- `README.md` (edit: mermaid architecture, docs index, branching note)
- `MEMORY.md` (append M11)

## Verification

```bash
cd /home/user/weather-forecast
.venv/bin/pytest -q                  # still 109 passed (docs-only code change)
.venv/bin/ruff check src tests
# mermaid syntax sanity: fence blocks well-formed (manual read; GitHub renders)
git log --oneline --graph --all      # shows feature -> develop -> main merges
git branch -a                        # feature, develop, main all pushed
```
