# Plan Archive, Repo Description, Daily-Usage UI — Plan (approved 2026-07-26)

> Archived planning document for milestone M12. Outcomes are logged in
> `MEMORY.md` (M12 entry).

## Context

Three asks: (1) start saving approved plan documents in the repo alongside
`MEMORY.md`, retroactively for M1–M11 and going forward; (2) give the GitHub
repository a brief summary description; (3) add a UI so the framework is
usable day to day, not just via CLI/Python API.

## 1. Plan archive

`docs/plans/`, one file per planning cycle named `YYYY-MM-DD-<slug>.md`,
plus a `README.md` index mapping each plan to the MEMORY.md entries that
record its outcome. Plans are historical — not rewritten after the fact;
divergences go in MEMORY.md, not back into the plan file. Backfilled the two
plans that predate this convention (M1–M9 framework plan, M11
diagrams/branching plan) from this session's own plan-mode history, and add
this document for M12 itself.

## 2. Repo description

Checked the available GitHub MCP tools (`create_or_update_file`,
`update_pull_request`, `create_repository`, `fork_repository`,
`list_repository_collaborators`, plus the issue/PR/actions/search set) —
none expose repository metadata editing (the "About" description/topics
field is a `PATCH /repos/{owner}/{repo}` operation, not present in this
toolset), and direct API/gh-CLI calls are off-limits per this session's
GitHub-access rules. So: provide exact description + topics text for the
user to paste into the repo's About settings, and put the same one-line
summary at the very top of the README (the text GitHub uses for social
previews and the line most readers see first).

## 3. Daily-usage UI

**Decision: a stdlib-only local web dashboard, no new dependency.** A
Flask/FastAPI app would need a new extra; the project's whole ethos is
"core stays light, extras are opt-in," and `http.server` is sufficient for a
single-user local tool. This means the UI works in *every* install tier,
including a bare `pip install -e .` — arguably the framework's most
accessible interface yet.

- `weather_forecast/ui/`: `server.py` (`ThreadingHTTPServer` + a small JSON
  router), `runner.py` (turns a request dict into a data load → split →
  fit → predict → evaluate run using the exact same registries/classes the
  CLI uses — no parallel code path), `dashboard_html.py` (a single
  self-contained HTML/CSS/vanilla-JS page, hand-rolled inline SVG line
  charts — no CDN fetch, keeping the offline-first guarantee).
- Routes: `GET /` (dashboard shell), `GET /api/plugins` (registries +
  availability of extras, for populating the model checklist), `POST
  /api/run` (executes one experiment from form parameters, returns metric
  tables, skill scores, and a chart payload for one station/domain-mean
  series), `GET /health`.
- CLI: `weather-forecast serve [--host] [--port] [--no-browser]`.
- Scope for v1: station-mode charting (a selectable station or domain mean
  for grid mode); one run per request (no background jobs/queueing — runs
  are seconds for non-deep models, low tens of seconds for deep ones, which
  is acceptable for an interactive click).
- Tests: exercise `runner.py` directly (fast, no HTTP), plus one real
  end-to-end test that starts the server on an ephemeral port and hits
  `/api/plugins` and `/api/run` over `urllib` to verify the wiring.

## Files

- `src/weather_forecast/ui/__init__.py`, `runner.py`, `server.py`,
  `dashboard_html.py`
- `src/weather_forecast/cli.py` (add `serve` subcommand)
- `docs/plans/README.md` + 3 plan docs (this one and two backfilled)
- `docs/ARCHITECTURE.md` (add the UI to diagram 1, a UI entry in diagram 2,
  a fourth sequence diagram for the dashboard request flow)
- `README.md` (Daily usage / Web UI section, repo description snippet)
- `MEMORY.md` (M12 entry)

## Verification

```bash
cd /home/user/weather-forecast
.venv/bin/pytest -q                        # existing suite + new UI tests green
.venv/bin/ruff check src tests
.venv/bin/weather-forecast serve --port 8765 --no-browser &
curl -s localhost:8765/api/plugins | head
curl -s -X POST localhost:8765/api/run -H 'content-type: application/json' \
  -d '{"source":"synthetic","source_params":{"mode":"station","n_stations":3,"seed":1}, ...}'
kill %1
git push -u origin claude/weather-forecasting-system-pltmjj
```
