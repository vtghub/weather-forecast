# Free Public Hosting for the Dashboard — Plan (approved 2026-07-26)

> Archived planning document for milestone M14. Outcomes are logged in
> `MEMORY.md` (M14 entry).

## Context

User question: "Can we host on free public spaces like GitHub, Vercel,
Supabase?" `weather-forecast serve` is a persistent Python process doing
real per-request CPU work (ridge/persistence/climatology ~1-2s; torch/
LightGBM models "tens of seconds" per the framework's own docs), with an
installed footprint that grows from a few MB to ~1.2GB once the `[deep]`
extra (torch) is in play. That profile needed checking against each named
platform's *current* free-tier specifics before recommending anything —
policies and limits change often enough that stale knowledge would mislead.

## Research (via a research subagent, since this changes frequently)

| Platform | Verdict | Why |
|---|---|---|
| GitHub Pages | No | Static files only, no server-side Python. (GitHub Actions on a schedule could regenerate a static snapshot — different architecture from the live dashboard.) |
| Vercel | No, not without a rewrite | Python only as serverless Functions (no persistent process); Hobby tier 10s execution cap kills any torch/LightGBM request; function bundle size limits (~250-500MB, sources conflict) make a torch install unreliable regardless. |
| Supabase | No | Free compute is Deno/TypeScript Edge Functions — not a Python host. DB/Auth/Storage backend a separately-hosted Python app could use, not a compute target itself. |
| **Hugging Face Spaces** | **Yes** | Free "CPU Basic": real always-listening Docker container, 2 vCPU/16GB RAM, no per-request timeout. torch/lightgbm install without issue. Sleeps after ~48h idle, fast cold-restart (image already built). |
| Render.com | Marginal | Persistent Docker like HF, but free tier is only 512MB RAM/0.1 CPU — tight-to-insufficient with torch loaded; spins down after 15 min idle. |
| Fly.io / Railway | No | Both removed meaningful free tiers by 2026 (trial-credit-then-paid). |
| PythonAnywhere free | No (for this use case) | Outbound network restricted to an allowlist — would likely block calls to open-meteo.com/api.zippopotam.us. |

Asked the user to pick given this table (`AskUserQuestion`); they chose
Hugging Face Spaces.

## Deliverable

`deploy/huggingface/`:
- `Dockerfile` — thin wrapper: `apt-get install git` (needed for pip's
  `git+https://` installer, absent from `python:3.11-slim`), then `pip
  install "weather-forecast[deep,boosting] @ git+https://github.com/
  vtghub/weather-forecast.git@main"` with the CPU-only torch wheel index,
  then `CMD weather-forecast serve --host 0.0.0.0 --port 7860 --no-browser`.
- `README.md` — the Space's own README (HF YAML front matter: `sdk: docker`,
  `app_port: 7860`, etc.) — a **different file** from the framework's root
  README, to avoid metadata collision if this repo is ever pushed directly
  as a Space's git remote.
- `DEPLOYING.md` — the comparison table above plus exact setup steps, idle/
  sleep behavior, version-pinning advice, and the explicit heads-up that
  `main` currently lags the feature branch (M13's zip/country geocoding
  isn't merged yet).

Thin-wrapper design chosen over vendoring source into the Space repo so the
Space and the framework version independently, and a Space update is just
"edit the Dockerfile's git ref, push" rather than syncing two full repos.

## Verification

Full container build isn't possible from this dev sandbox — its proxy
blocks Docker Hub's registry CDN outright (confirmed: a local test build
against `python:3.11-slim` failed at the `FROM` layer with a 403), the same
restrictive pattern as every other external host touched this session
(Open-Meteo, Zippopotam, Hugging Face itself). What was verified instead:

```bash
# Dockerfile reviewed line by line manually (no hadolint available offline)
python -c "from packaging.requirements import Requirement; \
  print(Requirement('weather-forecast[deep,boosting] @ git+https://github.com/vtghub/weather-forecast.git@main'))"
# -> parses cleanly: confirms valid PEP 508 syntax pip will accept
```

`--host 0.0.0.0` and `--no-browser` were already exercised in real-browser
testing during M12/M13 (Playwright against `weather-forecast serve`), so
those flags are known-good; only the container-specific wiring (git install
step, base image, port) was new and needed review. A real deploy remains
the only way to close the end-to-end gap — flagged plainly in
`DEPLOYING.md` rather than claimed as tested.
