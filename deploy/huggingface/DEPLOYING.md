# Deploying to Hugging Face Spaces

> **⚠️ Correction, added after this guide was first written:** as of a
> Hugging Face policy change dated **~July 21, 2026**, **the Docker SDK
> (and Gradio) now require a paid PRO/Team/Enterprise plan to create** —
> confirmed via HF's own `hub-docs` repository and multiple corroborating
> Hugging Face forum threads. Only static-HTML Spaces remain unrestricted-
> free. Everything below is still accurate *if you're on a plan that allows
> Docker Spaces*; if you're on a free account, see
> `../render/DEPLOYING.md` for the current free alternative instead (a
> smaller build, no torch/LightGBM models, but no cost). See `MEMORY.md`
> (M15) for the full story and sources.

Why HF Spaces and not GitHub Pages / Vercel / Supabase: the dashboard is a
persistent Python process doing real CPU work per request (fitting a ridge
model takes ~1-2s; the deep/boosting models can take tens of seconds), with
an installed footprint over 1GB once torch is in the mix. GitHub Pages only
serves static files (no server-side Python at all). Supabase's free compute
is Deno/TypeScript Edge Functions, not Python. Vercel's Python support is
serverless-only with a 10-second execution cap on the free tier, which the
heavier models would blow through, and its function-size limits make a
torch install unreliable. Hugging Face Spaces' free "CPU Basic" tier is a
real, always-listening Docker container (2 vCPU / 16GB RAM, no per-request
timeout) — the only free option here that needs no rewrite of the app
itself. See `MEMORY.md` (M14) for the full comparison this was based on.

## What's in this folder

- **`Dockerfile`** — installs `weather-forecast` straight from GitHub (not
  from a local copy) and runs `weather-forecast serve` on the port HF
  Spaces expects. Kept as a thin wrapper so the Space and the framework
  repo version independently.
- **`README.md`** — becomes the Space's own README (the YAML front matter
  at the top is how HF Spaces reads its config: SDK, port, etc.). This is
  a *different* file from the framework's root `README.md` — don't confuse
  the two or push this one over that one.

## Steps

1. Create a free account at [huggingface.co](https://huggingface.co) if you
   don't have one.
2. Go to **huggingface.co/new-space**. Pick a name, set visibility to
   Public, **SDK: Docker**, hardware: **CPU basic (free)**.
3. HF creates an empty git repo for the Space. Populate it with the two
   files in this folder — either:
   - **Web UI** (no git needed): open the Space's "Files" tab → "Add file"
     → upload `Dockerfile` and `README.md` from this folder.
   - **Git**: `git clone` the Space's repo URL (shown on its page), copy
     `Dockerfile` and `README.md` from this folder into it, commit, push.
4. HF builds the image automatically on push (a few minutes — it's
   installing torch). Once built, the Space starts serving at
   `https://<your-username>-<space-name>.hf.space/` on its own.

## Things worth knowing before you rely on this

- **Idle behavior**: free CPU Basic Spaces sleep after ~48 hours with no
  visitors and cold-restart (a few seconds — the image is already built,
  it's not reinstalling anything) on the next visit.
- **Pin the version for anything beyond a demo.** The Dockerfile installs
  `@main`. That branch moves; for reproducibility, edit the git URL to a
  specific tag or commit SHA instead of `@main`.
- **`main` may lag the latest feature work.** This project develops on a
  feature branch, merges to `develop`, then promotes to `main` — deliberate,
  separate steps (see the root `README.md`'s Branching section and
  `MEMORY.md`). Check the repo's branches if a feature you expect (e.g. the
  zip/country geocoding UI) isn't showing up; it may still be sitting on
  `develop` or a feature branch awaiting promotion. You can point the
  Dockerfile's git ref at any branch/tag to deploy from it directly.
- **Real-location lookups need outbound network**, which this sandbox's own
  development environment blocks (see `MEMORY.md` M2/M13) but a Hugging
  Face Space does not — `open_meteo` and zip/country geocoding should work
  for real once deployed here. That's untested from within this project's
  own dev environment; if something doesn't work, it's worth verifying
  directly against the Space's logs.
- **This isn't wired into CI.** Nothing here is exercised automatically;
  treat a deploy as a manual step to verify after pushing.
