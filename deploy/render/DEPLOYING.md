# Deploying to Render (the current free path)

## Why this file exists

`deploy/huggingface/` was written when Hugging Face Spaces' free "CPU
Basic" tier supported the Docker SDK with no restriction. As of a Hugging
Face policy change dated **~July 21, 2026** (confirmed via HF's own
`hub-docs` repo and multiple corroborating forum threads — see the
correction at the top of `../huggingface/DEPLOYING.md`), **both the Docker
and Gradio Space SDKs now require a paid PRO/Team/Enterprise plan to
create.** The only unrestricted-free Space type left is static HTML, which
can't run this app's backend. That guide is kept for anyone on a paid HF
plan, or in case the policy reverts (Hugging Face's own community has been
loudly pushing back on this change).

Render.com's free web service tier is the current best free, no-card-
required alternative that can still run a persistent process with real
outbound network access — at the cost of a smaller, `[deep]`/`[boosting]`-
free build and idle sleep. **Verify these specifics against Render's own
current docs before relying on them** — this whole area has moved fast
this year; treat everything below as "true when written," not guaranteed.

## What you get, and what you give up

- **Included**: `persistence`, `climatology`, `ridge_ar`, `hybrid_physics`
  (all pure numpy/pandas — the physics-informed hybrid model is *not* a
  deep-learning model, so it's still here), the full CLI, the dashboard,
  and real Open-Meteo/zip-code lookups (Render's free tier permits
  outbound calls to third-party APIs, unlike some other free hosts).
- **Not included**: `mlp`, `lstm`, `grid_pinn` (torch) and `gbm`
  (LightGBM) — the Dockerfile installs `weather-forecast` with no extras to
  keep the image well under the free tier's 512MB RAM (torch alone is
  over 1GB installed). The registry simply won't list these models; nothing
  else changes.
- **Free-tier limits to expect**: ~512MB RAM / 0.1 CPU, and the service
  **spins down after ~15 minutes idle**, cold-restarting (30-60s) on the
  next request — fine for occasional/demo use, not for something you expect
  to be instantly responsive at all times.

## Steps

**Option A — Blueprint (uses `render.yaml` in this folder):**
1. Create a free account at [render.com](https://render.com) (no card
   required for the free tier, at least as of this writing).
2. New → Blueprint → connect your GitHub account and pick this repo.
   Render should detect `deploy/render/render.yaml` and pre-fill the
   service config from it.
3. Confirm and deploy. First build installs the framework from GitHub —
   a few minutes.

**Option B — manual Web Service (no render.yaml needed):**
1. New → Web Service → connect this repo.
2. Runtime: **Docker**. Dockerfile path: `deploy/render/Dockerfile`.
   Docker build context: `.` (repo root).
3. Plan: **Free**. Leave the port field as Render's default — the
   Dockerfile reads `$PORT` itself.
4. Deploy.

Once live, Render gives you a `https://<service-name>.onrender.com` URL.

## If you want the full model roster (torch + LightGBM) instead

That needs either a paid Hugging Face plan (PRO for a personal account —
see `../huggingface/DEPLOYING.md`, whose Dockerfile is unchanged and ready
to go once you're on a plan that allows Docker Spaces again), or a bigger
paid tier elsewhere with more RAM. There is currently no free, card-free
host found that comfortably fits torch's footprint with no timeout — see
`MEMORY.md` (M15) for the full comparison this conclusion is based on.

## Pinning and updates

Same advice as the Hugging Face guide: the Dockerfile installs `@main`,
which moves. Pin to a tag or commit SHA for anything beyond a demo, and
check which branch actually has the feature you expect — see this
project's `README.md` Branching section.
