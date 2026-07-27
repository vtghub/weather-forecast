# Render.com free web service for the dashboard -- the fallback target after
# Hugging Face Spaces started requiring a paid plan for Docker/Gradio Spaces
# (see ../huggingface/DEPLOYING.md for that history). See DEPLOYING.md in
# this folder for the tradeoffs this makes.
#
# Deliberately a "lite" build: core dependencies only (numpy/pandas/xarray),
# no [deep]/[boosting] extras. That keeps the image small and comfortably
# inside Render's free-tier 512MB RAM -- torch alone is over 1GB installed.
# The framework is designed to degrade gracefully without those extras: the
# registry simply doesn't list mlp/lstm/grid_pinn/gbm, everything else
# (persistence, climatology, ridge_ar, hybrid_physics, real Open-Meteo/
# zip-code lookups) works normally.

FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "weather-forecast @ git+https://github.com/vtghub/weather-forecast.git@main"

# Render assigns the listen port via $PORT at container start (commonly
# 10000, but treat it as opaque); shell form so the variable expands. The
# ${PORT:-10000} fallback also makes `docker run -p 10000:10000` work
# locally without setting PORT explicitly.
CMD ["sh", "-c", "weather-forecast serve --host 0.0.0.0 --port ${PORT:-10000} --no-browser"]
