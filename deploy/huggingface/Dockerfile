# Hugging Face Space (Docker SDK) for weather-forecast's dashboard.
#
# Thin wrapper by design: it installs the published framework straight from
# GitHub rather than vendoring source into the Space repo, so the Space and
# the framework repo stay independently versioned -- see
# deploy/huggingface/DEPLOYING.md for the full setup walkthrough.

FROM python:3.11-slim

# pip's git+https installer shells out to the `git` binary, which the slim
# base image doesn't include.
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch wheel: smaller image, no CUDA libraries needed on HF's free
# CPU Basic tier. Pin @main to track the released branch; see DEPLOYING.md
# for how to pin a specific tag/commit instead.
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    "weather-forecast[deep,boosting] @ git+https://github.com/vtghub/weather-forecast.git@main"

# HF Spaces' Docker SDK proxies this fixed port (declared as app_port in README.md).
EXPOSE 7860

CMD ["weather-forecast", "serve", "--host", "0.0.0.0", "--port", "7860", "--no-browser"]
