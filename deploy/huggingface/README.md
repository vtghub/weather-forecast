---
title: Weather Forecast Dashboard
emoji: 🌦️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# weather-forecast dashboard

A modular, plug-and-play weather forecasting framework — pluggable data
sources, models from statistical baselines through physics-informed and
deep learning, WeatherBench-2-style evaluation. This Space runs its
interactive web dashboard: configure a run, compare models, inspect a
forecast chart with uncertainty bands.

Two synthetic presets (station and grid) work with no setup. Real-location
lookups (`open_meteo` source, zip/postal code + country) need this Space to
have outbound network access to `open-meteo.com` and `api.zippopotam.us`,
which the Docker SDK permits by default.

Source, docs, and the full CLI/library API:
https://github.com/vtghub/weather-forecast
