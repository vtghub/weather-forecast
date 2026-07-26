"""Experiment configuration: plain dataclasses, loadable from TOML or JSON.

No YAML dependency — TOML ships in the stdlib (``tomllib``) and is expressive
enough. See ``examples/experiment.toml`` for the file shape.
"""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from weather_forecast.types import ForecastTask


@dataclass(frozen=True)
class PluginSpec:
    """A registry name plus constructor parameters."""

    name: str
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def parse(cls, raw: str | dict) -> "PluginSpec":
        if isinstance(raw, str):
            return cls(name=raw)
        return cls(name=raw["name"], params=dict(raw.get("params", {})))


@dataclass(frozen=True)
class SplitConfig:
    train: float = 0.7
    val: float = 0.15
    init_every: str = "6h"


@dataclass
class ExperimentConfig:
    source: PluginSpec
    start: str
    end: str
    models: list[PluginSpec]
    task: ForecastTask = field(default_factory=ForecastTask)
    split: SplitConfig = field(default_factory=SplitConfig)
    metrics: list[str] = field(default_factory=lambda: ["rmse", "mae", "bias", "acc", "crps"])
    variables: tuple[str, ...] = ("t2m",)
    output_dir: Path | None = None

    @classmethod
    def from_dict(cls, raw: dict) -> "ExperimentConfig":
        task_raw = raw.get("task", {})
        lead_hours = task_raw.get("lead_hours", [1, 3, 6, 12, 24])
        task = ForecastTask(
            target=task_raw.get("target", "t2m"),
            lead_times=tuple(pd.Timedelta(hours=h) for h in lead_hours),
            freq=task_raw.get("freq", "1h"),
            covariates=tuple(task_raw.get("covariates", ())),
        )
        data = raw.get("data", {})
        if "start" not in data or "end" not in data:
            raise ValueError("config needs [data] start and end")
        models = [PluginSpec.parse(m) for m in raw.get("models", [])]
        if not models:
            raise ValueError("config needs at least one entry in [[models]]")
        split_raw = raw.get("split", {})
        out = raw.get("output_dir")
        return cls(
            source=PluginSpec.parse(raw["source"]),
            start=str(data["start"]),
            end=str(data["end"]),
            models=models,
            task=task,
            split=SplitConfig(
                train=split_raw.get("train", 0.7),
                val=split_raw.get("val", 0.15),
                init_every=split_raw.get("init_every", "6h"),
            ),
            metrics=list(raw.get("metrics", ["rmse", "mae", "bias", "acc", "crps"])),
            variables=tuple(raw.get("variables", ("t2m",))),
            output_dir=Path(out) if out else None,
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "ExperimentConfig":
        path = Path(path)
        if path.suffix == ".toml":
            raw = tomllib.loads(path.read_text())
        elif path.suffix == ".json":
            raw = json.loads(path.read_text())
        else:
            raise ValueError(f"unsupported config format {path.suffix!r} (use .toml or .json)")
        return cls.from_dict(raw)
