"""Evaluate many models' forecasts with many metrics, WeatherBench 2 style."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import xarray as xr

from weather_forecast.climatology import Climatology
from weather_forecast.registry import METRICS
from weather_forecast.types import Forecast


@dataclass
class EvaluationReport:
    """Tidy results: one row per (model, metric, lead_time)."""

    frame: pd.DataFrame  # columns: model, metric, lead_time, value

    def to_frame(self) -> pd.DataFrame:
        return self.frame.copy()

    def table(self, metric: str) -> pd.DataFrame:
        """model × lead-time table for one metric (lead times as hours)."""
        sub = self.frame[self.frame["metric"] == metric]
        if sub.empty:
            raise KeyError(f"metric {metric!r} not in report")
        out = sub.pivot(index="model", columns="lead_time", values="value")
        out.columns = [f"+{td / pd.Timedelta('1h'):g}h" for td in out.columns]
        return out

    def skill(self, metric: str = "rmse", reference: str = "climatology") -> pd.DataFrame:
        """Skill score 1 - metric_model / metric_reference (positive = better)."""
        table = self.table(metric)
        if reference not in table.index:
            raise KeyError(f"reference model {reference!r} not evaluated")
        return 1.0 - table.div(table.loc[reference], axis=1)

    def summary(self) -> str:
        lines = []
        for metric in self.frame["metric"].unique():
            table = self.table(metric)
            # order models by average score (lower better, except ACC-like)
            ascending = metric not in ("acc",)
            table = table.loc[table.mean(axis=1).sort_values(ascending=ascending).index]
            lines.append(f"== {metric} ==")
            lines.append(table.to_string(float_format=lambda v: f"{v:8.3f}"))
            lines.append("")
        return "\n".join(lines)

    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "evaluation.csv"
        out = self.frame.copy()
        out["lead_time"] = out["lead_time"] / pd.Timedelta("1h")
        out = out.rename(columns={"lead_time": "lead_hours"})
        out.to_csv(path, index=False)
        return path


class Evaluator:
    """Applies registered metrics to a set of named forecasts against truth."""

    def __init__(self, metrics: list[str] | None = None,
                 climatology: Climatology | None = None):
        self.metric_names = metrics or ["rmse", "mae", "bias", "crps"]
        self.climatology = climatology
        for name in self.metric_names:
            METRICS.get(name)  # fail fast on unknown metrics

    def evaluate(self, forecasts: dict[str, Forecast], truth: xr.Dataset) -> EvaluationReport:
        rows = []
        for model_name, forecast in forecasts.items():
            for metric_name in self.metric_names:
                metric = METRICS.get(metric_name)
                if metric_name == "acc" and self.climatology is None:
                    continue
                values = metric(forecast, truth, climatology=self.climatology)
                for lead, value in zip(
                    pd.TimedeltaIndex(values["lead_time"].values), values.values, strict=True
                ):
                    rows.append(
                        {
                            "model": model_name,
                            "metric": metric_name,
                            "lead_time": lead,
                            "value": float(value),
                        }
                    )
        return EvaluationReport(pd.DataFrame(rows))
