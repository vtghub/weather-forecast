"""Experiment: config → data → split → fit → predict → evaluate → report."""

from __future__ import annotations

import logging

from weather_forecast.climatology import Climatology
from weather_forecast.config import ExperimentConfig
from weather_forecast.evaluation import EvaluationReport, Evaluator
from weather_forecast.features import TimeSplit
from weather_forecast.registry import DATA_SOURCES, MODELS

log = logging.getLogger(__name__)


class Experiment:
    """Runs the full forecasting protocol described by an ExperimentConfig.

    Protocol: load data; split chronologically; fit every model on the train
    segment only; issue forecasts from init times inside the test segment
    (models receive the full history — they are contractually backward-looking);
    score everything with the configured metrics against the test observations,
    with the ACC/skill climatology fitted on train data only.
    """

    def __init__(self, config: ExperimentConfig):
        self.config = config

    def run(self) -> EvaluationReport:
        cfg = self.config
        source = DATA_SOURCES.create(cfg.source.name, **cfg.source.params)
        ds = source.load(cfg.start, cfg.end, variables=cfg.variables, freq=cfg.task.freq)
        log.info("loaded %s: %s steps", cfg.source.name, ds.sizes["time"])

        split = TimeSplit(train=cfg.split.train, val=cfg.split.val)
        train, _val, test = split.split(ds)
        init_times = TimeSplit.init_times(test, cfg.task.max_lead, every=cfg.split.init_every)
        climatology = Climatology.fit(train, cfg.task.target)

        forecasts = {}
        for spec in cfg.models:
            label = spec.params.get("label", spec.name)
            model = MODELS.create(
                spec.name, task=cfg.task,
                **{k: v for k, v in spec.params.items() if k != "label"},
            )
            log.info("fitting %s", label)
            model.fit(train)
            forecasts[label] = model.predict(ds, init_times)

        evaluator = Evaluator(metrics=cfg.metrics, climatology=climatology)
        report = evaluator.evaluate(forecasts, test)
        if cfg.output_dir is not None:
            path = report.save(cfg.output_dir)
            log.info("saved %s", path)
            from weather_forecast.io import default_forecast_suffix, save_forecast

            suffix = default_forecast_suffix()
            for label, forecast in forecasts.items():
                save_forecast(forecast, cfg.output_dir / f"forecast_{label}{suffix}")
        return report
