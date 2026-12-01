# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Scalar aggregation and step-aligned output, independent of algorithm semantics."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

from motrix_rl.log.schedule import StepLogSchedule
from motrix_rl.training_logger import TrainingLogger

Reduction = Literal["mean", "last"]


@dataclass
class _Metric:
    reduction: Reduction
    value: float = 0.0
    count: int = 0


class MetricWindow:
    """Aggregate samples until an aligned or explicitly forced flush.

    The caller defines reductions at construction and what ``step`` means.
    Keys absent from ``reductions`` use ``default_reduction``. Mean weights
    individual samples, not per-call means; last retains the most recent
    sample. Empty inputs add nothing. A successful output clears all entries,
    so missing samples never repeat the previous window's values.

    The logger is borrowed: closing it and deciding whether to force a final
    flush belong to the trainer. ``TrainingLogger.scalars`` remains available
    for providers that already own their aggregation and cadence.
    """

    def __init__(
        self,
        log: TrainingLogger,
        *,
        interval: int,
        initial_step: int = 0,
        reductions: Mapping[str, Reduction] | None = None,
        default_reduction: Reduction = "last",
    ) -> None:
        self._log = log
        self._schedule = StepLogSchedule(interval, initial_step=initial_step)
        self._reductions = dict(reductions or {})
        self._default_reduction = default_reduction
        for reduction in (default_reduction, *self._reductions.values()):
            if reduction not in ("mean", "last"):
                raise ValueError(f"Unsupported metric reduction: {reduction!r}")
        self._metrics: dict[str, _Metric] = {}

    def record(self, key: str, value: float | Iterable[float]) -> None:
        """Add scalar or iterable samples using the construction-time reduction policy."""
        reduction = self._reductions.get(key, self._default_reduction)
        metric = self._metrics.get(key)
        samples = (value,) if isinstance(value, (int, float)) else value
        for sample in samples:
            if metric is None:
                metric = _Metric(reduction)
                self._metrics[key] = metric
            if reduction == "mean":
                metric.value += sample
                metric.count += 1
            else:
                metric.value = sample
                metric.count = 1

    def flush(self, step: int, *, env_steps: int, force: bool = False) -> None:
        """Output on boundary crossings or force; retain samples when not due or on failure."""
        if not self._metrics or (not force and not self._schedule.due(step)):
            return
        values = {key: metric.value / metric.count for key, metric in self._metrics.items()}
        self._log.scalars(values, step, env_steps=env_steps)
        self._metrics.clear()
        self._schedule.mark_logged(step)
