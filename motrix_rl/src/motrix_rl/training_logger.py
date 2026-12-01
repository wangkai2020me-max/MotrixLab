# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""The one interface a trainer logs its training metrics through.

``TrainingLogger`` puts TensorBoard and live metrics (``motrix.metrics/v1``,
see :mod:`motrix_rl.metrics`) behind one call per logging window, so a trainer
builds its scalars once and never talks to either output directly. See
``wiki/design/live-metrics.md``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from motrix_rl.log.schedule import IterationLogSchedule
from motrix_rl.metrics import MetricsLogger

logger = logging.getLogger(__name__)


Reduction = Literal["mean", "last"]


@dataclass
class _Metric:
    value: float = 0.0
    count: int = 0


class TrainingLogger:
    """Writes a trainer's scalars to TensorBoard and sends them, with its events, to live metrics.

    The TensorBoard writer under ``log_dir`` is opened on the first
    :meth:`flush` call, so a run that fails before logging anything leaves no
    event file. TensorBoard is optional: when it cannot be opened, scalars still
    go live. The live :class:`MetricsLogger` belongs to the control plane, which
    reports the run state and closes it; :meth:`close` closes only TensorBoard.
    """

    def __init__(
        self,
        log_dir: str | Path,
        live: MetricsLogger,
        *,
        interval: int = 1,
        initial_iteration: int = 0,
        initial_env_steps: int = 0,
        reductions: Mapping[str, Reduction] | None = None,
        default_reduction: Reduction = "last",
    ) -> None:
        self._iteration = initial_iteration
        self._env_steps = initial_env_steps
        self._log_dir = Path(log_dir)
        self.live = live
        self._tensorboard: Any = None
        self._tensorboard_opened = False
        self._schedule = IterationLogSchedule(interval, initial_iteration=initial_iteration)
        self._reductions = dict(reductions or {})
        self._default_reduction = default_reduction
        for reduction in (default_reduction, *self._reductions.values()):
            if reduction not in ("mean", "last"):
                raise ValueError(f"Unsupported metric reduction: {reduction!r}")
        self._metrics: dict[str, _Metric] = {}

    @property
    def iteration(self) -> int:
        return self._iteration

    @property
    def env_steps(self) -> int:
        return self._env_steps

    def advance(self, *, iterations: int = 1, env_steps: int) -> None:
        """Add completed progress, not absolute counters; zero deltas are valid.

        Async observers pass differences from their current logger context.
        This never writes metrics or advances the logging interval by itself.
        """
        if iterations < 0 or env_steps < 0:
            raise ValueError("Logger progress increments must be nonnegative")
        self._iteration += iterations
        self._env_steps += env_steps

    def record(self, metrics: Mapping[str, float | Iterable[float]]) -> None:
        """Accumulate host samples with construction-time mean/last policy.

        Mean weights individual samples, not per-call means. Empty iterables
        add nothing; keys absent from reductions use default_reduction.
        """
        for key, value in metrics.items():
            reduction = self._reductions.get(key, self._default_reduction)
            metric = self._metrics.get(key)
            samples = (value,) if isinstance(value, (int, float)) else value
            for sample in samples:
                if metric is None:
                    metric = _Metric()
                    self._metrics[key] = metric
                if reduction == "mean":
                    metric.value += sample
                    metric.count += 1
                else:
                    metric.value = sample
                    metric.count = 1

    def flush(
        self,
        *,
        force: bool = False,
        live_extra: Callable[[], Mapping[str, float]] | None = None,
        placeholders: Collection[str] = (),
    ) -> None:
        """Emit buffered host metrics on boundary crossings or force.

        Success clears samples and advances cadence; failure retains them.
        Events bypass the metric window. live_extra/placeholders apply only to
        this output's backend dispatch; they never enter aggregation state.
        """
        if not self._metrics or (not force and not self._schedule.due(self._iteration)):
            return
        values = {key: metric.value / metric.count for key, metric in self._metrics.items()}
        self._emit(values, live_extra=live_extra, placeholders=placeholders)
        self._metrics.clear()
        self._schedule.mark_logged(self._iteration)

    def _emit(
        self,
        values: Mapping[str, float],
        *,
        live_extra: Callable[[], Mapping[str, float]] | None = None,
        placeholders: Collection[str] = (),
    ) -> None:
        """Immediately dispatch a pre-aggregated payload; bypass buffering and cadence.

        *live_extra* returns scalars sent live only (host samples TensorBoard
        never had); it is called only when live metrics are on.
        *placeholders* names keys whose value is not defined yet, such as a NaN
        mean before the first episode ends: TensorBoard still gets them, live
        leaves them out so its once-per-key ``nonfinite`` event stays free for a
        real divergence.
        """
        tensorboard = self._open_tensorboard()
        if tensorboard is not None:
            for tag, value in values.items():
                tensorboard.add_scalar(tag, value, self._iteration)
        if self.live.enabled:
            live = {key: value for key, value in values.items() if key not in placeholders}
            if live_extra is not None:
                live.update(live_extra())
            self.live.scalars(live, self._iteration, env_steps=self._env_steps)

    def event(self, name: str, iteration: int | None = None, **data: Any) -> None:
        """Report a named event such as ``checkpoint_saved``; events go live only."""
        self.live.event(name, self._iteration if iteration is None else iteration, **data)

    def close(self) -> None:
        """Close TensorBoard safely; never implicitly emit pending host metrics."""
        if self._tensorboard is None:
            return
        try:
            self._tensorboard.close()
        except Exception as exc:  # noqa: BLE001 - closing must not mask the run's outcome
            logger.warning("closing TensorBoard failed: %s", exc)
        self._tensorboard = None

    def _open_tensorboard(self) -> Any:
        if not self._tensorboard_opened:
            self._tensorboard_opened = True
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._tensorboard = SummaryWriter(log_dir=str(self._log_dir))
            except Exception as exc:  # noqa: BLE001 - TensorBoard is optional
                logger.warning("TensorBoard is unavailable, logging live metrics only: %s", exc)
        return self._tensorboard
