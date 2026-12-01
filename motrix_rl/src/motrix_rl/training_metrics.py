# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""One recording entry point for independently scheduled logs and terminal output."""

from collections.abc import Iterable, Mapping
from typing import Any
import time

from motrix_rl.console.data import RateTracker
from motrix_rl.console.panel import TrainingPanelSession
from motrix_rl.log.accumulator import Reduction
from motrix_rl.log.system_metrics import system_scalars
from motrix_rl.system_metrics import SystemSampler
from motrix_rl.training_logger import TrainingLogger


class TrainingMetrics:
    """Borrow logger/panel and fan observations out without sharing drain state.

    Caller owns closing both outputs. Reductions must match logger construction;
    a generator is materialized once so both outputs see the same samples.
    """

    def __init__(
        self,
        logger: TrainingLogger,
        panel: TrainingPanelSession,
        *,
        total_iterations: int,
        initial_iteration: int = 0,
        initial_env_steps: int = 0,
        reductions: Mapping[str, Reduction] | None = None,
        system_logging: bool = False,
    ) -> None:
        self._env_rate = RateTracker()
        self._iteration_rate = RateTracker()
        now = time.monotonic()
        self._env_rate.update(initial_env_steps, now=now)
        self._iteration_rate.update(initial_iteration, now=now)
        self._pending = False
        self._logger = logger
        self._panel = panel
        if (logger.iteration, logger.env_steps) != (initial_iteration, initial_env_steps):
            raise ValueError("TrainingMetrics and logger resume baselines must match")
        panel.configure_metrics(
            total_iterations=total_iterations,
            initial_iteration=initial_iteration,
            initial_env_steps=initial_env_steps,
            reductions=reductions,
        )
        self._system = SystemSampler() if system_logging else None

    def start(self) -> None:
        """Anchor training time after boot; retain counters and buffered observations."""
        now = time.monotonic()
        self._env_rate.reset()
        self._iteration_rate.reset()
        self._env_rate.update(self.env_steps, now=now)
        self._iteration_rate.update(self.iteration, now=now)
        self._panel.start_metrics(now=now)

    @property
    def iteration(self) -> int:
        return self._logger.iteration

    @property
    def env_steps(self) -> int:
        return self._logger.env_steps

    def record(self, metrics: Mapping[str, float | Iterable[float]]) -> None:
        values = {key: value if isinstance(value, (float, int)) else tuple(value) for key, value in metrics.items()}
        if any(isinstance(value, (int, float)) or value for value in values.values()):
            self._pending = True
        self._logger.record(values)
        self._panel.record(values)

    def advance(self, *, iterations: int = 1, env_steps: int) -> None:
        self._logger.advance(iterations=iterations, env_steps=env_steps)
        self._panel.advance(iterations=iterations, env_steps=env_steps)
        now = time.monotonic()
        rates = {}
        for key, value in (
            ("throughput/env_steps_per_s", self._env_rate.update(self.env_steps, now=now)),
            ("throughput/iterations_per_s", self._iteration_rate.update(self.iteration, now=now)),
        ):
            if value is not None:
                rates[key] = value
        if rates:
            self.record(rates)

    def due(self) -> bool:
        """The logging boundary, for expensive device-side drain decisions."""
        return self._logger.due()

    def flush(self, *, force: bool = False) -> None:
        writing = self._pending and (self.due() or force)
        if writing and self._system is not None:
            self._logger.record(system_scalars(self._system.sample()))
        self._logger.flush(force=force)
        if writing:
            self._pending = False
        self._panel.flush(force=force)

    def event(self, name: str, iteration: int | None = None, **data: Any) -> None:
        self._logger.event(name, iteration=iteration, **data)

    def checkpoint(self, path: str, *, iteration: int | None = None) -> None:
        self._logger.event("checkpoint_saved", iteration=iteration, path=path)
        self._panel.checkpoint(path)
