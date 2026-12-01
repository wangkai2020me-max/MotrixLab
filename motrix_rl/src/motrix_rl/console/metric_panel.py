# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Metric aggregation and sampling owned by one console consumer."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Iterable, Mapping
from typing import Literal

from motrix_rl.console.data import PanelClock, RateTracker
from motrix_rl.console.panel import TimingNode, TrainingPanelStats
from motrix_rl.log.accumulator import MetricAccumulator
from motrix_rl.system_metrics import SystemSampler


def _timing_tree(values: Mapping[str, float]) -> tuple[TimingNode, ...]:
    durations: dict[tuple[str, ...], float] = {}
    paths: dict[tuple[str, ...], None] = {}
    for key, value in values.items():
        parts = key.split("/")[1:]
        if not parts or not parts[-1].endswith("_s"):
            continue
        if parts[-1] == "total_s":
            parts.pop()
        else:
            parts[-1] = parts[-1][:-2]
        path = tuple(parts)
        if not path:
            continue
        durations[path] = value * 1000.0
        for length in range(1, len(path) + 1):
            paths[path[:length]] = None

    def node(path: tuple[str, ...]) -> TimingNode:
        children = tuple(node(child) for child in paths if len(child) == len(path) + 1 and child[:-1] == path)
        return TimingNode(path[-1], durations.get(path), children)

    return tuple(node(path) for path in paths if len(path) == 1)


class MetricPanel:
    """Independent panel window, progress counters and host/rate samplers.

    Missing metrics remain visible unless a complete timing report replaces
    their root. Shared timing keys retain all samples in the current window.
    """

    def __init__(
        self,
        *,
        total_iterations: int,
        initial_iteration: int,
        initial_env_steps: int,
        reductions: Mapping[str, Literal["mean", "last"]] | None = None,
    ) -> None:
        self._window = MetricAccumulator(reductions=reductions, default_reduction="last")
        self._latest: dict[str, float] = {}
        self._timing_keys: dict[str, set[str]] = {}
        self._total_iterations = total_iterations
        self._initial_iteration = initial_iteration
        self._iteration = initial_iteration
        self._env_steps = initial_env_steps
        now = time.monotonic()
        self._clock = PanelClock(start=now)
        self._step_rate = RateTracker()
        self._iteration_rate = RateTracker()
        self._step_rate.update(initial_env_steps, now=now)
        self._iteration_rate.update(initial_iteration, now=now)
        self._system = SystemSampler()

    def start(self, now: float | None = None) -> None:
        """Anchor elapsed time and rates to the current invocation counters."""
        now = time.monotonic() if now is None else now
        self._clock.restart(now=now)
        self._step_rate.reset()
        self._iteration_rate.reset()
        self._step_rate.update(self._env_steps, now=now)
        self._iteration_rate.update(self._iteration, now=now)

    def record(self, values: Mapping[str, float | Iterable[float]]) -> None:
        reported: dict[str, set[str]] = {}
        for key in values:
            parts = key.split("/")
            if len(parts) >= 3 and parts[0] == "timing":
                reported.setdefault(parts[1], set()).add(key)
        for root, keys in reported.items():
            previous = self._timing_keys.setdefault(root, set())
            if f"timing/{root}/total_s" in keys:
                # The newest complete report defines this root's key set, but
                # shared keys keep their pending samples for mean reductions.
                removed = previous - keys
                for key in removed:
                    self._latest.pop(key, None)
                self._window.discard(removed)
                previous.clear()
            previous.update(keys)
        self._window.record(values)

    def advance(self, *, iterations: int = 1, env_steps: int) -> None:
        """Advance invocation-owned counters by increments, including on resume."""
        self._iteration += iterations
        self._env_steps += env_steps

    def snapshot(self) -> TrainingPanelStats:
        self._latest.update(self._window.snapshot())
        self._window.clear()
        groups: dict[str, dict[str, float]] = {}
        for key, value in self._latest.items():
            prefix = key.partition("/")[0]
            groups.setdefault(prefix, {})[key] = value
        training = groups.pop("train", {})
        env = groups.pop("env", {})
        reward = groups.pop("reward", {})
        diagnostics = {}
        for prefix in ("collector", "learner", "async"):
            diagnostics.update(groups.pop(prefix, {}))
        episode = groups.pop("episode", {})
        runtime = groups.pop("runtime", {})
        timing = groups.pop("timing", {})
        # Hardware cards use this consumer's sampler; recorded sys keys remain
        # visible as a metric group rather than overriding hardware observations.
        system = self._system.sample()
        now = time.monotonic()
        collect_ms = timing.get("timing/collector/total_s", 0.0) * 1000.0
        if "timing/learner/total_s" in timing:
            learn_ms = timing["timing/learner/total_s"] * 1000.0
        else:
            learner_seconds = [
                value
                for key, value in timing.items()
                if re.fullmatch(r"timing/learner\[\d+\]/total_s", key) and math.isfinite(value) and value >= 0.0
            ]
            learn_ms = 1000.0 * sum(learner_seconds) / len(learner_seconds) if learner_seconds else 0.0
        return TrainingPanelStats(
            iteration=self._iteration,
            total_iterations=self._total_iterations,
            initial_iteration=self._initial_iteration,
            steps_per_second=self._step_rate.update(self._env_steps, now=now),
            iterations_per_second=self._iteration_rate.update(self._iteration, now=now),
            elapsed_seconds=self._clock.elapsed(now=now),
            mean_return=episode.pop("episode/recent_return_mean", None),
            mean_episode_length=episode.pop("episode/recent_length_mean", None),
            episodes=int(episode.pop("episode/completed", 0)),
            collect_ms=collect_ms,
            learn_ms=learn_ms,
            learn_percent=diagnostics.get("learner/learn_percent", 0.0),
            warming=bool(runtime.pop("runtime/warming", 0.0)),
            buffer_size=diagnostics.get("learner/buffer_size"),
            buffer_capacity=diagnostics.get("learner/buffer_capacity"),
            training_metrics=training or None,
            env_metrics=env,
            reward_terms=reward,
            diagnostics=diagnostics,
            metric_groups=groups
            | ({"episode": episode} if episode else {})
            | ({"runtime": runtime} if runtime else {}),
            timings=_timing_tree(timing),
            timing_metrics={key: value for key, value in timing.items() if not key.endswith("_s")},
            cpu_load=system.cpu_load,
            gpu_utilization_percent=system.gpu_utilization_percent,
            memory_usage=system.memory_usage,
            gpu_memory_usage=system.gpu_memory_usage,
            gpu_devices=system.gpu_devices,
        )
