# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Canonical APPO observations shared by terminal and persisted metrics."""

from collections.abc import Mapping
from dataclasses import dataclass

from motrix_rl.console.data import EpisodeWindow
from motrix_rl_appo.collector import CollectorMetrics


@dataclass(frozen=True)
class StageTimings:
    """Measured host durations, in seconds; update includes optimize and publish."""

    ingest_s: float
    optimize_s: float
    weight_publish_s: float
    update_s: float

    @property
    def processing_s(self) -> float:
        return self.ingest_s + self.update_s


@dataclass(frozen=True)
class AppoObservation:
    iteration: int
    env_steps: int
    learner_metrics: Mapping[str, float]
    collector: CollectorMetrics
    timings: StageTimings
    queue_depth: int


TIMING_KEYS = (
    "timing/collector/total_s",
    "timing/collector/rollout_s",
    "timing/learner/ingest_s",
    "timing/learner/update/optimize_s",
    "timing/learner/update/weight_publish_s",
    "timing/learner/update_s",
    "timing/learner/total_s",
)


def timing_values(observation: AppoObservation) -> dict[str, float]:
    """One definition of timing keys/units/boundaries for every output."""
    stages = observation.timings
    return {
        "timing/collector/total_s": observation.collector.latency_s,
        "timing/collector/rollout_s": observation.collector.latency_s,
        "timing/learner/ingest_s": stages.ingest_s,
        "timing/learner/update/optimize_s": stages.optimize_s,
        "timing/learner/update/weight_publish_s": stages.weight_publish_s,
        "timing/learner/update_s": stages.update_s,
        "timing/learner/total_s": stages.processing_s,
    }


@dataclass(frozen=True)
class AppoMetricsSnapshot:
    iteration: int
    env_steps: int
    episodes: int
    mean_return: float | None
    mean_episode_length: float | None
    training: Mapping[str, float]
    environment: Mapping[str, float]
    diagnostics: Mapping[str, float]
    scalars: Mapping[str, float]


class AppoMetricsState:
    """Own recent-100 completed episodes and latest observations, not output cadence."""

    def __init__(self, *, initial_iteration: int, initial_env_steps: int) -> None:
        self.initial_iteration = initial_iteration
        self.initial_env_steps = initial_env_steps
        self._iteration = initial_iteration
        self._env_steps = initial_env_steps
        self._episodes = EpisodeWindow(max_episodes=100)
        self._training: dict[str, float] = {}
        self._environment: dict[str, float] = {}
        self._diagnostics: dict[str, float] = {}

    def observe(self, observation: AppoObservation) -> None:
        self._iteration = observation.iteration
        self._env_steps = observation.env_steps
        self._episodes.add(observation.collector.returns, observation.collector.lengths)
        self._training = {f"train/{key}": value for key, value in observation.learner_metrics.items()}
        self._environment = {f"env/{key}": value for key, value in observation.collector.env_metrics.items()}
        self._diagnostics = {
            "collector/weight_lag": float(
                observation.collector.published_version - observation.collector.weight_version
            ),
            "collector/queue_depth": float(observation.queue_depth),
        }

    def snapshot(self) -> AppoMetricsSnapshot:
        episodes = self._episodes.snapshot()
        scalars = (
            self._training
            | self._environment
            | self._diagnostics
            | {
                "episode/completed": float(episodes.episodes),
                "env_steps": float(self._env_steps),
            }
        )
        if episodes.mean_return is not None:
            scalars["episode/recent_return_mean"] = episodes.mean_return
            scalars["episode/recent_length_mean"] = episodes.mean_length
        return AppoMetricsSnapshot(
            self._iteration,
            self._env_steps,
            episodes.episodes,
            episodes.mean_return,
            episodes.mean_length,
            dict(self._training),
            dict(self._environment),
            dict(self._diagnostics),
            scalars,
        )
