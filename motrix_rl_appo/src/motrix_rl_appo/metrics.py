# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Canonical APPO observations shared by terminal and persisted metrics."""

from collections.abc import Mapping
from dataclasses import dataclass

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


def observation_values(observation: AppoObservation) -> dict[str, float]:
    """Stateless APPO names and diagnostics; episode history belongs to core."""
    return (
        {f"train/{key}": value for key, value in observation.learner_metrics.items()}
        | {f"env/{key}": value for key, value in observation.collector.env_metrics.items()}
        | {
            "collector/weight_lag": float(
                observation.collector.published_version - observation.collector.weight_version
            ),
            "collector/queue_depth": float(observation.queue_depth),
        }
        | timing_values(observation)
    )
