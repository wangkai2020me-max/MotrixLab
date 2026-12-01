# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""APPO-specific metric names and source mapping; aggregation belongs to core."""

from collections.abc import Mapping
from dataclasses import dataclass

from motrix_rl.log.metric_window import MetricWindow
from motrix_rl_appo.collector import CollectorMetrics


@dataclass(frozen=True, slots=True)
class StageTimings:
    """Parent-process wall-clock durations for one consumed chunk."""

    ingest_s: float
    optimize_s: float
    weight_publish_s: float
    update_s: float


def record_chunk_metrics(
    window: MetricWindow,
    learner_metrics: Mapping[str, float],
    record: CollectorMetrics,
    stages: StageTimings,
    *,
    env_steps: int,
    queue_depth: int,
    wall_s: float,
) -> None:
    """Map APPO observations to keys/reductions without owning a logging window."""
    for key, value in learner_metrics.items():
        window.record(key, value)
    values = {
        "collector/latency_s": record.latency_s,
        "collector/weight_lag": float(record.published_version - record.weight_version),
        "collector/queue_depth": float(queue_depth),
        "learner/update_s": stages.update_s,
        "learner/optimize_s": stages.optimize_s,
        "learner/weight_publish_s": stages.weight_publish_s,
        "learner/ingest_s": stages.ingest_s,
        "env_steps": float(env_steps),
        "wall_s": wall_s,
    }
    for key, value in values.items():
        window.record(key, value)
    for key, value in record.env_metrics.items():
        window.record(f"env/{key}", value)
    window.record("Train/mean_reward", record.returns)
    window.record("Train/mean_episode_length", record.lengths)
