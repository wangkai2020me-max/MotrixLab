# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest
from motrix_rl_appo.collector import CollectorMetrics
from motrix_rl_appo.metrics import TIMING_KEYS, AppoMetricsState, AppoObservation, StageTimings
from motrix_rl_appo.metrics_log import record_metrics

from motrix_rl.metrics import MetricsLogger
from motrix_rl.training_logger import TrainingLogger


def test_canonical_latest_scalars_and_mean_timings_share_recent_episode_snapshot(monkeypatch) -> None:
    emitted = []
    monkeypatch.setattr(
        TrainingLogger, "_emit", lambda self, values, *, live_extra=None, placeholders=(): emitted.append(values)
    )
    log = TrainingLogger("unused", MetricsLogger.disabled(), interval=2, reductions=dict.fromkeys(TIMING_KEYS, "mean"))
    state = AppoMetricsState(initial_iteration=0, initial_env_steps=0)
    for iteration, returns in ((1, list(range(101))), (2, [])):
        observation = AppoObservation(
            iteration,
            iteration * 8,
            {"loss": float(iteration), "new_metric": 0.5},
            CollectorMetrics(returns, [10] * len(returns), iteration * 0.1, 2, 5, {"height": 0.4}),
            StageTimings(iteration * 0.01, 0.02, 0.005, 0.03),
            3,
        )
        state.observe(observation)
        log.advance(env_steps=8)
        record_metrics(log, state.snapshot(), observation)
        log.flush()
    assert len(emitted) == 1
    values = emitted[0]
    assert values["train/loss"] == 2.0 and values["train/new_metric"] == 0.5
    assert values["env/height"] == 0.4
    assert values["collector/queue_depth"] == 3.0 and values["collector/weight_lag"] == 3.0
    # Latest recent-100 mean, NOT mean of per-observation means (or interval samples).
    assert values["episode/recent_return_mean"] == state.snapshot().mean_return == 50.5
    assert values["episode/completed"] == 101
    assert values["timing/collector/rollout_s"] == pytest.approx(0.15)
    assert values["timing/learner/ingest_s"] == pytest.approx(0.015)
    assert values["timing/learner/update_s"] == pytest.approx(0.03)
    assert values["timing/learner/processing_s"] == pytest.approx(0.045)


def test_no_completed_episodes_are_absent_not_zero_and_snapshots_own_mappings() -> None:
    state = AppoMetricsState(initial_iteration=100, initial_env_steps=800)
    metrics = {"loss": 1.0}
    observation = AppoObservation(
        101, 808, metrics, CollectorMetrics([], [], 0.1, 0, 0, {}), StageTimings(0, 0, 0, 0), 0
    )
    state.observe(observation)
    first = state.snapshot()
    metrics["loss"] = 9.0
    assert first.training == {"train/loss": 1.0}
    assert first.mean_return is None
    assert "episode/recent_return_mean" not in first.scalars
    assert first.iteration == 101 and first.env_steps == 808
