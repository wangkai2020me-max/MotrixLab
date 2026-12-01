# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""APPO maps observations to shared-window keys without modifying inputs."""

from motrix_rl_appo.collector import CollectorMetrics
from motrix_rl_appo.metrics_log import StageTimings, record_chunk_metrics

from motrix_rl.metrics import MetricsLogger
from motrix_rl.training_logger import TrainingLogger


def test_chunk_metrics_preserve_tags_and_episode_sample_weighting(monkeypatch) -> None:
    emitted = []
    monkeypatch.setattr(
        TrainingLogger,
        "scalars",
        lambda self, values: emitted.append((values, self.iteration, {"env_steps": self.env_steps})),
    )
    window = TrainingLogger(
        "unused",
        MetricsLogger.disabled(),
        interval=2,
        reductions={"Train/mean_reward": "mean", "Train/mean_episode_length": "mean"},
    )
    learner_metrics = {"loss": 0.25}
    stages = StageTimings(0.01, 0.02, 0.005, 0.03)
    for returns, lengths in (([1.0], [10]), ([3.0, 5.0], [20, 30])):
        record_chunk_metrics(
            window,
            learner_metrics,
            CollectorMetrics(returns, lengths, 0.5, 2, 5, {"height": 0.4}),
            stages,
            env_steps=128,
            queue_depth=3,
            wall_s=2.0,
        )
    window.advance(iterations=2, env_steps=128)
    window.flush()
    values, step, metadata = emitted[0]
    assert learner_metrics == {"loss": 0.25}
    assert values == {
        "loss": 0.25,
        "collector/latency_s": 0.5,
        "collector/weight_lag": 3.0,
        "collector/queue_depth": 3.0,
        "learner/update_s": 0.03,
        "learner/optimize_s": 0.02,
        "learner/weight_publish_s": 0.005,
        "learner/ingest_s": 0.01,
        "env_steps": 128.0,
        "wall_s": 2.0,
        "env/height": 0.4,
        "Train/mean_reward": 3.0,
        "Train/mean_episode_length": 20.0,
    }
    assert step == 2 and metadata == {"env_steps": 128}
