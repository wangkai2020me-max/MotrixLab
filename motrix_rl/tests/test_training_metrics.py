# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from motrix_rl.console.panel import TrainingPanelSession
from motrix_rl.metrics import MetricsLogger
from motrix_rl.training_logger import TrainingLogger
from motrix_rl.training_metrics import TrainingMetrics


def test_single_record_fans_generator_to_independent_output_windows(monkeypatch):
    emitted, frames = [], []
    monkeypatch.setattr(TrainingLogger, "_emit", lambda self, values: emitted.append((self.iteration, values)))
    panel = TrainingPanelSession(interval_seconds=0)
    monkeypatch.setattr(panel, "submit", lambda stats, **kwargs: frames.append(stats))
    log = TrainingLogger("unused", MetricsLogger.disabled(), interval=2, reductions={"train/x": "mean"})
    output = TrainingMetrics(log, panel, total_iterations=3, reductions={"train/x": "mean"})
    output.record({"train/x": (value for value in [1.0, 3.0]), "custom/z": 7.0})
    output.advance(env_steps=8)
    output.flush()
    assert frames[-1].training_metrics == {"train/x": 2.0}
    assert not emitted
    output.record({"train/x": [5.0]})
    output.advance(env_steps=8)
    output.flush()
    assert frames[-1].training_metrics == {"train/x": 5.0}
    assert emitted[0][0] == 2
    assert emitted[0][1]["train/x"] == 3.0
    assert emitted[0][1]["custom/z"] == 7.0
    assert emitted[0][1]["throughput/env_steps_per_s"] > 0.0
    assert frames[-1].iteration == output.iteration == 2


def test_forced_repeat_does_not_create_system_only_log(monkeypatch):
    emitted = []
    monkeypatch.setattr(TrainingLogger, "_emit", lambda self, values: emitted.append(values))
    panel = TrainingPanelSession(interval_seconds=0)
    monkeypatch.setattr(panel, "submit", lambda stats, **kwargs: None)
    log = TrainingLogger("unused", MetricsLogger.disabled())
    output = TrainingMetrics(log, panel, total_iterations=2, system_logging=True)
    output.record({"train/loss": 1.0})
    output.advance(env_steps=8)
    output.flush(force=True)
    output.flush(force=True)
    assert len(emitted) == 1


def test_training_start_excludes_boot_time_from_both_output_rates(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    emitted, frames = [], []
    monkeypatch.setattr(TrainingLogger, "_emit", lambda self, values: emitted.append(values))
    panel = TrainingPanelSession(interval_seconds=0)
    monkeypatch.setattr(panel, "submit", lambda stats, **kwargs: frames.append(stats))
    log = TrainingLogger("unused", MetricsLogger.disabled(), initial_iteration=40, initial_env_steps=400)
    output = TrainingMetrics(log, panel, total_iterations=100, initial_iteration=40, initial_env_steps=400)
    now[0] = 60.0  # spawn/compile/barrier
    output.start()
    now[0] = 62.0
    output.record({"train/loss": 1.0})
    output.advance(iterations=2, env_steps=20)
    output.flush()
    assert emitted[0]["throughput/env_steps_per_s"] == 10.0
    assert emitted[0]["throughput/iterations_per_s"] == 1.0
    assert frames[0].elapsed_seconds == 2.0
    assert frames[0].steps_per_second == 10.0
    assert frames[0].initial_iteration == 40
    assert frames[0].iteration == 42


def test_recent_episodes_shared_between_outputs_and_survive_flushes(monkeypatch):
    emitted, frames = [], []
    monkeypatch.setattr(TrainingLogger, "_emit", lambda self, values: emitted.append(values))
    panel = TrainingPanelSession(interval_seconds=0)
    monkeypatch.setattr(panel, "submit", lambda stats, **kwargs: frames.append(stats))
    log = TrainingLogger("unused", MetricsLogger.disabled(), interval=2, initial_iteration=40, initial_env_steps=400)
    output = TrainingMetrics(
        log, panel, total_iterations=50, initial_iteration=40, initial_env_steps=400, recent_episodes=2
    )
    output.record_episodes([], [])
    output.advance(env_steps=4)
    output.flush()
    assert frames[-1].mean_return is None
    output.record_episodes([1.0, 3.0, 5.0], [10, 30, 50])
    output.advance(env_steps=4)
    output.flush()
    assert emitted[-1]["episode/recent_return_mean"] == frames[-1].mean_return == 4.0
    assert emitted[-1]["episode/completed"] == frames[-1].episodes == 3
    output.record_episodes([], [])
    output.advance(env_steps=4)
    output.flush(force=True)
    assert emitted[-1]["episode/recent_return_mean"] == frames[-1].mean_return == 4.0
    assert frames[-1].episodes == 3  # no duplicated observations from output flushes
