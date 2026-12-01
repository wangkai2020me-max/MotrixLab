# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest

from motrix_rl.log.metric_window import MetricWindow
from motrix_rl.metrics import MetricsLogger
from motrix_rl.training_logger import TrainingLogger


@pytest.fixture
def output(monkeypatch):
    calls = []
    monkeypatch.setattr(TrainingLogger, "scalars", lambda self, values, step, **kw: calls.append((values, step, kw)))
    return TrainingLogger("unused", MetricsLogger.disabled()), calls


def test_means_weight_samples_not_calls_and_last_uses_newest(output) -> None:
    logger, calls = output
    window = MetricWindow(logger, interval=3, reductions={"reward": "mean"})
    window.record("reward", [1.0])
    window.record("loss", 10.0)
    window.flush(1, env_steps=4)
    assert not calls
    window.record("reward", [3.0, 5.0])
    window.record("loss", [20.0, 30.0])
    window.flush(3, env_steps=12)
    assert calls == [({"reward": 3.0, "loss": 30.0}, 3, {"env_steps": 12})]
    window.flush(3, env_steps=12, force=True)
    assert len(calls) == 1  # no duplicate empty window
    window.record("loss", 2.0)
    window.record("reward", [])
    window.flush(6, env_steps=24)
    assert calls[-1][0] == {"loss": 2.0}  # old/empty keys are not repeated


def test_force_flushes_unaligned_resume_step(output) -> None:
    logger, calls = output
    window = MetricWindow(logger, interval=4, initial_step=100)
    window.record("x", 1.0)
    window.flush(101, env_steps=404)
    assert not calls
    window.flush(101, env_steps=404, force=True)
    assert calls[0][1] == 101


@pytest.mark.parametrize("interval", [0, -1])
def test_nonpositive_interval_outputs_each_step(output, interval) -> None:
    logger, calls = output
    window = MetricWindow(logger, interval=interval)
    window.record("x", 1.0)
    window.flush(1, env_steps=4)
    assert len(calls) == 1


def test_reductions_are_copied_and_validated_at_construction(output) -> None:
    logger, calls = output
    reductions = {"x": "mean"}
    window = MetricWindow(logger, interval=1, reductions=reductions)
    reductions["x"] = "last"
    window.record("x", [2.0, 4.0])
    window.flush(1, env_steps=1)
    assert calls[0][0] == {"x": 3.0}
    with pytest.raises(ValueError, match="Unsupported metric reduction"):
        MetricWindow(logger, interval=1, reductions={"x": "sum"})


def test_failed_output_retains_window(output, monkeypatch) -> None:
    logger, calls = output
    window = MetricWindow(logger, interval=1, default_reduction="mean")
    window.record("x", 2.0)
    original = TrainingLogger.scalars

    def fail(self, values, step, *, env_steps):
        raise RuntimeError("sink failed")

    monkeypatch.setattr(TrainingLogger, "scalars", fail)
    with pytest.raises(RuntimeError, match="sink failed"):
        window.flush(1, env_steps=1)
    monkeypatch.setattr(TrainingLogger, "scalars", original)
    window.flush(1, env_steps=1)
    assert calls[0][0] == {"x": 2.0}
