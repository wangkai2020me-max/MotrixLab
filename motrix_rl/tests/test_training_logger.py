# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import math
from unittest.mock import Mock

import pytest
import torch.utils.tensorboard

from motrix_rl.metrics import MetricsLogger
from motrix_rl.training_logger import TrainingLogger


class _Live(MetricsLogger):
    """An enabled live logger that keeps what it is sent."""

    def __init__(self):
        super().__init__("run-1")
        self.sent = []

    @property
    def enabled(self):
        return True

    def scalars(self, values, step, *, env_steps=None):
        self.sent.append(("scalars", dict(values), step, env_steps))

    def event(self, name, step=None, **data):
        self.sent.append(("event", name, step, data))


@pytest.fixture
def tensorboard(monkeypatch):
    writer = Mock()
    factory = Mock(return_value=writer)
    monkeypatch.setattr(torch.utils.tensorboard, "SummaryWriter", factory)
    return factory, writer


def test_scalars_reach_tensorboard_and_live_from_one_call(tmp_path, tensorboard):
    factory, writer = tensorboard
    live = _Live()
    log = TrainingLogger(tmp_path, live)

    log.scalars(
        {"rollout/mean_return": math.nan, "train/qf_loss": 0.5},
        7,
        env_steps=56,
        live_extra=lambda: {"sys/cpu_percent": 12.0},
        placeholders=("rollout/mean_return",),
    )

    factory.assert_called_once_with(log_dir=str(tmp_path))
    tags = [(call.args[0], call.args[2]) for call in writer.add_scalar.call_args_list]
    assert tags == [("rollout/mean_return", 7), ("train/qf_loss", 7)]  # placeholders still reach TensorBoard
    assert live.sent == [("scalars", {"train/qf_loss": 0.5, "sys/cpu_percent": 12.0}, 7, 56)]


def test_tensorboard_opens_on_the_first_scalars_only(tmp_path, tensorboard):
    factory, writer = tensorboard
    live = _Live()
    log = TrainingLogger(tmp_path, live)

    log.event("run_started", step=0)
    log.close()

    factory.assert_not_called()  # a run that never logged leaves no event file
    assert live.sent == [("event", "run_started", 0, {})]


def test_close_closes_tensorboard_once_and_never_raises(tmp_path, tensorboard):
    _, writer = tensorboard
    writer.close.side_effect = OSError("disk gone")
    log = TrainingLogger(tmp_path, _Live())
    log.scalars({"a": 1.0}, 0, env_steps=1)

    log.close()
    log.close()

    writer.close.assert_called_once_with()


def test_live_still_gets_scalars_without_tensorboard(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.utils.tensorboard, "SummaryWriter", Mock(side_effect=ImportError("no tensorboard")))
    live = _Live()
    log = TrainingLogger(tmp_path, live)

    log.scalars({"a": 1.0}, 0, env_steps=1)
    log.scalars({"a": 2.0}, 1, env_steps=2)

    assert [sent[1] for sent in live.sent] == [{"a": 1.0}, {"a": 2.0}]


def test_disabled_live_writes_tensorboard_only(tmp_path, tensorboard):
    _, writer = tensorboard
    log = TrainingLogger(tmp_path, MetricsLogger.disabled())

    log.scalars({"a": 1.0}, 0, env_steps=1, live_extra=Mock(side_effect=AssertionError("sampled for live")))
    log.event("run_started", step=0)

    writer.add_scalar.assert_called_once_with("a", 1.0, 0)
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def output(monkeypatch):
    calls = []
    monkeypatch.setattr(TrainingLogger, "scalars", lambda self, values, step, **kw: calls.append((values, step, kw)))
    return TrainingLogger("unused", MetricsLogger.disabled()), calls


def test_means_weight_samples_not_calls_and_last_uses_newest(output) -> None:
    _, calls = output
    window = TrainingLogger("unused", MetricsLogger.disabled(), interval=3, reductions={"reward": "mean"})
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
    _, calls = output
    window = TrainingLogger("unused", MetricsLogger.disabled(), interval=4, initial_step=100)
    window.record("x", 1.0)
    window.flush(101, env_steps=404)
    assert not calls
    window.flush(101, env_steps=404, force=True)
    assert calls[0][1] == 101


@pytest.mark.parametrize("interval", [0, -1])
def test_nonpositive_interval_outputs_each_step(output, interval) -> None:
    _, calls = output
    window = TrainingLogger("unused", MetricsLogger.disabled(), interval=interval)
    window.record("x", 1.0)
    window.flush(1, env_steps=4)
    assert len(calls) == 1


def test_reductions_are_copied_and_validated_at_construction(output) -> None:
    _, calls = output
    reductions = {"x": "mean"}
    window = TrainingLogger("unused", MetricsLogger.disabled(), interval=1, reductions=reductions)
    reductions["x"] = "last"
    window.record("x", [2.0, 4.0])
    window.flush(1, env_steps=1)
    assert calls[0][0] == {"x": 3.0}
    with pytest.raises(ValueError, match="Unsupported metric reduction"):
        TrainingLogger("unused", MetricsLogger.disabled(), interval=1, reductions={"x": "sum"})


def test_failed_output_retains_window(output, monkeypatch) -> None:
    _, calls = output
    window = TrainingLogger("unused", MetricsLogger.disabled(), interval=1, default_reduction="mean")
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


def test_immediate_scalars_and_events_do_not_consume_buffered_window(tmp_path, tensorboard):
    _, writer = tensorboard
    live = _Live()
    log = TrainingLogger(tmp_path, live, interval=10, reductions={"mean": "mean"})
    log.record("mean", [2.0, 4.0])
    log.scalars({"instant": 9.0}, 3, env_steps=12)
    log.event("checkpoint_saved", step=3)
    log.flush(3, env_steps=12)
    assert len(live.sent) == 2
    log.flush(10, env_steps=40)
    assert live.sent[-1] == ("scalars", {"mean": 3.0}, 10, 40)
    assert writer.add_scalar.call_count == 2


def test_record_and_close_never_implicitly_output_pending_samples(tmp_path, tensorboard):
    factory, _ = tensorboard
    live = _Live()
    log = TrainingLogger(tmp_path, live)
    log.record("loss", 2.0)
    log.close()
    factory.assert_not_called()
    assert live.sent == []
