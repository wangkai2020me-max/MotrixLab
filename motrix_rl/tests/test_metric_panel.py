# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterator
from typing import Literal

import pytest
from rich.console import Console

from motrix_rl.console.panel import TrainingPanelSession, format_training_panel, render_training_panel
from motrix_rl.log.accumulator import MetricAccumulator
from motrix_rl.system_metrics import SystemStats


@pytest.fixture
def panel(monkeypatch: pytest.MonkeyPatch) -> Iterator[TrainingPanelSession]:
    class Sampler:
        def sample(self) -> SystemStats:
            return SystemStats(None, None, None, None, None)

    monkeypatch.setattr("motrix_rl.console.metric_panel.SystemSampler", Sampler)
    session = TrainingPanelSession(interval_seconds=100.0)
    session.configure_metrics(
        total_iterations=100,
        initial_iteration=0,
        initial_env_steps=0,
        reductions={"train/loss": "mean"},
    )
    yield session
    session.close()


def test_metric_prefixes_and_unknown_groups_remain_visible(panel: TrainingPanelSession) -> None:
    panel.record(
        {
            "train/loss": 2.0,
            "env/speed": 3.0,
            "reward/alive": 1.0,
            "collector/lag": 4.0,
            "learner/updates": 5.0,
            "learner/buffer_size": 50.0,
            "learner/buffer_capacity": 100.0,
            "learner/learn_percent": 40.0,
            "async/ratio": 6.0,
            "episode/recent_return_mean": 10.0,
            "episode/recent_length_mean": 20.0,
            "episode/completed": 7.0,
            "runtime/warming": 1.0,
            "custom/score": 42.0,
            "sys/custom": 9.0,
            "unprefixed": 8.0,
        }
    )
    panel.flush()
    stats = panel._latest
    assert stats is not None
    assert stats.training_metrics == {"train/loss": 2.0}
    assert stats.env_metrics == {"env/speed": 3.0}
    assert stats.reward_terms == {"reward/alive": 1.0}
    assert stats.diagnostics == {
        "collector/lag": 4.0,
        "learner/updates": 5.0,
        "learner/buffer_size": 50.0,
        "learner/buffer_capacity": 100.0,
        "learner/learn_percent": 40.0,
        "async/ratio": 6.0,
    }
    assert stats.buffer_size == 50.0
    assert stats.buffer_capacity == 100.0
    assert stats.learn_percent == 40.0
    assert stats.mean_return == 10.0
    assert stats.mean_episode_length == 20.0
    assert stats.episodes == 7
    assert stats.warming
    assert stats.metric_groups == {
        "custom": {"custom/score": 42.0},
        "sys": {"sys/custom": 9.0},
        "unprefixed": {"unprefixed": 8.0},
    }
    assert "sys/custom 9" in format_training_panel(stats)
    assert "custom/score 42" in format_training_panel(stats)
    console = Console(record=True, width=160)
    console.print(render_training_panel(stats))
    assert "custom/score" in console.export_text()


def test_panel_mean_window_is_independent_and_keeps_latest_values(panel: TrainingPanelSession) -> None:
    other = MetricAccumulator({"train/loss": "mean"})
    for value in (1.0, 3.0):
        panel.record({"train/loss": value})
        other.record({"train/loss": value})
    assert other.snapshot() == {"train/loss": 2.0}
    other.clear()
    panel.record({"train/loss": [5.0, 7.0], "env/speed": 4.0})
    panel.flush()
    assert panel._latest.training_metrics == {"train/loss": 4.0}
    panel.record({"train/loss": [10.0, 14.0]})
    panel.flush()  # Not due: the new window must not be drained.
    assert panel._latest.training_metrics == {"train/loss": 4.0}
    panel.record({"train/loss": 18.0})
    panel.flush(force=True)
    assert panel._latest.training_metrics == {"train/loss": 14.0}
    assert panel._latest.env_metrics == {"env/speed": 4.0}
    assert "env/missing" not in panel._latest.env_metrics
    panel.flush(force=True)
    assert panel._latest.training_metrics == {"train/loss": 14.0}


def test_progress_and_rates_start_from_resume_baseline(
    panel: TrainingPanelSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [100.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    panel.configure_metrics(total_iterations=100, initial_iteration=40, initial_env_steps=10000)
    now[0] = 102.0
    panel.advance(iterations=2, env_steps=200)
    panel.flush(force=True)
    stats = panel._latest
    assert stats.iteration == 42
    assert stats.initial_iteration == 40
    assert stats.total_iterations == 100
    assert stats.elapsed_seconds == 2.0
    assert stats.steps_per_second == 100.0
    assert stats.iterations_per_second == 1.0
    assert stats.mean_return is None
    assert stats.mean_episode_length is None


def test_timing_paths_use_explicit_parent_durations(panel: TrainingPanelSession) -> None:
    panel.record(
        {
            "timing/collector/total_s": 0.5,
            "timing/collector/env_step_s": 0.2,
            "timing/collector/env_step/physics_s": 0.1,
            "timing/learner/total_s": 0.4,
            "timing/learner/update/critic_s": 0.3,
        }
    )
    panel.flush()
    collector, learner = panel._latest.timings
    assert collector.name == "collector"
    assert collector.duration_ms == 500.0
    assert collector.children[0].name == "env_step"
    assert collector.children[0].duration_ms == 200.0
    assert collector.children[0].children[0].duration_ms == 100.0
    assert learner.duration_ms == 400.0
    # Concurrent collector/learner roots do not define a serial percentage.
    assert panel._latest.learn_percent == 0.0
    assert learner.children[0].duration_ms is None
    assert learner.children[0].children[0].duration_ms == 300.0


@pytest.mark.parametrize("flush_between", [False, True], ids=["same-window", "across-frames"])
@pytest.mark.parametrize("reduction", ["last", "mean"])
def test_complete_timing_report_replaces_only_its_root(
    panel: TrainingPanelSession, flush_between: bool, reduction: Literal["last", "mean"]
) -> None:
    panel.configure_metrics(
        total_iterations=100,
        initial_iteration=0,
        initial_env_steps=0,
        reductions={
            "timing/learner/total_s": reduction,
            "timing/learner/update_s": reduction,
            "timing/learner/removed_s": reduction,
        },
    )
    panel.record(
        {
            "timing/collector/total_s": 0.5,
            "timing/collector/env_step_s": 0.2,
            "timing/learner/total_s": 0.1,
            "timing/learner/update_s": 0.04,
            "timing/learner/removed_s": 0.02,
            "timing/learner/removed_count": 2.0,
        }
    )
    if flush_between:
        panel.flush(force=True)
    panel.record({"timing/learner/total_s": 0.3, "timing/learner/update_s": 0.08})
    panel.flush(force=True)
    stats = panel._latest
    collector, learner = stats.timings
    assert collector.duration_ms == 500.0
    assert collector.children[0].duration_ms == 200.0
    assert [child.name for child in learner.children] == ["update"]
    assert stats.timing_metrics == {}
    mean_window = reduction == "mean" and not flush_between
    assert learner.duration_ms == pytest.approx(200.0 if mean_window else 300.0)
    assert learner.children[0].duration_ms == pytest.approx(60.0 if mean_window else 80.0)

    # Reports without a new total do not invalidate any existing timing root.
    panel.record({"train/loss": 4.0})
    panel.flush(force=True)
    assert panel._latest.timings == stats.timings
    panel.record({"timing/learner/wait_s": 0.01})
    panel.flush(force=True)
    retained_learner = panel._latest.timings[1]
    assert retained_learner.duration_ms == learner.duration_ms
    assert retained_learner.children[0] == learner.children[0]
    assert retained_learner.children[1].name == "wait"
    assert retained_learner.children[1].duration_ms == 10.0
    panel.record({"timing/collector/total_s": 0.6})
    panel.flush(force=True)
    collector, final_learner = panel._latest.timings
    assert collector.duration_ms == 600.0
    assert collector.children == ()
    assert final_learner == retained_learner


def test_timing_mean_retains_all_samples_for_surviving_keys(panel: TrainingPanelSession) -> None:
    panel.configure_metrics(
        total_iterations=100,
        initial_iteration=0,
        initial_env_steps=0,
        reductions={"timing/learner/total_s": "mean", "timing/learner/update_s": "mean"},
    )
    panel.record({"timing/learner/total_s": [0.1, 0.2], "timing/learner/update_s": [0.01, 0.02]})
    panel.record({"timing/learner/total_s": [0.3], "timing/learner/update_s": [0.03]})
    panel.flush(force=True)
    learner = panel._latest.timings[0]
    assert learner.duration_ms == pytest.approx(200.0)
    assert learner.children[0].duration_ms == pytest.approx(20.0)


@pytest.mark.parametrize("single_learner", [False, True])
def test_learner_overview_uses_concurrent_worker_mean(panel: TrainingPanelSession, single_learner: bool) -> None:
    values = {
        "timing/learner[0]/total_s": 0.1,
        "timing/learner[1]/total_s": 0.2,
        "timing/learner[2]/total_s": float("nan"),
        "timing/learner[3]/total_s": float("inf"),
        "timing/learner[4]/total_s": -0.1,
        "timing/learner[0]/update_s": 0.05,
    }
    if single_learner:
        values["timing/learner/total_s"] = 0.4
    panel.record(values)
    panel.flush(force=True)
    assert panel._latest.learn_ms == pytest.approx(400.0 if single_learner else 150.0)
