# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Behavior contract for the APPO console mapping, without a live terminal."""

import pytest
from motrix_rl_appo.collector import CollectorMetrics
from motrix_rl_appo.console import AppoConsole
from motrix_rl_appo.execution import METRIC_NAMES

from motrix_rl.console.panel import TrainingPanelSession, TrainingPanelStats


class RecordingSession(TrainingPanelSession):
    """Capture submitted frames without opening a terminal."""

    def __init__(self) -> None:
        super().__init__(interval_seconds=0.0)
        self.frames: list[TrainingPanelStats] = []

    def submit(self, stats: TrainingPanelStats, *, force: bool = False) -> None:
        self.frames.append(stats)


def make_console(**overrides) -> tuple[AppoConsole, RecordingSession]:
    panel = RecordingSession()
    values = dict(
        initial_iteration=0,
        initial_env_steps=0,
        total_iterations=10,
    )
    values.update(overrides)
    return AppoConsole(panel, **values), panel


def learner_metrics() -> dict[str, float]:
    return dict.fromkeys(METRIC_NAMES, 1.0) | {"learning_rate": 3e-4, "pg_rho": 1.0, "worker_cap_fraction": 0.0}


def record(returns=(1.0, 2.0), lengths=(10, 20)) -> CollectorMetrics:
    return CollectorMetrics(
        returns=list(returns),
        lengths=list(lengths),
        latency_s=0.5,
        weight_version=3,
        published_version=5,
        env_metrics={"reward/height": 0.4},
    )


def test_record_maps_consumed_counters_and_existing_learner_keys() -> None:
    console, panel = make_console()
    console.record(record(), learner_metrics(), ingest_s=0.01, optimize_s=0.02, publish_s=0.005)
    console.refresh(iteration=1, env_steps=8, force=True)
    stats = panel.frames[-1]
    assert stats.iteration == 1
    assert stats.episodes == 2
    assert stats.mean_return == 1.5 and stats.mean_episode_length == 15.0
    for name in (*METRIC_NAMES, "learning_rate"):
        assert stats.training_metrics[name] == 1.0 if name != "learning_rate" else stats.training_metrics[name] == 3e-4
    assert stats.env_metrics == {"reward/height": 0.4}
    assert stats.diagnostics == {"weight_lag": 2}
    # Shares divide by each process's own window, never the serial sum.
    collector, learner = stats.timings
    assert collector.name == "collector rollout host wall"
    assert collector.duration_ms == pytest.approx(500.0)
    assert collector.children[0].name == "collect"
    assert collector.children[0].duration_ms == collector.duration_ms
    assert learner.name == "learner processing host wall"
    assert learner.duration_ms == pytest.approx(35.0)
    assert [child.name for child in learner.children] == ["ingest", "optimize", "weight publish"]
    assert [child.duration_ms for child in learner.children] == pytest.approx([10.0, 20.0, 5.0])


def test_episodes_accumulate_only_reported_and_window_survives_dry_records() -> None:
    console, panel = make_console()
    console.record(record(), learner_metrics(), ingest_s=0.01, optimize_s=0.01, publish_s=0.01)
    console.record(record(returns=(), lengths=()), learner_metrics(), ingest_s=0.01, optimize_s=0.01, publish_s=0.01)
    console.refresh(iteration=2, env_steps=16, force=True)
    stats = panel.frames[-1]
    assert stats.episodes == 2 and stats.mean_return == 1.5


def test_no_completed_episode_shows_unavailable_not_zero() -> None:
    console, panel = make_console()
    console.record(record(returns=(), lengths=()), learner_metrics(), ingest_s=0.01, optimize_s=0.01, publish_s=0.01)
    console.refresh(iteration=1, env_steps=8, force=True)
    stats = panel.frames[-1]
    assert stats.mean_return is None and stats.mean_episode_length is None


def test_resume_baseline_excludes_preexisting_progress_from_rates() -> None:
    console, panel = make_console(initial_iteration=100, initial_env_steps=800)
    console.record(record(), learner_metrics(), ingest_s=0.01, optimize_s=0.01, publish_s=0.01)
    console.refresh(iteration=101, env_steps=808, force=True)
    stats = panel.frames[-1]
    assert stats.initial_iteration == 100
    assert stats.iteration == 101
    # Rates come from the invocation delta (808-800), not the cumulative 808.
    assert stats.steps_per_second is not None and stats.iterations_per_second is not None


def test_timing_samples_wait_for_a_due_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    console, panel = make_console()
    monkeypatch.setattr(panel, "due", lambda: False)
    console.record(record(), learner_metrics(), ingest_s=0.001, optimize_s=0.002, publish_s=0.001)

    console.refresh(iteration=1, env_steps=8)

    assert not panel.frames
    assert console.last_timings == ()
    console.refresh(iteration=1, env_steps=8, force=True)
    assert panel.frames[-1].timings[1].duration_ms == pytest.approx(4.0)


def test_timing_windows_reset_between_refreshes() -> None:
    console, panel = make_console()
    console.record(record(), learner_metrics(), ingest_s=0.001, optimize_s=0.002, publish_s=0.001)
    console.refresh(iteration=1, env_steps=8, force=True)
    first = panel.frames[-1]
    assert first.timings[1].children[1].duration_ms > 0.0
    console.refresh(iteration=2, env_steps=16, force=True)
    second = panel.frames[-1]
    # No new samples: the last valid tree is kept, not reset to zero.
    assert second.timings == first.timings
