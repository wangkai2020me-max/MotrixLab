# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Behavior contract for the APPO console mapping, without a live terminal."""

from collections.abc import Sequence

import pytest
from motrix_rl_appo.collector import CollectorMetrics
from motrix_rl_appo.console import AppoConsole
from motrix_rl_appo.metrics import AppoMetricsState, AppoObservation, StageTimings, timing_values

from motrix_rl.console.panel import TrainingPanelSession, TrainingPanelStats


class RecordingSession(TrainingPanelSession):
    """Capture submitted frames without opening a terminal."""

    def __init__(self) -> None:
        super().__init__(interval_seconds=0.0)
        self.frames: list[TrainingPanelStats] = []

    def submit(self, stats: TrainingPanelStats, *, force: bool = False) -> None:
        self.frames.append(stats)


def make_console(
    *,
    initial_iteration: int = 0,
    initial_env_steps: int = 0,
) -> tuple[AppoConsole, RecordingSession]:
    panel = RecordingSession()
    state = AppoMetricsState(initial_iteration=initial_iteration, initial_env_steps=initial_env_steps)
    return AppoConsole(panel, state, total_iterations=initial_iteration + 10), panel


def observation(
    *,
    iteration: int = 1,
    returns: Sequence[float] = (1.0, 2.0),
    lengths: Sequence[int] = (10, 20),
    timings: StageTimings = StageTimings(ingest_s=0.01, optimize_s=0.02, weight_publish_s=0.005, update_s=0.04),
    rollout_s: float = 0.5,
) -> AppoObservation:
    return AppoObservation(
        iteration=iteration,
        env_steps=iteration * 8,
        learner_metrics={"loss": 1.0, "learning_rate": 3e-4, "pg_rho": 0.8, "new_metric": 7.0},
        collector=CollectorMetrics(
            returns=list(returns),
            lengths=list(lengths),
            latency_s=rollout_s,
            weight_version=3,
            published_version=5,
            env_metrics={"reward/height": 0.4},
        ),
        timings=timings,
        queue_depth=4,
    )


def consume(console: AppoConsole, sample: AppoObservation) -> None:
    # The trainer owns observation. Console.record only adds display timings.
    console.state.observe(sample)
    console.record(sample)


def test_record_maps_shared_progress_all_learner_keys_and_diagnostics() -> None:
    console, panel = make_console()
    sample = observation()
    consume(console, sample)
    console.refresh(force=True)
    stats = panel.frames[-1]
    assert stats.iteration == sample.iteration
    assert stats.episodes == 2
    assert stats.mean_return == 1.5 and stats.mean_episode_length == 15.0
    assert stats.training_metrics == {f"train/{key}": value for key, value in sample.learner_metrics.items()}
    assert stats.env_metrics == {"env/reward/height": 0.4}
    assert stats.diagnostics == {"collector/weight_lag": 2.0, "collector/queue_depth": 4.0}
    collector, learner = stats.timings
    assert collector.name == "collector rollout host wall"
    assert collector.duration_ms == pytest.approx(500.0)
    assert collector.children[0].name == "collect"
    assert collector.children[0].duration_ms == collector.duration_ms
    assert learner.name == "learner processing host wall"
    # Update includes overhead beyond optimize + publish; processing is ingest + update.
    assert learner.duration_ms == pytest.approx(50.0)
    ingest, update = learner.children
    assert [ingest.name, update.name] == ["ingest", "update"]
    assert [ingest.duration_ms, update.duration_ms] == pytest.approx([10.0, 40.0])
    assert [child.name for child in update.children] == ["optimize", "weight publish"]
    assert [child.duration_ms for child in update.children] == pytest.approx([20.0, 5.0])


def test_record_does_not_observe_shared_state() -> None:
    console, panel = make_console()
    sample = observation()
    before = console.state.snapshot()
    console.record(sample)
    assert console.state.snapshot() == before
    console.state.observe(sample)
    console.record(sample)
    console.refresh(force=True)
    assert panel.frames[-1].episodes == 2


def test_refresh_without_observations_uses_dry_snapshot() -> None:
    console, panel = make_console(initial_iteration=100, initial_env_steps=800)
    before = console.state.snapshot()
    console.refresh(force=True)
    console.refresh(force=True)
    assert console.state.snapshot() == before
    stats = panel.frames[-1]
    assert stats.iteration == 100 and stats.initial_iteration == 100
    assert stats.episodes == 0
    assert stats.mean_return is None and stats.mean_episode_length is None
    assert stats.training_metrics is None
    assert not stats.env_metrics and not stats.diagnostics and not stats.timings


def test_latest_state_can_refresh_without_console_record() -> None:
    console, panel = make_console()
    console.state.observe(observation(iteration=3))
    console.refresh(force=True)
    stats = panel.frames[-1]
    assert stats.iteration == 3 and stats.episodes == 2
    assert stats.training_metrics["train/new_metric"] == 7.0
    assert not stats.timings


def test_episodes_recent_100_window_survives_dry_observations_and_refreshes() -> None:
    console, panel = make_console()
    consume(console, observation(returns=tuple(range(101)), lengths=tuple(range(101))))
    console.refresh(force=True)
    first = panel.frames[-1]
    assert first.episodes == 101
    assert first.mean_return == 50.5 and first.mean_episode_length == 50.5
    consume(console, observation(iteration=2, returns=(), lengths=()))
    console.refresh(force=True)
    console.refresh(force=True)
    stats = panel.frames[-1]
    assert stats.episodes == 101 and stats.mean_return == first.mean_return
    assert stats.mean_episode_length == first.mean_episode_length
    assert stats.iteration == 2


def test_no_completed_episode_shows_unavailable_not_zero() -> None:
    console, panel = make_console()
    consume(console, observation(returns=(), lengths=()))
    console.refresh(force=True)
    stats = panel.frames[-1]
    assert stats.episodes == 0
    assert stats.mean_return is None and stats.mean_episode_length is None


def test_resume_baseline_excludes_preexisting_progress_from_rates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("motrix_rl.console.data.time.monotonic", lambda: 10.0)
    console, panel = make_console(initial_iteration=100, initial_env_steps=800)
    consume(console, observation(iteration=101))
    monkeypatch.setattr("motrix_rl.console.data.time.monotonic", lambda: 12.0)
    console.refresh(force=True)
    stats = panel.frames[-1]
    assert stats.initial_iteration == 100 and stats.iteration == 101
    assert stats.steps_per_second == pytest.approx(4.0)
    assert stats.iterations_per_second == pytest.approx(0.5)


def test_timing_samples_wait_for_a_due_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    console, panel = make_console()
    monkeypatch.setattr(panel, "due", lambda: False)
    consume(console, observation())
    console.refresh()
    assert not panel.frames
    assert console.last_timings == ()
    console.refresh(force=True)
    assert panel.frames[-1].timings[1].duration_ms == pytest.approx(50.0)


def test_timing_nodes_average_same_observations_as_canonical_values() -> None:
    console, panel = make_console()
    samples = (
        observation(),
        observation(iteration=2, rollout_s=0.1, timings=StageTimings(0.03, 0.04, 0.01, 0.06)),
    )
    for sample in samples:
        consume(console, sample)
    console.refresh(force=True)
    collector, learner = panel.frames[-1].timings
    ingest, update = learner.children
    optimize, publish = update.children
    nodes = {
        "timing/collector/rollout_s": collector,
        "timing/learner/processing_s": learner,
        "timing/learner/ingest_s": ingest,
        "timing/learner/update_s": update,
        "timing/learner/optimize_s": optimize,
        "timing/learner/weight_publish_s": publish,
    }
    values = [timing_values(sample) for sample in samples]
    assert nodes.keys() == values[0].keys()
    for key, node in nodes.items():
        assert node.duration_ms == pytest.approx(sum(value[key] for value in values) / len(values) * 1000)


def test_timing_windows_reset_and_dry_refresh_retains_last_tree() -> None:
    console, panel = make_console()
    consume(console, observation())
    console.refresh(force=True)
    first = panel.frames[-1]
    console.refresh(force=True)
    assert panel.frames[-1].timings == first.timings
    # A new all-zero sample must replace the previous window, not retain it.
    consume(console, observation(iteration=2, rollout_s=0.0, timings=StageTimings(0.0, 0.0, 0.0, 0.0)))
    console.refresh(force=True)
    stats = panel.frames[-1]
    assert stats.timings[0].duration_ms == 0.0 and stats.timings[1].duration_ms == 0.0
    assert stats.collect_ms == 0.0 and stats.learn_ms == 0.0
