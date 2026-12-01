# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""APPO-only scalar mapping for the shared, parent-owned training console."""

from collections.abc import Mapping

from motrix_rl.console.data import EpisodeWindow, PanelClock, RateTracker, TimingWindow
from motrix_rl.console.panel import TimingNode, TrainingPanelSession, TrainingPanelStats
from motrix_rl.system_metrics import SystemSampler
from motrix_rl_appo.collector import CollectorMetrics
from motrix_rl_appo.execution import METRIC_NAMES


class AppoConsole:
    """Observe consumed chunks independently of the trainer's logging windows."""

    def __init__(
        self,
        panel: TrainingPanelSession,
        *,
        initial_iteration: int,
        initial_env_steps: int,
        total_iterations: int,
    ) -> None:
        self.panel = panel
        self.initial_iteration = initial_iteration
        self.total_iterations = total_iterations
        self.clock = PanelClock()
        self.episodes = EpisodeWindow()
        self.steps_rate = RateTracker()
        self.updates_rate = RateTracker()
        self.steps_rate.update(initial_env_steps)
        self.updates_rate.update(initial_iteration)
        self.timings = TimingWindow()
        self.system = SystemSampler()
        self.metrics: dict[str, float] = {}
        self.env_metrics: dict[str, float] = {}
        self.weight_lag: int | None = None
        self.last_collect_ms = 0.0
        self.last_learn_ms = 0.0
        self.last_timings: tuple[TimingNode, ...] = ()

    def record(
        self,
        record: CollectorMetrics,
        metrics: Mapping[str, float],
        *,
        ingest_s: float,
        optimize_s: float,
        publish_s: float,
    ) -> None:
        self.episodes.add(record.returns, record.lengths)
        self.metrics = {name: metrics[name] for name in (*METRIC_NAMES, "learning_rate")}
        self.env_metrics = dict(record.env_metrics)
        self.weight_lag = record.published_version - record.weight_version
        self.timings.add("collector", record.latency_s)
        self.timings.add("ingest", ingest_s)
        self.timings.add("optimize", optimize_s)
        self.timings.add("publish", publish_s)
        self.timings.add("processing", ingest_s + optimize_s + publish_s)

    def refresh(self, *, iteration: int, env_steps: int, force: bool = False) -> None:
        if not force and not self.panel.due():
            return
        episodes = self.episodes.snapshot()
        if self.timings.total_seconds("processing") > 0.0:
            self.last_collect_ms = self.timings.mean_ms("collector")
            self.last_learn_ms = self.timings.mean_ms("processing")
            # Per-process totals: concurrent durations never sum into a
            # serial share denominator.
            self.last_timings = (
                TimingNode(
                    "collector rollout host wall",
                    self.last_collect_ms,
                    (TimingNode("collect", self.last_collect_ms),),
                ),
                TimingNode(
                    "learner processing host wall",
                    self.last_learn_ms,
                    (
                        TimingNode("ingest", self.timings.mean_ms("ingest")),
                        TimingNode("optimize", self.timings.mean_ms("optimize")),
                        TimingNode("weight publish", self.timings.mean_ms("publish")),
                    ),
                ),
            )
            self.timings.reset()
        system = self.system.sample()
        # Static setup (transports, devices, timing basis) belongs to the
        # startup log and docs; only the live value is worth a panel slot.
        diagnostics = {"weight_lag": self.weight_lag} if self.weight_lag is not None else {}
        self.panel.submit(
            TrainingPanelStats(
                iteration=iteration,
                initial_iteration=self.initial_iteration,
                total_iterations=self.total_iterations,
                steps_per_second=self.steps_rate.update(env_steps),
                iterations_per_second=self.updates_rate.update(iteration),
                elapsed_seconds=self.clock.elapsed(),
                mean_return=episodes.mean_return,
                mean_episode_length=episodes.mean_length,
                episodes=episodes.episodes,
                collect_ms=self.last_collect_ms,
                learn_ms=self.last_learn_ms,
                learn_percent=0.0,
                training_metrics=self.metrics or None,
                env_metrics=self.env_metrics,
                timings=self.last_timings,
                diagnostics=diagnostics,
                cpu_load=system.cpu_load,
                gpu_utilization_percent=system.gpu_utilization_percent,
                memory_usage=system.memory_usage,
                gpu_memory_usage=system.gpu_memory_usage,
                gpu_devices=system.gpu_devices,
            ),
            force=force,
        )
