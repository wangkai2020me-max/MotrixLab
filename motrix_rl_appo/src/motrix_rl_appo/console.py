# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""APPO presentation of shared metrics and console-owned timing windows."""

from motrix_rl.console.data import PanelClock, RateTracker, TimingWindow
from motrix_rl.console.panel import TimingNode, TrainingPanelSession, TrainingPanelStats
from motrix_rl.system_metrics import SystemSampler
from motrix_rl_appo.metrics import AppoMetricsState, AppoObservation, timing_values


class AppoConsole:
    """Render trainer-observed state without consuming episode samples again."""

    def __init__(
        self,
        panel: TrainingPanelSession,
        state: AppoMetricsState,
        total_iterations: int,
    ) -> None:
        self.panel = panel
        self.state = state
        self.total_iterations = total_iterations
        self.clock = PanelClock()
        self.steps_rate = RateTracker()
        self.updates_rate = RateTracker()
        self.steps_rate.update(state.initial_env_steps)
        self.updates_rate.update(state.initial_iteration)
        self.timings = TimingWindow()
        self._timings_pending = False
        self.system = SystemSampler()
        self.last_collect_ms = 0.0
        self.last_learn_ms = 0.0
        self.last_timings: tuple[TimingNode, ...] = ()

    def record(self, observation: AppoObservation) -> None:
        """Accumulate display timings; the trainer already observed the data."""
        for name, seconds in timing_values(observation).items():
            self.timings.add(name, seconds)
        self._timings_pending = True

    def refresh(self, *, force: bool = False) -> None:
        if not force and not self.panel.due():
            return
        snapshot = self.state.snapshot()
        if self._timings_pending:
            self.last_collect_ms = self.timings.mean_ms("timing/collector/rollout_s")
            self.last_learn_ms = self.timings.mean_ms("timing/learner/processing_s")
            # Concurrent roots have independent denominators. All nodes use
            # the same observations, including update's non-optimizer work.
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
                        TimingNode("ingest", self.timings.mean_ms("timing/learner/ingest_s")),
                        TimingNode(
                            "update",
                            self.timings.mean_ms("timing/learner/update_s"),
                            (
                                TimingNode("optimize", self.timings.mean_ms("timing/learner/optimize_s")),
                                TimingNode("weight publish", self.timings.mean_ms("timing/learner/weight_publish_s")),
                            ),
                        ),
                    ),
                ),
            )
            self.timings.reset()
            self._timings_pending = False
        system = self.system.sample()
        self.panel.submit(
            TrainingPanelStats(
                iteration=snapshot.iteration,
                initial_iteration=self.state.initial_iteration,
                total_iterations=self.total_iterations,
                steps_per_second=self.steps_rate.update(snapshot.env_steps),
                iterations_per_second=self.updates_rate.update(snapshot.iteration),
                elapsed_seconds=self.clock.elapsed(),
                mean_return=snapshot.mean_return,
                mean_episode_length=snapshot.mean_episode_length,
                episodes=snapshot.episodes,
                collect_ms=self.last_collect_ms,
                learn_ms=self.last_learn_ms,
                learn_percent=0.0,
                training_metrics=snapshot.training or None,
                env_metrics=snapshot.environment,
                timings=self.last_timings,
                diagnostics=snapshot.diagnostics,
                cpu_load=system.cpu_load,
                gpu_utilization_percent=system.gpu_utilization_percent,
                memory_usage=system.memory_usage,
                gpu_memory_usage=system.gpu_memory_usage,
                gpu_devices=system.gpu_devices,
            ),
            force=force,
        )
