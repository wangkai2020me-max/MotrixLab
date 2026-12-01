# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Thin APPO adapter: canonical latest scalars and output-window timing means."""

from motrix_rl.training_logger import TrainingLogger
from motrix_rl_appo.metrics import AppoMetricsSnapshot, AppoObservation, timing_values


def record_metrics(log: TrainingLogger, snapshot: AppoMetricsSnapshot, observation: AppoObservation) -> None:
    log.record(snapshot.scalars)
    log.record(timing_values(observation))
