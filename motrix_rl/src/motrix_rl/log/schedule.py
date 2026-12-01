# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Step-aligned logging cadence for sequential and asynchronously observed counters."""


class StepLogSchedule:
    """Emit once when crossing a boundary; never replay skipped intervals.

    ``initial_step`` is the resume baseline. Nonpositive intervals mean one
    boundary per step. Check with ``due`` and advance only after output succeeds.
    """

    def __init__(self, interval: int, *, initial_step: int = 0) -> None:
        self._interval = max(interval, 1)
        self._next_step = (initial_step // self._interval + 1) * self._interval

    def due(self, step: int) -> bool:
        return step >= self._next_step

    def mark_logged(self, step: int) -> None:
        self._next_step = (step // self._interval + 1) * self._interval
