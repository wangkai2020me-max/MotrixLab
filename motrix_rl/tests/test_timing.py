# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from types import MappingProxyType

import pytest

from motrix_rl.console.panel import TimingNode
from motrix_rl.console.timing import timing_nodes_from_paths


def test_empty_timing_paths() -> None:
    assert timing_nodes_from_paths({}) == ()


@pytest.mark.parametrize("parent_first", [True, False])
def test_explicit_parent_duration_is_independent_of_children(parent_first: bool) -> None:
    parent = ("learner", 0.0)
    children = [("learner.update", 3.0), ("learner.update.critic", 8.0)]
    values = dict([parent, *children] if parent_first else [*children, parent])

    assert timing_nodes_from_paths(values) == (
        TimingNode("learner", 0.0, (TimingNode("update", 3.0, (TimingNode("critic", 8.0),)),)),
    )


def test_implicit_parents_have_no_inferred_duration() -> None:
    values = {"collector.step.physics": 4.0, "collector.step.reset": 2.0}

    assert timing_nodes_from_paths(values) == (
        TimingNode(
            "collector",
            None,
            (TimingNode("step", None, (TimingNode("physics", 4.0), TimingNode("reset", 2.0))),),
        ),
    )


def test_roots_and_siblings_keep_first_seen_order() -> None:
    values = MappingProxyType(
        {
            "learner.update.actor": 1.0,
            "collector.step": 4.0,
            "learner.drain": 0.5,
            "learner.update.critic": 2.0,
            "learner.update": 3.0,
            "collector": 5.0,
        }
    )

    assert timing_nodes_from_paths(values) == (
        TimingNode(
            "learner",
            None,
            (
                TimingNode("update", 3.0, (TimingNode("actor", 1.0), TimingNode("critic", 2.0))),
                TimingNode("drain", 0.5),
            ),
        ),
        TimingNode("collector", 5.0, (TimingNode("step", 4.0),)),
    )


def test_total_is_an_ordinary_path_segment() -> None:
    assert timing_nodes_from_paths({"learner.total": 2.0, "learner": 5.0}) == (
        TimingNode("learner", 5.0, (TimingNode("total", 2.0),)),
    )
