# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Build console timing scopes from dotted paths."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from motrix_rl.console.panel import TimingNode


@dataclass
class _TimingBranch:
    duration_ms: float | None = None
    children: dict[str, _TimingBranch] = field(default_factory=dict)

    def to_node(self, name: str) -> TimingNode:
        return TimingNode(
            name,
            self.duration_ms,
            tuple(child.to_node(child_name) for child_name, child in self.children.items()),
        )


def timing_nodes_from_paths(values: Mapping[str, float]) -> tuple[TimingNode, ...]:
    """Build scopes in first-seen path-segment order from millisecond values.

    Only an explicit path supplies its node's duration; implicit parent scopes
    have duration None, never a sum inferred from their children.
    """
    root = _TimingBranch()
    for path, duration_ms in values.items():
        branch = root
        for name in path.split("."):
            if name not in branch.children:
                branch.children[name] = _TimingBranch()
            branch = branch.children[name]
        branch.duration_ms = duration_ms
    return tuple(child.to_node(name) for name, child in root.children.items())
