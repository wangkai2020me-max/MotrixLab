# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Backend-neutral snapshots of actual effective simulator parameters."""

from collections.abc import Callable, Mapping

import torch


class EffectiveParameterCache:
    """Share per-world invalidations without retaining readers or write inputs.

    Each snapshot owns its values and last-seen generations. Refreshing one
    snapshot never changes another reader's views or consumes its invalidation.
    """

    def __init__(self, num_envs: int, *, device: torch.device | str = "cpu") -> None:
        self.generations = torch.zeros(num_envs, dtype=torch.int64, device=device)

    def invalidate(self, env_ids: torch.Tensor | None = None) -> None:
        """Mark selected worlds changed after writes, resets or native mutations."""
        if env_ids is None:
            self.generations.add_(1)
            return
        if env_ids.dtype not in (torch.int32, torch.int64) or env_ids.ndim != 1:
            raise TypeError("Effective parameter env_ids must be a one-dimensional integer tensor.")
        ids = env_ids.to(device=self.generations.device, dtype=torch.int64)
        if torch.any(ids < 0) or torch.any(ids >= self.generations.numel()):
            raise IndexError("Effective parameter env_ids are out of range.")
        self.generations[ids] += 1


class EffectiveParameterSnapshot:
    """Stable Torch read views refreshed from authoritative backend readbacks.

    ``read`` receives selected original world indices (or ``None`` for the full
    batch) and full-batch destination views. It must fill only those rows with
    actual effective values, never requested write values. Failed refreshes do
    not commit generations and are retried on the next execution.

    Without a shared cache, every execution reads the selected rows afresh.
    """

    def __init__(
        self,
        num_envs: int,
        shapes: Mapping[str, tuple[int, ...]],
        read: Callable[[torch.Tensor | None, Mapping[str, torch.Tensor]], None],
        *,
        cache: EffectiveParameterCache | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self._cache = cache
        self._read = read
        self._generations = torch.full((num_envs,), -1, dtype=torch.int64, device=device)
        self._row_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
        widths = {key: torch.Size(shape).numel() for key, shape in shapes.items()}
        self._arena = torch.zeros((num_envs, sum(widths.values())), dtype=torch.float32, device=device)
        self.views: dict[str, torch.Tensor] = {}
        offset = 0
        for key, shape in shapes.items():
            width = widths[key]
            self.views[key] = self._arena[:, offset : offset + width].view(num_envs, *shape)
            offset += width

    @property
    def arena_bytes(self) -> int:
        return self._arena.numel() * self._arena.element_size()

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        """Refresh only dirty selected worlds, preserving every other row."""
        if not self.views:
            return
        if env_ids is None:
            self._row_mask.fill_(True)
        else:
            self._row_mask.fill_(False)
            self._row_mask[env_ids.to(device=self._row_mask.device, dtype=torch.int64)] = True
        if self._cache is not None:
            self._row_mask &= self._generations != self._cache.generations.to(self._generations.device)
        if not self._row_mask.any():
            return
        ids = None if self._row_mask.all() else self._row_mask.nonzero().flatten()
        self._read(ids, self.views)
        if self._cache is not None:
            self._generations[self._row_mask] = self._cache.generations.to(self._generations.device)[self._row_mask]
