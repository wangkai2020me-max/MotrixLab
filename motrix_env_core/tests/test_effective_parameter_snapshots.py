# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""CPU-only contracts for authoritative, independently cached readback views."""

from collections.abc import Mapping

import pytest
import torch

from motrix_env_core.sim.effective_parameters import EffectiveParameterCache, EffectiveParameterSnapshot


class _Readback:
    def __init__(self) -> None:
        self.values = {
            "mass": torch.tensor([[1.0], [2.0], [3.0], [4.0]]),
            "friction": torch.arange(12, dtype=torch.float32).reshape(4, 1, 3),
        }
        self.calls: list[list[int] | None] = []
        self.fail_next = False

    def read(self, ids: torch.Tensor | None, destinations: Mapping[str, torch.Tensor]) -> None:
        self.calls.append(None if ids is None else ids.tolist())
        for key, values in self.values.items():
            assert destinations[key].shape == values.shape
            if ids is None:
                destinations[key].copy_(values)
            else:
                destinations[key][ids] = values[ids]
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("readback failed")

    def snapshot(self, cache: EffectiveParameterCache | None = None) -> EffectiveParameterSnapshot:
        shapes = {key: tuple(values.shape[1:]) for key, values in self.values.items()}
        return EffectiveParameterSnapshot(4, shapes, self.read, cache=cache, device="cpu")


def test_snapshot_reads_actual_values_even_when_a_write_is_rejected() -> None:
    backend = _Readback()
    cache = EffectiveParameterCache(4, device="cpu")
    snapshot = backend.snapshot(cache)
    snapshot.execute()

    requested = torch.tensor([[50.0], [-1.0]])
    ids = torch.tensor([1, 3])
    # A fake backend accepts the first write but rejects the negative mass.
    backend.values["mass"][ids[:1]] = requested[:1]
    cache.invalidate(ids)
    snapshot.execute()

    torch.testing.assert_close(snapshot.views["mass"], torch.tensor([[1.0], [50.0], [3.0], [4.0]]))
    torch.testing.assert_close(snapshot.views["friction"], backend.values["friction"])
    assert backend.calls == [None, [1, 3]]


def test_clean_rows_are_not_read_again_and_global_invalidation_refreshes() -> None:
    backend = _Readback()
    cache = EffectiveParameterCache(4)
    snapshot = backend.snapshot(cache)
    snapshot.execute()
    original = snapshot.views["mass"].clone()
    backend.values["mass"].add_(10)

    snapshot.execute()
    snapshot.execute(torch.tensor([3, 0]))
    assert backend.calls == [None]
    torch.testing.assert_close(snapshot.views["mass"], original)

    cache.invalidate()
    snapshot.execute()
    assert backend.calls == [None, None]
    torch.testing.assert_close(snapshot.views["mass"], backend.values["mass"])


def test_partial_first_read_preserves_original_row_indices_and_unread_rows() -> None:
    backend = _Readback()
    cache = EffectiveParameterCache(4)
    snapshot = backend.snapshot(cache)
    snapshot.execute(torch.empty(0, dtype=torch.int64))
    assert backend.calls == []

    snapshot.execute(torch.tensor([3, 1]))
    assert backend.calls == [[1, 3]]
    for key, view in snapshot.views.items():
        torch.testing.assert_close(view[[1, 3]], backend.values[key][[1, 3]])
        torch.testing.assert_close(view[[0, 2]], torch.zeros_like(view[[0, 2]]))

    snapshot.execute(torch.tensor([1]))
    snapshot.execute()
    assert backend.calls == [[1, 3], [0, 2]]
    for key, view in snapshot.views.items():
        torch.testing.assert_close(view, backend.values[key])


def test_empty_shapes_do_not_read_or_allocate_parameter_storage() -> None:
    backend = _Readback()
    snapshot = EffectiveParameterSnapshot(4, {}, backend.read, cache=EffectiveParameterCache(4))
    snapshot.execute()
    snapshot.execute(torch.tensor([2]))
    assert snapshot.views == {}
    assert snapshot.arena_bytes == 0
    assert backend.calls == []


def test_readers_refresh_independently_and_preserve_view_identity() -> None:
    backend = _Readback()
    cache = EffectiveParameterCache(4)
    first, second = backend.snapshot(cache), backend.snapshot(cache)
    views = dict(first.views)
    pointers = {key: view.data_ptr() for key, view in views.items()}
    expected_bytes = sum(value.numel() * value.element_size() for value in backend.values.values())
    assert first.arena_bytes == second.arena_bytes == expected_bytes
    first.execute()
    second.execute()
    old_second = {key: view.clone() for key, view in second.views.items()}

    backend.values["mass"][2] = 99
    cache.invalidate(torch.tensor([2], dtype=torch.int32))
    first.execute()
    for key, view in old_second.items():
        torch.testing.assert_close(second.views[key], view)
    second.execute()
    assert backend.calls == [None, None, [2], [2]]

    for key, view in views.items():
        assert first.views[key] is view
        assert view.data_ptr() == pointers[key]
        torch.testing.assert_close(view, backend.values[key])
        torch.testing.assert_close(second.views[key], backend.values[key])
        assert second.views[key].data_ptr() != view.data_ptr()
    assert first.arena_bytes == expected_bytes


@pytest.mark.parametrize("initial_read", [True, False])
def test_failed_readback_is_retried_without_another_invalidation(initial_read: bool) -> None:
    backend = _Readback()
    cache = EffectiveParameterCache(4)
    snapshot = backend.snapshot(cache)
    if not initial_read:
        snapshot.execute()
        cache.invalidate(torch.tensor([1, 3]))
    backend.fail_next = True
    with pytest.raises(RuntimeError, match="readback failed"):
        snapshot.execute()
    failed_ids = backend.calls[-1]
    backend.values["mass"].add_(10)
    snapshot.execute()
    assert backend.calls[-2:] == [failed_ids, failed_ids]
    rows = torch.arange(4) if initial_read else torch.tensor([1, 3])
    torch.testing.assert_close(snapshot.views["mass"][rows], backend.values["mass"][rows])
    call_count = len(backend.calls)
    snapshot.execute()
    assert len(backend.calls) == call_count


def test_without_cache_every_nonempty_execution_reads_selected_rows() -> None:
    backend = _Readback()
    snapshot = backend.snapshot()
    snapshot.execute()
    backend.values["mass"].add_(10)
    snapshot.execute()
    torch.testing.assert_close(snapshot.views["mass"], backend.values["mass"])
    before = snapshot.views["mass"].clone()

    backend.values["mass"].add_(10)
    snapshot.execute(torch.tensor([3, 1]))
    snapshot.execute(torch.tensor([1]))
    snapshot.execute(torch.empty(0, dtype=torch.int64))
    assert backend.calls == [None, None, [1, 3], [1]]
    torch.testing.assert_close(snapshot.views["mass"][[1, 3]], backend.values["mass"][[1, 3]])
    torch.testing.assert_close(snapshot.views["mass"][[0, 2]], before[[0, 2]])
