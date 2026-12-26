"""Padded batches, arena hand-off and the FFT plan bound."""

from types import SimpleNamespace

import numpy as np
import pytest

import gateburner as gb
from gateburner import plans, transport
from gateburner.memory import Admission
from gateburner.padding import round_up


def test_sizes():
    """Every length maps to the smallest member of a bounded smooth set."""
    sizes = gb.Sizes.octaves(100, 5000)
    assert sizes.values[0] == 128 and sizes.values[-1] == 6144
    assert len(sizes.values) == 12
    for length in range(1, 5001, 7):
        padded = sizes(length)
        assert padded >= length
        assert not any(length <= n < padded for n in sizes.values)
    for steps, primes in ((1, (2,)), (2, (2, 3)), (4, (2, 3, 5, 7))):
        for n in gb.Sizes.octaves(1, 10**6, steps).values:
            for prime in primes:
                while n % prime == 0:
                    n //= prime
            assert n == 1
    wave = np.zeros((3, 100), "complex64")
    assert sizes.key(wave) == ("<c8", 3, 128) and sizes.nbytes(wave) == 3 * 128 * 8
    assert [round_up(n) for n in (1, 2, 3, 4, 5, 6, 7, 9, 13)] == [
        *(1, 2, 3, 4, 6, 6, 8, 12, 16)
    ]
    for call in (
        lambda: sizes(6145),
        lambda: gb.Sizes([]),
        lambda: gb.Sizes([0]),
        lambda: gb.Sizes.octaves(1, 8, 3),
        lambda: gb.Sizes.octaves(9, 8),
        lambda: round_up(0),
    ):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("kind", ["array", "torch"])
def test_collate(kind):
    """Pad in, trim out, and return rows that outlive the batch."""
    if kind == "torch":
        pytest.importorskip("torch")
    ctx = (gb.TensorContext if kind == "torch" else gb.Context)("cpu")
    waves = [np.arange(n, dtype="float64") + 1 for n in (3, 5, 1)]
    plane = ctx.collate(waves, gb.Sizes([4, 8]), rows=4)
    assert tuple(plane.shape) == (4, 8) and plane.dtype == ctx.xp.float32
    assert float(plane.sum()) == sum(w.sum() for w in waves)
    rows = ctx.split(plane, [3, 5, 1])
    plane[:] = 0
    for row, wave in zip(rows, waves, strict=True):
        np.testing.assert_array_equal(row, wave)
    assert [r.shape for r in ctx.split(plane, 2)] == [(8,), (8,)]
    assert [float(n) for n in ctx.split(plane.sum(-1), 2)] == [0, 0]
    assert not ctx.split(plane, 0)
    pair = ctx.collate([np.ones((2, 3), "complex128")] * 2)
    assert tuple(pair.shape) == (2, 2, 3) and pair.dtype == ctx.xp.complex64
    for call in (
        lambda: ctx.collate([]),
        lambda: ctx.collate(waves, 4),
        lambda: ctx.collate(waves, rows=2),
        lambda: ctx.collate([np.ones(3), np.ones((2, 3))]),
        lambda: ctx.split(plane, [9]),
        lambda: ctx.split(plane, 5),
    ):
        with pytest.raises(ValueError):
            call()


def test_rows_for_a_process_are_passed_by_reference():
    """Rows written once to shared memory reach a process without another copy."""
    ctx = gb.Context("cpu")
    ctx.shared_output = True
    waves = [np.full(n, n, "complex64") for n in (9000, 7000)]
    rows = ctx.split(ctx.collate(waves), [9000, 7000])
    live = len(transport.Arena.live)
    first = transport.pack({"rows": rows[:1], "small": np.arange(3)}, snapshot=False)
    second = transport.pack(rows[1][10:2010], snapshot=False)
    assert len(set(first.files) & set(second.files)) == 1
    assert first.nbytes == 9000 * 8
    assert len(transport.Arena.live) == live
    loaded = first.load()
    np.testing.assert_array_equal(loaded["rows"][0], waves[0])
    np.testing.assert_array_equal(loaded["small"], [0, 1, 2])
    loaded["rows"][0][:] = 0
    np.testing.assert_array_equal(rows[0], waves[0])
    np.testing.assert_array_equal(second.load(), waves[1][10:2010])
    ctx.shared_output = False
    heap = ctx.split(ctx.collate(waves), 2)
    assert len(transport.pack(heap, snapshot=False).files) == 1


def test_descriptor_quota(monkeypatch):
    """Arrays fall back to the heap before descriptors run out."""
    monkeypatch.setattr(transport, "getrlimit", lambda _: (0, 0))
    ctx = gb.Context("cpu")
    ctx.shared_output = True
    live = len(transport.Arena.live)
    ctx.split(np.zeros((2, 90000), "float32"), 2)
    assert len(transport.Arena.live) == live


class Card:
    """A device whose plans take memory outside the allocator."""

    def __init__(self, stock=4096):
        self.max_size = stock
        self.outside = 0
        self.reserved = 100
        self.allocated = 40
        self.cuda = self
        self.backends = SimpleNamespace(
            cuda=SimpleNamespace(cufft_plan_cache={0: self})
        )

    def current_device(self):
        """The only card."""
        return 0

    def memory_reserved(self):
        """Allocator blocks."""
        return self.reserved

    def memory_allocated(self):
        """Blocks in use."""
        return self.allocated

    def mem_get_info(self):
        """Driver figures."""
        return 1000 - self.reserved - self.outside, 1000

    def empty_cache(self):
        """Return idle blocks."""
        self.reserved = self.allocated

    def clear(self):
        """Drop every plan."""
        self.outside = 0

    def transform(self):
        """Create a plan."""
        self.outside += 30
        return "bins"


def test_plan_cache(monkeypatch):
    """The stock limit is lowered, an application's own limit is kept, bytes are metered."""
    monkeypatch.setattr(plans.Plans, "seen", set())
    card = Card()
    meter = plans.Plans(card)
    assert card.max_size == plans.LIMIT
    assert plans.Plans(Card(200)).cache.max_size == 200
    assert plans.Plans(Card(200), 8).cache.max_size == 8
    assert meter.track("a", card.transform) == "bins"
    meter.track("b", card.transform)
    meter.track("a", lambda: "cached")
    assert meter.nbytes == 60
    meter.clear()
    assert meter.nbytes == 0
    meter.track("a", card.transform)
    assert meter.nbytes == 30
    for call in (
        lambda: gb.Context("cpu", plan_cache=0),
        lambda: gb.Stage(abs, plan_cache=0),
        lambda: next(
            gb.run([1], gb.Stage(abs, plan_cache=1), gb.Stage(abs, plan_cache=2))
        ),
    ):
        with pytest.raises(ValueError, match="plan"):
            call()


def test_admission_counts_plans_and_reserve(monkeypatch):
    """Plan tables leave the budget and an oversized idle reserve is returned."""
    card = Card()
    monkeypatch.setitem(__import__("sys").modules, "torch", card)
    device = SimpleNamespace(xp=card)
    admission = Admission(gb.Cost(1 << 30, 120), device, 1.0, 4)
    assert card.reserved == 100
    admission.per_slot["cuda"] = gb.Cost()
    admission.observe("cuda", 1, gb.Cost(gpu=30), gb.Cost(), None)
    assert not admission.recent
    assert admission.capacity().gpu == 90
    assert admission.lease(gb.Cost(gpu=80), "batch")
    assert not admission.lease(gb.Cost(gpu=20), "batch")
    admission.refresh_at = 0
    assert admission.capacity().gpu == 90 and card.reserved == 40
    assert admission.state()["device"] == dict(allocated=40, reserved=40)
    admission.release(gb.Cost(gpu=80))
    with pytest.raises(MemoryError, match="batch needs"):
        admission.lease(gb.Cost(gpu=91), "batch", alone=True)
