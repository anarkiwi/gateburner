"""Admission, ownership and persistent storage under constrained budgets."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import gateburner as gb
from gateburner import memory


def _admit(admission, sizes):
    """Admit until blocked and return the accepted items."""
    items = [SimpleNamespace(cost=gb.Cost(size), label="") for size in sizes]
    return [x for n, x in enumerate(items) if admission.admit(x, n, True)]


def test_resident_reservations(monkeypatch):
    """Bytes in use by admitted items are not charged a second time."""
    used = [0]
    monkeypatch.setattr(memory, "host_available", lambda: 100 - used[0])
    admission = memory.Admission(None, None, 1e-9, 8, lambda: gb.Cost(used[0]))
    for resident in (30, 60, 90):
        assert _admit(admission, [30])
        used[0] = resident
    assert not admission.admit(SimpleNamespace(cost=gb.Cost(30), label=""), 3, True)
    monkeypatch.setattr(memory, "host_available", lambda: 5)
    assert admission.capacity().host == 95


def test_outlier():
    """Scale a large peak to smaller inputs and forget it after a window."""
    admission = memory.Admission(gb.Cost(100), None, 100, 3)
    admission.free = gb.Cost(100)
    admission.per_slot["process"] = gb.Cost()

    def observe(size, peak):
        admission.observe("process", 1, gb.Cost(), gb.Cost(peak), gb.Cost(size))

    observe(40, 80)
    assert admission.expected(gb.Cost(40)) == gb.Cost(80)
    assert admission.expected(gb.Cost(4)) == gb.Cost(8)
    assert admission.expected(gb.Cost(50)) == gb.Cost(80)
    assert len(_admit(admission, [4] * 20)) == 12
    for _ in range(3):
        observe(4, 5)
    assert admission.expected(gb.Cost(40)) == gb.Cost(40)
    assert admission.measured == gb.Cost(80)


def test_page_cache(monkeypatch):
    """Clean cache does not exhaust a container's limit."""
    group = dict(current=95, limit=100, reclaimable=60)
    monkeypatch.setattr(memory, "memory", lambda: group)
    assert memory.host_available() == 65


def test_payload():
    """Handle aliases, shape-only descriptors, device and host payloads."""
    view = np.empty((2, 3), np.complex64)
    other = SimpleNamespace(dtype=view.dtype, shape=(2, 3), is_cuda=True)
    assert gb.footprint([view, view, {"cuda": other, "header": b"iq"}]) == gb.Cost(
        50, 48
    )
    with pytest.raises(ValueError):
        gb.Cost(-1)


def test_subdivision(tmp_path):
    """Verify numerical ownership of a windowed transform against a full read."""
    data = np.arange(107, dtype=np.float32)
    expected = np.convolve(data, np.ones(7, np.float32), mode="same")

    def kernel(part):
        lo, hi = part.read_range
        start, end = part.core_range
        assert start % 4 == lo % 4 == 0
        assert part.nbytes <= 96
        return np.convolve(data[lo:hi], np.ones(7, np.float32), mode="same")[
            start - lo : end - lo
        ]

    parts = gb.partition([data], size=128, overlap=3, alignment=4, minimum=4)
    results = list(
        gb.run(
            parts,
            gb.Stage(kernel, executor="thread"),
            workers=2,
            ordered=True,
            budget=gb.Cost(96),
            streaming=True,
            total=1,
            profile_dir=tmp_path,
        )
    )
    np.testing.assert_array_equal(np.concatenate(results), expected)
    job = json.loads((tmp_path / "job.json").read_text())
    assert job["splits"] == len(results) - 1 > 0
    assert job["observed_peak"]["host"] == max(x.nbytes for x in results)


def test_indivisible(tmp_path):
    """Reject an unsplittable halo before calling any user code."""
    source = gb.partition(
        ["x"], size=16, minimum=8, sample_bytes=4, length=lambda _: 16, overlap=1
    )
    with pytest.raises(MemoryError, match="36 host bytes"):
        list(gb.run(source, abs, profile_dir=tmp_path, budget=gb.Cost(32)))
    for policy in (dict(minimum=3), dict(sample_bytes=0)):
        with pytest.raises(ValueError):
            list(gb.partition([], size=8, alignment=2, **policy))


def test_resource(tmp_path):
    """A reused resource is counted once and held separately from scratch."""
    calls = []

    @gb.resource(device="cpu", nbytes=8)
    def taps(ctx):
        calls.append(ctx.device)
        return ctx.asarray([1, 2])

    @gb.stage(resources=(taps,), executor="thread")
    def extract(value, ctx):
        scratch = ctx.workspace(2)
        ctx.xp.multiply(taps(ctx), value, out=scratch)
        return int(scratch.sum())

    with pytest.raises(MemoryError, match="persistent"):
        list(
            gb.run(
                [1],
                extract,
                workers=1,
                profile_dir=tmp_path / "small",
                budget=gb.Cost(7),
            )
        )
    assert not calls
    assert list(
        gb.run(
            range(4),
            extract,
            workers=1,
            ordered=True,
            profile_dir=tmp_path / "fit",
            budget=gb.Cost(16),
        )
    ) == [0, 3, 6, 9]
    assert calls == ["cpu"]
    state = json.loads((tmp_path / "fit/job.json").read_text())
    assert state["retained"] == {"host": 16, "gpu": 0}


def test_pressure(tmp_path, monkeypatch):
    """Shrink an eligible input on a real admission refresh."""
    ticks = iter([0, 2])
    monkeypatch.setattr(
        memory, "time", SimpleNamespace(monotonic=lambda: next(ticks, 2))
    )
    headroom = iter([1000, 16])
    monkeypatch.setattr(memory, "host_available", lambda: next(headroom, 16))
    parts = gb.partition(["a"], length=lambda _: 16, size=16, sample_bytes=4, minimum=4)
    values = gb.run(
        parts,
        gb.Stage(lambda p: p.core_range, executor="thread"),
        interval=1,
        workers=1,
        ordered=True,
        profile_dir=tmp_path,
    )
    assert list(values) == [(0, 4), (4, 8), (8, 12), (12, 16)]


def test_inferred_precision(tmp_path):
    """Reject dynamic widening even if static calls do not expose the dtype."""

    def convert(x):
        return {"signal": x.astype(x.dtype.name.replace("32", "64"))}

    with pytest.raises(TypeError, match="double precision"):
        list(
            gb.run(
                [np.ones(4, np.float32)],
                gb.Stage(convert, executor="thread"),
                profile_dir=tmp_path,
            )
        )


def test_model_replicas(tmp_path):
    """Limit model replicas when only one fits alongside the first input."""

    @gb.resource(nbytes=16)
    def weights(ctx):
        return ctx.asarray([2, 3, 4, 5])

    @gb.stage(resources=(weights,), executor="thread")
    def linear(value, ctx):
        return ctx.xp.dot(weights(ctx), value)

    values = [np.ones(4, np.float32)] * 3
    assert (
        list(
            gb.run(values, linear, budget=gb.Cost(32), workers=4, profile_dir=tmp_path)
        )
        == [14] * 3
    )
    state = json.loads((tmp_path / "job.json").read_text())
    assert state["stages"][0]["limit"] == 1
    assert state["retained"]["host"] == 16
