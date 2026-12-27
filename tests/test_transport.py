"""Reuse of shared memory once every process has let go of it."""

import multiprocessing

import numpy as np
import pytest

import gateburner as gb
from gateburner import transport
from gateburner.memory import Admission
from gateburner.transport import Arena, Slabs

SIZE = 1 << 20


@pytest.fixture(name="slabs")
def fresh(monkeypatch):
    """An empty set of slabs."""
    slabs = Slabs()
    for module in ("transport", "memory", "pipeline"):
        monkeypatch.setattr(f"gateburner.{module}.SLABS", slabs)
    yield slabs
    slabs.clear()


def filled(value):
    """An arena's array and its slab."""
    array = Arena(SIZE).array((SIZE // 4,), "float32")
    array[:] = value
    return array, array.base.slab


def reader(shared, pipe):
    """Map a payload, say what it reads, then let go when told."""
    array = shared.load()
    pipe.send(float(array[-1]))
    while pipe.recv() == "read":
        pipe.send(float(array[-1]))
    del array
    pipe.send("gone")
    pipe.recv()


@pytest.mark.parametrize("killed", [False, True])
def test_a_slab_waits_for_its_reader(slabs, killed):
    """Memory a worker still maps is never written again, however the worker ends."""
    array, slab = filled(1)
    shared = transport.pack(array, snapshot=False)
    here, there = multiprocessing.Pipe()
    context = multiprocessing.get_context("spawn")
    worker = context.Process(target=reader, args=(shared, there))
    worker.start()
    assert here.recv() == 1
    del array, shared
    assert list(slabs.free) == [slab] and not slab.idle()
    other, second = filled(2)
    assert second is not slab
    assert slabs.clear() == 0
    here.send("read")
    assert here.recv() == 1
    if killed:
        worker.kill()
        worker.join()
    else:
        here.send("drop")
        assert here.recv() == "gone"
    again, third = filled(3)
    assert third is slab
    assert (other[0], again[0]) == (2, 3)
    if not killed:
        here.send("exit")
        worker.join()


def test_a_view_keeps_its_slab(slabs):
    """Slices, and arrays rebuilt from a payload, hold the memory they read."""
    array, slab = filled(5)
    part = transport.pack(array[10:20000], snapshot=False)
    del array
    held = part.attach()
    files = part.files
    del part
    assert not slabs.free
    onward = transport.pack(held, snapshot=False)
    assert onward.files == files and held[0] == 5
    del held, onward
    assert list(slabs.free) == [slab]


def test_idle_slabs_stay_within_the_most_in_use(slabs):
    """Changing sizes close the oldest idle slabs instead of piling up."""
    for size in range(1, 40):
        held = [Arena(size * SIZE) for _ in range(2)]
        most = sum(arena.slab.size for arena in held)
        del held
        assert sum(slab.size for slab in slabs.free) <= 2 * most
    assert slabs.clear() and not slabs.free


def test_memory_workers_read_is_not_spare(slabs):
    """Slabs held by readers do not push idle ones out."""
    held = [transport.pack(filled(n)[0], snapshot=False) for n in range(3)]
    views = [shared.load() for shared in held]
    del held
    idle = filled(9)[1]
    larger = Arena(4 * SIZE)
    assert idle in slabs.free and len(slabs.free) == 4
    assert [view[0] for view in views] == [0, 1, 2]
    del views, larger


@pytest.mark.parametrize("alone", [False, True])
def test_refused_admission_closes_idle_slabs(slabs, monkeypatch, alone):
    """Idle shared memory never keeps a batch out."""
    monkeypatch.setattr(
        "gateburner.memory.host_available", lambda: 40 if slabs.free else 100
    )
    filled(0)
    memory = Admission(gb.Cost(100), None, 100, 4)
    assert memory.free.host == 40
    assert memory.lease(gb.Cost(80), "batch", alone) and not slabs.free
    memory.release(gb.Cost(80))
    assert not memory.lease(gb.Cost(200), "batch")


@pytest.mark.parametrize("refused", [0, 1])
def test_pages_are_locked_once(slabs, refused):
    """A slab asks the driver once, and unlocks only what the driver locked."""
    asked, unlocked = [], []
    slab = filled(1)[1]
    for _ in range(2):
        slab.pin((lambda *span: asked.append(span) or refused, unlocked.append))
    address = slab.address
    assert asked == [(address, slab.size, 0)]
    assert slabs.clear() == slab.size
    assert unlocked == [address] * (not refused)


def rows(waves, ctx):
    """Send each wave back doubled."""
    return ctx.split(ctx.collate(waves) * 2, len(waves))


def ends(wave):
    """What the last process reads."""
    return float(wave[0]), float(wave[-1])


def test_a_run_reuses_and_then_closes(slabs, monkeypatch, tmp_path):
    """Later batches use earlier memory and none of it outlives the run."""
    made = []

    class Counted(transport.Slab):
        """Record each new sized slab."""

        def __init__(self, size=0):
            super().__init__(size)
            made.extend([size] * bool(size))

    monkeypatch.setattr(transport, "Slab", Counted)
    merged = gb.Stage(
        rows,
        device="cpu",
        executor="thread",
        context=True,
        coalesce=gb.Coalesce(1 << 30, max_items=4),
    )
    waves = (np.full(1 << 16, n, "float32") for n in range(120))
    options = dict(ordered=True, workers=2, window=12, profile_dir=tmp_path)
    got = list(gb.run(waves, merged, ends, **options))
    assert got == [(2 * n, 2 * n) for n in range(120)]
    assert 0 < len(made) < 15
    assert not slabs.free
