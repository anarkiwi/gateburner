"""End-to-end bounded execution and range ownership."""

from concurrent.futures.process import BrokenProcessPool
import json
import os
import sys
from pathlib import Path
from threading import Event, Lock, Thread
from unittest.mock import MagicMock

import numpy as np
import pytest

import gateburner as gb
from gateburner import pipeline
from gateburner.__main__ import main


@gb.stage(executor="thread", concurrency=1)
def products(value, ctx):
    """Generate nested protocol 5 inputs."""
    return {
        "data": ctx.asarray([value, value + 1]),
        "empty": np.empty(0, dtype=np.float32),
    }


@gb.stage(shared=True)
def judge(item):
    """Score a privately mapped plane."""
    assert not item["empty"].size
    item["data"] += 1
    return item["data"].sum()


def test_stages(tmp_path, monkeypatch, capsys):
    """Compare mixed-stage output and inspect the final job."""
    results = gb.run(
        range(5),
        products,
        judge,
        profile_dir=tmp_path,
        workers=2,
        label=str,
        ordered=True,
        budget=gb.Cost(2),
        estimate=lambda _: gb.Cost(1),
    )
    assert list(results) == [3, 5, 7, 9, 11]
    state = json.loads((tmp_path / "job.json").read_text())
    assert state["reserved"]["host"] == 0
    assert [r["completed"] for r in state["stages"]] == [5, 5]
    for command in ("status", "workers", "explain", "memory"):
        monkeypatch.setattr(sys, "argv", ["gb", command, str(tmp_path)])
        main()
    assert "judge" in capsys.readouterr().out


def test_budget(tmp_path):
    """Reject impossible requests before invoking a worker."""
    with pytest.raises(MemoryError, match="gpu bytes"):
        list(
            gb.run(
                [1],
                abs,
                budget=gb.Cost(1, 1),
                estimate=lambda _: gb.Cost(0, 2),
                profile_dir=tmp_path,
            )
        )
    assert json.loads((tmp_path / "job.json").read_text())["status"] == "failed"


def test_window(tmp_path):
    """Bound input demand and release on early cancellation."""
    source = iter(range(50))
    results = gb.run(
        source,
        gb.Stage(abs, executor="thread"),
        window=2,
        workers=1,
        profile_dir=tmp_path,
    )
    assert next(results) == 0
    assert next(source) == 2
    results.close()
    assert json.loads((tmp_path / "job.json").read_text())["status"] == "cancelled"


def test_parts():
    """Align halos, clip tails and assign each anchor once."""
    parts = list(gb.partition([13, 0, 7], length=int, size=4, overlap=1, alignment=2))
    assert [p.source for p in parts] == [13, 7, 13, 7, 13, 13]
    assert parts[2].read_range == (2, 10)
    assert parts[-1].read_range == (10, 13)
    assert all(sum(p.owns(i) for p in parts if p.source == 13) == 1 for i in range(13))
    with pytest.raises(ValueError):
        list(gb.partition([], size=3, alignment=2))
    with pytest.raises(ValueError):
        list(gb.partition([-1], length=int, size=1))


@pytest.mark.parametrize(
    "policy", [dict(device="bad"), dict(executor="bad"), dict(concurrency=0)]
)
def test_invalid(policy):
    """Reject unsupported execution modes."""
    with pytest.raises(ValueError):
        gb.Stage(abs, **policy)


def test_stream(tmp_path):
    """An idle next read cannot delay delivery of a completed observation."""
    import threading  # pylint: disable=import-outside-toplevel

    release = threading.Event()

    def source():
        yield -1
        assert release.wait(5)
        yield -2

    values = gb.run(
        source(),
        gb.Stage(abs, executor="thread"),
        workers=1,
        streaming=True,
        profile_dir=tmp_path,
    )
    assert next(values) == 1
    release.set()
    assert list(values) == [2]


def test_buffer_reuse(tmp_path):
    """A producer may overwrite its scratch on the next call."""
    plane = np.empty(2, dtype=np.int16)

    def prepare(value):
        plane.fill(value)
        return {"data": plane, "empty": plane[:0]}

    stage = gb.Stage(prepare, executor="thread", concurrency=1)
    results = gb.run(
        range(10), stage, judge, workers=2, ordered=True, profile_dir=tmp_path
    )
    assert list(results) == list(range(2, 22, 2))


@gb.stage(device="auto")
def spectrum(values, ctx):
    """Reduce on the selected device."""
    return ctx.device, ctx.host(ctx.fft.power(values))


def test_accelerator(tmp_path):
    """Exercise a real CUDA context if present, and CPU fallback elsewhere."""
    values = np.arange(16, dtype=np.float32)
    [(device, power)] = gb.run([values], spectrum, workers=1, profile_dir=tmp_path)
    assert device == gb.Context().device
    if device == "cuda":
        state = json.loads((tmp_path / "cuda/status.json").read_text(encoding="utf8"))
        metrics = next(iter(state["workers"].values()))["cuda"]
        assert metrics["uploaded"] == values.nbytes
        assert metrics["downloaded"] == power.nbytes
        assert metrics["pool_reserved"] >= metrics["pool_live"]
    assert power.dtype == np.float32
    np.testing.assert_allclose(power, abs(np.fft.rfft(values)) ** 2, rtol=2e-6)


def test_nested(tmp_path):
    """A pipeline worker cannot create a second scheduler."""

    def nested(value):
        return list(gb.run([value], abs))

    with pytest.raises(ValueError, match="nested scheduler"):
        list(gb.run([1], gb.Stage(nested, executor="thread"), profile_dir=tmp_path))


def test_weighted_completion(tmp_path, monkeypatch):
    """The second item can complete before the first is deliverable."""

    released = Event()
    meter = MagicMock()
    meter.update.side_effect = lambda _: released.set()
    monkeypatch.setattr("gateburner.pipeline.tqdm", meter)

    @gb.stage(executor="thread", strict=False)
    def work(value):
        if value == 1:
            assert released.wait(5)
        return value

    meter.return_value.__enter__.return_value = meter
    results = gb.run(
        [1, 4],
        work,
        workers=2,
        weight=int,
        unit="sample",
        ordered=True,
        profile_dir=tmp_path,
    )
    assert list(results) == [1, 4]
    assert [call.args[0] for call in meter.update.call_args_list] == [4, 1]
    assert meter.call_args.kwargs == dict(total=None, disable=False, unit="sample")


def test_weighted_split(tmp_path, monkeypatch):
    """Only owned units contribute after subdivision."""

    meter = MagicMock(total=8)
    meter.return_value.__enter__.return_value = meter
    monkeypatch.setattr("gateburner.pipeline.tqdm", meter)
    parts = gb.partition([8], length=int, size=8, minimum=1)

    def width(part):
        return part.core_range[1] - part.core_range[0]

    results = gb.run(
        parts,
        gb.Stage(width, executor="thread"),
        workers=1,
        weight=width,
        total=8,
        estimate=lambda p: gb.Cost(width(p)),
        budget=gb.Cost(2),
        profile_dir=tmp_path,
    )
    assert list(results) == [2] * 4
    assert meter.total == sum(call.args[0] for call in meter.update.call_args_list) == 8


def test_scope(tmp_path):
    """Reused worker threads clear their context on return and exception."""

    @gb.stage(executor="thread")
    def inspect_worker(value, ctx):
        assert gb.in_stage() and gb.current_context() is ctx
        if value < 0:
            raise ValueError("bad input")
        return ctx.device

    assert gb.current_context() is None and not gb.in_stage()
    with gb.Session(1, profile_dir=tmp_path) as session:
        assert list(gb.run([1], inspect_worker, session=session)) == ["cpu"]
        with pytest.raises(ValueError, match="bad input"):
            list(gb.run([-1], inspect_worker, session=session))
        pool = session.pool("thread")
        assert pool.submit(gb.current_context).result() is None
        assert not pool.submit(gb.in_stage).result()


def test_prefetch(tmp_path):
    """A suspended caller does not idle the pool or exceed its width."""
    started = [Event() for _ in range(6)]
    lock = Lock()

    @gb.stage(executor="thread")
    def work(index):
        assert lock.acquire(blocking=False)  # pylint: disable=R1732
        started[index].set()
        lock.release()
        return index

    results = gb.run(range(6), work, workers=1, profile_dir=tmp_path)
    assert next(results) == 0
    assert started[1].wait(5)
    assert list(results) == [1, 2, 3, 4, 5]


def test_prefetch_bounds(tmp_path):
    """Only a pool that enforces its own width may hold queued work."""

    def depth(*stages, workers=2, **options):
        name = tmp_path / str(len(list(tmp_path.iterdir())))
        surplus = {}
        original = pipeline.Pipeline.ahead

        def record(job, kind):
            surplus[kind] = original(job, kind)
            return surplus[kind]

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(pipeline.Pipeline, "ahead", record)
            assert sorted(
                gb.run([1, 2], *stages, workers=workers, profile_dir=name, **options)
            ) == [1, 2]
        return surplus

    def thread(**options):
        return gb.Stage(abs, executor="thread", **options)

    assert depth(thread()) == {"thread": 2}
    assert depth(thread(), thread(concurrency=1)) == {"thread": 0}
    assert depth(thread(), abs) == {"thread": 0, "process": 0}
    assert depth(thread(affinity=int)) == {"thread": 0}
    assert depth(thread(), control=gb.Control()) == {"thread": 0}


def test_cancel_prefetched(tmp_path, monkeypatch):
    """Closing the iterator drops submissions that have not started."""
    seen = []
    release = Event()
    running = {1: Event(), 2: Event()}
    submitted = []
    submit = pipeline.ThreadPoolExecutor.submit

    def record(pool, *args, **kwargs):
        submitted.append(submit(pool, *args, **kwargs))
        return submitted[-1]

    monkeypatch.setattr(pipeline.ThreadPoolExecutor, "submit", record)

    @gb.stage(executor="thread")
    def work(index):
        seen.append(index)
        if index:
            running[index].set()
            assert release.wait(5)
        return index

    results = gb.run(range(9), work, workers=2, profile_dir=tmp_path)
    assert next(results) == 0
    assert all(started.wait(5) for started in running.values())
    closer = Thread(target=results.close)
    closer.start()
    while not any(f.cancelled() for f in submitted):
        assert closer.is_alive()
    release.set()
    closer.join(5)
    assert sorted(seen) == [0, 1, 2]


def test_lost_profile(tmp_path):
    """Diagnostics can disappear without discarding results."""
    directory = tmp_path / "profile"
    results = gb.run(
        range(20),
        gb.Stage(abs, executor="thread"),
        workers=1,
        interval=1e-3,
        ordered=True,
        profile_dir=directory,
    )
    received = [next(results)]
    directory.rename(tmp_path / "moved")
    with pytest.warns(RuntimeWarning, match="cannot write profile"):
        received.extend(results)
    assert received == list(range(20))


def total(samples):
    """Fail on a negative first sample and widen or exit on request."""
    if samples[0] == -1:
        raise ValueError("bad recording")
    if samples[0] == -2:
        return samples.astype(np.dtype(samples.dtype.name.replace("32", "64")))
    if samples[0] == -3:
        os._exit(1)
    return int(samples.sum())


def substitute(samples, error):
    """Report the original input alongside its failure."""
    return samples.size, str(error)


@pytest.mark.parametrize("length", [4, 1 << 16])
def test_recovery(tmp_path, length):
    """Replace one failure but never absorb a violation or a dead worker."""
    stage = gb.Stage(total, on_error=substitute)
    good, bad, wide, dead = (
        np.full(length, value, np.float32) for value in (1, -1, -2, -3)
    )
    results = gb.run(
        [good, bad, good], stage, workers=1, ordered=True, profile_dir=tmp_path / "ok"
    )
    assert list(results) == [length, (length, "bad recording"), length]
    state = json.loads((tmp_path / "ok/job.json").read_text())
    assert state["stages"][0]["errors"] == 1
    assert state["stages"][0]["completed"] == 3
    with pytest.raises(gb.PolicyViolation, match="double precision"):
        list(gb.run([wide], stage, workers=1, profile_dir=tmp_path / "wide"))
    with pytest.raises(BrokenProcessPool):
        list(gb.run([dead], stage, workers=1, profile_dir=tmp_path / "dead"))


def mapped(samples):
    """Detect a shared mapping and prove that writes stay private."""
    samples = samples["iq"]
    samples += 1
    return "memfd:gateburner" in Path("/proc/self/maps").read_text(encoding="utf8")


def test_automatic_sharing(tmp_path):
    """Map only arrays that exceed a pipe, unless sharing is refused."""
    large = np.zeros(1 << 16, np.float32)
    small = large[:16]

    def shared(value, **policy):
        name = tmp_path / str(len(list(tmp_path.iterdir())))
        stage = gb.Stage(mapped, **policy)
        return next(iter(list(gb.run([value], stage, workers=1, profile_dir=name))))

    assert shared({"iq": large})
    assert not shared({"iq": small}) and not shared({"iq": large}, shared=False)
    assert not large.any()


def allocate(size):
    """Touch and release a temporary."""
    return int(np.ones(size, np.uint8)[-1])


def test_task_peaks(tmp_path, monkeypatch):
    """A later task reports its own peak, not the worker's lifetime maximum."""
    peaks = []
    observe = pipeline.Admission.observe

    def record(self, kind, worker, held, peak, size):  # pylint: disable=R0913
        peaks.append(peak.host)
        observe(self, kind, worker, held, peak, size)

    monkeypatch.setattr(pipeline.Admission, "observe", record)
    sizes = [64 << 20, 1, 64 << 20]
    list(gb.run(sizes, allocate, workers=1, ordered=True, profile_dir=tmp_path))
    assert min(peaks[0], peaks[2]) > 48 << 20
    assert peaks[1] < 8 << 20
