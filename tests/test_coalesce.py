"""Batches merged between stages, and what releases, limits and divides them."""

from contextlib import closing
import json
from operator import itemgetter
import os
import sys
import threading

import numpy as np
import pytest

import gateburner as gb
from gateburner.__main__ import main
from gateburner.pipeline import _default_window
from gateburner.transport import Arena


def stage(fn, limit=1 << 20, **options):
    """A coalescing thread stage, with policy and stage options separated by name."""
    names = ("key", "nbytes", "max_items", "max_wait", "requests", "combine")
    policy = {name: options.pop(name) for name in names if name in options}
    options.setdefault("executor", "thread")
    return gb.Stage(fn, coalesce=gb.Coalesce(limit, **policy), **options)


def counters(path, name=None):
    """The final snapshot of the only coalescing stage, or of a named one."""
    job = json.loads((path / "job.json").read_text(encoding="utf8"))
    return next(
        row["coalesce"]
        for row in job["stages"]
        if "coalesce" in row and name in (None, row["name"])
    )


def test_groups_and_limits(tmp_path):
    """Batches hold one group, respect both ceilings and return results to their items."""
    batches = []

    def double(values):
        batches.append(values)
        return [2 * n for n in values]

    merged = stage(
        double, 60, key=lambda n: n % 3, nbytes=lambda n: n, max_items=4, max_wait=5
    )
    numbers = [*range(1, 40), 100]
    got = list(gb.run(numbers, merged, window=40, ordered=True, profile_dir=tmp_path))
    assert got == [2 * n for n in numbers]
    assert sorted(n for batch in batches for n in batch) == numbers
    assert [100] in batches
    for batch in batches:
        assert len({n % 3 for n in batch}) == 1
        assert len(batch) <= 4 and (sum(batch) <= 60 or len(batch) == 1)
    seen = counters(tmp_path)
    assert seen["batches"] == len(batches) and seen["requests"] == 40
    assert seen["flushes"]["full"] >= 6 and seen["flushes"]["end"] <= 3


def test_late_batch_leaves(tmp_path):
    """A partial batch is released while the input is still open."""
    feed = gb.Inbox(4)
    assert feed.offer(3) and feed.offer(4)
    merged = stage(lambda values: [-n for n in values], max_wait=0.05)
    with closing(gb.run(feed, merged, window=8, profile_dir=tmp_path)) as results:
        assert {next(results), next(results)} == {-3, -4}
        assert not feed.state()["closed"]
        feed.close()
        assert not list(results)
    seen = counters(tmp_path)
    assert set(seen["flushes"]) == {"wait"} and seen["max_wait_s"] >= 0.05


@pytest.mark.parametrize("ordered", [False, True])
def test_narrow_window(tmp_path, ordered):
    """Nothing can join a batch at window one, so nothing waits for company."""
    merged = stage(lambda values: [n + 1 for n in values], max_wait=3600)
    after = gb.Stage(abs, executor="thread")
    got = gb.run(
        range(5), after, merged, after, window=1, ordered=ordered, profile_dir=tmp_path
    )
    assert list(got) == [1, 2, 3, 4, 5]
    flushes = counters(tmp_path)["flushes"]
    assert flushes["idle"] >= 4 and flushes["idle"] + flushes.get("end", 0) == 5


def test_consecutive_merges(tmp_path):
    """Two coalescing stages release each other when both hold everything in flight."""
    first = stage(lambda values: [n + 1 for n in values], max_wait=3600, max_items=8)
    second = stage(lambda values: [n * 2 for n in values], max_wait=3600, max_items=5)
    got = gb.run(range(23), first, second, window=6, profile_dir=tmp_path)
    assert sorted(got) == [2 * (n + 1) for n in range(23)]


def test_order_and_keys(tmp_path):
    """A group that finishes first keeps its place and its identity."""
    released = threading.Event()

    def work(values):
        if values[0] % 2:
            released.set()
        else:
            assert released.wait(10)
        return [str(n) for n in values]

    merged = stage(work, key=lambda n: n % 2, max_items=3, concurrency=2)
    got = gb.run(
        range(12),
        merged,
        ordered=True,
        workers=2,
        window=12,
        result_key=lambda n: -n,
        profile_dir=tmp_path,
    )
    assert list(got) == [(-n, str(n)) for n in range(12)]


def test_requests_per_item(tmp_path):
    """Items merge their requests with others, keep their state and may have none."""
    sizes = []

    def square(values):
        sizes.append(len(values))
        return [n * n for n in values]

    merged = stage(
        square,
        max_items=8,
        requests=itemgetter("jobs"),
        combine=lambda item, results: {**item, "done": results},
    )
    parents = [{"id": n, "jobs": list(range(n % 4))} for n in range(12)]
    got = list(gb.run(parents, merged, ordered=True, window=12, profile_dir=tmp_path))
    assert [p["id"] for p in got] == list(range(12))
    assert all(p["done"] == [n * n for n in p["jobs"]] for p in got)
    assert sum(sizes) == 18 and max(sizes) > 3
    empty = stage(square, requests=lambda _: ())
    assert list(gb.run([1, 2], empty, profile_dir=tmp_path / "none")) == [[], []]
    assert counters(tmp_path / "none")["batches"] == 0


def test_scatter(tmp_path):
    """Children of several parents share batches and fold back in order."""
    merged = stage(lambda values: [str(n) for n in values], max_items=4)
    groups = gb.scatter(
        [7, 0, 2, 2],
        range,
        merged,
        key=str,
        initial=str,
        combine=lambda text, digit: text + digit,
        profile_dir=tmp_path,
        window=11,
    )
    assert list(groups) == [("7", "0123456"), ("2", "01"), ("2", "01")]
    assert counters(tmp_path)["mean_requests"] > 2


def test_failures(tmp_path):
    """A failing request ends the run, or alone is replaced when a handler is given."""

    def invert(values):
        return [1 / n for n in values]

    numbers = [4, 2, 0, 1, 5, 8, 0, 10]
    with pytest.raises(ZeroDivisionError):
        list(gb.run(numbers, stage(invert), profile_dir=tmp_path / "raise"))
    merged = stage(invert, on_error=lambda n, error: (n, type(error).__name__))
    got = gb.run(numbers, merged, ordered=True, profile_dir=tmp_path / "keep")
    bad = (0, "ZeroDivisionError")
    assert list(got) == [0.25, 0.5, bad, 1, 0.2, 0.125, bad, 0.1]
    job = json.loads((tmp_path / "keep/job.json").read_text(encoding="utf8"))
    assert job["stages"][0]["errors"] == 2
    with pytest.raises(ValueError, match="1 results for 3 requests"):
        list(gb.run([1, 2, 3], stage(lambda _: [0]), profile_dir=tmp_path / "count"))


def test_policy_violations_are_not_divided(tmp_path):
    """Handlers never see a broken precision contract, whatever the batch size."""
    calls = []

    def wide(values):
        calls.append(len(values))
        return [value / 2 for value in values]

    merged = stage(wide, on_error=lambda *_: None)
    with pytest.raises(gb.PolicyViolation):
        list(gb.run([np.arange(n) for n in (1, 2, 3)], merged, profile_dir=tmp_path))
    assert calls == [3]


def test_exhausted_batch(tmp_path):
    """An out-of-memory batch is halved, and later batches respect what fitted."""
    sizes = []

    def bounded(values):
        sizes.append(len(values))
        if len(values) > 3:
            raise MemoryError("device")
        return [n + 1 for n in values]

    merged = stage(
        bounded, 8, nbytes=lambda _: 1, max_wait=5, concurrency=1, key=lambda n: n < 16
    )
    got = gb.run(range(32), merged, ordered=True, window=32, profile_dir=tmp_path)
    assert list(got) == list(range(1, 33))
    assert sizes.count(8) < 4 and sizes[-1] <= 2
    seen = counters(tmp_path)
    assert seen["splits"] >= 3 and seen["ceiling"] == 2 and seen["flushes"]["retry"]
    attempts = []

    def hopeless(values):
        attempts.append(len(values))
        raise MemoryError("device")

    with pytest.raises(MemoryError, match="device"):
        list(gb.run([1], stage(hopeless), profile_dir=tmp_path / "one"))
    assert attempts == [1, 1]


def test_memory_pressure(tmp_path):
    """Declared batch costs bound concurrency, shrink batches and stop impossible ones."""
    active = []
    peaks = []
    lock = threading.Lock()

    def work(values):
        with lock:
            active.append(len(values))
            peaks.append(sum(active))
        threading.Event().wait(0.01)
        with lock:
            active.remove(len(values))
        return values

    def merged(cost):
        return stage(
            work,
            8,
            nbytes=lambda _: 1,
            workspace=lambda values: cost * len(values),
            concurrency=4,
        )

    budget = gb.Cost(host=600)
    options = dict(estimate=lambda _: gb.Cost(), budget=budget, workers=4)
    got = gb.run(
        range(40), merged(99), window=40, profile_dir=tmp_path / "fit", **options
    )
    assert sorted(got) == list(range(40))
    assert max(peaks) <= 6
    assert counters(tmp_path / "fit")["flushes"]["memory"]
    with pytest.raises(MemoryError, match="work needs"):
        list(gb.run([1], merged(700), profile_dir=tmp_path / "never", **options))


def test_reservations_cannot_strand_a_batch(tmp_path):
    """Items that wait for a batch hold the whole budget, yet the batch still runs."""
    merged = stage(lambda values: values, max_wait=3600, nbytes=lambda _: 40)
    got = gb.run(
        range(6),
        merged,
        estimate=lambda _: gb.Cost(host=50),
        budget=gb.Cost(host=100),
        window=6,
        profile_dir=tmp_path,
    )
    assert sorted(got) == list(range(6))


def test_cancellation(tmp_path):
    """Closing the iterator or cancelling the controller abandons waiting requests."""
    merged = stage(lambda values: values, max_wait=3600, max_items=2)
    feed = gb.Inbox(4)
    for n in range(3):
        assert feed.offer(n)
    results = gb.run(feed, merged, window=8, profile_dir=tmp_path / "close")
    next(results)
    results.close()
    job = json.loads((tmp_path / "close/job.json").read_text(encoding="utf8"))
    assert job["status"] == "cancelled"
    control = gb.Control()
    feed = gb.Inbox(4)
    assert feed.offer(1)
    timer = threading.Timer(0.2, control.cancel)
    timer.start()
    with pytest.raises(BaseException, match="cancelled"):
        next(gb.run(feed, merged, control=control, profile_dir=tmp_path / "control"))
    timer.join()


def prepare(seed):
    """Emit a varying number of arrays, some larger than a pipe."""
    if seed < 0:
        os._exit(3)
    return {
        "seed": seed,
        "waves": [np.full(9000 + 500 * n, seed + n, "complex64") for n in range(seed)],
    }


def finish(item):
    """Summarise in another process and prove its mapping is private."""
    totals = [float(wave.real.sum()) for wave in item["waves"]]
    for wave in item["waves"]:
        wave[:] = 0
    return item["seed"], totals


@pytest.mark.parametrize("device", ["cpu", "torch", "cuda", "cupy"])
def test_processes_around_a_batch(tmp_path, device):
    """Host processes exchange arrays with a padded transform stage."""
    backend = "array" if device in ("cpu", "cupy") else "torch"
    pytest.importorskip(
        {"cuda": "torch"}.get(device, device) if device != "cpu" else "numpy"
    )
    target = "cpu" if device in ("cpu", "torch") else "cuda"
    if target == "cuda":
        try:
            gb.Stage(abs, device="cuda", backend=backend)
            context = gb.TensorContext if backend == "torch" else gb.Context
            context("cuda")
        except RuntimeError:
            pytest.skip("CUDA required")
    sizes = gb.Sizes.octaves(8192, 16384)

    def halve(waves, ctx):
        plane = ctx.collate(waves, sizes)
        bins = ctx.fft.transform("fft", plane)
        return ctx.split(ctx.fft.transform("ifft", bins) * 0.5, [len(w) for w in waves])

    merged = gb.Stage(
        halve,
        device=target,
        backend=backend,
        executor="thread" if target == "cpu" else "auto",
        context=True,
        coalesce=gb.Coalesce(
            1 << 20,
            key=sizes.key,
            nbytes=sizes.nbytes,
            requests=itemgetter("waves"),
            combine=lambda item, waves: {**item, "waves": waves},
        ),
    )
    before = len(Arena.live)
    got = dict(
        gb.run(range(8), prepare, merged, finish, workers=2, profile_dir=tmp_path)
    )
    for seed in range(8):
        want = [(seed + n) * (9000 + 500 * n) / 2 for n in range(seed)]
        np.testing.assert_allclose(got[seed], want, rtol=1e-5)
    assert len(Arena.live) <= before
    assert counters(tmp_path)["mean_requests"] > 1


def total(waves):
    """A coalescing stage that itself runs in a process."""
    return [wave * 2 for wave in waves]


def test_process_batches(tmp_path):
    """Large batches cross to a worker process and back."""
    merged = stage(total, 1 << 22, executor="process", max_items=3)
    waves = [np.full(20000, n, "float32") for n in range(7)]
    got = gb.run(
        waves,
        merged,
        gb.Stage(np.max, executor="thread"),
        ordered=True,
        workers=2,
        profile_dir=tmp_path,
    )
    assert [int(n) for n in got] == [0, 2, 4, 6, 8, 10, 12]


def test_lost_worker(tmp_path):
    """A worker that dies while holding an arena ends the run."""
    merged = stage(lambda items: items)
    with pytest.raises(gb.pipeline.BrokenExecutor):
        list(gb.run([1, -1], prepare, merged, workers=1, profile_dir=tmp_path))


def test_mixed_routes(tmp_path):
    """Requests bound for different next stages never share a batch."""
    merged = stage(lambda values: values, 64, nbytes=lambda _: 1)
    got = gb.run(
        range(6),
        merged,
        gb.Stage(abs, device="auto", executor="thread"),
        placement=lambda n: "cpu" if n % 2 else "cuda",
        budget=gb.Cost(host=1 << 30),
        profile_dir=tmp_path,
    )
    assert sorted(got) == list(range(6))


def test_diagnostics(tmp_path, monkeypatch, capsys):
    """The command line shows fill, flush reasons and advice for thin batches."""
    merged = stage(lambda values: values, 100, nbytes=lambda _: 1)
    list(gb.run(range(4), merged, window=1, profile_dir=tmp_path))
    monkeypatch.setattr(sys, "argv", ["gateburner", "status", str(tmp_path)])
    main()
    text = capsys.readouterr().out
    assert "mean fill 1.0%" in text and "idle=" in text and "Poorly" not in text
    monkeypatch.setattr(sys, "argv", ["gateburner", "explain", str(tmp_path)])
    main()
    assert "raise window" in capsys.readouterr().out


def test_invalid_policy():
    """Reject limits and combinations that cannot work."""
    for options in (
        dict(limit=0),
        dict(limit=1, max_items=0),
        dict(limit=1, max_wait=-1),
        dict(limit=1, max_wait=float("nan")),
        dict(limit=1, combine=max),
    ):
        with pytest.raises(ValueError):
            gb.Coalesce(**options)
    policy = gb.Coalesce(1, max_items=16)
    for options in (dict(affinity=abs), dict(timeout=1.0)):
        with pytest.raises(ValueError, match="coalesce"):
            gb.Stage(abs, coalesce=policy, **options)
    with pytest.raises(ValueError, match="coalesce"):
        gb.Stage(abs, coalesce=8)
    assert _default_window([gb.Stage(abs, coalesce=policy)], 2) == 4 + 48
    assert _default_window([abs], 2) == 4


def test_session(tmp_path):
    """Sequential runs reuse one pool and start with empty groups."""
    merged = stage(lambda values: [n * 3 for n in values], max_items=4)
    with gb.Session(workers=2, profile_dir=tmp_path) as session:
        for size in (9, 5):
            path = tmp_path / str(size)
            got = gb.run(
                range(size), merged, session=session, ordered=True, profile_dir=path
            )
            assert list(got) == [3 * n for n in range(size)]
            assert counters(path)["requests"] == size
        assert len(session.profiles) == 1
