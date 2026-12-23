"""End-to-end bounded execution and range ownership."""

import json
import sys
from threading import Event
from unittest.mock import MagicMock

import numpy as np
import pytest

import gateburner as gb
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
