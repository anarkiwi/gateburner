"""Workload-driven queue selection."""

import json
import numpy as np
import pytest
import gateburner as gb
from gateburner.backend import resolve_device


def test_curve():
    """Use replicated samples, a linear crossing, and clamped endpoints."""
    choose = gb.Placement(len, [(2, 2, 3), (2, 100, 3), (2, 2, 3), (6, 6, 5)])
    assert [choose(range(n)) for n in [0, 3, 4, 5, 100]] == [
        "cpu",
        "cpu",
        "cpu",
        "cuda",
        "cuda",
    ]
    for samples in [[], [(1, -1, 2)]]:
        with pytest.raises(ValueError):
            gb.Placement(len, samples)
    with pytest.raises(ValueError):
        gb.Placement(lambda _: -1, [(2, 2, 2)])(1)


@gb.stage(device="auto", executor="thread")
def upload(value, ctx):
    """Leave the payload resident."""
    return ctx.asarray(value)


@gb.stage(device="auto", executor="thread")
def measure(array, ctx):
    """Reduce on the selected path."""
    return ctx.device, int(ctx.host(array.sum()))


def test_cpu_budget(tmp_path):
    """Allow auto fallback on a CPU-only budget."""
    assert list(
        gb.run([[1, 2]], upload, measure, budget=gb.Cost(1024), profile_dir=tmp_path)
    ) == [("cpu", 3)]


@pytest.mark.skipif(resolve_device("auto") != "cuda", reason="CUDA required")
def test_routes(tmp_path):
    """Select a whole resident chain per original input descriptor."""
    values = [np.ones(n, np.float32) for n in (2, 8, 1, 16)]
    placement = gb.Placement(len, [(1, 1, 2), (8, 6, 3)])
    results = list(
        gb.run(
            values,
            upload,
            measure,
            placement=placement,
            ordered=True,
            profile_dir=tmp_path,
        )
    )
    assert results == [("cpu", 2), ("cuda", 8), ("cpu", 1), ("cuda", 16)]
    assert [
        r["completed"]
        for r in json.loads((tmp_path / "job.json").read_text())["stages"]
    ] == [2] * 4
    with pytest.raises(ValueError, match="placement"):
        list(
            gb.run(
                values, upload, placement=lambda _: "bad", profile_dir=tmp_path / "bad"
            )
        )
    with pytest.raises(ValueError, match="affinity"):
        list(
            gb.run(
                values,
                gb.Stage(abs, device="auto", affinity=len),
                placement=placement,
                profile_dir=tmp_path / "key",
            )
        )
    assert list(
        gb.run(
            values,
            upload,
            measure,
            workers=3,
            control=gb.Control(cuda=1),
            placement=placement,
            ordered=True,
            profile_dir=tmp_path / "protected",
        )
    ) == [("cpu", len(v)) for v in values]
