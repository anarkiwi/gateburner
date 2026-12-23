"""Predictive admission and stage boundary checks."""

from types import SimpleNamespace
import numpy as np
import pytest

import gateburner as gb
from gateburner import workspace as ws
from gateburner.backend import resolve_device


def test_buffers():
    """Check tensor sizes against materialized NumPy results."""
    data = np.arange(11, dtype=np.float32)
    assert (
        ws.windows(11, 3, 2)
        == np.lib.stride_tricks.sliding_window_view(data, 3)[::2].nbytes
    )
    assert not ws.windows(11, 3, materialized=False)
    assert ws.convolution(11, 11) == np.convolve(data, data).nbytes
    assert ws.resample(11, 2, 3) == 8 * 4
    assert ws.broadcast((11, 1), (11,)) == np.outer(data, data).nbytes
    assert ws.fft(11, 2, real=True, power=True, scratch=7) == 2 * 6 * 12 + 7
    assert ws.inference([((2, 4), "float16"), ((2,), "int32")], activations=64) == 88
    with pytest.raises(ValueError):
        ws.fft(11, dtype="float32")
    with pytest.raises(ValueError):
        ws.resample(11, 1, 0)


def test_estimate(tmp_path):
    """Apply a coordinator-local estimate again after subdivision."""

    def size(part):
        return ws.fft(part.nbytes // 4)

    parts = gb.partition([np.ones(8, np.float32)], size=8, minimum=1)
    result = list(
        gb.run(
            parts,
            gb.Stage(str, workspace=size),
            workers=1,
            budget=gb.Cost(48),
            profile_dir=tmp_path,
        )
    )
    assert len(result) == 2
    with pytest.raises(MemoryError, match="99 host"):
        list(
            gb.run(
                [1],
                gb.Stage(abs, workspace=lambda _: gb.Cost(99)),
                budget=gb.Cost(98),
                profile_dir=tmp_path / "reject",
            )
        )


def test_input(tmp_path):
    """Reject device payloads before process serialization."""
    with pytest.raises(TypeError, match="device input"):
        list(
            gb.run(
                [SimpleNamespace(is_cuda=True, nbytes=4)],
                abs,
                estimate=lambda _: gb.Cost(4),
                profile_dir=tmp_path,
            )
        )


@pytest.mark.skipif(resolve_device("auto") != "cuda", reason="CUDA required")
def test_resident(tmp_path):
    """Keep storage across kernels and reject premature downloads."""

    @gb.stage(device="cuda", workspace=lambda _: 128)
    def upload(data, ctx):
        array = ctx.asarray(data)
        return array, array.data.ptr

    @gb.stage(device="cuda")
    def finish(pair, ctx):
        array, ptr = pair
        assert ptr == array.data.ptr
        return ctx.host(array)

    values = [np.arange(4, dtype=np.float32)]
    np.testing.assert_array_equal(
        list(gb.run(values, upload, finish, profile_dir=tmp_path)), values
    )
    with pytest.raises(TypeError, match="between CUDA"):
        list(gb.run(values, upload, finish, upload, profile_dir=tmp_path / "bounce"))
    with pytest.raises(MemoryError, match="144 gpu"):
        list(
            gb.run(
                values,
                upload,
                budget=gb.Cost(1024, 143),
                profile_dir=tmp_path / "limit",
            )
        )


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_frame_storage(dtype):
    """Count actual tapered data, spectrum and power arrays."""
    ctx = gb.Context("cpu", "single" if dtype in ("float32", "complex64") else "double")
    samples = np.arange(11, dtype=dtype)
    tapered = ctx.frames(samples, 5, 2) * ctx.windows.hann(5)
    bins = ctx.fft.transform("fft" if np.iscomplexobj(samples) else "rfft", tapered)
    power = ctx.fft.power(tapered)
    assert (
        ws.frame_power(4, 5, dtype, scratch=3)
        == tapered.nbytes + bins.nbytes + power.nbytes + 3
    )
    with pytest.raises(ValueError):
        ws.frame_power(4, 5, "int32")
