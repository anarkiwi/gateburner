"""Worker device and kernel gate contracts."""

from types import SimpleNamespace
import subprocess
import sys
import numpy as np
import pytest
from gateburner import backend, checks


@pytest.mark.parametrize("precision", ["single", "double"])
@pytest.mark.parametrize("iq", [True, False])
def test_power(precision, iq):
    """Compare batched transforms to an independent double precision reference."""
    ctx = backend.Context("cpu", precision)
    x = np.arange(10).reshape(2, 5)
    if iq:
        x = x + 1j * x
    result = ctx.host(ctx.fft.power(x.tolist()))
    expected = np.fft.fft(x) if iq else np.fft.rfft(x)
    np.testing.assert_allclose(result, abs(expected) ** 2, rtol=2e-6)
    assert result.dtype == (np.float32 if precision == "single" else np.float64)


def test_workspace():
    """Check buffer lifetime and dtype changes."""
    ctx = backend.Context("cpu")
    first = ctx.workspace(3)
    assert first is ctx.workspace((3,))
    assert ctx.workspace(3, name="other") is not first
    assert ctx.workspace(3, np.int32).dtype == np.int32
    assert ctx.asarray([1, 2], np.int16).dtype == np.int16


def test_devices(monkeypatch):
    """Exercise absent, invisible and available GPU discovery."""
    with pytest.raises(ValueError):
        backend.Context("bogus")
    with pytest.raises(ValueError):
        backend.Context("cpu", "half")

    def missing(_name):
        raise ImportError

    monkeypatch.setattr(backend, "import_module", missing)
    assert backend.resolve_device("auto") == "cpu"
    with pytest.raises(RuntimeError):
        backend.resolve_device("cuda")
    runtime = SimpleNamespace(getDeviceCount=lambda: 0)
    monkeypatch.setattr(
        backend,
        "import_module",
        lambda _: SimpleNamespace(cuda=SimpleNamespace(runtime=runtime)),
    )
    with pytest.raises(RuntimeError):
        backend.resolve_device("cuda")
    runtime.getDeviceCount = lambda: 1
    assert backend.resolve_device("auto") == "cuda"


def test_policy(tmp_path, monkeypatch):
    """Detect alias violations and require all subprocess gates to pass."""
    path = tmp_path / "kernel.py"
    path.write_text(
        "import numpy as np\nfrom scipy.fft import rfft as transform\n"
        "x = transform(np.fft.fft(samples).astype(np.complex128))\n",
        encoding="utf8",
    )
    monkeypatch.setattr(sys, "argv", ["checks", str(path)])
    with pytest.raises(SystemExit) as failure:
        checks.main()
    assert len(str(failure.value).splitlines()) == 3
    path.write_text("def kernel(ctx, x): return ctx.fft.power(x)", encoding="utf8")
    calls = []
    monkeypatch.setattr(
        subprocess, "run", lambda args, check, **_opts: calls.append((args, check))
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "checks",
            str(path),
            "--test",
            "test_kernel",
            "--baseline",
            "old.jsonl",
            "--trace",
            str(tmp_path / "trace"),
        ],
    )
    checks.main()
    assert all(check for _, check in calls)
    assert calls[-1][0][:3] == ["pysayme", "churn", "gate"]
    assert "old.jsonl" in [str(part) for part in calls[-2][0]]


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_native_fft(dtype):
    """Native precision is retained even with a different workspace precision."""
    ctx = backend.Context("cpu", "double")
    samples = np.arange(15).reshape(3, 5).astype(dtype)
    bins = ctx.fft.transform("fftn", samples, norm="ortho")
    assert bins.dtype == dtype
    np.testing.assert_allclose(
        bins, np.fft.fftn(samples, norm="ortho"), rtol=1e-6, atol=1e-6
    )
    shifted = ctx.fft.shift(bins, axes=(0,))
    np.testing.assert_array_equal(shifted, np.roll(bins, 1, axis=0))
    np.testing.assert_array_equal(ctx.fft.shift(shifted, (0,), inverse=True), bins)


def test_native_fft_policy():
    """Strict stages reject incompatible samples before the FFT."""
    ctx = backend.Context("cpu", "single")
    with ctx.measure():
        with pytest.raises(TypeError, match="double precision"):
            ctx.fft.transform("fft", np.ones(8))
        with pytest.raises(ValueError, match="unknown transform"):
            ctx.fft.transform("invalid", np.ones(8, dtype=np.float32))


@pytest.mark.parametrize("precision", ["single", "double"])
@pytest.mark.parametrize("periodic", [True, False])
def test_frames(precision, periodic):
    """Strided inputs retain leading axes, overlap and native precision."""
    ctx = backend.Context("cpu", precision)
    samples = ctx.asarray(np.arange(40).reshape(2, 20))[:, ::2]
    frames = ctx.frames(samples, 5, 3)
    assert np.shares_memory(samples, frames)
    np.testing.assert_array_equal(
        frames, np.stack([samples[:, :5], samples[:, 3:8]], axis=1)
    )
    window = ctx.windows.hann(5, periodic)
    assert window.dtype == ctx.real
    reference = np.hanning(6)[:-1] if periodic else np.hanning(5)
    np.testing.assert_allclose(window, reference, atol=np.spacing(ctx.real(1)))
    np.testing.assert_array_equal(ctx.windows.hann(1, periodic), [1])


def test_frame_limits():
    """Reject invalid or implicit input conversions before framing."""
    ctx = backend.Context("cpu")
    with pytest.raises(ValueError):
        ctx.windows.hann(0)
    with pytest.raises(TypeError):
        ctx.frames([1, 2], 1)
    with pytest.raises(ValueError):
        ctx.frames(ctx.asarray([1, 2]), 1, 0)
    with pytest.raises(ValueError):
        ctx.frames(ctx.asarray([1, 2]), 3)
    with pytest.raises(TypeError):
        backend.Context("cpu", dsp=True).frames(np.arange(4), 2)


def test_hann_edges():
    """Small nonzero coefficients survive single-precision evaluation."""
    window = backend.Context("cpu").windows.hann(65536, periodic=False)
    np.testing.assert_array_equal(window, window[::-1])
    np.testing.assert_allclose(window[1], np.sin(np.pi / 65535) ** 2, rtol=1e-6)
