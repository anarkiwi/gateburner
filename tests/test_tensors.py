"""Optional Torch-only CPU and CUDA deployments."""

import numpy as np
import pytest

import gateburner as gb


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_tensor(device, tmp_path, monkeypatch):
    """Exercise resident transfers and tensor FFTs under the audit."""
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setenv("GATEBURNER_AUDIT", "1")

    @gb.stage(device=device, backend="torch", executor="thread")
    def spectrum(value, ctx):
        assert ctx.xp is torch
        data = ctx.asarray(value)
        buf = ctx.workspace(data.shape, data.dtype)
        buf.copy_(data)
        return ctx.fft.power(buf)

    @gb.stage(device=device, backend="torch", executor="thread")
    def download(value, ctx):
        ctx.synchronize()
        return ctx.host(value)

    data = np.arange(16, dtype=np.float32)
    got = list(gb.run([data], spectrum, download, profile_dir=tmp_path))
    np.testing.assert_allclose(got[0], abs(np.fft.rfft(data)) ** 2, rtol=1e-5)
    ctx = gb.TensorContext(device)
    with ctx.measure():
        with pytest.raises(TypeError, match="double precision"):
            ctx.workspace(4, torch.float64)
        inputs = ctx.asarray([1j, 2j])
        assert inputs.dtype == torch.complex64
        ctx.host(inputs)
        if device == "cuda":
            with pytest.raises(RuntimeError, match="round trip"):
                ctx.asarray(data)
    if device == "cuda":
        assert ctx.uploaded == ctx.downloaded == 16


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_resident_fft(device):
    """Tensor transforms and shifts stay resident through an inverse transform."""
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    ctx = gb.DSP(device).context(tensor=True)
    with pytest.raises(TypeError, match="resident"):
        ctx.fft.transform("fft", np.arange(8, dtype=np.float32))
    with pytest.raises(TypeError, match="float32"):
        ctx.fft.transform("fft", torch.ones(8, dtype=torch.float64, device=device))
    samples = ctx.asarray(np.arange(15).reshape(3, 5))
    bins = ctx.fft.transform("fft", samples, 6, 1, "ortho")
    shifted = ctx.fft.shift(bins, (1,))
    output = ctx.fft.transform(
        "ifft", ctx.fft.shift(shifted, (1,), inverse=True), norm="ortho"
    )
    assert ctx.downloaded == 0
    assert output.device == samples.device
    assert output.dtype == torch.complex64
    np.testing.assert_allclose(
        ctx.host(output),
        np.pad(np.arange(15).reshape(3, 5), ((0, 0), (0, 1))),
        atol=3e-6,
    )


def test_double_defaults(tmp_path):
    """Builtin dtypes and a double default cannot widen a single precision stage."""
    torch = pytest.importorskip("torch")

    @gb.stage(backend="torch", executor="thread")
    def allocate(value):
        return torch.zeros(value).float()

    ctx = gb.TensorContext("cpu")
    with ctx.measure(), pytest.raises(TypeError, match="double precision"):
        ctx.asarray([1.0], dtype=float)
    assert list(gb.run([3], allocate, profile_dir=tmp_path / "single"))
    torch.set_default_dtype(torch.float64)
    try:
        with pytest.raises(TypeError, match="double precision"):
            list(gb.run([3], allocate, profile_dir=tmp_path / "double"))
    finally:
        torch.set_default_dtype(torch.float32)


@pytest.mark.parametrize("narrow", [False, True])
def test_device_inputs(narrow, tmp_path):
    """A CUDA stage takes host doubles for its context to narrow, not device doubles."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    @gb.stage(device="cuda", backend="torch")
    def load(value, ctx):
        return ctx.host(ctx.asarray(value))

    if narrow:
        (got,) = gb.run([np.ones(4)], load, profile_dir=tmp_path)
        assert got.dtype == np.float32
        return
    wide = torch.ones(4, dtype=torch.float64, device="cuda")
    with pytest.raises(TypeError, match="double precision input"):
        list(gb.run([wide], load, profile_dir=tmp_path))


def test_read_only_input():
    """A tensor may safely mutate a copy of a read-only source."""
    pytest.importorskip("torch")

    ctx = gb.TensorContext("cpu", "single")
    samples = np.arange(4, dtype=np.float32)
    samples.flags.writeable = False
    ctx.asarray(samples).zero_()
    assert samples.tolist() == [0, 1, 2, 3]
    assert ctx.asarray(samples[::-1]).tolist() == [3, 2, 1, 0]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_tensor_frames(device):
    """Keep frame views and tapers resident through power computation."""
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    ctx = gb.DSP(device).context(tensor=True)
    data = np.arange(20, dtype=np.float32).reshape(2, 10)
    samples = ctx.asarray(data)
    frames = ctx.frames(samples, 4, 3)
    assert frames.data_ptr() == samples.data_ptr()
    window = ctx.windows.hann(4)
    assert ctx.windows.hann(65536, periodic=False)[1].item() > 0
    power = ctx.fft.power(frames * window)
    assert power.device == samples.device
    assert power.dtype == torch.float32
    assert ctx.downloaded == 0
    expected = np.lib.stride_tricks.sliding_window_view(data, 4, axis=-1)[:, ::3]
    np.testing.assert_allclose(
        ctx.host(power),
        abs(np.fft.rfft(expected * np.hanning(5)[:-1])) ** 2,
        rtol=1e-5,
        atol=1e-6,
    )
    with pytest.raises(ValueError):
        ctx.frames(samples, 11)
