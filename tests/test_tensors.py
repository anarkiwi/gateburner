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
