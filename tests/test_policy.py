"""Exercise stage boundaries and CLI failures without importing application code."""

from functools import partial
from operator import itemgetter
import sys

import numpy as np
import pytest

import gateburner as gb
from gateburner import policy, tensors
from gateburner.__main__ import main


def _helper(value):
    transform = np.fft.rfft
    return transform(value)


def _kernel(value):
    return _helper(value)


def test_runtime():
    """Reject a CPU-only helper before launching workers."""
    with pytest.raises(ValueError, match="CPU FFT"):
        policy.enforce(_kernel, "auto", "single")
    policy.enforce(_kernel, "cpu", "single")
    policy.enforce(abs, "auto", "single")


@pytest.mark.parametrize(
    ("operation", "message"),
    [
        ("np.empty(n)", "implicit double"),
        ("ctx.xp.zeros(n)", "implicit double"),
        ("np.zeros(n, np.float64)", "excess precision"),
        ("np.asarray(data, 'complex128')", "excess precision"),
        ("data.astype('f8')", "excess precision"),
        ("np.array(data,dtype=complex)", "excess precision"),
        ("data.get()", "device transfer"),
        ("cp.asnumpy(data)", "device transfer"),
        ("gb.run(data,abs)", "nested scheduler"),
        ("Pool(2)", "nested scheduler"),
        ("transform(data)", "CPU FFT"),
    ],
)
def test_negative_controls(tmp_path, monkeypatch, operation, message):
    """Discover aliases, transfer escapes, implicit precision and nested pools."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["gateburner", "check", "--static"])
    source = tmp_path / "kernel.py"
    source.write_text(
        "import gateburner as gb\nfrom gateburner import stage as kernel\n"
        "from multiprocessing import Pool\n"
        "import numpy as np\nimport cupy as cp\nfrom scipy.fft import fft as transform\n"
        "@kernel(device='cuda')\ndef bad(data):\n"
        f"    return {operation}\n",
        encoding="utf8",
    )
    with pytest.raises(SystemExit, match=message):
        main()


def test_reference(tmp_path, monkeypatch):
    """Allow explicit reference stages and ignore unrelated utility code."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["gateburner", "check", "--static"])
    (tmp_path / "pyproject.toml").write_text(
        '[tool.gateburner]\ndevice="auto"\nroots=["kernel.py"]', encoding="utf8"
    )
    (tmp_path / "kernel.py").write_text(
        "import gateburner as gb\nimport numpy as np\n"
        "@gb.stage(device='cpu',precision='double')\n"
        "def reference(n): return np.fft.rfft(np.zeros(n))\n"
        "def unrelated(n): return np.ones(n)\n"
        "@gb.stage\ndef good(n): return np.ones(n,np.float32)\n",
        encoding="utf8",
    )
    main()


def test_dsp_placement(monkeypatch):
    """Automatic discovery, explicit CPU selection and missing GPU errors."""
    monkeypatch.setattr(tensors, "_available", lambda _: False)
    assert gb.DSP().backend == "array"
    with pytest.raises(RuntimeError, match="CUDA"):
        gb.DSP("cuda")
    monkeypatch.setattr(tensors, "_available", lambda _: True)
    assert gb.DSP("cpu").context().device == "cpu"
    stage = gb.DSP().stage(abs)
    assert stage.device == "cuda" and stage.backend == "torch"
    assert gb.Stage(abs, dsp=True, device="auto").backend == "torch"
    with pytest.raises(ValueError, match="expected"):
        gb.DSP("typo")


def test_dsp_context():
    """A standalone FFT rejects nonnative data and preserves explicit conversion."""
    ctx = gb.DSP("cpu").context()
    data = np.arange(8, dtype=np.float64)
    with pytest.raises(TypeError, match="float32"):
        ctx.fft.transform("fft", data)
    with pytest.raises(TypeError, match="resident"):
        ctx.fft.transform("fft", data.tolist())
    with pytest.raises(TypeError, match="double precision"):
        ctx.workspace(8, np.complex128)
    with pytest.raises(ValueError, match="single precision"):
        gb.DSP("cpu").stage(abs, precision="double")
    bins = ctx.fft.transform("fft", ctx.asarray(data))
    assert bins.dtype == np.complex64
    np.testing.assert_allclose(bins, np.fft.fft(data), rtol=1e-6)


def test_mixed_dsp(tmp_path):
    """Relax transfer checks while requiring single signal data throughout."""

    def mixed(value, ctx):
        return {"signal": ctx.fft.transform("fft", value), "time": timestamps}

    timestamps = np.array([2**40 + 0.5])
    samples = np.arange(8, dtype=np.float32)
    dsp = gb.DSP("cpu")
    with gb.Session(1, profile_dir=tmp_path) as session:
        kernel = dsp.stage(mixed, executor="thread", strict=False)
        with pytest.raises(TypeError, match="float32"):
            list(gb.run([timestamps], kernel, session=session))
        with pytest.raises(TypeError, match="double precision output"):
            list(gb.run([samples], kernel, session=session))
        selected = dsp.stage(
            mixed, executor="thread", strict=False, signal_output=itemgetter("signal")
        )
        (result,) = gb.run([samples], selected, session=session)
        assert result["time"][0] == timestamps[0]
        assert result["signal"].dtype == np.complex64
        with pytest.raises(ValueError, match="CPU FFT"):
            list(
                gb.run(
                    [samples],
                    dsp.stage(partial(_kernel), strict=False),
                    session=session,
                )
            )


def test_dsp_context_escape(tmp_path):
    """A helper using an unrelated context cannot bypass the stage's FFT rules."""
    reference = gb.Context("cpu", "double")

    def escape(value, _ctx):
        return reference.fft.transform("fft", value)

    stage = gb.DSP("cpu").stage(escape, executor="thread", strict=False)
    with pytest.raises(RuntimeError, match="single precision FFT"):
        list(gb.run([np.ones(8)], stage, profile_dir=tmp_path))
    assert reference.fft.transform("fft", np.ones(8)).dtype == np.complex128


def test_absent_torch(monkeypatch):
    """Only absence of the optional Torch package triggers a CPU fallback."""

    def absent(name):
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(tensors, "import_module", absent)
    tensors._available.cache_clear()  # pylint: disable=protected-access
    try:
        assert gb.DSP().device == "cpu"
        with pytest.raises(RuntimeError, match="CUDA"):
            gb.DSP("cuda")
    finally:
        tensors._available.cache_clear()  # pylint: disable=protected-access
