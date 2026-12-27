"""Runtime controls on indirect operations and intermediate widths."""

import sys
from types import FunctionType, SimpleNamespace

import numpy as np
import pytest
from scipy import fft, signal
import gateburner as gb
from gateburner.backend import Context, resolve_device
from gateburner.memory import footprint
from gateburner.runtime import audit


def invoke(operation, *args):
    """Resolve only at runtime."""
    return operation(*args)


def promote(data):
    """Drop precision before leaving a helper."""
    wide = data + np.float64(1)
    return wide.astype(np.float32)


def duplicate(data):
    """Materialize the same source twice."""
    return data.copy() + data.copy()


def test_detection(monkeypatch):
    """Detect dynamic calls with thread-local hooks and restore prior tools."""
    data = np.ones(8, np.float32)
    monkeypatch.delenv("GATEBURNER_AUDIT", raising=False)
    with audit("cuda", "single"):
        invoke(fft.fft, data)
    monkeypatch.setenv("GATEBURNER_AUDIT", "1")
    hooks = sys.getprofile(), sys.gettrace()
    for op, args in [
        (np.fft.fft, (data,)),
        (fft.fft, (data,)),
        (signal.convolve, (data, data)),
        (np.convolve, (data, data)),
    ]:
        with pytest.raises(RuntimeError, match="CPU transform"):
            with audit("cuda", "single"):
                invoke(op, *args)
        assert hooks == (sys.getprofile(), sys.gettrace())
    with pytest.raises(TypeError, match="wide intermediate"):
        with audit("cpu", "single"):
            promote(data)
    with pytest.raises(RuntimeError, match="repeated array copy"):
        with audit("cpu", "single"):
            duplicate(data)
    with audit("cpu", "double"):
        promote(data)
        invoke(fft.fft, data)


@pytest.mark.skipif(resolve_device("auto") != "cuda", reason="CUDA required")
def test_device(monkeypatch):
    """Accept tracked downloads and reject direct device calls."""
    monkeypatch.setenv("GATEBURNER_AUDIT", "1")
    ctx = Context("cuda")
    data = ctx.asarray([1, 2])
    with audit("cuda", "single"):
        invoke(ctx.host, data)
    for op, args in [(ctx.xp.asnumpy, (data,)), (data.get, ())]:
        with pytest.raises(RuntimeError, match="untracked"):
            with audit("cuda", "single"):
                invoke(op, *args)


def test_torch(monkeypatch):
    """Dispatched tensor operations are checked before returning to user code."""
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("GATEBURNER_AUDIT", "1")
    x = torch.ones(8)
    with pytest.raises(TypeError, match="wide intermediate"):
        with audit("cpu", "single"):
            invoke(torch.Tensor.double, x)
    with pytest.raises(RuntimeError, match="CPU tensor operation"):
        with audit("cuda", "single"):
            invoke(torch.fft.fft, x)


class Resident:
    """The attributes of a CuPy array that the checks read."""

    __module__ = "cupy"
    __cuda_array_interface__ = {}
    nbytes = 64
    dtype = None

    def __init__(self, dtype):
        self.dtype = np.dtype(dtype)

    def astype(self, dtype):
        """Convert as a library call would."""
        return Resident(dtype)


def convert(dtype):
    """The body of a library function."""
    return Resident(dtype)


def test_transient_device_double(monkeypatch):
    """A double that a library function returns is caught before it is narrowed."""
    monkeypatch.setenv("GATEBURNER_AUDIT", "1")
    library = {"__name__": "cupy", "Resident": Resident}
    load = FunctionType(convert.__code__, library)
    with audit("cuda", "single"):
        load("f4")
    with audit("cuda", "double"):
        load("f8").astype("f4")
    with pytest.raises(TypeError, match="wide intermediate float64"):
        with audit("cuda", "single"):
            load("f8").astype("f4")


def test_device_boundaries():
    """Stage payloads and downloads refuse device doubles and leave host metadata."""
    wide = Resident(np.float64)
    assert footprint([np.ones(2), Resident("f4")], resident=True) == gb.Cost(16, 64)
    with pytest.raises(TypeError, match=r"input of single .* input\[0\] has"):
        footprint([wide], resident=True, role="input")
    chosen = gb.Stage(abs, device="cuda", signal_output=lambda _: ())
    assert chosen.payload({"time": np.ones(2)}).host == 16
    with pytest.raises(TypeError, match="double precision output"):
        chosen.payload({"time": wide})
    ctx = Context("cpu")
    ctx.device = "cuda"
    ctx.xp = SimpleNamespace(dtype=np.dtype, asnumpy=lambda x: x)
    assert ctx.host(wide) is wide
    ctx.strict = True
    with pytest.raises(TypeError, match="double precision"):
        ctx.host(wide)
    with pytest.raises(TypeError, match="double precision"):
        ctx.split(np.ones((2, 4)), 2)


def test_pipeline_audit(monkeypatch, tmp_path):
    """Enforce dynamic checks around the submitted callable, including helpers."""
    monkeypatch.setenv("GATEBURNER_AUDIT", "1")
    kernel = gb.Stage(invoke_copy, executor="thread")
    with pytest.raises(RuntimeError, match="repeated array copy"):
        list(gb.run([np.ones(8, np.float32)], kernel, profile_dir=tmp_path))


def invoke_copy(data):
    """Route copies through a helper chosen at execution time."""
    return invoke(duplicate, data)


def test_mixed_audit(monkeypatch):
    """Dynamic placement and precision remain enforced without transfer limits."""
    monkeypatch.setenv("GATEBURNER_AUDIT", "1")
    values = np.arange(4, dtype=np.float32)
    with audit("cuda", "single", strict=False, dsp=True):
        duplicate(values)
    with pytest.raises(RuntimeError, match="CPU transform"):
        with audit("cuda", "single", strict=False, dsp=True):
            invoke(fft.rfft, values)
    with pytest.raises(TypeError, match="wide intermediate"):
        with audit("cpu", "single", strict=False, dsp=True):
            promote(values)
