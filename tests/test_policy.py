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


_DOUBLES = """x.double()
x.cdouble()
x.sum().double().cpu
torch.Tensor.double(x)
xp.astype(x, xp.float64)
xp.astype(x, "float64")
space.zeros(8, dtype=space.complex128)
ctx.xp.float64
array_namespace(x).float64
getattr(torch, "float64")
wide
torch.zeros(8, dtype=torch.float64)
torch.linspace(0, 1, 8, dtype=torch.float64)
torch.sum(x, dtype=torch.float64)
torch.zeros(8, dtype=float)
x.to(torch.float64)
x.to("float64")
x.to(device=x.device, dtype=torch.complex128)
x.to(torch.float64 if flag else torch.float32)
x.astype("<f8")
np.zeros(8, dtype="complex128")
x.type(torch.DoubleTensor)
x.type("torch.cuda.DoubleTensor")
torch.set_default_dtype(torch.float64)
torch.set_default_tensor_type("torch.DoubleTensor")
x.double() == x""".splitlines()
_TRANSFERS = """torch.as_tensor(np.ones(8), device="cuda")
torch.as_tensor(x, device="cuda")
torch.as_tensor(x, None, x.device)
torch.as_tensor(x, dtype=x.dtype, device="cuda")
torch.tensor(x, device=torch.device("cuda"))
torch.asarray(x, device=where)
torch.from_numpy(np.ones(8)).cuda()
torch.from_numpy(x).pin_memory().to("cuda", non_blocking=True)
torch.from_numpy(x).to(where)
x.to(device=where)
x.to(0)
x.reshape(2, 4).T.cuda()
np.concatenate(x).to(where)
cp.asarray(np.ones(8))
cp.array(x)
ctx.xp.asarray(x)""".splitlines()
_SINGLES = """torch.as_tensor(x, dtype=torch.float32, device="cuda")
torch.as_tensor(x, torch.float32, "cuda")
torch.as_tensor(x, dtype=torch.complex64 if flag else torch.float32, device="cuda")
torch.as_tensor(x.astype(np.float32), device="cuda")
torch.tensor([1.0, 2.0], device="cuda")
torch.as_tensor(x)
torch.as_tensor(x, device="cpu")
torch.as_tensor(x, device=host)
torch.from_numpy(x.astype(np.complex64)[2:].reshape(2, 4)).cuda()
torch.from_numpy(x).to("cuda", torch.float32)
torch.from_numpy(x).float().cuda()
x.to(torch.int64)
x.to(x.dtype)
x.type(torch.FloatTensor)
x.astype("f4")
x.astype(d)
x.float()
x.view(2, 4)
cp.asarray(x, np.float32)
cp.asarray([1, 2])
np.asarray(x)
ctx.asarray(x)
torch.complex(x, x)
torch.zeros(8, dtype=torch.float)
torch.set_default_dtype(torch.float32)
x.dtype == np.float64
x.dtype in (torch.float64, torch.complex128)
isinstance(x, np.float64)
{"float64": 1}["float64"]""".splitlines()


def _stage(tmp_path, expression, device="cuda", precision="single"):
    """Findings for one expression in a decorated kernel."""
    source = tmp_path / "kernel.py"
    source.write_text(
        "import cupy as cp\nimport gateburner as gb\nimport numpy as np\nimport torch\n"
        "from array_api_compat import array_namespace\nfrom torch import float64 as wide\n"
        f"@gb.stage(device={device!r}, precision={precision!r})\n"
        "def kernel(x, where, flag, d, ctx):\n"
        "    if flag:\n        xp, host = array_namespace(x), torch.device('cpu')\n"
        "    space = ctx.namespace(x)\n"
        f"    return {expression}\n",
        encoding="utf8",
    )
    return list(policy.stages(source))


@pytest.mark.parametrize("expression", _DOUBLES)
def test_doubles(tmp_path, expression):
    """A double dtype is refused by name, method and string on every namespace."""
    found = _stage(tmp_path, expression)
    assert any("kernel.py:12: excess precision" in issue for issue in found)
    assert not _stage(tmp_path, expression, precision="double")


@pytest.mark.parametrize("expression", _TRANSFERS)
def test_untyped_transfers(tmp_path, expression):
    """A raw move to a device must state the single dtype that arrives."""
    found = _stage(tmp_path, expression)
    assert any("kernel.py:12: untyped device transfer" in issue for issue in found)


@pytest.mark.parametrize("expression", _SINGLES)
def test_single_precision_forms(tmp_path, expression):
    """Typed moves, narrow casts, host arrays and dtype comparisons pass."""
    assert not _stage(tmp_path, expression)


def test_host_namespace(tmp_path):
    """A context's namespace is the host's in a CPU stage."""
    assert not _stage(tmp_path, "ctx.xp.asarray(x)", device="cpu")


def test_module_precision(tmp_path):
    """The module mode applies the same rule in every scope."""
    path = tmp_path / "module.py"
    path.write_text(
        "import torch\ndef load(x):\n    y = torch.as_tensor(x, device='cuda')\n"
        "    return y.double()\n",
        encoding="utf8",
    )
    assert [issue.partition("module.py:")[2] for issue in policy.findings(path)] == [
        "3: untyped device transfer (torch.as_tensor)",
        "4: excess precision (y.double)",
    ]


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


def test_whole_module_dsp_guard(tmp_path):
    """Callbacks and module constants must satisfy the same policy as the entry point."""
    path = tmp_path / "reference.py"
    path.write_text(
        "import numpy as np\n"
        "table = np.empty(12)\n"
        "def reference(x):\n"
        "    from scipy.fft import fft as local\n"
        "    return local(x.astype('f8'))\n"
        "def valid(ctx, x):\n"
        "    return ctx.fft.transform('fft', x.astype(np.complex64))\n"
        "dtype = np.float64\n",
        encoding="utf8",
    )
    issues = list(policy.dsp_violations(path))
    assert len(issues) == 4
    assert "implicit double" in issues[0]
    assert "CPU FFT" in issues[1]
    assert "excess precision" in issues[2] and "excess precision" in issues[3]


def _apply(callback, value):
    return callback(value)


def test_dsp_checks_bound_callbacks():
    """A mapper must validate the DSP work passed through its batch adapter."""
    with pytest.raises(ValueError, match="CPU FFT"):
        policy.enforce(
            partial(_apply, _kernel), "cpu", "single", strict=False, dsp=True
        )


def test_guard_hidden_scipy_dispatch():
    """Even an indirect SciPy transform must enter through a validated context."""
    from scipy import fft  # pylint: disable=import-outside-toplevel

    samples = np.arange(8, dtype=np.float32)
    reference = fft.rfft(samples)
    transform = getattr(fft, "rfft")
    policy_cpu = gb.DSP("cpu")
    ctx = policy_cpu.context()
    with policy_cpu.scope(), policy_cpu.scope():
        with pytest.raises(RuntimeError, match="unrouted CPU FFT"):
            transform(samples)
        np.testing.assert_array_equal(ctx.fft.transform("rfft", samples), reference)
    np.testing.assert_array_equal(transform(samples), reference)


def test_precision_failure_locates_signal():
    """Find an offending output across nested result containers and cycles."""
    from gateburner.memory import footprint  # pylint: disable=import-outside-toplevel

    rows = [{"index": np.arange(2)}]
    rows.append(rows)
    rows.append({"iq": np.ones(2, np.complex128)})
    with pytest.raises(TypeError, match=r"output\[2\]\['iq'\] has dtype complex128"):
        footprint(rows, single=True)


def test_fill_precision(tmp_path):
    """Inferred floating fills need an explicit dtype. Integer indices stay exact."""
    path = tmp_path / "fills.py"
    path.write_text(
        "import numpy as np\nnp.full(8, -np.inf)\nnp.full(8, fill_value=0.5)\n"
        "np.full(8, -1)\nnp.full(8, np.nan, np.float32)\n",
        encoding="utf8",
    )
    assert len(list(policy.dsp_violations(path))) == 2


def test_dsp_draws(tmp_path):
    """Calibration noise must be generated at signal precision."""
    path = tmp_path / "draws.py"
    path.write_text(
        "import numpy as np\nrng = np.random.default_rng(0)\n"
        "rng.uniform()\nrng.standard_normal(8)\nnp.random.normal(size=8)\n"
        "rng.standard_normal(8, dtype=np.float32)\n",
        encoding="utf8",
    )
    assert len(list(policy.dsp_violations(path))) == 3


def test_implicit_arrays_and_reinterpretation(tmp_path):
    """Literal tables and reinterpretation cannot introduce wide signals."""
    path = tmp_path / "tables.py"
    path.write_text(
        "import numpy as np\nnp.array([1., -1.])\n"
        "np.asarray([1j])\nx.view(complex)\nnp.array([1, 2])\n",
        encoding="utf8",
    )
    assert len(list(policy.dsp_violations(path))) == 3


def test_nested_dsp_device():
    """A helper cannot change an active GPU policy to CPU."""
    from gateburner.backend import dsp_scope  # pylint: disable=import-outside-toplevel

    with dsp_scope("cuda"), pytest.raises(RuntimeError, match="cannot change device"):
        with gb.DSP("cpu").scope():
            pass


def test_dynamic_array_namespace(tmp_path):
    """A dynamically selected array namespace remains subject to the signal policy."""
    path = tmp_path / "dynamic.py"
    path.write_text(
        "xp = backend.namespace(x)\nwide = xp.complex128\nxp.zeros(16)\n"
        "xp.zeros(16, dtype=xp.float32)\n",
        encoding="utf8",
    )
    assert len(list(policy.dsp_violations(path))) == 2


def test_precision_blob():
    """Inspect source bytes without importing code or losing original line numbers."""
    source = (
        b"# coding: latin-1\n# caf\xe9\n"
        b"from numpy import zeros as allocate\n"
        b"import torch\n"
        b"raise RuntimeError()\n"
        b"def kernel(x):\n"
        b"    a = allocate(8).astype('f4')\n"
        b"    b = x.astype('f8')\n"
        b"    return torch.as_tensor(a + b, device='cuda')\n"
    )
    found = list(policy.precision_violations(source, "kernel.py"))
    assert [(issue.line, issue.kind) for issue in found] == [
        (7, "implicit double allocation"),
        (8, "excess precision"),
        (9, "untyped device transfer"),
    ]
    assert found[0].operation == "numpy.zeros"
    assert found[2].operation == "torch.as_tensor"


def test_precision_inspection():
    """Comparisons, annotations and placement rules do not introduce wide data."""
    source = """
import numpy as np
from multiprocessing import Pool

def kernel(x: np.float64):
    if x.dtype == np.float64 or isinstance(x, np.float64):
        return np.zeros(8, dtype=np.float32)
    with Pool() as pool:
        return pool.map(np.fft.rfft, x), np.fft.fft(x)
"""
    assert not list(policy.precision_violations(source))


def _fingerprint(source):
    findings = list(policy.precision_violations(source))
    assert len(findings) == 1
    return findings[0].fingerprint


def test_precision_fingerprints():
    """Keep repeated sites countable and distinguish changed operations and scopes."""
    source = "import numpy as np\ndef kernel():\n    return np.ones(8)\n"
    original = _fingerprint(source)
    shifted = "# comment\n" + source.replace("ones(8)", "ones( 8 ), np.ones(8)")
    assert [issue.fingerprint for issue in policy.precision_violations(shifted)] == [
        original,
        original,
    ]
    changed = {
        issue.fingerprint
        for old, new in (("ones", "zeros"), ("8", "16"), ("kernel", "other"))
        for issue in policy.precision_violations(source.replace(old, new))
    }
    assert len(changed) == 3 and original not in changed


def test_precision_syntax_error():
    """Report unparseable sources with their supplied path."""
    with pytest.raises(SyntaxError) as error:
        list(policy.precision_violations("x =", filename="invalid.py"))
    assert error.value.filename == "invalid.py"


def test_explicit_precision_site():
    """One dtype argument produces a single finding tied to the allocation."""
    source = "import numpy as np; np.zeros(8, dtype=np.float64)"
    assert _fingerprint(source) != _fingerprint(source.replace("zeros", "ones"))
