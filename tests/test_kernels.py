"""One-source kernels against their own Python bodies, on both targets."""

import importlib
import os
import subprocess
import sys
from types import ModuleType

import numpy as np
from numba import cuda, prange
import pytest

import gateburner as gb
from gateburner import kernels
from gateburner.backend import resolve_device
from gateburner.errors import PolicyTypeError
from gateburner.kernels import Kernel, fmax, fmin, grid, host, nextafter, source

GAIN = 3.0
TABLE = np.arange(1 << 14, dtype=np.float64)
SMALL = np.arange(8.0)
kernels.share(TABLE)
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]


@source(inline=True)
def _clip(x, low, high):
    return fmin(fmax(x, low), high)


@source
def _double(x):
    return GAIN * _clip(x, -1.0, 1.0)


@source
def _cell(x, out, totals, scale, i):
    acc = 0.0
    for j in range(x.shape[0]):
        out[j, i] = scale * _double(x[j, i])
        acc += out[j, i]
    totals[i] = nextafter(acc, 1e9)


@source
def _small(out, i):
    out[i] = SMALL[i % 8]


@source
def _lookup(out, i):
    out[i] = TABLE[len(TABLE) - 1 - i] + SMALL[i % 8]


@source
def _lone(i):
    return i


@source
def _store(value, out, i):
    out[i] = value


@host(parallel=True)
def _sweep(x, out):
    for i in prange(x.shape[0]):  # pylint: disable=not-an-iterable
        out[i] = _double(x[i])


CELL = Kernel(_cell, wide=("totals",))


def _inputs(count=100):
    return np.linspace(-2, 2, 3 * count, dtype=np.float32).reshape(3, count)


def _solve(ctx, samples, accumulator):
    x = ctx.asarray(samples)
    out = ctx.xp.zeros_like(x)
    totals = ctx.xp.zeros(x.shape[1], accumulator)
    ctx.launch(CELL, x.shape[1], x, out, totals, 2.0)
    return ctx.host(out), ctx.host(totals)


def _launch(samples, ctx):
    return _solve(ctx, samples, ctx.real)[0]


def _allowance(_):
    return gb.thread_allowance()


@pytest.fixture(name="ctx", params=DEVICES)
def context(request):
    """An array context on each target this host has."""
    if request.param == "cuda":
        if not hasattr(cuda, "external_stream"):
            pytest.skip("the simulator has no streams")
        try:
            resolve_device("cuda")
        except RuntimeError as error:
            pytest.skip(str(error))
    return gb.Context(request.param)


def test_launch_matches_the_python_source(ctx):
    """Every item is written once and only in place, past a whole block too."""
    samples = _inputs()
    expected, sums = np.zeros_like(samples), np.zeros(samples.shape[1])
    for i in range(samples.shape[1]):
        _cell.py_func(samples, expected, sums, 2.0, i)
    out, totals = _solve(ctx, samples, np.float64)
    np.testing.assert_allclose(out, expected, rtol=1e-6)
    np.testing.assert_allclose(totals, sums, rtol=1e-6, atol=1e-6)


def test_an_empty_launch_touches_nothing(ctx):
    """No items is not an error, since a filtered batch can be empty."""
    out, totals = _solve(ctx, _inputs(0), np.float64)
    assert out.shape == (3, 0) and totals.shape == (0,)


def test_single_precision_rejects_undeclared_wide_arrays(ctx):
    """The stage check cannot see into a compiled kernel, so its arguments are checked."""
    xp = ctx.xp
    good, wide = xp.zeros((3, 4), xp.float32), xp.zeros((3, 4))
    totals = xp.zeros(4)
    with ctx.measure():
        ctx.launch(CELL, 4, good, good.copy(), totals, 1.0)
        with pytest.raises(PolicyTypeError, match="double"):
            ctx.launch(CELL, 4, wide, good, totals, 1.0)


@pytest.mark.parametrize("precision", ["single", "double"])
def test_float_arguments_take_the_context_precision(ctx, precision):
    """A Python float would otherwise promote single-precision arithmetic."""
    ctx = gb.Context(ctx.device, precision)
    for wide, expected in ((("out",), ctx.real(0.1)), (("out", "value"), 0.1)):
        out = ctx.xp.zeros(1)
        ctx.launch(Kernel(_store, wide=wide), 1, 0.1, out)
        assert ctx.host(out)[0] == float(expected)


def test_launch_rejects_malformed_calls():
    """Argument count, item count, block size and residency are checked before launch."""
    ctx = gb.Context("cpu")
    with pytest.raises(TypeError, match="takes x, out, totals, scale"):
        ctx.launch(CELL, 4, 1.0)
    for count, block in ((-1, 64), (1, 0)):
        with pytest.raises(ValueError):
            ctx.launch(CELL, count, block=block)
    array = np.zeros((3, 4), np.float32)

    class Foreign:  # pylint: disable=too-few-public-methods
        """An array of some other library."""

        dtype, ndim = np.float32, 2

    with pytest.raises(PolicyTypeError, match="out: expected a resident cpu"):
        ctx.launch(CELL, 4, array, Foreign(), np.zeros(4), 1.0)


@pytest.mark.parametrize("executor", ["process", "thread"])
def test_a_stage_launches_within_its_thread_allowance(executor, tmp_path):
    """Workers run kernels serially, so a pool does not oversubscribe the host."""
    batches = [_inputs(n) for n in (5, 70, 130)]
    stage = gb.Stage(_launch, device="cpu", executor=executor, context=True)
    got = list(
        gb.run(batches, stage, ordered=True, workers=2, profile_dir=tmp_path / "a")
    )
    for samples, out in zip(batches, got):
        np.testing.assert_array_equal(
            out, _solve(gb.Context("cpu"), samples, np.float64)[0]
        )
    counts = gb.Stage(_allowance, executor=executor)
    assert set(gb.run([0], counts, workers=1, profile_dir=tmp_path / "b")) == {1}


def test_native_threads_set_the_allowance(tmp_path):
    """An explicit width reaches kernels as it does BLAS."""
    with gb.ProcessPoolExecutor(1, native_threads=2, profile_dir=tmp_path / "p") as p:
        assert p.submit(_allowance, None).result() == 2
    assert gb.thread_allowance() is None


def test_serial_and_parallel_loops_agree():
    """The thread allowance picks the loop and never the answer."""
    samples = _inputs()
    results = []
    for parallel in (False, True):
        out, totals = np.zeros_like(samples), np.zeros(samples.shape[1])
        CELL.entry("cpu", parallel)(samples, out, totals, 2.0, samples.shape[1])
        results.append((out, totals))
    np.testing.assert_array_equal(results[0][0], results[1][0])
    np.testing.assert_array_equal(results[0][1], results[1][1])


def test_a_hand_written_loop_calls_sources():
    """A source is an ordinary dispatcher to any other compiled function."""
    samples = np.linspace(-2.0, 2.0, 50)
    out = np.zeros(50)
    _sweep(samples, out)
    np.testing.assert_array_equal(out, GAIN * np.clip(samples, -1, 1))


def _load(name, text, **scope):
    """The function ``name`` that ``text`` defines over ``scope``."""
    scope.setdefault("__name__", __name__)
    exec(compile(text, __file__, "exec"), scope)  # pylint: disable=exec-used
    return scope[name]


def _attribute(value):
    module = ModuleType("constants")
    module.K = value
    return _load("f", "def f(x):\n    return constants.K * x\n", constants=module)


def _calling(callee):
    return _load("f", "def f(x):\n    return g(x)\n", g=callee)


def _plus(value):
    return _load("g", "def g(x):\n    return x + K\n", K=value)


def _table(value):
    return _load("f", "def f(i):\n    return T[i]\n", T=value)


@pytest.mark.parametrize(
    "make, first, second",
    [
        (_table, np.arange(4), np.arange(4)[::-1]),
        (_table, (1, 2), (1, 3)),
        (_table, (np.arange(5000),), (np.arange(5000) != 2500,)),
        (_table, (np.zeros(5000),), (np.eye(1, 5000, 2500)[0],)),
        (_attribute, 2.0, 3.0),
        (lambda k: _calling(source(_plus(k))), 1, 2),
        (lambda k: _calling(host(_calling(source(_plus(k))))), 1, 2),
        (lambda k: _calling(kernels.numba.njit(_plus(k))), 1, 2),
    ],
    ids=[
        "array",
        "tuple",
        "dtype",
        "long tuple",
        "module attribute",
        "source",
        "nested",
        "plain njit",
    ],
)
def test_the_cache_key_covers_whatever_is_frozen_in(make, first, second):
    """Numba bakes each of these into machine code without keying its cache on it."""

    def key(value):
        return host(make(value)).py_func.__qualname__

    assert key(first) != key(second)
    assert key(first) == key(first)


def test_the_cache_key_names_the_module():
    """A cached build imports its module, which another loader may have named."""
    text = "def f(x):\n    return x\n"
    keys = {
        host(_load("f", text, __name__=name)).py_func.__qualname__
        for name in (__name__, "loaded_elsewhere")
    }
    assert len(keys) == 2


CALLER = """
import callee_mod
from callee_mod import inner
from gateburner.kernels import host
@host
def outer(x):
    return inner(x) + 1.0
"""
CALLEE = """
from gateburner.kernels import source
K = {k}
@source
def inner(x):
    return {body}
"""


def test_a_disk_cache_follows_an_edit_in_another_module(tmp_path):
    """The defining file is unchanged, so Numba alone would reuse the stale build."""
    (tmp_path / "caller_mod.py").write_text(CALLER)
    script = (
        "from caller_mod import outer\n"
        "print(outer(3.0), sum(outer.stats.cache_hits.values()))"
    )
    env = {**os.environ, "NUMBA_CACHE_DIR": str(tmp_path / "cache")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    seen = []
    for k, body in ((2.0, "K * x"), (2.0, "K * x"), (5.0, "K * x"), (5.0, "K - x")):
        (tmp_path / "callee_mod.py").write_text(CALLEE.format(k=k, body=body))
        command = [sys.executable, "-c", script]
        seen.append(
            subprocess.check_output(command, cwd=tmp_path, env=env, text=True).split()
        )
    assert seen == [["7.0", "0"], ["7.0", "1"], ["16.0", "0"], ["3.0", "0"]]


def _simulate():
    """Run the CPU loop and the CUDA grid on the same arrays."""
    samples = _inputs(16)
    lookup = Kernel(_lookup)
    results = []
    for target in ("cpu", "cuda"):
        out, totals = np.zeros_like(samples), np.zeros(16)
        read = np.zeros(16)
        cell, table = CELL.entry(target), lookup.entry(target)
        if target == "cuda":
            cell, table = cell[2, 8], table[2, 8]
        cell(samples, out, totals, 2.0, 16)
        table(read, 16)
        results.append((out, totals, read))
    for cpu, simulated in zip(*results):
        np.testing.assert_allclose(simulated, cpu, rtol=1e-6)
    assert results[0][2][1] == TABLE[-2] + 1


def test_the_simulator_matches_the_cpu():
    """The grid runs on hosts with no GPU, in a process where Numba simulates one."""
    subprocess.run(
        [sys.executable, "-c", "import test_kernels as t; t._simulate()"],
        env={**os.environ, "NUMBA_ENABLE_CUDASIM": "1"},
        cwd=os.path.dirname(__file__),
        check=True,
        timeout=60,
    )


def test_a_hand_written_grid_calls_sources(ctx):
    """A launch the item loop cannot express still resolves sources to device builds."""
    if ctx.device == "cpu":
        pytest.skip("covers device launches")

    text = (
        "def f(x, out):\n"
        "    i, j = cuda.grid(2)\n"
        "    if i < x.shape[0] and j < x.shape[1]:\n"
        "        out[i, j] = g(x[i, j])\n"
    )
    kernel = grid(_load("f", text, cuda=cuda, g=_double))
    samples = ctx.asarray(_inputs(8))
    out = ctx.xp.zeros_like(samples)
    kernel[(1, 1), (4, 8)](samples, out)
    np.testing.assert_allclose(
        ctx.host(out), GAIN * np.clip(_inputs(8), -1, 1), rtol=1e-6
    )


def test_tables_reach_the_device(ctx):
    """A small table is constant data; one past the cap needs a target that captures it."""
    external = ctx.device == "cpu" or cuda.implementation != "Built-in"
    for body, expected in (
        (_small, SMALL[np.arange(100) % 8]),
        (_lookup, TABLE[::-1][:100] + SMALL[np.arange(100) % 8]),
    ):
        if body is _lookup and not external:
            continue
        out = ctx.xp.zeros(100)
        ctx.launch(Kernel(body, wide=("out",)), 100, out)
        np.testing.assert_array_equal(ctx.host(out), expected)


@pytest.mark.cuda
def test_only_a_shared_table_costs_the_disk_cache():
    """Constants stay cacheable, so sharing is the caller's choice."""
    external = cuda.implementation != "Built-in"
    for body, captures in ((_small, False), (_lookup, external)):
        cache = getattr(Kernel(body).entry("cuda"), "_cache")
        assert (type(cache).__name__ == "NullCache") is captures


def test_sources_are_listed_by_module():
    """A project can lint what it registered."""
    found = kernels.sources(__name__)
    assert found[f"{__name__}._cell"] is _cell
    assert _sweep not in found.values()
    assert not kernels.sources("elsewhere")


def test_a_source_is_plain_python_without_numba(monkeypatch):
    """A consumer can keep Numba optional."""
    monkeypatch.setitem(sys.modules, "numba", None)
    spec = importlib.util.find_spec("gateburner.kernels")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    body = _plus(1)
    assert module.source(body) is body
    assert module.source(inline=True)(body) is body
    assert module.host(parallel=True)(body) is body


def test_what_cannot_be_compiled_is_rejected():
    """A closure, a late definition and an unregistered function fail early."""
    offset = 1.0

    def closed(x):
        return x + offset

    with pytest.raises(ValueError, match="closes over"):
        source(closed)
    with pytest.raises(NameError, match="LATER"):
        source(_load("f", "def f(x):\n    return x + LATER\n"))
    for make in (Kernel, kernels.device):
        with pytest.raises(ValueError, match="is not a source"):
            make(closed)
    with pytest.raises(ValueError, match="unknown arguments"):
        Kernel(_cell, wide=("nothing",))
    with pytest.raises(ValueError, match="item index"):
        Kernel(_lone)
    with pytest.raises(ValueError, match="cpu or cuda"):
        CELL.entry("tpu")


def test_tensor_contexts_have_no_kernels():
    """Numba reads array interfaces and not Torch tensors."""
    pytest.importorskip("torch")
    with pytest.raises(TypeError, match="array context"):
        gb.TensorContext("cpu").launch(CELL, 4)
