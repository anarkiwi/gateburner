"""Source checks on accelerated kernels and directly reachable local helpers."""

import ast
import inspect
from functools import lru_cache, partial
from pathlib import Path


def _key(node, names):
    if isinstance(node, ast.Name):
        return names.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        return f"{_key(node.value,names)}.{node.attr}"
    if isinstance(node, ast.Constant):
        return str(node.value)
    return ""


def bindings(body, outer):
    """Resolve direct imports and assignments in one scope."""
    names = outer.copy()
    for node in body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                names[alias.asname or root] = alias.name if alias.asname else root
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names[alias.asname or alias.name] = f"{node.module}.{alias.name}"
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names[target.id] = _key(node.value, names)
    return names


_DEFAULTS = {
    "zeros": 1,
    "ones": 1,
    "empty": 1,
    "eye": 3,
    "identity": 1,
    "hanning": 1,
    "hamming": 1,
    "blackman": 1,
    "bartlett": 1,
    "linspace": 5,
    "logspace": 5,
    "geomspace": 4,
}
_WIDE = {
    "float64",
    "complex128",
    "double",
    "cdouble",
    "float",
    "complex",
    "f8",
    "c16",
    "d",
    "D",
    "longdouble",
    "clongdouble",
}


def _violation(call, key, names, device, precision, strict, dsp):
    module, _, op = key.rpartition(".")
    if key in {
        "concurrent.futures.ProcessPoolExecutor",
        "concurrent.futures.ThreadPoolExecutor",
        "multiprocessing.Pool",
        "gateburner.ProcessPoolExecutor",
        "gateburner.ThreadPoolExecutor",
        "gateburner.run",
    }:
        return "nested scheduler"
    if (device != "cpu" or dsp) and module in {
        "numpy.fft",
        "scipy.fft",
        "scipy.fftpack",
    }:
        return "CPU FFT"
    if dsp and module in {"torch.fft", "cupy.fft", "cupyx.scipy.fft"}:
        return "use ctx.fft for DSP transforms"
    if strict and device != "cpu":
        if key == "cupy.asnumpy" or (
            op in {"get", "cpu"} and not call.args and not call.keywords
        ):
            return "untracked device transfer"
    return _precision(call, key, names, module, op) if precision != "double" else None


def _precision(call, key, names, module, op):
    array_module = module in {"numpy", "cupy", "xp"} or module.endswith(".xp")
    slot = _DEFAULTS.get(op) if array_module else None
    if op == "astype" or key in {"numpy.dtype", "cupy.dtype"}:
        slot = 0
    if (
        key in {"numpy.array", "numpy.asarray", "cupy.array", "cupy.asarray"}
        and len(call.args) > 1
    ):
        slot = 1
    dtype = next((kw.value for kw in call.keywords if kw.arg == "dtype"), None)
    if dtype is None and slot is not None and len(call.args) > slot:
        dtype = call.args[slot]
    if dtype is not None and isinstance(dtype, ast.Constant) and dtype.value is None:
        dtype = None
    if slot is not None and dtype is None:
        return "implicit double allocation"
    if _key(dtype, names).split(".")[-1] in _WIDE or (
        (array_module or module == "torch") and op in _WIDE
    ):
        return "excess precision"
    return None


@lru_cache(maxsize=64)
def _source(path, _mtime):
    return ast.parse(path.read_text(encoding="utf8"), filename=str(path))


def _options(node, names):
    for deco in node.decorator_list:
        target = deco.func if isinstance(deco, ast.Call) else deco
        if _key(target, names) == "gateburner.stage":
            return {
                kw.arg: _key(kw.value, names) for kw in getattr(deco, "keywords", ())
            }
    return None


def _helper(fn, names, device, precision, strict, dsp):
    options = _options(fn, names) or {}
    return (
        fn,
        device,
        precision if dsp else options.get("precision", precision),
        strict,
        dsp,
    )


def _scan(path, tree, roots):
    helpers = {fn.name: fn for fn in tree.body if isinstance(fn, ast.FunctionDef)}
    outer = bindings(tree.body, {})
    pending = list(roots)
    seen = set()
    while pending:
        policy = pending.pop()
        fn, *settings = policy
        if policy in seen:
            continue
        seen.add(policy)
        names = bindings(fn.body, outer)
        for node in ast.walk(fn):
            if not isinstance(node, ast.Call):
                continue
            key = _key(node.func, names)
            if key in helpers:
                pending.append(_helper(helpers[key], outer, *settings))
            issue = _violation(node, key, names, *settings)
            if issue:
                yield f"{path}:{node.lineno}: {issue} ({key})"


def stages(path, device="cpu", precision="single"):
    """Inspect only decorated stages and their local helper calls."""
    tree = _source(path, path.stat().st_mtime_ns)
    names = bindings(tree.body, {})
    roots = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            opts = _options(node, names)
            if opts is not None:
                roots.append(
                    (
                        node,
                        opts.get("device", device),
                        opts.get("precision", precision),
                        opts.get("strict") != "False",
                        opts.get("dsp") == "True",
                    )
                )
    yield from _scan(path, tree, roots)


def enforce(fn, device, precision, *, strict=True, dsp=False):
    """Check a source-backed function before launching any workers."""
    if isinstance(fn, partial):
        fn = fn.func
    if not inspect.isfunction(fn):
        return
    path = Path(fn.__code__.co_filename)
    if not path.is_file():
        return
    tree = _source(path, path.stat().st_mtime_ns)
    line = fn.__code__.co_firstlineno
    roots = [
        (node, device, precision, strict, dsp)
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == fn.__name__
        and line in (node.lineno, *(d.lineno for d in node.decorator_list))
    ]
    problems = list(_scan(path, tree, roots))
    if problems:
        raise ValueError("\n".join(problems))
