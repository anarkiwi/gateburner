"""Source checks on accelerated kernels and directly reachable local helpers."""

import ast
import inspect
import re
from functools import lru_cache, partial
from pathlib import Path
from typing import NamedTuple


def _dotted(call):
    """Owner expression and last name of a call's target."""
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.value, func.attr
    return None, func.id if isinstance(func, ast.Name) else ""


def _call_key(call, names):
    """Resolve calls that yield a module, an attribute or a device."""
    _, op = _dotted(call)
    literal = call.args and isinstance(call.args[-1], ast.Constant)
    if op == "getattr" and len(call.args) > 1:
        return f"{_key(call.args[0], names)}.{_key(call.args[1], names)}"
    if op in {"import_module", "device"} and literal:
        return _key(call.args[-1], names)
    return "xp" if op.endswith(("namespace", "namespace__", "array_module")) else ""


def _key(node, names):
    if isinstance(node, ast.Name):
        return names.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        return f"{_key(node.value,names)}.{node.attr}"
    if isinstance(node, ast.Constant):
        return str(node.value)
    if isinstance(node, ast.Call):
        return _call_key(node, names)
    return ""


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _statements(body):
    """Statements of one scope in source order, including nested blocks."""
    for node in body:
        yield node
        if not isinstance(node, _SCOPES):
            for field in ("body", "orelse", "finalbody"):
                yield from _statements(getattr(node, field, ()))
            for block in (*getattr(node, "handlers", ()), *getattr(node, "cases", ())):
                yield from _statements(block.body)


def _pairs(target, value):
    """Match assigned names to their values, unpacking tuple displays."""
    if isinstance(target, ast.Name):
        yield target.id, value
    elif isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple):
        for pair in zip(target.elts, value.elts):
            yield from _pairs(*pair)


def bindings(body, outer):
    """Resolve direct imports and assignments in one scope."""
    names = outer.copy()
    for node in _statements(body):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                names[alias.asname or root] = alias.name if alias.asname else root
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names[alias.asname or alias.name] = f"{node.module}.{alias.name}"
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for name, value in _pairs(target, node.value):
                    names[name] = _key(value, names) or name
    return names


def scoped(node, names):
    """Yield every node below with the names bound in its scope."""
    if isinstance(node, _SCOPES):
        names = bindings(node.body, names)
    yield node, names
    for child in ast.iter_child_nodes(node):
        yield from scoped(child, names)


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
_DOUBLE = re.compile(
    r"(?P<wide>c?(long)?double|float(64|128|_)|complex(128|256|_)|(Complex)?DoubleTensor)"
)
_NARROW = re.compile(
    r"u?int(\d+|c|p)?|(b?float|complex)(16|32|64)|c?(half|float|single)|long|short"
    r"|bool_?|byte|real|\w+Tensor"
)
_BUILTINS = re.compile(r"(?P<wide>float|complex)|int|bool")
_CODES = re.compile(
    r"(?P<wide>float|complex|[dDgG]|f(8|16)|c(16|32))|[?efF]|[biu]\d|f[24]|c8|"
    + _NARROW.pattern
)
_CASTS = frozenset(
    "float half bfloat16 cfloat chalf bool byte char short int long".split()
)
_ADOPT = frozenset(
    "as_tensor tensor from_numpy asarray asanyarray array "
    "ascontiguousarray asfortranarray".split()
)
_LAYOUT = _ADOPT.union(
    "clone contiguous copy cuda detach flatten permute pin_memory ravel reshape "
    "squeeze swapaxes to transpose unsqueeze view".split()
)
_CPU_FFT = ("numpy.fft.", "scipy.fft.", "scipy.fftpack.")
_TARGETS = {"device", "dtype", "other"}
_INSPECTORS = {"isinstance", "issubclass", "issubdtype", "can_cast", "finfo"}


def _arrays(module):
    return module in {"numpy", "cupy", "xp"} or module.endswith(".xp")


def _width(node, names):
    """True for a double dtype, False for a narrower one, None if unresolved."""
    if isinstance(node, (ast.IfExp, ast.BoolOp)):
        choices = getattr(node, "values", None) or (node.body, node.orelse)
        widths = {_width(choice, names) for choice in choices}
        return True if True in widths else None if None in widths else False
    key = _key(node, names).lstrip("<>=|")
    name = key.rpartition(".")[2]
    names_itself = isinstance(node, ast.Name) and key == node.id
    known = _NARROW if "." in key else _BUILTINS if names_itself else _CODES
    found = _DOUBLE.fullmatch(name) or known.fullmatch(name)
    return None if found is None else bool(found.groupdict().get("wide"))


def _names_double(node, names):
    """Whether an expression refers to a double dtype or a cast to one."""
    if isinstance(node, (ast.Name, ast.Attribute)):
        if not isinstance(node.ctx, ast.Load):
            return False
    elif not (isinstance(node, ast.Call) and _dotted(node)[1] == "getattr"):
        return False
    owner, dot, name = _key(node, names).rpartition(".")
    if not dot or not _DOUBLE.fullmatch(name):
        return False
    return (
        name not in {"double", "cdouble"}
        or _arrays(owner)
        or owner.split(".")[0] == "torch"
    )


def _inspected(nodes):
    """References that compare or annotate a dtype without producing values of it."""
    pending = []
    for node, names in nodes:
        if isinstance(node, ast.Compare):
            pending += [node.left, *node.comparators]
        elif isinstance(node, ast.Call):
            if _key(node.func, names).rpartition(".")[2] in _INSPECTORS:
                pending += node.args
        elif isinstance(node, (ast.arg, ast.AnnAssign)) and node.annotation:
            pending += ast.walk(node.annotation)
        elif isinstance(node, ast.FunctionDef) and node.returns:
            pending += ast.walk(node.returns)
    found = set()
    while pending:
        node = pending.pop()
        found.add(id(node))
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            pending += node.elts
    return found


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
    if (
        op not in {"set_backend", "next_fast_len", "fftfreq", "rfftfreq"}
        and (device != "cpu" or dsp)
        and key.startswith(_CPU_FFT)
    ):
        return "CPU FFT"
    if dsp and key in {"numpy.interp", "numpy.polyfit", "numpy.linalg.lstsq"}:
        return "implicit double computation"
    if dsp and module in {"torch.fft", "cupy.fft", "cupyx.scipy.fft"}:
        return "use ctx.fft for DSP transforms"
    if strict and device != "cpu":
        if key == "cupy.asnumpy" or (
            op in {"get", "cpu"} and not call.args and not call.keywords
        ):
            return "untracked device transfer"
    return _implicit(call, names, module, op) if precision != "double" else None


def _random_draw(call, module, op):
    if op not in {"normal", "uniform", "standard_normal", "random"}:
        return False
    owner = ast.unparse(call.func).rpartition(".")[0]
    return (
        module == "numpy.random" or "rng" in owner.split(".") or "default_rng(" in owner
    )


def _floating_literal(node, names):
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (float, complex))
    if isinstance(node, ast.UnaryOp):
        return _floating_literal(node.operand, names)
    if isinstance(node, (ast.Tuple, ast.List)):
        return any(_floating_literal(item, names) for item in node.elts)
    return _key(node, names) in {
        "numpy.nan",
        "numpy.inf",
        "math.inf",
        "math.nan",
        "numpy.pi",
        "math.pi",
    }


def _fill(call, op):
    """The value whose own type gives an untyped array its dtype."""
    slot = {"array": 0, "asarray": 0, "full": 1}.get(op)
    if slot is None:
        return None
    named = (kw.value for kw in call.keywords if kw.arg == "fill_value")
    return call.args[slot] if len(call.args) > slot else next(named, None)


def _dtype(call, module, op):
    """The argument in a call's dtype position, or None where it states none."""
    slot = _DEFAULTS.get(op) if _arrays(module) else None
    if op == "astype":
        slot = int(_arrays(module))
    elif op in {"dtype", "view", "set_default_dtype", "set_default_tensor_type"}:
        slot = 0
    elif op in _ADOPT:
        slot = 1
    elif op == "full" and _arrays(module):
        slot = 2
    elif op in {"standard_normal", "random"}:
        slot = 1
    value = next((kw.value for kw in call.keywords if kw.arg == "dtype"), None)
    if value is None and slot is not None and len(call.args) > slot:
        value = call.args[slot]
    if isinstance(value, ast.Constant) and value.value is None:
        return None
    return value


def _converted(call, op):
    """Arguments of a tensor conversion that may give a dtype or a device."""
    if op not in {"to", "type"} or not isinstance(call.func, ast.Attribute):
        return []
    return [*call.args, *(kw.value for kw in call.keywords if kw.arg in _TARGETS)]


def _stated(node, names):
    """Whether an expression itself names the dtype of the array it yields."""
    while True:
        if isinstance(node, ast.Subscript) or (
            isinstance(node, ast.Attribute) and node.attr in {"T", "mT", "real", "imag"}
        ):
            node = node.value
            continue
        if not isinstance(node, ast.Call):
            break
        module, _, op = _key(node.func, names).rpartition(".")
        owner = _dotted(node)[0]
        dtypes = [_dtype(node, module, op), *_converted(node, op)]
        if any(d is not None and _width(d, names) is not None for d in dtypes):
            return True
        library = _arrays(module) or module == "torch"
        if op in _CASTS and not node.args and not library:
            return True
        if op not in _LAYOUT:
            return False
        node = node.args[0] if (library or op in _ADOPT) and node.args else owner
    return isinstance(node, (ast.Constant, ast.List, ast.Tuple)) and not any(
        isinstance(part, (ast.Name, ast.Call)) for part in ast.walk(node)
    )


def _places(node, names):
    """Whether an argument can name a device other than the host."""
    if isinstance(node, ast.Constant):
        target = str(node.value)
        return target.isdigit() or target.startswith("cuda")
    key = _key(node, names)
    return (
        _width(node, names) is None
        and key != "cpu"
        and key.rpartition(".")[2] != "dtype"
    )


def _moves(call, module, op, names, device):
    """Whether a call can copy host values to a device outside a context."""
    method = isinstance(call.func, ast.Attribute)
    if op == "cuda":
        return method and module != "torch"
    if op == "to":
        return any(_places(value, names) for value in _converted(call, op))
    if op not in _ADOPT or not call.args:
        return False
    placed = [kw.value for kw in call.keywords if kw.arg == "device"]
    if op == "as_tensor":
        placed += call.args[2:3]
    if placed:
        return _places(placed[0], names)
    return module == "cupy" or (device != "cpu" and module.endswith(".xp"))


def _implicit(call, names, module, op):
    """Find an allocation or draw whose unstated dtype defaults to double."""
    if _dtype(call, module, op) is not None:
        return None
    if _random_draw(call, module, op):
        kind = "random draw" if op in {"normal", "uniform"} else "allocation"
        return f"implicit double {kind}"
    if op == "astype" or (
        _arrays(module)
        and (op in {*_DEFAULTS, "dtype"} or _floating_literal(_fill(call, op), names))
    ):
        return "implicit double allocation"
    return None


def _excess(node, names, device):
    """Yield double dtypes by name, method or string, and transfers that may carry one."""
    if _names_double(node, names):
        yield node, "excess precision", _key(node, names)
    if not isinstance(node, ast.Call):
        return
    key = _key(node.func, names)
    module, _, op = key.rpartition(".")
    for dtype in (_dtype(node, module, op), *_converted(node, op)):
        if dtype is not None and _width(dtype, names):
            name = _key(dtype, names) or ast.unparse(dtype)
            yield dtype, "excess precision", name
    if op in {"double", "cdouble"} and not node.args and not node.keywords:
        yield node, "excess precision", key
    if _moves(node, module, op, names, device) and not _stated(node, names):
        yield node, "untyped device transfer", key


def _promotions(nodes):
    """Load NumPy only for sources referring to it."""
    if not any(
        isinstance(node, ast.Name)
        and names.get(node.id, node.id).partition(".")[0] == "numpy"
        for node, names in nodes
    ):
        return
    from . import promotion  # pylint: disable=import-outside-toplevel

    resolved = {}
    casts = {}
    for node, names in nodes:
        if isinstance(node, (ast.Name, ast.Attribute)):
            resolved[node] = _key(node, names)
        if isinstance(node, ast.Call):
            key = resolved[node.func] = _key(node.func, names)
            module, _, op = key.rpartition(".")
            dtype = _dtype(node, module, op)
            if dtype is not None and (
                module == "numpy" or op in {"astype", "sum", "cumsum", "mean"}
            ):
                casts[node] = _key(dtype, names).removeprefix("numpy.")
    yield from promotion.findings(nodes[0][0], resolved, casts)


def _issues(nodes, settings, inspected=frozenset(), *, promotions=False):
    """Yield the line, kind and name of each violation of one policy."""
    device, precision, *_ = settings
    if promotions and precision != "double":
        yield from _promotions(nodes)
    for node, names in nodes:
        call = isinstance(node, ast.Call)
        if call:
            key = _key(node.func, names)
            issue = _violation(node, key, names, *settings)
            if issue:
                yield node, issue, key
        if precision != "double" and (call or id(node) not in inspected):
            yield from _excess(node, names, device)


class PrecisionViolation(NamedTuple):
    """A numerical precision finding and its location-independent identity."""

    line: int
    kind: str
    operation: str
    fingerprint: tuple


def _context(node, parents):
    """Identify the owning expression and lexical scope of a finding."""
    expression = node
    scope = []
    while node in parents:
        parent = parents[node]
        if isinstance(parent, _SCOPES):
            scope.append(parent.name)
        if isinstance(parent, ast.Call) and not isinstance(expression, ast.Call):
            expression = parent
        node = parent
    return tuple(reversed(scope)), ast.dump(expression)


def precision_violations(source: str | bytes, filename="<unknown>"):
    """Yield precision findings from Python source without importing it.

    Fingerprints compare occurrences within a file under the same analyzer.
    Invalid source raises SyntaxError when the iterator is consumed.
    """
    tree = ast.parse(source, filename=filename)
    nodes = list(scoped(tree, bindings(tree.body, {})))
    parents = {child: node for node, _ in nodes for child in ast.iter_child_nodes(node)}
    sites = _issues(
        nodes, ("auto", "single", False, True), _inspected(nodes), promotions=True
    )
    for node, kind, key in dict.fromkeys(sites):
        if kind.startswith(
            ("implicit double", "excess precision", "untyped device transfer")
        ):
            fingerprint = (kind, key, *_context(node, parents))
            yield PrecisionViolation(node.lineno, kind, key, fingerprint)


def _report(path, found):
    """Format distinct findings in order."""
    rows = ((node.lineno, issue, key) for node, issue, key in found)
    for line, issue, key in dict.fromkeys(rows):
        yield f"{path}:{line}: {issue} ({key})"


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


def _scan(path, tree, roots, *, promotions=False):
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
        nodes = list(scoped(fn, outer))
        for node, names in nodes:
            if isinstance(node, ast.Call):
                key = _key(node.func, names)
                if key in helpers:
                    pending.append(_helper(helpers[key], outer, *settings))
        yield from _report(
            path, _issues(nodes, settings, _inspected(nodes), promotions=promotions)
        )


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
    yield from _scan(path, tree, roots, promotions=True)


def enforce(fn, device, precision, *, strict=True, dsp=False):
    """Check a source-backed function before launching any workers."""
    if isinstance(fn, partial):
        if dsp:
            for arg in (*fn.args, *fn.keywords.values()):
                if inspect.isfunction(arg):
                    enforce(arg, device, precision, strict=strict, dsp=True)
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


def dsp_violations(path):
    """Check every scope of a DSP source file, including initialization and indirect callbacks."""
    path = Path(path)
    tree = _source(path, path.stat().st_mtime_ns)
    nodes = list(scoped(tree, bindings(tree.body, {})))
    found = _issues(nodes, ("auto", "single", False, True))
    yield from _report(path, (row for row in found if row[1] != "nested scheduler"))


def findings(path):
    """Check CPU FFT references and device precision throughout an accelerated module."""
    tree = _source(path, path.stat().st_mtime_ns)

    def violations():
        nodes = list(scoped(tree, bindings(tree.body, {})))
        for node, names in nodes:
            if isinstance(node, (ast.Name, ast.Attribute)):
                key = _key(node, names)
                if isinstance(node.ctx, ast.Load) and key.startswith(_CPU_FFT):
                    yield node, "CPU FFT", key
            yield from _excess(node, names, "cuda")

    yield from _report(path, violations())
