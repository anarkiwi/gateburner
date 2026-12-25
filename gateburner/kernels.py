"""Scalar Numba kernels compiled for the CPU and CUDA from one source.

Device code cannot call an ``njit`` dispatcher, so a call tree has to be compiled
once per target. :func:`source` compiles a function for the CPU where it stands, and
:func:`device` recompiles the same code object with every source it calls resolved to
that one's device build.

Numba keys its disk cache on the file defining a function, which misses an edit to
anything inlined from another file. Everything compiled here is keyed on the code,
constants and tables it freezes in, wherever they are defined.
"""

from functools import partial
from hashlib import sha256
from importlib import import_module
from inspect import signature
import builtins
import dis
import marshal
from threading import RLock
from types import FunctionType, ModuleType

import numpy as np

from . import thread_allowance

try:
    import numba
except ImportError:
    numba = None

nextafter, fmin, fmax = np.nextafter, np.fmin, np.fmax

_INTRINSICS = {id(fn): fn.__name__ for fn in (nextafter, fmin, fmax)}
_FROZEN = (bool, int, float, complex, str, bytes, type(None), np.generic)
_LOCK = RLock()
_SOURCES = {}
_IDENTITY = {}
_DEVICE = {}
_TABLES = {}
_SCOPES = {}
_CAPTURING = set()


def source(fn=None, *, inline=False):
    """Register a scalar function, returning its CPU build, or itself without Numba.

    Sources call each other as ordinary functions, across modules too. Whatever one
    reads must be defined above it. ``inline`` inlines the CPU build before typing.
    Call this module's ``nextafter``, ``fmin`` and ``fmax`` rather than NumPy's or the
    builtins, which not every CUDA target can type.
    """
    if fn is None:
        return partial(source, inline=inline)
    if numba is None:
        return fn
    built = host(fn, inline="always" if inline else "never")
    _SOURCES[built] = fn
    return built


def sources(module=None):
    """CPU builds of the registered sources by qualified name, or of one module's."""
    return {
        f"{fn.__module__}.{fn.__name__}": built
        for built, fn in _SOURCES.items()
        if module in (None, fn.__module__)
    }


def host(fn=None, **options):
    """``numba.njit`` with a cache that follows edits to the sources ``fn`` calls."""
    if fn is None:
        return partial(host, **options)
    if numba is None:
        return fn
    copy, identity = _identified(fn, fn.__globals__)
    built = numba.njit(**{"cache": True, "nogil": True, **options})(copy)
    _IDENTITY[built] = identity
    return built


def grid(fn=None, **options):
    """``cuda.jit`` for a kernel that calls sources, cached as :func:`host` is.

    A kernel reaching a table shared with the device is not cached, since its code
    holds that array's address.
    """
    if fn is None:
        return partial(grid, **options)
    scope, captures = _device_scope(fn)
    copy, _ = _identified(fn, scope)
    return _cuda().jit(**{"cache": not captures, **options})(copy)


def device(built):
    """The CUDA device function of a source, for kernels compiled by hand."""
    with _LOCK:
        if built not in _DEVICE:
            if built not in _SOURCES:
                raise ValueError(f"{built!r} is not a source")
            fn = _SOURCES[built]
            scope, captures = _device_scope(fn)
            compiled = _cuda().jit(device=True)(_copy(fn, scope))
            if captures:
                _CAPTURING.add(compiled)
            _IDENTITY[compiled] = _IDENTITY[built]
            _DEVICE[built] = compiled
        return _DEVICE[built]


def share(*tables):
    """Give device code one array per table in place of constants in each function.

    Constant data is capped per CUDA kernel. A kernel reaching a shared table is not
    cached on disk, so share only those that would pass the cap. Numba's bundled target
    cannot capture an array and keeps the constants.
    """
    for table in tables:
        _TABLES.setdefault(id(table), (table, None))


def _cuda():
    return import_module("numba.cuda")


def _names(code):
    """Global and attribute names a code object and those nested in it may read."""
    found = set(code.co_names)
    for constant in code.co_consts:
        if hasattr(constant, "co_names"):
            found |= _names(constant)
    return sorted(found)


def _undefined(code, scope):
    """Globals a code object loads that ``scope`` does not hold yet."""
    missing = {
        step.argval
        for step in dis.get_instructions(code)
        if step.opname == "LOAD_GLOBAL"
        and step.argval not in scope
        and not hasattr(builtins, step.argval)
    }
    for constant in code.co_consts:
        if hasattr(constant, "co_names"):
            missing |= _undefined(constant, scope)
    return missing


def _copy(fn, scope):
    copy = FunctionType(fn.__code__, scope, fn.__name__, fn.__defaults__)
    copy.__kwdefaults__ = fn.__kwdefaults__
    copy.__qualname__ = fn.__qualname__
    copy.__module__ = fn.__module__
    copy.__doc__ = fn.__doc__
    return copy


def _identified(fn, scope):
    """A copy of ``fn`` over ``scope`` whose name, and so cache entry, is its identity."""
    if fn.__closure__:
        raise ValueError(f"{fn.__name__} closes over local variables")
    missing = _undefined(fn.__code__, fn.__globals__) - {fn.__name__}
    if missing:
        raise NameError(f"{fn.__name__} reads {sorted(missing)} before definition")
    state = sha256()
    _absorb(state, fn, set())
    identity = state.hexdigest()[:16]
    copy = _copy(fn, scope)
    copy.__qualname__ += f"_{identity}"
    return copy, identity


def _absorb(state, fn, seen):
    """Hash what compiling ``fn`` freezes into machine code.

    That includes module names, which a cached build imports to find its globals.
    """
    seen.add(fn)
    state.update(f"{fn.__module__}:{fn.__globals__.get('__name__')}".encode())
    state.update(marshal.dumps(fn.__code__, 2) + repr(fn.__defaults__).encode())
    names, scope = _names(fn.__code__), fn.__globals__
    values = {name: scope[name] for name in names if name in scope}
    for module, value in list(values.items()):
        if isinstance(value, ModuleType):
            for name in names:
                values[f"{module}.{name}"] = getattr(value, name, None)
    for name, value in values.items():
        state.update(name.encode())
        _absorb_value(state, value, seen)


def _absorb_value(state, value, seen):
    if isinstance(value, np.ndarray):
        state.update(f"{value.dtype.descr}{value.shape}".encode())
        state.update(value.tobytes())
    elif isinstance(value, tuple):
        state.update(f"{len(value)}".encode())
        for item in value:
            _absorb_value(state, item, seen)
    elif isinstance(value, _FROZEN):
        state.update(f"{type(value).__name__}{value!r}".encode())
    elif callable(value) and value.__hash__ and value in _IDENTITY:
        state.update(_IDENTITY[value].encode())
    else:
        inner = getattr(value, "py_func", None)
        if isinstance(inner, FunctionType) and inner not in seen:
            _absorb(state, inner, seen)


def _device_scope(fn):
    """The globals ``fn`` reads as device code can use them, and if any is an address."""
    cuda = _cuda()
    captures = False
    scope = {
        name: fn.__globals__[name]
        for name in ("__name__", "__file__", *_names(fn.__code__))
        if name in fn.__globals__
    }
    for name, value in scope.items():
        simulated = numba.config.ENABLE_CUDASIM  # pylint: disable=no-member
        if id(value) in _INTRINSICS and not simulated:
            libdevice = import_module("numba.cuda.libdevice")
            scope[name] = getattr(libdevice, _INTRINSICS[id(value)])
        elif isinstance(value, np.ndarray):
            scope[name] = _device_table(cuda, value)
            captures |= scope[name] is not value
        elif callable(value) and value.__hash__:
            if value in _SOURCES:
                scope[name] = value = device(value)
            captures |= value in _CAPTURING
    return _shared(fn, scope), captures


def _shared(fn, scope):
    """One namespace for all of a module's device functions, where they agree.

    The simulator locks and rewrites a function's namespace on every call that finds
    no other call in it, which nested calls over a common one avoid.
    """
    common = _SCOPES.setdefault(id(fn.__globals__), (fn.__globals__, {}))[1]
    if any(common.get(name, value) is not value for name, value in scope.items()):
        return scope
    common.update(scope)
    return common


def _device_table(cuda, table):
    """The device array of a shared table, where the target can capture one."""
    if id(table) not in _TABLES or cuda.implementation == "Built-in":
        return table
    if _TABLES[id(table)][1] is None:
        _TABLES[id(table)] = table, cuda.to_device(table)
    return _TABLES[id(table)][1]


_LOOP = """
def {name}({args}, count):
    for item in span(count):
        body({args}, item)
"""
_GRID = """
def {name}({args}, count):
    item = cuda.grid(1)
    if item < count:
        body({args}, item)
"""


class Kernel:
    """Run a source once per item: a CPU loop, or one CUDA thread each.

    The source takes the item index as its last argument and writes its results
    into the arrays it is given. ``wide`` names arguments allowed to hold double
    precision in a single-precision stage, such as accumulators.
    """

    def __init__(self, body, *, wide=()):
        if body not in _SOURCES:
            raise ValueError(f"{body!r} is not a source")
        fn = _SOURCES[body]
        self.body = body
        self.name = fn.__name__
        self.names = tuple(signature(fn).parameters)[:-1]
        if not self.names:
            raise ValueError("a kernel needs arguments before its item index")
        self.wide = frozenset(wide)
        if not self.wide <= set(self.names):
            raise ValueError(f"unknown arguments {sorted(self.wide - set(self.names))}")
        self._entries = {}

    def entry(self, target="cpu", parallel=False):
        """The compiled loop or grid over the item index."""
        key = target, parallel
        with _LOCK:
            if key not in self._entries:
                self._entries[key] = self._compile(target, parallel)
            return self._entries[key]

    def run(self, count, *args):
        """Run the CPU loop within the worker's thread allowance.

        One thread takes the serial build, since Numba's fallback threading layer
        rejects parallel regions entered from several threads at once.
        """
        available = numba.get_num_threads()
        threads = min(thread_allowance() or available, available, max(count, 1))
        if threads == 1:
            self.entry()(*args, count)
            return
        numba.set_num_threads(threads)
        try:
            self.entry(parallel=True)(*args, count)
        finally:
            numba.set_num_threads(available)

    def _compile(self, target, parallel):
        if target not in ("cpu", "cuda"):
            raise ValueError("expected cpu or cuda")
        fn = _SOURCES[self.body]
        scope = {
            "__name__": fn.__module__,
            "__file__": fn.__code__.co_filename,
            "__builtins__": builtins,
            "body": self.body,
        }
        if target == "cuda":
            scope["cuda"] = _cuda()
            template, compile_ = _GRID, grid
        else:
            scope["span"] = numba.prange if parallel else range
            template, compile_ = _LOOP, partial(host, parallel=parallel)
        name = f"each_{self.name}_{'parallel' if parallel else 'serial'}"
        text = template.format(name=name, args=", ".join(self.names))
        code = compile(text, fn.__code__.co_filename, "exec")
        exec(code, scope)  # pylint: disable=exec-used
        return compile_(scope[name])
