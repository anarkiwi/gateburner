"""Thread-local development checks for dynamically resolved stage operations."""

from contextlib import contextmanager, nullcontext
from importlib import import_module
from importlib.util import find_spec
import dis
from functools import lru_cache
import os
import sys
from weakref import ref

from .tensors import downloading
from .errors import PolicyRuntimeError, PolicyTypeError

_LIBRARIES = {
    "numpy",
    "scipy",
    "cupy",
    "cupyx",
    "torch",
    "gateburner",
    "pysayme",
    "importlib",
    "_frozen_importlib",
    "_frozen_importlib_external",
}
_WIDE = {"float64", "complex128", "float128", "complex256"}
_CONVOLVE = {
    "convolve",
    "convolve1d",
    "fftconvolve",
    "oaconvolve",
    "correlate",
    "correlate1d",
}


def _module(frame):
    return frame.f_globals.get("__name__", "")


def _project(frame):
    return _module(frame).partition(".")[0] not in _LIBRARIES


@lru_cache(maxsize=256)
def _safe_locals(code):
    """Avoid CPython 3.12 writing unbound comprehension locals back during tracing."""
    return (
        sys.version_info >= (3, 13)
        or dis.opmap["LOAD_FAST_AND_CLEAR"] not in code.co_code[::2]
    )


def _resident(value):
    """Whether a value lives on a CUDA device."""
    return getattr(value, "is_cuda", False) is True or hasattr(
        type(value), "__cuda_array_interface__"
    )


def check_precision(value):
    """Reject wide array and scalar results at an observation boundary."""
    if not hasattr(type(value), "dtype"):
        return
    if type(value).__module__.partition(".")[0] in {"numpy", "cupy", "torch"}:
        dtype = getattr(value, "dtype", None)
        if dtype is not None and str(dtype).rsplit(".", 1)[-1] in _WIDE:
            raise PolicyTypeError(
                f"wide intermediate {dtype} in single precision stage"
            )


class _Watch:
    def __init__(self, cuda, single, strict):
        self.strict = strict
        self.cuda = cuda
        self.single = single
        self.copies = {}

    def trace(self, frame, event, result):
        """Inspect Python-visible temporaries after assignments and on return."""
        if event == "call":
            return (
                self.trace
                if _project(frame)
                and not frame.f_code.co_filename.startswith(
                    (sys.prefix + "/", sys.base_prefix + "/")
                )
                else None
            )
        if event == "return":
            check_precision(result)
        if event in ("line", "return") and _safe_locals(frame.f_code):
            for value in frame.f_locals.values():
                check_precision(value)
        return self.trace

    def copy(self, source):
        """Count materializations without extending an array's lifetime."""
        if type(source).__module__.partition(".")[0] not in {"numpy", "cupy", "torch"}:
            return
        key = id(source)
        if key in self.copies and self.copies[key]() is source:
            raise PolicyRuntimeError("repeated array copy of the same source")
        try:
            self.copies[key] = ref(source)
        except TypeError:
            return

    def profile(self, frame, event, value):
        """Follow library calls even when the callee was aliased before tracing."""
        if event == "c_call" and _project(frame):
            owner = getattr(value, "__self__", None)
            name = getattr(value, "__name__", "")
            if self.strict and name == "copy":
                self.copy(owner)
            if (
                name
                in {"get", "set", "cpu", "numpy", "to", "cuda", "item", "synchronize"}
                and type(owner).__module__.partition(".")[0] in {"cupy", "torch"}
                and self.cuda
                and self.strict
            ):
                raise PolicyRuntimeError(f"untracked device operation {name}")
        elif event == "return" and self.single:
            if _resident(value) and _project(frame.f_back or frame):
                check_precision(value)
        elif event == "call" and self.cuda:
            module = _module(frame)
            name = frame.f_code.co_name
            if module.startswith(("scipy.", "numpy.")) and (
                name in _CONVOLVE
                or (
                    "fft" in name
                    and module.startswith(("numpy.fft", "scipy.fft"))
                    and name not in {"fftshift", "ifftshift", "fftfreq", "rfftfreq"}
                )
            ):
                raise PolicyRuntimeError(f"CPU transform {module}.{name}")
            if (
                self.strict
                and module == "cupy"
                and name == "asnumpy"
                and _project(frame.f_back)
            ):
                raise PolicyRuntimeError("untracked device operation asnumpy")


def _torch_mode(watch):
    if "torch" not in sys.modules and not (watch.cuda and find_spec("torch")):
        return nullcontext()
    base = import_module("torch.utils._python_dispatch").TorchDispatchMode

    class Guard(base):
        """Inspect tensor operations below the public Python API."""

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            del types
            name = func._schema.name  # pylint: disable=protected-access
            if watch.strict and name == "aten::clone":
                watch.copy(args[0])
            result = func(*args, **(kwargs or {}))
            if watch.single:
                check_precision(result)
            guarded = name.startswith(("aten::_fft", "aten::convolution")) or (
                watch.strict and name.startswith("aten::_to_copy")
            )
            if watch.cuda and guarded and not result.is_cuda and not downloading.get():
                raise PolicyRuntimeError(f"CPU tensor operation {name}")
            return result

    return Guard()


@contextmanager
def audit(device, precision, *, strict=True, dsp=False):
    """Enable dynamic kernel checks only in a development run."""
    if not (strict or dsp) or os.getenv("GATEBURNER_AUDIT") != "1":
        yield
        return
    watch = _Watch(device == "cuda", precision == "single", strict)
    prior_profile, prior_trace = sys.getprofile(), sys.gettrace()
    with _torch_mode(watch):
        try:
            sys.setprofile(watch.profile)
            if watch.single:
                sys.settrace(watch.trace)
            yield
        finally:
            sys.setprofile(prior_profile)
            sys.settrace(prior_trace)
