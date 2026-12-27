"""Worker-local array namespaces and reusable DSP storage."""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from functools import cached_property
from importlib import import_module
from math import prod
from operator import index

from .instrument import measure
from .staging import batch_shape, detach, fill, lease, trim, whole
from .errors import PolicyRuntimeError, PolicyTypeError

active_dsp = ContextVar("active_dsp", default=None)
_streams: dict = {}


class _UnroutedFFT:
    """Reject transforms hidden inside SciPy algorithms in a DSP scope."""

    __ua_domain__ = "numpy.scipy.fft"

    @staticmethod
    def __ua_function__(method, args, kwargs):
        raise PolicyRuntimeError(f"unrouted CPU FFT {method.__name__}: use ctx.fft")


@contextmanager
def dsp_scope(device):
    """Bind dispatch and reject direct SciPy FFTs on this thread."""
    if active_dsp.get() == device:
        yield
        return
    if active_dsp.get() is not None:
        raise RuntimeError("cannot change device inside an active DSP scope")
    token = active_dsp.set(device)
    try:
        with import_module("scipy.fft").set_backend(_UnroutedFFT(), only=True):
            yield
    finally:
        active_dsp.reset(token)


def resolve_device(device):
    """Resolve the current CUDA device without initializing CPU libraries."""
    if device == "cpu":
        return device
    if device not in ("auto", "cuda"):
        raise ValueError("expected cpu, cuda or auto")
    try:
        if import_module("cupy").cuda.runtime.getDeviceCount():
            return "cuda"
    except (ImportError, OSError, RuntimeError) as error:
        if device == "cuda":
            raise RuntimeError(
                "CUDA requires working CuPy and a visible GPU"
            ) from error
    if device == "cuda":
        raise RuntimeError("no visible GPU")
    return "cpu"


TRANSFORMS = frozenset(
    ("fft", "ifft", "rfft", "irfft", "fftn", "ifftn", "rfftn", "irfftn")
)


class ArrayFFT:
    """Native array and tensor transforms bound to one worker."""

    def __init__(self, context, backend=None):
        self.context = context
        self.backend = backend or (
            import_module("scipy.fft") if context.device == "cpu" else context.xp.fft
        )

    def transform(self, name, samples, n=None, axis=None, norm=None, **options):
        """Transform resident samples at native precision. For ND transforms pass shape and axes."""
        if name not in TRANSFORMS:
            raise ValueError(f"unknown transform {name!r}")
        required = active_dsp.get()
        if required and (
            required != self.context.device or self.context.precision != "single"
        ):
            raise PolicyRuntimeError(
                f"DSP stage requires single precision FFT on {required}"
            )
        if required or self.context.dsp:
            self.context.check_signal(samples)
        else:
            self.context.check_precision(samples.dtype)
        if axis is None and not name.endswith("n"):
            axis = -1
        operation = getattr(self.backend, name)
        if required == "cpu" and self.backend.__name__ == "scipy.fft":
            with copy(self.backend.set_backend("scipy", only=True)):
                return operation(samples, n, axis, norm, **options)
        return operation(samples, n, axis, norm, **options)

    def shift(self, samples, axes=None, *, inverse=False):
        """Shift the frequency origin on the selected axes."""
        operation = self.backend.ifftshift if inverse else self.backend.fftshift
        return operation(samples, axes)

    def power(self, samples, axis=-1):
        """Unnormalised power, one-sided for real inputs and two-sided for IQ."""
        data = self.context.asarray(samples)
        name = "fft" if data.dtype.kind == "c" else "rfft"
        bins = self.transform(name, data, axis=axis)
        xp = self.context.xp
        magnitude = xp.abs(bins)
        return xp.square(magnitude, out=magnitude)


class Windows:
    """Generate resident tapers at the worker's precision."""

    def __init__(self, context):
        self.context = context

    def hann(self, length, periodic=True):
        """Periodic Hann for spectral analysis or symmetric Hann for filter design."""
        length = index(length)
        if length < 1:
            raise ValueError("expected positive length")
        ctx = self.context
        xp = ctx.xp
        placement = {"device": ctx.device} if hasattr(xp, "hann_window") else {}
        if length == 1:
            return xp.ones(1, dtype=ctx.real, **placement)
        period = length if periodic else length - 1
        positions = xp.arange(length, **placement)
        distance = xp.minimum(positions, period - positions)
        window = ctx.asarray(distance, dtype=ctx.real)
        window *= xp.pi / period
        xp.sin(window, out=window)
        window *= window
        return window


class Context:
    """Device and precision policy for a single worker."""

    def __init__(
        self, device="auto", precision="single", *, dsp=False, plan_cache=None
    ):
        if (dsp or active_dsp.get()) and precision != "single":
            raise ValueError("DSP requires single precision")
        self.dsp = dsp
        if precision not in ("single", "double"):
            raise ValueError("expected single or double")
        self.precision = precision
        self.device = resolve_device(device)
        if plan_cache is not None and index(plan_cache) < 1:
            raise ValueError("expected a positive plan cache")
        self.plan_cache = plan_cache
        self.shared_output = False
        self._buffers = {}
        self.uploaded = 0
        self.downloaded = 0
        self.activity: dict | None = None
        self.last = None
        self.strict = False

    def measure(self, strict=True, max_allocated=None):
        """Measure CUDA allocations, transfers and synchronizations for one stage."""
        return measure(self, strict, max_allocated)

    def retained(self):
        """Count borrowed workspace and FFT plan bytes held by the worker."""
        return self._plan_bytes() + sum(b.nbytes for b in self._buffers.values())

    def _plans(self):
        """CuPy keeps one plan cache per thread, so configure it on the worker."""
        cache = self.xp.fft.config.get_plan_cache()
        if self.plan_cache is not None and cache.get_size() != self.plan_cache:
            cache.set_size(self.plan_cache)
        return cache

    def _plan_bytes(self):
        """Device bytes held by this worker's cached FFT plans."""
        return self._plans().get_curr_memsize() if self.device == "cuda" else 0

    def reclaim(self):
        """Release cached plans and idle allocator blocks after an exhausted call."""
        if self.device == "cuda":
            self._plans().clear()
            self.xp.get_default_memory_pool().free_all_blocks()

    @contextmanager
    def overlap(self):
        """Run on a stream no other call uses, so transfers and kernels overlap.

        Allocators keep a cache per stream. Calls hand streams on, so there are as many
        as calls at once, however many threads a pool starts to make them.
        """
        if self.device == "cpu":
            yield
            return
        streams = _streams.setdefault((type(self), self._ordinal()), [])
        try:
            stream = streams.pop()
        except IndexError:
            stream = self.xp.cuda.Stream()
        try:
            with self._on(stream):
                yield
        finally:
            streams.append(stream)

    def _on(self, stream):
        return stream

    def _ordinal(self):
        return self.xp.cuda.runtime.getDevice()

    def check_signal(self, samples):
        """Require native single precision before launching an FFT."""
        if not isinstance(samples, self.xp.ndarray):
            raise PolicyTypeError(f"expected a resident {self.device} array")
        if samples.dtype not in (self.xp.float32, self.xp.complex64):
            raise PolicyTypeError("DSP FFT requires float32 or complex64 samples")

    @property
    def single(self):
        """Enforce precision across helpers sharing a DSP worker."""
        return bool(active_dsp.get()) or (
            (self.strict or self.dsp) and self.precision == "single"
        )

    def check_precision(self, dtype):
        """Enforce the active stage precision without casting its inputs."""
        if self.single and self.xp.dtype(dtype).char in "dDgG":
            raise PolicyTypeError("double precision in single precision stage")

    def _check_download(self, array):
        """Refuse a double a single precision stage computed on the device."""
        if self.device == "cuda":
            self.check_precision(array.dtype)

    def _stream(self):
        return self.xp.cuda.get_current_stream()

    def synchronize(self):
        """Explicitly wait for the current device stream."""
        if self.device == "cuda":
            self._stream().synchronize()
            if self.activity is not None:
                self.activity["synchronizations"] += 1

    @cached_property
    def xp(self):
        """Array namespace on the selected device."""
        return import_module("numpy" if self.device == "cpu" else "cupy")

    @cached_property
    def fft(self):
        """FFT operations for this worker."""
        if self.device == "cuda":
            self._plans()
        return ArrayFFT(self)

    @cached_property
    def windows(self):
        """Window functions for this worker."""
        return Windows(self)

    def frames(self, samples, length, hop=1):
        """View complete frames along the last axis of resident samples."""
        length, hop = index(length), index(hop)
        if length < 1 or hop < 1:
            raise ValueError("expected positive length and hop")
        if self.single:
            self.check_signal(samples)
        return self._frames(samples, length, hop)

    def _frames(self, samples, length, hop):
        if not isinstance(samples, self.xp.ndarray):
            raise PolicyTypeError(f"expected a resident {self.device} array")
        view = self.xp.lib.stride_tricks.sliding_window_view(samples, length, axis=-1)
        return view[..., ::hop, :]

    @property
    def real(self):
        """Default real storage type."""
        return self.xp.float32 if self.precision == "single" else self.xp.float64

    def asarray(self, samples, dtype=None):
        """Convert real or complex samples to the configured device and precision."""
        if dtype is None:
            kind = getattr(getattr(samples, "dtype", None), "kind", None)
            if kind is None:
                samples = import_module("numpy").asarray(samples)
                kind = samples.dtype.kind
            if kind == "c":
                dtype = (
                    self.xp.complex64
                    if self.precision == "single"
                    else self.xp.complex128
                )
            else:
                dtype = self.real
        self.check_precision(dtype)
        upload = self.device == "cuda" and not hasattr(
            samples, "__cuda_array_interface__"
        )
        if self.activity is not None:
            if upload and self.strict and self.activity["downloads"]:
                raise PolicyRuntimeError("device round trip after host download")
        result = self.xp.asarray(samples, dtype=dtype)
        if upload:
            if self.activity is not None:
                self.activity["uploads"] += 1
            self.uploaded += result.nbytes
        return result

    def launch(self, kernel, count, *args, block=64):
        """Run a :class:`~gateburner.kernels.Kernel` over ``count`` items on resident arrays.

        Results are written in place. A CUDA launch joins the current stream and
        returns before it completes. ``block`` is its thread count per block. Float
        arguments take the context's precision unless the kernel names them wide.
        """
        count = index(count)
        if count < 0 or index(block) < 1:
            raise ValueError("expected nonnegative count and positive block")
        if len(args) != len(kernel.names):
            raise TypeError(f"{kernel.name} takes {', '.join(kernel.names)}")
        args = [
            (
                self.real(value)
                if isinstance(value, float) and name not in kernel.wide
                else value
            )
            for name, value in zip(kernel.names, args)
        ]
        for name, value in zip(kernel.names, args):
            if not hasattr(value, "dtype") or not getattr(value, "ndim", 0):
                continue
            if not isinstance(value, self.xp.ndarray):
                raise PolicyTypeError(
                    f"{name}: expected a resident {self.device} array"
                )
            if name not in kernel.wide:
                self.check_precision(value.dtype)
        if not count:
            return
        if self.device == "cuda":
            stream = import_module("numba.cuda").external_stream(self._stream().ptr)
            grid = -(-count // block)
            kernel.entry("cuda")[grid, block, stream](*args, count)
        else:
            kernel.run(count, *args)

    def host(self, array):
        """Materialize a CPU array, synchronizing the device if necessary."""
        if self.device == "cpu":
            return self.xp.asarray(array)
        self._check_download(array)
        result = self.xp.asnumpy(array)
        if self.activity is not None:
            self.activity["downloads"] += 1
            self.activity["synchronizations"] += 1
        self.downloaded += result.nbytes
        return result

    def _staging(self, shape, dtype):
        """Pooled page-locked storage for CUDA and a NumPy view of it."""
        numpy = import_module("numpy")
        if self.device == "cpu":
            plane = numpy.empty(shape, dtype)
            return plane, plane
        count = prod(shape)
        memory = self.xp.cuda.alloc_pinned_memory(
            max(1, count * numpy.dtype(dtype).itemsize)
        )
        return memory, numpy.frombuffer(memory, dtype, count).reshape(shape)

    def _upload(self, _staged, plane):
        if self.device == "cpu":
            return plane
        result = self.xp.empty(plane.shape, plane.dtype)
        result.set(plane)
        self._stream().synchronize()
        return result

    def _download(self, array, plane=None):
        if self.device == "cpu":
            return array
        if plane is None:
            _, plane = self._staging(array.shape, array.dtype)
        return self.xp.asnumpy(self.xp.ascontiguousarray(array), out=plane)

    @staticmethod
    def _numpy_dtype(array):
        return array.dtype

    @cached_property
    def _pinning(self):
        """The driver's calls that lock host pages, where refusal is a nonzero result."""
        runtime = self.xp.cuda.runtime

        def register(*span):
            try:
                return runtime.hostRegister(*span)
            except runtime.CUDARuntimeError as error:
                return error.status

        return register, runtime.hostUnregister

    def _shared_rows(self, batch, lengths):
        """Download rows straight into shared memory, or none where they need staging."""
        if self.device == "cpu" or not whole(batch, lengths):
            return None
        store = lease(batch.nbytes, self.shared_output)
        if store is None:
            return None
        store.slab.pin(self._pinning)
        plane = store.array(tuple(batch.shape), self._numpy_dtype(batch))
        self._download(batch, plane)
        if isinstance(lengths, int):
            return [plane[row] for row in range(lengths)]
        return [row[..., :length] for row, length in zip(plane, lengths)]

    def _host_dtype(self, dtype):
        return self.xp.dtype(dtype)

    def collate(self, arrays, size=None, *, rows=None, dtype=None):
        """Stack host arrays into one resident batch, zero padded on the last axis.

        ``size`` is a length or a :class:`~gateburner.padding.Sizes`, by default the
        longest array. On CUDA the batch also gains zero rows up to ``rows``, by
        default the next of two sizes per octave, so partial batches share FFT plans.
        """
        numpy = import_module("numpy")
        arrays = [numpy.asarray(array) for array in arrays]
        cuda = self.device == "cuda"
        shape = batch_shape(arrays, size, rows, not cuda)
        if dtype is None:
            dtype = self.real
            if any(a.dtype.kind == "c" for a in arrays):
                single = self.precision == "single"
                dtype = self.xp.complex64 if single else self.xp.complex128
        self.check_precision(dtype)
        activity: dict | None = self.activity if cuda else None
        if activity is not None:
            if self.strict and activity["downloads"]:
                raise PolicyRuntimeError("device round trip after host download")
            activity["uploads"] += 1
        staged, plane = self._staging(shape, self._host_dtype(dtype))
        fill(plane, arrays)
        self.uploaded += plane.nbytes if cuda else 0
        return self._upload(staged, plane)

    def split(self, batch, lengths):
        """Download a batch once and return its rows as separate host arrays.

        ``lengths`` trims the last axis of each row. An integer keeps that many rows
        whole. Rows bound for a process stage are written to shared memory, straight
        from the device unless rows of several dimensions are trimmed.
        """
        if hasattr(lengths, "__len__"):
            lengths = [index(length) for length in lengths]
        else:
            lengths = index(lengths)
        batch = trim(batch, lengths)
        self._check_download(batch)
        rows = self._shared_rows(batch, lengths)
        if rows is None:
            rows = detach(self._download(batch), lengths, self.shared_output)
        if self.device == "cuda":
            self.downloaded += batch.nbytes
            if self.activity is not None:
                self.activity["downloads"] += 1
                self.activity["synchronizations"] += 1
        return rows

    def metrics(self):
        """Report transfers through this context and process-wide CuPy pool occupancy."""
        result = dict(uploaded=self.uploaded, downloaded=self.downloaded)
        if self.device == "cuda":
            pool = self.xp.get_default_memory_pool()
            result.update(pool_live=pool.used_bytes(), pool_reserved=pool.total_bytes())
        if self.last is not None:
            result["task"] = self.last
        return result

    def _empty(self, shape, dtype):
        return self.xp.empty(shape, dtype)

    def _dtype(self, dtype):
        return self.xp.dtype(self.real if dtype is None else dtype)

    def workspace(self, shape, dtype=None, *, name="default"):
        """Borrow uninitialized contiguous storage until the next use of this name."""
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        dtype = self._dtype(dtype)
        self.check_precision(dtype)
        buffer = self._buffers.get(name)
        if buffer is None or buffer.dtype != dtype or buffer.shape != shape:
            self._buffers.pop(name, None)
            del buffer
            buffer = self._buffers[name] = self._empty(shape, dtype)
        return buffer
