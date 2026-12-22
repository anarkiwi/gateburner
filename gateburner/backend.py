"""Worker-local array namespaces and reusable DSP storage."""

from functools import cached_property
from importlib import import_module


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


class _FFT:
    def __init__(self, context):
        self.context = context
        self.backend = (
            import_module("scipy.fft") if context.device == "cpu" else context.xp.fft
        )

    def power(self, samples, axis=-1):
        """Unnormalised power, one-sided for real inputs and two-sided for IQ."""
        data = self.context.asarray(samples)
        transform = self.backend.fft if data.dtype.kind == "c" else self.backend.rfft
        bins = transform(data, axis=axis)
        xp = self.context.xp
        magnitude = xp.abs(bins)
        return xp.square(magnitude, out=magnitude)


class Context:
    """Device and precision policy for a single worker."""

    def __init__(self, device="auto", precision="single"):
        if precision not in ("single", "double"):
            raise ValueError("expected single or double")
        self.precision = precision
        self.device = resolve_device(device)
        self._buffers = {}
        self.uploaded = 0
        self.downloaded = 0

    @cached_property
    def xp(self):
        """Array namespace on the selected device."""
        return import_module("numpy" if self.device == "cpu" else "cupy")

    @cached_property
    def fft(self):
        """FFT operations for this worker."""
        return _FFT(self)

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
        result = self.xp.asarray(samples, dtype=dtype)
        if self.device == "cuda" and not hasattr(samples, "__cuda_array_interface__"):
            self.uploaded += result.nbytes
        return result

    def host(self, array):
        """Materialize a CPU array, synchronizing the device if necessary."""
        if self.device == "cpu":
            return self.xp.asarray(array)
        result = self.xp.asnumpy(array)
        self.downloaded += result.nbytes
        return result

    def metrics(self):
        """Report transfers through this context and process-wide CuPy pool occupancy."""
        result = dict(uploaded=self.uploaded, downloaded=self.downloaded)
        if self.device == "cuda":
            pool = self.xp.get_default_memory_pool()
            result.update(pool_live=pool.used_bytes(), pool_reserved=pool.total_bytes())
        return result

    def workspace(self, shape, dtype=None, *, name="default"):
        """Borrow uninitialized contiguous storage until the next use of this name."""
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        dtype = self.xp.dtype(self.real if dtype is None else dtype)
        buffer = self._buffers.get(name)
        if buffer is None or buffer.dtype != dtype or buffer.shape != shape:
            self._buffers.pop(name, None)
            del buffer
            buffer = self._buffers[name] = self.xp.empty(shape, dtype)
        return buffer
