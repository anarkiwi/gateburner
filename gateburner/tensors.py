"""Optional PyTorch runtime without a CuPy dependency."""

from functools import cached_property, lru_cache
import os
from importlib import import_module
from contextvars import ContextVar

from .backend import ArrayFFT, Context
from .errors import PolicyRuntimeError, PolicyTypeError
from .plans import Plans

downloading = ContextVar("downloading", default=False)


@lru_cache(maxsize=1)
def _available(_pid):
    """Probe the optional Torch runtime once per process."""
    try:
        torch = import_module("torch")
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        return False
    return torch.cuda.is_available()


def tensor_device(device):
    """Resolve a host or Torch CUDA device without importing Torch on explicit CPU."""
    if device == "cpu":
        return device
    if device not in ("auto", "cuda"):
        raise ValueError("expected cpu, cuda or auto")
    if _available(os.getpid()):
        return "cuda"
    if device == "cuda":
        raise RuntimeError("CUDA requires a GPU-enabled PyTorch installation")
    return "cpu"


class TensorContext(Context):
    """Use the same worker and transfer contract with tensor-native stages."""

    def __init__(
        self, device="auto", precision="single", *, dsp=False, plan_cache=None
    ):
        super().__init__("cpu", precision, dsp=dsp, plan_cache=plan_cache)
        self.device = tensor_device(device)
        self.plans = Plans(self.xp, plan_cache) if self.device == "cuda" else None

    def _plan_bytes(self):
        """Device bytes outside Torch's allocator taken by plans made here."""
        return self.plans.nbytes if self.plans else 0

    def reclaim(self):
        """Release cached plans and idle allocator blocks after an exhausted call."""
        if self.plans:
            self.plans.clear()
            self.xp.cuda.empty_cache()

    def _on(self, stream):
        return self.xp.cuda.stream(stream)

    @cached_property
    def xp(self):
        return import_module("torch")

    def check_signal(self, samples):
        if not self.xp.is_tensor(samples) or samples.device.type != self.device:
            raise PolicyTypeError(f"expected a resident {self.device} tensor")
        if samples.dtype not in (self.xp.float32, self.xp.complex64):
            raise PolicyTypeError("DSP FFT requires float32 or complex64 samples")

    def check_precision(self, dtype):
        if self.single and dtype in (
            self.xp.float64,
            self.xp.complex128,
            float,
            complex,
        ):
            raise PolicyTypeError("double precision in single precision stage")

    def asarray(self, samples, dtype=None):
        """Convert once to the worker's dtype and device."""
        torch = self.xp
        if dtype is None:
            complex_data = (
                samples.is_complex()
                if torch.is_tensor(samples)
                else import_module("numpy").iscomplexobj(samples)
            )
            dtype = self.real
            if complex_data:
                dtype = (
                    torch.complex64 if self.precision == "single" else torch.complex128
                )
        self.check_precision(dtype)
        upload = self.device == "cuda" and not getattr(samples, "is_cuda", False)
        if (
            upload
            and self.strict
            and self.activity is not None
            and self.activity["downloads"]
        ):
            raise PolicyRuntimeError("device round trip after host download")
        flags = getattr(samples, "flags", None)
        if flags is not None and (
            not flags.writeable or min(samples.strides, default=0) < 0
        ):
            samples = samples.copy()
        result = torch.as_tensor(samples, dtype=dtype, device=self.device)
        if upload:
            self.uploaded += result.nbytes
            if self.activity is not None:
                self.activity["uploads"] += 1
        return result

    def launch(self, kernel, count, *args, block=64):
        """Numba kernels take NumPy or CuPy arrays, which this context does not hold."""
        raise TypeError("Numba kernels require an array context")

    def host(self, array):
        """Detach an output and synchronize a device download."""
        self._check_download(array)
        token = downloading.set(True)
        try:
            result = array.detach().cpu().numpy()
        finally:
            downloading.reset(token)
        if array.is_cuda:
            self.downloaded += array.nbytes
            if self.activity is not None:
                self.activity["downloads"] += 1
                self.activity["synchronizations"] += 1
        return result

    def _staging(self, shape, dtype):
        staged = self.xp.empty(shape, dtype=dtype, pin_memory=self.device == "cuda")
        return staged, staged.numpy()

    def _upload(self, staged, _plane):
        return staged.to(self.device, non_blocking=True)

    def _download(self, array, plane=None):
        if plane is None:
            staged, plane = self._staging(array.shape, array.dtype)
        else:
            staged = self.xp.from_numpy(plane)
        staged.copy_(array.detach())
        return plane

    @staticmethod
    def _numpy_dtype(array):
        return str(array.dtype).rpartition(".")[2]

    @cached_property
    def _pinning(self):
        runtime = self.xp.cuda.cudart()
        return (
            lambda *span: int(runtime.cudaHostRegister(*span)),
            runtime.cudaHostUnregister,
        )

    def _host_dtype(self, dtype):
        return dtype

    def _frames(self, samples, length, hop):
        if not self.xp.is_tensor(samples) or samples.device.type != self.device:
            raise PolicyTypeError(f"expected a resident {self.device} tensor")
        if samples.ndim == 0 or samples.shape[-1] < length:
            raise ValueError("expected at least one full frame")
        return samples.unfold(-1, length, hop)

    def _ordinal(self):
        return self.xp.cuda.current_device()

    def _stream(self):
        return self.xp.cuda.current_stream()

    def metrics(self):
        """Include Torch allocator counters from the task scope."""
        return dict(uploaded=self.uploaded, downloaded=self.downloaded, task=self.last)

    def _empty(self, shape, dtype):
        return self.xp.empty(shape, dtype=dtype, device=self.device)

    def _dtype(self, dtype):
        return dtype or self.real

    @cached_property
    def fft(self):
        return TensorFFT(self)


class TensorFFT(ArrayFFT):
    """Tensor transforms matching the array context."""

    def __init__(self, ctx):
        super().__init__(ctx, ctx.xp.fft)

    def transform(self, name, samples, n=None, axis=None, norm=None, **options):
        """Meter the device memory of new FFT plans."""

        def call():
            return ArrayFFT.transform(self, name, samples, n, axis, norm, **options)

        if self.context.plans is None or not self.context.xp.is_tensor(samples):
            return call()
        key = name, samples.shape, samples.dtype, str((n, axis))
        return self.context.plans.track(key, call)

    def power(self, samples, axis=-1):
        """Unnormalized power with one-sided real spectra."""
        data = self.context.asarray(samples)
        name = "fft" if data.is_complex() else "rfft"
        return self.transform(name, data, axis=axis).abs().square()
