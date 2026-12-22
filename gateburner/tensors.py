"""Optional PyTorch runtime without a CuPy dependency."""

from functools import cached_property
from importlib import import_module
from contextvars import ContextVar

from .backend import Context

downloading = ContextVar("downloading", default=False)


class TensorContext(Context):
    """Use the same worker and transfer contract with tensor-native stages."""

    def __init__(self, device="auto", precision="single"):
        super().__init__("cpu", precision)
        if device != "cpu" and self.xp.cuda.is_available():
            self.device = "cuda"
        elif device == "cuda":
            raise RuntimeError("CUDA requires a GPU-enabled PyTorch installation")
        if device not in ("cpu", "auto", "cuda"):
            raise ValueError("invalid device")

    @cached_property
    def xp(self):
        return import_module("torch")

    def _precision(self, dtype):
        if (
            self.strict
            and self.precision == "single"
            and dtype in (self.xp.float64, self.xp.complex128)
        ):
            raise TypeError("double precision in single precision stage")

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
        self._precision(dtype)
        upload = self.device == "cuda" and not getattr(samples, "is_cuda", False)
        if (
            upload
            and self.strict
            and self.activity is not None
            and self.activity["downloads"]
        ):
            raise RuntimeError("device round trip after host download")
        result = torch.as_tensor(samples, dtype=dtype, device=self.device)
        if upload:
            self.uploaded += result.nbytes
            if self.activity is not None:
                self.activity["uploads"] += 1
        return result

    def host(self, array):
        """Detach an output and synchronize a device download."""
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


class TensorFFT:
    """Tensor transforms matching the array context."""

    def __init__(self, ctx):
        self.ctx = ctx

    def power(self, samples, axis=-1):
        """Unnormalized power with one-sided real spectra."""
        data = self.ctx.asarray(samples)
        fft = self.ctx.xp.fft
        transform = fft.fft if data.is_complex() else fft.rfft
        return transform(data, dim=axis).abs().square()
