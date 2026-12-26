"""Single-precision DSP on Torch CUDA or NumPy and SciPy on the CPU."""

from dataclasses import dataclass

from .backend import Context, dsp_scope
from .tensors import TensorContext, tensor_device


@dataclass(frozen=True)
class DSP:
    """Resolve one device for both standalone transforms and pipeline stages."""

    device: str = "auto"
    precision = "single"

    def __post_init__(self):
        object.__setattr__(self, "device", tensor_device(self.device))

    @property
    def backend(self):
        """Use tensor kernels on CUDA and array kernels on the host."""
        return "torch" if self.device == "cuda" else "array"

    def scope(self):
        """Guard standalone calls with the same dispatch policy as this DSP's stages."""
        return dsp_scope(self.device)

    def context(self, *, tensor=False, plan_cache=None):
        """Create a worker-local context, optionally retaining CPU tensors."""
        cls = TensorContext if tensor or self.backend == "torch" else Context
        return cls(self.device, self.precision, dsp=True, plan_cache=plan_cache)

    def stage(self, fn, **options):
        """Bind a callable to this policy, independently of its transfer rules."""
        from .pipeline import Stage  # pylint: disable=import-outside-toplevel

        options.setdefault("context", True)
        options.setdefault("backend", self.backend)
        return Stage(fn, device=self.device, dsp=True, **options)
