# Kernel development

Install `gateburner[dsp]` for CPU transforms. For CUDA also install the CuPy build matching the deployment and driver. The GPU telemetry extra provides NVML independently.

```python
from gateburner.backend import Context

ctx = Context("auto", precision="single")
samples = ctx.asarray(host_samples)
scratch = ctx.workspace(samples.shape, samples.dtype, name="windowed")
ctx.xp.multiply(samples, ctx.asarray(window), out=scratch)
bins = ctx.fft.power(scratch)
peak = ctx.host(ctx.xp.argmax(bins))
```

Keep one context per worker. Auto selects CUDA if CuPy detects a device. Request `cuda` to fail on missing hardware. Specify `double` only where accuracy tests require it. Use explicit dtype for masks and indices. Power transforms return unnormalized squared magnitude along the last axis, one-sided for real input and full for IQ. Keep intermediates on the device. Account for one retained workspace per name when budgeting memory. Consume borrowed buffers before the next call using that name.

## Consumer CI

Use [stage checks](checks.md) with the dev extra. For a module consisting
entirely of single-precision accelerated code, `gateburner check detector/spectrum.py`
checks explicit CPU FFT and wide type references throughout the file. Omit file
arguments for stage discovery and PySayMe. Use [GPU counters](gpu.md) to
inspect live device activity.
