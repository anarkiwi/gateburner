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

## GPU-first single-precision DSP

`gb.DSP()` selects Torch CUDA when available and NumPy with SciPy FFT otherwise.
Install the deployment's CUDA-enabled PyTorch for acceleration. The availability
probe is cached per process. `gb.DSP("cpu")` selects the host without probing
Torch. `gb.DSP("cuda")` requires a working CUDA device.

```python
import gateburner as gb

def spectrum(iq, ctx):
    return ctx.host(ctx.fft.power(iq))

if __name__ == "__main__":
    policy = gb.DSP()
    print(list(gb.run([[1, 2, 3]], policy.stage(spectrum))))
```

For direct library calls, use `ctx = policy.context()`, then pass
`ctx.asarray(samples)` to `ctx.fft.transform`. Resident transform inputs must be
float32 or complex64 on the selected device. Use `policy.context(tensor=True)`
for CPU tensors. The policy fixes signal precision for measurements, reference
kernels and calibration. An independent application can still select double
precision with the general-purpose `Context` and `TensorContext` APIs.

## Consumer CI

Use [stage checks](checks.md) with the dev extra. For a module consisting
entirely of single-precision accelerated code, `gateburner check detector/spectrum.py`
checks explicit CPU FFT and wide type references throughout the file. Omit file
arguments for stage discovery and PySayMe. Use [GPU counters](gpu.md) to
inspect live device activity.

## Windowed power

```python
samples = ctx.asarray(iq)
frames = ctx.frames(samples, length=1024, hop=512)
taper = ctx.windows.hann(1024)
power = ctx.fft.power(frames * taper)
```

`frames` requires resident samples with at least one full frame. It preserves
leading axes, replaces the last axis with frame and sample axes, and drops
incomplete tails. Treat the overlapping view as read-only. Hann tapers use
the context's real precision on its device. Use `periodic=False` for symmetry.
Cache a fixed taper with `gb.resource` when reusing it across tasks. Apply
any normalization required by the estimator after computing power.
