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

Install the dev extra. Pass only accelerated, single-precision modules to the policy checker. Keep intentional CPU or double-precision reference kernels in separate files.

```sh
python -m gateburner.checks detector/spectrum.py
python -m gateburner.checks detector/spectrum.py --test tests/test_spectrum.py
```

The static gate detects explicit NumPy and SciPy FFT references and named double array types via common import aliases. It does not resolve dynamic calls, scoped alias shadowing, dtype strings, inferred widths or device transfers.

For the second command configure PySayMe roots, trace-memory and trace-output in pyproject.toml as in Gateburner. Set trace-output to `build/trace.jsonl` or pass the same path with `--trace`. Include direct CPU kernel and consumer tests for behaviour probes. Repeat `--test` for additional selectors. The command checks behaviour and vectorization, runs pytest traces and probes, and collects Memray facts twice. Save `build/kernel-allocations.jsonl` from the baseline revision outside the output directory and pass its path via `--baseline` to gate regressions under identical inputs and environment. See [efficiency checks](efficiency.md) for instrumentation limits.

For CUDA context stages the worker profile includes cumulative bytes uploaded
through `ctx.asarray` and downloaded through `ctx.host` for that context.
The process-wide CuPy default pool reports live and reserved bytes after the
stage call. These counters exclude direct CuPy calls outside the context,
other allocators and temporary peaks between samples.
