# Gateburner

#### Help agents efficiently use every core on a machine.

Bounded Linux pipelines for Python 3.12+ with CPU pools, optional CUDA execution, shared array handoff and live diagnostics.

```sh
python -m pip install -e '.[dsp,gpu]'
gateburner status PROFILE
gateburner explain PROFILE
gateburner stack PROFILE PID
```

```python
import gateburner as gb

@gb.stage(device="auto")
def spectrum(samples, ctx):
    return ctx.host(ctx.fft.power(samples))

if __name__ == "__main__":
    for power in gb.run([[1, 0, 1, 0]], spectrum, ordered=True):
        print(power)
```

Install the appropriate CuPy build for CUDA. The GPU extra enables NVML telemetry.
Use a fresh profile directory for each run. Install the dev extra and run `gateburner check` for kernel checks.

[Migration guide](docs/migration.md) · [Pipeline API](docs/pipeline.md) · [Batching between stages](docs/coalescing.md) · [Stage checks](docs/checks.md) · [GPU counters](docs/gpu.md) · [Kernel development](docs/backend.md) · [Profiling](docs/profiling.md) · [PySayMe](docs/efficiency.md) · [Releases](docs/release.md) · [Numba kernels](docs/kernels.md)

[Runtime audit](docs/runtime.md) · [Workspace estimates](docs/workspace.md) · [Utilization](docs/utilization.md)
