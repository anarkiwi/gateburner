# Dynamic stage checks

The traced pytest subprocess of `gateburner check` sets
`GATEBURNER_AUDIT=1`. Use that environment setting to reproduce a failure in
a selected test. Exercise actual pipelines in the selected tests. To instrument
a helper without a scheduler, invoke it from a measurement scope.

```python
from gateburner.runtime import audit

with audit("cuda", "single"):
    helper(samples)
```

The audit observes the calling thread and restores its profiler and line
tracer on exit. Use a separate run for debugging and timing. These callbacks
can be expensive and temporarily replace debugger and coverage callbacks.
Spawned pipeline workers inherit the environment on startup.

- CUDA stages reject observed NumPy and SciPy transform and convolution calls,
  including imported aliases. CPU fallback accepts CPU transforms.
- Single-precision stages check array and tensor dtypes in Python locals and
  helper returns. This includes wide inputs visible to the kernel. Device arrays
  that Python library functions return are checked too, as is every Torch
  operation. Transients that CuPy's native methods and operators create and
  destroy within one expression can escape observation.
- Two direct array copy calls on the same source object in one scope trigger
  a finding even if the source has been modified. Tensor clone operations
  use the same policy. Use allocation gates for hidden contiguous copies.
- CUDA stages reject direct observed array downloads, scalar extractions and
  synchronization calls. Prefer the context methods for explicit transfers.
  A PyTorch dispatch mode also inspects tensor results
  and CPU FFT, convolution and conversion outputs.

This is test instrumentation for exercised paths. It cannot account for all
native calls, nested containers or work launched on independent threads.

Line-level dtype checks cover application frames outside interpreter and virtual
environment prefixes. On CPython 3.12 they skip locals in functions containing
inlined comprehensions to avoid writing unbound comprehension variables back
during tracing. Library-call checks still apply.
