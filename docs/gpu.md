# CUDA task counters

```python
with ctx.measure(strict=True, max_allocated=budget_bytes) as task:
    result = kernel(ctx, samples)
print(task)
```

Use one context per worker thread. The scope installs a thread-local CuPy
memory hook and removes it even on failure. Without a measurement scope,
context upload and download byte totals and default-pool occupancy remain
available from `ctx.metrics()`. Its `task` key contains the most recent scope.

- `allocations` and `allocated_bytes` count successful pool requests, including
  cache hits. Set a per-call cumulative byte ceiling using a representative
  kernel test. Exceeding the ceiling raises MemoryError at scope exit.
- `driver_bytes` counts rounded fresh allocations. `peak_bytes` is the maximum
  simultaneously live rounded bytes allocated within this call. Older blocks
  and frees from other threads cannot be attributed reliably. Keep persistent
  memory in the worker budget. `ctx.retained()` reports named scratch bytes.
- `uploads`, `downloads` and `synchronizations` count context operations.
  Blocking downloads and `ctx.synchronize()` count as synchronization points.
  Strict CUDA scopes reject uploads after a download in the same call and
  explicit double precision array or workspace requests under single precision.
  Split distinct host and device phases into stages.
- If PyTorch CUDA is initialized, `torch_allocated_bytes` measures the difference
  in cumulative process allocations on the current device. `torch_live`,
  `torch_reserved` and `torch_process_peak` are process-level readings.
  Concurrent work can contribute. No global peak counter is reset.

Direct library transfers, non-CuPy allocators, kernel-internal allocations
and implicit synchronization outside the context require separate tracing.
Use direct kernel tests for allocation budgets. A task peak cannot predict
the first invocation's workspace.
