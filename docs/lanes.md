# Worker affinity and resource lifetime

Use a stable key when a model, file reader or session must keep the same owner.
Use a managed factory for a resource with a close or release operation.

```python
from contextlib import contextmanager
import gateburner as gb

@gb.resource(managed=True)
@contextmanager
def readers(ctx):
    opened = {}
    try:
        yield opened
    finally:
        for stream in opened.values():
            stream.close()

@gb.stage(executor="thread", affinity=lambda task: task[0], resources=(readers,))
def read_span(task, ctx):
    path, offset, size = task
    handles = readers(ctx)
    if path not in handles:
        handles[path] = open(path, "rb")
    stream = handles[path]
    stream.seek(offset)
    return stream.read(size)
```

This example assumes a bounded set of input path strings. Use an evicting cache
for an unbounded stream. Reserve persistent bytes with the factory's `nbytes`.
A context manager is entered once per worker context and closed on that same
worker after outstanding calls finish, including on errors and early iterator
close. Managers are released in reverse acquisition order. They receive a normal
close even when a task failed. Use explicit application-level commit or rollback
for transactions. A killed process cannot execute Python cleanup. External
leases need an expiry or recovery mechanism.

A pool requiring affinity or teardown uses single-worker queues. Integer keys
route by modulo, strings by the CRC32 of UTF-8 bytes, and bytes by CRC32.
Different keys can share a worker. Store state under the full key. Keep a
consistent pool kind and precision when sharing context resources across stages.
Keys are stable within a run. Changing the pool width can change assignments.
Unkeyed calls use an idle queue.

The affinity callback receives the original input descriptor even when an
upstream stage changes the payload. Keyed stages preserve source order for
each key across parallel predecessors. A slow earlier item can delay later
arrivals. Ordered result delivery alone does not order unkeyed stages. Avoid dependencies
requiring another task on the same queue to make progress. Profile directories
are suffixed with the worker index. The final release call appears as a pool
task and does not count as a completed input.
