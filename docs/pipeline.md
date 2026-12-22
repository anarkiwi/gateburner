# Building a pipeline

Use `gb.each(fn, items)` for independent process jobs, or inject
`gb.ProcessPoolExecutor` and `gb.ThreadPoolExecutor` into an existing application.
For a borrowed pool, `gb.completed(submit, items, window)` bounds futures and yields
input/result pairs in completion order. Its submit callback takes one input and
returns a future. Closing the iterator cancels pending work and drains running work.

## Recording ranges

```python
import gateburner as gb

parts = gb.partition(stems, length=sample_count, size=tile,
                     overlap=halo, alignment=hop, active=8)

@gb.stage(device="auto")
def detect(part, ctx):
    samples = read(part.source, *part.read_range)
    events = detector(ctx, samples, origin=part.read_range[0])
    return [event for event in events if part.owns(event.start)]

def describe(part):
    return f"{part.source} {part.core_range}"

if __name__ == "__main__":
    for events in gb.run(parts, detect, label=describe):
        update_summary(events)
```

The application supplies sample counts, a reader and a detector. Ranges are
half-open. Size must be a multiple of alignment. The read interval extends
on both sides, rounds out to alignment and clips at the recording boundaries.
Choose enough overlap to evaluate the decision at every owned anchor. The source
iterator cycles among at most `active` recordings. Ordered delivery follows
this interleaved input order. Stateful filters require an application-defined
boundary policy.

## Combining stages

```python
@gb.stage(device="auto", executor="thread", concurrency=1)
def produce(scene, ctx):
    return ctx.host(model(scene, ctx))

@gb.stage(shared=True)
def score(plane):
    return judge(plane)

if __name__ == "__main__":
    scores = gb.run(scenes, produce, score, label=str, ordered=True,
                    estimate=peak_bytes, budget=gb.Cost(host=host_bytes, gpu=vram_bytes))
    for row in scores:
        totals.update(row)
```

Use regular module-level functions for process stages and protect program startup
with a main guard. A plain callable defaults to CPU processes. Wrap existing
functions with `gb.Stage(fn, ...)` for explicit policy. The decorator passes a
worker-local context as the second positional argument if named `ctx`. For a
Stage object request it with `context=True`. Process setup uses `initializer`
and `initargs` once per worker, shared across process stages. CPU threads and
processes share a concurrency budget. CUDA uses a separate thread pool with
one slot per stage by default. All CUDA stages use the current visible device.
The framework limits loaded native thread pools during iteration. Set BLAS and
OpenMP thread variables before launching Python for libraries loaded later.
Avoid overlapping independent runs in the same process and nested pools.

A shared process stage receives protocol 5 buffers through Linux memfd and a
private mapping. The preceding thread snapshots buffers before returning, so a
serial detector may reuse them immediately. This copies each contiguous plane
once into shared storage. The coordinator must be accessible via /proc from its
children. Process outputs travel through normal futures. Return compact results
and transfer device outputs explicitly before CPU stages. Ordinary stages must
return stable objects. Never return borrowed scratch to an asynchronous consumer.

## Admission and diagnostics

`peak_bytes(item)` returns `gb.Cost(host=..., gpu=...)` with nonnegative byte
counts for the peak incremental footprint of the complete path, including
workspace, simultaneous copies, queued planes and the returned value. Reserve
persistent worker, model and allocator caches separately by subtracting them
from the configured budget. By default the scheduler samples host availability
and visible cgroup headroom at startup and queries CUDA free bytes when selected.
Without an estimate only the item window applies. Reservations control admission,
not physical allocation. They cannot prevent an underestimated task or another
process from exhausting memory. An impossible item raises MemoryError.

The default window is twice the worker count. Completed results awaiting ordered
delivery still occupy their slots and reservations. Keep source items small as
one pending descriptor may be inspected before admission. Use `streaming=True`
for a blocking input iterator. One reader thread overlaps the next read with
processing. Reads must be interruptible by the application or have a timeout
because shutdown drains the reader. Close abandoned iterators explicitly.

The printed root directory accepts `gateburner status`, `workers`, `memory`,
`explain` and `stack`. Use `--json` for the combined scheduler and pool snapshots.
Stage rates are completions per elapsed job second. Queue figures reflect the
last scheduler transition. Each pool independently samples workers even if the
scheduler is blocked. Shared host or device memory can appear in multiple pool
snapshots. Do not sum those readings. Call `gb.progress(detail)` inside long
operations to identify the last completed range.
