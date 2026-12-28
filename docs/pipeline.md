# Building a pipeline

Use `gb.each(fn, items)` for independent process jobs, or inject
`gb.ProcessPoolExecutor` and `gb.ThreadPoolExecutor` into an existing application.
For a borrowed pool, `gb.completed(submit, items, window)` bounds futures and yields
input/result pairs in completion order. Its submit callback takes one input and
returns a future. Closing the iterator cancels pending work and drains running work.

## Reusing workers

Use one session for sequential passes that share a process initializer or a device
context. Consume or close the result iterator before starting the next pass.

```python
import gateburner as gb

if __name__ == "__main__":
    with gb.Session(workers=2) as session:
        for values in ([-1, 2], [-3, 4]):
            print(list(gb.run(values, abs, ordered=True, session=session)))
        print(session.profiles)
```

The session creates separate process, thread and CUDA pools on demand. Configure
`initializer` and `initargs` on the session for process workers. Runs inherit
these and the worker count. Conflicting overrides raise `ValueError`. Stage
limits, window and admission still apply to each run. Affinity, managed resources
and timeout isolation use run-local executors. A bare executor can coordinate a
pipeline, but a pipeline stage cannot launch another pipeline.

Each run writes a fresh `job.json` under the session directory or its explicit
`profile_dir`. Its pool directories link to the cumulative worker profiles in
`session.profiles`. Set `transient=True` on the session to remove its temporary
directory on exit. Set `progress=False` on a run when the caller provides a meter.

Between runs, borrow `session.pool("process")`, `session.pool("thread")` or
`session.pool("cuda")` with `gb.completed` to bound submissions. Finish those
tasks before resuming pipeline work. The session accepts an optional
`label(fn, args, kwargs)` for borrowed submissions. If a borrowed executor
breaks, call `session.discard(kind)` before borrowing it again. Pipeline runs
drain outstanding futures on failure and retire broken executors automatically.

### Process lifetime and numerical threads

Both `gb.Session` and `gb.ProcessPoolExecutor` accept `parent_death=True` for
spawned processes on Linux. A worker receives SIGKILL when its creating thread
exits. Submit from a long-lived thread and use normal shutdown for cleanup.
Forkserver pools reject this option.

Set `native_threads=1` to limit supported native libraries and set OpenMP,
OpenBLAS, MKL and NumExpr environment variables inside process workers before
the application initializer. The default limits loaded libraries to one thread
and preserves inherited environment variables. To limit thread creation during
spawn imports, set these variables before starting Python.

Inside a stage, helpers may call `gb.current_context()` to reuse the worker's
array or tensor context and `gb.in_stage()` to choose an inline computation.
Outside the stage these return `None` and `False`. Do not retain a borrowed
context or pass it to another thread.

## Weighted progress and finite maps

`gb.run` advances progress on terminal stage completion, including when
`ordered=True` holds a result for delivery. Set `weight` to a coordinator
function returning finite nonnegative units per admitted input. Supply
`total` in those units for a percentage. Weighted runs without a total show
work and rate without scanning the input. For splittable ranges count only
owned units, for example `lambda p: p.core_range[1] - p.core_range[0]`.

For a finite collection, `gb.map` materializes inputs, computes each weight
once and returns a list in original order. Equal weights retain input order.
Use indivisible jobs and allow memory for all inputs and results.

```python
import gateburner as gb

if __name__ == "__main__":
    sizes = gb.map(len, ["ab", "longer", "c"], weight=len,
                   schedule="largest-first", unit="char", workers=2)
    assert sizes == [2, 6, 1]
```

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
one slot per stage by default, or two when it [merges small requests](coalescing.md). All CUDA stages use the current visible device.
The framework limits loaded native thread pools during iteration. Set BLAS and
OpenMP thread variables before launching Python for libraries loaded later.
Avoid overlapping independent runs in the same process and nested pools.

Process stages receive NumPy arrays larger than a 64 KiB pipe through shared
memory automatically, inside nested lists, tuples and dictionaries. Set
`shared=True` to detach every input and let a producer reuse its buffers, or
`shared=False` to always pickle. A shared process stage receives protocol 5 buffers through Linux memfd and a
private mapping. The preceding thread snapshots buffers before returning, so a
serial detector may reuse them immediately. This copies each contiguous plane
once into shared storage. The coordinator must be accessible via /proc from its
children. Arrays larger than a pipe pass from a process stage to a process or CUDA
stage the same way. Other process outputs travel through normal futures. Return compact results
and transfer device outputs explicitly before CPU stages. Ordinary stages must
return stable objects. Never return borrowed scratch to an asynchronous consumer.

## Persistent worker resources

```python
@gb.resource(device="auto", nbytes=coefficient_bytes)
def coefficients(ctx):
    return ctx.asarray(load_coefficients())

@gb.stage(device="auto", resources=(coefficients,))
def filter_block(samples, ctx):
    return ctx.host(ctx.asarray(samples) * coefficients(ctx))
```

A factory runs once per worker and device/precision context. Calls with the
same context return the cached value. Declaring resources on the stage lets
the scheduler reserve storage before loading them. Set nbytes to the model
footprint for opaque objects. Put transient scratch in `ctx.workspace`.
Treat cached objects as worker-owned. A process factory must be importable.
Runtime stage checks are on by default. See [kernel policy](checks.md).

## Recovering failed inputs

An exception in a stage ends the run. Set `on_error` to replace the result of
that input instead. The coordinator calls it with the stage input and the
exception, and the return value continues to the next stage.

```python
def skip(path, error):
    return {"path": path, "error": str(error)}

stage = gb.Stage(analyse, on_error=skip)
```

Policy violations always end the run and derive from `gb.PolicyViolation`. This
covers wide dtypes, forbidden transfers and allocation ceilings. A lost worker
also ends the run. `on_timeout` takes precedence for deadlines. The coordinator
keeps the input until the stage finishes. `job.json` counts `errors` per stage.

## Admission and diagnostics

Gateburner estimates array payloads from nbytes or shape and element width,
including nested lists, tuples and dictionaries. A CUDA path also allows
for upload. File descriptors need a sample width to estimate a read.

```python
parts = gb.partition(stems, length=sample_count, size=tile, overlap=halo,
                     alignment=hop, minimum=hop, sample_bytes=8)
```

Set minimum only for algorithms that support subdivision. If a partition
exceeds the per-item budget, Gateburner bisects its core on an aligned
boundary and retains both read halos. Each child yields its own result.
A final short source tail can be smaller than minimum. With no legal split
an oversized item raises MemoryError before dispatch. The framework never
retries a failed kernel with possible side effects. Only a coalescing stage
divides and retries a failed batch.

The scheduler budgets declared replicas alongside the first path and limits
pool widths to fit. It tracks held resources and scratch, samples host and
cgroup headroom and queries device free bytes plus reusable CuPy blocks at
the profiling interval. Later automatic admissions use recent output bytes,
per-task RSS peaks and per-call CuPy peaks as concurrency limits. A peak from
a larger input is scaled down in proportion to the estimate and expires after
one window of results. Headroom counts inactive page cache as free and does
not charge admitted payloads or worker growth twice. Scratch inside thread and
CUDA stages is not attributed, so admission stays conservative there.
RSS growth is unavailable per thread. A peak on a different input is not a
proof of the next item's size. See [GPU counters](gpu.md) for attribution.

Use `estimate=peak_bytes` for a known peak incremental footprint of the full
path. Return `gb.Cost(host=..., gpu=...)` including temporary allocations,
copies and queued results. The estimate replaces automatic sizing. A supplied
budget includes declared resources. Account separately for opaque caches and
worker startup overhead. Admission cannot guarantee a physical memory bound
for unobserved temporaries, inaccurate estimates or competing processes.

A pool queues up to one extra item per worker, within the window and admission
budget, so workers stay busy while the caller handles a result. This applies
when the pool alone bounds concurrency: one CPU pool kind, no stage narrower
than the pool, and no affinity, managed resources, timeouts or `control`. The
CUDA pool qualifies independently. `active` counts these queued submissions and
`queue_wait_s` includes their time in the pool. A later stage is dispatched only
when the caller asks for the next result.

The default window is twice the worker count. Completed results awaiting ordered
delivery still occupy their slots and reservations. Keep source items small as
one pending descriptor may be inspected before admission. Use `streaming=True`
for a blocking input iterator. One reader thread overlaps the next read with
processing. Reads must be interruptible by the application or have a timeout
because shutdown drains the reader. Close abandoned iterators explicitly.

Losing the profile directory raises a RuntimeWarning and does not stop the run.

The printed root directory accepts `gateburner status`, `workers`, `memory`,
`explain` and `stack`. Use `--json` for the combined scheduler and pool snapshots.
Stage rates are completions per elapsed job second. Queue figures reflect the
last scheduler transition. Each pool independently samples workers even if the
scheduler is blocked. Shared host or device memory can appear in multiple pool
snapshots. Do not sum those readings. Call `gb.progress(detail)` inside long
operations to identify the last completed range.

For jobs that produce new work, call `follow(roots, stage, expand=children,
priority=key, window=workers, session=session)`. The coordinator calls
`children(input, result)` on each completion before filling the vacant slot.
The lowest key runs first, with arrival order breaking ties. The window bounds
admitted jobs. The coordinator holds the remaining frontier in memory.

For forward-looking reads use `partition(sources, size=step, overlap=(0, lookahead))`.
Each pair gives the extra samples before and after the owned core, rounded up to
the alignment and clipped to the source. A scalar requests the same halo on both
sides. Splitting a part preserves the directional halos and disjoint ownership.

## Mapping output ranges to inputs

Subclass `gb.MappedPart` when output indices and input indices use different
units. For example, each output frame below reads 256 samples with a stride
of 128. Supply a descriptor for the complete set of valid frames.

```python
class Frames(gb.MappedPart):
    def dependencies(self, core_range):
        first, stop = core_range
        return first * 128, (stop - 1) * 128 + 256

job = Frames("capture", (0, 1000), minimum=1, sample_bytes=8)
```

Pass `[job]` to `gb.run`. Each split assigns disjoint half-open output
intervals in `core_range` and calls `dependencies` on each child. Read
`read_range` from the original source, including any overlap. The mapping
must clip source boundaries and retain absolute origins. Set `alignment`
and `minimum` in output units. Omitting `minimum` disables splitting.
Use a frozen dataclass with keyword-only fields for additional parameters.

`nbytes` counts the mapped input at `sample_bytes` per input element.
Include output and scratch in stage workspace estimates. Each child must
be independently executable and emit only the results it owns.
