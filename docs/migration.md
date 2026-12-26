# Migrating a processing pipeline to Gateburner

Start with one command that consumes a representative input and produces a result you can compare. Keep the old command as the reference. Move scheduling, then data movement, then computation. Run the comparison after each change. A successful migration preserves the decisions downstream code makes, including which records it discards.

For timing-sensitive sources, start with [concurrent recording and analysis](#analyze-completed-work-while-recording-continues). For a staged conversion, see the [worked example](#worked-port-from-whole-files-to-bounded-transforms) and [migration boundaries](#check-the-migration-boundary).

## Choose the smallest useful change

| Existing work | First change | Boundary to preserve |
| --- | --- | --- |
| An executor is already injectable | Supply `gb.ProcessPoolExecutor` or `gb.ThreadPoolExecutor` | Initializer, start method, labels and shutdown |
| A service owns its executor | Wrap submission with `gb.completed(submit, jobs, window)` | The application owns the service and its deadlines |
| One independent result per small input | Iterate over `gb.each(fn, jobs)` | It yields input/result pairs in completion order |
| One large file dominates elapsed time | Partition logical work inside each file, then use `gb.run` | Global offsets, overlap, state and end-of-file rules |
| A decoder feeds transforms, inference or scoring | Use one stage per change of device, ownership or concurrency | Stable arrays between workers and compact final results |
| Data-dependent follow-up work or global selection | Use `gb.scatter` for finite expansion and `gb.reduce_run` for a barrier | Priority, termination, deduplication and global ranking |
| Python decisions around small device transforms | Host process stages around a [coalescing CUDA stage](coalescing.md) | Results per item, padded frequency axes and pure device calls |
| Stateful live stream, training loop or native runtime | Move offline preparation, replay and evaluation first | Keep the original clock, state transitions and resource owner |

Executor replacement adds telemetry. It leaves submission volume under application control. Replace lists of futures with bounded iteration. Only `gb.run` applies stage policies and admission. By default it yields results only. Supply `result_key=lambda part: part.source` to receive identity/result pairs without sending metadata through a compute stage.

## Establish the contract

1. Record an immutable input ID, logical offset, configuration version and seed. Derive random draws from stable logical IDs. Worker identity, completion order and split count can all vary.
2. Specify ownership. A read may include neighboring data. An output belongs to exactly one core interval. Define the anchor for a window, event or track, and how to reconcile a track spanning intervals.
3. Classify every boundary. A finite filter needs a halo. A resampler needs its global phase and delay. An adaptive tracker or optimizer can need the entire previous state. Keep dependent work serial per stream until a tested state transfer or associative summary exists.
4. Record reference outputs and timing for empty, small, skewed and large inputs. Include events on boundaries, exact ties, missing annotations, failed reads and conflicting retries. Measure cold startup separately from sustained processing.

## Worked port from whole files to bounded transforms

This Linux example reads native-endian float32 files and counts the strongest frequency bin in each complete rectangular frame. Each file gets its own histogram. Install Gateburner with the DSP extra and save the code as `frames.py`. Run `python frames.py FILE ...`. Use the same input only once per invocation. For CUDA install a compatible CuPy build. The GPU extra adds monitoring.

```python
from pathlib import Path
import sys

import numpy as np
import gateburner as gb
from gateburner import workspace as ws

WIDTH, HOP = 1024, 512
BYTES = np.dtype(np.float32).itemsize


def frame_count(path):
    samples, tail = divmod(path.stat().st_size, BYTES)
    if tail:
        raise ValueError(f"partial sample in {path}")
    return max(0, 1 + (samples - WIDTH) // HOP)


def extra(part):
    first, stop = part.core_range
    count = stop - first
    tail = (WIDTH - HOP) * BYTES
    return (
        tail
        + ws.tensor((count, WIDTH))
        + ws.fft(WIDTH, count, real=True, power=True)
        + ws.tensor((count,), "int64")
    )


@gb.stage(executor="thread", workspace=lambda part: (WIDTH - HOP) * BYTES)
def read(part):
    first, stop = part.core_range
    length = (stop - first - 1) * HOP + WIDTH
    data = np.fromfile(part.source, dtype=np.float32,
                       count=length, offset=first * HOP * BYTES)
    if data.size != length:
        raise EOFError(part.source)
    return data


@gb.stage(device="auto", executor="thread", workspace=extra)
def peaks(samples, ctx):
    xp = ctx.xp
    data = ctx.asarray(samples)
    frames = xp.lib.stride_tricks.sliding_window_view(data, WIDTH)[::HOP]
    power = ctx.fft.power(xp.ascontiguousarray(frames))
    return ctx.host(xp.argmax(power, axis=1))


def histograms(paths, **options):
    totals = {p: np.zeros(WIDTH // 2 + 1, dtype=np.int64) for p in paths}
    parts = gb.partition(totals, length=frame_count, size=2048,
                         minimum=1, sample_bytes=HOP * BYTES)
    for path, bins in gb.run(parts, read, peaks, result_key=lambda p: p.source,
                             label=lambda p: f"{p.source.name} {p.core_range}", **options):
        totals[path] += np.bincount(bins, minlength=len(totals[path]))
    return totals


if __name__ == "__main__":
    for name, counts in histograms(map(Path, sys.argv[1:])).items():
        print(name, counts.tolist())
```

Partition **frame numbers** here. A core of `k` frames reads `k * HOP + WIDTH - HOP` samples. This carries the last partial hop into the read without duplicating a decision. A file shorter than one frame produces a zero histogram. Check that every histogram sums to `frame_count(path)`, and compare every bin with a whole-file transform. Use well-separated peaks for exact tests and specify a decision policy for nearly equal powers.

For sample-based kernels, use `alignment` and `overlap`, read `part.read_range`, convert local positions to absolute offsets and filter with `part.owns(offset)`. A partition cycles through up to `active` sources. Even ordered delivery follows that interleaving. A writer requiring contiguous files must group by ID and offset or write disjoint ranges. For millions of files, persist partial aggregates instead of keeping one histogram per file.

## Scale to a corpus of independent files

Stream the manifest once. Pass paths and immutable versions, open each file in its worker and return compact diagnostics. For independent translation or compilation, install the `isolate` extra and pass an importable function as `lift`. The function takes one descriptor and returns a JSON record. Call this adapter under a main guard.

```python
import gateburner as gb

def sweep(records, lift, database, revision, seconds, workers, window):
    stage = gb.Stage(lift, timeout=seconds,
                     on_timeout=lambda item: {"status": "timeout"})
    with gb.Checkpoint(database) as db:
        yield from db.run(records, stage, workers=workers, window=window,
                          key=lambda item: f"{revision}/{item.digest}/{item.path}",
                          label=lambda item: str(item.path))
```

Include configuration and toolchain in the revision. A returned timeout record is committed. Omit the handler to propagate timeouts and leave work pending. Handle expected per-file failures inside the worker. Isolation replaces timed-out CPU workers and requires independent jobs without affinity, shared buffers or declared resources. Manage descendant processes separately. Budget compiler threads, temporary files and child memory.

Unbound work stays available to idle workers. There is no private backlog to steal from. A busy affinity owner can be skipped for another ready key inside the window. A window filled by one key still limits concurrency. Interleave keys at the source and pin only stateful stages. No scheduler can redistribute the remainder of a running call. Partition a dominant file before dispatch where the algorithm permits it.

Use a local database with one coordinator. Replay the manifest after interruption. Read `db.items()` for a complete report including earlier commits. Use fixed descriptors for checkpointed work and publish external artifacts idempotently. See [batching, joins and recovery](flow.md).

## Translate the expensive parts

### Decide what travels

Pass paths, offsets, shape and identity into the run. A blocking producer can use `streaming=True` with a bounded, interruptible read. One pending input can exist before admission. Decode after admission if decoded objects are large. Use CPU threads for I/O or tested GIL-releasing kernels and processes for Python-heavy independent work. Put process callables at module scope and use a main guard. Pass reusable setup through `initializer` and `initargs`. Limit native thread pools before importing libraries.

A serial producer that reuses storage can feed a CPU process stage declared with `shared=True`. Gateburner snapshots protocol 5 buffers before the preceding thread returns. Budget the snapshot, metadata and any copy-on-write pages. Ordinary future results need their own stable storage. Never return a scratch view that the next task can overwrite.

### Keep a compute region together

Use `ctx.asarray` once at entry, `ctx.xp` and `ctx.fft` inside, then `ctx.host` once at the last device stage. Specify integer and boolean dtypes explicitly when uploading indices and masks. Strict consecutive CUDA stages reject host buffers and tracked downloads. Put bulky host metadata outside the device chain and rejoin on stable IDs. Preserve transfer and synchronization boundaries when interoperating with a native library.

Declare cached models or coefficients with `@gb.resource(nbytes=...)` and list them in the stage's `resources`. A cache belongs to a worker context. A concurrency limit of one serializes calls but does **not** pin a stage to a particular thread in a shared pool. For stable ownership, set `affinity=` on the stage and use a managed context manager as shown in [worker lifetime](lanes.md). Treat named `ctx.workspace` buffers as borrowed.

Use single precision by default. Test edge decisions at large absolute coordinates and at small separations. Preserve integer offsets, subtract a common origin before narrowing where valid, or isolate `precision="double"` in the smallest justified stage. Document a counterexample in its tests. Check thresholds, order and ties as well as numerical tolerance.

### Route using measured costs

For `device="auto"`, use `placement=gb.Placement(weight, samples)` on the run. Measure repeated `(size, cpu_seconds, cuda_seconds)` triples on representative hardware including staging, synchronization and download. Compute size from the original descriptor with `weight`. Gateburner interpolates the difference between median times, clamps beyond the measured range and chooses CPU on ties. A custom placement callback can return `"cpu"` or `"cuda"` directly.

All mixed stages follow the same decision per item. Fixed stages keep their device. Budget both sets of resident resources and keep affinity outside mixed stages. With no usable CUDA backend or an explicit zero GPU budget, automatic stages use CPU. For PyTorch kernels install PyTorch and use `backend="torch"` with tensor operations on `ctx.xp`. Validate CPU and device implementations independently. Run one application process per assigned device for multi-device sharding.

### Fit the work before dispatch

Count bytes for the read, overlapping live inputs and outputs, materialized views, transform scratch, model activations and any host snapshot. A broadcast of shapes `(m, 1)` and `(1, n)` can create a dense `m * n` result for **each** intermediate. Bound candidate pairs separately from file length.

- `workspace=` receives the original descriptor, including after a split. Return additional bytes on the resolved device or a `gb.Cost` for both. The scheduler takes the component-wise maximum across stages. Include earlier intermediates still alive at the peak.
- The frame example counts the raw hop payload, an extra tail, packed frames, spectrum, power and indices. Add plan scratch and deployment headroom. It illustrates sizing and cannot predict every allocator or library workspace.
- A run-level `estimate=` replaces automatic item sizing. Include the full live path. Reserve persistent replicas separately. Set `budget=gb.Cost(host=..., gpu=...)` in bytes. A zero GPU allowance cannot admit a positive CUDA request.
- `window` bounds in-flight items including results withheld for ordering. `minimum` permits aligned subdivision of a `Part`. A final tail can be shorter. Arbitrary batches and failed kernels are never split and retried automatically.
- Bound application caches, input queues, result maps and the destination writer independently. A reservation ends at delivery. A consumer retaining every result can still exhaust memory.

### Preserve reduction semantics

| Pattern | Safe decomposition | Acceptance test |
| --- | --- | --- |
| Sparse matching or truth scoring | Index by coarse bins, deduplicate pairs, tile crowded bins, reduce by largest positive area and earliest original row. Keep all positive backers independently. Merge overlapping intervals before measuring coverage. | Compare winner IDs, backer order, unknown-only matches, coverage, global denominators and complete reports |
| Multi-pass detection or calibration | Reduce local sufficient statistics, freeze the global threshold, reread or use a bounded intermediate store | Compare with a single global reference, including quiet segments and threshold ties |
| Synthetic scenes or parameter grids | Group compatible shapes by byte cost, seed by logical draw, reuse invariant tables, scatter by stable ID | Reorder workers and split batches. Check determinism or the declared statistical contract |
| Candidate search and optimization | Deduplicate equivalent queries before dispatch, retain inverse indices, return compact costs, update the frontier centrally | Compare winners, ties, stopping rule and number of unique evaluations |
| Video, telemetry or packet replay | Partition at independently decodable boundaries, preroll temporal history and trim by presentation time | Compare timestamps, dropped frames, state resets and final flush |
| Dataset construction and promotion | Write immutable shards under temporary IDs, validate checksums and counts, then commit a manifest from a single owner | Interrupt and resume with a missing shard, a duplicate result and a failed validation |

For non-associative reductions choose a stable order and a defined accumulation type. Split points can change floating-point grouping even with `ordered=True`. Avoid splitting a stateful compressed stream at arbitrary byte offsets. A per-source pool limit alone cannot enforce state affinity.

## Analyze completed work while recording continues

Give capture first claim on resources. Keep the device reader, clock, control loop, encoder, sidecar writer and integrity checks in the capture service. Run one analysis supervisor in a **separate process**. Let it work on accepted segment A while capture writes B. The recorder must be able to finish B even if analysis is suspended, killed or out of memory.

```text
device → capture buffers → encoder + frame log → immutable segment → accepted manifest
                                                                          ↓
                           committed results ← bounded analysis ← pending IDs
```

### Publish a safe handoff

1. Rotate at an independently decodable boundary or finish a recording. Closing an encoder's input pipe only requests a flush. Verify encoder exit, media and index completeness, stream identity, sequence continuity and the application quality verdict. Publish the accepted manifest atomically **after** any rejection or replacement decision. If those checks are only available at session end, overlap whole sessions first.
2. Identify work by session, generation, half-open sequence range and analysis version. Retain the immutable media and timing log until acknowledgment. A reused filename can point at another generation. Treat an overlap at a roll as context and count each source frame once using the capture clock and sequence, including wrap and reset rules.
3. A notification carries a small ID and may be coalesced or lost. Never wait for analysis queue space on the capture path. Reconcile accepted manifests against committed results at startup and after missed events. Use an independent durable cursor or ledger. Acknowledge only after committing a result for the correct generation.
4. If analysis needs a future reference frame, schedule independent features now and hold final alignment or scoring for the closing reference. Keep provisional results separate. Do not allow an analysis failure to invalidate a good recording.

### Reserve capacity before admitting analysis

Measure a capture-only run at the highest supported rate, including rotations, encoder flush, bursts, worst supported storage latency and overlapping outputs. Preallocate the recorder's buffers and required device resources before warming analysis. Derive the analysis ceiling from the usable allocation minus capture's peak requirement and explicit safety headroom. Use independent limits for CPU slots, host bytes, device bytes and storage traffic. If any required allowance is exhausted, leave the work pending. Passing zero workers or forcing one worker would defeat that policy.

| Resource | Capture protection outside Gateburner | Analysis controls |
| --- | --- | --- |
| CPU | Allocate disjoint CPU sets where possible. Include device servicing, playback, native codec threads and writer work. | Constrain the analysis process before starting its pool. Set `workers` from the remaining slots and cap native library threads. |
| Host memory | Reserve the full capture ring, writer backlog, encoder, temporary overlap and storage buffers. Isolate the analysis process with its own memory limits. | Set the host budget below that limit to leave room for process startup, untracked caches, client queues and outputs. |
| GPU | Prefer a dedicated device or a supported hardware partition for hard isolation. Reserve encoder surfaces and contexts as well as compute memory. | Restrict device visibility before initialization, bound device bytes, limit CUDA stage concurrency and shorten batches. Use explicit CPU stages or defer analysis if sharing cannot meet capture deadlines. |
| Storage | Protect sequential writes and free space for the remaining recording. Separate analysis reads or limit their bandwidth. | Queue descriptors on disk, bound read-ahead and write compact results. Defer reads under writer pressure. |

`workers` and `gb.Cost` cap one run. They do not reserve CPUs, VRAM, GPU execution time, codec engines or I/O bandwidth against other processes. A CUDA concurrency limit cannot preempt a launched kernel. Keep the recorder outside the analysis failure domain.

### Control the backlog

Create one inbox and control per live run in the analysis process. Start a supervisor thread to call these hooks from recorder notifications. The manifest is the durable source of accepted descriptors. The inbox is a bounded wake-up path.

```python
import gateburner as gb

feed = gb.Inbox(32)
control = gb.Control(pressure="awaiting telemetry")

def heartbeat(report):
    control.capture(free_slots=report.free_slots, rate=report.arrivals_per_second,
                    drain=report.max_drain_seconds, ttl=report.heartbeat_lifetime,
                    fault=report.fault, workers=report.protected_workers,
                    cuda=report.protected_cuda_slots, memory=report.reserved_bytes,
                    external=report.live_bytes, window=report.analysis_window)

def accepted(segment):
    return feed.offer(segment)

def finished():
    control.update()
    feed.close()

def analyze_live(database, manifest, analyze, key, workers, budget):
    with gb.Checkpoint(database) as db:
        yield from db.run(feed, analyze, key=key, control=control,
                          workers=workers, budget=budget)
        yield from db.run(manifest(), analyze, key=key,
                          workers=workers, budget=budget)
```

- Call `accepted` only after durable publication. A false return leaves the segment for reconciliation. Keep the heartbeat independent of analysis and delivery. Call `finished` after final flush and the last notification. Consume the generator through completion.
- Each heartbeat replaces the entire snapshot. Slot counts are **withheld** from pool capacity. The window caps admitted items. Supply separate `gb.Cost` values for reserved headroom and measured external bytes. Alternatively use a fast run-level `external=lambda: gb.Cost(...)` for other allocations. Avoid counting the same bytes twice.
- A fault, expired heartbeat or time to fill at or below the heartbeat lifetime plus worst-case drain time pauses admission. Admitted work can drain and resident resources stay allocated. Protect memory before device startup. If drain time has no safe bound, isolate the competing resource.
- Inspect `job.json` during capture for control state, inbox rejections and queue age. Compare the accepted manifest with committed keys. A permanent `control.cancel()` or run-level `timeout=` requests cooperative termination. Use interruptible I/O and close partially consumed iterators. A blocked native call may still require process supervision.

Validate on the target recorder with capture alone and with concurrent analysis. Induce slow writes, delayed encodes, an analysis crash, lost notifications and a full analysis queue. Require zero additional sequence gaps, error flags and missed deadlines, correct overlap attribution, and identical final results after catch-up. Verify that an analysis result commits before recording ends. Report both recording integrity and time from capture end to final result. An offline replay benchmark cannot establish either guarantee.

## Verify and operate

Install the dev extra and configure [stage checks](checks.md) with consumer source roots and representative tests. Include an actual scheduled run and direct kernel tests. Keep an intentional CPU reference separate from accelerated code.

```sh
gateburner check --static
gateburner check
gateburner check --baseline /path/to/known-good/kernel-allocations.jsonl
gateburner explain PROFILE
gateburner workers PROFILE
gateburner stack PROFILE PID
```

Use matching environments and test selectors for the allocation baseline. Exercise both CPU fallback and explicit CUDA on a GPU runner. Verify which device actually ran. The [dynamic audit](runtime.md) instruments exercised Python paths during development. Native calls, opaque containers and other threads can escape it. Profile performance with the audit disabled.

| Symptom during a run | Evidence to collect | Next experiment |
| --- | --- | --- |
| Long tail | Labels, per-stage queue and maximum service time, last `gb.progress` update | Split the dominant logical item or isolate a serial dependency |
| Low utilization | Queue depth, service time, worker CPU, device activity, input and writer timing | Separate source starvation, serialization and downstream backpressure |
| Apparent hang | Live task age, progress, stack and external service logs | Distinguish blocked I/O, unavailable service slots and native execution. Set application deadlines |
| Memory failure | Admission reason, cgroup kill delta, worker high water, retained bytes, per-task allocation and transfer counters | Reproduce one labeled item, then vary window, replica count and chunk geometry independently |
| GPU slower than CPU | Cold and warm runs, bytes transferred, synchronization count and end-to-end throughput | Keep tiny or sparse work on CPU, batch compatible work, reduce before download |

Use fresh private profile directories. Labels, stacks and exceptions can expose data. The scheduler snapshot advances at scheduling transitions. Pool sampling continues independently. Stage occupancy measures completed worker calls. Asynchronous device work may be charged to a later synchronization. Device utilization includes other workloads. See [utilization](utilization.md), [memory planning](workspace.md) and [CUDA counters](gpu.md).

## Check the migration boundary

| Pipeline | Mechanical change | Application-owned acceptance test |
| --- | --- | --- |
| Multi-pass spectral analysis | Partition owned frames and reduce each pass before expanding follow-ups | Compare reset boundaries, global peaks and tail frames |
| Detector triage and truth scoring | Batch by padded bytes and shape, scatter candidates and join by source | Match empty groups, score ties and promotion decisions |
| Live acquisition | Reserve slots and bytes, checkpoint accepted segments and reconcile the manifest | Verify capture integrity under induced writer stalls |
| Synthetic dataset generation | Seed by immutable ID and dispatch compatible tensor batches per device | Compare shards across worker counts and restarts |
| Parameter sweeps | Separate single-precision transforms from justified double-precision stages | Check decisions near numerical boundaries |
| Independent file translation | Stream descriptors into isolated CPU stages with per-file checkpoints | Replay failures and verify every input has a disposition |
| Sparse lookup | Deduplicate keys before placement and scatter compact values by inverse index | Match repeated keys and empty queries |
| Ranked search | Reduce each bounded round before committing the next candidate set | Preserve deterministic priority, stopping rules and proof budget |
| Service validation | Bound offline matrix jobs and manage leases per worker | Keep live service deadlines and cleanup with the service owner |

Keep online training, arbitrary dynamic priority queues and hard real-time acquisition under application control. Validate one stage boundary at a time against the original implementation before widening concurrency.
