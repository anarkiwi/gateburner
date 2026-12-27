# Batching between stages

A process stage suits Python decisions and a CUDA stage must run on threads. When
each item needs only a small transform, give the device stage a `gb.Coalesce`
policy. It merges requests from many items into one call and returns every result
to its own item, so host processes sit on both sides of large device batches.

```python
from operator import itemgetter
import numpy as np
import gateburner as gb

SIZES = gb.Sizes.octaves(256, 65536)

def decide(seed):
    rng = np.random.default_rng(seed)
    waves = [rng.standard_normal(n, dtype=np.float32) for n in rng.integers(100, 60000, seed % 5)]
    return {"seed": seed, "waves": waves}

def spectra(waves, ctx):
    plane = ctx.collate(waves, SIZES)
    power = ctx.fft.power(plane)
    return ctx.split(power, [len(wave) // 2 + 1 for wave in waves])

def conclude(job):
    return job["seed"], [int(np.argmax(power)) for power in job["waves"]]

transform = gb.Stage(
    spectra, device="cuda", backend="torch", context=True,
    workspace=lambda waves: 4 * sum(map(SIZES.nbytes, waves)),
    coalesce=gb.Coalesce(
        64 << 20, key=SIZES.key, nbytes=SIZES.nbytes, max_wait=0.02,
        requests=itemgetter("waves"),
        combine=lambda job, results: {**job, "waves": results},
    ),
)

if __name__ == "__main__":
    for seed, peaks in gb.run(range(1000), decide, transform, conclude, ordered=True):
        print(seed, peaks)
```

The stage function receives a list of requests and returns one result per request
in the same order. It works on any device, with `executor="thread"` or a process on
the CPU, and anywhere in a pipeline.

## Policy

| Field | Meaning |
| --- | --- |
| `limit` | Bytes per batch. A larger single request travels alone |
| `key` | Requests merge only when their keys are equal. By default all merge |
| `nbytes` | Bytes charged for a request, by default its array payload |
| `max_items` | Requests per batch |
| `max_wait` | Seconds before a partial batch leaves when a slot is free |
| `requests` | Extracts an item's requests. By default the item is one request |
| `combine` | Builds the item's next value from its old value and results, by default the list of results |

These callables run in the coordinator and need not be importable. Keep them cheap.
An item without requests skips the call and `combine` receives an empty list. With
`gb.scatter` each child is an item, and a parent without children still emits nothing.
Ordering and `result_key` follow items, whatever batches their requests joined.

A batch leaves when it is `full`, after its `wait`, at the `end` of the input, or
when the pipeline is `idle` because the window or admission stops anything else from
arriving. The last rule means that a narrow window cannot deadlock, but it cannot fill
batches either. The default window grows with `max_items` when items are single
requests. Otherwise choose one that holds several batches of requests.

## Padding

Torch and CuPy keep one FFT plan per shape, including the number of rows. `gb.Sizes`
bounds the lengths. `octaves(smallest, largest, steps)` gives 1, 2 or 4 sizes per
octave with prime factors up to 7. `Sizes([...])` takes explicit lengths. Use its
`key` and `nbytes` for the policy when requests are arrays, or call them on the array
inside a larger request.

`ctx.collate(arrays, sizes)` stacks arrays into page-locked storage, pads the last
axis with zeros and uploads it at the context's precision. On CUDA it also pads the
rows to two sizes per octave. `ctx.split(batch, lengths)` downloads once and returns
each row trimmed to its length. Pass a row count to keep rows whole. Padding changes
the bins of a transform, so interpret frequencies by the padded length.

## Transfers

A coalescing CUDA stage defaults to `concurrency=2`. Each call runs on a stream of its
own when the neighbouring stages are on the host, so one batch transfers while another
computes. Allocators cache blocks per stream, so calls hand their stream on when they
end and a pool never holds more streams than calls at once. Page-locked blocks come
from the library's pool and are reused.
Arrays larger than a pipe leave a process worker through shared memory. `collate`
reads them in place. `split` downloads the rows for a following process stage straight
into page-locked shared memory. Rows of several dimensions that are trimmed are
gathered from staging instead.

That memory is reused, as fresh pages cost more than the transfer. A worker locks the
file it maps, and the lock ends when its last array is gone or the process dies, so a
block is written again only once nobody reads it. Idle blocks hold no more than the
most in use at once. They are released when admission runs short of host memory and
when the run ends.

Each payload in flight holds a file descriptor. Past half of
`ulimit -n` the pipeline falls back to pickling, so raise it for wide windows.
Return rows from `ctx.split` or other arrays that own their storage.

## Memory

Items on this path reserve no device memory for the coalescing stage. Each batch
reserves its own when it is sent: twice its bytes on the host for staging, its bytes
on the device for the upload, and the stage's `workspace`. For a coalescing stage
`workspace` receives the list of requests and returns device bytes or a `gb.Cost`,
including results and FFT scratch. Without it a result as large as the input is assumed.
Row padding is already included. A smooth length needs up to one extra plane of
scratch and a large prime several. A batch that does not fit waits for running
batches, then shrinks. A single request beyond the limit raises MemoryError.

An out-of-memory batch is halved and retried alone after cached blocks and plans are
released. Later batches stay below the size that fitted. With `on_error`, a batch that
fails for another reason is also halved until the failing request is found. The
handler receives that request and returns its result. A coalescing stage may therefore
run a request more than once and must have no side effects. Policy violations always
end the run.

## Plan cache

Torch caches 4096 plans per device. Their work areas belong to its allocator, but each
plan also holds device tables outside it, which are largest for long prime lengths.
A CUDA `gb.TensorContext` lowers that stock limit to 64. A limit set by the
application is kept. Choose another with `plan_cache` on the stage or context. The
limit applies to the whole process. CuPy keeps its own default of 16 per thread unless
`plan_cache` is given. Plans made through `ctx.fft` count as retained worker memory.
With an explicit GPU budget, idle allocator blocks beyond it are returned to the driver.

## Diagnostics

`gateburner status PROFILE` prints batches, mean fill, flush reasons, the wait of each
request and the number of divided batches. `explain` adds a suggestion when batches
are less than half full. `job.json` holds the same figures under `coalesce` and the
allocator's live and reserved bytes under `device`.

`python -m examples.coalesced` [compares](../examples/coalesced.py) one combined CUDA
stage with host, coalesced CUDA and host stages. It checks that results agree and
reports throughput, device utilization, memory and plan count.
