# Live profiling

## Migrate an existing pool

Replace the executor import and retain the application’s submit calls, futures, progress reporting, initializer and spawn or forkserver context.

```python
from gateburner import ProcessPoolExecutor

with ProcessPoolExecutor(max_workers=workers) as pool:
    futures = [pool.submit(analyse, part) for part in parts]
```

Use an importable worker function and protect the entry point with
`if __name__ == "__main__"`. Gateburner defaults to spawn. Fork is unsafe
with a sampling thread. Loaded BLAS and OpenMP pools are limited to one
thread before the application initializer. Keep application controls for
libraries loaded later. Explicit worker counts override automatic affinity
and visible cgroup CPU quota detection.

The pool prints a status command to stderr. Set `profile_dir` to choose a
private, fresh directory on fast local storage. Snapshots include labels,
exception messages and process information. Stack files can contain paths.
Use only trusted profiles. The default label is the callable name. For
range-level attribution pass a parent-side callback such as
`label=lambda fn, args, kwargs: f"{args[0].path} at {args[0].start}"`.
Callbacks need not be pickleable. Executor map groups calls by chunksize,
so use submit or each for individual labels.

For Syncsummoner, install its dependencies in the same environment and run
`python -m examples.replay ARCHIVE PROFILE` from this checkout.
[The factory](../examples/replay.py) passes an executor to replay, preserves
OpenCV thread limits and labels each program. Replay supplies its own
worker count and still submits whole programs. This prototype does not
subdivide a program or change its measurements.

## Process a stream of partitions

```python
from gateburner import each

for part, result in each(analyse, partitions, label=lambda fn, a, kw: str(a[0])):
    write(part, result)
```

This pulls one job per available slot and yields in completion order with
a tqdm meter. Keep file offsets, overlap and output ownership in the reader.
For Sigmfalyzer, keep its chunks and current ordering logic and replace the
process executor import first. Its own bounded scheduling can remain in place.
Use `gateburner.progress("frames 1000-2000")` inside a worker at coarse
stage boundaries for additional detail. Avoid calls in inner loops.

## Diagnose a live job

1. Run `gateburner status PROFILE` from the same PID namespace. Check sample
   freshness, worker task ages, the last optional progress update, CPU use
   since the previous sample and helper processes. A long task alone does
   not establish a hang.
2. Use `gateburner stack PROFILE PID` on a live worker. Read `PROFILE/PID.stack`.
   Repeat to compare Python stacks. This reserves SIGUSR2 for faulthandler
   and requires Linux pidfd support. Do not replace that handler. Native
   calls show the Python frame that entered them.
3. For memory pressure compare coordinator RSS, worker RSS, process lifetime
   high-water marks and helper RSS. Shared pages may be counted repeatedly.
   The peak task is the first completed or failed task reporting that new
   process high-water mark. It can include initialization and retained memory.
   Check the cgroup memory limit and change in oom_kill since startup. Other
   processes may share the visible cgroup. A disappeared worker with an
   unfinished task is evidence of interruption, not proof of OOM.
4. With the GPU extra and NVML available, inspect device bytes used and
   compute allocations by driver PID. Driver PIDs can differ from container
   PIDs. GPU memory exhaustion may show up in the last task exception even
   when the kernel OOM counter is unchanged.
5. Use `gateburner status PROFILE --json` for automation. Compare records in
   `samples.jsonl.1` then `samples.jsonl` for growth over time. The default
   interval is one second, configurable with `interval=`. History rotates at
   4 MiB with one backup. On-demand stack dumps append separately.

A parent thread receives small task events over a Unix socket and samples
independently of completion. Workers can block if the profiler cannot drain
events, so keep the directory local. The latest snapshot is atomically
replaced. A killed coordinator leaves its last snapshot. Short spikes between
samples may be missed. Completed counts worker calls including raised
exceptions. Cancelled, unpickleable or interrupted tasks may never complete.
Normal shutdown also leaves exited PIDs in the final snapshot. Inspect the
phase alongside the process status. This profiler neither kills nor retries
tasks.

## Shared-process workers

Use `gateburner.ThreadPoolExecutor` for libraries that release the GIL or
share a device context. It accepts the same label, interval and profile
directory options as the process pool. The status report gives each thread's
Linux TID, CPU use and most recently sampled Python location. Use
`gateburner stack PROFILE TID` to see the sampled stack, newest frame first.
The coordinator owns RSS and device allocations for the whole process.
A thread has no independent memory high-water mark. Sampling in the same
interpreter can pause while a native call holds the GIL.
