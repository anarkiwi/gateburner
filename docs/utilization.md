# Finding a pipeline bottleneck

Run `gateburner explain PROFILE` to see the highest stage occupancy and
largest time-weighted queue. Add `--json` for the scheduler snapshot
and latest pool samples. Compare readings across several samples.

- Each stage reports throughput since job start. Mean and maximum service
  seconds measure successful calls inside the worker, including context
  setup and any output snapshot. Process argument transport, startup and
  result delivery are outside this clock. Asynchronous device work can
  outlive its submitting call.
- Stage busy percentage divides completed service seconds by elapsed job
  seconds times the stage concurrency limit. It can understate activity
  during long calls. Multiple stages can share the same pool.
- Mean wait measures admission or previous-stage completion through dispatch.
  Queue mean integrates depth over elapsed time, including pending items.
  A large queue behind a busy stage suggests constrained processing capacity.
  A large queue behind a lightly occupied stage can indicate contention for
  shared slots. Inspect input admission and blocked workers before resizing.
- Worker idle seconds count gaps from first task start through the latest
  live sample or last completion. A task waiting on I/O still occupies the
  worker. Compare CPU percentage and stack samples to distinguish this case.
- Optional NVML fields `gpu_pct` and `memory_io_pct` report device-wide engine
  and memory activity during the driver's sample interval. Other processes
  contribute. Memory I/O percentage measures time active, independent of
  allocated capacity. Missing fields indicate unavailable readings.
