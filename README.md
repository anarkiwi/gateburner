# Gateburner

Linux thread and process pools with live worker diagnostics, bounded incremental scheduling and optional NVIDIA memory telemetry. Requires Python 3.12+.

```sh
python -m pip install -e '.[gpu]'
python -m examples.replay ARCHIVE PROFILE --jobs 4
gateburner status PROFILE
gateburner stack PROFILE PID
```

The example requires Syncsummoner. Use a fresh profile directory per run. For CPU-only installation omit the GPU extra.

See [integration and troubleshooting](docs/profiling.md) and [PySayMe checks](docs/efficiency.md).
