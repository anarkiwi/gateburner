# Development checks

Install the test extra and run `bash tools/efficiency.sh main` with a local
baseline ref. Without a ref this collects current allocation facts and
runs all gates except the before/after comparison. Pull requests compare
with the PR base. JSONL evidence stays under `build/`.

- PySayMe traces an FFT energy calculation both inline and through the
  spawned executor. The check requires a child FFT trace and rejects
  repeated expensive operations on identical inputs within a test.
- Returned array verdicts include proven unnecessary width, replicated
  buffers and retained views. The example also requires a float32
  result. Narrowing is evidence based, so a double intermediate with
  genuinely different values does not automatically fail.
- Inline probes perturb the returned power bins and rerun the consumer
  to detect unused output. Probes cannot follow a spawned worker. Keep
  a direct kernel test for every pipeline you want to probe.
- Memray records the incremental executor and FFT tests twice on each revision,
  including child allocations. Both sides use the system allocator so
  allocation sites see individual requests instead of Python pool
  refills. The same tests and inputs exercise both library revisions. PySayMe
  compares like-for-like test, function and source-site metrics using its
  noise and size policy. Added and removed sites remain in `build/deltas.jsonl`
  for inspection. The gate relies on enclosing metrics for new sites because
  extraction into a helper can move an unchanged allocation to a new key.

For another pipeline, run both inline and spawned tests with the same
plugin flags as the script. Include the consumer module in the project's
PySayMe roots. Use fresh inputs and check the worker trace names the
expected operation. These checks exercise CPU work in the selected tests.
They do not measure CUDA allocator churn or instrument normal jobs.
