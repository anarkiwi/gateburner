# Stage policy

Install the dev extra. Select representative direct CPU kernel and consumer tests
for probes. Include spawned tests separately when checking worker traces.

```toml
[tool.gateburner]
roots = ["detector"]
tests = ["tests/test_kernels.py"]

[tool.pysayme]
roots = ["detector", "tests"]
trace-memory = true
trace-output = "build/trace.jsonl"
trace-tests = true
```

```sh
gateburner check --static
gateburner check
gateburner check --baseline /baseline/kernel-allocations.jsonl
```

Static discovery scans decorated stages and directly called same-module helpers.
It resolves direct imports and simple aliases, flags CPU FFTs under auto or CUDA,
untracked device transfers, nested pools and double precision. Declare reference stages with `device="cpu", precision="double"`.
The optional device and precision fields under tool.gateburner set static audit
defaults for unspecified options. They do not change execution policy.

The full check adds PySayMe behaviour, vectorization, repeated computation,
returned arrays, unused outputs and twice-sampled Memray facts. Supply a
baseline from the same test selectors and runtime to gate allocation regressions.
The standalone module mode described in [backend](backend.md) remains available.
Source checks cannot resolve dynamically loaded code, arbitrary aliasing, every
dtype promotion, or distinguish every parameterless get method from a transfer.
Use numerical tests and runtime diagnostics alongside static checks.

### Double precision

Two rules hold in every scope checked at single precision:

- **No double dtype.** A reference to one is refused on any namespace, as in
  `torch.float64`, `xp.complex128` or `getattr(xp, "float64")`. So are `double()`
  and `cdouble()`, and a double string or builtin where a call takes a dtype.
  Comparisons, annotations and `isinstance` tests may name one.
- **No untyped device transfer.** A raw move must state the dtype that arrives.
  This covers `as_tensor`, `tensor` and `asarray` with a device, `cuda()`,
  `to(device)`, and `asarray` on CuPy or a context's `xp`. Use `ctx.asarray`,
  pass a dtype as in `x.to(device, torch.float32)`, or narrow in the same
  expression as in `torch.from_numpy(x.astype(np.float32)).cuda()`.
  `dtype=x.dtype` states no single dtype. Indices and masks need theirs stated.

A dtype held in a variable the check cannot resolve is not a double dtype to the
first rule and states nothing to the second. `xp.asarray(x)` without a device
passes on a namespace taken from an array, as it may be a host one.

At runtime `ctx.asarray` narrows by default. Single-precision stages refuse a wide
dtype requested from the context, device doubles at input, output and download, and
a double Torch default dtype. These checks run once per transfer or stage call. A
device double made and consumed inside a stage is left to the
[runtime audit](runtime.md).

Before dispatch, `gb.run` checks source-backed stage functions and declared
resource factories. A helper decorated with an explicit precision sets the
precision for its own body. Calling it inline does not switch devices. The
runtime also rejects wide arrays in nested single-precision outputs and
device arrays at CPU stage boundaries. Context operations check explicit
dtype requests. The raw executor APIs do not apply stage policies.

For mixed host and device code, `gb.DSP().stage(fn, strict=False)` permits
transfers while retaining the signal precision, FFT routing, source checks
and optional runtime audit. `gb.Stage(..., dsp=True)` enables the same checks
for an explicit device. Call transforms through `ctx.fft`. Use
`signal_output=operator.itemgetter("samples")` for a result containing signal
arrays alongside wide timestamp or frequency metadata. A selector returns the
signal leaves, with an empty tuple for a metadata-only result. Memory accounting
includes the whole result. A selector cannot relax FFT precision or placement.

For stages outside the DSP policy, `strict=False` disables runtime checks and
per-task CUDA hooks unless a cumulative allocation ceiling is requested.
Static CI still audits decorated stages.
Use `max_allocated=bytes_per_task` on a CUDA stage for a CuPy churn limit.
The CLI enables array tracing automatically for its pytest subprocess.
The [negative control suite](../tools/negative.sh) exercises PySayMe on
repeated FFTs, discarded results and increased copy volume.

### DSP application checks

Run `gateburner.policy.dsp_violations(path)` on each Python module in the
application, including offline controls and indirect worker callbacks. The
iterator reports file and line for direct transform calls, double dtypes including
those only compared or used as annotations, untyped device transfers,
implicit double allocations and NumPy operations that compute in double.
The check resolves imports and simple aliases. It cannot infer arbitrary
runtime types or inspect compiled libraries.

Use `with policy.scope():` around standalone DSP entry points. Stages enter
this scope automatically. Direct SciPy FFT dispatch raises inside the scope,
including calls from library helpers. Use `ctx.fft` or install a local SciPy
backend that forwards to it. Stage output errors include the path of the
offending array.

### Checking staged Python source

`gateburner.policy.precision_violations(source, filename="<unknown>")`
accepts text or Python source bytes and yields `PrecisionViolation` records
without importing the inspected module. Syntax errors propagate with the
supplied filename. Each record includes a one-based `line`, a `kind`, the
resolved `operation` or dtype and a hashable `fingerprint`.

Compare fingerprint counts per file using the same analyzer version on
both revisions. Fingerprints include the enclosing class and function names
and the offending expression without formatting or source positions.
Repeated expressions contribute separately. Comparisons and annotations
can refer to wide types. FFT placement and scheduling rules are excluded.
The check uses static bindings and cannot infer arbitrary runtime dtypes.

## Precision audits

Install Gateburner and pytest in the project environment. Declare the production
sources and pytest node IDs in pyproject.toml.

```toml
[tool.gateburner]
audit_paths = ["radio/dsp.py", "radio/kernels"]
audit_tests = ["tests/test_dsp.py::test_demodulate"]
audit_cuda_tests = ["tests/test_dsp.py::test_cuda"]
audit_functions."radio/dsp.py" = ["demodulate", "mix"]
```

Run `python -m gateburner audit` from the checkout root. It enables
`GATEBURNER_AUDIT=1`, runs CPU tests and adds configured CUDA probes on
Linux hosts with NVIDIA device nodes. Use `--cuda` to require the CUDA suite
alone. Failed or skipped tests, no observed typed results, or missing device
results for a CUDA run fail the command.

The audit instruments calls, binary arithmetic and unary expressions in imported
Python functions and classes under audit_paths. Optional audit_functions entries
select top-level functions in mixed-purpose files, for example to separate exact
clock metadata from sample arithmetic. NumPy, CuPy and Torch values are checked
before a later cast can hide a wide intermediate. Exercise actual DSP paths with
representative inputs. Unexecuted branches, native kernel internals and separate
worker processes are outside this observation boundary. Use explicit assertions
for contracts such as integer index preservation.

The static precision API also propagates known NumPy dtypes through assignments,
ufuncs and arithmetic using NumPy's type resolver. Dynamic input types require
runtime probes. No project source is executed by the static API.

Inferred promotions are checked by `precision_violations` and explicit stage
scans (`gateburner check --static`). The legacy `dsp_violations` inventory and
worker launch checks retain their explicit dtype and placement rules. Use
`gateburner audit` to verify data-dependent promotions during execution.
