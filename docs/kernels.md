# Numba kernels

Install `gateburner[numba]` to compile one scalar source for the CPU and CUDA. CUDA
launches also need CuPy. Numba's bundled `numba.cuda` and the separate `numba-cuda`
package both work.

```python
import gateburner as gb
from gateburner.kernels import Kernel, fmin, source

@source(inline=True)
def clip(x, limit):
    return fmin(x, limit)

@source
def energy(samples, out, limit, i):
    total = 0.0
    for j in range(samples.shape[0]):
        total += clip(samples[j, i], limit) ** 2
    out[i] = total

ENERGY = Kernel(energy, wide=("out",))

def total_energy(batch, ctx):
    samples = ctx.asarray(batch)
    out = ctx.xp.zeros(samples.shape[1])
    ctx.launch(ENERGY, samples.shape[1], samples, out, 0.5)
    return ctx.host(out)
```

A `Kernel` runs its source once per item, with the item index as the last argument.
Results are written into the arrays passed in. `ctx.launch` checks that arrays are
resident on the context's device, and refuses double-precision ones in a
single-precision context unless `wide` names them. Python floats are passed at the
context's precision, again unless named. It joins CuPy's current stream and
returns before a CUDA launch completes. CPU loops keep to the worker's native thread
allowance, which is one unless `native_threads` raises it.

## Sources

`source` returns the ordinary `numba.njit` build, so a source can be called from Python
and from other compiled functions, and `py_func` is the original. `inline=True` applies
Numba's `inline="always"` on the CPU. Without Numba installed it returns the function
unchanged.

- Define what a source reads above it. A late global raises `NameError`.
- Import `nextafter`, `fmin` and `fmax` from `gateburner.kernels`. Numba's bundled CUDA
  target rejects NumPy's versions and the builtin `min` and `max`.
- Module-level arrays are compiled in as constants. CUDA caps constant data at 64 KB per
  kernel. Past that, call `share(table)` to give `numba-cuda` one device array instead. A
  kernel using a shared table compiles again in every process, since it cannot be cached
  on disk. The bundled target cannot share, so pass large tables as arguments there.

`sources(module)` lists what a project registered, for its own lint.

## Launches of another shape

Write the loop or grid by hand when one index is not enough. `host` replaces
`numba.njit(cache=True)` and `grid` replaces `cuda.jit(cache=True)`. In a `grid`, sources
resolve to their device builds.

```python
from numba import cuda, prange
from gateburner.kernels import grid, host

@host(parallel=True)
def energies(samples, out, limit):
    for i in prange(samples.shape[1]):
        energy(samples, out, limit, i)

@grid
def energies_cuda(samples, out, limit):
    b, i = cuda.grid(2)
    if b < samples.shape[0] and i < samples.shape[2]:
        energy(samples[b], out[b], limit, i)
```

`grid` builds device code when it is applied, so keep it out of modules imported on hosts
without CUDA. `device(fn)` returns the device build itself.

## Disk cache

Numba keys its cache on the file that defines a function, and so reuses a stale build
after an edit to something inlined from another file. Everything compiled here is keyed
on the code, constants and arrays it freezes in, from any module, including plain `njit`
functions it calls. A kernel that uses a shared device table is not cached on disk.

## Testing without a GPU

Set `NUMBA_ENABLE_CUDASIM=1` before importing Numba and call `kernel.entry("cuda")[grid,
block](*args, count)` with NumPy arrays. The simulator has no streams, so `ctx.launch`
does not run there.
