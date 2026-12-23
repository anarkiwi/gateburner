# Planning peak memory

Install the DSP extra for shape arithmetic. A stage's optional `workspace`
callable receives the original input descriptor in the coordinator, including
after every split. Return additional live bytes on the resolved device or
a `gb.Cost(host=..., gpu=...)` for both pools. Include live intermediates from
preceding stages. Admission adds the largest per-resource requirement across
sequential stages to the input and its possible upload. Persistent resources
are reserved separately. A run-level `estimate` replaces this calculation.

```python
from gateburner import workspace as ws

def scratch(batch):
    frames, bins = batch.shape
    return ws.fft(bins, frames, power=True)

transform = gb.Stage(spectrum, device="auto", context=True, workspace=scratch)
```

Here the input is an already framed complex64 array. Include a materialized
window plane with `ws.windows` if applying a taper. A view alone costs no
additional data storage. Use `tensor` or `broadcast` per simultaneously live
plane. `resample` counts the polyphase output and `convolution` the full linear
output. Supply plan scratch, padding and other algorithm-specific intermediates
explicitly. For inference supply output shapes, dtypes, peak activation bytes
and scratch. These sizes exclude allocator rounding and undeclared native
allocations. Compare estimates with observed peaks in the live profile.

Strict consecutive CUDA stages keep array payloads on device. A download via
`ctx.host` or a nonempty host buffer at that boundary fails. Download at the
last CUDA stage before CPU work. Checks cover the standard containers handled
by `footprint`. Opaque objects require application checks.

For windowed transforms, `ws.frame_power(frames, length, dtype="complex64")`
counts the tapered plane, spectrum and power together. Pass the total number
of frames across all leading axes and the tapered sample dtype. Real inputs
use the one-sided FFT size. Include the taper separately as a resource or
workspace and supply any FFT plan bytes via `scratch=`.
