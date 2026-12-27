"""Streams, staging, plans and exhaustion on a real device."""

from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import pytest

import gateburner as gb
from gateburner import transport

# pylint: disable=protected-access

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

pytestmark = pytest.mark.cuda


def test_batches_overlap_on_private_streams(tmp_path, monkeypatch):
    """Two batches are in flight, each worker with its own stream and pooled staging."""
    streams = set()
    blocks = []
    staging = gb.TensorContext._staging

    def record(ctx, shape, dtype):
        staged, plane = staging(ctx, shape, dtype)
        assert staged.is_pinned()
        blocks.append(staged.data_ptr())
        return staged, plane

    monkeypatch.setattr(gb.TensorContext, "_staging", record)

    def work(waves, ctx):
        streams.add(torch.cuda.current_stream().stream_id)
        return ctx.split(ctx.collate(waves) * 2, len(waves))

    merged = gb.Stage(
        work,
        device="cuda",
        backend="torch",
        context=True,
        coalesce=gb.Coalesce(1 << 21, max_items=8),
    )
    waves = (np.full(1 << 16, n, "float32") for n in range(200))
    got = list(gb.run(waves, merged, ordered=True, workers=2, profile_dir=tmp_path))
    assert [int(wave[-1]) for wave in got] == [2 * n for n in range(200)]
    assert len(streams) == 2
    assert torch.cuda.default_stream().stream_id not in streams
    assert len(blocks) >= 50 and len(set(blocks)) <= 12


def test_streams_pass_between_threads():
    """A new thread takes a stream that is free, and one in use is never shared."""

    def current(_=None):
        with gb.TensorContext("cuda").overlap():
            return torch.cuda.current_stream().stream_id

    seen = set()
    for _ in range(4):
        with ThreadPoolExecutor(1) as pool:
            seen.add(pool.submit(current).result())
    assert len(seen) == 1
    with gb.TensorContext("cuda").overlap():
        assert torch.cuda.current_stream().stream_id in seen
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(current).result() not in seen


def test_rows_land_in_locked_shared_memory(monkeypatch):
    """Rows for a process skip staging, and trimmed or whole match the device."""
    ctx = gb.TensorContext("cuda")
    ctx.shared_output = True
    runtime = torch.cuda.cudart()
    plane = torch.rand((4, 3, 1 << 15), device="cuda")
    flat = plane[:, 0] + 1j * plane[:, 1]
    monkeypatch.setattr(ctx, "_staging", None)
    for _ in range(3):
        for batch, lengths, sizes in (
            (plane, 3, [1 << 15] * 3),
            (plane, [1 << 15] * 4, [1 << 15] * 4),
            (flat, [5, 1 << 15, 900], [5, 1 << 15, 900]),
        ):
            rows = ctx.split(batch, lengths)
            slab = rows[0].base.base.slab
            assert int(runtime.cudaHostUnregister(slab.address)) == 0
            slab.unpin = None
            for row, want, size in zip(rows, batch, sizes, strict=False):
                np.testing.assert_array_equal(row, want[..., :size].cpu().numpy())
            del rows, row  # pylint: disable=undefined-loop-variable
    monkeypatch.undo()
    rows = ctx.split(plane, [7, 1 << 15])
    np.testing.assert_array_equal(rows[0], plane[0, :, :7].cpu().numpy())
    np.testing.assert_array_equal(rows[1], plane[1].cpu().numpy())
    transport.SLABS.clear()


def test_exhausted_device_batch_is_divided(tmp_path):
    """Requests that only fit alone still finish after a real allocation failure."""
    free, _ = torch.cuda.mem_get_info()
    share = int(free * 0.4) // 4
    sizes = []

    def work(values):
        sizes.append(len(values))
        plane = torch.ones((len(values), share), device="cuda")
        return [float(row[0]) + n for row, n in zip(plane, values)]

    merged = gb.Stage(
        work,
        device="cuda",
        backend="torch",
        strict=False,
        concurrency=1,
        coalesce=gb.Coalesce(4, nbytes=lambda _: 1, max_wait=5),
    )
    got = gb.run(range(8), merged, ordered=True, window=8, profile_dir=tmp_path)
    assert list(got) == list(range(1, 9))
    assert max(sizes) == 4 and sizes[-1] <= 2
    row = json.loads((tmp_path / "job.json").read_text(encoding="utf8"))["stages"][0]
    assert row["coalesce"]["splits"] >= 1
    torch.cuda.empty_cache()


def test_plan_bound():
    """Distinct lengths cannot grow the plan cache past its limit."""
    ctx = gb.TensorContext("cuda", plan_cache=5)
    for length in range(1000, 1012):
        plane = ctx.asarray(np.ones((4, length), "complex64"))
        bins = ctx.fft.transform("fft", plane)
        assert abs(complex(bins[0, 0]) - length) < 1e-2
    cache = torch.backends.cuda.cufft_plan_cache[0]
    assert cache.max_size == cache.size == 5
    assert ctx.retained() > 0
    ctx.reclaim()
    assert ctx.retained() == cache.size == 0
