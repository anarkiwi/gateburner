"""Allocation high water and transfer policy controls."""

from contextlib import nullcontext
import sys
from types import SimpleNamespace
import numpy as np
import pytest

from gateburner.backend import Context, resolve_device
from gateburner.instrument import _hook


def test_cpu():
    """Keep the host path independent of CUDA."""
    ctx = Context("cpu")
    with ctx.measure() as counts:
        ctx.workspace((10, 2))
        ctx.synchronize()
    assert ctx.retained() == 80
    assert counts["peak_bytes"] == 0


def test_events(monkeypatch):
    """Replay allocator events with overlapping lifetimes and older frees."""
    ctx = Context("cpu")
    ctx.device = "cuda"
    ctx.xp = SimpleNamespace(cuda=SimpleNamespace(MemoryHook=nullcontext))
    stats = {"allocated_bytes.all.allocated": 100}
    cuda = SimpleNamespace(is_initialized=lambda: True, memory_stats=stats.copy)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    with ctx.measure() as counts:
        stats["allocated_bytes.all.allocated"] += 42
        hook = _hook(nullcontext)(counts)
        hook.free_postprocess(pmem_id=4)
        hook.alloc_postprocess(mem_ptr=3, mem_size=512)
        for key in (1, 2, 3):
            hook.malloc_postprocess(mem_ptr=key, pmem_id=key, size=4, mem_size=512)
            if key == 2:
                hook.free_postprocess(pmem_id=1)
    assert counts["peak_bytes"] == 1024
    assert counts["allocated_bytes"] == 12
    assert counts["driver_bytes"] == 512
    assert counts["torch_allocated_bytes"] == 42


@pytest.mark.skipif(resolve_device("auto") != "cuda", reason="CUDA required")
def test_cuda():
    """Reject churn, round trips and widening, even when buffers are short-lived."""
    ctx = Context("cuda")
    with ctx.measure() as counts:
        plane = ctx.asarray(np.ones(1024, dtype=np.float32))
        ctx.synchronize()
        ctx.host(plane)
        with pytest.raises(RuntimeError, match="round trip"):
            ctx.asarray([1])
        with pytest.raises(TypeError, match="double precision"):
            ctx.workspace(10, np.float64)
    assert counts["peak_bytes"] >= plane.nbytes
    assert counts["allocations"] >= 1
    assert counts["uploads"] == counts["downloads"] == 1
    assert counts["synchronizations"] == 2
    assert ctx.metrics()["task"] == counts
    with pytest.raises(MemoryError, match="churn"):
        with ctx.measure(max_allocated=plane.nbytes):
            for _ in range(2):
                ctx.xp.empty_like(plane)
    snapshot = ctx.last.copy()
    ctx.workspace(10, np.float64)
    assert ctx.last == snapshot
    with ctx.measure(strict=False):
        ctx.asarray(ctx.host(plane))


@pytest.mark.skipif(resolve_device("auto") != "cuda", reason="CUDA required")
def test_boundary(tmp_path):
    """Prevent serialization of live device arrays and verify cumulative stage ceilings."""
    import gateburner as gb  # pylint: disable=import-outside-toplevel

    @gb.stage(device="cuda")
    def upload(value, ctx):
        return {"data": ctx.asarray(value)}

    values = [np.arange(16, dtype=np.float32)]
    with pytest.raises(TypeError, match="ctx.host"):
        list(gb.run(values, upload, abs, profile_dir=tmp_path / "boundary"))
    limited = gb.Stage(upload, device="cuda", context=True, max_allocated=1)
    with pytest.raises(MemoryError, match="churn"):
        list(gb.run(values, limited, profile_dir=tmp_path / "limit"))


@pytest.mark.skipif(resolve_device("auto") != "cuda", reason="CUDA required")
def test_torch_device():
    """Count live torch allocations independently of the CuPy pool."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA-enabled PyTorch")
    torch.cuda.init()
    ctx = Context("cuda")
    with ctx.measure() as counts:
        payload = torch.empty(1024, device="cuda", dtype=torch.float32)
    assert counts["torch_allocated_bytes"] >= payload.nbytes
    assert counts["torch_reserved"] >= counts["torch_live"] >= payload.nbytes
