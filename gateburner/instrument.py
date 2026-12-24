"""Per-thread CUDA pool activity and optional process-level PyTorch deltas."""

from contextlib import contextmanager, nullcontext
from functools import lru_cache
import sys

from .errors import PolicyMemoryError


@lru_cache
def _hook(base):
    class TaskMemory(base):
        """Track blocks allocated during one call, ignoring older blocks freed here."""

        name = "gateburner.task"

        def __init__(self, counters):
            super().__init__()
            self.counters = counters
            self.blocks = {}
            self.live = 0

        def malloc_postprocess(self, **kwargs):
            """Include requests served from the memory pool."""
            if kwargs["mem_ptr"]:
                size = kwargs["mem_size"]
                self.blocks[kwargs["pmem_id"]] = size
                self.live += size
                self.counters["allocations"] += 1
                self.counters["allocated_bytes"] += kwargs["size"]
                self.counters["peak_bytes"] = max(
                    self.live, self.counters["peak_bytes"]
                )

        def free_postprocess(self, **kwargs):
            """Release a block without charging it to subsequent allocations."""
            self.live -= self.blocks.pop(kwargs["pmem_id"], 0)

        def alloc_postprocess(self, **kwargs):
            """Separate driver allocations from pool hits."""
            if kwargs["mem_ptr"]:
                self.counters["driver_bytes"] += kwargs["mem_size"]

    return TaskMemory


def _torch():
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return {}
    return torch.cuda.memory_stats()


@contextmanager
def measure(ctx, strict=True, max_allocated=None):
    """Account one invocation and optionally enforce a cumulative allocation budget."""
    counters = dict(
        peak_bytes=0,
        allocations=0,
        allocated_bytes=0,
        driver_bytes=0,
        uploads=0,
        downloads=0,
        synchronizations=0,
    )
    if ctx.device == "cpu":
        ctx.strict = strict
        try:
            yield counters
        finally:
            ctx.strict = False
        return
    before = _torch()
    tensor = ctx.xp is sys.modules.get("torch")
    hook = nullcontext() if tensor else _hook(ctx.xp.cuda.MemoryHook)(counters)
    with hook:
        ctx.activity = counters
        ctx.strict = strict
        try:
            yield counters
        finally:
            ctx.activity = None
            ctx.strict = False
            ctx.last = counters
            after = _torch()
            if after:
                key = "allocated_bytes.all.allocated"
                counters["torch_allocated_bytes"] = after.get(key, 0) - before.get(
                    key, 0
                )
                counters["torch_live"] = after.get("allocated_bytes.all.current", 0)
                counters["torch_reserved"] = after.get("reserved_bytes.all.current", 0)
                counters["torch_process_peak"] = after.get(
                    "allocated_bytes.all.peak", 0
                )
    allocated = (
        counters.get("torch_allocated_bytes", 0)
        if tensor
        else counters["allocated_bytes"]
    )
    if max_allocated is not None and allocated > max_allocated:
        raise PolicyMemoryError(
            f"CUDA allocation churn exceeded {max_allocated} bytes: {counters}"
        )
