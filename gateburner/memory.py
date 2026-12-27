"""Array payload estimates, measured peaks and per-worker storage."""

from collections import deque
from dataclasses import dataclass
from functools import wraps
import math
import os
import sys
import threading
import time

import psutil

from .errors import PolicyTypeError
from .profile import high_water, memory
from .lanes import acquire
from .transport import SLABS


@dataclass(frozen=True, slots=True)
class Cost:
    """Simultaneously live bytes in host and device memory."""

    host: int = 0
    gpu: int = 0

    def __post_init__(self):
        if not all(isinstance(n, int) and n >= 0 for n in (self.host, self.gpu)):
            raise ValueError("expected nonnegative integer bytes")

    def __add__(self, other):
        return Cost(self.host + other.host, self.gpu + other.gpu)

    def peak(self, other):
        """Component-wise high-water marks."""
        return Cost(max(self.host, other.host), max(self.gpu, other.gpu))

    def fits(self, limit):
        """Check both resources independently."""
        return self.host <= limit.host and self.gpu <= limit.gpu

    def available(self, used):
        """Clamp remaining headroom at zero."""
        return Cost(max(0, self.host - used.host), max(0, self.gpu - used.gpu))

    def fields(self):
        """JSON representation."""
        return dict(host=self.host, gpu=self.gpu)


_ATOMS = frozenset((int, float, str, bool, complex, type(None)))


def _leaves(value):
    """Distinct objects inside nested containers, in order."""
    seen = set()
    result = []
    pending = [iter((value,))]
    while pending:
        for child in pending[-1]:
            if type(child) in _ATOMS or id(child) in seen:
                continue
            seen.add(id(child))
            if isinstance(child, (dict, list, tuple)):
                pending.append(
                    iter(child.values() if isinstance(child, dict) else child)
                )
                break
            result.append(child)
        else:
            pending.pop()
    return result


def _location(value, target, seen):
    """Locate the first failing signal only when reporting a policy violation."""
    if value is target:
        return ""
    if id(value) in seen or not isinstance(value, (dict, list, tuple)):
        return None
    seen.add(id(value))
    items = value.items() if isinstance(value, dict) else enumerate(value)
    for key, item in items:
        path = _location(item, target, seen)
        if path is not None:
            return f"[{key!r}]{path}"
    return None


def footprint(value, *, single=False, resident=False, role="output"):
    """Count distinct array objects without copies and optionally refuse double precision.

    ``single`` holds every array to single precision and ``resident`` only device arrays.
    """
    host = gpu = 0
    for leaf in _leaves(value):
        if isinstance(leaf, (bytes, bytearray)):
            host += len(leaf)
            continue
        dtype = getattr(leaf, "dtype", None)
        device = getattr(leaf, "is_cuda", False) or hasattr(
            leaf, "__cuda_array_interface__"
        )
        if (
            (single or resident and device)
            and dtype is not None
            and str(dtype).rsplit(".", 1)[-1]
            in {"float64", "complex128", "float128", "complex256"}
        ):
            location = _location(value, leaf, set())
            raise PolicyTypeError(
                f"double precision {role} of single precision stage: "
                f"{role}{location} has dtype {dtype}"
            )
        size = getattr(leaf, "nbytes", None)
        if size is None:
            width = getattr(dtype, "itemsize", None)
            if width is None:
                continue
            size = math.prod(leaf.shape) * width
        if device:
            gpu += int(size)
        else:
            host += int(size)
    return Cost(host, gpu)


def resource(*, device="auto", nbytes=0, managed=False):
    """Cache a factory once per worker context, with optional persistent reservation."""
    if device not in ("cpu", "cuda", "auto") or nbytes < 0:
        raise ValueError("invalid resource policy")

    def decorate(factory):
        @wraps(factory)
        def cached(ctx):
            if device not in ("auto", ctx.device):
                raise ValueError(f"{factory.__name__} requires {device}")
            if not hasattr(ctx, "resources"):
                ctx.resources = {}
            if cached not in ctx.resources:
                value = factory(ctx)
                ctx.resources[cached] = acquire(value) if managed else value
            return ctx.resources[cached]

        cached.nbytes = nbytes
        cached.managed = managed
        return cached

    return decorate


def retained(contexts):
    """Total cache footprint for a worker, including models with declared sizes."""
    total = Cost()
    for ctx in contexts:
        held = ctx.retained()
        for factory, value in getattr(ctx, "resources", {}).items():
            size = footprint(value)
            held += max(factory.nbytes, size.host + size.gpu)
        total += Cost(gpu=held) if ctx.device == "cuda" else Cost(held)
    return total


def host_available():
    """Headroom in physical and cgroup limits, counting inactive page cache as free."""
    available = psutil.virtual_memory().available
    group = memory()
    if group.get("limit") is not None:
        used = max(0, group["current"] - group["reclaimable"])
        available = min(available, max(0, group["limit"] - used))
    return available


def arrays(value):
    """Host bytes in NumPy arrays, which support protocol 5 buffer handoff."""
    numpy = sys.modules.get("numpy")
    if numpy is None:
        return 0
    return sum(x.nbytes for x in _leaves(value) if isinstance(x, numpy.ndarray))


def reset_high_water():
    """Restart the kernel's peak RSS counter at the current RSS where permitted."""
    try:
        with open("/proc/self/clear_refs", "w", encoding="ascii") as stream:
            stream.write("5")
    except OSError:
        pass


def observation(before, output, contexts, gpu_peak):
    """Attribute RSS growth only in isolated processes."""
    peak = Cost(max(0, high_water() - before) if before is not None else 0, gpu_peak)
    return (
        (os.getpid(), threading.get_native_id()),
        retained(contexts),
        peak.peak(output),
    )


def _scaled(peak, size, seen):
    """Shrink a peak for a smaller input. Fixed overheads forbid scaling up."""
    return peak * size // seen if size < seen else peak


class Admission:
    """Limit simultaneous paths by reservations, observed peaks and free memory."""

    def __init__(self, budget, device, interval, window, held=Cost):
        self.device = device
        self.interval = interval
        self.held = held
        self.recent = deque(maxlen=window)
        self.used = Cost()
        self.leased = Cost()
        self.occupied = {}
        self.ceiling = budget
        self.cached = Cost()
        self.free = self.headroom()
        self.estimators = ()
        self.budget = budget or self.free
        self.unavailable = Cost()
        self.refresh_at = time.monotonic() + interval
        self.workers = {}
        self.per_slot = {}
        self.slots = {}
        self.declared = Cost()
        self.measured = Cost()
        self.blocked = ""
        self.splits = 0

    def _allocator(self):
        """Driver free bytes with the allocator's live and reserved blocks."""
        cuda = self.device.xp.cuda
        if self.device.xp is sys.modules.get("torch"):
            return (
                cuda.mem_get_info()[0],
                cuda.memory_allocated(),
                cuda.memory_reserved(),
            )
        pool = self.device.xp.get_default_memory_pool()
        return cuda.runtime.memGetInfo()[0], pool.used_bytes(), pool.total_bytes()

    def _trim(self):
        """Return idle allocator blocks when they alone push the run over its budget."""
        _, live, reserved = self._allocator()
        if reserved > live and reserved + self.cached.gpu > self.ceiling.gpu:
            if self.device.xp is sys.modules.get("torch"):
                self.device.xp.cuda.empty_cache()
            else:
                self.device.xp.get_default_memory_pool().free_all_blocks()

    def headroom(self):
        """Free bytes, reusable device pool blocks and reservations already in use.

        Admission subtracts whole reservations from this figure, so bytes that running
        items already occupy are added back up to the reserved total.
        """
        gpu = live = 0
        if self.device is not None:
            if self.ceiling is not None:
                self._trim()
            free, live, reserved = self._allocator()
            gpu = free + reserved - live
            self.occupied = dict(allocated=live, reserved=reserved)
        held = self.held()
        return Cost(
            host_available() + min(held.host, self.used.host),
            gpu + min(max(held.gpu, min(live, self.leased.gpu)), self.used.gpu),
        )

    @property
    def persistent(self):
        """Retained storage across all workers."""
        return self.declared + self.cached

    def reserve(self, stages, stats, width):
        """Account for every declared model once per compatible worker.

        A coalescing stage reserves per batch, so items carry none of its cost.
        """
        self.estimators = tuple(
            ("batch", None) if s.coalesce else (s.device, s.workspace) for s in stages
        )
        pools = {}
        for spec, row in zip(stages, stats):
            kind = row["pool"]
            resources, slots = pools.get(kind, (set(), 0))
            resources.update(
                ((spec.precision, spec.backend), fn) for fn in spec.resources
            )
            pools[kind] = (resources, max(slots, min(width, row["limit"])))
        for kind, (resources, slots) in pools.items():
            size = sum(fn.nbytes for _, fn in resources)
            one = Cost(gpu=size) if kind == "cuda" else Cost(size)
            self.per_slot[kind] = one
            self.slots[kind] = slots

    def provision(self, cost, rows):
        """Keep at least one worker per pool and fit replicas beside the first path."""
        self.declared = sum(self.per_slot.values(), Cost())
        extra = self.budget.available(self.declared + cost + self.unavailable)
        counts = dict.fromkeys(self.slots, 1)
        for level in range(1, max(self.slots.values())):
            for kind, slots in self.slots.items():
                one = self.per_slot[kind]
                if level < slots and one.fits(extra):
                    counts[kind] += 1
                    extra = extra.available(one)
                    self.declared += one
        for row in rows:
            row["limit"] = min(row["limit"], counts[row["pool"]])

    def expected(self, size):
        """Raise an estimate to recent peaks, scaled down from larger inputs."""
        host, gpu = size.host, size.gpu
        for seen, peak in self.recent:
            if peak.host > host:
                host = max(host, _scaled(peak.host, size.host, seen.host))
            if peak.gpu > gpu:
                gpu = max(gpu, _scaled(peak.gpu, size.gpu, seen.gpu))
        return Cost(host, gpu)

    def observe(self, kind, worker, held, peak, size):  # pylint: disable=R0913
        """Record a peak and cached arrays above the reservation for one replica.

        A batch has no size, as its peak says nothing about a single item.
        """
        if size is not None:
            self.recent.append((size, peak))
        previous = self.workers.get(worker, Cost())
        self.workers[worker] = held.available(self.per_slot[kind])
        self.cached = self.cached.available(previous) + self.workers[worker]
        self.measured = self.measured.peak(peak)

    def state(self):
        """Expose both estimated and observed costs."""
        return dict(
            budget=self.budget.fields(),
            reserved=self.used.fields(),
            retained=self.persistent.fields(),
            free=self.free.fields(),
            blocked=self.blocked,
            observed_peak=self.measured.fields(),
            batches=self.leased.fields(),
            device=self.occupied,
            splits=self.splits,
        )

    def capacity(self):
        """Refresh pressure on the sampling cadence, independent of job count."""
        now = time.monotonic()
        if now >= self.refresh_at:
            self.free = self.headroom()
            self.refresh_at = now + self.interval
        available = self.budget.available(self.persistent + self.unavailable)
        return Cost(
            min(self.free.host, available.host),
            min(self.free.gpu, available.gpu) if self.device else available.gpu,
        )

    def estimate(self, value, path):
        """Account for a device copy on heterogeneous paths."""
        base = footprint(value)
        if self.device and any(self.estimators[i][0] == "cuda" for i in path):
            base = Cost(base.host, base.gpu + base.host)
        extra = Cost()
        for i in path:
            device, estimate = self.estimators[i]
            if estimate is None:
                continue
            size = estimate(value)
            if not isinstance(size, Cost):
                size = Cost(gpu=size) if device == "cuda" else Cost(size)
            extra = extra.peak(size)
        return base + extra

    def lease(self, cost, label, alone=False):
        """Reserve one batch. With nothing else running only the hard limit applies."""
        if alone:
            self.refresh_at = 0.0
        limit = self.capacity()
        if not (cost if alone else self.used + cost).fits(limit):
            host = cost.host + (0 if alone else self.used.host)
            if host > limit.host and self._recycled():
                return self.lease(cost, label, alone)
            self.blocked = f"{label} needs {cost.fields()}, limit {limit.fields()}"
            if alone:
                raise MemoryError(self.blocked)
            return False
        self.blocked = ""
        self.used += cost
        self.leased += cost
        return True

    def _recycled(self):
        """Whether closing idle shared memory changed the free figure under pressure."""
        if not SLABS.clear():
            return False
        self.refresh_at = 0.0
        return True

    def release(self, cost):
        """Return a batch reservation."""
        self.used = self.used.available(cost)
        self.leased = self.leased.available(cost)

    def admit(self, item, active, automatic):
        """Use observed peaks as a concurrency brake, never as a hard size proof."""
        limit = self.capacity()
        request = item.cost
        if automatic:
            peak = self.expected(request)
            request = request.peak(
                Cost(min(peak.host, limit.host), min(peak.gpu, limit.gpu))
            )
        total = self.used + request
        if not total.fits(limit) or not (self.persistent + self.unavailable).fits(
            self.budget
        ):
            kind = (
                "host"
                if total.host > limit.host
                or self.persistent.host + self.unavailable.host > self.budget.host
                else "gpu"
            )
            if kind == "host" and self._recycled():
                return self.admit(item, active, automatic)
            self.blocked = (
                f"{item.label} needs {getattr(request,kind)} {kind} bytes, "
                f"available {getattr(limit,kind)} after persistent reservations"
            )
            if not active:
                if self.unavailable != Cost() and (request + self.persistent).fits(
                    self.budget
                ):
                    return False
                raise MemoryError(self.blocked)
            return False
        self.blocked = ""
        item.cost = request
        self.used = total
        return True
