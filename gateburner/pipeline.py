"""Bounded linear stages with lifetime reservations and lazy worker contexts."""

from concurrent.futures import wait, FIRST_COMPLETED, ThreadPoolExecutor as Reader
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
import inspect
import json
import math
from pathlib import Path
import sys
import threading
import time
import uuid

from tqdm import tqdm
from threadpoolctl import threadpool_limits

from . import ProcessPoolExecutor, ThreadPoolExecutor, capacity, _send, _worker
from .backend import Context
from .memory import Admission, Cost, footprint, high_water, observation
from .policy import enforce
from .runtime import audit
from .utilization import StageQueue, timed
from .work import Part
from .transport import pack, Shared

_local = threading.local()


@dataclass(frozen=True)
class Stage:
    """A callable with resource and dispatch policy."""

    fn: object
    device: str = "cpu"
    executor: str = "auto"
    concurrency: int | None = None
    precision: str = "single"
    shared: bool = False
    context: bool = False
    resources: tuple = ()
    strict: bool = True
    max_allocated: int | None = None
    workspace: object = None

    def __post_init__(self):
        if self.precision not in ("single", "double"):
            raise ValueError("invalid precision")
        if self.concurrency is not None and self.concurrency < 1:
            raise ValueError("invalid concurrency")
        if self.executor not in ("auto", "thread", "process"):
            raise ValueError("invalid executor")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("invalid device")


def stage(fn=None, **policy):
    """Annotate a callable without replacing its pickle identity."""

    def register(func):
        policy.setdefault("context", "ctx" in inspect.signature(func).parameters)
        func.gateburner = Stage(func, **policy)
        return func

    return register if fn is None else register(fn)


def _invoke(spec, value, snapshot, next_device, _label):
    before = None if hasattr(_worker, "tid") else high_water()
    if isinstance(value, Shared):
        value = value.load()
    key = (spec.device, spec.precision)
    if not hasattr(_local, "contexts"):
        _local.contexts = {}
    if key not in _local.contexts:
        _local.contexts[key] = Context(*key)
    ctx = _local.contexts[key]
    for factory in spec.resources:
        factory(ctx)
    monitor = (
        ctx.measure(spec.strict, spec.max_allocated)
        if spec.strict or spec.max_allocated is not None
        else nullcontext({})
    )
    try:
        with monitor as activity:
            with audit(spec.device, spec.precision) if spec.strict else nullcontext():
                result = spec.fn(value, ctx) if spec.context else spec.fn(value)
            payload = footprint(
                result, single=spec.strict and spec.precision == "single"
            )
            if (
                spec.strict
                and spec.device == next_device == "cuda"
                and (payload.host or activity.get("downloads"))
            ):
                raise TypeError("host transfer between CUDA stages")
            if spec.strict and next_device == "cpu" and payload.gpu:
                raise TypeError("device array passed to CPU stage, use ctx.host()")
    finally:
        if ctx.device == "cuda":
            _send(cuda=ctx.metrics())
    metrics = observation(
        before, payload, _local.contexts.values(), activity.get("peak_bytes", 0)
    )
    return (pack(result) if snapshot else result), metrics


@dataclass
class Item:
    """One in-flight input."""

    index: int
    label: str
    cost: Cost
    value: object


class Pipeline:
    """One bounded run, with a shared pool for each execution resource."""

    def __init__(self, stages, workers, directory, interval, budget, setup):
        self.setup = setup
        self.width = workers
        self.directory = directory
        self.interval = interval
        accelerator = None
        self.stack = ExitStack()
        self.pools = {}
        self.running = {}
        self.ready = {}
        self.started = time.monotonic()
        self.next_sample = 0
        self.stats = []
        self.stages = []
        self.queues = []
        for fn in stages:
            spec = fn if isinstance(fn, Stage) else getattr(fn, "gateburner", Stage(fn))
            if spec.strict:
                enforce(spec.fn, spec.device, spec.precision)
                for factory in spec.resources:
                    enforce(inspect.unwrap(factory), spec.device, spec.precision)
            device = spec.device
            if device != "cpu":
                ctx = Context(device, spec.precision)
                device = ctx.device
                spec = replace(spec, device=device)
                if device == "cuda":
                    accelerator = ctx
            kind = spec.executor
            if device == "cuda":
                if kind == "process":
                    raise ValueError("CUDA stages require threads")
                kind = "cuda"
            elif kind == "auto":
                kind = "process"
            if spec.shared and kind != "process":
                raise ValueError("shared input requires a process")
            self.stages.append(spec)
            self.queues.append(StageQueue())
            self.stats.append(
                dict(
                    name=getattr(spec.fn, "__name__", type(spec.fn).__name__),
                    pool=kind,
                    active=0,
                    completed=0,
                    peak_host=0,
                    peak_gpu=0,
                    limit=spec.concurrency or (1 if kind == "cuda" else workers),
                )
            )

        self.memory = Admission(budget, accelerator, interval)
        self.memory.reserve(self.stages, self.stats, workers)
        self.stages = [
            replace(spec, workspace=None) if spec.workspace is not None else spec
            for spec in self.stages
        ]

    def pool(self, kind):
        """Reuse workers across stages with the same execution model."""
        if kind not in self.pools:
            cls = ProcessPoolExecutor if kind == "process" else ThreadPoolExecutor
            width = max(row["limit"] for row in self.stats if row["pool"] == kind)
            self.pools[kind] = self.stack.enter_context(
                cls(
                    min(width, self.width),
                    profile_dir=self.directory / kind,
                    label=lambda _fn, args, _kwargs: args[-1],
                    interval=self.interval,
                    initializer=self.setup[0] if kind == "process" else None,
                    initargs=self.setup[1] if kind == "process" else (),
                )
            )
        return self.pools[kind]

    def publish(self, status="running", error=None):
        """Publish compact queue and reservation counters independently of pool samples."""
        now = time.monotonic()
        if status == "running" and now < self.next_sample:
            return
        self.next_sample = now + self.interval
        elapsed = now - self.started
        rows = [
            dict(
                row,
                queued=len(q),
                rate=row["completed"] / elapsed,
                **q.metrics(elapsed, row["limit"]),
            )
            for row, q in zip(self.stats, self.queues)
        ]
        state = dict(
            status=status,
            stages=rows,
            elapsed=elapsed,
            time=time.time(),
            **self.memory.state(),
            buffered=len(self.ready),
            error=error,
        )
        temp = self.directory / "job.tmp"
        temp.write_text(json.dumps(state), encoding="utf8")
        temp.replace(self.directory / "job.json")

    def dispatch(self):
        """Prioritize downstream work and cap combined CPU concurrency."""
        for i in reversed(range(len(self.stages))):
            row, spec, q = self.stats[i], self.stages[i], self.queues[i]
            while q and row["active"] < row["limit"]:
                if (
                    sum(
                        r["active"]
                        for r in self.stats
                        if (r["pool"] == "cuda") == (row["pool"] == "cuda")
                    )
                    >= self.width
                ):
                    break
                item = q.popleft()
                pool = self.pool(row["pool"])
                snapshot = (
                    row["pool"] != "process"
                    and i + 1 < len(self.stages)
                    and self.stages[i + 1].shared
                )
                if (
                    i == 0
                    and spec.strict
                    and spec.device == "cpu"
                    and footprint(item.value).gpu
                ):
                    raise TypeError("device input passed to CPU stage")
                if spec.shared and not isinstance(item.value, Shared):
                    item.value = pack(item.value)
                future = pool.submit(
                    timed,
                    _invoke,
                    spec,
                    item.value,
                    snapshot,
                    self.stages[i + 1].device if i + 1 < len(self.stages) else None,
                    f"{row['name']} {item.label}",
                )
                if not isinstance(item.value, Shared):
                    item.value = None
                self.running[future] = (i, item)
                row["active"] += 1

    def finish(self, reading):
        """Advance completed futures without waiting for input order."""
        futures = list(self.running)
        if reading is not None:
            futures.append(reading)
        done, _ = wait(futures, return_when=FIRST_COMPLETED)
        done.discard(reading)
        for future in done:
            i, item = self.running.pop(future)
            self.stats[i]["active"] -= 1
            item.value, (worker, held, peak) = self.queues[i].result(future)
            self.memory.observe(self.stats[i]["pool"], worker, held, peak)
            self.stats[i]["peak_host"] = max(self.stats[i]["peak_host"], peak.host)
            self.stats[i]["peak_gpu"] = max(self.stats[i]["peak_gpu"], peak.gpu)
            self.stats[i]["completed"] += 1
            if i + 1 < len(self.stages):
                self.queues[i + 1].append(item)
            else:
                self.ready[item.index] = item

    def execute(self, source, window, ordered, meter, streaming):
        """Count ordered results against admission until the caller consumes them."""
        reader = self.stack.enter_context(Reader(1)) if streaming else None
        reading = None
        pending = None
        exhausted = False
        count = 0
        delivered = 0
        while True:
            while self.ready and (not ordered or delivered in self.ready):
                item = self.ready.pop(
                    delivered if ordered else next(iter(self.ready), None)
                )
                self.memory.used = self.memory.used.available(item.cost)
                count -= 1
                delivered += 1
                meter.update()
                result, item.value = item.value, None
                yield result
                del result
            while count < window and not exhausted:
                if pending is None:
                    if reader:
                        if reading is None:
                            reading = reader.submit(source.read)
                        if not reading.done():
                            break
                        pending = source.prepare(reading.result())
                        reading = None
                    else:
                        pending = source.prepare(source.read())
                    if pending is None:
                        exhausted = True
                        break
                if pending.index == 0:
                    self.memory.provision(pending.cost, self.stats)
                pending = source.fit(pending, meter)
                if not self.memory.admit(pending, count, source.automatic):
                    break
                self.queues[0].append(pending)
                count += 1
                pending = None
            if not count and exhausted:
                return
            self.dispatch()
            self.publish()
            self.finish(reading)


class Inputs:
    """Lazily subdivide only inputs with a declared legal minimum."""

    def __init__(self, inputs, memory, estimate, label):
        self.source = iter(inputs)
        self.memory = memory
        self.automatic = estimate is None
        self.estimate = estimate or memory.estimate
        self.label = label
        self.pending = []
        self.index = 0

    def read(self):
        """Read at most one source descriptor, possibly in the reader thread."""
        return self.pending.pop() if self.pending else next(self.source, self)

    def prepare(self, value):
        """Assign the next delivery index in the coordinator."""
        if value is self:
            return None
        item = Item(self.index, "", self.estimate(value), value)
        self.index += 1
        return item

    def fit(self, item, meter):
        """Revisit an unadmitted descriptor when headroom changes."""
        limit = self.memory.capacity()
        while isinstance(item.value, Part) and not item.cost.fits(limit):
            children = item.value.split()
            if not children:
                break
            item.value, right = children
            self.pending.append(right)
            self.memory.splits += 1
            if meter.total is not None:
                meter.total += 1
            item.cost = self.estimate(item.value)
            item.label = ""
        if not item.label:
            item.label = (
                str(self.label(item.value))[:400] if self.label else str(item.index)
            )
        return item


def run(  # pylint: disable=too-many-locals
    inputs,
    *stages,
    workers=None,
    window=None,
    estimate=None,
    budget=None,
    ordered=False,
    streaming=False,
    label=None,
    profile_dir=None,
    interval=1.0,
    total=None,
    initializer=None,
    initargs=(),
):
    """Yield completed results. Estimate peak live bytes per input, including outputs."""
    if hasattr(_worker, "writer"):
        raise RuntimeError("cannot start a nested pipeline inside a worker")
    width = capacity() if workers is None else workers
    window = 2 * width if window is None else window
    if not stages or min(width, window, interval) <= 0 or not math.isfinite(interval):
        raise ValueError("positive limits and at least one stage required")
    directory = Path(profile_dir or Path(".gateburner") / uuid.uuid4().hex).absolute()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    job = Pipeline(
        stages,
        width,
        directory,
        interval,
        budget,
        (initializer, initargs),
    )
    with (directory / "job.json").open("x", encoding="utf8") as stream:
        stream.write("{}")
    print(f"gateburner status {directory}", file=sys.stderr)
    if total is None and hasattr(inputs, "__len__"):
        total = len(inputs)
    try:
        with threadpool_limits(1), job.stack, tqdm(total=total) as meter:
            yield from job.execute(
                Inputs(inputs, job.memory, estimate, label),
                window,
                ordered,
                meter,
                streaming,
            )
    except BaseException as exc:
        job.publish(
            "cancelled" if isinstance(exc, GeneratorExit) else "failed",
            f"{type(exc).__name__}: {exc}",
        )
        raise
    job.publish("finished")
