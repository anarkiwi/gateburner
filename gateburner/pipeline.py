"""Bounded linear stages with lifetime reservations and lazy worker contexts."""

from concurrent.futures import (
    BrokenExecutor,
    CancelledError,
    wait,
    FIRST_COMPLETED,
    ThreadPoolExecutor as Reader,
)
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from functools import partial
import inspect
from itertools import chain
import json
import math
from pathlib import Path
import sys
import threading
import time
import uuid

from tqdm import tqdm
from threadpoolctl import threadpool_limits

from . import (
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    capacity,
    lifetime_peak,
    _send,
    _worker,
)
from .backend import Context, dsp_scope
from .errors import PolicyTypeError, PolicyViolation
from .tensors import TensorContext, tensor_device
from .lanes import Lanes
from .isolation import Isolated
from .control import AdmissionControl, Inbox
from .memory import (
    Admission,
    Cost,
    arrays,
    footprint,
    observation,
    reset_high_water,
)
from .policy import enforce
from .placement import Routes
from .profile import high_water, resident, unavailable
from .session import coordinator
from .runtime import audit
from .utilization import StageQueue, timed
from .work import Part
from .transport import pack, Shared

_local = threading.local()
_PIPE = 65536  # Linux pipe capacity: larger pickles stall the executor feeder


@dataclass(frozen=True)
class Stage:
    """A callable with resource and dispatch policy."""

    fn: object
    device: str = "cpu"
    executor: str = "auto"
    concurrency: int | None = None
    precision: str = "single"
    shared: bool | None = None
    context: bool = False
    resources: tuple = ()
    strict: bool = True
    max_allocated: int | None = None
    workspace: object = None
    affinity: object = None
    timeout: float | None = None
    on_timeout: object = None
    on_error: object = None
    backend: str = "array"
    dsp: bool = False
    signal_output: object = None

    def payload(self, result):
        """Validate signal arrays while accounting all outputs, including metadata."""
        single = (self.strict or self.dsp) and self.precision == "single"
        if single and self.signal_output is not None:
            footprint(self.signal_output(result), single=True)
            single = False
        return footprint(result, single=single)

    def __post_init__(self):
        if self.backend not in ("array", "torch"):
            raise ValueError("invalid backend")
        if self.dsp:
            if self.precision != "single":
                raise ValueError("DSP requires single precision")
            if self.device == "auto":
                target = tensor_device("auto")
                object.__setattr__(self, "device", target)
                if target == "cuda":
                    object.__setattr__(self, "backend", "torch")
        if self.timeout is not None and (
            not math.isfinite(self.timeout) or self.timeout <= 0
        ):
            raise ValueError("expected a positive timeout")
        if self.timeout is not None and (
            self.device != "cpu"
            or self.executor == "thread"
            or self.affinity is not None
            or any((self.shared, self.resources))
        ):
            raise ValueError(
                "timeout requires an independent CPU process without leases"
            )
        if self.on_timeout is not None and self.timeout is None:
            raise ValueError("on_timeout requires timeout")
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


def _validate(spec):
    if spec.strict or spec.dsp:
        for fn in (spec.fn, *spec.resources):
            enforce(
                inspect.unwrap(fn),
                spec.device,
                spec.precision,
                strict=spec.strict,
                dsp=spec.dsp,
            )


def _context(spec, device):
    cls = TensorContext if spec.backend == "torch" else Context
    return cls(device, spec.precision, dsp=spec.dsp)


def _invoke(spec, value, snapshot, next_device, _label):
    _worker.in_stage = True
    try:
        with dsp_scope(spec.device) if spec.dsp else nullcontext():
            return _compute(spec, value, snapshot, next_device)
    finally:
        _worker.context = None
        _worker.in_stage = False


def _compute(spec, value, snapshot, next_device):
    before = None
    if not hasattr(_worker, "tid"):
        lifetime_peak()
        reset_high_water()
        before = high_water()
    if isinstance(value, Shared):
        value = value.load()
    key = (spec.device, spec.precision, spec.backend, spec.dsp)
    if not hasattr(_local, "contexts"):
        _local.contexts = {}
    if key not in _local.contexts:
        _local.contexts[key] = _context(spec, spec.device)
    ctx = _local.contexts[key]
    _worker.context = ctx
    monitor = (
        ctx.measure(spec.strict, spec.max_allocated)
        if spec.strict or spec.max_allocated is not None
        else nullcontext({})
    )
    try:
        with monitor as activity:
            with audit(spec.device, spec.precision, strict=spec.strict, dsp=spec.dsp):
                for factory in spec.resources:
                    factory(ctx)
                result = spec.fn(value, ctx) if spec.context else spec.fn(value)
            payload = spec.payload(result)
            if (
                spec.strict
                and spec.device == next_device == "cuda"
                and (payload.host or activity.get("downloads"))
            ):
                raise PolicyTypeError("host transfer between CUDA stages")
            if spec.strict and next_device == "cpu" and payload.gpu:
                raise PolicyTypeError(
                    "device array passed to CPU stage, use ctx.host()"
                )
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
    identity: object = None
    keys: tuple = ()
    path: tuple = ()
    step: int = 0
    weight: float = 1
    size: Cost = Cost()
    sent: float = 0.0

    @property
    def following(self):
        """Queue receiving this result, or None at delivery."""
        return self.path[self.step + 1] if self.step + 1 < len(self.path) else None


class Pipeline:
    """One bounded run, with a shared pool for each execution resource."""

    def __init__(
        self, stages, workers, directory, interval, budget, setup, controller, placement
    ):
        self.routes = Routes(placement)
        self.controller = controller
        self.inbox = None
        self.consumer_time = 0.0
        self.read_time = 0.0
        self.setup = setup
        self.width = workers
        self.directory = directory
        self.interval = interval
        accelerator = None
        self.stack = ExitStack()
        self.session = None
        self.pools = {}
        self.running = {}
        self.surplus = {}
        self.ready = {}
        self.started = time.monotonic()
        self.next_sample = 0
        self.stats = []
        self.stages = []
        self.queues = []
        for fn in stages:
            spec = fn if isinstance(fn, Stage) else getattr(fn, "gateburner", Stage(fn))
            _validate(spec)
            if spec.device != "cpu":
                device = (
                    "cpu"
                    if spec.device == "auto" and budget is not None and not budget.gpu
                    else spec.device
                )
                ctx = _context(spec, device)
                if ctx.device == "cuda":
                    accelerator = ctx
                alternate = bool(
                    placement is not None
                    and spec.device == "auto"
                    and ctx.device == "cuda"
                )
                if alternate and spec.affinity is not None:
                    raise ValueError("affinity needs a fixed device")
                self.routes.add(len(self.stages), alternate)
                self.add_stage(replace(spec, device=ctx.device), workers)
                if alternate:
                    self.add_stage(replace(spec, device="cpu"), workers)
            else:
                self.routes.add(len(self.stages), False)
                self.add_stage(spec, workers)
        controller.cuda_width = min(
            workers,
            max((s["limit"] for s in self.stats if s["pool"] == "cuda"), default=0),
        )
        self.requires_cuda = any(
            self.stages[i].device == "cuda" for i in self.routes.cpu
        )
        self.memory = Admission(
            budget,
            accelerator,
            interval,
            controller.window * len(self.stages),
            self.held,
        )
        self.memory.reserve(self.stages, self.stats, workers)
        self.handlers = [(s.on_timeout, s.on_error) for s in self.stages]
        self.affinity = [s.affinity for s in self.stages]
        self.lanes = {
            r["pool"]
            for s, r in zip(self.stages, self.stats)
            if s.affinity is not None
            or any(getattr(f, "managed", False) for f in s.resources)
        }
        self.stages = [
            replace(spec, workspace=None, affinity=None, on_timeout=None, on_error=None)
            for spec in self.stages
        ]

    def add_stage(self, spec, workers):
        """Create one execution queue for a resolved stage."""
        device = spec.device
        kind = "isolated" if spec.timeout else spec.executor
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
                backend=spec.backend,
                precision=spec.precision,
                dsp=spec.dsp,
                device=device,
                active=0,
                completed=0,
                peak_host=0,
                peak_gpu=0,
                timeouts=0,
                errors=0,
                limit=spec.concurrency or (1 if kind == "cuda" else workers),
            )
        )

    def pool(self, kind):
        """Reuse workers across stages with the same execution model."""
        if (
            kind not in self.pools
            and self.session
            and kind != "isolated"
            and kind not in self.lanes
        ):
            pool = self.session.pool(kind)
            (self.directory / kind).symlink_to(
                pool.profile.directory, target_is_directory=True
            )
            self.pools[kind] = pool
        if kind not in self.pools:
            cls = {"isolated": Isolated, "process": ProcessPoolExecutor}.get(
                kind, ThreadPoolExecutor
            )
            width = max(row["limit"] for row in self.stats if row["pool"] == kind)
            factory = partial(Lanes, cls) if kind in self.lanes else cls
            self.pools[kind] = self.stack.enter_context(
                factory(
                    min(width, self.width),
                    profile_dir=self.directory / kind,
                    label=lambda _fn, args, _kwargs: args[-1],
                    interval=self.interval,
                    initializer=(
                        self.setup[0] if kind in ("process", "isolated") else None
                    ),
                    initargs=self.setup[1] if kind in ("process", "isolated") else (),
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
            control=self.controller.status,
            consumer_s=self.consumer_time,
            source_s=self.read_time,
            inbox=self.inbox.state() if self.inbox is not None else None,
            buffered=len(self.ready),
            error=error,
        )
        temp = self.directory / "job.tmp"
        try:
            temp.write_text(json.dumps(state), encoding="utf8")
            temp.replace(self.directory / "job.json")
        except OSError as failure:
            unavailable(self.directory, failure)

    def held(self):
        """Bytes of admitted work already in use: payloads here, growth in workers."""
        total = Cost()
        queued = (item for q in self.queues for item in q.items())
        running = (item for _, item in self.running.values())
        for item in chain(queued, running, self.ready.values()):
            total += footprint(item.value)
        for kind, pool in self.pools.items():
            if kind not in ("process", "isolated"):
                continue
            model = self.memory.per_slot[kind].host
            for lane in pool.workers.values() if isinstance(pool, Lanes) else (pool,):
                for row in list(lane.profile.rows.values()):
                    if row.get("phase") == "running":
                        loading = 0 if row["served_s"] else model
                        grown = resident(row["pid"]) - row["base"] - loading
                        total += Cost(max(0, grown))
        return total

    def ahead(self, kind):
        """Extra submissions that keep workers fed while the caller holds the iterator.

        The pool itself must bound concurrency, and no controller may revoke its slots.
        """
        if kind not in self.surplus:
            limits = [r["limit"] for r in self.stats if r["pool"] == kind]
            width = min(max(limits), self.width)
            workers = self.session.workers if self.session else width
            rivals = {r["pool"] for r in self.stats} - {"cuda", kind}
            bounded = (
                self.controller.control is None
                and kind not in self.lanes
                and kind != "isolated"
                and workers <= width <= min(limits)
                and (kind == "cuda" or not rivals)
            )
            self.surplus[kind] = width if bounded else 0
        return self.surplus[kind]

    def available(self, kind):
        """Reserve real pool slots before removing work from the shared queue."""
        ahead = self.ahead(kind)
        cuda = kind == "cuda"
        active = sum(r["active"] for r in self.stats if (r["pool"] == "cuda") == cuda)
        if active >= max(1, self.controller.limit(cuda)) + ahead:
            return False
        rows = [r for r in self.stats if r["pool"] == kind]
        limit = max(r["limit"] for r in rows)
        return sum(r["active"] for r in rows) < limit + ahead

    def dispatch(self):
        """Prioritize downstream work and cap combined CPU concurrency."""
        for i in reversed(range(len(self.stages))):
            row, spec, q = self.stats[i], self.stages[i], self.queues[i]
            while q and row["active"] < row["limit"] + self.ahead(row["pool"]):
                if not self.available(row["pool"]):
                    break
                pool = self.pool(row["pool"])
                if isinstance(pool, Lanes):
                    item = q.take(
                        lambda element, pool=pool, i=i: pool.available(element.keys[i])
                    )
                    if item is None:
                        break
                else:
                    item = q.popleft()
                snapshot = (
                    row["pool"] != "process"
                    and row["pool"] != "isolated"
                    and item.following is not None
                    and self.stages[item.following].shared
                )
                if (
                    item.step == 0
                    and spec.strict
                    and spec.device == "cpu"
                    and footprint(item.value).gpu
                ):
                    raise PolicyTypeError("device input passed to CPU stage")
                if not isinstance(item.value, Shared) and (
                    spec.shared
                    or spec.shared is None
                    and row["pool"] == "process"
                    and arrays(item.value) > _PIPE
                ):
                    item.value = pack(item.value, snapshot=bool(spec.shared))
                item.sent = time.monotonic()
                future = pool.submit(
                    timed,
                    _invoke,
                    spec,
                    item.value,
                    snapshot,
                    (
                        self.stages[item.following].device
                        if item.following is not None
                        else None
                    ),
                    f"{row['name']} {item.label}",
                    **({"key": item.keys[i]} if isinstance(pool, Lanes) else {}),
                    **({"timeout": spec.timeout} if spec.timeout else {}),
                )
                if not isinstance(item.value, Shared) and not any(self.handlers[i]):
                    item.value = None
                self.running[future] = (i, item)
                row["active"] += 1

    def recover(self, i, item, error):
        """Replace a failed result, never a policy violation or a lost worker."""
        on_timeout, on_error = self.handlers[i]
        value = item.value.load() if isinstance(item.value, Shared) else item.value
        if isinstance(error, TimeoutError) and on_timeout is not None:
            self.stats[i]["timeouts"] += 1
            item.value = on_timeout(value)
        elif on_error is None or isinstance(
            error, (PolicyViolation, BrokenExecutor, CancelledError)
        ):
            raise error
        else:
            self.stats[i]["errors"] += 1
            item.value = on_error(value, error)
        return self.stages[i].payload(item.value)

    def finish(self, reading, meter):
        """Advance completed futures without waiting for input order."""
        futures = list(self.running)
        if reading is not None:
            futures.append(reading)
        if self.controller.signal is not None:
            futures.append(self.controller.signal)
        delay = self.controller.delay(self.interval)
        if not futures:
            threading.Event().wait(delay)
            return
        done, _ = wait(futures, timeout=delay, return_when=FIRST_COMPLETED)
        done.discard(reading)
        done.discard(self.controller.signal)
        for future in [f for f in self.running if f in done]:
            i, item = self.running.pop(future)
            self.stats[i]["active"] -= 1
            try:
                result, (worker, held, peak) = self.queues[i].result(future, item.sent)
            except Exception as error:  # pylint: disable=broad-exception-caught
                peak = self.recover(i, item, error)
            else:
                item.value = result
                self.memory.observe(
                    self.stats[i]["pool"], worker, held, peak, item.size
                )
            self.stats[i]["peak_host"] = max(self.stats[i]["peak_host"], peak.host)
            self.stats[i]["peak_gpu"] = max(self.stats[i]["peak_gpu"], peak.gpu)
            self.stats[i]["completed"] += 1
            if item.following is not None:
                item.step += 1
                target = item.path[item.step]
                self.queues[target].append(item, key=item.keys[target])
            else:
                self.ready[item.index] = item
                meter.update(item.weight)

    def enqueue(self, source, pending, meter, count):
        """Assign an input once memory is available."""
        if self.routes.mixed and not self.controller.limit(True):
            source.assign(pending, force_cpu=True)
        if pending.index == 0:
            self.memory.provision(pending.cost, self.stats)
        pending = source.fit(pending, meter, force_cpu=not self.controller.limit(True))
        if (
            self.routes.mixed
            and source.automatic
            and pending.path is self.routes.cuda
            and not pending.cost.fits(self.memory.capacity())
        ):
            source.assign(pending, force_cpu=True)
        if not self.memory.admit(pending, count, source.automatic):
            return False
        if source.weight is not None:
            pending.weight = checked_weight(source.weight(pending.value))
        if source.result_key:
            pending.identity = source.result_key(pending.value)
        pending.keys = tuple(
            fn(pending.value) if fn is not None else None for fn in self.affinity
        )
        for i in pending.path[1:]:
            if pending.keys[i] is not None:
                self.queues[i].expect(pending.index, pending.keys[i])
        self.queues[pending.path[0]].append(pending)
        return True

    def reader(self, streaming):
        """Make an idle live input interruptible before draining the reader."""
        if not streaming:
            return None
        reader = self.stack.enter_context(Reader(1))
        if self.inbox is not None:
            self.stack.callback(self.inbox.close)
        return reader

    def execute(self, source, ordered, meter, reader):
        """Count ordered results against admission until the caller consumes them."""
        reading = None
        pending = None
        exhausted = False
        count = 0
        delivered = 0
        while True:
            self.controller.refresh(self.memory, self.requires_cuda)
            while self.ready and (not ordered or delivered in self.ready):
                item = self.ready.pop(
                    delivered if ordered else next(iter(self.ready), None)
                )
                self.memory.used = self.memory.used.available(item.cost)
                count -= 1
                delivered += 1
                result, item.value = item.value, None
                start = time.monotonic()
                yield (item.identity, result) if source.result_key else result
                self.consumer_time += time.monotonic() - start
                del result
                self.controller.refresh(self.memory, self.requires_cuda)
            while (
                count < self.controller.slots
                and not exhausted
                and not self.controller.paused
            ):
                if pending is None:
                    if reader:
                        if reading is None:
                            reading = reader.submit(timed, source.read)
                        if not reading.done():
                            break
                        value, _, duration = reading.result()
                        reading = None
                    else:
                        value, _, duration = timed(source.read)
                    self.read_time += duration
                    pending = source.prepare(value)
                    del value
                    if pending is None:
                        exhausted = True
                        break
                self.controller.refresh(self.memory, self.requires_cuda)
                if self.controller.paused or count >= self.controller.slots:
                    break
                if not self.enqueue(source, pending, meter, count):
                    break
                count += 1
                pending = None
            if not count and exhausted:
                return
            self.dispatch()
            self.publish()
            self.finish(None if self.controller.paused else reading, meter)


def checked_weight(value):
    """Reject invalid progress units before dispatch."""
    if not math.isfinite(value) or value < 0:
        raise ValueError("expected a finite nonnegative weight")
    return value


class Inputs:
    """Lazily subdivide only inputs with a declared legal minimum."""

    def __init__(self, inputs, job, estimate, label, result_key, weight):
        self.weight = weight
        self.routes = job.routes
        self.result_key = result_key
        self.source = iter(inputs)
        self.memory = job.memory
        self.automatic = estimate is None
        self.estimate = estimate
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
        item = Item(self.index, "", Cost(), value)
        self.assign(item)
        self.index += 1
        return item

    def assign(self, item, force_cpu=False):
        """Recompute placement and per-route sizing after each split."""
        item.path = self.routes.cpu if force_cpu else self.routes.choose(item.value)
        item.cost = (
            self.memory.estimate(item.value, item.path)
            if self.automatic
            else self.estimate(item.value)
        )
        item.size = item.cost

    def fit(self, item, meter, force_cpu=False):
        """Revisit an unadmitted descriptor when headroom changes."""
        limit = self.memory.capacity()
        while isinstance(item.value, Part) and not item.cost.fits(limit):
            children = item.value.split()
            if not children:
                break
            item.value, right = children
            self.pending.append(right)
            self.memory.splits += 1
            if meter.total is not None and self.weight is None:
                meter.total += 1
            self.assign(item, force_cpu)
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
    result_key=None,
    placement=None,
    control=None,
    external=None,
    timeout=None,
    session=None,
    progress=True,
    weight=None,
    unit="it",
):
    """Yield completed results. Estimate peak live bytes per input, including outputs."""
    coordinator()
    setup = (initializer, initargs)
    if session is not None:
        workers, setup = session.configure(workers, setup)
        if profile_dir is None:
            profile_dir = session.directory / f"run-{uuid.uuid4().hex}"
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
        setup,
        AdmissionControl(control, external, timeout, width, window),
        placement,
    )
    job.session = session
    if isinstance(inputs, Inbox):
        job.inbox = inputs
    elif isinstance(streaming, Inbox):
        job.inbox = streaming
    with (directory / "job.json").open("x", encoding="utf8") as stream:
        stream.write("{}")
    print(f"gateburner status {directory}", file=sys.stderr)
    if total is None and weight is None and hasattr(inputs, "__len__"):
        total = len(inputs)
    try:
        with (
            threadpool_limits(1),
            job.stack,
            session.lease(job) if session else nullcontext(),
            tqdm(total=total, disable=not progress, unit=unit) as meter,
        ):
            try:
                yield from job.execute(
                    Inputs(inputs, job, estimate, label, result_key, weight),
                    ordered,
                    meter,
                    job.reader(streaming or job.inbox is not None),
                )
            finally:
                for future in job.running:
                    future.cancel()
    except BaseException as exc:
        job.publish(
            (
                "cancelled"
                if isinstance(exc, (GeneratorExit, CancelledError))
                else "failed"
            ),
            f"{type(exc).__name__}: {exc}",
        )
        raise
    job.publish("finished")
