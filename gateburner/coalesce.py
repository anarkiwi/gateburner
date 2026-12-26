"""Merge requests from many pipeline items into bounded batches for one stage."""

from collections.abc import Callable
from collections import Counter, deque
from concurrent.futures import BrokenExecutor, CancelledError
from dataclasses import dataclass
from math import isfinite
from operator import index
from time import monotonic

from .errors import PolicyViolation
from .memory import Cost, footprint
from .padding import round_up
from .transport import Arena, Shared
from .utilization import StageQueue


@dataclass(frozen=True)
class Coalesce:
    """When requests may share a call, and how large and how late that call may be.

    The coordinator calls ``key``, ``nbytes``, ``requests`` and ``combine``, so they
    need not be importable by workers but should be cheap.
    """

    limit: int
    key: Callable | None = None
    nbytes: Callable | None = None
    max_items: int | None = None
    max_wait: float = 0.02
    requests: Callable | None = None
    combine: Callable | None = None

    def __post_init__(self):
        if index(self.limit) < 1 or (
            self.max_items is not None and index(self.max_items) < 1
        ):
            raise ValueError("positive batch limits required")
        if not isfinite(self.max_wait) or self.max_wait < 0:
            raise ValueError("expected a finite nonnegative wait")
        if self.combine is not None and self.requests is None:
            raise ValueError("combine requires requests")

    def expand(self, value):
        """The requests carried by one item."""
        return [value] if self.requests is None else list(self.requests(value))

    def fold(self, value, results):
        """The item's value after every request has a result."""
        if self.requests is None:
            return results[0]
        return results if self.combine is None else self.combine(value, results)

    def size(self, request):
        """Bytes charged against the limit."""
        if self.nbytes is not None:
            return index(self.nbytes(request))
        cost = footprint(request)
        return cost.host + cost.gpu


@dataclass(slots=True)
class Request:
    """One unit of work and the slot its result fills."""

    item: object
    position: int
    value: object
    nbytes: int
    arrival: float


class Group(deque):
    """Compatible requests in arrival order."""

    def __init__(self):
        super().__init__()
        self.nbytes = 0


@dataclass
class Batch:
    """Requests submitted as one call."""

    key: tuple
    requests: list
    reason: str
    nbytes: int = 0
    label: str = ""
    cost: Cost = Cost()
    value: object = None
    sent: float = 0.0
    alone: bool = False
    arena: Arena | None = None

    @property
    def following(self):
        """The next queue is part of the group key."""
        return self.key[0]


def out_of_memory(error):
    """Recognise exhaustion raised by Python, Torch, CuPy and cuFFT."""
    return not isinstance(error, PolicyViolation) and (
        isinstance(error, MemoryError)
        or type(error).__name__ == "OutOfMemoryError"
        or "CUFFT_ALLOC_FAILED" in str(error)
    )


class Gather(StageQueue):
    """Hold requests per group until a batch is full, late or the last one possible."""

    def __init__(self, policy):
        super().__init__()
        self.policy = policy
        self.ceiling = policy.limit
        self.groups = {}
        self.parents = {}
        self.retries = deque()
        self.waiting = 0
        self.upstream = 0
        self.blocked = False
        self.reasons = Counter()
        self.filled = 0.0
        self.late = 0.0
        self.splits = 0
        self.ratio = 0.0

    def __len__(self):
        return self.waiting

    def items(self):
        """Every item with a request here, waiting or running."""
        return list(self.parents.values())

    def add(self, item):
        """Queue an item's requests, or return false when it has none."""
        self.upstream -= 1
        if isinstance(item.value, Shared):
            item.value = item.value.attach()
        values = self.policy.expand(item.value)
        item.parts = [None] * len(values)
        item.missing = len(values)
        if not values:
            item.value = self.policy.fold(item.value, item.parts)
            return False
        self.parents[item.index] = item
        now = monotonic()
        for position, value in enumerate(values):
            kind = None if self.policy.key is None else self.policy.key(value)
            key = item.following, kind
            group = self.groups.setdefault(key, Group())
            size = self.policy.size(value)
            group.append(Request(item, position, value, size, now))
            group.nbytes += size
        self.waiting += len(values)
        self.peak = max(self.peak, self.waiting)
        return True

    def _full(self, count, nbytes):
        limit = self.policy.max_items
        return nbytes >= self.ceiling or limit is not None and count >= limit

    def _oldest(self, keys):
        return min(keys, key=lambda key: self.groups[key][0].arrival)

    def deadline(self):
        """When the oldest request must leave."""
        return self.groups[self._oldest(self.groups)][0].arrival + self.policy.max_wait

    def due(self, spare, closing=None):
        """Pick a group and the reason it leaves. Only full ones queue behind a busy slot."""
        if not self.groups:
            return None
        oldest = self._oldest(self.groups)
        if closing or spare and monotonic() >= self.deadline():
            return oldest, closing or "wait"
        full = [k for k, g in self.groups.items() if self._full(len(g), g.nbytes)]
        return (self._oldest(full), "full") if full else None

    def form(self, key, reason):
        """Fill one batch from a group. A single oversized request travels alone."""
        group = self.groups[key]
        batch = Batch(key, [], reason)
        while group and not self._full(len(batch.requests), batch.nbytes):
            if batch.requests and batch.nbytes + group[0].nbytes > self.ceiling:
                batch.reason = "full"
                break
            request = group.popleft()
            batch.requests.append(request)
            batch.nbytes += request.nbytes
        if self._full(len(batch.requests), batch.nbytes):
            batch.reason = "full"
        group.nbytes -= batch.nbytes
        self.waiting -= len(batch.requests)
        if not group:
            del self.groups[key]
        return batch

    def _restore(self, key, requests):
        group = self.groups.setdefault(key, Group())
        group.extendleft(reversed(requests))
        group.nbytes += sum(r.nbytes for r in requests)
        self.waiting += len(requests)

    def defer(self, batch):
        """Return an unsent batch until running work releases memory."""
        self.blocked = True
        if batch.reason == "retry":
            self.retries.appendleft(batch)
        else:
            self._restore(batch.key, batch.requests)

    def shrink(self, batch):
        """Give back the second half of a batch that does not fit."""
        middle = len(batch.requests) // 2
        if batch.reason == "retry":
            self.retries.appendleft(self._part(batch, batch.requests[middle:]))
        else:
            self._restore(batch.key, batch.requests[middle:])
            batch.reason = "memory"
        batch.requests = batch.requests[:middle]
        batch.nbytes = sum(r.nbytes for r in batch.requests)

    def commit(self, batch):
        """Account a batch at submission."""
        now = monotonic()
        count = len(batch.requests)
        self.reasons[batch.reason] += 1
        self.filled += min(
            1.0,
            max(
                batch.nbytes / self.policy.limit,
                count / (self.policy.max_items or float("inf")),
            ),
        )
        if batch.reason != "retry":
            waits = [now - r.arrival for r in batch.requests]
            self.waited += sum(waits)
            self.late = max(self.late, *waits)
            self.dispatched += count
        batch.value = [r.value for r in batch.requests]
        batch.sent = now

    @staticmethod
    def _part(batch, requests):
        return Batch(batch.key, requests, "retry", sum(r.nbytes for r in requests))

    def retry(self, batch, error, isolate):
        """Halve a failed batch. A lone request gets one attempt without neighbours."""
        exhausted = out_of_memory(error)
        count = len(batch.requests)
        if exhausted:
            self.ceiling = min(self.ceiling, max(1, batch.nbytes // 2))
        if count > 1 and (exhausted or isolate):
            middle = count // 2
            halves = batch.requests[:middle], batch.requests[middle:]
            self.retries.extendleft(self._part(batch, half) for half in halves[::-1])
        elif exhausted and not batch.alone:
            self.retries.appendleft(self._part(batch, batch.requests))
        else:
            return False
        self.splits += 1
        return True

    def resolve(self, batch, results):
        """Fill result slots and yield the items they complete."""
        for request, result in zip(batch.requests, results, strict=True):
            item = request.item
            item.parts[request.position] = result
            item.missing -= 1
            if not item.missing:
                del self.parents[item.index]
                item.value = self.policy.fold(item.value, item.parts)
                item.parts = None
                yield item

    def metrics(self, elapsed, limit):
        """Add batch fill, flush reasons and request waits to the queue figures."""
        now = monotonic()
        result = super().metrics(elapsed, limit)
        waiting = sum(now - r.arrival for g in self.groups.values() for r in g)
        result["queue_mean"] += waiting / elapsed
        batches = self.reasons.total()
        result["coalesce"] = dict(
            batches=batches,
            requests=self.dispatched,
            mean_requests=self.dispatched / max(batches - self.reasons["retry"], 1),
            mean_fill=self.filled / max(batches, 1),
            flushes=dict(self.reasons),
            mean_wait_s=self.waited / max(self.dispatched, 1),
            max_wait_s=self.late,
            splits=self.splits,
            ceiling=self.ceiling,
            groups=len(self.groups),
        )
        return result


class Merger:
    """Form, submit and unpack the batches of a pipeline's coalescing stages."""

    def __init__(self, job):
        self.job = job
        self.stages = [i for i, q in enumerate(job.queues) if isinstance(q, Gather)]
        self.workspaces = [spec.workspace for spec in job.stages]

    def merge(self, i, closing):
        """Submit every batch that is due while slots and memory allow."""
        row, q = self.job.stats[i], self.job.queues[i]
        q.blocked = False
        while (q or q.retries) and row["active"] < row["limit"] + self.job.ahead(
            row["pool"]
        ):
            if not self.job.available(row["pool"]):
                break
            batch = self.select(i, closing)
            if batch is None:
                break
            batch.label = f"{len(batch.requests)} from {batch.requests[0].item.label}"
            q.commit(batch)
            self.job.submit(i, batch, self.job.pool(row["pool"]))

    def select(self, i, closing):
        """Form a batch that fits in memory, or none. Retries run without neighbours."""
        row, q = self.job.stats[i], self.job.queues[i]
        if q.retries:
            if any(r["active"] for r in self.job.stats if r["pool"] == row["pool"]):
                q.blocked = True
                return None
            batch = q.retries.popleft()
            batch.alone = True
        else:
            choice = q.due(row["active"] < row["limit"], closing)
            if choice is None:
                return None
            batch = q.form(*choice)
        while True:
            batch.cost = self.batch_cost(i, batch)
            single = len(batch.requests) == 1
            if self.job.memory.lease(
                batch.cost, row["name"], single and not self.job.running
            ):
                return batch
            if self.job.memory.leased != Cost() or single:
                q.defer(batch)
                return None
            q.shrink(batch)

    def batch_cost(self, i, batch):
        """Staging and device bytes for the requests, their results and any scratch."""
        size = batch.nbytes
        declared = self.workspaces[i]
        extra = (
            None if declared is None else declared([r.value for r in batch.requests])
        )
        if self.job.stages[i].device != "cuda":
            extra = size if extra is None else extra
            return Cost(size) + (extra if isinstance(extra, Cost) else Cost(extra))
        count = len(batch.requests)
        size = size * round_up(count) // count
        extra = size if extra is None else extra
        cost = Cost(2 * size, size) + (
            extra if isinstance(extra, Cost) else Cost(gpu=extra)
        )
        seen = int(self.job.queues[i].ratio * batch.nbytes)
        return cost.peak(Cost(gpu=min(seen, self.job.memory.capacity().gpu)))

    def unpack(self, i, batch, future):
        """Return results to their items, or divide a failed batch."""
        q, row = self.job.queues[i], self.job.stats[i]
        self.job.memory.release(batch.cost)
        try:
            results, (worker, held, peak) = q.result(future, batch.sent)
        except Exception as error:  # pylint: disable=broad-exception-caught
            recoverable = not isinstance(
                error, (PolicyViolation, BrokenExecutor, CancelledError)
            )
            if recoverable and q.retry(
                batch, error, self.job.handlers[i][1] is not None
            ):
                return
            if len(batch.requests) > 1:
                raise
            result, peak = self.job.recover(i, batch.requests[0].value, error)
            results = [result]
        else:
            if isinstance(results, Shared):
                results = results.adopt(batch.arena).attach()
            self.job.memory.observe(row["pool"], worker, held, peak, None)
            if batch.nbytes:
                q.ratio = max(q.ratio, peak.gpu / batch.nbytes)
        row["peak_host"] = max(row["peak_host"], peak.host)
        row["peak_gpu"] = max(row["peak_gpu"], peak.gpu)
        for item in q.resolve(batch, results):
            self.job.settle(i, item)

    def alarm(self, delay):
        """Wake when the oldest request of a stage with a free slot must leave."""
        for i in self.stages:
            row, q = self.job.stats[i], self.job.queues[i]
            if (
                q
                and not q.blocked
                and row["active"] < row["limit"]
                and self.job.available(row["pool"])
            ):
                delay = min(delay, max(0.0, q.deadline() - monotonic()))
        return delay
