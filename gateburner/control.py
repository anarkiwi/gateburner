"""Cooperative resource admission and capture telemetry."""

from concurrent.futures import CancelledError, Future
from dataclasses import dataclass
import math
from threading import Lock, Condition
from collections import deque
from time import monotonic

from .memory import Cost


@dataclass(frozen=True)
class Grant:
    """Protected slots and bytes unavailable to newly admitted work."""

    workers: int = 0
    cuda: int = 0
    memory: Cost = Cost()
    external: Cost = Cost()
    window: int | None = None
    pressure: str = ""
    expires: float | None = None
    horizon: float | None = None

    def __post_init__(self):
        if any(not isinstance(n, int) or n < 0 for n in (self.workers, self.cuda)) or (
            self.window is not None
            and (not isinstance(self.window, int) or self.window < 0)
        ):
            raise ValueError("expected nonnegative slot counts")
        if not isinstance(self.memory, Cost) or not isinstance(self.external, Cost):
            raise TypeError("expected Cost")

    @property
    def reason(self):
        """Fail closed when the last report has expired."""
        if self.expires is not None and monotonic() >= self.expires:
            return "stale telemetry"
        return self.pressure


class Control:
    """Publish atomic snapshots from a supervisor thread without waiting for workers."""

    def __init__(self, **limits):
        self.lock = Lock()
        self.changed = Future()
        self.cancelled = False
        self.update(**limits)

    def update(self, *, ttl=None, **limits):
        """Replace the entire reservation, clearing omitted fields."""
        if ttl is not None and (not math.isfinite(ttl) or ttl <= 0):
            raise ValueError("expected positive telemetry lifetime")
        grant = Grant(expires=None if ttl is None else monotonic() + ttl, **limits)
        with self.lock:
            old, self.changed = self.changed, Future()
            self.grant = grant
        old.set_result(None)

    def capture(self, *, free_slots, rate, drain, ttl, fault="", **limits):
        """Require a full heartbeat and drain horizon under a stalled writer."""
        if (
            not all(map(math.isfinite, (rate, free_slots, drain, ttl)))
            or rate <= 0
            or min(free_slots, drain) < 0
        ):
            raise ValueError("invalid capture horizon")
        pressure = fault
        if free_slots / rate <= ttl + drain:
            pressure = pressure or "writer backlog"
        self.update(pressure=pressure, ttl=ttl, horizon=free_slots / rate, **limits)

    def cancel(self):
        """Permanently stop this controller and wake idle subscribers."""
        with self.lock:
            if self.cancelled:
                return
            self.cancelled = True
            old, self.changed = self.changed, Future()
        old.set_result(None)

    def snapshot(self):
        """Read a consistent grant and the signal invalidating it."""
        with self.lock:
            if self.cancelled:
                raise CancelledError("pipeline cancelled")
            return self.grant, self.changed


class AdmissionControl:
    """Translate external reservations into limits for one scheduler."""

    def __init__(self, control, external, timeout, workers, window):
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("expected positive run timeout")
        self.deadline = None if timeout is None else monotonic() + timeout
        self.control = control
        self.external = external
        self.workers = workers
        self.cuda_width = workers
        self.window = window
        self.signal = None
        self.grant = Grant()
        self.status = {}
        self.paused = ""
        self.load = Cost()

    def refresh(self, memory, uses_cuda):
        """Sample external pressure without modifying already admitted costs."""
        if self.deadline is not None and self.deadline <= monotonic():
            raise TimeoutError("run deadline exceeded")
        if self.control:
            self.grant, self.signal = self.control.snapshot()
        grant = self.grant
        self.load = grant.external + (self.external() if self.external else Cost())
        memory.unavailable = grant.memory + self.load
        self.paused = grant.reason
        if not self.paused and (
            not self.limit(False)
            or (uses_cuda and not self.limit(True))
            or not self.slots
        ):
            self.paused = "protected slots"
        self.status = dict(
            protected=grant.memory.fields(),
            external=self.load.fields(),
            cpu_slots=self.limit(False),
            cuda_slots=self.limit(True),
            window=self.slots,
            pressure=self.paused,
            capture_horizon_s=grant.horizon,
        )

    def limit(self, cuda):
        """Concurrent execution slots remaining after protected work."""
        return max(
            0,
            (
                self.cuda_width - self.grant.cuda
                if cuda
                else self.workers - self.grant.workers
            ),
        )

    @property
    def slots(self):
        """Maximum work in flight."""
        return (
            self.window
            if self.grant.window is None
            else min(self.grant.window, self.window)
        )

    def delay(self, interval):
        """Wake for deadlines, pressure refresh or scheduler reporting."""
        now = monotonic()
        events = [interval]
        if self.deadline is not None:
            events.append(max(0, self.deadline - now))
        if self.grant.expires is not None and self.grant.expires > now:
            events.append(self.grant.expires - now)
        return min(events)


class Inbox:
    """Bounded descriptor notifications for a single live run."""

    def __init__(self, capacity):
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError("positive inbox capacity required")
        self.capacity = capacity
        self.pending = deque()
        self.closed = False
        self.changed = Condition()
        self.rejected = 0

    def offer(self, descriptor):
        """Return false immediately on saturation or shutdown."""
        with self.changed:
            if self.closed or len(self.pending) >= self.capacity:
                self.rejected += 1
                return False
            self.pending.append((monotonic(), descriptor))
            self.changed.notify()
            return True

    def close(self):
        """Seal the input stream and wake a reader waiting on an empty queue."""
        with self.changed:
            self.closed = True
            self.changed.notify_all()

    def state(self):
        """Report queue pressure without exposing descriptors."""
        with self.changed:
            return dict(
                queued=len(self.pending),
                capacity=self.capacity,
                closed=self.closed,
                oldest_s=monotonic() - self.pending[0][0] if self.pending else 0,
                rejected=self.rejected,
            )

    def __iter__(self):
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.closed or self.pending)
                if not self.pending:
                    return
                _, item = self.pending.popleft()
            yield item
