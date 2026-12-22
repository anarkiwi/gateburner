"""Bounded stage accounting with worker-local service clocks."""

from collections import deque
from time import monotonic


def timed(fn, *args):
    """Measure the worker call separately from dispatch and result transport."""
    start = monotonic()
    value = fn(*args)
    return value, monotonic() - start


class StageQueue:
    """Integrate queue depth over time without retaining completed task records."""

    def __init__(self):
        self.pending = deque()
        self.peak = 0
        self.waited = 0.0
        self.dispatched = 0
        self.completed = 0
        self.service = 0.0
        self.longest = 0.0

    def __len__(self):
        return len(self.pending)

    def append(self, item):
        """Timestamp admission or arrival from the preceding stage."""
        self.pending.append((monotonic(), item))
        self.peak = max(self.peak, len(self.pending))

    def popleft(self):
        """Charge residence up to dispatch."""
        arrival, item = self.pending.popleft()
        self.waited += monotonic() - arrival
        self.dispatched += 1
        return item

    def result(self, future):
        """Record successful worker service and return the original result."""
        value, duration = future.result()
        self.completed += 1
        self.service += duration
        self.longest = max(self.longest, duration)
        return value

    def metrics(self, elapsed, limit):
        """Include still-queued items in the area under the queue depth curve."""
        now = monotonic()
        area = self.waited + sum(now - start for start, _ in self.pending)
        return dict(
            queue_peak=self.peak,
            queue_mean=area / elapsed,
            queue_wait_s=self.waited / max(self.dispatched, 1),
            service_s=self.service,
            mean_service_s=self.service / max(self.completed, 1),
            max_service_s=self.longest,
            busy_pct=100 * self.service / (elapsed * limit),
        )
