"""Bounded stage accounting with worker-local service clocks."""

from collections import deque, defaultdict
from time import monotonic


def timed(fn, *args):
    """Time the worker call on the system-wide monotonic clock, apart from transport."""
    start = monotonic()
    value = fn(*args)
    return value, start, monotonic() - start


class StageQueue:
    """Integrate queue depth over time without retaining completed task records."""

    def __init__(self):
        self.pending = deque()
        self.peak = 0
        self.hold = {}
        self.order = defaultdict(deque)
        self.waited = 0.0
        self.dispatched = 0
        self.completed = 0
        self.service = 0.0
        self.longest = 0.0

    def __len__(self):
        return len(self.pending) + len(self.hold)

    def items(self):
        """Every item awaiting dispatch."""
        return [item for _, item in (*self.pending, *self.hold.values())]

    def expect(self, index, key):
        """Record order per key before upstream work can reorder arrivals."""
        self.order[key].append(index)

    def append(self, item, key=None):
        """Timestamp admission or arrival from the preceding stage."""
        entry = (monotonic(), item)
        if key is not None:
            self.hold[item.index] = entry
            order = self.order[key]
            while order and order[0] in self.hold:
                self.pending.append(self.hold.pop(order.popleft()))
            if not order:
                del self.order[key]
        else:
            self.pending.append(entry)
        self.peak = max(self.peak, len(self))

    def take(self, available):
        """Bypass busy owners without queuing private work behind them."""
        for offset, (_, item) in enumerate(self.pending):
            if available(item):
                self.pending.rotate(-offset)
                result = self.popleft()
                self.pending.rotate(offset)
                return result
        return None

    def popleft(self):
        """Charge residence up to dispatch."""
        arrival, item = self.pending.popleft()
        self.waited += monotonic() - arrival
        self.dispatched += 1
        return item

    def result(self, future, sent):
        """Record worker service and the wait inside the pool since dispatch."""
        value, start, duration = future.result()
        self.waited += max(0.0, start - sent)
        self.completed += 1
        self.service += duration
        self.longest = max(self.longest, duration)
        return value

    def metrics(self, elapsed, limit):
        """Include still-queued items in the area under the queue depth curve."""
        now = monotonic()
        area = self.waited + sum(now - start for start, _ in self.pending)
        area += sum(now - start for start, _ in self.hold.values())
        return dict(
            queue_peak=self.peak,
            queue_mean=area / elapsed,
            queue_wait_s=self.waited / max(self.dispatched, 1),
            service_s=self.service,
            mean_service_s=self.service / max(self.completed, 1),
            max_service_s=self.longest,
            busy_pct=100 * self.service / (elapsed * limit),
        )
