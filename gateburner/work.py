"""Lazy ranges with unique ownership and overlapping reads."""

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Part:
    """Half-open sample intervals relative to source."""

    source: object
    core_range: tuple[int, int]
    read_range: tuple[int, int]

    def owns(self, offset):
        """Assign an event by its anchor sample."""
        return self.core_range[0] <= offset < self.core_range[1]


def _ranges(source, length, size, overlap, alignment):
    if length < 0:
        raise ValueError("negative length")
    for start in range(0, length, size):
        end = min(length, start + size)
        left = max(0, start - overlap) // alignment * alignment
        right = (end + overlap + alignment - 1) // alignment * alignment
        yield Part(source, (start, end), (left, min(length, right)))


def partition(sources, *, size, length=len, overlap=0, alignment=1, active=8):
    """Round-robin a bounded set of sources. Supply length in samples."""
    if size <= 0 or alignment <= 0 or size % alignment or overlap < 0 or active < 1:
        raise ValueError("invalid or misaligned partition geometry")
    inputs = iter(sources)
    queue = deque()
    while True:
        while len(queue) < active:
            try:
                source = next(inputs)
            except StopIteration:
                break
            queue.append(_ranges(source, length(source), size, overlap, alignment))
        if not queue:
            return
        ranges = queue.popleft()
        part = next(ranges, None)
        if part is not None:
            yield part
            queue.append(ranges)
