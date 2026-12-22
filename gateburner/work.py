"""Lazy ranges with unique ownership and overlapping reads."""

from collections import deque
from dataclasses import dataclass, replace


@dataclass(frozen=True, slots=True)
class Part:
    """Half-open sample intervals relative to source."""

    source: object
    core_range: tuple[int, int]
    read_range: tuple[int, int]

    alignment: int = 1
    halo: int = 0
    minimum: int | None = None
    sample_bytes: int = 0

    @property
    def nbytes(self):
        """Bytes read including aligned halos."""
        return (self.read_range[1] - self.read_range[0]) * self.sample_bytes

    def split(self):
        """Bisect at an aligned boundary while retaining the original edge clips."""
        start, end = self.core_range
        if self.minimum is None or end - start < 2 * self.minimum:
            return ()
        pivot = min(
            (end - self.minimum) // self.alignment * self.alignment,
            start
            + ((end - start + 2 * self.alignment - 1) // (2 * self.alignment))
            * self.alignment,
        )
        if pivot - start < self.minimum:
            return ()
        lo, hi = self.read_range
        return (
            replace(
                self,
                core_range=(start, pivot),
                read_range=(lo, min(hi, pivot + self.halo)),
            ),
            replace(
                self,
                core_range=(pivot, end),
                read_range=(max(lo, pivot - self.halo), hi),
            ),
        )

    def owns(self, offset):
        """Assign an event by its anchor sample."""
        return self.core_range[0] <= offset < self.core_range[1]


def _ranges(source, length, size, overlap, alignment, minimum, sample_bytes):
    if length < 0:
        raise ValueError("negative length")
    for start in range(0, length, size):
        end = min(length, start + size)
        left = max(0, start - overlap) // alignment * alignment
        right = (end + overlap + alignment - 1) // alignment * alignment
        yield Part(
            source,
            (start, end),
            (left, min(length, right)),
            alignment,
            ((overlap + alignment - 1) // alignment) * alignment,
            minimum,
            sample_bytes,
        )


def partition(
    sources,
    *,
    size,
    length=len,
    overlap=0,
    alignment=1,
    active=8,
    minimum=None,
    sample_bytes=None,
):
    """Round-robin a bounded set of sources. Supply length in samples."""
    if size <= 0 or alignment <= 0 or size % alignment or overlap < 0 or active < 1:
        raise ValueError("invalid or misaligned partition geometry")
    if minimum is not None and (minimum < 1 or minimum > size or minimum % alignment):
        raise ValueError("invalid minimum partition size")
    if sample_bytes is not None and sample_bytes <= 0:
        raise ValueError("invalid sample width")
    inputs = iter(sources)
    queue = deque()
    while True:
        while len(queue) < active:
            try:
                source = next(inputs)
            except StopIteration:
                break
            count = length(source)
            width = sample_bytes
            if width is None:
                width = int(getattr(source, "nbytes", 0)) // count if count else 0
            queue.append(
                _ranges(source, count, size, overlap, alignment, minimum, width)
            )
        if not queue:
            return
        ranges = queue.popleft()
        part = next(ranges, None)
        if part is not None:
            yield part
            queue.append(ranges)
