"""Lazy ranges with unique ownership and overlapping reads."""

from collections import deque
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from operator import index


@dataclass(frozen=True, slots=True)
class Part:
    """Half-open sample intervals relative to source."""

    source: object
    core_range: tuple[int, int]
    read_range: tuple[int, int]

    alignment: int = 1
    halo: int | tuple[int, int] = 0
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
        return self._child((start, pivot)), self._child((pivot, end))

    def _child(self, core):
        lo, hi = self.read_range
        before, after = _sides(self.halo)
        return replace(
            self,
            core_range=core,
            read_range=(max(lo, core[0] - before), min(hi, core[1] + after)),
        )

    def owns(self, offset):
        """Assign an event by its anchor sample."""
        return self.core_range[0] <= offset < self.core_range[1]


@dataclass(frozen=True, slots=True)
class MappedPart(Part, ABC):
    """Own an output interval and derive its input interval on every split."""

    read_range: tuple[int, int] = field(init=False)
    halo: int = field(default=0, init=False, repr=False)

    def __post_init__(self):
        start, stop = self.core_range
        if (
            not 0 <= start < stop
            or self.alignment < 1
            or start % self.alignment
            or self.sample_bytes < 0
        ):
            raise ValueError("invalid mapped partition geometry")
        if self.minimum is not None and (
            self.minimum < 1 or self.minimum % self.alignment
        ):
            raise ValueError("invalid minimum partition size")
        lo, hi = map(index, self.dependencies(self.core_range))
        if not 0 <= lo <= hi:
            raise ValueError("invalid input range")
        object.__setattr__(self, "read_range", (lo, hi))

    @abstractmethod
    def dependencies(self, core_range):
        """Return the clipped half-open input interval for absolute output indices."""

    def _child(self, core):
        return replace(self, core_range=core)


def _sides(overlap):
    return overlap if isinstance(overlap, tuple) else (overlap, overlap)


def _ranges(source, length, size, overlap, alignment, minimum, sample_bytes):
    if length < 0:
        raise ValueError("negative length")
    before, after = (-(-width // alignment) * alignment for width in _sides(overlap))
    halo = before if before == after else (before, after)
    for start in range(0, length, size):
        end = min(length, start + size)
        left = max(0, start - before)
        right = end + after
        yield Part(
            source,
            (start, end),
            (left, min(length, right)),
            alignment,
            halo,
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
    """Round-robin a bounded set of sources. Overlap is symmetric or a (before, after) pair."""
    if (
        size <= 0
        or alignment <= 0
        or size % alignment
        or min(_sides(overlap)) < 0
        or active < 1
    ):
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
