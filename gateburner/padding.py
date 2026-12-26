"""Bounded sets of transform lengths and batch rows."""

from bisect import bisect_left
from math import prod
from operator import index


def round_up(count, steps=2):
    """The next of ``steps`` evenly spaced sizes per octave, a power of two."""
    if count < 1:
        raise ValueError("expected a positive size")
    grain = max(1, (1 << (count - 1).bit_length()) // (2 * steps))
    return -(-count // grain) * grain


class Sizes:
    """Map lengths onto a fixed ascending set, so batches share few FFT plans."""

    def __init__(self, values):
        self.values = tuple(sorted(set(map(index, values))))
        if not self.values or self.values[0] < 1:
            raise ValueError("expected positive sizes")

    @classmethod
    def octaves(cls, smallest, largest, steps=2):
        """Cover a range with 1, 2 or 4 sizes per octave and factors up to seven."""
        if steps not in (1, 2, 4):
            raise ValueError("expected 1, 2 or 4 steps")
        if largest < smallest:
            raise ValueError("expected an ascending range")
        values = [round_up(smallest, steps)]
        while values[-1] < largest:
            values.append(round_up(values[-1] + 1, steps))
        return cls(values)

    def __call__(self, length):
        """The smallest member holding ``length`` samples."""
        slot = bisect_left(self.values, length)
        if slot == len(self.values):
            raise ValueError(f"length {length} exceeds {self.values[-1]}")
        return self.values[slot]

    def key(self, array):
        """Group arrays that share a dtype, leading shape and padded length."""
        return array.dtype.str, *array.shape[:-1], self(array.shape[-1])

    def nbytes(self, array):
        """Bytes of the array after padding."""
        return prod(array.shape[:-1]) * self(array.shape[-1]) * array.dtype.itemsize
