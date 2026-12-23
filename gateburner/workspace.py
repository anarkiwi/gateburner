"""Additional live bytes for declared output and scratch tensors."""

from math import prod
from operator import index

import numpy as np


def _size(value, minimum=0):
    number = index(value)
    if number < minimum:
        raise ValueError(f"expected dimension >= {minimum}")
    return number


def tensor(shape, dtype="float32"):
    """Storage for a dense tensor."""
    return prod(map(_size, shape)) * np.dtype(dtype).itemsize


def fft(length, batch=1, dtype="complex64", *, real=False, power=False, scratch=0):
    """Forward FFT output, optional separate power plane and plan scratch."""
    bins = _size(length, 1)
    if real:
        bins = bins // 2 + 1
    width = np.dtype(dtype)
    if width.kind != "c":
        raise ValueError("expected complex spectrum dtype")
    return _size(batch) * bins * (
        width.itemsize + power * (width.itemsize // 2)
    ) + _size(scratch)


def frame_power(frames, length, dtype="complex64", *, scratch=0):
    """Tapered samples, FFT bins and power for complete frames."""
    sample = np.dtype(dtype)
    if sample not in (np.float32, np.float64, np.complex64, np.complex128):
        raise ValueError("expected single or double precision samples")
    return tensor((frames, length), sample) + fft(
        length,
        frames,
        np.promote_types(sample, "complex64"),
        real=sample.kind == "f",
        power=True,
        scratch=scratch,
    )


def convolution(length, taps, batch=1, dtype="float32", *, scratch=0):
    """Full linear convolution with an explicit algorithm workspace."""
    return tensor((batch, _size(length, 1) + _size(taps, 1) - 1), dtype) + _size(
        scratch
    )


def resample(length, up, down, batch=1, dtype="float32", *, scratch=0):
    """Polyphase result with optional padding and filter storage."""
    divisor = _size(down, 1)
    return tensor(
        (batch, (_size(length) * _size(up, 1) + divisor - 1) // divisor), dtype
    ) + _size(scratch)


def broadcast(*shapes, dtype="float32"):
    """One materialized broadcast result."""
    return tensor(np.broadcast_shapes(*shapes), dtype)


def windows(length, width, hop=1, dtype="float32", *, materialized=True):
    """Complete windows along one axis. Strided views share input storage."""
    count = max(0, 1 + (_size(length) - _size(width, 1)) // _size(hop, 1))
    return tensor((count, width), dtype) if materialized else 0


def inference(outputs, *, activations, scratch=0):
    """Output (shape, dtype) pairs plus live activation and backend bytes."""
    return (
        sum(tensor(*entry) for entry in outputs) + _size(activations) + _size(scratch)
    )
