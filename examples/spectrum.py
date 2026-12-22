"""A real-valued block to its unnormalised power spectrum."""

import numpy as np


def power(samples):
    """Compute one-sided power in the precision of the input."""
    return np.square(np.abs(np.fft.rfft(samples)))


def energy(samples):
    """Recover total energy using Parseval's identity for even-length real blocks."""
    if samples.size % 2:
        raise ValueError("expected an even-length block")
    spectrum = power(samples)
    return (spectrum[0] + 2 * spectrum[1:-1].sum() + spectrum[-1]) / samples.size
