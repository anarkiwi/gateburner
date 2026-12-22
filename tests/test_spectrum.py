"""Observe the same kernel inline for probes and in a spawned worker for traces."""

import numpy as np
import pytest

from examples.spectrum import energy
from gateburner import ProcessPoolExecutor


@pytest.mark.parametrize("spawn", [False, True])
def test_spectrum(tmp_path, spawn):
    """Parseval energy matches time-domain energy."""
    samples = np.random.default_rng(0).standard_normal(65536, dtype=np.float32)
    samples[::2] += 2
    if spawn:
        with ProcessPoolExecutor(1, profile_dir=tmp_path) as pool:
            measured = pool.submit(energy, samples).result()
    else:
        measured = energy(samples)
    assert measured.dtype == np.float32
    np.testing.assert_allclose(measured, samples @ samples, rtol=1e-5)
