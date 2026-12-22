"""Bounded scheduling of partitions."""

import gateburner as gb


def test_lazy(tmp_path):
    """Verify incremental consumption before the first result."""
    items = iter([-1, 2, -3])
    results = gb.each(abs, items, workers=1, profile_dir=tmp_path)
    assert next(results) == (-1, 1)
    assert next(items) == 2
    assert list(results) == [(-3, 3)]
    assert gb.capacity() > 0
