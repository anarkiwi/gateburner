"""Bounded scheduling of partitions."""

from concurrent.futures import CancelledError, Future

import pytest

import gateburner as gb


def test_lazy(tmp_path):
    """Verify incremental consumption before the first result."""
    items = iter([-1, 2, -3])
    results = gb.each(abs, items, workers=1, profile_dir=tmp_path)
    assert next(results) == (-1, 1)
    assert next(items) == 2
    assert list(results) == [(-3, 3)]
    assert gb.capacity() > 0


def test_early_close():
    """A queued future need not have an executor to acknowledge cancellation."""
    ready, pending = Future(), Future()
    ready.set_result(1)
    items = gb.completed(lambda job: job, (ready, pending), 2)
    assert next(items) == (ready, 1)
    items.close()
    assert pending.cancelled()


def test_submission_failure():
    """Cancel queued jobs on a synchronous submission error."""
    pending = Future()

    def submit(index):
        if index:
            raise RuntimeError("submission failed")
        return pending

    with pytest.raises(RuntimeError, match="submission failed"):
        list(gb.completed(submit, range(2), 2))
    assert pending.cancelled()


def test_cancelled():
    """Report cancellation even when a service cancels before submission returns."""
    pending = Future()
    pending.cancel()
    with pytest.raises(CancelledError):
        list(gb.completed(lambda _: pending, [1], 1))
