"""Adaptive scheduling of output intervals with overlapping input dependencies."""

import numpy as np
import pytest

import gateburner as gb


class Windows(gb.MappedPart):
    """Four samples per output, anchored every third sample."""

    def dependencies(self, core_range):
        """Map strided output indices to clipped samples."""
        first, stop = core_range
        return max(0, 3 * first - 1), min(len(self.source), 3 * stop)


def test_recursive_mapping():
    """Clip against the original source and align in output coordinates."""
    root = Windows(range(40), (0, 14), alignment=2, minimum=2, sample_bytes=4)
    left, right = root.split()
    middle = left.split()[1]
    assert root.read_range == (0, 40)
    assert right.read_range == (23, 40)
    assert middle.core_range == (4, 8)
    assert middle.read_range == (11, 24)
    assert middle.nbytes == 52
    assert middle.owns(4) and not middle.owns(8)
    assert middle.split()[0].split() == ()


@pytest.mark.parametrize("bounds", [(-1, 1), (3, 2)])
def test_invalid_dependency(bounds):
    """Invalid intervals cannot enter memory accounting."""

    class Invalid(gb.MappedPart):
        """Return a malformed dependency."""

        def dependencies(self, core_range):
            """Return invalid bounds for the requested output."""
            del core_range
            return bounds

    with pytest.raises(ValueError):
        Invalid("source", (0, 1), sample_bytes=4)


def test_window_budget(tmp_path):
    """Splitting preserves the strided window sums across clipped edges."""
    data = np.arange(40, dtype=np.float32)
    root = Windows(data, (0, 14), minimum=1, sample_bytes=data.itemsize)

    def kernel(part):
        first, stop = part.core_range
        lo, hi = part.read_range
        block = data[lo:hi]
        assert block.nbytes <= 52
        padded = np.pad(block, (int(first == 0), 3 * stop - hi))
        return np.lib.stride_tricks.sliding_window_view(padded, 4)[::3].sum(axis=1)

    values = gb.run(
        [root],
        gb.Stage(kernel, executor="thread"),
        budget=gb.Cost(52),
        ordered=True,
        workers=2,
        profile_dir=tmp_path,
    )
    expected = np.convolve(np.pad(data, (1, 2)), np.ones(4, np.float32), "valid")[::3]
    np.testing.assert_array_equal(np.concatenate(list(values)), expected)


@pytest.mark.parametrize(
    "options",
    [
        {"core_range": (2, 2)},
        {"alignment": 0},
        {"alignment": 3},
        {"sample_bytes": -1},
        {"minimum": 0},
        {"minimum": 3, "alignment": 2},
    ],
)
def test_invalid_geometry(options):
    """Reject empty ownership and invalid split constraints."""
    with pytest.raises(ValueError):
        Windows(range(40), **{"core_range": (2, 14), **options})
