"""Optional integration with Syncsummoner's replay API."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

# pylint: disable=wrong-import-position
pytest.importorskip("syncsummoner")

import numpy as np
from syncsummoner import aesthetics
from syncsummoner.probe import codeframes
from syncsummoner.probe.archive import FrameRow
from syncsummoner.probe.replay import replay

from examples.replay import profiled


class Sweep:
    """In-memory source for an ordered setpoint sweep."""

    meta = {
        "key_kind": "name_firmware",
        "key_material": "1.0.0",
        "frames": 16,
        "width": 24,
        "height": 16,
    }
    rows = [
        FrameRow(
            frame=i,
            program="test",
            params=(10 * (i // 4),) + (0,) * 11,
            setpoint=i // 4,
        )
        for i in range(16)
    ]

    def committed(self):
        """List one synthetic program."""
        return {"test": self.meta}

    def reader(self, program):
        """Use this sweep directly as a reader."""
        assert program == "test"
        return self

    def passes(self, *, native, into, **_kwargs):
        """Provide a luminance ramp with native dwell captures."""
        for i in range(len(self.rows)):
            frame = np.full((16, 24, 3), 90 + i, dtype=np.uint8)
            if i in native:
                into[i] = frame
            yield frame


def test_profiled_refit(tmp_path):
    """Compare the spawned replay to a threaded reference."""
    loop = codeframes.build_loop(
        width=24, height=16, rng=np.random.default_rng(3), count=4, strip_px=2
    )
    run = {"archive": Sweep(), "analyzer": aesthetics, "loop": loop}
    expected = replay(**run, executor=ThreadPoolExecutor)["test"]
    actual = replay(**run, executor=profiled(tmp_path / "run"))["test"]
    assert len(actual.records) == 4
    assert [r.metrics for r in actual.records] == [r.metrics for r in expected.records]
    assert actual.behaviour == expected.behaviour
    snapshot = json.loads((tmp_path / "run" / "status.json").read_text(encoding="utf8"))
    assert snapshot["completed"] == 1
    assert snapshot["failed"] == 0
