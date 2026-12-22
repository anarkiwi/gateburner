"""Timeout recovery on an isolated CPU worker."""

import json
import os
import threading
import pytest
import gateburner as gb


def block(which):
    """Only the middle job misses its deadline."""
    if which == 1:
        threading.Event().wait(15)
    return os.getpid()


def test_isolation(tmp_path):
    """Retire a stuck worker, retain progress and replace it for later work."""
    stage = gb.Stage(block, timeout=1, on_timeout=lambda n: -n)
    before, error, after = list(
        gb.run(range(3), stage, workers=1, profile_dir=tmp_path)
    )
    assert before != after and error == -1
    assert json.loads((tmp_path / "job.json").read_text())["stages"][0]["timeouts"] == 1
    with pytest.raises(ValueError, match="timeout"):
        gb.Stage(block, timeout=-1)
    with pytest.raises(ValueError, match="on_timeout"):
        gb.Stage(block, on_timeout=abs)
