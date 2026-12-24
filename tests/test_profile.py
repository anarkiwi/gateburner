"""Live inspection and failure retention."""

import json
import multiprocessing
import os
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock
from concurrent.futures.process import BrokenProcessPool

import pytest

import gateburner as gb
from gateburner import gpu
from gateburner.__main__ import main
from gateburner.profile import Profile, memory


def snapshot(directory):
    """Read the same snapshot as an operator."""
    return json.loads((directory / "status.json").read_text(encoding="utf8"))


def blocked(pipe):
    """Keep the worker blocked during inspection."""
    gb.progress("frames 24-48")
    if not pipe.poll(15):
        raise TimeoutError
    return pipe.recv()


@pytest.mark.parametrize("executor", [gb.ProcessPoolExecutor, gb.ThreadPoolExecutor])
def test_live(tmp_path, monkeypatch, capsys, executor):
    """Capture the live stack without stopping the worker."""
    published = threading.Event()
    original = Profile.publish

    def notify(self, history, finished):
        original(self, history, finished)
        if any(row.get("detail") for row in self.rows.values()):
            published.set()

    monkeypatch.setattr(Profile, "publish", notify)
    receive, send = multiprocessing.Pipe(duplex=False)
    with executor(
        1, profile_dir=tmp_path, interval=0.05, label=lambda *_: "sweep"
    ) as pool:
        result = pool.submit(blocked, receive)
        try:
            assert published.wait(10)
            state = snapshot(tmp_path)
            assert not state["finished"]
            pid, row = next(iter(state["workers"].items()))
            if "tid" in row:
                assert row["pid"] == os.getpid() and row["tid"] == int(pid)
                assert "rss" not in row and "high_water" not in row
            else:
                assert row["rss"] > 0
            assert row["phase"] == "running"
            monkeypatch.setattr(sys, "argv", ["gb", "status", str(tmp_path)])
            main()
            output = capsys.readouterr().out
            assert "frames 24-48" in output and "sweep" in output
            monkeypatch.setattr(sys, "argv", ["gb", "stack", str(tmp_path), pid])
            main()
        finally:
            send.send(42)
        assert result.result(timeout=10) == 42
    if "tid" in row:
        assert "blocked" in capsys.readouterr().out
    else:
        assert "blocked" in (tmp_path / f"{pid}.stack").read_text(encoding="utf8")
    assert snapshot(tmp_path)["finished"]
    monkeypatch.setattr(sys, "argv", ["gb", "status", str(tmp_path), "--json"])
    main()
    assert '"completed": 1' in capsys.readouterr().out


def test_exception(tmp_path):
    """Keep task error identity across worker reuse."""
    with gb.ProcessPoolExecutor(1, profile_dir=tmp_path) as pool:
        with pytest.raises(ZeroDivisionError):
            pool.submit(divmod, 1, 0).result(timeout=10)
        assert pool.submit(abs, -2).result(timeout=10) == 2
    state = snapshot(tmp_path)
    assert "ZeroDivisionError" in state["last_error"]["error"]
    assert state["failed"] == 1 and state["completed"] == 2


def test_death(tmp_path):
    """Abrupt exit retains the last task without inferring OOM."""
    with gb.ProcessPoolExecutor(1, profile_dir=tmp_path) as pool:
        with pytest.raises(BrokenProcessPool):
            pool.submit(os._exit, 9).result(timeout=10)
    row = next(iter(snapshot(tmp_path)["workers"].values()))
    assert row["phase"] == "running"
    assert row["status"] == "NoSuchProcess"
    assert row["label"] == "_exit"


def test_cgroup(tmp_path):
    """Read finite and missing limits."""
    assert not memory(tmp_path)
    for name, value in (
        ("events", "oom 3\noom_kill 2"),
        ("current", "99"),
        ("max", "123"),
        ("stat", "anon 9\ninactive_file 40"),
    ):
        (tmp_path / f"memory.{name}").write_text(value, encoding="ascii")
    assert memory(tmp_path) == {
        "current": 99,
        "limit": 123,
        "reclaimable": 40,
        "oom_kill": 2,
    }


def test_invalid(tmp_path):
    """Reject invalid profiles and prevent collisions."""
    with pytest.raises(ValueError):
        gb.ProcessPoolExecutor(interval=0)
    with pytest.raises(ValueError):
        gb.ProcessPoolExecutor(0, profile_dir=tmp_path)
    with pytest.raises(FileExistsError):
        gb.ProcessPoolExecutor(profile_dir=tmp_path)


def test_driver(monkeypatch):
    """Distinguish driver-level usage from per-process accounting."""

    api = Mock(NVMLError=RuntimeError)
    api.nvmlDeviceGetCount.return_value = 1
    api.nvmlDeviceGetMemoryInfo.return_value = SimpleNamespace(total=100, used=75)
    api.nvmlDeviceGetComputeRunningProcesses.return_value = [
        SimpleNamespace(pid=123, usedGpuMemory=50)
    ]
    monkeypatch.setattr(gpu, "import_module", lambda _: api)
    devices = gpu.Devices()
    assert devices.snapshot() == [
        {"index": 0, "total": 100, "used": 75, "compute_bytes": {123: 50}}
    ]
    api.nvmlDeviceGetCount.side_effect = RuntimeError("driver lost")
    assert devices.snapshot() == [{"error": "driver lost"}]
    devices.close()
    api.nvmlInit.side_effect = RuntimeError("missing")
    assert not gpu.Devices().snapshot()
