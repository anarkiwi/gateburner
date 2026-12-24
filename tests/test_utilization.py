"""Activity, queue and driver counters under deterministic clocks."""

from concurrent.futures import Future
from types import SimpleNamespace

from gateburner import gpu, utilization
from gateburner.profile import Profile, activity
from gateburner.__main__ import bottlenecks


def test_depth(monkeypatch):
    """Charge waits before dispatch, inside the pool and without any dispatch."""
    ticks = iter([0, 1, 1, 2, 3, 4])
    monkeypatch.setattr(utilization, "monotonic", lambda: next(ticks))
    queue = utilization.StageQueue()
    queue.append(-12)
    queue.append(5)
    future = Future()
    future.set_result(utilization.timed(abs, queue.popleft()))
    assert queue.result(future, 1) == 12
    data = queue.metrics(4, 2)
    assert data["queue_peak"] == 2 and data["queue_mean"] == 1.25
    assert data["queue_wait_s"] == 2
    assert data["mean_service_s"] == data["max_service_s"] == 1
    assert data["busy_pct"] == 12.5


def test_worker():
    """Exclude initialization and avoid counting a worker after exit."""
    profile = SimpleNamespace(rows={}, state={"completed": 0})
    for start, end in [(2, 5), (6, 8)]:
        Profile.event(profile, dict(pid=1, phase="running", started=start))
        Profile.event(profile, dict(pid=1, phase="done", ended=end))
    row = profile.rows[1]
    activity(row, 10)
    assert row["busy_s"] == 5 and row["idle_s"] == 3
    row.update(status="exited", sampled=10)
    activity(row, 20)
    assert row["idle_s"] == 3


def test_activity_optional():
    """Keep memory stats available when utilization queries are unsupported."""
    api = SimpleNamespace(NVMLError=RuntimeError)
    assert not gpu.utilization(api, 0)
    api.nvmlDeviceGetUtilizationRates = lambda _: SimpleNamespace(gpu=57, memory=29)
    assert gpu.utilization(api, 0) == dict(gpu_pct=57, memory_io_pct=29)


def test_comparison(capsys):
    """Independently identify shared-pool contention and saturated compute."""

    bottlenecks(
        [
            dict(name="read", queue_mean=3, busy_pct=28),
            dict(name="score", queue_mean=2, busy_pct=81),
        ]
    )
    output = capsys.readouterr().out
    assert "Largest mean queue read" in output
    assert "Highest stage occupancy score" in output
