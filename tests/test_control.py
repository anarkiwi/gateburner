"""Admission changes, background recording and cooperative shutdown."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
import json
import threading

import pytest
import gateburner as gb
from gateburner import control


def test_recording(tmp_path):
    """Retain one worker across capture, backpressure, and catch-up."""
    grants = gb.Control(pressure="awaiting recorder")
    admitted = []
    releasing = threading.Event()
    started = threading.Event()
    drained = threading.Event()
    completed = []
    owners = set()

    def source():
        for item in range(6):
            admitted.append(item)
            yield item

    def analyze(item):
        owners.add(threading.get_native_id())
        if item == 0:
            started.set()
            assert releasing.wait(5)
        return item

    def consume():
        for result in gb.run(
            source(),
            gb.Stage(analyze, executor="thread"),
            control=grants,
            workers=1,
            profile_dir=tmp_path,
            timeout=10,
        ):
            completed.append(result)
            if result == 0:
                drained.set()

    with ThreadPoolExecutor(1) as pool:
        done = pool.submit(consume)
        assert not admitted
        grants.capture(free_slots=100, rate=10, ttl=5, drain=1, window=1)
        assert started.wait(5)
        grants.capture(free_slots=1, rate=10, ttl=5, drain=1)
        releasing.set()
        assert drained.wait(5)
        assert admitted == [0] and completed == [0]
        grants.update()
        done.result(timeout=10)
    assert completed == list(range(6))
    assert len(owners) == 1


def test_memory(tmp_path):
    """Respect simultaneous service and queue bytes without failing a viable item."""
    grants = gb.Control(memory=gb.Cost(8), external=gb.Cost(4), workers=1)
    observed = threading.Event()

    def load():
        observed.set()
        return gb.Cost(2)

    stream = gb.run(
        [-3],
        gb.Stage(abs, executor="thread"),
        workers=2,
        control=grants,
        external=load,
        estimate=lambda _: gb.Cost(7),
        budget=gb.Cost(20),
        timeout=5,
        profile_dir=tmp_path,
    )
    with ThreadPoolExecutor(1) as pool:
        done = pool.submit(list, stream)
        assert observed.wait(3)
        grants.update(memory=gb.Cost(7), external=gb.Cost(4), workers=1)
        assert done.result(timeout=5) == [3]
    state = json.loads((tmp_path / "job.json").read_text())["control"]
    assert state["cpu_slots"] == 1
    assert state["protected"]["host"] == 7 and state["external"]["host"] == 6


def test_stale(monkeypatch):
    """A producer must refresh even a previously healthy grant."""
    clock = [1.0]
    monkeypatch.setattr(control, "monotonic", lambda: clock[0])
    grants = gb.Control(ttl=3)
    grant, signal = grants.snapshot()
    assert not grant.reason
    clock[0] += 3
    assert grant.reason == "stale telemetry"
    grants.update()
    assert signal.done()
    for policy in (dict(workers=-1), dict(window=-1), dict(ttl=0)):
        with pytest.raises(ValueError):
            grants.update(**policy)
    with pytest.raises(TypeError):
        grants.update(memory=1)
    with pytest.raises(ValueError):
        grants.capture(free_slots=0, rate=0, drain=1, ttl=1)


def test_stop(tmp_path):
    """A fully reserved run must wake on cancellation and deadlines."""
    grants = gb.Control(workers=1)
    observed = threading.Event()

    def load():
        observed.set()
        return gb.Cost()

    with ThreadPoolExecutor(1) as pool:
        done = pool.submit(
            list,
            gb.run(
                [1], abs, workers=1, control=grants, external=load, profile_dir=tmp_path
            ),
        )
        assert observed.wait(3)
        grants.cancel()
        grants.cancel()
        with pytest.raises(CancelledError):
            done.result(timeout=3)
    assert json.loads((tmp_path / "job.json").read_text())["status"] == "cancelled"
    with pytest.raises(TimeoutError):
        list(
            gb.run(
                [1],
                abs,
                control=gb.Control(window=0),
                timeout=0.02,
                profile_dir=tmp_path / "timeout",
            )
        )
    with pytest.raises(ValueError):
        list(gb.run([1], abs, timeout=-1, profile_dir=tmp_path / "invalid"))


def test_idle_lane(tmp_path):
    """A hot key cannot strand the work for an idle owner."""
    released = threading.Event()

    def check(n):
        if n == 0:
            assert released.wait(5)
        if n == 1:
            released.set()
        return n

    stage = gb.Stage(check, executor="thread", affinity=lambda n: n % 2)
    assert sorted(gb.run([0, 2, 1], stage, workers=2, profile_dir=tmp_path)) == [
        0,
        1,
        2,
    ]


def test_key_local_order(tmp_path):
    """Another stream can finish before a slow predecessor releases its key."""
    released = threading.Event()

    @gb.stage(executor="thread")
    def first(item):
        if item == 0:
            assert released.wait(5)
        return item

    @gb.stage(executor="thread", affinity=lambda n: n % 2)
    def second(item):
        if item == 1:
            released.set()
        return item

    assert list(
        gb.run([0, 2, 1], first, second, workers=2, ordered=True, profile_dir=tmp_path)
    ) == [0, 2, 1]


def test_inbox(tmp_path):
    """Observe committed work during capture and drain after a dropped notification."""
    feed = gb.Inbox(1)
    grants = gb.Control(window=1)
    assert feed.offer(-1) and not feed.offer(-2)
    with gb.Checkpoint(tmp_path / "db") as db:
        stage = gb.Stage(abs, executor="thread")
        output = db.run(
            feed,
            stage,
            key=str,
            profile_dir=tmp_path / "live",
            control=grants,
            timeout=5,
        )
        assert next(output) == ("-1", 1)
        assert not feed.state()["closed"]
        assert feed.offer(-3)
        feed.close()
        assert list(output) == [("-3", 3)]
        assert list(
            db.run([-1, -2, -3], stage, key=str, profile_dir=tmp_path / "drain")
        ) == [("-2", 2)]
    state = json.loads((tmp_path / "live" / "job.json").read_text())["inbox"]
    assert state["closed"] and state["rejected"] == 1 and not state["queued"]
    assert not feed.offer(-4)


def test_idle_inbox(tmp_path):
    """Shutdown wakes a waiting stream reader."""
    with pytest.raises(ValueError):
        gb.Inbox(0)
    feed = gb.Inbox(1)
    with pytest.raises(TimeoutError):
        list(gb.run(feed, abs, timeout=0.1, profile_dir=tmp_path))
    assert feed.state()["closed"]
