"""Worker-affine execution and cleanup on the owner thread or process."""

from contextlib import contextmanager
import os
import threading

import pytest

import gateburner as gb
from gateburner.lanes import Lanes, acquire


@contextmanager
def lease(path, fail):
    """Track acquisition and finalization with native worker identities."""
    owner = (os.getpid(), threading.get_native_id())
    try:
        yield owner
    finally:
        with path.open("a", encoding="utf8") as stream:
            print(owner, (os.getpid(), threading.get_native_id()), file=stream)
        if fail:
            raise ValueError("release failure")


def hold(path, fail=False):
    """Acquire a lease and record the caller."""
    return acquire(lease(path, fail))


@pytest.mark.parametrize("cls", [gb.ThreadPoolExecutor, gb.ProcessPoolExecutor])
def test_ownership(tmp_path, cls):
    """Two independently scheduled lanes release all leases on their owners."""
    with Lanes(cls, 2, profile_dir=tmp_path / "pool") as pool:
        first = pool.submit(hold, tmp_path / "a", key=0)
        second = pool.submit(hold, tmp_path / "b", key=1)
        again = pool.submit(hold, tmp_path / "a", key=0)
        assert first.result() == again.result() != second.result()
        assert not (tmp_path / "a").exists()
    for name, owner, count in (("a", first.result(), 2), ("b", second.result(), 1)):
        assert (tmp_path / name).read_text(
            encoding="utf8"
        ) == f"{owner} {owner}\n" * count


def test_failure(tmp_path):
    """Release every lane and preserve a primary task exception."""
    with pytest.raises(ValueError, match="release failure"):
        with Lanes(gb.ThreadPoolExecutor, 2, profile_dir=tmp_path / "pool") as pool:
            pool.submit(hold, tmp_path / "a", key=0)
            pool.submit(hold, tmp_path / "b", True, key=1)
    assert (tmp_path / "a").exists()
    with pytest.raises(TypeError, match="affinity"):
        with Lanes(gb.ThreadPoolExecutor, 2, profile_dir=tmp_path / "other") as pool:
            pool.submit(hold, tmp_path / "c", True)
            pool.submit(hold, tmp_path / "c", key=[])
    assert (tmp_path / "c").exists()
    with pytest.raises(RuntimeError, match="declare"):
        acquire(lease(tmp_path / "unused", False))


def test_text(tmp_path):
    """Strings and UTF-8 bytes select the same queue."""
    with Lanes(gb.ThreadPoolExecutor, 4, profile_dir=tmp_path / "pool") as pool:
        first = pool.submit(threading.get_native_id, key="café")
        assert (
            first.result()
            == pool.submit(threading.get_native_id, key="café".encode()).result()
        )


def test_pipeline_order(tmp_path):
    """Even after an out-of-order predecessor, update state in source order."""
    later = threading.Event()
    releases = []

    @gb.resource(managed=True)
    @contextmanager
    def state(_ctx):
        owner = threading.get_native_id()
        rows = []
        try:
            yield rows
        finally:
            releases.append((owner, threading.get_native_id(), rows))

    @gb.stage(executor="thread")
    def prepare(pair):
        key, value = pair
        if value == 0:
            assert later.wait(timeout=10)
        if value == 2:
            later.set()
        return key, value + 10

    @gb.stage(
        executor="thread",
        affinity=lambda pair: pair[0] if pair[1] < 10 else 0,
        resources=(state,),
    )
    def append(pair, ctx):
        rows = state(ctx)
        list.append(rows, pair)
        return len(rows)

    values = [(0, 0), (0, 1), (1, 2), (1, 3)]
    assert list(
        gb.run(values, prepare, append, workers=2, ordered=True, profile_dir=tmp_path)
    ) == [1, 2, 1, 2]
    assert sorted(rows for _, _, rows in releases) == [
        [(0, 10), (0, 11)],
        [(1, 12), (1, 13)],
    ]
    assert all(a == b for a, b, _ in releases)


def test_managed_error(tmp_path):
    """Release a managed resource even with no explicit affinity and a failed stage."""
    released = []

    @gb.resource(managed=True)
    @contextmanager
    def session(_ctx):
        try:
            yield threading.get_native_id()
        finally:
            released.append(threading.get_native_id())

    @gb.stage(executor="thread", resources=(session,))
    def fail(value, ctx):
        value.append(session(ctx))
        raise LookupError("failed stage")

    owners = []
    with pytest.raises(LookupError, match="failed stage"):
        list(gb.run([owners], fail, workers=1, profile_dir=tmp_path))
    assert len(owners) == 1
    assert owners == released


def test_available(tmp_path):
    """Only the submitting coordinator chooses an idle lane."""
    release = threading.Event()
    with Lanes(gb.ThreadPoolExecutor, 2, profile_dir=tmp_path / "pool") as pool:
        try:
            assert pool.available(0) and pool.available(0)
            first = pool.submit(release.wait, 10, key=0)
            assert not pool.available(0) and pool.available(None)
            second = pool.submit(release.wait, 10)
            assert not pool.available(1) and not pool.available(None)
        finally:
            release.set()
        assert first.result() and pool.available(0)
        assert second.result() and pool.available(1)
