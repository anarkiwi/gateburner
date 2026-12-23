"""Executor lifetime, diagnostics and failures across sequential pipelines."""

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import json
from multiprocessing import get_context
import select
import os
from pathlib import Path
import threading

import numpy as np
import pytest
from threadpoolctl import threadpool_info

import gateburner as gb

THREAD = gb.Stage(abs, executor="thread")


def _setup(marker):
    os.environ["GB_TEST_MARKER"] = marker


def _identity(value):
    return os.getpid(), os.environ["GB_TEST_MARKER"], value


def _exit(code):
    os._exit(code)


def test_reuse(tmp_path, capsys):
    """Keep initialized workers and publish separate job summaries."""
    with gb.Session(
        1, profile_dir=tmp_path, initializer=_setup, initargs=("ready",)
    ) as session:
        process = session.pool("process")
        thread = session.pool("thread")
        pid, marker, _ = process.submit(_identity, 0).result()
        assert pid != os.getpid() and marker == "ready"
        for i in (1, 2):
            result = gb.run([-i], THREAD, _identity, session=session, progress=False)
            assert list(result) == [(pid, marker, i)]
            assert process is session.pool("process")
            assert thread is session.pool("thread")
        assert len(session.profiles) == 2
    assert "it/s" not in capsys.readouterr().err
    jobs = list(tmp_path.glob("run-*/job.json"))
    assert len(jobs) == 2
    for job in jobs:
        assert json.loads(job.read_text(encoding="utf8"))["status"] == "finished"
        assert (job.parent / "process").resolve() == Path(session.profiles[0])
    for directory, completed in zip(session.profiles, (3, 2)):
        state = json.loads((Path(directory) / "status.json").read_text(encoding="utf8"))
        assert state["completed"] == completed and state["finished"]


def test_lifecycle(tmp_path):
    """Reject configuration drift, overlapping runs and invalid lifetimes."""
    session = gb.Session(1, profile_dir=tmp_path, transient=True)
    with pytest.raises(RuntimeError, match="open"):
        session.pool("thread")
    with session:
        with pytest.raises(ValueError, match="workers"):
            list(gb.run([1], abs, workers=2, session=session))
        with pytest.raises(ValueError, match="initializer"):
            list(gb.run([1], abs, initializer=_setup, session=session))
        with pytest.raises(ValueError, match="expected"):
            session.pool("other")
        results = gb.run(range(10), THREAD, session=session)
        assert next(results) == 0
        with pytest.raises(RuntimeError, match="sequential"):
            list(gb.run([1], THREAD, session=session))
        results.close()
        assert list(gb.run([-3], THREAD, session=session)) == [3]
        assert session.pool("cuda") is not session.pool("thread")
    assert not session.directory.exists()
    with pytest.raises(RuntimeError, match="open"):
        list(gb.run([1], THREAD, session=session))


def test_broken_pool(tmp_path):
    """A process death retires the executor before the next job."""
    with gb.Session(1, profile_dir=tmp_path) as session:
        original = session.pool("process")
        with pytest.raises(BrokenProcessPool):
            list(gb.run([1, 2], gb.Stage(_exit, strict=False), session=session))
        assert list(gb.run([-1], abs, session=session)) == [1]
        assert session.pool("process") is not original


def test_failure_drains(tmp_path):
    """A failed result cannot leave an active sibling in a borrowed executor."""
    barrier = threading.Barrier(2)
    ended = threading.Event()

    def work(i):
        barrier.wait(timeout=10)
        if i:
            raise ValueError("failed stage")
        ended.set()

    with gb.Session(2, profile_dir=tmp_path) as session:
        stage = gb.Stage(work, executor="thread", strict=False)
        with pytest.raises(ValueError, match="failed stage"):
            list(gb.run(range(2), stage, session=session))
        assert ended.is_set()
        assert list(gb.run([1], THREAD, session=session)) == [1]


def test_orchestration(tmp_path):
    """Bare executors may orchestrate, while unchecked stages reject nesting."""

    def nested(value):
        return list(gb.run([value], THREAD, workers=1, profile_dir=tmp_path / "inner"))

    with gb.ThreadPoolExecutor(1, profile_dir=tmp_path / "outer") as pool:
        assert pool.submit(nested, -2).result() == [2]
    with gb.Session(1, profile_dir=tmp_path) as session:
        stage = gb.Stage(nested, executor="thread", strict=False)
        with pytest.raises(RuntimeError, match="nested pipeline"):
            list(gb.run([1], stage, session=session))


def _thread_limit():
    return os.environ["OMP_NUM_THREADS"], threadpool_info()


def test_thread_policy(tmp_path, monkeypatch):
    """Apply native limits to loaded libraries and future worker imports."""
    monkeypatch.setenv("OMP_NUM_THREADS", "6")
    with gb.Session(
        1,
        native_threads=2,
        profile_dir=tmp_path,
        initializer=_setup,
        initargs=(np.str_("active"),),
    ) as session:
        threads, libraries = session.pool("process").submit(_thread_limit).result()
        assert threads == "2"
        assert libraries and all(entry["num_threads"] == 2 for entry in libraries)
    assert os.environ["OMP_NUM_THREADS"] == "6"
    with pytest.raises(ValueError, match="native_threads"):
        gb.Session(native_threads=0)


def test_parent_death(tmp_path):
    """Linux binds spawned workers to the thread which created them."""
    with pytest.raises(ValueError, match="requires spawn"):
        gb.ProcessPoolExecutor(mp_context=get_context("forkserver"), parent_death=True)

    with gb.ProcessPoolExecutor(1, parent_death=True, profile_dir=tmp_path) as pool:
        with ThreadPoolExecutor(1) as launcher:
            pid = launcher.submit(lambda: pool.submit(os.getpid).result(10)).result(15)
            descriptor = os.pidfd_open(pid)
        try:
            assert select.select([descriptor], [], [], 10)[0]
        finally:
            os.close(descriptor)
