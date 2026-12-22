"""Drop-in process scheduling with live, local job profiles."""

from concurrent import futures
import faulthandler
import json
import math
import multiprocessing
import os
import resource
import signal
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import psutil
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from .profile import Profile

_worker = SimpleNamespace()


def _send(**fields):
    payload = json.dumps({"pid": os.getpid(), **fields}, ensure_ascii=True)
    try:
        _worker.writer.send(payload.encode())
    except (BrokenPipeError, ConnectionResetError):
        pass


def _start(writer, directory, initializer, args):
    _worker.writer = writer
    _worker.stack = (directory / f"{os.getpid()}.stack").open("ab", buffering=0)
    faulthandler.register(signal.SIGUSR2, file=_worker.stack)
    _send(
        phase="initializing",
        born=psutil.Process().create_time(),
        started=time.time(),
        fd=_worker.stack.fileno(),
    )
    _worker.limits = threadpool_limits(limits=1)
    if initializer:
        initializer(*args)


def progress(detail):
    """Optionally identify the current substage or last processed range."""
    _send(detail=str(detail)[:512], updated=time.time())


def _run(fn, args, kwargs, task, label):
    now = time.time()
    _send(
        phase="running",
        task=task,
        label=label,
        started=now,
        updated=now,
        detail="",
        error=None,
    )
    try:
        result = fn(*args, **kwargs)
    except BaseException as exc:
        _send(
            phase="failed",
            high_water=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            error=f"{type(exc).__name__}: {exc}"[:1024],
            task=task,
            label=label,
            ended=time.time(),
        )
        raise
    _send(
        phase="done",
        ended=time.time(),
        high_water=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )
    return result


def capacity():
    """Respect both Linux affinity and a visible cgroup v2 quota."""
    width = len(os.sched_getaffinity(0))
    try:
        quota, period = (
            Path("/sys/fs/cgroup/cpu.max").read_text(encoding="ascii").split()
        )
        if quota != "max":
            width = min(width, math.ceil(int(quota) / int(period)))
    except OSError:
        pass
    return width


class ProcessPoolExecutor(futures.ProcessPoolExecutor):
    """Use a fresh profile directory per pool. A label receives fn, args, kwargs."""

    def __init__(
        self,
        max_workers=None,
        mp_context=None,
        initializer=None,
        initargs=(),
        *,
        max_tasks_per_child=None,
        profile_dir=None,
        label=None,
        interval=1.0,
    ):
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("interval must be positive and finite")
        context = mp_context or multiprocessing.get_context("spawn")
        if context.get_start_method() == "fork":
            raise ValueError("use spawn or forkserver for threaded profiling")
        if initializer is not None and not callable(initializer):
            raise TypeError("initializer must be callable")
        directory = Path(
            profile_dir or Path(".gateburner") / uuid.uuid4().hex
        ).absolute()
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.profile = Profile(directory, interval)
        self.label = label
        try:
            super().__init__(
                capacity() if max_workers is None else max_workers,
                mp_context=context,
                initializer=_start,
                initargs=(self.profile.writer, directory, initializer, initargs),
                max_tasks_per_child=max_tasks_per_child,
            )
        except BaseException:
            self.profile.close()
            raise
        print(f"gateburner status {directory}", file=sys.stderr)

    def submit(self, fn, /, *args, **kwargs):
        """Attach a task identity without serializing the label callback."""
        name = (
            self.label(fn, args, kwargs)
            if self.label
            else getattr(fn, "__qualname__", type(fn).__name__)
        )
        with self.profile.lock:
            task = self.profile.state["submitted"] + 1
            future = super().submit(_run, fn, args, kwargs, task, str(name)[:512])
            self.profile.state["submitted"] = task
            return future

    def shutdown(self, wait=True, *, cancel_futures=False):
        """Flush final diagnostics after workers exit."""
        super().shutdown(wait=wait, cancel_futures=cancel_futures)
        self.profile.close(wait)


def each(fn, jobs, *, workers=None, total=None, **options):
    """Yield (input, result) as jobs complete with one outstanding job per slot."""
    width = capacity() if workers is None else workers
    if total is None and hasattr(jobs, "__len__"):
        total = len(jobs)
    source = iter(jobs)
    with ProcessPoolExecutor(width, **options) as pool, tqdm(total=total) as meter:
        pending = {}
        while True:
            while len(pending) < width:
                try:
                    job = next(source)
                except StopIteration:
                    break
                pending[pool.submit(fn, job)] = job
            if not pending:
                return
            done, _ = futures.wait(pending, return_when=futures.FIRST_COMPLETED)
            for future in done:
                meter.update()
                yield pending.pop(future), future.result()
