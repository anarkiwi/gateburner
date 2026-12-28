"""Drop-in process scheduling with live, local job profiles."""

from concurrent import futures
import ctypes
import faulthandler
from functools import partial
import json
import math
import multiprocessing
from operator import index
import os
from queue import SimpleQueue
import signal
import sys
import time
import threading
import uuid
from pathlib import Path

import psutil
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from .profile import Profile, high_water, resident

_worker = threading.local()


def current_context():
    """Return the executing stage's context, or None outside a stage."""
    return getattr(_worker, "context", None)


def in_stage():
    """Whether the current worker is executing a stage."""
    return getattr(_worker, "in_stage", False)


def thread_allowance():
    """Threads a compiled kernel may use here, or None outside a worker."""
    return getattr(_worker, "threads", 1 if in_stage() else None)


def lifetime_peak():
    """Peak RSS of this process across the per-task counter resets."""
    _worker.high_water = max(getattr(_worker, "high_water", 0), high_water())
    return _worker.high_water


def _send(**fields):
    if hasattr(_worker, "tid"):
        fields["tid"] = _worker.tid
    elif fields.get("phase") in ("done", "failed"):
        fields["high_water"] = lifetime_peak()
    payload = json.dumps({"pid": os.getpid(), **fields}, ensure_ascii=True)
    try:
        _worker.writer.send(payload.encode())
    except (BrokenPipeError, ConnectionResetError):
        pass


def _initialize(parent, threads, initializer, *args):
    if parent is not None:
        pr_set_pdeathsig = 1
        if ctypes.CDLL(None, use_errno=True).prctl(
            pr_set_pdeathsig, signal.SIGKILL, 0, 0, 0
        ):
            raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG)")
        if os.getppid() != parent:
            os._exit(1)
    if threads is not None:
        for name in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        ):
            os.environ[name] = str(threads)
        _worker.limits = threadpool_limits(limits=threads)
        _worker.threads = threads
    if initializer is not None:
        initializer(*args)


def _process_initializer(initializer, parent_death, native_threads):
    if initializer is not None and not callable(initializer):
        raise TypeError("initializer must be callable")
    if native_threads is not None:
        native_threads = index(native_threads)
        if native_threads < 1:
            raise ValueError("native_threads must be positive")
    elif not parent_death:
        return initializer
    return partial(
        _initialize, os.getpid() if parent_death else None, native_threads, initializer
    )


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
    _worker.threads = 1
    if initializer:
        initializer(*args)


def _start_thread(writer, _directory, initializer, args):
    _worker.writer = writer.dup()
    _worker.tid = threading.get_native_id()
    _send(phase="initializing", ident=threading.get_ident(), started=time.time())
    if initializer:
        initializer(*args)


def progress(detail):
    """Optionally identify the current substage or last processed range."""
    if hasattr(_worker, "writer"):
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
        **({} if hasattr(_worker, "tid") else {"base": resident()}),
    )
    try:
        result = fn(*args, **kwargs)
    except BaseException as exc:
        _send(
            phase="failed",
            error=f"{type(exc).__name__}: {exc}"[:1024],
            task=task,
            label=label,
            ended=time.time(),
        )
        raise
    _send(
        phase="done",
        ended=time.time(),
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


class _Profiled(futures.Executor):
    """Attach task events and a sampling thread to an executor."""

    def __init__(
        self,
        max_workers,
        profile_dir,
        label,
        interval,
        initializer,
        initargs,
        start,
        **options,
    ):
        if initializer is not None and not callable(initializer):
            raise TypeError("initializer must be callable")
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("interval must be positive and finite")
        directory = Path(
            profile_dir or Path(".gateburner") / uuid.uuid4().hex
        ).absolute()
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.profile = Profile(directory, interval)
        self.label = label
        try:
            super().__init__(
                capacity() if max_workers is None else max_workers,
                initializer=start,
                initargs=(self.profile.writer, directory, initializer, initargs),
                **options,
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


class ThreadPoolExecutor(_Profiled, futures.ThreadPoolExecutor):
    """Share application state and report individual Linux thread IDs."""

    def __init__(
        self,
        max_workers=None,
        thread_name_prefix="",
        initializer=None,
        initargs=(),
        *,
        profile_dir=None,
        label=None,
        interval=1.0,
    ):
        super().__init__(
            max_workers,
            profile_dir,
            label,
            interval,
            initializer,
            initargs,
            _start_thread,
            thread_name_prefix=thread_name_prefix,
        )


class ProcessPoolExecutor(_Profiled, futures.ProcessPoolExecutor):
    """Use a fresh profile directory per pool. A label receives fn, args, kwargs."""

    def __init__(
        self,
        max_workers=None,
        mp_context=None,
        initializer=None,
        initargs=(),
        *,
        max_tasks_per_child=None,
        parent_death=False,
        native_threads=None,
        profile_dir=None,
        label=None,
        interval=1.0,
    ):
        context = mp_context or multiprocessing.get_context("spawn")
        if context.get_start_method() == "fork":
            raise ValueError("use spawn or forkserver for threaded profiling")
        if parent_death and context.get_start_method() != "spawn":
            raise ValueError("parent_death requires spawn")
        initializer = _process_initializer(initializer, parent_death, native_threads)
        super().__init__(
            max_workers,
            profile_dir,
            label,
            interval,
            initializer,
            initargs,
            _start,
            mp_context=context,
            max_tasks_per_child=max_tasks_per_child,
        )


def each(fn, jobs, *, workers=None, total=None, **options):
    """Yield (input, result) as jobs complete with one outstanding job per slot."""
    width = capacity() if workers is None else workers
    if total is None and hasattr(jobs, "__len__"):
        total = len(jobs)
    with ProcessPoolExecutor(width, **options) as pool, tqdm(total=total) as meter:
        for pair in completed(lambda job: pool.submit(fn, job), jobs, width):
            meter.update()
            yield pair


def _drain(pending):
    running = [future for future in pending if not future.cancel()]
    if running:
        futures.wait(running)


def completed(submit, jobs, window):
    """Bound submissions on a borrowed executor and drain outstanding work on close."""
    if window < 1:
        raise ValueError("positive window required")
    source = iter(jobs)
    pending = {}
    ready = SimpleQueue()
    try:
        while True:
            while len(pending) < window:
                try:
                    job = next(source)
                except StopIteration:
                    break
                future = submit(job)
                pending[future] = job
                future.add_done_callback(ready.put)
            if not pending:
                return
            future = ready.get()
            yield pending.pop(future), future.result()
    finally:
        _drain(pending)


def __getattr__(name):
    """Keep executor-only and spawned workers free of pipeline dependencies."""
    from importlib import import_module  # pylint: disable=import-outside-toplevel

    for module, names in (
        ("placement", ("Placement",)),
        ("control", ("Control", "Inbox")),
        ("flow", ("map", "batches", "follow", "scatter", "reduce_run", "Checkpoint")),
        ("pipeline", ("Stage", "stage", "run")),
        ("coalesce", ("Coalesce",)),
        ("padding", ("Sizes",)),
        ("session", ("Session",)),
        ("errors", ("PolicyViolation",)),
        ("dsp", ("DSP",)),
        ("memory", ("Cost", "resource", "footprint")),
        ("work", ("Part", "MappedPart", "partition")),
        ("tensors", ("TensorContext",)),
        ("backend", ("Context",)),
        ("kernels", ("Kernel",)),
    ):
        if name in names:
            value = getattr(import_module(f".{module}", __name__), name)
            globals()[name] = value
            return value
    raise AttributeError(name)
