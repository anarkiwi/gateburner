"""Reusable worker pools for sequential bounded pipelines."""

from concurrent.futures import BrokenExecutor
from contextlib import ExitStack, contextmanager
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import uuid

from . import (
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    capacity,
    in_stage,
    _drain,
    _process_initializer,
)
from .utilization import timed


def coordinator():
    """Allow orchestration in an executor, but never recursive pipeline stages."""
    if in_stage():
        raise RuntimeError("cannot start a nested pipeline inside a stage")


class Session:
    """Own the executors used by sequential runs under one worker budget."""

    def __init__(
        self,
        workers=None,
        *,
        initializer=None,
        initargs=(),
        parent_death=False,
        native_threads=None,
        profile_dir=None,
        transient=False,
        interval=1.0,
        label=None,
    ):
        self.workers = capacity() if workers is None else workers
        if self.workers < 1 or not math.isfinite(interval) or interval <= 0:
            raise ValueError("positive workers and sampling interval required")
        self._requested = initializer, tuple(initargs)
        self.setup = (
            _process_initializer(initializer, parent_death, native_threads),
            self._requested[1],
        )
        self.interval = interval
        self.label = label
        self.profiles = []
        self._pools = {}
        self._stack = ExitStack()
        self._active = threading.Lock()
        self._open = False
        self._root = Path(profile_dir).absolute() if profile_dir else None
        self._transient = transient
        self.directory = None

    def __enter__(self):
        coordinator()
        if self.directory is not None:
            raise RuntimeError("session has already been entered")
        if self._transient:
            if self._root:
                self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.directory = Path(
                self._stack.enter_context(TemporaryDirectory(dir=self._root))
            )
        else:
            self.directory = (
                self._root or Path(".gateburner", uuid.uuid4().hex).absolute()
            )
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._open = True
        return self

    def __exit__(self, *exc):
        self._open = False
        with self._stack:
            for kind in list(self._pools):
                self._stack.callback(self.discard, kind)

    def _label(self, fn, args, kwargs):
        if fn is timed:
            return args[-1]
        if self.label:
            return self.label(fn, args, kwargs)
        return getattr(fn, "__qualname__", type(fn).__name__)

    def pool(self, kind):
        """Borrow one pool. The session owns shutdown and the caller bounds submits."""
        coordinator()
        if not self._open:
            raise RuntimeError("session must be open")
        if kind not in ("process", "thread", "cuda"):
            raise ValueError("expected process, thread or cuda")
        if kind not in self._pools:
            cls = ProcessPoolExecutor if kind == "process" else ThreadPoolExecutor
            setup = self.setup if kind == "process" else (None, ())
            directory = self.directory / f"{kind}-{uuid.uuid4().hex}"
            self._pools[kind] = cls(
                self.workers,
                initializer=setup[0],
                initargs=setup[1],
                profile_dir=directory,
                label=self._label,
                interval=self.interval,
            )
            self.profiles.append(str(directory))
        return self._pools[kind]

    def discard(self, kind):
        """Retire a failed borrowed pool before requesting a replacement."""
        pool = self._pools.pop(kind, None)
        if pool is not None:
            pool.shutdown(cancel_futures=True)

    def configure(self, workers, setup):
        """Validate overrides and inherit immutable pool settings."""
        if not self._open:
            raise RuntimeError("session must be open")
        if workers is not None and workers != self.workers:
            raise ValueError("workers must match the session")
        if setup not in ((None, ()), self._requested):
            raise ValueError("initializer and initargs must match the session")
        return self.workers, self.setup

    @contextmanager
    def lease(self, job):
        """Keep shared descriptors alive until pending work drains on close or error."""
        if not self._active.acquire(blocking=False):
            raise RuntimeError("session runs must be sequential")
        try:
            try:
                yield
            finally:
                _drain(job.running)
                job.running.clear()
        except BrokenExecutor:
            for kind, pool in job.pools.items():
                if pool is self._pools.get(kind):
                    self.discard(kind)
            raise
        finally:
            self._active.release()
