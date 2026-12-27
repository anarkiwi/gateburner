"""Single-worker queues with deterministic key routing and owner-local leases."""

from concurrent.futures import BrokenExecutor, ThreadPoolExecutor
from contextlib import ExitStack, suppress
import threading
from weakref import ref
from zlib import crc32

_local = threading.local()


def _start(initializer, args):
    _local.leases = ExitStack()
    if initializer is not None:
        initializer(*args)


def acquire(manager):
    """Retain a context manager until the owning worker's final task."""
    if not hasattr(_local, "leases"):
        raise RuntimeError("declare managed resources on the stage")
    return _local.leases.enter_context(manager)


def _release(_label):
    _local.leases.close()


def _index(key, width):
    if isinstance(key, int):
        return key % width
    if isinstance(key, str):
        key = key.encode()
    if isinstance(key, bytes):
        return crc32(key) % width
    raise TypeError("affinity requires an integer, string or bytes")


class Lanes:
    """Route work to a lazily created set of single-worker executors."""

    def __init__(
        self, cls, width, *, profile_dir, initializer=None, initargs=(), **options
    ):
        self.cls = cls
        self.width = width
        self.directory = profile_dir
        self.options = dict(
            options, initializer=_start, initargs=(initializer, initargs)
        )
        self.workers = {}
        self.latest = [None] * width

    def __enter__(self):
        return self

    def _stop(self, *exc):
        """Workers take their time to exit, so they do it together."""
        if self.workers:
            with ThreadPoolExecutor(len(self.workers)) as closers:
                list(closers.map(lambda p: p.__exit__(*exc), self.workers.values()))

    def __exit__(self, *exc):
        with ExitStack() as drain:
            drain.push(self._stop)
            for pool in self.workers.values():
                with suppress(BrokenExecutor):
                    future = pool.submit(_release, "release resources")
                    drain.callback(future.exception if exc[0] else future.result)

    def _idle(self, index):
        latest = self.latest[index]
        future = latest() if latest else None
        return future is None or future.done()

    def available(self, key):
        """Inspect eligible lanes without reserving a worker."""
        if key is None:
            return any(map(self._idle, range(self.width)))
        return self._idle(_index(key, self.width))

    def submit(self, fn, *args, key=None):
        """Serialize equal keys and place unkeyed calls on idle workers."""
        index = (
            next(filter(self._idle, range(self.width)), 0)
            if key is None
            else _index(key, self.width)
        )
        if index not in self.workers:
            directory = self.directory.with_name(f"{self.directory.name}-{index}")
            self.workers[index] = self.cls(1, profile_dir=directory, **self.options)
        future = self.workers[index].submit(fn, *args)
        self.latest[index] = ref(future)
        return future
