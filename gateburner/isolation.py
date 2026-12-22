"""Replace a CPU process after a per-call deadline using Pebble."""

from importlib import import_module
from multiprocessing import get_context

from . import _start, _run
from .profile import Profile


class Isolated:
    """A profiled process pool whose timeouts start in the worker."""

    def __init__(self, width, *, profile_dir, label, interval, initializer, initargs):
        pool = import_module("pebble").ProcessPool
        self.profile = Profile(profile_dir, interval)
        self.label = label
        self.pool = pool(
            max_workers=width,
            context=get_context("spawn"),
            initializer=_start,
            initargs=(self.profile.writer, profile_dir, initializer, initargs),
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            if exc[0]:
                self.pool.stop()
            else:
                self.pool.close()
            self.pool.join()
        finally:
            self.profile.close()

    def submit(self, fn, *args, timeout):
        """Keep task labels visible while a worker is blocked."""
        with self.profile.lock:
            task = self.profile.state["submitted"] + 1
            self.profile.state["submitted"] = task
        name = self.label(fn, args, {})
        return self.pool.schedule(_run, (fn, args, {}, task, name), timeout=timeout)
