"""Protocol 5 buffer handoff between the coordinator and Linux processes."""

from collections import deque
import ctypes
from dataclasses import dataclass, replace
import fcntl
from functools import cached_property
from importlib import import_module
import mmap
import os
import pickle
from resource import RLIMIT_NOFILE, getrlimit
import sys
from weakref import WeakSet, finalize

from .padding import round_up

PIPE = 65536  # Linux pipe capacity: larger pickles stall the executor feeder
_INLINE = 4096  # A page: mapping a smaller buffer costs more than pickling it
_UNTRACKED = {"trackfd": False} if sys.version_info >= (3, 13) else {}


class Slab:
    """Anonymous shared memory with one lasting mapping, optionally locked for the device."""

    def __init__(self, size=0):
        self.size = size
        self.fd = os.memfd_create("gateburner")
        self.unpin = None
        if size:
            os.ftruncate(self.fd, size)

    @cached_property
    def view(self):
        """The whole file as this process shares it."""
        return mmap.mmap(self.fd, 0, access=mmap.ACCESS_WRITE, **_UNTRACKED)

    @cached_property
    def address(self):
        """Where the mapping starts."""
        return ctypes.addressof(ctypes.c_char.from_buffer(self.view))

    def idle(self):
        """Whether no process maps the file. A reader's lock ends with its mapping."""
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(self.fd, fcntl.LOCK_UN)
        return True

    def pin(self, runtime):
        """Lock the pages once so the device writes them directly.

        ``runtime`` gives the driver's register and unregister calls. A slab that the
        driver refuses still works, at the speed of pageable memory.
        """
        if self.unpin is None:
            register, unregister = runtime
            locked = register(self.address, self.size, 0)
            self.unpin = unregister if not locked else id

    def close(self):
        """Unlock and drop this process's hold on the memory."""
        if self.unpin is not None:
            self.unpin(self.address)
        self.__dict__.pop("view", None)
        os.close(self.fd)


class Slabs:
    """Slabs whose last array here is gone, oldest first, kept to skip page faults.

    Finalizers return slabs from any thread at any time, so it relies on the atomic
    ends of a deque and holds no lock.
    """

    def __init__(self):
        self.free = deque()
        self.most = 0

    def _drain(self):
        while True:
            try:
                yield self.free.popleft()
            except IndexError:
                return

    def take(self, size):
        """Reuse a slab of this size that no worker maps, or make one.

        On a miss the oldest idle slabs go until they hold no more than the most ever
        in use, here or in workers.
        """
        kept = []
        for slab in self._drain():
            if slab.size == size and slab.idle():
                self.free.extend(kept)
                return slab
            kept.append(slab)
        idle = [slab for slab in kept if slab.idle()]
        spare = sum(slab.size for slab in idle)
        used = sum(slab.size for slab in kept) - spare
        used += sum(arena.slab.size for arena in list(Arena.live))
        self.most = max(self.most, used + size)
        for slab in idle:
            if spare <= self.most:
                break
            spare -= slab.size
            kept.remove(slab)
            slab.close()
        self.free.extend(kept)
        return Slab(size)

    def clear(self):
        """Close every slab no worker maps and return the bytes released."""
        kept, released = [], 0
        for slab in self._drain():
            if slab.idle():
                released += slab.size
                slab.close()
            else:
                kept.append(slab)
        self.free.extend(kept)
        return released


SLABS = Slabs()


class Arena:
    """Shared memory owned by the coordinator until its last array here is gone.

    A sized arena then returns its slab for reuse. An unsized one is for a worker to
    fill, and closes.
    """

    live: WeakSet = WeakSet()

    def __init__(self, size=0):
        self.slab = SLABS.take(round_up(size, 4)) if size else Slab()
        finalize(self, SLABS.free.append if size else Slab.close, self.slab)
        self.path = f"/proc/{os.getpid()}/fd/{self.slab.fd}"
        self.live.add(self)

    def __buffer__(self, _flags):
        return memoryview(self.slab.view)

    @classmethod
    def spare(cls):
        """Whether descriptors remain for payloads that a pipe or the heap could carry."""
        held = len(cls.live) + len(SLABS.free)
        return held < getrlimit(RLIMIT_NOFILE)[0] // 2

    def array(self, shape, dtype, start=0):
        """A view that keeps the arena alive."""
        return import_module("numpy").ndarray(shape, dtype, self, start)

    def map(self):
        """The whole file, traceable to this arena."""
        return memoryview(self.array(len(self.slab.view), "u1"))


@dataclass
class Shared:
    """A pickle whose buffers are spans of files held open by the coordinator."""

    files: list
    metadata: bytes
    spans: list
    owners: tuple = ()

    def __reduce__(self):
        return Shared, (self.files, self.metadata, self.spans)

    @property
    def nbytes(self):
        """Payload bytes in shared storage."""
        return sum(end - start for _, start, end in self.spans)

    def adopt(self, arena):
        """Own the arena a worker wrote this payload into."""
        return replace(self, owners=(arena,))

    def _build(self, views):
        return pickle.loads(
            self.metadata, buffers=(views[i][a:b] for i, a, b in self.spans)
        )

    def load(self):
        """Reconstruct arrays with private copy-on-write mappings."""
        views = []
        for path in self.files:
            with open(path, "rb") as stream:
                fcntl.flock(stream, fcntl.LOCK_SH)
                views.append(
                    memoryview(mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY))
                )
        return self._build(views)

    def attach(self):
        """Reconstruct arrays that :func:`pack` can pass on without a copy."""
        return self._build([arena.map() for arena in self.owners])


def hold(_arena, _future):
    """As a done callback, keep a descriptor its worker may still open."""


def _arena(raw):
    """Follow the exporters of an array buffer back to an arena."""
    owner = raw.obj
    if not hasattr(owner, "__array_interface__"):
        return None
    while owner is not None and not isinstance(owner, Arena):
        owner = (
            owner.obj if isinstance(owner, memoryview) else getattr(owner, "base", None)
        )
    return owner


def _write(fd, data, start):
    while data:
        written = os.pwrite(fd, data, start)
        data = data[written:]
        start += written


def _place(raws, target, fd):
    """Write or reference each buffer, giving its arena and span."""
    end = 0
    for raw in raws:
        arena = _arena(raw) if target else None
        if arena is None:
            arena, start = target, (end + 63) & ~63
            end = start + raw.nbytes
            _write(fd, raw, start)
        else:
            start = raw.obj.__array_interface__["data"][0] - arena.slab.address
        yield arena, start, start + raw.nbytes


def pack(value, *, snapshot=True, path=None):
    """Place protocol 5 buffers in shared memory, detaching other values on request.

    Arrays already in an arena are passed by reference. A worker writes into the
    coordinator's arena at ``path``, which then owns the result.
    """
    raws = []

    def separate(buffer):
        raw = buffer.raw()
        if raw.nbytes <= _INLINE:
            return True
        raws.append(raw)
        return False

    metadata = pickle.dumps(value, protocol=5, buffer_callback=separate)
    if not raws:
        return pickle.loads(metadata) if snapshot else value
    if path is None:
        target = Arena()
        places = list(_place(raws, target, target.slab.fd))
    else:
        fd = os.open(path, os.O_RDWR)
        try:
            places = list(_place(raws, None, fd))
        finally:
            os.close(fd)
    owners = tuple(dict.fromkeys(arena for arena, _, _ in places))
    files = [arena.path if arena else path for arena in owners]
    spans = [(owners.index(arena), start, end) for arena, start, end in places]
    return Shared(files, metadata, spans, owners)
