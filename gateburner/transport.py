"""Protocol 5 buffer handoff between the coordinator and Linux processes."""

import ctypes
from dataclasses import dataclass, replace
import mmap
import os
import pickle
from resource import RLIMIT_NOFILE, getrlimit
import sys
from weakref import WeakSet, finalize

PIPE = 65536  # Linux pipe capacity: larger pickles stall the executor feeder
_INLINE = 4096  # A page: mapping a smaller buffer costs more than pickling it
_UNTRACKED = {"trackfd": False} if sys.version_info >= (3, 13) else {}


class Mapping(mmap.mmap):
    """Writable arena view whose arrays can be handed to a process by reference."""

    arena = None
    address = 0


class Arena:
    """Anonymous shared memory owned by the coordinator and closed with its last array."""

    live: WeakSet = WeakSet()

    def __init__(self, size=0):
        self.fd = os.memfd_create("gateburner")
        finalize(self, os.close, self.fd)
        self.path = f"/proc/{os.getpid()}/fd/{self.fd}"
        if size:
            os.ftruncate(self.fd, size)
        self.live.add(self)

    @classmethod
    def spare(cls):
        """Whether descriptors remain for payloads that a pipe or the heap could carry."""
        return len(cls.live) < getrlimit(RLIMIT_NOFILE)[0] // 2

    def map(self):
        """Share the whole file with this process."""
        mapping = Mapping(self.fd, 0, access=mmap.ACCESS_WRITE, **_UNTRACKED)
        mapping.arena = self
        mapping.address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
        return memoryview(mapping)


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
                views.append(
                    memoryview(mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY))
                )
        return self._build(views)

    def attach(self):
        """Reconstruct arrays that :func:`pack` can pass on without a copy."""
        return self._build([arena.map() for arena in self.owners])


def hold(_arena, _future):
    """As a done callback, keep a descriptor its worker may still open."""


def _mapping(raw):
    """Follow the exporters of an array buffer back to an arena."""
    owner = raw.obj
    if not hasattr(owner, "__array_interface__"):
        return None
    while owner is not None and not isinstance(owner, Mapping):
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
        mapping = _mapping(raw) if target else None
        if mapping is None:
            arena, start = target, (end + 63) & ~63
            end = start + raw.nbytes
            _write(fd, raw, start)
        else:
            arena = mapping.arena
            start = raw.obj.__array_interface__["data"][0] - mapping.address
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
        places = list(_place(raws, target, target.fd))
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
