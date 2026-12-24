"""Protocol 5 buffer handoff from coordinator to a Linux process."""

from dataclasses import dataclass
import mmap
import os
import pickle
from weakref import finalize


@dataclass
class Shared:
    """The submitting coordinator holds the descriptor until the future finishes."""

    path: str
    metadata: bytes
    spans: list

    @property
    def nbytes(self):
        """Resident shared bytes."""
        return self.spans[-1][1]

    def load(self):
        """Reconstruct arrays with private copy-on-write mappings."""
        with open(self.path, "rb") as stream:
            view = memoryview(mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY))
        return pickle.loads(self.metadata, buffers=(view[a:b] for a, b in self.spans))


def pack(value, *, snapshot=True):
    """Place protocol 5 buffers in shared memory, detaching other values on request."""
    buffers = []
    metadata = pickle.dumps(value, protocol=5, buffer_callback=buffers.append)
    if not any(buf.raw().nbytes for buf in buffers):
        return pickle.loads(metadata, buffers=buffers) if snapshot else value
    fd = os.memfd_create("gateburner")
    spans = []
    try:
        for buf in buffers:
            data = buf.raw()
            start = (spans[-1][1] + 63) & ~63 if spans else 0
            end = start + len(data)
            spans.append((start, end))
            while data:
                data = data[os.pwrite(fd, data, start) :]
                start = end - len(data)
        result = Shared(f"/proc/{os.getpid()}/fd/{fd}", metadata, spans)
        finalize(result, os.close, fd)
        return result
    except BaseException:
        os.close(fd)
        raise
