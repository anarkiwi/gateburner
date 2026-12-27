"""Batches padded into pooled host storage on the way in and trimmed on the way out."""

from importlib import import_module
from itertools import accumulate

from .padding import round_up
from .transport import PIPE, Arena


def batch_shape(arrays, size, rows, exact):
    """Rows, common leading shape and padded length for a batch of host arrays."""
    if not arrays or any(a.shape[:-1] != arrays[0].shape[:-1] for a in arrays):
        raise ValueError("expected arrays with one leading shape")
    longest = max(a.shape[-1] for a in arrays)
    size = longest if size is None else size(longest) if callable(size) else size
    if rows is None:
        rows = len(arrays) if exact else round_up(len(arrays))
    if size < longest or rows < len(arrays):
        raise ValueError("batch exceeds its padded shape")
    return rows, *arrays[0].shape[:-1], size


def fill(plane, arrays):
    """Copy arrays into leading rows and zero the rest of the plane."""
    for row, array in zip(plane, arrays):
        row[..., : array.shape[-1]] = array
        row[..., array.shape[-1] :] = 0
    plane[len(arrays) :] = 0


def trim(batch, lengths):
    """Slice a device batch to the rows and longest length to download."""
    if isinstance(lengths, int):
        count, batch = lengths, batch[:lengths]
    else:
        widest = max(lengths, default=0)
        if widest > batch.shape[-1]:
            raise ValueError("length exceeds the batch")
        count, batch = len(lengths), batch[: len(lengths), ..., :widest]
    if batch.shape[0] != count:
        raise ValueError("batch has fewer rows than lengths")
    return batch


def lease(nbytes, shared):
    """An arena for rows a process reads, or none where a pipe or the heap serves."""
    return Arena(nbytes) if shared and nbytes > PIPE and Arena.spare() else None


def whole(batch, lengths):
    """Whether every row can be sent as it lies, without gathering its trimmed parts."""
    return (
        isinstance(lengths, int)
        or batch.ndim == 2
        or min(lengths, default=0) == batch.shape[-1]
    )


def detach(plane, lengths, shared):
    """Copy trimmed rows out of staging, into one arena when a process reads them."""
    numpy = import_module("numpy")
    rows = plane
    if not isinstance(lengths, int):
        rows = [row[..., :length] for row, length in zip(plane, lengths)]
    ends = list(accumulate((row.nbytes + 63) & ~63 for row in rows))
    store = lease(ends[-1] if ends else 0, shared)
    if store is None:
        return [numpy.array(row) for row in rows]
    result = []
    for row, start in zip(rows, (0, *ends)):
        view = store.array(row.shape, row.dtype, start)
        view[...] = row
        result.append(view)
    return result
