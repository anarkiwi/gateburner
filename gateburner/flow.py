"""Coordinator-side grouping, ordered joins and durable result barriers."""

from collections import deque
from contextlib import closing
from functools import reduce
from heapq import heappop, heappush
from itertools import chain, count, pairwise
import json
from operator import index
import sqlite3
from threading import RLock

from .pipeline import checked_weight, run
from .control import Inbox
from .work import Part


def batches(items, *, limit, weight, max_items=None, group=None):
    """Pack adjacent compatible items under a positive integer weight ceiling."""
    limit = index(limit)
    item_limit = limit if max_items is None else index(max_items)
    if min(limit, item_limit) < 1:
        raise ValueError("positive batch limits required")
    batch = []
    used = 0
    previous = None
    for item in items:
        size = index(weight(item))
        if not 1 <= size <= limit:
            raise ValueError(f"weight {size} outside 1..{limit}")
        kind = group(item) if group is not None else None
        if batch and (used + size > limit or previous != kind):
            yield batch
            batch, used = [], 0
        batch.append(item)
        previous = kind
        used += size
        if used == limit or len(batch) == item_limit:
            yield batch
            batch, used = [], 0
    if batch:
        yield batch


def _fixed(item):
    if isinstance(item, Part) and item.minimum is not None:
        raise ValueError("keyed runs require indivisible descriptors")
    return item


def map(
    fn, jobs, *, weight=None, schedule="input", **options
):  # pylint: disable=redefined-builtin
    """Collect finite indivisible jobs in input order, with optional heavy-first dispatch."""
    if schedule not in ("input", "largest-first"):
        raise ValueError("expected input or largest-first schedule")
    items = [_fixed(job) for job in jobs]
    order = range(len(items))
    if weight is not None:
        weights = [checked_weight(weight(job)) for job in items]
        if schedule == "largest-first":
            order = sorted(order, key=weights.__getitem__, reverse=True)
        units = (weights[i] for i in order)
        options.setdefault("total", sum(weights))
        options["weight"] = lambda _: next(units)
    else:
        options.setdefault("total", len(items))
    positions = iter(order)
    answers = [None] * len(items)
    results = run(
        (items[i] for i in order), fn, result_key=lambda _: next(positions), **options
    )
    for position, answer in results:
        answers[position] = answer
    return answers


def _ordered(options):
    if not options.pop("ordered", True):
        raise ValueError("ordered delivery required")


def scatter(inputs, expand, *stages, key, initial, combine, **options):
    """Expand each parent and fold its child results in order. Skip empty groups."""
    _ordered(options)
    if isinstance(inputs, Inbox):
        options["streaming"] = inputs
    tags = deque()

    def children():
        end = object()
        for parent in inputs:
            identity = key(parent)
            for child, following in pairwise(chain(expand(parent), (end,))):
                tags.append((identity, following is end))
                yield _fixed(child)

    aggregate = initial()
    with closing(run(children(), *stages, ordered=True, **options)) as results:
        for result in results:
            identity, last = tags.popleft()
            aggregate = combine(aggregate, result)
            if last:
                yield identity, aggregate
                aggregate = initial()


def reduce_run(inputs, *stages, initial, combine, **options):
    """Return one folded result after all stages have shut down."""
    with closing(run(inputs, *stages, **options)) as results:
        return reduce(combine, results, initial)


def follow(inputs, *stages, expand, priority, window, **options):
    """Run a priority frontier. The coordinator expands each result before refilling."""
    inbox = Inbox(window)
    ready = []
    sequence = count()
    active = 0

    def admit(items):
        nonlocal active
        for item in items:
            heappush(ready, (priority(item), next(sequence), _fixed(item)))
        while ready and active < window:
            if not inbox.offer(heappop(ready)[2]):
                raise RuntimeError("closed work frontier")
            active += 1
        if not active:
            inbox.close()

    admit(inputs)
    if active:
        with closing(
            run(inbox, *stages, result_key=lambda job: job, window=window, **options)
        ) as results:
            for item, result in results:
                active -= 1
                admit(expand(item, result))


def _identity(value):
    if not isinstance(value, str) or not value:
        raise ValueError("expected a nonempty string key")
    return value


class Checkpoint:
    """Durable JSON results for a single coordinator and repeatable source."""

    def __init__(self, path):
        self.lock = RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS results "
            "(id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        with self.lock:
            self.db.close()

    def __contains__(self, key):
        with self.lock:
            row = self.db.execute(
                "SELECT 1 FROM results WHERE id=?", (_identity(key),)
            ).fetchone()
            return row is not None

    def pending(self, inputs, key):
        """Filter a replayable descriptor stream by committed ID."""
        for item in inputs:
            if key(item) not in self:
                yield item

    def commit(self, key, result):
        """Commit a JSON record atomically and reject conflicting replays."""
        payload = json.dumps(result, sort_keys=True, allow_nan=False)
        with self.lock, self.db:
            row = self.db.execute(
                "INSERT INTO results VALUES (?,?) ON CONFLICT(id) DO NOTHING",
                (_identity(key), payload),
            )
            if row.rowcount:
                return True
            prior = self.db.execute(
                "SELECT payload FROM results WHERE id=?", (key,)
            ).fetchone()
            if prior[0] != payload:
                raise ValueError(f"conflicting result for {key}")
            return False

    def items(self):
        """Stream all committed results in first-commit order."""
        with self.lock:
            cursor = self.db.execute("SELECT id,payload FROM results ORDER BY rowid")
        while True:
            with self.lock:
                row = cursor.fetchone()
            if row is None:
                return
            yield row[0], json.loads(row[1])

    def run(self, inputs, *stages, key, **options):
        """Yield newly committed pairs. Replay the source on restart."""
        if isinstance(inputs, Inbox):
            options["streaming"] = inputs
        ids = set()

        def pending():
            for item in inputs:
                identity = _identity(key(item))
                with self.lock:
                    if identity in ids or identity in self:
                        continue
                    ids.add(identity)
                yield _fixed(item)

        with closing(run(pending(), *stages, result_key=key, **options)) as results:
            for identity, value in results:
                with self.lock:
                    ids.remove(identity)
                    committed = self.commit(identity, value)
                if committed:
                    yield identity, value
