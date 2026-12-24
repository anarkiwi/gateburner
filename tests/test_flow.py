"""Exercise variable work and restart semantics."""

from contextlib import closing
from operator import add
from threading import Event
import pytest
import gateburner as gb

from gateburner.flow import Checkpoint, batches, follow, reduce_run, scatter
from gateburner.pipeline import Stage
from gateburner.work import partition


def test_batches():
    """Split on totals, count and compatibility without sorting."""
    source = iter((3, 3, 1, 2, 2, 2, 3))
    chunks = batches(source, limit=6, weight=int, max_items=2, group=lambda x: x % 2)
    assert next(chunks) == [3, 3]
    assert list(chunks) == [[1], [2, 2], [2], [3]]
    assert list(batches([4, 3], limit=5, weight=int)) == [[4], [3]]
    for size in (0, 9):
        with pytest.raises(ValueError):
            list(batches([size], limit=5, weight=int))
    with pytest.raises(ValueError):
        list(batches([], limit=0, weight=int))


def test_join(tmp_path):
    """One wide group exceeds the window. Identical adjacent IDs remain independent."""
    opts = dict(workers=2, window=2, streaming=True, profile_dir=tmp_path)
    groups = scatter(
        [7, 0, 2, 2],
        range,
        Stage(str, executor="thread"),
        key=str,
        initial=str,
        combine=add,
        **opts,
    )
    assert list(groups) == [("7", "0123456"), ("2", "01"), ("2", "01")]
    assert (
        reduce_run(
            [-2, 1],
            Stage(abs, executor="thread"),
            initial=4,
            combine=add,
            profile_dir=tmp_path / "sum",
        )
        == 7
    )


def test_restart(tmp_path):
    """Closing before a delivered result leaves its input eligible for retry."""
    path = tmp_path / "records.db"
    seen = []

    def work(n):
        seen.append(n)
        return {"square": n * n}

    def resume(db, profile):
        return db.run(
            range(4),
            Stage(work, executor="thread"),
            key=str,
            profile_dir=tmp_path / profile,
            workers=1,
            window=1,
            streaming=True,
        )

    with Checkpoint(path) as db:
        with closing(resume(db, "a")) as results:
            assert next(results) == ("0", {"square": 0})
    with Checkpoint(path) as db:
        assert list(db.pending(range(4), str)) == [1, 2, 3]
        assert [k for k, _ in resume(db, "b")] == ["1", "2", "3"]
        assert seen == list(range(4))
        assert list(db.items()) == [(str(i), {"square": i * i}) for i in range(4)]
        assert not db.commit("1", {"square": 1})
        with pytest.raises(ValueError, match="conflicting"):
            db.commit("1", {"square": 3})
        with pytest.raises(ValueError):
            db.commit("", 1)
        with pytest.raises(ValueError, match="ordered"):
            list(
                scatter(
                    [], range, abs, key=str, initial=str, combine=add, ordered=False
                )
            )
        with pytest.raises(ValueError, match="indivisible"):
            list(
                db.run(
                    partition([[1, 2]], size=2, minimum=1),
                    abs,
                    key=str,
                    profile_dir=tmp_path / "c",
                )
            )


def test_duplicate_and_failure(tmp_path):
    """Deduplicate active IDs and retry after a worker exception."""
    seen = []

    def work(n):
        seen.append(n)
        if n == 2:
            raise ValueError("reject")
        return n

    with Checkpoint(tmp_path / "records.db") as db:
        with pytest.raises(ValueError, match="reject"):
            list(
                db.run(
                    [1, 1, 2],
                    Stage(work, executor="thread"),
                    workers=1,
                    window=3,
                    key=str,
                    profile_dir=tmp_path / "first",
                )
            )
        assert seen == [1, 2]
        missing = list(db.pending([1, 2], str))
        assert 2 in missing
        assert sorted(
            db.run(
                [1, 2],
                Stage(abs, executor="thread"),
                key=str,
                profile_dir=tmp_path / "retry",
            )
        ) == [(str(i), i) for i in missing]


def test_out_of_order(tmp_path):
    """Commit fast work before a blocked first item."""
    release = Event()

    def work(value):
        if value == 0:
            assert release.wait(timeout=10)
        return value + 10

    with Checkpoint(tmp_path / "records.db") as db:
        pairs = db.run(
            [0, 1, 1],
            Stage(work, executor="thread"),
            key=str,
            workers=2,
            window=3,
            streaming=True,
            profile_dir=tmp_path / "fast",
        )
        try:
            assert next(pairs) == ("1", 11)
            assert "1" in db and "0" not in db
        finally:
            release.set()
        assert list(pairs) == [("0", 10)]


def test_lazy_scatter(tmp_path):
    """A blocked parent stream cannot be materialized up front."""
    freed = Event()

    def source(_):
        yield 0
        yield 1
        assert freed.is_set()
        yield 2

    def work(value):
        freed.set()
        return value

    assert list(
        scatter(
            [3],
            source,
            Stage(work, executor="thread"),
            key=str,
            initial=int,
            combine=add,
            window=1,
            workers=1,
            profile_dir=tmp_path,
        )
    ) == [("3", 3)]


def test_live_reads(tmp_path):
    """Read committed IDs during concurrent streaming lookups and replay."""
    with Checkpoint(tmp_path / "live.db") as db:
        records = range(128)
        with closing(
            db.run(
                (*records, *records),
                Stage(abs, executor="thread"),
                key=str,
                streaming=True,
                workers=2,
                window=4,
                profile_dir=tmp_path / "live",
            )
        ) as results:
            seen = {}
            for key, result in results:
                assert key in db and key not in seen
                seen[key] = result
                assert dict(db.items()) == seen
        assert seen == {str(i): i for i in records}


@pytest.mark.parametrize("workers", [1, 2])
def test_frontier(tmp_path, workers):
    """A newly available child can outrank an older root. Repeated keys are distinct."""
    seen = []

    def expand(job, value):
        seen.append((job, value))
        return [-1] if value > 1 else []

    follow(
        [-3, 2, 2],
        Stage(abs, executor="thread"),
        window=workers,
        workers=workers,
        expand=expand,
        priority=abs,
        profile_dir=tmp_path,
    )
    assert sorted(seen) == [(-3, 3), (-1, 1), (-1, 1), (-1, 1), (2, 2), (2, 2)]
    if workers == 1:
        assert [v for _, v in seen] == [2, 1, 2, 1, 3, 1]


def test_directional_halos():
    """Split children inherit aligned reads without duplicating ownership."""
    parts = partition([range(13)], size=8, overlap=(0, 3), alignment=2, minimum=2)
    first, last = list(parts)
    assert first.read_range == (0, 12)
    assert last.read_range == (8, 13)
    left, right = first.split()
    assert left.read_range == (0, 8)
    assert right.read_range == (4, 12)
    assert right.owns(4) and not left.owns(4)
    with pytest.raises(ValueError):
        list(partition([range(1)], size=1, overlap=(-1, 1)))


def test_weighted_map(tmp_path):
    """Stable heavy-first submission retains input positions and duplicates."""
    seen = []

    def record(job):
        seen.append(job)
        return job.upper()

    stage = Stage(record, executor="thread")
    jobs = ["a", "xyz", "def", "a"]
    assert gb.map(
        stage,
        iter(jobs),
        weight=len,
        schedule="largest-first",
        workers=1,
        profile_dir=tmp_path,
    ) == ["A", "XYZ", "DEF", "A"]
    assert seen == ["xyz", "def", "a", "a"]
    assert gb.map(abs, [-2, 3], workers=1, profile_dir=tmp_path / "plain") == [2, 3]
    with pytest.raises(ValueError, match="schedule"):
        gb.map(abs, [], schedule="unknown")
    for value in (-1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="weight"):
            gb.map(abs, [value], weight=float)
