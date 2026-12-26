"""The benchmark's pipelines agree on results and expose a mismatch."""

import json

import pytest

from examples import coalesced


def test_benchmark(capsys, monkeypatch):
    """Both pipelines report comparable figures for equal results."""
    argv = "--device cpu --jobs 12 --workers 2 --threads 2 --templates 3".split()
    argv += "--requests 4 --steps 50".split()
    coalesced.main(argv)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["name"] for row in rows] == ["combined x2", "coalesced"]
    assert rows[1]["coalesce"]["requests"] > rows[1]["coalesce"]["batches"]
    monkeypatch.setattr(coalesced, "agree", lambda *_: False)
    with pytest.raises(SystemExit, match="differs"):
        coalesced.main(argv)


def test_agree():
    """Compare keys, request counts and powers within tolerance."""
    base = {1: [(0, 1.0, 2.0)], 2: []}
    assert coalesced.agree(base, {2: [], 1: [(0, 1.00001, 2.0)]})
    for other in ({1: base[1]}, {1: [], 2: []}, {1: [(0, 1.1, 2.0)], 2: []}):
        assert not coalesced.agree(base, other)
