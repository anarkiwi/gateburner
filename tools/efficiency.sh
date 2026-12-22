#!/usr/bin/env bash
set -euo pipefail
mkdir -p build
rm -f build/trace.jsonl.child-*
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -o addopts= --pysayme --pysayme-trace -q tests/test_spectrum.py
grep -Fq "numpy.fft:rfft" build/trace.jsonl.child-*
pysayme churn collect --backend probes --facts build/probes.jsonl -- -q 'tests/test_spectrum.py::test_spectrum[False]'
grep -Fq "examples/spectrum.py:power" build/probes.jsonl
pysayme churn verdicts build/trace.jsonl.arrays.jsonl build/probes.jsonl

measure() {
    PYTHONMALLOC=malloc PYTHONPATH="$PWD" pysayme churn collect --backend memray --repeat 2 --facts "$1" -- -q tests/test_each.py::test_lazy tests/test_spectrum.py
}

measure build/current.jsonl
if [[ $# == 1 ]]; then
    base=$(mktemp -d build/base.XXXXXXXX)
    trap 'rm -rf "$base"' EXIT
    git archive "$1" gateburner | tar -x -C "$base"
    mkdir -p "$base/tests" "$base/examples"
    cp pyproject.toml "$base/"
    cp tests/test_each.py tests/test_spectrum.py "$base/tests/"
    cp examples/__init__.py examples/spectrum.py "$base/examples/"
    destination="$PWD/build/base.jsonl"
    (cd "$base" && measure "$destination")
    pysayme churn diff --all build/base.jsonl build/current.jsonl --out build/deltas.jsonl
    python -c '
import json
with open("build/deltas.jsonl", encoding="utf8") as facts:
    for line in facts:
        row = json.loads(line)
        if row["a"] is not None and row["b"] is not None:
            print(line, end="")
' >build/comparable.jsonl
    pysayme churn gate --deltas build/comparable.jsonl
fi
