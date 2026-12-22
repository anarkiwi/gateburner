#!/usr/bin/env bash
set -euo pipefail
mkdir -p build
cd "$(mktemp -d build/negative.XXXXXXXX)"
export PYTHONPATH="$PWD"
cat >pyproject.toml <<'TOML'
[tool.pysayme]
roots = ["kernel.py"]
trace-memory = true
trace-tests = true
trace-output = "trace.jsonl"
[tool.pytest.ini_options]
addopts = "--no-pysayme"
TOML
cat >kernel.py <<'PY'
import numpy as np


def power(samples):
    return np.square(np.abs(np.fft.rfft(samples)))


def duplicate(samples):
    return power(samples) + power(samples)


def discard(samples):
    power(samples)
    return samples.sum()


def scratch(samples, count):
    return sum(samples.copy().size for _ in range(count))
PY
cat >test_kernel.py <<'PY'
import os
import numpy as np
import kernel


def samples():
    return np.arange(65536, dtype=np.float32)


def test_duplicate():
    assert kernel.duplicate(samples())[0] > 0


def test_discard():
    assert kernel.discard(samples()) > 0


def test_scratch():
    count = int(os.environ["COPIES"])
    assert kernel.scratch(samples(), count) == 65536 * count
PY
reject() {
    local log=$1
    shift
    if "$@" >"$log" 2>&1; then
        cat "$log"
        exit 1
    fi
    cat "$log"
}
reject repeat.log python -m pytest -q -o addopts= --pysayme --pysayme-trace test_kernel.py::test_duplicate
pysayme churn collect --backend probes --facts probes.jsonl -- -q test_kernel.py::test_discard
reject void.log pysayme churn verdicts probes.jsonl
for count in 1 64; do
    COPIES=$count pysayme churn collect --backend memray --repeat 2 --facts "$count.jsonl" -- -q test_kernel.py::test_scratch
done
pysayme churn diff 1.jsonl 64.jsonl --out deltas.jsonl
reject churn.log pysayme churn gate --deltas deltas.jsonl
grep -Fq '[repeat:kernel.py:duplicate -> numpy.fft:rfft]' repeat.log
grep -Fq '[void:kernel.py:power]' void.log
grep -Fq 'kernel.py:scratch inclusive_volume' churn.log
