#!/usr/bin/env bash
set -euo pipefail

mkdir -p build
out=$(mktemp -d "$PWD/build/package.XXXXXXXX")
python -m build --outdir "$out/dist"
python -m twine check --strict "$out"/dist/*
python -m venv "$out/env"
source "$out/env/bin/activate"
(
    cd "$out"
    unset PYTHONPATH
    python -m pip install dist/*.whl
    python -m pip check
    gateburner --help
    python -c '
import os
from importlib.metadata import version

from gateburner import each, run

if os.getenv("GITHUB_EVENT_NAME") == "release":
    if os.environ["GITHUB_REF_NAME"] != "v" + version("gateburner"):
        raise SystemExit("Release tag does not match wheel version")
assert list(each(abs, [-3], workers=1)) == [(-3, 3)]
assert list(run([-2, 4], abs, workers=1, ordered=True)) == [2, 4]
'
)
if [[ ${GITHUB_EVENT_NAME:-} == release ]]; then
    mkdir build/distributions
    cp "$out"/dist/* build/distributions/
fi
