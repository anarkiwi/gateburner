"""Downstream kernel policy and PySayMe test gates."""

import argparse
import ast
from pathlib import Path
import subprocess
import sys

_CPU = ("numpy.fft", "scipy.fft", "scipy.fftpack")
_WIDE = {
    "numpy.float64",
    "numpy.complex128",
    "cupy.float64",
    "cupy.complex128",
    "torch.float64",
    "torch.complex128",
}


def findings(path):
    """Check explicit CPU FFT calls and double precision in accelerated modules."""
    tree = ast.parse(path.read_text(encoding="utf8"), filename=str(path))
    names = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                names[alias.asname or root] = alias.name if alias.asname else root
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Name, ast.Attribute)) or not isinstance(
            node.ctx, ast.Load
        ):
            continue
        if isinstance(node, ast.Name):
            key = node.id
        elif isinstance(node.value, (ast.Name, ast.Attribute)):
            key = ast.unparse(node)
        else:
            continue
        root, _, tail = key.partition(".")
        key = names.get(root, root) + ("." + tail if tail else "")
        if key in _WIDE or key.rpartition(".")[0] in _CPU:
            yield f"{path}:{node.lineno}: {key} violates accelerated single precision policy"


def verify(tests, trace, baseline):
    """Run PySayMe against inline kernel tests and compare optional allocation facts."""
    output = trace.parent
    output.mkdir(parents=True, exist_ok=True)
    probes = output / "kernel-probes.jsonl"
    facts = output / "kernel-allocations.jsonl"
    churn = ["pysayme", "churn"]
    subprocess.run(["pysayme", "check", "--behaviour", "--vectorize"], check=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "--pysayme",
            "--pysayme-trace",
            *tests,
        ],
        check=True,
    )
    subprocess.run(
        [*churn, "collect", "--backend", "probes", "--facts", probes, "--", *tests],
        check=True,
    )
    subprocess.run(
        [*churn, "verdicts", str(trace) + ".arrays.jsonl", probes], check=True
    )
    subprocess.run(
        [
            *churn,
            "collect",
            "--backend",
            "memray",
            "--repeat",
            "2",
            "--facts",
            facts,
            "--",
            *tests,
        ],
        check=True,
    )
    if baseline:
        deltas = output / "kernel-deltas.jsonl"
        subprocess.run([*churn, "diff", baseline, facts, "--out", deltas], check=True)
        subprocess.run([*churn, "gate", "--deltas", deltas], check=True)


def main():
    """Validate the specified Python modules and optional inline tests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modules", type=Path, nargs="+")
    parser.add_argument("--test", action="append")
    parser.add_argument("--trace", type=Path, default=Path("build/trace.jsonl"))
    parser.add_argument("--baseline", type=Path)
    options = parser.parse_args()
    problems = [problem for path in options.modules for problem in findings(path)]
    if problems:
        raise SystemExit("\n".join(problems))
    if options.test:
        verify(options.test, options.trace, options.baseline)


if __name__ == "__main__":
    main()
