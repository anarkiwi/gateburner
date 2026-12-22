"""Downstream kernel policy and PySayMe test gates."""

import argparse
import ast
import os
from pathlib import Path
import subprocess
import sys
import tomllib

from .policy import bindings, stages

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
    names = bindings(tree.body, {})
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
        env=dict(
            os.environ,
            GATEBURNER_AUDIT="1",
            PYSAYME_TRACE_MEMORY="1",
            PYSAYME_TRACE_OUTPUT=str(trace.absolute()),
        ),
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


def _sources(root):
    if root.is_file():
        yield root
        return
    for directory, folders, files in root.walk():
        folders[:] = [
            name
            for name in folders
            if not name.startswith(".")
            and name not in {"build", "dist", "venv", "__pycache__"}
        ]
        yield from (directory / name for name in files if name.endswith(".py"))


def main(argv=None):
    """Validate the specified Python modules and optional inline tests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modules", type=Path, nargs="*")
    parser.add_argument("--test", action="append")
    parser.add_argument("--trace", type=Path, default=None)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--static", action="store_true")
    options = parser.parse_args(argv)
    project = Path("pyproject.toml")
    tool = (
        tomllib.loads(project.read_text(encoding="utf8")).get("tool", {})
        if project.exists()
        else {}
    )
    config = tool.get("gateburner", {})
    tracing = tool.get("pysayme", {})
    problems = [problem for path in options.modules for problem in findings(path)]
    if not options.modules:
        roots = config.get("roots", tracing.get("roots", ["."]))
        for root in map(Path, roots):
            if not root.exists():
                parser.error(f"unknown root {root}")
            for path in _sources(root):
                problems.extend(
                    stages(
                        path,
                        config.get("device", "cpu"),
                        config.get("precision", "single"),
                    )
                )
        options.test = options.test or config.get("tests", ["tests"])
    if problems:
        raise SystemExit("\n".join(problems))
    if options.test and not options.static:
        verify(
            options.test,
            options.trace or Path(tracing.get("trace-output", ".pysayme/trace.jsonl")),
            options.baseline or config.get("baseline"),
        )


if __name__ == "__main__":
    main()
