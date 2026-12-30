"""Run focused project tests with expression-level single precision checks."""

import argparse
import ast
from importlib import import_module
from importlib.machinery import PathFinder, SourceFileLoader
import os
from pathlib import Path
import sys
import tomllib

from .runtime import check_precision
from .errors import PolicyTypeError


class _Expressions(ast.NodeTransformer):
    """Observe intermediate results without evaluating operands twice."""

    def generic_visit(self, node):
        super().generic_visit(node)
        if isinstance(node, (ast.Call, ast.BinOp, ast.UnaryOp)):
            wrapped = ast.Call(
                ast.Name("_gateburner_observe", ast.Load()),
                [node, ast.Constant(node.lineno)],
                [],
            )
            return ast.copy_location(wrapped, node)
        return node


class _Loader(SourceFileLoader):
    """Compile privately so normal imports cannot reuse the audited bytecode."""

    def __init__(self, name, path, observe, functions):
        super().__init__(name, path)
        self.observe = observe
        self.functions = functions

    def exec_module(self, module):
        vars(module)["_gateburner_observe"] = self.observe
        super().exec_module(module)

    def get_code(self, fullname):
        tree = ast.parse(self.get_data(self.path), filename=self.path)
        selected = {
            node.name: node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        if self.functions is None:
            for node in tree.body:
                if isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ):
                    _Expressions().visit(node)
        else:
            for name in self.functions:
                _Expressions().visit(selected[name])
        return compile(ast.fix_missing_locations(tree), self.path, "exec")


class _Monitor:
    def __init__(self, paths, functions):
        self.functions = functions
        self.paths = paths
        self.observed = 0
        self.skipped = False
        self.failed = False
        self.cuda = False

    def find_spec(self, fullname, path=None, target=None):
        """Intercept only selected project sources in this process."""
        spec = PathFinder.find_spec(fullname, path, target)
        if not spec or not isinstance(spec.loader, SourceFileLoader):
            return None
        source = Path(spec.origin)
        if not any(source.is_relative_to(root) for root in self.paths):
            return None
        spec.loader = _Loader(
            fullname, spec.origin, self.observer(source), self.functions.get(source)
        )
        return spec

    def observer(self, source):
        """Include the originating expression in precision diagnostics."""

        def observe(value, line):
            if type(value).__module__.partition(".")[0] in {
                "numpy",
                "cupy",
                "torch",
            } and hasattr(type(value), "dtype"):
                self.observed += 1
                self.cuda |= getattr(value, "is_cuda", False) is True or hasattr(
                    type(value), "__cuda_array_interface__"
                )
                try:
                    check_precision(value)
                except PolicyTypeError as error:
                    self.failed = True
                    raise PolicyTypeError(f"{source}:{line}: {error}") from error
            return value

        return observe

    def pytest_runtest_logreport(self, report):
        """A skipped probe cannot attest a successful run."""
        self.skipped |= report.skipped


def run(monitor, tests, cuda):
    """Load local sources even when invoked from an isolated interpreter."""
    prior_path = sys.path.copy()
    prior = os.environ.get("GATEBURNER_AUDIT")
    sys.path.insert(0, str(Path.cwd()))
    sys.meta_path.insert(sys.meta_path.index(PathFinder), monitor)
    os.environ["GATEBURNER_AUDIT"] = "1"
    try:
        status = import_module("pytest").main(
            [
                "-o",
                "addopts=",
                "-p",
                "no:pysayme",
                "-p",
                "no:cacheprovider",
                "-q",
                "--",
                *tests,
            ],
            plugins=[monitor],
        )
    finally:
        sys.meta_path.remove(monitor)
        sys.path[:] = prior_path
        if prior is None:
            os.environ.pop("GATEBURNER_AUDIT", None)
        else:
            os.environ["GATEBURNER_AUDIT"] = prior
    print(
        f"Gateburner audited {monitor.observed} typed results, CUDA observed={monitor.cuda}"
    )
    if status:
        raise SystemExit(status)
    if (
        monitor.skipped
        or monitor.failed
        or not monitor.observed
        or (cuda and not monitor.cuda)
    ):
        raise SystemExit("Precision audit failed or lacked required coverage")


def main(argv):
    """Select CPU or CUDA probes from pyproject.toml."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args(argv)
    config = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf8"))["tool"][
        "gateburner"
    ]
    tests = config.get("audit_cuda_tests" if args.cuda else "audit_tests")
    paths = [Path(path).resolve() for path in config.get("audit_paths", [])]
    if not paths or not isinstance(tests, list) or not tests:
        parser.error(
            "configure audit_paths and audit_tests (audit_cuda_tests for --cuda)"
        )
    auto = (
        not args.cuda
        and "audit_cuda_tests" in config
        and any(Path("/dev").glob("nvidia[0-9]*"))
    )
    if auto:
        tests = tests + config["audit_cuda_tests"]
    functions = {
        Path(key).resolve(): names
        for key, names in config.get("audit_functions", {}).items()
    }
    run(_Monitor(paths, functions), tests, args.cuda or auto)
