"""Runtime observation of arithmetic that narrows before a return."""

from importlib import import_module
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gateburner import __main__, precision_audit
from gateburner.errors import PolicyTypeError


@pytest.fixture(name="project")
def project_fixture(tmp_path, monkeypatch):
    """Exercise the real loader with in-memory test execution."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GATEBURNER_AUDIT", raising=False)
    (tmp_path / "pyproject.toml").write_text(
        """[tool.gateburner]
audit_paths = ["kernel.py"]
audit_tests = ["tests/test_cpu.py"]
audit_cuda_tests = ["tests/test_device.py"]
""",
        encoding="utf8",
    )
    (tmp_path / "kernel.py").write_text(
        """import numpy as np

def mix(samples, times):
    return (samples * times).astype(np.float32)
""",
        encoding="utf8",
    )
    monkeypatch.setattr(precision_audit.Path, "glob", lambda *_: iter(()))
    yield tmp_path
    sys.modules.pop("kernel", None)


@pytest.mark.parametrize("dtype", [np.int64, np.float32])
def test_intermediate(project, monkeypatch, dtype):
    """A narrow return cannot hide promotion of a data-dependent operand."""

    def execute(args, plugins):
        assert args[-1] == "tests/test_cpu.py"
        assert plugins and os.environ["GATEBURNER_AUDIT"] == "1"
        kernel = import_module("kernel")
        samples = np.ones(3, np.float32)
        ticks = np.arange(3, dtype=dtype)
        if dtype == np.int64:
            with pytest.raises(
                PolicyTypeError, match="kernel.py:4: wide intermediate float64"
            ):
                kernel.mix(samples, ticks)
        else:
            np.testing.assert_array_equal(kernel.mix(samples, ticks), ticks)
        return 0

    monkeypatch.setattr(pytest, "main", execute)
    monkeypatch.setattr(sys, "argv", ["gateburner", "audit"])
    if dtype == np.int64:
        with pytest.raises(SystemExit, match="Precision audit failed"):
            __main__.main()
    else:
        __main__.main()
    assert "GATEBURNER_AUDIT" not in os.environ
    assert not list(project.rglob("kernel.*.pyc"))


@pytest.mark.parametrize("reason", ["skipped", "empty", "cuda", "failed"])
def test_incomplete(project, monkeypatch, reason):
    """Require real observations on the requested device and all tests passing."""
    with (project / "pyproject.toml").open("a", encoding="utf8") as out:
        out.write('audit_functions."kernel.py" = ["mix"]\n')

    def execute(args, plugins):
        assert (
            args[-1] == "tests/test_device.py"
            if reason == "cuda"
            else args[-1] == "tests/test_cpu.py"
        )
        plugins[0].pytest_runtest_logreport(
            SimpleNamespace(skipped=reason == "skipped")
        )
        if reason != "empty":
            data = np.arange(3, dtype=np.float32)
            import_module("kernel").mix(data, data)
        return int(reason == "failed")

    monkeypatch.setenv("GATEBURNER_AUDIT", "0")
    monkeypatch.setattr(pytest, "main", execute)
    with pytest.raises(SystemExit) as error:
        precision_audit.main(["--cuda"] if reason == "cuda" else [])
    assert error.value.code
    assert os.environ["GATEBURNER_AUDIT"] == "0"
