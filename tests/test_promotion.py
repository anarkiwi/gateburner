"""Exercise NumPy promotion diagnostics without executing source under review."""

from runpy import run_path

import pytest

from gateburner import policy


def _issues(source):
    return list(policy.precision_violations("import numpy as np\n" + source))


@pytest.mark.parametrize(
    ("source", "operation"),
    [
        ("np.float32(1) * np.int64(2)", "multiply"),
        ("np.arange(0, 2, 0.5)", "arange"),
        ("np.divide(np.array([1, 2]), np.array([2, 3]))", "divide"),
        ("from numpy import divide as ratio\nratio(np.arange(4), 3)", "divide"),
        ("np.exp(-1j * np.pi * np.asarray(root, dtype=int))", "multiply"),
        ("np.finfo(float).tiny", "finfo"),
        ("x = np.arange(5)\nnp.sqrt(x.size)", "sqrt"),
        ("np.where(x.real >= 0, 1., -1.)", "where"),
        (
            "values, counts = np.unique(x, return_counts=True)\ncounts/counts.sum()",
            "divide",
        ),
        (
            "indices = np.arange(8).reshape(2,4)\nturn: float = 1.0\nturn * indices[:, :1]",
            "multiply",
        ),
        ("np.add(np.int32(0), np.float32(1)).astype('f4')", "add"),
        ("a=np.zeros(n, 'i8')\nnp.mean(a)", "mean"),
        ("np.cumsum(np.arange(x.shape[-1])) * 2j", "multiply"),
        ("np.exp(1j * np.arange(12))", "multiply"),
        ("np.sqrt(np.arange(8, dtype=np.int32).sum())", "sqrt"),
        ("np.repeat(np.zeros(n, 'c8').real, n) + np.int32(4)", "add"),
    ],
)
def test_promotions(source, operation):
    """Report the widening site even when another operation consumes its result."""
    (issue,) = _issues(source)
    assert issue.line == 2 + source.count("\n")
    assert issue.kind == "implicit double promotion"
    assert issue.operation == f"numpy.{operation}"


@pytest.mark.parametrize(
    "source",
    [
        "np.exp(1j * np.arange(8, dtype=np.float32))",
        "np.float32(1) * 2. + 1j",
        "np.divide(np.arange(8), 3, dtype=np.float32)",
        "np.mean(np.arange(8), dtype=np.float32)",
        "np.finfo(np.float32).tiny",
        "x = np.arange(3)\nx = other()\n1. * x",
        "x = np.arange(2)\nif flag:\n    x = other()\n1. * x",
        "x = np.arange(2)\ndef inner(x):\n    return 1. * x",
        "x = np.arange(2)\nfor x in rows:\n    pass\n1. * x",
        "np.float32(1) * np.int16(2)",
        "np.where(mask, np.float32(1), -1.)",
        "np.exp(1j * phase)",
        "np.sqrt(unknown)",
        "np.bitwise_and(np.float32(2), np.float32(1))",
        "np.modf(np.float32(2))",
        "np.arange(4).mean(dtype=np.float32)",
        "np.arange(5) * 1",
        "1 / 2 + 3j",
    ],
)
def test_not_inferred(source):
    """Do not reject narrow, unknown, unsupported or pure Python expressions."""
    assert not _issues(source)


def test_stage_policy(tmp_path):
    """Only single precision roots enforce the arithmetic check."""
    path = tmp_path / "kernel.py"
    path.write_text(
        "import gateburner as gb\nimport numpy as np\n@gb.stage\n"
        "def kernel():\n    return np.sqrt(2)\n",
        encoding="utf8",
    )
    assert list(policy.stages(path)) == [
        f"{path}:5: implicit double promotion (numpy.sqrt)"
    ]
    assert not list(policy.stages(path, precision="double"))


def test_module_inventory(tmp_path):
    """The legacy module inventory stays stable for existing consumers."""
    path = tmp_path / "samples.py"
    source = "import numpy as np\nscale = np.sqrt(2)\nx = np.float64(1)\n"
    path.write_text(source, encoding="utf8")
    assert list(policy.findings(path)) == [
        f"{path}:3: excess precision (numpy.float64)"
    ]
    assert {issue.line for issue in policy.precision_violations(source)} == {2, 3}


def test_launch_and_inventory(tmp_path):
    """Keep advisory inference separate from existing worker admission contracts."""
    path = tmp_path / "tone.py"
    source = "import numpy as np\ndef tone():\n    return np.sqrt(2)\n"
    path.write_text(source, encoding="utf8")
    policy.enforce(run_path(str(path))["tone"], "cpu", "single", strict=False, dsp=True)
    assert not list(policy.dsp_violations(path))
    assert [row.operation for row in policy.precision_violations(source)] == [
        "numpy.sqrt"
    ]
