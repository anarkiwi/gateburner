"""Exercise stage boundaries and CLI failures without importing application code."""

import sys

import numpy as np
import pytest

from gateburner import policy
from gateburner.__main__ import main


def _helper(value):
    transform = np.fft.rfft
    return transform(value)


def _kernel(value):
    return _helper(value)


def test_runtime():
    """Reject a CPU-only helper before launching workers."""
    with pytest.raises(ValueError, match="CPU FFT"):
        policy.enforce(_kernel, "auto", "single")
    policy.enforce(_kernel, "cpu", "single")
    policy.enforce(abs, "auto", "single")


@pytest.mark.parametrize(
    ("operation", "message"),
    [
        ("np.empty(n)", "implicit double"),
        ("ctx.xp.zeros(n)", "implicit double"),
        ("np.zeros(n, np.float64)", "excess precision"),
        ("np.asarray(data, 'complex128')", "excess precision"),
        ("data.astype('f8')", "excess precision"),
        ("np.array(data,dtype=complex)", "excess precision"),
        ("data.get()", "device transfer"),
        ("cp.asnumpy(data)", "device transfer"),
        ("gb.run(data,abs)", "nested scheduler"),
        ("Pool(2)", "nested scheduler"),
        ("transform(data)", "CPU FFT"),
    ],
)
def test_negative_controls(tmp_path, monkeypatch, operation, message):
    """Discover aliases, transfer escapes, implicit precision and nested pools."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["gateburner", "check", "--static"])
    source = tmp_path / "kernel.py"
    source.write_text(
        "import gateburner as gb\nfrom gateburner import stage as kernel\n"
        "from multiprocessing import Pool\n"
        "import numpy as np\nimport cupy as cp\nfrom scipy.fft import fft as transform\n"
        "@kernel(device='cuda')\ndef bad(data):\n"
        f"    return {operation}\n",
        encoding="utf8",
    )
    with pytest.raises(SystemExit, match=message):
        main()


def test_reference(tmp_path, monkeypatch):
    """Allow explicit reference stages and ignore unrelated utility code."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["gateburner", "check", "--static"])
    (tmp_path / "pyproject.toml").write_text(
        '[tool.gateburner]\ndevice="auto"\nroots=["kernel.py"]', encoding="utf8"
    )
    (tmp_path / "kernel.py").write_text(
        "import gateburner as gb\nimport numpy as np\n"
        "@gb.stage(device='cpu',precision='double')\n"
        "def reference(n): return np.fft.rfft(np.zeros(n))\n"
        "def unrelated(n): return np.ones(n)\n"
        "@gb.stage\ndef good(n): return np.ones(n,np.float32)\n",
        encoding="utf8",
    )
    main()
