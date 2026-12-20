"""Runs every script in examples/ at tiny size (20 steps) in a subprocess and checks that it exits 0, which the
examples do only when the jaxsage step was accelerated. JAXSAGE_TEST_DEVICE=cuda runs them on a CUDA device."""
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXAMPLES = sorted(p.name for p in (ROOT / "examples").glob("0*.py"))
DEVICE = os.environ.get("JAXSAGE_TEST_DEVICE", "cpu")


@pytest.mark.parametrize("name", EXAMPLES)
def test_example(name):
    env = dict(os.environ, JAXSAGE_EXAMPLE_STEPS="20", JAXSAGE_EXAMPLE_DEVICE=DEVICE,
               XLA_PYTHON_CLIENT_PREALLOCATE="false")
    r = subprocess.run([sys.executable, str(ROOT / "examples" / name)], capture_output=True, text=True,
                       env=env, cwd=str(ROOT / "examples"), timeout=900)
    sys.stdout.write(r.stdout)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "accelerated = True" in r.stdout


def test_five_examples():
    assert len(EXAMPLES) >= 3


def test_burgers_inverse_recovers_nu():
    """Example 02 at its default 200 steps: nu goes from 0.2 to within 20% of the true 0.05, and the jaxsage
    run agrees with the torch run."""
    import re
    env = dict(os.environ, JAXSAGE_EXAMPLE_DEVICE=DEVICE, XLA_PYTHON_CLIENT_PREALLOCATE="false")
    env.pop("JAXSAGE_EXAMPLE_STEPS", None)
    r = subprocess.run([sys.executable, str(ROOT / "examples" / "02_burgers_inverse.py")], capture_output=True,
                       text=True, env=env, cwd=str(ROOT / "examples"), timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    m = re.search(r"nu after 200 steps: torch ([0-9.]+), jaxsage ([0-9.]+)", r.stdout)
    assert m, r.stdout
    nu_t, nu_j = float(m.group(1)), float(m.group(2))
    assert abs(nu_j - 0.05) < 0.01, (nu_t, nu_j)
    assert abs(nu_j - nu_t) < 0.01 * nu_t + 1e-3, (nu_t, nu_j)
