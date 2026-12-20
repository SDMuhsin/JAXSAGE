"""Runs every ```python block of README.md and docs/USAGE.md (one shared namespace per file, in order).

Rules: after a block runs, every jaxsage step / value_and_grad / @physics object it created must report
accelerated=True, unless the block's first line is `# expect: fallback`, in which case at least one such
object must have fallen back. Set JAXSAGE_TEST_DEVICE=cuda to run the blocks with cuda as torch's default
device."""
import os
import pathlib
import re

import pytest
import torch

import jaxsage

ROOT = pathlib.Path(__file__).resolve().parent.parent
FENCE = re.compile(r"^```python\n(.*?)^```", re.S | re.M)
DEVICE = os.environ.get("JAXSAGE_TEST_DEVICE", "cpu")


def blocks(path):
    return FENCE.findall(path.read_text())


def jaxsage_objects(ns):
    out = []
    for v in ns.values():
        if isinstance(v, (jaxsage.api.Step, jaxsage.api.ValueAndGrad)) or (
                callable(v) and hasattr(v, "mode") and hasattr(v, "accelerated") and hasattr(v, "reason")):
            out.append(v)
    return out


def failed(o):
    return not o.accelerated


@pytest.fixture(autouse=True)
def default_device():
    torch.set_default_device(DEVICE)
    yield
    torch.set_default_device("cpu")


@pytest.mark.parametrize("doc", ["README.md", "docs/USAGE.md"])
def test_doc_snippets(doc):
    path = ROOT / doc
    snippets = blocks(path)
    assert snippets, f"no python blocks in {doc}"
    ns = {"__name__": "__doc_snippet__"}
    for i, code in enumerate(snippets):
        before = {id(o) for o in jaxsage_objects(ns)}
        exec(compile(code, f"{doc}[block {i}]", "exec"), ns)
        new = [o for o in jaxsage_objects(ns) if id(o) not in before]
        expect_fallback = "# expect: fallback" in code
        if expect_fallback:
            assert any(failed(o) for o in new), f"{doc} block {i}: expected a fallback, none happened"
        else:
            bad = [getattr(o, "fallback_reason", getattr(o, "reason", "")) for o in new if failed(o)]
            assert not bad, f"{doc} block {i}: fell back: {bad}"
