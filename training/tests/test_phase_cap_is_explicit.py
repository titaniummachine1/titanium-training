"""The phase target cap must never be chosen by omission.

Background: `CachedDataset.__init__` defaulted `phase_cap=True` while the
trainer CLI defaulted it `False`. `flywheel_loop.py` never passes the flag, so
the real training path ran UNCAPPED -- but any call site that simply omitted the
kwarg got the cap ON. The cap is a measured-WORSE objective (gated 0.4245 vs
0.475 uncapped), so `preflight_controlled_restart.py`, the check whose whole job
is to confirm the pipeline is healthy, was silently evaluating a configuration
the trainer never runs.

No default is correct here. Whichever way it points, omitting the argument is a
silent choice between a measured-better and a measured-worse objective. So the
parameter is required and keyword-only, and these tests keep it that way.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

TRAINING_ROOT = Path(__file__).resolve().parents[1]

# Directories that are copies/scratch, not the live pipeline.
SKIP_DIRS = {".pytest-temp", "__pycache__", ".venv", "runs", "data", "external_sources"}


def _live_py_files() -> list[Path]:
    out = []
    for p in TRAINING_ROOT.rglob("*.py"):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        out.append(p)
    return out


def test_phase_cap_is_required_and_keyword_only():
    """The signature itself must refuse a caller that does not decide."""
    from titanium_training.training.trainer import CachedDataset

    sig = inspect.signature(CachedDataset.__init__)
    assert "phase_cap" in sig.parameters, "CachedDataset lost its phase_cap parameter"
    param = sig.parameters["phase_cap"]

    assert param.default is inspect.Parameter.empty, (
        "phase_cap has a default again. It must have none: omitting it is a "
        "silent choice between a measured-better and a measured-worse training "
        "objective (uncapped 0.475 vs capped 0.4245)."
    )
    assert param.kind is inspect.Parameter.KEYWORD_ONLY, (
        "phase_cap must be keyword-only so it can never be supplied positionally "
        "by accident, and so reading a call site tells you which objective it uses."
    )


def test_no_call_site_omits_phase_cap():
    """Every live construction of CachedDataset must say which objective it wants.

    The signature check above makes omission a TypeError at runtime, but only on
    the code paths a test actually executes. Most of these call sites need a
    built cache and a GPU, so they are never exercised in CI. This reads the
    source instead, which needs neither.
    """
    offenders: list[str] = []

    for path in _live_py_files():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", None)
            if name != "CachedDataset":
                continue
            if not any(kw.arg == "phase_cap" for kw in node.keywords):
                rel = path.relative_to(TRAINING_ROOT.parent)
                offenders.append(f"  {rel}:{node.lineno}")

    assert not offenders, (
        "CachedDataset constructed without an explicit phase_cap=:\n"
        + "\n".join(offenders)
        + "\n\nPass phase_cap=False to match what flywheel_loop.py trains with, "
          "or phase_cap=True if you are deliberately running the capped A/B arm. "
          "Do not add a default to make this pass."
    )


def test_flywheel_does_not_silently_enable_the_cap():
    """If the loop ever starts passing --phase-cap, that must be a visible choice.

    The cap is a measured-worse objective. This test does not forbid it -- it
    forbids it arriving without anyone noticing, by pinning the current state.
    """
    loop = TRAINING_ROOT / "flywheel_loop.py"
    if not loop.is_file():
        pytest.skip("flywheel_loop.py not present")

    src = loop.read_text(encoding="utf-8", errors="replace")
    assert "--phase-cap" not in src, (
        "flywheel_loop.py now passes --phase-cap. That enables a target cap "
        "which GATED WORSE (0.4245 vs 0.475 uncapped). If this is deliberate, "
        "update this test and record the gate result in LEDGER.md."
    )
