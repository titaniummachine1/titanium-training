"""The TITANIUM_* env contract may not get WORSE than it already is.

`tools/env_contract_check.py` reports variables Python hands to the engine that
no Rust source reads. Reports need someone to run them and believe them; this
turns it into a ratchet so nothing new can be added quietly.

WHY A RATCHET AND NOT "MUST BE EMPTY"
-------------------------------------
Five orphans exist today and none can be fixed by editing Python -- they need an
engine-side reader written first (see KNOWN_ORPHANS). A test that fails on the
existing state gets skipped, marked xfail, or deleted within a week, and then it
protects nothing. Freezing the known set means:

  - adding a SIXTH orphan fails immediately, naming it,
  - fixing one of the five ALSO fails, telling you to shrink the list.

Both directions are loud, which is the point: the failure mode this catches is a
variable that is set and never read, and that failure is otherwise silent and
permanent. It cost this project TITANIUM_BOOK_MODE across 19 call sites, and
--extension-mode measuring the base engine against itself.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Each entry needs the reason it cannot simply be deleted, so the next person
# knows whether they are looking at a bug or at unbuilt work.
KNOWN_ORPHANS = {
    # strength_gate.py passes these to the engine and defaults
    # --nnue-distance-mode to "adversarial". engine/src has no reader for any of
    # them, so --extension-mode has never changed engine behaviour. Fixing this
    # means writing the Rust side, not removing the flags.
    "TITANIUM_EXTENSION_HEAD_MODE",
    "TITANIUM_EXTENSION_HEAD_PATH",
    "TITANIUM_NNUE_DISTANCE_MODE",
    # The policy-head experiment never landed an engine-side reader either.
    # Move ordering is saturated, so this is unlikely ever to be built; these
    # are candidates for deletion rather than implementation.
    "TITANIUM_POLICY_ORDERING",
    "TITANIUM_POLICY_PATH",
}


def _load():
    path = REPO / "tools" / "env_contract_check.py"
    spec = importlib.util.spec_from_file_location("env_contract_check", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _orphans() -> set[str]:
    m = _load()
    py = m.scan(["*.py"], ["training", "tools", "site"])
    rs = m.scan(["*.rs"], ["engine/src"])
    return {
        v for v, files in py.items()
        if v not in rs
        and v not in m.TOOLING_ONLY
        and v not in m.RECORDED_NOT_READ
        and m.is_engine_bound(v, files)
    }


def test_no_new_dead_engine_knobs():
    found = _orphans()

    new = found - KNOWN_ORPHANS
    assert not new, (
        f"NEW dead engine knob(s): {sorted(new)}\n\n"
        "Python writes these into the engine's environment and no Rust source "
        "reads them, so whatever they configure is not configured. Either add "
        "the reader in engine/src, or stop setting them. If the engine is "
        "genuinely not meant to act on it, add it to RECORDED_NOT_READ in "
        "tools/env_contract_check.py WITH the file:line proving the caller "
        "does the work itself."
    )

    fixed = KNOWN_ORPHANS - found
    assert not fixed, (
        f"Good news, and an action: {sorted(fixed)} now has a Rust reader (or "
        "is no longer set). Remove it from KNOWN_ORPHANS in this file so the "
        "ratchet keeps holding at the new, better level."
    )


def test_the_check_can_actually_fail():
    """A ratchet that cannot fire is decoration.

    Every guard in this repo that silently passed was trusted for months. This
    asserts the detector reports the known-bad set rather than an empty one,
    which is what a broken scanner (wrong root, bad glob) would return.
    """
    assert _orphans() == KNOWN_ORPHANS
