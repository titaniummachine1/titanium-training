#!/usr/bin/env python3
"""Cross-check the TITANIUM_* environment contract between Python and Rust.

  py -3.12 tools/env_contract_check.py          # report
  py -3.12 tools/env_contract_check.py --strict # exit 1 on a broken contract

WHY THIS EXISTS
---------------
On 2026-08-22 five separate things in this repo were found to claim they did
something they did not. None were logic bugs. Every one was a NAME promising
what the code never did, with nothing cross-checking the two sides:

    TITANIUM_BOOK_MODE   set by 19 Python call sites, read by NO Rust
    ponderhit TIME_MS    documented as ms, parsed as seconds
    go rem <sec> <inc>   increment parsed into a variable that is never read
    --tm-sched absent    harness silently splits the clock in Python instead
                         of consulting the engine's allocator at all
    corpus path          a test that passed or panicked based on which
                         DIRECTORY it ran from

The first is the one this catches, and it is the cheapest to catch: a variable
the caller sets and the callee never reads fails SILENTLY and FOREVER. The
harness looks correct, the engine looks correct, and only comparing both sides
finds it. That comparison is a grep, so there is no excuse for not doing it.

WHAT IT CANNOT CATCH
--------------------
Names that match but MEAN different things -- `TIME_MS` parsed as seconds would
pass this check. Agreement of spelling is not agreement of contract. This closes
one specific hole, not the class.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VAR = re.compile(r"TITANIUM_[A-Z0-9_]+")

# Set by tooling for tooling, never intended to reach the engine.
TOOLING_ONLY = {
    "TITANIUM_GAME_FACTORY_ROOT",   # repo locator for the Python harness
    "TITANIUM_BIN",                 # which binary to launch
    "TITANIUM_ENGINE_BIN",
    "TITANIUM_BENCH_ENGINE",
    "TITANIUM_GENERATION_ENGINE",
    "TITANIUM_ENGINE_HASH",
    "TITANIUM_ENGINE_STAMP",
    "TITANIUM_ACTIVE_TEACHER_DATASET",
    "TITANIUM_FEATURE_CACHE",
    "TITANIUM_CLAUSTRO_OPENINGS",
    "TITANIUM_ALLOW_WEAKENED",      # read by the engine's own auditor
}

# Handed to the engine's environment, but as RUN METADATA -- the engine is not
# expected to act on them, so "no Rust reader" is correct, not a bug.
#
# Each entry needs the mechanism, not just the name. Both of these were reported
# as broken contracts on 2026-08-23 and both were wrong: `worker.py:385-390`
# states outright that temperature sampling happens in PYTHON, via
# `choose_root_move_by_temperature`, specifically to avoid a second engine
# invocation per move. The engine never needed to read them.
#
# An allowlist without reasons decays into a place to silence findings, so a
# name goes here only with the file:line that proves the caller does the work
# itself. If you cannot cite one, it is a real orphan.
RECORDED_NOT_READ = {
    "TITANIUM_OPENING_TEMPERATURE",  # sampled in Python, worker.py:385-390
    "TITANIUM_SEARCH_SEED",          # recorded per game for reproducibility
}


# A var only breaks the contract if Python HANDS IT TO A SUBPROCESS. Setting one
# for Python's own use (`os.environ.get` in the same process) is not a broken
# promise to the engine -- flagging those would drown the real findings, and a
# checker people learn to ignore is worse than no checker.
WRITE_PAT = re.compile(
    r"""(env\[["']|environ\[["']|setdefault\(["']|putenv\(["']|os\.environ\.update)"""
)


def is_engine_bound(var: str, files: set[str]) -> bool:
    """True if some Python site WRITES this var into an environment."""
    for rel in files:
        try:
            text = (REPO / rel).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for line in text.splitlines():
            if var in line and WRITE_PAT.search(line):
                return True
    return False


def scan(globs: list[str], roots: list[str]) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for root in roots:
        base = REPO / root
        if not base.is_dir():
            continue
        for pat in globs:
            for f in base.rglob(pat):
                if any(p in f.parts for p in ("target", ".git", "node_modules",
                                              "external_sources", "archive")):
                    continue
                try:
                    text = f.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for m in VAR.findall(text):
                    found.setdefault(m, set()).add(str(f.relative_to(REPO)))
    return found


def main() -> None:
    strict = "--strict" in sys.argv
    py = scan(["*.py"], ["training", "tools", "site"])
    rs = scan(["*.rs"], ["engine/src"])

    orphans = {
        v: f for v, f in py.items()
        if v not in rs and v not in TOOLING_ONLY
        and v not in RECORDED_NOT_READ and is_engine_bound(v, f)
    }
    py_internal = sorted(
        v for v, f in py.items()
        if v not in rs and v not in TOOLING_ONLY
        and v not in RECORDED_NOT_READ and not is_engine_bound(v, f)
    )
    unused = {v: f for v, f in rs.items()
              if v not in py and v not in TOOLING_ONLY}

    print(f"TITANIUM_* in Python: {len(py)}   in Rust: {len(rs)}\n")

    if orphans:
        print("BROKEN CONTRACT -- Python sets these, no Rust source reads them.")
        print("The caller believes it configured the engine. It did not.\n")
        for v in sorted(orphans):
            sites = sorted(orphans[v])
            print(f"  {v}")
            print(f"      {len(sites)} call site(s): {', '.join(sites[:3])}"
                  f"{' ...' if len(sites) > 3 else ''}")
        print()
    else:
        print("OK: every TITANIUM_* Python sets has a Rust reader.\n")

    if py_internal:
        print("Python-internal (read back by Python, never handed to the engine)")
        print(f"  -- not a broken contract: {', '.join(py_internal)}")
        print()

    if unused:
        print("Rust reads these, no Python sets them (fine -- operator knobs,")
        print("but each is a strength switch nobody exercises in a harness):\n")
        for v in sorted(unused):
            print(f"  {v}  ({', '.join(sorted(unused[v])[:2])})")
        print()

    if orphans and strict:
        sys.exit(1)


if __name__ == "__main__":
    main()
