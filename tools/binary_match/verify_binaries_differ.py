#!/usr/bin/env python3
"""Prove two engine binaries are actually different engines before gating them.

Run this before every A/B match. It is not a formality.

Twice in one session an uncommitted edit rode across `git checkout` -- the
source files were identical at HEAD between the two branches, so git carried the
working-tree change silently -- and both "different" binaries were built with
the same change in them. A gate between them would have played 1000 honest games
and returned ~0.5, and the conclusion "this idea does not help" would have been
entirely false.

A file hash does not catch it: two builds of the same source differ anyway
(timestamps, paths). The ENGINE_COMMIT stamp does not catch it either, because
the commits genuinely differ -- it is the working tree that leaked. And `-dirty`
is unusable here: a CRLF/LF mismatch on Cargo.lock marks every build dirty.

What DOES catch it: run both on identical positions with an identical fixed
budget and require the SEARCH to diverge. Two builds of the same logic produce
the same node counts and scores; two different engines do not.

  py -3.12 tools/binary_match/verify_binaries_differ.py A.exe B.exe

BUDGET IS TIME (`go <ms>`), so read the answer accordingly:

  "diverged"  => the two binaries behave differently under a clock. For a
                 LOGIC change that is the proof you want. For a pure SPEED
                 change it is trivially true and proves nothing -- a faster
                 engine reaches more nodes in the same milliseconds.
  "identical" => same logic AND same speed.

To ask "did this change what the search DECIDES", do not use this tool. Use
gate.py: at its fixed 3000-node budget both sides search the same nodes, so
equal nodes/move means the decisions are unchanged.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

# Deterministic, wall-heavy positions: differences in a wall-related search
# heuristic will not show up on an empty board.
POSITIONS = [
    ["e2", "e8", "e3", "e7", "e4", "e6"],
    ["e2", "e8", "d3h", "e7", "e3", "f6h"],
    ["e2", "e8", "e3", "e7", "d4h", "d6h", "e4", "e6"],
    ["e2", "e8", "c3v", "e7", "e3", "f7v", "e4", "e6", "d5h"],
    ["e2", "e8", "e3", "e7", "e4", "e6", "d3h", "d6h", "f3h", "f6h"],
]


def fingerprint(binary: Path, move_time: float = 0.05) -> list[tuple]:
    """(depth, nodes, score) per position -- the search's own behaviour."""
    p = subprocess.Popen([str(binary), "session"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, bufsize=1)
    out: list[tuple] = []
    try:
        for moves in POSITIONS:
            p.stdin.write("position " + " ".join(moves) + "\n")
            p.stdin.flush()
            while True:
                ln = p.stdout.readline()
                if not ln or ln.startswith("ready"):
                    break
            p.stdin.write(f"go {move_time}\n")
            p.stdin.flush()
            info = None
            while True:
                ln = p.stdout.readline()
                if not ln:
                    break
                ln = ln.strip()
                if ln.startswith("info json "):
                    try:
                        d = json.loads(ln[10:])
                        if "engineCommit" in d:
                            info = d
                    except Exception:
                        pass
                if ln.startswith("bestmove"):
                    break
            if info:
                out.append((info.get("searchDepth"), info.get("totalNodes"),
                            info.get("rootScore"), info.get("engineVersion"),
                            info.get("engineCommit")))
        p.stdin.write("quit\n")
        p.stdin.flush()
    finally:
        try:
            p.wait(timeout=10)
        except Exception:
            p.kill()
    return out


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    for x in (a, b):
        if not x.is_file():
            print(f"FAIL: missing {x}")
            return 2

    fa, fb = fingerprint(a), fingerprint(b)
    if not fa or not fb or len(fa) != len(fb):
        print(f"FAIL: could not fingerprint both ({len(fa)} vs {len(fb)} positions)")
        return 2

    print(f"{'pos':>4}  {'A depth/nodes/score':>28}  {'B depth/nodes/score':>28}  same?")
    identical = 0
    for i, (ra, rb) in enumerate(zip(fa, fb)):
        sa = f"{ra[0]}/{ra[1]:,}/{ra[2]}"
        sb = f"{rb[0]}/{rb[1]:,}/{rb[2]}"
        same = ra[:3] == rb[:3]
        identical += same
        print(f"{i:>4}  {sa:>28}  {sb:>28}  {'YES' if same else 'no'}")

    print()
    print(f"A: {fa[0][3]}  {fa[0][4]}")
    print(f"B: {fb[0][3]}  {fb[0][4]}")
    print()
    if identical == len(fa):
        print("FAIL: the two binaries searched IDENTICALLY on every position.")
        print("      They are the same engine. Do NOT gate them -- the result")
        print("      would be a ~0.5 that means nothing.")
        return 1
    print(f"OK: searches diverged on {len(fa) - identical}/{len(fa)} positions; "
          f"these are genuinely different engines.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
