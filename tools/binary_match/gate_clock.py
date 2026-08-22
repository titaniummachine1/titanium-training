#!/usr/bin/env python3
"""Gate two engine binaries on a REAL GAME CLOCK. Two arguments, no flags.

  py -3.12 tools/binary_match/gate_clock.py CANDIDATE.exe BASELINE.exe

`gate.py` cannot measure time management. It hardcodes `--fixed-nodes 3000` and
`--fixed-movetime-sec 0.01`, and `parallel_engine_match.py` only reaches
`go_remaining_detailed` when BOTH of those are None. So a time-management change
gated with gate.py returns ~0.50 meaning "not measured" -- the same failure that
made every "10 ms" gate in this project measure depth 1 for months.

This runs 3min + 2s increment, the real time control, with neither fixed budget
set.

THREE THINGS MUST BE TRUE OR THE RUN MEASURES SOMETHING ELSE, and all three are
forced here rather than left to the caller:

1. `--tm-sched-a` AND `--tm-sched-b`. Without them the harness computes
   `move_sec = remaining / 20` IN PYTHON and sends `go <sec>`. The engine's
   allocator is never consulted, so `time_alloc.rs` is bypassed completely and
   the run measures a Python divide-by-20.
2. Neither `--fixed-nodes` nor `--fixed-movetime-sec`. Either one short-circuits
   the clock path above it.
3. `engine_session.py` must send `go rem <sec> inc <inc>` with the KEYWORD.
   Until 2026-08-22 it sent the increment positionally, the engine's parser
   dropped it into a dead variable, and every `--increment-sec` match ever run
   was silently played as sudden death.

Cost is inherent: a 3min+2s game takes minutes of wall clock, so this is hours,
not the ~13 minutes gate.py takes. It prints its own noise floor so nobody
over-reads a small delta.
"""
from __future__ import annotations

import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CLOCK_SEC = 180.0
INCREMENT_SEC = 2.0
WORKERS = 7
DEFAULT_GAMES = 300


def run(games: int, a: Path, b: Path) -> dict:
    out = REPO / "results" / "gate_clock"
    shutil.rmtree(out, ignore_errors=True)
    cmd = [
        sys.executable, str(REPO / "tools/binary_match/parallel_engine_match.py"),
        "--engine-a", "candidate", "--engine-b", "baseline",
        "--engine-bin-a", str(a), "--engine-bin-b", str(b),
        "--games", str(games), "--workers", str(WORKERS),
        "--shard-count", "1", "--shard-offset", "0", "--shard-span", "1",
        "--no-early-elimination", "--out-dir", str(out),
        "--clock-sec", str(CLOCK_SEC),
        "--increment-sec", str(INCREMENT_SEC),
        # Not optional. See point 1 in the module docstring.
        "--tm-sched-a", "--tm-sched-b",
    ]
    print(f"[clock] {games} games at {CLOCK_SEC:.0f}s + {INCREMENT_SEC:.0f}s ...",
          flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    st = json.loads((out / "status.json").read_text())

    # Prove the run was what it claims, or report nothing.
    if st.get("fixed_nodes") is not None:
        sys.exit(f"FAILED: fixed_nodes={st['fixed_nodes']} short-circuits the clock")
    if st.get("fixed_movetime_sec") is not None:
        sys.exit(f"FAILED: fixed_movetime_sec={st['fixed_movetime_sec']} "
                 "short-circuits the clock")
    if st.get("increment_sec") != INCREMENT_SEC:
        sys.exit(f"FAILED: increment_sec={st.get('increment_sec')!r}, "
                 f"wanted {INCREMENT_SEC}")
    if st.get("resumed_games"):
        sys.exit(f"FAILED: resumed {st['resumed_games']} stale games")
    if st.get("errors"):
        sys.exit(f"FAILED: {st['errors']} engine errors")
    return st


def budgets(out: Path) -> dict | None:
    """Per-ply think times, and the evidence that the ENGINE chose them.

    A Python-side `remaining / 20` split produces budgets that track the clock
    smoothly and identically for both sides. The engine's allocator weights by
    think_value, so its budgets vary far more between plies. Reporting the
    spread makes a bypassed allocator visible instead of silent.
    """
    jsonl = next(out.glob("*.jsonl"), None)
    if jsonl is None:
        return None
    side = {"A": [], "B": []}
    for line in jsonl.open():
        for ply in (json.loads(line).get("ply_log") or []):
            v = ply.get("elapsed_ms_engine")
            if isinstance(v, (int, float)) and ply.get("side") in side:
                side[ply["side"]].append(float(v))
    if not side["A"] or not side["B"]:
        return None
    return {
        s: {
            "n": len(v),
            "mean": statistics.mean(v),
            "stdev": statistics.pstdev(v),
            "max": max(v),
        }
        for s, v in side.items()
    }


def main() -> None:
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    a, b = (Path(x).resolve() for x in sys.argv[1:3])
    games = int(sys.argv[3]) if len(sys.argv) == 4 else DEFAULT_GAMES
    for p in (a, b):
        if not p.is_file():
            sys.exit(f"no such binary: {p}")

    st = run(games, a, b)
    n = st["completed_games"]
    score = st["score_a"]
    # Two-sigma on a binomial proportion: what a difference has to clear before
    # it means anything at this sample size.
    noise = 2.0 * (0.25 / n) ** 0.5

    print()
    print(f"candidate {a.name}")
    print(f"baseline  {b.name}")
    print(f"clock     {CLOCK_SEC:.0f}s + {INCREMENT_SEC:.0f}s, tm-sched both sides")
    print()
    print(f"  {st['a_wins']}-{st['b_wins']}-{st['draws']}   score {score:.4f}   "
          f"lb95 {st['wilson_lb_a']:.4f}")
    print(f"  noise floor at n={n}: +-{noise:.4f}  "
          f"({'INSIDE -- not a result' if abs(score - 0.5) < noise else 'outside'})")

    sp = budgets(REPO / "results" / "gate_clock")
    if sp:
        print()
        print(f"  {'side':>5}  {'plies':>7}  {'mean ms':>9}  {'stdev':>9}  {'max ms':>8}")
        for s in ("A", "B"):
            d = sp[s]
            print(f"  {s:>5}  {d['n']:>7,}  {d['mean']:>9.1f}  {d['stdev']:>9.1f}  "
                  f"{d['max']:>8.0f}")
        print()
        print("  A flat stdev on both sides means the ENGINE'S ALLOCATOR WAS")
        print("  BYPASSED and Python split the clock 1/20 per move. The engine")
        print("  weights by think_value, so its budgets should vary a lot.")


if __name__ == "__main__":
    main()
