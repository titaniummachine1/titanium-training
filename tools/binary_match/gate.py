#!/usr/bin/env python3
"""Gate two engine binaries. Two arguments, no flags.

  py -3.12 tools/binary_match/gate.py CANDIDATE.exe BASELINE.exe

Runs the two standard gates and prints both:

  1. 3000 nodes  -- deterministic. Node-equalised, so this measures what the
                    search DECIDES, not how fast it gets there.
  2. 10 ms       -- the clock. Time-equalised, so a cheaper engine simply gets
                    more nodes; this is where a pure speed win shows up.

Both are 1000 games, no pondering, no early elimination, fresh output dirs.
Those are not options. A gate with different settings is not comparable to the
ones already in LEDGER.md, and every knob here was once a way to get a wrong
number quietly.

Also prints per-ply speed telemetry, because the score alone cannot see a few
percent of speed at n=1000 -- a 0.50 with a 1.04 ms ratio is a regression, and
that has already happened once here.

Refuses to report a result it cannot prove: the budget must come back in
status.json, resumed_games must be 0, all games must complete, errors must be 0.
"""
from __future__ import annotations

import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GAMES = 1000
WORKERS = 7
GATES = (
    ("3000 nodes", ["--fixed-nodes", "3000"], "fixed_nodes", 3000),
    ("10 ms", ["--fixed-movetime-sec", "0.01"], "fixed_movetime_sec", 0.01),
)


def run(name, args, proof_key, proof_val, a, b):
    out = REPO / "results" / f"gate_{proof_key}"
    shutil.rmtree(out, ignore_errors=True)
    cmd = [
        sys.executable, str(REPO / "tools/binary_match/parallel_engine_match.py"),
        "--engine-a", "candidate", "--engine-b", "baseline",
        "--engine-bin-a", str(a), "--engine-bin-b", str(b),
        "--games", str(GAMES), "--workers", str(WORKERS),
        "--shard-count", "1", "--shard-offset", "0", "--shard-span", "1",
        "--no-early-elimination", "--out-dir", str(out), *args,
    ]
    print(f"[{name}] {GAMES} games ...", flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    st = json.loads((out / "status.json").read_text())

    # Prove it did what it claims, or say nothing. Each of these has been wrong
    # at least once in this project's history.
    if st.get(proof_key) != proof_val:
        sys.exit(f"[{name}] FAILED: budget never reached the engine "
                 f"({proof_key}={st.get(proof_key)!r}, wanted {proof_val!r})")
    if st.get("resumed_games"):
        sys.exit(f"[{name}] FAILED: resumed {st['resumed_games']} stale games")
    if st.get("completed_games") != GAMES:
        sys.exit(f"[{name}] FAILED: {st.get('completed_games')} games, wanted {GAMES}")
    if st.get("errors"):
        sys.exit(f"[{name}] FAILED: {st['errors']} engine errors")
    # The status.json must belong to THESE binaries. Wiping the dirs up front
    # already prevents the common case, but this catches the rest: a crashed
    # run, a hand-copied directory, or someone reading a dir while a different
    # experiment is mid-flight. A stale status.json is indistinguishable from a
    # real result by score alone, and it has already been misread once.
    for field, want in (("engine_bin_a", a.name), ("engine_bin_b", b.name)):
        got = st.get(field)
        if got and Path(str(got)).name != want:
            sys.exit(f"[{name}] FAILED: status.json is for a different run "
                     f"({field}={got!r}, expected {want!r})")
    return st


def speed(proof_key):
    """Per-ply speed, from the games just played.

    This is the reliable nps instrument. At a fixed NODE budget both sides
    search the same nodes, so mean engine ms per ply IS the speed ratio, over
    tens of thousands of plies. A `search_bench time` comparison of the same two
    binaries drifts several percent between sequential runs and has pointed the
    wrong way in practice.
    """
    out = REPO / "results" / f"gate_{proof_key}"
    jsonl = next(out.glob("*.jsonl"), None)
    if jsonl is None:
        return None
    agg = {"A": {"nodes": [], "ms": [], "depth": []},
           "B": {"nodes": [], "ms": [], "depth": []}}
    for line in jsonl.open():
        for ply in (json.loads(line).get("ply_log") or []):
            side = agg.get(ply.get("side"))
            if side is None:
                continue
            for k, field in (("nodes", "nodes"), ("ms", "elapsed_ms_engine"),
                             ("depth", "depth")):
                v = ply.get(field)
                if isinstance(v, (int, float)):
                    side[k].append(v)
    if not agg["A"]["nodes"] or not agg["B"]["nodes"]:
        return None
    m = {s: {k: statistics.mean(v) for k, v in d.items()} for s, d in agg.items()}
    m["plies"] = len(agg["A"]["nodes"]) + len(agg["B"]["nodes"])
    return m


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    a, b = (Path(x).resolve() for x in sys.argv[1:3])
    for p in (a, b):
        if not p.is_file():
            sys.exit(f"no such binary: {p}")

    # Wipe EVERY gate dir before the first game, not each one as its gate
    # starts. Otherwise the second dir still holds the previous run's
    # status.json while the first gate is playing, and anyone who looks mid-run
    # reads a different experiment's numbers as if they were this one's.
    for _n, _a, key, _v in GATES:
        shutil.rmtree(REPO / "results" / f"gate_{key}", ignore_errors=True)

    rows = [(name, run(name, args, key, val, a, b)) for name, args, key, val in GATES]

    print()
    print(f"candidate {a.name}")
    print(f"baseline  {b.name}")
    print()
    print(f"{'gate':>10}  {'W-L-D':>14}  {'score':>7}  {'lb95':>7}")
    for name, st in rows:
        wld = f"{st['a_wins']}-{st['b_wins']}-{st['draws']}"
        print(f"{name:>10}  {wld:>14}  {st['score_a']:>7.4f}  {st['wilson_lb_a']:>7.4f}")

    print()
    print(f"{'gate':>10}  {'side':>5}  {'nodes/move':>11}  {'depth':>6}  {'engine_ms':>10}")
    for name, _args, key, _val in GATES:
        sp = speed(key)
        if sp is None:
            print(f"{name:>10}  (no per-ply telemetry)")
            continue
        for side in ("A", "B"):
            d = sp[side]
            print(f"{name:>10}  {side:>5}  {d['nodes']:>11.1f}  "
                  f"{d['depth']:>6.3f}  {d['ms']:>10.3f}")
        nd = sp["A"]["nodes"] / max(sp["B"]["nodes"], 1e-9)
        ms = sp["A"]["ms"] / max(sp["B"]["ms"], 1e-9)
        print(f"{'':>10}  A/B nodes {nd:.4f}   A/B engine_ms {ms:.4f}   "
              f"({sp['plies']} plies)")

    print()
    print("nodes gate = what the search decides; ms gate = whether it is faster.")
    print("At the NODE gate both sides search the same nodes, so A/B engine_ms IS")
    print("the speed ratio -- above 1 means the CANDIDATE IS SLOWER. Read it before")
    print("calling a 0.50 'neutral': 0.50 with a 1.04 ms ratio is a regression that")
    print("n=1000 cannot resolve from the score alone.")


if __name__ == "__main__":
    main()
