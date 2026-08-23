"""Gate one NET against another on a single engine binary.

    py -3.12 tools/binary_match/gate_nets.py CANDIDATE.bin BASELINE.bin

Two positional args, everything else optional. `gate.py` answers "are these two
BINARIES different"; this answers "is this net stronger", which is the question
the training loop actually asks, and it refuses to report anything it cannot
prove.

WHAT IT REFUSES, AND WHY EACH ONE EXISTS
----------------------------------------
* **Byte-identical weights.** A gate of a net against itself scores ~0.5 and
  reads as "no improvement" rather than "the net never reached the gate".
  Flywheel rule 12.
* **A stale resume.** `parallel_engine_match.py` resumes from
  `results_shard_*.jsonl` in its out-dir. On 2026-08-18 a re-run reported
  485W/514L in 0.5 SECONDS with "resumed_games": 1000, having replayed nothing.
  A resume is allowed only when the identity of the measurement -- both weight
  hashes, the engine binary, games, seed and budget -- is unchanged.
* **A budget that never reached the engine.** Node budgets were a silent
  4-second search until 2026-08-17. status.json must report the `fixed_nodes`
  that was asked for.
* **A short or errored match.** Fewer games than requested, any errors, or an
  early stop means the number is not the number.

Nodes, not a clock: 10,000 nodes is the same search on a busy box and an idle
one, so a contended machine cannot bias the result. (Measured by a peer session
2026-08-23: a TIMED match ran A/B 1.0325 while contended vs 1.0010 clean --
contention is bias, not noise.)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ENGINE = REPO / "training" / "runs" / "flywheel" / "engine_netbranch.exe"


def sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def wilson_lb(wins: float, n: int, z: float = 1.96) -> float:
    if n <= 0:
        return 0.0
    p = wins / n
    d = 1.0 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return (centre - margin) / d


def elo(score: float) -> float:
    score = min(max(score, 1e-6), 1 - 1e-6)
    return -400.0 * math.log10(1.0 / score - 1.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate", type=Path)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--nodes", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20260823)
    ap.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    for p in (args.candidate, args.baseline, args.engine):
        if not p.is_file():
            print(f"missing: {p}", file=sys.stderr)
            return 2

    a_hash, b_hash = sha12(args.candidate), sha12(args.baseline)
    print(f"candidate {a_hash}  {args.candidate}")
    print(f"baseline  {b_hash}  {args.baseline}")
    if a_hash == b_hash:
        print("\nREFUSING: the two nets are byte-identical. This would score ~0.5 "
              "and read as 'no improvement' instead of 'the net never reached "
              "the gate'.", file=sys.stderr)
        return 2

    out_dir = args.out_dir or (REPO / "results" / f"gate_{a_hash}_vs_{b_hash}")
    identity = {"a": a_hash, "b": b_hash, "engine": sha12(args.engine),
                "games": args.games, "nodes": args.nodes, "seed": args.seed}
    id_file = out_dir / "match_identity.json"
    if out_dir.is_dir():
        prior = None
        if id_file.is_file():
            try:
                prior = json.loads(id_file.read_text(encoding="utf-8"))
            except Exception:
                prior = None
        if prior != identity:
            stale = list(out_dir.glob("results_shard_*.jsonl")) + \
                    list(out_dir.glob("status.json"))
            if stale:
                print(f"  clearing {len(stale)} stale result file(s): this is a "
                      f"DIFFERENT measurement than the one left here")
            shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    id_file.write_text(json.dumps(identity, indent=2), encoding="utf-8")

    cmd = [sys.executable, str(REPO / "tools" / "binary_match" / "parallel_engine_match.py"),
           "--engine-a", "titanium-v19", "--engine-b", "titanium-v19",
           "--engine-bin-a", str(args.engine), "--engine-bin-b", str(args.engine),
           "--weights-a", str(args.candidate), "--weights-b", str(args.baseline),
           "--games", str(args.games), "--fixed-nodes", str(args.nodes),
           "--workers", str(args.workers), "--shard-count", "1",
           "--shard-offset", "0", "--shard-span", "1", "--seed", str(args.seed),
           "--no-early-elimination", "--out-dir", str(out_dir)]
    print(f"\n{args.games} games, {args.nodes:,} nodes/move, {args.workers} workers")
    rc = subprocess.run(cmd, cwd=str(REPO)).returncode

    status = out_dir / "status.json"
    if not status.is_file():
        print(f"\nFAILED: no status.json (exit {rc})", file=sys.stderr)
        return 1
    st = json.loads(status.read_text(encoding="utf-8"))

    w = int(st.get("a_wins", st.get("wins_a", 0)) or 0)
    l = int(st.get("b_wins", st.get("losses_a", 0)) or 0)
    d = int(st.get("draws", 0) or 0)
    n = w + l + d
    errors = int(st.get("errors", 0) or 0)
    early = st.get("early_stop_reason")

    if rc != 0:
        print(f"\nFAILED: match exited {rc}; refusing partial results", file=sys.stderr)
        return 1
    if errors or early:
        print(f"\nFAILED: errors={errors} early_stop={early!r}; refusing to rate "
              f"an invalid match", file=sys.stderr)
        return 1
    if n != args.games:
        print(f"\nFAILED: {n} games played, {args.games} requested", file=sys.stderr)
        return 1
    got_nodes = int(st.get("fixed_nodes") or 0)
    if got_nodes != args.nodes:
        print(f"\nFAILED: status.json reports fixed_nodes={got_nodes or None}, "
              f"asked for {args.nodes}. The budget did not reach the engine, so "
              f"this measured something else.", file=sys.stderr)
        return 1

    score = (w + 0.5 * d) / n
    lb = wilson_lb(w + 0.5 * d, n)
    print(f"\n  {w}W {l}L {d}D over {n} games")
    print(f"  score  {score:.4f}   lb95 {lb:.4f}")
    print(f"  elo    {elo(score):+.1f}   lb95 {elo(lb):+.1f}")
    print(f"  {'ABOVE even' if lb > 0.5 else 'not proven above even'} "
          f"(lb95 {'>' if lb > 0.5 else '<='} 0.5)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
