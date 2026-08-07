#!/usr/bin/env python3
"""Do best moves converge on the opponent's path when ahead, diverge when behind?

The hypothesis (user's, 2026-08-07):

  * losing  -> separate your path from the opponent's at all cost
  * winning -> keep your path as close to theirs as possible,
               "because he cannot block you if he's walking the same path"

The mechanism is sound on its face: a wall placed on a corridor BOTH pawns need
costs the opponent exactly what it costs you, so overlap is protective when you
are ahead and dangerous when you are behind.

If true, this is the first strategic discriminator for PAWN moves, which are
currently ranked by raw `dist_to_goal` greed alone — and pawn moves are the
best move 83.6% of the time.

What is measured, per position:

  own_dag / opp_dag   the set of cells lying on ANY shortest path for that
                      pawn, found by descending the distance field (step only
                      to a neighbour with d == d_current - 1)
  overlap             |own_dag & opp_dag| / |own_dag|
  on_opp_path         for a PAWN best move, whether its destination cell is
                      inside the opponent's shortest-path DAG

Then `on_opp_path` is bucketed by race position. If the hypothesis holds, the
rate should rise when ahead and fall when behind.

Cheap kill-test before any of this is implemented in the engine.

Usage:
    python analyze_path_overlap.py --limit 60000
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]
sys.path.insert(0, str(_HERE))

from build_dataset import build_dataset  # noqa: E402
from policy_encoding import _neighbours, decode_packed, dist_field  # noqa: E402

ACTION_NONE = 0xFFFF
TOPK = 16
UNREACHABLE = 255


def shortest_path_dag(adj, dist, start) -> set:
    """Cells on ANY shortest path from `start` to the goal row."""
    if dist[start] >= UNREACHABLE:
        return set()
    seen = {start}
    q = deque([start])
    while q:
        c = q.popleft()
        dc = dist[c]
        if dc == 0:
            continue
        for nb in adj[c]:
            if dist[nb] == dc - 1 and nb not in seen:
                seen.add(nb)
                q.append(nb)
    return seen


def bucket(name, masks, on_path, n_rows):
    print(f"\n=== {name} ===")
    print(f"{'bucket':>20}  {'rows':>8}  {'best pawn ON opp path':>22}")
    out = []
    for label, m in masks:
        k = int(m.sum())
        if k < 100:
            continue
        r = float(on_path[m].mean())
        out.append({"bucket": label, "rows": k, "rate_on_opp_path": r})
        print(f"{label:>20}  {k:>8,}  {r:>21.1%}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--turso-db", type=Path,
                    default=_REPO / "training/data/canonical/labels_turso.db")
    ap.add_argument("--turso-table", default="titanium_order_games_fresh_1s")
    ap.add_argument("--min-depth", type=int, default=4)
    ap.add_argument("--limit", type=int, default=60_000)
    ap.add_argument("--out", type=Path,
                    default=_REPO / "training/docs/path_overlap.json")
    args = ap.parse_args()

    data = build_dataset([], turso_db=args.turso_db, turso_table=args.turso_table,
                         val_frac=0.15, min_depth=args.min_depth,
                         exclude_fail_low=True)
    best_idx = data["val_best_idx"].astype(np.int64)
    keep = best_idx < TOPK
    packed = data["val_packed"][keep]
    turn = data["val_turn"][keep].astype(np.int64)
    top = data["val_top"][keep].astype(np.int64)
    target = best_idx[keep]

    rng = np.random.RandomState(11)
    if args.limit and len(target) > args.limit:
        sel = np.sort(rng.choice(len(target), args.limit, replace=False))
        packed, turn, top, target = packed[sel], turn[sel], top[sel], target[sel]

    n = len(target)
    best_action = np.take_along_axis(top, target[:, None], axis=1).ravel()

    d_diff = np.zeros(n, dtype=np.int64)
    overlap = np.zeros(n, dtype=np.float64)
    on_opp = np.zeros(n, dtype=bool)
    is_pawn_best = (best_action < 81) & (best_action != ACTION_NONE)
    ok = np.zeros(n, dtype=bool)

    print(f"analysing {n:,} positions...", flush=True)
    for i in range(n):
        if i and i % 10_000 == 0:
            print(f"  {i:,}/{n:,}", flush=True)
        f = decode_packed(packed[i])
        adj = _neighbours(f["hw"], f["vw"])
        d0 = dist_field(0, f["hw"], f["vw"])
        d1 = dist_field(8, f["hw"], f["vw"])
        me = int(turn[i])
        own_d, opp_d = (d0, d1) if me == 0 else (d1, d0)
        own_p = f["pawn0"] if me == 0 else f["pawn1"]
        opp_p = f["pawn1"] if me == 0 else f["pawn0"]
        do, dp = int(own_d[own_p]), int(opp_d[opp_p])
        if do >= UNREACHABLE or dp >= UNREACHABLE:
            continue
        ok[i] = True
        d_diff[i] = dp - do
        own_dag = shortest_path_dag(adj, own_d, own_p)
        opp_dag = shortest_path_dag(adj, opp_d, opp_p)
        if own_dag:
            overlap[i] = len(own_dag & opp_dag) / len(own_dag)
        if is_pawn_best[i]:
            # Canonical pawn action -> cell (un-rotate for engine turn 1).
            a = int(best_action[i])
            cell = (80 - a) if me == 1 else a
            on_opp[i] = cell in opp_dag

    m = ok & is_pawn_best
    print(f"\nusable rows {int(ok.sum()):,}   pawn-best rows {int(m.sum()):,}")
    print(f"mean own-path overlap with opponent: {overlap[ok].mean():.1%}")
    base = float(on_opp[m].mean())
    print(f"BASE rate: best pawn move lands on opponent's shortest-path DAG"
          f" = {base:.1%}")

    res = {"rows": int(ok.sum()), "pawn_best_rows": int(m.sum()),
           "mean_overlap": float(overlap[ok].mean()), "base_on_opp_path": base}

    dd = d_diff
    res["by_race"] = bucket(
        "best pawn move ON opponent's path, by RACE POSITION", [
            ("far behind (<=-4)", m & (dd <= -4)),
            ("behind (-3..-1)", m & (dd >= -3) & (dd <= -1)),
            ("level (0)", m & (dd == 0)),
            ("ahead (1..3)", m & (dd >= 1) & (dd <= 3)),
            ("far ahead (>=4)", m & (dd >= 4)),
        ], on_opp, n)

    print(f"""
=== reading this ===
Hypothesis predicts the rate RISES when ahead (share the corridor: a wall that
blocks you blocks them too) and FALLS when behind (diverge: you need walls to
cut asymmetrically).

A flat profile means the search does not behave this way and the idea should
not be built into ordering. Base rate for reference: {base:.1%}.
""")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
