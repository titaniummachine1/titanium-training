#!/usr/bin/env python3
"""Is pawn-before-wall the right ordering prior, and when is it wrong?

The engine's ordering is STATIC on move type. In `order_moves_prior`
(`search_impl.rs:5744`) a pawn move scores

    1_000_000 - dist_to_goal*1000 + history      (history is a +-499 tie-break)

while every wall path tops out lower: killers[0] 900_000, countermove 870_000,
killers[1] 850_000, then butterfly history, then CAT heat. So **pawn moves are
ordered ahead of walls at every node**, regardless of game stage, walls
remaining, or position.

That is a prior, and priors are testable. This script measures, from the
captured corpus, how P(best move is a wall) actually varies with:

  * walls remaining for the side to move (the mover's own ammunition)
  * walls remaining for the opponent
  * total walls placed so far (a game-stage proxy — the corpus has no ply)
  * the mover's distance to goal

If P(wall is best) stays near the 16.4% base rate everywhere, the static prior
is fine and effort belongs elsewhere. If it swings hard with stage or wall
count, a stage-conditional ordering is worth building — and these numbers give
the thresholds.

No engine changes, no search runs. Pure analysis of data already on disk.

Usage:
    python analyze_ordering_structure.py --limit 400000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]
sys.path.insert(0, str(_HERE))

from build_dataset import build_dataset  # noqa: E402

ACTION_NONE = 0xFFFF
TOPK = 16


def bucket_table(name: str, keys: np.ndarray, is_wall_best: np.ndarray,
                 n_wall_cand: np.ndarray, order: list) -> list[dict]:
    """P(best is a wall) per bucket, with support and candidate mix."""
    rows = []
    print(f"\n=== {name} ===")
    print(f"{'bucket':>22}  {'rows':>9}  {'P(wall best)':>12}  "
          f"{'wall cands':>10}  {'lift vs base':>12}")
    base = float(is_wall_best.mean())
    for label, mask in order:
        n = int(mask.sum())
        if n < 200:
            continue
        p = float(is_wall_best[mask].mean())
        rows.append({
            "bucket": label, "rows": n, "p_wall_best": p,
            "mean_wall_candidates": float(n_wall_cand[mask].mean()),
            "lift": p / base if base > 0 else float("nan"),
        })
        print(f"{label:>22}  {n:>9,}  {p:>11.1%}  "
              f"{n_wall_cand[mask].mean():>10.2f}  {p / base:>11.2f}x")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--turso-db", type=Path,
                    default=_REPO / "training/data/canonical/labels_turso.db")
    ap.add_argument("--turso-table", default="titanium_order_games_fresh_1s")
    ap.add_argument("--min-depth", type=int, default=4)
    ap.add_argument("--limit", type=int, default=400_000)
    ap.add_argument("--out", type=Path,
                    default=_REPO / "training/docs/ordering_structure.json")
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

    if args.limit and len(target) > args.limit:
        rng = np.random.RandomState(43)
        sel = np.sort(rng.choice(len(target), args.limit, replace=False))
        packed, turn, top, target = packed[sel], turn[sel], top[sel], target[sel]

    n = len(target)

    # Packed layout (see policy_encoding.decode_packed): byte 3 = engine
    # walls[1], byte 4 = engine walls[0]; bytes 8:16 hw bits, 16:24 vw bits.
    p = packed.astype(np.uint8)
    walls_e1 = p[:, 3].astype(np.int64)
    walls_e0 = p[:, 4].astype(np.int64)
    hw = p[:, 8:16].copy().view(np.uint64).ravel()
    vw = p[:, 16:24].copy().view(np.uint64).ravel()
    placed = (np.array([bin(int(a)).count("1") for a in hw])
              + np.array([bin(int(a)).count("1") for a in vw]))

    mover_walls = np.where(turn == 0, walls_e0, walls_e1)
    opp_walls = np.where(turn == 0, walls_e1, walls_e0)

    valid = top != ACTION_NONE
    is_wall = (top >= 81) & (top <= 208) & valid
    n_wall_cand = is_wall.sum(axis=1)
    is_wall_best = np.take_along_axis(is_wall, target[:, None], axis=1).ravel()

    base = float(is_wall_best.mean())
    print(f"\nrows: {n:,}    base P(best move is a wall) = {base:.1%}")
    print(f"mean walls remaining: mover {mover_walls.mean():.2f}  "
          f"opp {opp_walls.mean():.2f}   walls placed {placed.mean():.2f}")

    out = {"rows": n, "base_p_wall_best": base}

    out["by_mover_walls"] = bucket_table(
        "P(best is wall) by MOVER's walls remaining", mover_walls, is_wall_best,
        n_wall_cand, [(f"mover has {w}", mover_walls == w) for w in range(11)])

    out["by_opp_walls"] = bucket_table(
        "P(best is wall) by OPPONENT's walls remaining", opp_walls, is_wall_best,
        n_wall_cand, [(f"opp has {w}", opp_walls == w) for w in range(11)])

    stage = [("opening (0-3 placed)", placed <= 3),
             ("early   (4-7)", (placed >= 4) & (placed <= 7)),
             ("mid     (8-11)", (placed >= 8) & (placed <= 11)),
             ("late    (12-15)", (placed >= 12) & (placed <= 15)),
             ("endgame (16-20)", placed >= 16)]
    out["by_stage"] = bucket_table(
        "P(best is wall) by GAME STAGE (walls placed)", placed, is_wall_best,
        n_wall_cand, stage)

    both_out = (mover_walls == 0) & (opp_walls == 0)
    out["by_ammo"] = bucket_table(
        "P(best is wall) by AMMUNITION state", mover_walls, is_wall_best, n_wall_cand,
        [("both out of walls", both_out),
         ("mover out, opp has", (mover_walls == 0) & (opp_walls > 0)),
         ("mover has, opp out", (mover_walls > 0) & (opp_walls == 0)),
         ("both have walls", (mover_walls > 0) & (opp_walls > 0))])

    print(f"""
=== what this means for the static prior ===
The engine orders EVERY pawn move ahead of EVERY wall move at EVERY node.
That prior is right {1 - base:.1%} of the time overall. The tables above show
where it is most and least justified. A bucket with lift >> 1.0 is a regime
where walls deserve to be tried earlier than they currently are.
""")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
