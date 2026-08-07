#!/usr/bin/env python3
"""Measure how precise CAT is at move ordering, and how often it even speaks.

Why this exists
---------------
Every earlier run was graded against `(best_idx == 0).mean()`, which was
mislabelled "CAT baseline". It is not CAT — it is the majority-class rate of
the label, i.e. how often the engine's FULL ordering pipeline already had the
best move first. See `ORDERING_TRAINING_NOTES.md`.

CAT's real job is much narrower. From `order_moves_prior`
(`search_impl.rs:5744`), the ordering score ladder is:

    2_000_000_000                 TT move
    1_000_000 - dist*1000 + hist  pawn moves        <- CAT never touches these
    900_000                       killers[0]
    870_000                       countermove
    850_000                       killers[1]
    move_hist + cont_hist/2       butterfly history, when non-zero
    CAT heat                      walls where history is exactly 0   <- CAT
    0                             everything else

and `cat_prior` is only built in `ab()` under
`cat_lmr_active = !no_cat && depth >= 2 && n > 0` (`search_impl.rs:6338`),
with a floor of `heat * 10 > max_move_impact` before the heat is used at all.

So CAT is the tiebreaker for wall moves that nothing else has an opinion on.
This script measures that slot: how often CAT is the deciding voice, and how
well it ranks when it is.

What it cannot see
------------------
The corpus stores the board and the ordered candidate list, not the search's
internal TT/killer/countermove/history state at capture time. Those are not
board-derivable, so this script cannot reconstruct which candidates were
history-scored. It therefore reports two bounds:

  * CAT-vs-all       CAT ranks all candidates. Pessimistic: CAT is blamed for
                     pawn/TT slots it never scores.
  * CAT-vs-walls     CAT ranks only the wall candidates, scored on rows whose
                     best move is a wall. This is the upper bound on CAT's
                     ordering job and the number the policy must beat.

The truth for "CAT decided this node" sits between them. Narrowing it further
requires capturing the history/killer state alongside each row.

Usage
-----
    python measure_cat_ordering.py --limit 200000
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]
sys.path.insert(0, str(_HERE))

from build_dataset import build_dataset  # noqa: E402

ACTION_NONE = 0xFFFF
TOPK = 16
PACKED_LEN = 24
IN_LEN = 4 + PACKED_LEN + 2 + TOPK * 2
OUT_LEN = TOPK * 4 + 4 + 4 + 4
ENGINE = _REPO / "engine" / "target" / "release" / "titanium.exe"


def score_cat(packed: np.ndarray, turn: np.ndarray, top: np.ndarray) -> dict:
    """Run the engine's `cat-order-eval` over (packed, candidates)."""
    if not ENGINE.exists():
        raise FileNotFoundError(
            f"engine not found at {ENGINE}\n"
            "build it:  RUSTFLAGS='-C target-cpu=native' cargo build --release --bin titanium"
        )
    n = len(packed)
    rec = np.dtype([
        ("row", np.uint32),
        ("packed", np.uint8, (PACKED_LEN,)),
        ("turn", np.uint8),
        ("pad", np.uint8),
        ("top", np.uint16, (TOPK,)),
    ])
    buf = np.empty(n, dtype=rec)
    buf["row"] = np.arange(n, dtype=np.uint32)
    buf["packed"] = packed
    buf["turn"] = turn.astype(np.uint8)
    buf["pad"] = 0
    buf["top"] = top.astype(np.uint16)

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as fin:
        buf.tofile(fin)
        in_path = Path(fin.name)
    out_path = in_path.with_suffix(".cat")
    try:
        r = subprocess.run(
            [str(ENGINE), "cat-order-eval", "--input", str(in_path),
             "--output", str(out_path)],
            capture_output=True,
        )
        if r.returncode != 0:
            raise RuntimeError(r.stderr.decode("utf-8", "replace"))
        raw = np.fromfile(out_path, dtype=np.uint8)
        assert len(raw) == n * OUT_LEN, (len(raw), n * OUT_LEN)
        raw = raw.reshape(n, OUT_LEN)
        return {
            "heat": raw[:, : TOPK * 4].copy().view(np.int32).reshape(n, TOPK),
            "max_move": raw[:, TOPK * 4 : TOPK * 4 + 4].copy().view(np.uint32).ravel(),
            "max_wall": raw[:, TOPK * 4 + 4 : TOPK * 4 + 8].copy().view(np.uint32).ravel(),
            "wall_mask": raw[:, TOPK * 4 + 8 :].copy().view(np.uint32).ravel(),
        }
    finally:
        in_path.unlink(missing_ok=True)
        out_path.unlink(missing_ok=True)


def top1(heat: np.ndarray, valid: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Fraction where `target` outranks every other valid candidate by heat.

    Ties are counted as failures (strictly-greater test), matching how a
    stable descending sort would leave an equal-scored earlier move in front.
    Returns (top1, mean log2 rank distance).
    """
    h = np.where(valid, heat.astype(np.int64), np.int64(-1 << 40))
    tgt = np.take_along_axis(h, target[:, None], axis=1)
    ahead = ((h > tgt) & valid).sum(axis=1)
    return float((ahead == 0).mean()), float(np.log2(ahead + 1.0).mean())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--turso-db", type=Path,
                    default=_REPO / "training/data/canonical/labels_turso.db")
    ap.add_argument("--turso-table", default="titanium_order_games_fresh_1s")
    ap.add_argument("--min-depth", type=int, default=4)
    ap.add_argument("--limit", type=int, default=200_000,
                    help="validation rows to score (0 = all)")
    ap.add_argument("--out", type=Path,
                    default=_REPO / "training/docs/cat_ordering_measurement.json")
    args = ap.parse_args()

    data = build_dataset([], turso_db=args.turso_db, turso_table=args.turso_table,
                         val_frac=0.15, min_depth=args.min_depth,
                         exclude_fail_low=True)

    best_idx = data["val_best_idx"].astype(np.int64)
    keep = best_idx < TOPK
    packed = data["val_packed"][keep]
    turn = data["val_turn"][keep]
    top = data["val_top"][keep].astype(np.int64)
    target = best_idx[keep]

    if args.limit and len(target) > args.limit:
        rng = np.random.RandomState(43)
        sel = np.sort(rng.choice(len(target), args.limit, replace=False))
        packed, turn, top, target = packed[sel], turn[sel], top[sel], target[sel]

    n = len(target)
    print(f"\nscoring CAT over {n:,} validation rows...", flush=True)
    cat = score_cat(packed, turn, top)
    heat, wall_mask = cat["heat"], cat["wall_mask"]
    valid = top != ACTION_NONE
    is_wall = ((wall_mask[:, None] >> np.arange(TOPK)[None, :]) & 1).astype(bool)

    # Partial self-check: the engine's wall_mask (derived from the decoded move
    # id) must agree with the action-index range. Catches a broken
    # action_to_move_id inverse. Says NOTHING about the board frame -- see
    # POLICY_ORDERING_HANDOFF.md 1d for the differential test still required.
    expect_wall = (top >= 81) & (top <= 208) & valid
    mismatch = int((expect_wall != (is_wall & valid)).sum())
    if mismatch:
        raise SystemExit(
            f"ABORT: wall_mask disagrees with action range on {mismatch:,} "
            f"candidate slots -- the action->move_id inverse is wrong."
        )
    print("  self-check: wall_mask agrees with action range on all slots", flush=True)

    label_prior = float((target == 0).mean())
    n_valid = valid.sum(axis=1)

    # --- how often does CAT even get to speak? ---------------------------
    # The engine's floor: heat*10 > max_move_impact, else the move scores 0.
    over_floor = (heat.astype(np.int64) * 10 > cat["max_move"][:, None]) & valid
    wall_over_floor = over_floor & is_wall
    n_wall = (is_wall & valid).sum(axis=1)

    target_is_wall = np.take_along_axis(is_wall, target[:, None], axis=1).ravel()
    target_over_floor = np.take_along_axis(over_floor, target[:, None], axis=1).ravel()

    # --- CAT vs all candidates (pessimistic bound) ------------------------
    all_t1, all_rank = top1(heat, valid, target)

    # --- CAT vs walls only, on wall-best rows (upper bound) ---------------
    wall_rows = target_is_wall & (n_wall > 1)
    if wall_rows.sum() > 0:
        wt1, wrank = top1(heat[wall_rows], (is_wall & valid)[wall_rows], target[wall_rows])
    else:
        wt1, wrank = float("nan"), float("nan")

    # --- the contested slot: wall-best AND CAT clears its own floor -------
    live = wall_rows & target_over_floor
    if live.sum() > 0:
        lt1, lrank = top1(heat[live], (is_wall & valid)[live], target[live])
    else:
        lt1, lrank = float("nan"), float("nan")

    # --- THE UNORDERED TAIL -------------------------------------------------
    # At a COLD node (first visit) the TT is empty and killers/countermove/
    # history are all silent, so `order_moves_prior` reduces to:
    #   pawn move -> pawn_base - dist*1000        (always scored)
    #   wall move -> CAT heat if heat*10 > max_heat, else **0**
    # Every wall below the floor therefore scores exactly 0. They are not
    # badly ordered, they are UNORDERED: a block of ties broken by movegen
    # sequence, which is arbitrary.
    #
    # This is the regime a policy could own outright, because nothing else has
    # an opinion there. Sizing it decides whether that is worth building.
    cold_zero = is_wall & valid & ~over_floor
    tail_size = cold_zero.sum(axis=1)
    best_in_tail = np.take_along_axis(cold_zero, target[:, None], axis=1).ravel()
    wall_best = target_is_wall
    n_wall_best = int(wall_best.sum())

    print(f"""
=== the unordered tail at a COLD node ===
  mean candidates / row        {float(n_valid.mean()):.2f}
  mean UNORDERED (score 0)     {float(tail_size.mean()):.2f}   ({float(tail_size.mean() / n_valid.mean()):.1%} of the move list)
  rows with a non-empty tail   {float((tail_size > 0).mean()):.1%}
  BEST MOVE IS IN THE TAIL     {float(best_in_tail.mean()):.1%}   <- policy opportunity
    of wall-best rows only     {float(best_in_tail[wall_best].mean()) if n_wall_best else float('nan'):.1%}   (n={n_wall_best:,})
  random pick within tail      {float((1.0 / np.maximum(tail_size[best_in_tail], 1)).mean()) if best_in_tail.any() else float('nan'):.1%}
""", flush=True)

    res = {
        "tail_mean_size": float(tail_size.mean()),
        "tail_frac_of_movelist": float(tail_size.mean() / n_valid.mean()),
        "rows_with_tail": float((tail_size > 0).mean()),
        "best_in_tail": float(best_in_tail.mean()),
        "best_in_tail_wall_rows": (float(best_in_tail[wall_best].mean())
                                   if n_wall_best else None),
        "rows_scored": int(n),
        "label_prior_top1": label_prior,
        "mean_candidates": float(n_valid.mean()),
        "mean_wall_candidates": float(n_wall.mean()),
        "rows_best_is_wall": float(target_is_wall.mean()),
        "rows_best_is_pawn": float((~target_is_wall).mean()),
        "mean_walls_over_floor": float(wall_over_floor.sum(axis=1).mean()),
        "rows_where_best_clears_floor": float(target_over_floor.mean()),
        "cat_vs_all_top1": all_t1,
        "cat_vs_all_rank_distance": all_rank,
        "cat_vs_walls_top1": wt1,
        "cat_vs_walls_rank_distance": wrank,
        "cat_vs_walls_rows": int(wall_rows.sum()),
        "cat_contested_top1": lt1,
        "cat_contested_rank_distance": lrank,
        "cat_contested_rows": int(live.sum()),
        "random_wall_baseline": float((1.0 / np.maximum(n_wall[wall_rows], 1)).mean())
        if wall_rows.sum() else float("nan"),
    }

    print(f"""
=== corpus shape ===
  rows scored                  {res['rows_scored']:,}
  mean candidates / row        {res['mean_candidates']:.2f}
  mean wall candidates / row   {res['mean_wall_candidates']:.2f}
  best move is a WALL          {res['rows_best_is_wall']:.1%}
  best move is a PAWN          {res['rows_best_is_pawn']:.1%}   <- CAT never scores these

=== how often CAT gets to speak ===
  walls clearing heat*10>max   {res['mean_walls_over_floor']:.2f} per row
  best move clears the floor   {res['rows_where_best_clears_floor']:.1%}

=== CAT ordering precision ===
  CAT vs ALL candidates        top1 {res['cat_vs_all_top1']:.1%}   rank_dist {res['cat_vs_all_rank_distance']:.3f}
    (pessimistic: blames CAT for pawn/TT slots it never scores)
  CAT vs WALLS, wall-best rows top1 {res['cat_vs_walls_top1']:.1%}   rank_dist {res['cat_vs_walls_rank_distance']:.3f}   (n={res['cat_vs_walls_rows']:,})
    <- THE NUMBER TO BEAT
  ... of which clear the floor top1 {res['cat_contested_top1']:.1%}   rank_dist {res['cat_contested_rank_distance']:.3f}   (n={res['cat_contested_rows']:,})
  random-wall baseline         top1 {res['random_wall_baseline']:.1%}

=== for reference, NOT a baseline ===
  label prior (best_idx == 0)  {res['label_prior_top1']:.1%}
    full pipeline: TT + pawn progress + killers + countermove + history + CAT
""", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
