#!/usr/bin/env python3
"""Build a per-cache-row value target array from champion labels.

The trainer reads its target from the feature cache itself (`fv[0]`), which was
derived from `teacher_labels.value_i16`. Champion evaluations live in
champion_labels_v3/champion_labels.jsonl, so rather than rebuilding the 3h cache
this emits a row-aligned .npy the trainer can load and use instead.

  * champion's `value_stm` IS side-to-move relative in [-1, 1] (verified: its own
    `terminal_value()` is -1.0 for the new mover under negamax backup, and its
    sign tracks the side-to-move path advantage identically on both sides)
  * the trainer's `wdl_loss` compares it against sigmoid(eval/scale) where eval is
    side-to-move relative, so the target must be too
  * so target = (value_stm + 1) / 2

THE CACHE'S OWN `fv[0]` IS NOT IN THAT FRAME, so it cannot be used as a fallback
unmodified. `titanium eval-packed-batch` reports `turn` as the COMPLEMENT of the
dataset's side_to_move, and build_feature_cache.py:326 converts the target with
that engine-frame `turn`:

    me = int(rec.get("turn", side_to_move))          # == 1 - side_to_move
    target = target_p0 if me == 0 else (1.0 - target_p0)

while `value_i16` is ALREADY side-to-move relative ("current-player perspective",
per the labels schema) and needed no conversion at all. Two bugs that would have
cancelled if either were absent: the stored `fv[0]` is side-to-move relative on
the side==1 rows and INVERTED on the side==0 rows.

Measured against the side-to-move path advantage (d_opp - d_me), which is itself
stm-relative and independently confirmed against the packed pawn cells:

    fv[0]           side0 corr -0.564   side1 corr +0.572   <- sign flips: broken
    champion value  side0 corr +0.645   side1 corr +0.649   <- consistent: correct
    trained net     side0 corr +0.914   side1 corr +0.921   <- what the engine wants

So the fallback is un-flipped on the side==0 rows before use. Rows carrying a
champion label are marked in the mask; `--champion-only` restricts training to
them if you would rather not mix two teachers at all.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", type=Path,
                    default=_REPO / "training/data/champion_labels_v3/champion_labels.jsonl")
    ap.add_argument("--cache-dir", type=Path,
                    default=_REPO / "training/data/feature_cache_h64")
    ap.add_argument("--out", type=Path,
                    default=_REPO / "training/data/champion_labels_v3/value_targets.npy")
    ap.add_argument("--mask-out", type=Path,
                    default=_REPO / "training/data/champion_labels_v3/value_mask.npy")
    ap.add_argument("--champion-only", action="store_true",
                    help="write NaN for rows with no champion label instead of "
                         "falling back to the (frame-corrected) cache target")
    args = ap.parse_args()

    row_keys = np.load(args.cache_dir / "row_position_keys.npy")
    n = len(row_keys)
    index = {bytes(row_keys[i]).hex(): i for i in range(n)}
    print(f"cache rows: {n:,}", flush=True)

    fv = np.memmap(args.cache_dir / "positions.bin", dtype=np.float32,
                   mode="r").reshape(-1, 952)
    if len(fv) != n:
        print(f"ERROR: positions.bin has {len(fv):,} rows but "
              f"row_position_keys.npy has {n:,} -- the target array is indexed by "
              f"absolute cache row, so a length mismatch silently mislabels "
              f"everything.", file=sys.stderr)
        return 1

    # Un-flip the cache's side==0 rows into the side-to-move frame (see docstring).
    stm = np.load(args.cache_dir / "row_side_to_move.npy")
    cache_raw = np.asarray(fv[:, 0]).astype(np.float32)
    targets = np.where(stm == 0, 1.0 - cache_raw, cache_raw).astype(np.float32)
    mask = np.zeros(n, dtype=bool)

    hit = miss = bad = 0
    with args.labels.open("r", encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except Exception:
                bad += 1
                continue
            i = index.get(r["pos_key"])
            if i is None:
                miss += 1
                continue
            v = float(r["value_stm"])
            if not (-1.0 <= v <= 1.0):
                bad += 1
                continue
            targets[i] = (v + 1.0) * 0.5
            mask[i] = True
            hit += 1
            if hit % 300_000 == 0:
                print(f"  {hit:,} rows targeted", flush=True)

    # ---- frame gate ----------------------------------------------------------
    # A side-to-move relative target must track the side-to-move path advantage
    # with the SAME sign on both sides. Opposite signs is the exact signature of
    # the bug this script exists to avoid re-introducing.
    adv = np.asarray(fv[:, 2]) - np.asarray(fv[:, 1])   # d_opp - d_me, stm-relative
    print("  frame check (corr of target with stm path advantage):")
    ok = True
    for s in (0, 1):
        m = (stm == s) & mask
        if m.sum() < 1000:
            continue
        c = float(np.corrcoef(targets[m], adv[m])[0, 1])
        print(f"    side{s}: corr {c:+.4f}  n={int(m.sum()):,}")
        ok = ok and c > 0.0
    for s in (0, 1):
        m = (stm == s) & ~mask
        if m.sum() < 1000:
            continue
        c = float(np.corrcoef(targets[m], adv[m])[0, 1])
        print(f"    side{s} (fallback rows): corr {c:+.4f}  n={int(m.sum()):,}")
        ok = ok and c > 0.0
    if not ok:
        print("REFUSING to write: target is not side-to-move relative on both "
              "sides.", file=sys.stderr)
        return 2
    print("    -> OK (same sign both sides, champion and fallback alike)")

    if args.champion_only:
        targets = np.where(mask, targets, np.nan).astype(np.float32)

    np.save(args.out, targets)
    np.save(args.mask_out, mask)
    print(f"champion targets on {hit:,}/{n:,} rows ({100*hit/n:.1f}%)  "
          f"not-in-cache {miss:,}  malformed {bad:,}")
    print(f"  target range {np.nanmin(targets):.4f}..{np.nanmax(targets):.4f}  "
          f"mean {targets[mask].mean():.4f} (champion rows only)")
    print(f"wrote {args.out}\nwrote {args.mask_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
