#!/usr/bin/env python3
"""Build a per-cache-row value target array from champion labels.

The trainer reads its target from the feature cache itself (`fv[0]`), which was
derived from `teacher_labels.value_i16`. Champion evaluations live in
champion_labels_v2/champion_labels.jsonl, so rather than rebuilding the 3h cache
this emits a row-aligned .npy the trainer can load and use instead.

Target convention matches build_feature_cache exactly:
  * the cache stores a WIN PROBABILITY in [0, 1], side-to-move relative
  * champion's `value_stm` is already side-to-move relative in [-1, 1]
  * so target = (value_stm + 1) / 2

Rows without a champion label keep the cache's own target and are marked in the
mask, so a partial relabel is still usable rather than all-or-nothing.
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
                    default=_REPO / "training/data/champion_labels_v2/champion_labels.jsonl")
    ap.add_argument("--cache-dir", type=Path,
                    default=_REPO / "training/data/feature_cache_h64")
    ap.add_argument("--out", type=Path,
                    default=_REPO / "training/data/champion_labels_v2/value_targets.npy")
    ap.add_argument("--mask-out", type=Path,
                    default=_REPO / "training/data/champion_labels_v2/value_mask.npy")
    args = ap.parse_args()

    row_keys = np.load(args.cache_dir / "row_position_keys.npy")
    n = len(row_keys)
    index = {bytes(row_keys[i]).hex(): i for i in range(n)}
    print(f"cache rows: {n:,}", flush=True)

    fv = np.memmap(args.cache_dir / "positions.bin", dtype=np.float32,
                   mode="r").reshape(-1, 952)
    targets = np.asarray(fv[:, 0]).astype(np.float32).copy()  # fall back to cache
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

    np.save(args.out, targets)
    np.save(args.mask_out, mask)
    print(f"champion targets on {hit:,}/{n:,} rows ({100*hit/n:.1f}%)  "
          f"not-in-cache {miss:,}  malformed {bad:,}")
    print(f"  target range {targets.min():.4f}..{targets.max():.4f}  "
          f"mean {targets[mask].mean():.4f} (champion rows only)")
    print(f"wrote {args.out}\nwrote {args.mask_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
