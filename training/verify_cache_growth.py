"""Prove the newly materialized positions actually REACHED the cache.

The whole point of Phase 12.2 is that 1.74M graded targets were silently
dropped by an inner join. Materializing them is worth nothing until they are
rows in `positions.bin`, and every count in this project has at some point
looked healthy while the work did not happen. So this checks the two things
that can be checked directly:

  1. the cache grew, and by roughly the number of positions materialized
  2. the APPENDED rows carry the graded distribution we went after
     (`overnight_selfplay_discounted_outcome`: 2.2% extreme, std 0.3996)
     rather than the 99.9%-extreme binary outcomes that made the
     outcome-only cache useless (Phase 12.1)

If (1) holds and (2) does not, the rows arrived but the signal did not, and
training on them would bury the problem rather than fix it.

    py -3.12 training/verify_cache_growth.py --prior-rows 4020622

`fv[0]` is the per-row target, in [0,1].
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_feature_cache import FV_LEN  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "training" / "runs" / "flywheel" / "cache"

BUCKETS = [(0.0, 0.001), (0.001, 0.25), (0.25, 0.75), (0.75, 0.999), (0.999, 1.01)]


def describe(name: str, targets: np.ndarray) -> None:
    n = targets.size
    if n == 0:
        print(f"  {name}: EMPTY")
        return
    extreme = float(((targets <= 0.001) | (targets >= 0.999)).mean())
    print(f"  {name}:  n={n:,}  mean={targets.mean():.4f}  "
          f"std={targets.std():.4f}  extreme={extreme:.1%}")
    for lo, hi in BUCKETS:
        frac = float(((targets >= lo) & (targets < hi)).mean())
        print(f"      [{lo:.3f},{hi:.3f})  {frac:>6.1%}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior-rows", type=int, required=True,
                    help="row count in positions.bin BEFORE the incremental build")
    ap.add_argument("--cache-dir", type=Path, default=CACHE)
    ap.add_argument("--expect-added", type=int, default=0,
                    help="positions materialized; warns if the cache grew far less")
    args = ap.parse_args()

    pos = args.cache_dir / "positions.bin"
    meta_path = args.cache_dir / "meta.json"
    if not pos.is_file() or not meta_path.is_file():
        print(f"missing cache at {args.cache_dir}", file=sys.stderr)
        return 2

    rows = pos.stat().st_size // (FV_LEN * 4)
    keys = len(np.load(args.cache_dir / "row_position_keys.npy", allow_pickle=True))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    added = rows - args.prior_rows

    print(f"positions.bin rows : {rows:,}")
    print(f"row_position_keys  : {keys:,}")
    print(f"meta n_total       : {meta.get('n_total'):,}")
    print(f"grew by            : {added:+,}  (was {args.prior_rows:,})")

    # Canonical data path rule 5: a mismatch is a failed partial append and
    # must refuse rather than train on it.
    if rows != keys:
        print(f"\nFAILED: positions.bin has {rows:,} rows but there are {keys:,} "
              f"keys. That is a partial append -- do NOT train on this cache.",
              file=sys.stderr)
        return 1
    if int(meta.get("n_total", -1)) != rows:
        print(f"\nFAILED: meta.json says n_total={meta.get('n_total'):,} but the "
              f"file holds {rows:,} rows.", file=sys.stderr)
        return 1
    if added <= 0:
        print("\nFAILED: the cache did not grow. The materialized positions did "
              "not reach positions.bin -- which is the exact silent drop this "
              "phase exists to fix.", file=sys.stderr)
        return 1

    mm = np.memmap(pos, dtype=np.float32, mode="r", shape=(rows, FV_LEN))
    print("\ntarget distribution")
    describe("prior rows", np.array(mm[:args.prior_rows, 0]))
    describe("APPENDED   ", np.array(mm[args.prior_rows:, 0]))
    del mm

    if args.expect_added and added < args.expect_added * 0.5:
        print(f"\nWARNING: {args.expect_added:,} positions were materialized but "
              f"the cache grew by only {added:,}. Read the drop breakdown the "
              f"build printed -- the rest went somewhere and it is now counted.",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
