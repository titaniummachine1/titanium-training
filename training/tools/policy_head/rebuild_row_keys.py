#!/usr/bin/env python3
"""Regenerate row_position_keys.npy for a feature cache.

build_feature_cache.py writes positions.bin / row_packed_states.bin /
row_side_to_move.npy but never the per-row position_key, so nothing can join a
cache row back to a label. Pass 2 consumes `pos_data.values()` in dict insertion
order and this run reported `0 failed` at 100.00% coverage, so cache row i is
exactly the i-th key inserted during Pass 1.

Pass 1 is a pure Parquet scan with no engine calls, so replaying it is cheap
(minutes, versus ~3h for the full build).

The result is VERIFIED, not assumed: every regenerated key carries its packed
state, and each is compared byte-for-byte against row_packed_states.bin. If the
ordering assumption were wrong the packed states would diverge and this exits
non-zero rather than writing a plausible-looking but misaligned index.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO / "training"))

from titanium_training.paths import ACTIVE_TEACHER_DATASET, REPO_ROOT  # noqa: E402
from build_feature_cache import iter_value_only_rows  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path,
                    default=_REPO / "training/data/feature_cache_h64")
    ap.add_argument("--dataset", type=Path, default=Path(ACTIVE_TEACHER_DATASET))
    args = ap.parse_args()

    print("replaying Pass 1 (Parquet scan + dedup, no engine calls)...", flush=True)
    keys: list[bytes] = []
    packed_of: list[bytes] = []
    seen: set = set()
    n_labels = 0
    for r in iter_value_only_rows(args.dataset, root=REPO_ROOT):
        if r.get("_missing_position"):
            continue
        packed = bytes(r["packed_state"])
        if len(packed) != 24:
            continue
        key = r["position_key"]
        if key not in seen:
            seen.add(key)
            keys.append(bytes(key))
            packed_of.append(packed)
        n_labels += 1
        if n_labels % 500_000 == 0:
            print(f"  {n_labels:,} labels -> {len(keys):,} unique", flush=True)
    print(f"  {n_labels:,} labels -> {len(keys):,} unique positions", flush=True)

    ref = np.fromfile(args.cache_dir / "row_packed_states.bin", dtype=np.uint8)
    ref = ref.reshape(-1, 24)
    if len(ref) != len(keys):
        print(f"ROW COUNT MISMATCH: cache {len(ref):,} vs replay {len(keys):,}",
              file=sys.stderr)
        return 1

    mine = np.frombuffer(b"".join(packed_of), dtype=np.uint8).reshape(-1, 24)
    if not np.array_equal(mine, ref):
        bad = int((mine != ref).any(axis=1).sum())
        print(f"PACKED STATE MISMATCH on {bad:,} rows -- row ordering assumption "
              f"is wrong, refusing to write a misaligned index", file=sys.stderr)
        return 1
    print(f"verified: all {len(ref):,} packed states match the cache byte-for-byte")

    klen = len(keys[0])
    arr = np.frombuffer(b"".join(keys), dtype=np.uint8).reshape(len(keys), klen)
    out = args.cache_dir / "row_position_keys.npy"
    np.save(out, arr)
    print(f"wrote {out}  shape={arr.shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
