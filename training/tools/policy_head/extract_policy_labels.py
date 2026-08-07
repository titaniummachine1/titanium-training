#!/usr/bin/env python3
"""Flatten the teacher policy sidecar into arrays the policy head can train on.

The sidecar (teacher_dataset_good/policies/policy-00000.{bin,idx}) holds 1.93M
sparse MCTS visit distributions, already normalised over LEGAL MOVES ONLY and
already in our own `move_code_u8` encoding -- so no 209-slot remapping is
needed, unlike distilling the champion's policy head.

Output is a ragged CSR-style layout, because move counts vary per position
(observed 3..63, mean ~22) and padding to the max would waste most of the file:

  position_keys : (N, 16)  uint8   -- joins to the feature cache's row keys
  offsets       : (N + 1,) int64   -- moves for row i are [offsets[i]:offsets[i+1]]
  move_codes    : (M,)     uint8
  probs         : (M,)     float32 -- sums to 1.0 within each row

Read-only against every input; writes one new .npz.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO / "training"))

from teacher_dataset.policy_binary import PolicyChunkReader  # noqa: E402

LABELS_DB = _REPO / "training" / "data" / "canonical" / "labels_train_clean.db"
POLICY_DIR = _REPO / "training" / "data" / "teacher_dataset_good" / "policies"
OUT = _REPO / "training" / "data" / "policy_head" / "policy_targets_v1.npz"

# The NNUE accumulator is SIDE-TO-MOVE CANONICAL: one side gets NET_MIRS/NET_MIRC
# mirrored squares, so `hidden` always shows the board from the mover's view.
# Teacher move codes are ABSOLUTE, though -- wall slots are real board squares and
# PAWN_NORTH is north on the real board.
#
# Left unfixed, a mirrored position hands the head a canonical `hidden` and asks it
# for an absolute code. `hidden` carries no signal for WHICH player is moving, so
# the head cannot separate the two cases; it learns a blend of "north" and "south"
# for identical inputs, destroying the signal on half the dataset while the loss
# curve still looks perfectly reasonable.
#
# WHICH SIDE GETS MIRRORED IS NOT THE ONE THE NAME SUGGESTS -- `eval-packed-batch`
# reports `turn` as the complement of the dataset's side_to_move, so the cache
# mirrors the stm == 0 rows. That, the measurements behind it, and the structural
# check that proves it all live in frame.py, which is the single definition.
from frame import (  # noqa: E402
    NET_MIRS,
    DIR_MIRROR as _DIR_MIRROR,
    canonical_code,
    validate_codes,
    print_report,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels-db", type=Path, default=LABELS_DB)
    ap.add_argument("--policy-dir", type=Path, default=POLICY_DIR)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--cache-dir", type=Path,
                    default=_REPO / "training/data/feature_cache_h64",
                    help="feature cache the codes are validated against")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    con = sqlite3.connect(f"file:{args.labels_db.as_posix()}?mode=ro", uri=True)
    # One row per position: a position can carry several labels pointing at the
    # same policy record, and the policy is a property of the position.
    # side_to_move comes from teacher_positions: the codes must be mirrored into
    # the mover's frame to match the accumulator (see canonical_code).
    q = ("SELECT l.position_key, l.policy_record_id, p.side_to_move"
         " FROM teacher_labels l JOIN teacher_positions p"
         "   ON p.position_key = l.position_key"
         " WHERE l.has_policy=1 AND l.policy_record_id IS NOT NULL"
         " GROUP BY l.position_key")
    if args.limit:
        q += f" LIMIT {args.limit}"
    rows = con.execute(q).fetchall()
    con.close()
    print(f"positions with policy: {len(rows):,}", flush=True)

    reader = PolicyChunkReader(args.policy_dir / "policy-00000.bin",
                              args.policy_dir / "policy-00000.idx")
    reader.open()
    n_records = reader.record_count

    keys: list[bytes] = []
    offsets = [0]
    codes: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    skipped_range = skipped_empty = 0

    stms: list[int] = []
    for i, (pkey, rid, stm) in enumerate(rows):
        if rid is None or rid < 0 or rid >= n_records:
            skipped_range += 1
            continue
        enc = reader.read(int(rid))
        if not enc.move_codes:
            skipped_empty += 1
            continue
        p = np.asarray(enc.values_u16, dtype=np.float32) / 65535.0
        s = float(p.sum())
        if s <= 0:
            skipped_empty += 1
            continue
        p /= s  # u16 quantisation leaves the stored sum a hair off 1.0
        keys.append(pkey if isinstance(pkey, (bytes, bytearray)) else bytes(pkey))
        side = int(stm or 0)
        stms.append(side)
        codes.append(np.asarray(
            [canonical_code(int(c), side) for c in enc.move_codes], dtype=np.uint8))
        probs.append(p)
        offsets.append(offsets[-1] + len(enc.move_codes))
        if (i + 1) % 200_000 == 0:
            print(f"  {i+1:,}/{len(rows):,} kept={len(keys):,}", flush=True)

    reader.close()
    if not keys:
        print("no policy rows extracted", file=sys.stderr)
        return 1

    key_arr = np.frombuffer(b"".join(keys), dtype=np.uint8).reshape(len(keys), -1)

    # Same structural gate the champion packer uses: a listed wall move must not
    # already be occupied, and a listed pawn direction must stay on the board.
    # This is what the previous inverted `canonical_code` would have failed.
    cache_dir = Path(args.cache_dir)
    if (cache_dir / "row_position_keys.npy").is_file():
        rk = np.load(cache_dir / "row_position_keys.npy")
        kv = lambda a: np.ascontiguousarray(a.astype(np.uint8)).view(
            np.dtype((np.void, a.shape[1]))).ravel()
        rv, tv = kv(rk), kv(key_arr)
        order = np.argsort(rv)
        pos = np.clip(np.searchsorted(rv[order], tv), 0, len(order) - 1)
        cand = order[pos]
        hit = rv[cand] == tv
        sel = np.flatnonzero(hit)[:50_000]
        if len(sel):
            lens = np.diff(np.asarray(offsets, dtype=np.int64))
            ok, rep = validate_codes(
                np.concatenate([codes[i] for i in sel]),
                np.repeat(cand[sel], lens[sel]), cache_dir, label="teacher (canonical)")
            print_report(rep)
            if not ok:
                print("REFUSING to write: codes are not in the accumulator frame.",
                      file=sys.stderr)
                return 2
    else:
        print(f"  frame check SKIPPED: no row_position_keys.npy in {cache_dir}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        position_keys=key_arr,
        offsets=np.asarray(offsets, dtype=np.int64),
        move_codes=np.concatenate(codes),
        probs=np.concatenate(probs),
        # Kept so the mirror can be audited/undone; codes above are ALREADY in
        # the mover's frame and need no further transform at training time.
        side_to_move=np.asarray(stms, dtype=np.uint8),
        codes_are_canonical=np.asarray([1], dtype=np.uint8),
    )
    n_moves = offsets[-1]
    print(f"wrote {args.out}")
    print(f"  positions {len(keys):,}  moves {n_moves:,}  "
          f"mean {n_moves/len(keys):.1f} moves/pos")
    print(f"  skipped: rid out of range {skipped_range:,}, empty {skipped_empty:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
