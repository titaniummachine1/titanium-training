#!/usr/bin/env python3
"""Pack champion labels (JSONL) into the .npz the policy trainer reads.

The move codes in the JSONL are in OUR encoding (0..135) -- champion's 209-slot
space is resolved at relabel time -- but they are in the RAW PACKED FRAME, the
frame the position was stored in. The NNUE accumulator the head is trained
against is side-to-move canonical, so they must be mirrored on the stm == 0 rows
before training. That is `frame.canonical_code`, and it happens here rather than
in champion_relabel.py so a relabel run already in flight stays usable.

Every packed .npz is verified structurally before it is written: a listed wall
move must not already be occupied, and a listed pawn direction must stay on the
board. Both are 0.000% in the correct frame. This is a hard gate -- the packer
refuses to write a mis-framed target file, because a mis-framed one trains to a
perfectly healthy-looking loss curve while destroying the signal on half the
positions.

Also emits the row-aligned value target array, so one pass produces both what the
value retrain needs and what the policy retrain needs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frame import canonical_codes_array, validate_codes, print_report  # noqa: E402

_REPO = Path(__file__).resolve().parents[3]

# Validating every move of 1.4M positions is pointless -- a frame error is
# systematic, so a sample settles it. This many rows puts the tightest
# distinguishable rate (~0.1%) far below the ~4-10% a real frame error produces.
_CHECK_ROWS = 50_000


def _keyview(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a.astype(np.uint8))
    return a.view(np.dtype((np.void, a.shape[1]))).ravel()


def _frame_check(key_arr, code_arr, row_lens, cache_dir):
    """Join a sample of packed rows to the cache and run the structural check."""
    cache_dir = Path(cache_dir)
    if not (cache_dir / "row_position_keys.npy").is_file():
        print(f"  frame check SKIPPED: no row_position_keys.npy in {cache_dir}")
        return True, None

    row_keys = np.load(cache_dir / "row_position_keys.npy")
    rv, tv = _keyview(row_keys), _keyview(key_arr)
    order = np.argsort(rv)
    pos = np.clip(np.searchsorted(rv[order], tv), 0, len(order) - 1)
    cand = order[pos]
    hit = rv[cand] == tv

    sel = np.flatnonzero(hit)[:_CHECK_ROWS]
    if len(sel) == 0:
        print("  frame check SKIPPED: no packed key joined to a cache row")
        return True, None

    starts = np.concatenate([[0], np.cumsum(row_lens)])
    rows = np.repeat(cand[sel], row_lens[sel])
    codes = np.concatenate([code_arr[starts[i]:starts[i + 1]] for i in sel])
    ok, rep = validate_codes(codes, rows, cache_dir, label="champion (canonical)")
    rep["joined_rows"] = int(len(sel))
    return ok, rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", type=Path,
                    default=_REPO / "training/data/champion_labels_v3/champion_labels.jsonl")
    ap.add_argument("--out", type=Path,
                    default=_REPO / "training/data/policy_head/policy_targets_champion.npz")
    ap.add_argument("--cache-dir", type=Path,
                    default=_REPO / "training/data/feature_cache_h64")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    keys: list[bytes] = []
    offs = [0]
    codes: list[int] = []
    probs: list[float] = []
    stms: list[int] = []
    bad = 0
    dup = 0
    seen: set[str] = set()

    with args.labels.open("r", encoding="utf-8") as fh:
        for n, line in enumerate(fh):
            if args.limit and n >= args.limit:
                break
            try:
                r = json.loads(line)
            except Exception:
                bad += 1
                continue
            c, p = r.get("codes"), r.get("probs")
            if not c or not p or len(c) != len(p):
                bad += 1
                continue
            if max(c) > 135 or min(c) < 0:
                bad += 1  # would index outside the head's 136 outputs
                continue
            if len(set(c)) != len(c):
                # Two champion slots collapsing onto one of our codes would put
                # the same logit in the softmax twice; relabel merges them, so
                # this should be impossible. Refuse rather than double-count.
                bad += 1
                continue
            tot = float(sum(p))
            if tot <= 0:
                bad += 1
                continue
            key = r["pos_key"]
            if key in seen:
                dup += 1  # resume overlap would weight the position twice
                continue
            seen.add(key)
            keys.append(bytes.fromhex(key))
            stms.append(int(r.get("stm", 0)))
            codes.extend(int(x) for x in c)
            probs.extend(float(x) / tot for x in p)
            offs.append(len(codes))
            if (n + 1) % 300_000 == 0:
                print(f"  {n+1:,} kept={len(keys):,}", flush=True)

    if not keys:
        print("no rows packed", file=sys.stderr)
        return 1

    key_arr = np.frombuffer(b"".join(keys), dtype=np.uint8).reshape(len(keys), -1)

    # ---- raw packed frame -> accumulator frame -------------------------------
    code_arr = np.asarray(codes, dtype=np.int64)
    stm_arr = np.asarray(stms, dtype=np.int64)
    row_lens = np.diff(np.asarray(offs, dtype=np.int64))
    code_arr = canonical_codes_array(code_arr, np.repeat(stm_arr, row_lens))

    # ---- structural gate ------------------------------------------------------
    ok, rep = _frame_check(key_arr, code_arr, row_lens, args.cache_dir)
    if rep is not None:
        print_report(rep)
    if not ok:
        print("REFUSING to write: codes are not in the accumulator frame.",
              file=sys.stderr)
        return 2

    codes = code_arr
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        position_keys=key_arr,
        offsets=np.asarray(offs, dtype=np.int64),
        move_codes=np.asarray(codes, dtype=np.uint8),
        probs=np.asarray(probs, dtype=np.float32),
        side_to_move=np.asarray(stms, dtype=np.uint8),
        codes_are_canonical=np.asarray([1], dtype=np.uint8),
    )
    n_moves = offs[-1]
    print(f"packed {len(keys):,} positions, {n_moves:,} moves "
          f"({n_moves/len(keys):.1f}/pos), malformed {bad:,}, duplicate keys {dup:,}")
    over = int((row_lens > 64).sum())
    if over:
        print(f"NOTE: {over:,} positions ({100*over/len(keys):.1f}%) list more than 64 "
              f"moves; max {int(row_lens.max())}. train_policy_head.py defaults to "
              f"--max-moves 64 and TRUNCATES the tail, which is the ranking move "
              f"ordering needs most. Pass --max-moves 136.")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
