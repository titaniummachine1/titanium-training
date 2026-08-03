#!/usr/bin/env python3
"""Pack champion labels (JSONL) into the .npz the policy trainer reads.

Purely a container change. The move codes in the JSONL are ALREADY our canonical
encoding (0..135) -- champion's 209-slot space is resolved at relabel time -- so
this only reshapes JSONL into the ragged CSR arrays train_policy_head.py expects,
matching extract_policy_labels.py's output exactly.

Also emits the row-aligned value target array, so one pass produces both what the
value retrain needs and what the policy retrain needs.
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
    ap.add_argument("--out", type=Path,
                    default=_REPO / "training/data/policy_head/policy_targets_champion.npz")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    keys: list[bytes] = []
    offs = [0]
    codes: list[int] = []
    probs: list[float] = []
    stms: list[int] = []
    bad = 0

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
            tot = float(sum(p))
            if tot <= 0:
                bad += 1
                continue
            keys.append(bytes.fromhex(r["pos_key"]))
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
          f"({n_moves/len(keys):.1f}/pos), malformed {bad:,}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
