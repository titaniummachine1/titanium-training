#!/usr/bin/env python3
"""Convert champion labels into the same target format the head trains on.

Champion policy indices are NOT our move ids. Verified twice over (empirically,
by which indices carry ~zero mass on illegal walls, and in Claustrophobia's own
parse_move):

  pawn : champion idx = row*9 + col        ours (move id) = (8-row)*9 + col
  Hwall: champion 81  + row*8 + col        ours slot      = (7-row)*8 + col
  Vwall: champion 145 + row*8 + col

Both engines canonicalise to the side to move (board rotated 180 for player 2),
and our accumulator does the same, so the CANONICAL cell space already agrees --
what differs is only the row convention inside each index space.

Our pawn codes are DIRECTIONS, not destinations, so a champion pawn index has to
be turned into a direction relative to the mover's square, which the feature
cache supplies as pawn_me (already canonical).

Validated by agreement with the zero.ink sidecar's argmax on shared positions:
two strong teachers should agree far above chance, so a broken mapping shows up
as near-random agreement rather than passing silently.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO / "training/tools/policy_head"))
from extract_policy_labels import canonical_code  # noqa: E402

N_CODES = 136
PLANE = 81


def champ_to_abs_code(idx: int, pawn_me_canon: int) -> int | None:
    """Champion canonical index -> our CANONICAL move code.

    Both sides are already in the mover's frame, so only the row conventions
    inside each index space have to be reconciled.
    """
    if idx < 81:
        # Pawn: champion gives a destination cell; we need a direction from the
        # mover's square. Cell space is row*9+col in both, mover advancing to
        # higher rows.
        # pawn_me is a MOVE ID, not a champion cell: the engine assigns
        # `self.pawn[p] = to` where `to` is the move id, so its row is
        # 8 - pawn_me//9. Champion's row for index idx is idx//9, and the two
        # agree once that conversion is applied (both have the mover advancing
        # toward higher rows). Our direction codes are defined on this same
        # 8 - m//9 axis, so no sign flip is applied.
        mr = idx // 9 - (8 - pawn_me_canon // 9)
        dc = idx % 9 - pawn_me_canon % 9
        if mr == 0 and dc == 0:
            return None
        if mr > 0 and dc == 0:
            return 128  # N
        if mr < 0 and dc == 0:
            return 129  # S
        if mr == 0 and dc > 0:
            return 130  # E
        if mr == 0 and dc < 0:
            return 131  # W
        if mr > 0 and dc > 0:
            return 132
        if mr > 0 and dc < 0:
            return 133
        if mr < 0 and dc > 0:
            return 134
        return 135
    if idx < 145:
        slot = idx - 81
        row, col = slot // 8, slot % 8
        return (7 - row) * 8 + col
    slot = idx - 145
    row, col = slot // 8, slot % 8
    return 64 + (7 - row) * 8 + col


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", type=Path,
                    default=_REPO / "training/data/champion_labels_v1/champion_labels.jsonl")
    ap.add_argument("--cache-dir", type=Path,
                    default=_REPO / "training/data/feature_cache_h64")
    ap.add_argument("--zeroink", type=Path,
                    default=_REPO / "training/data/policy_head/policy_targets_v1.npz")
    ap.add_argument("--out", type=Path,
                    default=_REPO / "training/data/policy_head/policy_targets_champion.npz")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    # pawn_me per position key, from the feature cache (already canonical).
    row_keys = np.load(args.cache_dir / "row_position_keys.npy")
    data = np.memmap(args.cache_dir / "positions.bin", dtype=np.float32,
                     mode="r").reshape(-1, 952)
    pawn_me = np.asarray(data[:, 950]).astype(np.int64)
    key_to_row = {bytes(row_keys[i]).hex(): i for i in range(len(row_keys))}
    print(f"cache rows indexed: {len(key_to_row):,}", flush=True)

    keys, offs, codes, probs, stms = [], [0], [], [], []
    seen_bad = 0
    with args.labels.open("r", encoding="utf-8") as fh:
        for n, line in enumerate(fh):
            if args.limit and n >= args.limit:
                break
            r = json.loads(line)
            row = key_to_row.get(r["pos_key"])
            if row is None:
                continue
            pm = int(pawn_me[row])
            acc: dict[int, float] = {}
            for idx, p in zip(r["policy_idx"], r["policy_prob"]):
                c = champ_to_abs_code(int(idx), pm)
                if c is None or not (0 <= c < N_CODES):
                    seen_bad += 1
                    continue
                # champion output is already in the mover's frame, as are our
                # canonical codes, so no further mirror is applied here.
                acc[c] = acc.get(c, 0.0) + float(p)
            if not acc:
                continue
            tot = sum(acc.values())
            if tot <= 0:
                continue
            ks = sorted(acc, key=lambda k: -acc[k])
            keys.append(bytes.fromhex(r["pos_key"]))
            stms.append(int(r["stm"]))
            for k in ks:
                codes.append(k)
                probs.append(acc[k] / tot)
            offs.append(len(codes))
            if (n + 1) % 200_000 == 0:
                print(f"  {n+1:,} kept={len(keys):,}", flush=True)

    print(f"converted {len(keys):,} positions, {len(codes):,} moves, "
          f"dropped-idx {seen_bad:,}", flush=True)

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
    print(f"wrote {args.out}")

    # ---- validation: agreement with zero.ink on shared positions -----------
    z = np.load(args.zeroink)
    zk = {bytes(z["position_keys"][i]).hex(): i for i in range(len(z["position_keys"]))}
    zoff, zmc, zpr = z["offsets"], z["move_codes"], z["probs"]
    agree = total = 0
    for i, k in enumerate(keys[:200_000]):
        j = zk.get(k.hex())
        if j is None:
            continue
        s, e = zoff[j], zoff[j + 1]
        if e <= s:
            continue
        z_best = int(zmc[s + int(np.argmax(zpr[s:e]))])
        c_best = int(codes[offs[i]])  # champion codes are sorted desc
        agree += (z_best == c_best)
        total += 1
    if total:
        print(f"\nVALIDATION: champion/zero.ink top-1 agreement "
              f"{agree}/{total} = {100*agree/total:.1f}%")
        print("  (a broken index mapping would look near-random, ~4%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
