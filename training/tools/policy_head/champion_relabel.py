#!/usr/bin/env python3
"""Relabel the training set with the Claustrophobia champion (policy + value).

Reads teacher_positions.packed_state (read-only) and feeds the champion via the
batch worker's `state` request path, so labels land keyed by the SAME 128-bit
position_key the feature cache uses -- no key-space bridge needed, unlike going
through games_turso move lists.

One forward pass yields BOTH heads, so this simultaneously produces policy
targets for the ordering head and value targets for a future eval retrain.

Conventions (verified against Claustrophobia's source AND empirically):
  * pawn cell: ours and champion's agree -- both row*9 + col, row 0 = rank 1.
  * wall slot: ours is (7-row)*8 + col, champion's is row*8 + col, so the slot
    index is ROW-FLIPPED. Getting this wrong silently corrupts 91% of the label
    mass (walls) while still producing well-formed output.

Writes JSONL to a NEW directory; nothing existing is modified.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import struct
import subprocess
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
WORKER = _REPO / "training/tools/claustro_teacher/claustro_nn_batch_worker.mjs"
LABELS_DB = _REPO / "training/data/canonical/labels_train_clean.db"
OUT_DIR = _REPO / "training/data/champion_labels_v1"


def flip_slots(mask: int) -> list[int]:
    """Our wall-slot bitmask -> champion slot indices (row-flipped)."""
    out = []
    for s in range(64):
        if mask >> s & 1:
            out.append((7 - s // 8) * 8 + (s % 8))
    return out


def state_str(packed: bytes) -> str | None:
    if len(packed) != 24 or packed[0] != 1:
        return None
    p0, p1, w0, w1, side = packed[1], packed[2], packed[3], packed[4], packed[5]
    if p0 >= 81 or p1 >= 81 or p0 == p1 or w0 > 10 or w1 > 10 or side > 1:
        return None
    hm = struct.unpack("<Q", packed[8:16])[0]
    vm = struct.unpack("<Q", packed[16:24])[0]
    ch = sum(1 << s for s in flip_slots(hm))
    cv = sum(1 << s for s in flip_slots(vm))
    return f"{p0},{p1},{w0},{w1},{side},{ch},{cv}"


def champ_to_code(idx: int, pawn_me: int) -> int | None:
    """Champion policy index -> OUR canonical move code.

    Wall half VERIFIED decisively: mapping our occupied slots forward under this
    row-flip puts 0/4804 already-placed walls into the champion's own legal-move
    list, while every other row/col-flip hypothesis puts 25-32% there.

    Pawn half: `pawn_me` is a MOVE ID (the engine assigns `self.pawn[p] = to`
    with `to` the move id), so its row is 8 - pawn_me//9. Champion's row for
    index idx is idx//9, and our direction codes live on that same axis.
    """
    if idx < 81:
        mr = idx // 9 - (8 - pawn_me // 9)
        dc = idx % 9 - pawn_me % 9
        if mr == 0 and dc == 0:
            return None
        if dc == 0:
            return 128 if mr > 0 else 129
        if mr == 0:
            return 130 if dc > 0 else 131
        if mr > 0:
            return 132 if dc > 0 else 133
        return 134 if dc > 0 else 135
    if idx < 145:
        s = idx - 81
        return (7 - s // 8) * 8 + (s % 8)
    if idx < 209:
        s = idx - 145
        return 64 + (7 - s // 8) * 8 + (s % 8)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels-db", type=Path, default=LABELS_DB)
    ap.add_argument("--out", type=Path, default=OUT_DIR / "champion_labels.jsonl")
    ap.add_argument("--policy-top", type=int, default=209,
                    help="209 = full distribution. The forward pass computes all "
                         "209 logits regardless, so truncating saves disk only, "
                         "never compute -- and move ORDERING needs the ranking of "
                         "the tail it should search last, not just the top mass.")
    ap.add_argument("--backend", default="directml")
    ap.add_argument("--device-id", type=int, default=1)
    ap.add_argument("--model-batch", type=int, default=256)
    ap.add_argument("--encode-workers", type=int, default=2)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cache-dir", type=Path,
                    default=_REPO / "training/data/feature_cache_h64",
                    help="supplies pawn_me, needed to decode pawn DIRECTION codes")
    args = ap.parse_args()

    import numpy as np
    row_keys = np.load(args.cache_dir / "row_position_keys.npy")
    fv = np.memmap(args.cache_dir / "positions.bin", dtype=np.float32,
                   mode="r").reshape(-1, 952)
    pawn_me_arr = np.asarray(fv[:, 950]).astype(np.int64)
    pawn_of = {bytes(row_keys[i]).hex(): int(pawn_me_arr[i])
               for i in range(len(row_keys))}
    print(f"pawn_me index: {len(pawn_of):,} positions", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        with args.out.open("r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["pos_key"])
                except Exception:
                    continue
    print(f"resume: {len(done):,} already labelled", flush=True)

    con = sqlite3.connect(f"file:{args.labels_db.as_posix()}?mode=ro", uri=True)
    q = "SELECT position_key, packed_state FROM teacher_positions"
    if args.limit:
        q += f" LIMIT {args.limit}"
    todo = []
    bad = 0
    for pkey, packed in con.execute(q):
        k = bytes(pkey).hex()
        if k in done:
            continue
        s = state_str(bytes(packed))
        if s is None:
            bad += 1
            continue
        todo.append((k, s))
    con.close()
    print(f"to label: {len(todo):,}  (unparseable packed: {bad:,})", flush=True)
    if not todo:
        return 0

    proc = subprocess.Popen(
        ["node", str(WORKER), "--backend", args.backend,
         "--device-id", str(args.device_id),
         "--model-batch", str(args.model_batch),
         "--encode-workers", str(args.encode_workers),
         "--policy-top", str(args.policy_top)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        cwd=str(_REPO), text=True, encoding="utf-8", bufsize=1,
    )
    written = rejected = 0
    t0 = time.time()
    try:
        with args.out.open("a", encoding="utf-8") as fh:
            for i in range(0, len(todo), args.batch):
                chunk = todo[i:i + args.batch]
                req = {"id": f"b{i}",
                       "positions": [{"id": k, "state": s} for k, s in chunk]}
                proc.stdin.write(json.dumps(req) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    print(f"worker died at {i}", flush=True)
                    break
                resp = json.loads(line)
                if not resp.get("ok"):
                    print(f"batch {i} not ok: {str(resp.get('error'))[:120]}", flush=True)
                    continue
                rejected += len(resp.get("rejected") or [])
                for r in resp.get("rows") or []:
                    pm = pawn_of.get(r["id"])
                    if pm is None:
                        rejected += 1
                        continue
                    # Decode into OUR canonical codes here, so the file is
                    # directly trainable instead of needing a second pass in a
                    # different index space.
                    # Restrict to LEGAL moves and renormalise over them. The head
                    # emits all 209 slots including ones that do not exist in this
                    # position; training the ordering net on those would spend
                    # capacity on moves movegen will never hand it, and would put
                    # their mass in the softmax denominator.
                    legal = r.get("legal")
                    legal_set = set(int(x) for x in legal) if legal else None
                    acc: dict[int, float] = {}
                    for idx, prob in zip(r["policy_idx"], r["policy_prob"]):
                        i = int(idx)
                        if legal_set is not None and i not in legal_set:
                            continue
                        c = champ_to_code(i, pm)
                        if c is None:
                            continue
                        acc[c] = acc.get(c, 0.0) + float(prob)
                    if not acc:
                        rejected += 1
                        continue
                    tot = sum(acc.values())
                    if tot <= 0.0:
                        # Champion put no mass on any legal move (underflow on a
                        # near-decided position). Fall back to uniform rather
                        # than dropping the row: the value target is still good,
                        # and a uniform policy is honestly "no preference".
                        acc = {k: 1.0 for k in acc}
                        tot = float(len(acc))
                    ks = sorted(acc, key=lambda k: -acc[k])
                    fh.write(json.dumps({
                        "pos_key": r["id"],
                        "stm": r["side_to_move"],
                        "value_stm": r["value_stm"],
                        "codes": ks,
                        "probs": [round(acc[k] / tot, 6) for k in ks],
                    }, separators=(",", ":")) + "\n")
                    written += 1
                fh.flush()
                el = time.time() - t0
                rate = written / el if el > 0 else 0
                eta = (len(todo) - written) / rate / 3600 if rate > 0 else 0
                print(f"  {written:,}/{len(todo):,}  {rate:.0f} pos/s  "
                      f"eta {eta:.1f}h  rejected {rejected:,}", flush=True)
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.wait(timeout=60)
    print(f"DONE wrote {written:,} rejected {rejected:,} in "
          f"{(time.time()-t0)/3600:.2f}h", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
