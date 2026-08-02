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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels-db", type=Path, default=LABELS_DB)
    ap.add_argument("--out", type=Path, default=OUT_DIR / "champion_labels.jsonl")
    ap.add_argument("--policy-top", type=int, default=32)
    ap.add_argument("--backend", default="directml")
    ap.add_argument("--device-id", type=int, default=1)
    ap.add_argument("--model-batch", type=int, default=256)
    ap.add_argument("--encode-workers", type=int, default=2)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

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
                    fh.write(json.dumps({
                        "pos_key": r["id"],
                        "stm": r["side_to_move"],
                        "value_stm": r["value_stm"],
                        "policy_idx": r["policy_idx"],
                        "policy_prob": r["policy_prob"],
                        "policy_tail": r["policy_tail"],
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
