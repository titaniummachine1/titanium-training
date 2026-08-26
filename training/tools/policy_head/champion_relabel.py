#!/usr/bin/env python3
"""Relabel the training set with the Claustrophobia champion (policy + value).

Reads teacher_positions.packed_state (read-only) and feeds the champion via the
batch worker's `state` request path, so labels land keyed by the SAME 128-bit
position_key the feature cache uses -- no key-space bridge needed, unlike going
through games_turso move lists.

One forward pass yields BOTH heads, so this simultaneously produces policy
targets for the ordering head and value targets for a future eval retrain.

The champion's 209 policy slots are indexed in its CANONICAL frame (the board is
rotated 180 degrees when side == 1), while its moves -- and our move codes --
live in the raw board frame. Rather than infer that transform, the worker emits
`legal` (canonical indices) and `legal_raw` (the same moves, raw frame) as a
positionally-paired pair, both produced by Claustrophobia's own
`move_to_index`/`index_to_move`. The mapping is therefore READ OFF per position.

This matters more than it looks. Three successive hand-derived transforms were
each half-right, and the champion's policy is peaked enough (top move ~0.8) that
agreement statistics cannot distinguish a correct mapping from a wrong one. The
check that does discriminate is structural: our engine only ever searches legal
moves, so every move it considers MUST appear in the champion's decoded legal
set. Measured against the MCTS policy sidecar (our own legal moves, in our own
codes), that check now passes at 100.0% for both pawns and walls.

Frame conventions, each taken from an authority rather than reasoned about:
  * pawn cell: row*9 + col, row 0 = rank 1 -- ours (`DatasetState::cell_to_coords`)
    and the champion's (`state_from_fields`) are the same frame.
  * wall slot: row*8 + col, row 0 = rank 1 -- likewise the same frame; compare
    our `wall_slot_to_notation` with the champion's `parse_move`.
  * so the packed state is a STRAIGHT FIELD COPY. An earlier version row-flipped
    the wall masks on the way in while passing pawn cells through unflipped,
    which put the walls in the wrong place relative to the pawns. That barely
    dents wall legality (a slot is legal unless occupied or path-blocking) but
    wrecks pawn legality, and it showed up as exactly that: 98% walls, 74% pawns.
    Both `champion_labels_v1` and `v2` were generated through it, so their
    positions were not the positions we meant to ask about.
  * pawn code: ours is a DIRECTION (128..135), not a cell, so it depends on the
    mover's current cell. That comes from the packed state itself (`p0`/`p1` by
    side), NOT from the feature cache's pawn field, which lives in the
    engine-internal frame and is row-flipped relative to this one.

The flip survived earlier review because the check used to justify it -- that
none of our already-placed walls appear in the champion's legal list -- is true
under BOTH hypotheses, since a wall we placed is occupied in whichever frame we
placed it. It never discriminated.

FRAME OF THE EMITTED CODES -- read before training on this file.
The `codes` written here are in OUR encoding but in the RAW PACKED FRAME: they
describe the move on the board as stored. They are NOT yet in the accumulator's
side-to-move canonical frame, so THIS FILE IS NOT DIRECTLY TRAINABLE.
`pack_champion_targets.py` applies `frame.canonical_code` (mirror the stm == 0
rows) and refuses to write unless the result passes the structural check.

Doing it there rather than here keeps a relabel already in flight usable: the
transform is a pure per-row permutation of a stored field, so it can be applied
afterwards, whereas changing the emitted frame mid-run would silently mix two
frames in one file (resume skips keys that are already present).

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


def parse_packed(packed: bytes) -> tuple[int, int, int, int, int, int, int] | None:
    """24-byte canonical packed state -> (p0, p1, w0, w1, side, hmask, vmask)."""
    if len(packed) != 24 or packed[0] != 1:
        return None
    p0, p1, w0, w1, side = packed[1], packed[2], packed[3], packed[4], packed[5]
    if p0 >= 81 or p1 >= 81 or p0 == p1 or w0 > 10 or w1 > 10 or side > 1:
        return None
    hm = struct.unpack("<Q", packed[8:16])[0]
    vm = struct.unpack("<Q", packed[16:24])[0]
    return p0, p1, w0, w1, side, hm, vm


def state_str(packed: bytes) -> str | None:
    """Packed state -> the worker's `state` field. A straight field copy: our
    packed frame and the champion's are the same frame (see module docstring)."""
    f = parse_packed(packed)
    if f is None:
        return None
    p0, p1, w0, w1, side, hm, vm = f
    return f"{p0},{p1},{w0},{w1},{side},{hm},{vm}"


# Pawn direction codes, from the engine's `direction_code_from_delta`
# (engine/src/titanium/position/dataset_state.rs). Row increases NORTH.
_DIR = {
    (1, 0): 128, (-1, 0): 129, (0, 1): 130, (0, -1): 131,
    (1, 1): 132, (1, -1): 133, (-1, 1): 134, (-1, -1): 135,
}


def raw_to_code(raw: int, from_cell: int) -> int | None:
    """One champion RAW-frame move -> OUR move code.

    `raw` is the worker's raw encoding: `dest` for pawns, `81 + slot` for
    horizontal walls, `145 + slot` for vertical walls. `from_cell` is the
    mover's cell in the packed frame, which both engines share.
    """
    if raw < 81:
        dr = raw // 9 - from_cell // 9
        dc = raw % 9 - from_cell % 9
        # Jumps travel two cells; only the SIGN selects our direction code.
        return _DIR.get(((dr > 0) - (dr < 0), (dc > 0) - (dc < 0)))
    if raw < 145:
        return raw - 81
    if raw < 209:
        return 64 + (raw - 145)
    return None


def build_code_map(legal: list[int], legal_raw: list[int],
                   from_cell: int) -> dict[int, int]:
    """Champion CANONICAL policy index -> our move code, for this position.

    Read off the worker's positionally-paired (`legal`, `legal_raw`) lists, so
    the canonical->raw rotation never has to be reproduced here.
    """
    out: dict[int, int] = {}
    for idx, raw in zip(legal, legal_raw):
        c = raw_to_code(int(raw), from_cell)
        if c is not None:
            out[int(idx)] = c
    return out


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
    ap.add_argument("--threads", type=int, default=8,
                    help="ONNX intra-op threads for CPU backend")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", type=Path, default=None,
                    help="ONNX model path (default: worker's native_runtime default)")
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
    if args.offset or args.limit:
        q += f" LIMIT {args.limit} OFFSET {args.offset}"
    todo = []
    bad = 0
    for pkey, packed in con.execute(q):
        k = bytes(pkey).hex()
        if k in done:
            continue
        f = parse_packed(bytes(packed))
        if f is None:
            bad += 1
            continue
        p0, p1, w0, w1, side, hm, vm = f
        # The mover's cell drives our pawn DIRECTION codes; it comes from the
        # packed state itself, so no join against the feature cache is needed.
        todo.append((k, f"{p0},{p1},{w0},{w1},{side},{hm},{vm}",
                     p0 if side == 0 else p1))
    con.close()
    print(f"to label: {len(todo):,}  (unparseable packed: {bad:,})", flush=True)
    if not todo:
        return 0

    cmd = ["node", str(WORKER), "--backend", args.backend,
           "--device-id", str(args.device_id),
           "--model-batch", str(args.model_batch),
           "--threads", str(args.threads),
           "--encode-workers", str(args.encode_workers),
           "--policy-top", str(args.policy_top)]
    if args.model:
        cmd += ["--model", str(args.model)]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        cwd=str(_REPO), text=True, encoding="utf-8", bufsize=1,
    )
    written = rejected = 0
    t0 = time.time()
    try:
        with args.out.open("a", encoding="utf-8") as fh:
            for i in range(0, len(todo), args.batch):
                chunk = todo[i:i + args.batch]
                from_cell_of = {k: fc for k, _, fc in chunk}
                req = {"id": f"b{i}",
                       "positions": [{"id": k, "state": s} for k, s, _ in chunk]}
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
                    # Decode into OUR move codes here, so the file is directly
                    # trainable instead of needing a second pass in a different
                    # index space.
                    #
                    # The code map is also the LEGAL mask: it has one entry per
                    # legal move and nothing else. The head emits all 209 slots
                    # including moves that do not exist in this position;
                    # training the ordering net on those would spend capacity on
                    # moves movegen will never hand it, and would put their mass
                    # in the softmax denominator.
                    legal, legal_raw = r.get("legal"), r.get("legal_raw")
                    if not legal or not legal_raw:
                        rejected += 1
                        continue
                    code_of = build_code_map(legal, legal_raw,
                                             from_cell_of[r["id"]])
                    acc: dict[int, float] = {}
                    for idx, prob in zip(r["policy_idx"], r["policy_prob"]):
                        c = code_of.get(int(idx))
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
