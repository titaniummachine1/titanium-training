#!/usr/bin/env python3
"""Relabel a packed-state corpus using a local PyTorch champion (.pt).

This avoids the Node/DirectML worker and the existing ONNX files. It spawns
`claustro_encode_worker.exe` to produce the exact 16x9x9 STM features and the
champion's raw/legal move mapping, then runs the champion in PyTorch (CPU/CUDA)
and writes policy targets in the same format as `policy_targets_v1.npz`.

The worker state string is: "p0,p1,w0,w1,side,hm,vm".
"""
from __future__ import annotations

import argparse
import json
import subprocess
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[3]
_ENCODE_WORKER = _REPO / "training/tools/claustro_teacher/native_runtime/claustro_encode_worker.exe"

# Champion RAW index -> engine move code, for a single position.
_DIR = {
    (1, 0): 128, (-1, 0): 129, (0, 1): 130, (0, -1): 131,
    (1, 1): 132, (1, -1): 133, (-1, 1): 134, (-1, -1): 135,
}


def raw_to_code(raw: int, from_cell: int) -> int | None:
    if raw < 81:
        dr = raw // 9 - from_cell // 9
        dc = raw % 9 - from_cell % 9
        return _DIR.get(((dr > 0) - (dr < 0), (dc > 0) - (dc < 0)))
    if raw < 145:
        return raw - 81
    if raw < 209:
        return 64 + (raw - 145)
    return None


def build_code_map(legal: list[int], legal_raw: list[int], from_cell: int) -> dict[int, int]:
    out = {}
    for idx, raw in zip(legal, legal_raw):
        c = raw_to_code(int(raw), from_cell)
        if c is not None:
            out[int(idx)] = c
    return out


def parse_packed(packed: bytes) -> tuple[int, int, int, int, int, int, int] | None:
    if len(packed) != 24 or packed[0] != 1:
        return None
    p0, p1, w0, w1, side = packed[1], packed[2], packed[3], packed[4], packed[5]
    if p0 >= 81 or p1 >= 81 or p0 == p1 or w0 > 10 or w1 > 10 or side > 1:
        return None
    hm = struct.unpack("<Q", packed[8:16])[0]
    vm = struct.unpack("<Q", packed[16:24])[0]
    return p0, p1, w0, w1, side, hm, vm


def state_str(packed: bytes) -> str | None:
    f = parse_packed(packed)
    if f is None:
        return None
    p0, p1, w0, w1, side, hm, vm = f
    return f"{p0},{p1},{w0},{w1},{side},{hm},{vm}"


def pack_to_worker_state(packed: bytes) -> str | None:
    return state_str(packed)


def run_worker_request(proc: subprocess.Popen, payload: dict) -> dict:
    proc.stdin.write(json.dumps(payload).encode() + b"\n")  # type: ignore
    proc.stdin.flush()  # type: ignore
    line = proc.stdout.readline()  # type: ignore
    return json.loads(line)


def label_position(model: torch.jit.ScriptModule, proc: subprocess.Popen, packed: bytes) -> tuple[np.ndarray, np.ndarray, float, dict[int, int]] | None:
    ss = pack_to_worker_state(packed)
    if ss is None:
        return None
    p0, p1, w0, w1, side, hm, vm = parse_packed(packed)  # type: ignore
    from_cell = p0 if side == 0 else p1
    enc = run_worker_request(proc, {"id": "0", "moves": [], "state": ss})
    if not enc.get("ok"):
        return None
    feats = np.array(enc["features"], dtype=np.float32).reshape(16, 9, 9)
    x = torch.from_numpy(feats).unsqueeze(0)
    with torch.no_grad():
        policy, value, aux = model(x)
    pol = policy[0].numpy()
    val = float(value[0, 0])
    legal = [int(i) for i in enc["legal"]]
    legal_raw = [int(i) for i in enc["legal_raw"]]
    code_map = build_code_map(legal, legal_raw, from_cell)
    codes = np.array(list(code_map.values()), dtype=np.uint8)
    # Softmax over legal canonical indices, then map to engine codes.
    legal_pol = pol[list(code_map.keys())]
    legal_pol = np.exp(legal_pol - legal_pol.max())
    legal_pol /= legal_pol.sum()
    return codes, legal_pol.astype(np.float32), val, code_map


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--champion", type=Path, required=True)
    ap.add_argument("--packed", type=Path, required=True, help="binary packed states, 24 bytes/row")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1, help="unused; kept for parity")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--encode-worker", type=Path, default=_ENCODE_WORKER)
    args = ap.parse_args()

    if not args.encode_worker.exists():
        print(f"missing encode worker: {args.encode_worker}", file=sys.stderr)
        return 1

    print(f"loading champion {args.champion}", flush=True)
    model = torch.jit.load(args.champion, map_location=args.device)
    model.eval()

    proc = subprocess.Popen(
        [str(args.encode_worker)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
    )

    data = np.fromfile(args.packed, dtype=np.uint8).reshape(-1, 24)
    n = len(data) if args.limit <= 0 else min(args.limit, len(data))

    position_keys, all_codes, all_probs, all_offsets, values = [], [], [], [0], []
    t0 = time.time()
    for i in range(n):
        r = label_position(model, proc, bytes(data[i]))
        if r is None:
            continue
        codes, probs, val, _ = r
        position_keys.append(data[i].tobytes())
        all_codes.extend(codes.tolist())
        all_probs.extend(probs.tolist())
        all_offsets.append(all_offsets[-1] + len(codes))
        values.append(val)
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{n}  {time.time()-t0:.1f}s", flush=True)

    proc.stdin.close()  # type: ignore
    proc.wait()

    np.savez(
        args.out,
        position_keys=np.array(position_keys, dtype=np.bytes_),
        move_codes=np.array(all_codes, dtype=np.uint8),
        probs=np.array(all_probs, dtype=np.float32),
        offsets=np.array(all_offsets, dtype=np.uint64),
        value=np.array(values, dtype=np.float32),
    )
    print(f"wrote {args.out}  positions={len(position_keys)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
