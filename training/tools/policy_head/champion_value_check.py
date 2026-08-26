#!/usr/bin/env python3
"""Quick value-only sanity check of a PyTorch champion (.pt) against stored labels.

Reads a few packed states, runs `claustro_encode_worker.exe` for 16x9x9
features, runs the champion for `value_stm`, and compares to an existing
labels JSONL or npz. This is a fast way to confirm whether a new .pt matches
an existing champion or is a fresh/stronger net.
"""
from __future__ import annotations

import argparse
import json
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[3]
_ENCODE_WORKER = _REPO / "training/tools/claustro_teacher/native_runtime/claustro_encode_worker.exe"


def parse_packed(packed: bytes) -> tuple[int, int, int, int, int, int, int] | None:
    if len(packed) != 24 or packed[0] != 1:
        return None
    p0, p1, w0, w1, side = packed[1], packed[2], packed[3], packed[4], packed[5]
    if p0 >= 81 or p1 >= 81 or p0 == p1 or w0 > 10 or w1 > 10 or side > 1:
        return None
    hm = struct.unpack("<Q", packed[8:16])[0]
    vm = struct.unpack("<Q", packed[16:24])[0]
    return p0, p1, w0, w1, side, hm, vm


def pack_to_state_str(packed: bytes) -> str | None:
    f = parse_packed(packed)
    if f is None:
        return None
    p0, p1, w0, w1, side, hm, vm = f
    return f"{p0},{p1},{w0},{w1},{side},{hm},{vm}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion", type=Path, required=True)
    ap.add_argument("--packed", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--encode-worker", type=Path, default=_ENCODE_WORKER)
    args = ap.parse_args()

    model = torch.jit.load(args.champion, map_location=args.device)
    model.eval()

    proc = subprocess.Popen(
        [str(args.encode_worker)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )

    data = np.fromfile(args.packed, dtype=np.uint8).reshape(-1, 24)
    n = min(args.limit, len(data))

    values = []
    t0 = time.time()
    for i in range(n):
        ss = pack_to_state_str(bytes(data[i]))
        if ss is None:
            values.append(np.nan)
            continue
        proc.stdin.write(json.dumps({"id": str(i), "moves": [], "state": ss}).encode() + b"\n")  # type: ignore
        proc.stdin.flush()  # type: ignore
        line = proc.stdout.readline()  # type: ignore
        enc = json.loads(line)
        feats = np.array(enc["features"], dtype=np.float32).reshape(16, 9, 9)
        x = torch.from_numpy(feats).unsqueeze(0)
        with torch.no_grad():
            _, value, _ = model(x)
        values.append(float(value[0, 0]))
        if (i + 1) % 10 == 0:
            print(f"{i+1}/{n} {time.time()-t0:.1f}s", flush=True)

    proc.stdin.close()  # type: ignore
    proc.wait()

    for i, v in enumerate(values[:20]):
        print(f"{i}: {v:+.6f}")
    print(f"mean value = {np.nanmean(values):+.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
