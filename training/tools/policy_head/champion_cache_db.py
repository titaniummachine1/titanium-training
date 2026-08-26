#!/usr/bin/env python3
"""Create a temporary teacher_positions SQLite DB from a local feature cache.

This lets `champion_relabel.py` relabel any cache the engine has already
featurized, without needing the canonical labels_turso.db or a network
connection. The position keys are taken directly from the cache so downstream
joins succeed.
"""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    packed = np.fromfile(args.cache_dir / "row_packed_states.bin", dtype=np.uint8).reshape(-1, 24)
    keys = np.load(args.cache_dir / "row_position_keys.npy")

    args.out.unlink(missing_ok=True)
    con = sqlite3.connect(args.out)
    con.execute("CREATE TABLE teacher_positions (position_key BLOB, packed_state BLOB)")
    con.execute("CREATE INDEX pk ON teacher_positions(position_key)")

    n = len(packed) if args.limit <= 0 else min(args.limit, len(packed))
    for i in range(n):
        con.execute("INSERT INTO teacher_positions VALUES (?, ?)", (bytes(keys[i]), bytes(packed[i])))
    con.commit()
    con.close()
    print(f"wrote {n:,} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
