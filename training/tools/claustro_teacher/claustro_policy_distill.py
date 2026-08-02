#!/usr/bin/env python3
"""Distill champion move-policy labels for the accumulator move-ordering head.

Reads game lines from the games DB (read-only, never written) and feeds each
distinct position through `claustro_nn_batch_worker.mjs --policy-top K`, which
softmaxes the champion's 209-wide policy head and keeps the K heaviest move
slots plus the dropped tail mass.

Why a separate driver instead of claustro_nn_collect_labels.py: that collector
writes value labels straight into the labels DB and carries the Turso/Oracle
pool machinery. Policy distillation only needs a read pass and a fresh output
file, so nothing under training/data/ is mutated -- output goes to a new
directory and every DB handle is opened mode=ro.

Resumable: each shard appends JSONL and skips pos_keys already present, so an
interrupted run continues where it stopped.

  python training/tools/claustro_teacher/claustro_policy_distill.py \
      --shards 4 --policy-top 32
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
import zlib
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
WORKER = Path(__file__).with_name("claustro_nn_batch_worker.mjs")
GAMES_DB = _REPO / "training" / "data" / "canonical" / "games_turso.db"
OUT_DIR = _REPO / "training" / "data" / "policy_labels_v1"


def ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)


def load_shard_positions(games_db: Path, shard: int, shards: int,
                         max_ply: int) -> list[tuple[str, list[str]]]:
    """All distinct positions whose pos_key hashes into this shard.

    Walks games in order and replays the move list so prefix i is the position
    after i moves -- the exact representation the encode worker expects.
    """
    con = ro(games_db)
    rows = con.execute(
        "SELECT game_id, move_num, pos_key, move_alg FROM game_moves"
        " ORDER BY game_id, move_num"
    )
    out: list[tuple[str, list[str]]] = []
    seen: set[str] = set()
    cur_game = None
    moves: list[str] = []
    for game_id, move_num, pos_key, move_alg in rows:
        if game_id != cur_game:
            cur_game, moves = game_id, []
        if move_num != len(moves):
            # Gap in the line: cannot reconstruct a faithful prefix past here.
            cur_game, moves = None, []
            continue
        key = pos_key.hex() if isinstance(pos_key, (bytes, bytearray)) else str(pos_key)
        # crc32, not hash(): str hashing is salted per process by PYTHONHASHSEED,
        # so shard assignment has to be stable across restarts and processes.
        if (len(moves) <= max_ply and key not in seen
                and zlib.crc32(key.encode()) % shards == shard):
            seen.add(key)
            out.append((key, list(moves)))
        moves.append(str(move_alg))
    con.close()
    return out


def already_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done = set()
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["pos_key"])
            except Exception:
                continue  # truncated tail from an interrupted run
    return done


def run_shard(shard: int, shards: int, args) -> int:
    out_path = OUT_DIR / f"shard_{shard:02d}.jsonl"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = already_done(out_path)
    todo = [(k, m) for k, m in
            load_shard_positions(args.games_db, shard, shards, args.max_ply)
            if k not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[shard {shard}] {len(todo):,} to score ({len(done):,} already done)",
          flush=True)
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
    started = time.time()
    try:
        with out_path.open("a", encoding="utf-8") as fh:
            for i in range(0, len(todo), args.batch):
                chunk = todo[i: i + args.batch]
                req = {"id": f"s{shard}b{i}",
                       "positions": [{"id": k, "moves": m} for k, m in chunk]}
                proc.stdin.write(json.dumps(req) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    print(f"[shard {shard}] worker died at batch {i}", flush=True)
                    break
                resp = json.loads(line)
                if not resp.get("ok"):
                    print(f"[shard {shard}] batch {i} not ok: "
                          f"{str(resp.get('error'))[:120]}", flush=True)
                    continue
                rejected += len(resp.get("rejected") or [])
                for r in resp.get("rows") or []:
                    fh.write(json.dumps({
                        "pos_key": r["id"],
                        "ply": r["ply"],
                        "stm": r["side_to_move"],
                        "value_stm": r["value_stm"],
                        "policy_idx": r["policy_idx"],
                        "policy_prob": r["policy_prob"],
                        "policy_tail": r["policy_tail"],
                    }, separators=(",", ":")) + "\n")
                    written += 1
                fh.flush()
                if (i // args.batch) % 20 == 0:
                    el = time.time() - started
                    rate = written / el if el > 0 else 0
                    eta = (len(todo) - written) / rate / 3600 if rate > 0 else 0
                    print(f"[shard {shard}] {written:,}/{len(todo):,} "
                          f"{rate:.0f} pos/s eta {eta:.1f}h rej {rejected:,}",
                          flush=True)
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.wait(timeout=30)
    print(f"[shard {shard}] DONE wrote {written:,} rejected {rejected:,} "
          f"in {(time.time()-started)/3600:.2f}h", flush=True)
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--policy-top", type=int, default=32)
    # Production sweet spot, same as claustro_control.py: 2GB FirePro M5100
    # peaks near model-batch 256 and starts hanging (887A0006) above ~384.
    ap.add_argument("--backend", choices=("cpu", "directml"), default="directml")
    ap.add_argument("--device-id", type=int, default=1)
    ap.add_argument("--model-batch", type=int, default=256)
    ap.add_argument("--encode-workers", type=int, default=2)
    ap.add_argument("--batch", type=int, default=2048,
                    help="positions per request; keep >> model-batch so the GPU "
                         "never idles waiting on the next stdin line")
    ap.add_argument("--max-ply", type=int, default=160)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--games-db", type=Path, default=GAMES_DB)
    args = ap.parse_args()
    return 0 if run_shard(args.shard, args.shards, args) >= 0 else 1


if __name__ == "__main__":
    sys.exit(main())
