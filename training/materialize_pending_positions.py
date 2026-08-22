"""Materialize the `cache_pending_positions` backlog into `positions`.

WHY THIS EXISTS
---------------
`overnight_selfplay_discounted_outcome` is 2,275,818 value-discounted real game
outcomes — **2.2% extreme targets, std 0.3996** — against the outcome-only
cache's 99.9% extreme. It is the only graded training signal in this corpus
that carries no model opinion, and **76.5% of it has never reached the
trainer**, because its positions were never written to `positions` and the
cache builder's INNER JOIN drops them without a word.

That is almost certainly why value-discount looked like a dead end, and a
strong candidate for why training makes the champion ~95 Elo worse.

WHAT IT WRITES, AND WHY BOTH
----------------------------
Each row gets a 24-byte packed state AND a 952-float feature vector, because
`build_cache_from_labels_db.py` has no featurization path from a packed record:

    if fv is None and packed is None:
        fv = record_to_fv(rec, target)
    if fv is None:
        failed += 1; return

A packed record with no stored `feature_vec` fails EVERY row. `fv[0]` is the
per-cycle target and is stored as 0.0, matching the builder's own convention.

WHERE THE PACKED BYTES COME FROM — AND WHY NOT THE RECORD
---------------------------------------------------------
Not from the stored JSON record. That record mixes conventions in two ways that
are invisible when you get them wrong (see `verify_record_packing.py`):
`turn` is engine-space while `pawn0`/`pawn1` are dataset-space, and the record
is MIRRORED relative to the engine board (`67 = 80-13`). A mis-packed record is
still a valid 24 bytes, still decodes, still looks like a legal game — and the
net just learns from the wrong side. There is no failure you could see later.

So the packed bytes come from REPLAY: `game_moves.move_alg` walked through
`QuoridorBoard`, the same packer the arena importer already uses. Measured:
100% of the pending keys are reachable this way. Replay has a visible failure
mode (a game whose plies are not contiguous is refused, not guessed).

Resumable: rows already in `positions` are skipped, so an interrupted run
continues. Proves its own work: refuses to report success having written
nothing, and reports exactly what it could not cover.

    py -3.12 training/materialize_pending_positions.py [--limit N] [--workers N]

Requires TRAINING_PREP_ONLY=0.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_feature_cache import FV_LEN, record_to_fv  # noqa: E402
from import_arena_games import QuoridorBoard  # noqa: E402
from no_json_in_the_data_path import packed_position_blob  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CANON = REPO / "training" / "data" / "canonical"
GAMES_DB = CANON / "games_turso.db"
LABELS_DB = CANON / "labels_turso.db"

BATCH = 4000


def _ro(path: Path) -> str:
    return f"file:{path}?mode=ro"


def featurize_one(payload: str | bytes):
    """Worker: JSON record -> feature vector bytes, or None.

    `fv[0]` is the per-cycle target and is zeroed, exactly as the cache builder
    stores it during backfill.
    """
    try:
        rec = json.loads(payload)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    fv = record_to_fv(rec, 0.0)
    if fv is None:
        return None
    arr = np.asarray(fv, dtype=np.float32).copy()
    if arr.size != FV_LEN:
        return None
    arr[0] = 0.0
    return arr.tobytes()


def replayed_packed(wanted: set[str], log=print):
    """Yield (pos_key, packed24, stm) for wanted keys, sourced from replay.

    A game whose plies are not contiguous from 0 cannot be replayed correctly,
    so it is REFUSED rather than replayed from the wrong state — a wrong board
    would produce plausible bytes for the wrong position.
    """
    con = sqlite3.connect(_ro(GAMES_DB), uri=True)
    con.execute("PRAGMA query_only = 1")
    cur = con.execute(
        "SELECT game_id, move_num, pos_key, move_alg FROM game_moves "
        "ORDER BY game_id, move_num"
    )
    seen: set[str] = set()
    board = None
    cur_game = None
    expect = 0
    broken_games = 0
    skipping = False

    for game_id, move_num, pos_key, move_alg in cur:
        if game_id != cur_game:
            cur_game, board, expect, skipping = game_id, QuoridorBoard(), 0, False
        if skipping:
            continue
        if move_num != expect:
            broken_games += 1
            skipping = True
            continue
        expect += 1
        if pos_key in wanted and pos_key not in seen:
            packed = board.pack_state()
            seen.add(pos_key)
            yield pos_key, packed, packed[5]
        board.apply_move(move_alg)

    if broken_games:
        log(f"  REFUSED {broken_games:,} games with non-contiguous plies "
            f"(replay would have been from the wrong board)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="stop after N rows (0 = all)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--dry-run", action="store_true",
                    help="resolve and featurize but write nothing")
    args = ap.parse_args()

    if os.environ.get("TRAINING_PREP_ONLY", "1") != "0":
        print("REFUSED: set TRAINING_PREP_ONLY=0 to do real work.", file=sys.stderr)
        return 2
    for p in (GAMES_DB, LABELS_DB):
        if not p.is_file():
            print(f"missing canonical db: {p}", file=sys.stderr)
            return 2

    t0 = time.time()

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    labels = sqlite3.connect(LABELS_DB)
    labels.execute("PRAGMA journal_mode = WAL")
    labels.execute("PRAGMA synchronous = NORMAL")

    pending = {r[0] for r in labels.execute("SELECT pos_key FROM cache_pending_positions")}
    log(f"pending keys: {len(pending):,}")
    if not pending:
        log("nothing to do")
        return 0

    have = {r[0] for r in labels.execute(
        "SELECT pos_key FROM positions WHERE position_data IS NOT NULL")}
    todo = pending - have
    log(f"already materialized: {len(pending) - len(todo):,}   to write: {len(todo):,}")
    if not todo:
        log("every pending key already has a positions row")
        return 0

    games = sqlite3.connect(_ro(GAMES_DB), uri=True)

    written = 0
    no_record = 0
    unfeaturizable = 0
    batch: list[tuple[str, bytes, int]] = []
    pool = Pool(args.workers)
    log(f"featurizing with {args.workers} workers")

    def flush(batch):
        nonlocal written, no_record, unfeaturizable
        if not batch:
            return
        keys = [k for k, _p, _s in batch]
        qs = ",".join("?" * len(keys))
        recs = dict(games.execute(
            f"SELECT pos_key, position_data FROM positions WHERE pos_key IN ({qs})",
            keys))
        payloads, meta = [], []
        for key, packed, stm in batch:
            raw = recs.get(key)
            if raw is None:
                no_record += 1
                continue
            payloads.append(bytes(raw) if isinstance(raw, (bytes, bytearray)) else raw)
            meta.append((key, packed, stm))
        if not payloads:
            return
        rows = []
        for (key, packed, stm), fv in zip(meta, pool.map(featurize_one, payloads, 64)):
            if fv is None:
                unfeaturizable += 1
                continue
            # Hard rule 1: refuses if this is ever not a packed record.
            rows.append((key, packed_position_blob(packed), int(stm), fv))
        if args.dry_run or not rows:
            written += len(rows)
            return
        labels.executemany(
            "INSERT OR IGNORE INTO positions(pos_key,position_data,side_to_move,feature_vec) "
            "VALUES (?,?,?,?)", rows)
        labels.executemany(
            "DELETE FROM cache_pending_positions WHERE pos_key = ?",
            [(r[0],) for r in rows])
        labels.commit()
        written += len(rows)

    try:
        for key, packed, stm in replayed_packed(todo, log=log):
            batch.append((key, packed, stm))
            if len(batch) >= BATCH:
                flush(batch)
                batch = []
                if written and written % 40_000 < BATCH:
                    rate = written / max(1e-9, time.time() - t0)
                    left = (len(todo) - written) / max(1e-9, rate)
                    log(f"  {written:,}/{len(todo):,}  {rate:,.0f}/s  "
                        f"ETA {left/60:.0f} min")
                if args.limit and written >= args.limit:
                    break
        flush(batch)
    finally:
        pool.close()
        pool.join()

    remaining = labels.execute("SELECT COUNT(*) FROM cache_pending_positions").fetchone()[0]
    elapsed = time.time() - t0
    log(f"written {written:,} in {elapsed/60:.1f} min "
        f"({written/max(1e-9,elapsed):,.0f}/s)")
    log(f"  no record in games db : {no_record:,}")
    log(f"  unfeaturizable        : {unfeaturizable:,}")
    log(f"  pending remaining     : {remaining:,}")

    # Prove it did something. Every component in this project that ate months
    # returned success having done nothing.
    if written == 0:
        print("FAILED: wrote 0 rows while work remained", file=sys.stderr)
        return 1
    if not args.dry_run and not args.limit and remaining >= len(pending):
        print(f"FAILED: pending did not shrink ({len(pending):,} -> {remaining:,})",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
