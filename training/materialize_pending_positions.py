"""Materialize the `cache_pending_positions` backlog into `positions` COLUMNS.

WHY THIS EXISTS
---------------
`overnight_selfplay_discounted_outcome` is 2,275,818 value-discounted real game
outcomes -- 2.2% extreme targets, std 0.3996 -- against the outcome-only
cache's 99.9% extreme. It is the only graded training signal in this corpus
carrying no model opinion, and 76.5% of it has never reached the trainer,
because its positions were never written to `positions` and the cache builder's
INNER JOIN drops them without a word. Measured 2026-08-23: 1,746,891 pending
keys, 1,740,014 with no positions row.

WHY COLUMNS, NOT A BLOB
-----------------------
The first draft of this script wrote a 24-byte packed blob, and that choice
cost hours, because "packed" does not name a convention. Two writers in this
repo pack the same position differently:

    QuoridorBoard.pack_state()   engine space, absolute
    pack_record()                record space, vertically MIRRORED

They disagree on 100% of odd plies and on every asymmetric wall, across all 17
sources. Neither is wrong; nobody had compared them. A blob forces every future
reader to guess, and a wrong guess is invisible forever after.

So the state goes in TYPED COLUMNS -- which is what a Turso/sqlite table is for,
and what hard rule 1 asks for. `p0_cell` is p0's cell. There is one side, so
there are no two sides to disagree. `position_state_columns.py` states the
convention once; `verify_state_columns.py` PROVES it by transcribing the same
positions along two independent paths (stored record vs replayed board) and
asserting they are identical. Measured: 7,118 positions, all 17 sources, 100%.

This script runs that proof as a PRECONDITION, every time. It does not trust a
note, including this one.

    py -3.12 training/materialize_pending_positions.py [--limit N] [--workers N]

Requires TRAINING_PREP_ONLY=0. Resumable, and it proves its own work.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_feature_cache import FV_LEN, record_to_fv  # noqa: E402
from import_arena_games import eval_packed_batch  # noqa: E402
from position_state_columns import (  # noqa: E402
    STATE_COLUMNS, ensure_columns, state_from_record,
)

REPO = Path(__file__).resolve().parents[1]
CANON = REPO / "training" / "data" / "canonical"
GAMES_DB = CANON / "games_turso.db"
LABELS_DB = CANON / "labels_turso.db"

# Refuse anything that is not a canonical corpus. canonical/ also holds 25 GB of
# superseded stores that open cleanly and are WRONG; the rule used to live only
# in CLAUDE.md, which protects nothing at the moment a path is typed.
from safe_db_ops import assert_canonical_db  # noqa: E402
assert_canonical_db(GAMES_DB, writing=False)
assert_canonical_db(LABELS_DB)

# Each engine call is a PROCESS SPAWN (eval-packed-batch), and the engine loads
# its net on every start. At 250 positions per chunk the backlog needed 2,656
# spawns and startup dominated: 8 workers ran at 149/s, barely above 6 workers
# at 151/s. Bigger batches amortise the startup over more positions.
BATCH = 24000
COLS = list(STATE_COLUMNS)
TURN_IDX = COLS.index("turn")


def featurize_one(payload: bytes):
    """Worker: stored record -> (columns, feature-vector bytes), or None.

    `fv[0]` is the per-cycle target and is zeroed, exactly as the cache builder
    stores it during backfill. Reading the JSON that is ALREADY in the database
    is what hard rule 1 permits at the boundary; the point of this script is to
    stop storing it.
    """
    try:
        rec = json.loads(payload.decode("utf-8"))
        cols = state_from_record(rec)
    except (json.JSONDecodeError, UnicodeDecodeError, KeyError, ValueError, TypeError):
        return None
    fv = record_to_fv(rec, 0.0)
    if fv is None:
        return None
    arr = np.asarray(fv, dtype=np.float32).copy()
    if arr.size != FV_LEN:
        return None
    arr[0] = 0.0
    return cols, arr.tobytes()


def featurize_packed(chunk):
    """Worker: [(key, 24-byte packed)] -> [(key, columns, fv bytes)].

    A packed record carries the BOARD but none of the engine-computed feature
    fields (`d0_field`, `route_p0_field`, the CAT planes, ...), so unlike a JSON
    record it cannot be featurized in Python at all. Phase 12.3 recorded this as
    a constraint and it silently ate an entire materialization run: `featurize_one`
    only parses JSON, so all 699,985 Claustrophobia arena positions came back
    "unusable" in ten seconds -- too fast to have tried, which is what gave it
    away.

    The engine is the only thing that can produce those fields, so it produces
    them: `eval-packed-batch` in, one JSON record per line out. That JSON is
    read and immediately discarded into columns and a float32 blob -- the
    boundary read hard rule 1 permits, never a stored one.
    """
    engine, items = chunk
    if not items:
        return []
    # One core per engine. This function runs in a pool of N workers, each
    # spawning its own engine, so the engine must NOT also fan out to 8 rayon
    # threads -- that is N*8 threads on N cores. Measured: 6 workers 151/s vs
    # 8 workers 149/s before this, i.e. more workers made it slower.
    os.environ["TITANIUM_EVAL_THREADS"] = "1"
    payload = [(i, packed) for i, (_k, packed) in enumerate(items)]
    try:
        records = eval_packed_batch(payload, Path(engine))
    except Exception:
        return []
    out = []
    for (key, _packed), rec in zip(items, records):
        try:
            cols = state_from_record(rec)
        except (KeyError, ValueError, TypeError):
            continue
        fv = record_to_fv(rec, 0.0)
        if fv is None:
            continue
        arr = np.asarray(fv, dtype=np.float32).copy()
        if arr.size != FV_LEN:
            continue
        arr[0] = 0.0
        out.append((key, cols, arr.tobytes()))
    return out


def prove_convention(log) -> bool:
    """Run the two-path column proof before writing anything.

    Rule 0: the guard runs every time, not once by hand. If the record-space
    convention ever stops holding, this refuses instead of silently writing
    1.7M rows in the wrong orientation.
    """
    proof = Path(__file__).resolve().parent / "verify_state_columns.py"
    res = subprocess.run(
        [sys.executable, str(proof), "--per-source", "3"],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    lines = (res.stdout or "").strip().splitlines()
    log(f"convention proof: {lines[-1] if lines else (res.stderr or '').strip()}")
    return res.returncode == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="stop after N rows (0 = all)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--dry-run", action="store_true",
                    help="resolve and featurize but write nothing")
    ap.add_argument("--engine", type=Path,
                    default=Path(os.environ.get(
                        "TITANIUM_ENGINE_BIN",
                        REPO / "engines" / "pinned" / "titanium-v19.8.7.exe")),
                    help="engine used to featurize PACKED records, which carry "
                         "the board but none of the engine-computed feature "
                         "fields and so cannot be featurized in Python at all")
    args = ap.parse_args()

    if os.environ.get("TRAINING_PREP_ONLY", "1") != "0":
        print("REFUSED: set TRAINING_PREP_ONLY=0 to do real work.", file=sys.stderr)
        return 2
    for path in (GAMES_DB, LABELS_DB):
        if not path.is_file():
            print(f"missing canonical db: {path}", file=sys.stderr)
            return 2

    t0 = time.time()

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    if not prove_convention(log):
        print("REFUSED: the record->columns convention no longer holds. Writing "
              "now would store 1.7M rows in an unknown orientation, which is "
              "invisible afterwards. Fix position_state_columns.py first.",
              file=sys.stderr)
        return 1

    labels = sqlite3.connect(LABELS_DB)
    labels.execute("PRAGMA journal_mode = WAL")
    labels.execute("PRAGMA synchronous = NORMAL")
    added = ensure_columns(labels)
    if added:
        log(f"added state columns: {', '.join(added)}")

    total_pending = labels.execute(
        "SELECT COUNT(*) FROM cache_pending_positions").fetchone()[0]
    log(f"pending keys: {total_pending:,}")
    if not total_pending:
        log("nothing to do")
        return 0

    # The resume scan, indexed. The first draft read every pos_key in a 22 GB
    # `positions` into a Python set; that did not finish in 12 minutes. Driving
    # the 1.7M pending keys through the primary-key index instead: 16.5 s.
    mark = time.time()
    todo = [r[0] for r in labels.execute("""
        SELECT c.pos_key FROM cache_pending_positions c
        LEFT JOIN positions p ON p.pos_key = c.pos_key
        WHERE p.pos_key IS NULL OR p.p0_cell IS NULL
    """)]
    log(f"to write: {len(todo):,}  (already done "
        f"{total_pending - len(todo):,})  [{time.time() - mark:.0f}s]")
    if not todo:
        log("every pending key already has state columns")
        return 0

    games = sqlite3.connect(f"file:{GAMES_DB}?mode=ro", uri=True)
    games.execute("PRAGMA query_only = 1")

    written = no_record = unusable = 0
    pool = Pool(args.workers)
    log(f"featurizing with {args.workers} workers")

    set_cols = ", ".join(f"{c}=excluded.{c}" for c in COLS)
    placeholders = ",".join("?" * len(COLS))
    upsert = (
        f"INSERT INTO positions(pos_key, side_to_move, feature_vec, "
        f"{', '.join(COLS)}) VALUES (?,?,?,{placeholders}) "
        f"ON CONFLICT(pos_key) DO UPDATE SET "
        f"side_to_move=excluded.side_to_move, feature_vec=excluded.feature_vec, "
        f"{set_cols}"
    )

    try:
        for start in range(0, len(todo), BATCH):
            keys = todo[start:start + BATCH]
            # Trim to what --limit still allows BEFORE writing. The check used
            # to sit after the batch committed, so raising BATCH from 4,000 to
            # 24,000 for throughput silently turned `--limit 100` into 24,000
            # rows written to the production labels DB.
            if args.limit:
                room = args.limit - written
                if room <= 0:
                    break
                keys = keys[:room]
            qs = ",".join("?" * len(keys))
            recs = dict(games.execute(
                f"SELECT pos_key, position_data FROM positions "
                f"WHERE pos_key IN ({qs})", keys))
            # Two kinds of stored record, and they need different paths.
            # A JSON record carries the engine-computed feature fields and can
            # be featurized in Python. A 24-byte PACKED record carries only the
            # board, so ONLY the engine can produce its features -- Phase 12.3
            # recorded this and it still cost a whole run: featurize_one parses
            # JSON only, so 699,985 packed Claustrophobia arena positions came
            # back "unusable" in ten seconds, far too fast to have tried.
            payloads, order = [], []
            packed_items: list[tuple[str, bytes]] = []
            for key in keys:
                raw = recs.get(key)
                if raw is None:
                    no_record += 1
                    continue
                blob = (bytes(raw) if isinstance(raw, (bytes, bytearray, memoryview))
                        else str(raw).encode("utf-8"))
                if len(blob) == 24 and blob[0] == 1:
                    packed_items.append((key, blob))
                else:
                    payloads.append(blob)
                    order.append(key)
            rows = []
            if packed_items:
                # MEASURED, because the obvious design is slower here.
                #
                # `run_eval_packed_batch` fans out over Rayon internally, so
                # "one engine with 8 rayon threads, one big batch" looks
                # correct. On this box it is not:
                #
                #     8 processes x 1 rayon thread, 3000/chunk  ->  166/s
                #     1 process  x 8 rayon threads, 24000 batch ->  120/s
                #
                # The engine reads a whole batch, computes ALL of it, then
                # prints. With one process, python idles through the compute and
                # the engine idles through the JSON parse. With eight, those
                # overlap. Do not "fix" this back without re-measuring.
                CH = 3000
                chunks = [(str(args.engine), packed_items[i:i + CH])
                          for i in range(0, len(packed_items), CH)]
                produced = 0
                for got in pool.map(featurize_packed, chunks):
                    produced += len(got)
                    for key, cols, fv in got:
                        rows.append((key, cols[TURN_IDX], fv, *cols))
                # Anything the engine did not return a usable record for is
                # counted, not lost. Silence here is what let a whole run report
                # "unusable 699,985" without anyone knowing which path failed.
                unusable += len(packed_items) - produced
            for key, out in zip(order, pool.map(featurize_one, payloads, 64)):
                if out is None:
                    unusable += 1
                    continue
                cols, fv = out
                # side_to_move equals `turn` in 100% of 4,000 sampled corpus
                # rows, so the two agree by construction rather than by luck.
                rows.append((key, cols[TURN_IDX], fv, *cols))
            if rows and not args.dry_run:
                labels.executemany(upsert, rows)
                # DO NOT drain cache_pending_positions here. That queue belongs
                # to build_cache_from_labels_db, which deletes a key only once
                # the row is actually appended to positions.bin. The first
                # version of this script drained it on write, which gave every
                # materialized position a row, a feature vector, and NO PATH
                # INTO THE CACHE -- materialized and then silently never
                # trained on, which is the exact failure this whole lead is
                # about. 168,000 rows went that way before it was caught.
                labels.commit()
            written += len(rows)
            if written and (start // BATCH) % 10 == 0:
                rate = written / max(1e-9, time.time() - t0)
                left = (len(todo) - written) / max(1e-9, rate)
                log(f"  {written:,}/{len(todo):,}  {rate:,.0f}/s  "
                    f"ETA {left / 60:.0f} min")
            if args.limit and written >= args.limit:
                break
    finally:
        pool.close()
        pool.join()

    remaining = labels.execute(
        "SELECT COUNT(*) FROM cache_pending_positions").fetchone()[0]
    elapsed = time.time() - t0
    log(f"written {written:,} in {elapsed / 60:.1f} min "
        f"({written / max(1e-9, elapsed):,.0f}/s)")
    log(f"  no record in games db : {no_record:,}")
    log(f"  unusable record       : {unusable:,}")
    log(f"  pending remaining     : {remaining:,}")

    # Prove it did something. Every component in this project that ate months
    # returned success having done nothing.
    if written == 0:
        print("FAILED: wrote 0 rows while work remained", file=sys.stderr)
        return 1
    # ...and prove it did NOT do the one thing it must never do. The pending
    # queue is the cache builder's, and a key removed from it before the row
    # reaches positions.bin is a position that is materialized and then never
    # trained on -- invisible, because every count downstream still looks fine.
    if not args.dry_run and remaining != total_pending:
        print(f"FAILED: the pending queue changed ({total_pending:,} -> "
              f"{remaining:,}). This script must only ADD positions rows; "
              f"draining cache_pending_positions is build_cache_from_labels_db's "
              f"job and it does it when the row is appended to the cache.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
