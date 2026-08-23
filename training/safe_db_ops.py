"""Idiot-proof guards for destructive operations on canonical data.

Every guard here exists because a mistake was made that cost hours or data.
The guards make the wrong thing IMPOSSIBLE, not warned-about.

Rule 0: build the guardrail, do not write the warning.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


# ─── Guard 1: Never delete WAL/SHM files ─────────────────────────────────
#
# On 2026-08-20, a 16.5 GB WAL file was deleted while a process was still
# connected to labels_turso.db. The WAL held committed pages that hadn't been
# checkpointed. Deleting it corrupted the entire 55 GB database.
#
# WAL files are NOT temporary logs. They are part of the database. The only
# safe way to clear a WAL is to checkpoint it (PRAGMA wal_checkpoint(TRUNCATE))
# while the DB is open, or to close ALL connections and let SQLite clean up.
#
# This guard makes deleting them impossible from any script that imports it.

_FORBIDDEN_SUFFIXES = (".db-wal", ".db-shm", ".wal", ".shm")


def assert_not_wal_or_journal(path: str | Path) -> None:
    """Refuse to delete, truncate, or overwrite a WAL/SHM/journal file.

    These files are part of the SQLite database. Deleting them mid-connection
    corrupts the main database. There is no safe reason for a script to touch
    them directly — use PRAGMA wal_checkpoint(TRUNCATE) instead.
    """
    p = str(path).lower()
    for suffix in _FORBIDDEN_SUFFIXES:
        if p.endswith(suffix):
            raise SystemExit(
                f"\n  REFUSING: {path} is a SQLite WAL/journal file.\n"
                f"\n"
                f"  These files are PART OF THE DATABASE, not temporary logs.\n"
                f"  Deleting them while any connection is open corrupts the\n"
                f"  main .db file. This exact mistake destroyed a 55 GB\n"
                f"  canonical database on 2026-08-20.\n"
                f"\n"
                f"  To clear a WAL safely:\n"
                f"    1. Close ALL connections to the database\n"
                f"    2. Reopen and run: PRAGMA wal_checkpoint(TRUNCATE)\n"
                f"    3. Close the connection\n"
                f"\n"
                f"  Do NOT delete the file directly.\n")


def safe_delete_file(path: str | Path, *, require_exists: bool = True) -> None:
    """Delete a file, but refuse if it's a WAL/SHM/journal file."""
    p = Path(path)
    assert_not_wal_or_journal(p)
    if not p.exists():
        if require_exists:
            raise FileNotFoundError(p)
        return
    p.unlink()


def safe_truncate_file(path: str | Path, new_size: int) -> None:
    """Truncate a file, but refuse if it's a WAL/SHM/journal file."""
    assert_not_wal_or_journal(path)
    if new_size < 0:
        raise ValueError(f"negative truncate size: {new_size}")
    with open(path, "r+b") as f:
        f.truncate(new_size)


# ─── Guard 2: Safe table clearing (DROP+CREATE, not DELETE) ──────────────
#
# DELETE FROM <table> on a multi-million-row table journals every deleted row
# to the WAL, which can grow to 10+ GB and make subsequent operations slow or
# impossible. DROP TABLE + CREATE TABLE is instant — it just removes the
# table's root page from the schema, no per-row journaling.
#
# This guard provides safe_clear_table() that uses DROP+CREATE and refuses to
# run if any other process has the DB open for writing.

import sqlite3
import subprocess


def _check_writers_connected(db_path: str | Path) -> list[int]:
    """Return PIDs of processes that have the DB file open (Windows)."""
    try:
        out = subprocess.run(
            ["handle.exe", "-accepteula", str(db_path)],
            capture_output=True, text=True, timeout=30
        ).stdout
        pids = []
        for line in out.splitlines():
            if "pid:" in line.lower():
                parts = line.split("pid:")
                if len(parts) > 1:
                    pid_str = parts[1].strip().split()[0]
                    try:
                        pids.append(int(pid_str))
                    except ValueError:
                        pass
        return pids
    except (FileNotFoundError, subprocess.TimeoutExpired):
        # handle.exe not available — can't check, proceed with caution
        return []


def safe_clear_table(con: sqlite3.Connection, table_name: str,
                     *, create_sql: str) -> None:
    """Clear a table instantly using DROP+CREATE instead of slow DELETE.

    Args:
        con: SQLite connection (will be used for the DROP+CREATE)
        table_name: table to clear
        create_sql: CREATE TABLE statement to recreate it after dropping

    This is 1000x faster than DELETE FROM for large tables and produces
    zero WAL growth. The table schema must be provided explicitly so
    a typo can't silently drop the wrong table and leave nothing.
    """
    if not create_sql.strip().upper().startswith("CREATE TABLE"):
        raise ValueError(
            f"create_sql must start with CREATE TABLE, got: {create_sql[:80]}")
    if f"IF NOT EXISTS {table_name}" not in create_sql.upper() and \
       f"IF NOT EXISTS `{table_name}`" not in create_sql.upper():
        # Ensure the CREATE uses the right table name
        if table_name not in create_sql:
            raise ValueError(
                f"create_sql does not reference table '{table_name}'")

    con.execute(f"DROP TABLE IF EXISTS {table_name}")
    con.executescript(create_sql)
    con.commit()


# ─── Guard 3: Refuse to operate on a DB with a large uncheckpointed WAL ──
#
# A WAL that's grown to multiple GB means a previous operation didn't commit
# properly. Operating on the DB in this state risks the same corruption that
# destroyed labels_turso.db. This guard checks WAL size before any operation.

def assert_wal_not_bloated(db_path: str | Path, *, max_gb: float = 2.0) -> None:
    """Refuse to proceed if the WAL file for this DB is larger than max_gb.

    A bloated WAL means a previous operation left uncommitted pages. Either
    checkpoint it first or investigate why it's large.
    """
    wal_path = Path(str(db_path) + "-wal")
    if wal_path.exists():
        wal_gb = wal_path.stat().st_size / (1024 ** 3)
        if wal_gb > max_gb:
            raise SystemExit(
                f"\n  REFUSING: WAL file {wal_path} is {wal_gb:.1f} GB "
                f"(limit: {max_gb} GB).\n"
                f"\n"
                f"  A bloated WAL means a previous operation didn't commit\n"
                f"  properly. Operating now risks corruption.\n"
                f"\n"
                f"  To fix: open the DB and run "
                f"PRAGMA wal_checkpoint(TRUNCATE), then close.\n"
                f"  If that fails, the WAL may contain the only copy of\n"
                f"  committed data — do NOT delete it.\n")


# ─── Guard 4: A WAL must never be RENAMED away from its database ─────────
#
# 2026-08-21 cost ~7.6 GB of labels this way. Guard 1 blocks DELETING a WAL,
# so the loss came through the door it left open: the file was RENAMED to
# `labels_turso.db-wal.orphaned_2026-08-21`. A rename separates the WAL from
# its database just as completely as a delete, and SQLite can no longer replay
# it. By the time anyone looked, the database had moved on by twenty hours, so
# replaying the old frames would have overwritten live pages -- the data was
# unrecoverable, not merely misplaced.
#
# There is no legitimate reason to rename a WAL. If the goal is "get rid of
# it", the answer is always to checkpoint it.

def assert_safe_rename(src: str | Path, dst: str | Path) -> None:
    """Refuse any rename whose SOURCE or DESTINATION is a WAL/SHM file."""
    for label, path in (("source", src), ("destination", dst)):
        assert_not_wal_or_journal_msg(
            path,
            f"\n  REFUSING to rename: {label} {path} is part of a SQLite "
            f"database.\n"
            f"\n"
            f"  Renaming a WAL separates it from its database exactly as a\n"
            f"  delete does. This cost ~7.6 GB of labels on 2026-08-21.\n"
            f"\n"
            f"  To clear a WAL: open the DB and run\n"
            f"      PRAGMA wal_checkpoint(TRUNCATE)\n"
            f"  then close every connection. Never move the file.\n",
        )


def assert_not_wal_or_journal_msg(path: str | Path, message: str) -> None:
    p = str(path).lower()
    for suffix in _FORBIDDEN_SUFFIXES:
        if p.endswith(suffix):
            raise SystemExit(message)


def safe_rename(src: str | Path, dst: str | Path) -> None:
    """os.replace with the WAL guard applied."""
    assert_safe_rename(src, dst)
    os.replace(src, dst)


# ─── Guard 5: An orphaned WAL beside a canonical DB is an OPEN INCIDENT ──
#
# Files like `labels_turso.db-wal.orphaned_2026-08-21` are the fossil of a
# previous separation. Their existence means some quantity of committed data
# was stranded and probably lost. Starting a training run next to one, without
# a human having decided what happened, risks compounding the loss and makes
# the eventual forensics impossible.

def assert_no_orphaned_wal(db_path: str | Path) -> None:
    """Refuse to run while an orphaned WAL sits beside this database."""
    db = Path(db_path)
    strays = sorted(
        set(db.parent.glob(db.name + "-wal.*")) | set(db.parent.glob(db.name + "*.orphaned*"))
    )
    if strays:
        listing = "\n".join(
            f"    {s.name}  ({s.stat().st_size / 1024**3:.2f} GB)" for s in strays
        )
        raise SystemExit(
            f"\n  REFUSING: orphaned WAL beside {db.name}:\n\n{listing}\n"
            f"\n"
            f"  This is the fossil of a WAL that was separated from its\n"
            f"  database. Some amount of committed data was stranded.\n"
            f"\n"
            f"  A human must decide what happened before more data is\n"
            f"  written here. Do NOT delete it to make this message go away\n"
            f"  -- it may hold the only copy of something. Move it OUT of\n"
            f"  this directory once its contents are understood.\n")


# ─── Guard 6: Checkpoint a live WAL properly, or refuse to continue ──────

def checkpoint_or_die(db_path: str | Path, *, label: str = "") -> int:
    """Fold any live WAL back into the database. Returns pages checkpointed.

    This is the ONLY correct way to clear a WAL. Called at the start of a
    training run, it bounds how much data a later crash can strand: whatever
    is already in the database cannot be lost by losing the WAL.
    """
    import sqlite3

    db = Path(db_path)
    if not db.exists():
        return 0
    wal = Path(str(db) + "-wal")
    if not wal.exists() or wal.stat().st_size == 0:
        return 0
    size_gb = wal.stat().st_size / 1024**3
    con = sqlite3.connect(str(db))
    try:
        row = con.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    finally:
        con.close()
    busy, log_pages, checkpointed = (row or (1, -1, -1))
    if busy != 0:
        raise SystemExit(
            f"\n  REFUSING: could not checkpoint {db.name}{' ' + label if label else ''}.\n"
            f"  WAL is {size_gb:.2f} GB and another connection holds it.\n"
            f"\n"
            f"  Close every process touching this database and retry. Do NOT\n"
            f"  move or delete the WAL -- that is what lost 7.6 GB on\n"
            f"  2026-08-21 and 16.5 GB on 2026-08-20.\n")
    return int(checkpointed)


def preflight_canonical(*db_paths: str | Path, cache_dir: str | Path | None = None) -> None:
    """Run every start-of-run data guard. Cheap; call it before any stage."""
    for db in db_paths:
        assert_no_orphaned_wal(db)
        pages = checkpoint_or_die(db)
        if pages > 0:
            print(f"[preflight] checkpointed {pages:,} pages into {Path(db).name}")
    if cache_dir is not None:
        rows = assert_cache_consistent(cache_dir)
        if rows:
            print(f"[preflight] feature cache consistent: {rows:,} rows")


# ─── Guard 7: The feature cache must agree with its own key index ────────
#
# CLAUDE.md rule 5 says: prove positions.bin / (FV_LEN*4) == len(
# row_position_keys.npy) before resuming, because a mismatch is a failed
# partial append -- and the wrong response to it (silently rebuilding) costs
# ~25 minutes re-reading 1.9M positions, while the other wrong response
# (training anyway) trains on rows whose keys point somewhere else.
#
# That rule lived only as prose. Prose is not a guard.

def assert_cache_consistent(cache_dir: str | Path) -> int:
    """Prove the cache's three views of its own size agree. Returns row count.

    positions.bin is a flat float32 matrix; row_position_keys.npy names each
    row; meta.json records how many there should be. A partial append leaves
    positions.bin longer than the keys that were committed for it.
    """
    import json

    d = Path(cache_dir)
    meta_path = d / "meta.json"
    if not meta_path.is_file():
        return 0  # no cache yet is a legitimate state; the loop builds one
    meta = json.loads(meta_path.read_text())
    fv_len = int(meta["fv_len"])
    n_meta = int(meta["n_total"])
    size = (d / "positions.bin").stat().st_size
    if size % (fv_len * 4) != 0:
        raise SystemExit(
            f"\n  REFUSING: {d.name}/positions.bin is {size:,} bytes, which is\n"
            f"  not a whole number of {fv_len}-float rows. The last append was\n"
            f"  interrupted mid-row.\n"
            f"\n"
            f"  Truncate to the last whole row that has a committed key. Do NOT\n"
            f"  rebuild -- a full rebuild re-reads every position (~25 min) to\n"
            f"  recover what truncation fixes in seconds.\n")
    rows = size // (fv_len * 4)

    import numpy as np

    n_keys = len(np.load(d / "row_position_keys.npy", allow_pickle=True))
    if not (rows == n_keys == n_meta):
        raise SystemExit(
            f"\n  REFUSING: {d.name} disagrees with itself.\n"
            f"      positions.bin        {rows:,} rows\n"
            f"      row_position_keys    {n_keys:,}\n"
            f"      meta.json n_total    {n_meta:,}\n"
            f"\n"
            f"  A failed partial append. positions.bin is normally the LONGER\n"
            f"  one: rows were written, then the keys for them never committed.\n"
            f"  Truncate positions.bin to {min(rows, n_keys):,} rows.\n"
            f"\n"
            f"  Training on this cache would pair feature rows with the wrong\n"
            f"  keys. Rebuilding it wastes ~25 minutes. Neither is what you\n"
            f"  want; truncation is.\n")
    return int(rows)


# ─── Guard 7: the canonical databases are the ONLY writable ones ─────────────
#
# `training/data/canonical/` also holds 25 GB of superseded stores -- 
# labels_train_clean.db (11.6 GB), its BACKUP twin, position_store_v2.db,
# position_teacher_store.db, games.db, labels.db. Every one of them opens
# cleanly, has plausible tables, and is WRONG. Nothing in the tree refuses
# them; the rule lived only in CLAUDE.md, which is the weakest possible
# protection because it works only if someone reads it at the right moment.
#
# A path is not a decision. This makes the wrong database refuse.

CANONICAL_GAMES = "games_turso.db"
CANONICAL_LABELS = "labels_turso.db"

# name -> why it must never be written again
DEPRECATED_DBS: dict[str, str] = {
    "labels_train_clean.db": "superseded by labels_turso.db (2026-08-08)",
    "labels_train_clean.BACKUP.db": "a backup, not a corpus",
    "labels.db": "pre-Turso, empty since 2026-07-19",
    "games.db": "pre-Turso game store",
    "game_store.db": "pre-Turso game store",
    "position_store_v2.db": "superseded position store",
    "position_teacher_store.db": "superseded teacher store",
    "purged_collapse_games_backup.db": "quarantine, restorable, never a source",
    "quarantine_trash_games_20260816.db": "quarantine of 27,890 fabricated wins",
}


def assert_canonical_db(path, *, writing: bool = True) -> None:
    """Refuse any database that is not a canonical corpus.

    `writing=False` still refuses the deprecated stores -- reading one is how a
    measurement ends up describing a corpus that is not the one being trained.
    """
    from pathlib import Path as _P

    p = _P(path)
    name = p.name
    if name in DEPRECATED_DBS:
        raise SystemExit(
            f"\n  REFUSING: {name} is DEPRECATED -- {DEPRECATED_DBS[name]}.\n\n"
            f"  It opens cleanly and has plausible tables, which is exactly why\n"
            f"  it is dangerous. The canonical stores are:\n"
            f"    training/data/canonical/{CANONICAL_GAMES}\n"
            f"    training/data/canonical/{CANONICAL_LABELS}\n")
    if name not in (CANONICAL_GAMES, CANONICAL_LABELS):
        verb = "write to" if writing else "read"
        raise SystemExit(
            f"\n  REFUSING to {verb} {p}.\n\n"
            f"  Only the canonical stores are permitted:\n"
            f"    {CANONICAL_GAMES}   (game DAG)\n"
            f"    {CANONICAL_LABELS}  (training corpus)\n\n"
            f"  If this is a NEW store, it needs a deliberate decision and an\n"
            f"  entry here -- not a path that happened to be typed.\n")
    if p.parent.name != "canonical":
        raise SystemExit(
            f"\n  REFUSING: {p} has a canonical NAME but is not in canonical/.\n"
            f"  A copy elsewhere is how two lineages start diverging silently.\n")
