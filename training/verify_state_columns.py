"""Prove the column transcription against replayed ground truth.

Two INDEPENDENT paths must produce identical columns for the same position:

    record  ->  state_from_record(rec)          (transcribe the stored JSON)
    replay  ->  state_from_engine(board, ...)   (walk game_moves with QuoridorBoard)

If they agree ply by ply across every source, the record-space convention in
`position_state_columns` is right and the fast writer may use it. If they ever
disagree, the writer must NOT run: a wrong orientation still produces a valid
row, still trains, and is invisible forever afterwards.

This is the check `verify_record_packing.py` was meant to be. That one compares
a MIRRORED record against an ABSOLUTE replay and fails at its own default
`--games 25`, which is how the convention was found in the first place.

    py -3.12 training/verify_state_columns.py [--per-source 8]

Exits non-zero on the first mismatch, printing both column tuples.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from import_arena_games import QuoridorBoard  # noqa: E402
from position_state_columns import (  # noqa: E402
    STATE_COLUMNS, state_from_engine, state_from_record,
)

REPO = Path(__file__).resolve().parents[1]
GAMES_DB = REPO / "training" / "data" / "canonical" / "games_turso.db"
NAMES = list(STATE_COLUMNS)


def show(t: tuple) -> str:
    return "  ".join(f"{n}={v}" for n, v in zip(NAMES, t))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-source", type=int, default=8)
    ap.add_argument("--min-moves", type=int, default=20)
    args = ap.parse_args()

    if not GAMES_DB.is_file():
        print(f"missing {GAMES_DB}", file=sys.stderr)
        return 2
    con = sqlite3.connect(f"file:{GAMES_DB}?mode=ro", uri=True)
    con.execute("PRAGMA query_only = 1")

    sources = [r[0] for r in con.execute("SELECT source FROM games GROUP BY source")]
    total = skipped = 0
    print(f"{'source':<34}{'games':>6}{'compared':>10}{'agree':>8}")
    for source in sorted(sources):
        gids = [r[0] for r in con.execute(
            "SELECT game_id FROM games WHERE source=? AND move_count>=? LIMIT ?",
            (source, args.min_moves, args.per_source))]
        compared = 0
        for gid in gids:
            board = QuoridorBoard()
            for move_num, pos_key, move_alg in con.execute(
                "SELECT move_num, pos_key, move_alg FROM game_moves "
                "WHERE game_id=? ORDER BY move_num", (gid,)
            ):
                row = con.execute(
                    "SELECT position_data FROM positions WHERE pos_key=?",
                    (pos_key,)).fetchone()
                raw = row[0] if row else None
                if raw is None:
                    skipped += 1
                    board.apply_move(move_alg)
                    continue
                blob = bytes(raw) if isinstance(raw, (bytes, bytearray, memoryview)) \
                    else raw.encode("utf-8")
                if len(blob) == 24 and blob[0] == 1:
                    skipped += 1  # already packed (arena lineage), nothing to transcribe
                    board.apply_move(move_alg)
                    continue
                try:
                    rec = json.loads(blob.decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    skipped += 1
                    board.apply_move(move_alg)
                    continue
                want = state_from_engine(board.pawns, board.walls_remaining,
                                         board.hw_mask, board.vw_mask, board.turn)
                got = state_from_record(rec)
                if want != got:
                    print(f"\nMISMATCH  source={source} game={gid} ply={move_num} "
                          f"pos_key={pos_key}")
                    print(f"  replay -> columns : {show(want)}")
                    print(f"  record -> columns : {show(got)}")
                    return 1
                compared += 1
                board.apply_move(move_alg)
        total += compared
        print(f"{source:<34}{len(gids):>6}{compared:>10}{'100%' if compared else '-':>8}")

    print(f"\nOK  {total:,} positions across {len(sources)} sources transcribe "
          f"identically from record and from replay"
          + (f"  ({skipped:,} skipped: packed or no record)" if skipped else ""))
    if total == 0:
        print("REFUSING to claim success: nothing was compared", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
