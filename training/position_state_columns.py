"""The board state as TYPED COLUMNS, which is what a Turso/sqlite table is for.

WHY THIS EXISTS
---------------
`positions.position_data` is a JSON blob, and that single fact produced a whole
class of bug that cost this session hours. Because the state is opaque, every
reader has to *decide* what convention the bytes are in, and two readers decided
differently without ever comparing:

    replay  (`QuoridorBoard.pack_state`)   engine space, absolute
    record  (`verify_record_packing.pack_record`)  vertically MIRRORED

They disagree on 100% of odd plies and on every position with an asymmetric
wall, across all 17 sources. `verify_record_packing.py` fails at its own default
`--games 25`, so the "prove the packing" claim never held.

A column has no convention to guess. `p0_cell` is p0's cell; there is one side,
so there are no two sides to compare. That is the actual fix, and it is also
hard rule 1 applied properly: the data belongs IN the table, not in a blob the
table cannot see into.

THE ONE CONVENTION, STATED ONCE
-------------------------------
Columns are in RECORD space, because that is the space `record_to_fv` consumes
and therefore the space all 1,666,935 existing feature vectors — and the net
itself — are already in. Record space is the engine board flipped vertically:

    cell slot:  row -> 8 - row, column unchanged   (cell 4 <-> 76)
    wall slot:  row -> 7 - row, column unchanged   (8x8 grid)
    players are NOT swapped, so `turn` is the engine's turn either way

`side_to_move` in the corpus equals `rec['turn']` in 100% of 4,000 sampled rows,
so `turn` and `side_to_move` agree by construction.

That relationship is not documentation — `verify_state_columns.py` asserts it
against replayed ground truth, and the writer refuses when it does not hold.
"""
from __future__ import annotations

import sqlite3

STATE_SCHEMA = 1

# Column name -> SQLite type. Added with ALTER TABLE ADD COLUMN, which is
# metadata-only in SQLite and therefore instant even on a 22 GB table.
STATE_COLUMNS: dict[str, str] = {
    "p0_cell": "INTEGER",      # 0..80, record space
    "p1_cell": "INTEGER",      # 0..80, record space
    "p0_walls": "INTEGER",     # 0..10 in hand
    "p1_walls": "INTEGER",     # 0..10 in hand
    "turn": "INTEGER",         # 0 = p0 to move (== side_to_move)
    "hw_mask": "INTEGER",      # u64 horizontal wall slots, stored signed
    "vw_mask": "INTEGER",      # u64 vertical wall slots, stored signed
    "state_schema": "INTEGER",
}

BOARD = 9
WALL = 8


def vflip_cell(cell: int) -> int:
    """Engine cell -> record cell (and back; it is an involution)."""
    return (BOARD - 1 - cell // BOARD) * BOARD + cell % BOARD


def vflip_wall_mask(mask: int) -> int:
    """Engine 8x8 wall-slot mask -> record mask (an involution)."""
    out = 0
    for slot in range(WALL * WALL):
        if mask >> slot & 1:
            out |= 1 << ((WALL - 1 - slot // WALL) * WALL + slot % WALL)
    return out


def _u64_to_signed(value: int) -> int:
    """SQLite INTEGER is signed 64-bit; a full u64 mask must be reinterpreted."""
    return value - (1 << 64) if value >= (1 << 63) else value


def signed_to_u64(value: int) -> int:
    return value + (1 << 64) if value < 0 else value


def state_from_record(rec: dict) -> tuple[int, int, int, int, int, int, int, int]:
    """Decompose a stored JSON record into columns. Lossless transcription.

    This READS the JSON that is already in the database — which hard rule 1
    permits at the boundary — in order to stop storing it. It never writes any.
    """
    hw = rec["hw"]
    vw = rec["vw"]
    if len(hw) != WALL * WALL or len(vw) != WALL * WALL:
        raise ValueError(f"wall arrays are {len(hw)}/{len(vw)}, expected 64")
    hw_mask = sum(1 << i for i, b in enumerate(hw) if b)
    vw_mask = sum(1 << i for i, b in enumerate(vw) if b)
    return (
        int(rec["pawn0"]), int(rec["pawn1"]),
        int(rec["wl0"]), int(rec["wl1"]),
        int(rec["turn"]),
        _u64_to_signed(hw_mask), _u64_to_signed(vw_mask),
        STATE_SCHEMA,
    )


def state_from_engine(pawns, walls_remaining, hw_mask, vw_mask, turn):
    """Independent path: engine-space replay -> the same columns.

    Used by the verifier to prove the record transcription, and available to any
    writer that has a replayed board rather than a stored record.
    """
    return (
        vflip_cell(int(pawns[0])), vflip_cell(int(pawns[1])),
        int(walls_remaining[0]), int(walls_remaining[1]),
        int(turn),
        _u64_to_signed(vflip_wall_mask(hw_mask)),
        _u64_to_signed(vflip_wall_mask(vw_mask)),
        STATE_SCHEMA,
    )


def ensure_columns(con: sqlite3.Connection, table: str = "positions") -> list[str]:
    """Add any missing state column. Returns the names actually added."""
    have = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
    added = []
    for name, sqltype in STATE_COLUMNS.items():
        if name not in have:
            con.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sqltype}")
            added.append(name)
    if added:
        con.commit()
    return added


def phase_walls(row: tuple) -> tuple[float, float]:
    """(p0_walls, p1_walls) for `game_phase_from_walls`, from a column row."""
    return float(row[2]), float(row[3])
