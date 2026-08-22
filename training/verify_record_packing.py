"""Prove that packing a stored position record reproduces the canonical bytes.

The 24-byte layout swaps player indices (`dataset player0 = engine pawn[1]`),
and the JSON records in `games_turso.db` use their own convention which is NOT
obvious from reading them: a start position stores `pawn0=76`, while the engine
starts `pawn[0]=4`. Getting that backwards would silently mis-pack every row
and every one of them would still be a valid-looking 24-byte record.

So this does not reason about the convention. It replays real games with
`QuoridorBoard` -- the packer already used by the arena importer, taken here as
ground truth -- and asserts byte equality against packing the stored record for
the same position. If a whole game matches ply by ply, the convention is right.

    py -3.12 training/verify_record_packing.py [--games 25]

Exits non-zero on the first mismatch, printing both records field by field.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from import_arena_games import PACKED_STATE_LEN, SCHEMA_VERSION, QuoridorBoard  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
GAMES_DB = REPO / "training" / "data" / "canonical" / "games_turso.db"


def pack_record(rec: dict) -> bytes:
    """Pack a stored position record into the canonical 24-byte form.

    THE RECORD MIXES TWO CONVENTIONS. Verified against replayed ground truth,
    not reasoned about:

      * `pawn0` / `pawn1` / `wl0` / `wl1` are already in DATASET index space
        (a start position stores `pawn0=76`, which is engine `pawn[1]`), so
        they are copied straight across with NO swap.
      * `turn` is in ENGINE space, so the dataset side-to-move is `1 - turn`.

    Getting that last one wrong is invisible: every record still packs to a
    valid 24 bytes, every field but one is right, and the corpus is silently
    built with the wrong side to move. It was wrong in the first draft of this
    function and only the replay check found it.
    """
    hw = rec["hw"]
    vw = rec["vw"]
    hw_mask = sum(1 << i for i, b in enumerate(hw) if b)
    vw_mask = sum(1 << i for i, b in enumerate(vw) if b)

    packed = bytearray(PACKED_STATE_LEN)
    packed[0] = SCHEMA_VERSION
    packed[1] = int(rec["pawn0"])
    packed[2] = int(rec["pawn1"])
    packed[3] = int(rec["wl0"])
    packed[4] = int(rec["wl1"])
    packed[5] = 1 - int(rec["turn"])  # engine turn -> dataset stm
    packed[8:16] = hw_mask.to_bytes(8, "little")
    packed[16:24] = vw_mask.to_bytes(8, "little")
    return bytes(packed)


def describe(packed: bytes) -> str:
    return (
        f"ver={packed[0]} p0cell={packed[1]:>2} p1cell={packed[2]:>2} "
        f"p0walls={packed[3]:>2} p1walls={packed[4]:>2} stm={packed[5]} "
        f"hw={int.from_bytes(packed[8:16], 'little'):#018x} "
        f"vw={int.from_bytes(packed[16:24], 'little'):#018x}"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=25)
    ap.add_argument("--min-moves", type=int, default=30)
    args = ap.parse_args()

    if not GAMES_DB.is_file():
        print(f"missing {GAMES_DB}", file=sys.stderr)
        return 2
    con = sqlite3.connect(f"file:{GAMES_DB}?mode=ro", uri=True)

    game_ids = [
        r[0]
        for r in con.execute(
            "SELECT game_id FROM games WHERE move_count >= ? LIMIT ?",
            (args.min_moves, args.games),
        )
    ]
    if not game_ids:
        print("no games matched", file=sys.stderr)
        return 2

    checked = skipped = 0
    for gid in game_ids:
        board = QuoridorBoard()
        moves = con.execute(
            "SELECT move_num, pos_key, move_alg FROM game_moves "
            "WHERE game_id = ? ORDER BY move_num",
            (gid,),
        ).fetchall()
        for move_num, pos_key, move_alg in moves:
            row = con.execute(
                "SELECT position_data FROM positions WHERE pos_key = ?", (pos_key,)
            ).fetchone()
            if row is None or row[0] is None:
                skipped += 1
                board.apply_move(move_alg)
                continue
            rec = json.loads(bytes(row[0]) if isinstance(row[0], (bytes, bytearray))
                             else row[0])
            want = board.pack_state()
            got = pack_record(rec)
            if want != got:
                print(f"MISMATCH  game={gid} ply={move_num} pos_key={pos_key}")
                print(f"  replayed (ground truth): {describe(want)}")
                print(f"  packed from record     : {describe(got)}")
                print(f"  record: pawn0={rec['pawn0']} pawn1={rec['pawn1']} "
                      f"wl0={rec['wl0']} wl1={rec['wl1']} turn={rec['turn']}")
                return 1
            checked += 1
            board.apply_move(move_alg)

    print(f"OK  {checked:,} positions across {len(game_ids)} games pack "
          f"byte-identically to the replayed board"
          + (f"  ({skipped:,} skipped: no stored record)" if skipped else ""))
    if checked == 0:
        print("REFUSING to claim success: nothing was actually compared",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
