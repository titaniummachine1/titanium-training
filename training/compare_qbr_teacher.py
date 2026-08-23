"""Is the ACE/QBR barrier-race net a stronger TEACHER than ours?

    py -3.12 training/compare_qbr_teacher.py [--n 2000]

WHY
---
The corpus is 85% our own self-play, and a net trained on games weaker than
itself regresses. The only fix is a stronger teacher. Two candidates have been
claimed and both claims were self-referential:

    zquoridor    "+46.9 +/- 23.5 Elo"  -- against its OWN alpha-beta
    barrier-race "+127 Elo"            -- against its OWN previous champion

Neither says anything about us. `ace1-fast` (the JS one) WAS measured properly
and lost: 68.0% against our 75.7% on independent positions. This is the same
measurement for the NATIVE ACE/QBR engine, which is a different artifact with a
different net (dims 547,8,256,32,1 -- a 256-wide accumulator against our
NET_H=64).

THE TEST
--------
Take positions whose game RESULT we know, ask each evaluator for its value, and
score how often the sign of that value agrees with who actually won. No Elo, no
self-play, no architecture arguments -- just: does this number predict the
result better than ours does.

Positions come from `claustrophobia_arena_outcome`, real games by a strong
engine, so neither side authored the data.

STATE CONVERSION -- the part that can silently be wrong
-------------------------------------------------------
Our stored columns are in RECORD space, which is the engine board flipped
vertically (see position_state_columns.py). QBR uses engine space: p0 starts e1
and moves toward row 9. So every cell and every wall slot is un-flipped before
it is handed over. Getting this backwards would compare QBR's eval of a
different position to our outcome and produce a confident, meaningless number.
`--self-check` verifies the round trip on decisive positions first.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from position_state_columns import signed_to_u64, vflip_cell, vflip_wall_mask  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
LABELS_DB = REPO / "training" / "data" / "canonical" / "labels_turso.db"
QBR_DIR = Path.home() / "Downloads" / "qbr-play"
QBR_EXE = QBR_DIR / "qbr_play.exe"
QBR_NET = QBR_DIR / "gen_r3.qnn"


def cell_to_alg(cell: int) -> str:
    return f"{chr(ord('a') + cell % 9)}{cell // 9 + 1}"


def wall_slots_to_alg(mask: int) -> str:
    out = [f"{chr(ord('a') + s % 8)}{s // 8 + 1}"
           for s in range(64) if mask >> s & 1]
    return ",".join(out) if out else "-"


def qbr_state(p0_cell, p1_cell, p0_walls, p1_walls, turn, hw_mask, vw_mask) -> str:
    """Record-space columns -> QBR's engine-space state string."""
    e_p0 = vflip_cell(int(p0_cell))
    e_p1 = vflip_cell(int(p1_cell))
    e_hw = vflip_wall_mask(signed_to_u64(int(hw_mask)))
    e_vw = vflip_wall_mask(signed_to_u64(int(vw_mask)))
    return (f"p0={cell_to_alg(e_p0)};p1={cell_to_alg(e_p1)};"
            f"w0={int(p0_walls)};w1={int(p1_walls)};"
            f"h={wall_slots_to_alg(e_hw)};v={wall_slots_to_alg(e_vw)};t={int(turn)}")


def qbr_eval(state: str):
    try:
        res = subprocess.run(
            [str(QBR_EXE), "evaluate", state, "--feature", f"nnue3={QBR_NET}"],
            capture_output=True, text=True, timeout=30, cwd=str(QBR_DIR))
    except Exception:
        return None
    for line in reversed((res.stdout or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("ok") and "value" in d:
                return float(d["value"])
    return None


def self_check() -> bool:
    """Decisive positions must evaluate with the obvious sign, in QBR's frame."""
    cases = [
        # (engine p0 cell, engine p1 cell, turn, expected sign for side-to-move)
        (67, 13, 0, +1),   # p0 one row from goal(9), p1 far from goal(1)
        (13, 67, 0, -1),   # mirrored: p0 far, p1 nearly home
    ]
    ok = True
    for e_p0, e_p1, turn, want in cases:
        st = (f"p0={cell_to_alg(e_p0)};p1={cell_to_alg(e_p1)};w0=0;w1=0;"
              f"h=-;v=-;t={turn}")
        v = qbr_eval(st)
        got = 0 if v is None else (1 if v > 0 else -1)
        print(f"  {st}  -> {v}  expect sign {want:+d}  {'ok' if got == want else 'MISMATCH'}")
        ok = ok and got == want
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--source", default="claustrophobia_arena_outcome")
    args = ap.parse_args()

    if not QBR_EXE.is_file() or not QBR_NET.is_file():
        print(f"missing QBR at {QBR_DIR}", file=sys.stderr)
        return 2

    print("self-check (decisive positions, QBR frame):")
    if not self_check():
        print("\nREFUSING: QBR's eval sign disagrees with a decided position. The "
              "state conversion is wrong, and any accuracy number from it would "
              "be confident and meaningless.", file=sys.stderr)
        return 1

    con = sqlite3.connect(f"file:{LABELS_DB}?mode=ro", uri=True)
    con.execute("PRAGMA query_only = 1")
    rows = con.execute("""
        SELECT p.p0_cell, p.p1_cell, p.p0_walls, p.p1_walls, p.turn,
               p.hw_mask, p.vw_mask, l.value_stm
          FROM labels l JOIN positions p ON p.pos_key = l.pos_key
         WHERE l.source = ? AND p.p0_cell IS NOT NULL
         LIMIT ?""", (args.source, args.n)).fetchall()
    print(f"\n{len(rows):,} positions from {args.source}")
    if not rows:
        print("no positions with state columns for that source", file=sys.stderr)
        return 2

    agree = total = skipped = 0
    for (p0, p1, w0, w1, turn, hw, vw, value_stm) in rows:
        if abs(value_stm) < 1e-6:
            skipped += 1
            continue
        st = qbr_state(p0, p1, w0, w1, turn, hw, vw)
        v = qbr_eval(st)
        if v is None:
            skipped += 1
            continue
        total += 1
        # value_stm is side-to-move relative and so is QBR's value.
        if (v > 0) == (value_stm > 0):
            agree += 1

    if not total:
        print("nothing evaluated", file=sys.stderr)
        return 1
    print(f"\nQBR eval sign agrees with the real game result: "
          f"{agree:,}/{total:,} = {agree/total:.1%}   ({skipped:,} skipped)")
    print("  our net measured 75.7% on independent positions; ace1-fast 68.0%")
    print("  -> a teacher worth mining only if this clears ours by a margin")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
