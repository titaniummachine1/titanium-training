"""Verify scraped arena games replay correctly and outcomes match."""
import sqlite3
import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(repo / "training"))

from titanium_training.store.state import replay_game

db = repo / "training" / "runs" / "arena_games2.db"
conn = sqlite3.connect(str(db))
rows = conn.execute("SELECT source_id, moves, outcome FROM games").fetchall()

ok = 0
bad = 0
for source_id, moves_str, outcome in rows:
    moves = moves_str.split()
    try:
        states = replay_game(moves)
    except Exception as e:
        print(f"REPLAY ERROR {source_id}: {e}")
        bad += 1
        continue
    final = states[-1]
    p0_wins = final.player0_cell >= 72
    p1_wins = final.player1_cell < 9
    if outcome == 1 and p0_wins:
        ok += 1
    elif outcome == -1 and p1_wins:
        ok += 1
    else:
        bad += 1
        print(f"MISMATCH {source_id}: outcome={outcome} p0_cell={final.player0_cell} p1_cell={final.player1_cell}")

print(f"\nverified: {ok} correct, {bad} mismatches out of {len(rows)} games")
conn.close()
