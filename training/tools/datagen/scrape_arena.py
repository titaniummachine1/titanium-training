"""Scrape game history from quoridor-arena.sparky.qzz.io bot arena.

Fetches all path-clash matches, filters to quality-bot-only games,
converts arena coordinate moves to our algebraic notation, and stores
them in an SQLite DB compatible with the training pipeline.

Usage:
    python tools/datagen/scrape_arena.py [--out DB_PATH] [--game-id path-clash]
"""

import argparse
import json
import sqlite3
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO / "training"))

from titanium_training.store.state import cell_to_notation, wall_slot_to_notation

# ── Configuration ────────────────────────────────────────────────────────────

ARENA_BASE = "https://quoridor-arena.sparky.qzz.io"
DEFAULT_GAME_ID = "path-clash"
PAGE_SIZE = 20
REQUEST_DELAY = 0.5  # seconds between API calls

# Only keep games where BOTH bots are in this whitelist.
# These are the strongest bots on the arena — excluding Gorison (heuristic,
# ~575 Elo), Gemini/Claude bots (AI-generated, 674-995 Elo).
QUALITY_BOT_IDS = {
    "endpoint:path-clash:sugiyama",       # AlphaGo Zero style, 1425 Elo
    "local:path-clash:titanium-v3",       # Titanium v18, 1207 Elo
    "local:path-clash:titanium-v19",      # Titanium v19, 1149 Elo
    "endpoint:path-clash:epoch-210",      # Sparky neural MCTS, 1134 Elo
}


# ── API helpers ──────────────────────────────────────────────────────────────

def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Titanium-Training/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_history_page(game_id: str, offset: int) -> dict:
    url = f"{ARENA_BASE}/api/bot-arena/{game_id}/history?offset={offset}&limit=20"
    return fetch_json(url)


def fetch_match_detail(match_id: str) -> dict:
    url = f"{ARENA_BASE}/api/bot-arena/matches/{match_id}"
    return fetch_json(url)


# ── Coordinate conversion ────────────────────────────────────────────────────

def arena_pos_to_cell(x: int, y: int) -> int:
    """Convert arena (x, y) to our cell index.

    Arena: x=col, y=row from bottom (0=bottom, 8=top).
    Our engine: cell = row * 9 + col, row 0 = top.
    """
    return (8 - y) * 9 + x


def arena_wall_to_notation(x: int, y: int, orientation: str) -> str:
    """Convert arena wall placement to our algebraic notation.

    Arena horizontal wall at (x, y) blocks between arena rows y and y+1.
    Our wall slot: row = 7 - y, col = x.
    """
    slot = (7 - y) * 8 + x
    horizontal = orientation == "h"
    return wall_slot_to_notation(slot, horizontal)


def arena_action_to_notation(action: dict) -> str:
    """Convert a single arena action to our algebraic move notation."""
    if action["kind"] == "move":
        cell = arena_pos_to_cell(action["x"], action["y"])
        return cell_to_notation(cell)
    elif action["kind"] == "wall":
        return arena_wall_to_notation(action["x"], action["y"], action["orientation"])
    else:
        raise ValueError(f"unknown action kind: {action['kind']}")


# ── DB schema (compatible with datagen.py) ───────────────────────────────────

def create_db(db_path: Path):
    conn = sqlite3.connect(str(db_path))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS games (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT NOT NULL,
            source_id TEXT NOT NULL,
            game_id TEXT NOT NULL,
            bot_a_id TEXT NOT NULL,
            bot_b_id TEXT NOT NULL,
            bot_a_name TEXT NOT NULL,
            bot_b_name TEXT NOT NULL,
            outcome INTEGER NOT NULL,
            moves TEXT NOT NULL,
            moves_bin BLOB,
            created_at TEXT NOT NULL,
            UNIQUE(source_id)
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_games_source ON games(source)")
    conn.commit()
    conn.close()


def insert_game(conn: sqlite3.Connection, match: dict, moves: list[str]) -> bool:
    """Insert a game record. Returns True if inserted, False if duplicate."""
    match_id = match["id"]
    bot_ids = match["botIds"]
    bot_a_id = bot_ids[0]
    bot_b_id = bot_ids[1] if len(bot_ids) > 1 else ""

    # Get bot names from the match detail
    players = match.get("replay", {}).get("players", [])
    bot_a_name = next((p["name"] for p in players if p.get("botId") == bot_a_id), bot_a_id)
    bot_b_name = next((p["name"] for p in players if p.get("botId") == bot_b_id), bot_b_id)

    # Outcome: +1 = P0 (seat 0) win, -1 = P1 (seat 1) win, 0 = draw
    if match.get("draw", False):
        outcome = 0
    else:
        winner_seat = match.get("winnerSeat")
        if winner_seat == 0:
            outcome = 1
        elif winner_seat == 1:
            outcome = -1
        else:
            outcome = 0

    moves_str = " ".join(moves)

    try:
        conn.execute(
            "INSERT OR IGNORE INTO games (source, source_id, game_id, bot_a_id, bot_b_id, "
            "bot_a_name, bot_b_name, outcome, moves, moves_bin, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)",
            ("arena-path-clash", match_id, "path-clash", bot_a_id, bot_b_id,
             bot_a_name, bot_b_name, outcome, moves_str,
             match.get("completedAt", "")),
        )
        return conn.total_changes > 0
    except sqlite3.IntegrityError:
        return False


# ── Main scraper ─────────────────────────────────────────────────────────────

def scrape_arena(game_id: str, out_db: Path, verbose: bool = True) -> dict:
    """Scrape all quality-bot games from the arena.

    Returns stats dict.
    """
    create_db(out_db)
    conn = sqlite3.connect(str(out_db))

    total_matches = 0
    quality_matches = 0
    inserted = 0
    skipped_dup = 0
    skipped_filter = 0
    errors = 0

    offset = 0
    while True:
        if verbose:
            print(f"  fetching history offset={offset}...", flush=True)

        try:
            data = fetch_history_page(game_id, offset)
        except Exception as e:
            print(f"  ERROR fetching history at offset {offset}: {e}", flush=True)
            errors += 1
            break

        matches = data.get("matches", [])
        total_count = data.get("total", 0)
        next_offset = data.get("nextOffset")

        if not matches:
            break

        for match in matches:
            total_matches += 1
            match_id = match["id"]
            bot_ids = match.get("botIds", [])

            # Filter: both bots must be in quality whitelist
            if len(bot_ids) != 2:
                skipped_filter += 1
                continue

            if not all(bid in QUALITY_BOT_IDS for bid in bot_ids):
                skipped_filter += 1
                continue

            quality_matches += 1

            # Fetch match detail for move list
            time.sleep(REQUEST_DELAY)
            try:
                detail = fetch_match_detail(match_id)
            except Exception as e:
                print(f"  ERROR fetching match {match_id}: {e}", flush=True)
                errors += 1
                continue

            # Extract actions and convert to algebraic notation
            actions = detail.get("actions", [])
            if not actions:
                # Try log format as fallback
                logs = detail.get("log", [])
                if not logs:
                    print(f"  WARNING: no actions in match {match_id}", flush=True)
                    errors += 1
                    continue

                moves = []
                for log_entry in logs:
                    # Parse "T0:P0:ACTION:{...}"
                    json_part = log_entry.split("ACTION:", 1)[-1]
                    action = json.loads(json_part)
                    moves.append(arena_action_to_notation(action))
            else:
                moves = [arena_action_to_notation(a["action"]) for a in actions]

            # Merge match metadata with detail for bot names
            match_with_detail = {**match, **detail}

            was_inserted = insert_game(conn, match_with_detail, moves)
            if was_inserted:
                inserted += 1
                if verbose:
                    winner = match.get("winnerBotId", "?")
                    print(f"  [{inserted}] {match_id}: {len(moves)} plies, "
                          f"winner={winner}", flush=True)
            else:
                skipped_dup += 1

        if next_offset is None or offset >= total_count:
            break
        offset = next_offset
        time.sleep(REQUEST_DELAY)

    conn.commit()
    conn.close()

    stats = {
        "total_matches_seen": total_matches,
        "quality_matches_found": quality_matches,
        "inserted": inserted,
        "skipped_duplicate": skipped_dup,
        "skipped_filter": skipped_filter,
        "errors": errors,
    }

    if verbose:
        print(f"\nScrape complete:", flush=True)
        for k, v in stats.items():
            print(f"  {k}: {v}", flush=True)

    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path,
                    default=_REPO / "training" / "runs" / "arena_games.db",
                    help="Output SQLite DB path")
    ap.add_argument("--game-id", type=str, default=DEFAULT_GAME_ID,
                    help="Arena game ID to scrape")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)

    print(f"Scraping arena: {ARENA_BASE}/bots/{args.game_id}", flush=True)
    print(f"Quality bots: {', '.join(sorted(QUALITY_BOT_IDS))}", flush=True)
    print(f"Output: {args.out}", flush=True)
    print(flush=True)

    stats = scrape_arena(args.game_id, args.out, verbose=not args.quiet)

    return 0 if stats["errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
