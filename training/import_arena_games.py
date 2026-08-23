#!/usr/bin/env python3
"""Import scraped Claustrophobia arena games into the labels DB.

Replays each game's move list, packs each position into the canonical 24-byte
format, calls titanium.exe eval-packed-batch for featurization, and inserts
into labels_train_clean.db with WDL value labels from game outcome.

Usage:
    python training/import_arena_games.py
    python training/import_arena_games.py --arena-db data/claustrophobia_arena.db
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import struct

import numpy as np
import subprocess
import sys
import time
from pathlib import Path

TRAINING_DIR = Path(__file__).resolve().parent
ENGINE_BIN = TRAINING_DIR.parent / "engine" / "target" / "release" / "titanium.exe"

# Resolve the canonical labels DB rather than hardcoding one. This used to point
# at labels_train_clean.db, which is how the arena import ended up in a lineage
# that resolve_labels_db() does not return: labels_turso.db held every *_engine
# graded-eval source but no arena rows, while train_clean held the arena rows and
# no *_engine sources. Neither was a superset, and the cache build silently took
# whichever path the last person had typed.
sys.path.insert(0, str(TRAINING_DIR))
sys.path.insert(0, str(TRAINING_DIR / "tools" / "claustro_teacher"))
from build_feature_cache import record_to_fv  # noqa: E402
from turso_local import resolve_labels_db  # noqa: E402

LABELS_DB = resolve_labels_db()
ARENA_DB = TRAINING_DIR / "data" / "claustrophobia_arena.db"
PACKED_STATE_LEN = 24
SCHEMA_VERSION = 1
BATCH_SIZE = 4096
# Rayon threads for ONE engine subprocess.
#
# 8 is right when a single caller drives the engine. It is badly wrong when N
# python workers each spawn their own engine: 8 workers x 8 rayon threads = 64
# threads on 8 cores, and the box thrashes on context switches instead of
# working. Measured 2026-08-23 on the arena featurization: 6 workers -> 151/s,
# 8 workers -> 149/s. Adding workers made it SLOWER, which is the signature.
#
# So a parallel caller sets TITANIUM_EVAL_THREADS=1 and gets one core per
# engine. Default unchanged for single-process callers.
EVAL_THREADS = int(os.environ.get("TITANIUM_EVAL_THREADS", "8"))
CACHE_DIR = TRAINING_DIR / "runs" / "flywheel" / "cache"
FV_LEN = 952


def append_features_to_cache(cache_dir: Path, keys: list[str], fvs: list[np.ndarray]) -> int:
    required = [cache_dir / name for name in ("meta.json", "positions.bin", "row_position_keys.npy")]
    if not all(path.is_file() for path in required):
        print("  cache append skipped: usable cache files missing", flush=True)
        return 0
    meta_path = cache_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    old_n = int(meta["n_total"])
    old_keys = np.load(cache_dir / "row_position_keys.npy", allow_pickle=True)
    old_set = {str(key) for key in old_keys}
    fresh = [(key, fv) for key, fv in zip(keys, fvs) if key not in old_set]
    if not fresh:
        print("  cache append: no new rows", flush=True)
        return 0
    with (cache_dir / "positions.bin").open("ab") as stream:
        for _key, fv in fresh:
            stream.write(np.asarray(fv, dtype=np.float32).tobytes())
    new_keys = np.asarray([key for key, _fv in fresh], dtype=object)
    all_keys = np.concatenate((old_keys, new_keys))
    np.save(cache_dir / "row_position_keys.npy", all_keys)
    old_obs = np.load(cache_dir / "observation_counts.npy")
    np.save(cache_dir / "observation_counts.npy", np.concatenate((old_obs, np.ones(len(fresh), dtype=np.int32))))
    usage_path = cache_dir / "usage_counts.npy"
    old_usage = np.load(usage_path) if usage_path.is_file() else np.zeros(old_n, dtype=np.uint8)
    np.save(usage_path, np.concatenate((old_usage, np.zeros(len(fresh), dtype=np.uint8))))
    rng = np.random.default_rng(42 + old_n)
    new_indices = np.arange(old_n, old_n + len(fresh), dtype=np.int32)
    rng.shuffle(new_indices)
    n_val = max(1, int(round(len(new_indices) * 0.05))) if len(new_indices) > 1 else 0
    val_idx = np.sort(new_indices[:n_val])
    train_idx = np.sort(new_indices[n_val:])
    np.save(cache_dir / "train_indices.npy", np.concatenate((np.load(cache_dir / "train_indices.npy"), train_idx)))
    np.save(cache_dir / "val_indices.npy", np.concatenate((np.load(cache_dir / "val_indices.npy"), val_idx)))
    meta["n_total"] = old_n + len(fresh)
    meta["n_train"] = int(len(np.load(cache_dir / "train_indices.npy")))
    meta["n_val"] = int(len(np.load(cache_dir / "val_indices.npy")))
    meta["arena_append"] = int(meta.get("arena_append", 0)) + len(fresh)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"  cache appended {len(fresh):,} rows ({old_n:,} -> {old_n + len(fresh):,})", flush=True)
    return len(fresh)


class QuoridorBoard:
    """Minimal Quoridor board for replaying arena games.

    Engine coordinates:
      pawn[0] starts at (0,4) = cell 4  = "e1" (bottom, moves up)
      pawn[1] starts at (8,4) = cell 76 = "e9" (top, moves down)
      turn 0 = pawn[0]'s turn, turn 1 = pawn[1]'s turn
    """

    def __init__(self):
        self.pawns = [4, 76]  # cell indices (row*9+col)
        self.walls_remaining = [10, 10]
        self.hw_mask = 0  # u64 horizontal wall bitmask
        self.vw_mask = 0  # u64 vertical wall bitmask
        self.turn = 0  # 0 = pawn[0], 1 = pawn[1]

    def apply_move(self, move_str: str) -> None:
        chars = list(move_str.strip())
        if len(chars) < 2:
            return
        col = ord(chars[0]) - ord('a')
        row = int(chars[1]) - 1  # algebraic row 1-9 -> 0-8

        if len(chars) >= 3:
            # Wall placement
            slot = row * 8 + col
            if chars[2] == 'h':
                self.hw_mask |= (1 << slot)
            elif chars[2] == 'v':
                self.vw_mask |= (1 << slot)
            self.walls_remaining[self.turn] -= 1
        else:
            # Pawn move
            cell = row * 9 + col
            self.pawns[self.turn] = cell

        self.turn = 1 - self.turn

    def pack_state(self) -> bytes:
        """Pack into canonical 24-byte dataset format.

        Dataset format (from engine packed_state.rs):
          byte 0: schema version = 1
          byte 1: player0_cell = engine pawn[1]
          byte 2: player1_cell = engine pawn[0]
          byte 3: player0_walls = engine wl[1]
          byte 4: player1_walls = engine wl[0]
          byte 5: side_to_move = 1 - engine turn
          bytes 6-7: reserved (0)
          bytes 8-15: horizontal_walls u64 LE
          bytes 16-23: vertical_walls u64 LE
        """
        packed = bytearray(PACKED_STATE_LEN)
        packed[0] = SCHEMA_VERSION
        packed[1] = self.pawns[1]  # dataset player0 = engine pawn[1]
        packed[2] = self.pawns[0]  # dataset player1 = engine pawn[0]
        packed[3] = self.walls_remaining[1]
        packed[4] = self.walls_remaining[0]
        packed[5] = 1 - self.turn  # dataset stm
        # bytes 6-7 already 0
        packed[8:16] = self.hw_mask.to_bytes(8, 'little')
        packed[16:24] = self.vw_mask.to_bytes(8, 'little')
        return bytes(packed)

    def dataset_side_to_move(self) -> int:
        return 1 - self.turn

    def repetition_key(self) -> tuple[int, int, int, int, int, int, int]:
        return (
            self.pawns[0], self.pawns[1], self.walls_remaining[0],
            self.walls_remaining[1], self.hw_mask, self.vw_mask, self.turn,
        )

    def terminal_winner(self) -> int | None:
        if self.pawns[0] // 9 == 8:
            return 0
        if self.pawns[1] // 9 == 0:
            return 1
        return None


def compute_pos_key(packed: bytes) -> str:
    """Compute a 16-char hex pos_key from packed state."""
    return hashlib.sha256(packed).hexdigest()[:16]


def eval_packed_batch(records: list[tuple[int, bytes]], engine_bin: Path) -> list[dict]:
    """Call titanium.exe eval-packed-batch and parse JSON output.

    records: list of (row_index, 24-byte packed_state)
    returns: list of parsed JSON dicts
    """
    # Build input: u32 LE row + 24-byte packed state per record
    stdin_data = bytearray()
    for row, packed in records:
        stdin_data += struct.pack('<I', row)
        stdin_data += packed

    env = os.environ.copy()
    # Read at CALL time, not import time: a pool worker sets this after the
    # module is already imported, so a module-level constant would ignore it.
    env["RAYON_NUM_THREADS"] = os.environ.get(
        "TITANIUM_EVAL_THREADS", str(EVAL_THREADS))
    proc = subprocess.run(
        [str(engine_bin), "eval-packed-batch"],
        input=bytes(stdin_data),
        capture_output=True,
        timeout=600,
        env=env,
    )

    if proc.returncode != 0:
        print(f"  ENGINE ERROR: {proc.stderr.decode()[:200]}", flush=True)
        return []

    results = []
    for line in proc.stdout.decode().split('\n'):
        line = line.strip()
        if not line:
            continue
        try:
            results.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arena-db", default=str(ARENA_DB))
    ap.add_argument("--labels-db", default=str(LABELS_DB))
    ap.add_argument("--engine", default=str(ENGINE_BIN))
    ap.add_argument("--cache-dir", default=str(CACHE_DIR))
    ap.add_argument("--source", default="claustrophobia_arena")
    ap.add_argument("--min-game-id", type=int, default=0,
                    help="Only import games at/after this ID; 0 uses the first Minimax-era game")
    ap.add_argument("--skip-opening", type=int, default=0,
                    help="Skip first N moves of each game (opening book)")
    args = ap.parse_args()

    arena_db = Path(args.arena_db)
    labels_db = Path(args.labels_db)
    engine_bin = Path(args.engine)

    if not engine_bin.exists():
        print(f"ERROR: engine not found at {engine_bin}", file=sys.stderr)
        return 1
    if not arena_db.exists():
        print(f"ERROR: arena DB not found at {arena_db}", file=sys.stderr)
        return 1

    # Read all games from arena DB
    acon = sqlite3.connect(str(arena_db))
    acur = acon.cursor()
    min_game_id = args.min_game_id
    if min_game_id <= 0:
        min_game_id = acur.execute(
            "SELECT COALESCE(MIN(game_id), 0) FROM games "
            "WHERE p0_name LIKE 'Minimax%' OR p1_name LIKE 'Minimax%'"
        ).fetchone()[0]
    games = acur.execute(
        "SELECT game_id, p0, p1, moves, winner, status FROM games "
        "WHERE status = 'done' AND moves != '' AND game_id >= ? ORDER BY game_id",
        (min_game_id,),
    ).fetchall()
    print(f"Using Minimax-era cutoff game_id >= {min_game_id}", flush=True)
    acon.close()
    print(f"Loaded {len(games)} arena games", flush=True)

    # Replay all games and collect unique positions
    all_positions: dict[str, dict] = {}  # pos_key -> {packed, stm, value, game_ids}
    n_positions_total = 0
    repetition_draws = 0
    explicit_draws = 0

    for game_id, p0, p1, moves_str, winner, status in games:
        if not moves_str:
            continue
        moves = moves_str.split()
        board = QuoridorBoard()
        seen = {board.repetition_key(): 1}
        trajectory: list[tuple[str, bytes, int]] = []
        repeated = False
        effective_winner = winner

        for ply, mv in enumerate(moves):
            board.apply_move(mv)
            if ply + 1 < args.skip_opening:
                if board.terminal_winner() is not None:
                    break
                key = board.repetition_key()
                seen[key] = seen.get(key, 0) + 1
                if seen[key] >= 3:
                    repeated = True
                    break
                continue

            packed = board.pack_state()
            pos_key = compute_pos_key(packed)
            trajectory.append((pos_key, packed, board.dataset_side_to_move()))
            if board.terminal_winner() is not None:
                break
            key = board.repetition_key()
            seen[key] = seen.get(key, 0) + 1
            if seen[key] >= 3:
                repeated = True
                break

        if repeated:
            repetition_draws += 1
            effective_winner = None
        elif effective_winner is None:
            explicit_draws += 1

        for pos_key, packed, stm in trajectory:
            # dataset stm=0 → dataset player0 = engine pawn[1] = arena p1
            # dataset stm=1 → dataset player1 = engine pawn[0] = arena p0
            if effective_winner is None:
                value = 0.0
            elif effective_winner == 0:
                value = 1.0 if stm == 1 else -1.0
            else:
                value = 1.0 if stm == 0 else -1.0
            if pos_key not in all_positions:
                all_positions[pos_key] = {
                    'packed': packed,
                    'stm': stm,
                    'values': [],
                    'game_ids': [],
                }
            all_positions[pos_key]['values'].append(value)
            all_positions[pos_key]['game_ids'].append(game_id)
            n_positions_total += 1

    print(f"  repetition-truncated draws included: {repetition_draws:,}", flush=True)
    print(f"  explicit draws included: {explicit_draws:,}", flush=True)
    print(f"  {n_positions_total:,} position-instances -> {len(all_positions):,} unique positions", flush=True)

    # Check which positions already exist in labels DB
    lcon = sqlite3.connect(str(labels_db))
    lcon.execute(
        "CREATE TABLE IF NOT EXISTS cache_pending_positions (pos_key TEXT PRIMARY KEY)"
    )
    lcur = lcon.cursor()
    existing_pos = set()
    existing_labels = set()
    pos_keys = list(all_positions.keys())
    BATCH_KEYS = 5000
    for i in range(0, len(pos_keys), BATCH_KEYS):
        batch = pos_keys[i:i+BATCH_KEYS]
        placeholders = ",".join("?" * len(batch))
        for row in lcur.execute(
            f"SELECT pos_key FROM positions WHERE pos_key IN ({placeholders})", batch
        ):
            existing_pos.add(row[0])
        for row in lcur.execute(
            f"SELECT pos_key FROM labels WHERE pos_key IN ({placeholders}) AND source = ?",
            batch + [args.source]
        ):
            existing_labels.add(row[0])

    new_positions = {k: v for k, v in all_positions.items() if k not in existing_pos}
    existing_positions = {k: v for k, v in all_positions.items() if k in existing_pos}
    print(f"  {len(new_positions):,} new positions, {len(existing_positions):,} already in DB", flush=True)
    cache_keys: list[str] = []
    cache_fvs: list[np.ndarray] = []

    # Featurize new positions via engine
    if new_positions:
        print(f"\nFeaturizing {len(new_positions):,} new positions via engine...", flush=True)
        new_items = list(new_positions.items())
        featurized = 0
        failed = 0
        t0 = time.perf_counter()

        for batch_start in range(0, len(new_items), BATCH_SIZE):
            batch = new_items[batch_start:batch_start + BATCH_SIZE]
            records = [(i, v['packed']) for i, (k, v) in enumerate(batch)]
            results = eval_packed_batch(records, engine_bin)

            for res in results:
                if not res.get('ok', False):
                    failed += 1
                    continue
                row = res.get('row', -1)
                if 0 <= row < len(batch):
                    pos_key = batch[row][0]
                    new_positions[pos_key]['position_data'] = json.dumps(res).encode()
                    rec = res
                    avg_value = sum(new_positions[pos_key]['values']) / len(new_positions[pos_key]['values'])
                    target_p0 = (avg_value + 1.0) / 2.0
                    me = int(rec.get("turn", new_positions[pos_key]['stm']))
                    target = target_p0 if me == 0 else (1.0 - target_p0)
                    fv = record_to_fv(rec, target)
                    if fv is not None:
                        cache_keys.append(pos_key)
                        cache_fvs.append(fv)
                    featurized += 1

            elapsed = time.perf_counter() - t0
            done = batch_start + len(batch)
            rate = done / elapsed if elapsed > 0 else 0
            print(f"  {done:>6,}/{len(new_items):,}  featurized={featurized:,}  "
                  f"failed={failed:,}  {rate:.0f} pos/s", flush=True)

        print(f"  Featurized: {featurized:,}, failed: {failed:,}", flush=True)

    # Insert labels first, then positions (trigger requires labels to exist
    # before positions, but labels has FK to positions — disable FK during insert)
    lcur.execute("PRAGMA foreign_keys = OFF")

    print(f"\nInserting labels for {len(all_positions):,} positions...", flush=True)
    inserted_labels = 0
    for pos_key, data in all_positions.items():
        avg_value = sum(data['values']) / len(data['values'])
        n_samples = len(data['values'])
        lcur.execute(
            "INSERT OR REPLACE INTO labels (pos_key, source, value_stm, n_samples) VALUES (?, ?, ?, ?)",
            (pos_key, args.source, avg_value, n_samples)
        )
        inserted_labels += 1
    lcur.executemany(
        "INSERT OR IGNORE INTO cache_pending_positions(pos_key) VALUES (?)",
        [(pos_key,) for pos_key in all_positions],
    )
    lcon.commit()
    print(f"  Inserted {inserted_labels:,} labels", flush=True)

    # Insert new positions (labels already exist, trigger will pass)
    if new_positions:
        inserted = 0
        for pos_key, data in new_positions.items():
            if 'position_data' not in data:
                continue
            lcur.execute(
                "INSERT OR IGNORE INTO positions (pos_key, position_data, side_to_move) VALUES (?, ?, ?)",
                (pos_key, data['position_data'], data['stm'])
            )
            inserted += 1
        lcon.commit()
        print(f"  Inserted {inserted:,} new positions", flush=True)

    if cache_keys:
        append_features_to_cache(Path(args.cache_dir), cache_keys, cache_fvs)

    lcur.execute("PRAGMA foreign_keys = ON")

    lcon.close()
    print("\nDone! Arena games imported into labels DB.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
