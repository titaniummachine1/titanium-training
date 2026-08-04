#!/usr/bin/env python3
"""Train dist-field weights on combined arena + self-play game data.

Loads games from:
1. Arena scraped games (arena_games2.db) — strong bot vs strong bot
2. Self-play games from RL flywheel (rl_games.db) — current engine self-play

Extracts positions + WDL labels from both sources, combines them,
and trains the 243 dist-field weights using BCE sigmoid loss.

This leverages high-quality arena games (Sugiyama, Sparky, Titanium v18/v19)
alongside self-play data for a richer training signal.

Usage:
    python training/tools/datagen/train_combined_dist.py
    python training/tools/datagen/train_combined_dist.py --epochs 20 --lr 3e-4
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO / "training"))

from titanium_training.models.halfpw import Net, H_HEADER_LEN, WSKIP_LEN, FIELD_LEN
from titanium_training.models.eval_forward import raw_scalar_block
from titanium_training.store.move_codec import moves_from_row
from titanium_training.store.state import replay_game

# Reuse flywheel functions
sys.path.insert(0, str(_REPO / "training" / "tools" / "policy_head"))
import rl_nnue_dist_flywheel as flywheel

from rl_nnue_dist_flywheel import (
    decode_packed_state,
    compute_dist_features,
    position_state_to_packed,
    train_dist_weights_wdl,
    write_extended_blob,
    DIST_NORM,
    SCALE_CP,
    _bfs_dist_field,
)

# ── Paths ────────────────────────────────────────────────────────────────────

ARENA_DB = _REPO / "training" / "runs" / "arena_games2.db"
RL_GAMES_DB = _REPO / "training" / "runs" / "rl_dist_flywheel" / "rl_games.db"
BASE_WEIGHTS = _REPO / "engine" / "src" / "weights" / "net_weights.bin"
DIST_WEIGHTS = _REPO / "engine" / "src" / "weights" / "net_weights_dist.bin"
OUT_DIR = _REPO / "training" / "runs" / "combined_dist"


# ── Load dist weights from extended blob ─────────────────────────────────────

def load_base_and_dist(base_path: Path, dist_path: Path):
    """Load base NNUE net and dist weights from separate files."""
    net = Net.load(str(base_path))
    print(f"  base net: h={net.h}", flush=True)

    with open(dist_path, "rb") as f:
        raw = f.read()

    (h,) = struct.unpack("<Q", raw[:H_HEADER_LEN])
    assert h == net.h, f"h mismatch: base={net.h} dist={h}"

    w1c_len = 9 * 128 * h
    po_len = 81 * h
    px_len = 81 * h
    route_f64s = 5 * FIELD_LEN
    cat_f64s = 5 * FIELD_LEN
    base_f64s = WSKIP_LEN + h + h + w1c_len + po_len + px_len + route_f64s + cat_f64s
    dist_offset = H_HEADER_LEN + base_f64s * 8
    dist_f64s = 3 * FIELD_LEN
    dist_bytes = raw[dist_offset:dist_offset + dist_f64s * 8]
    dist_vals = struct.unpack(f"<{dist_f64s}d", dist_bytes)

    dist_me_w = torch.tensor(dist_vals[:81], dtype=torch.float64, requires_grad=True)
    dist_opp_w = torch.tensor(dist_vals[81:162], dtype=torch.float64, requires_grad=True)
    dist_diff_w = torch.tensor(dist_vals[162:], dtype=torch.float64, requires_grad=True)

    print(f"  dist_me  range: [{dist_me_w.detach().min():.4f}, {dist_me_w.detach().max():.4f}]", flush=True)
    print(f"  dist_opp range: [{dist_opp_w.detach().min():.4f}, {dist_opp_w.detach().max():.4f}]", flush=True)
    print(f"  dist_diff range: [{dist_diff_w.detach().min():.4f}, {dist_diff_w.detach().max():.4f}]", flush=True)

    return net, dist_me_w, dist_opp_w, dist_diff_w


# ── Position extraction from arena DB ────────────────────────────────────────

def extract_arena_positions(arena_db: Path, min_ply: int = 4, max_ply: int = 150) -> list[tuple]:
    """Extract positions from arena games DB.

    Arena DB schema: games(moves TEXT, outcome INTEGER)
    moves are space-separated algebraic notation.
    """
    conn = sqlite3.connect(str(arena_db))
    rows = conn.execute("SELECT moves, outcome FROM games").fetchall()
    conn.close()

    positions = []
    for moves_str, outcome in rows:
        moves = moves_str.split()
        try:
            states = replay_game(moves)
        except Exception:
            continue
        for ply, state in enumerate(states):
            if min_ply <= ply <= max_ply:
                stm = state.side_to_move
                stm_outcome = outcome if stm == 0 else -outcome
                packed_bytes = position_state_to_packed(state)
                positions.append((packed_bytes, stm_outcome))

    return positions


def extract_selfplay_positions(rl_db: Path, min_ply: int = 4, max_ply: int = 150) -> list[tuple]:
    """Extract positions from self-play games DB (flywheel format)."""
    conn = sqlite3.connect(str(rl_db))
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT moves, moves_bin, outcome FROM games").fetchall()
    conn.close()

    positions = []
    for row in rows:
        moves = moves_from_row(row["moves"], row["moves_bin"])
        outcome = row["outcome"]
        try:
            states = replay_game(moves)
        except Exception:
            continue
        for ply, state in enumerate(states):
            if min_ply <= ply <= max_ply:
                stm = state.side_to_move
                stm_outcome = outcome if stm == 0 else -outcome
                packed_bytes = position_state_to_packed(state)
                positions.append((packed_bytes, stm_outcome))

    return positions


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=20, help="Training epochs")
    ap.add_argument("--batch", type=int, default=256, help="Batch size")
    ap.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    ap.add_argument("--init-weights", type=Path, default=DIST_WEIGHTS,
                    help="Initial dist weights blob (extended format)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--min-ply", type=int, default=4)
    ap.add_argument("--max-ply", type=int, default=150)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load weights
    print("Loading weights...", flush=True)
    net, dist_me_w, dist_opp_w, dist_diff_w = load_base_and_dist(BASE_WEIGHTS, args.init_weights)

    # 2. Extract positions from both sources
    print("\nExtracting positions...", flush=True)

    arena_positions = []
    if ARENA_DB.exists():
        print(f"  arena games: {ARENA_DB}", flush=True)
        t0 = time.time()
        arena_positions = extract_arena_positions(ARENA_DB, args.min_ply, args.max_ply)
        print(f"  arena positions: {len(arena_positions)} in {time.time() - t0:.1f}s", flush=True)
    else:
        print(f"  arena DB not found: {ARENA_DB}", flush=True)

    selfplay_positions = []
    if RL_GAMES_DB.exists():
        print(f"  self-play games: {RL_GAMES_DB}", flush=True)
        t0 = time.time()
        selfplay_positions = extract_selfplay_positions(RL_GAMES_DB, args.min_ply, args.max_ply)
        print(f"  self-play positions: {len(selfplay_positions)} in {time.time() - t0:.1f}s", flush=True)
    else:
        print(f"  self-play DB not found: {RL_GAMES_DB}", flush=True)

    all_positions = arena_positions + selfplay_positions
    print(f"\n  total combined positions: {len(all_positions)}", flush=True)
    print(f"    arena: {len(arena_positions)} ({100*len(arena_positions)/max(1,len(all_positions)):.0f}%)", flush=True)
    print(f"    self-play: {len(selfplay_positions)} ({100*len(selfplay_positions)/max(1,len(all_positions)):.0f}%)", flush=True)

    if len(all_positions) < 100:
        print("Too few positions, aborting.", flush=True)
        return 1

    # 3. Train
    print(f"\nTraining dist weights ({args.epochs} epochs, lr={args.lr}, batch={args.batch})...", flush=True)
    metrics = train_dist_weights_wdl(
        net=net,
        positions=all_positions,
        dist_me_w=dist_me_w,
        dist_opp_w=dist_opp_w,
        dist_diff_w=dist_diff_w,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
    )

    print(f"\nTraining complete: val_loss={metrics['val_loss']:.4f} val_acc={metrics['val_acc']:.3f}", flush=True)

    # 4. Export
    out_blob = args.out_dir / "dist_combined.bin"
    write_extended_blob(net, dist_me_w.detach().numpy(), dist_opp_w.detach().numpy(),
                        dist_diff_w.detach().numpy(), out_blob)
    print(f"Exported: {out_blob}", flush=True)

    # 5. Save metadata
    meta = {
        "arena_positions": len(arena_positions),
        "selfplay_positions": len(selfplay_positions),
        "total_positions": len(all_positions),
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch,
        "val_loss": metrics["val_loss"],
        "val_acc": metrics["val_acc"],
        "init_weights": str(args.init_weights),
    }
    (args.out_dir / "combined_meta.json").write_text(json.dumps(meta, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
