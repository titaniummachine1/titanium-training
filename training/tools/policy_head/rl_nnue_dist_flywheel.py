#!/usr/bin/env python3
"""RL flywheel for NNUE distance-field weights.

Self-play → record positions + outcomes → train dist-field weights → export → repeat.

Each iteration:
1. Run N self-play games with the current dist weights
2. Expand games into per-position records (packed states + WDL labels)
3. Train the 243 dist-field weights using BCE sigmoid loss on game outcomes
4. Export the updated blob
5. Repeat with the new weights

The rest of the NNUE is frozen — only the 3 new field planes (dist_me, dist_opp,
dist_diff) are trained. This prevents catastrophic forgetting of the base net's
learned weights while letting the dist fields learn from game outcomes.

Regularization:
- Weight decay (1e-4) prevents overfitting to small batches
- Early stopping on validation WDL accuracy
- Gradient clipping (1.0)
- Outcome is from the perspective of the side to move

Usage:
    python training/tools/policy_head/rl_nnue_dist_flywheel.py
    python training/tools/policy_head/rl_nnue_dist_flywheel.py --iterations 5 --games-per-iter 200
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO / "training"))

from titanium_training.models.halfpw import Net, H_HEADER_LEN, WSKIP_LEN, FIELD_LEN, NET_MIRC, NET_BKT
from titanium_training.models.eval_forward import raw_scalar_block
from titanium_training.store.move_codec import pack_moves, moves_from_row
from titanium_training.store.state import PositionState, replay_game

# ── Constants ───────────────────────────────────────────────────────────────

PACKED_LEN = 24
PACKED_VERSION = 1
DIST_NORM = 20.0
SCALE_CP = 400.0  # sigmoid temperature for WDL loss (matches trainer.py)

ENGINE_BIN = _REPO / "engine" / "target" / "release" / "titanium.exe"
DEFAULT_WEIGHTS = _REPO / "engine" / "src" / "weights" / "net_weights.bin"
DEFAULT_DIST_WEIGHTS = _REPO / "engine" / "src" / "weights" / "net_weights_dist.bin"
RL_OUT_DIR = _REPO / "training" / "runs" / "rl_dist_flywheel"
RL_GAMES_DB = RL_OUT_DIR / "rl_games.db"


# ── Packed state decode (same as pretraining script) ────────────────────────

def decode_packed_state(data: bytes) -> dict:
    assert len(data) == PACKED_LEN
    assert data[0] == PACKED_VERSION
    return {
        "pawn0": data[1],
        "pawn1": data[2],
        "wl0": data[3],
        "wl1": data[4],
        "turn": data[5],
        "hw": struct.unpack_from("<Q", data, 8)[0],
        "vw": struct.unpack_from("<Q", data, 16)[0],
    }


def _bfs_dist_field(goal_row: int, hw: int, vw: int) -> np.ndarray:
    dist = np.full(81, 255, dtype=np.uint8)
    h_walls = set()
    v_walls = set()
    for s in range(64):
        sr, sc = s // 8, s % 8
        if hw & (1 << s):
            h_walls.add((sr, sc))
        if vw & (1 << s):
            v_walls.add((sr, sc))
    frontier = []
    for col in range(9):
        cell = goal_row * 9 + col
        dist[cell] = 0
        frontier.append(cell)
    while frontier:
        next_frontier = []
        for cell in frontier:
            r, c = cell // 9, cell % 9
            d = dist[cell]
            if r > 0 and (r - 1, c) not in h_walls:
                n = (r - 1) * 9 + c
                if dist[n] > d + 1:
                    dist[n] = d + 1
                    next_frontier.append(n)
            if r < 8 and (r, c) not in h_walls:
                n = (r + 1) * 9 + c
                if dist[n] > d + 1:
                    dist[n] = d + 1
                    next_frontier.append(n)
            if c < 8 and (r, c) not in v_walls:
                n = r * 9 + c + 1
                if dist[n] > d + 1:
                    dist[n] = d + 1
                    next_frontier.append(n)
            if c > 0 and (r, c - 1) not in v_walls:
                n = r * 9 + c - 1
                if dist[n] > d + 1:
                    dist[n] = d + 1
                    next_frontier.append(n)
        frontier = next_frontier
    return dist


def compute_dist_features(packed: dict) -> tuple[np.ndarray, np.ndarray, float]:
    me = packed["turn"]
    d0_field = _bfs_dist_field(8, packed["hw"], packed["vw"])
    d1_field = _bfs_dist_field(0, packed["hw"], packed["vw"])
    own_field = d0_field if me == 0 else d1_field
    opp_field = d1_field if me == 0 else d0_field
    if me == 1:
        own_field = own_field[::-1].copy()
        opp_field = opp_field[::-1].copy()
    dist_me = np.zeros(81, dtype=np.float32)
    dist_opp = np.zeros(81, dtype=np.float32)
    for c in range(81):
        d_own = own_field[c]
        d_opp = opp_field[c]
        dist_me[c] = 1.0 if d_own == 255 else min(d_own, DIST_NORM) / DIST_NORM
        dist_opp[c] = 1.0 if d_opp == 255 else min(d_opp, DIST_NORM) / DIST_NORM
    own_pawn = packed["pawn0"] if me == 0 else packed["pawn1"]
    opp_pawn = packed["pawn1"] if me == 0 else packed["pawn0"]
    if me == 1:
        own_pawn = 80 - own_pawn
        opp_pawn = 80 - opp_pawn
    d_own_pawn = own_field[own_pawn] if own_pawn < 81 else 255
    d_opp_pawn = opp_field[opp_pawn] if opp_pawn < 81 else 255
    if d_own_pawn == 255 or d_opp_pawn == 255:
        dist_diff = 0.0
    else:
        dist_diff = max(-1.0, min(1.0, (int(d_opp_pawn) - int(d_own_pawn)) / DIST_NORM))
    return dist_me, dist_opp, dist_diff


# ── Self-play game generation ───────────────────────────────────────────────

def run_self_play(weights_path: Path, n_games: int, time_per_move: float, out_db: Path, tag: str) -> int:
    """Run self-play games and store them in the DB. Returns number of games stored."""
    env = os.environ.copy()
    env["TITANIUM_NET_WEIGHTS_PATH"] = str(weights_path.resolve())
    env["TITANIUM_BOOK_MODE"] = "off"

    cmd = [
        str(ENGINE_BIN), "match",
        "--a", "titanium-rl",
        "--b", "titanium-rl",
        "--games", str(n_games),
        "--time", str(time_per_move),
        "--dump-games",
    ]

    print(f"  self-play: {n_games} games @ {time_per_move}s/move...", flush=True)
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, env=env, cwd=str(_REPO), timeout=7200)
    stdout = result.stdout.decode("utf-8", errors="replace")
    stderr = result.stderr.decode("utf-8", errors="replace")
    if result.returncode != 0:
        print(f"  self-play FAILED (rc={result.returncode})", flush=True)
        print(f"  stderr: {stderr[:500]}", flush=True)
        return 0

    # Parse GAME/RESULT lines
    lines = stdout.splitlines()
    games = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("GAME "):
            moves = line.split()[1:]
            res_line = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if res_line.startswith("RESULT "):
                r = res_line.split()[1]
                if r in ("W", "B"):
                    games.append((moves, 1 if r == "W" else -1))
            i += 2
        else:
            i += 1

    print(f"  generated {len(games)} games in {time.time() - t0:.0f}s", flush=True)

    # Store in DB
    import sqlite3
    out_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(out_db))
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS sources (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
        CREATE TABLE IF NOT EXISTS games (
            id INTEGER PRIMARY KEY, src_id INTEGER NOT NULL, outcome INTEGER NOT NULL,
            moves TEXT NOT NULL, moves_bin BLOB
        );
        CREATE INDEX IF NOT EXISTS idx_games_src ON games(src_id);
    """)
    src_row = conn.execute("SELECT id FROM sources WHERE name = ?", (tag,)).fetchone()
    if src_row:
        src_id = src_row[0]
    else:
        cur = conn.execute("INSERT INTO sources(name) VALUES (?)", (tag,))
        src_id = cur.lastrowid
    for moves, outcome in games:
        try:
            blob = pack_moves(moves)
            conn.execute("INSERT INTO games(src_id, outcome, moves, moves_bin) VALUES (?, ?, '', ?)",
                         (src_id, outcome, blob))
        except ValueError:
            conn.execute("INSERT INTO games(src_id, outcome, moves, moves_bin) VALUES (?, ?, ?, NULL)",
                         (src_id, outcome, " ".join(moves)))
    conn.commit()
    conn.close()

    return len(games)


# ── Position extraction from games ──────────────────────────────────────────

def position_state_to_packed(state: PositionState) -> bytes:
    """Convert PositionState to 24-byte packed format matching engine's PackedFields."""
    packed = bytearray(24)
    packed[0] = 1  # POSITION_SCHEMA_VERSION
    packed[1] = state.player0_cell
    packed[2] = state.player1_cell
    packed[3] = state.player0_walls
    packed[4] = state.player1_walls
    packed[5] = state.side_to_move
    packed[6] = 0  # reserved
    packed[7] = 0  # reserved
    struct.pack_into("<Q", packed, 8, state.horizontal_walls)
    struct.pack_into("<Q", packed, 16, state.vertical_walls)
    return bytes(packed)


def extract_positions_from_games(out_db: Path, min_ply: int = 4, max_ply: int = 150) -> list[tuple]:
    """Replay games to extract packed states + WDL labels.

    Returns list of (packed_bytes, outcome_from_stm_perspective).
    """
    import sqlite3
    conn = sqlite3.connect(str(out_db))
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT moves, moves_bin, outcome FROM games").fetchall()
    conn.close()

    positions = []
    for row in rows:
        moves = moves_from_row(row["moves"], row["moves_bin"])
        outcome = row["outcome"]  # +1 = P0 win, -1 = P1 win

        # Replay moves to get PositionState at each ply
        states = replay_game(moves)
        for ply, state in enumerate(states):
            if min_ply <= ply <= max_ply:
                stm = state.side_to_move
                stm_outcome = outcome if stm == 0 else -outcome
                packed_bytes = position_state_to_packed(state)
                positions.append((packed_bytes, stm_outcome))

    return positions


# ── WDL training ────────────────────────────────────────────────────────────

def train_dist_weights_wdl(
    net: Net,
    positions: list[tuple],
    dist_me_w: torch.Tensor,
    dist_opp_w: torch.Tensor,
    dist_diff_w: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    val_frac: float = 0.1,
) -> dict:
    """Train dist-field weights using WDL sigmoid loss.

    Loss: BCE(sigmoid(dist_score / SCALE_CP), target)
    where target = 1.0 if outcome > 0 (win), 0.0 if outcome < 0 (loss),
    0.5 if outcome == 0 (draw).
    """
    n = len(positions)
    if n < 100:
        print(f"  too few positions ({n}), skipping training", flush=True)
        return {"val_loss": float("inf"), "val_acc": 0.0}

    # Split train/val
    indices = np.random.permutation(n)
    n_val = max(1, int(n * val_frac))
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]

    # Precompute features
    def compute_batch(idxs):
        dm = np.zeros((len(idxs), 81), dtype=np.float32)
        do = np.zeros((len(idxs), 81), dtype=np.float32)
        dd = np.zeros(len(idxs), dtype=np.float32)
        targets = np.zeros(len(idxs), dtype=np.float32)
        for i, idx in enumerate(idxs):
            packed_bytes, outcome = positions[idx]
            packed = decode_packed_state(packed_bytes)
            dm[i], do[i], dd[i] = compute_dist_features(packed)
            targets[i] = 0.5 if outcome == 0 else (1.0 if outcome > 0 else 0.0)
        return dm, do, dd, targets

    print(f"  computing features for {len(train_idx)} train + {len(val_idx)} val positions...", flush=True)
    t0 = time.time()
    train_dm, train_do, train_dd, train_targets = compute_batch(train_idx)
    val_dm, val_do, val_dd, val_targets = compute_batch(val_idx)
    print(f"  features computed in {time.time() - t0:.0f}s", flush=True)

    # Also compute base eval (scalar block) for each position to get the residual
    def compute_base_eval(idxs):
        base = np.zeros(len(idxs), dtype=np.float64)
        for i, idx in enumerate(idxs):
            packed_bytes, _ = positions[idx]
            packed = decode_packed_state(packed_bytes)
            me = packed["turn"]
            d0_field = _bfs_dist_field(8, packed["hw"], packed["vw"])
            d1_field = _bfs_dist_field(0, packed["hw"], packed["vw"])
            d_me_raw = float(d0_field[packed["pawn0"]] if me == 0 else d1_field[packed["pawn1"]])
            d_opp_raw = float(d1_field[packed["pawn1"]] if me == 0 else d0_field[packed["pawn0"]])
            w_me_raw = float(packed["wl0"] if me == 0 else packed["wl1"])
            w_opp_raw = float(packed["wl1"] if me == 0 else packed["wl0"])
            _, scalar_out = raw_scalar_block(net.ws, d_me_raw, d_opp_raw, w_me_raw, w_opp_raw)
            base[i] = scalar_out
        return base

    print(f"  computing base evals...", flush=True)
    t0 = time.time()
    train_base = compute_base_eval(train_idx)
    val_base = compute_base_eval(val_idx)
    print(f"  base evals computed in {time.time() - t0:.0f}s", flush=True)

    # Tensors
    train_dm_t = torch.from_numpy(train_dm).double()
    train_do_t = torch.from_numpy(train_do).double()
    train_dd_t = torch.from_numpy(train_dd).double()
    train_base_t = torch.from_numpy(train_base).double()
    train_targets_t = torch.from_numpy(train_targets).double()

    val_dm_t = torch.from_numpy(val_dm).double()
    val_do_t = torch.from_numpy(val_do).double()
    val_dd_t = torch.from_numpy(val_dd).double()
    val_base_t = torch.from_numpy(val_base).double()
    val_targets_t = torch.from_numpy(val_targets).double()

    opt = torch.optim.AdamW([dist_me_w, dist_opp_w, dist_diff_w], lr=lr, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_weights = None

    for ep in range(epochs):
        perm = torch.randperm(len(train_idx))
        run_loss = 0.0
        run_count = 0

        for batch_start in range(0, len(perm), batch_size):
            batch = perm[batch_start:batch_start + batch_size]
            bs = len(batch)

            dm_b = train_dm_t[batch]
            do_b = train_do_t[batch]
            dd_b = train_dd_t[batch]
            base_b = train_base_t[batch]
            tgt_b = train_targets_t[batch]

            # dist_score = dist_me_w · dm + dist_opp_w · do + dist_diff_w · dd
            dist_score = dm_b @ dist_me_w + do_b @ dist_opp_w + dd_b * dist_diff_w.sum()

            # Total eval = base_scalar + dist_score
            # WDL: sigmoid(eval / SCALE_CP)
            total_eval = base_b + dist_score
            pred = torch.sigmoid(total_eval / SCALE_CP)
            loss = torch.nn.functional.binary_cross_entropy(pred, tgt_b)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([dist_me_w, dist_opp_w, dist_diff_w], 1.0)
            opt.step()

            run_loss += loss.item() * bs
            run_count += bs

        # Validation
        with torch.no_grad():
            val_dist = val_dm_t @ dist_me_w + val_do_t @ dist_opp_w + val_dd_t * dist_diff_w.sum()
            val_total = val_base_t + val_dist
            val_pred = torch.sigmoid(val_total / SCALE_CP)
            val_loss = torch.nn.functional.binary_cross_entropy(val_pred, val_targets_t).item()
            val_acc = ((val_pred > 0.5).float() == val_targets_t).float().mean().item()

        train_loss = run_loss / max(1, run_count)
        print(f"  epoch {ep + 1:>3}  train_bce {train_loss:.4f}  val_bce {val_loss:.4f}  val_acc {val_acc:.3f}", flush=True)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = (
                dist_me_w.detach().clone().numpy(),
                dist_opp_w.detach().clone().numpy(),
                dist_diff_w.detach().clone().numpy(),
            )

    if best_weights is not None:
        with torch.no_grad():
            dist_me_w.copy_(torch.from_numpy(best_weights[0]))
            dist_opp_w.copy_(torch.from_numpy(best_weights[1]))
            dist_diff_w.copy_(torch.from_numpy(best_weights[2]))

    return {"val_loss": best_val_loss, "val_acc": val_acc}


# ── Blob export (same as pretraining script) ────────────────────────────────

def write_extended_blob(net: Net, dist_me_w, dist_opp_w, dist_diff_w, out_path: Path):
    with open(out_path, "wb") as f:
        h = net.h
        f.write(struct.pack("<Q", h))
        for w in net.ws:
            f.write(struct.pack("<d", w))
        for w in net.b1:
            f.write(struct.pack("<d", w))
        for w in net.w2:
            f.write(struct.pack("<d", w))
        for w in net.w1c:
            f.write(struct.pack("<d", w))
        for w in net.po:
            f.write(struct.pack("<d", w))
        for w in net.px:
            f.write(struct.pack("<d", w))
        for plane in [net.route_me, net.route_opp, net.route_near_me, net.route_near_opp, net.route_contested]:
            for w in plane:
                f.write(struct.pack("<d", w))
        for plane in [net.cat_raw_me, net.cat_raw_opp, net.cat_propagated_me, net.cat_propagated_opp, net.cat_propagated_combined]:
            for w in plane:
                f.write(struct.pack("<d", w))
        for w in dist_me_w:
            f.write(struct.pack("<d", float(w)))
        for w in dist_opp_w:
            f.write(struct.pack("<d", float(w)))
        for w in dist_diff_w:
            f.write(struct.pack("<d", float(w)))
    print(f"  wrote {out_path} ({out_path.stat().st_size:,} bytes)", flush=True)


# ── Main flywheel ───────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iterations", type=int, default=5)
    ap.add_argument("--games-per-iter", type=int, default=200)
    ap.add_argument("--time-per-move", type=float, default=0.2)
    ap.add_argument("--epochs-per-iter", type=int, default=5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--init-weights", type=Path, default=DEFAULT_DIST_WEIGHTS,
                    help="Starting dist weights (pretrained blob)")
    ap.add_argument("--base-weights", type=Path, default=DEFAULT_WEIGHTS,
                    help="Base NNUE weights (frozen, for scalar block)")
    ap.add_argument("--out-dir", type=Path, default=RL_OUT_DIR)
    ap.add_argument("--min-ply", type=int, default=4)
    ap.add_argument("--max-ply", type=int, default=150)
    ap.add_argument("--seed", type=int, default=20260804)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load base net (frozen)
    print(f"loading base net from {args.base_weights}...", flush=True)
    base_net = Net.load(str(args.base_weights))
    print(f"  h={base_net.h}", flush=True)

    # Load initial dist weights from pretrained blob (read raw, Net.load doesn't know dist format)
    print(f"loading dist weights from {args.init_weights}...", flush=True)
    with open(args.init_weights, "rb") as f:
        raw = f.read()
    (h,) = struct.unpack("<Q", raw[:H_HEADER_LEN])
    # Calculate where dist fields start: after all existing fields (full_f64s payload)
    w1c_len = 9 * 128 * h
    po_len = 81 * h
    px_len = 81 * h
    route_f64s = 5 * FIELD_LEN
    cat_f64s = 5 * FIELD_LEN  # normalized catv5
    base_f64s = WSKIP_LEN + h + h + w1c_len + po_len + px_len + route_f64s + cat_f64s
    dist_offset = H_HEADER_LEN + base_f64s * 8
    dist_f64s = 3 * FIELD_LEN
    dist_bytes = raw[dist_offset:dist_offset + dist_f64s * 8]
    dist_vals = struct.unpack(f"<{dist_f64s}d", dist_bytes)
    dist_me_w = torch.tensor(dist_vals[:81], dtype=torch.float64)
    dist_opp_w = torch.tensor(dist_vals[81:162], dtype=torch.float64)
    dist_diff_w = torch.tensor(dist_vals[162:], dtype=torch.float64)

    print(f"  dist_me  range: [{dist_me_w.min():.4f}, {dist_me_w.max():.4f}]", flush=True)
    print(f"  dist_opp range: [{dist_opp_w.min():.4f}, {dist_opp_w.max():.4f}]", flush=True)
    print(f"  dist_diff range: [{dist_diff_w.min():.4f}, {dist_diff_w.max():.4f}]", flush=True)

    dist_me_w.requires_grad_(True)
    dist_opp_w.requires_grad_(True)
    dist_diff_w.requires_grad_(True)

    history = []

    for it in range(args.iterations):
        print(f"\n{'='*60}", flush=True)
        print(f"FLYWHEEL ITERATION {it + 1}/{args.iterations}", flush=True)
        print(f"{'='*60}", flush=True)

        # Export current weights for self-play
        current_blob = args.out_dir / f"dist_iter_{it:03d}.bin"
        write_extended_blob(base_net, dist_me_w.detach().numpy(), dist_opp_w.detach().numpy(),
                            dist_diff_w.detach().numpy(), current_blob)

        # 1. Self-play
        tag = f"rl-iter-{it:03d}"
        n_games = run_self_play(current_blob, args.games_per_iter, args.time_per_move,
                                RL_GAMES_DB, tag)

        if n_games == 0:
            print("  no games generated, skipping training", flush=True)
            continue

        # 2. Extract positions
        print("  extracting positions from games...", flush=True)
        t0 = time.time()
        positions = extract_positions_from_games(RL_GAMES_DB, args.min_ply, args.max_ply)
        print(f"  {len(positions)} positions extracted in {time.time() - t0:.0f}s", flush=True)

        # 3. Train
        print(f"  training dist weights ({args.epochs_per_iter} epochs)...", flush=True)
        metrics = train_dist_weights_wdl(
            base_net, positions,
            dist_me_w, dist_opp_w, dist_diff_w,
            epochs=args.epochs_per_iter,
            batch_size=args.batch,
            lr=args.lr,
        )

        # 4. Log
        entry = {
            "iteration": it + 1,
            "games": n_games,
            "positions": len(positions),
            "val_loss": metrics["val_loss"],
            "val_acc": metrics["val_acc"],
            "dist_me_range": [float(dist_me_w.detach().min()), float(dist_me_w.detach().max())],
            "dist_opp_range": [float(dist_opp_w.detach().min()), float(dist_opp_w.detach().max())],
            "dist_diff_range": [float(dist_diff_w.detach().min()), float(dist_diff_w.detach().max())],
        }
        history.append(entry)
        print(f"  val_loss={metrics['val_loss']:.4f}  val_acc={metrics['val_acc']:.3f}", flush=True)

        # Save history
        (args.out_dir / "flywheel_history.json").write_text(json.dumps(history, indent=2))

    # Final export
    final_blob = args.out_dir / "dist_final.bin"
    write_extended_blob(base_net, dist_me_w.detach().numpy(), dist_opp_w.detach().numpy(),
                        dist_diff_w.detach().numpy(), final_blob)

    print(f"\nFlywheel complete. Final weights: {final_blob}", flush=True)
    print(f"History: {args.out_dir / 'flywheel_history.json'}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
