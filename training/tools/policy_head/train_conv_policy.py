#!/usr/bin/env python3
"""Train a convolutional policy head on arena + self-play game moves.

Architecture: Conv residual tower with 1×1 blocks (KataGo-inspired).

    Input: 14 planes × 9×9 = 1,134 features
      → Conv 14→C (3×3, pad=1) + ReLU              (spatial feature extraction)
      → N residual blocks (1×1 convs):             (cheap refinement)
          W1 (C→C, 1×1) → ReLU → W2 (C→C, 1×1) → skip
      → Conv C→H (1×1) → flatten (H×81) → FC → 209 actions

The 3×3 initial conv captures local spatial patterns (wall clusters, pawn
proximity) that the MLP completely misses. The 1×1 residual blocks refine
the representation at 1/9 the cost of 3×3 convs, following KataGo's approach
of using 1×1 convs in deeper layers.

Training targets are the ACTUAL MOVES played in games:
  - Arena games from strong bots (Sugiyama 1425 Elo, Titanium v18/v19, Sparky)
  - Self-play games from the RL flywheel

This is supervised move prediction (cross-entropy on the played move),
NOT teacher distillation or WDL training.

Usage:
    python training/tools/policy_head/train_conv_policy.py
    python training/tools/policy_head/train_conv_policy.py --blocks 4 --channels 64 --epochs 30
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO / "training"))

from titanium_training.store.state import replay_game, PositionState

# ── Constants ────────────────────────────────────────────────────────────────

POLICY_PLANES = 14
PLANE_SIZE = 81
N_FEATURES = POLICY_PLANES * PLANE_SIZE  # 1134
N_ACTIONS = 209  # 81 pawn + 64 H walls + 64 V walls
DIST_NORM = 20.0
PACKED_LEN = 24

# Blob format v2 (self-describing, conv-based)
BLOB_MAGIC_V2 = 0x504F4C32  # "POL2" — Policy On Linear v2 (conv)

ARENA_DB = _REPO / "training" / "runs" / "arena_games2.db"
RL_GAMES_DB = _REPO / "training" / "runs" / "rl_dist_flywheel" / "rl_games.db"
OUT_DIR = _REPO / "training" / "runs" / "conv_policy"


# ── Packed state decode ──────────────────────────────────────────────────────

def decode_packed_state(data: bytes) -> dict:
    assert len(data) == PACKED_LEN
    assert data[0] == 1  # schema version
    return {
        "p0_cell": data[1],
        "p1_cell": data[2],
        "p0_walls": data[3],
        "p1_walls": data[4],
        "side_to_move": data[5],
        "hw": struct.unpack_from("<Q", data, 8)[0],
        "vw": struct.unpack_from("<Q", data, 16)[0],
    }


def position_state_to_packed(state: PositionState) -> bytes:
    packed = bytearray(PACKED_LEN)
    packed[0] = 1
    packed[1] = state.player0_cell
    packed[2] = state.player1_cell
    packed[3] = state.player0_walls
    packed[4] = state.player1_walls
    packed[5] = state.side_to_move
    struct.pack_into("<Q", packed, 8, state.horizontal_walls)
    struct.pack_into("<Q", packed, 16, state.vertical_walls)
    return bytes(packed)


# ── BFS distance field ───────────────────────────────────────────────────────

def bfs_dist_field(goal_row: int, hw: int, vw: int) -> np.ndarray:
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


# ── 14-plane encoding ────────────────────────────────────────────────────────

def encode_14_planes(packed: dict) -> np.ndarray:
    """Encode packed state into 14 planes × 81 cells, side-to-move canonical."""
    features = np.zeros(N_FEATURES, dtype=np.float32)
    me = packed["side_to_move"]
    opp = 1 - me

    def cell_idx(plane, c):
        cc = c if me == 0 else 80 - c
        return plane * PLANE_SIZE + cc

    def slot_idx(plane, s):
        cs = s if me == 0 else 63 - s
        return plane * PLANE_SIZE + (cs // 8) * 9 + (cs % 8)

    own_pawn = packed["p0_cell"] if me == 0 else packed["p1_cell"]
    opp_pawn = packed["p1_cell"] if me == 0 else packed["p0_cell"]
    features[cell_idx(0, own_pawn)] = 1.0
    features[cell_idx(1, opp_pawn)] = 1.0

    hw = packed["hw"]
    vw = packed["vw"]
    for s in range(64):
        if hw & (1 << s):
            features[slot_idx(2, s)] = 1.0
        if vw & (1 << s):
            features[slot_idx(3, s)] = 1.0

    own_walls = (packed["p0_walls"] if me == 0 else packed["p1_walls"]) / 10.0
    opp_walls = (packed["p1_walls"] if me == 0 else packed["p0_walls"]) / 10.0
    features[4 * PLANE_SIZE:5 * PLANE_SIZE] = own_walls
    features[5 * PLANE_SIZE:6 * PLANE_SIZE] = opp_walls
    features[6 * PLANE_SIZE:7 * PLANE_SIZE] = 1.0

    own_goal_row = 8 if me == 0 else 0
    opp_goal_row = 0 if me == 0 else 8
    own_dist = bfs_dist_field(own_goal_row, hw, vw)
    opp_dist = bfs_dist_field(opp_goal_row, hw, vw)

    for c in range(81):
        d_own = own_dist[c]
        d_opp = opp_dist[c]
        n_own = 1.0 if d_own == 255 else min(d_own, DIST_NORM) / DIST_NORM
        n_opp = 1.0 if d_opp == 255 else min(d_opp, DIST_NORM) / DIST_NORM
        features[cell_idx(7, c)] = n_own
        features[cell_idx(8, c)] = n_opp

    for s in range(64):
        sr, sc = s // 8, s % 8
        h_occupied = bool(hw & (1 << s))
        h_cross = bool(vw & (1 << s)) or (sc > 0 and bool(vw & (1 << (s - 1))))
        if not h_occupied and not h_cross:
            features[slot_idx(11, s)] = 1.0
        v_occupied = bool(vw & (1 << s))
        v_cross = bool(hw & (1 << s)) or (sr > 0 and bool(hw & (1 << (s - 8))))
        if not v_occupied and not v_cross:
            features[slot_idx(12, s)] = 1.0

    d_own_pawn = int(own_dist[own_pawn])
    d_opp_pawn = int(opp_dist[opp_pawn])
    if d_own_pawn == 255 or d_opp_pawn == 255:
        dd = 0.0
    else:
        dd = max(-1.0, min(1.0, (d_opp_pawn - d_own_pawn) / DIST_NORM))
    features[13 * PLANE_SIZE:14 * PLANE_SIZE] = dd

    return features


# ── Move to action index conversion ──────────────────────────────────────────

def move_to_action_index(move: str, state: PositionState) -> int | None:
    """Convert algebraic move notation to 209-action index.

    0..80: pawn destination cell (row-major, row 0 = top)
    81..144: horizontal wall slot (0..63)
    145..208: vertical wall slot (0..63)
    """
    move = move.strip().lower()
    if len(move) < 2:
        return None

    if move.endswith("h") or move.endswith("v"):
        # Wall placement: e.g. "e3h" = horizontal wall at slot (row=2, col=4)
        # Note: notation is 1-indexed (row 1 = top row), slot row is 0-indexed
        orientation = move[-1]
        col_str = move[0]
        row_str = move[1:-1]
        col = ord(col_str) - ord('a')
        row = int(row_str) - 1  # 1-indexed → 0-indexed
        if col < 0 or col > 7 or row < 0 or row > 7:
            return None
        slot = row * 8 + col
        if orientation == 'h':
            return 81 + slot
        else:
            return 145 + slot
    else:
        # Pawn move: e.g. "e2" = cell (row=1, col=4) = 1*9+4 = 13
        # Note: notation is 1-indexed (row 1 = top row)
        col_str = move[0]
        row_str = move[1:]
        col = ord(col_str) - ord('a')
        row = int(row_str) - 1  # 1-indexed → 0-indexed
        if col < 0 or col > 8 or row < 0 or row > 8:
            return None
        cell = row * 9 + col
        return cell


# ── Model ────────────────────────────────────────────────────────────────────

class ConvPolicyHead(nn.Module):
    """Conv residual tower with 1×1 blocks + policy head.

    Architecture:
        Input: (B, 14, 9, 9)
        → Conv initial (3×3) → ReLU
        → N residual blocks (1×1 convs):
            conv1 (C→C, 1×1) → ReLU → conv2 (C→C, 1×1) → skip
        → Policy head: conv (C→H, 1×1) → flatten (H*81) → FC → 209

    The 3×3 initial conv captures local spatial patterns. The 1×1 residual
    blocks refine at 1/9 the cost, following KataGo's approach.
    """

    def __init__(self, n_planes: int = 14, n_channels: int = 48,
                 n_blocks: int = 4, head_channels: int = 4,
                 n_actions: int = N_ACTIONS) -> None:
        super().__init__()
        self.n_planes = n_planes
        self.n_channels = n_channels
        self.n_blocks = n_blocks
        self.head_channels = head_channels
        self.n_actions = n_actions

        # Initial 3×3 conv — captures local spatial patterns
        self.conv0 = nn.Conv2d(n_planes, n_channels, 3, padding=1, bias=True)
        # Residual blocks with 1×1 convs (cheap refinement)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "conv1": nn.Conv2d(n_channels, n_channels, 1, bias=True),
                "conv2": nn.Conv2d(n_channels, n_channels, 1, bias=True),
            }) for _ in range(n_blocks)
        ])
        # Policy head: 1×1 conv to head_channels → flatten → FC
        self.head_conv = nn.Conv2d(n_channels, head_channels, 1, bias=True)
        self.head_fc = nn.Linear(head_channels * 81, n_actions, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N_FEATURES) → (B, n_planes, 9, 9)
        x = x.view(x.shape[0], self.n_planes, 9, 9)
        x = torch.relu(self.conv0(x))
        for block in self.blocks:
            residual = x
            x = torch.relu(block["conv1"](x))
            x = block["conv2"](x)
            x = x + residual
        x = torch.relu(self.head_conv(x))
        x = x.reshape(x.shape[0], -1)
        return self.head_fc(x)

    def forward_legal(self, x: torch.Tensor, action_indices: torch.Tensor) -> torch.Tensor:
        """Score only the listed legal actions — matches engine inference shape."""
        logits = self.forward(x)
        return logits.gather(1, action_indices.long())


def count_macs(model: ConvPolicyHead, n_moves: int = 55) -> int:
    """Approximate MACs per forward pass for budget comparison."""
    c = model.n_channels
    p = model.n_planes
    h = model.head_channels
    # Initial 3×3 conv: 81 × 9 × p × c
    total = 81 * 9 * p * c
    # Residual blocks (1×1): 2 × 81 × c × c each
    total += model.n_blocks * 2 * 81 * c * c
    # Head conv (1×1): 81 × c × h
    total += 81 * c * h
    # FC: h*81 × n_actions
    total += h * 81 * model.n_actions
    return total


def count_params(model: ConvPolicyHead) -> int:
    return sum(p.numel() for p in model.parameters())


# ── Blob export (self-describing format for Rust) ────────────────────────────

def write_blob_v2(model: ConvPolicyHead, path: Path):
    """Write self-describing blob for Rust inference.

    Format (all little-endian f32 unless noted):
        Header (28 bytes):
            u32 magic = 0x504F4C32 ("POL2")
            u32 n_planes
            u32 n_channels
            u32 n_blocks
            u32 head_channels
            u32 n_actions
        Initial conv: [n_channels × n_planes × 3 × 3] + [n_channels]  (f32)
        Block i conv1: [n_channels × n_channels × 1 × 1] + [n_channels]
        Block i conv2: [n_channels × n_channels × 1 × 1] + [n_channels]
        Head conv: [head_channels × n_channels × 1 × 1] + [head_channels]
        Head FC: [n_actions × head_channels × 81] + [n_actions]
    """
    with open(path, "wb") as f:
        # Header
        f.write(struct.pack("<IIIIII",
                            BLOB_MAGIC_V2,
                            model.n_planes,
                            model.n_channels,
                            model.n_blocks,
                            model.head_channels,
                            model.n_actions))

        # Initial conv weights + bias
        w = model.conv0.weight.detach().cpu().numpy().astype(np.float32)
        b = model.conv0.bias.detach().cpu().numpy().astype(np.float32)
        f.write(w.tobytes())
        f.write(b.tobytes())

        # Residual blocks
        for block in model.blocks:
            for name in ["conv1", "conv2"]:
                w = block[name].weight.detach().cpu().numpy().astype(np.float32)
                b = block[name].bias.detach().cpu().numpy().astype(np.float32)
                f.write(w.tobytes())
                f.write(b.tobytes())

        # Head conv
        w = model.head_conv.weight.detach().cpu().numpy().astype(np.float32)
        b = model.head_conv.bias.detach().cpu().numpy().astype(np.float32)
        f.write(w.tobytes())
        f.write(b.tobytes())

        # Head FC
        w = model.head_fc.weight.detach().cpu().numpy().astype(np.float32)
        b = model.head_fc.bias.detach().cpu().numpy().astype(np.float32)
        f.write(w.tobytes())
        f.write(b.tobytes())

    size = path.stat().st_size
    print(f"wrote {path} ({size:,} bytes)", flush=True)


# ── Data extraction ──────────────────────────────────────────────────────────

def extract_training_data(arena_db: Path, rl_db: Path,
                          min_ply: int = 2, max_ply: int = 150) -> tuple:
    """Extract (features, action_index) pairs from game databases.

    For each position in each game, the target is the move actually played.
    Returns (features_array, action_indices, game_ids) where game_ids enables
    game-based train/val splitting.
    """
    all_features = []
    all_actions = []
    all_game_ids = []
    game_id = 0

    # Arena games
    if arena_db.exists():
        conn = sqlite3.connect(str(arena_db))
        rows = conn.execute("SELECT moves, outcome FROM games").fetchall()
        conn.close()
        print(f"  arena: {len(rows)} games", flush=True)
        for moves_str, _ in rows:
            moves = moves_str.split()
            try:
                states = replay_game(moves)
            except Exception:
                continue
            for ply in range(min_ply, min(max_ply + 1, len(states) - 1)):
                state = states[ply]
                packed = position_state_to_packed(state)
                packed_dict = decode_packed_state(packed)
                features = encode_14_planes(packed_dict)
                action_idx = move_to_action_index(moves[ply], state)
                if action_idx is not None:
                    all_features.append(features)
                    all_actions.append(action_idx)
                    all_game_ids.append(game_id)
            game_id += 1

    # Self-play games
    if rl_db.exists():
        from titanium_training.store.move_codec import moves_from_row
        conn = sqlite3.connect(str(rl_db))
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT moves, moves_bin, outcome FROM games").fetchall()
        conn.close()
        print(f"  self-play: {len(rows)} games", flush=True)
        for row in rows:
            moves = moves_from_row(row["moves"], row["moves_bin"])
            try:
                states = replay_game(moves)
            except Exception:
                continue
            for ply in range(min_ply, min(max_ply + 1, len(states) - 1)):
                state = states[ply]
                packed = position_state_to_packed(state)
                packed_dict = decode_packed_state(packed)
                features = encode_14_planes(packed_dict)
                action_idx = move_to_action_index(moves[ply], state)
                if action_idx is not None:
                    all_features.append(features)
                    all_actions.append(action_idx)
                    all_game_ids.append(game_id)
            game_id += 1

    features = np.stack(all_features) if all_features else np.zeros((0, N_FEATURES), dtype=np.float32)
    actions = np.array(all_actions, dtype=np.int64)
    game_ids = np.array(all_game_ids, dtype=np.int32)
    return features, actions, game_ids


# ── Training ─────────────────────────────────────────────────────────────────

def train(model: ConvPolicyHead, features: np.ndarray, actions: np.ndarray,
          game_ids: np.ndarray, epochs: int, batch_size: int, lr: float,
          weight_decay: float, warmup: int, val_game_frac: float = 0.15) -> dict:
    """Train with cross-entropy on played moves, game-based split."""

    # Game-based train/val split
    unique_games = np.unique(game_ids)
    rng = np.random.RandomState(42)
    rng.shuffle(unique_games)
    n_val_games = max(1, int(len(unique_games) * val_game_frac))
    val_games = set(unique_games[:n_val_games].tolist())
    is_val = np.fromiter((int(g) in val_games for g in game_ids), dtype=bool, count=len(game_ids))
    tr_idx = np.flatnonzero(~is_val)
    va_idx = np.flatnonzero(is_val)
    print(f"  train {len(tr_idx):,} positions  val {len(va_idx):,} positions", flush=True)
    print(f"  train {len(unique_games) - n_val_games} games  val {n_val_games} games", flush=True)

    features_t = torch.from_numpy(features)
    actions_t = torch.from_numpy(actions)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, math.ceil(len(tr_idx) / batch_size))
    total_steps = steps_per_epoch * epochs

    def lr_at(step):
        if step < warmup:
            return lr * step / max(1, warmup)
        p = (step - warmup) / max(1, total_steps - warmup)
        return lr * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    @torch.no_grad()
    def evaluate(idx):
        model.eval()
        tot_loss = 0.0
        tot_top1 = 0.0
        n = 0
        for i in range(0, len(idx), batch_size):
            s = idx[i:i + batch_size]
            logits = model(features_t[s])
            loss = torch.nn.functional.cross_entropy(logits, actions_t[s])
            tot_loss += loss.item() * len(s)
            pred = logits.argmax(dim=1)
            tot_top1 += (pred == actions_t[s]).float().sum().item()
            n += len(s)
        model.train()
        return tot_loss / n, tot_top1 / n

    best_val_loss = float("inf")
    best_state = None
    step = 0

    for ep in range(epochs):
        perm = np.random.permutation(tr_idx)
        run_loss = 0.0
        run_count = 0

        for i in range(0, len(perm), batch_size):
            s = perm[i:i + batch_size]
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            logits = model(features_t[s])
            loss = torch.nn.functional.cross_entropy(logits, actions_t[s])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run_loss += loss.item() * len(s)
            run_count += len(s)
            step += 1

        vl, vt1 = evaluate(va_idx)
        print(f"  epoch {ep + 1:>3}  train {run_loss / run_count:.4f}  "
              f"val {vl:.4f}  top1 {vt1 * 100:.1f}%", flush=True)
        if vl < best_val_loss - 1e-5:
            best_val_loss = vl
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    vl, vt1 = evaluate(va_idx)
    print(f"BEST val {vl:.4f}  top1 {vt1 * 100:.1f}%", flush=True)

    return {"val_loss": vl, "top1": vt1}


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--channels", type=int, default=48, help="Conv channels")
    ap.add_argument("--blocks", type=int, default=4, help="Residual blocks")
    ap.add_argument("--head-channels", type=int, default=4, help="Policy head bottleneck")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--seed", type=int, default=20260804)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads() // 2))

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract training data
    print("Extracting training data...", flush=True)
    t0 = time.time()
    features, actions, game_ids = extract_training_data(ARENA_DB, RL_GAMES_DB)
    print(f"  {len(features):,} (position, move) pairs in {time.time() - t0:.1f}s", flush=True)

    if len(features) < 1000:
        print("Too few positions, aborting.", flush=True)
        return 1

    # 2. Create model
    model = ConvPolicyHead(
        n_planes=POLICY_PLANES,
        n_channels=args.channels,
        n_blocks=args.blocks,
        head_channels=args.head_channels,
    )
    params = count_params(model)
    macs = count_macs(model)
    print(f"\nModel: {args.blocks} blocks × {args.channels} ch, head {args.head_channels} ch", flush=True)
    print(f"  params: {params:,}", flush=True)
    print(f"  MACs: {macs:,} ({macs / 345_000:.1f}× current MLP)", flush=True)

    # 3. Train
    print(f"\nTraining ({args.epochs} epochs, lr={args.lr}, batch={args.batch})...", flush=True)
    metrics = train(model, features, actions, game_ids,
                    epochs=args.epochs, batch_size=args.batch,
                    lr=args.lr, weight_decay=args.weight_decay,
                    warmup=args.warmup)

    # 4. Export
    blob_path = args.out_dir / "conv_policy_v2.bin"
    write_blob_v2(model, blob_path)

    ckpt_path = args.out_dir / "conv_policy_v2.pt"
    torch.save({
        "arch": "conv_policy_v2",
        "n_planes": POLICY_PLANES,
        "n_channels": args.channels,
        "n_blocks": args.blocks,
        "head_channels": args.head_channels,
        "n_actions": N_ACTIONS,
        "state_dict": model.state_dict(),
        **metrics,
    }, ckpt_path)
    print(f"wrote {ckpt_path}", flush=True)

    meta = {
        "arch": "conv_policy_v2",
        "channels": args.channels,
        "blocks": args.blocks,
        "head_channels": args.head_channels,
        "params": params,
        "macs": macs,
        "n_positions": len(features),
        **metrics,
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {args.out_dir / 'metrics.json'}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
