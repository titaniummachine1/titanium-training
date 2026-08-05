#!/usr/bin/env python3
"""RL flywheel for the convolutional policy head.

Each iteration:
1. Run 8 self-play games in parallel (8 threads, one per game)
2. Extract (position, move_played) pairs from ALL game databases
3. Train the conv policy head with cross-entropy on played moves
4. Export the updated blob
5. Repeat until val loss stops improving (patience=3)

Usage:
    python training/tools/policy_head/policy_flywheel.py
    python training/tools/policy_head/policy_flywheel.py --iterations 10 --games-per-iter 8 --threads 8
"""
from __future__ import annotations

import argparse, json, math, os, sqlite3, struct, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO / "training"))

from titanium_training.store.move_codec import moves_from_row, pack_moves
from titanium_training.store.state import replay_game, PositionState

POLICY_PLANES = 14
N_FEATURES = POLICY_PLANES * 81
N_ACTIONS = 209
DIST_NORM = 20.0
PACKED_LEN = 24
BLOB_MAGIC_V2 = 0x504F4C32

ENGINE_BIN = _REPO / "engine" / "target" / "release" / "titanium.exe"
DEFAULT_WEIGHTS = _REPO / "engine" / "src" / "weights" / "net_weights.bin"
ARENA_DB = _REPO / "training" / "runs" / "arena_games2.db"
RL_GAMES_DB = _REPO / "training" / "runs" / "rl_dist_flywheel" / "rl_games.db"
OUT_DIR = _REPO / "training" / "runs" / "conv_policy_flywheel"


def decode_packed_state(data):
    return {"p0_cell": data[1], "p1_cell": data[2], "p0_walls": data[3],
            "p1_walls": data[4], "side_to_move": data[5],
            "hw": struct.unpack_from("<Q", data, 8)[0],
            "vw": struct.unpack_from("<Q", data, 16)[0]}


def position_state_to_packed(state):
    p = bytearray(PACKED_LEN)
    p[0] = 1; p[1] = state.player0_cell; p[2] = state.player1_cell
    p[3] = state.player0_walls; p[4] = state.player1_walls; p[5] = state.side_to_move
    struct.pack_into("<Q", p, 8, state.horizontal_walls)
    struct.pack_into("<Q", p, 16, state.vertical_walls)
    return bytes(p)


def bfs_dist_field(goal_row, hw, vw):
    dist = np.full(81, 255, dtype=np.uint8)
    hw_set, vw_set = set(), set()
    for s in range(64):
        sr, sc = s // 8, s % 8
        if hw & (1 << s): hw_set.add((sr, sc))
        if vw & (1 << s): vw_set.add((sr, sc))
    frontier = [goal_row * 9 + c for c in range(9)]
    for c in frontier: dist[c] = 0
    while frontier:
        nxt = []
        for cell in frontier:
            r, c = cell // 9, cell % 9; d = dist[cell]
            if r > 0 and (r-1, c) not in hw_set:
                n = (r-1)*9+c
                if dist[n] > d+1: dist[n] = d+1; nxt.append(n)
            if r < 8 and (r, c) not in hw_set:
                n = (r+1)*9+c
                if dist[n] > d+1: dist[n] = d+1; nxt.append(n)
            if c < 8 and (r, c) not in vw_set:
                n = r*9+c+1
                if dist[n] > d+1: dist[n] = d+1; nxt.append(n)
            if c > 0 and (r, c-1) not in vw_set:
                n = r*9+c-1
                if dist[n] > d+1: dist[n] = d+1; nxt.append(n)
        frontier = nxt
    return dist


def encode_14_planes(packed):
    f = np.zeros(N_FEATURES, dtype=np.float32)
    me = packed["side_to_move"]; opp = 1 - me
    ci = lambda p, c: p*81 + (c if me == 0 else 80-c)
    si = lambda p, s: p*81 + ((s if me == 0 else 63-s)//8)*9 + ((s if me == 0 else 63-s)%8)
    own = packed["p0_cell"] if me == 0 else packed["p1_cell"]
    opo = packed["p1_cell"] if me == 0 else packed["p0_cell"]
    f[ci(0, own)] = 1.0; f[ci(1, opo)] = 1.0
    hw, vw = packed["hw"], packed["vw"]
    for s in range(64):
        if hw & (1 << s): f[si(2, s)] = 1.0
        if vw & (1 << s): f[si(3, s)] = 1.0
    f[4*81:5*81] = (packed["p0_walls"] if me == 0 else packed["p1_walls"]) / 10.0
    f[5*81:6*81] = (packed["p1_walls"] if me == 0 else packed["p0_walls"]) / 10.0
    f[6*81:7*81] = 1.0
    og = 8 if me == 0 else 0; oog = 0 if me == 0 else 8
    od = bfs_dist_field(og, hw, vw); opd = bfs_dist_field(oog, hw, vw)
    for c in range(81):
        f[ci(7, c)] = 1.0 if od[c] == 255 else min(od[c], DIST_NORM)/DIST_NORM
        f[ci(8, c)] = 1.0 if opd[c] == 255 else min(opd[c], DIST_NORM)/DIST_NORM
    for s in range(64):
        sr, sc = s//8, s%8
        if not (hw & (1 << s)) and not (vw & (1 << s) or (sc > 0 and vw & (1 << (s-1)))): f[si(11, s)] = 1.0
        if not (vw & (1 << s)) and not (hw & (1 << s) or (sr > 0 and hw & (1 << (s-8)))): f[si(12, s)] = 1.0
    dp, dq = int(od[own]), int(opd[opo])
    f[13*81:14*81] = 0.0 if (dp == 255 or dq == 255) else max(-1.0, min(1.0, (dq-dp)/DIST_NORM))
    return f


def move_to_action_index(move):
    move = move.strip().lower()
    if len(move) < 2: return None
    if move[-1] in "hv":
        col = ord(move[0]) - ord('a'); row = int(move[1:-1]) - 1
        if not (0 <= col <= 7 and 0 <= row <= 7): return None
        return 81 + row*8+col if move[-1] == 'h' else 145 + row*8+col
    col = ord(move[0]) - ord('a'); row = int(move[1:]) - 1
    if not (0 <= col <= 8 and 0 <= row <= 8): return None
    return row * 9 + col


class ConvPolicyHead(nn.Module):
    def __init__(self, n_planes=14, n_channels=64, n_blocks=6, head_channels=8, n_actions=N_ACTIONS, dropout=0.15):
        super().__init__()
        self.n_planes = n_planes
        self.n_channels, self.n_blocks = n_channels, n_blocks
        self.head_channels, self.n_actions = head_channels, n_actions
        self.dropout = dropout
        self.conv0 = nn.Conv2d(n_planes, n_channels, 3, padding=1, bias=True)
        self.blocks = nn.ModuleList([nn.ModuleDict({
            "conv1": nn.Conv2d(n_channels, n_channels, 1, bias=True),
            "conv2": nn.Conv2d(n_channels, n_channels, 1, bias=True),
        }) for _ in range(n_blocks)])
        self.head_conv = nn.Conv2d(n_channels, head_channels, 1, bias=True)
        self.head_fc = nn.Linear(head_channels * 81, n_actions, bias=True)
        self.drop = nn.Dropout2d(dropout)

    def forward(self, x):
        x = x.view(x.shape[0], self.n_planes, 9, 9)
        x = torch.relu(self.conv0(x))
        for b in self.blocks:
            r = x; x = torch.relu(b["conv1"](x)); x = self.drop(x); x = b["conv2"](x); x = x + r
        x = torch.relu(self.head_conv(x))
        x = self.drop(x)
        return self.head_fc(x.reshape(x.shape[0], -1))


def read_blob_v2(path, model):
    """Load weights from a blob written by write_blob_v2 into model (in-place)."""
    with open(path, "rb") as f:
        header = struct.unpack("<IIIIII", f.read(24))
        magic, n_planes, n_channels, n_blocks, head_channels, n_actions = header
        if magic != BLOB_MAGIC_V2:
            raise ValueError(f"bad magic 0x{magic:08X} in {path}")
        layers = [model.conv0] + [b[k] for b in model.blocks for k in ["conv1", "conv2"]] + [model.head_conv, model.head_fc]
        for layer in layers:
            w_bytes = f.read(layer.weight.numel() * 4)
            b_bytes = f.read(layer.bias.numel() * 4)
            w = torch.from_numpy(np.frombuffer(w_bytes, dtype=np.float32).reshape(layer.weight.shape))
            b = torch.from_numpy(np.frombuffer(b_bytes, dtype=np.float32).reshape(layer.bias.shape))
            layer.weight.data.copy_(w)
            layer.bias.data.copy_(b)
    print(f"  loaded weights from {path}", flush=True)


def write_blob_v2(model, path):
    with open(path, "wb") as f:
        f.write(struct.pack("<IIIIII", BLOB_MAGIC_V2, model.n_planes,
                            model.n_channels, model.n_blocks, model.head_channels, model.n_actions))
        for layer in [model.conv0] + [b[k] for b in model.blocks for k in ["conv1", "conv2"]] + [model.head_conv, model.head_fc]:
            f.write(layer.weight.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(layer.bias.detach().cpu().numpy().astype(np.float32).tobytes())
    print(f"  wrote {path} ({path.stat().st_size:,} bytes)", flush=True)


def run_self_play(weights_path, n_games, time_per_move, out_db, tag, threads=8):
    env = os.environ.copy()
    env["TITANIUM_NET_WEIGHTS_PATH"] = str(weights_path.resolve())
    env["TITANIUM_BOOK_MODE"] = "off"
    cmd = [str(ENGINE_BIN), "match", "--a", "titanium-rl", "--b", "titanium-rl",
           "--games", str(n_games), "--threads", str(threads),
           "--time", str(time_per_move), "--dump-games"]
    print(f"  self-play: {n_games} games @ {time_per_move}s/move ({threads} threads)...", flush=True)
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, env=env, cwd=str(_REPO), timeout=7200)
    stdout = result.stdout.decode("utf-8", errors="replace")
    if result.returncode != 0:
        print(f"  self-play FAILED (rc={result.returncode})", flush=True)
        print(f"  stderr: {result.stderr.decode()[:500]}", flush=True)
        return 0
    games = []
    lines = stdout.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip().startswith("GAME "):
            moves = lines[i].split()[1:]
            r = lines[i+1].strip() if i+1 < len(lines) else ""
            if r.startswith("RESULT "):
                rc = r.split()[1]
                if rc in ("W", "B"): games.append((moves, 1 if rc == "W" else -1))
            i += 2
        else: i += 1
    print(f"  generated {len(games)} games in {time.time()-t0:.0f}s", flush=True)
    out_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(out_db))
    conn.executescript("CREATE TABLE IF NOT EXISTS sources(id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);"
                       "CREATE TABLE IF NOT EXISTS games(id INTEGER PRIMARY KEY, src_id INTEGER NOT NULL,"
                       " outcome INTEGER NOT NULL, moves TEXT NOT NULL, moves_bin BLOB);"
                       "CREATE INDEX IF NOT EXISTS idx_games_src ON games(src_id);")
    sr = conn.execute("SELECT id FROM sources WHERE name=?", (tag,)).fetchone()
    sid = sr[0] if sr else conn.execute("INSERT INTO sources(name) VALUES(?)", (tag,)).lastrowid
    for moves, outcome in games:
        try:
            blob = pack_moves(moves)
            conn.execute("INSERT INTO games(src_id,outcome,moves,moves_bin) VALUES(?,?,'',?)", (sid, outcome, blob))
        except ValueError:
            conn.execute("INSERT INTO games(src_id,outcome,moves,moves_bin) VALUES(?,?,?,NULL)", (sid, outcome, " ".join(moves)))
    conn.commit(); conn.close()
    return len(games)


def extract_all_data(arena_db, rl_db, min_ply=2, max_ply=150, recent_n=None):
    """Extract training data. If recent_n is set, only use the last N self-play games (sliding window)."""
    all_features, all_actions, all_game_ids = [], [], []
    gid = 0
    for db_path, label in [(arena_db, "arena"), (rl_db, "self-play")]:
        if not db_path.exists(): continue
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        if recent_n is not None and label == "self-play":
            rows = conn.execute(
                "SELECT moves, moves_bin, outcome FROM games ORDER BY rowid DESC LIMIT ?",
                (recent_n,)).fetchall()
            print(f"    {label}: {len(rows)} games (recent {recent_n} window)", flush=True)
        else:
            rows = conn.execute("SELECT moves, moves_bin, outcome FROM games").fetchall()
            print(f"    {label}: {len(rows)} games", flush=True)
        conn.close()
        for row in rows:
            moves = moves_from_row(row["moves"], row["moves_bin"])
            try: states = replay_game(moves)
            except Exception: continue
            for ply in range(min_ply, min(max_ply+1, len(states)-1)):
                packed = position_state_to_packed(states[ply])
                feat = encode_14_planes(decode_packed_state(packed))
                act = move_to_action_index(moves[ply])
                if act is not None:
                    all_features.append(feat); all_actions.append(act); all_game_ids.append(gid)
            gid += 1
    if not all_features:
        return np.zeros((0, N_FEATURES), dtype=np.float32), np.array([], dtype=np.int64), np.array([], dtype=np.int32)
    return np.stack(all_features), np.array(all_actions, dtype=np.int64), np.array(all_game_ids, dtype=np.int32)


def train_model(model, features, actions, game_ids, epochs, batch_size, lr, weight_decay, warmup, patience=3, label_smoothing=0.0):
    unique = np.unique(game_ids)
    rng = np.random.RandomState(42); rng.shuffle(unique)
    n_val = max(1, int(len(unique) * 0.15))
    val_games = set(unique[:n_val].tolist())
    is_val = np.fromiter((int(g) in val_games for g in game_ids), dtype=bool, count=len(game_ids))
    tr = np.flatnonzero(~is_val); va = np.flatnonzero(is_val)
    print(f"    train {len(tr):,}  val {len(va):,}  ({len(unique)-n_val} train games, {n_val} val games)", flush=True)
    ft = torch.from_numpy(features); at = torch.from_numpy(actions)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, math.ceil(len(tr)/batch_size)) * epochs
    def lr_at(s):
        if s < warmup: return lr * s / max(1, warmup)
        p = (s-warmup) / max(1, total_steps-warmup)
        return lr * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    @torch.no_grad()
    def evaluate(idx):
        model.eval(); tl = tt = n = 0.0
        for i in range(0, len(idx), batch_size):
            s = idx[i:i+batch_size]
            lg = model(ft[s]); loss = torch.nn.functional.cross_entropy(lg, at[s])
            tl += loss.item()*len(s); tt += (lg.argmax(1) == at[s]).float().sum().item(); n += len(s)
        model.train(); return tl/n, tt/n
    best_vl, best_state, bad_count = float("inf"), None, 0
    step = 0
    for ep in range(epochs):
        perm = np.random.permutation(tr); rl = rc = 0.0
        for i in range(0, len(perm), batch_size):
            s = perm[i:i+batch_size]
            for g in opt.param_groups: g["lr"] = lr_at(step)
            lg = model(ft[s]); loss = torch.nn.functional.cross_entropy(lg, at[s], label_smoothing=label_smoothing)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            rl += loss.item()*len(s); rc += len(s); step += 1
        vl, vt = evaluate(va)
        print(f"    epoch {ep+1:>3}  train {rl/rc:.4f}  val {vl:.4f}  top1 {vt*100:.1f}%", flush=True)
        if vl < best_vl - 1e-5:
            best_vl = vl; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}; bad_count = 0
        else:
            bad_count += 1
            if bad_count >= patience:
                print(f"    early stopping at epoch {ep+1} (patience={patience})", flush=True)
                break
    if best_state: model.load_state_dict(best_state)
    vl, vt = evaluate(va)
    print(f"    BEST val {vl:.4f}  top1 {vt*100:.1f}%", flush=True)
    return {"val_loss": vl, "top1": vt}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--games-per-iter", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--time-per-move", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--head-channels", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--seed", type=int, default=20260804)
    ap.add_argument("--resume", action="store_true", help="Load best checkpoint from out-dir if it exists")
    ap.add_argument("--recent-games", type=int, default=200,
                    help="Only use last N self-play games for training (0=all). Prevents stale data.")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(2)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model = ConvPolicyHead(n_channels=args.channels, n_blocks=args.blocks,
                           head_channels=args.head_channels, dropout=args.dropout)
    print(f"Model: {args.blocks} blocks x {args.channels} ch, head {args.head_channels} ch, "
          f"dropout {args.dropout}, {sum(p.numel() for p in model.parameters()):,} params", flush=True)

    best_blob = args.out_dir / "policy_best.bin"
    if args.resume and best_blob.is_file():
        read_blob_v2(best_blob, model)

    history = []
    best_global_val = float("inf")
    stagnant_iters = 0
    if args.resume and (args.out_dir / "flywheel_history.json").is_file():
        try:
            history = json.loads((args.out_dir / "flywheel_history.json").read_text())
            if history:
                best_global_val = min(h["val_loss"] for h in history)
                print(f"  resumed: {len(history)} prior iterations, best val={best_global_val:.4f}", flush=True)
        except Exception:
            history = []

    for it in range(args.iterations):
        print(f"\n{'='*60}", flush=True)
        print(f"FLYWHEEL ITERATION {it+1}/{args.iterations}", flush=True)
        print(f"{'='*60}", flush=True)

        # 1. Self-play
        tag = f"policy-iter-{it:03d}"
        n_games = run_self_play(args.weights, args.games_per_iter, args.time_per_move,
                                RL_GAMES_DB, tag, threads=args.threads)
        if n_games == 0:
            print("  no games generated, skipping", flush=True)
            continue

        # 2. Extract training data (sliding window: only recent self-play + all arena)
        print("  extracting training data...", flush=True)
        t0 = time.time()
        recent_window = args.recent_games if args.recent_games > 0 else None
        features, actions, game_ids = extract_all_data(ARENA_DB, RL_GAMES_DB, recent_n=recent_window)
        print(f"  {len(features):,} positions in {time.time()-t0:.0f}s", flush=True)
        if len(features) < 1000:
            print("  too few positions, skipping training", flush=True)
            continue

        # 3. Train
        print(f"  training ({args.epochs} epochs)...", flush=True)
        metrics = train_model(model, features, actions, game_ids,
                              epochs=args.epochs, batch_size=args.batch,
                              lr=args.lr, weight_decay=args.weight_decay,
                              warmup=args.warmup, patience=args.patience,
                              label_smoothing=args.label_smoothing)

        # 4. Export
        blob = args.out_dir / f"policy_iter_{it:03d}.bin"
        write_blob_v2(model, blob)

        entry = {"iteration": it+1, "games_this_iter": n_games,
                 "total_positions": len(features), **metrics}
        history.append(entry)
        (args.out_dir / "flywheel_history.json").write_text(json.dumps(history, indent=2))
        print(f"  val_loss={metrics['val_loss']:.4f}  top1={metrics['top1']*100:.1f}%", flush=True)

        # 5. Check convergence
        if metrics["val_loss"] < best_global_val - 1e-4:
            best_global_val = metrics["val_loss"]
            stagnant_iters = 0
            best_blob = args.out_dir / "policy_best.bin"
            write_blob_v2(model, best_blob)
        else:
            stagnant_iters += 1
            print(f"  no improvement ({stagnant_iters}/{args.patience})", flush=True)
            if stagnant_iters >= args.patience:
                print(f"\nFlywheel converged after {it+1} iterations.", flush=True)
                break

    # Final export
    final_blob = args.out_dir / "policy_final.bin"
    write_blob_v2(model, final_blob)
    print(f"\nFlywheel complete. Final: {final_blob}", flush=True)
    print(f"History: {args.out_dir / 'flywheel_history.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
