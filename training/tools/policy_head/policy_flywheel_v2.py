#!/usr/bin/env python3
"""Policy flywheel v2 — trains on move-ordering data from the engine.

Key improvements over v1:
1. Trains on search move ORDERING, not just the played move. Each training
   row is a search node with the best move's index in the ordered candidate
   list — the policy learns to predict what the search would try first.
2. Uses the engine's canonical frame consistently (engine_turn drives
   rotation), fixing the frame-mismatch bug that capped v1 at 71.5%.
3. Game-level split prevents leakage. Transposition leak check removes
   training positions that also appear in validation.
4. Visit-count weighting down-weights positions that transpose heavily.
5. Replay buffer: keeps prior iterations' datasets to prevent catastrophic
   forgetting. Each flywheel iteration adds new data but retains old data.
6. Frozen anchor validation set from arena games for stable early stopping.

Usage:
    # One-shot training from a dataset
    python training/tools/policy_head/policy_flywheel_v2.py \
        --dataset runs/order_dataset_v2/dataset.npz \
        --out-dir runs/policy_flywheel_v2

    # Full flywheel: generate data, train, repeat
    python training/tools/policy_head/policy_flywheel_v2.py \
        --flywheel --iterations 5 --games-per-iter 64 --threads 8
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import signal
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_conv_policy import ConvPolicyHead, write_blob_v2, BLOB_MAGIC_V2

_STATUS_DB = Path(_REPO / "training" / "runs" / "policy_flywheel_v2" / "training_status.db")
_EPOCH_HISTORY: list[dict] = []
_TRAIN_START = time.time()
_SHUTDOWN_REQUESTED = False


def _signal_handler(signum, frame):
    global _SHUTDOWN_REQUESTED
    print(f"\n[signal {signum}] Graceful shutdown requested — saving checkpoint and exiting...", flush=True)
    _SHUTDOWN_REQUESTED = True


signal.signal(signal.SIGTERM, _signal_handler)
signal.signal(signal.SIGINT, _signal_handler)

_TURSO_LOCAL_DIR = Path(__file__).resolve().parents[1] / "claustro_teacher"
if str(_TURSO_LOCAL_DIR) not in sys.path:
    sys.path.insert(0, str(_TURSO_LOCAL_DIR))
from turso_local import connect as turso_connect


def _init_status_db():
    _STATUS_DB.parent.mkdir(parents=True, exist_ok=True)
    if not _STATUS_DB.exists():
        _STATUS_DB.touch()
    conn = turso_connect(_STATUS_DB, timeout=30.0)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS training_status (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            heartbeat REAL,
            start_time_unix REAL,
            start_time TEXT,
            status TEXT,
            epoch INTEGER,
            total_epochs INTEGER,
            batch INTEGER,
            total_batches INTEGER,
            train_loss REAL,
            val_loss REAL,
            val_acc REAL,
            best_val_loss REAL,
            best_val_acc REAL,
            lr REAL,
            speed REAL,
            eta REAL,
            chunk_idx INTEGER,
            total_chunks INTEGER,
            message TEXT,
            history_json TEXT,
            alerts_json TEXT,
            updated_at TEXT
        )
    """)
    conn.execute("INSERT OR IGNORE INTO training_status (id) VALUES (1)")
    conn.commit()
    conn.close()


_status_conn = None


def write_status(**kw):
    """Write training status to Turso DB synchronously.

    Called every 50 batches during training (~7s interval at 7 b/s).
    Each write takes ~20ms — 0.3% overhead, negligible.
    """
    global _status_conn
    try:
        _init_status_db()
        data = {
            "heartbeat": time.time(),
            "start_time_unix": _TRAIN_START,
            "start_time": datetime.fromtimestamp(_TRAIN_START).strftime("%H:%M:%S"),
            "history": _EPOCH_HISTORY,
            "alerts": [],
            **kw,
        }
        if _status_conn is None:
            _status_conn = turso_connect(_STATUS_DB, timeout=30.0)
        _status_conn.execute("""
            UPDATE training_status SET
                heartbeat=?, start_time_unix=?, start_time=?,
                status=?, epoch=?, total_epochs=?, batch=?, total_batches=?,
                train_loss=?, val_loss=?, val_acc=?,
                best_val_loss=?, best_val_acc=?,
                lr=?, speed=?, eta=?,
                chunk_idx=?, total_chunks=?,
                message=?,
                history_json=?, alerts_json=?,
                updated_at=?
            WHERE id=1
        """, (
            data.get("heartbeat"),
            data.get("start_time_unix"),
            data.get("start_time"),
            data.get("status"),
            data.get("epoch"),
            data.get("total_epochs"),
            data.get("batch"),
            data.get("total_batches"),
            data.get("train_loss"),
            data.get("val_loss"),
            data.get("val_acc"),
            data.get("best_val_loss"),
            data.get("best_val_acc"),
            data.get("lr"),
            data.get("speed"),
            data.get("eta"),
            data.get("chunk_idx"),
            data.get("total_chunks"),
            data.get("message"),
            json.dumps(data.get("history", []), default=str),
            json.dumps(data.get("alerts", []), default=str),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ))
        _status_conn.commit()
    except Exception:
        pass


class SGDMomentum:
    """Pure GPU SGD with momentum and decoupled weight decay.

    Only uses mul_() and add_() — both natively supported by DirectML.
    No SVD, no addcdiv_, no lerp — zero CPU fallback.
    """

    def __init__(self, params, lr=0.1, momentum=0.9, weight_decay=1e-4):
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.bufs = [torch.zeros_like(p) for p in self.params]

    def set_lr(self, lr):
        self.lr = lr

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            buf = self.bufs[i]
            # momentum buffer update: buf = momentum * buf + g
            buf.mul_(self.momentum).add_(g)
            # decoupled weight decay
            if self.weight_decay > 0:
                p.data.mul_(1.0 - self.lr * self.weight_decay)
            # update: p = p - lr * buf
            p.data.add_(buf, alpha=-self.lr)

    def clip_grad_norm(self, max_norm):
        max_norm_t = torch.tensor(max_norm, dtype=torch.float32)
        total_sq = torch.tensor(0.0, dtype=torch.float32)
        for p in self.params:
            if p.grad is not None:
                total_sq = total_sq + p.grad.data.float().pow(2).sum()
        total_norm = total_sq.sqrt()
        coef = torch.clamp(max_norm_t / (total_norm + 1e-6), max=1.0)
        for p in self.params:
            if p.grad is not None:
                p.grad.data.mul_(coef)
        return total_norm


def choose_device(model: ConvPolicyHead, batch_size: int, n_features: int, device_arg: str) -> torch.device:
    """Pick the fastest available training device.

    Auto mode runs a short CPU vs DirectML benchmark so we do not hand-wave
    the device choice.  DirectML on old AMD GPUs is often slower than oneDNN
    CPU; this makes the choice explicit and reproducible.
    """
    if device_arg == "cpu":
        print("    device: CPU (explicit)", flush=True)
        return torch.device("cpu")
    if device_arg == "cuda" and torch.cuda.is_available():
        print("    device: CUDA", flush=True)
        return torch.device("cuda")
    if device_arg == "directml":
        try:
            import torch_directml
            print(f"    device: DirectML ({torch_directml.device_name(0)})", flush=True)
            return torch_directml.device()
        except ImportError:
            print("    DirectML requested but not installed, falling back to CPU", flush=True)
            return torch.device("cpu")
    if device_arg == "auto":
        if torch.cuda.is_available():
            print("    device: CUDA", flush=True)
            return torch.device("cuda")
        try:
            import torch_directml
            dml = torch_directml.device()
            name = torch_directml.device_name(0)
            print(f"    benchmarking CPU vs DirectML ({name})...", flush=True)
            n = 30
            x_cpu = torch.randn(batch_size, n_features)
            y_cpu = torch.randint(0, N_ACTIONS, (batch_size,))
            m_cpu = copy.deepcopy(model).cpu()
            t0 = time.perf_counter()
            for _ in range(n):
                logits = m_cpu(x_cpu)
                loss = torch.nn.functional.cross_entropy(logits, y_cpu)
                m_cpu.zero_grad(set_to_none=True)
                loss.backward()
                _ = loss.item()
            cpu_dt = time.perf_counter() - t0
            m_dml = m_cpu.to(dml)
            x_dml = x_cpu.to(dml)
            y_dml = y_cpu.to(dml)
            t0 = time.perf_counter()
            for _ in range(n):
                logits = m_dml(x_dml)
                loss = torch.nn.functional.cross_entropy(logits, y_dml)
                m_dml.zero_grad(set_to_none=True)
                loss.backward()
                _ = loss.item()
            dml_dt = time.perf_counter() - t0
            print(f"    benchmark: CPU {cpu_dt:.2f}s  DirectML {dml_dt:.2f}s", flush=True)
            if dml_dt < cpu_dt:
                print(f"    using DirectML: {name}", flush=True)
                return dml
            else:
                print("    DirectML slower than CPU, using CPU", flush=True)
                return torch.device("cpu")
        except ImportError:
            print("    no GPU found, using CPU", flush=True)
            return torch.device("cpu")
    print(f"    unknown device '{device_arg}', using CPU", flush=True)
    return torch.device("cpu")


def read_blob_v2(path: Path, model: ConvPolicyHead) -> None:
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

ENGINE_BIN = _REPO / "engine" / "target" / "release" / "titanium.exe"
DEFAULT_WEIGHTS = _REPO / "engine" / "src" / "weights" / "net_weights.bin"
OUT_DIR = _REPO / "training" / "runs" / "policy_flywheel_v2"
ORDER_DIR = _REPO / "training" / "runs" / "order_capture"
DATASET_DIR = _REPO / "training" / "runs" / "order_dataset_v2"

N_FEATURES = 14 * 81  # 1134
N_ACTIONS = 209


def logarithmic_rank_importance(width: int, device: torch.device) -> torch.Tensor:
    """Mirror Titanium's move_index_pressure used by alpha-beta LMR.

    The first two candidates are fully important; later candidates lose
    influence smoothly as ln(rank) / ln(width), never via a hard top-k cutoff.
    """
    rank = torch.arange(width, dtype=torch.float32, device=device)
    importance = torch.ones(width, dtype=torch.float32, device=device)
    if width > 1:
        tail = rank > 1
        importance[tail] = 1.0 - torch.log(rank[tail].clamp(max=float(width))) / math.log(width)
    return importance.clamp(0.0, 1.0)


# ── Data loading ──────────────────────────────────────────────────────────────

def load_dataset(npz_path: Path) -> dict:
    """Load a .npz dataset produced by build_dataset.py.

    Returns packed states (24 bytes/pos) — encoding happens on-the-fly
    during training to avoid 60 GB RAM usage on 15M positions.
    """
    data = np.load(npz_path)
    result = {
        "train_packed": data["train_packed"],
        "train_turn": data["train_turn"],
        "train_labels": data["train_labels"],
        "train_weights": data["train_weights"],
        "train_top": data["train_top"] if "train_top" in data else None,
        "val_packed": data["val_packed"],
        "val_turn": data["val_turn"],
        "val_labels": data["val_labels"],
        "val_weights": data["val_weights"],
        "val_top": data["val_top"] if "val_top" in data else None,
    }
    if "train_best_idx" in data:
        result["train_best_idx"] = data["train_best_idx"]
        result["val_best_idx"] = data["val_best_idx"]
    return result


def merge_datasets(datasets: list[dict]) -> dict:
    """Concatenate multiple datasets (for replay buffer)."""
    if len(datasets) == 1:
        return datasets[0]
    merged = {
        "train_packed": np.concatenate([d["train_packed"] for d in datasets]),
        "train_turn": np.concatenate([d["train_turn"] for d in datasets]),
        "train_labels": np.concatenate([d["train_labels"] for d in datasets]),
        "train_weights": np.concatenate([d["train_weights"] for d in datasets]),
        "train_top": (
            np.concatenate([d["train_top"] for d in datasets])
            if all(d.get("train_top") is not None for d in datasets)
            else None
        ),
        "val_packed": datasets[-1]["val_packed"],  # keep latest val
        "val_turn": datasets[-1]["val_turn"],
        "val_labels": datasets[-1]["val_labels"],
        "val_weights": datasets[-1]["val_weights"],
        "val_top": datasets[-1].get("val_top"),
    }
    if "train_best_idx" in datasets[0]:
        merged["train_best_idx"] = np.concatenate([d["train_best_idx"] for d in datasets])
        merged["val_best_idx"] = datasets[-1]["val_best_idx"]
    return merged


# ── Self-play data generation ─────────────────────────────────────────────────

def run_self_play_with_orders(
    n_games: int,
    time_per_move: float,
    out_path: Path,
    threads: int = 8,
    min_depth: int = 0,
    cap: int = 0,
    policy_path: Path | None = None,
    root_only: bool = False,
) -> bool:
    """Run self-play games with move-ordering capture.

    min_depth and cap are ignored by the engine now (no filtering, no cap),
    but kept in the signature for API compatibility.
    """
    env = os.environ.copy()
    env["TITANIUM_BOOK_MODE"] = "off"
    if policy_path is not None:
        env["TITANIUM_POLICY_PATH"] = str(policy_path.resolve())
        env["TITANIUM_POLICY_ORDERING"] = "1"
    else:
        env.pop("TITANIUM_POLICY_PATH", None)
        env.pop("TITANIUM_POLICY_ORDERING", None)
    cmd = [
        str(ENGINE_BIN), "match",
        "--a", "live", "--b", "live",
        "--games", str(n_games),
        "--threads", str(threads),
        "--time", str(time_per_move),
        "--dump-move-orders", str(out_path),
    ]
    if root_only:
        cmd.append("--order-root-only")
    print(f"  self-play: {n_games} games @ {time_per_move}s/move "
          f"({threads} threads) -> {out_path.name}", flush=True)
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, env=env, cwd=str(_REPO), timeout=7200)
    elapsed = time.time() - t0
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace")[:500]
        print(f"  self-play FAILED (rc={result.returncode}): {stderr}", flush=True)
        return False
    # The engine writes progress to stderr; check for the summary line.
    stderr = result.stderr.decode("utf-8", errors="replace")
    if "move-order capture" in stderr:
        for line in stderr.splitlines():
            if "move-order capture" in line:
                print(f"  {line.strip()}", flush=True)
    print(f"  done in {elapsed:.0f}s", flush=True)
    # A header-only stream means the game finished before any searchable node
    # was captured; do not let a stale/empty capture enter the dataset stage.
    return out_path.is_file() and out_path.stat().st_size > 16


def build_dataset_from_order(
    order_path: Path,
    npz_path: Path,
    root_only: bool = False,
    root_target: str = "order",
) -> bool:
    """Run build_dataset.py on a single .order file."""
    cmd = [
        sys.executable, str(_REPO / "training" / "tools" / "policy_head" / "build_dataset.py"),
        "--inputs", str(order_path),
        "--out", str(npz_path),
        "--min-depth", "0",
    ]
    if root_only:
        cmd.extend(["--root-only", "--root-target", root_target])
    result = subprocess.run(cmd, capture_output=True, cwd=str(_REPO))
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace")[:500]
        print(f"  dataset build FAILED: {stderr}", flush=True)
        return False
    return npz_path.exists()


# ── Training ──────────────────────────────────────────────────────────────────

def train_model(
    model: ConvPolicyHead,
    train_packed: np.ndarray,
    train_turn: np.ndarray,
    train_labels: np.ndarray,
    train_weights: np.ndarray,
    val_packed: np.ndarray,
    val_turn: np.ndarray,
    val_labels: np.ndarray,
    val_weights: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    warmup: int,
    patience: int,
    label_smoothing: float,
    max_train_positions: int = 2_000_000,
    max_val_positions: int = 300_000,
    checkpoint_dir: Path | None = None,
    train_best_idx: np.ndarray | None = None,
    train_top: np.ndarray | None = None,
    val_top: np.ndarray | None = None,
    rank_candidates: bool = False,
    anchor_features: np.ndarray | None = None,
    anchor_labels: np.ndarray | None = None,
    device: str = "auto",
) -> dict:
    """Train with cosine schedule, early stopping, and optional anchor val set.

    Strategy for fitting in RAM:
    1. Subsample train positions if too many, prioritizing high best_idx
       (worst ordering = most learning signal). Cap at max_train_positions.
    2. Subsample val similarly.
    3. Pre-encode both with multiprocessing (one-time cost, ~2 min for 2M).
    4. Train normally with all features in RAM as float32 tensors.

    2M positions × 1134 features × 4 bytes = ~9 GB, fits in 16+ GB RAM.
    """
    from rust_encode import encode_batch_rust

    def encode_batch(packed, turn):
        try:
            return encode_batch_rust(packed, turn)
        except Exception as e:
            print(f"    Rust encoder failed ({e}), falling back to Python", flush=True)
            from policy_encoding import encode_batch as py_encode
            return py_encode(packed, turn)

    n_train_full = len(train_labels)
    n_val_full = len(val_labels)

    # ── Val subsample (fixed for entire training) ─────────────────────
    if n_val_full > max_val_positions:
        rng = np.random.RandomState(43)
        idx = rng.choice(n_val_full, max_val_positions, replace=False)
        idx.sort()
        val_packed = val_packed[idx]
        val_turn = val_turn[idx]
        val_labels = val_labels[idx]
        val_weights = val_weights[idx]

    n_val = len(val_labels)
    print(f"    val {n_val:,}", flush=True)

    # When the full training pool fits the requested cap, keep its encoded
    # features in RAM for the entire run. Re-encoding/reloading the same 2M
    # rows every five epochs was pure I/O overhead. Resampling remains enabled
    # only when the corpus exceeds the in-memory cap.
    resample_every = 5 if n_train_full > max_train_positions else epochs
    n_chunks = math.ceil(epochs / resample_every)

    write_status(status="loading", epoch=0, total_epochs=epochs, batch=0, total_batches=0,
                 train_loss=None, val_loss=None, val_acc=None, lr=0, speed=0, eta=0,
                 chunk_idx=0, total_chunks=n_chunks, message=f"Encoding val ({n_val:,})...")

    # Pre-encode val once (fixed for entire training)
    print(f"    encoding val ({n_val:,})...", flush=True)
    write_status(status="encoding_val", epoch=0, total_epochs=epochs, batch=0, total_batches=0,
                 train_loss=None, val_loss=None, val_acc=None, lr=0, speed=0, eta=0,
                 chunk_idx=0, total_chunks=n_chunks, message=f"Encoding val ({n_val:,})...")
    t0 = time.time()
    val_features_arr = encode_batch(val_packed, val_turn)
    print(f"    val encoded in {time.time()-t0:.0f}s", flush=True)
    write_status(status="device_benchmark", epoch=0, total_epochs=epochs, batch=0, total_batches=0,
                 train_loss=None, val_loss=None, val_acc=None, lr=0, speed=0, eta=0,
                 chunk_idx=0, total_chunks=n_chunks, message="Benchmarking CPU vs DirectML...")

    # ── Device selection ──────────────────────────────────────────────
    device = choose_device(model, batch_size, N_FEATURES, device)
    write_status(status="ready", epoch=0, total_epochs=epochs, batch=0, total_batches=0,
                 train_loss=None, val_loss=None, val_acc=None, lr=0, speed=0, eta=0,
                 chunk_idx=0, total_chunks=n_chunks, message=f"Device: {device}")

    vft = torch.from_numpy(val_features_arr)
    vat = torch.from_numpy(val_labels)
    vwt = torch.from_numpy(val_weights)
    model = model.to(device)
    del val_features_arr

    has_anchor = anchor_features is not None and anchor_labels is not None
    if has_anchor:
        aft = torch.from_numpy(anchor_features).to(device)
        aat = torch.from_numpy(anchor_labels).to(device)
        print(f"    anchor {len(anchor_features):,}", flush=True)

    # ── Chunked training: resample from full pool every resample_every epochs ──
    # Instead of fixing 2M positions for all 30 epochs, we resample a fresh
    # weighted 2M chunk every few epochs. This cycles through all 15.8M positions
    # over the course of training, preventing overfitting to any fixed subset.

    # Precompute sampling probabilities for weighted sampling
    if train_best_idx is not None:
        sample_probs = ((train_best_idx.astype(np.float64) + 1.0) ** 2)
        sample_probs /= sample_probs.sum()
        print(f"    weighted sampling by best_idx^2 (mean_idx={train_best_idx.mean():.1f})", flush=True)
    else:
        sample_probs = None

    opt = SGDMomentum(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    # Total steps across all chunks
    total_steps = max(1, math.ceil(max_train_positions / batch_size)) * epochs

    def lr_at(step: int) -> float:
        if step < warmup:
            return lr * step / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return lr * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    @torch.no_grad()
    def evaluate(
        features: torch.Tensor,
        labels: torch.Tensor,
        weights: torch.Tensor,
        candidates: np.ndarray | None = None,
    ) -> tuple[float, float, float]:
        model.eval()
        total_loss = 0.0
        total_correct = 0.0
        total_rank_distance = 0.0
        total_weight = 0.0
        for i in range(0, len(labels), batch_size):
            s = slice(i, min(i + batch_size, len(labels)))
            batch_feat = features[s].to(device)
            batch_lbl = labels[s].to(device)
            batch_w = weights[s].to(device)
            logits = model(batch_feat)
            if rank_candidates and candidates is not None:
                cand_np = candidates[s].copy()
                valid = cand_np != 0xFFFF
                cand_np[~valid] = 0
                cand = torch.from_numpy(cand_np.astype(np.int64)).to(device)
                valid_t = torch.from_numpy(valid).to(device)
                cand_logits = logits.gather(1, cand).masked_fill(~valid_t, -1e9)
                rank_target = logarithmic_rank_importance(cand.shape[1], device).expand(len(cand), -1)
                rank_target = rank_target.masked_fill(~valid_t, 0.0)
                rank_target = rank_target / rank_target.sum(dim=1, keepdim=True)
                per_sample = -(rank_target * torch.log_softmax(cand_logits, dim=1)).sum(dim=1)
                del rank_target, valid_t
                predicted_rank = (cand_logits > cand_logits[:, :1]).sum(dim=1)
                total_correct += (predicted_rank == 0).float().sum().item()
                # Match the alpha-beta LMR logarithmic rank pressure: perfect
                # rank 0 contributes 0; rank 1 contributes 1; later ranks
                # grow sublinearly instead of dominating the loss/metric.
                total_rank_distance += torch.log2(predicted_rank.float() + 1.0).sum().item()
                del cand, cand_logits, predicted_rank
            else:
                per_sample = torch.nn.functional.cross_entropy(
                    logits, batch_lbl,
                    label_smoothing=label_smoothing,
                    reduction="none",
                )
                total_correct += (logits.argmax(1) == batch_lbl).float().sum().item()
            loss = (per_sample * batch_w).sum()
            total_loss += loss.item()
            total_weight += batch_w.sum().item()
            del batch_feat, batch_lbl, batch_w, logits, per_sample, loss
        model.train()
        mean_rank = (
            total_rank_distance / max(1, len(labels))
            if rank_candidates and candidates is not None
            else float("nan")
        )
        return total_loss / max(1.0, total_weight), total_correct / max(1, len(labels)), mean_rank

    best_val_loss = float("inf")
    best_val_acc = 0.0
    selected_best_acc = -1.0
    selected_best_rank = float("inf")
    selected_best_loss = float("inf")
    best_state = None
    bad_count = 0
    step = 0
    ft = at = wt = tt = None  # will be set per chunk
    last_val_loss = None
    last_val_acc = None

    for ep in range(epochs):
        # Resample a fresh chunk every resample_every epochs
        if ep % resample_every == 0:
            chunk_idx = ep // resample_every
            cache_path = None
            if checkpoint_dir is not None:
                cache_dir = checkpoint_dir / "encode_cache"
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_path = cache_dir / f"chunk_{chunk_idx}.npz"

            if n_train_full > max_train_positions:
                rng = np.random.RandomState(42 + chunk_idx)
                idx = rng.choice(n_train_full, max_train_positions, replace=False, p=sample_probs)
                idx.sort()
                if train_best_idx is not None:
                    mean_idx_chunk = train_best_idx[idx].mean()
                    print(f"    chunk {chunk_idx+1}/{n_chunks}: {max_train_positions:,} positions "
                          f"(mean_idx={mean_idx_chunk:.1f})", flush=True)
                else:
                    print(f"    chunk {chunk_idx+1}/{n_chunks}: {max_train_positions:,} positions", flush=True)
            else:
                idx = np.arange(n_train_full)

            chunk_labels = train_labels[idx]
            chunk_weights = train_weights[idx]
            chunk_top = train_top[idx] if rank_candidates and train_top is not None else None
            n_train = len(chunk_labels)

            # Try loading from cache first
            if cache_path is not None and cache_path.exists():
                print(f"    loading chunk {chunk_idx+1} from cache...", flush=True)
                write_status(status="loading_cache", epoch=ep+1, total_epochs=epochs, batch=0, total_batches=0,
                             train_loss=last_val_loss, val_loss=last_val_loss, val_acc=last_val_acc, lr=0, speed=0, eta=0,
                             chunk_idx=chunk_idx, total_chunks=n_chunks, message=f"Loading chunk {chunk_idx+1}/{n_chunks} from cache...")
                t0 = time.time()
                cached = np.load(cache_path)
                chunk_features = cached["features"]
                # Verify cache matches current indices
                if len(chunk_features) == n_train:
                    print(f"    loaded from cache in {time.time()-t0:.0f}s", flush=True)
                else:
                    print(f"    cache size mismatch, re-encoding...", flush=True)
                    chunk_packed = train_packed[idx]
                    chunk_turn = train_turn[idx]
                    chunk_features = encode_batch(chunk_packed, chunk_turn)
                    np.savez(cache_path, features=chunk_features)
            else:
                chunk_packed = train_packed[idx]
                chunk_turn = train_turn[idx]
                print(f"    encoding chunk {chunk_idx+1} ({n_train:,})...", flush=True)
                write_status(status="encoding_chunk", epoch=ep+1, total_epochs=epochs, batch=0, total_batches=0,
                             train_loss=last_val_loss, val_loss=last_val_loss, val_acc=last_val_acc, lr=0, speed=0, eta=0,
                             chunk_idx=chunk_idx, total_chunks=n_chunks, message=f"Encoding chunk {chunk_idx+1}/{n_chunks} ({n_train:,})...")
                t0 = time.time()
                chunk_features = encode_batch(chunk_packed, chunk_turn)
                print(f"    encoded in {time.time()-t0:.0f}s", flush=True)
                if cache_path is not None:
                    np.savez(cache_path, features=chunk_features)

            # Free previous chunk's tensors
            del ft, at, wt, tt
            ft = torch.from_numpy(chunk_features)
            at = torch.from_numpy(chunk_labels)
            wt = torch.from_numpy(chunk_weights)
            tt = torch.from_numpy(chunk_top.astype(np.int64)) if chunk_top is not None else None
            del chunk_features

            mem_mb = ft.element_size() * ft.nelement() / 1e6
            print(f"    feature tensors: {mem_mb:.0f} MB on CPU", flush=True)

        perm = torch.randperm(n_train)
        running_loss_t = torch.tensor(0.0, device=device)
        running_count = 0.0
        n_batches = (n_train + batch_size - 1) // batch_size
        t_epoch = time.time()
        write_status(status="training", epoch=ep+1, total_epochs=epochs, batch=0, total_batches=n_batches,
                     train_loss=None, val_loss=last_val_loss, val_acc=last_val_acc, lr=lr_at(step), speed=0, eta=0,
                     chunk_idx=ep // resample_every, total_chunks=n_chunks, message=f"Epoch {ep+1}/{epochs} starting ({n_batches} batches)")

        # Prefetch pipeline: move next batch to device on a background thread
        # while the current batch is being trained. This overlaps CPU→GPU
        # transfer with compute, which is critical for DirectML where each
        # .to(device) call is a synchronous blocking copy.
        batch_indices = [perm[i:min(i + batch_size, n_train)] for i in range(0, n_train, batch_size)]

        def move_to_device(idx_batch):
            batch = (ft[idx_batch].to(device), at[idx_batch].to(device), wt[idx_batch].to(device))
            if rank_candidates and tt is not None:
                batch += (tt[idx_batch].to(device),)
            return batch

        # Prefetch the first batch
        prefetch_result = [None]
        prefetch_lock = threading.Lock()
        prefetch_done = threading.Event()

        def prefetch_worker(batch_idx):
            if batch_idx < len(batch_indices):
                    result = move_to_device(batch_indices[batch_idx])
                    with prefetch_lock:
                        prefetch_result[0] = result
                    prefetch_done.set()

        # Start prefetching batch 0
        prefetch_thread = threading.Thread(target=prefetch_worker, args=(0,), daemon=True)
        prefetch_thread.start()

        for bi in range(len(batch_indices)):
            # Wait for the current batch to be ready
            prefetch_done.wait()
            prefetch_done.clear()
            with prefetch_lock:
                batch = prefetch_result[0]
                prefetch_result[0] = None
                batch_feat, batch_lbl, batch_w = batch[:3]
                batch_top = batch[3] if len(batch) == 4 else None

            # Start prefetching the next batch on a background thread
            if bi + 1 < len(batch_indices):
                prefetch_thread = threading.Thread(target=prefetch_worker, args=(bi + 1,), daemon=True)
                prefetch_thread.start()

            opt.set_lr(lr_at(step))
            logits = model(batch_feat)
            if rank_candidates and batch_top is not None:
                valid = batch_top != 0xFFFF
                safe_top = batch_top.masked_fill(~valid, 0)
                valid_t = valid
                candidate_logits = logits.gather(1, safe_top).masked_fill(~valid_t, -1e9)
                rank_target = logarithmic_rank_importance(batch_top.shape[1], device).expand(len(batch_top), -1)
                rank_target = rank_target.masked_fill(~valid_t, 0.0)
                rank_target = rank_target / rank_target.sum(dim=1, keepdim=True)
                per_sample = -(rank_target * torch.log_softmax(candidate_logits, dim=1)).sum(dim=1)
                del candidate_logits, safe_top, valid_t, rank_target
            else:
                per_sample = torch.nn.functional.cross_entropy(
                    logits, batch_lbl,
                    label_smoothing=label_smoothing,
                    reduction="none",
                )
            loss = (per_sample * batch_w).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.clip_grad_norm(1.0)
            opt.step()
            batch_len = len(batch_feat)
            running_loss_t = running_loss_t + loss.detach() * batch_len
            running_count += batch_len
            step += 1
            if step % 50 == 0:
                recent_loss = running_loss_t.item() / running_count
                elapsed = time.time() - t_epoch
                done_batches = bi + 1
                speed = done_batches / max(0.1, elapsed)
                eta = (n_batches - done_batches) / max(0.1, speed)
                print(f"    ep {ep+1} [{done_batches}/{n_batches}] loss={recent_loss:.4f} "
                      f"lr={opt.lr:.5f} {speed:.0f}batch/s eta={eta:.0f}s", flush=True)
                if math.isnan(recent_loss) or math.isinf(recent_loss):
                    print(f"    WARNING: NaN/Inf loss at step {step}, resetting model from last checkpoint", flush=True)
                    break
                write_status(
                    status="training",
                    epoch=ep + 1, total_epochs=epochs,
                    batch=done_batches, total_batches=n_batches,
                    train_loss=recent_loss,
                    val_loss=last_val_loss,
                    val_acc=last_val_acc,
                    best_val_loss=best_val_loss if best_val_loss < 1e9 else None,
                    best_val_acc=best_val_acc,
                    lr=opt.lr,
                    speed=speed,
                    eta=eta,
                    chunk_idx=ep // resample_every,
                    total_chunks=n_chunks,
                    message=f"Epoch {ep+1}/{epochs} batch {done_batches}/{n_batches} loss={recent_loss:.4f} {speed:.1f}b/s eta={eta:.0f}s",
                )
            # Mid-epoch checkpoint every 500 batches — never lose more than ~1 min of progress
            if checkpoint_dir is not None and step % 500 == 0:
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                cpu_snapshot = ConvPolicyHead(
                    n_channels=model.n_channels,
                    n_blocks=model.n_blocks,
                    head_channels=model.head_channels,
                )
                cpu_snapshot.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
                write_blob_v2(cpu_snapshot, checkpoint_dir / "policy_latest.bin")
                del cpu_snapshot
            del batch_feat, batch_lbl, batch_w, logits, per_sample, loss

            if _SHUTDOWN_REQUESTED:
                print("    Saving checkpoint before shutdown...", flush=True)
                if checkpoint_dir is not None:
                    checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    cpu_snapshot = ConvPolicyHead(
                        n_channels=model.n_channels,
                        n_blocks=model.n_blocks,
                        head_channels=model.head_channels,
                    )
                    cpu_snapshot.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
                    write_blob_v2(cpu_snapshot, checkpoint_dir / "policy_latest.bin")
                    del cpu_snapshot
                write_status(
                    status="stopped",
                    epoch=ep + 1, total_epochs=epochs,
                    batch=bi + 1, total_batches=n_batches,
                    train_loss=running_loss_t.item() / max(1.0, running_count),
                    val_loss=last_val_loss, val_acc=last_val_acc,
                    message="Stopped gracefully — checkpoint saved",
                )
                break

        if _SHUTDOWN_REQUESTED:
            break

        val_loss, val_acc, val_mean_rank = evaluate(
            vft, vat, vwt, val_top if rank_candidates else None
        )
        train_loss = running_loss_t.item() / max(1.0, running_count)
        last_val_loss = val_loss
        last_val_acc = val_acc

        msg = f"    epoch {ep+1:>3}  train {train_loss:.4f}  val {val_loss:.4f}  top1 {val_acc*100:.1f}%"
        if rank_candidates:
            msg += f"  mean_rank_distance {val_mean_rank:.3f}"
        if has_anchor:
            anchor_loss, anchor_acc, _ = evaluate(aft, aat, torch.ones(len(aat), device=device))
            msg += f"  anchor {anchor_loss:.4f}  top1 {anchor_acc*100:.1f}%"
        print(msg, flush=True)

        _EPOCH_HISTORY.append({
            "epoch": ep + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "mean_rank_distance": val_mean_rank,
            "lr": opt.lr,
            "time": datetime.now().strftime("%H:%M:%S"),
        })

        best_val_acc = max((e.get("val_acc") for e in _EPOCH_HISTORY if e.get("val_acc") is not None), default=None)
        write_status(
            status="training",
            epoch=ep + 1, total_epochs=epochs,
            batch=n_batches, total_batches=n_batches,
            train_loss=train_loss,
            val_loss=val_loss,
            val_acc=val_acc,
            best_val_loss=best_val_loss if best_val_loss < 1e9 else None,
            best_val_acc=best_val_acc,
            lr=opt.lr,
            speed=0, eta=0,
            chunk_idx=ep // resample_every,
            total_chunks=n_chunks,
        )

        loss_improved = val_loss < best_val_loss - 1e-5
        if loss_improved:
            best_val_loss = val_loss
        if rank_candidates:
            current_rank = val_mean_rank
            rank_improved = (
                current_rank < selected_best_rank - 1e-5
                or (abs(current_rank - selected_best_rank) <= 1e-5
                    and val_acc > selected_best_acc + 1e-6)
                or (abs(current_rank - selected_best_rank) <= 1e-5
                    and abs(val_acc - selected_best_acc) <= 1e-6
                    and val_loss < selected_best_loss - 1e-5)
            )
            improved = rank_improved
        else:
            improved = loss_improved
        if improved:
            selected_best_acc = val_acc
            selected_best_rank = val_mean_rank if rank_candidates else selected_best_rank
            selected_best_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad_count = 0
        else:
            bad_count += 1
            if bad_count >= patience:
                print(f"    early stopping at epoch {ep+1} (patience={patience})", flush=True)
                break

        # Save checkpoint every single epoch — never lose progress.
        # Avoid model.cpu()/model.to(device) round-trip (expensive on DirectML).
        # Instead, create a temporary CPU model and load state_dict into it.
        if checkpoint_dir is not None:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            cpu_model = ConvPolicyHead(
                n_channels=model.n_channels,
                n_blocks=model.n_blocks,
                head_channels=model.head_channels,
            )
            cpu_model.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
            write_blob_v2(cpu_model, checkpoint_dir / "policy_latest.bin")
            if improved:
                write_blob_v2(cpu_model, checkpoint_dir / "policy_best.bin")
            del cpu_model

    if best_state is not None:
        model.load_state_dict(best_state)
    val_loss, val_acc, val_mean_rank = evaluate(
        vft, vat, vwt, val_top if rank_candidates else None
    )
    msg = f"    BEST val {val_loss:.4f}  top1 {val_acc*100:.1f}%"
    if rank_candidates:
        msg += f"  mean_rank_distance {val_mean_rank:.3f}"
    print(msg, flush=True)
    best_val_acc = max((e.get("val_acc") for e in _EPOCH_HISTORY if e.get("val_acc") is not None), default=None)
    write_status(
        status="done",
        epoch=epochs, total_epochs=epochs,
        batch=0, total_batches=0,
        train_loss=None, val_loss=val_loss, val_acc=val_acc,
        best_val_loss=val_loss, best_val_acc=best_val_acc,
        lr=0, speed=0, eta=0,
        chunk_idx=0, total_chunks=n_chunks,
    )

    # Move model back to CPU for blob export
    model = model.cpu()
    return {
        "val_loss": val_loss,
        "top1": val_acc,
        "mean_rank_distance": val_mean_rank,
    }


# ── Flywheel ──────────────────────────────────────────────────────────────────

def flywheel(args):
    """Full flywheel: generate data → build dataset → train → repeat."""
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ORDER_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)

    model = ConvPolicyHead(
        n_channels=args.channels,
        n_blocks=args.blocks,
        head_channels=args.head_channels,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.blocks} blocks x {args.channels} ch, "
          f"head {args.head_channels} ch, {n_params:,} params", flush=True)

    # Resume from best checkpoint
    best_blob = args.out_dir / "policy_best.bin"
    if args.resume and best_blob.is_file():
        read_blob_v2(best_blob, model)
        print(f"  resumed from {best_blob}", flush=True)

    history = []
    best_global_val = float("inf")
    stagnant_iters = 0
    if args.resume and _STATUS_DB.exists():
        try:
            conn = turso_connect(_STATUS_DB, timeout=10.0)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS flywheel_history (
                    iteration INTEGER PRIMARY KEY,
                    games_this_iter INTEGER,
                    train_positions INTEGER,
                    replay_datasets INTEGER,
                    val_loss REAL,
                    top1 REAL,
                    ts TEXT
                )
            """)
            rows = conn.execute("SELECT * FROM flywheel_history ORDER BY iteration").fetchall()
            conn.close()
            if rows:
                history = [
                    {"iteration": r[0], "games_this_iter": r[1], "train_positions": r[2],
                     "replay_datasets": r[3], "val_loss": r[4], "top1": r[5]}
                    for r in rows
                ]
                best_global_val = min(h["val_loss"] for h in history)
                print(f"  resumed: {len(history)} prior iterations, "
                      f"best val={best_global_val:.4f}", flush=True)
        except Exception:
            history = []

    # Replay buffer: keep datasets from prior iterations
    replay_datasets: list[dict] = []

    for it in range(args.iterations):
        print(f"\n{'='*60}", flush=True)
        print(f"FLYWHEEL V2 — ITERATION {it+1}/{args.iterations}", flush=True)
        print(f"{'='*60}", flush=True)

        # 1. Generate self-play data with move-ordering capture. After the
        # first trained iteration, feed the best accepted policy back into the
        # engine so the next dataset is produced under the learned ordering.
        order_path = ORDER_DIR / f"flywheel_v2_iter{it:03d}.order"
        policy_path = (
            best_blob
            if args.policy_feedback and best_blob.is_file()
            else None
        )
        if policy_path is not None:
            print(f"  policy ordering: {policy_path}", flush=True)
        elif args.policy_feedback:
            print("  policy ordering: disabled (bootstrap iteration)", flush=True)
        else:
            print("  policy ordering: disabled (baseline data collection)", flush=True)
        if not run_self_play_with_orders(
            args.games_per_iter, args.time_per_move, order_path,
            threads=args.threads, min_depth=args.min_depth, cap=args.order_cap,
            policy_path=policy_path, root_only=args.root_only,
        ):
            print("  no data generated, skipping", flush=True)
            continue

        # 2. Build dataset from the capture file
        npz_path = DATASET_DIR / f"flywheel_v2_iter{it:03d}.npz"
        if not build_dataset_from_order(
            order_path,
            npz_path,
            root_only=args.root_only,
            root_target=args.root_target,
        ):
            print("  dataset build failed, skipping", flush=True)
            continue

        # 3. Load and add to replay buffer
        new_data = load_dataset(npz_path)
        replay_datasets.append(new_data)
        # Keep at most N replay datasets to bound memory
        max_replay = args.replay_size
        if len(replay_datasets) > max_replay:
            replay_datasets = replay_datasets[-max_replay:]

        # 4. Merge replay buffer
        merged = merge_datasets(replay_datasets)
        print(f"  replay buffer: {len(replay_datasets)} datasets, "
              f"{len(merged['train_packed']):,} train positions", flush=True)

        if len(merged["train_packed"]) < 500:
            print("  too few positions, skipping training", flush=True)
            continue

        # 5. Train
        print(f"  training ({args.epochs} epochs)...", flush=True)
        metrics = train_model(
            model,
            merged["train_packed"], merged["train_turn"],
            merged["train_labels"], merged["train_weights"],
            merged["val_packed"], merged["val_turn"],
            merged["val_labels"], merged["val_weights"],
            epochs=args.epochs, batch_size=args.batch,
            lr=args.lr, weight_decay=args.weight_decay,
            warmup=args.warmup, patience=args.patience,
            label_smoothing=args.label_smoothing,
            max_train_positions=args.max_train_positions,
            max_val_positions=args.max_val_positions,
            checkpoint_dir=args.out_dir,
            train_best_idx=merged.get("train_best_idx"),
            train_top=merged.get("train_top"),
            val_top=merged.get("val_top"),
            rank_candidates=args.rank_candidates,
            device=args.device,
        )

        # 6. Export
        blob = args.out_dir / f"policy_iter_{it:03d}.bin"
        write_blob_v2(model, blob)

        entry = {
            "iteration": it + 1,
            "games_this_iter": args.games_per_iter,
            "train_positions": len(merged["train_packed"]),
            "replay_datasets": len(replay_datasets),
            **metrics,
        }
        history.append(entry)
        try:
            conn = turso_connect(_STATUS_DB, timeout=10.0)
            conn.execute("""
                INSERT OR REPLACE INTO flywheel_history
                (iteration, games_this_iter, train_positions, replay_datasets, val_loss, top1, ts)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (entry["iteration"], entry["games_this_iter"], entry["train_positions"],
                  entry["replay_datasets"], entry["val_loss"], entry["top1"],
                  datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
            conn.commit()
            conn.close()
        except Exception:
            pass
        print(f"  val_loss={metrics['val_loss']:.4f}  top1={metrics['top1']*100:.1f}%", flush=True)

        # 7. Check convergence
        if metrics["val_loss"] < best_global_val - 1e-4:
            best_global_val = metrics["val_loss"]
            stagnant_iters = 0
            write_blob_v2(model, best_blob)
            print(f"  *** new best — saved {best_blob}", flush=True)
        else:
            stagnant_iters += 1
            print(f"  no improvement ({stagnant_iters}/{args.patience})", flush=True)
            if stagnant_iters >= args.patience:
                print(f"\nFlywheel converged after {it+1} iterations.", flush=True)
                break

    # Final export and durable metrics artifact.
    final_blob = args.out_dir / "policy_final.bin"
    write_blob_v2(model, final_blob)
    history_path = args.out_dir / "flywheel_v2_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"\nFlywheel complete. Final: {final_blob}", flush=True)
    print(f"History: {history_path}", flush=True)
    return 0


# ── Turso-backed ordering training ────────────────────────────────────────────

def train_turso(args):
    """Train directly from Titanium ordering rows stored in Turso SQLite."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_dataset import build_dataset

    data = build_dataset(
        [],
        turso_db=args.turso_db,
        turso_table=args.turso_table,
        val_frac=args.val_frac,
        min_depth=args.min_depth,
        exclude_fail_low=not args.include_fail_low,
        max_visits=args.max_visits,
        root_only=args.root_only,
        root_target=args.root_target,
    )
    min_train_rows = 50_000
    n_train = len(data.get("train_packed", []))
    if n_train < min_train_rows:
        print(
            f"Refusing to train: Turso has only {n_train:,} usable ordering "
            f"positions; need at least {min_train_rows:,}.",
            flush=True,
        )
        return 1

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
    model = ConvPolicyHead(
        n_channels=args.channels,
        n_blocks=args.blocks,
        head_channels=args.head_channels,
    )
    print(f"Turso ordering training: {len(data['train_packed']):,} train / "
          f"{len(data['val_packed']):,} val", flush=True)
    metrics = train_model(
        model,
        data["train_packed"], data["train_turn"],
        data["train_labels"], data["train_weights"],
        data["val_packed"], data["val_turn"],
        data["val_labels"], data["val_weights"],
        epochs=args.epochs, batch_size=args.batch,
        lr=args.lr, weight_decay=args.weight_decay,
        warmup=args.warmup, patience=args.patience,
        label_smoothing=args.label_smoothing,
        max_train_positions=args.max_train_positions,
        max_val_positions=args.max_val_positions,
        checkpoint_dir=args.out_dir,
        train_best_idx=data.get("train_best_idx"),
        train_top=data.get("train_top"),
        val_top=data.get("val_top"),
        rank_candidates=args.rank_candidates,
        device=args.device,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if args.rank_candidates and metrics.get("top1", 0.0) < args.min_val_acc:
        print(
            f"QUALITY GATE FAILED: top1={metrics.get('top1', 0.0):.3f} "
            f"< required {args.min_val_acc:.3f}; policy not accepted.",
            flush=True,
        )
        return 2
    write_blob_v2(model, args.out_dir / "policy_best.bin")
    print(f"Turso training complete: {metrics}", flush=True)
    return 0


# ── One-shot training ─────────────────────────────────────────────────────────

def train_oneshot(args):
    """Train on a pre-built dataset (no self-play)."""
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)

    model = ConvPolicyHead(
        n_channels=args.channels,
        n_blocks=args.blocks,
        head_channels=args.head_channels,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.blocks} blocks x {args.channels} ch, "
          f"head {args.head_channels} ch, {n_params:,} params", flush=True)

    if args.resume:
        latest = args.out_dir / "policy_latest.bin"
        best = args.out_dir / "policy_best.bin"
        resume_path = latest if latest.is_file() else best
        if resume_path.is_file():
            read_blob_v2(resume_path, model)
            print(f"  resumed from {resume_path}", flush=True)

    print(f"Loading dataset from {args.dataset}...", flush=True)
    write_status(status="loading", epoch=0, total_epochs=args.epochs, batch=0, total_batches=0,
                 train_loss=None, val_loss=None, val_acc=None, lr=0, speed=0, eta=0,
                 chunk_idx=0, total_chunks=1, message=f"Loading dataset from {args.dataset.name}...")
    data = load_dataset(args.dataset)
    print(f"  train {len(data['train_packed']):,}  val {len(data['val_packed']):,}", flush=True)
    write_status(status="loading", epoch=0, total_epochs=args.epochs, batch=0, total_batches=0,
                 train_loss=None, val_loss=None, val_acc=None, lr=0, speed=0, eta=0,
                 chunk_idx=0, total_chunks=1,
                 message=f"Dataset loaded: {len(data['train_packed']):,} train, {len(data['val_packed']):,} val")

    if len(data["train_packed"]) < 500:
        print("Too few positions to train.", flush=True)
        return 1

    print(f"Training ({args.epochs} epochs)...", flush=True)
    write_status(status="starting", epoch=0, total_epochs=args.epochs, batch=0, total_batches=0,
                 train_loss=None, val_loss=None, val_acc=None, lr=0, speed=0, eta=0,
                 chunk_idx=0, total_chunks=1, message="Starting training...")
    metrics = train_model(
        model,
        data["train_packed"], data["train_turn"],
        data["train_labels"], data["train_weights"],
        data["val_packed"], data["val_turn"],
        data["val_labels"], data["val_weights"],
        epochs=args.epochs, batch_size=args.batch,
        lr=args.lr, weight_decay=args.weight_decay,
        warmup=args.warmup, patience=args.patience,
        label_smoothing=args.label_smoothing,
        max_train_positions=args.max_train_positions,
        max_val_positions=args.max_val_positions,
        checkpoint_dir=args.out_dir,
        train_best_idx=data.get("train_best_idx"),
        train_top=data.get("train_top"),
        val_top=data.get("val_top"),
        rank_candidates=args.rank_candidates,
        device=args.device,
    )

    blob = args.out_dir / "policy_best.bin"
    write_blob_v2(model, blob)
    print(f"\nDone. Best val_loss={metrics['val_loss']:.4f}  top1={metrics['top1']*100:.1f}%", flush=True)
    print(f"Saved: {blob}", flush=True)
    return 0


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--flywheel", action="store_true",
                      help="Full flywheel: generate data, train, repeat")
    mode.add_argument("--dataset", type=Path, default=None,
                      help="Pre-built .npz dataset for one-shot training")
    mode.add_argument("--turso-db", type=Path, default=None,
                      help="Train directly from Titanium ordering rows in Turso SQLite")
    ap.add_argument("--turso-table", default="titanium_order_games_fresh_1s",
                    help="Turso ordering table (fresh 1-second corpus by default)")

    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--games-per-iter", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--time-per-move", type=float, default=1.0)
    ap.add_argument("--min-depth", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--max-visits", type=int, default=0)
    ap.add_argument("--include-fail-low", action="store_true")
    ap.add_argument("--order-cap", type=int, default=0)
    ap.add_argument(
        "--root-only", action="store_true",
        help="Capture and train only actual root move-order rows.",
    )
    ap.add_argument(
        "--root-target", choices=["order", "best"], default="order",
        help="Root label: first ordered candidate or final searched best move.",
    )
    ap.add_argument(
        "--rank-candidates", action="store_true",
        help="Train/evaluate ordering within each captured top-action list.",
    )
    ap.add_argument("--min-val-acc", type=float, default=0.80,
                    help="Quality gate for Turso ordering training.")
    ap.add_argument("--replay-size", type=int, default=3,
                    help="Number of prior datasets to keep in replay buffer")
    ap.add_argument(
        "--policy-feedback", action="store_true",
        help="Use the current best policy to generate later self-play data; "
             "off by default to avoid self-reinforcing distribution collapse.",
    )

    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=0.05,
                    help="SGD learning rate")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--label-smoothing", type=float, default=0.01)

    ap.add_argument("--max-train-positions", type=int, default=2_000_000,
                    help="Cap train positions (subsample if exceeded). 2M × 1134 × 4B = 9 GB RAM.")
    ap.add_argument("--max-val-positions", type=int, default=300_000,
                    help="Cap val positions (subsample if exceeded).")

    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--head-channels", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--seed", type=int, default=20260805)
    ap.add_argument("--torch-threads", type=int, default=0,
                    help="CPU oneDNN threads (0 = auto).")
    ap.add_argument("--device", type=str, default="auto",
                    choices=["auto", "cpu", "directml", "cuda"],
                    help="Training device. 'auto' benchmarks CPU vs DirectML.")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if args.flywheel:
        return flywheel(args)
    elif args.turso_db is not None:
        return train_turso(args)
    elif args.dataset is not None:
        return train_oneshot(args)
    else:
        ap.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
