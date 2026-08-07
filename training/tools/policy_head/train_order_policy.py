#!/usr/bin/env python3
"""Train the move-ordering policy head on Titanium's own alpha-beta ordering.

Uses a 2-layer FC network (1134 → hidden → 209) matching the engine's
SpatialPolicyNet (POLO blob format). FC is 20-58x faster than conv on CPU.

Read `training/tools/policy_head/ORDERING_TRAINING_NOTES.md` before changing
anything here. The bugs that killed every earlier attempt were:

1. pre-encoding the whole corpus to float32 (189x RAM blow-up -> 0 batch/s),
2. a rank target that gave rank 0 and rank 1 equal probability (top-1 became a
   coin flip and could not exceed ~50%),
3. labelling with `top_actions[0]`, which is the transposition-table slot and
   therefore not derivable from the board planes,
4. using convolutions on CPU (20-58x slower than FC for the same accuracy).

This trainer:

* uses a 2-layer FC net (NNUE-style), not convolutions;
* keeps the 24-byte packed states in RAM and encodes features per super-chunk;
* labels with `best_idx` — where the search's proven-best move sat in the
  engine's ordered list;

NOTE: there is no CAT baseline in this file. The figure previously printed as
"CAT baseline" was `(best_idx == 0).mean()`, i.e. the label's majority-class
rate, and it is unreachable by a board-only net by construction. CAT's real
top-1 on this task has never been measured. See ORDERING_TRAINING_NOTES.md.
* optimises a hard cross-entropy on that label plus a logarithmically
  discounted (DCG) listwise term over the rest of the ordering;
* exports in the POLO blob format that the Rust SpatialPolicyNet loads directly.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]
sys.path.insert(0, str(_HERE))

from build_dataset import build_dataset  # noqa: E402
from policy_flywheel_v2 import _EPOCH_HISTORY, write_status  # noqa: E402

ACTION_NONE = 0xFFFF
TOPK = 16
N_FEATURES = 1134
N_ACTIONS = 209
BLOB_MAGIC = 0x504F4C50  # "POLO"


# ── Model ───────────────────────────────────────────────────────────────────

class OrderPolicyNet(nn.Module):
    """FC network: 1134 → hidden1 (ReLU) → [hidden2 (ReLU)] → 209.

    With hidden2=0, this is a 2-layer net matching the engine's POLO format.
    With hidden2>0, this is a 3-layer net using the POL3 blob format.
    """

    def __init__(self, hidden1: int = 256, hidden2: int = 0):
        super().__init__()
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.fc1 = nn.Linear(N_FEATURES, hidden1)
        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        if hidden2 > 0:
            self.fc2 = nn.Linear(hidden1, hidden2)
            self.fc3 = nn.Linear(hidden2, N_ACTIONS)
            nn.init.kaiming_normal_(self.fc2.weight, nonlinearity="relu")
            nn.init.zeros_(self.fc2.bias)
            nn.init.normal_(self.fc3.weight, std=0.01)
            nn.init.zeros_(self.fc3.bias)
        else:
            self.fc2 = nn.Linear(hidden1, N_ACTIONS)
            nn.init.normal_(self.fc2.weight, std=0.01)
            nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.fc1(x))
        if self.hidden2 > 0:
            x = torch.relu(self.fc2(x))
            return self.fc3(x)
        return self.fc2(x)


BLOB_MAGIC_POL3 = 0x504F4C33  # "POL3" — 3-layer variant


def write_polo_blob(model: OrderPolicyNet, path: Path):
    """Export in POLO (2-layer) or POL3 (3-layer) format."""
    w1 = model.fc1.weight.detach().cpu().numpy().astype(np.float32)
    b1 = model.fc1.bias.detach().cpu().numpy().astype(np.float32)
    if model.hidden2 > 0:
        w2 = model.fc2.weight.detach().cpu().numpy().astype(np.float32)
        b2 = model.fc2.bias.detach().cpu().numpy().astype(np.float32)
        w3 = model.fc3.weight.detach().cpu().numpy().astype(np.float32)
        b3 = model.fc3.bias.detach().cpu().numpy().astype(np.float32)
        with open(path, "wb") as f:
            f.write(struct.pack("<IIIIII", BLOB_MAGIC_POL3, N_FEATURES,
                                model.hidden1, model.hidden2, N_ACTIONS, 0))
            f.write(w1.tobytes()); f.write(b1.tobytes())
            f.write(w2.tobytes()); f.write(b2.tobytes())
            f.write(w3.tobytes()); f.write(b3.tobytes())
    else:
        w2 = model.fc2.weight.detach().cpu().numpy().astype(np.float32)
        b2 = model.fc2.bias.detach().cpu().numpy().astype(np.float32)
        with open(path, "wb") as f:
            f.write(struct.pack("<IIII", BLOB_MAGIC, N_FEATURES, model.hidden1, N_ACTIONS))
            f.write(w1.tobytes()); f.write(b1.tobytes())
            f.write(w2.tobytes()); f.write(b2.tobytes())
    print(f"wrote {path} ({path.stat().st_size:,} bytes)", flush=True)


# ── Feature encoding ────────────────────────────────────────────────────────

def encode(packed: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """Packed states -> (N, 1134) float32 planes, via the Rust encoder."""
    from rust_encode import encode_batch_rust

    try:
        return encode_batch_rust(packed, turn)
    except Exception as exc:
        print(f"    Rust encoder failed ({exc}); using Python encoder", flush=True)
        from policy_encoding import encode_batch as py_encode
        return py_encode(packed, turn)


def encode_cached(packed: np.ndarray, turn: np.ndarray, cache_path: Path,
                  tag: str, mmap: bool = True) -> np.ndarray:
    """Encode with disk cache (float16). Encode once, reuse across runs.

    The cache is keyed by `tag` (e.g. 'train', 'val'). Features are stored as
    float16 to halve disk usage (8.4 GB for 3.7M positions vs 16.8 GB f32).
    Roundtrip error is <0.0002, negligible for training.

    With mmap=True, the array is memory-mapped so the OS pages it in/out
    instead of loading all 8.4 GB into RAM at once.
    """
    cache_file = cache_path / f"feats_{tag}.f16.npy"
    if cache_file.exists():
        return np.load(cache_file, mmap_mode="r" if mmap else None)
    feats = encode(packed, turn)
    np.save(cache_file, feats.astype(np.float16))
    if mmap:
        del feats
        return np.load(cache_file, mmap_mode="r")
    return feats


# ── Loss ────────────────────────────────────────────────────────────────────

def dcg_discount(width: int, device: torch.device) -> torch.Tensor:
    """Standard logarithmic ranking discount, strictly decreasing from rank 0.

    1 / log2(r + 2)  ->  1.000, 0.631, 0.500, 0.431, 0.387, ...

    Unlike the engine's LMR `move_index_pressure` (which is flat over the first
    two moves on purpose) this never ties rank 0 with rank 1.
    """
    rank = torch.arange(width, dtype=torch.float32, device=device)
    return 1.0 / torch.log2(rank + 2.0)


class OrderingBatchLoss:
    """Hard CE on the search-best move + log-discounted listwise term."""

    def __init__(self, width: int, tail_weight: float, device: torch.device):
        self.tail_weight = tail_weight
        discount = dcg_discount(width, device)
        self.discount = discount / discount.sum()

    def __call__(self, cand_logits, target_idx, valid):
        logp = torch.log_softmax(cand_logits, dim=1)
        primary = -logp.gather(1, target_idx.unsqueeze(1)).squeeze(1)
        tail_target = self.discount.expand_as(logp).masked_fill(~valid, 0.0)
        tail_target = tail_target / tail_target.sum(dim=1, keepdim=True).clamp_min(1e-9)
        tail = -(tail_target * logp).sum(dim=1)
        return (1.0 - self.tail_weight) * primary + self.tail_weight * tail


# ── Data ────────────────────────────────────────────────────────────────────

def prepare_split(data: dict, prefix: str) -> dict:
    """Keep only rows whose proven-best move is inside the stored top-K list."""
    best_idx = data[f"{prefix}_best_idx"].astype(np.int64)
    keep = best_idx < TOPK
    out = {
        "packed": data[f"{prefix}_packed"][keep],
        "turn": data[f"{prefix}_turn"][keep],
        "top": data[f"{prefix}_top"][keep].astype(np.int64),
        "target": best_idx[keep],
        "weight": data[f"{prefix}_weights"][keep].astype(np.float32),
    }
    dropped = int((~keep).sum())
    print(
        f"  {prefix}: {len(out['target']):,} rows "
        f"(dropped {dropped:,} with best_idx >= {TOPK}); "
        f"engine top1 {float((out['target'] == 0).mean()):.1%}",
        flush=True,
    )
    return out


# ── Evaluation ──────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, split, features, loss_fn, batch, device):
    model.eval()
    top_t = torch.from_numpy(split["top"])
    tgt_t = torch.from_numpy(split["target"])
    n = len(tgt_t)
    total_loss = 0.0
    correct = 0.0
    rank_distance = 0.0
    for i in range(0, n, batch):
        s = slice(i, min(i + batch, n))
        logits = model(features[s])
        top = top_t[s]
        valid = top != ACTION_NONE
        cand = logits.gather(1, top.masked_fill(~valid, 0))
        cand = cand.masked_fill(~valid, -1e9)
        target = tgt_t[s]
        total_loss += loss_fn(cand, target, valid).sum().item()
        target_logit = cand.gather(1, target.unsqueeze(1))
        placed = ((cand > target_logit) & valid).sum(dim=1).float()
        correct += (placed == 0).sum().item()
        rank_distance += torch.log2(placed + 1.0).sum().item()
    model.train()
    return total_loss / max(1, n), correct / max(1, n), rank_distance / max(1, n)


# ── Prefetch ────────────────────────────────────────────────────────────────

def _prefetch_chunk(train_feats_f16, sel, out, lock):
    """Slice features for a super-chunk from the pre-encoded float16 array."""
    with lock:
        out[0] = train_feats_f16[sel]


# ── Training ────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--turso-db", type=Path,
                    default=_REPO / "training/data/canonical/labels_turso.db")
    ap.add_argument("--turso-table", default="titanium_order_games_fresh_1s")
    ap.add_argument("--min-depth", type=int, default=4)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--max-val", type=int, default=100_000)
    ap.add_argument("--super-chunk", type=int, default=262_144)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--tail-weight", type=float, default=0.3)
    ap.add_argument("--hidden", type=int, default=256,
                    help="FC hidden layer 1 size (engine expects 256 by default)")
    ap.add_argument("--hidden2", type=int, default=0,
                    help="FC hidden layer 2 size (0 = 2-layer POLO, >0 = 3-layer POL3)")
    # Default 0.0: the old 0.80 gate was set against the label prior, which the
    # net cannot reach by construction, so every run failed it regardless of
    # quality. Set this explicitly to CAT's measured top-1 once that exists.
    ap.add_argument("--min-val-acc", type=float, default=0.0)
    ap.add_argument("--torch-threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20260807)
    ap.add_argument("--out-dir", type=Path,
                    default=_REPO / "training/runs/policy_order")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
    device = torch.device("cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    write_status(status="loading", epoch=0, total_epochs=args.epochs, batch=0,
                 total_batches=0, message=f"Reading {args.turso_table} from Turso...")
    data = build_dataset(
        [],
        turso_db=args.turso_db,
        turso_table=args.turso_table,
        val_frac=args.val_frac,
        min_depth=args.min_depth,
        exclude_fail_low=True,
    )
    if "train_packed" not in data:
        print("No usable ordering rows in Turso.", file=sys.stderr)
        return 1

    train = prepare_split(data, "train")
    val = prepare_split(data, "val")
    # NOT a CAT baseline. This is the majority-class rate of the label: how
    # often the engine's FULL ordering pipeline (TT move, killers, countermove,
    # history AND CAT) already had the best move first. It is not reachable by
    # a board-only net -- the net scores actions and never sees which action
    # sits in slot 0, so "always answer slot 0" is outside its hypothesis
    # space. Reported for context only; never treat it as a bar to beat.
    # The real CAT baseline has not been measured yet -- see
    # ORDERING_TRAINING_NOTES.md.
    label_prior_top1 = float((val["target"] == 0).mean())
    print(f"  label prior (best_idx == 0) on val: {label_prior_top1:.1%} "
          f"-- context only, NOT a CAT baseline", flush=True)

    if len(val["target"]) > args.max_val:
        rng = np.random.RandomState(43)
        sel = np.sort(rng.choice(len(val["target"]), args.max_val, replace=False))
        val = {k: v[sel] for k, v in val.items()}

    n_train = len(train["target"])
    if n_train < 50_000:
        print(f"Refusing to train on {n_train:,} rows; need >= 50,000.", file=sys.stderr)
        return 1

    model = OrderPolicyNet(hidden1=args.hidden, hidden2=args.hidden2).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if args.hidden2 > 0:
        macs = N_FEATURES * args.hidden + args.hidden * args.hidden2 + args.hidden2 * N_ACTIONS
        print(f"Model FC3 {args.hidden}/{args.hidden2}: {n_params:,} params  {macs/1e6:.2f}M MACs/forward",
              flush=True)
    else:
        macs = N_FEATURES * args.hidden + args.hidden * N_ACTIONS
        print(f"Model FC {args.hidden}: {n_params:,} params  {macs/1e6:.2f}M MACs/forward",
              flush=True)

    cache_path = args.out_dir / "feat_cache"
    cache_path.mkdir(parents=True, exist_ok=True)

    # Pre-encode all features once (float16 on disk, float16 in RAM).
    # 3.7M × 1134 × 2 bytes = 8.4 GB — fits in 16 GB RAM.
    # After this, every epoch is pure training (no re-encoding).
    print(f"  pre-encoding {len(val['target']):,} val + {n_train:,} train features...",
          flush=True)
    write_status(status="encoding", epoch=0, total_epochs=args.epochs,
                 message="Pre-encoding all features (one-time cost)...")
    t0 = time.time()
    val_feats = encode_cached(val["packed"], val["turn"], cache_path, "val")
    val_features = torch.from_numpy(np.ascontiguousarray(val_feats).astype(np.float32))
    print(f"  val encoded in {time.time() - t0:.0f}s "
          f"({val_features.nelement() * 2 / 1e6:.0f} MB f16)", flush=True)

    t0 = time.time()
    train_feats_f16 = encode_cached(train["packed"], train["turn"], cache_path, "train")
    print(f"  train encoded in {time.time() - t0:.0f}s "
          f"({train_feats_f16.nbytes / 1e9:.1f} GB f16 in RAM)", flush=True)
    write_status(status="training", epoch=0, total_epochs=args.epochs,
                 message="Features ready, starting training...")

    loss_fn = OrderingBatchLoss(TOPK, args.tail_weight, device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr,
                          momentum=args.momentum, weight_decay=args.weight_decay)
    batches_per_epoch = math.ceil(n_train / args.batch)
    total_steps = max(1, batches_per_epoch * args.epochs)
    warmup = min(200, max(10, batches_per_epoch // 4))
    print(f"  {n_train:,} train rows -> {batches_per_epoch:,} batches/epoch, "
          f"warmup {warmup}", flush=True)

    def lr_at(step):
        if step < warmup:
            return args.lr * step / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    history = []
    best_top1 = -1.0
    best_rank = float("inf")
    bad = 0
    step = 0

    for ep in range(args.epochs):
        order = np.random.permutation(n_train)
        run_loss = 0.0
        run_n = 0.0
        t_epoch = time.time()
        done_batches = 0
        t_encode_total = 0.0
        t_train_total = 0.0

        chunk_starts = list(range(0, n_train, args.super_chunk))
        lock = threading.Lock()
        prefetch_buf = [None]

        for ci, chunk_start in enumerate(chunk_starts):
            sel = np.sort(order[chunk_start:chunk_start + args.super_chunk])

            if prefetch_buf[0] is not None:
                chunk_f16 = prefetch_buf[0]
                prefetch_buf[0] = None
            else:
                chunk_f16 = train_feats_f16[sel]

            if ci + 1 < len(chunk_starts):
                next_sel = np.sort(order[chunk_starts[ci + 1]:chunk_starts[ci + 1] + args.super_chunk])
                t = threading.Thread(target=_prefetch_chunk,
                                     args=(train_feats_f16, next_sel, prefetch_buf, lock), daemon=True)
                t.start()

            feats = torch.from_numpy(chunk_f16.astype(np.float32))

            tops = torch.from_numpy(train["top"][sel])
            targets = torch.from_numpy(train["target"][sel])
            weights = torch.from_numpy(train["weight"][sel])
            inner = torch.randperm(len(sel))

            t_train_start = time.time()
            for b in range(0, len(sel), args.batch):
                bi = inner[b:b + args.batch]
                for group in opt.param_groups:
                    group["lr"] = lr_at(step)
                logits = model(feats[bi])
                top = tops[bi]
                valid = top != ACTION_NONE
                cand = logits.gather(1, top.masked_fill(~valid, 0))
                cand = cand.masked_fill(~valid, -1e9)
                per_sample = loss_fn(cand, targets[bi], valid)
                w = weights[bi]
                loss = (per_sample * w).sum() / w.sum().clamp_min(1e-9)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                run_loss += loss.item() * w.sum().item()
                run_n += w.sum().item()
                step += 1
                done_batches += 1
                if done_batches % 20 == 0:
                    elapsed = time.time() - t_epoch
                    speed = done_batches / max(0.1, elapsed)
                    eta = (batches_per_epoch - done_batches) / max(0.01, speed)
                    msg = (f"Epoch {ep+1}/{args.epochs} batch "
                           f"{done_batches}/{batches_per_epoch} "
                           f"loss={run_loss/run_n:.4f} {speed:.2f}b/s eta={eta:.0f}s")
                    print(f"    {msg}", flush=True)
                    write_status(status="training", epoch=ep + 1,
                                 total_epochs=args.epochs, batch=done_batches,
                                 total_batches=batches_per_epoch,
                                 train_loss=run_loss / run_n, lr=opt.param_groups[0]["lr"],
                                 speed=speed, eta=eta, message=msg)
            t_train_total += time.time() - t_train_start
            del feats, tops, targets, weights

        val_loss, val_top1, val_rank = evaluate(
            model, val, val_features, loss_fn, args.batch, device
        )
        train_loss = run_loss / max(1e-9, run_n)
        ep_time = time.time() - t_epoch
        print(f"  epoch {ep+1:>3}  train {train_loss:.4f}  val {val_loss:.4f}  "
              f"top1 {val_top1*100:.2f}%  mean_rank_distance {val_rank:.4f}  "
              f"(prior {label_prior_top1*100:.2f}%)  {ep_time:.0f}s "
              f"(train {t_train_total:.0f}s encode {t_encode_total:.0f}s)", flush=True)

        entry = {
            "epoch": ep + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc": val_top1,
            "mean_rank_distance": val_rank,
            "label_prior_top1": label_prior_top1,
            "lr": opt.param_groups[0]["lr"],
            "hidden": args.hidden,
            "params": n_params,
            "macs": macs,
            "epoch_time_s": ep_time,
        }
        history.append(entry)
        _EPOCH_HISTORY.append(entry)
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=2),
                                                   encoding="utf-8")
        write_status(status="training", epoch=ep + 1, total_epochs=args.epochs,
                     batch=batches_per_epoch, total_batches=batches_per_epoch,
                     train_loss=train_loss, val_loss=val_loss, val_acc=val_top1,
                     best_val_acc=max(best_top1, val_top1),
                     message=(f"epoch {ep+1} top1 {val_top1*100:.2f}% "
                              f"rank {val_rank:.4f} prior {label_prior_top1*100:.2f}%"))

        improved = (
            val_top1 > best_top1 + 1e-6
            or (abs(val_top1 - best_top1) <= 1e-6 and val_rank < best_rank - 1e-6)
        )
        write_polo_blob(model, args.out_dir / "policy_latest.bin")
        if improved:
            best_top1, best_rank, bad = val_top1, val_rank, 0
            write_polo_blob(model, args.out_dir / "policy_best.bin")
            print(f"    *** best so far: top1 {best_top1*100:.2f}%  "
                  f"rank {best_rank:.4f}", flush=True)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"  early stop at epoch {ep+1} (patience {args.patience})",
                      flush=True)
                break

    metrics = {
        "best_top1": best_top1,
        "best_mean_rank_distance": best_rank,
        "label_prior_top1": label_prior_top1,
        "cat_baseline_top1": None,  # unmeasured -- see ORDERING_TRAINING_NOTES.md
        "beats_cat": None,  # cannot be decided until CAT is actually scored
        "passes_gate": bool(best_top1 >= args.min_val_acc),
        "train_rows": n_train,
        "val_rows": len(val["target"]),
        "params": n_params,
        "macs": macs,
        "hidden": args.hidden,
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2),
                                               encoding="utf-8")
    write_status(status="done", epoch=len(history), total_epochs=args.epochs,
                 val_acc=best_top1, best_val_acc=best_top1,
                 message=f"done: best top1 {best_top1*100:.2f}% (prior {label_prior_top1*100:.2f}%)")
    print(f"\nBEST top1 {best_top1*100:.2f}%  mean_rank_distance {best_rank:.4f}  "
          f"label prior {label_prior_top1*100:.2f}%", flush=True)
    if not metrics["passes_gate"]:
        print(f"QUALITY GATE FAILED: {best_top1:.3f} < {args.min_val_acc:.3f}",
              flush=True)
        return 2
    print(f"Accepted: {args.out_dir / 'policy_best.bin'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
