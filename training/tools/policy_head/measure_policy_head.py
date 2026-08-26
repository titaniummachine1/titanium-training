#!/usr/bin/env python3
"""Measure policy head precision against a target distribution.

Reports top-k accuracy, mean reciprocal rank, thresholded accuracy,
search-policy loss, and KL-divergence/entropy. Useful for comparing
heads trained on different champions or LMR-ordering experiments.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from titanium_training.training.trainer import HalfPW, wh_index_batch

# Match train_policy_head.py feature layout.
FV_LEN = 952
WALL_MASK_SLICE = (11, 139)
IDX_BUCKET, IDX_PAWN_ME, IDX_PAWN_OPP = 949, 950, 951
IDX_W_ME, IDX_W_OPP = 3, 4


def join_rows_to_cache(cache_dir: Path, pos_keys: np.ndarray) -> np.ndarray:
    """Return indices into cache rows for the packed position keys in `pos_keys`."""
    cache_keys = np.load(cache_dir / "row_position_keys.npy")
    # View-based join, same as pack_champion_targets.py.
    ka = _keyview(pos_keys)
    ca = _keyview(cache_keys)
    order = np.argsort(ca, kind="mergesort")
    pos = np.clip(np.searchsorted(ca[order], ka), 0, len(order) - 1)
    cand = order[pos]
    hit = ca[cand] == ka
    if not hit.all():
        raise ValueError(f"{ (~hit).sum() } positions not found in cache")
    return cand


def _keyview(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a.astype(np.uint8))
    return a.view(np.dtype((np.void, a.shape[1]))).ravel()


def hidden_from_cache(cache_dir: Path, row_idx: np.ndarray, net, h: int, batch: int = 16384) -> torch.Tensor:
    data = np.memmap(cache_dir / "positions.bin", dtype=np.float32, mode="r")
    data = data.reshape(-1, FV_LEN)
    n = len(row_idx)
    hid = torch.empty(n, h, dtype=torch.float32)
    t0 = time.time()
    for i in range(0, n, batch):
        sel = row_idx[i:i + batch]
        fv = data[sel].copy()
        b = {
            "wall_mask": torch.from_numpy(fv[:, WALL_MASK_SLICE[0]:WALL_MASK_SLICE[1]].copy()),
            "bucket": torch.from_numpy(fv[:, IDX_BUCKET].astype(np.int64)),
            "pawn_me": torch.from_numpy(fv[:, IDX_PAWN_ME].astype(np.int64)),
            "pawn_opp": torch.from_numpy(fv[:, IDX_PAWN_OPP].astype(np.int64)),
            "wh_idx": wh_index_batch(fv[:, IDX_W_ME], fv[:, IDX_W_OPP]),
        }
        with torch.no_grad():
            hid[i:i + len(sel)] = net.hidden_features(b)
        if i % (batch * 5) == 0:
            print(f"  hidden {i:,}/{n:,}", flush=True)
    print(f"hidden precomputed in {time.time()-t0:.0f}s -> {tuple(hid.shape)}", flush=True)
    return hid


def rank_metrics(logits_all: np.ndarray, targets_csr) -> dict:
    """logits_all: (N, 136) raw scores. targets: list of (codes, probs) per row.
    
    Metrics are computed only over each row's legal codes, exactly like the
    engine's `forward_legal` and the trainer's `ordering_metrics`.
    """
    n = len(logits_all)

    # Target top-1 per row.
    target_top = np.array([codes[probs.argmax()] if len(codes) else -1
                           for codes, probs in targets_csr], dtype=np.int64)
    target_rank = np.full(n, -1, dtype=np.int64)
    topk_hits = {k: 0 for k in (1, 3, 5, 10, 20, 50)}
    ranks_for_mrr = []
    search_policy_loss = []
    thresholded = {t: 0 for t in (0.01, 0.05, 0.10, 0.25, 0.50)}
    top1_mass = []
    top3_mass = []
    top5_mass = []
    kl_sum = 0.0
    valid = 0

    for i in range(n):
        if target_top[i] < 0:
            continue
        codes, probs = targets_csr[i]
        if len(codes) == 0:
            continue
        # Legal-only logits and softmax.
        legal_logits = logits_all[i, codes]
        m = legal_logits - legal_logits.max()
        e = np.exp(m)
        p = e / e.sum()
        # Map target codes to indices within legal list.
        code_to_idx = {c: j for j, c in enumerate(codes)}
        if target_top[i] not in code_to_idx:
            continue
        valid += 1
        # Model ranking over legal codes.
        order = np.argsort(-legal_logits)  # indices into `codes`
        # Find rank of target top-1.
        target_idx = code_to_idx[target_top[i]]
        rank = np.where(order == target_idx)[0][0] + 1
        target_rank[i] = rank
        ranks_for_mrr.append(rank)
        for k in topk_hits:
            if rank <= k:
                topk_hits[k] += 1
        target_prob = p[target_idx]
        search_policy_loss.append(1.0 / max(target_prob, 1e-9))
        for t in thresholded:
            if target_prob >= t:
                thresholded[t] += 1
        top1_mass.append(p[order[0]])
        top3_mass.append(p[order[:3]].sum())
        top5_mass.append(p[order[:5]].sum())
        # KL(model || target) over legal codes.
        nz = probs > 0
        kl = np.sum(probs[nz] * np.log((probs[nz] + 1e-12) / (p[nz] + 1e-12)))
        kl_sum += kl

    mrr = np.mean([1.0 / r for r in ranks_for_mrr]) if ranks_for_mrr else 0.0
    mean_rank = np.mean(ranks_for_mrr) if ranks_for_mrr else 0.0
    out = {
        "n": valid,
        "mean_rank": float(round(mean_rank, 3)),
        "mrr": float(round(mrr, 4)),
        "search_policy_loss": float(round(np.mean(search_policy_loss), 3)) if search_policy_loss else 0.0,
        "kl_div_mean": float(round(kl_sum / valid, 5)) if valid else 0.0,
        "top1_mass": float(round(float(np.mean(top1_mass)), 4)) if top1_mass else 0.0,
        "top3_mass": float(round(float(np.mean(top3_mass)), 4)) if top3_mass else 0.0,
        "top5_mass": float(round(float(np.mean(top5_mass)), 4)) if top5_mass else 0.0,
    }
    for k, hits in topk_hits.items():
        out[f"top{k}_acc"] = float(round(hits / valid, 4)) if valid else 0.0
    for t, hits in thresholded.items():
        out[f"threshold_{int(t*100)}pct"] = float(round(hits / valid, 4)) if valid else 0.0
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head-pt", type=Path, required=True, help="trained PolicyHead .pt")
    ap.add_argument("--targets", type=Path, required=True, help="policy_targets.npz")
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True, help="value net .bin for hidden")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16384)
    args = ap.parse_args()

    net = HalfPW(str(args.weights))
    h = net.h
    net.eval()

    from train_policy_head import PolicyHead
    checkpoint = torch.load(args.head_pt, map_location="cpu", weights_only=False)
    head = PolicyHead(checkpoint["h"], n_codes=checkpoint["n_codes"])
    head.load_state_dict(checkpoint["state_dict"])
    head.eval()
    for p in head.parameters():
        p.requires_grad = False

    targets = np.load(args.targets)
    keys = targets["position_keys"]
    offsets = targets["offsets"]
    codes = targets["move_codes"]
    probs = targets["probs"]
    n = len(keys)
    if args.limit:
        n = min(args.limit, n)
    print(f"loading {n:,} rows from {args.targets}", flush=True)

    row_idx = join_rows_to_cache(args.cache_dir, keys[:n])
    hid = hidden_from_cache(args.cache_dir, row_idx, net, h, args.batch)

    # build CSR targets
    targets_csr = []
    for i in range(n):
        a = offsets[i]
        b = offsets[i + 1]
        targets_csr.append((codes[a:b], probs[a:b]))

    # score all 136 codes
    N = n
    logits = np.empty((N, 136), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, N, args.batch):
            batch_hid = hid[i:i + args.batch]
            # PolicyHead.forward scores all 136 codes.
            out = head.forward(batch_hid).numpy()
            logits[i:i + len(batch_hid)] = out
    print(f"scored {N:,} rows in {time.time()-t0:.1f}s", flush=True)

    metrics = rank_metrics(logits, targets_csr)
    print(json.dumps(metrics, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w") as fh:
            json.dump(metrics, fh, indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
