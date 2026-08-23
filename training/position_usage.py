"""Per-position training usage counters — retire after MAX_USAGE touches.

IMPORTANT: This does NOT delete positions from positions.bin or parquet datasets.
  usage_counts.npy  uint8[N]   — increments once per epoch when a row is trained
  (retired when count >= MAX_USAGE, excluded from train indices only)

At most MAX_RETIRED_FRAC of the corpus may be retired; further touches stay at
MAX_USAGE-1 so low-visit positions keep priority.

Read-only inspection; bump happens from trainer at end of each epoch.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MAX_USAGE = 5
MAX_RETIRED_FRAC = 0.10

# Retirement is OFF (2026-08-08).
#
# Retiring a position after MAX_USAGE touches discards data for the sole reason
# that the trainer has already looked at it, which is backwards: the positions
# that get touched most are the ones sampling favours, and those are typically
# the best-labelled ones. The previous corpus had already retired 91,480 rows
# and hit the 10% cap.
#
# Stockfish trains the opposite way: a large fixed corpus reused across many
# epochs, with quality enforced when data is *generated* (fixed-depth eval,
# filtering at label time) rather than when it is *consumed*. Corpus freshness
# comes from appending new self-play, not from expiring old positions.
#
# Counters keep incrementing — they still drive low-visit-first epoch ordering
# and are useful diagnostics — but nothing is ever excluded from training.
# Flip this back to True only with a measured reason to.
RETIREMENT_ENABLED = False


def usage_path(cache_dir: Path) -> Path:
    return cache_dir / "usage_counts.npy"


def meta_path(cache_dir: Path) -> Path:
    return cache_dir / "usage_meta.json"


def load_counts(cache_dir: Path, n_total: int) -> np.ndarray:
    p = usage_path(cache_dir)
    if not p.exists():
        return np.zeros(n_total, dtype=np.uint8)
    arr = np.load(p)
    if len(arr) != n_total:
        raise ValueError(f"usage_counts length {len(arr)} != n_total {n_total}")
    return arr


def save_counts(cache_dir: Path, counts: np.ndarray) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(usage_path(cache_dir), counts)


def retired_count(counts: np.ndarray) -> int:
    return int((counts >= MAX_USAGE).sum())


def retirement_allowed(counts: np.ndarray, n_total: int) -> bool:
    if not RETIREMENT_ENABLED:
        return False
    if n_total <= 0:
        return False
    return (retired_count(counts) + 1) / n_total <= MAX_RETIRED_FRAC


def active_indices(cache_dir: Path, split: str = "train") -> np.ndarray:
    """Train/val index array with retired rows removed."""
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    n_total = int(meta["n_total"])
    indices = np.load(cache_dir / f"{split}_indices.npy")
    if not RETIREMENT_ENABLED:
        return indices
    counts = load_counts(cache_dir, n_total)
    retired = counts[indices] >= MAX_USAGE
    active = indices[~retired]
    return active


def epoch_indices_low_visits_first(
    cache_dir: Path,
    indices: np.ndarray,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Shuffle with lowest usage_counts first (0 before 1, …, 4 before retired)."""
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    n_total = int(meta["n_total"])
    counts = load_counts(cache_dir, n_total)
    idx = np.asarray(indices, dtype=np.int64)
    visits = counts[idx].astype(np.int32)
    # Tie-break by ROW INDEX, not by a random permutation.
    #
    # The random tie-break made this function the thing that randomised memmap
    # access, and with every row at visits=0 (100% of 4,099,897 rows) the
    # lexsort degenerated to a pure shuffle -- carrying no priority information
    # at all while scattering every read across a 14.8 GB file. Measured
    # 2026-08-23: 847 pos/s, 23,548 page faults/s, 17% of one core, and the box
    # went down.
    #
    # Sorting by row index inside each visit tier keeps the SEMANTICS exactly
    # (lower-visit rows still come first, every row still appears exactly once)
    # and leaves the file in reading order, so BlockShuffleSampler in trainer.py
    # can do the randomising with sequential I/O. Randomisation belongs in the
    # sampler; ordering here belongs to priority.
    order = np.lexsort((idx, visits))
    return idx[order].astype(np.int32)


def bump_epoch(cache_dir: Path, indices_used: np.ndarray) -> dict:
    """Increment usage for all cache row indices seen this epoch.

    Vectorised. The obvious scalar loop is O(n^2) in disguise: once every row
    sits at MAX_USAGE-1 it calls `retirement_allowed` -- a full-array scan --
    once per row. Measured on the 1.41M-row cache that is 1,340,808 x 2.14ms =
    ~48 MINUTES per epoch, against ~8 minutes for the epoch's actual training.

    Semantics are preserved exactly, including the retirement cap's tie-break:
    the scalar loop walked `np.unique` output, which is sorted, and promoted
    candidates until the budget ran out -- so the survivors are the LOWEST row
    indices. `cand[:budget]` reproduces that.

    Budget derivation: the loop promoted while `(retired + 1) / n_total <=
    MAX_RETIRED_FRAC`, and each promotion raises `retired` by one. After b
    promotions the b-th required `retired0 + b <= MAX_RETIRED_FRAC * n_total`,
    so `b = floor(MAX_RETIRED_FRAC * n_total - retired0)`.
    """
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    n_total = int(meta["n_total"])
    counts = load_counts(cache_dir, n_total)
    unique = np.unique(indices_used.astype(np.int64))
    touched = int(len(unique))  # matches the old stat: counted before range filter

    in_range = unique[(unique >= 0) & (unique < n_total)]
    cur = counts[in_range]
    live = cur < MAX_USAGE                      # already-retired rows are untouched
    plain = in_range[live & (cur < MAX_USAGE - 1) & (cur < 255)]
    cand = in_range[live & (cur == MAX_USAGE - 1)]   # promoting these retires them

    budget = int(np.floor(MAX_RETIRED_FRAC * n_total - retired_count(counts)))
    budget = max(0, min(budget, len(cand)))
    promote = cand[:budget]
    capped_skips = int(len(cand) - budget)

    counts[plain] += 1
    counts[promote] += 1
    save_counts(cache_dir, counts)
    retired = retired_count(counts)
    stats = {
        "touched": touched,
        "retired_total": retired,
        "retired_frac": round(retired / max(n_total, 1), 4),
        "retirement_cap_skips": capped_skips,
        "active_train": int((counts[np.load(cache_dir / "train_indices.npy")] < MAX_USAGE).sum()),
        "max_retired_frac": MAX_RETIRED_FRAC,
    }
    meta_path(cache_dir).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def status(cache_dir: Path) -> dict:
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    n_total = int(meta["n_total"])
    counts = load_counts(cache_dir, n_total)
    train_idx = np.load(cache_dir / "train_indices.npy")
    retired = retired_count(counts)
    return {
        "n_total": n_total,
        "retired": retired,
        "retired_frac": round(retired / max(n_total, 1), 4),
        "active_train": int((counts[train_idx] < MAX_USAGE).sum()),
        "max_usage": MAX_USAGE,
        "max_retired_frac": MAX_RETIRED_FRAC,
    }
