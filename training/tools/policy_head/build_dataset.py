#!/usr/bin/env python3
"""Build a training dataset from engine move-ordering capture files.

Reads one or more `.order` files produced by `titanium match --dump-move-orders`,
deduplicates positions globally (deeper search wins, ties broken by worst
ordering), splits by game to prevent leakage, encodes 14-plane features in the
engine's canonical frame, and exports an `.npz` ready for training.

Usage:
    # Build from a single capture file
    python training/tools/policy_head/build_dataset.py \
        --inputs runs/order_capture/run_001.order \
        --out runs/order_dataset_v2/dataset.npz

    # Build from all captures in a directory
    python training/tools/policy_head/build_dataset.py \
        --inputs runs/order_capture/ \
        --out runs/order_dataset_v2/dataset.npz \
        --val-frac 0.15

    # Stats only (no export)
    python training/tools/policy_head/build_dataset.py --inputs run.order --stats-only
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from order_stream import (
    OrderAccumulator,
    ordering_stats,
    NODE_EXACT,
    NODE_FAIL_HIGH,
    NODE_FAIL_LOW,
    ACTION_NONE,
)
from policy_encoding import encode_batch, N_FEATURES, POLICY_ACTIONS


def collect_files(inputs: list[str]) -> list[Path]:
    """Expand directories and glob for .order files."""
    files = []
    for inp in inputs:
        p = Path(inp)
        if p.is_dir():
            files.extend(sorted(p.glob("*.order")))
        elif p.suffix == ".order" or p.is_file():
            files.append(p)
    return files


def build_dataset(
    files: list[Path],
    val_frac: float = 0.15,
    turso_db: Path | None = None,
    turso_table: str = "titanium_order_games_fresh_1s",
    min_depth: int = 4,
    exclude_fail_low: bool = True,
    max_visits: int = 0,
    root_only: bool = False,
    root_target: str = "order",
) -> dict:
    """Read capture files, deduplicate, split, and encode.

    Returns a dict with keys: train_features, train_labels, train_weights,
    val_features, val_labels, val_weights, stats.
    """
    acc = OrderAccumulator()
    game_offset = 0
    if turso_db is not None:
        blocks = acc.add_turso(turso_db, table=turso_table)
        print(f"  Turso {turso_db.name}: {blocks} move blocks, {acc.seen:,} raw rows total", flush=True)
    for f in files:
        blocks = acc.add_file(f, game_offset=game_offset)
        # Game IDs in the stream are per-file; offset by the cumulative
        # block count so they're globally unique. This is conservative —
        # it may over-count, but never collides.
        game_offset += blocks + 1000
        print(f"  {f.name}: {blocks} move blocks, {acc.seen:,} raw rows total", flush=True)

    rows = acc.flatten(root_only=root_only)
    stats = ordering_stats(rows)
    print(f"\n  Deduplicated: {len(rows):,} unique positions from {stats.get('games', 0)} games", flush=True)
    print(f"  CAT baseline: top1={stats.get('top1', 0):.1%}  "
          f"mean_idx={stats.get('mean_idx', 0):.1f}  "
          f"mean_depth={stats.get('mean_depth', 0):.1f}", flush=True)

    if len(rows) == 0:
        return {"stats": stats}

    # ── Filter ──────────────────────────────────────────────────────────
    mask = np.ones(len(rows), dtype=bool)
    packed = rows.packed
    tablebase_zero_wall = (
        (packed[:, 3] == 0)
        & (packed[:, 4] == 0)
        & (packed[:, 8:24].sum(axis=1) == 0)
    )
    mask &= ~tablebase_zero_wall
    if tablebase_zero_wall.any():
        print(f"  Tablebase filter: excluded {int(tablebase_zero_wall.sum()):,} zero-wall solved positions", flush=True)
    if root_only:
        mask &= rows.ply == 0
    if min_depth > 0:
        mask &= rows.depth >= min_depth
    if exclude_fail_low:
        mask &= rows.node_type != NODE_FAIL_LOW
    if max_visits > 0:
        mask &= rows.visits <= max_visits

    n_kept = int(mask.sum())
    n_dropped = len(rows) - n_kept
    if n_dropped > 0:
        print(f"  Filter: kept {n_kept:,}, dropped {n_dropped:,} "
              f"(min_depth={min_depth}, fail_low={exclude_fail_low})", flush=True)

    rows_packed = rows.packed[mask]
    rows_turn = rows.turn[mask]
    # Root-order training imitates the engine's first candidate. Interior/all-
    # node training keeps the search result label used by the existing pipeline.
    if root_only and root_target == "order":
        rows_best_action = rows.top[mask, 0]
    else:
        rows_best_action = rows.best_action[mask]
    rows_game_id = rows.game_id[mask]
    rows_visits = rows.visits[mask]
    rows_depth = rows.depth[mask]
    rows_best_idx = rows.best_idx[mask]
    rows_top = rows.top[mask]

    if root_only:
        valid = rows_best_action != ACTION_NONE
        rows_packed = rows_packed[valid]
        rows_turn = rows_turn[valid]
        rows_best_action = rows_best_action[valid]
        rows_game_id = rows_game_id[valid]
        rows_visits = rows_visits[valid]
        rows_depth = rows_depth[valid]
        rows_best_idx = rows_best_idx[valid]
        rows_top = rows_top[valid]
        print(
            f"  Root target: {'top_actions[0]' if root_target == 'order' else 'best_action'}, "
            f"kept {int(valid.sum()):,} valid rows",
            flush=True,
        )

    # ── Game-level split (no leakage) ───────────────────────────────────
    unique_games = np.unique(rows_game_id)
    rng = np.random.RandomState(42)
    rng.shuffle(unique_games)
    n_val = max(1, int(len(unique_games) * val_frac))
    val_games = set(unique_games[:n_val].tolist())
    is_val = np.fromiter(
        (int(g) in val_games for g in rows_game_id),
        dtype=bool,
        count=len(rows_game_id),
    )

    # Also remove any training position whose packed state appears in val
    # (transpositions across game boundaries).
    # Vectorized: use void-dtype view for set lookup, no Python loop.
    val_keys_view = rows_packed[is_val].view(np.dtype((np.void, rows_packed.shape[1]))).ravel()
    val_key_set = set(val_keys_view.tolist())
    all_keys_view = rows_packed.view(np.dtype((np.void, rows_packed.shape[1]))).ravel()
    train_mask = ~is_val
    extra_leak = np.fromiter(
        (k not in val_key_set for k in all_keys_view.tolist()),
        dtype=bool,
        count=len(rows_packed),
    )
    train_mask &= extra_leak
    n_train = int(train_mask.sum())
    n_val = int(is_val.sum())
    n_val_games = len(val_games)
    n_train_games = len(unique_games) - n_val_games
    print(f"  Split: {n_train:,} train  {n_val:,} val  "
          f"({n_train_games} train games, {n_val_games} val games)", flush=True)

    # ── Save raw packed data (compact) ───────────────────────────────
    # Encoding 15M positions into float32 features would need ~60 GB RAM.
    # Instead, save the 24-byte packed states + labels + metadata, and let
    # the training script encode on-the-fly in mini-batches.
    print(f"  Preparing export arrays...", flush=True)
    t0 = time.time()

    train_packed = rows_packed[train_mask]
    train_turn = rows_turn[train_mask]
    train_labels = rows_best_action[train_mask].astype(np.int64)
    train_game_ids = rows_game_id[train_mask]
    train_visits = rows_visits[train_mask]
    train_depth = rows_depth[train_mask]
    train_best_idx = rows_best_idx[train_mask]

    val_packed = rows_packed[is_val]
    val_turn = rows_turn[is_val]
    val_labels = rows_best_action[is_val].astype(np.int64)
    val_game_ids = rows_game_id[is_val]
    val_visits = rows_visits[is_val]
    val_depth = rows_depth[is_val]
    val_best_idx = rows_best_idx[is_val]

    def visit_weights(visits: np.ndarray) -> np.ndarray:
        w = 1.0 / np.sqrt(visits.astype(np.float64).clip(1, None))
        return w.clip(0.1, 1.0).astype(np.float32)

    train_weights = visit_weights(train_visits)
    val_weights = visit_weights(val_visits)

    elapsed = time.time() - t0
    print(f"  Prepared in {elapsed:.0f}s", flush=True)
    print(f"  Train depth: mean={train_depth.mean():.1f}  max={train_depth.max()}", flush=True)
    print(f"  Train best_idx: mean={train_best_idx.mean():.1f}  "
          f"top1={float((train_best_idx == 0).mean()):.1%}  "
          f"top3={float((train_best_idx < 3).mean()):.1%}", flush=True)

    return {
        "train_packed": train_packed,
        "train_turn": train_turn,
        "train_labels": train_labels,
        "train_weights": train_weights,
        "train_top": np.ascontiguousarray(rows_top[train_mask]),
        "train_game_ids": train_game_ids,
        "train_best_idx": train_best_idx,
        "val_packed": val_packed,
        "val_turn": val_turn,
        "val_labels": val_labels,
        "val_weights": val_weights,
        "val_top": np.ascontiguousarray(rows_top[is_val]),
        "val_game_ids": val_game_ids,
        "val_best_idx": val_best_idx,
        "stats": stats,
    }


def export_npz(data: dict, out_path: Path) -> None:
    """Save dataset arrays to a .npz file.

    Saves packed states (24 bytes/pos) instead of encoded features (4536 bytes/pos)
    to keep file sizes manageable. The training script encodes on-the-fly.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "train_packed": data["train_packed"],
        "train_turn": data["train_turn"],
        "train_labels": data["train_labels"],
        "train_weights": data["train_weights"],
        "train_top": data["train_top"],
        "val_packed": data["val_packed"],
        "val_turn": data["val_turn"],
        "val_labels": data["val_labels"],
        "val_weights": data["val_weights"],
        "val_top": data["val_top"],
    }
    if "train_best_idx" in data:
        arrays["train_best_idx"] = data["train_best_idx"]
        arrays["val_best_idx"] = data["val_best_idx"]
    if "train_game_ids" in data:
        arrays["train_game_ids"] = data["train_game_ids"]
        arrays["val_game_ids"] = data["val_game_ids"]
    np.savez(out_path, **arrays)
    size_mb = out_path.stat().st_size / 1e6
    print(f"  Wrote {out_path} ({size_mb:.0f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", nargs="*", default=[],
                    help=".order files or directories containing them")
    ap.add_argument("--turso-db", type=Path, default=None,
                    help="Read Titanium ordering rows directly from local Turso SQLite")
    ap.add_argument("--turso-table", default="titanium_order_games_fresh_1s",
                    help="Turso ordering table (fresh 1-second corpus by default)")
    ap.add_argument("--out", type=Path, default=None,
                    help="Output .npz path (omit for stats-only)")
    ap.add_argument("--val-frac", type=float, default=0.15,
                    help="Fraction of games for validation (default 0.15)")
    ap.add_argument("--min-depth", type=int, default=0,
                    help="Minimum search depth to include (default 0 = all)")
    ap.add_argument("--include-fail-low", action="store_true",
                    help="Include fail-low (all-) nodes. Off by default.")
    ap.add_argument("--max-visits", type=int, default=0,
                    help="Cap visit count (0 = no cap). Reduces transposition bias.")
    ap.add_argument(
        "--root-only", action="store_true",
        help="Keep only ply-0 root ordering rows (also enforced by the engine flag).",
    )
    ap.add_argument(
        "--root-target", choices=["order", "best"], default="order",
        help="Root label: first ordered candidate or final searched best move.",
    )
    ap.add_argument("--stats-only", action="store_true",
                    help="Only print stats, don't export")
    args = ap.parse_args()

    files = collect_files(args.inputs)
    if not files and args.turso_db is None:
        print("No .order inputs or --turso-db provided", file=sys.stderr)
        return 1

    print(f"Reading {len(files)} capture file(s)"
          f"{f' plus Turso {args.turso_db}' if args.turso_db else ''}...", flush=True)
    data = build_dataset(
        files,
        turso_db=args.turso_db,
        turso_table=args.turso_table,
        val_frac=args.val_frac,
        min_depth=args.min_depth,
        exclude_fail_low=not args.include_fail_low,
        max_visits=args.max_visits,
        root_only=args.root_only,
        root_target=args.root_target,
    )

    stats = data.get("stats", {})
    print(f"\n{'='*50}", flush=True)
    print(f"Dataset Summary", flush=True)
    print(f"{'='*50}", flush=True)
    for k, v in stats.items():
        if isinstance(v, dict):
            print(f"  {k}:", flush=True)
            for kk, vv in v.items():
                print(f"    {kk}: {vv}", flush=True)
        else:
            print(f"  {k}: {v}", flush=True)

    if args.stats_only or args.out is None:
        return 0

    required = {
        "train_packed", "train_turn", "train_labels", "train_weights",
        "val_packed", "val_turn", "val_labels", "val_weights",
    }
    missing = sorted(required.difference(data))
    if missing:
        print(
            "No usable rows remained after capture parsing/filtering; "
            f"dataset was not written (missing: {', '.join(missing)})",
            file=sys.stderr,
        )
        return 1

    export_npz(data, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
