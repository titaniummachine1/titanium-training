#!/usr/bin/env python3
"""Node-count A/B for move-ordering changes.

Better ordering causes earlier beta cutoffs, so the same positions searched to
the same depth cost FEWER nodes. Top-1 on a captured corpus is a proxy; this is
the metric that decides an ordering change. (Neither is a strength result —
that needs match play.)

Builds a STAGE-BALANCED position set. The raw corpus is endgame-heavy (mean
16.6 walls placed, 288K of 400K rows at 16-20), and the midgame is exactly
where the ordering signal is strongest, so sampling it raw would measure
mostly the regime we care least about.

Usage:

    # baseline
    python bench_ordering.py --tag baseline --depth 6 --per-bucket 400

    # after an engine change (rebuild first)
    python bench_ordering.py --tag seal-aware --depth 6 --per-bucket 400

    # compare
    python bench_ordering.py --compare baseline seal-aware
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]
sys.path.insert(0, str(_HERE))

PACKED_LEN = 24
IN_LEN = 4 + PACKED_LEN
OUT_LEN = 16
ENGINE = _REPO / "engine" / "target" / "release" / "titanium.exe"
BENCH_DIR = _REPO / "training" / "runs" / "order_bench"

STAGES = [("opening", 0, 3), ("early", 4, 7), ("mid", 8, 11),
          ("late", 12, 15), ("endgame", 16, 20)]


def build_positions(args) -> tuple[np.ndarray, np.ndarray]:
    """Stage-balanced sample of packed states. Returns (packed, stage_id)."""
    from build_dataset import build_dataset

    data = build_dataset([], turso_db=args.turso_db, turso_table=args.turso_table,
                         val_frac=0.15, min_depth=args.min_depth,
                         exclude_fail_low=True)
    packed = data["val_packed"]
    p = packed.astype(np.uint8)
    hw = p[:, 8:16].copy().view(np.uint64).ravel()
    vw = p[:, 16:24].copy().view(np.uint64).ravel()
    placed = (np.array([bin(int(a)).count("1") for a in hw])
              + np.array([bin(int(a)).count("1") for a in vw]))

    rng = np.random.RandomState(1337)
    keep, stage_id = [], []
    for sid, (name, lo, hi) in enumerate(STAGES):
        idx = np.flatnonzero((placed >= lo) & (placed <= hi))
        if len(idx) == 0:
            print(f"  stage {name}: EMPTY — skipped", flush=True)
            continue
        take = min(args.per_bucket, len(idx))
        sel = rng.choice(idx, take, replace=False)
        keep.append(sel)
        stage_id.append(np.full(take, sid))
        print(f"  stage {name:>8}: {take:>5} positions (pool {len(idx):,})", flush=True)
    sel = np.concatenate(keep)
    return packed[sel], np.concatenate(stage_id)


def run_bench(packed: np.ndarray, depth: int, tag: str) -> np.ndarray:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    in_path = BENCH_DIR / "positions.bin"
    if not in_path.exists() or len(packed) * IN_LEN != in_path.stat().st_size:
        rec = np.dtype([("row", np.uint32), ("packed", np.uint8, (PACKED_LEN,))])
        buf = np.empty(len(packed), dtype=rec)
        buf["row"] = np.arange(len(packed), dtype=np.uint32)
        buf["packed"] = packed
        buf.tofile(in_path)
        print(f"  wrote {in_path} ({len(packed):,} positions)", flush=True)

    out_path = BENCH_DIR / f"nodes_{tag}_d{depth}.bin"
    print(f"  running order-bench (depth {depth}) -> {out_path.name} ...", flush=True)
    t0 = time.time()
    r = subprocess.run(
        [str(ENGINE), "order-bench", "--input", str(in_path),
         "--output", str(out_path), "--depth", str(depth)],
        capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode("utf-8", "replace")[-3000:])
    elapsed = time.time() - t0
    (BENCH_DIR / f"elapsed_{tag}_d{depth}.txt").write_text(f"{elapsed:.3f}")
    print(f"  wall-clock {elapsed:.1f}s", flush=True)
    raw = np.fromfile(out_path, dtype=np.uint8).reshape(-1, OUT_LEN)
    return raw


def summarize(raw: np.ndarray, stage_id: np.ndarray, tag: str, depth: int) -> dict:
    nodes = raw[:, :8].copy().view(np.uint64).ravel().astype(np.int64)
    reached = raw[:, 12:16].copy().view(np.uint32).ravel()
    ok = nodes > 0
    res = {"tag": tag, "depth": depth, "positions": int(ok.sum()),
           "total_nodes": int(nodes[ok].sum()),
           "mean_nodes": float(nodes[ok].mean()),
           "median_nodes": float(np.median(nodes[ok])),
           "mean_depth_reached": float(reached[ok].mean()), "by_stage": {}}
    for sid, (name, _, _) in enumerate(STAGES):
        m = ok & (stage_id == sid)
        if m.sum():
            res["by_stage"][name] = {"positions": int(m.sum()),
                                     "total_nodes": int(nodes[m].sum()),
                                     "mean_nodes": float(nodes[m].mean())}
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--turso-db", type=Path,
                    default=_REPO / "training/data/canonical/labels_turso.db")
    ap.add_argument("--turso-table", default="titanium_order_games_fresh_1s")
    ap.add_argument("--min-depth", type=int, default=4)
    ap.add_argument("--per-bucket", type=int, default=400)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--compare", nargs=2, metavar=("BASE", "CAND"), default=None)
    args = ap.parse_args()

    BENCH_DIR.mkdir(parents=True, exist_ok=True)

    if args.compare:
        base, cand = args.compare
        b = json.loads((BENCH_DIR / f"summary_{base}_d{args.depth}.json").read_text())
        c = json.loads((BENCH_DIR / f"summary_{cand}_d{args.depth}.json").read_text())
        bt, ct = b["total_nodes"], c["total_nodes"]
        print(f"\n=== node-count A/B, depth {args.depth} ===")
        print(f"{'':>10}  {'baseline':>14}  {'candidate':>14}  {'change':>9}")
        print(f"{'TOTAL':>10}  {bt:>14,}  {ct:>14,}  {(ct - bt) / bt:>8.2%}")
        for name in b["by_stage"]:
            if name not in c["by_stage"]:
                continue
            bn = b["by_stage"][name]["total_nodes"]
            cn = c["by_stage"][name]["total_nodes"]
            print(f"{name:>10}  {bn:>14,}  {cn:>14,}  {(cn - bn) / bn:>8.2%}")

        # Totals are dominated by a few huge positions (baseline mean 32,180 vs
        # median 325), so a paired per-position view is required before
        # believing any headline percentage.
        bn_raw = np.fromfile(BENCH_DIR / f"nodes_{base}_d{args.depth}.bin",
                             dtype=np.uint8).reshape(-1, OUT_LEN)
        cn_raw = np.fromfile(BENCH_DIR / f"nodes_{cand}_d{args.depth}.bin",
                             dtype=np.uint8).reshape(-1, OUT_LEN)
        bnodes = bn_raw[:, :8].copy().view(np.uint64).ravel().astype(np.float64)
        cnodes = cn_raw[:, :8].copy().view(np.uint64).ravel().astype(np.float64)
        bscore = bn_raw[:, 8:12].copy().view(np.int32).ravel()
        cscore = cn_raw[:, 8:12].copy().view(np.int32).ravel()
        m = (bnodes > 0) & (cnodes > 0)
        ratio = cnodes[m] / bnodes[m]
        wins = int((ratio < 1.0).sum())
        losses = int((ratio > 1.0).sum())
        ties = int((ratio == 1.0).sum())
        print(f"\n=== paired per-position (n={int(m.sum()):,}) ===")
        print(f"  geometric mean ratio   {float(np.exp(np.log(ratio).mean())):.4f}")
        print(f"  median ratio           {float(np.median(ratio)):.4f}")
        print(f"  fewer nodes            {wins:,}  ({wins / m.sum():.1%})")
        print(f"  more nodes             {losses:,}  ({losses / m.sum():.1%})")
        print(f"  identical              {ties:,}")

        # Score disagreements measure how far the change reaches BEYOND pure
        # ordering. In a plain alpha-beta they would be zero. They are not zero
        # here because LMR, late-move pruning and futility all key on
        # `ordered_index`: reordering moves changes which ones are "late" and
        # therefore which get reduced or pruned. So a node-count delta is never
        # attributable to ordering alone while those heuristics are active —
        # it is ordering PLUS the reduction schedule it induces.
        disagree = int((bscore[m] != cscore[m]).sum())
        print(f"\n  score disagreements    {disagree:,} "
              f"({disagree / m.sum():.1%})")
        if disagree:
            print("    -> the change reaches past ordering via ordered_index")
            print("       (LMR / LMP / futility). Node delta is ordering +")
            print("       reduction schedule, not ordering alone.")

        print("\nGeometric mean < 1.0 = FEWER nodes = better ordering.")
        print("This is not a strength result. Confirm with match play.")
        return 0

    if not args.tag:
        print("--tag required (or use --compare BASE CAND)", file=sys.stderr)
        return 1
    if not ENGINE.exists():
        print(f"engine not found at {ENGINE}", file=sys.stderr)
        return 1

    print("building stage-balanced position set...", flush=True)
    packed, stage_id = build_positions(args)
    np.save(BENCH_DIR / "stage_id.npy", stage_id)

    raw = run_bench(packed, args.depth, args.tag)
    res = summarize(raw, stage_id, args.tag, args.depth)
    _ef = BENCH_DIR / f"elapsed_{args.tag}_d{args.depth}.txt"
    res["elapsed_s"] = float(_ef.read_text()) if _ef.exists() else None
    out = BENCH_DIR / f"summary_{args.tag}_d{args.depth}.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(f"\n=== {args.tag} @ depth {args.depth} ===")
    print(f"  positions      {res['positions']:,}")
    print(f"  TOTAL NODES    {res['total_nodes']:,}")
    print(f"  mean / pos     {res['mean_nodes']:,.0f}")
    print(f"  median / pos   {res['median_nodes']:,.0f}")
    for name, s in res["by_stage"].items():
        print(f"    {name:>8}  {s['total_nodes']:>13,}  mean {s['mean_nodes']:>10,.0f}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
