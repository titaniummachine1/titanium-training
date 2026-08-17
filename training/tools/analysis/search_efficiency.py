#!/usr/bin/env python3
"""Does the net let the search go as DEEP in the same time?

The remaining candidate mechanism for "better evaluator, weaker player". At a
fixed 10ms move time, strength is not just eval quality -- it is how much tree
the engine gets through before the clock stops. Alpha-beta pruning depends on
the SHAPE of the eval landscape: if training flattens it, sibling scores bunch
together, cutoffs come later, and the same 10ms buys less depth. The net would
then evaluate each position better and still lose, which is exactly the pattern
measured:

  AUC on independent positions  +0.0234 (p<0.001)   better
  move choice vs a reference    +/-3.3%, p=0.64     no difference
  1000-game gate                0.475 vs 0.521      worse

Nothing measured so far looks at the search itself. This does.

Reports, paired over the same positions and clustered by game:
  mainCompletedDepth  -- plies finished before the clock stopped
  nodes / nps         -- throughput (should be flat; same architecture)
  bestMoveChanges     -- root instability

    py -3.12 training/tools/analysis/search_efficiency.py \
        --net runs/flywheel/champion.bin --label champion \
        --net runs/flywheel/train_c3/net_weights_best.bin --label cycle3 \
        --positions 800
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_TRAINING = Path(__file__).resolve().parents[2]
if str(_TRAINING) not in sys.path:
    sys.path.insert(0, str(_TRAINING))

from engine_session import EngineSession                      # noqa: E402
from tools.analysis.move_match import sample_positions, ENGINE_BIN  # noqa: E402

FIELDS = ("mainCompletedDepth", "searchDepth", "nodes", "nps", "bestMoveChanges")


def measure(net: Path, positions, move_time: float) -> dict:
    sess = EngineSession("titanium-v19", net, engine_bin=ENGINE_BIN,
                         pondering=False)
    cols: dict[str, list] = {f: [] for f in FIELDS}
    gids, idxs = [], []
    try:
        for k, (gid, prefix, _played) in enumerate(positions):
            if not sess.sync(prefix):
                continue
            r = sess.go_detailed(move_time)
            info = r.get("info") or {}
            if not info or r.get("bestmove") is None:
                continue
            for f in FIELDS:
                v = info.get(f)
                cols[f].append(float(v) if isinstance(v, (int, float)) else np.nan)
            gids.append(gid)
            idxs.append(k)
            if (k + 1) % 200 == 0:
                print(f"    {k+1:,}/{len(positions):,}  "
                      f"depth={np.nanmean(cols['mainCompletedDepth']):.3f}",
                      flush=True)
    finally:
        try:
            sess.close()
        except Exception:
            pass
    out = {f: np.asarray(cols[f], dtype=np.float64) for f in FIELDS}
    out["_g"] = np.asarray(gids)
    out["_i"] = np.asarray(idxs, dtype=np.int64)
    return out


def paired_delta(a: np.ndarray, b: np.ndarray, gids: np.ndarray,
                 iters: int = 2000, seed: int = 13):
    """Bootstrap the mean difference, resampling whole games."""
    d = a - b
    ok = ~np.isnan(d)
    d, g = d[ok], gids[ok]
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    uniq = np.unique(g)
    by = {gm: np.nonzero(g == gm)[0] for gm in uniq}
    vals = []
    for _ in range(iters):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by[gm] for gm in pick])
        vals.append(d[idx].mean())
    v = np.asarray(vals)
    p = 2.0 * min((v <= 0).mean(), (v >= 0).mean())
    return float(d.mean()), float(np.percentile(v, 2.5)), \
        float(np.percentile(v, 97.5)), float(p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", type=Path, action="append", default=[])
    ap.add_argument("--label", action="append", default=[])
    ap.add_argument("--sources", default="claustrophobia_dev")
    ap.add_argument("--positions", type=int, default=800)
    ap.add_argument("--per-game", type=int, default=1)
    ap.add_argument("--move-time", type=float, default=0.01)
    args = ap.parse_args()

    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    pos = sample_positions(sources, args.positions, args.per_game)
    print(f"positions: {len(pos):,} from {len({g for g, _p, _m in pos}):,} games "
          f"@ {args.move_time*1000:.0f}ms\n")

    results = []
    labels = args.label + [p.stem for p in args.net[len(args.label):]]
    for net, lbl in zip(args.net, labels):
        if not net.is_file():
            print(f"  {lbl}: MISSING {net}")
            continue
        print(f"  measuring {lbl} ...", flush=True)
        r = measure(net, pos, args.move_time)
        results.append((lbl, r))
        print(f"  {lbl:<18} n={len(r['_g']):,}  " + "  ".join(
            f"{f}={np.nanmean(r[f]):.4g}" for f in FIELDS), "\n", flush=True)

    if len(results) > 1:
        base_lbl, base = results[0]
        for lbl, r in results[1:]:
            common = np.intersect1d(base["_i"], r["_i"])
            sa = np.isin(base["_i"], common)
            sb = np.isin(r["_i"], common)
            print(f"paired delta: {lbl} minus {base_lbl} "
                  f"({len(common):,} aligned positions, resampled by game)")
            for f in FIELDS:
                d, lo, hi, p = paired_delta(r[f][sb], base[f][sa], base["_g"][sa])
                sig = "" if (np.isnan(lo) or lo <= 0 <= hi) else "  <-- significant"
                print(f"  {f:<20} {d:>+10.4f}  [{lo:>+.4f}, {hi:>+.4f}]  "
                      f"p={p:.3f}{sig}")
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
