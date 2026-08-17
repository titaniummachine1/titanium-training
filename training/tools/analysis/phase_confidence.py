"""Measure, on the cache the trainer actually reads, how extreme the targets are
and how reliable an outcome label is as a function of walls still in hand.

Two questions, both answered from `positions.bin` alone (no DB, no engine):

1. What fraction of targets are hard 0/1?  The claim on record is 89.5%.
2. Given the side to move is AHEAD on shortest-path distance, how often does the
   label say it wins?  That is the empirical reliability of a "certain win"
   label at that point in the game, and it is what a phase-based target
   calibration should be built from -- walls in hand is a property of the
   POSITION, not of the future, so using it leaks nothing.

Column layout is CachedDataset's:  fv[0] target, fv[1] d_me, fv[2] d_opp,
fv[3] w_me, fv[4] w_opp.

    py -3.12 training/tools/analysis/phase_confidence.py --cache-dir <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FV_LEN = 952


def load(cache_dir: Path) -> np.ndarray:
    pos = cache_dir / "positions.bin"
    n = pos.stat().st_size // (FV_LEN * 4)
    meta = cache_dir / "meta.json"
    if meta.is_file():
        n_meta = int(json.loads(meta.read_text(encoding="utf-8"))["n_total"])
        if n_meta != n:
            print(f"  NOTE: meta.json says {n_meta:,} rows, file holds {n:,} "
                  f"(build still running?); using {min(n, n_meta):,}")
            n = min(n, n_meta)
    return np.memmap(pos, dtype="float32", mode="r", shape=(n, FV_LEN))


def target_histogram(tgt: np.ndarray) -> None:
    n = len(tgt)
    hard = int(((tgt <= 1e-6) | (tgt >= 1 - 1e-6)).sum())
    mid = int(((tgt >= 0.35) & (tgt <= 0.65)).sum())
    print(f"\ntargets: n={n:,}  mean={tgt.mean():.4f}")
    print(f"  hard 0.0 or 1.0 : {hard:,} ({100*hard/n:.1f}%)")
    print(f"  in 0.35-0.65    : {mid:,} ({100*mid/n:.1f}%)")
    edges = np.array([0.0, 0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95, 1.0001])
    counts, _ = np.histogram(tgt, bins=edges)
    for lo, hi, c in zip(edges[:-1], edges[1:], counts):
        print(f"    [{lo:.2f},{hi:.2f}) {c:>10,}  {100*c/n:5.1f}%")


def confidence_by_walls(fv: np.ndarray, min_lead: float = 1.0,
                        hard_only: bool = True) -> list[tuple]:
    """P(label agrees the distance-leader wins), bucketed by walls in hand.

    `hard_only` keeps just the 0/1 rows -- those are game outcomes. Roughly half
    the corpus's labels are engine/AZ evaluations rather than results
    ([[training-labels-are-half-self-opinion]]); averaging those in would measure
    the current net's opinion, not what happened, and the whole point of the
    calibration is to replace opinion with a frequency.
    """
    tgt = np.asarray(fv[:, 0], dtype=np.float64)
    d_me = np.asarray(fv[:, 1], dtype=np.float64)
    d_opp = np.asarray(fv[:, 2], dtype=np.float64)
    walls = np.rint(np.asarray(fv[:, 3]) + np.asarray(fv[:, 4])).astype(np.int64)
    walls = np.clip(walls, 0, 20)

    lead = d_opp - d_me                      # >0 : side to move is ahead
    ahead = lead >= min_lead
    behind = lead <= -min_lead
    # From the LEADER's point of view: the target is the stm win prob, so when
    # the stm is behind, the leader's win prob is 1 - target.
    leader_wp = np.where(ahead, tgt, 1.0 - tgt)
    sel = ahead | behind
    if hard_only:
        sel &= (tgt <= 1e-6) | (tgt >= 1 - 1e-6)

    print(f"\nP(leader wins) by TOTAL walls in hand  (lead >= {min_lead:g} steps, "
          f"{'outcome rows only, ' if hard_only else ''}"
          f"{int(sel.sum()):,} of {len(tgt):,} rows)")
    print(f"  {'walls':>7} {'n':>10} {'P(leader wins)':>15} {'c=2P-1':>9}")
    rows = []
    for lo, hi in [(0, 2), (2, 6), (6, 10), (10, 14), (14, 18), (18, 21)]:
        m = sel & (walls >= lo) & (walls < hi)
        n = int(m.sum())
        if n == 0:
            continue
        p = float(leader_wp[m].mean())
        rows.append((lo, hi, n, p))
        print(f"  {lo:>3}-{hi:<3} {n:>10,} {p:>15.4f} {2*p-1:>9.4f}")

    print("\nper wall count (what the calibration table is built from)")
    per = []
    for w in range(21):
        m = sel & (walls == w)
        n = int(m.sum())
        if n < 200:
            per.append((w, n, None))
            continue
        p = float(leader_wp[m].mean())
        per.append((w, n, p))
        print(f"  {w:>3} {n:>10,} {p:>15.4f} {2*p-1:>9.4f}")
    return per


def isotonic_decreasing(xs: list[float]) -> list[float]:
    """Pool-adjacent-violators for a series that must not increase.

    Reliability must fall monotonically as walls in hand RISE (more walls left =
    earlier in the game = less decided). The raw opening bucket bumps back up on
    ~1.3k rows; forcing monotonicity keeps a small-sample wiggle from becoming a
    training target."""
    v = [(x, 1.0) for x in xs]
    i = 0
    while i < len(v) - 1:
        if v[i][0] < v[i + 1][0]:
            (a, wa), (b, wb) = v[i], v[i + 1]
            v[i:i + 2] = [((a * wa + b * wb) / (wa + wb), wa + wb)]
            i = max(0, i - 1)
        else:
            i += 1
    out = []
    for val, w in v:
        out.extend([val] * int(w))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--min-lead", type=float, default=1.0)
    ap.add_argument("--all-labels", action="store_true",
                    help="include blended/eval labels, not just 0/1 outcomes")
    ap.add_argument("--emit-table", action="store_true",
                    help="print the monotone c(walls) table as python source")
    args = ap.parse_args()

    fv = load(Path(args.cache_dir))
    print(f"cache: {args.cache_dir}  rows={len(fv):,}")
    target_histogram(np.asarray(fv[:, 0], dtype=np.float64))
    per = confidence_by_walls(fv, args.min_lead, hard_only=not args.all_labels)

    if args.emit_table:
        # Fill sparse wall counts by carrying the nearest measured value, then
        # force monotone-decreasing in walls.
        vals = [p for _w, _n, p in per]
        last = next(v for v in vals if v is not None)
        filled = []
        for v in vals:
            if v is not None:
                last = v
            filled.append(last)
        mono = isotonic_decreasing(filled)
        print("\nPHASE_CONFIDENCE = (  # index = total walls in hand (0..20)")
        print("    " + ", ".join(f"{2*p-1:.3f}" for p in mono))
        print(")")


if __name__ == "__main__":
    main()
