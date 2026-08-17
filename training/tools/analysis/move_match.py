#!/usr/bin/env python3
"""Does the net CHOOSE better moves? Measured against a stronger player's moves.

The gate says training makes the net weaker; the independent-position AUC says
training makes the net a better evaluator (+0.0234, p<0.001). Both are measured,
both are real, and they point opposite ways. The missing metric is the one in
between: given a position, does the engine PICK the move a stronger player
picked? That is what search consumes and what the gate ultimately scores, but it
costs one search per position instead of a whole game -- so a few thousand
positions buy the resolution a 1000-game gate cannot.

Ground truth is the move actually played in games Titanium did not generate.
zero.ink is roughly 300 Elo above Titanium ([[zero-ink-is-the-strongest-teacher]]),
so agreeing with it more often is a strength signal, not a style signal.

Deliberately NOT using a deep search as the reference: a champion-seeded deep
search shares its evaluator with the champion at 10ms, so the champion would
score higher for reasons that have nothing to do with quality. A human/engine
opponent that neither net has ever seen has no such bias.

    py -3.12 training/tools/analysis/move_match.py \
        --net runs/flywheel/champion.bin --label champion \
        --net runs/flywheel/train_c3/net_weights_best.bin --label cycle3 \
        --positions 1500 --move-time 0.01
"""
from __future__ import annotations

import argparse
import random
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_TRAINING = Path(__file__).resolve().parents[2]
if str(_TRAINING) not in sys.path:
    sys.path.insert(0, str(_TRAINING))

from db_import import GAMES_DB_PATH        # noqa: E402
from engine_session import EngineSession   # noqa: E402

ENGINE_BIN = _TRAINING / "runs" / "flywheel" / "engine_netbranch.exe"


def sample_positions(sources: list[str], n: int, per_game: int,
                     seed: int = 20260817) -> list[tuple[str, list[str], str]]:
    """(game_id, move prefix, move actually played next)."""
    conn = sqlite3.connect(f"file:{GAMES_DB_PATH}?mode=ro", uri=True)
    q = ",".join("?" for _ in sources)
    games = [r[0] for r in conn.execute(
        f"SELECT game_id FROM games WHERE source IN ({q}) AND outcome_p0 != 0",
        sources).fetchall()]
    rng = random.Random(seed)
    rng.shuffle(games)

    out = []
    for gid in games:
        if len(out) >= n:
            break
        moves = [r[0] for r in conn.execute(
            "SELECT move_alg FROM game_moves WHERE game_id=? ORDER BY move_num",
            (gid,)).fetchall()]
        if len(moves) < 16 or any(m is None for m in moves):
            continue
        # Midgame only: the opening is book-like and the ending is forced, so
        # neither separates one evaluator from another.
        lo, hi = 8, int(len(moves) * 0.8)
        if hi <= lo:
            continue
        for i in sorted(rng.sample(range(lo, hi), min(per_game, hi - lo))):
            out.append((gid, moves[:i], moves[i]))
            if len(out) >= n:
                break
    conn.close()
    return out


def measure(net: Path, positions, move_time: float):
    """Returns (hit, game id, chosen move, position index) arrays.

    The chosen MOVE is kept, not just hit/miss, so two nets can be compared on
    exactly the positions where they disagree. Positions where both pick the
    same move carry no information about which is better and only dilute the
    test; conditioning on disagreements is where the power is.

    The position index is carried too, because a net that fails to sync or
    returns no bestmove silently shifts every later row -- which would pair
    net A's move on position 40 against net B's move on position 41.
    """
    sess = EngineSession("titanium-v19", net, engine_bin=ENGINE_BIN,
                         pondering=False)
    hits, gids, moves, idxs = [], [], [], []
    try:
        for k, (gid, prefix, played) in enumerate(positions):
            if not sess.sync(prefix):
                continue
            best = sess.go(move_time)
            if best is None:
                continue
            hits.append(1 if best.strip() == played.strip() else 0)
            gids.append(gid)
            moves.append(best.strip())
            idxs.append(k)
            if (k + 1) % 250 == 0:
                print(f"    {k+1:,}/{len(positions):,}  "
                      f"match={np.mean(hits):.4f}", flush=True)
    finally:
        try:
            sess.close()
        except Exception:
            pass
    return (np.asarray(hits), np.asarray(gids), np.asarray(moves),
            np.asarray(idxs, dtype=np.int64))


def disagreement_report(a, b, positions) -> None:
    """Head-to-head on the positions where the two nets choose differently.

    On agreement positions both nets score identically by construction, so they
    contribute nothing but noise to the paired test. Restricting to
    disagreements turns the question into a clean two-way count: when the nets
    differ, which one played the reference move?
    """
    (lbl_a, h_a, _g_a, m_a, i_a) = a
    (lbl_b, h_b, _g_b, m_b, i_b) = b
    # Align on position index -- both nets may have skipped different rows.
    common = np.intersect1d(i_a, i_b)
    sel_a = np.isin(i_a, common)
    sel_b = np.isin(i_b, common)
    ma, mb = m_a[sel_a], m_b[sel_b]
    ha, hb = h_a[sel_a], h_b[sel_b]
    diff = ma != mb
    n_diff = int(diff.sum())
    print(f"\nhead-to-head on disagreements ({lbl_a} vs {lbl_b})")
    print(f"  aligned positions: {len(common):,}")
    if not n_diff:
        print("  the two nets never disagreed")
        return
    a_right = int(((ha == 1) & (hb == 0) & diff).sum())
    b_right = int(((hb == 1) & (ha == 0) & diff).sum())
    print(f"  disagreed on:      {n_diff:,} ({100*n_diff/len(common):.1f}%)")
    print(f"  {lbl_a} matched reference, {lbl_b} did not: {a_right:,}")
    print(f"  {lbl_b} matched reference, {lbl_a} did not: {b_right:,}")
    n = a_right + b_right
    if n == 0:
        print("  neither matched the reference on any disagreement")
        return
    # Exact binomial two-sided test against 50/50 -- McNemar's test.
    from math import comb
    k = min(a_right, b_right)
    p = min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2.0 ** n))
    share = a_right / n
    print(f"  -> {lbl_a} wins {a_right}/{n} of decisive disagreements "
          f"({100*share:.1f}%), McNemar p={p:.4f}"
          + ("  <-- significant" if p < 0.05 else ""))


def cluster_ci(hits: np.ndarray, gids: np.ndarray, iters: int = 2000, seed: int = 5):
    rng = np.random.default_rng(seed)
    uniq = np.unique(gids)
    by = {g: np.nonzero(gids == g)[0] for g in uniq}
    vals = []
    for _ in range(iters):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by[g] for g in pick])
        vals.append(hits[idx].mean())
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_delta(h_a, h_b, gids, iters: int = 2000, seed: int = 9):
    """Same positions for both nets, so resample games and difference them."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(gids)
    by = {g: np.nonzero(gids == g)[0] for g in uniq}
    vals = []
    for _ in range(iters):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by[g] for g in pick])
        vals.append(h_a[idx].mean() - h_b[idx].mean())
    v = np.asarray(vals)
    p = 2.0 * min((v <= 0).mean(), (v >= 0).mean())
    return float(h_a.mean() - h_b.mean()), float(np.percentile(v, 2.5)), \
        float(np.percentile(v, 97.5)), float(p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", type=Path, action="append", default=[])
    ap.add_argument("--label", action="append", default=[])
    ap.add_argument("--sources", default="zeroink,claustrophobia_dev,wallz,pool_vs_ka")
    ap.add_argument("--positions", type=int, default=1500)
    ap.add_argument("--per-game", type=int, default=4)
    ap.add_argument("--move-time", type=float, default=0.01,
                    help="matches the gate's fixed movetime")
    args = ap.parse_args()

    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    pos = sample_positions(sources, args.positions, args.per_game)
    print(f"positions: {len(pos):,} from {len({g for g, _p, _m in pos}):,} games "
          f"({', '.join(sources)})  @ {args.move_time*1000:.0f}ms\n")
    if not pos:
        print("no positions sampled")
        return 2

    results = []
    for net, lbl in zip(args.net, args.label + [p.stem for p in args.net[len(args.label):]]):
        if not net.is_file():
            print(f"  {lbl}: MISSING {net}")
            continue
        print(f"  measuring {lbl} ...", flush=True)
        h, g, m, i = measure(net, pos, args.move_time)
        lo, hi = cluster_ci(h, g)
        results.append((lbl, h, g, m, i))
        print(f"  {lbl:<18} n={len(h):,}  match={h.mean():.4f}  "
              f"95% [{lo:.4f}, {hi:.4f}]\n", flush=True)

    if len(results) > 1:
        base_lbl, h_base, g_base, _m, i_base = results[0]
        print(f"paired delta vs {base_lbl} (same positions, resampled by game)")
        for lbl, h, g, _mm, i in results[1:]:
            if len(h) != len(h_base):
                print(f"  {lbl}: {len(h):,} rows vs {len(h_base):,}; "
                      f"skipping the marginal paired test (see head-to-head below)")
                continue
            d, lo, hi, p = paired_delta(h, h_base, g_base)
            sig = "" if lo <= 0 <= hi else "  <-- significant"
            print(f"  {lbl:<18} {d:>+.4f}  [{lo:>+.4f}, {hi:>+.4f}]  p={p:.3f}{sig}")
        for r in results[1:]:
            disagreement_report(results[0], r, pos)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
