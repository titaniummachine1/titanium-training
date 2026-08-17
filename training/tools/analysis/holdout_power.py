#!/usr/bin/env python3
"""A properly powered version of the independent-position probe.

`training/holdout_check.py` answers the right question on too few positions: its
frozen sample yields 524 scorable rows, so the 95% interval is +/-4.0% and the
cycle-to-cycle differences it reports (0.6698 -> 0.6775 -> 0.6622) are four
positions each. That cannot resolve a strength change the 1000-game gate calls
at +/-3.1%.

Two changes buy the power, neither of which touches holdout_check's frozen table
(the loop records that number every cycle and it must stay comparable):

1. **Several positions per game.** The original takes ONE midgame position per
   independent game and throws the rest away. Positions from one game share an
   outcome, so they are correlated -- the fix for that is to report a
   game-clustered interval, not to discard the data.
2. **AUC alongside sign agreement.** Agreement thresholds the eval at zero and
   discards the magnitude, which is most of the signal. AUC asks "does the net
   rank won positions above lost ones?", which is both more sensitive on the
   same rows AND closer to what alpha-beta actually consumes -- ordering, not
   calibration.

    py -3.12 training/tools/analysis/holdout_power.py --net a.bin --net b.bin
    py -3.12 training/tools/analysis/holdout_power.py --rebuild --per-game 6
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from pathlib import Path

import numpy as np

_TRAINING = Path(__file__).resolve().parents[2]
if str(_TRAINING) not in sys.path:
    sys.path.insert(0, str(_TRAINING))

from db_import import GAMES_DB_PATH          # noqa: E402
from holdout_check import INDEPENDENT        # noqa: E402  (same source list)

SCHEMA = """
CREATE TABLE IF NOT EXISTS holdout_positions_v2 (
    pos_key    TEXT PRIMARY KEY,
    game_id    TEXT NOT NULL,
    outcome_p0 INTEGER NOT NULL
);
"""


def build_sample(per_game: int, max_games: int, seed: int = 20260817) -> list[tuple]:
    conn = sqlite3.connect(f"file:{GAMES_DB_PATH}?mode=ro", uri=True)
    q = ",".join("?" for _ in INDEPENDENT)
    games = conn.execute(
        f"SELECT game_id, outcome_p0 FROM games "
        f"WHERE source IN ({q}) AND outcome_p0 != 0", INDEPENDENT).fetchall()
    rng = random.Random(seed)
    rng.shuffle(games)
    print(f"  {len(games):,} independent decided games available")

    out: list[tuple] = []
    used_games = 0
    for gid, outcome in games[:max_games]:
        rows = conn.execute(
            "SELECT pos_key FROM game_moves WHERE game_id=? ORDER BY move_num",
            (gid,)).fetchall()
        if len(rows) < 12:
            continue
        # Same midgame window as the original: openings are near-even and
        # endings trivially decided, so neither separates evaluators.
        lo, hi = 8, max(9, int(len(rows) * 0.8))
        idxs = sorted(rng.sample(range(lo, hi), min(per_game, hi - lo)))
        took = 0
        for i in idxs:
            pos_key = rows[i][0]
            rec = conn.execute(
                "SELECT position_data FROM positions WHERE pos_key=?",
                (pos_key,)).fetchone()
            # Only the JSON form is scorable in Python. This filter is why the
            # original sample shrank from 1200 to 524.
            if not rec or not rec[0] or bytes(rec[0])[:1] != b"{":
                continue
            out.append((pos_key, str(gid), int(outcome)))
            took += 1
        if took:
            used_games += 1
    conn.close()
    print(f"  sampled {len(out):,} positions from {used_games:,} games")
    return out


def load_sample() -> list[tuple]:
    conn = sqlite3.connect(str(GAMES_DB_PATH))
    conn.executescript(SCHEMA)
    rows = conn.execute(
        "SELECT pos_key, game_id, outcome_p0 FROM holdout_positions_v2").fetchall()
    conn.close()
    return [(k, g, int(o)) for k, g, o in rows]


def score_net(net_path: Path, sample: list[tuple]) -> dict:
    from titanium_training.models.halfpw import Net, forward

    conn = sqlite3.connect(f"file:{GAMES_DB_PATH}?mode=ro", uri=True)
    net = Net.load(str(net_path))
    evals, labels, games = [], [], []
    skipped = 0
    for pos_key, gid, outcome in sample:
        r = conn.execute("SELECT position_data, side_to_move FROM positions "
                         "WHERE pos_key=?", (pos_key,)).fetchone()
        if not r or not r[0]:
            continue
        try:
            rec = json.loads(bytes(r[0]).decode("utf-8")
                             if isinstance(r[0], (bytes, bytearray)) else r[0])
            cp = float(forward(net, rec))
        except Exception:
            skipped += 1
            continue
        stm = int(rec.get("turn", r[1] or 0))
        evals.append(cp if stm == 0 else -cp)     # to P0's point of view
        labels.append(1 if outcome > 0 else 0)
        games.append(gid)
    conn.close()

    e = np.asarray(evals, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    g = np.asarray(games)
    if len(e) == 0:
        return {"n": 0}

    agree = float(((e > 0) == (y > 0)).mean())
    auc = _auc(e, y)
    lo, hi = _cluster_bootstrap_auc(e, y, g)
    return {"n": len(e), "skipped": skipped, "games": len(set(games)),
            "agreement": round(agree, 4), "auc": round(auc, 4),
            "auc_lo": round(lo, 4), "auc_hi": round(hi, 4),
            "_e": e, "_y": y, "_g": g}


def paired_auc_delta(a: dict, b: dict, iters: int = 2000, seed: int = 11):
    """95% interval for AUC(a) - AUC(b), resampling whole games.

    Both nets are scored on the SAME positions, so the comparison is paired and
    an unpaired overlap-of-intervals eyeball is the wrong test -- it hides real
    differences. Each bootstrap draw recomputes BOTH AUCs on the same resampled
    games and takes the difference, which cancels the shared position noise.
    """
    e_a, e_b, y, g = a["_e"], b["_e"], a["_y"], a["_g"]
    rng = np.random.default_rng(seed)
    uniq = np.unique(g)
    idx_by_game = {gm: np.nonzero(g == gm)[0] for gm in uniq}
    vals = []
    for _ in range(iters):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_game[gm] for gm in pick])
        va, vb = _auc(e_a[idx], y[idx]), _auc(e_b[idx], y[idx])
        if not (np.isnan(va) or np.isnan(vb)):
            vals.append(va - vb)
    v = np.asarray(vals)
    point = _auc(e_a, y) - _auc(e_b, y)
    # two-sided p for "no difference", by bootstrap sign
    p = 2.0 * min((v <= 0).mean(), (v >= 0).mean())
    return point, float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), float(p)


def _auc(scores: np.ndarray, y: np.ndarray) -> float:
    """Rank-based AUC, ties averaged. 0.5 = no ranking ability."""
    pos, neg = int(y.sum()), int((1 - y).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    # average ranks within tie groups
    s = scores[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def _cluster_bootstrap_auc(scores, y, games, iters: int = 400, seed: int = 7):
    """95% interval resampling whole GAMES, not positions.

    Positions from one game share an outcome, so a position-level interval would
    claim precision the data does not have.
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(games)
    idx_by_game = {gm: np.nonzero(games == gm)[0] for gm in uniq}
    vals = []
    for _ in range(iters):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_game[gm] for gm in pick])
        v = _auc(scores[idx], y[idx])
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", type=Path, action="append", default=[],
                    help="repeatable; each net is scored on the SAME sample")
    ap.add_argument("--label", action="append", default=[],
                    help="repeatable, parallel to --net")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--per-game", type=int, default=6)
    ap.add_argument("--max-games", type=int, default=4000)
    args = ap.parse_args()

    if args.rebuild:
        print("rebuilding v2 holdout sample ...")
        rows = build_sample(args.per_game, args.max_games)
        conn = sqlite3.connect(str(GAMES_DB_PATH))
        conn.executescript(SCHEMA)
        conn.execute("DELETE FROM holdout_positions_v2")
        conn.executemany(
            "INSERT OR IGNORE INTO holdout_positions_v2"
            "(pos_key, game_id, outcome_p0) VALUES (?,?,?)", rows)
        conn.commit()
        conn.close()

    sample = load_sample()
    if not sample:
        print("no v2 sample; run with --rebuild first")
        return 2
    print(f"sample: {len(sample):,} positions "
          f"from {len({g for _k, g, _o in sample}):,} independent games\n")

    if not args.net:
        return 0
    labels = args.label + [p.parent.name or p.stem for p in args.net[len(args.label):]]
    print(f"  {'net':<22} {'n':>7} {'agree':>7} {'AUC':>7} {'AUC 95% (by game)':>22}")
    scored: list[tuple[str, dict]] = []
    for net, lbl in zip(args.net, labels):
        if not net.is_file():
            print(f"  {lbl:<22} MISSING {net}")
            continue
        r = score_net(net, sample)
        scored.append((lbl, r))
        print(f"  {lbl:<22} {r['n']:>7,} {r['agreement']:>7.4f} {r['auc']:>7.4f} "
              f"   [{r['auc_lo']:.4f}, {r['auc_hi']:.4f}]")

    if len(scored) > 1:
        base_lbl, base = scored[0]
        print(f"\npaired AUC delta vs {base_lbl} (same positions, resampled by game)")
        print(f"  {'net':<22} {'dAUC':>8} {'95% interval':>22} {'p':>8}")
        for lbl, r in scored[1:]:
            d, lo, hi, p = paired_auc_delta(r, base)
            sig = "" if lo <= 0 <= hi else "  <-- significant"
            print(f"  {lbl:<22} {d:>+8.4f}   [{lo:>+.4f}, {hi:>+.4f}] {p:>8.3f}{sig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
