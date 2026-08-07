#!/usr/bin/env python3
"""Can "lengthen their path, not ours" order walls better than CAT?

CAT is the incumbent wall orderer and it is weak: it ranks the search-best
wall first only 15.5% of the time, against 7.6% for random
(`cat_ordering_measurement.json`). Wall-best nodes are 16.4% of all nodes, so
this is the one large regime with a beatable incumbent.

The candidate signal (user's): a good wall increases the OPPONENT's shortest
path without increasing your own. Plus a refinement — when you are already
winning, the best move preserves the advantage rather than grabbing more, so
the criterion should change sign-weight with race position.

Scored per candidate wall, by actually placing it and re-flooding:

    d_own = own_dist_after  - own_dist_before      (cost to me)
    d_opp = opp_dist_after  - opp_dist_before      (damage to them)

Rankers compared, all against the SAME candidate lists CAT was scored on:

    damage        d_opp                      naive "hurt them"
    asym          d_opp - d_own              the asymmetric cut
    asym2         d_opp - 2*d_own            own-path damage weighted double
    safe          -d_own  (tie-break d_opp)  preserve advantage, for when ahead
    race_adaptive asym when behind/level, safe when ahead

If `asym` clears CAT's 15.5% this is worth implementing in Rust; the distance
fields it needs are already computed in `order_moves_prior`. If it does not,
the wall-ordering idea dies here for the price of one script.

Usage:
    python analyze_asymmetric_cut.py --limit 6000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]
sys.path.insert(0, str(_HERE))

from build_dataset import build_dataset  # noqa: E402
from policy_encoding import decode_packed, dist_field  # noqa: E402

ACTION_NONE = 0xFFFF
TOPK = 16
UNREACHABLE = 255


def action_to_slot(a: int, turn: int):
    """Canonical wall action -> (is_h, slot). None for non-wall actions."""
    if 81 <= a < 145:
        cs = a - 81
        return True, (63 - cs) if turn == 1 else cs
    if 145 <= a < 209:
        cs = a - 145
        return False, (63 - cs) if turn == 1 else cs
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--turso-db", type=Path,
                    default=_REPO / "training/data/canonical/labels_turso.db")
    ap.add_argument("--turso-table", default="titanium_order_games_fresh_1s")
    ap.add_argument("--min-depth", type=int, default=4)
    ap.add_argument("--limit", type=int, default=6000,
                    help="wall-best rows to score")
    ap.add_argument("--out", type=Path,
                    default=_REPO / "training/docs/asymmetric_cut.json")
    args = ap.parse_args()

    data = build_dataset([], turso_db=args.turso_db, turso_table=args.turso_table,
                         val_frac=0.15, min_depth=args.min_depth,
                         exclude_fail_low=True)
    best_idx = data["val_best_idx"].astype(np.int64)
    keep = best_idx < TOPK
    packed = data["val_packed"][keep]
    turn = data["val_turn"][keep].astype(np.int64)
    top = data["val_top"][keep].astype(np.int64)
    target = best_idx[keep]

    best_action = np.take_along_axis(top, target[:, None], axis=1).ravel()
    wall_best = (best_action >= 81) & (best_action < 209)
    idx = np.flatnonzero(wall_best)
    rng = np.random.RandomState(5)
    if args.limit and len(idx) > args.limit:
        idx = np.sort(rng.choice(idx, args.limit, replace=False))

    rankers = ["damage", "asym", "asym2", "safe", "race_adaptive"]
    hits = {k: 0 for k in rankers}
    hits_by_race = {k: {"behind": [0, 0], "level": [0, 0], "ahead": [0, 0]}
                    for k in rankers}
    rand_sum = 0.0
    scored = 0

    print(f"scoring {len(idx):,} wall-best positions...", flush=True)
    for n_done, i in enumerate(idx):
        if n_done and n_done % 1000 == 0:
            print(f"  {n_done:,}/{len(idx):,}", flush=True)
        f = decode_packed(packed[i])
        me = int(turn[i])
        hw, vw = f["hw"], f["vw"]
        d0 = dist_field(0, hw, vw)
        d1 = dist_field(8, hw, vw)
        own_p = f["pawn0"] if me == 0 else f["pawn1"]
        opp_p = f["pawn1"] if me == 0 else f["pawn0"]
        own_before = int(d0[own_p]) if me == 0 else int(d1[own_p])
        opp_before = int(d1[opp_p]) if me == 0 else int(d0[opp_p])
        if own_before >= UNREACHABLE or opp_before >= UNREACHABLE:
            continue

        cands, d_own, d_opp = [], [], []
        for k in range(TOPK):
            a = int(top[i, k])
            if a == ACTION_NONE:
                continue
            sl = action_to_slot(a, me)
            if sl is None:
                continue
            is_h, slot = sl
            hw2 = hw | (1 << slot) if is_h else hw
            vw2 = vw | (1 << slot) if not is_h else vw
            e0 = dist_field(0, hw2, vw2)
            e1 = dist_field(8, hw2, vw2)
            own_after = int(e0[own_p]) if me == 0 else int(e1[own_p])
            opp_after = int(e1[opp_p]) if me == 0 else int(e0[opp_p])
            if own_after >= UNREACHABLE or opp_after >= UNREACHABLE:
                continue  # would seal a player off: not a legal wall
            cands.append(k)
            d_own.append(own_after - own_before)
            d_opp.append(opp_after - opp_before)

        if len(cands) < 2 or int(target[i]) not in cands:
            continue
        scored += 1
        do = np.array(d_own, dtype=np.float64)
        dp = np.array(d_opp, dtype=np.float64)
        tpos = cands.index(int(target[i]))
        race = opp_before - own_before
        bucket = "behind" if race <= -1 else ("level" if race == 0 else "ahead")
        rand_sum += 1.0 / len(cands)

        scores = {
            "damage": dp,
            "asym": dp - do,
            "asym2": dp - 2.0 * do,
            "safe": -do + 0.001 * dp,
            "race_adaptive": (dp - do) if race <= 0 else (-do + 0.001 * dp),
        }
        for name, s in scores.items():
            # strictly-greater test: ties count as a miss, matching a stable sort
            ahead_n = int((s > s[tpos]).sum())
            ok = 1 if ahead_n == 0 else 0
            hits[name] += ok
            hits_by_race[name][bucket][0] += ok
            hits_by_race[name][bucket][1] += 1

    print(f"\nscored {scored:,} positions "
          f"(rows dropped where the best wall left the candidate set)")
    print(f"\n{'ranker':>16}  {'top1':>8}   vs CAT 15.5%   vs random")
    res = {"scored": scored, "random_baseline": rand_sum / max(1, scored)}
    for name in rankers:
        t1 = hits[name] / max(1, scored)
        res[name] = t1
        flag = "BEATS CAT" if t1 > 0.155 else ""
        print(f"{name:>16}  {t1:>7.1%}   {t1 - 0.155:>+7.1%}      "
              f"{t1 / max(1e-9, res['random_baseline']):>4.2f}x  {flag}")
    print(f"{'random':>16}  {res['random_baseline']:>7.1%}")

    print(f"\n{'ranker':>16}  {'behind':>10}  {'level':>10}  {'ahead':>10}")
    res["by_race"] = {}
    for name in rankers:
        row = hits_by_race[name]
        cells, out = [], {}
        for b in ("behind", "level", "ahead"):
            h, t = row[b]
            v = h / t if t else float("nan")
            out[b] = {"top1": v, "n": t}
            cells.append(f"{v:>9.1%}")
        res["by_race"][name] = out
        print(f"{name:>16}  " + "  ".join(cells))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
