"""Is the extension head learning opponent-induced path stretching, or a correlation?

The headline result (MAE 3.13 -> 0.64 plies) does not by itself distinguish
those. A model that simply learned the average extension for each BFS distance
would also beat a constant-zero baseline, and would look impressive while having
learned nothing about the opponent.

So the net is scored against a ladder of lookup tables, each strictly more
informed than the last:

  B0  predict 0                     the pure race, the original floor
  B1  predict global mean           knows only that paths get stretched
  B2  predict E[ext | d_win]        knows longer paths stretch more
  B3  predict E[ext | d_win, hands] knows walls in hand matter
  B4  predict E[ext | d_win, hands, d_diff]  knows the race is close or not

B4 is everything obtainable from the scalars WITHOUT looking at the board. If the
network only ties B4, it has learned bookkeeping. Beating B4 requires reading the
actual wall layout and pawn geometry, which is the claim being tested.

The breakdown by true extension is the second, harsher test: regressing to the
conditional mean scores well on aggregate MAE while being useless exactly where
it matters -- the positions where the opponent really can stretch the path.
"""

import argparse
import numpy as np
import torch
import torch.nn as nn

from train_extension import ExtNet, build, load


def table_baseline(keys_tr, ext_tr, keys_va, default):
    """Mean extension per key, falling back to the global mean when unseen."""
    acc, cnt = {}, {}
    for k, e in zip(keys_tr, ext_tr):
        acc[k] = acc.get(k, 0.0) + e
        cnt[k] = cnt.get(k, 0) + 1
    means = {k: acc[k] / cnt[k] for k in acc}
    return np.array([means.get(k, default) for k in keys_va], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="C:/tbstore/ext_adv.bin")
    ap.add_argument("--model", default="C:/tbstore/ext_head.pt")
    ap.add_argument("--rows", type=int, default=800_000)
    a = ap.parse_args()

    import os

    total = os.path.getsize(a.labels) // 28
    half = a.rows // 2
    d_lo = load(a.labels, half, 0)
    d_hi = load(a.labels, half, max(0, total - half))
    d = {k: np.concatenate([d_lo[k], d_hi[k]]) for k in d_lo}

    X, ext, usable, winner, d_win, dtm = build(d)
    X, ext = X[usable], ext[usable]
    winner, d_win = winner[usable], d_win[usable]
    turn = d["turn"][usable]
    w0, w1 = d["w0"][usable], d["w1"][usable]
    d0, d1 = d["d0"][usable], d["d1"][usable]
    d_lose = np.where(winner == 0, d1, d0)
    ddiff = np.clip(d_win - d_lose, -8, 8)

    # Same split as training (seed 0, same permutation).
    np.random.seed(0)
    torch.manual_seed(0)
    idx = np.random.permutation(len(ext))
    cut = int(0.95 * len(idx))
    tr, va = idx[:cut], idx[cut:]

    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    net = ExtNet(ck["n_in"], ck["hidden"])
    net.load_state_dict(ck["state"])
    net.eval()
    with torch.no_grad():
        wt = torch.from_numpy((winner == turn).astype(np.int64))
        pred = net(torch.from_numpy(X[va]))
        pnet = pred.gather(1, wt[va].unsqueeze(1)).squeeze(1).numpy()

    et, ev = ext[tr], ext[va]
    gmean = float(et.mean())

    b0 = np.zeros_like(ev)
    b1 = np.full_like(ev, gmean)
    b2 = table_baseline(list(d_win[tr]), et, list(d_win[va]), gmean)
    k3t = list(zip(d_win[tr], w0[tr], w1[tr]))
    k3v = list(zip(d_win[va], w0[va], w1[va]))
    b3 = table_baseline(k3t, et, k3v, gmean)
    k4t = list(zip(d_win[tr], w0[tr], w1[tr], ddiff[tr]))
    k4v = list(zip(d_win[va], w0[va], w1[va], ddiff[va]))
    b4 = table_baseline(k4t, et, k4v, gmean)

    mae = lambda p: float(np.abs(p - ev).mean())
    print(f"val rows: {len(ev):,}   true ext mean {ev.mean():.3f}  max {ev.max():.0f}")
    print()
    print("=== can the board be ignored? ===")
    rows = [
        ("B0  predict 0 (pure race)", mae(b0)),
        ("B1  global mean", mae(b1)),
        ("B2  E[ext | d_win]", mae(b2)),
        ("B3  E[ext | d_win, hands]", mae(b3)),
        ("B4  E[ext | d_win, hands, d_diff]", mae(b4)),
        ("NET (reads the board)", mae(pnet)),
    ]
    for name, m in rows:
        print(f"   {name:36} MAE {m:6.4f} plies")
    print()
    gain = 100 * (1 - mae(pnet) / mae(b4))
    print(f"NET vs the best board-blind table (B4): {gain:+.1f}% MAE")
    if gain < 5:
        print("   -> the net has essentially learned the lookup table; it is NOT")
        print("      reading the wall layout. That is the failure this test exists for.")
    else:
        print("   -> the net beats everything derivable from the scalars, so it is")
        print("      genuinely using the board, not just d_win and the hand counts.")

    print()
    print("=== where the extension actually is (val) ===")
    print(f"{'true ext':>10} {'n':>9} {'net MAE':>9} {'B4 MAE':>9} {'net mean pred':>14}")
    for lo, hi, lab in [(0, 0, "0"), (1, 2, "1-2"), (3, 5, "3-5"), (6, 10, "6-10"), (11, 99, "11+")]:
        m = (ev >= lo) & (ev <= hi)
        if m.sum() < 50:
            continue
        print(f"{lab:>10} {m.sum():>9,} {np.abs(pnet[m]-ev[m]).mean():>9.3f} "
              f"{np.abs(b4[m]-ev[m]).mean():>9.3f} {pnet[m].mean():>14.3f}")

    print()
    print("=== by BFS distance of the winner ===")
    print(f"{'d_win':>7} {'n':>9} {'true ext':>9} {'net MAE':>9} {'B4 MAE':>9}")
    for lo, hi in [(0, 3), (4, 6), (7, 9), (10, 12), (13, 30)]:
        m = (d_win[va] >= lo) & (d_win[va] <= hi)
        if m.sum() < 50:
            continue
        print(f"{lo}-{hi:<4} {m.sum():>9,} {ev[m].mean():>9.3f} "
              f"{np.abs(pnet[m]-ev[m]).mean():>9.3f} {np.abs(b4[m]-ev[m]).mean():>9.3f}")

    print()
    print("=== by walls in hand ===")
    print(f"{'hands':>8} {'n':>9} {'true ext':>9} {'net MAE':>9} {'B4 MAE':>9}")
    for a0 in range(3):
        for b0_ in range(3):
            m = (w0[va] == a0) & (w1[va] == b0_)
            if m.sum() < 200:
                continue
            print(f"   ({a0},{b0_}) {m.sum():>9,} {ev[m].mean():>9.3f} "
                  f"{np.abs(pnet[m]-ev[m]).mean():>9.3f} {np.abs(b4[m]-ev[m]).mean():>9.3f}")


if __name__ == "__main__":
    main()
