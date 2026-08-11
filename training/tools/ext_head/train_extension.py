"""Train the path-extension head: lower bound from BFS, upper bound from the net.

THE ARCHITECTURE UNDER TEST
---------------------------
Quoridor evaluation is not an abstract score, it is a race. Each player's
shortest path is computed exactly by an adversarial interleaved flood (both
wavefronts advance together; either side may jump any cell the opponent could
occupy at that level), which is an optimistic LOWER bound on arrival. The
network's only job is the upper bound: how much longer than that it actually
takes.

    plies_me  = arrival(d_me)  + ext_me
    plies_opp = arrival(d_opp) + ext_opp
    eval      = plies_opp - plies_me          # in PLIES, no logistic scale

`ext >= 0` holds by construction because the base is a sound lower bound, so the
head is structurally non-negative (softplus) rather than free to invent a
negative correction.

Only the WINNER has an exact extension target: under optimal play the loser never
arrives, so there is no ply count to regress. Inventing one would be a fabricated
label. The loser's head is therefore trained only through the sign of the
difference.

WHAT SUCCESS LOOKS LIKE
-----------------------
The floor to beat was measured with the extension forced to zero, over 1.1M
proven-won positions:

    top-1 against the proven best move   65.5%
    throws the win outright              30.2%

Mean absolute ply error is reported too, but it is the WEAKER metric: the free
race already explains 99.9% of DTM variance at (0,0) while still throwing the win
30% of the time. Variance-explained is the wrong lens for a ranking problem --
sibling moves differ by one or two plies, so a tiny extension term is exactly
what orders them. Ranking is the metric that matters.
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn

REC = 28


def load(path, limit, skip=0):
    """Read the 28-byte label records into arrays, in the ENGINE frame.

    Bytes 1-5 are stored in the dataset frame, where player 0 is the engine's
    pawn[1]; the distances in bytes 26-27 are in the engine frame. Mixing those
    up pairs every position with the other player's distance -- a bug that trains
    perfectly well and evaluates wrong -- so the conversion happens once, here.
    """
    raw = np.fromfile(path, dtype=np.uint8, count=limit * REC, offset=skip * REC)
    raw = raw[: (len(raw) // REC) * REC].reshape(-1, REC)
    score = raw[:, 24:26].copy().view(np.int16).ravel().astype(np.int32)
    return {
        "p0": raw[:, 2].astype(np.int64),      # engine pawn[0]
        "p1": raw[:, 1].astype(np.int64),      # engine pawn[1]
        "w0": raw[:, 4].astype(np.int64),      # engine wl[0]
        "w1": raw[:, 3].astype(np.int64),      # engine wl[1]
        "turn": 1 - raw[:, 5].astype(np.int64),
        "hw": raw[:, 8:16].copy().view(np.uint64).ravel(),
        "vw": raw[:, 16:24].copy().view(np.uint64).ravel(),
        "d0": raw[:, 26].astype(np.int64),
        "d1": raw[:, 27].astype(np.int64),
        "score": score,
    }


def build(d):
    """Features, extension target, and the mask of rows that carry one."""
    n = len(d["score"])
    decisive = d["score"] != 0
    dtm = np.where(d["score"] > 0, d["score"] - 1, -d["score"] - 1)
    win_is_stm = d["score"] > 0
    winner = np.where(win_is_stm, d["turn"], 1 - d["turn"])
    d_win = np.where(winner == 0, d["d0"], d["d1"])

    # arrival_ply: the mover steps at plies 1,3,5..., the waiter at 2,4,6...
    free = 2 * d_win - win_is_stm.astype(np.int64)
    ext = dtm - free
    usable = decisive & (d_win < 200) & (ext >= 0)

    bits = np.unpackbits(
        np.stack([d["hw"], d["vw"]]).T.copy().view(np.uint8).reshape(n, 16),
        axis=1,
        bitorder="little",
    ).astype(np.float32)  # 128 wall slots

    pawn = np.zeros((n, 162), dtype=np.float32)
    pawn[np.arange(n), d["p0"]] = 1.0
    pawn[np.arange(n), 81 + d["p1"]] = 1.0

    scal = np.stack(
        [
            d["d0"] / 20.0,
            d["d1"] / 20.0,
            (d["d0"] - d["d1"]) / 20.0,
            d["w0"] / 10.0,
            d["w1"] / 10.0,
            d["turn"].astype(np.float64),
        ],
        axis=1,
    ).astype(np.float32)

    X = np.concatenate([pawn, bits, scal], axis=1)
    return X, ext.astype(np.float32), usable, winner, d_win, dtm


class ExtNet(nn.Module):
    """Predicts the extension for BOTH players; the eval is their difference.

    softplus, not a free linear output: the base is a sound lower bound, so a
    negative extension is not merely unlikely, it is impossible. Encoding that in
    the architecture is free and removes a whole class of wrong answers.
    """

    def __init__(self, n_in, hidden=256):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden, 2)

    def forward(self, x):
        return nn.functional.softplus(self.head(self.body(x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="C:/tbstore/ext_adv.bin")
    ap.add_argument("--rows", type=int, default=1_500_000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="ext_head.pt")
    a = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)

    total = os.path.getsize(a.labels) // REC
    print(f"{total:,} records available")

    # Tier 0 is written first and tier 1 last, so take from both ends rather
    # than the head alone -- otherwise the model only ever sees empty hands.
    half = a.rows // 2
    d_lo = load(a.labels, half, 0)
    d_hi = load(a.labels, half, max(0, total - half))
    d = {k: np.concatenate([d_lo[k], d_hi[k]]) for k in d_lo}

    X, ext, usable, winner, d_win, dtm = build(d)
    print(f"loaded {len(ext):,} rows, {usable.sum():,} usable ({100*usable.mean():.1f}%)")
    print(f"extension: mean {ext[usable].mean():.3f}  max {ext[usable].max():.0f}  "
          f"zero {100*(ext[usable]==0).mean():.1f}%")

    X, ext = X[usable], ext[usable]
    winner, dtm = winner[usable], dtm[usable]
    turn = d["turn"][usable]

    # Split by POSITION here is acceptable only because we are testing whether
    # the residual is learnable at all; a deployment run must split by wall
    # CONFIGURATION, since all 81x81x2 pawn placements on one board are one
    # correlated blob and a random split would report a fiction.
    idx = np.random.permutation(len(ext))
    cut = int(0.95 * len(idx))
    tr, va = idx[:cut], idx[cut:]

    Xt = torch.from_numpy(X)
    et = torch.from_numpy(ext)
    # The exact target belongs to the winner's head.
    wt = torch.from_numpy((winner == turn).astype(np.int64))

    net = ExtNet(X.shape[1], a.hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    n_par = sum(p.numel() for p in net.parameters())
    print(f"model: {X.shape[1]} -> {a.hidden} -> {a.hidden} -> 2   ({n_par:,} params)")

    # Baseline: predict zero extension everywhere. This is the pure race, and it
    # is what the network has to beat.
    base_mae = float(np.abs(ext[va]).mean())
    print(f"\nbaseline (ext=0 everywhere): val MAE {base_mae:.4f} plies\n")

    for ep in range(a.epochs):
        net.train()
        perm = tr[np.random.permutation(len(tr))]
        tot, seen, t0 = 0.0, 0, time.time()
        for i in range(0, len(perm), a.batch):
            b = perm[i : i + a.batch]
            xb, eb, wb = Xt[b], et[b], wt[b]
            pred = net(xb)
            # Supervise only the winner's head: the loser never arrives under
            # optimal play, so it has no exact ply count to regress against.
            pw = pred.gather(1, wb.unsqueeze(1)).squeeze(1)
            loss = nn.functional.huber_loss(pw, eb, delta=2.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
            seen += len(b)
        net.eval()
        with torch.no_grad():
            pv = net(Xt[va])
            pwv = pv.gather(1, wt[va].unsqueeze(1)).squeeze(1)
            mae = torch.abs(pwv - et[va]).mean().item()
            within1 = (torch.abs(pwv - et[va]) < 0.5).float().mean().item()
        print(f"epoch {ep+1}/{a.epochs}  train {tot/seen:.4f}  "
              f"val MAE {mae:.4f} plies  exact(+-0.5) {100*within1:.1f}%  "
              f"({time.time()-t0:.0f}s)")

    torch.save({"state": net.state_dict(), "n_in": X.shape[1], "hidden": a.hidden}, a.out)
    print(f"\nsaved {a.out}")
    print(f"MAE improvement over pure race: {base_mae:.4f} -> {mae:.4f} plies "
          f"({100*(1-mae/base_mae):.1f}% reduction)")


if __name__ == "__main__":
    main()
