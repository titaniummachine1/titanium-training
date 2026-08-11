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
DELAY_REC = 4


def load_delay(path, limit, skip=0):
    """Per-player arrival from the delay game: 2 x u16 LE, row-aligned to labels.

    This is DISTANCE TO GOAL, not distance to mate. It answers "how long until
    THIS pawn gets home if the opponent spends everything on stopping it", which
    is defined for both players in every position -- unlike DTM, which counts
    only the winner's arrival and leaves the losing head with nothing exact to
    learn from.
    """
    raw = np.fromfile(path, dtype=np.uint8, count=limit * DELAY_REC, offset=skip * DELAY_REC)
    raw = raw[: (len(raw) // DELAY_REC) * DELAY_REC].reshape(-1, 2, 2)
    a = raw.astype(np.uint16)
    return (a[:, 0, 0] | (a[:, 0, 1] << 8)).astype(np.int64), (
        a[:, 1, 0] | (a[:, 1, 1] << 8)
    ).astype(np.int64)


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

    # THE LOSER IS NOT DISCARDED.
    #
    # The eval is a DIFFERENCE of two arrival times, so a head that is never
    # trained makes the whole quantity meaningless however good the other head
    # is -- you cannot tell who is ahead from one side of a subtraction.
    #
    # The loser has no exact arrival: under optimal play they never reach goal.
    # But that IS information, and it is one-sided. They demonstrably do not
    # arrive before the game ends, so
    #
    #     arrival_loser > dtm   =>   ext_loser >= dtm + 1 - free_loser
    #
    # which is a censored observation, not a missing one. It is supervised with a
    # hinge that penalises only predictions BELOW the bound and leaves everything
    # above it free -- no fabricated target, and the information still used.
    #
    # When free_loser already exceeds dtm the bound goes negative and the hinge
    # is vacuous, which correctly encodes "this row says nothing about the loser".
    loser_is_stm = ~win_is_stm
    d_lose = np.where(winner == 0, d["d1"], d["d0"])
    free_lose = 2 * d_lose - loser_is_stm.astype(np.int64)
    ext_lose_min = dtm + 1 - free_lose

    usable = decisive & (d_win < 200) & (d_lose < 200) & (ext >= 0)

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
    return (
        X,
        ext.astype(np.float32),
        usable,
        winner,
        d_win,
        dtm,
        ext_lose_min.astype(np.float32),
    )


class ExtNet(nn.Module):
    """Predicts the extension for BOTH players; the eval is their difference.

    softplus, not a free linear output: the base is a sound lower bound, so a
    negative extension is not merely unlikely, it is impossible. Encoding that in
    the architecture is free and removes a whole class of wrong answers.

    WALLS IN HAND ARE A BUCKET, NOT A SCALAR. `bucket = w_me * 11 + w_opp`, 121
    cells, embedded and added to the hidden pre-activation. Two scalars -- which
    is what the reference engine uses, and what this script used first -- force
    the response to be LINEAR in wall count and additively separable between the
    two hands. Both are false: we measured that (2,0) and (0,2) disagree on 55%
    of states, so the interaction is real, and a wall is worth far more as your
    last than as your ninth.

    The embedding is added to the pre-activation rather than used as an output
    gain because the activation is a clamp: a per-bucket shift can turn hidden
    units ON and OFF, which a per-bucket output weight cannot do -- it can only
    rescale a unit that already fires.

    Zero-initialised, so the model starts exactly where the scalar version does
    and any change is attributable to the buckets.
    """

    N_BUCKETS = 121

    @staticmethod
    def resolution_map(mode="flat"):
        """`[w_me][w_opp] -> bucket id`. Returns (table, n_buckets).

        `flat`      121 cells, one per hand pair.
        `adaptive`  full resolution where walls are scarce, pooled toward the
                    opening.

        The adaptive map exists because wall VALUE is not uniform across the
        grid. Your last wall is decisive; your ninth is nearly fungible with your
        eighth. So the endgame corner deserves individual experts while the
        opening can share, and the pooling is not a compromise for lack of data
        -- it matches the shape of the quantity.

        It also happens to fix the sample-floor problem: a flat 121 spends most
        of its cells where positions are common but wall count barely matters,
        and starves exactly the cells that decide games.
        """
        tbl = np.zeros((11, 11), dtype=np.int64)
        seen = {}
        nxt = 0
        for me in range(11):
            for op in range(11):
                total = me + op
                if total <= 4:
                    key = (me, op)              # 1:1 -- 15 cells
                elif total <= 11:
                    key = (me // 2, op // 2)    # 2x2 pooling
                else:
                    key = (min(me // 3, 3), min(op // 3, 3))  # coarse blocks
                key = (total <= 4, total <= 11) + key
                if key not in seen:
                    seen[key] = nxt
                    nxt += 1
                tbl[me][op] = seen[key]
        return tbl, nxt

    def __init__(self, n_in, hidden=256, use_buckets=True, n_buckets=None):
        super().__init__()
        self.use_buckets = use_buckets
        nb = n_buckets or self.N_BUCKETS
        self.n_buckets = nb
        self.fc1 = nn.Linear(n_in, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, 2)
        if use_buckets:
            self.hand_emb = nn.Embedding(nb, hidden)
            self.hand_bias = nn.Embedding(nb, 1)
            nn.init.zeros_(self.hand_emb.weight)
            nn.init.zeros_(self.hand_bias.weight)

    def forward(self, x, bucket=None):
        h = torch.relu(self.fc1(x))
        if self.use_buckets and bucket is not None:
            h = torch.relu(self.fc2(h) + self.hand_emb(bucket))
            return nn.functional.softplus(self.head(h) + self.hand_bias(bucket))
        h = torch.relu(self.fc2(h))
        return nn.functional.softplus(self.head(h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="C:/tbstore/ext_adv.bin")
    ap.add_argument("--rows", type=int, default=1_500_000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="ext_head.pt")
    ap.add_argument("--chunks", type=int, default=600)
    ap.add_argument("--delay", default=None,
                    help="delay-game sidecar; trains BOTH heads on exact "
                         "distance-to-goal instead of DTM plus a censored bound")
    ap.add_argument("--buckets", choices=["flat", "adaptive"], default="flat",
                    help="flat = 121 cells; adaptive = 1:1 in the endgame, "
                         "pooled toward the opening")
    ap.add_argument("--no-buckets", action="store_true",
                    help="ablate the 121 hand buckets back to two scalars")
    a = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)

    total = os.path.getsize(a.labels) // REC
    print(f"{total:,} records available")

    # Tier 0 is written first and tier 1 last, so read in CHUNKS spread across
    # the whole file. Taking the two ends only would sample a handful of
    # configurations very densely and miss everything between them, which is
    # exactly the diversity a configuration-level split depends on.
    # Spread the read across MANY small chunks rather than a few dense ones.
    # Generalisation is bounded by distinct BOARDS, and each board contributes
    # ~2,000 consecutive rows, so 24 fat chunks sample 24 neighbourhoods while
    # 600 thin ones sample 600.
    n_chunk = a.chunks
    per = max(1, a.rows // n_chunk)
    parts, dl0, dl1 = [], [], []
    for i in range(n_chunk):
        off = int(i * (total - per) / max(1, n_chunk - 1))
        parts.append(load(a.labels, per, off))
        if a.delay:
            x, y = load_delay(a.delay, per, off)
            dl0.append(x)
            dl1.append(y)
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if a.delay:
        d["arrive0"] = np.concatenate(dl0)
        d["arrive1"] = np.concatenate(dl1)

    X, ext, usable, winner, d_win, dtm, ext_lose_min = build(d)

    # DTG mode: both heads get an EXACT target, one per player, so there is no
    # winner/loser asymmetry and no censored bound at all.
    #
    #   ext_p = arrival_p - free_race_p,  free_race_p = 2*d_p - (p == turn)
    #
    # Both are non-negative because the delay game can only be slower than an
    # unobstructed run, which is what keeps softplus honest.
    dtg = a.delay is not None
    if dtg:
        free0 = 2 * d["d0"] - (d["turn"] == 0).astype(np.int64)
        free1 = 2 * d["d1"] - (d["turn"] == 1).astype(np.int64)
        e0 = (d["arrive0"] - free0).astype(np.float32)
        e1 = (d["arrive1"] - free1).astype(np.float32)
        reachable = (d["arrive0"] < 60000) & (d["arrive1"] < 60000)
        usable = usable & reachable & (e0 >= 0) & (e1 >= 0)
        print(
            f"DTG targets: both heads exact. "
            f"p0 ext mean {e0[usable].mean():.3f} max {e0[usable].max():.0f}; "
            f"p1 ext mean {e1[usable].mean():.3f} max {e1[usable].max():.0f}"
        )
    print(f"loaded {len(ext):,} rows, {usable.sum():,} usable ({100*usable.mean():.1f}%)")
    print(f"extension: mean {ext[usable].mean():.3f}  max {ext[usable].max():.0f}  "
          f"zero {100*(ext[usable]==0).mean():.1f}%")

    X, ext = X[usable], ext[usable]
    if dtg:
        e0, e1 = e0[usable], e1[usable]
    ext_lose_min = ext_lose_min[usable]
    winner, dtm = winner[usable], dtm[usable]
    turn = d["turn"][usable]
    w0u, w1u = d["w0"][usable], d["w1"][usable]
    w_me = np.where(turn == 0, w0u, w1u)
    w_opp = np.where(turn == 0, w1u, w0u)
    if a.buckets == "flat":
        bucket = (w_me * 11 + w_opp).astype(np.int64)
        n_buckets = 121
    else:
        tbl, n_buckets = ExtNet.resolution_map("adaptive")
        bucket = tbl[w_me, w_opp]
    present = len(np.unique(bucket))
    print(f"hand buckets: mode={a.buckets}  {n_buckets} defined, "
          f"{present} present in data   hands seen: "
          f"{sorted(set(zip(w_me.tolist(), w_opp.tolist())))[:8]}")
    if present < 5:
        print("  NOTE: too few buckets populated to compare bucket schemes; "
              "this run measures generalisation, not bucketing.")

    # SPLIT BY WALL CONFIGURATION, not by position.
    #
    # All 81x81x2 pawn placements on one board share the same walls, the same
    # corridors, the same everything the model reads except two pawn cells. A
    # random position split puts near-identical rows on both sides and reports a
    # generalisation number that is largely memorisation. Splitting on the board
    # asks the real question: does this work on walls it has never seen?
    cfg = (d["hw"][usable].astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ d["vw"][
        usable
    ].astype(np.uint64)
    uniq = np.unique(cfg)
    np.random.shuffle(uniq)
    n_val_cfg = max(1, int(0.10 * len(uniq)))
    val_cfg = set(uniq[:n_val_cfg].tolist())
    is_val = np.fromiter((c in val_cfg for c in cfg.tolist()), dtype=bool, count=len(cfg))
    tr = np.flatnonzero(~is_val)
    va = np.flatnonzero(is_val)
    print(
        f"split by configuration: {len(uniq):,} boards -> "
        f"{len(uniq)-n_val_cfg:,} train / {n_val_cfg:,} val   "
        f"({len(tr):,} / {len(va):,} rows)"
    )

    Xt = torch.from_numpy(X)
    et = torch.from_numpy(ext)
    # The exact target belongs to the winner's head.
    wt = torch.from_numpy((winner == turn).astype(np.int64))

    bt = torch.from_numpy(bucket)
    lm = torch.from_numpy(ext_lose_min)
    if dtg:
        t0h = torch.from_numpy(e0)
        t1h = torch.from_numpy(e1)
    informative = (ext_lose_min > 0).mean()
    print(f"loser bound is informative on {100*informative:.1f}% of rows "
          f"(elsewhere the loser was already slower than the game was long)")
    net = ExtNet(X.shape[1], a.hidden, use_buckets=not a.no_buckets,
                 n_buckets=n_buckets)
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
            pred = net(xb, bt[b])
            if dtg:
                # Symmetric: head 0 predicts player 0's extension, head 1
                # player 1's. Both exact, no roles, no hinge.
                loss = nn.functional.huber_loss(
                    pred[:, 0], t0h[b], delta=2.0
                ) + nn.functional.huber_loss(pred[:, 1], t1h[b], delta=2.0)
            else:
                pw = pred.gather(1, wb.unsqueeze(1)).squeeze(1)
                pl = pred.gather(1, (1 - wb).unsqueeze(1)).squeeze(1)
                loss = nn.functional.huber_loss(pw, eb, delta=2.0) + torch.relu(
                    lm[b] - pl
                ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
            seen += len(b)
        net.eval()
        with torch.no_grad():
            pv = net(Xt[va], bt[va])
            if dtg:
                m0 = torch.abs(pv[:, 0] - t0h[va]).mean().item()
                m1 = torch.abs(pv[:, 1] - t1h[va]).mean().item()
                mae = (m0 + m1) / 2
                within1 = (
                    ((torch.abs(pv[:, 0] - t0h[va]) < 0.5).float().mean().item())
                    + ((torch.abs(pv[:, 1] - t1h[va]) < 0.5).float().mean().item())
                ) / 2
                # The eval is the DIFFERENCE, so its error is what matters, not
                # either head alone -- correlated errors partly cancel there.
                pdiff = (pv[:, 1] - pv[:, 0]) - (t1h[va] - t0h[va])
                dmae = torch.abs(pdiff).mean().item()
                viol = 0.0
                print(f"epoch {ep+1}/{a.epochs}  train {tot/seen:.4f}  "
                      f"val MAE {mae:.4f} (p0 {m0:.3f} / p1 {m1:.3f})  "
                      f"DELTA MAE {dmae:.4f}  exact(+-0.5) {100*within1:.1f}%  "
                      f"({time.time()-t0:.0f}s)")
                continue
            pwv = pv.gather(1, wt[va].unsqueeze(1)).squeeze(1)
            plv = pv.gather(1, (1 - wt[va]).unsqueeze(1)).squeeze(1)
            mae = torch.abs(pwv - et[va]).mean().item()
            within1 = (torch.abs(pwv - et[va]) < 0.5).float().mean().item()
            # How often the loser head respects its bound. This is the check that
            # the difference -- the actual eval -- means anything.
            viol = (plv < lm[va]).float().mean().item()
        print(f"epoch {ep+1}/{a.epochs}  train {tot/seen:.4f}  "
              f"val MAE {mae:.4f} plies  exact(+-0.5) {100*within1:.1f}%  "
              f"loser-bound violated {100*viol:.1f}%  ({time.time()-t0:.0f}s)")

    torch.save(
        {
            "state": net.state_dict(),
            "n_in": X.shape[1],
            "hidden": a.hidden,
            "use_buckets": not a.no_buckets,
            "n_buckets": n_buckets,
            "bucket_mode": a.buckets,
        },
        a.out,
    )
    print(f"\nsaved {a.out}")
    print(f"MAE improvement over pure race: {base_mae:.4f} -> {mae:.4f} plies "
          f"({100*(1-mae/base_mae):.1f}% reduction)")


if __name__ == "__main__":
    main()
