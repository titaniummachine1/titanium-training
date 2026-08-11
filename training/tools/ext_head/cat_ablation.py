"""Is CAT worth feeding to the DTM/extension network?

CAT is the engine's wall-impact heatmap -- for each cell, how much damage a wall
placed there would do. That is a priori the most relevant feature imaginable for
this network, because the quantity being predicted IS "how much will the opponent
stretch my path with the walls they still hold". If CAT does not help here, it is
unlikely to help anywhere.

It is also currently DEAD WEIGHT in the engine: the shipped blob carries nonzero
CAT weights, but the block that consumes them was removed from `evaluate()`, and
`eval_cat_heat` measures 0.00% of search time. So this doubles as a test of
whether reviving it is worth anything.

THE TEST is a paired ablation. Identical data, identical split, identical
architecture and seed -- the only difference is 405 extra input columns (5 CAT
fields x 81 cells). Anything other than the CAT columns being held fixed would
make the comparison meaningless.

Reported on a CONFIGURATION-level split, not a position-level one: every pawn
placement on a board shares that board's CAT map, so a random position split
would let the model memorise maps it will also be tested on.
"""

import argparse
import json
import os
import struct
import subprocess
import time

import numpy as np
import torch
import torch.nn as nn

from train_extension import ExtNet, build, load

REC = 28


CAT_REC = 405


def load_cat(path, limit, skip=0):
    """Read the CAT sidecar: 5 planes x 81 cells, u8, row-aligned to the labels.

    Written by `tblabels --cat`, natively -- about 6 us per position against
    6.5 ms through the JSON batch command, which is what made including CAT by
    default affordable at all.

    Scaling mirrors the writer: witness fields are raw u8, propagated_p0/p1 were
    divided by 4 and the combined field by 8 to fit a byte. They are a diffusion
    field, so range matters more than precision.
    """
    raw = np.fromfile(path, dtype=np.uint8, count=limit * CAT_REC, offset=skip * CAT_REC)
    raw = raw[: (len(raw) // CAT_REC) * CAT_REC].reshape(-1, CAT_REC).astype(np.float32)
    out = np.empty_like(raw)
    out[:, 0:162] = raw[:, 0:162] / 4.0        # witness p0, p1
    out[:, 162:324] = raw[:, 162:324] / 50.0   # propagated p0, p1
    out[:, 324:405] = raw[:, 324:405] / 50.0   # propagated combined
    return out


def fetch_cat(packed_rows, engine, chunk=20000):
    """LEGACY: CAT via the engine's JSON batch command.

    Kept only for spot-checking the sidecar against the engine's own output.
    Far too slow for a real corpus -- 6.5 ms per position against 6 us.
    """
    n = len(packed_rows)
    out = np.zeros((n, 405), dtype=np.float32)
    got = 0
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        buf = bytearray()
        for i in range(start, end):
            buf += struct.pack("<I", i)
            buf += packed_rows[i].tobytes()
        t0 = time.time()
        p = subprocess.run(
            [engine, "cat-packed-batch"], input=bytes(buf), capture_output=True
        )
        if p.returncode != 0:
            raise RuntimeError(p.stderr.decode()[:400])
        for line in p.stdout.decode().splitlines():
            if not line.strip():
                continue
            j = json.loads(line)
            if not j.get("ok"):
                continue
            r = j["row"]
            v = np.concatenate(
                [
                    np.array(j["cat_witness_p0_field"], dtype=np.float32) / 4.0,
                    np.array(j["cat_witness_p1_field"], dtype=np.float32) / 4.0,
                    np.array(j["cat_propagated_p0_field"], dtype=np.float32) / 200.0,
                    np.array(j["cat_propagated_p1_field"], dtype=np.float32) / 200.0,
                    np.array(j["cat_propagated_field"], dtype=np.float32) / 400.0,
                ]
            )
            out[r] = v
            got += 1
        print(f"   CAT {end:,}/{n:,}  ({time.time()-t0:.0f}s for this chunk)", flush=True)
    print(f"   CAT computed for {got:,} of {n:,} rows")
    return out


def run(X, ext, winner, turn, tr, va, epochs, hidden, lr, batch, tag):
    """Train one arm. Seeded identically so the arms differ only in inputs."""
    torch.manual_seed(0)
    np.random.seed(0)
    net = ExtNet(X.shape[1], hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    Xt = torch.from_numpy(X)
    et = torch.from_numpy(ext)
    wt = torch.from_numpy((winner == turn).astype(np.int64))
    best = float("inf")
    for ep in range(epochs):
        net.train()
        perm = tr[np.random.permutation(len(tr))]
        for i in range(0, len(perm), batch):
            b = perm[i : i + batch]
            pred = net(Xt[b])
            pw = pred.gather(1, wt[b].unsqueeze(1)).squeeze(1)
            loss = nn.functional.huber_loss(pw, et[b], delta=2.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = net(Xt[va])
            pwv = pv.gather(1, wt[va].unsqueeze(1)).squeeze(1)
            mae = torch.abs(pwv - et[va]).mean().item()
        best = min(best, mae)
        print(f"   [{tag}] epoch {ep+1}/{epochs}  val MAE {mae:.4f}")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="C:/tbstore/ext_adv.bin")
    ap.add_argument("--engine", default="C:/gitProjects/Quoridor best AI/engine/target/release/titanium.exe")
    ap.add_argument("--rows", type=int, default=120_000)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=2048)
    a = ap.parse_args()

    total = os.path.getsize(a.labels) // REC
    n_chunk = 16
    per = max(1, a.rows // n_chunk)
    parts, packed = [], []
    for i in range(n_chunk):
        off = int(i * (total - per) / max(1, n_chunk - 1))
        parts.append(load(a.labels, per, off))
        raw = np.fromfile(a.labels, dtype=np.uint8, count=per * REC, offset=off * REC)
        packed.append(raw.reshape(-1, REC)[:, :24])
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    packed = np.concatenate(packed)

    X, ext, usable, winner, d_win, dtm, _lm = build(d)
    X, ext = X[usable], ext[usable]
    winner = winner[usable]
    turn = d["turn"][usable]
    packed = packed[usable]
    print(f"{len(ext):,} usable rows, ext mean {ext.mean():.3f}")

    np.random.seed(0)
    cfg = (d["hw"][usable].astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ d["vw"][
        usable
    ].astype(np.uint64)
    uniq = np.unique(cfg)
    np.random.shuffle(uniq)
    val_cfg = set(uniq[: max(1, int(0.10 * len(uniq)))].tolist())
    is_val = np.fromiter((c in val_cfg for c in cfg.tolist()), dtype=bool, count=len(cfg))
    tr, va = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    print(f"{len(uniq):,} configurations -> {len(tr):,} train / {len(va):,} val rows")

    print("\ncomputing CAT ...")
    cat = fetch_cat(packed, a.engine)
    nz = (cat != 0).any(axis=1).mean()
    print(f"   rows with any nonzero CAT: {100*nz:.1f}%")

    print("\n=== ARM A: without CAT ===")
    a_mae = run(X, ext, winner, turn, tr, va, a.epochs, a.hidden, a.lr, a.batch, "no-cat")
    print("\n=== ARM B: with CAT (405 extra inputs) ===")
    Xc = np.concatenate([X, cat], axis=1)
    b_mae = run(Xc, ext, winner, turn, tr, va, a.epochs, a.hidden, a.lr, a.batch, "cat")

    print()
    print(f"without CAT : best val MAE {a_mae:.4f} plies   ({X.shape[1]} inputs)")
    print(f"with CAT    : best val MAE {b_mae:.4f} plies   ({Xc.shape[1]} inputs)")
    delta = 100 * (1 - b_mae / a_mae)
    print(f"CAT changes MAE by {delta:+.1f}%")
    if delta < 2:
        print("  -> not worth it: 405 extra inputs and a heatmap build per eval")
        print("     for no measurable gain. Leave CAT out of the DTM head.")
    else:
        print("  -> CAT carries signal the wall bitboard alone does not.")


if __name__ == "__main__":
    main()
