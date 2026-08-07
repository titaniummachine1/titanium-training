#!/usr/bin/env python3
"""Train the accumulator policy head: move ordering / LMR attention, replacing CAT.

Architecture. The head is a LINEAR PROBE on the value net's hidden layer:

    logit[code] = W[code] . clamp(hidden, 0, 1) + b[code]      code in 0..135

`hidden` is what `evaluate` already computes at every node, before move ordering
runs, so the accumulator is free and only the per-move dot products cost
anything. The accumulator is FROZEN on purpose: eval stays bit-identical, so a
match measures move ordering alone rather than a silently altered evaluation.
Because it is frozen, `hidden` is precomputed once for every row instead of
being recomputed each epoch -- the training loop then only touches a
136 x h matrix.

Targets are the teacher sidecar's MCTS visit distributions, already normalised
over legal moves only. Loss is soft cross-entropy over exactly the moves each
position lists, never over all 136 codes, so the head is never asked to score
a move that was not legal.

Anti-overfitting / anti-forgetting:
  * split by GAME, reusing the feature cache's own train/val indices
    (split_algorithm = game_id_whole_game_...). Positions inside one game are
    highly correlated, so a positional split leaks val into train and reports a
    val loss that flatters the model.
  * weight decay, cosine LR decay with warmup, early stopping on val loss,
    keeping the best checkpoint rather than the last.
  * reports MEAN RANK OF THE TEACHER'S BEST MOVE alongside loss. That is the
    number that predicts alpha-beta node counts: cost is driven by how far down
    the list the best move sits, not by how sharp the distribution is.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO / "training"))

N_CODES = 136  # 0..127 wall square+orientation, 128..135 pawn direction
FV_LEN = 952
WALL_MASK_SLICE = (11, 139)
IDX_BUCKET, IDX_PAWN_ME, IDX_PAWN_OPP = 949, 950, 951


class PolicyHead(nn.Module):
    """One weight vector per move code, scoring the shared hidden layer.

    With `spatial=True` the head also reads a per-cell plane, mirroring how the
    champion's policy head works: it collapses its tower to 2 channels but keeps
    all 81 cells, then maps that flattened map straight to logits. Our
    accumulator has already collapsed space entirely, so the plain head has to
    infer *where* everything is from a 64-dim summary -- and move ordering is
    inherently spatial (which wall slot, which square).

    The cell->code association is LEARNED rather than derived. Hand-deriving
    which cells a move touches means re-deriving row conventions that differ
    between move ids, pawn squares and wall slots, which is precisely where the
    earlier pawn row-flip bug came from.

    Cost note: the spatial term is one matvec per NODE (81 -> n_codes), not per
    move, so it does not scale with the ~130-move list.
    """

    def __init__(self, hidden: int, n_codes: int = N_CODES, spatial: bool = False) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.empty(n_codes, hidden))
        self.b = nn.Parameter(torch.zeros(n_codes))
        nn.init.normal_(self.w, std=0.01)
        self.spatial = spatial
        if spatial:
            self.s = nn.Parameter(torch.empty(n_codes, 81))
            nn.init.normal_(self.s, std=0.01)

    def forward(self, hidden: torch.Tensor, plane: torch.Tensor | None = None) -> torch.Tensor:
        out = hidden @ self.w.t() + self.b
        if self.spatial:
            if plane is None:
                raise ValueError("spatial head requires the per-cell plane")
            out = out + plane @ self.s.t()
        return out

    def forward_legal(self, hidden, codes, plane=None):
        """Score ONLY the listed (legal) codes -- the engine's shape.

        `forward` produces all 136 logits; positions average 55.4 legal moves, so
        ~59% of that output is discarded. This computes just the rows that are
        asked for, which is what inference should do.

        Bit-identical to `forward(...).gather(1, codes)` -- same weights, same
        arithmetic, only fewer of them. The accumulator term was ALREADY
        per-move in the engine; the saving here is the SPATIAL term, which is a
        dense 81 -> 136 matvec producing mostly dead outputs.
        """
        w = self.w[codes]                                  # (B, M, h)
        out = torch.einsum("bh,bmh->bm", hidden, w) + self.b[codes]
        if self.spatial:
            if plane is None:
                raise ValueError("spatial head requires the per-cell plane")
            out = out + torch.einsum("bp,bmp->bm", plane, self.s[codes])
        return out


class ConvPolicyHead(nn.Module):
    """Claustrophobia's policy architecture, scaled down to our budget.

    Theirs: 16 planes -> 20x256 residual tower -> conv1x1 to 2 channels ->
    flatten (2*81) -> FC to logits. We keep the SHAPE and shrink the tower,
    feeding the 5 per-cell route planes the engine already computes.

    The point of the comparison is that their design builds its features from
    the raw board, whereas ours reuses an accumulator the search maintains for
    free. Their 162->n_codes FC alone is ~22k MACs per node, already above our
    whole per-call ordering budget, so this arm is expected to be expensive --
    the question is whether the quality justifies it.
    """

    def __init__(self, planes: int = 5, ch: int = 8, n_codes: int = N_CODES,
                 blocks: int = 1, hidden: int = 0, bn: int = 2) -> None:
        super().__init__()
        # hidden>0 keeps the accumulator term. The search maintains the
        # accumulator for evaluation anyway, so a conv-only head pays full price
        # for spatial features while discarding information that is already free.
        self.hidden = hidden
        if hidden:
            self.w = nn.Parameter(torch.empty(n_codes, hidden))
            self.b = nn.Parameter(torch.zeros(n_codes))
            nn.init.normal_(self.w, std=0.01)
        layers = [nn.Conv2d(planes, ch, 3, padding=1), nn.ReLU()]
        for _ in range(max(0, blocks - 1)):
            layers += [nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU()]
        self.tower = nn.Sequential(*layers)
        # bn is the encoder->decoder bottleneck width. It multiplies the FC,
        # which is the dominant cost, so it matters far more than tower width.
        self.bn = bn
        self.bottleneck = nn.Sequential(nn.Conv2d(ch, bn, 1), nn.ReLU())
        self.fc = nn.Linear(bn * 81, n_codes)

    def forward(self, hidden, plane):
        x = plane.view(plane.shape[0], -1, 9, 9)
        x = self.bottleneck(self.tower(x))
        out = self.fc(x.reshape(x.shape[0], -1))
        if self.hidden:
            out = out + hidden @ self.w.t() + self.b
        return out

    def forward_legal(self, hidden, codes, plane):
        """Score ONLY the listed (legal) codes. See PolicyHead.forward_legal.

        Here the decoder FC (bn*81 -> 136) is the dominant cost and is entirely
        dense, so skipping dead outputs saves the most of any arm. The tower and
        bottleneck are per-NODE and unaffected -- they must run regardless.
        """
        x = plane.view(plane.shape[0], -1, 9, 9)
        x = self.bottleneck(self.tower(x)).reshape(plane.shape[0], -1)   # (B, bn*81)
        out = (torch.einsum("bf,bmf->bm", x, self.fc.weight[codes])
               + self.fc.bias[codes])
        if self.hidden:
            out = out + torch.einsum("bh,bmh->bm", hidden, self.w[codes]) + self.b[codes]
        return out


def head_macs(head: nn.Module, h: int, n_moves: int = 55, legal_only: bool = True) -> int:
    """Approximate MACs per ordering call, for budget comparison.

    n_moves defaults to 55, the MEASURED mean legal-move count on this corpus
    (78,269,653 moves / 1,411,901 positions = 55.4). It used to default to 130,
    which inflated every per-move term ~2.4x and made the deployable heads look
    far more expensive than they are -- the linear head was reported at ~566
    MACs/node against CAT's 220 budget when the real figure is ~241.

    legal_only reflects scoring just the legal moves rather than all 136 codes.
    The per-move terms are legal-only either way; what changes is the DECODER
    (spatial 81->n_codes, conv fc bn*81->n_codes), which is dense and otherwise
    computes ~59% dead outputs.
    """
    n_codes = N_CODES
    dec_out = n_moves if legal_only else n_codes
    if isinstance(head, ConvPolicyHead):
        total = 0
        for m in head.tower:
            if isinstance(m, nn.Conv2d):
                total += 81 * m.in_channels * m.out_channels * 9   # per-node
        total += 81 * head.bottleneck[0].in_channels * head.bn      # per-node
        total += head.fc.in_features * dec_out                      # decoder
        if head.hidden:
            total += n_moves * head.hidden                          # per-move
        return total
    total = n_moves * h                                             # per-move
    if getattr(head, "spatial", False):
        total += 81 * dec_out                                       # decoder
    return total


def make_optimizer(head: nn.Module, args):
    """AdamW, or Muon on the exactly-2D matrices with AdamW on the rest.

    Muon = MomentUm Orthogonalized by Newton-Schulz: orthogonalize the momentum
    buffer (polar factor, approximated by Newton-Schulz so no SVD is needed) and
    apply that instead of the raw buffer, so no single singular direction
    dominates the step. It is defined for 2D weight matrices; biases stay on
    AdamW, per the method.

    Expectation, stated up front: the h=64 head measured train 2.1144 vs val
    2.1179 -- a capacity signature, not an optimisation one. A better optimiser
    should reach the same floor faster rather than lower it.
    """
    if args.optimizer == "adamw":
        return torch.optim.AdamW(head.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    if not hasattr(torch.optim, "Muon"):
        print("torch.optim.Muon unavailable; falling back to adamw", flush=True)
        return torch.optim.AdamW(head.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    # torch.optim.Muon requires EXACTLY 2D params; biases go to AdamW.
    mats = [p for p in head.parameters() if p.ndim == 2]
    rest = [p for p in head.parameters() if p.ndim != 2]
    opts = []
    if mats:
        # Muon's update-norm geometry differs from Adam's, so the same numeric LR
        # is not a comparable step size -- scale it down rather than reusing --lr
        # verbatim and calling the comparison fair.
        opts.append(torch.optim.Muon(mats, lr=args.lr * args.muon_lr_scale,
                                     weight_decay=args.weight_decay))
    if rest:
        opts.append(torch.optim.AdamW(rest, lr=args.lr,
                                      weight_decay=args.weight_decay))
    return _MultiOpt(opts)


class _MultiOpt:
    """Drive Muon and AdamW together behind one optimizer-shaped interface."""

    def __init__(self, opts):
        self.opts = opts
        self.param_groups = [g for o in opts for g in o.param_groups]

    def zero_grad(self, set_to_none: bool = True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def step(self):
        for o in self.opts:
            o.step()


def masked_soft_ce(logits, codes, probs, mask):
    """Soft cross-entropy over each row's listed moves only.

    Padding entries are pushed to -inf before the softmax so they cannot take
    probability mass away from real legal moves.
    """
    picked = torch.gather(logits, 1, codes.long())
    picked = picked.masked_fill(~mask, float("-inf"))
    logp = picked - torch.logsumexp(picked, dim=1, keepdim=True)
    logp = torch.where(mask, logp, torch.zeros_like(logp))
    return -(probs * logp).sum(dim=1).mean()


@torch.no_grad()
def ordering_metrics(logits, codes, probs, mask):
    """(top-1 agreement, mean rank of the teacher's best move, 1-based)."""
    picked = torch.gather(logits, 1, codes.long()).masked_fill(~mask, float("-inf"))
    best = probs.masked_fill(~mask, -1.0).argmax(dim=1)
    top1 = (best == picked.argmax(dim=1)).float().mean().item()
    best_score = torch.gather(picked, 1, best.unsqueeze(1))
    rank = ((picked > best_score) & mask).sum(dim=1).float() + 1.0
    return top1, rank.mean().item()


def keyview(a: np.ndarray) -> np.ndarray:
    """View an (N, 16) uint8 key array as N opaque scalars for fast joins."""
    a = np.ascontiguousarray(a.astype(np.uint8))
    return a.view(np.dtype((np.void, a.shape[1]))).ravel()


def build_pack(targets_npz, keep_target_idx, max_moves):
    """Pad the ragged CSR targets into (codes, probs, mask) for the kept rows."""
    off = targets_npz["offsets"]
    mc = targets_npz["move_codes"]
    pr = targets_npz["probs"]
    n = len(keep_target_idx)
    codes = np.zeros((n, max_moves), dtype=np.uint8)
    probs = np.zeros((n, max_moves), dtype=np.float32)
    mask = np.zeros((n, max_moves), dtype=bool)
    for i, t in enumerate(keep_target_idx):
        s, e = off[t], off[t + 1]
        k = min(e - s, max_moves)
        codes[i, :k] = mc[s:s + k]
        probs[i, :k] = pr[s:s + k]
        mask[i, :k] = True
        tot = probs[i, :k].sum()
        if tot > 0:
            probs[i, :k] /= tot  # renormalise if truncated by max_moves
    return codes, probs, mask


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=_REPO / "training/data/feature_cache_h64")
    ap.add_argument("--targets", type=Path,
                    default=_REPO / "training/data/policy_head/policy_targets_v1.npz")
    ap.add_argument("--weights", type=Path,
                    default=_REPO / "training/runs/h64_policy/net_weights_h64.bin")
    ap.add_argument("--out-dir", type=Path, default=_REPO / "training/runs/h64_policy")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--max-moves", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20260802)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--arch", choices=["linear","spatial","conv","hybrid"], default=None,
                    help="conv = Claustrophobia-shaped tower->1x1->FC, scaled down")
    ap.add_argument("--conv-ch", type=int, default=8)
    ap.add_argument("--conv-blocks", type=int, default=1)
    ap.add_argument("--conv-bn", type=int, default=2,
                    help="bottleneck channels; multiplies the decoder FC")
    ap.add_argument("--spatial", action="store_true",
                    help="add the champion-style per-cell plane term (ROUTE_ME)")
    ap.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw")
    ap.add_argument("--muon-lr-scale", type=float, default=0.1,
                    help="Muon step geometry differs from Adam's; --lr is not "
                         "directly comparable, so scale it for the 2D group")
    args = ap.parse_args()

    if args.arch is None:
        args.arch = 'spatial' if args.spatial else 'linear'
    args.spatial = args.arch in ('spatial', 'conv', 'hybrid')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(1)  # measured optimum on this box

    print("accumulator FROZEN -- only the policy head trains, so eval stays "
          "bit-identical and a match measures ordering alone.", flush=True)

    # ---- load the value net and its hidden width -------------------------
    from titanium_training.training.trainer import HalfPW, read_net_h
    h = read_net_h(args.weights)
    net = HalfPW(str(args.weights))
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    print(f"value net h={h} from {args.weights.name}", flush=True)

    # ---- join policy targets to cache rows -------------------------------
    row_keys = np.load(args.cache_dir / "row_position_keys.npy")
    tgt = np.load(args.targets)
    rv, tv = keyview(row_keys), keyview(tgt["position_keys"])
    order = np.argsort(rv)
    pos = np.clip(np.searchsorted(rv[order], tv), 0, len(order) - 1)
    cand = order[pos]
    hit = rv[cand] == tv
    rows = cand[hit]
    tidx = np.flatnonzero(hit)
    print(f"joined {len(rows):,}/{len(tv):,} policy rows to cache rows", flush=True)
    if len(rows) == 0:
        raise SystemExit("no rows joined -- cache and targets disagree on keys")

    # ---- game-based split, reusing the cache's own indices ---------------
    val_rows = set(np.load(args.cache_dir / "val_indices.npy").tolist())
    is_val = np.fromiter((int(r) in val_rows for r in rows), dtype=bool, count=len(rows))
    print(f"split by game: train {(~is_val).sum():,}  val {is_val.sum():,}", flush=True)

    if args.max_rows:
        keep = np.zeros(len(rows), dtype=bool)
        keep[:args.max_rows] = True
        rows, tidx, is_val = rows[keep], tidx[keep], is_val[keep]

    # ---- precompute hidden once (accumulator is frozen) ------------------
    data = np.memmap(args.cache_dir / "positions.bin", dtype=np.float32, mode="r")
    data = data.reshape(-1, FV_LEN)
    t0 = time.time()
    hid = torch.empty(len(rows), h, dtype=torch.float32)
    CH = 16384
    for i in range(0, len(rows), CH):
        sel = rows[i:i + CH]
        fv = np.asarray(data[sel])
        b = {
            "wall_mask": torch.from_numpy(fv[:, WALL_MASK_SLICE[0]:WALL_MASK_SLICE[1]].copy()),
            "bucket": torch.from_numpy(fv[:, IDX_BUCKET].astype(np.int64)),
            "pawn_me": torch.from_numpy(fv[:, IDX_PAWN_ME].astype(np.int64)),
            "pawn_opp": torch.from_numpy(fv[:, IDX_PAWN_OPP].astype(np.int64)),
        }
        with torch.no_grad():
            hid[i:i + len(sel)] = net.hidden_features(b)
        if i % (CH * 20) == 0:
            print(f"  hidden {i:,}/{len(rows):,}", flush=True)
    print(f"hidden precomputed in {time.time()-t0:.0f}s -> {tuple(hid.shape)}", flush=True)

    # ROUTE_ME occupies fv[139:220]. Verified to share the pawn cell indexing
    # (ROUTE_ME[pawn_me] == 1.0 on 100% of sampled rows) and the same canonical
    # frame as the accumulator, so it lines up with the mirrored move codes.
    plane = None
    if args.spatial:
        n_pl = 405 if args.arch in ('conv', 'hybrid') else 81
        plane = torch.empty(len(rows), n_pl, dtype=torch.float32)
        for i in range(0, len(rows), CH):
            sel = rows[i:i + CH]
            hi = 544 if args.arch in ('conv', 'hybrid') else 220
            plane[i:i + len(sel)] = torch.from_numpy(
                np.asarray(data[sel][:, 139:hi]).copy())
        print(f"spatial plane loaded -> {tuple(plane.shape)}", flush=True)

    # Truncation silently discards the BOTTOM of each ranking -- exactly the part
    # move ordering needs, since cost is driven by how far down the best move sits.
    # Champion targets list every legal move (up to 132), so the 64 default cuts
    # the tail on most rows unless it is raised.
    _off = tgt["offsets"]
    _lens = np.diff(_off)[tidx]
    _over = int((_lens > args.max_moves).sum())
    if _over:
        print(f"WARNING: --max-moves {args.max_moves} truncates {_over:,}/{len(tidx):,} "
              f"rows ({100*_over/len(tidx):.1f}%); longest row is {int(_lens.max())} moves. "
              f"The dropped moves are the LOWEST-ranked ones, which is the ranking "
              f"move ordering depends on. Pass --max-moves {int(_lens.max())}.",
              flush=True)

    codes_np, probs_np, mask_np = build_pack(tgt, tidx, args.max_moves)
    codes = torch.from_numpy(codes_np)
    probs = torch.from_numpy(probs_np)
    mask = torch.from_numpy(mask_np)

    tr = np.flatnonzero(~is_val)
    va = np.flatnonzero(is_val)
    if len(va) == 0:
        raise SystemExit("empty validation split -- refusing to train blind")

    head = (ConvPolicyHead(planes=5, ch=args.conv_ch, blocks=args.conv_blocks,
                           bn=args.conv_bn,
                           hidden=(h if args.arch == 'hybrid' else 0))
            if args.arch in ('conv', 'hybrid')
            else PolicyHead(h, spatial=args.spatial))
    macs = head_macs(head, h)
    print(f"arch={args.arch} params={sum(q.numel() for q in head.parameters()):,} "
          f"MACs/call={macs:,} (~{macs*0.068:.0f}/node, CAT budget 220) "
          f"optimizer={args.optimizer}", flush=True)
    opt = make_optimizer(head, args)
    steps_per_epoch = max(1, math.ceil(len(tr) / args.batch))
    total_steps = steps_per_epoch * args.epochs

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * step / max(1, args.warmup)
        p = (step - args.warmup) / max(1, total_steps - args.warmup)
        return args.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    @torch.no_grad()
    def evaluate(idx):
        head.eval()
        tot = n = 0.0
        t1s, ranks = [], []
        for i in range(0, len(idx), args.batch):
            s = idx[i:i + args.batch]
            lg = head(hid[s], None if plane is None else plane[s])
            tot += masked_soft_ce(lg, codes[s], probs[s], mask[s]).item() * len(s)
            n += len(s)
            a, b_ = ordering_metrics(lg, codes[s], probs[s], mask[s])
            t1s.append(a * len(s)); ranks.append(b_ * len(s))
        head.train()
        return tot / n, sum(t1s) / n, sum(ranks) / n

    best = float("inf"); best_state = None; bad = 0; step = 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for ep in range(args.epochs):
        perm = np.random.permutation(tr)
        run = cnt = 0.0
        for i in range(0, len(perm), args.batch):
            s = perm[i:i + args.batch]
            cur_lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = cur_lr * g.get("_lr_mul", 1.0)
            lg = head(hid[s], None if plane is None else plane[s])
            loss = masked_soft_ce(lg, codes[s], probs[s], mask[s])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            run += loss.item() * len(s); cnt += len(s); step += 1
        vl, vt1, vrank = evaluate(va)
        print(f"epoch {ep+1:>3}  train {run/cnt:.4f}  val {vl:.4f}  "
              f"top1 {vt1*100:.1f}%  mean_rank {vrank:.2f}", flush=True)
        if vl < best - 1e-5:
            best = vl; bad = 0
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop at epoch {ep+1} (no val gain in {bad})", flush=True)
                break

    if best_state is not None:
        head.load_state_dict(best_state)
    vl, vt1, vrank = evaluate(va)
    print(f"BEST val {vl:.4f}  top1 {vt1*100:.1f}%  mean_rank {vrank:.2f}")

    # `/` and `%` share precedence and bind left-to-right, so the format must be
    # parenthesised or Python evaluates (out_dir / "...") % h and raises.
    ckpt = args.out_dir / f"policy_head_{args.arch}_h{h}.pt"
    torch.save({"arch": args.arch, "h": h, "n_codes": N_CODES,
                "state_dict": head.state_dict(),
                "val_loss": vl, "top1": vt1, "mean_rank": vrank}, ckpt)
    blob = None
    if args.arch in ("linear", "spatial"):
        # Flat blob for the engine loader: header, W, b, then S when present.
        blob = args.out_dir / f"policy_head_h{h}.bin"
        vals = head.w.detach().reshape(-1).tolist() + head.b.detach().tolist()
        if args.spatial:
            vals += head.s.detach().reshape(-1).tolist()
        blob.write_bytes(struct.pack("<QQ", h, N_CODES)
                         + struct.pack(f"<{len(vals)}f", *vals))
    else:
        # conv weights need a different engine-side reader than the flat
        # W/b(/S) layout; not emitting a blob that the loader would misparse.
        print("note: conv arch checkpointed as .pt only -- the engine's flat "
              "blob reader does not describe a conv tower", flush=True)
    (args.out_dir / "policy_head_metrics.json").write_text(json.dumps(
        {"arch": args.arch, "h": h, "n_codes": N_CODES, "val_loss": vl,
         "top1": vt1, "mean_rank": vrank, "macs_per_call": head_macs(head, h),
         "params": sum(q.numel() for q in head.parameters()),
         "train_rows": int(len(tr)), "val_rows": int(len(va))}, indent=2))
    print(f"wrote {ckpt}\nwrote {blob}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
