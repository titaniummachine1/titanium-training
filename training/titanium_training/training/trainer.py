"""Fine-tune HalfPW NNUE weights from self-play game outcomes.

Uses sigmoid cross-entropy (WDL loss): outcome +1/-1 is mapped to a target
win probability, and the net's centipawn eval is passed through sigmoid to
get a predicted probability.  Trains ALL weights (ws, b1, w2, w1c, po, px)
starting from the current net_weights.bin.

Checkpoints are saved every --checkpoint-steps steps and on every best-val-loss.
Resume is allowed only from checkpoints stamped with the current feature schema.

Usage:
    python training/nnue_cli.py train --data training/data/games.jsonl
    python training/nnue_cli.py train --data training/data/games.jsonl --resume  # auto-finds latest ckpt
    python training/nnue_cli.py train --data training/data/games.jsonl --resume --ckpt path/to/ckpt.pt

Options:
    --data PATH          JSONL file from datagen.py
    --weights PATH       Starting weights (default: engine/src/weights/net_weights.bin)
    --out-dir DIR        Checkpoint + output directory (default: training/checkpoints)
    --epochs N           Number of passes over data (default: 20)
    --batch N            Batch size (default: 512)
    --lr LR              Learning rate (default: 1e-3)
    --scale S            Sigmoid temperature in cp (default: 400)
    --checkpoint-steps N Save every N steps (default: 1000)
    --val-split F        Fraction of data held out for validation (default: 0.05)
    --resume             Resume from latest checkpoint in --out-dir
    --ckpt PATH          Resume from specific checkpoint file
    --cpu                Force CPU even if CUDA is available
"""

import sys
from pathlib import Path

_TRAINING_ROOT = Path(__file__).resolve().parents[2]
if str(_TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRAINING_ROOT))

import argparse
import json
import math
import random
import sqlite3
import struct
import time
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from phase_calibration import cap_target_scalar, cap_targets, describe as describe_phase_cap
from titanium_training.models.field_planes import (
    CHOKE_P0,
    CHOKE_P1,
    CONTESTED,
    CORRIDOR_DELTA_P0,
    CORRIDOR_DELTA_P1,
    encode_contested,
    FIELD_PLANE_COUNT,
    GOAL_INV_P0,
    GOAL_INV_P1,
    PATH_CROSS_P0,
    PATH_CROSS_P1,
    PAWN_FWD_P0,
    PAWN_FWD_P1,
    rec_field,
)
from titanium_training.validation.engine_identity import assert_engine_ready

# ── constants matching halfpw.py / net.rs ────────────────────────────────────

# NET_H is per-blob now, not a fixed constant: every net_weights.bin-format
# file starts with an 8-byte little-endian NET_H header (see
# engine/src/titanium/net.rs read_h_header / training/tools/net2net_widen.py),
# read once when a HalfPW is constructed. This is what lets a differently
# -widened net (e.g. the net2net_widen.py Net2Net experiment) load and train
# with zero source edits, matching the engine side.
H_HEADER_LEN = 8
# Walls-in-hand embedding: 11 x 11 ordered (walls_me, walls_opp) pairs. Must stay
# in step with WH_PAIRS / wh_index in engine/src/titanium/eval/nnue.rs.
WH_PAIRS = 121
TLV_MAGIC = b"TNW1"

# Must match QA / QB in engine/src/titanium/eval/nnue.rs. If these drift apart the
# net trains against one grid and runs on another.
QA = 1024.0
QB = 4096.0


class _FakeQuant(torch.autograd.Function):
    """Round to the int16 grid forward; pass the gradient straight through.

    Rounding has zero gradient almost everywhere, so a naive implementation would
    stop training the moment it was switched on. The straight-through estimator
    is the standard fix: the backward pass pretends the rounding was the identity.
    """

    @staticmethod
    def forward(ctx, x, scale):
        return torch.clamp(torch.round(x * scale), -32768, 32767) / scale

    @staticmethod
    def backward(ctx, g):
        return g, None


def fq(x, scale: float):
    """Fake-quantize a weight tensor to the engine's fixed-point grid."""
    return _FakeQuant.apply(x, scale)
WSKIP_LEN = 20
FIELD_SHAPE = (81,)


def _payload_f64s(h: int) -> int:
    return WSKIP_LEN + h + h + 9 * 128 * h + 81 * h + 81 * h + math.prod(FIELD_SHAPE) * FIELD_PLANE_COUNT


def read_net_h(weights_path) -> int:
    with open(weights_path, "rb") as f:
        header = f.read(H_HEADER_LEN)
    (h,) = struct.unpack("<Q", header)
    return h


# Backward-compat default (only used by the couple of standalone/manual tools
# that still assume a fixed 32-wide legacy blob, e.g. train_linear_only.py).
NET_H = 32
W1C_SHAPE = (9, 128, NET_H)
PO_SHAPE = (81, NET_H)
PX_SHAPE = (81, NET_H)
NET_WEIGHT_F64S = _payload_f64s(NET_H)

NET_MIRC = [(8 - i // 9) * 9 + (8 - i % 9) for i in range(81)]
NET_MIRS = [(7 - i // 8) * 8 + (7 - i % 8) for i in range(64)]
NET_BKT  = [(i // 9 // 3) * 3 + (i % 9) // 3 for i in range(81)]

ROOT    = Path(__file__).resolve().parents[3]
WEIGHTS = ROOT / "engine" / "src" / "weights" / "net_weights.bin"
TRAINING_SCHEMA = "halfpw-wh121-ws20-v2"
# Validation-metric identity: best_val is only comparable within matching semantics.
LOSS_SEMANTICS_VERSION = "wdl-bce-sigmoid-scale400-v1"
PHASE_CLASSIFIER_VERSION = "walls-remaining-opening8plus-endgame0-v1"
COHORT_DEFINITION_VERSION = "explicit-fresh-recent-anchor-v1"


def current_validation_semantics(*, validation_manifest_hash: str | None = None) -> dict:
    """Stamp identifying the validation world that produced best_val."""
    import hashlib

    schema_hash = hashlib.sha256(TRAINING_SCHEMA.encode("utf-8")).hexdigest()
    return {
        "feature_schema": TRAINING_SCHEMA,
        "feature_schema_hash": schema_hash,
        "validation_manifest_hash": validation_manifest_hash,
        "loss_semantics_version": LOSS_SEMANTICS_VERSION,
        "phase_classifier_version": PHASE_CLASSIFIER_VERSION,
        "cohort_definition_version": COHORT_DEFINITION_VERSION,
    }


def validation_semantics_compatible(ckpt: dict, current: dict | None = None) -> bool:
    """True iff checkpoint best_val may be compared against a new validation loss."""
    cur = current or current_validation_semantics(
        validation_manifest_hash=ckpt.get("validation_manifest_hash")
    )
    required = (
        "feature_schema_hash",
        "loss_semantics_version",
        "phase_classifier_version",
        "cohort_definition_version",
    )
    for key in required:
        if ckpt.get(key) is None:
            return False
        if ckpt.get(key) != cur.get(key):
            return False
    # Manifest hash: if either side has one, both must match.
    ckpt_mh = ckpt.get("validation_manifest_hash")
    cur_mh = cur.get("validation_manifest_hash")
    if ckpt_mh is not None and cur_mh is not None and ckpt_mh != cur_mh:
        return False
    return True


from titanium_training.store.config import GAME_STORE_DB
from titanium_training.store.guards import LegacyTrainingSourceError, assert_canonical_training_db
from titanium_training.store.lib import load_games_for_training, load_games_for_training_ids

# ── model ─────────────────────────────────────────────────────────────────────

class HalfPW(nn.Module):
    """Differentiable HalfPW forward pass, initialised from net_weights.bin."""

    def __init__(self, weights_path, *, fresh_h: int | None = None):
        super().__init__()
        if fresh_h is not None:
            self._init_fresh(fresh_h)
            return
        # One reader for both blob formats -- legacy positional AND the section
        # table this trainer writes. Reading the 8-byte legacy header directly
        # decoded a TLV blob's magic as an absurd NET_H, so any widened net was
        # unloadable here.
        from titanium_training.models.halfpw import Net as _BlobNet

        blob = _BlobNet.load(Path(weights_path))
        h = blob.h
        w1c_shape = (9, 128, h)
        po_shape = (81, h)
        px_shape = (81, h)

        def _p(vals, shape=None):
            t = torch.tensor(list(vals), dtype=torch.float32)
            return nn.Parameter(t.view(*shape) if shape else t)

        self.h = h
        self.ws = _p(blob.ws)
        self.b1 = _p(blob.b1)
        self.w2 = _p(blob.w2)
        self.w1c = _p(blob.w1c, w1c_shape)
        self.po = _p(blob.po, po_shape)
        self.px = _p(blob.px, px_shape)
        # The route and CAT tails still sit in a legacy blob here, but the
        # engine stopped reading both (v19.4.9, v19.5.1) so they are not taken.
        # `take` is sequential and nothing follows them, so skipping is enough.
        #
        # Walls-in-hand starts at ZERO on purpose: the engine treats an absent
        # WH__ section as zero-filled, so a fresh run begins from exactly the
        # eval that ships today and learns away from it, rather than starting
        # from a perturbed net whose first epochs are spent recovering.
        #
        # Row 0 -- hands (0,0) -- never receives a gradient when --exclude-solved
        # is on, because `_drop_solved` removes exactly that pair. That is
        # correct rather than a gap: those positions are resolved exactly by
        # `cert_win` without consulting the net, so the row is unreachable at
        # inference for the same reason it is untrained. It stays zero, which is
        # what the engine would use anyway. Exactly one of the 121 rows is
        # affected; (0,k) and (k,0) for k>0 all still train.
        self.wh = _p(blob.wh, (WH_PAIRS, h))  # zeros when the blob has no WH__ section
        # Off unless --qat; the accessors below are then the identity, so the
        # non-QAT path is untouched.
        self.qat = False

    def _init_fresh(self, h: int) -> None:
        """Random init, no v13 inheritance.

        Scale: the hidden pre-activation is a sum of one `b1`, one `po`, one
        `px`, one `wh` row and up to ~40 active `w1c` rows. Drawing from
        U(-s, s) with s = 1/sqrt(fan) keeps that sum inside the clipped ReLU's
        [0,1] window at init -- units that start saturated have zero gradient
        through the clamp and never train.
        """
        import math as _m

        self.h = h
        fan = 44.0  # ~40 wall rows + b1 + po + px + wh
        s = 1.0 / _m.sqrt(fan)

        def u(*shape):
            return nn.Parameter(torch.empty(*shape).uniform_(-s, s))

        # ws is the hand-crafted scalar skip, not part of the hidden layer; it
        # is width-independent and starting it at zero lets the net learn those
        # terms rather than fight a random prior on them.
        self.ws = nn.Parameter(torch.zeros(WSKIP_LEN))
        # Positive bias so the clipped ReLU starts mid-range, not clamped off.
        self.b1 = nn.Parameter(torch.full((h,), 0.5))
        self.w2 = u(h)
        self.w1c = u(9, 128, h)
        self.po = u(81, h)
        self.px = u(81, h)
        self.wh = nn.Parameter(torch.zeros(WH_PAIRS, h))
        self.qat = False
        print(f"FRESH INIT: NET_H={h}, no seed weights "
              f"({sum(p.numel() for p in self.parameters()):,} params)")

    # Weight accessors. Every read of a quantised weight in the forward passes
    # goes through these so QAT is a single switch rather than a rewrite.
    def _b1(self):
        return fq(self.b1, QA) if self.qat else self.b1

    def _w2(self):
        return fq(self.w2, QB) if self.qat else self.w2

    def _w1c(self):
        return fq(self.w1c, QA) if self.qat else self.w1c

    def _po(self):
        return fq(self.po, QA) if self.qat else self.po

    def _px(self):
        return fq(self.px, QA) if self.qat else self.px

    def _wh(self):
        return fq(self.wh, QA) if self.qat else self.wh

    def hidden_features(self, b):
        """Frozen leaf representation before value projection; useful for sidecar heads."""
        bucket     = b["bucket"]
        wall_mask  = b["wall_mask"].float()
        pawn_me    = b["pawn_me"]
        pawn_opp   = b["pawn_opp"]

        w1c_sel = self._w1c()[bucket]
        acc     = (w1c_sel * wall_mask.unsqueeze(-1)).sum(dim=1)
        hid     = (self._b1() + acc + self._po()[pawn_me] + self._px()[pawn_opp]
                   + self._wh()[b["wh_idx"]])
        return hid.clamp(0.0, 1.0)

    def forward_trace(self, b):
        """Batched forward with intermediates — raw scalar path matches ``search.rs``."""
        from titanium_training.models.eval_forward import EvalTrace

        ws = self.ws
        d_me_raw = b["d_me"].float()
        d_opp_raw = b["d_opp"].float()
        w_me_raw = b["w_me"].float()
        w_opp_raw = b["w_opp"].float()
        width_opp = b["width_opp"].float()
        pd = d_opp_raw - d_me_raw
        wd = w_me_raw - w_opp_raw

        out = (
            ws[0]
            + ws[1] * pd
            + ws[2] * wd
            + ws[3] * d_me_raw
            + ws[4] * d_opp_raw
            + ws[9] * pd * (w_me_raw + w_opp_raw) / 20.0
            + ws[10] * wd * (d_me_raw + d_opp_raw) / 16.0
        )
        w_opp_zero = w_opp_raw == 0.0
        w_me_zero = w_me_raw == 0.0
        # search.rs uses if/elif — opponent-zero branch wins when both are zero.
        out = out + ws[6] * w_opp_zero.float()
        out = out + ws[5] * (w_opp_zero & (d_me_raw <= d_opp_raw)).float()
        out = out + ws[8] * (w_me_zero & ~w_opp_zero).float()
        out = out + ws[7] * (w_me_zero & ~w_opp_zero & (d_opp_raw <= d_me_raw - 1.0)).float()
        three = torch.tensor(3.0, device=d_me_raw.device, dtype=d_me_raw.dtype)
        out = out + ws[11] * torch.minimum(w_me_raw, three) * (d_opp_raw <= 4.0).float()
        out = out + ws[12] * torch.minimum(w_opp_raw, three) * (d_me_raw <= 4.0).float()
        out = out + ws[13] * pd * w_opp_raw / 10.0
        scalar_out = out

        width_contrib = ws[15] * width_opp

        bucket = b["bucket"]
        wall_mask = b["wall_mask"].float()
        pawn_me = b["pawn_me"]
        pawn_opp = b["pawn_opp"]
        w1c_sel = self._w1c()[bucket]
        acc = (w1c_sel * wall_mask.unsqueeze(-1)).sum(dim=1)
        hid = (self._b1().unsqueeze(0) + acc + self._po()[pawn_me] + self._px()[pawn_opp]
               + self._wh()[b["wh_idx"]])
        hidden_clip = hid.clamp(0.0, 1.0)
        neural_out = (self._w2().unsqueeze(0) * hidden_clip * 200.0).sum(dim=-1)
        final_cp = scalar_out + width_contrib + neural_out
        traces: list[EvalTrace] = []
        batch = int(d_me_raw.shape[0])
        for i in range(batch):
            traces.append(
                EvalTrace(
                    scalar_inputs={
                        "d_me": float(d_me_raw[i]),
                        "d_opp": float(d_opp_raw[i]),
                        "w_me": float(w_me_raw[i]),
                        "w_opp": float(w_opp_raw[i]),
                        "pd": float(pd[i]),
                        "wd": float(wd[i]),
                        "width_opp": float(width_opp[i]),
                    },
                    scalar_out=float(scalar_out[i].detach()),
                    width_contrib=float(width_contrib[i].detach()),
                    wall_acc=acc[i].detach().cpu().tolist(),
                    hidden_pre=hid[i].detach().cpu().tolist(),
                    hidden_clip=hidden_clip[i].detach().cpu().tolist(),
                    neural_out=float(neural_out[i].detach()),
                    final_cp=int(final_cp[i].item()),
                )
            )
        return traces

    def forward(self, b):
        """
        b: dict of batched tensors (see QuoridorDataset.__getitem__).
        Returns centipawn eval [N] from the side-to-move's perspective.

        Raw scalar inputs match ``search.rs::evaluate()`` and ``halfpw.forward(normed=False)``.
        """
        ws = self.ws
        d_me_raw = b["d_me"].float()
        d_opp_raw = b["d_opp"].float()
        w_me_raw = b["w_me"].float()
        w_opp_raw = b["w_opp"].float()
        pd = d_opp_raw - d_me_raw
        wd = w_me_raw - w_opp_raw

        out = (
            ws[0]
            + ws[1] * pd
            + ws[2] * wd
            + ws[3] * d_me_raw
            + ws[4] * d_opp_raw
            + ws[9] * pd * (w_me_raw + w_opp_raw) / 20.0
            + ws[10] * wd * (d_me_raw + d_opp_raw) / 16.0
        )
        w_opp_zero = w_opp_raw == 0.0
        w_me_zero = w_me_raw == 0.0
        out = out + ws[6] * w_opp_zero.float()
        out = out + ws[5] * (w_opp_zero & (d_me_raw <= d_opp_raw)).float()
        out = out + ws[8] * (w_me_zero & ~w_opp_zero).float()
        out = out + ws[7] * (w_me_zero & ~w_opp_zero & (d_opp_raw <= d_me_raw - 1.0)).float()
        three = torch.tensor(3.0, device=d_me_raw.device, dtype=d_me_raw.dtype)
        out = out + ws[11] * torch.minimum(w_me_raw, three) * (d_opp_raw <= 4.0).float()
        out = out + ws[12] * torch.minimum(w_opp_raw, three) * (d_me_raw <= 4.0).float()
        out = out + ws[13] * pd * w_opp_raw / 10.0
        out = out + ws[15] * b["width_opp"].float()
        # No cat_active gate here: gating on the *current* weight value means a
        # zero-initialized cat_heat can never receive gradient (it's excluded
        # from the graph before it ever gets a chance to move) -- a
        # self-perpetuating trap that left this term permanently untrained
        # across the whole checkpoint chain. Multiply-by-zero is identical to
        # the gated version when the weight really is zero, so this changes
        # nothing for an untrained net and unblocks training going forward.

        bucket = b["bucket"]
        wall_mask = b["wall_mask"].float()
        pawn_me = b["pawn_me"]
        pawn_opp = b["pawn_opp"]
        w1c_sel = self._w1c()[bucket]
        acc = (w1c_sel * wall_mask.unsqueeze(-1)).sum(dim=1)
        hid = (self._b1() + acc + self._po()[pawn_me] + self._px()[pawn_opp]
               + self._wh()[b["wh_idx"]])
        hid_act = hid.clamp(0.0, 1.0)
        out = out + (self._w2() * hid_act * 200.0).sum(dim=-1)
        return out

    def save_weights(self, path):
        """Serialize in the engine's section-table format (`load_net_tlv`).

        Layout, little-endian, mirroring engine/src/titanium/eval/nnue.rs:

            0..4    u32   NET_H
            4..8    magic b"TNW1"
            8..12   u32   section count
            12..    directory of {u32 tag, u64 byte_len}; payloads follow in order

        Positional blobs are still readable by the engine, but only the section
        table can carry WH__ -- the old format has nowhere to put it, which is
        the whole reason a walls-in-hand net could not ship before.

        DIST is deliberately not emitted: no shipped blob carries it, and an
        absent section zero-fills to inert, so omitting it preserves today's
        behaviour rather than inventing an untrained input.
        """
        sections = []

        def add(tag, t):
            vals = t.detach().cpu().double().flatten().tolist()
            sections.append((tag, struct.pack(f"<{len(vals)}d", *vals)))

        add(b"WSKP", self.ws)
        add(b"B1__", self.b1)
        add(b"W2__", self.w2)
        add(b"W1C_", self.w1c)
        add(b"PO__", self.po)
        add(b"PX__", self.px)
        add(b"WH__", self.wh)

        with open(path, "wb") as f:
            f.write(struct.pack("<I", self.h))
            f.write(TLV_MAGIC)
            f.write(struct.pack("<I", len(sections)))
            for tag, payload in sections:
                f.write(tag)
                f.write(struct.pack("<Q", len(payload)))
            for _, payload in sections:
                f.write(payload)
        total = sum(len(p) for _, p in sections)
        print(f"  weights saved -> {path} "
              f"(TLV, {len(sections)} sections, {total:,} payload bytes)")


# ── dataset ───────────────────────────────────────────────────────────────────

class QuoridorDataset(Dataset):
    def __init__(self, records):
        self.recs = records

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, idx):
        r = self.recs[idx]
        me  = r["turn"]
        opp = 1 - me

        # Side-to-move perspective scalars
        d_me  = r["d0"] if me == 0 else r["d1"]
        d_opp = r["d1"] if me == 0 else r["d0"]
        w_me  = r["wl0"] if me == 0 else r["wl1"]
        w_opp = r["wl1"] if me == 0 else r["wl0"]

        # Opponent corridor width for ws[15] — raw count from engine JSON.
        from titanium_training.models.eval_forward import opponent_corridor_width

        width_opp = opponent_corridor_width(r, me, int(d_opp))

        legal_wall_norm = 0.0
        legal_cross_me_norm = 0.0
        legal_cross_opp_norm = 0.0

        # ws[18]/ws[19] are retired zero inputs. Keep the batch keys for cache
        # compatibility, but do not expose scalar CAT shortcuts to the model.
        cat_best_me_norm = 0.0
        cat_best_opp_norm = 0.0

        # Wall accumulator inputs (mirror when me=1 to share weights)
        hw = r["hw"];  vw = r["vw"]
        if me == 0:
            pawn_me_idx  = r["pawn0"]
            pawn_opp_idx = r["pawn1"]
            bucket       = NET_BKT[r["pawn0"]]
            wall_mask    = [hw[s] for s in range(64)] + [vw[s] for s in range(64)]
        else:
            pawn_me_idx  = NET_MIRC[r["pawn1"]]
            pawn_opp_idx = NET_MIRC[r["pawn0"]]
            bucket       = NET_BKT[pawn_me_idx]
            wall_mask    = ([hw[NET_MIRS[s]] for s in range(64)]
                          + [vw[NET_MIRS[s]] for s in range(64)])

        # Outcome: +1 = P0 wins, -1 = P1 wins.
        # Convert to win-probability from side-to-move's perspective.
        outcome_p0 = float(r["outcome"])
        outcome_stm = outcome_p0 if me == 0 else -outcome_p0
        target = (outcome_stm + 1.0) / 2.0  # +1→1.0  -1→0.0

        return {
            "d_me":      torch.tensor(d_me,       dtype=torch.float32),
            "d_opp":     torch.tensor(d_opp,      dtype=torch.float32),
            "w_me":      torch.tensor(w_me,        dtype=torch.float32),
            "w_opp":     torch.tensor(w_opp,       dtype=torch.float32),
            "legal_wall_norm":     torch.tensor(legal_wall_norm,     dtype=torch.float32),
            "width_opp":           torch.tensor(width_opp,           dtype=torch.float32),
            "legal_cross_me_norm": torch.tensor(legal_cross_me_norm,  dtype=torch.float32),
            "legal_cross_opp_norm":torch.tensor(legal_cross_opp_norm, dtype=torch.float32),
            "cat_best_me_norm":    torch.tensor(cat_best_me_norm,     dtype=torch.float32),
            "cat_best_opp_norm":   torch.tensor(cat_best_opp_norm,    dtype=torch.float32),
            "wh_idx":    torch.tensor(wh_index(w_me, w_opp), dtype=torch.long),
            "bucket":    torch.tensor(bucket,      dtype=torch.long),
            "wall_mask": torch.tensor(wall_mask,   dtype=torch.float32),
            "pawn_me":   torch.tensor(pawn_me_idx, dtype=torch.long),
            "pawn_opp":  torch.tensor(pawn_opp_idx,dtype=torch.long),
            "target":    torch.tensor(target,      dtype=torch.float32),
        }


# ── cached dataset (full-corpus memmap) ──────────────────────────────────────

class BlockShuffleSampler(torch.utils.data.Sampler):
    """Shuffle in contiguous blocks so a bigger-than-RAM cache is read serially.

    `positions.bin` is memory-mapped and `train_indices` is sorted ascending, so
    a plain `shuffle=True` turns every batch into 256 random 3,808-byte reads
    scattered over a 14.8 GB file. Once that file exceeds RAM the page cache
    stops absorbing it and the stage stops being training:

        MEASURED 2026-08-23, 4,099,897-row cache on a 16 GB box
            847 pos/s          (recorded rate 6,183 cold / 17,017 warm)
            17% of ONE core    23,548 page faults/s
            disk 391% busy, queue depth 3
        The machine crashed shortly after. `assert_training_dominated` cannot
        see this -- the time IS inside the optimizer loop, waiting on faults.

    So: cut the index space into contiguous BLOCKS, shuffle the block order, and
    shuffle rows within a WINDOW of blocks. Each block is one sequential read;
    the window is what keeps batches close to iid.

    This is not an approximation of shuffling that trades away correctness --
    every position is still visited exactly once per epoch. It only constrains
    WHICH positions can share a batch, and the cache is written in `ORDER BY
    pos_key` runs (pos_key is hash-derived), so neighbouring rows are already
    unrelated in content.

    Not a flag. A setting that must be remembered to get the fast path is the
    thing hard rule 2 exists to prevent.
    """

    def __init__(self, dataset, *, block: int = 2048, window: int = 32, seed: int = 0):
        self.dataset = dataset
        self.block = int(block)
        self.window = int(window)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.dataset)

    def __iter__(self):
        n = len(self.dataset)
        rng = np.random.default_rng(self.seed + self.epoch)
        n_blocks = (n + self.block - 1) // self.block
        order = rng.permutation(n_blocks)
        for start in range(0, n_blocks, self.window):
            chunk = order[start:start + self.window]
            parts = [np.arange(b * self.block, min((b + 1) * self.block, n),
                               dtype=np.int64) for b in chunk]
            idx = np.concatenate(parts)
            rng.shuffle(idx)
            yield from idx.tolist()


class CachedDataset(Dataset):
    """Streams positions from a pre-built feature cache (build_feature_cache.py).

    Loads positions.bin as a numpy memmap (no RAM copy) and reads rows via
    a shuffled index array so every epoch visits all positions exactly once.
    Skips rows retired by position_usage (>=5 epoch touches).
    """
    FV_LEN = 952

    def __init__(self, cache_dir: Path, split: str, *, phase_cap: bool,
                 external_targets=None, exclude_solved: bool = False):
        # external_targets: row-aligned float32 array replacing the cache's own
        # fv[0] target. Used to retrain on champion evaluations without paying
        # for a 3h feature-cache rebuild; same convention (win probability in
        # [0,1], side-to-move relative).
        self.external_targets = external_targets
        self.exclude_solved = exclude_solved
        # Applied HERE rather than in the cache builder so the bound covers every
        # split identically, needs no 25-minute rebuild to change, and can be
        # switched off for an A/B without touching the corpus.
        #
        # `phase_cap` is REQUIRED and keyword-only, with no default, on purpose.
        # It used to default to True here while the CLI defaulted it False, so a
        # call site that simply omitted it silently trained/measured with the cap
        # ON -- a setting that GATED WORSE (0.4245 vs 0.475 uncapped). Two live
        # call sites did exactly that, which meant the preflight check meant to
        # confirm pipeline health was evaluating a configuration the trainer
        # never runs. No default can be correct here: whichever way it points,
        # omitting it is a silent choice between a measured-better and a
        # measured-worse objective. So there is no default and the caller must
        # say. `tests/test_phase_cap_is_explicit.py` enforces it.
        self.phase_cap = phase_cap
        self.cache_dir = Path(cache_dir)
        meta = json.loads((self.cache_dir / "meta.json").read_text(encoding="utf-8"))
        n_all = meta["n_total"]

        # meta.json and positions.bin must agree before we memmap. A build that
        # dies mid-write leaves every sidecar claiming the FULL row count while
        # positions.bin holds only what got flushed -- exactly what happened to
        # cache_clean_v1 on 2026-08-16, where make_fingerprint() raised after the
        # arrays were written: meta said 1,740,442 rows, the file held 612,561,
        # and the indices pointed at row 1,740,441.
        #
        # Without this check the memmap below fails as
        # "OSError: [WinError 8] Not enough memory resources are available",
        # which reads as "this box needs more RAM" and sends you tuning batch
        # sizes for a corpus that does not exist. Say what is actually wrong.
        bin_path = self.cache_dir / "positions.bin"
        row_bytes = self.FV_LEN * 4
        actual_rows, remainder = divmod(bin_path.stat().st_size, row_bytes)
        if actual_rows != n_all or remainder:
            raise RuntimeError(
                f"cache {self.cache_dir} is INCOMPLETE and cannot be trained on.\n"
                f"  meta.json n_total : {n_all:,} rows\n"
                f"  positions.bin     : {actual_rows:,} rows"
                + (f" (+{remainder} trailing bytes -- truncated mid-row)" if remainder else "")
                + f"\n  A previous build died before finishing. This is not a memory "
                f"problem and a bigger batch size will not help.\n"
                f"  Rebuild it: build_cache_from_labels_db.py --force --rebuild-features\n"
                f"  (stored feature_vec on the position rows is REUSED, so this "
                f"re-reads the corpus but does NOT re-featurize it.)"
            )

        self.data = np.memmap(
            bin_path,
            dtype="float32",
            mode="r",
            shape=(n_all, self.FV_LEN),
        )
        self.refresh_indices(split)
        self._epoch_indices = None

    def _drop_solved(self, idx: np.ndarray) -> np.ndarray:
        """Drop positions the engine already resolves exactly without the net.

        `cert_win` short-circuits when both hands are empty: a wall-free race is a
        pure pawn race, always decisive, and `hands_empty_race_stm_wins` returns
        the exact verdict — the NNUE eval is never consulted for those nodes. On
        this corpus that is 21.79% of both splits, so training on them spends a
        fifth of an 85k-parameter net's capacity on positions search never asks
        it about.

        Filtering by the packed state (bytes 3/4 = walls in hand) rather than by
        running the certificate: same set, no engine call.
        """
        packed = np.fromfile(self.cache_dir / "row_packed_states.bin",
                             dtype=np.uint8).reshape(-1, 24)
        solved = (packed[:, 3] == 0) & (packed[:, 4] == 0)
        keep = idx[~solved[idx]]
        print(f"  exclude-solved: {len(idx):,} -> {len(keep):,} rows "
              f"({100*(1-len(keep)/max(1,len(idx))):.2f}% dropped as hands-empty races)",
              flush=True)
        return keep

    def refresh_indices(self, split: str | None = None) -> None:
        if split is None:
            split = getattr(self, "_split", "train")
        self._split = split
        self._epoch_indices = None
        if split == "recent_val":
            p = self.cache_dir / "recent_val_indices.npy"
            if p.is_file():
                self.indices = np.load(p)
                if self.exclude_solved:
                    self.indices = self._drop_solved(self.indices)
                return
        try:
            from position_usage import active_indices

            self.indices = active_indices(self.cache_dir, split)
        except Exception:
            self.indices = np.load(self.cache_dir / f"{split}_indices.npy")
        if self.exclude_solved:
            self.indices = self._drop_solved(self.indices)

    def set_epoch_indices(self, indices: np.ndarray) -> None:
        self._epoch_indices = np.asarray(indices, dtype=np.int32)

    def clear_epoch_indices(self) -> None:
        self._epoch_indices = None

    def active_row_indices(self) -> np.ndarray:
        if self._epoch_indices is not None:
            return self._epoch_indices
        return self.indices

    def __len__(self):
        return len(self.active_row_indices())

    def __getitem__(self, i):
        row = int(self.active_row_indices()[i])
        fv = np.array(self.data[row])  # copy from memmap
        tgt = float(fv[0]) if self.external_targets is None else float(self.external_targets[row])
        if self.phase_cap:
            tgt = cap_target_scalar(tgt, fv[3], fv[4])
        return {
            "target":               torch.tensor(tgt,            dtype=torch.float32),
            "d_me":                 torch.tensor(float(fv[1]),   dtype=torch.float32),
            "d_opp":                torch.tensor(float(fv[2]),   dtype=torch.float32),
            "w_me":                 torch.tensor(float(fv[3]),   dtype=torch.float32),
            "w_opp":                torch.tensor(float(fv[4]),   dtype=torch.float32),
            "legal_wall_norm":      torch.tensor(float(fv[5]),   dtype=torch.float32),
            "width_opp":            torch.tensor(float(fv[6]),   dtype=torch.float32),
            "legal_cross_me_norm":  torch.tensor(float(fv[7]),   dtype=torch.float32),
            "legal_cross_opp_norm": torch.tensor(float(fv[8]),   dtype=torch.float32),
            "cat_best_me_norm":     torch.tensor(float(fv[9]),   dtype=torch.float32),
            "cat_best_opp_norm":    torch.tensor(float(fv[10]),  dtype=torch.float32),
            "wall_mask":            torch.from_numpy(fv[11:139].copy()),
            "wh_idx":               torch.tensor(wh_index(fv[3], fv[4]), dtype=torch.long),
            "bucket":               torch.tensor(int(fv[949]),   dtype=torch.long),
            "pawn_me":              torch.tensor(int(fv[950]),   dtype=torch.long),
            "pawn_opp":             torch.tensor(int(fv[951]),   dtype=torch.long),
        }

    def __getitems__(self, idxs):
        """Batched fetch: build ~23 tensors per BATCH instead of per SAMPLE.

        `__getitem__` above allocates ~23 torch tensors for every position, and
        `default_collate` then re-stacks them -- ~31M allocations per epoch at
        1.34M rows. Measured on this box: the per-sample path caps the data
        pipeline at 4,087 pos/s while a batched numpy gather of the same rows
        runs at 151,448 pos/s (37x), and full training ran at 3,074 pos/s -- so
        ~75% of wall-clock was Python object churn rather than learning.

        PyTorch's map-style fetcher calls this with the WHOLE batch index list
        when it exists, so the sampler, the shuffle RNG and the batch
        composition are untouched -- only the fetch changes. It returns the
        already-collated batch wrapped in a one-element list, which
        `_unwrap_batched` (the collate_fn) unwraps; that is what skips
        `default_collate` entirely.

        Every dtype below mirrors `__getitem__` exactly: float32 for the feature
        slices, int64 for bucket/pawn indices (`.astype(np.int64)` truncates
        like `int(...)` did).
        """
        rows = np.asarray(self.active_row_indices())[np.asarray(idxs, dtype=np.int64)]
        fv = np.asarray(self.data[rows])                      # one gather, (B, FV_LEN)
        if self.external_targets is None:
            tgt = fv[:, 0].astype(np.float32, copy=True)
        else:
            tgt = np.asarray(self.external_targets)[rows].astype(np.float32, copy=True)
        if self.phase_cap:
            tgt = cap_targets(tgt, fv[:, 3], fv[:, 4])

        def col(i):
            return torch.from_numpy(fv[:, i].astype(np.float32, copy=True))

        def span(a, b):
            return torch.from_numpy(fv[:, a:b].astype(np.float32, copy=True))

        def idx_col(i):
            return torch.from_numpy(fv[:, i].astype(np.int64))

        return [{
            "target":               torch.from_numpy(tgt),
            "d_me":                 col(1),
            "d_opp":                col(2),
            "w_me":                 col(3),
            "w_opp":                col(4),
            "legal_wall_norm":      col(5),
            "width_opp":            col(6),
            "legal_cross_me_norm":  col(7),
            "legal_cross_opp_norm": col(8),
            "cat_best_me_norm":     col(9),
            "cat_best_opp_norm":    col(10),
            "wall_mask":            span(11, 139),
            "wh_idx":               wh_index_batch(fv[:, 3], fv[:, 4]),
            "bucket":               idx_col(949),
            "pawn_me":              idx_col(950),
            "pawn_opp":             idx_col(951),
        }]


def wh_index(walls_me, walls_opp) -> int:
    """Row of an ordered hand pair in the walls-in-hand embedding.

    Mirrors `wh_index` in engine/src/titanium/eval/nnue.rs, including the clamp:
    the mover's own hand is the major term so (10,0) and (0,10) are different
    rows, which is the entire reason the input exists.
    """
    me = min(max(int(walls_me), 0), 10)
    opp = min(max(int(walls_opp), 0), 10)
    return me * 11 + opp


def wh_index_batch(walls_me, walls_opp):
    """Vectorised `wh_index` for the batched fetch path."""
    me = np.clip(walls_me.astype(np.int64), 0, 10)
    opp = np.clip(walls_opp.astype(np.int64), 0, 10)
    return torch.from_numpy(me * 11 + opp)


def _unwrap_batched(items):
    """collate_fn for CachedDataset: `__getitems__` already returned one batch."""
    return items[0]


# ── training loop ─────────────────────────────────────────────────────────────

def wdl_loss(eval_cp, target, scale, sample_weight=None):
    """Binary cross-entropy between sigmoid(eval/scale) and target win prob."""
    pred = torch.sigmoid(eval_cp / scale)
    per_sample = F.binary_cross_entropy(pred, target, reduction="none")
    if sample_weight is None:
        return per_sample.mean()
    w = sample_weight.float()
    denom = w.sum().clamp_min(1e-8)
    return (per_sample * w).sum() / denom


class OptimizerGroup:
    """Combines multiple optimizers behind the single-optimizer interface the
    rest of the training loop (step/zero_grad/state_dict/save_checkpoint)
    already uses -- so --optimizer muon (Muon on 2D+ matrices + an Adam
    fallback for biases/1D params, which Muon isn't designed for) doesn't
    require touching every call site."""

    def __init__(self, optimizers: list):
        self.optimizers = optimizers

    @property
    def param_groups(self):
        """Flattened view over every sub-optimizer's groups.

        Part of the single-optimizer interface this class exists to present, and
        it was missing -- the LR scheduler and the `lr` readback in the epoch log
        both reach for it, so without this the muon path crashes while the plain
        Adam/AdamW paths work. Mutating an entry (e.g. setting ["lr"]) writes
        through to the real sub-optimizer group, which is what a scheduler needs.
        """
        return [g for o in self.optimizers for g in o.param_groups]

    def step(self):
        for o in self.optimizers:
            o.step()

    def zero_grad(self, set_to_none: bool = True):
        for o in self.optimizers:
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return [o.state_dict() for o in self.optimizers]

    def load_state_dict(self, states):
        for o, s in zip(self.optimizers, states):
            o.load_state_dict(s)


def build_optimizer(model, *, kind: str, lr: float, weight_decay: float, aux_lr: float | None = None):
    """kind: "adam" (plain Adam, L2 weight decay -- the literal production
    default, unchanged), "adamw" (decoupled weight decay), or "muon" (Muon on
    exactly-2D hidden matrices, AdamW on everything else -- biases, norms,
    and this model's 3D feature-plane embeddings aren't matrices Muon
    supports). aux_lr overrides the fallback AdamW's LR for the muon case
    (Muon's update-norm geometry differs from Adam's -- same numeric LR is
    not a comparable step size, so the two optimizers inside a hybrid
    usually want different LRs, not one shared value)."""
    if kind == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if kind == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if kind == "muon":
        # torch.optim.Muon requires EXACTLY 2D parameters (not "2D+") --
        # anything else (biases, norms, and this model's 3D feature-plane
        # embeddings) falls back to AdamW.
        matrix_params = [p for p in model.parameters() if p.requires_grad and p.dim() == 2]
        other_params = [p for p in model.parameters() if p.requires_grad and p.dim() != 2]
        fallback_lr = aux_lr if aux_lr is not None else lr
        optimizers = []
        if matrix_params:
            optimizers.append(torch.optim.Muon(matrix_params, lr=lr, weight_decay=weight_decay))
        if other_params:
            optimizers.append(torch.optim.AdamW(other_params, lr=fallback_lr, weight_decay=weight_decay))
        return OptimizerGroup(optimizers)
    raise ValueError(f"unknown optimizer kind: {kind}")


def save_checkpoint(
    path,
    model,
    optimizer,
    step,
    epoch,
    best_val,
    ema_state=None,
    *,
    validation_manifest_hash: str | None = None,
    validation_semantics: dict | None = None,
):
    sem = validation_semantics or current_validation_semantics(
        validation_manifest_hash=validation_manifest_hash
    )
    payload = {
        "schema": TRAINING_SCHEMA,
        "step": step,
        "epoch": epoch,
        "best_val": best_val,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "ema_state": ema_state,
        **sem,
    }
    torch.save(payload, path)


def load_checkpoint(path, model, optimizer, *, weights_path=WEIGHTS):
    ckpt = torch.load(path, weights_only=False)
    schema = ckpt.get("schema")
    if schema != TRAINING_SCHEMA:
        raise RuntimeError(
            f"checkpoint schema {schema!r} != {TRAINING_SCHEMA!r}; "
            "do not resume checkpoints trained before ws20 CAT-best features"
        )
    try:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        best_val = float(ckpt["best_val"])
        # Parent best_val is only valid under matching validation semantics.
        # Missing stamps (pre-versioning checkpoints) force a new series:
        # recompute baseline on the first compatible validation pass instead
        # of comparing against an incompatible stored number.
        if not validation_semantics_compatible(ckpt):
            print(
                "WARN: checkpoint best_val incompatible with current validation semantics "
                f"(stored best_val={best_val:.5f}); starting new validation series "
                "(best_val=inf until parent/candidate are scored on the same manifest)."
            )
            best_val = float("inf")
        return ckpt["step"], ckpt["epoch"], best_val, optimizer, ckpt.get("ema_state")
    except RuntimeError as e:
        print(f"WARN: checkpoint incompatible ({e}); re-init from net_weights.bin")
        device = next(model.parameters()).device
        fresh = HalfPW(weights_path).to(device)
        fresh.qat = getattr(model, "qat", False)
        model.load_state_dict(fresh.state_dict())
        lr = optimizer.param_groups[0]["lr"]
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        return 0, 0, float("inf"), optimizer, None


def init_ema_state(model) -> dict[str, torch.Tensor]:
    return {name: param.detach().clone() for name, param in model.named_parameters()}


@torch.no_grad()
def update_ema_state(model, ema_state: dict[str, torch.Tensor], decay: float) -> None:
    for name, param in model.named_parameters():
        ema_state[name].mul_(decay).add_(param.detach(), alpha=1.0 - decay)


@torch.no_grad()
def save_export_weights(model, path, ema_state: dict[str, torch.Tensor] | None) -> None:
    if not ema_state:
        model.save_weights(path)
        return
    backup = {name: param.detach().clone() for name, param in model.named_parameters()}
    try:
        for name, param in model.named_parameters():
            param.copy_(ema_state[name])
        model.save_weights(path)
    finally:
        for name, param in model.named_parameters():
            param.copy_(backup[name])


def main():
    import sys
    from pathlib import Path

    _training = Path(__file__).resolve().parents[2]
    if str(_training) not in sys.path:
        sys.path.insert(0, str(_training))
    from prep_guard import guard_real_work

    guard_real_work("optimizer_training", detail="trainer.py")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",             default=str(GAME_STORE_DB))
    ap.add_argument("--weights",          default=str(WEIGHTS))
    ap.add_argument("--out-dir",          default="training/checkpoints")
    ap.add_argument("--epochs",           type=int,   default=20)
    ap.add_argument("--batch",            type=int,   default=512)
    ap.add_argument("--lr",               type=float, default=1e-3)
    ap.add_argument("--weight-decay",     type=float, default=0.0,
                    help="Adam L2 weight decay (1e-5 recommended for fresh NNUE training)")
    ap.add_argument("--optimizer",        choices=["adam", "adamw", "muon"], default="adam",
                    help="adam (default, unchanged prior behavior), adamw "
                         "(decoupled weight decay), or muon (torch.optim.Muon "
                         "on exactly-2D hidden matrices, AdamW fallback on "
                         "biases/norms/3D embeddings -- experimental)")
    ap.add_argument("--aux-lr",           type=float, default=None,
                    help="Muon hybrid only: LR for the AdamW fallback "
                         "optimizer on non-matrix params. Muon's update "
                         "geometry differs from Adam's, so reusing --lr "
                         "for both isn't a fair same-step-size comparison "
                         "by default; defaults to --lr if unset.")
    ap.add_argument("--grad-clip",        type=float, default=1.0,
                    help="Max gradient L2 norm (0=disabled; 1.0 is standard for NNUE stability)")
    ap.add_argument("--scale",            type=float, default=400.0)
    ap.add_argument("--checkpoint-steps", type=int,   default=1000)
    ap.add_argument("--val-split",        type=float, default=0.05)
    ap.add_argument("--resume",           action="store_true")
    ap.add_argument("--ckpt",             default=None)
    ap.add_argument("--cpu",              action="store_true")
    ap.add_argument("--min-ply",          type=int,   default=4)
    ap.add_argument("--max-ply",          type=int,   default=150)
    ap.add_argument("--sample-rate",      type=float, default=1.0)
    ap.add_argument("--game-ids",         default=None,
                    help="Comma-separated SQLite game ids (incremental / per-game train)")
    ap.add_argument("--micro",            action="store_true",
                    help="Fast single-game fine-tune: 1 epoch, no val split, low checkpoint churn")
    ap.add_argument("--max-samples",      type=int, default=0,
                    help="Cap teacher-dataset samples when --data is a dataset directory")
    ap.add_argument("--seed",             type=int, default=0,
                    help="Shuffle seed for teacher-dataset sampling")
    ap.add_argument("--fresh-h", type=int, default=None,
                    help="Train from RANDOM init at this width instead of seeding "
                         "from --weights. Seeding inherits the v13 optimum, which is "
                         "the thing a retrain is usually trying to escape.")
    ap.add_argument("--qat", action="store_true",
                    help="Quantization-aware training: forward pass sees int16-rounded "
                         "weights (QA/QB, matching the engine), gradients flow to the "
                         "f64 masters. Required for the int16 hot path to be lossless; "
                         "cannot be added partway through a run.")
    ap.add_argument("--coverage-min",     type=float, default=None,
                    help="Minimum featurization coverage ratio for teacher dataset")
    ap.add_argument("--min-val",          type=int, default=0,
                    help="Minimum validation samples (teacher dataset)")
    ap.add_argument("--min-train",        type=int, default=1,
                    help="Minimum training samples")
    ap.add_argument("--schedule", choices=["flat", "cosine"], default="flat",
                    help="LR schedule. 'flat' = previous behaviour (no scheduler "
                         "existed before this flag).")
    ap.add_argument("--schedule-epochs", type=int, default=0,
                    help="Cosine horizon in epochs. 0 = use --epochs. Set this when "
                         "--epochs is an early-stopping CAP rather than a plan, or the "
                         "anneal barely moves before the run stops.")
    ap.add_argument("--warmup-steps", type=int, default=300,
                    help="Linear warmup steps before the cosine starts.")
    ap.add_argument("--min-lr-factor", type=float, default=0.02,
                    help="Cosine floor as a fraction of base LR (0.02 = decay to 2%%).")
    ap.add_argument("--phase-cap", dest="phase_cap", action="store_true",
                    help="Clip |target-0.5| to the confidence the game phase "
                         "supports (training/phase_calibration.py). OFF by "
                         "default because it was MEASURED WORSE: gate 0.4245 "
                         "against 0.475 for raw targets, and worse on holdout "
                         "AUC and move-match too. Verified applied (val loss "
                         "0.586 vs 0.39), so that is a real negative result, "
                         "not a wiring failure. Kept only to reproduce the A/B.")
    ap.set_defaults(phase_cap=False)
    ap.add_argument("--exclude-solved", action="store_true",
                    help="Drop hands-empty race positions (both sides out of walls). "
                         "cert_win resolves those exactly without the net, so training "
                         "on them spends capacity search never uses. 21.79%% of this corpus.")
    ap.add_argument("--min-delta",        type=float, default=0.0,
                    help="val_loss improvement smaller than this counts as NO "
                         "improvement for early stopping (the weights are still "
                         "saved). Set ~1 order of magnitude below the current "
                         "per-epoch gain; 0.0 keeps the old any-improvement rule.")
    ap.add_argument("--patience",         type=int, default=100,
                    help="Early-stop after N epochs with no val_loss improvement (0=disabled)")
    ap.add_argument("--value-targets",    default=None,
                    help="row-aligned .npy of win-probability targets replacing the "
                         "cache's fv[0] (e.g. champion evaluations), so the value net "
                         "can be retrained on better labels without rebuilding the cache")
    ap.add_argument("--no-parity",        action="store_true",
                    help="Skip parity_check before training (unsafe; use only when engine/Python eval diverge)")
    ap.add_argument("--log-every",        type=int, default=100,
                    help="Print training progress every N steps (0=disable)")
    ap.add_argument("--log-interval-sec", type=float, default=10.0,
                    help="Also print progress every N seconds (0=disable)")
    ap.add_argument("--recent-replay-fraction", type=float, default=0.0,
                    help="Fraction of epoch steps drawn from recent self-play (0=uniform)")
    ap.add_argument("--recent-window-games", type=int, default=128,
                    help="Recent self-play game window for replay sampler")
    ap.add_argument("--cache-dir",        default=None,
                    help="Pre-built feature cache dir (from build_feature_cache.py). "
                         "Skips all on-the-fly featurization and uses all 1.4M positions.")
    ap.add_argument("--labels-db",        default=None,
                    help="Stream training from labels.db (database-first path; cache optional).")
    ap.add_argument("--stream-epoch-size", type=int, default=0,
                    help="Fresh generated positions sampled per epoch from labels.db (0=auto).")
    ap.add_argument("--stream-featurize-chunk", type=int, default=4096,
                    help="Featurize chunk size for --labels-db streaming.")
    ap.add_argument("--stream-max-positions", type=int, default=0,
                    help="Cap total sampled positions (smoke tests).")
    ap.add_argument("--stream-retired-replay-fraction", type=float, default=0.05,
                    help="Extra retired replay rows added on top of the active epoch; excludes sanity-purged rows.")
    ap.add_argument("--stream-old-refresh-fraction", type=float, default=0.05,
                    help="Extra low-visit old/teacher rows added on top of fresh generated rows.")
    ap.add_argument("--stream-anchor-fraction", type=float, default=0.10,
                    help="Fixed fraction from protected external teacher rows.")
    ap.add_argument("--stream-oracle-jsonl", default=None,
                    help="Bounded oracle-horizon JSONL cohort (optional).")
    ap.add_argument("--stream-oracle-fraction", type=float, default=0.10,
                    help="Fraction of streaming epoch reserved for oracle rows.")
    ap.add_argument("--stream-recent-fraction", type=float, default=0.10,
                    help="Fixed fraction from previously trained recent rows.")
    ap.add_argument("--mirror-prob", type=float, default=0.50,
                    help="Exact left/right augmentation probability for training rows.")
    ap.add_argument("--min-optimizer-rows", type=int, default=0,
                    help="Fail if the post-validation training cohort is smaller.")
    ap.add_argument("--ema-decay", type=float, default=0.999,
                    help="EMA decay for exported candidate weights (0 disables).")
    ap.add_argument("--stream-full-active-epoch", action="store_true",
                    help="Train one cold-start epoch over every active labels.db row before steady-state 2048+5%% epochs.")
    ap.add_argument("--no-stream-phase-quota", action="store_true",
                    help="Disable opening/mid/endgame quota rebalance for streaming epochs")
    ap.add_argument("--defer-usage-commit", action="store_true",
                    help="Commit position training_visits only after successful epoch checkpoint save.")
    ap.add_argument("--no-usage-commit", action="store_true",
                    help="Never touch training_visits at all (position selection state stays "
                         "untouched). For running multiple candidates on IDENTICAL "
                         "sample_epoch_keys() output -- only the last candidate in such a "
                         "group should omit this flag so the real epoch position consumption "
                         "still happens exactly once.")
    args = ap.parse_args()

    if args.micro:
        args.epochs = 1
        args.val_split = 0.0
        args.checkpoint_steps = max(args.checkpoint_steps, 999_999)
        if args.lr == 1e-3:
            args.lr = 5e-4

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    print(f"Device: {device}")
    # H=32 net: OMP thread overhead exceeds compute benefit even on 4 cores.
    # Measured: 1t=128.9ms/step, 4t=177ms/step, 8t=276ms/step.
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print("Threads: intra=1 inter=1 (measured optimum regardless of net width)")

    try:
        stamp = assert_engine_ready(write_if_missing=True, parity=not args.no_parity)
        if args.no_parity:
            print("Engine stamp OK (parity check skipped)")
        else:
            print(f"Engine stamp OK: {stamp['sha256'][:12]}")
    except Exception as e:
        print(f"Training blocked by engine validation: {e}")
        sys.exit(1)

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── data loading ──────────────────────────────────────────────────────────
    teacher_meta: dict | None = None
    recent_val_ds = None
    cache_dir_arg = getattr(args, "cache_dir", None)
    labels_db_arg = getattr(args, "labels_db", None)
    # `if labels_db_arg:` below wins over `elif cache_dir_arg:`, so passing both
    # SILENTLY ignores a prebuilt cache and takes the streaming path, which
    # featurizes positions on the fly -- re-deriving vectors that already sit on
    # the position rows. That is how a 92-second training run became a
    # 45-minute one with nothing in the log admitting it. Refuse the ambiguity
    # instead of picking the expensive branch quietly.
    if cache_dir_arg and labels_db_arg:
        print("ERROR: --cache-dir and --labels-db are mutually exclusive.\n"
              "  --cache-dir reads prebuilt feature vectors (fast, computed once).\n"
              "  --labels-db re-featurizes while training (slow, computed every run).\n"
              "  Passing both would silently use --labels-db and throw the cache away.\n"
              "  Pick one.")
        sys.exit(1)
    if cache_dir_arg:
        print(f"Data path: PREBUILT CACHE {cache_dir_arg} "
              f"(no featurization during training)", flush=True)
    streaming_ds = None
    stream_cohort_expected = None
    stream_cohort_by_id = None
    if labels_db_arg:
        labels_path = Path(labels_db_arg)
        if not labels_path.is_absolute():
            labels_path = (ROOT / labels_path).resolve()
        if not labels_path.is_file():
            print(f"ERROR: labels.db not found: {labels_path}")
            sys.exit(1)
        sys.path.insert(0, str(ROOT / "training"))
        from position_usage_db import open_labels_db
        from streaming_db_loader import (
            DbTrainingIterableDataset,
            EpochCohorts,
            db_counts,
            interleave_epoch_cohorts,
            sample_epoch_cohorts,
            sample_epoch_keys,
        )

        con = open_labels_db(labels_path)
        counts = db_counts(labels_path)
        cap = int(getattr(args, "stream_max_positions", 0) or 0)
        epoch_size = int(getattr(args, "stream_epoch_size", 0) or 0)
        if epoch_size <= 0:
            epoch_size = min(8192, max(1, counts.eligible_positions))
        if cap > 0:
            epoch_size = min(epoch_size, cap)
        seed = int(getattr(args, "seed", 0) or 0)
        oracle_path = Path(args.stream_oracle_jsonl).resolve() if args.stream_oracle_jsonl else None
        oracle_ids: list[str] = []
        oracle_rows: list[dict] = []
        oracle_fraction = float(getattr(args, "stream_oracle_fraction", 0.0) or 0.0)
        if oracle_path is not None:
            if not oracle_path.is_file():
                raise RuntimeError(f"oracle JSONL not found: {oracle_path}")
            oracle_rows = [json.loads(line) for line in oracle_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if any(str(row.get("label_class", "")) in {"SEARCH_ONLY", "PARTIAL", "ORACLE_SUPPORTED_PARTIAL"}
                   for row in oracle_rows):
                raise RuntimeError("SEARCH_ONLY/PARTIAL row entered oracle training keys")
            if not 0.0 <= oracle_fraction <= 0.10 + 1e-3:
                raise RuntimeError(f"oracle fraction must be <= 0.10: {oracle_fraction}")
            if not oracle_rows:
                raise RuntimeError("oracle JSONL is empty")
            # Keep full DB epoch_size; size oracle AFTER the game-level val split
            # so effective oracle share of the optimizer cohort stays <=10%.
            # Anchor share of the DB sample is inflated so that, after oracle is
            # appended at ~10%, anchors remain ~10% of the final mix.
            anchor_for_db = float(args.stream_anchor_fraction) / max(1e-9, 1.0 - oracle_fraction)
        else:
            anchor_for_db = float(args.stream_anchor_fraction)
        cohorts = None
        if not bool(getattr(args, "stream_full_active_epoch", False)):
            cohorts = sample_epoch_cohorts(
                con,
                epoch_size=epoch_size,
                seed=seed,
                anchor_fraction=anchor_for_db,
                recent_fraction=float(args.stream_recent_fraction),
            )
            pos_keys = interleave_epoch_cohorts(cohorts, batch_size=args.batch, seed=seed)
        else:
            pos_keys = sample_epoch_keys(
                con,
                epoch_size=epoch_size,
                seed=seed,
                retired_replay_fraction=float(getattr(args, "stream_retired_replay_fraction", 0.05) or 0.0),
                old_refresh_fraction=float(getattr(args, "stream_old_refresh_fraction", 0.05) or 0.0),
                full_active_epoch=True,
            )
        con.close()
        if not pos_keys:
            print("ERROR: no eligible positions in labels.db for streaming training")
            sys.exit(1)
        if cohorts is None and not getattr(args, "no_stream_phase_quota", False):
            from canonical_sampling import apply_phase_sampling_quota

            pos_keys = apply_phase_sampling_quota(pos_keys, labels_path, seed=seed)
        chunk = int(getattr(args, "stream_featurize_chunk", 4096) or 4096)
        n_all = len(pos_keys)
        n_val = max(1, int(n_all * args.val_split)) if args.val_split > 0 and n_all > 8 else 0
        if n_val > 0:
            from streaming_val_split import split_streaming_epoch_keys

            if cohorts is not None:
                split = {}
                for offset, (name, keys) in enumerate((
                    ("fresh", cohorts.fresh),
                    ("recent", cohorts.recent),
                    ("anchor", cohorts.anchor),
                )):
                    split[name] = split_streaming_epoch_keys(
                        keys, labels_db=labels_path, val_fraction=args.val_split, seed=seed + offset
                    )
                train_keys = interleave_epoch_cohorts(
                    EpochCohorts(
                        fresh=split["fresh"][0],
                        recent=split["recent"][0],
                        anchor=split["anchor"][0],
                    ),
                    batch_size=args.batch,
                    seed=seed,
                )
                train_cohorts = EpochCohorts(
                    fresh=split["fresh"][0],
                    recent=split["recent"][0],
                    anchor=split["anchor"][0],
                )
                stream_cohort_by_id = {
                    **{key: "fresh" for key in train_cohorts.fresh},
                    **{key: "recent" for key in train_cohorts.recent},
                    **{key: "anchor" for key in train_cohorts.anchor},
                }
                stream_cohort_expected = {
                    name: len(getattr(train_cohorts, name)) / max(1, len(train_keys))
                    for name in ("fresh", "recent", "anchor")
                }
                val_keys = split["fresh"][1] + split["recent"][1] + split["anchor"][1]
                (out_dir / "cohort_manifest.json").write_text(
                    json.dumps({
                        "schema": "explicit-fresh-recent-anchor-v1",
                        "seed": seed,
                        "train_rows": len(train_keys),
                        "validation_rows": len(val_keys),
                        "counts": {name: len(getattr(train_cohorts, name)) for name in stream_cohort_expected},
                        "fractions": stream_cohort_expected,
                        "mirror_probability": args.mirror_prob,
                    }, indent=2) + "\n",
                    encoding="utf-8",
                )
            else:
                train_keys, val_keys = split_streaming_epoch_keys(
                    pos_keys, labels_db=labels_path, val_fraction=args.val_split, seed=seed
                )
            if args.min_optimizer_rows and len(train_keys) < args.min_optimizer_rows:
                raise RuntimeError(
                    f"optimizer cohort too small: {len(train_keys):,} < required {args.min_optimizer_rows:,}"
                )
            if oracle_path is not None:
                oracle_n = min(
                    int(len(train_keys) * oracle_fraction / max(1e-9, 1.0 - oracle_fraction)),
                    len(oracle_rows) * 3,
                )
                oracle_ids = [
                    "oracle:" + str(oracle_rows[i % len(oracle_rows)]["packed_state_hex"])
                    for i in range(oracle_n)
                ]
                eff = oracle_n / max(1, len(train_keys) + oracle_n)
                if eff > 0.10 + 1e-3:
                    raise RuntimeError(f"effective oracle fraction exceeds 0.10: {eff:.6f}")
                (out_dir / "oracle_mix_manifest.json").write_text(
                    json.dumps({
                        "schema": "oracle-horizon-mix-v1",
                        "db_train_rows": len(train_keys),
                        "oracle_rows": oracle_n,
                        "unique_oracle_rows": len(oracle_rows),
                        "repeat_factor": (oracle_n / max(1, len(oracle_rows))),
                        "effective_oracle_fraction": eff,
                        "target_oracle_fraction": oracle_fraction,
                        "anchor_fraction_of_db_sample": anchor_for_db,
                    }, indent=2) + "\n",
                    encoding="utf-8",
                )
            train_ds = DbTrainingIterableDataset(
                labels_path,
                train_keys + oracle_ids,
                trainer_batch_size=args.batch,
                chunk_size=chunk,
                mirror_prob=args.mirror_prob,
                seed=seed,
                cohort_by_id=stream_cohort_by_id,
                oracle_jsonl=oracle_path,
                oracle_ids=oracle_ids,
            )
            val_ds = DbTrainingIterableDataset(
                labels_path,
                val_keys,
                trainer_batch_size=args.batch,
                chunk_size=chunk,
                mirror_prob=0.0,
                seed=seed,
            )
        else:
            if oracle_path is not None:
                oracle_n = min(
                    int(len(pos_keys) * oracle_fraction / max(1e-9, 1.0 - oracle_fraction)),
                    len(oracle_rows) * 3,
                )
                oracle_ids = [
                    "oracle:" + str(oracle_rows[i % len(oracle_rows)]["packed_state_hex"])
                    for i in range(oracle_n)
                ]
                eff = oracle_n / max(1, len(pos_keys) + oracle_n)
                if eff > 0.10 + 1e-3:
                    raise RuntimeError(f"effective oracle fraction exceeds 0.10: {eff:.6f}")
            train_ds = DbTrainingIterableDataset(
                labels_path,
                pos_keys + oracle_ids,
                trainer_batch_size=args.batch,
                chunk_size=chunk,
                mirror_prob=args.mirror_prob,
                seed=seed,
                cohort_by_id=(
                    {
                        **{key: "fresh" for key in cohorts.fresh},
                        **{key: "recent" for key in cohorts.recent},
                        **{key: "anchor" for key in cohorts.anchor},
                    }
                    if cohorts is not None else None
                ),
                oracle_jsonl=oracle_path,
                oracle_ids=oracle_ids,
            )
            val_ds = None
        if oracle_ids:
            # Oracle batches carry their own cohort metadata; DB cohort ratios
            # must not be applied to an all-oracle minibatch.
            stream_cohort_expected = None
        print(f"Streaming DB training: {labels_path}")
        print(f"  eligible={counts.eligible_positions:,}  labeled={counts.labeled_positions:,}")
        print(
            f"  mode={'full-active' if cohorts is None else 'fresh+recent+anchor'}  "
            f"epoch_target={epoch_size:,}  anchor={args.stream_anchor_fraction:.3f}  "
            f"recent={args.stream_recent_fraction:.3f}  mirror={args.mirror_prob:.3f}  "
            f"epoch_sample={len(pos_keys):,}  train={len(train_ds):,}  val={len(val_ds) if val_ds else 0:,}"
        )
        print(f"  featurize_chunk={chunk}  fv_len={DbTrainingIterableDataset.FV_LEN}")
    elif cache_dir_arg:
        _cdir = Path(cache_dir_arg)
        if not _cdir.is_absolute():
            _cdir = (ROOT / _cdir).resolve()
        sys.path.insert(0, str(ROOT / "training"))
        from build_feature_cache import check_fingerprint as _cfp_check
        _ok, _reason = _cfp_check(_cdir)
        if not _ok:
            print(f"ERROR: feature cache invalid: {_reason}")
            print("  Rebuild: python training/build_feature_cache.py")
            sys.exit(1)
        _ext = None
        if getattr(args, "value_targets", None):
            _ext = np.load(args.value_targets)
            # Indexed by ABSOLUTE cache row, so a length mismatch does not raise --
            # it silently pairs every position with some other position's label.
            _n_rows = json.loads((_cdir / "meta.json").read_text(encoding="utf-8"))["n_total"]
            if len(_ext) != _n_rows:
                print(f"ERROR: --value-targets has {len(_ext):,} rows but the cache "
                      f"has {_n_rows:,}. Rebuild it against this cache.")
                sys.exit(1)
            _nan = int(np.isnan(_ext).sum())
            if _nan:
                print(f"ERROR: --value-targets contains {_nan:,} NaN rows (champion-only "
                      f"targets keep NaN where no label exists). The trainer has no "
                      f"per-row mask, so those rows would poison the loss. Rebuild "
                      f"without --champion-only.")
                sys.exit(1)
            _lo, _hi = float(_ext.min()), float(_ext.max())
            if _lo < 0.0 or _hi > 1.0:
                print(f"ERROR: --value-targets range {_lo:.4f}..{_hi:.4f} is outside "
                      f"[0,1]. wdl_loss expects a WIN PROBABILITY, not a [-1,1] value.")
                sys.exit(1)
            print(f"external value targets: {args.value_targets} "
                  f"({len(_ext):,} rows, mean {_ext.mean():.4f}, "
                  f"range {_lo:.4f}..{_hi:.4f})", flush=True)
        _cap = bool(args.phase_cap)
        train_ds = CachedDataset(_cdir, "train", external_targets=_ext, exclude_solved=args.exclude_solved, phase_cap=_cap)
        val_ds   = CachedDataset(_cdir, "val", external_targets=_ext, exclude_solved=args.exclude_solved, phase_cap=_cap)
        recent_val_ds = None
        if (_cdir / "recent_val_indices.npy").is_file():
            recent_val_ds = CachedDataset(_cdir, "recent_val", external_targets=_ext, exclude_solved=args.exclude_solved, phase_cap=_cap)
        # Loud either way: val loss is NOT comparable across this switch, because
        # the cap changes the targets the validation set is scored against.
        print(describe_phase_cap() if _cap
              else "phase target cap: OFF (--no-phase-cap) -- raw 0/1 targets")
        print(f"Feature cache: {_cdir}")
        print(f"  train={len(train_ds):,}  val={len(val_ds):,}  (full corpus)")
        if recent_val_ds is not None:
            print(f"  recent_val={len(recent_val_ds):,}")
    else:
        # On-the-fly featurization path (original logic).
        # The DB stores raw game sequences; expand to per-position records via eval-batch.
        print(f"Loading {args.data}...")
        data_path = Path(args.data)
        if not data_path.is_absolute():
            data_path = (ROOT / data_path).resolve()
        if data_path.is_dir() and (data_path / "manifest.json").is_file():
            from titanium_training.data.teacher_value import load_teacher_value_training_records

            records, teacher_meta = load_teacher_value_training_records(
                data_path,
                # NOTE: 0 is NOT "no cap" -- the teacher loader takes this
                # literally and requests zero positions. Falling back to 200k
                # keeps that from being a crash, but it also means the caller
                # must pass an explicit cap ABOVE the corpus size (currently
                # 1,411,901) to train on all of it.
                max_samples=int(getattr(args, "max_samples", 0) or 200_000),
                min_samples=4 if args.micro else 64,
                seed=int(getattr(args, "seed", 0) or 0),
                coverage_min=args.coverage_min,
            )
            meta_path = out_dir / "run_metadata.json"
            meta_path.write_text(json.dumps(teacher_meta, indent=2), encoding="utf-8")
            print(
                f"  {len(records)} teacher-value positions  "
                f"(manifest {teacher_meta['dataset_manifest_sha256'][:16]}..., "
                f"mode {teacher_meta['featurization_mode']}, "
                f"coverage {teacher_meta.get('coverage_percentage', 0):.2f}%)"
            )
        elif data_path.suffix == ".db":
            try:
                data_path = assert_canonical_training_db(data_path, context="train.py")
            except LegacyTrainingSourceError as e:
                print(f"Training blocked: {e}")
                sys.exit(1)
            from tools.datagen.datagen import load_games_by_ids, expand_games
            import sqlite3

            conn = sqlite3.connect(str(data_path))
            has_canonical = bool(
                conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='game_paths'"
                ).fetchone()
            )
            conn.close()
            if args.game_ids:
                ids = [int(x.strip()) for x in args.game_ids.split(",") if x.strip()]
                if has_canonical and load_games_for_training_ids is not None:
                    games = load_games_for_training_ids(data_path, ids)
                else:
                    games = load_games_by_ids(data_path, ids)
                print(f"  {len(games)} game(s) ids={ids}  ->  expanding via eval-batch...")
            elif has_canonical and load_games_for_training is not None:
                games = load_games_for_training(data_path)
                print(f"  {len(games)} games from canonical position store  ->  expanding via eval-batch...")
            else:
                from tools.datagen.datagen import load_games_from_db

                games = load_games_from_db(data_path)
                print(f"  {len(games)} games  ->  expanding positions via eval-batch...")
            records = expand_games(games, args.min_ply, args.max_ply, args.sample_rate)
        else:
            records = [json.loads(l) for l in data_path.read_text().splitlines() if l.strip()]
        if teacher_meta is None:
            print(f"  {len(records)} positions  (WDL/self-play outcome only)")

        if not records:
            print("  no training positions (empty game list or filters)")
            sys.exit(0)

        from titanium_training.data.split import ValidationSplitError, deterministic_train_val_split

        split_meta: dict | None = None
        if teacher_meta is not None and args.val_split > 0:
            min_val = args.min_val if args.min_val > 0 else 64
            try:
                train_recs, val_recs, split_meta = deterministic_train_val_split(
                    records,
                    val_fraction=args.val_split,
                    seed=int(args.seed),
                    min_val=min_val,
                    min_train=max(1, args.min_train),
                )
            except ValidationSplitError as e:
                print(f"Training blocked: {e}")
                sys.exit(1)
            teacher_meta.update(split_meta)
            (out_dir / "run_metadata.json").write_text(
                json.dumps(teacher_meta, indent=2), encoding="utf-8"
            )
        elif args.val_split <= 0 or len(records) < 4:
            val_recs = []
            train_recs = records
        else:
            random.shuffle(records)
            n_val = max(1, int(len(records) * args.val_split))
            val_recs = records[:n_val]
            train_recs = records[n_val:]
        print(f"  train={len(train_recs)}  val={len(val_recs)}")

        train_ds = QuoridorDataset(train_recs)
        val_ds   = QuoridorDataset(val_recs) if val_recs else None

    from torch.utils.data import IterableDataset

    micro_batch = min(args.batch, max(1, len(train_ds)))
    # Defined BEFORE the branch: the epoch loop reads it unconditionally, and
    # the streaming (IterableDataset) path never entered the else-branch that
    # used to be its only assignment -- so a streaming run died with NameError
    # at the start of epoch 1, after all the data loading had already been paid.
    _train_sampler = None
    if isinstance(train_ds, IterableDataset):
        train_dl = DataLoader(train_ds, batch_size=None, shuffle=False, num_workers=0)
    else:
        _train_sampler = (BlockShuffleSampler(train_ds, seed=args.seed)
                          if isinstance(train_ds, CachedDataset) else None)  # noqa: F841
        if _train_sampler is not None:
            # State the memory situation out loud. A 14.8 GB memmap read at
            # random on a 16 GB box ran at 847 pos/s, faulted 23,548 times a
            # second and took the machine down -- and nothing in the log said why.
            _bytes = len(train_ds) * CachedDataset.FV_LEN * 4
            _avail = None
            try:
                import psutil  # type: ignore
                _avail = psutil.virtual_memory().available
            except Exception:
                pass
            _m = f"  train set: {_bytes / 1e9:.1f} GB memmapped"
            if _avail:
                _m += f", {_avail / 1e9:.1f} GB RAM available"
                if _bytes > _avail:
                    _m += ("  -- LARGER THAN RAM: reads are block-sequential, "
                           "not random. If pos/s stays far below ~6,000 the box "
                           "is paging and the stage is broken, not slow.")
            print(_m, flush=True)
        train_dl = DataLoader(
            train_ds,
            batch_size=micro_batch if args.micro else args.batch,
            shuffle=None if _train_sampler is not None else True,
            sampler=_train_sampler,
            num_workers=0,
            # CachedDataset.__getitems__ returns one pre-collated batch; the
            # sampler and shuffle RNG are untouched, so batches are identical.
            collate_fn=_unwrap_batched if isinstance(train_ds, CachedDataset) else None,
        )
    val_dl = (
        DataLoader(val_ds, batch_size=None, shuffle=False, num_workers=0)
        if isinstance(val_ds, IterableDataset)
        else DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0,
                        collate_fn=_unwrap_batched if isinstance(val_ds, CachedDataset) else None)
        if val_ds
        else None
    )

    model     = HalfPW(args.weights, fresh_h=args.fresh_h).to(device)
    model.qat = bool(args.qat)
    if model.qat:
        print(f"QAT: ON  (forward sees int16-rounded weights; QA={QA:g} QB={QB:g})")
    else:
        print("QAT: off (f64 weights; the engine's int16 hot path will round them "
              "at load, which is lossy -- pass --qat for the real thing)")
    print(f"Model: NET_H={model.h} (from {args.weights} header)")
    optimizer = build_optimizer(
        model,
        kind=getattr(args, "optimizer", "adam"),
        lr=args.lr,
        weight_decay=args.weight_decay,
        aux_lr=getattr(args, "aux_lr", None),
    )
    ema_decay = float(args.ema_decay)
    if not 0.0 <= ema_decay < 1.0:
        raise ValueError("--ema-decay must be in [0,1)")
    ema_state = init_ema_state(model) if ema_decay > 0.0 else None

    step      = 0
    start_ep  = 0
    best_val  = float("inf")

    # Resume
    ckpt_path = args.ckpt
    if ckpt_path is None and args.resume:
        # Prefer latest step checkpoint; fall back to latest epoch checkpoint
        candidates = sorted(out_dir.glob("ckpt_step*.pt")) or sorted(out_dir.glob("ckpt_epoch*.pt"))
        if candidates:
            ckpt_path = str(candidates[-1])
    if ckpt_path and Path(ckpt_path).exists():
        try:
            step, start_ep, best_val, optimizer, loaded_ema = load_checkpoint(ckpt_path, model, optimizer)
            if loaded_ema is not None and ema_decay > 0.0:
                ema_state = loaded_ema
            print(f"Resumed from {ckpt_path}  (step={step}, epoch={start_ep}, best_val={best_val:.5f})")
        except RuntimeError as e:
            if "checkpoint schema" not in str(e):
                raise
            print(f"WARN: {e}")
            print("  Starting fresh from net_weights.bin (ws20 era: CAT-best features)")

    from titanium_training.training.guards import enforce_artifact_cap, post_train_check, pretrain_sanity_ok
    ok, msg = pretrain_sanity_ok(batch=False, parity=not args.no_parity)
    if not ok:
        print(f"Training blocked by guards: {msg}")
        sys.exit(1)
    cap_ok, cap_msg = enforce_artifact_cap(out_dir)
    print(f"Artifact guard: {cap_msg}")
    if not cap_ok:
        print(f"Training blocked: {cap_msg}")
        sys.exit(1)

    def to_device(batch):
        return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}

    usage_con = None
    pending_usage_keys: list[str] = []
    if labels_db_arg:
        from position_usage_db import bump_training_visits, open_labels_db

        labels_db_path = Path(labels_db_arg)
        if not labels_db_path.is_absolute():
            labels_db_path = ROOT / labels_db_path
        usage_con = open_labels_db(labels_db_path)

    def run_val(dl=None):
        loader = dl if dl is not None else val_dl
        if loader is None:
            return float("inf")
        model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for batch in loader:
                batch = to_device(batch)
                batch.pop("_pos_keys", None)
                sample_w = batch.pop("sample_weight", None)
                out   = model(batch)
                loss  = wdl_loss(out, batch["target"], args.scale, sample_w)
                w_n = float(sample_w.sum().item()) if sample_w is not None else float(len(batch["target"]))
                total += loss.item() * w_n
                n     += int(w_n)
        model.train()
        return total / n if n else 0.0

    from tools.audit.epoch_diagnostics import (
        assert_finite_tensor,
        grad_norm_stats,
        param_norm,
        prediction_label_stats,
        update_norm,
        write_epoch_diagnostics,
    )

    recent_val_ds_ref = recent_val_ds

    end_epoch = start_ep + args.epochs
    patience = args.patience if not args.micro else 0
    no_improve = 0
    print(f"\nTraining for {args.epochs} epochs, lr={args.lr}, scale={args.scale}, "
          f"batch={args.batch}, target=WDL, patience={patience or 'disabled'}")
    batch_sz = micro_batch if args.micro else args.batch
    steps_per_epoch = max(1, (len(train_ds) + batch_sz - 1) // batch_sz)
    print(f"  train_samples={len(train_ds):,}  ~{steps_per_epoch:,} steps/epoch  "
          f"log_every={args.log_every or 'off'}  log_interval={args.log_interval_sec or 0}s",
          flush=True)
    # ---- LR schedule -------------------------------------------------------
    # Until now LR was FLAT for the whole run -- there was no scheduler at all
    # (the cosine settings quoted in some notes came from Claustrophobia's
    # production8.kv, not from here). Flat LR at a converged point makes the net
    # bounce around the minimum instead of settling into it.
    #
    # The horizon is decoupled from --epochs on purpose: with early stopping,
    # --epochs is a CAP, not a plan. Annealing over 100 epochs when the run stops
    # at 20 would decay only a fifth of the way and do almost nothing. Set
    # --schedule-epochs to the horizon you actually expect to train for.
    #
    # Per-group base LRs are snapshotted and scaled by a common factor, so Muon
    # and its AdamW fallback keep their different LRs (see build_optimizer's
    # aux_lr) instead of being flattened to one value.
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    lr_factor = None
    if args.schedule == "cosine":
        _sched_epochs = args.schedule_epochs or args.epochs
        _total = max(1, _sched_epochs * max(1, steps_per_epoch))
        _warm = max(0, args.warmup_steps)
        _floor = (args.min_lr_factor if args.min_lr_factor > 0 else 0.02)

        def lr_factor(s, _total=_total, _warm=_warm, _floor=_floor):
            if _warm and s < _warm:
                return (s + 1) / _warm
            p = min(1.0, (s - _warm) / max(1, _total - _warm))
            return _floor + (1.0 - _floor) * 0.5 * (1.0 + math.cos(math.pi * p))

        print(f"LR schedule: cosine over {_sched_epochs} epochs "
              f"({_total:,} steps), warmup {_warm}, floor {_floor:g}x "
              f"(base lr {base_lrs[0]:g} -> {base_lrs[0]*_floor:g})", flush=True)
    else:
        print(f"LR schedule: flat (lr={base_lrs[0]:g})", flush=True)

    model.train()

    def _maybe_log_progress(
        *,
        epoch_idx: int,
        epoch_step: int,
        epoch_loss: float,
        epoch_n: int,
        epoch_t0: float,
        last_log_t: float,
    ) -> float:
        """Print step/loss/ETA; return updated last_log_t.

        Loss is position-weighted: sum(batch_loss * batch_size) / total_positions.
        """
        if epoch_n <= 0:
            return last_log_t
        now = time.perf_counter()
        by_step = args.log_every and epoch_step % args.log_every == 0
        by_time = args.log_interval_sec and (now - last_log_t) >= args.log_interval_sec
        if not (by_step or by_time):
            return last_log_t
        elapsed = now - epoch_t0
        step_rate = epoch_step / elapsed if elapsed > 0 else 0.0
        pos_rate = epoch_n / elapsed if elapsed > 0 else 0.0
        remaining = max(0, steps_per_epoch - epoch_step)
        eta = remaining / step_rate if step_rate > 0 else 0.0
        pct = 100.0 * epoch_step / steps_per_epoch
        print(
            f"  epoch {epoch_idx + 1}/{args.epochs}  "
            f"step {epoch_step:,}/{steps_per_epoch:,} ({pct:.1f}%)  "
            f"loss={epoch_loss / epoch_n:.5f}  "
            f"{step_rate:.0f} step/s  {pos_rate:,.0f} pos/s  ETA {eta:.0f}s",
            flush=True,
        )
        return now

    for epoch in range(start_ep, end_epoch):
        epoch_loss = 0.0
        epoch_n    = 0
        epoch_step = 0
        epoch_t0   = time.perf_counter()
        last_log_t = epoch_t0
        first_loss: float | None = None
        diag_preds: list[float] = []
        diag_labels: list[float] = []
        grad_means: list[float] = []
        grad_maxes: list[float] = []
        weight_diag = None
        if labels_db_arg:
            sys.path.insert(0, str(ROOT / "training"))
            from epoch_weight_diagnostics import EpochWeightDiagnostics

            weight_diag = EpochWeightDiagnostics()
        if _train_sampler is not None:
            # Without this, every epoch replays one block permutation.
            _train_sampler.set_epoch(epoch)
        print(f"\n--- epoch {epoch + 1}/{end_epoch} start ---", flush=True)

        if isinstance(train_ds, CachedDataset):
            from position_usage import epoch_indices_low_visits_first

            ordered = epoch_indices_low_visits_first(
                train_ds.cache_dir,
                train_ds.indices,
                seed=int(getattr(args, "seed", 0) or 0) + epoch,
            )
            train_ds.set_epoch_indices(ordered)

        if isinstance(train_ds, CachedDataset) and args.recent_replay_fraction > 0:
            sys.path.insert(0, str(ROOT / "training"))
            from training_sampler import mix_train_indices

            row_keys_path = train_ds.cache_dir / "row_position_keys.npy"
            if row_keys_path.is_file():
                row_keys = list(np.load(row_keys_path, allow_pickle=True))
                from db_import import GAMES_DB_PATH

                mixed = mix_train_indices(
                    train_ds.indices,
                    row_keys,
                    GAMES_DB_PATH,
                    recent_fraction=args.recent_replay_fraction,
                    recent_window_games=args.recent_window_games,
                    seed=42 + epoch,
                )
                train_ds.set_epoch_indices(mixed)
                print(
                    f"  recent replay mix: fraction={args.recent_replay_fraction} "
                    f"window_games={args.recent_window_games}",
                    flush=True,
                )
        prev_params = {n: p.data.clone() for n, p in model.named_parameters()}
        for batch in train_dl:
            batch = to_device(batch)
            pos_keys = batch.pop("_pos_keys", None)
            sample_w = batch.pop("sample_weight", None)
            batch_tiers = batch.pop("_source_tier", None)
            batch_phases = batch.pop("_game_phase", None)
            batch_cohorts = batch.pop("_cohort", None)
            if stream_cohort_expected is not None:
                if batch_cohorts is None:
                    raise RuntimeError("explicit cohort metadata missing from optimizer batch")
                n_batch = len(batch_cohorts)
                if n_batch == args.batch:
                    unknown = batch_cohorts.count("unknown")
                    if unknown:
                        raise RuntimeError(
                            f"optimizer batch contains {unknown} unlabeled cohort keys"
                        )
                    for name, expected in stream_cohort_expected.items():
                        actual = batch_cohorts.count(name) / n_batch
                        # Featurization can drop rows inside a chunk, so exact
                        # one-row packing cannot be guaranteed after the engine
                        # call. Keep a hard stop for catastrophic skew only.
                        if abs(actual - expected) > 0.10 + 1e-12:
                            raise RuntimeError(
                                f"optimizer {name} composition drift: {actual:.4f} vs {expected:.4f}"
                            )
                        if abs(actual - expected) > (1.0 / n_batch + 1e-12):
                            print(
                                f"WARN: optimizer {name} composition soft-drift "
                                f"{actual:.4f} vs {expected:.4f} at step {step}",
                                flush=True,
                            )
            if weight_diag is not None and sample_w is not None:
                weight_diag.record_batch(
                    tiers=batch_tiers,
                    phases=batch_phases,
                    weights=sample_w.detach().cpu().numpy(),
                )
            if lr_factor is not None:
                f = lr_factor(step)
                for g, base in zip(optimizer.param_groups, base_lrs):
                    g["lr"] = base * f
            optimizer.zero_grad()
            out  = model(batch)
            loss = wdl_loss(out, batch["target"], args.scale, sample_w)
            loss.backward()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            gstats = grad_norm_stats(model)
            if gstats["max"] > 0:
                grad_means.append(gstats["mean"])
                grad_maxes.append(gstats["max"])
            optimizer.step()
            if ema_state is not None:
                update_ema_state(model, ema_state, ema_decay)
            for n, p in model.named_parameters():
                assert_finite_tensor(f"param {n}", p.data)
            if usage_con is not None and pos_keys and not args.no_usage_commit:
                if args.defer_usage_commit:
                    pending_usage_keys.extend(list(pos_keys))
                else:
                    bump_training_visits(usage_con, list(pos_keys))
                    usage_con.commit()

            with torch.no_grad():
                pred = torch.sigmoid(out / args.scale)
                diag_preds.extend(pred.detach().cpu().tolist())
                diag_labels.extend(batch["target"].detach().cpu().tolist())

            w_n = float(sample_w.sum().item()) if sample_w is not None else float(len(batch["target"]))
            step       += 1
            epoch_step += 1
            epoch_loss += loss.item() * w_n
            epoch_n    += int(w_n)
            if first_loss is None and epoch_n > 0:
                first_loss = epoch_loss / epoch_n

            last_log_t = _maybe_log_progress(
                epoch_idx=epoch,
                epoch_step=epoch_step,
                epoch_loss=epoch_loss,
                epoch_n=epoch_n,
                epoch_t0=epoch_t0,
                last_log_t=last_log_t,
            )

            if step % args.checkpoint_steps == 0:
                val_loss = run_val()
                ckpt_file = out_dir / f"ckpt_step{step:07d}.pt"
                save_checkpoint(str(ckpt_file), model, optimizer, step, epoch, best_val, ema_state)
                print(f"  step={step:7d}  train_loss={epoch_loss/epoch_n:.5f}  val_loss={val_loss:.5f}  -> {ckpt_file.name}")
                if val_loss < best_val:
                    best_val = val_loss
                    best_file = out_dir / "best.pt"
                    save_checkpoint(str(best_file), model, optimizer, step, epoch, best_val, ema_state)
                    # Also export the weights in engine format for quick testing
                    save_export_weights(model, out_dir / "net_weights_best.bin", ema_state)
                    print(f"  ** new best val_loss={best_val:.5f}")

        epoch_rows_used = None
        if isinstance(train_ds, CachedDataset):
            epoch_rows_used = train_ds.active_row_indices().copy()
            train_ds.clear_epoch_indices()
        pnorm = param_norm(model)
        unorm = update_norm(model, prev_params)
        upd_ratio = unorm / pnorm if pnorm > 0 else 0.0
        ep_loss = epoch_loss / max(epoch_n, 1)
        train_elapsed = time.perf_counter() - epoch_t0
        pos_rate = epoch_n / train_elapsed if train_elapsed > 0 else 0.0
        loss_span = (
            f"  loss {first_loss:.5f} -> {ep_loss:.5f}"
            if first_loss is not None and first_loss != ep_loss
            else f"  loss={ep_loss:.5f}"
        )
        print(
            f"Epoch {epoch - start_ep + 1}/{args.epochs}  train{loss_span}  "
            f"({epoch_step:,} steps, {epoch_n:,} positions in {train_elapsed:.1f}s, "
            f"{pos_rate:,.0f} pos/s)",
            flush=True,
        )
        if weight_diag is not None:
            weight_diag.log()
            weight_diag.write_json(out_dir / f"epoch_weight_diagnostics_{epoch + 1:04d}.json")
        # --no-usage-commit previously guarded only the streaming/DB path, so a
        # feature-cache run retired rows regardless. Retirement is built for a
        # continuous self-play pool where fresh data keeps arriving; on a FROZEN
        # corpus (champion distillation) it just deletes 10% of the training set.
        if isinstance(train_ds, CachedDataset) and not args.no_usage_commit:
            from position_usage import bump_epoch

            rows_to_bump = epoch_rows_used if epoch_rows_used is not None else train_ds.indices
            u = bump_epoch(train_ds.cache_dir, rows_to_bump)
            train_ds.refresh_indices("train")
            print(
                f"  usage: touched={u['touched']:,} retired_total={u['retired_total']:,} "
                f"active_train={u['active_train']:,}",
                flush=True,
            )
        elif labels_db_arg:
            if usage_con is not None:
                from position_usage_db import status as usage_status

                u = usage_status(usage_con)
                print(
                    f"  db usage: retired_total={u['retired']:,} active={u['active']:,}",
                    flush=True,
                )
        # End-of-epoch checkpoint
        ep_file = out_dir / f"ckpt_epoch{epoch+1:04d}.pt"
        val_t0 = time.perf_counter()
        val_loss = run_val()
        recent_val_loss = (
            run_val(DataLoader(
                recent_val_ds_ref, batch_size=args.batch, shuffle=False, num_workers=0,
                collate_fn=_unwrap_batched if isinstance(recent_val_ds_ref, CachedDataset) else None))
            if recent_val_ds_ref is not None and len(recent_val_ds_ref) > 0
            else None
        )
        val_elapsed = time.perf_counter() - val_t0
        ckpt_t0 = time.perf_counter()
        save_checkpoint(str(ep_file), model, optimizer, step, epoch + 1, best_val, ema_state)
        ckpt_elapsed = time.perf_counter() - ckpt_t0
        if usage_con is not None and args.defer_usage_commit and pending_usage_keys:
            # Do NOT commit here -- write the sampled keys out and let the
            # caller (training_coordinator.py) commit them only if this
            # candidate actually gets ACCEPTED by the strength gate. A
            # quarantined candidate never shaped a promoted checkpoint, so
            # its sampled positions must stay exactly as fresh as before this
            # run (else repeated failed attempts would burn through the
            # visit budget on data that never influenced anything real).
            keys_path = out_dir / "pending_usage_keys.json"
            keys_path.write_text(json.dumps(pending_usage_keys), encoding="utf-8")
            print(
                f"  usage keys staged (commit deferred to caller): {len(pending_usage_keys):,}",
                flush=True,
            )
            pending_usage_keys.clear()
        diag = {
            "epoch": epoch + 1,
            "lr": args.lr,
            "train_loss_start": first_loss,
            "train_loss_end": ep_loss,
            "val_loss": val_loss,
            "recent_val_loss": recent_val_loss,
            "train_seconds": train_elapsed,
            "val_seconds": val_elapsed,
            "ckpt_seconds": ckpt_elapsed,
            "positions_per_second": pos_rate,
            "grad_norm_mean": sum(grad_means) / len(grad_means) if grad_means else 0.0,
            "grad_norm_max": max(grad_maxes) if grad_maxes else 0.0,
            "param_norm": pnorm,
            "update_norm": unorm,
            "update_over_param_norm": upd_ratio,
            **prediction_label_stats(diag_preds[-8192:], diag_labels[-8192:]),
        }
        write_epoch_diagnostics(out_dir / f"epoch_diagnostics_{epoch+1:04d}.json", diag)
        print(
            f"  val_loss={val_loss:.5f}"
            + (f"  recent_val_loss={recent_val_loss:.5f}" if recent_val_loss is not None else "")
            + f"  val_time={val_elapsed:.1f}s  ckpt_time={ckpt_elapsed:.1f}s  -> {ep_file.name}",
            flush=True,
        )
        print(
            f"  diagnostics: grad_norm={diag['grad_norm_mean']:.4f}/{diag['grad_norm_max']:.4f}  "
            f"update/param={upd_ratio:.2e}  pred_mean={diag.get('pred_mean', 0):.4f}",
            flush=True,
        )
        # A "new best" still saves on ANY improvement -- never throw away a better
        # net. But only an improvement larger than --min-delta resets the patience
        # counter. Without that, a 1e-9 wobble looks like progress and the run
        # never plateaus: late epochs improve by ~1e-4 and shrinking, so noise
        # alone can keep resetting patience indefinitely.
        improved_enough = val_loss < best_val - args.min_delta
        if val_loss < best_val:
            best_val = val_loss
            if improved_enough:
                no_improve = 0
            else:
                no_improve += 1
            save_checkpoint(str(out_dir / "best.pt"), model, optimizer, step, epoch + 1, best_val, ema_state)
            save_export_weights(model, out_dir / "net_weights_best.bin", ema_state)
            print(f"  ** new best val_loss={best_val:.5f}"
                  + ("" if improved_enough
                     else f"  (gain < min_delta {args.min_delta:g}; plateau {no_improve}/{patience})"))
            if patience and no_improve >= patience:
                print(f"\nEARLY STOP: val_loss gains stayed below min_delta={args.min_delta:g} "
                      f"for {patience} consecutive epochs (best={best_val:.5f}).  Stopping.")
                break
        elif args.micro:
            # Micro-train has no val split — persist latest weights for checkpoint resume.
            save_export_weights(model, out_dir / "net_weights_best.bin", ema_state)
            print(f"  micro: saved latest -> net_weights_best.bin")
        else:
            no_improve += 1
            if patience and no_improve >= patience:
                print(f"\nEARLY STOP: val_loss has not improved for {patience} consecutive epochs "
                      f"(best={best_val:.5f}, current={val_loss:.5f}).  Stopping.")
                break

    export_dir = out_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    model.save_weights(export_dir / "continuation_raw.bin")
    save_export_weights(model, export_dir / "continuation_ema.bin", ema_state)
    export_sha = {}
    import hashlib
    for export_path in (export_dir / "continuation_raw.bin", export_dir / "continuation_ema.bin"):
        export_sha[export_path.name] = hashlib.sha256(export_path.read_bytes()).hexdigest()
    (export_dir / "SHA256.json").write_text(json.dumps(export_sha, indent=2) + "\n", encoding="utf-8")
    print(f"\nTraining complete.  Best val_loss={best_val:.5f}")
    print(f"Best weights: {out_dir / 'net_weights_best.bin'}")
    post_train_check()
    if usage_con is not None:
        usage_con.close()
    print("To test: copy net_weights_best.bin -> engine/src/weights/net_weights.bin, rebuild, run match vs baseline.")


if __name__ == "__main__":
    main()
