#!/usr/bin/env python3
"""The one definition of "canonical move code", plus the check that proves it.

Every policy label set -- teacher/zero.ink sidecar, champion distillation, or
anything later -- must pass through `canonical_code` before it is trained
against the NNUE accumulator, and must be validated with `validate_codes`
before it is written.

WHY THIS FILE EXISTS
--------------------
Three separate bugs in this pipeline had one shape: a transform keyed on the
side to move, where the ENGINE and the DATASET disagree about what that means.
`titanium eval-packed-batch` returns players swapped relative to the packed
state it was handed:

    engine.turn  == 1 - packed.side_to_move
    engine.pawn0 == packed.p1,  engine.pawn1 == packed.p0

Everything build_feature_cache derives from `rec["turn"]` is therefore
self-consistent (d_me, w_me, pawn_me, wall_mask all agree with each other), but
any DATASET-frame quantity converted with that same `turn` comes out inverted.
That is what happened to the value target, and to the policy codes.

Measured on the live cache, exact at 1.0000 over 100k rows:

    side_to_move == 0 : pawn_me == rot180(p0), wall_mask == NET_MIRS(masks)
    side_to_move == 1 : pawn_me == p1,         wall_mask == masks

So the accumulator mirrors the stm == 0 rows, and codes must match.

THE CHECK
---------
Do NOT validate a frame with argmax agreement against another engine. The
champion's policy is peaked (top move ~0.8) and two strong engines disagree
legitimately, so agreement cannot separate a correct mapping from a wrong one --
it failed to catch all three of the earlier bugs. Use structure instead:

  * a listed WALL move must not already be occupied in `wall_mask`
  * a listed PAWN direction applied to `pawn_me` must land on the board

Correct frame scores 0.000% on both, on both sides. A one-sided frame error
shows up as ~9.5% / ~4.4% on the affected side; a global rotation shows up on
both sides at ~10.8% / ~4.5%.
"""
from __future__ import annotations

import numpy as np

# Wall-slot mirror: 180-degree rotation of the 8x8 slot grid.
NET_MIRS = [(7 - i // 8) * 8 + (7 - i % 8) for i in range(64)]

# 180-degree rotation of the pawn directions (both axes flip).
DIR_MIRROR = {
    128: 129, 129: 128,   # N  <-> S
    130: 131, 131: 130,   # E  <-> W
    132: 135, 135: 132,   # NE <-> SW
    133: 134, 134: 133,   # NW <-> SE
}

# (dr, dc) per pawn direction code, from the engine's `direction_code_from_delta`
# (engine/src/titanium/position/dataset_state.rs). Row increases NORTH.
DIR_DELTA = {
    128: (1, 0), 129: (-1, 0), 130: (0, 1), 131: (0, -1),
    132: (1, 1), 133: (1, -1), 134: (-1, 1), 135: (-1, -1),
}


def canonical_code(code: int, stm: int) -> int:
    """Move code in the mover's frame, matching the accumulator's perspective.

    `stm` is the DATASET side to move (teacher_positions.side_to_move, i.e.
    packed byte 5) -- NOT the engine's `turn`, which is its complement.
    """
    if stm == 1:
        return code
    if code < 64:
        return NET_MIRS[code]            # horizontal wall slot
    if code < 128:
        return 64 + NET_MIRS[code - 64]  # vertical wall slot
    return DIR_MIRROR[code]


def _mirror_array(codes: np.ndarray) -> np.ndarray:
    """Vectorised `canonical_code`-style mirror applied unconditionally."""
    lut = np.arange(136, dtype=np.int64)
    for i in range(64):
        lut[i] = NET_MIRS[i]
        lut[64 + i] = 64 + NET_MIRS[i]
    for a, b in DIR_MIRROR.items():
        lut[a] = b
    return lut[codes]


def canonical_codes_array(codes: np.ndarray, stm: np.ndarray) -> np.ndarray:
    """Row-wise `canonical_code` for aligned (codes, stm) arrays."""
    codes = np.asarray(codes, dtype=np.int64)
    stm = np.asarray(stm, dtype=np.int64)
    return np.where(stm == 0, _mirror_array(codes), codes)


def validate_codes(codes, rows, cache_dir, *, tol=0.001, label="codes"):
    """Structural frame check. Returns (ok, report_dict); never raises on data.

    codes : (M,) int  -- CANONICAL move codes
    rows  : (M,) int  -- feature-cache row index each code belongs to
    """
    from pathlib import Path

    cache_dir = Path(cache_dir)
    codes = np.asarray(codes, dtype=np.int64)
    rows = np.asarray(rows, dtype=np.int64)
    fv = np.memmap(cache_dir / "positions.bin", dtype=np.float32, mode="r").reshape(-1, 952)
    raw = np.fromfile(cache_dir / "row_packed_states.bin", dtype=np.uint8).reshape(-1, 24)

    side = raw[rows, 5].astype(np.int64)
    is_wall = codes < 128
    is_pawn = ~is_wall

    wall_occ = np.zeros(0, dtype=bool)
    if is_wall.any():
        wm = np.asarray(fv[rows[is_wall], 11:139])
        wall_occ = wm[np.arange(is_wall.sum()), codes[is_wall]] > 0.5

    pawn_off = np.zeros(0, dtype=bool)
    if is_pawn.any():
        pm = np.asarray(fv[rows[is_pawn], 950]).astype(np.int64)
        dr = np.array([DIR_DELTA[int(c)][0] for c in codes[is_pawn]])
        dc = np.array([DIR_DELTA[int(c)][1] for c in codes[is_pawn]])
        r, c = pm // 9 + dr, pm % 9 + dc
        pawn_off = ~((r >= 0) & (r < 9) & (c >= 0) & (c < 9))

    rep = {"label": label, "n_wall": int(is_wall.sum()), "n_pawn": int(is_pawn.sum())}
    ok = True
    for s in (0, 1):
        ws = side[is_wall] == s
        ps = side[is_pawn] == s
        w = float(wall_occ[ws].mean()) if ws.any() else 0.0
        p = float(pawn_off[ps].mean()) if ps.any() else 0.0
        rep[f"wall_occupied_side{s}"] = w
        rep[f"pawn_offboard_side{s}"] = p
        ok = ok and w <= tol and p <= tol
    rep["ok"] = ok
    return ok, rep


def print_report(rep: dict) -> None:
    print(f"  frame check [{rep['label']}]  walls {rep['n_wall']:,}  pawns {rep['n_pawn']:,}")
    for s in (0, 1):
        print(f"    side{s}: wall-occupied {100*rep[f'wall_occupied_side{s}']:.3f}%   "
              f"pawn-offboard {100*rep[f'pawn_offboard_side{s}']:.3f}%")
    print(f"    -> {'OK' if rep['ok'] else 'FAIL (codes are not in the accumulator frame)'}")
