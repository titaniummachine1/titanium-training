"""14-plane encoder in the **engine's** canonical frame.

This is a deliberate re-implementation rather than a reuse of
`train_spatial_policy.encode_14_planes`, because that one canonicalizes on the
*dataset* side-to-move byte while the engine's
`SpatialPolicyNet::encode_features` canonicalizes on the *engine* turn — and
those are complements of each other (`pack_state` writes `1 - g.turn`). Planes
built one way and labels emitted the other way put the head in the position of
fitting two contradictory mappings at once, which no amount of capacity fixes.

Everything here keys off the engine turn, which the capture stream records
explicitly, so the frame is unambiguous:

* rotate 180° when `engine_turn == 1`, identity otherwise — matching
  `cell_idx`/`slot_idx` in the Rust encoder;
* engine player 0 starts at the bottom and goals at row 0; player 1 starts at
  the top and goals at row 8;
* packed byte 1 is engine `pawn[1]`, byte 2 is engine `pawn[0]` (the dataset
  convention swaps them) — same for the wall counts.

Planes 9/10 (shortest-path masks) are left zero on purpose: the Rust encoder
leaves them zero too, and parity matters more than the extra signal. Fill them
in on both sides at once or not at all.
"""

from __future__ import annotations

from collections import deque

import numpy as np

PLANE_SIZE = 81
POLICY_PLANES = 14
N_FEATURES = POLICY_PLANES * PLANE_SIZE  # 1134
POLICY_ACTIONS = 209
DIST_NORM = 20.0

PAWN_ACTION_BASE = 0
HWALL_ACTION_BASE = 81
VWALL_ACTION_BASE = 145

UNREACHABLE = 255


def decode_packed(packed: np.ndarray) -> dict:
    """Decode one 24-byte packed state into engine-oriented fields."""
    b = bytes(packed)
    assert len(b) == 24 and b[0] == 1, "unsupported packed-state schema"
    hw = int.from_bytes(b[8:16], "little")
    vw = int.from_bytes(b[16:24], "little")
    return {
        # pack_state writes the dataset ordering: byte 1 is engine pawn[1].
        "pawn0": b[2],
        "pawn1": b[1],
        "walls0": b[4],
        "walls1": b[3],
        "hw": hw,
        "vw": vw,
    }


def _neighbours(hw: int, vw: int) -> list[list[int]]:
    """Adjacency over the 81 cells with walls removed (no pawn jumps).

    Cell `r*9+c`, row 0 = top, matching the engine's ACE convention. Wall slot
    `sr*8+sc` sits between cell rows `sr`/`sr+1` and spans columns `sc`/`sc+1`.
    """
    blocked_s = [False] * 81  # south exit of cell blocked
    blocked_e = [False] * 81  # east exit of cell blocked
    for s in range(64):
        sr, sc = divmod(s, 8)
        if hw >> s & 1:
            for dc in (0, 1):
                blocked_s[sr * 9 + sc + dc] = True
        if vw >> s & 1:
            for dr in (0, 1):
                blocked_e[(sr + dr) * 9 + sc] = True
    adj: list[list[int]] = [[] for _ in range(81)]
    for c in range(81):
        r, col = divmod(c, 9)
        if r < 8 and not blocked_s[c]:
            adj[c].append(c + 9)
            adj[c + 9].append(c)
        if col < 8 and not blocked_e[c]:
            adj[c].append(c + 1)
            adj[c + 1].append(c)
    return adj


def dist_field(goal_row: int, hw: int, vw: int) -> np.ndarray:
    """Per-cell BFS distance to `goal_row`; `UNREACHABLE` where sealed off."""
    adj = _neighbours(hw, vw)
    dist = np.full(81, UNREACHABLE, dtype=np.uint8)
    q: deque[int] = deque()
    for col in range(9):
        c = goal_row * 9 + col
        dist[c] = 0
        q.append(c)
    while q:
        c = q.popleft()
        d = dist[c] + 1
        for nb in adj[c]:
            if dist[nb] == UNREACHABLE:
                dist[nb] = d
                q.append(nb)
    return dist


def legal_wall_slots(hw: int, vw: int) -> tuple[int, int]:
    """Geometric wall legality: no overlap, no crossing. Path rule excluded.

    Matches what the engine passes as `legal_h`/`legal_v` closely enough for
    a prior plane; the path rule is a search-side concern.
    """
    legal_h = 0
    legal_v = 0
    for s in range(64):
        sr, sc = divmod(s, 8)
        h_occ = (hw >> s & 1) or (vw >> s & 1)
        h_over = (sc > 0 and hw >> (s - 1) & 1) or (sc < 7 and hw >> (s + 1) & 1)
        if not h_occ and not h_over:
            legal_h |= 1 << s
        v_occ = (vw >> s & 1) or (hw >> s & 1)
        v_over = (sr > 0 and vw >> (s - 8) & 1) or (sr < 7 and vw >> (s + 8) & 1)
        if not v_occ and not v_over:
            legal_v |= 1 << s
    return legal_h, legal_v


def encode_planes(packed: np.ndarray, engine_turn: int) -> np.ndarray:
    """Encode one position into 1134 float32 features, canonical for `engine_turn`."""
    f = decode_packed(packed)
    me = int(engine_turn)
    rot = me == 1

    out = np.zeros(N_FEATURES, dtype=np.float32)

    def cell_idx(plane: int, c: int) -> int:
        return plane * PLANE_SIZE + (80 - c if rot else c)

    def slot_idx(plane: int, s: int) -> int:
        cs = 63 - s if rot else s
        return plane * PLANE_SIZE + (cs // 8) * 9 + (cs % 8)

    own_pawn = f["pawn0"] if me == 0 else f["pawn1"]
    opp_pawn = f["pawn1"] if me == 0 else f["pawn0"]
    out[cell_idx(0, own_pawn)] = 1.0
    out[cell_idx(1, opp_pawn)] = 1.0

    hw, vw = f["hw"], f["vw"]
    for s in range(64):
        if hw >> s & 1:
            out[slot_idx(2, s)] = 1.0
        if vw >> s & 1:
            out[slot_idx(3, s)] = 1.0

    own_walls = (f["walls0"] if me == 0 else f["walls1"]) / 10.0
    opp_walls = (f["walls1"] if me == 0 else f["walls0"]) / 10.0
    out[4 * PLANE_SIZE : 5 * PLANE_SIZE] = own_walls
    out[5 * PLANE_SIZE : 6 * PLANE_SIZE] = opp_walls
    out[6 * PLANE_SIZE : 7 * PLANE_SIZE] = 1.0

    # Engine player 0 goals at row 0, player 1 at row 8.
    d0 = dist_field(0, hw, vw)
    d1 = dist_field(8, hw, vw)
    own_field, opp_field = (d0, d1) if me == 0 else (d1, d0)
    norm_own = np.where(own_field == UNREACHABLE, 1.0, np.minimum(own_field, DIST_NORM) / DIST_NORM)
    norm_opp = np.where(opp_field == UNREACHABLE, 1.0, np.minimum(opp_field, DIST_NORM) / DIST_NORM)
    cells = np.arange(81)
    dst = (80 - cells) if rot else cells
    out[7 * PLANE_SIZE + dst] = norm_own.astype(np.float32)
    out[8 * PLANE_SIZE + dst] = norm_opp.astype(np.float32)

    # Planes 9/10 intentionally left zero — see module docstring.

    legal_h, legal_v = legal_wall_slots(hw, vw)
    for s in range(64):
        if legal_h >> s & 1:
            out[slot_idx(11, s)] = 1.0
        if legal_v >> s & 1:
            out[slot_idx(12, s)] = 1.0

    d_own = own_field[own_pawn]
    d_opp = opp_field[opp_pawn]
    if d_own == UNREACHABLE or d_opp == UNREACHABLE:
        dd = 0.0
    else:
        dd = float(np.clip((int(d_opp) - int(d_own)) / DIST_NORM, -1.0, 1.0))
    out[13 * PLANE_SIZE : 14 * PLANE_SIZE] = dd
    return out


def encode_batch(packed: np.ndarray, engine_turn: np.ndarray, n_workers: int = 0) -> np.ndarray:
    """Encode `(N, 24)` packed states into `(N, 1134)` float32 features.

    Uses multiprocessing for parallelism. Falls back to single-process if
    n_workers <= 0 or the input is small.
    """
    import os
    from multiprocessing import Pool

    n = packed.shape[0]
    if n == 0:
        return np.zeros((0, N_FEATURES), dtype=np.float32)

    if n_workers <= 0:
        n_workers = os.cpu_count() or 1

    # For small batches, skip the multiprocessing overhead
    if n < 2000 or n_workers == 1:
        out = np.zeros((n, N_FEATURES), dtype=np.float32)
        for i in range(n):
            out[i] = encode_planes(packed[i], int(engine_turn[i]))
            if (i + 1) % 50000 == 0:
                print(f"    encoded {i+1:,}/{n:,}", flush=True)
        return out

    # Parallel: split into chunks, one per worker
    # Keep chunks small (~10K positions = ~45 MB) to avoid IPC pipe overflow
    chunk_size = min(10000, max(1, n // (n_workers * 8)))
    chunks = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunks.append((packed[start:end], engine_turn[start:end], start, n))

    print(f"    encoding {n:,} positions on {n_workers} workers "
          f"(chunk={chunk_size})", flush=True)

    out = np.zeros((n, N_FEATURES), dtype=np.float32)

    with Pool(n_workers) as pool:
        for result in pool.imap_unordered(_encode_chunk, chunks):
            arr, start = result
            out[start : start + len(arr)] = arr
            done = sum(1 for _ in range(0))  # can't track easily with imap_unordered

    print(f"    encoded {n:,} positions", flush=True)
    return out


def _encode_chunk(args):
    """Worker: encode a slice of the batch."""
    packed_slice, turn_slice, start, total = args
    n = len(packed_slice)
    out = np.zeros((n, N_FEATURES), dtype=np.float32)
    for i in range(n):
        out[i] = encode_planes(packed_slice[i], int(turn_slice[i]))
    return out, start
