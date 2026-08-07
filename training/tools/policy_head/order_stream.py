"""Reader for the engine's move-ordering stream (`--dump-move-orders`).

The stream is what `titanium::policy::order_log` writes: a 16-byte header
followed by tagged chunks, `tag(4) | len_u32 | payload`.

    GAME  game_id u32 | a_is_one u8 | engine_a u8 | engine_b u8 | pad u8
          | alg_len u32 | algebraic move list (utf-8)
    MOVE  ply u16 | played_move i16 | n_rows u32 | n_rows x 72-byte records
    GEND  game_id u32 | result u8 (0=P1, 1=P2, 2=draw) | plies u16

Each 72-byte record is one search node: the packed position, the ordered
candidate list (top-16, as canonical 209-space action indices), and the index
at which the node's eventual best move sat in that list.

Games interleave across match threads only at whole-game granularity — the
engine writes each game's envelope under one lock — so a GAME chunk and its
MOVE chunks are always contiguous.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FILE_MAGIC = b"TIQORD01"
RECORD_LEN = 72
TOPK = 16
ACTION_NONE = 0xFFFF
PACKED_LEN = 24

NODE_EXACT = 0
NODE_FAIL_HIGH = 1
NODE_FAIL_LOW = 2
NODE_NAMES = {NODE_EXACT: "exact", NODE_FAIL_HIGH: "fail-high", NODE_FAIL_LOW: "fail-low"}

RESULT_NAMES = {0: "P1", 1: "P2", 2: "draw"}

RECORD_DTYPE = np.dtype(
    [
        ("packed", "u1", (PACKED_LEN,)),
        ("version", "u1"),
        ("turn", "u1"),
        ("depth", "i1"),
        ("ply", "u1"),
        ("node_type", "u1"),
        ("topk_used", "u1"),
        ("best_action", "<u2"),
        ("best_idx", "<u2"),
        ("n_legal", "<u2"),
        ("visits", "<u2"),
        ("score_cp", "<i2"),
        ("top", "<u2", (TOPK,)),
    ]
)
assert RECORD_DTYPE.itemsize == RECORD_LEN, RECORD_DTYPE.itemsize


@dataclass
class GameMeta:
    game_id: int
    a_is_one: bool
    engine_a: int
    engine_b: int
    moves: list[str]
    result: int | None = None
    plies: int | None = None


@dataclass
class MoveBlock:
    """One think: the rows the search produced, plus which move it played."""

    game: GameMeta
    ply: int
    played_move: int
    records: np.ndarray  # structured, RECORD_DTYPE


def _iter_move_blocks_data(data: bytes, source: str):
    """Parse one complete stream from memory, tolerating a truncated tail."""
    file_mb = len(data) / (1024 * 1024)
    if len(data) < 16 or data[:8] != FILE_MAGIC:
        raise ValueError(f"{source}: not a move-order stream (bad magic)")
    rec_len, topk = struct.unpack_from("<HH", data, 8)
    if rec_len != RECORD_LEN or topk != TOPK:
        raise ValueError(f"{source}: record_len={rec_len} topk={topk}, expected {RECORD_LEN}/{TOPK}")

    off = 16
    game: GameMeta | None = None
    pending: list[MoveBlock] = []
    n = len(data)
    total_rows = 0
    games_seen = 0
    while off + 8 <= n:
        tag = data[off : off + 4]
        (plen,) = struct.unpack_from("<I", data, off + 4)
        body = off + 8
        if body + plen > n:
            break
        payload = data[body : body + plen]
        off = body + plen

        if tag == b"GAME":
            game_id, a_is_one, eng_a, eng_b, _pad = struct.unpack_from("<IBBBB", payload, 0)
            (alg_len,) = struct.unpack_from("<I", payload, 8)
            alg = payload[12 : 12 + alg_len].decode("utf-8", "replace")
            game = GameMeta(game_id, bool(a_is_one), eng_a, eng_b, alg.split())
            pending = []
        elif tag == b"MOVE":
            if game is None:
                continue
            ply, played, n_rows = struct.unpack_from("<HhI", payload, 0)
            rows = np.frombuffer(payload, dtype=RECORD_DTYPE, count=n_rows, offset=8)
            total_rows += n_rows
            pending.append(MoveBlock(game=game, ply=ply, played_move=played, records=rows))
        elif tag == b"GEND":
            if game is None:
                continue
            _game_id, result, plies = struct.unpack_from("<IBH", payload, 0)
            game.result = result
            game.plies = plies
            yield from pending
            pending = []
            game = None
            games_seen += 1
            if games_seen % 10 == 0:
                print(f"    parsed {games_seen} games, {total_rows:,} rows, "
                      f"{off/n*100:.0f}% of {file_mb:.0f} MB", flush=True)


def iter_move_blocks(path: str | Path):
    """Stream move blocks from a legacy binary file."""
    yield from _iter_move_blocks_data(Path(path).read_bytes(), str(path))


def iter_turso_move_blocks(path: str | Path, table: str = "titanium_order_games_fresh_1s"):
    """Stream Titanium ordering rows directly from a Turso SQLite table."""
    import re
    import sqlite3

    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table):
        raise ValueError(f"invalid Turso table name: {table}")
    header = struct.pack("<8sHHI", FILE_MAGIC, RECORD_LEN, TOPK, 0)
    con = sqlite3.connect(f"file:{Path(path).resolve().as_posix()}?mode=ro", uri=True)
    try:
        rows = con.execute(f"SELECT move_chunks FROM {table} ORDER BY id")
        for (blob,) in rows:
            yield from _iter_move_blocks_data(header + bytes(blob), f"turso:{path}")
    finally:
        con.close()


@dataclass
class FlatRows:
    """Deduplicated rows as parallel arrays, ready for npz export."""

    packed: np.ndarray  # (N, 24) uint8
    turn: np.ndarray  # (N,) uint8   engine side to move
    depth: np.ndarray  # (N,) int8
    ply: np.ndarray  # (N,) uint8    distance from the search root
    node_type: np.ndarray  # (N,) uint8
    best_action: np.ndarray  # (N,) uint16  canonical 209-space label
    best_idx: np.ndarray  # (N,) uint16  where the search had it ordered
    n_legal: np.ndarray  # (N,) uint16
    visits: np.ndarray  # (N,) uint32  merged occurrence count
    score_cp: np.ndarray  # (N,) int16
    top: np.ndarray  # (N, 16) uint16  ordered candidates, ACTION_NONE-padded
    game_id: np.ndarray  # (N,) int32   provenance for game-level splitting
    game_ply: np.ndarray  # (N,) uint16 the game ply whose think produced it
    result: np.ndarray  # (N,) uint8

    def __len__(self) -> int:
        return int(self.packed.shape[0])


class OrderAccumulator:
    """Global dedup across every file, using the engine's merge rule:
    highest best_idx wins. visits are summed.

    All vectorized in numpy — no Python loops over records.
    Keyed on the 24-byte packed state (viewed as void for sort/groupby).
    """

    def __init__(self) -> None:
        self._all_recs: list[np.ndarray] = []  # raw structured arrays
        self._all_meta: list[tuple[int, int, int]] = []  # (game_id, game_ply, result) per rec block
        self.seen = 0
        self.files = 0

    def add_file(self, path: str | Path, game_offset: int = 0) -> int:
        blocks = 0
        for block in iter_move_blocks(path):
            self.add_block(block, game_offset=game_offset)
            blocks += 1
        self.files += 1
        return blocks

    def add_turso(
        self,
        path: str | Path,
        game_offset: int = 0,
        table: str = "titanium_order_games_fresh_1s",
    ) -> int:
        blocks = 0
        for block in iter_turso_move_blocks(path, table=table):
            self.add_block(block, game_offset=game_offset)
            blocks += 1
        self.files += 1
        return blocks

    def add_block(self, block: MoveBlock, game_offset: int = 0) -> None:
        recs = block.records
        n = recs.shape[0]
        self.seen += n
        gid = int(block.game.game_id) + game_offset
        result = 2 if block.game.result is None else int(block.game.result)
        self._all_recs.append(recs)
        self._all_meta.append((gid, int(block.ply), result))

    def flatten(self, root_only: bool = False) -> FlatRows:
        if not self._all_recs:
            return FlatRows(
                packed=np.zeros((0, PACKED_LEN), dtype=np.uint8),
                turn=np.zeros(0, dtype=np.uint8),
                depth=np.zeros(0, dtype=np.int8),
                ply=np.zeros(0, dtype=np.uint8),
                node_type=np.zeros(0, dtype=np.uint8),
                best_action=np.zeros(0, dtype=np.uint16),
                best_idx=np.zeros(0, dtype=np.uint16),
                n_legal=np.zeros(0, dtype=np.uint16),
                visits=np.zeros(0, dtype=np.uint32),
                score_cp=np.zeros(0, dtype=np.int16),
                top=np.zeros((0, TOPK), dtype=np.uint16),
                game_id=np.zeros(0, dtype=np.int32),
                game_ply=np.zeros(0, dtype=np.uint16),
                result=np.zeros(0, dtype=np.uint8),
            )

        # Concatenate all records into one big array
        print(f"    concatenating {len(self._all_recs)} blocks...", flush=True)
        recs = np.concatenate(self._all_recs)
        print(f"    {recs.shape[0]:,} total records, deduplicating...", flush=True)

        # Build per-record game_id / game_ply / result by tiling meta
        n_total = recs.shape[0]
        game_ids = np.empty(n_total, dtype=np.int32)
        game_plys = np.empty(n_total, dtype=np.uint16)
        results = np.empty(n_total, dtype=np.uint8)
        offset = 0
        for recs_block, (gid, gply, res) in zip(self._all_recs, self._all_meta):
            n_block = recs_block.shape[0]
            game_ids[offset:offset + n_block] = gid
            game_plys[offset:offset + n_block] = gply
            results[offset:offset + n_block] = res
            offset += n_block

        # Vectorized dedup: sort by packed-bytes key, then by the capture
        # priority. Root captures prefer shallow/cold iterative-deepening
        # results; all-node captures retain the historical worst-ordering preference.
        keys = recs["packed"].view(np.dtype((np.void, PACKED_LEN))).ravel()
        if root_only:
            order1 = np.lexsort((
                -recs["best_idx"].astype(np.int64),
                recs["depth"].astype(np.int64),
            ))
        else:
            order1 = np.argsort(-recs["best_idx"].astype(np.int64), kind="stable")
        order2 = np.argsort(keys[order1], kind="stable")
        order = order1[order2]
        recs_sorted = recs[order]
        keys_sorted = keys[order]
        game_ids_sorted = game_ids[order]
        game_plys_sorted = game_plys[order]
        results_sorted = results[order]

        # Find group boundaries (first occurrence of each unique key)
        first_mask = np.empty(len(keys_sorted), dtype=bool)
        first_mask[0] = True
        first_mask[1:] = keys_sorted[1:] != keys_sorted[:-1]
        first_idx = np.flatnonzero(first_mask)

        # Winner records = first row in each group
        winner_recs = recs_sorted[first_idx]
        winner_game_ids = game_ids_sorted[first_idx]
        winner_game_plys = game_plys_sorted[first_idx]
        winner_results = results_sorted[first_idx]

        # Sum visits per group: use np.add.reduceat on the sorted visits
        visits_sorted = recs_sorted["visits"].astype(np.uint64)
        if len(first_idx) == 1:
            group_visits = np.array([visits_sorted.sum()], dtype=np.uint32)
        else:
            group_visits = np.add.reduceat(visits_sorted, first_idx).astype(np.uint32)

        return FlatRows(
            packed=np.ascontiguousarray(winner_recs["packed"]),
            turn=winner_recs["turn"].copy(),
            depth=winner_recs["depth"].copy(),
            ply=winner_recs["ply"].copy(),
            node_type=winner_recs["node_type"].copy(),
            best_action=winner_recs["best_action"].copy(),
            best_idx=winner_recs["best_idx"].copy(),
            n_legal=winner_recs["n_legal"].copy(),
            visits=group_visits,
            score_cp=winner_recs["score_cp"].copy(),
            top=np.ascontiguousarray(winner_recs["top"]),
            game_id=winner_game_ids,
            game_ply=winner_game_plys,
            result=winner_results,
        )


def ordering_stats(rows: FlatRows) -> dict:
    """Baseline the current (CAT) ordering — what the policy has to beat.

    `top1` is the share of nodes whose best move was tried first; `mean_idx`
    is the average number of subtrees searched before the keeper. Both are
    measured on the deduplicated set, so a position that transposes ten
    thousand times counts once.
    """
    n = len(rows)
    if n == 0:
        return {"rows": 0}
    idx = rows.best_idx.astype(np.int64)
    return {
        "rows": n,
        "top1": float((idx == 0).mean()),
        "top3": float((idx < 3).mean()),
        "top8": float((idx < 8).mean()),
        "mean_idx": float(idx.mean()),
        "median_idx": float(np.median(idx)),
        "mean_legal": float(rows.n_legal.mean()),
        "mean_depth": float(rows.depth.mean()),
        "max_depth": int(rows.depth.max()),
        "mean_visits": float(rows.visits.mean()),
        "games": int(np.unique(rows.game_id).size),
        "node_mix": {
            NODE_NAMES[k]: int((rows.node_type == k).sum())
            for k in sorted(set(rows.node_type.tolist()))
        },
    }
