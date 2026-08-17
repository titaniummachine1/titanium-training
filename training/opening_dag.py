#!/usr/bin/env python3
"""Opening DAG over games, one byte per move.

Replaces `opening_prefix_index`, which stored one sqlite ROW per prefix, keyed
by a sha of the JSON-encoded canonical move list. That costs a hash, a JSON
encode and an index probe for every ply of every game, and `is_known` was being
called twice per ply inside the self-play loop. It does not hold millions of
games and it does not adapt instantly.

Encoding
--------
Quoridor's whole move alphabet fits in a byte::

      0..80   pawn to cell   (row * 9 + col),  9x9
     81..144  horizontal wall at slot (row * 8 + col), 8x8
    145..208  vertical wall   at slot (row * 8 + col), 8x8

209 distinct moves, so a game is one byte per ply and a 60-ply game is 60
bytes. Values 209..255 are free; 255 is reserved as a terminator.

Structure
---------
A trie over those bytes, capped at `max_depth` plies (openings only -- past the
cap games have diverged and the DAG stops earning its keep). Nodes live in flat
numpy arrays; edges are a sorted int64 key array (`node_id * 209 + move_byte`)
searched with np.searchsorted, so a lookup is a binary search over a memory-
mapped array rather than a sqlite round trip.

Per node it carries the labels a temperature schedule actually needs:
visits, p0_wins, p1_wins, draws.

Adapting instantly
------------------
New games append to an in-memory overlay (a plain dict of edges plus python
lists of labels). Queries check the overlay first, then the mmapped base. No
flush is needed for the new lines to be visible to the process that wrote them;
`save()` folds the overlay into the base arrays on disk.
"""
from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path

import numpy as np

MOVE_ALPHABET = 209
TERMINATOR = 255

DEFAULT_DAG_DIR = Path(__file__).resolve().parent / "data" / "canonical" / "opening_dag"

_FILE_MIRROR = str.maketrans("abcdefghi", "ihgfedcba")


# ---------------------------------------------------------------------------
# move <-> byte
# ---------------------------------------------------------------------------

def encode_move(move: str) -> int:
    """Algebraic move -> 0..208. Raises ValueError on anything else."""
    if not move or len(move) < 2 or len(move) > 3:
        raise ValueError(f"bad move {move!r}")
    col = ord(move[0]) - ord("a")
    row = int(move[1]) - 1
    if len(move) == 2:
        if not (0 <= col < 9 and 0 <= row < 9):
            raise ValueError(f"pawn move off board: {move!r}")
        return row * 9 + col
    if not (0 <= col < 8 and 0 <= row < 8):
        raise ValueError(f"wall slot off board: {move!r}")
    slot = row * 8 + col
    if move[2] == "h":
        return 81 + slot
    if move[2] == "v":
        return 145 + slot
    raise ValueError(f"bad wall orientation: {move!r}")


def decode_move(byte: int) -> str:
    """0..208 -> algebraic move."""
    if not 0 <= byte < MOVE_ALPHABET:
        raise ValueError(f"byte {byte} outside move alphabet")
    if byte < 81:
        return f"{chr(ord('a') + byte % 9)}{byte // 9 + 1}"
    if byte < 145:
        slot = byte - 81
        return f"{chr(ord('a') + slot % 8)}{slot // 8 + 1}h"
    slot = byte - 145
    return f"{chr(ord('a') + slot % 8)}{slot // 8 + 1}v"


def encode_line(moves: list[str]) -> bytes:
    return bytes(encode_move(m) for m in moves)


def mirror_move(move: str) -> str:
    """Horizontal board mirror (a<->i, e fixed).

    Pawn cells mirror file f -> 8-f. WALLS DO NOT: a wall at slot c sits in the
    gap between files c and c+1, and that gap mirrors to the one between files
    7-c and 8-c, i.e. slot 7-c. `opening_prefix_index.mirror_move_alg` applies
    the pawn translation to walls too, which sends slot 0 (gap a|b) to file
    'i' -- a slot that does not exist, since slots only run a..h. Every
    canonical prefix it produced for a line containing a wall was wrong.
    """
    if len(move) == 2:
        return move[0].translate(_FILE_MIRROR) + move[1]
    col = ord(move[0]) - ord("a")
    if not 0 <= col <= 7:
        return move
    return f"{chr(ord('a') + (7 - col))}{move[1:]}"


def canonical_line(moves: list[str]) -> list[str]:
    """The smaller of the line and its mirror, so both fold to one DAG path."""
    if not moves:
        return []
    try:
        mirrored = [mirror_move(m) for m in moves]
    except Exception:
        return list(moves)
    return min(list(moves), mirrored)


# ---------------------------------------------------------------------------
# the DAG
# ---------------------------------------------------------------------------

class OpeningDag:
    """Byte-trie over opening lines with win/visit labels per node.

    Node 0 is the root (the empty line). `is_known(moves)` asks whether the
    corpus contains a game that opened with exactly those moves.
    """

    def __init__(self, path: Path = DEFAULT_DAG_DIR, *, max_depth: int = 24,
                 mirror: bool = True):
        self.path = Path(path)
        self.max_depth = int(max_depth)
        self.mirror = bool(mirror)
        self._lock = threading.Lock()

        # base (immutable, memory-mapped when it came off disk)
        self._keys = np.zeros(0, dtype=np.int64)      # node_id * 209 + move_byte, sorted
        self._child = np.zeros(0, dtype=np.int32)
        self._visits = np.zeros(1, dtype=np.uint32)
        self._p0 = np.zeros(1, dtype=np.uint32)
        self._p1 = np.zeros(1, dtype=np.uint32)
        self._draws = np.zeros(1, dtype=np.uint32)

        # overlay (mutable, wins over base)
        self._ov_edges: dict[int, int] = {}
        self._ov_visits: list[int] = []
        self._ov_p0: list[int] = []
        self._ov_p1: list[int] = []
        self._ov_draws: list[int] = []

        if self.path.is_dir():
            self._load()

    # -- persistence --------------------------------------------------------

    def _meta_path(self) -> Path:
        return self.path / "meta.json"

    def _load(self) -> None:
        meta_file = self._meta_path()
        if not meta_file.is_file():
            return
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        self.max_depth = int(meta.get("max_depth", self.max_depth))
        self.mirror = bool(meta.get("mirror", self.mirror))
        # Edges are read-only for the life of the process (a new continuation
        # creates an overlay edge, never rewrites an existing one), so they can
        # stay mmapped. LABELS are bumped by every registered game, so they are
        # loaded writable -- a mmapped read-only array silently cannot be
        # incremented, which is how the first version of this lost every visit
        # count on an already-known line.
        # NOT mmapped. A mapped file cannot be unlinked on Windows, and save()
        # finishes with `rmtree(live_dir); tmp.rename(live_dir)`. Self-play keeps
        # one OpeningDag per WORKER PROCESS, so eight workers held keys.npy and
        # child.npy mapped and the parent's rmtree raised PermissionError every
        # time -- the swap never happened, `opening_dag.tmp` was left behind, and
        # every line the batch discovered was thrown away. Measured: the live DAG
        # sat at 390,544 nodes for 14 hours while .tmp held 391,054, and
        # `tree ply7=455` never moved across four cycles.
        # These two arrays are ~4.7 MB together, so reading them into memory
        # costs ~40 MB across 8 workers. That is the whole price of the fix.
        self._keys = np.load(self.path / "keys.npy")
        self._child = np.load(self.path / "child.npy")
        self._visits = np.load(self.path / "visits.npy")
        self._p0 = np.load(self.path / "p0.npy")
        self._p1 = np.load(self.path / "p1.npy")
        self._draws = np.load(self.path / "draws.npy")

    def save(self) -> dict:
        """Fold the overlay into the base arrays and write them out.

        Writes to a sibling directory and renames, so a reader mmapping the
        live directory never sees a half-written array.
        """
        with self._lock:
            n_base = int(self._visits.shape[0])
            n_total = n_base + len(self._ov_visits)

            visits = np.empty(n_total, dtype=np.uint32)
            p0 = np.empty(n_total, dtype=np.uint32)
            p1 = np.empty(n_total, dtype=np.uint32)
            draws = np.empty(n_total, dtype=np.uint32)
            visits[:n_base] = self._visits
            p0[:n_base] = self._p0
            p1[:n_base] = self._p1
            draws[:n_base] = self._draws
            if self._ov_visits:
                visits[n_base:] = np.asarray(self._ov_visits, dtype=np.uint32)
                p0[n_base:] = np.asarray(self._ov_p0, dtype=np.uint32)
                p1[n_base:] = np.asarray(self._ov_p1, dtype=np.uint32)
                draws[n_base:] = np.asarray(self._ov_draws, dtype=np.uint32)

            if self._ov_edges:
                add_k = np.fromiter(self._ov_edges.keys(), dtype=np.int64,
                                    count=len(self._ov_edges))
                add_c = np.fromiter(self._ov_edges.values(), dtype=np.int32,
                                    count=len(self._ov_edges))
                keys = np.concatenate([np.asarray(self._keys), add_k])
                child = np.concatenate([np.asarray(self._child), add_c])
                order = np.argsort(keys, kind="stable")
                keys, child = keys[order], child[order]
            else:
                # np.asarray on a memmap returns a VIEW that keeps the mapping
                # alive, and Windows refuses to unlink a mapped file -- save()
                # then dies after writing the new arrays but before swapping
                # them in. Copy, so the mapping can actually be released.
                keys = np.array(self._keys)
                child = np.array(self._child)

            tmp = self.path.with_name(self.path.name + ".tmp")
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir(parents=True)
            np.save(tmp / "keys.npy", keys)
            np.save(tmp / "child.npy", child)
            np.save(tmp / "visits.npy", visits)
            np.save(tmp / "p0.npy", p0)
            np.save(tmp / "p1.npy", p1)
            np.save(tmp / "draws.npy", draws)
            (tmp / "meta.json").write_text(json.dumps({
                "version": 1,
                "max_depth": self.max_depth,
                "mirror": self.mirror,
                "nodes": int(n_total),
                "edges": int(keys.shape[0]),
                "alphabet": MOVE_ALPHABET,
            }, indent=2) + "\n", encoding="utf-8")

            # Drop mmaps before replacing the directory they point into.
            import gc

            self._keys = self._child = None  # type: ignore[assignment]
            self._visits = self._p0 = self._p1 = self._draws = None  # type: ignore[assignment]
            gc.collect()
            if self.path.exists():
                shutil.rmtree(self.path)
            tmp.rename(self.path)

            self._ov_edges.clear()
            self._ov_visits.clear()
            self._ov_p0.clear()
            self._ov_p1.clear()
            self._ov_draws.clear()
            self._load()
            return {"nodes": int(n_total), "edges": int(keys.shape[0])}

    # -- traversal ----------------------------------------------------------

    def _edge_key(self, node: int, byte: int) -> int:
        return node * MOVE_ALPHABET + byte

    def _child_of(self, node: int, byte: int) -> int | None:
        key = self._edge_key(node, byte)
        hit = self._ov_edges.get(key)
        if hit is not None:
            return hit
        keys = self._keys
        if keys is None or keys.shape[0] == 0:
            return None
        i = int(np.searchsorted(keys, key))
        if i < keys.shape[0] and int(keys[i]) == key:
            return int(self._child[i])
        return None

    def _walk_mirrored(self, moves: list[str]) -> tuple[int | None, bool]:
        """(node, was_mirrored). Callers that hand moves BACK to a game need the
        flag: the DAG stores the canonical line, so a continuation read out of a
        mirrored node is expressed in the mirrored frame and is not a legal move
        in the caller's actual position until it is mirrored back."""
        line = list(moves)
        mirrored = False
        if self.mirror:
            canon = canonical_line(line)
            mirrored = canon != line
            line = canon
        node = 0
        for m in line[: self.max_depth]:
            try:
                byte = encode_move(m)
            except ValueError:
                return None, mirrored
            nxt = self._child_of(node, byte)
            if nxt is None:
                return None, mirrored
            node = nxt
        return node, mirrored

    def _walk(self, moves: list[str]) -> int | None:
        """Node id for this line, or None if the corpus has never played it."""
        line = canonical_line(moves) if self.mirror else list(moves)
        node = 0
        for m in line[: self.max_depth]:
            try:
                byte = encode_move(m)
            except ValueError:
                return None
            nxt = self._child_of(node, byte)
            if nxt is None:
                return None
            node = nxt
        return node

    def _label(self, node: int) -> tuple[int, int, int, int]:
        n_base = int(self._visits.shape[0])
        if node < n_base:
            return (int(self._visits[node]), int(self._p0[node]),
                    int(self._p1[node]), int(self._draws[node]))
        i = node - n_base
        return (self._ov_visits[i], self._ov_p0[i], self._ov_p1[i], self._ov_draws[i])

    # -- public queries -----------------------------------------------------

    def is_known(self, moves: list[str]) -> bool:
        if not moves:
            return True
        return self._walk(list(moves)) is not None

    def occurrence_count(self, moves: list[str]) -> int:
        node = self._walk(list(moves))
        return self._label(node)[0] if node is not None else 0

    def children(self, moves: list[str]) -> list[dict]:
        """Continuations the corpus has played from this line, with labels.

        This is what makes a book: each entry carries how often the line was
        played and how it scored, so a caller can sample by novelty (prefer
        rare) or by balance (prefer lines that are not one-sided) instead of
        replaying the most common line forever.
        """
        node, mirrored = self._walk_mirrored(list(moves))
        if node is None:
            return []
        out: list[dict] = []
        lo = self._edge_key(node, 0)
        hi = self._edge_key(node, MOVE_ALPHABET)
        keys = self._keys
        found: list[tuple[int, int]] = []
        if keys is not None and keys.shape[0]:
            a = int(np.searchsorted(keys, lo, side="left"))
            b = int(np.searchsorted(keys, hi, side="left"))
            for i in range(a, b):
                found.append((int(keys[i]) - lo, int(self._child[i])))
        for key, cid in self._ov_edges.items():
            if lo <= key < hi:
                found.append((key - lo, cid))
        for byte, cid in found:
            visits, p0, p1, drw = self._label(cid)
            mv = decode_move(byte)
            out.append({
                "move": mirror_move(mv) if mirrored else mv,
                "visits": visits,
                "p0_wins": p0,
                "p1_wins": p1,
                "draws": drw,
            })
        out.sort(key=lambda d: (-d["visits"], d["move"]))
        return out

    def book_move(self, moves: list[str], rng, *, novelty_alpha: float = 0.5,
                  min_visits: int = 1) -> str | None:
        """Sample a continuation, biased toward the lines we have played LEAST.

        Weight is `1 / (visits + 1) ** novelty_alpha`. Sampling proportional to
        visits would be the wrong direction: this corpus is already 67% `e2` at
        the root and 93% `e8` after it, and playing the book by popularity would
        deepen exactly that. Inverse weighting spends the book plies widening
        the base of the tree instead.

        Returns None when the line has no recorded continuation, which is the
        signal to hand the move back to the engine.

        No filtering on win rate happens here. The root's `a7h` child is 98.6%
        P0 over 11,911 games -- a contaminated source, not an opening -- but
        dropping it silently inside a sampler would hide the contamination
        rather than fix it.
        """
        kids = [c for c in self.children(moves) if c["visits"] >= min_visits]
        if not kids:
            return None
        weights = [1.0 / (c["visits"] + 1.0) ** novelty_alpha for c in kids]
        total = sum(weights)
        if total <= 0:
            return None
        pick = rng.random() * total
        acc = 0.0
        for c, w in zip(kids, weights):
            acc += w
            if pick <= acc:
                return c["move"]
        return kids[-1]["move"]

    def total_nodes(self) -> int:
        return int(self._visits.shape[0]) + len(self._ov_visits)

    # -- mutation -----------------------------------------------------------

    def register_game(self, moves: list[str], outcome_p0: int, *,
                      source: str | None = None) -> int:
        """Add a game. Returns how many nodes were newly created.

        `source` is accepted so this is a drop-in for OpeningPrefixIndex's
        signature; the DAG does not store it, because a per-node source string
        is what made the sqlite index heavy and nothing reads it.
        """
        del source
        if not moves:
            return 0
        line = canonical_line(moves) if self.mirror else list(moves)
        p0_w = 1 if outcome_p0 > 0 else 0
        p1_w = 1 if outcome_p0 < 0 else 0
        drw = 1 if outcome_p0 == 0 else 0
        created = 0
        with self._lock:
            n_base = int(self._visits.shape[0])
            node = 0
            for m in line[: self.max_depth]:
                try:
                    byte = encode_move(m)
                except ValueError:
                    break
                nxt = self._child_of(node, byte)
                if nxt is None:
                    nxt = n_base + len(self._ov_visits)
                    self._ov_visits.append(0)
                    self._ov_p0.append(0)
                    self._ov_p1.append(0)
                    self._ov_draws.append(0)
                    self._ov_edges[self._edge_key(node, byte)] = nxt
                    created += 1
                node = nxt
                i = node - n_base
                if i >= 0:
                    self._ov_visits[i] += 1
                    self._ov_p0[i] += p0_w
                    self._ov_p1[i] += p1_w
                    self._ov_draws[i] += drw
                else:
                    self._visits[node] += 1
                    self._p0[node] += p0_w
                    self._p1[node] += p1_w
                    self._draws[node] += drw
        return created

    def close(self) -> None:
        self._keys = self._child = None  # type: ignore[assignment]
        self._visits = self._p0 = self._p1 = self._draws = None  # type: ignore[assignment]


# Games whose OPENING was drawn at random rather than chosen by search. Their
# lines are not positions the game produces, so they must not shape a book --
# and because the book samples toward rare lines, leaving them in makes them
# the MOST likely to be played. Their later plies are real search and stay in
# the training corpus; only their openings are disqualified here.
SYNTHETIC_OPENING_SOURCES = ("overnight_selfplay", "overnight_mixed")


def build_from_games_db(dag_path: Path = DEFAULT_DAG_DIR, *,
                        max_depth: int = 24,
                        exclude_sources: tuple[str, ...] = SYNTHETIC_OPENING_SOURCES,
                        log_every: int = 20_000) -> dict:
    """(Re)build the DAG from canonical games.db in one streaming pass."""
    import sqlite3
    from db_import import GAMES_DB_PATH

    # A rebuild starts EMPTY. Constructing over an existing directory loads it
    # and registers every game again on top, which silently doubles every visit
    # count and keeps games the new exclusion list was meant to drop.
    if Path(dag_path).exists():
        shutil.rmtree(dag_path)

    dag = OpeningDag(dag_path, max_depth=max_depth)
    conn = sqlite3.connect(f"file:{GAMES_DB_PATH}?mode=ro", uri=True)
    outcomes: dict[str, int] = {}
    skipped = 0
    for gid, out, src in conn.execute("SELECT game_id, outcome_p0, source FROM games"):
        if src in exclude_sources:
            skipped += 1
            continue
        outcomes[gid] = int(out or 0)

    processed = 0
    cur_id: str | None = None
    cur: list[str] = []
    for gid, _mn, mv in conn.execute(
        f"SELECT game_id, move_num, move_alg FROM game_moves "
        f"WHERE move_num < {int(max_depth)} ORDER BY game_id, move_num"
    ):
        if gid != cur_id:
            if cur_id is not None and cur and cur_id in outcomes:
                dag.register_game(cur, outcomes[cur_id])
                processed += 1
                if log_every and processed % log_every == 0:
                    print(f"  dag: {processed:,} games, {dag.total_nodes():,} nodes",
                          flush=True)
            cur_id, cur = gid, []
        cur.append(mv)
    if cur_id is not None and cur and cur_id in outcomes:
        dag.register_game(cur, outcomes[cur_id])
        processed += 1
    conn.close()

    stats = dag.save()
    stats["games"] = processed
    stats["games_excluded"] = skipped
    stats["excluded_sources"] = list(exclude_sources)
    return stats


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--path", type=Path, default=DEFAULT_DAG_DIR)
    ap.add_argument("--max-depth", type=int, default=24)
    ap.add_argument("--show", nargs="*", default=None,
                    help="print the book continuations after these moves")
    args = ap.parse_args()

    if args.rebuild:
        stats = build_from_games_db(args.path, max_depth=args.max_depth)
        print(f"built {args.path}: {stats}")
        return 0

    dag = OpeningDag(args.path, max_depth=args.max_depth)
    line = list(args.show or [])
    print(f"nodes={dag.total_nodes():,}  line={' '.join(line) or '(root)'}  "
          f"known={dag.is_known(line)}  visits={dag.occurrence_count(line):,}")
    for c in dag.children(line)[:20]:
        print(f"  {c['move']:>4}  visits={c['visits']:>8,}  "
              f"p0={c['p0_wins']:>7,}  p1={c['p1_wins']:>7,}  d={c['draws']:>6,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
