#!/usr/bin/env python3
"""Parallel engine-vs-engine match (pool-style workers, sudden-death clocks).

Plays A vs B with warm ``titanium session`` processes, mirrored opening pairs,
and a per-side game clock (default 60s). Games run until a win (high ply cap
only as a safety net). Multiple worker threads each own one warm session pair
and pull game indices from a shared queue — same model as local_game_pool /
oracle supervisor, but for binary engine flags (e.g. titanium-v17 vs v16).

Shard across machines with --shard-count / --shard-offset / --shard-span so
4 local + 13 oracle workers can split 200 games without overlap.

Stop gracefully: create the stop file (or Ctrl+C). In-flight games finish;
no new games start; status.json records final totals.

Usage (local, 17 workers, 200 games):
  set TITANIUM_ENGINE_BIN=tools\\binary_match\\bin\\titanium_v17.exe
  python tools/binary_match/parallel_engine_match.py \\
      --engine-a titanium-v17 --engine-b titanium-v16 \\
      --games 200 --clock-sec 60 --workers 17

Shard 0 of 17 (local slot 0 only, 1 worker):
  python tools/binary_match/parallel_engine_match.py ... --shard-count 17 \\
      --shard-offset 0 --shard-span 1 --workers 1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Queue
from typing import Any

_REPO = Path(os.environ.get("TITANIUM_GAME_FACTORY_ROOT", Path(__file__).resolve().parents[2]))
_TRAINING = _REPO / "training"
if str(_TRAINING) not in sys.path:
    sys.path.insert(0, str(_TRAINING))

from engine_session import EngineSession  # noqa: E402
import proc_mem  # noqa: E402


def check_winner(moves: list[str]) -> int | None:
    """Return the winning side after the latest pawn move, if any."""
    if not moves:
        return None
    last = moves[-1]
    if last[-1] in ("h", "v"):
        return None
    row = last[-1]
    mover = (len(moves) - 1) % 2
    if mover == 0 and row == "9":
        return 0
    if mover == 1 and row == "1":
        return 1
    return None

DEFAULT_OUT = Path(__file__).resolve().parent / "runs" / "v17_vs_v16"
DEFAULT_STOP = Path(__file__).resolve().parent / "match_v17_vs_v16.stop"
VALID_TERMINATIONS = frozenset({"goal", "time", "ply_cap"})
# A move that overruns the budget the engine set for ITSELF is not thinking, it
# is a stalled process -- almost always this machine being busy with something
# else. Measured on 4,545 real moves: mean hard overshoot was 850ms UNDER
# budget and the worst case was 34ms over, while observed stalls ran 20,000ms+
# over. Any threshold in between separates them cleanly; 2s is ~60x the worst
# legitimate overshoot.
#
# This matters because a stall is otherwise billed as thinking time, the clock
# hits zero, and the side flags. A gate then reports "this engine is weaker"
# when what happened is "this machine was busy" -- which is exactly how one
# 148-game run was misread as -55 Elo.
STALL_GRACE_MS = 2000.0
FATAL_TERMINATIONS = frozenset({"engine_dead", "sync_failed", "no_move", "engine_crash"})
MAX_INVALID_ATTEMPTS_PER_GAME = 3
_STATUS_WRITE_LOCK = threading.Lock()


@dataclass(frozen=True)
class MatchConfig:
    engine_a: str
    engine_b: str
    games: int
    clock_sec: float
    open_plies: int
    min_open_plies: int
    book_cap_plies: int
    max_plies: int
    seed: int
    engine_threads: int
    shard_count: int
    shard_offset: int
    shard_span: int
    workers: int
    out_dir: Path
    stop_file: Path
    weights: Path | None
    weights_a: Path | None
    weights_b: Path | None
    engine_bin_a: Path | None
    engine_bin_b: Path | None
    resume_from: tuple[Path, ...]
    opening_book: Path | None
    no_early_elimination: bool = False
    tm_sched_a: bool = False
    tm_sched_b: bool = False
    pondering_a: bool = False
    pondering_b: bool = False
    # Per-side environment overrides, e.g. {"TITANIUM_CAT_LMR_CEILING": "500"}.
    # One binary, one setting flipped: the cleanest possible A/B.
    env_a: dict = field(default_factory=dict)
    env_b: dict = field(default_factory=dict)
    # Which side gets fresh processes each game: "both", "none", "a" or "b".
    # Engines retain their transposition table and history for as long as the
    # process lives, so this decides whether games are independent samples.
    respawn: str = "both"
    increment_sec: float = 0.0
    # When set, every ply uses `go FIXED` (seconds). Clock losses are disabled;
    # games end by goal or max_plies. Use for fixed-movetime SPRT gates.
    fixed_movetime_sec: float | None = None
    # When set, every ply uses `go nodes FIXED`. This is deterministic across
    # machines and is preferred for evaluator A/B gates.
    fixed_nodes: int | None = None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def wilson_lower(successes: float, n: int, z: float = 1.96) -> float:
    if n <= 0:
        return 0.0
    p = successes / n
    z2 = z * z
    denom = 1 + z2 / n
    center = p + z2 / (2 * n)
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4 * n)) / n)
    return (center - margin) / denom


def shard_owns_game(cfg: MatchConfig, game_idx: int) -> bool:
    slot = game_idx % cfg.shard_count
    return cfg.shard_offset <= slot < cfg.shard_offset + cfg.shard_span


def games_for_shard(cfg: MatchConfig) -> list[int]:
    return [i for i in range(cfg.games) if shard_owns_game(cfg, i)]


def early_elimination_enabled(cfg: MatchConfig) -> bool:
    """Only the process owning every game can infer the global match score."""
    return not cfg.no_early_elimination and len(games_for_shard(cfg)) == cfg.games


_FALLBACK_OPENINGS = (
    ("e2", "e8", "e3", "e7", "e4", "e6"),
    ("e2", "e8", "e3", "e7", "e4", "d4v"),
    ("e2", "e8", "e3", "e7", "e4", "e6", "a3h", "d4v"),
    ("e2", "e8", "e3", "e7", "e4", "e6", "d3h", "c6h", "e6v"),
)


def _read_dag(path: Path, cap: int) -> tuple[tuple[str, ...], ...]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(doc.get("lines"), list):
        return tuple(
            tuple(str(move) for move in row.get("moves", ())[:cap])
            for row in doc["lines"]
            if isinstance(row, dict) and row.get("moves")
        )
    rows = doc["nodesByPly"]
    lines = []
    for depth in range(7, cap + 1):
        for row in rows.get(str(depth), []) or []:
            prefix = tuple(str(m) for m in row.get("prefix", ()))
            if prefix:
                lines.append(prefix[:cap])
    return tuple(lines)


def _load_opening_book(
    cap: int, extra_path: Path | None = None
) -> tuple[tuple[tuple[str, ...], ...], tuple[str, ...]]:
    """Load Claustrophobia roots, then legal deeper DAG prefixes and extras."""
    # Default to the 39 six-ply lines the arena actually plays. This used to
    # fall back to human_openings.jsonl (541 lines), so any launcher that did
    # not set the env silently tested a different position distribution than
    # every canonical gate -- which is exactly what happened to the DFPN runs,
    # making them incomparable to everything else.
    human_path = Path(os.environ.get(
        "TITANIUM_CLAUSTRO_OPENINGS",
        Path(__file__).resolve().parent / "arena_openings_6ply.jsonl",
    ))
    human: set[tuple[str, ...]] = set()
    sources: list[str] = []
    try:
        with human_path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                moves = tuple(str(m) for m in row.get("moves", ())[:cap])
                if moves:
                    human.add(moves)
        if human:
            sources.append(f"claustrophobia:{human_path}")
    except (OSError, json.JSONDecodeError, TypeError):
        pass

    # No DAG expansion by default: merging deeper prefixes that share a 6-ply
    # root reintroduces 7-12 ply openings the arena never plays. Point at a path
    # that does not exist, as launch_gate.ps1 does deliberately.
    configured_dag = os.environ.get("TITANIUM_OPENING_BOOK")
    dag_path = Path(configured_dag) if configured_dag else (
        Path(__file__).resolve().parent / "_no_dag_expansion.json"
    )
    lines = set(human)
    roots = {line[:6] for line in human if len(line) >= 6}
    try:
        dag_lines = _read_dag(dag_path, cap)
        if roots:
            lines.update(line for line in dag_lines if line[:6] in roots)
            if any(line[:6] in roots for line in dag_lines):
                sources.append(f"claustrophobia-extended:{dag_path}")
        elif not human:
            lines.update(dag_lines)
            if dag_lines:
                sources.append(f"fallback-dag:{dag_path}")
    except (OSError, KeyError, json.JSONDecodeError, TypeError):
        pass

    if extra_path is not None and extra_path != dag_path:
        try:
            lines.update(_read_dag(extra_path, cap))
            sources.append(f"extra:{extra_path}")
        except (OSError, KeyError, json.JSONDecodeError, TypeError):
            pass
    if not lines:
        lines.update(line[:cap] for line in _FALLBACK_OPENINGS)
        sources.append("hardcoded-fallback")
    book = tuple(sorted(line for line in lines if 1 <= len(line) <= cap))
    return book, tuple(sources)


def preassign_openings(
    book: tuple[tuple[str, ...], ...],
    pair_count: int,
    seed: int,
    min_open_plies: int = 2,
    open_plies: int = 8,
    book_cap_plies: int = 12,
) -> tuple[dict[int, list[str]], tuple[int, ...]]:
    """Assign each pair deterministically, returning openings and line indexes."""
    if not book:
        raise ValueError("opening book is empty")
    indices = list(range(len(book)))
    random.Random(seed ^ 0xC1A05).shuffle(indices)
    assignments: dict[int, list[str]] = {}
    chosen_indices: list[int] = []
    for pair_idx in range(pair_count):
        pair_rng = random.Random((seed ^ (pair_idx * 0x9E3779B1)) & 0xFFFFFFFF)
        unused = len(indices) - pair_idx
        if unused > 1:
            line_idx = indices[pair_idx]
        else:
            line_idx = pair_rng.choice(range(len(book)))
        line = book[line_idx]
        high = min(open_plies, book_cap_plies, len(line))
        if min_open_plies > high:
            raise ValueError("opening policy cannot select a depth")
        center = max(float(min_open_plies), high - 1.0)
        depth = high
        for _ in range(32):
            candidate = int(round(pair_rng.gauss(center, 1.25)))
            if min_open_plies <= candidate <= high:
                depth = candidate
                break
        assignments[pair_idx] = list(line[:depth])
        chosen_indices.append(line_idx)
    return assignments, tuple(chosen_indices)


def play_clock_game(
    sess_a: EngineSession,
    sess_b: EngineSession,
    *,
    cfg: MatchConfig,
    opening: list[str],
    a_is_p0: bool,
    on_update: Any | None = None,
) -> tuple[str, int, dict[str, float], str, list[str], list[dict[str, Any]]]:
    """Play one game with a hard per-side deadline.

    Position synchronization is intentionally free: sessions are warm and the
    website clock likewise starts only when the search begins.  The search
    result itself must arrive before the remaining game clock expires.

    Returns winner, plies, clocks, termination, full move list (incl. opening),
    and per-engine-ply telemetry (nodes / think time) for regression spotting.
    """
    moves = list(opening)
    ply_log: list[dict[str, Any]] = []
    clock_ms = {"A": cfg.clock_sec * 1000.0, "B": cfg.clock_sec * 1000.0}
    if on_update is not None:
        on_update(list(moves), dict(clock_ms), list(ply_log))

    for ply in range(len(moves), cfg.max_plies):
        winner = check_winner(moves)
        if winner is not None:
            if winner == 0:
                tag = "A" if a_is_p0 else "B"
            else:
                tag = "B" if a_is_p0 else "A"
            return tag, len(moves), {k: v / 1000.0 for k, v in clock_ms.items()}, "goal", moves, ply_log

        is_p0_turn = (ply % 2) == 0
        side_a = is_p0_turn == a_is_p0
        sess = sess_a if side_a else sess_b
        tag = "A" if side_a else "B"

        if cfg.fixed_movetime_sec is None and cfg.fixed_nodes is None and clock_ms[tag] <= 0.0:
            return (
                "B" if side_a else "A",
                len(moves),
                {k: v / 1000.0 for k, v in clock_ms.items()},
                "time",
                moves,
                ply_log,
            )
        if not sess.alive():
            return (
                "draw",
                len(moves),
                {k: v / 1000.0 for k, v in clock_ms.items()},
                "engine_dead",
                moves,
                ply_log,
            )
        if not sess.sync(moves):
            return (
                "draw",
                len(moves),
                {k: v / 1000.0 for k, v in clock_ms.items()},
                "sync_failed",
                moves,
                ply_log,
            )

        remaining_ms = clock_ms[tag]
        use_tm = cfg.tm_sched_a if side_a else cfg.tm_sched_b
        mem_before = proc_mem.sample(sess.pid)
        t0 = time.perf_counter()
        if cfg.fixed_nodes is not None:
            detailed = sess.go_nodes_detailed(cfg.fixed_nodes)
        elif cfg.fixed_movetime_sec is not None:
            detailed = sess.go_detailed(cfg.fixed_movetime_sec)
        elif use_tm:
            detailed = sess.go_remaining_detailed(
                remaining_ms / 1000.0,
                cfg.increment_sec,
            )
        else:
            move_sec = max(0.001, remaining_ms / 1000.0 / 20.0)
            detailed = sess.go_detailed(move_sec)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        mem_after = proc_mem.sample(sess.pid)
        if cfg.fixed_movetime_sec is None and cfg.fixed_nodes is None:
            clock_ms[tag] = max(
                0.0,
                remaining_ms - elapsed_ms + cfg.increment_sec * 1000.0,
            )
        mv = detailed.get("bestmove")
        info = detailed.get("info") if isinstance(detailed.get("info"), dict) else {}

        # Stall check. Prefer the engine's own plan for this move; fall back to
        # the whole remaining clock, which no legitimate move can ever exceed.
        planned_ms = info.get("allocatedHardMs")
        if not isinstance(planned_ms, (int, float)) or planned_ms <= 0:
            planned_ms = remaining_ms
        # A dead process is a crash, not a stall. Distinguishing them matters:
        # a stall is the machine's fault and the game is simply replayed, a
        # crash is the engine's fault and we want the panic text.
        exit_code = sess.exit_code
        if exit_code is not None or (
            cfg.fixed_nodes is None and elapsed_ms > planned_ms + STALL_GRACE_MS
        ):
            crashed = exit_code is not None
            err_tail = sess.stderr_tail() if crashed else []
            if crashed:
                sep = "\n    "
                body = sep.join(err_tail[-12:] or ["<no stderr captured>"])
                print(
                    f"  ENGINE CRASH side={tag} ply={ply} exit={exit_code}{sep}{body}",
                    flush=True,
                )
            ply_log.append({
                "ply": ply,
                "side": tag,
                "move": mv,
                "think_ms": round(elapsed_ms, 3),
                "planned_ms": round(float(planned_ms), 3),
                "overrun_ms": round(elapsed_ms - float(planned_ms), 3),
                "clock_ms_before": round(remaining_ms, 3),
                "rss_mb": mem_after.get("rss_mb"),
                "commit_mb": mem_after.get("commit_mb"),
                "page_faults": (
                    mem_after.get("page_faults", 0) - mem_before.get("page_faults", 0)
                    if mem_before.get("page_faults") is not None
                    and mem_after.get("page_faults") is not None
                    else None
                ),
                "commit_delta_mb": (
                    round(mem_after["commit_mb"] - mem_before["commit_mb"], 1)
                    if mem_before.get("commit_mb") is not None
                    and mem_after.get("commit_mb") is not None
                    else None
                ),
                "sys_free_mb": proc_mem.sys_free_mb(),
                "stall": True,
                "crashed": crashed,
                "exit_code": exit_code,
                "stderr_tail": err_tail,
            })
            return (
                "draw",
                len(moves),
                {k: v / 1000.0 for k, v in clock_ms.items()},
                "engine_crash" if crashed else "engine_stall",
                moves,
                ply_log,
            )

        ply_entry: dict[str, Any] = {
            "ply": ply,
            "side": tag,
            "move": mv,
            "think_ms": round(elapsed_ms, 3),
            "clock_ms_before": round(remaining_ms, 3),
            "clock_ms_after": round(clock_ms[tag], 3),
            "nodes": info.get("nodes"),
            "elapsed_ms_engine": info.get("elapsedMs"),
            "depth": info.get("searchDepth"),
            "score": info.get("rootScore"),
            "score_text": info.get("rootScoreText"),
            "white_dist": info.get("whiteDist"),
            "black_dist": info.get("blackDist"),
            "nps": info.get("nps"),
            "qbr_lmr_reductions": info.get("qbrLmrReductions"),
            "qbr_lmr_researches": info.get("qbrLmrResearches"),
            "qbr_lmr_reduced_fail_high": info.get("qbrLmrReducedFailHigh"),
            "stopped_by": info.get("stoppedBy"),
            "allocated_hard_ms": info.get("allocatedHardMs"),
            "rss_mb": mem_after.get("rss_mb"),
            "commit_mb": mem_after.get("commit_mb"),
            "peak_rss_mb": mem_after.get("peak_rss_mb"),
            # Per-move fault delta. Search itself faults very little once warm;
            # a spike here means the move was waiting on the pagefile.
            "page_faults": (
                mem_after.get("page_faults", 0) - mem_before.get("page_faults", 0)
                if mem_before.get("page_faults") is not None
                and mem_after.get("page_faults") is not None
                else None
            ),
            "commit_delta_mb": (
                round(mem_after["commit_mb"] - mem_before["commit_mb"], 1)
                if mem_before.get("commit_mb") is not None
                and mem_after.get("commit_mb") is not None
                else None
            ),
            "sys_free_mb": proc_mem.sys_free_mb(),
            "planned_ms": planned_ms,
            "overrun_ms": round(elapsed_ms - float(planned_ms), 3),
            "allocated_soft_ms": info.get("allocatedSoftMs"),
            "searchable_ms": info.get("searchableMs"),
            "gate_reserve_ms": info.get("gateReserveMs"),
            "hard_overshoot_ms": info.get("hardOvershootMs"),
            "soft_overshoot_ms": info.get("softOvershootMs"),
            "last_iter_ms": info.get("lastIterMs"),
            "prev_iter_ms": info.get("prevIterMs"),
            "best_move_changes": info.get("bestMoveChanges"),
            # Ranked root moves with scores, as the search ordered them. The
            # label a move-ordering policy needs: every earlier run logged only
            # the move finally played, which teaches a choice but not a
            # distribution over legal moves.
            "root_moves": info.get("rootMoves"),
            "partial_iter_used": info.get("partialIterUsed"),
            "soft_fraction_bp": info.get("softFractionBp"),
            "tm_sched": use_tm,
            "sched_move_ms": info.get("schedMoveMs"),
            "sched_remaining_ms": info.get("schedRemainingMs"),
            "sched_safety_ms": info.get("schedSafetyMs"),
            "sched_spendable_ms": info.get("schedSpendableMs"),
            "sched_reserve_own_moves": info.get("schedReserveOwnMoves"),
            "sched_geom_ply_lb": info.get("schedGeomPlyLb"),
            "sched_ply": info.get("schedPly"),
            # Pondering telemetry (cumulative since last think ended).
            "ponder_nodes": info.get("ponderNodes"),
            "ponder_chunks": info.get("ponderChunks"),
            "ponder_ms": info.get("ponderMs"),
            # Game-state telemetry for time-management analysis.
            "walls_p0": info.get("wallsP0"),
            "walls_p1": info.get("wallsP1"),
            "pawn_p0": info.get("pawnP0"),
            "pawn_p1": info.get("pawnP1"),
            "turn": info.get("turn"),
            "hist_len": info.get("histLen"),
            "dist_p0": info.get("distP0"),
            "dist_p1": info.get("distP1"),
            "ja_dist_p0": info.get("jaDistP0"),
            "ja_dist_p1": info.get("jaDistP1"),
            "min_remaining_plies": info.get("minRemainingPlies"),
            "wall_diff_side": info.get("wallDiffSide"),
        }
        elapsed = info.get("elapsedMs") or ply_entry.get("elapsed_ms_engine")
        nodes = info.get("nodes")
        if nodes is not None and elapsed:
            ply_entry["nps"] = int(float(nodes) * 1000.0 / max(float(elapsed), 1.0))
        # Keep last finished iterative-deepening step when present (nodes@depth).
        depth_log = info.get("depthLog")
        if isinstance(depth_log, list) and depth_log:
            last = depth_log[-1]
            if isinstance(last, dict):
                ply_entry["id_depth"] = last.get("depth")
                ply_entry["id_nodes"] = last.get("nodes")
                ply_entry["id_elapsed_ms"] = last.get("elapsedMs")
                ply_entry["id_marginal_nodes"] = last.get("marginalNodes")
        ply_log.append(ply_entry)

        if elapsed_ms > remaining_ms:
            return (
                "B" if side_a else "A",
                len(moves),
                {k: v / 1000.0 for k, v in clock_ms.items()},
                "time",
                moves,
                ply_log,
            )
        if not mv:
            return (
                "draw",
                len(moves),
                {k: v / 1000.0 for k, v in clock_ms.items()},
                "no_move",
                moves,
                ply_log,
            )
        moves.append(mv)
        if on_update is not None:
            on_update(list(moves), dict(clock_ms), list(ply_log))

    return (
        "draw",
        len(moves),
        {k: v / 1000.0 for k, v in clock_ms.items()},
        "ply_cap",
        moves,
        ply_log,
    )


class MatchState:
    def __init__(self, cfg: MatchConfig, resumed_rows: dict[int, dict[str, Any]] | None = None):
        self.cfg = cfg
        self.early_elimination_enabled = early_elimination_enabled(cfg)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        resumed = list((resumed_rows or {}).values())
        self.a_wins = sum(row.get("winner") == "A" for row in resumed)
        self.b_wins = sum(row.get("winner") == "B" for row in resumed)
        self.draws = sum(row.get("winner") not in ("A", "B") for row in resumed)
        self.completed = len(resumed)
        self.resumed = len(resumed)
        self.errors = 0
        self.invalid_attempts: dict[int, int] = {}
        self.early_stop_reason: str | None = None
        self.active_games: dict[int, dict[str, Any]] = {}
        self.started_at = utc_now()

    def update_active(
        self,
        game_idx: int,
        pair_idx: int,
        a_is_p0: bool,
        moves: list[str],
        clocks: dict[str, float],
        ply_log: list[dict[str, Any]],
    ) -> None:
        with self.lock:
            self.active_games[game_idx] = {
                "game_idx": game_idx,
                "pair_idx": pair_idx,
                "a_is_p0": a_is_p0,
                "moves": moves,
                "clocks": {k: v / 1000.0 for k, v in clocks.items()},
                "ply_log": ply_log[-8:],
                "updated_at": utc_now(),
            }

    def clear_active(self, game_idx: int) -> None:
        with self.lock:
            self.active_games.pop(game_idx, None)

    def record_invalid(self, game_idx: int) -> int:
        with self.lock:
            self.errors += 1
            attempts = self.invalid_attempts.get(game_idx, 0) + 1
            self.invalid_attempts[game_idx] = attempts
            if attempts >= MAX_INVALID_ATTEMPTS_PER_GAME:
                self.early_stop_reason = (
                    f"game {game_idx} failed {attempts} times without a valid termination"
                )
                self.stop.set()
            return attempts

    def claim_game(self) -> bool:
        """Claim a queued game unless a stop was already requested."""
        with self.lock:
            return not self.stop.is_set()

    def record(self, winner: str) -> str | None:
        with self.lock:
            if winner == "A":
                self.a_wins += 1
            elif winner == "B":
                self.b_wins += 1
            else:
                self.draws += 1
            self.completed += 1
            remaining = len(games_for_shard(self.cfg)) - self.completed
            max_possible_score = (
                self.a_wins + 0.5 * self.draws + remaining
            ) / (self.completed + remaining)
            if self.early_elimination_enabled and max_possible_score <= 0.5:
                self.early_stop_reason = (
                    "candidate A maximum possible final score "
                    f"{max_possible_score:.4f} <= 0.5000"
                )
                self.stop.set()
                return self.early_stop_reason
        return None

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            n = self.completed
            score = (self.a_wins + 0.5 * self.draws) / n if n else 0.0
            snapshot = {
                "running": not self.stop.is_set(),
                "target_games": self.cfg.games,
                "shard_games": len(games_for_shard(self.cfg)),
                "completed_games": n,
                "resumed_games": self.resumed,
                "a_wins": self.a_wins,
                "b_wins": self.b_wins,
                "draws": self.draws,
                "score_a": round(score, 4),
                "wilson_lb_a": round(wilson_lower(self.a_wins + 0.5 * self.draws, n), 4) if n else 0.0,
                "errors": self.errors,
                "engine_a": self.cfg.engine_a,
                "engine_b": self.cfg.engine_b,
                # engine_a/engine_b are the module label and are identical on
                # both sides in an A/B gate, so they cannot identify which build
                # is playing. The binary name is what actually distinguishes the
                # adversaries; without it the board claimed "v17 vs v17".
                "engine_bin_a": (self.cfg.engine_bin_a.name
                                 if self.cfg.engine_bin_a else "default build"),
                "engine_bin_b": (self.cfg.engine_bin_b.name
                                 if self.cfg.engine_bin_b else "default build"),
                "ponder_a": self.cfg.pondering_a,
                "ponder_b": self.cfg.pondering_b,
                "respawn": self.cfg.respawn,
                "run_name": self.cfg.out_dir.name,
                "clock_sec": self.cfg.clock_sec,
                "increment_sec": self.cfg.increment_sec,
                "fixed_movetime_sec": self.cfg.fixed_movetime_sec,
                "fixed_nodes": self.cfg.fixed_nodes,
                "workers": self.cfg.workers,
                "shard": {
                    "count": self.cfg.shard_count,
                    "offset": self.cfg.shard_offset,
                    "span": self.cfg.shard_span,
                },
                "started_at": self.started_at,
                "updated_at": utc_now(),
                "active_games": list(self.active_games.values()),
            }
            if self.early_stop_reason is not None:
                snapshot["early_stop_reason"] = self.early_stop_reason
            return snapshot


def write_status(cfg: MatchConfig, state: MatchState) -> None:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.out_dir / "status.json"
    # Build the snapshot before taking the lock so worker (state.lock -> status)
    # and main thread (state.lock -> status) use the same order and cannot deadlock.
    snapshot = json.dumps(state.snapshot(), indent=2)
    # Every worker may publish status concurrently. A shared `status.tmp`
    # races on Windows (`replace` can see another thread's open/moved file).
    with _STATUS_WRITE_LOCK:
        tmp = path.with_name(f"status.{threading.get_ident()}.tmp")
        tmp.write_text(snapshot, encoding="utf-8")
        for attempt in range(5):
            try:
                tmp.replace(path)
                return
            except PermissionError:
                if attempt == 4:
                    # Status is advisory; do not abort the whole gate for a
                    # transient Windows rename race.
                    print(f"warning: could not write status {path}: PermissionError", flush=True)
                    return
                time.sleep(0.01 * (attempt + 1))


def append_jsonl(cfg: MatchConfig, row: dict[str, Any]) -> None:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.out_dir / f"results_shard_{cfg.shard_offset}_{cfg.shard_span}.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def append_invalid_attempt(cfg: MatchConfig, row: dict[str, Any]) -> None:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.out_dir / f"invalid_attempts_shard_{cfg.shard_offset}_{cfg.shard_span}.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def valid_result_row(row: dict[str, Any]) -> bool:
    return row.get("termination") in VALID_TERMINATIONS


def result_path(cfg: MatchConfig) -> Path:
    return cfg.out_dir / f"results_shard_{cfg.shard_offset}_{cfg.shard_span}.jsonl"


def load_resume_rows(cfg: MatchConfig) -> dict[int, dict[str, Any]]:
    """Load, de-duplicate, and repartition prior rows for this shard span.

    Resume inputs may contain results from a different shard layout. Stable
    global ``game_idx`` values let the established 0..16 layout retain those
    games without replaying or double-counting them.
    """
    rows: dict[int, dict[str, Any]] = {}
    sources = list(cfg.resume_from)
    own_path = result_path(cfg)
    if own_path.is_file() and own_path not in sources:
        sources.append(own_path)
    for source in sources:
        if not source.is_file():
            raise FileNotFoundError(f"resume results not found: {source}")
        for line_no, line in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                game_idx = int(row["game_idx"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid resume row {source}:{line_no}: {exc}") from exc
            if not 0 <= game_idx < cfg.games or not shard_owns_game(cfg, game_idx):
                continue
            if not valid_result_row(row):
                continue
            previous = rows.get(game_idx)
            if previous is not None and previous != row:
                raise ValueError(f"conflicting resume rows for game_idx={game_idx}")
            rows[game_idx] = row

    if rows:
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        own_path.write_text(
            "".join(json.dumps(rows[idx], separators=(",", ":")) + "\n" for idx in sorted(rows)),
            encoding="utf-8",
        )
    return rows


def worker_loop(
    worker_id: int,
    cfg: MatchConfig,
    state: MatchState,
    work: Queue[int],
    openings_cache: dict[int, list[str]],
    openings_lock: threading.Lock,
) -> None:
    weights_a = cfg.weights_a if cfg.weights_a is not None else cfg.weights
    weights_b = cfg.weights_b if cfg.weights_b is not None else cfg.weights

    def spawn_engine_a() -> EngineSession:
        return EngineSession(
            cfg.engine_a,
            weights_a,
            threads=cfg.engine_threads,
            engine_bin=cfg.engine_bin_a,
            pondering=cfg.pondering_a,
            extra_env=cfg.env_a,
        )

    def spawn_engine_b() -> EngineSession:
        return EngineSession(
            cfg.engine_b,
            weights_b,
            threads=cfg.engine_threads,
            engine_bin=cfg.engine_bin_b,
            pondering=cfg.pondering_b,
            extra_env=cfg.env_b,
        )

    def spawn_engines() -> tuple[EngineSession, EngineSession]:
        """Fresh processes for one game.

        Engines used to be created once per worker and reused for every game it
        played. Nothing is cleared between games: `position` does not reset the
        transposition table (entries are hash-keyed, so stale ones simply never
        match), `reset` only replaces the position, and history/correction
        tables are aged rather than cleared. With a 39-opening book that repeats,
        later games were being searched with knowledge cached from earlier ones,
        which makes the games non-independent and inflates the spread a gate has
        to see through. Killing the processes is the only way to be certain
        nothing survives.
        """
        return (
            EngineSession(
                cfg.engine_a,
                weights_a,
                threads=cfg.engine_threads,
                engine_bin=cfg.engine_bin_a,
                pondering=cfg.pondering_a,
                extra_env=cfg.env_a,
            ),
            EngineSession(
                cfg.engine_b,
                weights_b,
                threads=cfg.engine_threads,
                engine_bin=cfg.engine_bin_b,
                pondering=cfg.pondering_b,
                extra_env=cfg.env_b,
            ),
        )

    sess_a, sess_b = spawn_engines()
    try:
        while not state.stop.is_set():
            try:
                game_idx = work.get(timeout=0.5)
            except Empty:
                if state.stop.is_set():
                    break
                if cfg.stop_file.is_file():
                    state.stop.set()
                continue
            if not state.claim_game():
                work.task_done()
                break
            game_committed = False
            try:
                if cfg.respawn == "reset":
                    if not sess_a.reset() or not sess_b.reset():
                        raise RuntimeError("session reset failed")
                else:
                    # Recycle whichever side is configured to start cold. A side that is
                    # not respawned carries its transposition table and history into the
                    # next game.
                    if cfg.respawn in ("both", "a"):
                        sess_a.close()
                        sess_a = spawn_engine_a()
                    if cfg.respawn in ("both", "b"):
                        sess_b.close()
                        sess_b = spawn_engine_b()
                pair_idx = game_idx // 2
                a_is_p0 = (game_idx % 2) == 0
                with openings_lock:
                    opening = list(openings_cache[pair_idx])
                on_update = lambda current_moves, current_clocks, current_log: (
                    state.update_active(
                        game_idx,
                        pair_idx,
                        a_is_p0,
                        current_moves,
                        current_clocks,
                        current_log,
                    ),
                    write_status(cfg, state),
                )
                winner, plies, clocks, termination, moves, ply_log = play_clock_game(
                    sess_a,
                    sess_b,
                    cfg=cfg,
                    opening=opening,
                    a_is_p0=a_is_p0,
                    on_update=on_update,
                )
                state.clear_active(game_idx)
                write_status(cfg, state)
                if termination in FATAL_TERMINATIONS:
                    crash_side = "A" if winner != "A" else "B"
                    msg = (
                        f"\n{'='*72}\n"
                        f"FATAL: engine crash in game {game_idx} (side {crash_side})\n"
                        f"  termination={termination}  plies={plies}\n"
                        f"  opening={opening[:6]}...\n"
                        f"  Awarding DRAW (not a win). Stopping entire match.\n"
                        f"{'='*72}\n"
                    )
                    print(msg, flush=True)
                    append_invalid_attempt(
                        cfg,
                        {
                            "game_idx": game_idx,
                            "pair_idx": pair_idx,
                            "a_is_p0": a_is_p0,
                            "reported_winner": winner,
                            "plies": plies,
                            "clocks": clocks,
                            "termination": termination,
                            "opening": opening,
                            "moves": moves,
                            "ply_log": ply_log,
                            "worker_id": worker_id,
                            "recorded_at": utc_now(),
                        },
                    )
                    with state.lock:
                        state.draws += 1
                        state.errors += 1
                        state.early_stop_reason = (
                            f"FATAL engine crash: game {game_idx} side {crash_side} "
                            f"termination={termination}"
                        )
                        state.stop.set()
                    write_status(cfg, state)
                    break
                if termination not in VALID_TERMINATIONS:
                    attempts = state.record_invalid(game_idx)
                    append_invalid_attempt(
                        cfg,
                        {
                            "game_idx": game_idx,
                            "pair_idx": pair_idx,
                            "a_is_p0": a_is_p0,
                            "reported_winner": winner,
                            "plies": plies,
                            "clocks": clocks,
                            "termination": termination,
                            "opening": opening,
                            "moves": moves,
                            "ply_log": ply_log,
                            "attempt": attempts,
                            "worker_id": worker_id,
                            "recorded_at": utc_now(),
                        },
                    )
                    print(
                        f"game {game_idx:3d} INVALID ({termination}, {plies} plies), "
                        f"attempt {attempts}/{MAX_INVALID_ATTEMPTS_PER_GAME}; restarting sessions",
                        flush=True,
                    )
                    sess_a.close()
                    sess_b.close()
                    if not state.stop.is_set():
                        sess_a = EngineSession(
                            cfg.engine_a,
                            weights_a,
                            threads=cfg.engine_threads,
                            engine_bin=cfg.engine_bin_a,
                            pondering=cfg.pondering_a,
                        )
                        sess_b = EngineSession(
                            cfg.engine_b,
                            weights_b,
                            threads=cfg.engine_threads,
                            engine_bin=cfg.engine_bin_b,
                            pondering=cfg.pondering_b,
                        )
                        work.put(game_idx)
                    write_status(cfg, state)
                    continue
                append_jsonl(
                    cfg,
                    {
                        "game_idx": game_idx,
                        "pair_idx": pair_idx,
                        "a_is_p0": a_is_p0,
                        "winner": winner,
                        "plies": plies,
                        "clocks": clocks,
                        "termination": termination,
                        "opening": opening,
                        "moves": moves,
                        "ply_log": ply_log,
                        "worker_id": worker_id,
                        "recorded_at": utc_now(),
                    },
                )
                early_stop_reason = state.record(winner)
                game_committed = True
                snap = state.snapshot()
                print(
                    f"game {game_idx:3d}  {winner} wins  "
                    f"(A as {'p0' if a_is_p0 else 'p1'}, {plies} plies)  "
                    f"shard A:{snap['a_wins']}W {snap['draws']}D {snap['b_wins']}L  "
                    f"score={snap['score_a']:.3f}",
                    flush=True,
                )
                if early_stop_reason is not None:
                    print(f"EARLY STOP: {early_stop_reason}", flush=True)
                write_status(cfg, state)
            except Exception as exc:
                if game_committed:
                    print(
                        f"worker {worker_id} game {game_idx} post-score warning: {exc}",
                        flush=True,
                    )
                    continue
                msg = (
                    f"\n{'='*72}\n"
                    f"FATAL: exception in game {game_idx} (worker {worker_id})\n"
                    f"  error: {exc!r}\n"
                    f"  Awarding DRAW (not a win). Stopping entire match.\n"
                    f"{'='*72}\n"
                )
                print(msg, flush=True)
                append_invalid_attempt(
                    cfg,
                    {
                        "game_idx": game_idx,
                        "termination": "exception",
                        "error": repr(exc),
                        "worker_id": worker_id,
                        "recorded_at": utc_now(),
                    },
                )
                with state.lock:
                    state.draws += 1
                    state.errors += 1
                    state.early_stop_reason = (
                        f"FATAL exception: game {game_idx} worker {worker_id}: {exc!r}"
                    )
                    state.stop.set()
                write_status(cfg, state)
                break
                print(
                    f"worker {worker_id} game {game_idx} INVALID exception: {exc}; "
                    f"attempt {attempts}/{MAX_INVALID_ATTEMPTS_PER_GAME}; restarting sessions",
                    flush=True,
                )
                sess_a.close()
                sess_b.close()
                if not state.stop.is_set():
                    sess_a = EngineSession(
                        cfg.engine_a,
                        weights_a,
                        threads=cfg.engine_threads,
                        engine_bin=cfg.engine_bin_a,
                        pondering=cfg.pondering_a,
                    )
                    sess_b = EngineSession(
                        cfg.engine_b,
                        weights_b,
                        threads=cfg.engine_threads,
                        engine_bin=cfg.engine_bin_b,
                        pondering=cfg.pondering_b,
                    )
                    work.put(game_idx)
                write_status(cfg, state)
            finally:
                work.task_done()
    finally:
        sess_a.close()
        sess_b.close()


def parse_args() -> MatchConfig:
    ap = argparse.ArgumentParser(description="Parallel titanium engine A vs B match")
    ap.add_argument("--engine-a", default="titanium-v17")
    ap.add_argument("--engine-b", default="titanium-v16")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--clock-sec", type=float, default=60.0)
    ap.add_argument("--open-plies", type=int, default=8)
    ap.add_argument("--min-open-plies", type=int, default=2)
    ap.add_argument("--book-cap-plies", type=int, default=12)
    ap.add_argument("--max-plies", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--engine-threads", type=int, default=1)
    ap.add_argument("--workers", type=int, default=17)
    ap.add_argument("--shard-count", type=int, default=17)
    ap.add_argument("--shard-offset", type=int, default=0)
    ap.add_argument("--shard-span", type=int, default=17)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--stop-file", type=Path, default=DEFAULT_STOP)
    ap.add_argument("--env-a", default="", help="per-side env for A, e.g. KEY=VAL,KEY2=VAL2")
    ap.add_argument("--env-b", default="", help="per-side env for B")
    ap.add_argument("--weights", type=Path, default=None)
    ap.add_argument("--weights-a", type=Path, default=None)
    ap.add_argument("--weights-b", type=Path, default=None)
    ap.add_argument("--engine-bin-a", type=Path, default=None)
    ap.add_argument("--engine-bin-b", type=Path, default=None)
    ap.add_argument("--opening-book", type=Path, default=None)
    ap.add_argument(
        "--no-early-elimination",
        action="store_true",
        help="Never stop on a local/shard score; required for adaptive sharded matches",
    )
    ap.add_argument(
        "--tm-sched-a",
        action="store_true",
        help="Engine A uses go rem (position-aware clock schedule)",
    )
    ap.add_argument(
        "--tm-sched-b",
        action="store_true",
        help="Engine B uses go rem (position-aware clock schedule)",
    )
    ap.add_argument("--ponder-a", action="store_true", help="Enable pondering for engine A")
    ap.add_argument("--ponder-b", action="store_true", help="Enable pondering for engine B")
    ap.add_argument(
        "--respawn",
        choices=("both", "none", "a", "b", "reset"),
        default="both",
        help="which side restarts fresh each game, or reset both sessions in place",
    )
    ap.add_argument("--increment-sec", type=float, default=0.0, help="Increment credited after each move")
    ap.add_argument(
        "--fixed-movetime-sec",
        type=float,
        default=None,
        help="Fixed go TIME_SEC per ply (e.g. 0.05). Disables sudden-death clock losses.",
    )
    ap.add_argument(
        "--fixed-nodes",
        type=int,
        default=None,
        help="Fixed go nodes per ply. Disables clocks and is deterministic across machines.",
    )
    ap.add_argument(
        "--resume-from",
        type=Path,
        action="append",
        default=[],
        help="Existing JSONL results to retain, repartitioned by global game_idx",
    )
    args = ap.parse_args()
    if args.games <= 0 or args.games % 2:
        ap.error("--games must be a positive even number (mirrored pairs)")
    if args.shard_offset < 0 or args.shard_span <= 0:
        ap.error("invalid shard offset/span")
    if args.shard_offset + args.shard_span > args.shard_count:
        ap.error("shard offset+span exceeds shard-count")
    if args.min_open_plies < 1:
        ap.error("--min-open-plies must be positive")
    if args.open_plies < args.min_open_plies:
        ap.error("--open-plies must be >= --min-open-plies")
    if args.book_cap_plies < 1:
        ap.error("--book-cap-plies must be positive")
    if args.increment_sec < 0:
        ap.error("--increment-sec must be non-negative")
    if args.fixed_movetime_sec is not None and args.fixed_movetime_sec <= 0:
        ap.error("--fixed-movetime-sec must be positive")
    if args.fixed_nodes is not None and args.fixed_nodes <= 0:
        ap.error("--fixed-nodes must be positive")
    if args.fixed_movetime_sec is not None and args.fixed_nodes is not None:
        ap.error("--fixed-movetime-sec and --fixed-nodes are mutually exclusive")
    if args.fixed_movetime_sec is not None and (args.tm_sched_a or args.tm_sched_b):
        ap.error("--fixed-movetime-sec is incompatible with --tm-sched-*")
    if args.fixed_nodes is not None and (args.tm_sched_a or args.tm_sched_b):
        ap.error("--fixed-nodes is incompatible with --tm-sched-*")
    return MatchConfig(
        engine_a=args.engine_a,
        engine_b=args.engine_b,
        games=args.games,
        clock_sec=args.clock_sec,
        open_plies=args.open_plies,
        min_open_plies=args.min_open_plies,
        book_cap_plies=args.book_cap_plies,
        max_plies=args.max_plies,
        seed=args.seed,
        engine_threads=args.engine_threads,
        shard_count=args.shard_count,
        shard_offset=args.shard_offset,
        shard_span=args.shard_span,
        workers=args.workers,
        out_dir=args.out_dir,
        stop_file=args.stop_file,
        env_a=dict(kv.split("=", 1) for kv in args.env_a.split(",") if "=" in kv),
        env_b=dict(kv.split("=", 1) for kv in args.env_b.split(",") if "=" in kv),
        weights=args.weights,
        weights_a=args.weights_a,
        weights_b=args.weights_b,
        engine_bin_a=args.engine_bin_a,
        engine_bin_b=args.engine_bin_b,
        resume_from=tuple(args.resume_from),
        opening_book=args.opening_book,
        no_early_elimination=args.no_early_elimination,
        tm_sched_a=args.tm_sched_a,
        tm_sched_b=args.tm_sched_b,
        pondering_a=args.ponder_a,
        pondering_b=args.ponder_b,
        respawn=args.respawn,
        increment_sec=args.increment_sec,
        fixed_movetime_sec=args.fixed_movetime_sec,
        fixed_nodes=args.fixed_nodes,
    )


def main() -> int:
    cfg = parse_args()
    if cfg.games % 2:
        print("error: games must be even", file=sys.stderr)
        return 2

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    if cfg.stop_file.is_file():
        cfg.stop_file.unlink()

    all_shard_games = games_for_shard(cfg)
    resumed_rows = load_resume_rows(cfg)
    shard_games = [game_idx for game_idx in all_shard_games if game_idx not in resumed_rows]
    state = MatchState(cfg, resumed_rows)
    work: Queue[int] = Queue()
    for game_idx in shard_games:
        work.put(game_idx)

    book, book_sources = _load_opening_book(cfg.book_cap_plies, cfg.opening_book)
    openings_cache, _opening_indices = preassign_openings(
        book,
        cfg.games // 2,
        cfg.seed,
        cfg.min_open_plies,
        cfg.open_plies,
        cfg.book_cap_plies,
    )
    print(
        f"opening book size={len(book)} sources={'; '.join(book_sources) or 'none'} "
        f"policy=min:{cfg.min_open_plies},max:{cfg.open_plies},cap:{cfg.book_cap_plies}",
        flush=True,
    )
    openings_lock = threading.Lock()

    def on_signal(_signum: int, _frame: object) -> None:
        state.stop.set()

    signal.signal(signal.SIGINT, on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, on_signal)

    engine_bin = os.environ.get("TITANIUM_ENGINE_BIN", "(default)")
    engine_bins = (
        f"A={cfg.engine_bin_a or engine_bin}, B={cfg.engine_bin_b or engine_bin}"
    )
    print(
        f"parallel_engine_match  A={cfg.engine_a}  B={cfg.engine_b}  "
        f"games={cfg.games}  shard={cfg.shard_offset}+{cfg.shard_span}/{cfg.shard_count}  "
        f"this_shard={len(all_shard_games)}  resumed={len(resumed_rows)}  "
        f"remaining={len(shard_games)}  workers={cfg.workers}  "
        f"clock={cfg.clock_sec}s/side/game  inc={cfg.increment_sec}s  "
        f"fixed_movetime={cfg.fixed_movetime_sec}  fixed_nodes={cfg.fixed_nodes}  engines={engine_bins}",
        flush=True,
    )
    write_status(cfg, state)

    threads = [
        threading.Thread(
            target=worker_loop,
            args=(wid, cfg, state, work, openings_cache, openings_lock),
            name=f"match-worker-{wid}",
            daemon=True,
        )
        for wid in range(cfg.workers)
    ]
    for t in threads:
        t.start()

    try:
        while any(t.is_alive() for t in threads):
            # When every scheduled game has been recorded there is no more
            # queue work to wake the workers.  Request their normal timeout
            # exit instead of polling forever with a stale `running: true`.
            if state.snapshot()["completed_games"] >= len(all_shard_games):
                state.stop.set()
            if cfg.stop_file.is_file():
                print(f"stop file detected: {cfg.stop_file}", flush=True)
                state.stop.set()
            time.sleep(0.5)
    finally:
        state.stop.set()
        for t in threads:
            # A graceful stop promises that already-claimed games finish. Do
            # not publish a final status while those workers can still append
            # result rows behind it.
            while t.is_alive():
                t.join(timeout=0.5)
                write_status(cfg, state)

    final = state.snapshot()
    final["running"] = False
    final["finished_at"] = utc_now()
    (cfg.out_dir / "status.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(
        f"\nFINAL shard {cfg.shard_offset}+{cfg.shard_span}: "
        f"A {final['a_wins']}W {final['draws']}D {final['b_wins']}L / {final['completed_games']}  "
        f"score={final['score_a']:.3f}  wilson_lb={final['wilson_lb_a']:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
