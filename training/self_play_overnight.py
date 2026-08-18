#!/usr/bin/env python3
"""Batch self-play: 8 parallel games, current vs current (70%) or current vs previous (30%).

Each worker runs one game at a time. When a `GameSessions` pair is supplied
(see continuous_pool.py), each side keeps one warm, persistent engine process
for the whole game (TT/dist-LRU/killers/history stay hot across plies) instead
of spawning a fresh cold process every ply. Without a session pair (tests,
one-off tools), falls back to the original one-subprocess-per-move path.
Labels: +1 win / -1 loss from side-to-move perspective (stored via db_import).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parent.parent
_TRAINING = _REPO / "training"
if str(_TRAINING) not in sys.path:
    sys.path.insert(0, str(_TRAINING))

from titanium_training.paths import ENGINE_BIN, REPO_ROOT
from titanium_training.store.state import PositionState, apply_move
from db_import import GAMES_DB_PATH, LABELS_DB_PATH, GAMES_SCHEMA, LABELS_SCHEMA, open_db, write_batch
from engine_session import EngineSession
from label_resolution import stm_from_eval_cp


@dataclass
class GameSessions:
    """One warm engine process per side, reused for every ply of one game."""

    p0: EngineSession
    p1: EngineSession

    def for_side(self, is_p0: bool) -> EngineSession:
        return self.p0 if is_p0 else self.p1

    def close(self) -> None:
        for s in (self.p0, self.p1):
            try:
                s.close()
            except Exception:
                pass

# Per-process entropy so repeated batches do not replay identical openings.
_RUN_ENTROPY = random.SystemRandom().getrandbits(32)

MAX_PLIES = 128
REPETITION_DRAW_COUNT = 6

# Plies played from the BOOK rather than by the engine. Diversity in this window
# comes from sampling recorded continuations, not from temperature: the engine's
# best move at ply 1 is the same every game, which is how 85% of the old corpus
# came to share one opening.
BOOK_PLIES = 6

# One OpeningDag per WORKER PROCESS, opened lazily and reused for every game that
# worker plays. Opening it per game would pay the load on all ~100 games a worker
# runs; opening it in the parent and inheriting it does not survive spawn() on
# Windows.
_PREFIX_INDEX: Any | None = None
_PREFIX_INDEX_TRIED = False


def worker_prefix_index() -> Any | None:
    """The canonical opening DAG, or None if it is missing.

    Returning None disables temperature (`use_opening` requires a non-None
    index), which is the correct failure: exploring against an index we could
    not read would sample novelty against nothing.

    This is `opening_dag.OpeningDag`, NOT `opening_prefix_index`. The latter
    mirrors walls with the pawn translation, which sends slot `a` to file `i` --
    16 of the 209 moves mirror off the board, so every canonical prefix for a
    line containing an a- or h-file wall was wrong. It is also keyed by a sha of
    a JSON move list, costing a hash and an index probe per ply.
    """
    global _PREFIX_INDEX, _PREFIX_INDEX_TRIED
    if _PREFIX_INDEX_TRIED:
        return _PREFIX_INDEX
    _PREFIX_INDEX_TRIED = True
    try:
        from opening_dag import DEFAULT_DAG_DIR, OpeningDag

        if not Path(DEFAULT_DAG_DIR).is_dir():
            print(f"WARNING: opening DAG missing at {DEFAULT_DAG_DIR}; "
                  f"games will be deterministic. Build it with: "
                  f"py -3.12 training/opening_dag.py --rebuild", flush=True)
            return None
        _PREFIX_INDEX = OpeningDag(Path(DEFAULT_DAG_DIR))
    except Exception as exc:  # pragma: no cover - diagnostic path
        print(f"WARNING: opening DAG unavailable ({exc}); "
              f"games will be deterministic", flush=True)
        _PREFIX_INDEX = None
    return _PREFIX_INDEX
ENGINE_NAME = "default"
DEFAULT_CURRENT = _TRAINING / "runs" / "v16" / "net_weights_best.bin"
DEFAULT_PREVIOUS = _TRAINING / "runs" / "v16" / "net_weights_previous.bin"
DEFAULT_FROZEN = _REPO / "engine" / "src" / "weights" / "net_weights_frozen.bin"


@dataclass(frozen=True)
class ExplorationConfig:
    start_ply: int = 6
    chance: float = 0.0
    max_loss_cp: int = 140
    candidate_count: int = 18
    top_n: int = 8
    temperature_cp: float = 45.0
    wall_bonus_cp: int = 12
    decay_after_hit: float = 0.55
    min_chance: float = 0.03

    @property
    def enabled(self) -> bool:
        return self.chance > 0.0 and self.candidate_count > 0 and self.top_n > 1


OPENING_TEMPERATURE_DECAY = 0.95
# Temperature begins the ply AFTER the book window. Plies 1..BOOK_PLIES are
# sampled from the DAG instead; overlapping the two would apply temperature to
# a move the book already chose.
OPENING_EXPLORATION_START_PLY = BOOK_PLIES + 1


def opening_temperature_for_move(
    ply_number: int,
    novelty_reached: bool,
    prefix_known: bool,
) -> tuple[float, bool]:
    """Shared opening temperature for local and Oracle current-vs-current games."""
    if ply_number < OPENING_EXPLORATION_START_PLY:
        return 0.0, novelty_reached
    if novelty_reached:
        return 0.0, novelty_reached
    if prefix_known:
        return OPENING_TEMPERATURE_DECAY ** (ply_number - OPENING_EXPLORATION_START_PLY), novelty_reached
    return 0.0, True


@dataclass(frozen=True)
class OpeningExplorationConfig:
    """Novelty-aware opening temperature schedule (disabled when mixed promotion games)."""

    enabled: bool = False
    initial_temperature: float = 1.0
    after_ply4_temperature: float = 1.0
    decay_per_ply: float = 0.08
    min_while_known: float = 0.45
    max_exploration_ply: int = 16
    novel_prefix_temperature: float = 0.0
    high_freq_boost: float = 0.1
    max_loss_cp: int = 140
    candidate_count: int = 18
    top_n: int = 8
    wall_bonus_cp: int = 12
    prob_floor: float = 0.08

    def temperature_for_move(
        self,
        ply: int,
        *,
        exited_novel_tree: bool,
        prefix_known: bool,
        prefix_count: int = 0,
    ) -> float:
        if not self.enabled:
            return 0.0
        if ply < OPENING_EXPLORATION_START_PLY or ply > self.max_exploration_ply:
            return 0.0
        if exited_novel_tree:
            return self.novel_prefix_temperature
        if not prefix_known:
            return 0.0
        if ply == OPENING_EXPLORATION_START_PLY:
            temp = self.initial_temperature
        else:
            decay_steps = max(0, ply - OPENING_EXPLORATION_START_PLY - 1)
            temp = self.after_ply4_temperature - self.decay_per_ply * decay_steps
            temp = max(self.min_while_known, temp)
        if prefix_count > 1 and self.high_freq_boost > 0.0:
            boost_steps = min(5, int(prefix_count).bit_length() - 1)
            temp += self.high_freq_boost * boost_steps
        return max(0.0, temp)


def check_winner(moves: list[str]) -> int | None:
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


def _state_repetition_key(state: PositionState) -> bytes:
    return state.packed_state()


def _replay_opening_state(moves: list[str]) -> tuple[PositionState, dict[bytes, int]]:
    state = PositionState.initial()
    counts = {_state_repetition_key(state): 1}
    for mv in moves:
        state = apply_move(state, mv)
        key = _state_repetition_key(state)
        counts[key] = counts.get(key, 0) + 1
    return state, counts


def _engine_env(weights: Path | None) -> dict[str, str]:
    env = os.environ.copy()
    if weights and weights.is_file():
        env["TITANIUM_NET_WEIGHTS_PATH"] = str(weights.resolve())
    else:
        env.pop("TITANIUM_NET_WEIGHTS_PATH", None)
    return env


def engine_move(moves: list[str], time_sec: float, weights: Path | None) -> str | None:
    return engine_move_budget(moves, time_sec, weights, nodes=None)


def engine_move_budget(
    moves: list[str],
    time_sec: float,
    weights: Path | None,
    nodes: int | None = None,
    temperature: float = 0.0,
    engine: str | None = None,
) -> str | None:
    env = _engine_env(weights)
    if temperature > 0.0:
        env["TITANIUM_OPENING_TEMPERATURE"] = str(temperature)
    cmd = [str(ENGINE_BIN), "genmove"]
    cmd += moves + ["--time", str(time_sec)]
    if nodes and nodes > 0:
        cmd += ["--nodes", str(nodes)]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, env=env, cwd=str(REPO_ROOT),
            timeout=max(time_sec * 6 + 15, 30),
        )
    except subprocess.TimeoutExpired:
        return None
    for line in reversed(proc.stdout.decode(errors="replace").splitlines()):
        line = line.strip()
        if line.startswith("bestmove "):
            tok = line.split()[1]
            if tok not in ("(none)",):
                return tok
    return None


def legal_moves(moves: list[str]) -> list[str]:
    cmd = [str(ENGINE_BIN), "moves", *moves]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            cwd=str(REPO_ROOT),
            timeout=20,
            text=True,
        )
    except subprocess.TimeoutExpired:
        return []
    if proc.returncode != 0:
        return []
    # The first line is a human-readable count ("131 legal moves after 6 plies"),
    # not a move. It used to be returned as one, so `best not in legal` in
    # choose_temperature_move compared against a list whose head was prose.
    out: list[str] = []
    for ln in proc.stdout.splitlines():
        tok = ln.strip()
        if not tok or " " in tok:
            continue
        if not (2 <= len(tok) <= 3 and tok[0].isalpha() and tok[1].isdigit()):
            continue
        out.append(tok)
    return out


def child_eval_scores(
    moves: list[str],
    candidates: list[str],
    weights: Path | None,
) -> dict[str, int]:
    if not candidates:
        return {}
    env = _engine_env(weights)
    payload = "\n".join(" ".join([*moves, mv]) for mv in candidates) + "\n"
    try:
        proc = subprocess.run(
            [str(ENGINE_BIN), "eval-batch", "--score-only"],
            input=payload,
            capture_output=True,
            env=env,
            cwd=str(REPO_ROOT),
            timeout=30,
            text=True,
        )
    except subprocess.TimeoutExpired:
        return {}
    if proc.returncode != 0:
        return {}
    scores: dict[str, int] = {}
    for mv, line in zip(candidates, proc.stdout.splitlines()):
        try:
            # eval is from the child side-to-move; negate to score the mover.
            scores[mv] = -int(json.loads(line)["eval"])
        except Exception:
            continue
    return scores


def session_legal_moves(sess, moves: list[str]) -> list[str] | None:
    """Legal moves over the live session. None if the engine cannot serve it.

    Replaces a `titanium moves ...` process spawn. Together with
    `session_child_eval_scores` that was ~9 cold engine starts per game, each
    loading the net into a 119 MB process that then exited -- which is why 12
    workers could not lift a 4-core box above ~10% CPU.
    """
    try:
        if not sess.sync(moves):
            return None
        if not sess._send("legalmoves"):
            return None
        line = sess._readline(20.0)
    except Exception:
        return None
    if not line or not line.startswith("moves"):
        return None
    return line.split()[1:]


def session_child_eval_scores(sess, moves: list[str],
                              candidates: list[str]) -> dict[str, int] | None:
    """Static eval of each candidate child, over the live session.

    The engine replies one `{"eval":N}` per candidate IN REQUEST ORDER, then
    `endscores`. Order matters: the caller zips the two lists, so a dropped or
    reordered line would pair a score with the wrong move. A short reply is
    treated as failure rather than silently truncated.
    """
    if not candidates:
        return {}
    try:
        if not sess.sync(moves):
            return None
        if not sess._send("scorechildren " + " ".join(candidates)):
            return None
        out: list[int] = []
        while True:
            line = sess._readline(30.0)
            if line is None:
                return None
            line = line.strip()
            if line == "endscores":
                break
            if line.startswith("error"):
                return None
            try:
                out.append(int(json.loads(line)["eval"]))
            except Exception:
                return None
    except Exception:
        return None
    if len(out) != len(candidates):
        return None
    # eval is from the child's side-to-move; negate to score the mover -- same
    # convention as the eval-batch path this replaces.
    return {mv: -cp for mv, cp in zip(candidates, out)}


def choose_temperature_move(
    moves: list[str],
    best: str,
    weights: Path | None,
    temperature: float,
    *,
    max_loss_cp: int,
    candidate_count: int,
    top_n: int,
    wall_bonus_cp: int,
    prob_floor: float,
    rng: random.Random,
    session=None,
) -> tuple[str, bool, bool]:
    """Sample from scored candidates; never uniform over all legal moves.

    Returns (move, was_exploratory, rejected_by_quality_cutoff).
    """
    if temperature <= 0.0:
        return best, False, False

    legal = session_legal_moves(session, moves) if session is not None else None
    if legal is None:
        legal = legal_moves(moves)
    if best not in legal:
        return best, False, False
    others = [mv for mv in legal if mv != best]
    rng.shuffle(others)
    candidates = [best, *others[: max(0, candidate_count - 1)]]
    scores = (session_child_eval_scores(session, moves, candidates)
              if session is not None else None)
    if scores is None:
        scores = child_eval_scores(moves, candidates, weights)
    if best not in scores:
        return best, False, False

    ranked: list[tuple[str, int]] = []
    for mv, score in scores.items():
        adjusted = score + (wall_bonus_cp if mv.endswith(("h", "v")) else 0)
        ranked.append((mv, adjusted))
    ranked.sort(key=lambda x: x[1], reverse=True)

    best_score = ranked[0][1]
    allowed = [
        (mv, score)
        for mv, score in ranked[: max(1, top_n)]
        if best_score - score <= max_loss_cp
    ]
    if not allowed:
        return best, False, True
    if best not in {mv for mv, _score in allowed}:
        allowed.append((best, scores[best]))

    temp = max(1.0, temperature * 45.0)
    weights_f = [pow(2.718281828, (score - best_score) / temp) for _mv, score in allowed]
    total = sum(weights_f)
    if total <= 0:
        return best, False, False
    floor = max(0.0, prob_floor)
    if floor > 0:
        min_w = total * floor
        weights_f = [max(w, min_w) for w in weights_f]
        total = sum(weights_f)
    pick = rng.random() * total
    acc = 0.0
    for (mv, _score), w in zip(allowed, weights_f):
        acc += w
        if pick <= acc:
            return mv, mv != best, False
    chosen = allowed[-1][0]
    return chosen, chosen != best, False


def choose_exploration_move(
    moves: list[str],
    best: str,
    weights: Path | None,
    cfg: ExplorationConfig,
    rng: random.Random,
) -> str:
    ply = len(moves)
    if not cfg.enabled or ply < cfg.start_ply or rng.random() >= cfg.chance:
        return best

    chosen, _explored, _rejected = choose_temperature_move(
        moves,
        best,
        weights,
        cfg.temperature_cp / 45.0,
        max_loss_cp=cfg.max_loss_cp,
        candidate_count=cfg.candidate_count,
        top_n=cfg.top_n,
        wall_bonus_cp=cfg.wall_bonus_cp,
        prob_floor=0.0,
        rng=rng,
    )
    return chosen


def play_one_game(
    game_id: str,
    time_sec: float,
    w_p0: Path | None,
    w_p1: Path | None,
    mixed: bool,
    current_is_p0: bool,
    exploration: ExplorationConfig | None = None,
    opening_exploration: OpeningExplorationConfig | None = None,
    prefix_index: Any | None = None,
    rng: random.Random | None = None,
    nodes: int | None = None,
    opening: list[str] | None = None,
    game_seed: int | None = None,
    engine_hash: str | None = None,
    weights_hash: str | None = None,
    engine_p0: str | None = None,
    engine_p1: str | None = None,
    matchup_kind: str | None = None,
    opponent_engine: str | None = None,
    sessions: GameSessions | None = None,
) -> dict:
    moves: list[str] = list(opening or [])
    state, repetition_counts = _replay_opening_state(moves)
    explore_cfg = exploration or ExplorationConfig()
    opening_cfg = opening_exploration or OpeningExplorationConfig()
    explore_rng = rng or random.Random(game_seed)
    explored = 0
    quality_rejects = 0
    exited_novel_tree = False
    novel_exit_ply: int | None = None
    move_temperatures: list[float] = []
    book_moves_used = 0
    book_plies = BOOK_PLIES
    search_scores: list[tuple[int, float]] = []
    search_depths: list[int] = []
    prefix_counts_at_explore: list[int] = []
    use_opening = opening_cfg.enabled and prefix_index is not None

    eng_p0 = engine_p0 or ENGINE_NAME
    eng_p1 = engine_p1 or ENGINE_NAME

    for ply in range(len(moves), MAX_PLIES):
        is_p0 = (ply % 2 == 0)
        w = w_p0 if is_p0 else w_p1
        eng = eng_p0 if is_p0 else eng_p1
        ply_num = len(moves) + 1
        prefix_known = prefix_index.is_known(moves) if prefix_index is not None else True
        prefix_count = prefix_index.occurrence_count(moves) if prefix_index is not None else 0
        engine_temp = 0.0
        if use_opening:
            engine_temp = opening_cfg.temperature_for_move(
                ply_num,
                exited_novel_tree=exited_novel_tree,
                prefix_known=prefix_known,
                prefix_count=prefix_count,
            )
            if not prefix_known:
                exited_novel_tree = True
            if engine_temp > 0.0:
                explored += 1
                move_temperatures.append(engine_temp)
                prefix_counts_at_explore.append(prefix_count)

        # BOOK WINDOW: plies 1..BOOK_PLIES come from recorded continuations,
        # sampled toward the lines played LEAST (1/sqrt(visits)). Asking the
        # engine here instead would return its single best move every game --
        # that is exactly how 85% of the old corpus came to share one opening,
        # and no amount of later temperature undoes a fixed start.
        book_mv = None
        if use_opening and ply_num <= book_plies:
            try:
                book_mv = prefix_index.book_move(moves, explore_rng)
            except AttributeError:
                book_mv = None      # an index without a book: fall through
        if book_mv is not None:
            mv = book_mv
            book_moves_used += 1
        elif sessions is not None:
            session = sessions.for_side(is_p0)
            if not session.sync(moves) or not session.alive():
                mv = None
            else:
                # ALWAYS the _detailed form, node budget or clock. It returns the
                # same bestmove PLUS the search's root score, and that score is
                # the ONE label this pipeline never had -- a value from a real
                # search, deeper than the net's own depth-0 eval. Stockfish
                # trains predominantly on exactly this signal (nnue-pytorch
                # --lambda), and it costs nothing here because the search already
                # ran to choose the move.
                #
                # The node branch used to call the plain `go_nodes`, which
                # returns a move and nothing else. Switching generation to node
                # budgets would therefore have stopped producing `*_search`
                # labels ENTIRELY -- silently, with games still accumulating and
                # every stage reporting success. Those labels are ~19% of the
                # corpus and the only input the lambda blend has, so the corpus
                # would have quietly reverted to pure hard outcomes, which is the
                # exact failure we are trying to train our way out of.
                det = (session.go_nodes_detailed(nodes) if nodes and nodes > 0
                       else session.go_detailed(time_sec))
                mv = det.get("bestmove")
                info = det.get("info") or {}
                rs = info.get("rootScore")
                if rs is not None:
                    # rootScore is from the mover's perspective, same as the
                    # outcome label, so no flip is needed.
                    search_scores.append((len(moves), float(rs)))
                    search_depths.append(int(info.get("searchDepth", 0)))
        else:
            mv = engine_move_budget(moves, time_sec, w, nodes=nodes, temperature=engine_temp, engine=eng)
        if not mv:
            break
        if use_opening and engine_temp > 0.0:
            chosen, was_exploratory, rejected = choose_temperature_move(
                moves,
                mv,
                w,
                engine_temp,
                max_loss_cp=opening_cfg.max_loss_cp,
                candidate_count=opening_cfg.candidate_count,
                top_n=opening_cfg.top_n,
                wall_bonus_cp=opening_cfg.wall_bonus_cp,
                prob_floor=opening_cfg.prob_floor,
                rng=explore_rng,
                # DISABLED pending a fix. Routing this through the live
                # session SHOULD remove ~9 cold engine spawns per game, and the
                # engine now serves `legalmoves`/`scorechildren` correctly when
                # driven by hand. But in-batch it ran 120 games in >10 min
                # against 210s for the subprocess path -- the reads are almost
                # certainly blocking to their timeout, so every sampled move
                # costs seconds instead of microseconds. Passing None keeps the
                # measured-good path until that is diagnosed.
                session=None,
            )
            if rejected:
                quality_rejects += 1
            if was_exploratory:
                mv = chosen

        if explored > 0 and explore_cfg.enabled and not use_opening:
            cooled_chance = max(
                explore_cfg.min_chance,
                explore_cfg.chance * (explore_cfg.decay_after_hit ** explored),
            )
            move_cfg = ExplorationConfig(
                start_ply=explore_cfg.start_ply,
                chance=cooled_chance,
                max_loss_cp=explore_cfg.max_loss_cp,
                candidate_count=explore_cfg.candidate_count,
                top_n=explore_cfg.top_n,
                temperature_cp=explore_cfg.temperature_cp,
                wall_bonus_cp=explore_cfg.wall_bonus_cp,
                decay_after_hit=explore_cfg.decay_after_hit,
                min_chance=explore_cfg.min_chance,
            )
            chosen = choose_exploration_move(moves, mv, w, move_cfg, explore_rng)
            if chosen != mv:
                explored += 1
                mv = chosen
        elif explore_cfg.enabled:
            chosen = choose_exploration_move(moves, mv, w, explore_cfg, explore_rng)
            if chosen != mv:
                explored += 1
                mv = chosen

        moves.append(mv)
        if state is not None:
            try:
                state = apply_move(state, mv)
            except ValueError:
                state = None
                repetition_counts = {}

        if use_opening and not exited_novel_tree and prefix_index is not None:
            if not prefix_index.is_known(moves):
                exited_novel_tree = True
                novel_exit_ply = ply_num

        winner = check_winner(moves)
        if winner is not None:
            outcome_p0 = 1 if winner == 0 else -1
            return {
                "game_id": game_id,
                "moves": moves,
                "outcome_p0": outcome_p0,
                "mixed": mixed,
                "current_is_p0": current_is_p0,
                "current_won": (winner == 0) == current_is_p0 if mixed else None,
                "aborted": False,
                "draw_reason": None,
                "plies": len(moves),
                "explored_moves": explored,
                "book_moves": book_moves_used,
            "search_scores": search_scores,
            "search_depths": search_depths,
                "search_scores": search_scores,
                "search_depths": search_depths,
                "opening_plies": len(opening or []),
                "novel_prefix": bool(novel_exit_ply),
                "novel_exit_ply": novel_exit_ply,
                "exited_novel_tree": exited_novel_tree,
                "move_temperatures": move_temperatures,
                "prefix_counts_at_explore": prefix_counts_at_explore,
                "exploration_quality_rejects": quality_rejects,
                "game_seed": game_seed,
                "engine_hash": engine_hash,
                "weights_hash": weights_hash,
                "matchup_kind": matchup_kind,
                "opponent_engine": opponent_engine,
                "engine_p0": eng_p0,
                "engine_p1": eng_p1,
            }
        if state is None:
            continue
        repeat_key = _state_repetition_key(state)
        repetition_counts[repeat_key] = repetition_counts.get(repeat_key, 0) + 1
        if repetition_counts[repeat_key] >= REPETITION_DRAW_COUNT:
            return {
                "game_id": game_id,
                "moves": moves,
                "outcome_p0": 0,
                "mixed": mixed,
                "current_is_p0": current_is_p0,
                "current_won": None,
                "aborted": False,
                "draw_reason": "repetition",
                "plies": len(moves),
                "explored_moves": explored,
                "book_moves": book_moves_used,
            "search_scores": search_scores,
            "search_depths": search_depths,
                "search_scores": search_scores,
                "search_depths": search_depths,
                "opening_plies": len(opening or []),
                "novel_prefix": bool(novel_exit_ply),
                "novel_exit_ply": novel_exit_ply,
                "exited_novel_tree": exited_novel_tree,
                "move_temperatures": move_temperatures,
                "prefix_counts_at_explore": prefix_counts_at_explore,
                "exploration_quality_rejects": quality_rejects,
                "game_seed": game_seed,
                "engine_hash": engine_hash,
                "weights_hash": weights_hash,
            }
    if len(moves) >= MAX_PLIES:
        return {
            "game_id": game_id,
            "moves": moves,
            "outcome_p0": 0,
            "mixed": mixed,
            "current_is_p0": current_is_p0,
            "current_won": None,
            "aborted": False,
            "draw_reason": "max_plies",
            "plies": len(moves),
            "explored_moves": explored,
            "opening_plies": len(opening or []),
            "novel_prefix": bool(novel_exit_ply),
            "novel_exit_ply": novel_exit_ply,
            "exited_novel_tree": exited_novel_tree,
            "move_temperatures": move_temperatures,
            "prefix_counts_at_explore": prefix_counts_at_explore,
            "exploration_quality_rejects": quality_rejects,
            "game_seed": game_seed,
            "engine_hash": engine_hash,
            "weights_hash": weights_hash,
        }
    return {
        "game_id": game_id,
        "moves": moves,
        "outcome_p0": None,
        "mixed": mixed,
        "current_is_p0": current_is_p0,
        "current_won": None,
        "aborted": True,
        "abort_reason": "max_plies_or_no_move",
        "plies": len(moves),
        "explored_moves": explored,
        "opening_plies": len(opening or []),
        "novel_prefix": bool(novel_exit_ply),
        "novel_exit_ply": novel_exit_ply,
        "exited_novel_tree": exited_novel_tree,
        "move_temperatures": move_temperatures,
        "prefix_counts_at_explore": prefix_counts_at_explore,
        "exploration_quality_rejects": quality_rejects,
        "game_seed": game_seed,
        "engine_hash": engine_hash,
        "weights_hash": weights_hash,
    }


# Lines produced EARLIER IN THIS BATCH, shared across every worker process.
#
# Without this the DAG is frozen for the whole batch: `worker_prefix_index()`
# loads it from disk once per worker and never reloads, and `register_game` runs
# in the PARENT, into an overlay the workers never see. So eight workers spend
# 3,000 games deciding temperature against an identical stale snapshot -- a line
# worker 3 played at game 10 is still "novel" to worker 5 at game 2,900.
#
# It does not merely fail to diverge, it actively converges: temperature weights
# toward the continuations LEAST played in that snapshot, and all eight workers
# read the same frozen counts, so they are steered toward the same under-visited
# lines at the same time. That is the mechanism that kept the corpus at 7 root
# moves with two lines covering 99.6%.
# The shared channel is an APPEND-ONLY LIST, synced once per game, not a dict
# read per ply. A Manager dict consulted inside the move loop costs one IPC
# round trip through a single server process for every ply of every worker --
# measured 4.68s/game against a 1.42s/game baseline, a 3.3x slowdown, with the
# box only ~10% busy because all 8 workers were serialised behind that one
# server. Two calls per game (drain new keys, append mine) is ~86x less traffic
# and keeps every lookup in local memory.
_LIVE_LIST: Any | None = None          # shared, append-only list of prefix keys
_LIVE_COUNTS: dict[str, int] = {}      # local materialisation, per worker
_LIVE_IDX = [0]                        # how much of the shared list we consumed


def _init_worker(live) -> None:
    """Pool initializer: hand every worker the shared live-prefix channel."""
    global _LIVE_LIST
    _LIVE_LIST = live


def _sync_live() -> None:
    """Pull prefixes other workers appended since our last game. One IPC call."""
    if _LIVE_LIST is None:
        return
    try:
        start = _LIVE_IDX[0]
        fresh = _LIVE_LIST[start:]
    except Exception:
        return
    if not fresh:
        return
    _LIVE_IDX[0] = start + len(fresh)
    for k in fresh:
        _LIVE_COUNTS[k] = _LIVE_COUNTS.get(k, 0) + 1


class LivePrefixView:
    """The on-disk DAG plus the lines this batch has already produced.

    Only `is_known` and `occurrence_count` are augmented -- those are what drive
    temperature. `book_move` stays on the base DAG: the first BOOK_PLIES are
    sampled from recorded continuations, which the historical DAG already covers
    densely, and mixing half-formed in-batch lines into book selection would
    trade a real distribution for a noisy one.
    """

    __slots__ = ("_base",)

    def __init__(self, base):
        self._base = base

    @staticmethod
    def _key(moves) -> str:
        return "/".join(moves)

    # Both lookups hit a LOCAL dict. They run inside the move loop, so anything
    # that crosses a process boundary here costs the whole batch.
    def is_known(self, moves) -> bool:
        if self._base is not None and self._base.is_known(moves):
            return True
        return self._key(moves) in _LIVE_COUNTS

    def occurrence_count(self, moves) -> int:
        n = self._base.occurrence_count(moves) if self._base is not None else 0
        return int(n) + _LIVE_COUNTS.get(self._key(moves), 0)

    def book_move(self, moves, rng):
        return self._base.book_move(moves, rng) if self._base is not None else None

    def publish(self, moves, max_depth: int = 24) -> None:
        """Make this game's opening visible to every other worker immediately.

        Capped at the DAG's own max_depth: past that, temperature is off and the
        prefix would never be consulted, so storing it is pure IPC cost.
        Counts are read-modify-write and therefore approximate under races --
        that is fine, they only weight a sampling distribution.
        """
        if not moves:
            return
        keys = [self._key(moves[:i])
                for i in range(1, min(len(moves), max_depth) + 1)]
        for k in keys:                      # visible to THIS worker at once
            _LIVE_COUNTS[k] = _LIVE_COUNTS.get(k, 0) + 1
        if _LIVE_LIST is None:
            return
        try:
            _LIVE_LIST.extend(keys)         # one IPC call, not one per prefix
        except Exception:
            pass


# One EngineSession per WEIGHTS FILE per worker process, kept alive for the
# life of the worker. There are only two distinct weight files in a batch
# (current and previous), so this caps at 2 engines per worker.
_SESSION_CACHE: dict[str, EngineSession] = {}


def _session_for(weights: Path) -> EngineSession:
    """Warm session for these weights, respawned only if the engine died."""
    key = str(Path(weights).resolve())
    sess = _SESSION_CACHE.get(key)
    if sess is not None:
        if sess.alive():
            return sess
        # A crashed engine must not be reused, and must not be left behind
        # holding a pipe: that is how a worker silently stops producing games
        # while the pool keeps handing it work.
        try:
            sess.close()
        except Exception:
            pass
        _SESSION_CACHE.pop(key, None)
    sess = EngineSession(ENGINE_BIN, weights, pondering=False)
    _SESSION_CACHE[key] = sess
    return sess


def _worker_sessions(w_p0: Path, w_p1: Path) -> GameSessions:
    """Warm session pair for one game.

    `reset()` clears the previous game's state; without it the engine keeps the
    last game's move history and `sync` would extend it instead of replacing it.
    When both sides use the same weights the SAME session object is handed to
    both — that is correct here because the two sides never think at once, and
    `play_one_game` syncs the full move list before every search.
    """
    s0 = _session_for(w_p0)
    s1 = s0 if str(Path(w_p1).resolve()) == str(Path(w_p0).resolve()) \
        else _session_for(w_p1)
    for s in ({id(s0): s0, id(s1): s1}).values():
        try:
            s.reset()
        except Exception:
            pass
    return GameSessions(p0=s0, p1=s1)


def _worker(args: tuple) -> dict:
    seed, game_idx, time_sec, current, previous, p_same_net, nodes = args
    # Mix in entropy that differs per RUN, not just per game index. With the
    # default seed=0 that main() never overrides, game i drew the SAME opening in
    # every batch, so batch 1 filled the line-hash store and every later batch was
    # 99%+ duplicates -- acceptance fell to 0.8% and looked like collision decay.
    rng = random.Random((seed + game_idx) * 1_000_003 ^ _RUN_ENTROPY)
    mixed = rng.random() >= p_same_net  # p_same_net=0.7 -> 30% current vs previous
    if not mixed:
        w_p0 = w_p1 = current
        current_is_p0 = True
    else:
        current_is_p0 = rng.random() < 0.5
        if current_is_p0:
            w_p0, w_p1 = current, previous
        else:
            w_p0, w_p1 = previous, current
    gid = f"overnight_{int(time.time())}_{game_idx:05d}"

    # Diversity comes from TEMPERATURE ON KNOWN BRANCHES of the game DAG, not
    # from a random prefix. Every game starts at startpos; while the line so far
    # is a prefix the corpus already contains, the mover samples among candidate
    # moves the net scores within `max_loss_cp` of best, weighted toward the
    # ones we have played least. The first time the line leaves the DAG,
    # `temperature_for_move` returns novel_prefix_temperature (0.0) and the rest
    # of the game is played out straight.
    #
    # The random pawn+wall prefix this replaces did produce unique lines, but by
    # constructing positions real play never reaches -- measured 45.0/55.0 P0/P1
    # against 49.4/50.6 for the rest of the corpus, i.e. the openings themselves
    # were unbalanced, and the net was being trained on them as if they were.
    # Wrap the frozen per-worker DAG so temperature also sees the lines other
    # workers produced seconds ago, not just what was on disk at process start.
    _sync_live()          # one IPC call per game, before any lookup
    prefix_index = LivePrefixView(worker_prefix_index())
    opening_cfg = OpeningExplorationConfig(enabled=True)

    # One warm engine per side for the whole game. Without this the game falls
    # back to a `titanium genmove` subprocess, which is not a subcommand -- the
    # engine prints usage, the game yields no moves, and the result is discarded
    # by the `if r["moves"]` guard downstream. That is why this harness reported
    # games it never played.
    #
    # The sessions are cached PER WORKER PROCESS and reused for every game that
    # worker plays, rather than spawned and closed per game. `_worker` is called
    # once per game, so creating them here meant two engine spawns per game --
    # 6,000 cold starts per 3,000-game cycle, each reloading the net. At 10ms a
    # move a 62-ply game is ~0.6s of search, so startup dominated completely:
    # measured 0-1 engines alive at any instant with --threads 8, and 15-23% CPU
    # on a 4-core box. Reusing them keeps 2 engines per worker alive, so 8
    # workers hold 16 live processes and 8 games are genuinely in flight.
    sessions = _worker_sessions(w_p0, w_p1)
    result = play_one_game(gid, time_sec, w_p0, w_p1, mixed, current_is_p0,
                           sessions=sessions,
                           nodes=nodes,
                           opening_exploration=opening_cfg,
                           prefix_index=prefix_index,
                           rng=rng)
    # Publish BEFORE returning, not after the parent accepts the game: the
    # parent's register_game only updates the parent, and a game still in the
    # results queue is a line the other seven workers are free to replay.
    try:
        prefix_index.publish(result.get("moves") or [])
    except Exception:
        pass
    return result


@dataclass
class SelfPlayStats:
    games: int = 0
    mixed_games: int = 0
    current_wins: int = 0
    current_losses: int = 0
    draws: int = 0

    @property
    def current_win_rate(self) -> float:
        d = self.current_wins + self.current_losses
        return self.current_wins / d if d else 0.5

    def saturated(self, min_games: int = 32, threshold: float = 0.45) -> bool:
        if self.mixed_games < min_games:
            return False
        return self.current_win_rate < threshold


def run_batch(
    *,
    n_games: int,
    threads: int,
    time_sec: float,
    current: Path,
    previous: Path,
    p_same_net: float = 0.7,
    write_db: bool = True,
    seed: int = 0,
    nodes: int | None = None,
    games_db_path: Path = GAMES_DB_PATH,
    labels_db_path: Path = LABELS_DB_PATH,
) -> tuple[SelfPlayStats, list[dict]]:
    if not ENGINE_BIN.is_file():
        raise FileNotFoundError(f"engine missing: {ENGINE_BIN}")
    if not current.is_file():
        raise FileNotFoundError(f"current weights missing: {current}")

    prev = previous if previous.is_file() else current
    tasks = [(seed, i, time_sec, current, prev, p_same_net, nodes) for i in range(n_games)]

    ctx = mp.get_context("spawn")
    with ctx.Manager() as mgr:
        live = mgr.list()
        with ctx.Pool(processes=threads, initializer=_init_worker,
                      initargs=(live,)) as pool:
            results = pool.map(_worker, tasks)

    stats = SelfPlayStats()
    db_batch = []
    for r in results:
        stats.games += 1
        if r.get("aborted"):
            continue
        if r["mixed"]:
            stats.mixed_games += 1
            if r["current_won"] is True:
                stats.current_wins += 1
            elif r["current_won"] is False:
                stats.current_losses += 1
            else:
                stats.draws += 1
        if r["moves"] and write_db:
            src = "overnight_mixed" if r["mixed"] else "overnight_selfplay"
            db_batch.append((r["game_id"], r["moves"], r["outcome_p0"], None, src))

    if write_db and db_batch:
        games_db = open_db(games_db_path, GAMES_SCHEMA)
        labels_db = open_db(labels_db_path, LABELS_SCHEMA)
        written_games, _written_positions, _written_labels = write_batch(
            games_db,
            labels_db,
            db_batch,
            chunk_size=64,
            workers=1,
        )
        games_db.close()
        labels_db.close()
        if written_games != len(db_batch):
            print(
                f"  engine eval-batch accepted {written_games}/{len(db_batch)} generated games",
                flush=True,
            )

    return stats, results


def run_batch_streaming(
    *,
    n_games: int,
    threads: int,
    time_sec: float,
    current: Path,
    previous: Path,
    p_same_net: float = 0.7,
    seed: int = 0,
    nodes: int | None = None,
    games_db_path: Path = GAMES_DB_PATH,
    labels_db_path: Path = LABELS_DB_PATH,
) -> tuple[SelfPlayStats, list[dict]]:
    """Like run_batch but commits each finished game to games.db immediately."""
    if not ENGINE_BIN.is_file():
        raise FileNotFoundError(f"engine missing: {ENGINE_BIN}")
    if not current.is_file():
        raise FileNotFoundError(f"current weights missing: {current}")

    prev = previous if previous.is_file() else (DEFAULT_FROZEN if DEFAULT_FROZEN.is_file() else current)
    tasks = [(seed, i, time_sec, current, prev, p_same_net, nodes) for i in range(n_games)]

    games_db = open_db(games_db_path, GAMES_SCHEMA)
    labels_db = open_db(labels_db_path, LABELS_SCHEMA)
    stats = SelfPlayStats()
    results: list[dict] = []

    # The DAG is written from the PARENT only: eight worker processes issuing
    # `register_game` against one sqlite file serialise on the write lock and
    # spend the run retrying. Workers read; the parent writes.
    index_writer = worker_prefix_index()
    explored_total = 0
    novel_exits = 0
    new_prefixes = 0
    last_saved = [0]

    ctx = mp.get_context("spawn")
    live_mgr = ctx.Manager()
    live_prefixes = live_mgr.list()
    with ctx.Pool(processes=threads, initializer=_init_worker,
                  initargs=(live_prefixes,)) as pool:
        for r in pool.imap_unordered(_worker, tasks):
            results.append(r)
            stats.games += 1
            explored_total += r.get("explored_moves") or 0
            if r.get("exited_novel_tree"):
                novel_exits += 1
            if r.get("aborted"):
                print(
                    f"  game {stats.games}/{n_games} aborted "
                    f"plies={r['plies']} mixed={r['mixed']} reason={r.get('abort_reason')}",
                    flush=True,
                )
                continue
            if r["mixed"]:
                stats.mixed_games += 1
                if r["current_won"] is True:
                    stats.current_wins += 1
                elif r["current_won"] is False:
                    stats.current_losses += 1
                else:
                    stats.draws += 1
            if r["moves"]:
                src = "overnight_mixed" if r["mixed"] else "overnight_selfplay"
                # Per-ply search root score -> [-1,+1], aligned to the move list.
                # Plies played from the BOOK have no search behind them, so they
                # get None and no search label: recording a value the engine
                # never computed is how this corpus acquired fabricated data.
                sv: list[float | None] = [None] * len(r["moves"])
                for ply_idx, cp in (r.get("search_scores") or []):
                    if 0 <= ply_idx < len(sv):
                        sv[ply_idx] = stm_from_eval_cp(cp)
                written_games, _written_positions, _written_labels = write_batch(
                    games_db, labels_db,
                    [(r["game_id"], r["moves"], r["outcome_p0"], sv, src)],
                    chunk_size=512,
                    workers=1,
                    value_label_kind="search",
                )
                if written_games > 0:
                    # Fold the accepted game back into the DAG, so the line it just
                    # played is "known" for the next game and temperature keeps
                    # pushing outward instead of re-exploring the same branch.
                    if index_writer is not None:
                        try:
                            # OpeningDag.register_game returns the COUNT of nodes
                            # it created; opening_prefix_index returned a list of
                            # them. Wrapping this in len() raised on every game,
                            # so the DAG never grew and the tree could not widen.
                            new_prefixes += int(index_writer.register_game(
                                r["moves"], r["outcome_p0"], source=src))
                            # Persist periodically, not just at the end. Games,
                            # labels and feature vectors are already committed
                            # per game; the DAG was the one thing a Ctrl-C threw
                            # away, losing every opening line the batch found.
                            if new_prefixes - last_saved[0] >= 500:
                                try:
                                    index_writer.save()
                                except Exception as exc:
                                    print(f"  WARNING: periodic DAG save failed: {exc}",
                                          flush=True)
                                finally:
                                    # Advance the watermark whether or not the save
                                    # worked. Advancing only on success meant that
                                    # once a batch passed 500 prefixes and the save
                                    # started failing, EVERY later game re-attempted
                                    # a full serialisation of the 390k-node DAG --
                                    # measured 0.20-0.26s each, in the single parent
                                    # thread that also writes the DB. That is the
                                    # mid-cycle throughput halving (52/min -> 23/min)
                                    # visible in every cycle. A failing save must
                                    # cost one attempt per 500 prefixes, not one per
                                    # game.
                                    last_saved[0] = new_prefixes
                        except Exception as exc:
                            print(f"  WARNING: prefix index register failed: {exc}", flush=True)
                    print(
                        f"  game {stats.games}/{n_games}  plies={r['plies']}  mixed={r['mixed']}"
                        f"  book={r.get('book_moves', 0)}"
                        f"  explored={r.get('explored_moves', 0)}"
                        f"  novel_exit_ply={r.get('novel_exit_ply')}",
                        flush=True,
                    )
                else:
                    print(
                        f"  game {stats.games}/{n_games} rejected by engine eval-batch "
                        f"plies={r['plies']} mixed={r['mixed']}",
                        flush=True,
                    )

    games_db.close()
    labels_db.close()

    # Persist the DAG. register_game only appends to an in-memory overlay, so
    # without this the lines this batch discovered vanish when the process
    # exits and the tree can never widen across runs -- the batch would explore,
    # report that it explored, and leave nothing behind.
    if index_writer is not None and new_prefixes:
        try:
            # NOT `stats` -- that name already holds the SelfPlayStats this
            # function returns, and shadowing it made the caller crash on
            # `stats.games` after a successful batch.
            dag_stats = index_writer.save()
            print(f"opening DAG saved: {dag_stats}", flush=True)
        except Exception as exc:
            print(f"ERROR: opening DAG save failed ({exc}); this batch's new "
                  f"lines are LOST and the tree did not widen", flush=True)

    # Fail LOUD, not open. A run that explored nothing produced one line N times;
    # every component in this pipeline that broke did so by reporting success
    # while doing nothing, and this is the check that would have caught it.
    print(
        f"\nopening exploration: {explored_total} sampled moves over {stats.games} games "
        f"({explored_total / max(stats.games, 1):.2f}/game), "
        f"{novel_exits} games left the known DAG, "
        f"{new_prefixes} new prefixes registered",
        flush=True,
    )
    if index_writer is None:
        print("ERROR: no opening prefix index -- every game was deterministic. "
              "Build it with: py -3.12 training/opening_prefix_index.py --rebuild", flush=True)
    elif explored_total == 0:
        print("ERROR: temperature never fired. Games are deterministic and this batch "
              "is worth nothing; do not treat it as generation.", flush=True)

    return stats, results


def main() -> int:
    from prep_guard import guard_real_work

    guard_real_work("corpus_generation", detail="self_play_overnight.py")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games", type=int, default=512)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--time", type=float, default=4.0)
    # Node budget instead of a clock. Preferred for generation: with 8
    # workers a fixed move time gives fewer nodes whenever the box is busy,
    # so label quality silently tracks machine load. A node budget is
    # load-invariant, so every game in the corpus got the same search.
    # Requires an engine with the node-budget implementation (683fc79);
    # before it, an unknown budget fell through to a silent ~4s search.
    ap.add_argument("--nodes", type=int, default=None,
                    help="fixed node budget per move; overrides --time")
    ap.add_argument("--current", type=Path, default=DEFAULT_CURRENT)
    ap.add_argument("--previous", type=Path, default=DEFAULT_PREVIOUS)
    ap.add_argument("--same-net-pct", type=float, default=0.7)
    ap.add_argument("--stream-db", action="store_true", help="Write each game to DB as it finishes")
    ap.add_argument("--no-db", action="store_true")
    ap.add_argument("--games-db", type=Path, default=GAMES_DB_PATH,
                    help="SQLite games DB to write (default: canonical games.db)")
    ap.add_argument("--labels-db", type=Path, default=LABELS_DB_PATH,
                    help="SQLite labels DB to write (default: canonical labels.db)")
    ap.add_argument("--out", type=Path, default=_TRAINING / "data" / "overnight_selfplay_last.json")
    args = ap.parse_args()

    if args.stream_db:
        stats, results = run_batch_streaming(
            n_games=args.games,
            threads=args.threads,
            time_sec=args.time,
            nodes=args.nodes,
            current=args.current,
            previous=args.previous,
            p_same_net=args.same_net_pct,
            games_db_path=args.games_db,
            labels_db_path=args.labels_db,
        )
    else:
        stats, results = run_batch(
            n_games=args.games,
            threads=args.threads,
            time_sec=args.time,
            nodes=args.nodes,
            current=args.current,
            previous=args.previous,
            p_same_net=args.same_net_pct,
            write_db=not args.no_db,
            games_db_path=args.games_db,
            labels_db_path=args.labels_db,
        )
    report = {
        "games": stats.games,
        "mixed_games": stats.mixed_games,
        "current_wins": stats.current_wins,
        "current_losses": stats.current_losses,
        "current_win_rate": stats.current_win_rate,
        "saturated": stats.saturated(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
