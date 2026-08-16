#!/usr/bin/env python3
"""Strength gate: a trained net vs the shipped net, same engine binary.

Replaces the `genmove` subprocess path in `match_eval.py`, which was broken:
`titanium genmove` is not a subcommand, so the engine printed its usage text and
exited 0, and the caller appended the last help line as if it were a move. Games
therefore always ran to the 200-ply cap and were scored draws, at every time
control. No strength number produced that way meant anything.

This drives the engine over the same persistent stdio session `self_play_overnight`
uses, which is the interface that actually works.

Only the WEIGHTS differ between the two sides -- same binary, same search, same
time control -- so a result is attributable to the net and nothing else.

  python training/gate_net_vs_main.py --games 200 --ms 10
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

_TRAINING = Path(__file__).resolve().parent
if str(_TRAINING) not in sys.path:
    sys.path.insert(0, str(_TRAINING))

from engine_session import EngineSession  # noqa: E402
from titanium_training.paths import ENGINE_BIN, WEIGHTS_BIN  # noqa: E402


def check_winner(moves: list[str]) -> int | None:
    """0 = P0 reached row 9, 1 = P1 reached row 1, None = still running."""
    if not moves:
        return None
    last = moves[-1]
    if last[-1] in ("h", "v"):
        return None
    mover = (len(moves) - 1) % 2
    if mover == 0 and last[-1] == "9":
        return 0
    if mover == 1 and last[-1] == "1":
        return 1
    return None


def wilson_lower_bound(wins: float, n: int, z: float = 1.96) -> float:
    """Lower bound on the score rate. The ledger requires an interval, not a point."""
    if n == 0:
        return 0.0
    p = wins / n
    d = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return (centre - margin) / d


def random_opening(rng, plies: int) -> list[str]:
    """A short random legal prefix, so the gate is not one position replayed.

    Without this every game starts from startpos and a near-deterministic search
    replays the same handful of games -- which is exactly what made the
    identical-weights control read 0.225 instead of ~0.5.

    Legality is established by REPLAYING each candidate through the same
    PositionState the rest of the pipeline uses, not by asking the engine.
    `titanium moves` ignores its arguments and returns the STARTPOS list at
    every ply (fixed on branch fix/moves-cli-args, but not in the binary any
    given run is gating), so drawing from it produced prefixes that are illegal
    past ply 1. `sync` then failed, `play_game` returned None, and every game
    was scored an unresolved draw -- a gate that reports a number while playing
    nothing.
    """
    from titanium_training.store.state import PositionState, apply_move

    def replay(line: list[str]) -> bool:
        state = PositionState.initial()
        try:
            for mv in line:
                state = apply_move(state, mv)
        except Exception:
            return False
        return True

    moves: list[str] = []
    attempts = 0
    while len(moves) < plies and attempts < plies * 8:
        attempts += 1
        if rng.random() < 0.45:
            cand = (f"{chr(ord('a') + rng.randrange(8))}"
                    f"{rng.randrange(8) + 1}"
                    f"{rng.choice('hv')}")
        else:
            cand = f"{chr(ord('a') + rng.randrange(9))}{rng.randrange(9) + 1}"
        trial = moves + [cand]
        if not replay(trial):
            continue
        if check_winner(trial) is not None:
            continue
        moves = trial
    return moves


def play_game(sa: EngineSession, sb: EngineSession, a_is_p0: bool,
              time_sec: float, max_plies: int,
              opening: list[str] | None = None) -> tuple[int | None, int]:
    """Returns (winner_side: 0=A,1=B,None=unresolved, plies)."""
    # Clear TT / killers / dist LRU between games. `sync` deliberately PRESERVES
    # warm state, which is right inside a game and wrong across games: without
    # this, game N inherits game N-1's tables and the games are not independent
    # samples.
    sa.reset()
    sb.reset()
    moves: list[str] = list(opening or [])
    for ply in range(len(moves), max_plies):
        mover_is_p0 = (ply % 2 == 0)
        sess = sa if (mover_is_p0 == a_is_p0) else sb
        if not sess.sync(moves):
            return None, ply
        mv = sess.go(time_sec)
        if not mv:
            return None, ply
        moves.append(mv)
        w = check_winner(moves)
        if w is not None:
            # w is a SEAT (0=P0/1=P1); convert to side (0=A/1=B).
            a_won = (w == 0) == a_is_p0
            return (0 if a_won else 1), ply + 1
    return None, max_plies


def main() -> int:
    from prep_guard import guard_real_work
    guard_real_work("candidate_gating", detail="gate_net_vs_main.py")

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate", type=Path, required=True,
                    help="Trained weights (side A)")
    ap.add_argument("--baseline", type=Path, default=WEIGHTS_BIN,
                    help="Shipped weights (side B; default engine/src/weights/net_weights.bin)")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--ms", type=float, default=10.0, help="Milliseconds per move")
    ap.add_argument("--max-plies", type=int, default=300)
    ap.add_argument("--opening-plies", type=int, default=6,
                    help="Random legal opening prefix; each opening is played TWICE "
                         "with colours reversed so opening bias cancels exactly")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--log", type=Path, default=_TRAINING / "data" / "gate_net_vs_main.log")
    args = ap.parse_args()

    if not args.candidate.is_file():
        print(f"ERROR: candidate weights not found: {args.candidate}")
        return 2
    if not args.baseline.is_file():
        print(f"ERROR: baseline weights not found: {args.baseline}")
        return 2

    time_sec = args.ms / 1000.0
    print(f"Gate: A=candidate({args.candidate.name}) vs B=baseline({args.baseline.name})")
    print(f"      {args.games} games @ {args.ms:g} ms/move, no pondering, colours alternate")
    print(f"      engine: {ENGINE_BIN}")

    # One session per side, reused across games: weights load once at process
    # start, so a per-move subprocess cannot smear cold-start cost into the
    # time control.
    sa = EngineSession(ENGINE_BIN, args.candidate, pondering=False)
    sb = EngineSession(ENGINE_BIN, args.baseline, pondering=False)

    import random
    rng = random.Random(args.seed)
    a_w = b_w = draws = 0
    unresolved = 0
    opening: list[str] = []
    t0 = time.perf_counter()
    args.log.parent.mkdir(parents=True, exist_ok=True)
    logf = args.log.open("a", encoding="utf-8")
    try:
        for g in range(1, args.games + 1):
            a_is_p0 = (g % 2 == 1)
            # New opening on odd games; the even game replays it with colours
            # swapped, so any advantage baked into the opening is shared.
            if a_is_p0:
                opening = random_opening(rng, args.opening_plies) if args.opening_plies else []
            winner, plies = play_game(sa, sb, a_is_p0, time_sec, args.max_plies, opening)
            if winner == 0:
                a_w += 1; tag = "A"
            elif winner == 1:
                b_w += 1; tag = "B"
            else:
                draws += 1; unresolved += 1; tag = "unresolved"
            n = a_w + b_w + draws
            score = a_w + 0.5 * draws
            rate = score / n
            lb = wilson_lower_bound(score, n)
            line = (f"game {g:5d}  {tag:10s} A={a_w} B={b_w} D={draws}  "
                    f"rate={rate:.3f} lb95={lb:.3f}  plies={plies}")
            print(line, flush=True)
            logf.write(line + "\n"); logf.flush()
    finally:
        sa.close(); sb.close(); logf.close()

    n = a_w + b_w + draws
    score = a_w + 0.5 * draws
    rate = score / max(n, 1)
    lb = wilson_lower_bound(score, n)
    elapsed = time.perf_counter() - t0
    print(f"\nFinal: A={a_w} B={b_w} D={draws} over {n} games in {elapsed:.0f}s")
    print(f"score rate={rate:.4f}  Wilson lb95={lb:.4f}")
    if unresolved:
        print(f"WARNING: {unresolved} games hit the {args.max_plies}-ply cap and are "
              f"counted as draws; a high count means the time control is too short "
              f"to resolve games and the gate is measuring little.")
    # Ledger convention: a claim needs the lower bound above 0.5, not the point estimate.
    if lb > 0.5:
        print("VERDICT: candidate is STRONGER (95% lower bound above even)")
        return 0
    if rate < 0.5:
        print("VERDICT: candidate is not stronger (point estimate below even)")
        return 1
    print("VERDICT: NO DECISION at this sample size (lower bound straddles even)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
