"""Halt the flywheel when the candidate is getting steadily WORSE.

`cycle_metrics.gate_elo` had been recorded all along. Nothing ever read it as a
SERIES, so on 2026-08-22 the loop had run four cycles at -16.7, -17.4, -36.3 and
-64.7 Elo against the champion, reported each one as a routine "beat nobody",
and would have gone on forever at ~170 minutes a cycle.

Why it compounds rather than wobbles: `--patience` seeds the next cycle from the
FAILED candidate ("trains ON this candidate, not from the champion"). That is
right when the training signal is good, and a downward ratchet when it is not --
each cycle inherits the previous drift and adds its own.

A single bad cycle is noise: at 1000 games the Elo error bar is roughly +-22.
Three consecutive strictly-decreasing results whose total decline clears 25 Elo
is a trend. At 170 minutes per cycle, "warn and continue" is the expensive
choice, so this halts.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

DECLINE_CYCLES = 3
DECLINE_ELO = 25.0


class DecliningCandidates(RuntimeError):
    """The last few champion matches march downward."""


def check_not_declining(metrics_db: str | Path) -> None:
    """Raise DecliningCandidates when the trend is unambiguously down.

    Reads the last DECLINE_CYCLES cycles that actually recorded a gate_elo,
    skipping cycles with none (generate-only, or halted before the gauntlet)
    rather than treating the gap as a reset.
    """
    db = Path(metrics_db)
    if not db.is_file():
        return
    con = sqlite3.connect(str(db))
    try:
        rows = con.execute(
            "SELECT cycle, gate_elo FROM cycle_metrics "
            "WHERE gate_elo IS NOT NULL ORDER BY cycle DESC LIMIT ?",
            (DECLINE_CYCLES,),
        ).fetchall()
    finally:
        con.close()

    if len(rows) < DECLINE_CYCLES:
        return
    rows = list(reversed(rows))
    elos = [float(e) for _, e in rows]
    strictly_down = all(b < a for a, b in zip(elos, elos[1:]))
    decline = elos[0] - elos[-1]
    if not (strictly_down and decline >= DECLINE_ELO):
        return

    series = "  ".join(f"cycle {c}: {e:+.1f}" for (c, _), e in zip(rows, elos))
    raise DecliningCandidates(
        f"""HALTING -- the candidate is getting steadily worse, not better.

    {series}
    {len(elos)} consecutive cycles strictly down, {decline:.1f} Elo total.

    That is beyond gate noise (~+-22 Elo at 1000 games), and it is the shape a
    bad training signal makes under --patience: each cycle is seeded from the
    previous FAILED candidate, so drift accumulates instead of resetting.

    Do NOT just raise --patience or restart. Check what the net is trained ON
    first -- TRAINING_RESET_BACKLOG.md 5b.0: the label source filter is a
    denylist that misses every *_search source, so ~42% of surviving labels are
    model opinion, including `titanium_champion_search` -- the champion's own
    search output. A student fitting its teacher converges toward the teacher
    and never past it, which is exactly this curve.

    The champion is safe: the ladder never promotes a worse net.""")
