"""The decline guard must fire on a real downward trend and stay quiet otherwise.

A guard nobody tested is a guard nobody can trust: this one HALTS a run that
costs ~170 minutes per cycle, so a false positive is expensive and a false
negative is what let four cycles degrade unnoticed.
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decline_guard import DecliningCandidates, check_not_declining  # noqa: E402


def _db(tmp_path: Path, elos: list[float | None]) -> Path:
    p = tmp_path / "m.db"
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE cycle_metrics(cycle INTEGER PRIMARY KEY, gate_elo REAL)")
    con.executemany(
        "INSERT INTO cycle_metrics VALUES(?,?)", list(enumerate(elos, start=1))
    )
    con.commit()
    con.close()
    return p


def _fires(tmp_path: Path, elos: list[float | None]) -> bool:
    try:
        check_not_declining(_db(tmp_path, elos))
        return False
    except DecliningCandidates:
        return True


@pytest.mark.parametrize(
    "name,elos,expected",
    [
        # The history that motivated this guard (cycles 4, 6, 7).
        ("the real regression", [-17.4, -36.3, -64.7], True),
        # Getting better must never halt.
        ("improving", [-64.7, -36.3, -17.4], False),
        # Wobble inside the ~+-22 Elo error bar is not a trend.
        ("flat noise", [-10.0, -12.0, -11.0], False),
        # Monotonic but only 10 Elo: under the threshold, still noise.
        ("small decline", [-10.0, -15.0, -20.0], False),
        # A WINNING candidate can still be on a downward trend worth halting.
        ("winning but sliding", [40.0, 20.0, 5.0], True),
        # Not enough evidence yet.
        ("two cycles only", [-20.0, -60.0], False),
    ],
)
def test_decline_guard(tmp_path, name, elos, expected):
    assert _fires(tmp_path, elos) is expected, name


def test_gaps_are_skipped_not_treated_as_a_reset(tmp_path):
    """A generate-only cycle records no gate_elo; that is a gap, not a reset.

    The real history had exactly this shape -- cycle 5 has no gate_elo between
    the declining cycles 4, 6 and 7 -- so a guard that reset on NULL would have
    stayed silent through the whole regression.
    """
    assert _fires(tmp_path, [-17.4, None, -36.3, -64.7]) is True


def test_missing_database_is_not_an_error(tmp_path):
    check_not_declining(tmp_path / "nope.db")
