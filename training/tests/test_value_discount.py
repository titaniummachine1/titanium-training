"""Distance-to-terminal outcome discount.

`target = winner_sign * gamma^(total_plies - 1 - ply)` -- Claustrophobia's
`selfplay.value_discount`, production gamma 0.99. Motivation: 63.5% of our cache
targets are hard 0.0/1.0 because every position of a won game is labelled a
certain win.

The two things that make this dangerous, both pinned below:
  1. It MUST be applied per game observation, before labels aggregate by
     pos_key. After aggregation the ply is gone and a discount would invent one.
  2. `pick_outcome_near_engine` used to resolve conflicts by MAGNITUDE, which
     silently walks a discounted target back toward the undiscounted value.
"""

from __future__ import annotations

import pytest

from label_resolution import (discount_outcome, merge_outcome_sample,
                              pick_outcome_near_engine)


# ── the formula ───────────────────────────────────────────────────────────────

def test_gamma_one_is_an_exact_noop():
    """The default must not perturb a single label, bit for bit."""
    for v in (1.0, -1.0, 0.0, 0.375, -0.9):
        for ply, total in ((0, 60), (17, 18), (5, 100)):
            assert discount_outcome(v, ply, total, 1.0) == v


def test_terminal_position_is_undiscounted():
    """At the last ply the exponent is 0, so a win is still a full win."""
    assert discount_outcome(1.0, 59, 60, 0.99) == pytest.approx(1.0)
    assert discount_outcome(-1.0, 0, 1, 0.99) == pytest.approx(-1.0)


def test_matches_claustrophobia_reference_values():
    """gamma=0.99 at 20/40/80/100 plies from the end."""
    g = 0.99
    for plies_out, expected in ((20, 0.818), (40, 0.669), (80, 0.448), (100, 0.366)):
        total = plies_out + 1
        assert discount_outcome(1.0, 0, total, g) == pytest.approx(expected, abs=1e-3)


def test_sign_is_preserved_and_magnitude_only_shrinks():
    g = 0.99
    for ply in range(0, 60, 7):
        won = discount_outcome(1.0, ply, 60, g)
        lost = discount_outcome(-1.0, ply, 60, g)
        assert won > 0.0 and lost < 0.0
        assert abs(won) <= 1.0 and abs(lost) <= 1.0
        assert won == pytest.approx(-lost)


def test_winning_sooner_outranks_winning_later():
    """The entire point: convert, do not shuffle."""
    quick = discount_outcome(1.0, 0, 21, 0.99)    # win 20 plies out
    slow = discount_outcome(1.0, 0, 81, 0.99)     # win 80 plies out
    assert quick > slow


def test_rejects_a_ply_past_the_end():
    """A negative exponent means the ply did not come from the game walk."""
    with pytest.raises(ValueError, match="past the end"):
        discount_outcome(1.0, 60, 60, 0.99)


@pytest.mark.parametrize("bad", [0.0, -0.5, 1.5])
def test_rejects_out_of_range_gamma(bad):
    with pytest.raises(ValueError, match="gamma"):
        discount_outcome(1.0, 0, 10, bad)


# ── order of operations ───────────────────────────────────────────────────────

def test_discount_before_aggregation_differs_from_after():
    """Pins the bug this ordering exists to prevent.

    One position, seen at ply 10 of a 60-ply win and ply 50 of a 60-ply win.
    Correct: discount each observation, then average. Wrong: average, then
    discount by some single ply -- which invents a ply the position never had.
    """
    g = 0.99
    a = discount_outcome(1.0, 10, 60, g)
    b = discount_outcome(1.0, 50, 60, g)
    correct = merge_outcome_sample(a, 1, b)

    aggregated_first = merge_outcome_sample(1.0, 1, 1.0)      # == 1.0
    wrong = discount_outcome(aggregated_first, 10, 60, g)

    assert correct != pytest.approx(wrong, abs=1e-6)
    assert min(a, b) <= correct <= max(a, b)


def test_import_applies_the_discount_inside_the_game_walk():
    """The call must sit where the real ply and real game length are in scope."""
    import ast
    import inspect
    from pathlib import Path

    src = Path(inspect.getsourcefile(merge_outcome_sample)).parent / "db_import.py"
    tree = ast.parse(src.read_text(encoding="utf-8", errors="replace"))

    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call)
             and getattr(n.func, "id", None) == "discount_outcome"]
    assert len(calls) == 1, (
        f"expected exactly one discount_outcome call in db_import.py, found "
        f"{len(calls)}. More than one means a second, un-audited discount site."
    )

    args = calls[0].args
    assert len(args) == 4, "discount_outcome must be called with all four arguments"
    # args[1] is the ply, args[2] the game length: both must come from the walk,
    # never from a row index or a stored column.
    assert getattr(args[1], "id", None) == "k", (
        "the ply argument must be the game walk's loop variable `k`"
    )
    assert isinstance(args[2], ast.Call) and getattr(args[2].func, "id", None) == "len", (
        "the length argument must be len(moves) from the game being imported"
    )


def test_discount_is_off_by_default():
    """Nothing changes until someone deliberately sets the env var.

    Read from source rather than importing db_import: it pulls in turso_local,
    which is not importable in a bare test environment. The default is the whole
    safety property here, so it gets checked without that dependency.
    """
    import inspect
    import re
    from pathlib import Path

    src = (Path(inspect.getsourcefile(merge_outcome_sample)).parent
           / "db_import.py").read_text(encoding="utf-8", errors="replace")

    m = re.search(r'os\.environ\.get\(\s*"VALUE_DISCOUNT_GAMMA"\s*,\s*"([^"]+)"\s*\)', src)
    assert m, "db_import.py no longer reads VALUE_DISCOUNT_GAMMA with a default"
    assert float(m.group(1)) == 1.0, (
        f"the default discount is {m.group(1)}, not 1.0. Any other value means a "
        f"plain re-import silently rewrites every outcome label."
    )


# ── the merge that discounting breaks ─────────────────────────────────────────

def test_anchor_merge_does_not_inflate_a_discounted_target():
    """REGRESSION: the old rule preferred the value closest to ±1.

    Two observations of a won position, both agreeing the same side won, at
    different distances from the end. The anchor confirms that side. The old
    magnitude-based rule returned the LARGER one, undoing the discount; the
    merge must stay inside the range of what was actually observed.
    """
    near_end = discount_outcome(1.0, 55, 60, 0.99)   # ~0.956
    far_out = discount_outcome(1.0, 5, 60, 0.99)     # ~0.578

    got = pick_outcome_near_engine(far_out, near_end, 0.9, prior_n=1)

    assert got != pytest.approx(near_end), (
        "merge returned the least-discounted sample -- the magnitude-based "
        "rule is back and it cancels the discount"
    )
    assert min(far_out, near_end) <= got <= max(far_out, near_end)


def test_anchor_still_arbitrates_genuine_disagreement():
    """Its actual job -- picking a winner -- must survive, on sign alone."""
    assert pick_outcome_near_engine(-1.0, 1.0, 0.9, prior_n=1) == pytest.approx(1.0)
    assert pick_outcome_near_engine(1.0, -1.0, -0.9, prior_n=1) == pytest.approx(-1.0)


def test_anchor_preserves_the_winning_samples_magnitude():
    """Sign resolves the conflict; the discount owns the magnitude."""
    disc = discount_outcome(1.0, 5, 60, 0.99)
    assert pick_outcome_near_engine(-1.0, disc, 0.9, prior_n=1) == pytest.approx(disc)


def test_weak_anchor_still_falls_back_to_the_running_mean():
    got = pick_outcome_near_engine(1.0, -1.0, 0.0, prior_n=1)
    assert got == pytest.approx(0.0)
