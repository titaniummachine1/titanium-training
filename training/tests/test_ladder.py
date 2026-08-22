"""The promotion ladder: bar, pool, ratings, patience.

Every test here is a rule the loop used to get wrong. The old gate promoted on
`lb95 > 0.5` -- a proven +21 Elo in one cycle -- and DELETED anything that
missed, so three cycles of training work went in the bin. These pin the
replacement: a +5 Elo bar, a pool that never loses a net, a rating fit that
takes back a seat won on noise, and patience that carries a failed candidate
forward as the next seed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TRAINING = Path(__file__).resolve().parents[1]
if str(_TRAINING) not in sys.path:
    sys.path.insert(0, str(_TRAINING))

from ladder import (  # noqa: E402
    FAIL,
    MAX_SEED_DEFICIT,
    NEEDS_CONFIRM,
    PASS,
    Ladder,
    MatchResult,
    elo_to_score,
    rung_verdict,
    score_to_elo,
)


def _net(tmp_path: Path, name: str, fill: bytes) -> Path:
    p = tmp_path / f"{name}.bin"
    p.write_bytes(fill * 64)
    return p


def _ladder(tmp_path: Path, size: int = 4) -> Ladder:
    return Ladder(tmp_path / "ladder.db", tmp_path / "pool", size=size)


# -- Elo arithmetic ---------------------------------------------------------

def test_elo_score_roundtrip():
    for elo in (-200.0, -5.0, 0.0, 5.0, 21.0, 300.0):
        assert score_to_elo(elo_to_score(elo)) == pytest.approx(elo, abs=1e-6)


def test_even_is_zero_elo():
    assert score_to_elo(0.5) == pytest.approx(0.0, abs=1e-9)


def test_the_old_bar_was_21_elo_not_zero():
    """Why the ladder exists: `lb95 > 0.5` over 1000 games is not "any gain"."""
    res = MatchResult(w=531, l=469, d=0)
    assert res.lb95 > 0.5
    assert res.elo == pytest.approx(21.6, abs=1.0)
    # One game less and the "any improvement" gate rejects a +21 Elo net.
    assert MatchResult(w=530, l=470, d=0).lb95 < 0.5


def test_five_elo_bar_is_a_half_percent_of_score():
    assert elo_to_score(5.0) == pytest.approx(0.50719, abs=1e-4)


# -- the rung verdict -------------------------------------------------------

def test_below_the_bar_fails():
    assert rung_verdict(MatchResult(505, 495, 0), promote_elo=5.0) == FAIL


def test_clear_and_significant_passes_outright():
    assert rung_verdict(MatchResult(560, 440, 0), promote_elo=5.0) == PASS


def test_inside_the_noise_band_needs_confirmation():
    """0.521 is what the champion scored against ITSELF over 1000 games.

    It clears +5 Elo comfortably and means nothing, so it must not promote on
    one block.
    """
    res = MatchResult(521, 479, 0)
    assert res.elo > 5.0 and res.lb95 < 0.5
    assert rung_verdict(res, promote_elo=5.0) == NEEDS_CONFIRM


def test_zero_games_never_passes():
    assert rung_verdict(MatchResult(0, 0, 0), promote_elo=5.0) == FAIL


def test_pooling_two_blocks_adds_games_not_verdicts():
    a, b = MatchResult(521, 479, 0), MatchResult(480, 520, 0)
    assert rung_verdict(a, promote_elo=5.0) == NEEDS_CONFIRM
    both = a + b
    assert (both.w, both.l, both.n) == (1001, 999, 2000)
    # The second block drags the pooled result under the bar -- a best-of-two
    # would have promoted on the first.
    assert both.elo < 5.0


# -- the pool ---------------------------------------------------------------

def test_seed_is_rated_zero(tmp_path):
    lad = _ladder(tmp_path)
    lad.admit(_net(tmp_path, "seed", b"\x01"), 0, note="seed", is_seed=True)
    assert lad.champion().rating == pytest.approx(0.0, abs=1e-6)


def test_admit_copies_weights_into_the_pool(tmp_path):
    """The trainer wipes its out-dir every cycle; a referenced path would dangle."""
    lad = _ladder(tmp_path)
    src = _net(tmp_path, "cand", b"\x02")
    m = lad.admit(src, 1)
    src.unlink()
    assert m.path.is_file() and m.path.parent == tmp_path / "pool"


def test_pool_keeps_only_size_seats_but_deletes_nothing(tmp_path):
    lad = _ladder(tmp_path, size=2)
    seed = lad.admit(_net(tmp_path, "a", b"\x01"), 0, is_seed=True)
    b = lad.admit(_net(tmp_path, "b", b"\x02"), 1)
    c = lad.admit(_net(tmp_path, "c", b"\x03"), 2)
    lad.record_match(1, b.sha, seed.sha, MatchResult(700, 300, 0), "nodes:1000")
    lad.record_match(2, c.sha, seed.sha, MatchResult(600, 400, 0), "nodes:1000")
    retired = lad.trim()
    assert [m.sha for m in lad.members()] == [b.sha, c.sha]
    assert len(retired) == 1 and retired[0].sha == seed.sha
    # Retired, not gone: the weights and the seat are both recoverable.
    assert retired[0].path.is_file()
    assert seed.sha in {m.sha for m in lad.members(active_only=False)}


def test_a_net_cannot_play_itself(tmp_path):
    lad = _ladder(tmp_path)
    m = lad.admit(_net(tmp_path, "a", b"\x01"), 0, is_seed=True)
    with pytest.raises(ValueError):
        lad.record_match(1, m.sha, m.sha, MatchResult(500, 500, 0), "nodes:1000")


# -- ratings ----------------------------------------------------------------

def test_winning_raises_the_rating_above_the_seed(tmp_path):
    lad = _ladder(tmp_path)
    seed = lad.admit(_net(tmp_path, "seed", b"\x01"), 0, is_seed=True)
    cand = lad.admit(_net(tmp_path, "cand", b"\x02"), 1)
    lad.record_match(1, cand.sha, seed.sha, MatchResult(600, 400, 0), "nodes:1000")
    assert lad.get(cand.sha).rating > 5.0
    assert lad.champion().sha == cand.sha


def test_a_seat_won_on_noise_is_taken_back(tmp_path):
    """The safety net under a +5 Elo bar.

    A candidate wins a marginal block, takes the crown, then loses the rematch.
    Because ratings refit over the WHOLE history rather than accumulating an
    incremental Elo update, the champion's seat comes straight back -- nobody
    has to notice the first block was luck.
    """
    lad = _ladder(tmp_path)
    seed = lad.admit(_net(tmp_path, "seed", b"\x01"), 0, is_seed=True)
    lucky = lad.admit(_net(tmp_path, "lucky", b"\x02"), 1)
    lad.record_match(1, lucky.sha, seed.sha, MatchResult(530, 470, 0), "nodes:1000")
    assert lad.champion().sha == lucky.sha
    lad.record_match(2, lucky.sha, seed.sha, MatchResult(430, 570, 0), "nodes:1000")
    assert lad.champion().sha == seed.sha


def test_ratings_are_finite_for_an_unbeaten_net(tmp_path):
    """Without the virtual-games prior a Bradley-Terry fit diverges here."""
    lad = _ladder(tmp_path)
    seed = lad.admit(_net(tmp_path, "seed", b"\x01"), 0, is_seed=True)
    cand = lad.admit(_net(tmp_path, "cand", b"\x02"), 1)
    lad.record_match(1, cand.sha, seed.sha, MatchResult(400, 0, 0), "nodes:1000")
    r = lad.get(cand.sha).rating
    assert r == r and abs(r) < 10000  # not NaN, not inf


def test_head_to_head_is_reported_from_a_side(tmp_path):
    lad = _ladder(tmp_path)
    a = lad.admit(_net(tmp_path, "a", b"\x01"), 0, is_seed=True)
    b = lad.admit(_net(tmp_path, "b", b"\x02"), 1)
    lad.record_match(1, a.sha, b.sha, MatchResult(60, 40, 0), "nodes:1000")
    lad.record_match(2, b.sha, a.sha, MatchResult(55, 45, 0), "nodes:1000")
    assert lad.head_to_head(a.sha, b.sha) == MatchResult(105, 95, 0)
    assert lad.head_to_head(b.sha, a.sha) == MatchResult(95, 105, 0)


# -- patience ---------------------------------------------------------------

def test_a_failed_candidate_becomes_the_next_seed(tmp_path):
    """The bug this replaces: a rejected net was deleted and the next cycle
    retrained from the champion, so no optimisation work ever accumulated."""
    lad = _ladder(tmp_path)
    lad.admit(_net(tmp_path, "seed", b"\x01"), 0, is_seed=True)
    cand = _net(tmp_path, "cand", b"\x02")
    carried, fails, _ = lad.keep_trying(cand, patience=3)
    assert carried and fails == 1
    assert lad.training_seed().read_bytes() == cand.read_bytes()


def test_patience_runs_out_and_the_seed_returns_to_the_champion(tmp_path):
    lad = _ladder(tmp_path)
    champ = lad.admit(_net(tmp_path, "seed", b"\x01"), 0, is_seed=True)
    cand = _net(tmp_path, "cand", b"\x02")
    assert lad.keep_trying(cand, patience=3)[:2] == (True, 1)
    assert lad.keep_trying(cand, patience=3)[:2] == (True, 2)
    carried, fails, _ = lad.keep_trying(cand, patience=3)
    assert not carried and fails == 3
    assert lad.training_seed() == champ.path
    assert lad.patience_fails == 0


def test_patience_one_never_carries_forward(tmp_path):
    lad = _ladder(tmp_path)
    champ = lad.admit(_net(tmp_path, "seed", b"\x01"), 0, is_seed=True)
    carried, _, _ = lad.keep_trying(_net(tmp_path, "cand", b"\x02"), patience=1)
    assert not carried
    assert lad.training_seed() == champ.path


def test_success_clears_patience(tmp_path):
    lad = _ladder(tmp_path)
    champ = lad.admit(_net(tmp_path, "seed", b"\x01"), 0, is_seed=True)
    lad.keep_trying(_net(tmp_path, "cand", b"\x02"), patience=3)
    assert lad.patience_fails == 1
    lad.reset_patience(None)
    assert lad.patience_fails == 0
    assert lad.training_seed() == champ.path


def test_seed_falls_back_to_champion_when_the_pending_file_is_gone(tmp_path):
    lad = _ladder(tmp_path)
    champ = lad.admit(_net(tmp_path, "seed", b"\x01"), 0, is_seed=True)
    lad.keep_trying(_net(tmp_path, "cand", b"\x02"), patience=3)
    (lad.pool_dir / "pending_seed.bin").unlink()
    assert lad.training_seed() == champ.path


def test_state_survives_a_restart(tmp_path):
    """A two-day run gets interrupted; the pool and the patience counter are on
    disk, not in the process."""
    lad = _ladder(tmp_path)
    seed = lad.admit(_net(tmp_path, "seed", b"\x01"), 0, is_seed=True)
    cand = lad.admit(_net(tmp_path, "cand", b"\x02"), 1)
    lad.record_match(1, cand.sha, seed.sha, MatchResult(600, 400, 0), "nodes:1000")
    lad.keep_trying(cand.path, patience=3)
    again = _ladder(tmp_path)
    assert again.champion().sha == cand.sha
    assert again.patience_fails == 1
    assert again.training_seed() == again.pool_dir / "pending_seed.bin"


def test_a_candidate_far_below_the_champion_does_not_become_the_seed(tmp_path):
    """Patience accumulates work; it must not resurrect a drifted lineage.

    2026-08-22: the pool RETIRED a candidate at +31.3 -- too weak for a pool
    whose weakest member was +54.1 -- and patience then seeded the next cycle
    from that same net, 61.2 Elo below the champion it would be gated against.
    It duly gated -64.7, almost exactly its seed's own deficit, because two
    epochs at lr 5e-5 cannot recover 61 Elo. Trimming said "not good enough to
    keep" while patience said "train on it anyway".
    """
    lad = _ladder(tmp_path)
    champ = lad.admit(_net(tmp_path, "seed", b"\x01"), 0, is_seed=True)
    cand = lad.admit(_net(tmp_path, "weak", b"\x02"), 1)
    # Drive the ratings apart with real matches: the candidate loses heavily.
    for i in range(6):
        lad.record_match(i + 1, champ.sha, cand.sha,
                         MatchResult(180, 20, 0), "nodes:1000")

    deficit = lad.champion().rating - {m.sha: m for m in
                                       lad.members(active_only=False)}[cand.sha].rating
    assert deficit > MAX_SEED_DEFICIT, f"fixture too gentle: {deficit:.1f} Elo"

    carried, fails, why = lad.keep_trying(cand.path, patience=3)
    assert not carried, "a net this far down must not seed the next cycle"
    assert fails == 0, "the counter resets -- the line is restarting, not stuck"
    assert "below the champion" in why
    assert lad.training_seed() == lad.champion().path


def test_a_narrow_loss_still_carries_forward(tmp_path):
    """The limit sits outside one gate's error bar, so a close loss is kept.

    Otherwise this fix would destroy the thing patience exists for.
    """
    lad = _ladder(tmp_path)
    champ = lad.admit(_net(tmp_path, "seed", b"\x01"), 0, is_seed=True)
    cand = lad.admit(_net(tmp_path, "close", b"\x02"), 1)
    lad.record_match(1, champ.sha, cand.sha, MatchResult(104, 96, 0), "nodes:1000")

    deficit = lad.champion().rating - {m.sha: m for m in
                                       lad.members(active_only=False)}[cand.sha].rating
    assert deficit < MAX_SEED_DEFICIT, f"fixture too harsh: {deficit:.1f} Elo"

    carried, fails, _ = lad.keep_trying(cand.path, patience=3)
    assert carried and fails == 1
    assert lad.training_seed().read_bytes() == cand.path.read_bytes()
