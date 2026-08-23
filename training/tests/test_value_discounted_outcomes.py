"""A value-discounted outcome is not a mixed winner.

`resolve_pool_selfplay_target` reads any |value| < 0.999 as "the games
disagreed about who won" and demands a confident engine anchor to pick a side.
That is right for a pool outcome (a running mean over disagreeing games) and
wrong for a value-discounted one, where the fraction is gamma^plies applied to
a single real result.

Measured 2026-08-23: with the `_outcome` allowlist there are no soft rows, so
the anchor is always None, and 1,704,655 of 1,746,891 positions (97.6%) were
discarded at `no_label_bundle` -- the entire graded, opinion-free signal in the
corpus. The cache build reported this as nothing at all until the drop counters
were added.

These tests pin both halves: the discounted source must survive without an
anchor, and the genuine mixed-winner rejection must NOT be weakened.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TRAINING = Path(__file__).resolve().parents[1]
if str(_TRAINING) not in sys.path:
    sys.path.insert(0, str(_TRAINING))

from label_resolution import (  # noqa: E402
    is_pool_selfplay_source, is_value_discounted_source,
    resolve_position_label_bundle,
)

DISCOUNTED = "overnight_selfplay_discounted_outcome"


@pytest.mark.parametrize("value", [-0.7778, -0.35, 0.42, 0.9801, -0.9801])
def test_discounted_outcome_resolves_without_an_anchor(value):
    """The discounted value IS the target; there is nothing to disambiguate."""
    resolved = resolve_position_label_bundle([(DISCOUNTED, value, 1)],
                                             game_phase="midgame")
    assert resolved is not None, (
        f"{DISCOUNTED} at {value} was discarded. With the `_outcome` allowlist "
        f"there is never an anchor, so this drops the whole graded corpus.")
    assert resolved.target == pytest.approx(value, abs=1e-9)
    assert resolved.loss_weight > 0.0


def test_discounted_source_is_still_a_pool_selfplay_source():
    """Only the mixed-winner READING is overridden, not the membership.

    `is_pool_engine_source` is derived from `_POOL_SELFPLAY_SOURCES`, so
    removing the discounted source from that set would silently admit
    `overnight_selfplay_discounted_engine` as a target under the denylist
    regime -- self-distillation by a different route.
    """
    assert is_value_discounted_source(DISCOUNTED)
    assert is_pool_selfplay_source(DISCOUNTED)


def test_mixed_pool_outcome_without_anchor_is_still_rejected():
    """The guard this fix routes around must remain in force elsewhere."""
    assert resolve_position_label_bundle(
        [("pool_selfplay_outcome", -0.5, 2)], game_phase="midgame") is None


def test_unanimous_pool_outcome_still_resolves():
    resolved = resolve_position_label_bundle(
        [("pool_selfplay_outcome", -1.0, 2)], game_phase="midgame")
    assert resolved is not None
    assert resolved.target == pytest.approx(-1.0)


def test_plain_selfplay_outcome_is_unaffected():
    """A non-discounted self-play outcome keeps the anchor requirement."""
    assert not is_value_discounted_source("overnight_selfplay_outcome")
    assert resolve_position_label_bundle(
        [("overnight_selfplay_outcome", -0.5, 1)], game_phase="midgame") is None
