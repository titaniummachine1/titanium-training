"""Resolve one training target per position from multi-source labels.db rows.

Priority (highest first):
  1. Ishtar eval / labels
  2. Zero.ink soft NN eval (``*_nn`` from zero.ink games)
  3. Zero.ink / friend training labels (outcomes from imported AZ corpus)
  4. Ka (pool vs Ka) game outcomes
  5. Pool self-play — per-source running mean on ``*_outcome`` rows only:
     - ``|mean| ≈ 1`` → unanimous game results, train toward ±1
     - ``|mean| < 1`` → mixed winners (never a Quoridor draw); use engine
       anchor if ``|anchor| >= 0.05``, else skip

Never cross-source ``AVG(value_stm)`` — that collapses contradictory outcomes to ~0.
"""
from __future__ import annotations

import os

_POOL_SELFPLAY_OUTCOME = "pool_selfplay_outcome"
_UNANIMOUS_OUTCOME_EPS = 0.999

# Lower rank = higher training priority.
_SOURCE_RANK: tuple[tuple[str, int], ...] = (
    ("ishtar_nn", 5),
    ("ishtar_engine", 8),
    ("ishtar_outcome", 10),
    ("zeroink_nn", 20),
    ("zeroink_engine", 22),
    ("friend_nn", 30),
    ("friend_outcome", 32),
    ("zeroink_outcome", 35),
    # pool_vs_ka_outcome/_engine and ka_nn are handled by the early ka-prefix
    # check in source_rank() above, not this table -- kept out to avoid two
    # sources of truth for the same rank.
    ("claustro_selfplay_outcome", 38),
    # Discounted Claustrophobia-style outcomes outrank the legacy raw
    # overnight outcome source while preserving the raw rows for auditability.
    ("overnight_selfplay_discounted_outcome", 69),
    ("overnight_selfplay_outcome", 70),
    ("pool_selfplay_engine", 85),
    ("pool_selfplay_outcome", 90),
    ("pool_generation_selfplay_outcome", 92),
    ("oracle_selfplay_outcome", 95),
    ("selfplay_train_outcome", 100),
    ("selfplay_verify_outcome", 105),
    ("pool_generation_outcome", 110),
    # wallz / human (incl. likely Ishtar-assisted): keep in DB for coverage +
    # soft-relabel targets, but always yield to any higher teacher when present.
    ("wallz_outcome", 900),
    ("wallz_engine", 901),
)

_POOL_SELFPLAY_SOURCES: frozenset[str] = frozenset(
    {
        "pool_selfplay_outcome",
        "pool_generation_selfplay_outcome",
        "overnight_selfplay_discounted_outcome",
        "overnight_selfplay_outcome",
        "oracle_selfplay_outcome",
        "selfplay_train_outcome",
        "selfplay_verify_outcome",
        "pool_generation_outcome",
    }
)

# Outcomes whose value is fractional BY CONSTRUCTION, not because winners
# disagreed. `resolve_pool_selfplay_target` reads any |value| < 0.999 as "mixed
# winners" and demands a confident engine anchor to pick a side; with no anchor
# it returns None and the row is discarded.
#
# That reading is right for a pool outcome (a running mean over games that
# disagreed) and WRONG for a value-discounted one, where the fraction is
# gamma^plies applied to a single real result. Nothing is ambiguous, so there is
# nothing for an anchor to resolve -- the discounted value IS the target.
#
# Measured 2026-08-23: with the `_outcome` allowlist there are no soft rows, so
# the anchor is always None and 1,704,655 of 1,746,891 positions (97.6%) were
# dropped at `no_label_bundle` -- the entire graded, opinion-free signal this
# corpus has. Phase 12.6 called this mechanism refuted at 1.7%, but measured it
# on `pool_*_outcome` rows; on the discounted source it is ~100%, because every
# value there is fractional by design.
#
# These stay in _POOL_SELFPLAY_SOURCES: they ARE self-play outcomes, and
# `is_pool_engine_source` is derived from that set. Only the mixed-winner
# reading is overridden.
_VALUE_DISCOUNTED_OUTCOME_SOURCES: frozenset[str] = frozenset(
    {
        "overnight_selfplay_discounted_outcome",
    }
)

_EXCLUDED_OUTCOME_SOURCES: frozenset[str] = frozenset(
    {
        "oracle_mixed_outcome",
        "pool_prior_epoch_outcome",
        "pool_mixed_opponent_outcome",
        "overnight_mixed_outcome",
        "pool_generation_mixed_outcome",
    }
)

_EVAL_SCALE_CP = 400.0
LabelRow = tuple[str, float, int]


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


POOL_LOW_CONFIDENCE = _env_float("LABEL_POOL_LOW_CONFIDENCE", 0.05)

# Stockfish-style score/outcome blend (nnue-pytorch train.py's --lambda:
# "1.0 means use purely the score, 0.0 means use purely the outcome"). Applies
# ONLY when a genuine EXTERNAL score-derived signal (ishtar_nn/zeroink_nn/
# friend_nn -- an independent evaluation, not our own self-play engine's
# anchor) AND a genuine resolved outcome both exist for the same position;
# previously this system picked exactly one via the tier list above and threw
# the other away. Deliberately does NOT touch the pool's own engine-anchor
# logic (_pool_engine_anchor / resolve_pool_selfplay_target) -- that anchor is
# a cheap disambiguation heuristic for mixed-winner rows, not an independent
# score signal, so blending it the same way would add noise, not information,
# unlike Stockfish's own search score which is a real deep search.
LABEL_LAMBDA_BLEND = _env_float("LABEL_LAMBDA_BLEND", 0.5)
_EXTERNAL_SOFT_SOURCES: frozenset[str] = frozenset(
    {"ishtar_nn", "claustro_nn", "ka_nn", "zeroink_nn", "friend_nn"}
)
# Opening positions get the SAME blending as everywhere else, deliberately --
# they should get the highest-quality treatment (real Ishtar/Ka/zeroink data
# blended in), not be excluded from it. A well-sampled outcome mean for a
# heavily-repeated opening line is if anything MORE reliable (larger sample,
# lower variance), not less, so there's no reason to withhold blending there.


# The only tiers _tier_for_source() can actually produce for a member of
# _EXTERNAL_SOFT_SOURCES: "ishtar" (ishtar_nn), "claustro" (claustro_nn),
# "ka" (ka_nn), "zeroink_soft" (zeroink_nn and friend_nn both map here).
# Anything else falls back to the flat LABEL_LAMBDA_BLEND default rather than
# trusted_tier_confidence's unrelated 0.25 unknown-tier fallback, which would
# silently over-weight the outcome side for a tier this function was never
# meant to see.
_KNOWN_BLEND_TIERS: frozenset[str] = frozenset({"ishtar", "claustro", "ka", "zeroink_soft"})


def _lambda_for_tier(tier: str) -> float:
    """Blend weight = that tier's own trust confidence (label_weights.py) --
    one source of truth instead of a second, driftable table. A source
    trusted at confidence 0.85 gets exactly that much weight on its own score
    versus the outcome side of the blend."""
    from label_weights import trusted_tier_confidence

    # Our OWN search at the data-generation time control (~depth 7 at 10ms) is a
    # real signal but a shallow one, so it does not deserve the 0.5 default that
    # external teachers get. 0.25 matches `selfplay.q_mix` in Claustrophobia's
    # production config -- an AlphaZero Quoridor engine that beats Ka and
    # Zero-Ink -- i.e. 25% search value, 75% game outcome. Raise it as the
    # generation time control (and therefore search depth) rises.
    if tier.startswith("titanium_search"):
        return _env_float("LABEL_LAMBDA_SEARCH", 0.25)
    return trusted_tier_confidence(tier) if tier in _KNOWN_BLEND_TIERS else LABEL_LAMBDA_BLEND


def stm_from_eval_cp(eval_cp: float, *, scale: float = _EVAL_SCALE_CP) -> float:
    """Map engine centipawn eval to [-1, +1] (matches WDL training scale)."""
    import math

    x = float(eval_cp) / float(scale)
    return max(-1.0, min(1.0, math.tanh(x)))


def source_rank(source: str) -> int:
    # Human / wallz.gg: bottom priority so any strong teacher (Ishtar/Claustro/
    # Ka/zeroink/friend/pool) wins and wallz stays a fill-in until relabeled.
    # Checked first so wallz_engine does not hit the generic *_engine → 22 path.
    if source.startswith("wallz"):
        if source.endswith("_engine"):
            return 901
        return 900
    if "ishtar" in source:
        if source.endswith("_nn"):
            return 5
        if source.endswith("_engine"):
            return 8
        return 10
    # Claustrophobia champion soft values: treat as near-Ishtar but NOT above.
    # Hypothesis only (Ishtar ~200k params → Claustro likely ≥); unproven by
    # gauntlet. Keep rank/confidence strictly under ishtar_* until measured.
    if source.startswith("claustro_"):
        if source.endswith("_nn"):
            return 12
        if source.endswith("_engine"):
            return 14
        if source == "claustro_selfplay_outcome":
            return 38  # trusted measured outcome (champion vs champion)
        return 40
    # Ka checked before the generic _nn/_engine fallback below -- otherwise
    # "ka_nn" would silently fall into the same rank as zeroink_nn (20)
    # instead of the deliberately-higher tier its own confidence (0.85 vs
    # zeroink's 0.80 in label_weights.py) implies.
    if source.startswith("ka_") or source.startswith("pool_vs_ka"):
        if source.endswith("_nn"):
            return 15
        if source.endswith("_engine"):
            return 18
        return 50  # pool_vs_ka_outcome, unchanged
    # `*_search` is the root score of a REAL search at this position -- a
    # strictly deeper signal than `*_engine`, which is the net's own depth-0
    # eval and therefore self-distillation. Ranked above both generic soft
    # sources so that, when present, it wins priority and triggers the
    # Stockfish-style blend with the game outcome below.
    if source.endswith("_search"):
        return 19
    if source.endswith("_nn"):
        return 20
    if source.endswith("_engine"):
        return 22
    if source.startswith("friend"):
        return 32 if source.endswith("_outcome") else 30
    for prefix, rank in _SOURCE_RANK:
        if source == prefix:
            return rank
    return 999


def is_excluded_outcome_source(source: str) -> bool:
    return source in _EXCLUDED_OUTCOME_SOURCES


def trainable_label_exists_sql(*, label_alias: str = "l") -> str:
    """SQL fragment: at least one label row can contribute to training resolution.

    Mirrors the soft/outcome split in ``_split_labels`` -- excluded mixed-outcome
    bookkeeping rows (``oracle_mixed_outcome``, etc.) are ignored because they
    never produce a target on their own.
    """
    excluded = ", ".join(f"'{s}'" for s in sorted(_EXCLUDED_OUTCOME_SOURCES))
    alias = label_alias
    return f"""(
        {alias}.source LIKE '%_nn'
        OR {alias}.source LIKE '%_engine'
        OR (
            {alias}.source LIKE '%_outcome'
            AND {alias}.source NOT IN ({excluded})
        )
    )"""


def is_pool_selfplay_source(source: str) -> bool:
    return source in _POOL_SELFPLAY_SOURCES


def is_value_discounted_source(source: str) -> bool:
    """True when a fractional value means a DISCOUNT, not disagreeing winners."""
    return source in _VALUE_DISCOUNTED_OUTCOME_SOURCES


def is_pool_engine_source(source: str) -> bool:
    return source.endswith("_engine") and is_pool_selfplay_source(source[: -len("_engine")] + "_outcome")


def _clamp_stm(value: float) -> float:
    return max(-1.0, min(1.0, float(value)))


def _normalize_labels(
    labels: list[tuple[str, float] | tuple[str, float, int]],
) -> list[LabelRow]:
    out: list[LabelRow] = []
    for row in labels:
        if len(row) == 2:
            out.append((str(row[0]), float(row[1]), 1))
        else:
            out.append((str(row[0]), float(row[1]), max(1, int(row[2]))))
    return out


def _split_labels(
    labels: list[LabelRow],
) -> tuple[list[LabelRow], list[LabelRow]]:
    soft: list[LabelRow] = []
    outcomes: list[LabelRow] = []
    for source, value, n_samples in labels:
        if source.endswith("_outcome"):
            if is_excluded_outcome_source(source):
                continue
            outcomes.append((source, float(value), n_samples))
        elif (source.endswith("_nn") or source.endswith("_engine")
              or source.endswith("_search")):
            soft.append((source, float(value), n_samples))
    soft.sort(key=lambda row: (source_rank(row[0]), row[0]))
    outcomes.sort(key=lambda row: (source_rank(row[0]), row[0]))
    return soft, outcomes


def _best_soft(soft: list[LabelRow]) -> float | None:
    if not soft:
        return None
    return _clamp_stm(soft[0][1])


def _best_external_soft(soft: list[LabelRow]) -> float | None:
    """Best genuinely-external score-derived value (ishtar_nn/zeroink_nn/
    friend_nn only) -- excludes the pool's own engine-anchor, which is a
    disambiguation heuristic, not an independent score. `soft` is already
    sorted by rank; the external sources always rank above every outcome
    source (5/20/30 vs 50-110), so the first external match is the best one."""
    for source, value, _n in soft:
        if source in _EXTERNAL_SOFT_SOURCES:
            return _clamp_stm(value)
    return None


def _pool_engine_anchor(soft: list[LabelRow], *, explicit: float | None) -> float | None:
    if explicit is not None:
        return _clamp_stm(explicit)
    for source, value, _n in soft:
        if is_pool_engine_source(source):
            return _clamp_stm(value)
    return _best_soft(soft)


def _best_pool_outcome_row(outcomes: list[LabelRow]) -> LabelRow | None:
    pool = [row for row in outcomes if is_pool_selfplay_source(row[0])]
    if not pool:
        return None
    pool.sort(key=lambda row: (source_rank(row[0]), row[0]))
    return pool[0]


def is_unanimous_pool_outcome(outcome_mean: float) -> bool:
    """True when every stored observation for this source agrees on the winner."""
    return abs(_clamp_stm(outcome_mean)) >= _UNANIMOUS_OUTCOME_EPS


def resolve_pool_selfplay_target(
    outcome_mean: float,
    *,
    anchor: float | None,
) -> float | None:
    """Resolve one pool outcome row (source-local running mean, not cross-source).

    Mixed winners are never Quoridor draws. When a soft/engine anchor is
    confident (``|anchor| >= POOL_LOW_CONFIDENCE``), pick the hard outcome
    ``sign(anchor)`` (±1) — closest to what the teacher says — instead of
    returning a fractional mean that collapses toward 0.
    """
    mean = _clamp_stm(outcome_mean)
    if is_unanimous_pool_outcome(mean):
        return 1.0 if mean > 0 else -1.0

    # Mixed winners — dead zone: teacher unsure → discard (caller may keep mean).
    if anchor is not None and abs(_clamp_stm(anchor)) >= POOL_LOW_CONFIDENCE:
        return 1.0 if float(anchor) > 0.0 else -1.0
    return None


def _tier_for_source(source: str) -> str:
    if source.startswith("wallz"):
        return "wallz"
    if "ishtar" in source:
        return "ishtar"
    if source.startswith("claustro_"):
        if source.endswith("_outcome"):
            return "claustro_selfplay"
        return "claustro"
    # Same ordering fix as source_rank(): must precede the generic _nn/_engine
    # fallback below, or "ka_nn" silently lands in "zeroink_soft" instead of
    # its own "ka" tier (0.85 vs zeroink's 0.80 -- see label_weights.py).
    if source.startswith("ka_") or source.startswith("pool_vs_ka"):
        return "ka"
    if source.endswith("_search"):
        return "titanium_search"
    if source.endswith("_nn") or source.endswith("_engine"):
        if "zeroink" in source or source.startswith("friend"):
            return "zeroink_soft"
        return "zeroink_soft"
    if source.startswith("friend") or source in ("zeroink_outcome",):
        return "zeroink_training"
    if is_pool_selfplay_source(source):
        return "titanium_outcome"
    return "titanium_outcome"


def _position_occurrence_count(rows: list[LabelRow]) -> int:
    """Best estimate of how often this position was seen (avoid summing correlated sources)."""
    outcome_ns = [n for source, _value, n in rows if source.endswith("_outcome")]
    if not outcome_ns:
        return 1
    # Multiple pool outcome source tags often reference the same underlying games.
    return max(outcome_ns)


def resolve_position_label_bundle(
    labels: list[tuple[str, float] | tuple[str, float, int]],
    *,
    engine_eval_stm: float | None = None,
    position_occurrence_count: int | None = None,
    game_phase: str = "midgame",
) -> "ResolvedLabel | None":
    """Resolve target and per-position loss weight for training."""
    from label_weights import ResolvedLabel, combine_loss_weight

    rows = _normalize_labels(labels)
    if not rows:
        return None

    soft, outcomes = _split_labels(rows)
    anchor = _pool_engine_anchor(soft, explicit=engine_eval_stm)
    pool_rank = source_rank(_POOL_SELFPLAY_OUTCOME)

    tier = "titanium_outcome"
    source_n_samples = 1
    position_count = max(1, int(position_occurrence_count or _position_occurrence_count(rows)))
    target: float | None = None
    pool_outcome_mean: float | None = None
    mixed_pool = False

    def _resolve_outcome_target() -> float | None:
        """Trusted (non-pool) outcome only -- deliberately does NOT fall
        through to pool self-play outcomes the way the tiered fallback below
        does. Pool self-play is the LEAST trusted source in this whole system
        (confidence 0.25, last resort by design) -- diluting an external
        trusted score signal (ishtar_nn/zeroink_nn/friend_nn) with a noisy
        pool outcome would hurt the target, not improve it, unlike Stockfish
        where both blend sides are comparably trustworthy (its own deep
        search + its own real game result)."""
        for src, val, _n in outcomes:
            if is_value_discounted_source(src) or not is_pool_selfplay_source(src):
                return _clamp_stm(val)
        return None

    for source, value, n in soft:
        if is_pool_engine_source(source):
            continue
        if source_rank(source) < pool_rank:
            target = _clamp_stm(value)
            tier = _tier_for_source(source)
            source_n_samples = n
            # Stockfish-style blend: an external score signal just won
            # outright by priority -- if a genuine outcome ALSO exists for
            # this position, blend them instead of discarding the outcome,
            # weighted by that source tier's own trust level. Applies
            # uniformly including the opening -- openings should get the
            # HIGHEST-quality treatment (real external data blended in), not
            # be excluded from it; a well-sampled opening outcome mean is if
            # anything more reliable (larger sample), not less.
            outcome_target = _resolve_outcome_target()
            if outcome_target is None and tier.startswith("titanium_search"):
                # `_resolve_outcome_target` deliberately skips pool self-play
                # outcomes, because diluting an EXTERNAL teacher's score with a
                # noisy in-house outcome would hurt. That reasoning inverts for
                # our own search: here the outcome is the majority signal (75%)
                # and the shallow search is the minority correction. Without
                # this fallback the blend silently vanished and the target
                # became the PURE search value -- self-distillation by a
                # different route, and precisely the failure this label was
                # added to avoid.
                pool_row = _best_pool_outcome_row(outcomes)
                if pool_row is not None:
                    outcome_target = _clamp_stm(pool_row[1])
            if outcome_target is not None:
                lam = _lambda_for_tier(tier)
                target = _clamp_stm(lam * target + (1.0 - lam) * outcome_target)
                tier = f"{tier}_blend"
            break
    else:
        for source, value, n in outcomes:
            if is_value_discounted_source(source) or not is_pool_selfplay_source(source):
                # A discounted outcome carries its own graded target. Routing it
                # through the pool path asks an anchor to disambiguate a value
                # that was never ambiguous, and discards it when none exists.
                target = _clamp_stm(value)
                tier = _tier_for_source(source)
                source_n_samples = n
                break
        else:
            pool_row = _best_pool_outcome_row(outcomes)
            if pool_row is None:
                if soft:
                    target = _best_soft(soft)
                    tier = _tier_for_source(soft[0][0])
                    source_n_samples = soft[0][2]
                else:
                    return None
            else:
                _source, outcome_mean, n = pool_row
                source_n_samples = n
                pool_outcome_mean = outcome_mean
                target = resolve_pool_selfplay_target(outcome_mean, anchor=anchor)
                if target is None:
                    return None
                unanimous = is_unanimous_pool_outcome(outcome_mean)
                mixed_pool = not unanimous
                tier = "titanium_outcome" if unanimous else "titanium_anchored"

    if target is None:
        return None

    loss_weight, conf, freq, phase_w = combine_loss_weight(
        source_tier=tier,
        position_occurrence_count=position_count,
        source_n_samples=source_n_samples,
        game_phase=game_phase,
        mixed_pool=mixed_pool,
        outcome_mean=pool_outcome_mean,
        anchor_abs=abs(anchor) if anchor is not None else None,
    )
    if loss_weight <= 0.0:
        return None

    return ResolvedLabel(
        target=_clamp_stm(target),
        loss_weight=loss_weight,
        source_tier=tier,
        game_phase=game_phase,
        position_occurrence_count=position_count,
        source_n_samples=source_n_samples,
        source_confidence=conf,
        frequency_weight=freq,
        phase_weight=phase_w,
    )


def merge_outcome_sample(prior_value: float, prior_n: int, new_value: float) -> float:
    """Running mean for duplicate import rows (``value_stm`` may be fractional)."""
    n = int(prior_n)
    if n <= 0:
        return float(new_value)
    return (float(prior_value) * n + float(new_value)) / (n + 1)


def pick_outcome_near_engine(
    prior_value: float,
    new_value: float,
    engine_eval_stm: float,
    *,
    prior_n: int = 1,
) -> float:
    """Merge conflicting hard outcomes using a soft/engine teacher anchor.

    Dead zone (``|anchor| < POOL_LOW_CONFIDENCE``): fall back to running mean.
    Otherwise keep the sample (±1 preferred) closest to ``sign(anchor)``.
    """
    anchor = _clamp_stm(engine_eval_stm)
    if abs(anchor) < POOL_LOW_CONFIDENCE:
        return merge_outcome_sample(prior_value, prior_n, new_value)

    preferred = 1.0 if anchor > 0.0 else -1.0
    candidates = (float(prior_value), float(new_value))

    # Disagreement is about WHO WON, so resolve it on SIGN alone and keep the
    # winning sample's magnitude untouched.
    #
    # This used to prefer a candidate sitting exactly at ±1, then otherwise take
    # the one closest to `preferred`. Both rules are magnitude-based, and that is
    # only harmless while every outcome IS ±1. Under distance-to-terminal
    # discounting (`discount_outcome`) a target's magnitude encodes how far the
    # position was from the end, so "closest to ±1" means "the observation from
    # the shortest game" and the ±1 preference means "the one position that was
    # terminal" -- either way the merge silently walks the target back toward the
    # undiscounted value it was the whole point of the discount to move away
    # from. Sign agreement carries the disagreement; magnitude carries the
    # distance, and nothing here may touch it.
    agree = [c for c in candidates if (c > 0.0) == (preferred > 0.0) and c != 0.0]
    if len(agree) == 1:
        return agree[0]
    # Both agree with the anchor, or neither does: there is no disagreement for
    # the anchor to arbitrate, so fall back to the running mean.
    return merge_outcome_sample(prior_value, prior_n, new_value)


def discount_outcome(value_stm: float, ply: int, total_plies: int,
                     gamma: float) -> float:
    """Decay a decisive outcome by its distance from the end of the game.

    `target = winner_sign * gamma^(total_plies - 1 - ply)`, the rule
    Claustrophobia trains on (`selfplay.value_discount`, production gamma 0.99).
    At 0.99 a win 20 plies out is worth 0.818 and one 80 plies out 0.448, so
    converting a won position outranks shuffling in it.

    This exists because 63.5% of our cache targets are hard 0.0/1.0 -- every
    position of a won game is labelled a certain win, which drags the evaluator
    to its output ceiling and flattens the ranking search needs. Note this is a
    DIFFERENT axis from the walls-in-hand phase cap, which gated 0.4245 vs 0.475
    uncapped: distance-to-terminal, not game phase.

    MUST be applied per game observation, BEFORE labels aggregate by pos_key.
    One position occurs at different plies in different games, so a discount
    applied after aggregation would invent a ply. `gamma=1.0` is an exact no-op.
    """
    g = float(gamma)
    if not (0.0 < g <= 1.0):
        raise ValueError(f"value discount gamma must be in (0, 1], got {gamma!r}")
    if g == 1.0:
        return float(value_stm)
    n = int(total_plies) - 1 - int(ply)
    if n < 0:
        raise ValueError(
            f"ply {ply} is past the end of a {total_plies}-ply game; the "
            f"exponent must never be derived from cache row order"
        )
    return float(value_stm) * (g ** n)


def resolve_position_labels(
    labels: list[tuple[str, float] | tuple[str, float, int]],
    *,
    engine_eval_stm: float | None = None,
    position_occurrence_count: int | None = None,
    game_phase: str = "midgame",
) -> float | None:
    """Return one STM value in [-1, +1] for training, or None if unusable."""
    bundle = resolve_position_label_bundle(
        labels,
        engine_eval_stm=engine_eval_stm,
        position_occurrence_count=position_occurrence_count,
        game_phase=game_phase,
    )
    return None if bundle is None else bundle.target
