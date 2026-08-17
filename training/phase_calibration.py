"""Bound a training target by how much confidence the position actually supports.

Every position of a won game is labelled a certain win, so an even opening from a
won game arrives as target 1.0 hundreds of thousands of times. Measured on the
flywheel cache, 86% of targets sit outside 0.2-0.8 and 61.6% are exactly 0/1.
BCE then optimises average win-probability calibration, which drags the evaluator
toward its output ceiling and FLATTENS the eval landscape -- and alpha-beta needs
ordering, not calibration. That is why validation loss fell for three straight
cycles while every gate came in under even (0.4815 / 0.4695 / 0.4750).

The fix is a cap, not a rescale: clip |target - 0.5| to the confidence the phase
justifies, and leave anything already inside the band alone. A label that is
genuinely soft (an engine score of 0.62) keeps its value; only the overconfident
ones move.

Total walls still in hand is the phase proxy. It is a property of the POSITION,
so using it leaks nothing about the future, and it is already in the feature
vector (fv[3], fv[4]) and in the net's own 121-row embedding.

`PHASE_CONFIDENCE[w]` is 2*P-1, where P is the measured probability that the side
ahead on shortest-path distance is the side the outcome label names as the
winner, among positions with `w` total walls in hand. Regenerate with:

    py -3.12 training/tools/analysis/phase_confidence.py \
        --cache-dir training/runs/flywheel/cache --emit-table

Measured 2026-08-17 on 71,162 outcome-labelled positions. Forced monotone in
walls: reliability cannot rise as more walls remain unplayed, and the raw
opening buckets wiggle on a few hundred rows each.
"""
from __future__ import annotations

import numpy as np

# index = total walls in hand (own + opponent), 0..20
PHASE_CONFIDENCE: tuple[float, ...] = (
    0.992, 0.824, 0.720, 0.697, 0.650, 0.561, 0.561, 0.492, 0.461, 0.440,
    0.390, 0.390, 0.352, 0.352, 0.352, 0.299, 0.299, 0.291, 0.291, 0.291,
    0.291,
)

_TABLE = np.asarray(PHASE_CONFIDENCE, dtype=np.float32)


def cap_targets(target, walls_me, walls_opp):
    """Clip win-probability targets to the band their game phase supports.

    All three arguments are row-aligned arrays; returns a new float32 array.
    `target` is a win probability in [0,1] from the side to move's point of view,
    the same convention `wdl_loss` expects.
    """
    t = np.asarray(target, dtype=np.float32)
    w = np.rint(np.asarray(walls_me, dtype=np.float32)
                + np.asarray(walls_opp, dtype=np.float32)).astype(np.int64)
    np.clip(w, 0, len(_TABLE) - 1, out=w)
    band = 0.5 * _TABLE[w]                      # max allowed |target - 0.5|
    dev = t - np.float32(0.5)
    return (np.float32(0.5) + np.clip(dev, -band, band)).astype(np.float32)


def cap_target_scalar(target: float, walls_me: float, walls_opp: float) -> float:
    """Single-row form, for `CachedDataset.__getitem__`."""
    w = int(min(max(round(float(walls_me) + float(walls_opp)), 0), len(_TABLE) - 1))
    band = 0.5 * float(_TABLE[w])
    dev = float(target) - 0.5
    return 0.5 + min(max(dev, -band), band)


def describe() -> str:
    lo, hi = float(_TABLE.min()), float(_TABLE.max())
    return (f"phase target cap: |t-0.5| <= 0.5*c(walls), "
            f"c from {lo:.3f} (opening) to {hi:.3f} (no walls left)")
