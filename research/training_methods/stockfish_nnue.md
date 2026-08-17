# Stockfish NNUE and testing research

**Date:** 2026-08-17  
**Sources:** official Stockfish NNUE-PyTorch documentation, Stockfish binpack docs, official Fishtest docs, and the local Titanium trainer.

## Executive corrections

1. The handoff's statement that Titanium uses MSE is stale for the current value trainer. `training/titanium_training/training/trainer.py:761-769` uses binary cross-entropy on `sigmoid(eval_cp / scale)`. This already matches the broad Stockfish WDL-space direction.
2. The missing Stockfish-like idea is not “switch MSE to BCE”; it is **construct a per-position target that blends a score/evaluation signal with the game result**, rather than placing contradictory score and outcome rows into the corpus and hoping priority resolution is enough.
3. A blend is not automatically valid when the score source is weak. Stockfish's score is a search evaluation with a calibrated WDL conversion. Titanium's own shallow search must be treated as a separate, lower-confidence source and measured as such.

## Confirmed target geometry

The official `nnue-pytorch` NNUE documentation defines CP-to-WDL conversion with a sigmoid, e.g. `sigmoid(cp / scaling_factor)`, and then defines the target blend:

```text
wdl_value = lambda * wdl_space_eval + (1 - lambda) * game_result
```

The same document shows interpolation before BCE or MSE, and explains why WDL space compresses extreme values and makes result supervision usable. The official training wiki's example uses `start_lambda=1.0`, `end_lambda=0.75`, `gamma=0.992`, and a decaying learning rate; the exact values are recipe examples, not a Quoridor prescription.

Sources:
- https://github.com/official-stockfish/nnue-pytorch/blob/master/docs/nnue.md#using-results-along-the-evaluation
- https://github.com/official-stockfish/nnue-pytorch/wiki/Basic-training-procedure-(easy_train.py)
- Historical trainer interface documenting `lambda=1` as evaluation-only and `lambda=0` as result-only: https://github.com/linrock/nnue-pytorch/blob/e53494a658731838e26182241041e0a0669570af6/train.py

## What Titanium already does

`training/label_resolution.py:85-132` contains a Stockfish-style blend for genuinely external soft labels plus genuine outcomes, and `label_resolution.py:399-431` applies it before converting to the dataset target. For Titanium search rows, the code intentionally uses a lower default `LABEL_LAMBDA_SEARCH=0.25` (`label_resolution.py:124-132`) so the shallow search contributes 25% and outcome 75%.

That code is not proof that the active flywheel is using a good blend. `training/build_cache_from_labels_db.py:53-72` defaults to excluding most engine-opinion sources, and the active flywheel description says it trains primarily on outcome sources (`training/flywheel_loop.py:6-15`). The production value trainer then applies the phase cap at fetch time (`trainer.py:651-705`). Before implementing another blend, audit the exact source composition of the cache used by the next run.

## Data generation and filtering lessons

The official Stockfish binpack format chains positions that differ by one move, making it compact for real-game sequences rather than random independent positions. This is a storage/throughput lesson, not a label-quality guarantee.

The Stockfish dataset documentation describes several quality practices:

- fixed-depth or fixed-node self-play generation;
- multiple-PV / score-difference generation to expose alternatives;
- sparse/random position skipping during training;
- filtering tactical positions where the best move or played move is a capture/promotion in the relevant filter version;
- using Lc0-rescored data as a higher-quality source than shallow Stockfish-generated scores in some training recipes;
- training first on broad Stockfish data and then retraining on other higher-quality data rather than assuming one corpus is sufficient.

The filter rules are chess-specific. Titanium should not copy “capture/promotion” filters, but the principle transfers: remove or separately weight positions where the label is unstable, the game was truncated, the source is confounded by engine seat, or the position is outside the deployment distribution. Titanium has already found concrete versions of these problems: fabricated outcomes, 99.7% P0-win oracle self-play, and a highly concentrated opening DAG.

Sources:
- Binpack format: https://github.com/official-stockfish/Stockfish/blob/tools/docs/binpack.md
- Dataset recipes and filters: https://github.com/official-stockfish/nnue-pytorch/wiki/Training-datasets
- Filter rationale: https://github.com/official-stockfish/Stockfish/wiki/Training-datasets

## Testing discipline

Official Fishtest describes SPRT as a sequential test between an equal-strength null and a stronger alternative, with explicit Type-I/Type-II error parameters. It stops when a likelihood ratio crosses the lower or upper boundary instead of pretending that a fixed game count is equally informative for every patch. The same FAQ recommends a two-stage test: a short-time-control stage followed by a longer confirmation stage.

Sources:
- SPRT and two-stage testing: https://official-stockfish.github.io/docs/fishtest-wiki/Fishtest-FAQ.html
- Reference SPRT implementation: https://github.com/official-stockfish/fishtest/blob/cee17948/server/fishtest/stats/sprt.py

Titanium should not blindly replace its current 1000-game Wilson gate with chess parameters. It should use the existing project contract: paired openings, both colors, fixed wall-clock controls, no pondering, and explicit confidence. The local `barrier-race/CLAUDE.md` is stricter still: 50ms SPRT gate, then 100ms and 1s confirmation. At minimum, NN candidates need a second time control because a value change can help only after search reaches a particular depth.

## Recommendation for Titanium

The most defensible Stockfish-derived experiment is:

```text
per-position target = lambda * calibrated_search_wdl + (1-lambda) * outcome_wdl
```

but only on rows where both signals refer to the same position and the search label is produced by a fixed, recorded search contract. Start with a small, pre-registered `lambda` arm (for example 0.25 search / 0.75 outcome, matching the existing local convention) and compare it against outcome-only on the same rows. Do not mix separate duplicate rows, do not blend raw engine opinions from a weaker net, and do not stack it with gamma discounting in the first gate.

Because the current pipeline already has BCE/WDL loss and partial blend code, the next gain is likely target provenance and alignment, not a wholesale Stockfish NNUE rewrite.

## References to local code

- BCE/WDL loss: `training/titanium_training/training/trainer.py:761-769`.
- Cache-time source exclusions: `training/build_cache_from_labels_db.py:53-72`.
- Current blend implementation: `training/label_resolution.py:85-132`, `399-431`.
- Current phase cap: `training/phase_calibration.py:1-66` and `training/titanium_training/training/trainer.py:651-705`.
- Current gate orchestration: `training/flywheel_loop.py:473-526`.
