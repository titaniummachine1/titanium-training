# Training research findings — 2026-08-17

## Bottom line

The next serious experiment should be **distance-to-end discounted game outcomes**, not another walls-in-hand cap and not another blind flywheel cycle. Claustrophobia implements `gamma^(plies-to-end)` exactly and documents the reason as teaching the value head to convert advantages instead of shuffling. That is the closest external match to Titanium's measured failure: validation loss improves while playing strength falls because the target is overconfident far from the terminal.

The second-best idea is a controlled per-position search/outcome blend. Stockfish's documented `lambda` mechanism is real, but Titanium already has BCE/WDL loss and partial blend code. The unresolved problem is whether the active cache actually contains a calibrated same-position search signal, rather than separate contradictory rows or weaker self-distillation.

The most useful protocol change is not “1000 versus 100 games”; it is an external opponent and multi-time-control confirmation. A self-referential candidate-vs-champion gate can accept a net that drifts together with its training distribution. Claustrophobia's KA ladder and the barrier-race gate contract point in the same direction.

## Evidence map

| Finding | Evidence | Decision |
|---|---|---|
| Claustrophobia discount | Local `src/sample.rs:118-148`; production `value_discount=0.99` | Test first, one variable |
| Claustro replay/gating ideas | Local `replay.rs:64-135`, `configs/production2.kv:84-122` | Borrow FIFO/holdout/external-opponent concepts selectively |
| Titanium already uses BCE/WDL | `training/titanium_training/training/trainer.py:761-769` | Do not rewrite loss based on stale MSE claim |
| Titanium has partial lambda-like blend | `training/label_resolution.py:85-132`, `399-431` | Audit active source composition before adding code |
| Current phase cap | `training/phase_calibration.py:1-66` | Treat as a measured negative, do not stack with discount initially |
| Stockfish target blend | official NNUE docs `#using-results-along-the-evaluation` | Controlled same-position target arm |
| Stockfish validation discipline | official Fishtest FAQ | Add sequential/multi-TC confirmation after target work |
| KA/Sugiyama identity | local manifest + public Sugiyama README + Claustro ladder | Unresolved; no distillation |

## What was actually checked locally

- Workspace contains `engine`, `training`, `barrier-race`, `reference`, and six vendored Quoridor projects; `engines/` itself contains only the small `ace` Rust engine.
- Claustrophobia production clone is pinned at `285e78d9...`; the older `reference/Claustrophobia` copy is a different commit (`bac26f33...`), so the pinned clone is the source used here.
- Current flywheel metrics DB contains four generate-only cycles:
  - cycle 1: 2,851 games, 443,712 labels, 38,912 new prefixes, DAG ply7 638;
  - cycle 2: 2,797 games, 366,645 labels, 507 new prefixes, DAG ply7 455;
  - cycle 3: 2,803 games, 365,595 labels, 503 new prefixes, DAG ply7 455;
  - cycle 4: 2,785 games, 358,854 labels, 509 new prefixes, DAG ply7 455.
- No training/gate metrics are populated in those four rows. The two Python processes visible during research had opaque IDE/Claude command lines, not a recognizable flywheel/trainer command; no engine/training process was identified.
- The available `training/data/cache_clean_v1` has 1,740,442 rows. Its raw target column currently has 63.54% exact 0/1; the phase-cap transform makes 0.00% exact 0/1. This is a useful local consistency check, but it is not the handoff's 89.5% statistic, which came from a different cache/run. Do not silently substitute one for the other.

## Ordered experiment plan

### Experiment 1 — discounted outcomes

- First resolve the data-path blocker: canonical `labels` are aggregated by `pos_key` (`training/build_cache_from_labels_db.py:238-245`, `251-366`) and the position schema has no game id / ply field (`tools/position_store_importer/src/bin/migrate_flywheel_turso.rs:252-296`). A position can occur at different plies in different games, so applying gamma after aggregation would be invented precision.
- Either preserve `(game_id, ply, terminal_length)` through label generation, or compute the discounted target before per-position aggregation with a documented aggregation rule.
- Fixed corpus and manifest after that schema choice.
- `gamma=0.99`; use real game ply, not row order.
- Preserve current BCE, scale 400, architecture, phase-cap setting, optimizer, and gate.
- Emit raw and post-transform target histograms, by phase and game length.
- One candidate, one gate. If it loses, record the negative and stop this branch.

### Experiment 2 — same-position search/outcome blend

- Only after Experiment 1 is measured.
- Compare outcome-only to `lambda=0.25` search-WDL / `0.75` outcome-WDL on identical rows.
- Exclude raw weaker-net evaluations and confounded engine-seat outcomes.
- Record source counts and agreement before training; reject a blend with missing or non-independent signals.

### Experiment 3 — external and time-control gate

- Keep candidate-vs-champion as a regression check.
- Add a frozen external opponent if it is runnable and provenance is known.
- Confirm accepted candidates at a second, longer time control; do not treat a single short TC as a universal strength claim.
- A sequential test is preferable when its hypotheses and paired-opening assumptions are written down before the games run.

### Experiment 4 — only after target alignment

Consider Claustrophobia's data-efficiency mechanisms separately: opening randomization, race shortcut/policy supervision, tree reuse, playout-cap randomization, Q/Z mix, EMA, and bounded replay. None should be combined with the first target experiment.

## Source links

- Claustrophobia pinned repo: https://github.com/Plaaasma/Claustrophobia/tree/285e78d9e2023da2d4095ecdedc17bcf649948f6
- Stockfish NNUE docs: https://github.com/official-stockfish/nnue-pytorch/blob/master/docs/nnue.md#using-results-along-the-evaluation
- Stockfish datasets/binpack: https://github.com/official-stockfish/nnue-pytorch/wiki/Training-datasets and https://github.com/official-stockfish/Stockfish/blob/tools/docs/binpack.md
- Fishtest FAQ/SPRT: https://official-stockfish.github.io/docs/fishtest-wiki/Fishtest-FAQ.html
- KataGo methods: https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md#short-term-value-and-score-targets
- Lc0 training record source: https://github.com/LeelaChessZero/lc0/blob/master/src/trainingdata/trainingdata.cc
- Public Sugiyama project: https://github.com/sugiyama2718/Quoridor
