# Claustrophobia training research

**Date:** 2026-08-17  
**Source:** `training/external_sources/claustrophobia/repo`, commit `285e78d9e2023da2d4095ecdedc17bcf649948f6`  
**License:** MIT; provenance is recorded in `training/external_sources/claustrophobia/source_manifest.json`.

## Executive finding

The strongest transferable idea is real and precisely implemented: decisive outcomes are discounted by distance to the end. It is not the same mechanism as Titanium's failed walls-in-hand cap. Claustrophobia's formula is in `src/sample.rs:118-148`:

```text
for a decisive win:
    target = sign(player, winner) * gamma^(total_plies - 1 - sample_ply)
```

The terminal searched position remains ±1; earlier positions decay toward zero. `gamma >= 1` or non-finite gamma is the exact legacy off-switch. Draw and goal-distance cap proxies are deliberately not discounted. Sparse samples use their recorded real ply (`assign_values_discounted_at`), not their index in a filtered sample vector.

At `gamma=0.99`, the multiplier is approximately 0.818 after 20 plies, 0.669 after 40, 0.448 after 80, and 0.366 after 100. This directly attacks hard outcome labels in early/mid positions without pretending that walls-in-hand alone determines confidence.

## Production settings that are actually evidenced

| Mechanism | Claustrophobia source | What it does | Titanium verdict |
|---|---|---|---|
| Discounted decisive value | `configs/production.kv:45-47`, `src/sample.rs:118-148` | `gamma^(plies-to-end)` target | **First experiment**; one isolated A/B |
| Resignation holdout | `configs/production.kv:35-43`; `src/selfplay.rs` holdout logic | Resigns at -0.8, but plays 10% of resignation candidates to measure false positives | **Adopt guard concept**, not necessarily threshold; record false-resign rate |
| Race shortcut | `configs/production.kv:48-49`; `src/selfgame.rs:276-307` | Exact/near-exact no-wall race policy, one-hot policy target, no MCTS | **Useful only if policy data is trained**; current Titanium value-only path should not claim this fixes value labels |
| Q/Z mix | `configs/production2.kv:77-78`; `src/selfgame.rs:918-925` | `(1-q_mix)*discounted_z + q_mix*q_root` | **Test later**; only if root Q is recorded and its calibration is measured |
| Playout-cap randomization | `configs/production2.kv:63-71`; `src/selfgame.rs:827-835` | 25% full noisy searches create samples; cheap searches steer unrecorded trajectories | **Potential throughput experiment**, not a target fix |
| Opening diversification | `configs/production2.kv:79-80`; `src/selfgame.rs:83-101` | Up to two unrecorded random opening plies | **Adopt as data-generation guard** if current DAG/opening diversity audit confirms it is needed |
| Tree reuse | `configs/production2.kv:53-55`; `src/selfgame.rs:47-53` | Reuses played subtree for roughly 1.5–2x effective simulations | **Search/data efficiency candidate**, separate gate |
| FIFO replay | `src/replay.rs:64-135` | Hard sliding window; oldest sample evicted first; uniform sampling with replacement | **Test recency window**, but do not conflate it with a target change |
| Cosine + warmup | `configs/production2.kv:97-98`; `src/train.rs:70-135` | Explicit schedule; production uses warmup and cosine floor | **Use only after target A/B**, as a separate change |
| EMA export | `configs/production2.kv:99-102`; `src/train.rs:422-442` | Gate smoothed weights, training iterate continues | **Later candidate**; it can reduce checkpoint noise but cannot repair bad labels |
| GSPRT-style gate | `configs/production2.kv:104-122`; `src/eval.rs:564-577` | Pairing, early LLR stop, threshold fallback | **Borrow protocol ideas**, but use Titanium's stronger gate policy |

The later configs are informative because they separate fresh and resumed training. `production2.kv` uses fresh-net `lr=1e-3`, `q_mix=0.5`, `ema=0.999`, and 300k FIFO capacity. `production8.kv` uses `q_mix=0.25`, `lr=1e-4`, 600k capacity, external opening pairs, and `gating.win_threshold=0.52` with `min_games=60`. Those are not universal optima; they are lineage-specific settings.

## Important negative / limitation

The public release is **model-only**, not a public replay corpus. `source_manifest.json:40-61` says the expected state/policy/value shards and `runs/corpus_v2` are absent from Git, LFS, and release assets. Therefore the requested Claustrophobia-vs-Titanium target histogram cannot be measured from `champion.pt`: a trained model does not contain the original target distribution. Any claim that their histogram is softer needs their actual replay or a new self-play run.

The two local copies are not identical: the production clone is commit `285e78d...`; `reference/Claustrophobia` is commit `bac26f33...`. The production clone is the authoritative pinned source for this report.

## Why this matters to Titanium

Titanium is not using Claustrophobia's conv net or policy head. `training/titanium_training/training/trainer.py:561-769` shows a value-only HalfPW model with BCE on `sigmoid(eval_cp/scale)` and a phase cap applied at dataset fetch. The cap is a different hypothesis: it clamps target magnitude from walls-in-hand. Discounting is a distance-to-terminal hypothesis and must be tested independently.

The current trainer has another important semantic fact: `exclude_solved` removes both-hands-empty race positions (`trainer.py:594-613`). Claustrophobia's race shortcut is therefore not a reason to keep those rows in Titanium's value training; it is mainly useful for a future policy head or for exact endgame supervision.

## Recommended experiment

1. Freeze the current champion and data manifest.
2. Resolve the current data-path blocker before coding the knob: the canonical label cache aggregates by position key and does not retain game id / ply. Preserve `(game_id, ply, terminal_length)` or discount each game observation before aggregation; never derive the exponent from cache row order.
3. Add only a target-construction option that applies `gamma=0.99` to decisive game outcomes using the preserved real game ply; leave phase cap, architecture, LR, cache, and gate unchanged.
4. Emit a target histogram and per-phase means before training. This is mandatory proof that the change reached the data path.
5. Train one candidate from the same champion and gate it under the existing one-change protocol. Do not combine discount, cosine, exclusion, Q/Z, or EMA in this first test.
6. Keep the candidate only if it beats the champion; validation-loss improvement is not acceptance evidence.

A good follow-up is a small gamma sweep (`1.0`, `0.995`, `0.99`, `0.98`) on a fixed corpus, but only after the single `0.99` mechanism has a data-path proof and one strength gate.

## References

- Local source: `training/external_sources/claustrophobia/repo/src/sample.rs`, `selfgame.rs`, `replay.rs`, `train.rs`, `eval.rs`.
- Local production configs: `training/external_sources/claustrophobia/repo/configs/production.kv`, `production2.kv`, `production8.kv`.
- Public pinned source: https://github.com/Plaaasma/Claustrophobia/tree/285e78d9e2023da2d4095ecdedc17bcf649948f6
- Public config: https://github.com/Plaaasma/Claustrophobia/blob/285e78d9e2023da2d4095ecdedc17bcf649948f6/configs/production.kv
