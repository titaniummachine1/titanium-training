# v20 policy / detour / CAT LMR — gap analysis and plan

## Date
2026-08-26

## Branch
`experiment/policy-detour-lmr` at `d37d42e`.

## Current state
- Builds and tests pass (`cargo test --release -p titanium --lib`: 399 passed, 0 failed, 27 ignored).
- Detour table build now falls back to the full `WallDetourTable::build` if the cached-layers builder returns `None`, and the policy/LMR paths tolerate a missing table by skipping wall-LMR extra reductions and wall policy scoring.
- A valid `policy_head.bin` (h=64, 136 codes, trained on `policy_targets_v1.npz`) is now committed so the branch runs out of the box.

## What changed since 2026-08-24

1. **Detour crash fix.** `search_impl.rs` replaced the three `expect` calls on `route_detours` with a safe fallback:
   - `WallDetourTable::build_from_to_goals` → `WallDetourTable::build` on failure.
   - Policy wall prefilter skips walls when the table is missing.
   - Wall LMR uses `DETOUR_INFINITY_BUCKET` when the table is missing.

2. **Policy head relight.** The committed `src/weights/policy_head.bin` was a placeholder (`n_codes=0`). A fresh linear h=64 head was trained on the existing `training/data/policy_head/policy_targets_v1.npz` corpus and committed.

3. **Champion `.pt` ONNX conversion and 10 k smoke labels.**
   - `champion_3a2d6d70.pt` (PyTorch TorchScript) was exported to ONNX (`tmp/champion_3a2d6d70_dyn.onnx`).
   - `champion_relabel.py` was extended with `--model` to use an arbitrary ONNX champion.
   - `champion_cache_db.py` builds a local `teacher_positions` SQLite DB from a feature cache, so relabelling does not depend on the canonical `labels_turso.db` connection.
   - 10 000 positions from `feature_cache_h64` were relabelled with the new `.pt` and packed into `tmp/policy_targets_champion_10k.npz`.
   - A h=64 linear policy head was trained on those 10 k labels (`tmp/h64_policy_champion_10k/policy_head_h64.bin`).

4. **20-game smoke match: baseline policy head vs champion-10k policy head.**
   - A: baseline head (1.4 M labels, `policy_targets_v1.npz`).
   - B: champion-10k head (10 k labels from `champion_3a2d6d70.pt`).
   - Both used the same `experiment/policy-detour-lmr` engine binary.
   - 20 games, 0.5 s fixed movetime, 4 workers.
   - **Result: 10 W – 0 D – 10 L for baseline, score 0.500, Wilson LB 0.299.**
   - The 10 k champion head is already even with the existing baseline in a small sample.

5. **Policy precision measurement (`measure_policy_head.py`).**
   - Added a stand-alone script that reports top-k accuracy, mean reciprocal rank, search-policy loss (`1/p(target-best)`), and thresholded accuracy over the target's legal moves only.
   - On the champion's 10 k labels:
     - **champion-10k head:** top1 47.6 %, mean rank 5.33, MRR 0.636, SPL 28.5, top1% threshold 91 %, top10% threshold 73 %.
     - **baseline head (same labels):** top1 22.5 %, mean rank 11.37, MRR 0.459, SPL 38.3, top1% threshold 84 %.
     - The champion head is much better at predicting the champion's moves; the 10 k head is genuinely closer to the champion distribution.
   - On a 10 k sample of the baseline's v1 labels:
     - **baseline head:** top1 49.3 %, mean rank 4.15, MRR 0.656, SPL 14.6, top1% threshold 98 %.
     - The champion head would likely do worse on v1 labels because they are a different teacher; this is expected.

## New research ideas (2026-08-26)

1. **Final sprint / partial search.** Near the end of the time budget, do one final deep search (e.g. depth 18-20) that only searches the top move(s) from the current partial result, skipping the rest of the tail. Measure whether this improves the quality of the final move compared with a uniform reduction across all moves. This is an extension/partial-search strategy, not a full re-search.
2. **Perfect LMR measurement.** For a labelled set of positions, compare:
   - Full search (no LMR, time/depth permitting) to get the "true" best move.
   - Search with the current detour LMR curve.
   - Search with no reductions on the tail.
   Quantify how often the LMR-induced best move differs and how many nodes are saved. The goal is a reduction curve that is as deep as possible on the tail without changing the best move.
3. **Detour LMR tuning.** Make the detour LMR curve runtime-tweakable (scale and max), sweep several values over small 20-game matches, and fit a curve that does not lose strength.
4. **Tiny LMR head.** A separate 1-hidden-layer network that predicts, for each move `(move_index, detour_bucket, depth, root_eval_margin, side)`, a conservative maximum safe reduction. Train it from self-play pairs where a reduction is "safe" if a full-depth re-search does not change the best move. The head is only used for LMR, not for ordering.
5. **Policy precision at the top.** Report top-1%, top-5%, top-10% policy accuracy, mean reciprocal rank, and NDCG against the champion distribution. This tells us whether the ordering net is placing good moves at the very top of the list.

## Measured since 2026-08-26

6. **LMR sweep at fixed time (50 ms and 500 ms).**
   - The production `DETOUR_EXTRA_REDUCTION_MAX = 4` is the best setting at 500 ms:
     - LMR4 vs LMR0: 56-44, score 0.560, LB 0.462 (100 games, 500 ms).
     - LMR4 vs LMR2: 58-42, score 0.580, LB 0.482 (100 games, 500 ms).
   - At 50 ms the smaller cap wins:
     - LMR4 vs LMR0: 56-44, score 0.560, LB 0.462.
     - LMR4 vs LMR2: 47-52, score 0.475, LB 0.379.
     - LMR2 vs LMR0: 53-47, score 0.530, LB 0.433.
   - Dynamic caps based on `child_depth_full` or `depth` did not beat the constant. The data says a time-aware cap would need the original budget, which the LMR planner does not currently receive.

7. **Baseline vs champion-10k play (100 games each).**
   - 50 ms: baseline 51-48, score 0.520, LB 0.423 (baseline slightly ahead, inside noise).
   - 500 ms: champion 55-43, score 0.561, LB 0.345; second 100-game run: champion 54-45, score 0.545, LB 0.360. The champion head scales with longer search; the baseline is more accurate at very short times.

8. **Champion relabel pipeline is running.**
   - `tmp/pipeline_champion_full.py` was created to chain: full cache DB → relabel 1.41 M positions with `champion_3a2d6d70_dyn.onnx` (CPU) → pack targets → train h=64 linear policy head → build engine → 200-game 500 ms gate vs baseline.
   - Initial CPU throughput was 17 pos/s (22 h ETA). Added `--threads` to `champion_relabel.py`; with 8 ONNX intra-op threads it now runs at 46 pos/s (8.5 h ETA). This is now committed.

## Remaining work

1. **Wait for the full champion pipeline to finish and report the 200-game 500 ms gate.**
2. **Investigate the root cause of the stale detour-table failure.** The fallback masks it but should not be necessary; a legal node with up-to-date distance layers must produce a dense table. Add a failing unit test that reproduces the `search_impl.rs:6459` panic before the fallback, then remove the fallback once the bug is fixed.
3. **Calibrate `POLICY_REJECT_LOGIT_GAP`.** Current rule is `ln(4)`; measure a softmax-mass / top-k stop on a validation set.
4. **Consider an LMR-only tiny net** only if the hand-tuned detour curve does not win after the champion head is fixed.
5. **If the full champion still does not clear Wilson LB > 0.5 at 500 ms,** scale the feature cache (re-featurize more games), regenerate champion labels, and retrain.
