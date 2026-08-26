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

## Remaining work

1. **Scale the champion relabel.** 10 k labels is too few; the head reached 48.2 % top-1 / 5.11 mean rank vs the baseline 49.0 % top-1 / 4.26 mean rank, yet still tied in play. Run the full 1.4 M cache through the champion `.pt` (or a larger sample, e.g. 200 k–500 k) and retrain. The bottleneck is CPU inference at ~17 pos/s; use `--backend directml` if a discrete GPU is available, or let the CPU run overnight.
2. **Re-run the match** with the full-champion head against the baseline and the 100-game gate vs `main`.
3. **Investigate the root cause of the stale detour-table failure.** The fallback masks it but should not be necessary; a legal node with up-to-date distance layers must produce a dense table. Add a failing unit test that reproduces the `search_impl.rs:6459` panic before the fallback, then remove the fallback once the bug is fixed.
4. **Calibrate `POLICY_REJECT_LOGIT_GAP`.** Current rule is `ln(4)`; measure a softmax-mass / top-k stop on a validation set.
5. **Consider an LMR-only tiny net** only if the hand-tuned detour curve does not win after the champion head is fixed.
