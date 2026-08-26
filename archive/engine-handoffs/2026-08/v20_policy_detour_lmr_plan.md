# v20 policy / detour / CAT LMR — gap analysis and plan

## Date
2026-08-24

## Branch
`experiment/policy-detour-lmr` at `562d0ff` (merged with main).

## Current state
- Builds and tests pass (`cargo test --release -p titanium --lib`: 399 passed, 0 failed, 27 ignored).
- Uncommitted work on policy head, detour table, and LMR wiring is present.

## Design vs. implementation gaps

1. **Detour is not the sole LMR driver.**
   - `v16_lmr.rs:396-421` adds a detour-based *extra* reduction on top of `ace_graduated_lmr_reduction(move_index, depth)`.
   - The intended design is for the detour score (or CAT heat) to *replace* the move-index schedule.

2. **CAT does not steer inner-node LMR.**
   - `src/titanium/search/cat_index_lmr.rs` is deleted.
   - `cat/prune.rs:820-870` still has `cat_heat_child_depth` / `cat_lmr_total_reduction`, but they are not called from `search_impl.rs`.
   - CAT only survives at root (`lazy_smp_value_filtered_moves`) and as a tie-break.

3. **Policy scores the wrong prefix.**
   - `search_impl.rs:6436-6480` takes the **first 24 quiet walls in baseline order** and scores only those.
   - Intended behavior: score *all* legal moves, keep the top 24 by policy score, or stop sooner under a calibrated irrelevance/zero-mass rule.

4. **Policy stopper is uncalibrated.**
   - `POLICY_REJECT_LOGIT_GAP = ln(4)` (`search_impl.rs:198`) is a provisional logit-gap rule.
   - It is not a softmax-probability or cumulative-mass rule and has not been measured on validation data.

5. **Policy head binary may be stale.**
   - `src/weights/policy_head.bin` is untracked.
   - `HANDOFF_POLICY_HEAD.md` warns that `champion_labels_v2/` has wrong wall labels and the embedded head may be from those bad labels.

## Minimal ordered plan

1. Decide the single LMR authority:
   - Option A: detour table only;
   - Option B: CAT heat only;
   - Option C: fused (one as base, other as correction).
2. Replace the move-index baseline in `plan_v16_wall_lmr` with the chosen authority.
3. Rework `PolicyPrefixState` to score *all* legal candidates, sort by score, and select top-24 / cumulative-mass stop.
4. Include pawn moves in policy scoring (they are currently skipped).
5. Retrain the policy head on fixed champion labels (fix wall decode, regenerate `champion_labels_v2/`, retrain value, then policy) and commit the resulting `policy_head.bin`.
6. Validate: perft-5 startpos + documented `c2v` position; bench node count; 100-game match vs main; Wilson LB > 0.5.

## Implementation (2026-08-24)

Implemented the agreed simple design in `experiment/policy-detour-lmr`:

- **Single policy network** (the existing `policy_head.bin` embedded head).
- **Detour prefilter for policy**: the dense `WallDetourTable` is built once per node before policy scoring. Walls are sorted by detour log-bucket and only the best slots are passed to the policy head, so dot products stay capped at `POLICY_PREFIX_MAX` (24) including all pawns.
- **Policy head handles the head**: all selected pawn and wall candidates are scored, sorted by raw logit, and fed to `PolicyPrefixState` for the logit-gap stop. Accepted head moves get a `0..400` prior.
- **Detour drives wall LMR**: `v16_lmr.rs` unchanged in this step; it already adds a detour-log-bucket extra on top of the ACE move-index base. Policy-accepted walls skip the detour extra (`policy_protected`).
- **CAT's simple job**: left as the root tail handler (`lazy_smp_value_filtered_moves` / `move_impact_heat` tie-break). Inner-node tail ordering and LMR use history/progress + detour; adding per-node `CorridorAttention` was avoided because of its measured search-time cost.
- **Pawns are now policy-scored**: `order_moves_prior` adds the normalized policy score to both `ORD_PAWN_IDLE` and `ORD_PAWN_PROGRESS` bands (but not to TT/killer/countermove slots).

### Validation

- `cargo test --release -p titanium --lib`: **399 passed, 0 failed, 27 ignored**.
- `titanium perft 5`: **28,837,934,502 nodes** (correct) in 14.6 s.
- `titanium bench 5 20`: completed (576,758,690,040 nodes in 282.7 s).

### Ordered backlog (easiest → hardest)

1. **(done)** Detour LMR futility curve: make extra reduction equal to the detour log-bucket, clamped at `DETOUR_EXTRA_REDUCTION_MAX`.
2. **(next)** Quick smoke: perft-5, bench-5-20, unit tests after each tuning change.
3. **(next)** Run a short 20-game match vs `main` to check the tuned detour LMR does not lose before a full gate.
4. **(later)** Calibrate or replace `POLICY_REJECT_LOGIT_GAP` with a cumulative softmax-mass / top-k stop on a validation set.
5. **(later)** Fix and retrain the embedded `policy_head.bin` if it is from the old corrupted labels.
6. **(hardest — decision point)** If hand-tuned detour + policy head is not enough, build a tiny (1-hidden-layer) LMR policy network that predicts a conservative maximum safe reduction per (move_index, detour_bucket, depth, root_eval_margin). It would be trained from search self-play with a conservative bound (never allow a reduction that changes the proven best move). Keep it as a separate optional head so the main policy head stays focused on ordering.
