# Handoff: Remove dense BFS scatter — use layer floods only

## Goal

Eliminate `flood_scatter` (11.5% of search time) and `dist_lru_miss` reflood+scatter (15% combined) by replacing dense `[u8; 81]` distance arrays with layer-based lookups (`dist_in_layers`, `width_in_layers`). The layer flood infrastructure already exists but is gated behind `route_active=false` in the production net.

## Performance baseline (clean main, wall-maze position, 30s profile, 3.7M nodes)

| Op | % time | ns/call | Calls | Notes |
|---|---|---|---|---|
| evaluate | 33.1% | 835 | 3.6M | Eval cache hit rate 43%, TT cutoffs 2.5% |
| refresh_dist | 26.7% | 512 | 4.75M | 1.28x/node, 65% LRU miss rate |
| wall_legality | 15.3% | 372 | 3.74M | |
| **flood_scatter** | **11.5%** | **337** | **3.1M** | **THE TARGET — dense scatter to [u8;81]** |
| gen_moves | 9.9% | 5299 | 170K | |
| collect_wall_orientation | 8.9% | 2592 | 313K | |
| eval_nnue_prep | 8.5% | 381 | 2.03M | |
| nnue_incr_update | 3.7% | 194 | 1.75M | Working correctly |
| nnue_full_refresh | 2.4% | 1186 | 182K | Bucket-change only, not every move |

Key finding: `route_active=false` in production net (all route weights zero). This means:
- `flood_scatter` runs 3.1M times (the slow scatter path)
- `mat_layers` runs 0 times (the layer materialize path never fires)
- `route_active_eval` runs 0 times
- Width computation uses `.iter().filter().count()` (81-cell scan) instead of `width_in_layers` (popcount)

## What was done (partially — NOT compiling, NOT tested)

### Files changed:
- `src/titanium/search/search_impl.rs` — main refactor
- `src/titanium/eval/dist.rs` — function signatures
- `src/titanium/endgame/race.rs` — function signatures
- `src/titanium/position/game.rs` — new helper methods

### Changes made:
1. **Removed `route_active` gate in refresh_dist** — always uses `fill_ace_dist_layers_to_goal_p0/p1` (layer flood only, no scatter, no materialize)
2. **Removed `route_active` gate in width_opp** — always uses `width_in_layers` (popcount)
3. **Added `d0_sq(sq)` / `d1_sq(sq)` helpers** — wrap `dist_in_layers` for single-square pawn distance lookups
4. **Added `d0_sq_at(idx, sq)` / `d1_sq_at(idx, sq)`** — same but with explicit ply index
5. **Replaced 46 SINGLE_SQUARE reads** `self.d0[self.dist0_idx][self.g.pawn[0]]` → `self.d0_sq(self.g.pawn[0] as u8)`
6. **Changed `wall_incr_refresh_flags`** to take closures `Fn(usize) -> u8` instead of `&[u8; 81]`
7. **Changed `bff_tempo_margin_close`** to take `dist_p0: u8, dist_p1: u8` instead of `&[u8; 81]`
8. **Changed `race_outcome_gates_ab_with_dist`** to take `dist_p0: u8, dist_p1: u8, chaser_dist_to_runner_goal: u8` — CRITICAL: the chaser distance is to the RUNNER's goal, not the chaser's own goal. Original code did `d_runner_goal[g.pawn[chaser]]` = runner's goal-distance field evaluated at chaser's pawn position.
9. **Changed `race_outcome_with_dist`** signature to match
10. **Added `GameState::dist_to_goal_for_pawn(player)`** — layer flood + `dist_in_layers`, no scatter
11. **Added `GameState::dist_from_pawn_to_goal(pawn_player, goal_player)`** — for race gate chaser distance
12. **Added `materialize_distance_layers_inline`** — returns `[u8; 81]` by value, for debug-only paths
13. **Removed `d0`/`d1` dense arrays** from `DistTopoEntry` (LRU cache struct)
14. **Removed `d0`/`d1` dense arrays** from search struct and constructor
15. **Updated LRU load/store** to only copy layers, not dense arrays

### What was NOT done:
- **Did not verify the 3 pre-existing test failures** are unrelated to the refactor
- **Did not successfully compile** — last build had errors in race.rs test code
- **Did not run the full test suite** to completion
- **Did not rename `d0`/`d1`/`d0_layers` etc** to readable names (user requested this)
- **Did not add the naming rule to AGENTS.md** (user requested this)
- **Did not profile the result** to verify the speedup

## Pre-existing test failures (NOT caused by this refactor)

These 3 tests fail on clean main BEFORE any changes:
1. `certificate_poc_real_game_database` — `vw[90]` out of bounds at `game.rs:446`
2. `gate3_raw_k2_full_corpus_soundness` — same `vw[90]` crash
3. `canta_oracle_all_games_depth1_to_3` — same root cause

Root cause: `make_move` at `game.rs:444` has an `else` branch that assumes any non-pawn non-hwall move is a vwall move, without validating. A move with value > 208 (invalid) reaches this branch and `wall_slot(m)` returns > 63, indexing `vw[64]` out of bounds. Fix: add `is_vwall_move` check or bounds-check `s1 < 64` before indexing.

## What the next AI needs to do

1. **Fix the pre-existing `vw[90]` bug** in `game.rs:make_move` — add bounds check or `is_vwall_move` guard
2. **Get the refactor compiling** — the race.rs test code has signature mismatches with the changed functions
3. **Run the full test suite** and fix any remaining failures
4. **Rename all cryptic names**: `d0` → `dist_to_p0_goal_layers`, `d1` → `dist_to_p1_goal_layers`, `d0_layers` → same, `d0_layer_depth` → `dist_to_p0_goal_layer_depth`, `d0_sq` → `dist_to_p0_goal_at`, `d1_sq` → `dist_to_p1_goal_at`, `dist0_idx` → `dist_p0_layer_idx`, `dist1_idx` → `dist_p1_layer_idx`
5. **Add naming rule to AGENTS.md**: "No cryptic abbreviations. Names must be self-explanatory. `d0`/`d1` are banned — use `dist_to_p0_goal` etc."
6. **Profile the result** to verify flood_scatter is eliminated and measure the speedup
7. **SPRT gate** — this is a behavior-neutral refactor (same distances, different representation) but verify no eval changes via SPRT

## Key architectural insight

The layer flood (`fill_ace_dist_layers_to_goal`) produces `u128` layer masks where `layers[d]` = cells at BFS distance `d` from the goal. This is CHEAP (8-16 shift+OR iterations). The expensive part was `flood_scatter` / `materialize_distance_layers` which scatters those layers into a dense `[u8; 81]` array — 81 random writes with `trailing_zeros` + table lookup per bit.

The fix: keep the layer flood, skip the scatter. Look up individual squares with `dist_in_layers(layers, depth, sq)` — O(depth) bit tests, ~8-16 iterations. For width: `width_in_layers(layers, depth, d)` = popcount of one layer mask.

The LRU cache key is wall-topology only (not pawn position), so one flood serves every node with the same walls. This is why flooding from the goal (not the pawn) is correct — the cache reuse depends on it.
