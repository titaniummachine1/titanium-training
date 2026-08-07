# Wall-ordering heuristics — low-hanging fruit before the policy net

**Branch:** `perf/wall-ordering-seal-aware` (engine repo, branched from `main`)
**Prerequisite reading:** `POLICY_ORDERING_HANDOFF.md` §1a–1e
**Started:** 2026-08-07

## Why this comes before the policy net

The measurement in `POLICY_ORDERING_HANDOFF.md` §1e says:

```
CAT vs WALLS, wall-best rows   top1 15.5%   (n=32,895)
random-wall baseline           top1  7.6%
```

CAT is ~2x random at ordering walls. A heuristic that is only 2x random is
very likely beatable by a better heuristic — no training, no inference cost,
no blob format, no Rust loader. Do the cheap thing first.

The second measured fact that shapes this: **83.6% of nodes have a pawn best
move**, which CAT never scores. Pawn ordering is already `dist_to_goal*1000 +
history`. All the headroom is in the 16.4% wall-best slice.

## The specific gap

`cat::prune::move_impact_heat` is the entire wall-ordering signal:

```rust
Move::Wall { row, col, orientation } => i32::from(cat.wall_edge_heat(row, col, orientation))
```

A heatmap lookup. It scores "how hot is the edge this wall sits on" and knows
nothing about **what the wall does**. It cannot distinguish:

- a wall that completes a seal / closes a barrier, from
- a wall on an equally hot edge that touches nothing.

The engine already has the machinery, just not wired into ordering heat:
`prune.rs` has `wall_touched_squares` and `square_ahead_of_any_pawn`; there is
BFF seal work on `perf/topology-seal-lut-20260713` ("skip BFF when wall cannot
close a seal"); `barrier-race/` and `research/qbr_lmr/` hold related analysis.

## Candidate signals to add (cheapest first)

1. **Wall-contact / seal potential** — does this slot touch an existing wall or
   a board edge such that it could close a barrier? Nearly free: a bitboard
   neighbour test against `horizontal_walls`/`vertical_walls`.
2. **Detour delta** — how much does this wall lengthen the opponent's shortest
   path? This is the actual objective a wall serves. More expensive (needs a
   trial flood per wall), so gate it to the top-K by signal 1.
3. **Route intersection** — does the wall cross the opponent's current shortest
   path? Falls out of a distance field that is already computed (descent walk),
   same trick as the route planes proposed for the policy net.

## Measurement — what actually decides this

Top-1 is a proxy. The deciding metric is **node count to fixed depth**: better
ordering causes earlier beta cutoffs, so fewer nodes for the same depth.

### Confound to control for

CAT heat also drives LMR: `attention_ratio = cat_heat / max_wall_impact`
(`search_impl.rs:6468`). Changing the heat changes reductions as well as
ordering, so a naive A/B measures both at once. Either:

- hold LMR on the OLD heat and change ordering only (isolates the ordering
  effect), or
- report both arms and state plainly that the change is ordering + LMR.

Do not silently conflate them.

### Harness needed (does not exist yet)

`score-out` is node-bounded and one position per process — unusable for a
corpus A/B. Required: a batch, depth-bounded subcommand

```
titanium order-bench --input <packed rows> --depth D --output <nodes per row>
```

modelled on `cat-order-eval`'s file-in/file-out protocol. Then:

```
baseline nodes  vs  seal-aware nodes   over the same positions, same depth
```

The 200K-row validation corpus already used by `measure_cat_ordering.py` is a
ready-made position set.

### Acceptance

1. `measure_cat_ordering.py`-style top-1 on walls goes up from 15.5%.
2. Node count to fixed depth goes DOWN on the same positions.
3. Strength does not regress — match play via `tools/binary_match`, not node
   counts alone. Ordering changes can look good on nodes and lose Elo.

Only then is it worth returning to the policy net, which would have to beat
whatever this lands at, not the 15.5%.

## Status

- [x] Branch created from engine `main`
- [ ] `order-bench` harness
- [ ] Baseline node counts on main
- [ ] Signal 1: wall-contact / seal potential
- [ ] Re-measure top-1 + nodes
- [ ] Match-play strength check
