# Rejected: Straight-line pre-BFS witness filter

**Date:** 2026-08-04
**Branch:** perf/straight-line-witness-v2 (reverted, not merged)
**Position tested:** wall-maze, 30s profile, 3.7M nodes

## What it did

Before running BFS flood in `trial_and_learn` (movegen wall legality), check if
the player has an unobstructed straight-line corridor to its goal row (same
column, one step per row toward goal). If clear, mint that corridor as a
`PathWitness` and skip the flood. If intercepted, fall through to BFS normally.

Implementation was a compile-time const table (`STRAIGHT_LINE_WITNESSES`) keyed
by `(player, row, col)` — runtime cost was one array lookup + one AND + one
compare (only horizontal walls can intercept a vertical corridor).

## Why it was rejected

**Movegen got 8.5% slower, not faster.** Measured on wall-maze:

| Op               | Main ns    | Branch ns  | Delta      | % change |
|------------------|------------|------------|------------|----------|
| wall_legality    | 1,390,839,200 | 1,508,533,300 | +117,694,100 | +8.5% slower |
| gen_moves        | 904,214,800 | 979,661,300 | +75,446,500 | +8.3% slower |
| collect_wall_orientation | 811,183,600 | 882,993,700 | +71,810,100 | +8.9% slower |

**Zero floods were skipped.** `wall_flood_exact` call count was identical
(2,123,887) in both main and branch — the straight-line check never succeeded
because wall-maze has walls in the players' columns, so the corridor was
always intercepted. The filter was pure overhead.

## Why it can't win in general

`wall_legality` is only 15.3% of total search time. The flood is a subset of
that. Even if the filter cut half the floods, the max possible gain is ~7% of
total — and the filter's per-call overhead eats that on positions where the
corridor is intercepted (which is most wall-heavy positions, exactly where the
flood is most expensive).

The dominant costs are `evaluate` (33%) + `refresh_dist` (27%) = 60% of time.
Movegen optimization can only attack the remaining 40%.

## Conclusion

Not worth it. The straight-line corridor is too rarely clear in real positions,
and the movegen slice is too small relative to eval+refresh to matter even when
it works.
