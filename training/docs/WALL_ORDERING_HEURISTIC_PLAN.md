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

### QBR's tight-wall classifier — the signal we want, never tried for ordering

`research/qbr_lmr/qbr_lmr_extract.rs:52` — "a wall is *tight* if it touches
either pawn's BFS shortest-path edge set":

```rust
fn wall_is_tight(&self, wall: Action) -> bool {
    wall_touches_pawn_shortest_edge(&self.mine, wall)
        || wall_touches_pawn_shortest_edge(&self.opponent, wall)
}
```

Built from `distances_to_row(...).pawn_shortest_edges(...)` — i.e. derived from
a distance field that has already been computed, by descent. Exactly the cheap
route-intersection signal (signal 3 above), and exactly what
`move_impact_heat`'s bare heat lookup lacks.

QBR used it as an LMR **never-reduce gate**. It has never been tried in
Titanium as an **ordering key**. Titanium already has the inputs in scope:
`d0_sq`/`d1_sq` are available inside `order_moves_prior`.

### The QBR LMR SPRT rejection is CONFOUNDED — do not treat it as settled

`research/qbr_lmr/README.md` records "REJECT — SPRT H0, n=2000, ~-26 Elo".
That result tested **QBR LMR layered on top of Titanium's existing move
ordering**, not QBR LMR as such.

LMR reduces *late* moves. Its value is downstream of ordering quality: if the
ordering is poor, "late" contains good moves and reductions actively destroy
them. QBR's own engine reported +55 Elo for the same mechanism with its own
ordering. So the -26 Elo measures the interaction, not the mechanism.

Two consequences:

1. This is an independent argument for fixing ordering **first** — it gates
   both the policy net and LMR.
2. **Re-run the QBR LMR gate after ordering improves.** The frozen A/B
   definition and SPRT parameters are already written up in that README;
   reuse them so the two runs are comparable.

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

---

## MEASURED: the pawn-before-wall prior is static, and it should not be

`order_moves_prior` scores a pawn move `1_000_000 - dist*1000 + history`,
above every wall path (killers 900K/850K, countermove 870K, then butterfly
history, then CAT heat). **Pawn moves are ordered ahead of walls at every
node** — no dependence on stage, ammunition, or race position.

Measured on 400K validation rows (`analyze_ordering_structure.py`,
raw: `ordering_structure.json`). `P(best move is a wall)`, base rate 16.4%:

### By the mover's walls in hand

```
0 walls  ->  0.0%   (132,867 rows — no wall candidates exist)
1        -> 15.7%
2        -> 28.3%
5        -> 33.7%   <- peak, 2.06x base
8        -> 14.8%   (opening; the pawn race dominates)
```

Not monotonic. It peaks around 5 walls and falls off at BOTH ends.

### By game stage (walls placed)

```
early   (4-7)    20.9%   1.27x
mid     (8-11)   32.2%   1.96x
late    (12-15)  29.9%   1.82x
endgame (16-20)  11.4%   0.70x
```

### By race progress (`opp_dist - own_dist`, n=40,000)

```
far behind (<=-4)  21.9%   1.33x
behind (-3..-1)    22.0%   1.33x
level (0)          19.4%   1.18x
ahead (1..3)       15.4%   0.94x
far ahead (>=4)    12.0%   0.73x
```

Monotonic: losing the race -> place walls; winning it -> just run.

### By mover x opponent ammunition (the interaction the marginals hid)

```
mover 1   / opp 0     19.0%   1.16x
mover 1   / opp 1-3   10.0%   0.61x   <- hold the last wall while opp is armed
mover 1   / opp 4+    21.7%   1.32x
mover 2-6 / opp 0     30.4%   1.85x
mover 2-6 / opp 1-3   28.6%   1.74x
mover 2-6 / opp 4+    32.5%   1.98x
mover 7+  / opp 4+    20.3%   1.24x
```

With one wall left the mover's behaviour flips on whether the opponent is
still armed: 10.0% when they are, 19.0% when they are not. A model keyed only
on the mover's own count cannot express that.

### Caveat on the corpus

Endgame-heavy: mean 16.6 walls placed, 288K of 400K rows in the 16-20 bucket.
That is what drags the base rate to 16.4%. The midgame regime — where the
signal is strongest — is under-represented relative to how much it matters.
Re-weight or re-capture before fitting any values to these numbers.

---

## BACKLOG — dynamic, resource-aware move ordering

The design this measurement supports. **Values are to be fitted/tuned, not
guessed**; the tables above give the shape and the thresholds.

**B1. Make the pawn base score a function, not a constant.**
Replace the literal `1_000_000` with `pawn_base(mover_walls, opp_walls,
walls_placed, dist_diff)`. Keep pawns above walls where the data says so
(0 walls, endgame, far ahead) and lower the gap where it says otherwise
(2-6 walls in hand, midgame, behind in the race). Pure ordering change, so
the LMR confound (`attention_ratio`) is avoidable by leaving LMR on the old
heat for the first A/B.

**B2. Key on BOTH players' wall counts separately, not a combined total.**
Required by the `mover 1 / opp 0` vs `mover 1 / opp 1-3` flip above.

**B3. Include race progress.** `dist_diff` is already computed in search
(`d0_sq`/`d1_sq` are right there in `order_moves_prior`), so this is free.

**B4. Game-length / stage term.** `walls_placed` (popcount of both wall
bitboards) is the cheapest stage proxy and is already in the position. A
predicted-game-length term is a possible refinement, but stage-by-walls-placed
should be tried first because it costs one popcount.

**B5. Tune by SPSA, not by hand.** There is prior art on the
`perf/ordering-policy-spsa` branch. Fit against node count on a stage-balanced
position set, then confirm with match play.

**Open question worth testing separately:** the ordering *within* the ladder
may also be wrong, not just the pawn/wall split — e.g. whether killers should
outrank pawn progress in midgame. Cheap to A/B once `order-bench` exists.

---

---

## RESULT — B1 first cut: shape validated, values wrong at the edges

Baseline vs `b1-pawnbase`, depth 6, 1,200 stage-balanced positions.

```
                  baseline       candidate     change
     TOTAL      38,615,521      37,936,381    -1.76%
     early       4,043,693       4,713,562   +16.57%   <- REGRESSION
       mid       5,224,115       4,454,178   -14.74%
      late      10,045,559       8,467,038   -15.71%
   endgame      19,302,154      20,301,603    +5.18%   <- REGRESSION

paired per-position (n=1,200)
  geometric mean ratio   0.9903
  median ratio           1.0000
  fewer nodes            310  (25.8%)
  more nodes             245  (20.4%)
  identical              645
```

**Verdict: do not ship. Keep the mechanism, retune the values.**

Read it as a mixed result, not a win. The headline -1.76% is not worth
anything: the median ratio is exactly 1.0000, 645 of 1,200 positions are
untouched, and wins (310) barely outnumber losses (245).

What IS informative is the stage split, because it splits the way the earlier
measurement predicted:

- **mid -14.7% and late -15.7%** — precisely the buckets where
  `P(best is wall)` peaked at 32.2% / 29.9%. Trying walls earlier there really
  does pay, and the effect size is large.
- **early +16.6% and endgame +5.2%** — the buckets where `P(best is wall)` was
  20.9% / 11.4%, i.e. below or near base rate. The first-cut constants push
  walls up there too, and it costs nodes.

So the SHAPE from `ordering_structure.json` is real and reproduces in node
counts. The magnitudes are wrong at both ends. That is exactly the case for
B5 (SPSA) rather than more hand-picked constants — and the fit should be per
stage bucket, since one global scalar cannot be right for four regimes with
opposite signs.

### CORRECTION: this is not an ordering-only measurement

An earlier note claimed leaving LMR on the old CAT heat isolates the ordering
effect. **That was wrong.** LMR, late-move pruning and futility all key on
`ordered_index`, not on CAT heat. Reordering moves changes which ones are
"late" and therefore which get reduced or pruned.

The evidence is in the run: **426 of 1,200 positions (35.5%) returned a
different score** at the same fixed depth. In a plain alpha-beta that number
would be zero.

Consequences:

1. No node-count delta on this engine is attributable to ordering alone. It
   is ordering **plus** the reduction schedule the new order induces.
2. Because scores change, node counts cannot be the only gate. A change can
   cut nodes by reducing moves it should have searched. **Match play is
   mandatory, not confirmatory.**
3. If a truly isolated ordering measurement is wanted, it needs a build with
   LMR/LMP/futility disabled, benched separately. Worth doing once to size how
   much of the effect is ordering vs reduction.

---

## CONFIRMED — path convergence/divergence is the strongest signal found

Hypothesis: when losing, separate your path from the opponent's; when winning,
share it, *because a wall on a shared corridor blocks them as much as you*.

Measured over 60,000 positions (50,193 with a pawn best move),
`analyze_path_overlap.py`, raw: `path_overlap.json`. Rate at which the
search's best PAWN move lands on a cell inside the opponent's shortest-path
DAG:

```
far behind (<=-4)   16.8%
behind (-3..-1)     24.5%
level (0)           33.0%
ahead (1..3)        37.0%
far ahead (>=4)     35.6%
base                31.4%   (mean own-path overlap with opponent: 26.5%)
```

Monotonic, and a **2.2x swing** from far-behind to ahead. The search already
plays this way; the ordering has no idea. This is a larger and cleaner effect
than the pawn/wall split that motivated B1.

Why it matters more than the wall work: pawn moves are the best move **83.6%**
of the time and are currently ranked by raw `dist_to_goal` greed with no
strategic content whatsoever. This gives them their first discriminator.

Cost: the two shortest-path DAGs come from distance fields already computed in
`order_moves_prior` (`d0_sq`/`d1_sq`) by descent — the same machinery as QBR's
`wall_is_tight`, which ORs the two edge sets where overlap ANDs them.

---

## TRAP — "moves walked since start of game" is NOT available

Flagged by the user, and it is real. Two separate problems:

1. **Packed states carry no history.** `titanium_game_from_packed` sets
   `hist_len = 0` (this is the same fact behind bug A in
   `POLICY_ORDERING_HANDOFF.md` 1c). So any ply or move-count feature is
   simply absent offline — it cannot be recovered from the corpus, only read
   from a live search.

2. **Distance from the start row is not the number of moves walked.** A pawn
   that advanced, stepped sideways, and was pushed back has walked more moves
   than its row progress shows. Row progress is a LOWER BOUND on moves walked,
   never the count. It is only equal if the pawn moved strictly forward every
   turn.

The counter would only be valid measured from both pawns on their starting
edge with every move since recorded — which the corpus does not have.

**Use instead:** `walls_placed` (popcount of both wall bitboards) as the stage
proxy. It is exact, derivable from any position, already used by B1, and needs
no history. If a true ply counter is ever wanted as a feature, it has to be
captured into the row at log time, not reconstructed.

---

## RESULT — convergence term: strong correlation, NO node gain. Do not ship.

The path-overlap signal is the strongest correlation found in the corpus
(2.2x monotonic swing). Implemented as an ordering term — sub-step +-300
bias for pawn moves landing on the opponent's shortest-path DAG, scaled by
race position — it **did not pay off**.

`b1-conv` (B1 + convergence) vs baseline, depth 6, 1,200 positions:

```
     TOTAL      38,615,521      39,415,080    +2.07%   <- WORSE than baseline
     early       4,043,693       4,784,338   +18.32%
       mid       5,224,115       4,448,322   -14.85%
      late      10,045,559       9,432,808    -6.10%
   endgame      19,302,154      20,749,612    +7.50%

paired: geo-mean 0.9946, median 1.0000, 309 better / 270 worse / 621 same
```

Against B1 alone the convergence term is a **regression**: geometric mean
1.0043, and it undid most of B1's best bucket (late went from -15.71% to
-6.10%).

### The lesson, which is worth more than the change

**A strong correlation with the best move does not imply an ordering gain.**
The overlap signal genuinely describes how the search plays — 16.8% -> 37.0%
is not noise. But ordering only pays when it moves a good move *earlier than
it would otherwise have been tried*. If TT, killers, countermove and history
already surface those moves, re-ranking them buys nothing and only perturbs
the reduction schedule.

Every future signal must be validated this way before belief. The corpus can
say "this correlates"; only `order-bench` can say "this cuts nodes".

### Not measured here

`opp_shortest_path_cells()` runs at every `order_moves_prior` call — an 81-cell
descent per node. Node counts are blind to that cost. If this term is ever
revisited, wall-clock must be measured too; on nodes alone it looks free, and
it is not.

### Before abandoning the idea

Three things could still rescue it, in cost order:

1. **Wrong magnitudes/boundaries.** +-300 and the five race buckets were
   hand-picked from the corpus rates. SPSA (B5) may find a shape that works.
2. **Wrong target.** The signal may belong in *evaluation* rather than
   ordering — "am I safe from being blocked" is a positional fact, not a
   move-ordering hint.
3. **Wrong tier.** It is currently a pawn-move tie-break. It may matter more
   as a WALL signal: prefer walls that cut the opponent's corridor without
   cutting your own — the asymmetric-cut idea, which is what the overlap
   measurement really points at.

(3) is the most promising and is closest to QBR's `wall_is_tight`, which is
still untried as an ordering key.

---

## Status

- [x] Branch created from engine `main`
- [x] Measured: static pawn-before-wall prior, and where it is wrong (B1-B4
      thresholds established)
- [ ] Read `barrier-race/` and `research/qbr_lmr/` for the seal/contact design
- [ ] `order-bench` harness (depth-bounded, batch, node counts)
- [ ] Baseline node counts on main
- [ ] B1: stage/resource-conditional pawn base score
- [ ] Signal 1: wall-contact / seal potential
- [ ] Re-measure top-1 + nodes
- [ ] Match-play strength check

---

## RESULT — the asymmetric cut is inert in search, and it explains CAT

`asym` ranks the search-best wall first **88.1%** of the time vs CAT's 15.5%.
Implemented as a two-stage gate (CAT heat picks top-6, exact detour delta
ranks them) it produced **nothing**.

Isolation build (B1 and the convergence term both disabled, asym only):

```
     TOTAL      38,615,521      39,049,942    +1.12%
     early       4,043,693       3,956,415    -2.16%
       mid       5,224,115       5,259,661    +0.68%
      late      10,045,559      10,531,712    +4.84%
   endgame      19,302,154      19,302,154     0.00%
  paired: geo-mean 0.9958, 1,039 of 1,200 positions IDENTICAL
```

### ATTRIBUTION CORRECTION

The stacked build (B1 + convergence + asym) showed mid -18.28% / late -12.28%
and those were reported as asym's. **They are not.** Isolated, asym gives mid
+0.68% and late +4.84%. The mid/late gains belong to **B1**. Likewise the
early/endgame regressions in the stack are B1's and the convergence term's —
stage-gating asym changed them by ~0.2pp, which is what proved asym was not
their cause.

Lesson: never attribute a stacked result to the newest layer. Isolate.

### Why an 88% signal is worth nothing here

1,039 of 1,200 positions were byte-identical, i.e. asym almost never fires.
It occupies exactly CAT's slot: walls where history is silent, above CAT's
floor, inside the top-6, in the mid/late stage. And that slot was already
measured — see `POLICY_ORDERING_HANDOFF.md` 1f: **the best move lands in it
only 2.4% of the time** (14.7% of wall-best rows).

So the ceiling on ANY improvement to CAT's slot is ~2.4% of nodes, no matter
how accurate the replacement. 15.5% -> 88.1% inside a 2.4% slot is still ~0.

### What this settles about CAT

CAT is close to dead weight — but **replacing it is not worth doing either**.
The value, if any, is in *deleting* it and reclaiming its per-node cost, not in
making it accurate. That is a `--no-cat` A/B on nodes AND wall-clock, not a
new heuristic. (Note `experiment/no-cat-in-eval` already reported +78 Elo for
removing the CAT eval plane; this is the ordering/LMR use, which is separate.)

### The law, now confirmed three times

Corpus top-1 accuracy does NOT imply search efficiency:

| signal | corpus top-1 | node effect |
|---|---|---|
| convergence | 2.2x monotonic swing | +2.07% (worse) |
| asymmetric cut | 88.1% vs CAT 15.5% | +1.12% (inert) |
| B1 pawn base | shape from 400K rows | -1.76%, real in mid/late |

Only B1 — which changes ordering for the **83.6%** of nodes whose best move is
a pawn — moved anything. Both wall-side signals died, because wall ordering is
a small slot no matter how well it is done.

**Where the remaining value is: pawn ordering.** That is where the nodes are.

---

---

# CONCLUSION — move ordering is already near-optimal. Stop here.

Measured on 618,921 validation nodes, where `best_idx` is the rank the
engine's own ordering gave the search-proven best move:

```
best_idx < 1    84.6%    <- the best move is ALREADY FIRST
best_idx < 2    90.9%
best_idx < 4    95.8%
best_idx < 8    98.6%
best_idx >= 16   0.9%    <- the top-16 filter drops almost nothing
mean best_idx   0.87
max  best_idx    117
```

The raw branching factor is large — ~132 legal moves in the opening, worse
than chess. The ordering already collapses it. A **perfect** orderer could
only improve the 15.4% of nodes where the best move is not already first, and
most of those sit at rank 1-3 where alpha-beta hardly pays for it.

**This retro-explains every result in this document.** Nothing was marginal
because the ideas were bad; everything was marginal because the target is
saturated.

| arm | corpus signal | node effect |
|---|---|---|
| B1 pawn base | shape over 400K rows | **-1.76%** (mid -14.7%, late -15.7%) |
| convergence | 2.2x monotonic swing | +2.07% |
| asymmetric cut | 88.1% vs CAT's 15.5% | +1.12% (inert) |
| B1 stage-gated | — | +7.41% |

### Verdict on the policy network, for move ordering: NO

Not because a net would be weak, but because it would have to beat **84.6%
top-1** while paying inference at every node. The earlier board-only run
plateaued at 65% (against a baseline that turned out to be fake). The gap is
not closeable and the prize is ~15% of nodes at rank 1-3.

### Verdict on CAT: near dead weight, but do not replace it

Its slot holds the best move 2.4% of the time. Improving accuracy inside that
slot from 15.5% to 88.1% produced +1.12% nodes, i.e. nothing. The only
remaining question is whether **deleting** it reclaims per-node time — a
`--no-cat` A/B on nodes AND wall-clock. Not a new heuristic.

### What survives

`B1` (`pawn_ordering_base`) at **-1.76%**, real and reproducible (b1-pawnbase
and b1-final are byte-identical). It is the only change worth taking to a
strength gate, and even it is small enough that SPRT may not separate it.

### Where to look instead

Ordering is done. The engine's remaining levers are elsewhere — evaluation,
LMR/pruning (note the QBR LMR gate is still confounded and worth re-running),
time management, and the endgame. This document should not be extended with
more ordering heuristics.

---

## METHODOLOGY — traps this session actually hit

Recorded because each one produced plausible, wrong numbers.

1. **A baseline nobody computed.** "CAT baseline 85.4%" was
   `(best_idx == 0).mean()` — the label prior, unreachable by construction.
   Months of runs were graded against it. *If a number is called an X
   baseline, find the code that computes X.*
2. **Stacked attribution.** Mid -18.28% / late -12.28% were credited to the
   newest layer (asym). Isolation showed asym gives +0.68% / +4.84% and the
   gains were B1's. *Never attribute a stacked result to the last thing you
   added.*
3. **Root buckets vs node gating.** `bench_ordering.py` buckets by ROOT stage;
   `pawn_ordering_base` keys on the CURRENT node's stage. Turning per-bucket
   numbers into a node-level gate made things 7.41% worse. *A per-bucket
   table is not a gating rule.*
4. **Correlation is not efficiency.** Confirmed three times (table above).
   *Only `order-bench` decides an ordering change.*
5. **Unconditioned statistics.** "Best move fails CAT's floor 24.1%" was
   computed over all rows including the 83.6% with a pawn best move, where the
   floor is irrelevant. Conditioned properly it is 2.4%.
6. **Node counts are not strength.** 426/1,200 positions returned different
   scores at fixed depth, because LMR/LMP/futility key on `ordered_index`. No
   node delta here is ordering-only, and a change can "win" by reducing moves
   it should have searched. Match play is mandatory.
7. **Silent-failure bugs.** `TiBridge::from_game` on a packed state yields an
   EMPTY board (`hist_len = 0`); canonical action indices are not move ids
   (180-degree rotation when turn == 1). Both compile, run, and produce
   believable numbers.

---

# CAT IS NOT DEAD WEIGHT — it earns its keep through LMR, not ordering

This reverses the earlier verdict in this document. Measured at depth 6 over
the same 1,200 stage-balanced positions, with B1 active in every arm:

| arm | nodes | vs best | wall-clock |
|---|---|---|---|
| CAT heat + v16 LMR (**current**) | **37,936,381** | — | 24.21s |
| no CAT at all (LMR falls back to ACE) | 42,087,425 | **+10.9%** | 24.15s |
| v16 LMR kept, CAT heat withheld | 47,994,018 | **+26.5%** | 26.88s |

Withholding the heat while keeping the v16 LMR path is the **worst** arm by a
wide margin. With every heat at 0, `max_wall_impact == 0`, so
`attention_ratio` collapses to a constant 1.0 — v16 LMR then treats every wall
as maximally hot and its reduction decisions go badly wrong.

So CAT's value is entirely in **LMR's `attention_ratio`**, not in move
ordering. Both statements hold at once, and they are not in conflict:

- CAT's ORDERING slot is worthless — it holds the best move 2.4% of the time,
  and improving accuracy inside it from 15.5% to 88.1% bought +1.12% nodes.
- CAT's LMR contribution is worth 11-27% of nodes.

**Do not delete CAT.** The earlier "near dead weight, consider deleting it"
conclusion was drawn from the ordering measurements alone and was wrong,
because it never tested the other consumer. Note also that removing CAT costs
nodes at roughly equal wall-clock (24.15s vs 24.21s): the heatmap build pays
for itself.

This also strengthens the QBR point. LMR quality depends on the attention
signal it is fed, so an LMR gate run against a mis-fed or absent attention
input measures the interaction, not the mechanism.

**Methodology trap #8:** a component with two consumers cannot be judged by
one of them. `CAT_ENABLED=false` conflated "no CAT heat" with "no v16 LMR";
only the third arm (`CAT_HEAT_ENABLED=false`, v16 path alive) separated them.

---

# BEST RESULT OF THE SESSION — CAT needs almost no resolution

Question: how much compute does CAT actually need to keep its benefit?
Answered by quantising `attention_ratio` (CAT heat / max wall heat) to N
levels at the point LMR consumes it, and measuring nodes.

Depth 6, 1,200 stage-balanced positions, B1 active in all arms:

| CAT_LEVELS | ratio values | nodes | vs full |
|---|---|---|---|
| 0 (full precision) | continuous | 37,936,381 | — |
| 1 | {0, 1} | 37,357,507 | -1.5% |
| **2** | **{0, 0.5, 1}** | **34,884,751** | **-8.0%** |
| 4 | {0, .25, .5, .75, 1} | 36,467,771 | -3.9% |

**Three levels beats full precision by 8.0%.** CAT's fine-grained heat is not
merely unnecessary — it is actively WORSE than a coarse version. Verified by
re-running: 34,884,751 reproduced exactly.

Against the original baseline (no B1, full CAT) this is **-9.66% nodes**, and
per stage vs B1-with-full-CAT:

```
early -13.8%   mid -17.4%   late -29.5%   endgame +4.3%
```

### Why this matters for the "cheaper CAT" question

If LMR only needs a 3-way distinction — roughly *hot / warm / cold* — then the
full `build_catv5_heatmaps` propagation is overkill for its one paying
consumer. A 3-level classifier could plausibly be built from the witness paths
movegen and eval ALREADY share (`search_impl.rs:4358` extracts witness paths
from eval's layers for movegen reuse; `cat::build::catv5_witness_paths`
already exists). That is the cheap-CAT path, and this measurement says the
information budget it has to hit is tiny.

It also suggests the fine-grained heat carries NOISE that misleads LMR — the
coarse version wins on nodes, so this is not a speed/accuracy trade.

### Caveat: wall-clock here is NOT trustworthy

Reported times ranged 24-33s across arms with no plausible mechanism (the
quantiser is two float ops). Some runs shared the machine with cargo builds.
Node counts are deterministic and reproduced exactly; the timings did not.
**Any claim about CAT's compute cost needs a controlled timing run** —
repeated, quiet machine, no concurrent builds.

### Not yet tried

- The **contact/touch-group multiplier** ("walls touching something matter
  more than free-standing ones") is NOT in this tree. It exists only on
  `perf/cat-contact-multiplier` ("CAT wall heat scaled by seal-contact groups,
  +50%/+100%"). Given that 3 levels beats full precision, contact grouping is
  a good candidate for *being* the 3-level classifier rather than a
  multiplier on top of a heatmap.
- Moving contact out of CAT into move ordering directly: still untested, and
  note the ordering slot is worth 2.4%, so expectations should be low there —
  its value would be as an LMR input, like the rest of CAT.

---

# ROBUSTNESS — the 3-level gain GROWS with depth (-20% nodes, -25% time at d7)

The depth-6 result rested on one position set at one depth, so it was re-run
at depth 7 on a fresh sample (800 positions, 200 per stage bucket),
CAT_LEVELS 0 vs 2, B1 active in both arms:

```
                     full CAT        3-level      change
     TOTAL         93,261,531     74,504,028     -20.11%
     early          6,772,369      5,923,976     -12.53%
       mid         13,566,882     12,535,285      -7.60%
      late         24,066,078     17,324,797     -28.01%
   endgame         48,856,202     38,719,970     -20.75%

  paired: geo-mean 0.9443, 246 better / 140 worse / 414 identical
  wall-clock: 88.6s -> 66.8s   (-24.6%)
```

| depth | nodes |
|---|---|
| 6 | -8.04% |
| 7 | **-20.11%** |

**The gain compounds with depth**, which is what a genuine ordering/LMR
improvement looks like and what a position-set artefact does not. At depth 7
EVERY stage bucket improves, including the endgame which regressed +4.3% at
depth 6.

The wall-clock figure is also credible here in a way the depth-6 timings were
not: these runs are 67-89s rather than 24-33s, so fixed noise matters far
less, and the direction matches the node counts instead of contradicting them.

**This is the headline result of the session.** It is one compile-time
constant — quantise `attention_ratio` to {0, 0.5, 1} — and it costs nothing to
compute.

### Still not done

Nothing here has been strength-tested. Node counts have misled this
investigation three times. `-20%` nodes at equal or better time is a strong
prior for an Elo gain, but it is still a prior: LMR changes can cut nodes by
reducing moves that should have been searched. **The next step is an SPRT via
`tools/binary_match`, not another optimisation.**

---

# SPRT GATE: REJECTED. -20% nodes bought -24 Elo.

`B1 + CAT_LEVELS=2` vs `main`, 100 games, 10s sudden-death, mirrored openings,
seed 20260807, separate binaries:

```
A 46W 1D 53L / 100    score 0.465    Wilson LB 0.370
point estimate  -24.4 Elo
95% CI          [-95, +44] Elo
harness EARLY-STOPPED: candidate could no longer reach 0.500
```

**Do not ship this.** The candidate that searched 20% fewer nodes and 25% less
wall-clock at depth 7 plays WORSE.

### What actually happened

This is the classic LMR over-reduction failure and it was predictable from the
mechanism. Coarsening `attention_ratio` to {0, 0.5, 1} does not make the
search smarter — it makes it **reduce more aggressively**. Fewer nodes is not
evidence of efficiency here; it is evidence that moves which should have been
searched were cut. The engine reaches greater depth on a thinner tree and
plays worse for it.

Every node-count result in this document should be re-read in that light. A
node reduction from an LMR-adjacent change is as likely to mean "searching
less" as "searching better", and only match play can tell the two apart.

### Statistical honesty

100 games is a weak gate: the 95% CI spans [-95, +44] Elo, so this does NOT
establish -24 Elo. What it does establish is that the candidate is **not
demonstrably better**, and the harness's own early-stop rule fired because a
0.500 score became unreachable. For a real verdict this needs 1,000+ games;
for a decision about shipping, "not better after 100" is already enough to
stop.

### Confounds not yet ruled out

1. **The arms are stacked.** B1 and CAT_LEVELS=2 were tested together. Either
   could be the loser; CAT_LEVELS=2 is the bigger node effect and the more
   likely culprit, but that is a guess until isolated.
2. **Short clock.** 10s sudden-death. The node gain GREW from -8% at d6 to
   -20% at d7, so a change that pays off at depth may be under-represented at
   a fast clock. A 60s re-run is worth doing before the idea is buried.

### The lesson, which is the real deliverable

| measure | says |
|---|---|
| corpus top-1 | convergence +, asym 88.1% |
| node count | B1+q2 -20%, -25% time |
| **match play** | **-24 Elo, rejected** |

Three layers of proxy, three different answers. Only the last one is the
objective. **Nothing merges to main on a node count.**

---

# FINAL GATE: CAT_LEVELS=2 ALSO REJECTED. The +56 Elo was noise.

| run | games | record | score | Elo | 95% CI |
|---|---|---|---|---|---|
| B1 + CAT_LEVELS=2 | 100 | 46W 1D 53L | 0.465 | -24 | [-95, +44] |
| CAT_LEVELS=2 alone | 100 | 58W 0D 42L | 0.580 | **+56** | [-12, +128] |
| **CAT_LEVELS=2 alone** | **390** | **187W 0D 203L** | **0.479** | **-14** | **[-49, +20]** |

The 100-game run said +56 Elo. The 390-game run on the same binaries says
-14. **The +56 was sampling noise**, exactly as its CI warned ([-12, +128]
spans 140 Elo). The harness early-stopped again: 0.500 unreachable.

**Nothing from this session improves playing strength.** Not B1, not the
convergence term, not the asymmetric cut, not CAT_LEVELS=2.

### The 100-game gate is not a gate

This is the cleanest possible demonstration. A 100-game result with a CI
spanning ~140 Elo can point the wrong way by 70 Elo. It cannot distinguish
+56 from -14. Do not make a ship/no-ship decision on 100 games; use it only
to kill obviously-bad candidates, never to promote.

### Final scoreboard for the session

| candidate | corpus | nodes | ELO (n>=390) |
|---|---|---|---|
| B1 pawn base | good shape | -1.76% | not isolated, rejected in combo |
| convergence | 2.2x swing | +2.07% | not tested |
| asymmetric cut | 88.1% vs 15.5% | +1.12% | not tested |
| CAT_LEVELS=2 | — | **-20% @ d7** | **-14, REJECTED** |

Four layers of proxy — corpus top-1, node count, wall-clock, 100-game match —
and every one of them pointed somewhere the 390-game match did not. The only
measurement that ever told the truth was the large-sample match.

