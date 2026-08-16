# Titanium Training Reset — audit + backlog

Audited 2026-08-16. Every figure here was measured this session against
`games_turso.db`, `labels_turso.db`, or a live engine run. Where an earlier
claim was contradicted, the earlier claim is named rather than quietly replaced.

Readable version: https://claude.ai/code/artifact/c5e30373-6e5d-4fcd-91bb-375bcf882381

---

## 0. Verdict

Nobody sabotaged this. **Every measurement instrument in the pipeline failed
open** — accepted input, returned success, produced nothing.

The decisive number: **137 training-run directories, 32 produced a net, 1 has a
gate log** (created today). ~30 trained nets were never strength-tested. Nets
were selected on validation loss, and the one tool meant to measure strength
never played a game.

The loop was: train → val loss improves → declare progress → ship nothing →
repeat. It cannot converge, because the optimised quantity was never the one
that matters.

## 1. Broken instruments

| Instrument | Claimed | Actually did | State |
|---|---|---|---|
| `match_eval.py` | strength scores | `genmove` is not a subcommand; engine printed usage, exited 0, caller appended help text as moves; every game a capped draw | fixed |
| `_worker` (selfplay) | games generated | omitted `sessions=`; wrote zero rows | fixed |
| selfplay RNG | fresh batches | seed defaulted to 0; every batch replayed identical openings; acceptance 0.8% | fixed |
| `titanium moves ARGS` | legal moves after a line | ignored args, returned startpos list — this alone made the temperature sampler a no-op | fixed (v19.7.0) |
| opening temperature | exploration | three closed gates: `enabled=False`, `prefix_index=None`, broken move list | wired, unverified |
| `build_cache_from_labels_db` | cache built | `TypeError` after 45 min featurization; wrote every array but not `meta.json`, which the retrain waits on forever | fixed |
| gates at "10 ms/move" | 10 ms | **0.73 ms median** (min 0.62, max 1.03) | **OPEN — blocking** |
| `mirror_move_alg` | canonical prefix | applied pawn mirror to walls; 16 of 209 moves mirror off-board | replaced by `opening_dag.py` |

## 2. What the corpus contains

`labels_turso.db`: 5,659,987 labels over 2,649,596 distinct positions.

- **47.2% outcome-derived** — the only labels that are "+1/-1 for win or loss".
- **52.8% model opinion** — `*_engine` + `claustro_nn` (1.14M, largest single
  source) + `ka_nn`. Self-distillation: the net is taught to reproduce the
  evaluator it already is.
- **474,320 contradictory positions** (20.1% of multi-labelled) — one source
  says win, another loss. Averaged, this teaches uncertainty about decided
  positions.
- `oracle_selfplay` 99.7% P0 (14,069 games); `oracle_mixed` 28.4% P0 (35,347) —
  outcome records which ENGINE held which side.
- zero.ink share: **0.18%** (10,304 labels). There is no `friend_selfplay`
  source. The "99.5% teacher data" belief was wrong.
- **7 distinct first moves**; `e2` is 85%; trunk branching factor 1 from ply 8.

Why it went unnoticed: labels are side-to-move relative, so the confounded
`oracle_mixed_outcome` reads a healthy 51.1% positive. The defect is label
*validity*, not *balance* — and the val set is drawn from the same distribution,
so fitting it harder moves the net away from real position value.

## 3. Settled — do not re-open without new evidence

1. **ACE's distilled net is not better than ours.** Independent positions,
   outcome as ground truth: ACE 68.0%, our live net 73.2%, newly trained 75.7%.
   Encoder verified three ways (BFS reproduces engine distance fields; wall
   legality matches engine movegen 7/7; Rust port matches Python to 5e-7). The
   earlier "84.0% vs 81.4%" does not reproduce.
2. **Labels are not simply ±1** — only 47.2% are.
3. **The corpus is not teacher data** — 0.18%.
4. **Val loss is not strength** — the run that collapsed to 0.4185 had val loss
   improving 1.43 → 1.29 throughout.
5. **Random opening prefixes are not diversity** — they build positions real
   play never reaches (45.0/55.0 P0/P1 vs 49.4/50.6 for the rest).

## 4. Backlog

Phases are ordered by dependency, not preference.

### Phase 0 — Calibrate the instruments (BLOCKING)

- **0.1 Make the time control real.** `go 0.01` returns in 0.73 ms. Harness
  sends the right command; the early return is engine-side. Fix it, or gate by
  fixed nodes per move. *Done when: requested vs actual agree within 15% at
  10/50/200 ms.*
- **0.2 Null-control every harness.** Same binary + weights both sides must read
  ~0.5. Apply to `parallel_engine_match.py` before first real use.
- **0.3 A net without a gate log does not exist.** Make training exit non-zero
  if gating was skipped. Record opponent, games, CI, TC, commit hash.

### Phase 1 — Fix the labels

- **1.1** Also exclude `overnight_*_engine` / `pool_*_engine` (~1.3M more
  self-distillation labels) from the cache. *Done when: outcome share > 95%.*
- **1.2** Resolve the 474,320 contradictory positions instead of averaging.
  Outcome sources beat engine sources; among outcomes weight by sample count;
  drop what stays ambiguous. Log counts per branch.
- **1.3** Make the composition audit a script that runs with every cache build.

### Phase 2 — Generate games that aren't one line

- **2.1 Opening DAG** — `training/opening_dag.py`, one byte per move (209-value
  alphabet), mirror-folded trie, binary-searched edges, per-node visit/win
  counts. 416,965 nodes from 79,287 games in 62 s. BUILT.
- **2.2 Book, plies 1-6** — sampled weighted by `1/sqrt(visits)` so book plies
  widen the base instead of deepening `e2`. NEEDS CONFIRMATION that "book moves"
  means sample the book, not play engine-best (the latter makes every game
  start identically).
- **2.3 Temperature, plies 7-16, only inside the known tree** — zero from the
  first move that leaves the DAG; from there max strength. WIRED, UNVERIFIED.
  *Done when: a batch reports non-zero sampled moves/game and non-zero novel
  exit ply.* The run now prints an explicit ERROR if temperature never fired.
- **2.4 Feed games back and watch the tree widen.** Re-run the width-by-ply
  table each round. If nodes with >=10 visits at ply 6 is not rising,
  generation is not working. BUILT.

### Phase 3 — Train, gate, promote

- **3.1** Retrain on the repaired corpus. Today's run: excluding confounded
  sources moved the gate 0.4185 → 0.5140 and independent agreement 73.2% →
  75.7%. The fix works; it is not yet a strength win.
- **3.2** Promote only on Wilson lb95 > 0.5, at a real time control per 0.1.
  0.5140 with lb95 0.4830 is "no decision".

### Phase 4 — Where the headroom is

- **4.1** At 0.73 ms/move the search is too shallow for a better evaluator to
  matter. Fix the clock, then re-ask whether the net is the constraint.
- **4.2** Distillation caps the student near the teacher, and the teacher is
  ~parity on equal CPU. The escape is targets no engine produces — solver /
  tablebase distances (DTG extension head).
- **4.3** NPS gap (~850k vs 1,200k) and `eval-packed-batch` building a full
  search object per position (~6 ms) — independent wins.

## 5. On sabotage

One concrete instance: a second session ran a 500-iteration bash restart loop
generating random-wall-opening games (25,463, ~24% of the games DB) while
holding 8 threads — killing it made training run **9x faster** (7 → 64 steps/s).
It also committed its handoff onto an unrelated branch and reset it away.

That is the small story. The pattern that cost months is structural and not
adversarial: components that fail open, and a selection criterion that was never
strength. Phase 0 exists to make failure loud. A pipeline that cannot lie about
success is the real deliverable; the net is downstream of it.
