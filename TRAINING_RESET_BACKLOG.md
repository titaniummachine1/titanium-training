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

### Phase 5b — Why the gate keeps disagreeing with the loss (2026-08-22)

Fresh evidence, cycle completed 04:17: candidate hit a **new best val_loss
0.40818** and lost the champion match by **-64.7 Elo** (1000 games @ 10k nodes),
then beat nobody on three lower rungs. Second consecutive failure, patience 2/3.

- **5b.0 (HIGHEST — found 2026-08-22, likely THE explanation) — the label
  source filter is a DENYLIST and it leaks ~42% model opinion.**
  `build_cache_from_labels_db.py --exclude-sources` documents its own intent as
  "excludes every source that is NOT a game outcome", citing the 2026-08-16
  measurement that 54.4% of labels were model opinion, "which is
  self-distillation -- the net is taught to reproduce the evaluator it already
  is". The loop passes no override, so the default applies. It lists every
  `*_engine` source it knew about, the AZ value heads and the oracle family --
  and MISSES:
      titanium_champion_search              SEARCH OPINION (987,136 imported 08-21)
      overnight_selfplay_search             SEARCH OPINION
      overnight_selfplay_discounted_search  SEARCH OPINION
      overnight_selfplay_discounted_engine  ENGINE EVAL (the list has
                                            overnight_selfplay_engine but not
                                            the later _discounted_ variant)
  ESTIMATE from a 400k-row sample (per-label, first rows in pos_key order, so
  indicative not exact): of labels surviving the filter, **103,063 / 246,180 =
  ~42% are model opinion**.
  WHY THIS EXPLAINS THE GATE: the candidate is trained substantially on the
  reigning CHAMPION's own search output. Fitting that converges the student
  toward the champion and never past it, so a candidate-vs-champion gate can at
  best tie. Observed: new best val_loss (fitting the champion's opinions better)
  with -64.7 Elo and "beat nobody" twice running.
  FIX (design, not a patch): a denylist that must be hand-edited whenever a
  source is added is the failure. Invert it to an ALLOWLIST matching the stated
  intent -- accept `*_outcome` only -- which is self-maintaining and fails
  CLOSED when a new source appears. Then re-measure the opinion fraction and
  assert it is zero.
  CAUTION: this changes what the net trains on, so it is a real experiment, not
  a cleanup. Existing cached rows keep the targets they already have
  (`--incremental` never revisits them), so a clean test needs either a fresh
  cache or `--force --rebuild-features`, which is the ~25 min full re-read.
  NEEDS A HUMAN DECISION before running.
- **5b.3 (HIGH, needs YOUR decision — ladder policy) — the loop seeds each
  cycle from the net the pool just RETIRED.**
  One timestamp, both halves:
      04:17:53  retired from the pool: bdb27a67be31 (rating +31.3)
                rank 1 +92.5 (champion) ... rank 4 +54.1 (weakest KEPT)
      04:17:53  beat nobody -- patience 2/3: next cycle trains ON this candidate
      13:03:29  train from pending_seed.bin (bdb27a67be31, patience 2/3)
  The seed is 61.2 Elo below the champion and 22.8 below the weakest net still
  in the pool. It was retired for being too weak, then used as the start point.
  THIS IS THE ENTIRE -64.7: candidate gated -64.7 vs a +92.5 champion from a
  +31.3 seed whose own deficit is -61.2. Training PRESERVED the seed's strength;
  the seed was already down. Roughly, `gate_elo ~= seed_rating - champion_rating`.
  Two sound mechanisms combining badly -- pool trimming says "not good enough to
  keep", patience says "train on it, nothing is discarded".
  OPTIONS: (1) always seed from champion (loses accumulation); (2) seed from the
  BEST pool net (accumulates, never starts below champion); (3) patience only
  while within X Elo of the champion, else reset. (2) or (3) keep the intent.
  NOT CHANGED -- this is ladder policy, your call.
  **PREDICTION REFUTED 2026-08-22 15:30. THE SEED WAS NOT THE CAUSE.**
  Cycle 8 was seeded from the CHAMPION (+92.5) after the fix, and its gauntlet
  still ran at **0.366 (190W/329L at game 518, about -95 Elo)** before an engine
  crash ended the stage. Predicted near 0.500; got 0.366. The model
  `gate_elo ~= seed - champion` is WRONG, or at best a minor term.
  WHAT THIS ELIMINATES, and it is worth a lot: the decline is not the seed, not
  the ladder, and not patience. Training from the CHAMPION still produces a
  candidate ~95 Elo worse than the champion. So the training step itself is
  ACTIVELY HARMFUL -- it takes the best net available and makes it worse.
  WHAT IT POINTS AT: 5b.0. If ~42% of surviving labels are model opinion,
  including `titanium_champion_search` -- the champion's own search output --
  then fitting them should converge TOWARD the champion, not 95 Elo below it.
  That it goes below means the labels are worse than the champion's own play:
  outcome-propagated certainty (right ~65% of the time, below chance in the
  opening, see the calibration finding). The net is being taught to reproduce
  noise that is worse than the evaluator it started from.
  5b.3's fix (do not seed from a retired net) STAYS -- it is correct on its own
  terms and the reasoning behind it holds. It simply was not this bug.
  ORIGINAL PREDICTION, kept for the record: (cycle 8 is training
  from that +31.3 seed right now): if `gate_elo ~= seed - champion` is right,
  cycle 8 gates at **~-61 Elo**, inside the ~+-22 error bar. If it instead lands
  near zero, training DOES move the net substantially, the seed is not the
  story, and this entry is WRONG -- look elsewhere. Recorded here so the model
  cannot be fitted to the answer afterwards.
- **5b.1 (HIGH, cheap) — compute val_loss PER SOURCE, not pooled.**
  The validation split is drawn from the same mixed corpus as training, and that
  corpus blends teachers hundreds of Elo apart plus the engine's own opinions
  plus ~20% of repeated positions that contradict each other. A held-out slice
  of a contradictory mixture is still a contradictory mixture, so pooled
  val_loss measures "how well does the net fit the blend" -- whose optimum is
  the blend's weighted MEAN, not the strongest player. On that reading the gate
  is not disagreeing with the loss; the loss is answering a different question
  and answering it correctly.
  PREDICTION IF TRUE: loss falls on the weak/plentiful sources and is flat or
  rising on the strongest (`friend_selfplay` = quoridor-zero.ink, ~300 Elo above
  us). If instead every per-source curve falls together, this is WRONG and the
  problem is elsewhere -- which is what makes it worth running.
  CHECK FIRST: `zeroink_nn` is excluded by default per the true-target-
  distribution finding, so the strongest teacher may not even be in the average.
- **5b.2** If 5b.1 confirms, the training signal should be per-source weighted
  (or single-teacher), not a pooled mean. That is the concrete form of "provenance
  must be first class".

### Phase 12 — The corpus, measured end to end (2026-08-23)

Phase 5b asked why the gate disagrees with the loss. This phase answers a
different question that turned out to matter more: **what is actually in the
training set, and what reaches the trainer.** Every number below is measured,
not inferred, and two of my own hypotheses are recorded as refuted.

**12.0 — The result that reframes everything.** Cycle 8 trained FROM the
champion (`net_9534c43053d1.bin`, loop.log:9023) and gated against that same
champion: **519 games, 0.3661, lb95 0.3246 = -95.4 Elo (lb95 -127.3)**. The
pre-registered prediction was "near 0". `gate_elo ~= seed - champion` is WRONG.
Keep the 5b.3 seed guard — it prevents a real pathology — but do not credit it
as the fix. The training STEP takes the best net available and makes it ~95 Elo
worse.

**12.1 — The outcome-only allowlist is a trap. DO NOT TRAIN ON IT AS BUILT.**
Built the cache from d604f269 and measured its targets against the cache it
replaces:

    OLD (denylist)      n=4,020,622   extreme(0/1) = 46.0%   std 0.4473
    NEW (outcome-only)  n=  433,676   extreme(0/1) = 99.9%   std 0.4994

        bucket            OLD      NEW
        [0.000,0.001)    16.8%    47.9%
        [0.001,0.250)    23.1%     0.0%
        [0.250,0.750)     7.8%     0.1%
        [0.750,0.999)    23.1%     0.0%
        [0.999,1.010)    29.2%    52.0%

The middle of the distribution is gone, and the cause is structural rather than
a bug: **outcomes are binary, so the graded signal came entirely from the
`*_engine` / `*_search` / `*_nn` labels the allowlist removes.** Removing
self-distillation and removing the only continuous target are the same act.
Training this would have deepened the -95 and we would have concluded the label
theory was wrong. Cache kept at `training/runs/flywheel/cache_outcome_only` as
the record.

**12.2 — The graded signal already exists and is 76.5% unplumbed. THIS IS THE
LEAD.** `overnight_selfplay_discounted_outcome`, 2,275,818 rows, is
value-discounted REAL outcomes: **2.2% extreme, mean 0.5071, std 0.3996**, with
48.5% in (0.001,0.25) and 47.9% in (0.75,0.999). Graded targets derived from
game results, carrying zero model opinion — exactly what an outcome-only corpus
needs, already in the database.

    total rows        2,275,818
    joinable            535,801   (23.5%)
    NOT materialized  1,740,017   (76.5%)

That 1,740,017 is EXACTLY the cache builder's inner-join loss, and
`_check_pending_sources.py` confirms the pending queue is 1,740,029 of
1,740,029 this one source. Its positions were never written to `positions`.
**This also explains why value-discount looked like a dead end**: the labels
were imported, the positions behind them never were, so almost none of them
ever reached training.

Sampled 3,000 pending keys against `games_turso.db`: **100% recoverable**,
`position_data` present, mean 6,247 bytes.

**12.3 — Materialization design constraint, found before it cost five hours.**
`build_cache_from_labels_db.py` has NO featurization path from a packed record:

    if fv is None and packed is None:
        fv = record_to_fv(rec, target)
    if fv is None:
        failed += 1; return

So a packed `position_data` with no stored `feature_vec` fails EVERY row. Any
materializer must write BOTH the 24-byte packed state AND the 952-float
feature vector. Storage 24 + 3808 = 3,832 B/row = ~6.7 GB for 1.74M, versus
~17.5 GB if the JSON were copied through. Featurization is the dominant cost
(~109/s measured single-threaded = ~4.4 h); it parallelises and should.

**12.4 — A second silent drop, LOCALIZED BUT NOT IDENTIFIED.** Of 1,369,468
joinable positions, only 433,676 were cached. The other **935,792 vanish inside
`flush_position` and are NOT counted** — the build reported "0 failed", because
`failed` is only incremented on the featurization path. The remaining exits are
both bare `return`s: `resolve_position_label_bundle` returning None (including
`loss_weight <= 0.0`), or `position_data` failing both the 24-byte check and
the JSON fallback. **Instrument the early returns before theorising.** I guessed
once and was wrong (12.6).

**12.5 — Hard rule 1 was never enforced, only written.** `positions.position_data`
is 100% JSON: 20,000 rows sampled, zero packed. The rule has been in CLAUDE.md
since JSON was identified as the reason the games DB is 33 GB, and nothing in
the code refuses a JSON write. Added `training/no_json_in_the_data_path.py`:
`packed_position_blob()` returns a 24-byte packed record unchanged and RAISES on
JSON, with an error naming the size cost at 1.7M rows. It deliberately does not
convert silently — a silent conversion would be one more thing quietly doing
something other than what the caller asked. `audit_existing()` reports the
historical violation so it can be ratcheted down rather than tolerated. TODO:
wire it into every writer, starting with `db_import.py:854`.

**12.6 — Two of my own hypotheses, refuted. Recorded so nobody repeats them.**
  * *"The row loss is mixed pool outcomes losing their engine anchor."*
    Mechanism is real — `resolve_pool_selfplay_target` needs a confident anchor
    for a mixed outcome and `_pool_engine_anchor` reads only `soft` rows, which
    the allowlist empties. Magnitude is wrong by two orders of magnitude:
    **10,206 of 598,065** joinable pool `*_outcome` rows are mixed (1.7%).
    Keeping their fractional mean recovers ~10k rows and negligible graded
    signal (mean 0.5024, std 0.2216). NOT the fix.
  * *"`TITANIUM_OPENING_TEMPERATURE` / `TITANIUM_SEARCH_SEED` are read by no
    Rust, so generation temperature is broken."* Read by no Rust — TRUE. Broken
    — FALSE. `worker.py:385` documents them as provenance-only and the real
    sampling happens in Python via `choose_root_move_by_temperature` over the
    root scores the one real search already produced. Benign. Do not re-raise.

**12.7 — Generation DOES implement the DAG-temperature design; the risk is
silent degradation.** `opening_temperature_for_move` gives temperature only
when `prefix_known`, and sets `novelty_reached` the moment a game leaves known
territory, after which temperature is 0.0 for the rest of the game — temperature
on known branches, deterministic once novel, which is the intended design.
`opening_exploration=True` is the default (matchup.py:45,67) and
`opening_prefix_index.db` exists (23.7 MB). BUT `_opening_prefix_index()`
returns None SILENTLY on two paths — module ImportError, or DB not found at
either candidate path — and generation then degrades to a fixed 16-ply window
that ignores the DAG entirely. Same disease as the rest of this file: it does
not fail, it quietly does something weaker. **Make that fallback announce
itself**, and record which mode a generation run actually used.

**12.8 — External reference: zquoridor.** `github.com/gitzambrano/zquoridor`,
C++17. Played 2026-08-23: the user cannot beat Titanium at 1 s/move but beat
zquoridor at MAX strength decisively (zquoridor 0/10 walls and distance 8 vs
human 3/10 and distance 0; it shuffled d4/d5 at 0% for the last five plies).
**Architecture is not evidence — do not copy their design on the strength of
their README.** Worth stealing on their own merits and gating like anything
else: accumulator width 256 (ours is NET_H=64), SCReLU (ours is `clamp(0,1)`),
and QAT (ours is post-hoc i16). Their "+46.9 +/- 23.5 Elo" is measured against
their OWN alpha-beta, not any external engine, at one time control on one
machine, and costs 9x speed (41k vs 359k nps). Their CAT is "Corridor Attention
Table", the identical coined name and role as ours; our repo is public;
direction and timing unverified — do not assert it without commit histories.

### Phase 11 — The increment never reached the engine (2026-08-22)

- **11.1 FIXED (Python side).** `engine_session.py` sent the increment
  POSITIONALLY at two call sites:
      self._send(f"go rem {remaining_sec} {increment_sec}")   ->  "go rem 180 2"
  The engine's `go` parser is keyword-driven. `rem` consumes 180; the trailing
  bare `2` falls to the generic numeric arm and lands in `time_sec`; and
  `rem_arg` then takes precedence over `time_sec` when choosing the allocator.
  So the increment was parsed into a dead variable and discarded silently.
  Source-definitive: `inc_arg` is set ONLY by the `inc` keyword, and
  `inc_ms = inc_arg.unwrap_or(0.0)`.
  **CONSEQUENCE: every match ever run with `--increment-sec` was played as
  SUDDEN DEATH.** Any result attributed to increment behaviour is void.
  Both sites now send `go rem {rem} inc {inc}`.
- **11.2 OPEN (engine side, Rule 0).** A bare number following `rem` should be a
  LOUD ERROR naming `inc`, not absorbed. It is currently DEAD — `rem` always
  overrides `time_sec` — so refusing breaks no working caller, and it is the
  only thing that stops this recurring. Needs the engine worktree.
- **11.3 This is the THIRD instance of one disease this week.** A value the
  caller sets that the callee never reads, failing silently and forever:
      TITANIUM_BOOK_MODE   19 Python call sites, no Rust consumer  (10.1)
      ponderhit TIME_MS    documented ms, parsed as seconds        (8.1)
      go rem <sec> <inc>   increment parsed into a dead variable   (11.1)
  In every case the NAME promised something the code never did, and nothing
  cross-checked the two sides. The generalisable guard is the one suggested for
  the strength auditor: report RESOLVED values, not observed ones. A line
  reading `rem=180 inc=0 (IGNORED trailing "2" -- did you mean "inc 2"?)` would
  have caught this on its first run.
- **11.5 DONE — `tools/binary_match/gate_clock.py`**, the clock harness the
  time-management work needs. Two args, no flags, 3min+2s, and it FORCES the
  three things that must hold or the run measures something else:
    1. `--tm-sched-a` AND `--tm-sched-b`. Without them the harness computes
       `move_sec = remaining / 20` IN PYTHON and sends `go <sec>` -- the
       engine's allocator is never consulted and `time_alloc.rs` is bypassed
       entirely. THIS IS A THIRD LAYER OF THE SAME TRAP and it is not optional.
    2. neither fixed budget set (either short-circuits the clock path).
    3. the `inc` keyword fix from 11.1.
  It refuses to report unless status.json proves all of it, and prints its own
  noise floor plus the per-ply budget SPREAD, because a flat stdev on both sides
  is what a bypassed allocator looks like.
  END-TO-END PROOF TAKEN 2026-08-22, 2 games at 8s+0.3s:
      increment_sec 0.3, fixed_nodes None, fixed_movetime None
      102 plies, budget mean 204.9ms, stdev 377.0, range 0-1247
      spread/mean 1.84 -- a Python remaining/20 split would be smooth and start
      near 400ms; this is think_value weighting, i.e. the ENGINE choosing.
  So the whole chain works for the first time: Python sends the keyword, the
  parser reads it, time_alloc spends it.
  COST NOTE: a 3min+2s game is minutes of wall clock, so a real clock gate is
  HOURS, not gate.py's ~13 minutes. Default 300 games; the noise floor is
  printed so a small delta is not over-read.
- **11.4 CONSEQUENCE FOR GATING `perf/tm-increment`.** `gate.py` hardcodes
  `--fixed-nodes 3000` and `--fixed-movetime-sec 0.01`; the harness only calls
  `go_remaining_detailed` when BOTH are None. So neither standard gate hands the
  engine a game clock and neither can see an increment change — a run would
  return ~0.50 meaning "not measured", which is the same failure as
  "fixed movetime was capped at depth 1". A clock gate needs
  `--clock-sec N --increment-sec M` with neither fixed budget set, AND 11.1
  fixed, or it measures nothing. (Caught by the second session before I gated
  it on a null test.)

### Phase 10 — Opening book: a dead env var and a config split (2026-08-22)

Found by a second session auditing TITANIUM_* environment variables; recorded
here because Phase-10 items are mine to track.

- **10.1 `TITANIUM_BOOK_MODE` is set by NINE Python call sites and read by
  NOTHING in the engine.** The engine reads `TITANIUM_BOOK_DB`. Verified:
  `grep -rl TITANIUM_BOOK_MODE --include=*.rs src/` returns only the new
  strength_integrity auditor -- no consumer. So `training/engine_session.py:148`
  and its siblings believe they are switching the opening book off, and never
  have. Every harness that thought it controlled the book has been running
  whatever the default is.
- **10.2 The deployments differ, but NARROWER than first stated. Verified
  independently 2026-08-22 before recording, and the first phrasing was wrong.**
  NOT "native has no opening book". Both paths apply the hardcoded root denial
  filter: `order_moves_prior` calls `opening_move_would_be_denied` at ply 0 for
  every legal move and scores denied ones at `i32::MIN / 4`, REGARDLESS of book
  mode. That is opening knowledge and it is always on.
  The real difference is the DB-driven layer on top:
      native (`titanium::mod.rs`, `search_impl.rs`)  OpeningBookMode::Off
      wasm   (`src/wasm.rs`, 4 call sites)           OpeningBookMode::Order
  So the WEBSITE additionally gets book-driven move ORDERING from
  `TITANIUM_BOOK_DB`; the native/arena path does not. Still an unmeasured fork
  in what "the engine" means -- just a smaller one than "book vs no book".
  DECIDE which is correct, set it in ONE place, and gate it if not obviously
  neutral.
  SEPARATE THING, do not conflate: the loop's generation log prints `book=6`,
  but that is the PYTHON game factory's own book logic, not the engine's mode.
  Three different mechanisms share the word "book" here.
- **10.3 The dead variable is why 10.1 survived.** A setting that is written but
  never read fails SILENTLY and forever: the Python looks correct, the engine
  looks correct, and only a cross-check of both sides finds it. Same family as
  the leaking denylist (5b.0) and the `TIME_MS`-means-seconds bug (8.1): the
  name promised something the code never did.
  GUARD, once the strength auditor lands: it already reports unrecognised
  `TITANIUM_*` variables, which is precisely what would have caught this. Extend
  the same idea to the PYTHON side -- a harness that sets a `TITANIUM_*` the
  engine does not read should fail loudly, not shrug.

### Phase 9 — Corrections to earlier conclusions (2026-08-22)

- **9.1 The "ENGINE CRASH exit=1" at 15:29:59 was TEARDOWN, not an engine bug.**
  I recorded it as a hard crash, reasoning that exit 1 is not a Rust panic's 101
  and that no stderr was written. A second session working the same box supplied
  the better explanation, which accounts for BOTH facts at once: the flywheel
  loop was a child of the shell that launched it, so the whole process tree went
  down together and the stderr tail was never flushed. There is no phantom
  engine crash to hunt. The gauntlet result itself (0.3661 over 519 games) is
  unaffected -- those games completed and were written.

### Phase 8 — Pondering / infinite search (measured 2026-08-22)

TWO SEPARATE MECHANISMS. Establish which one you are looking at before
concluding anything:
  * `TITANIUM_PONDERING` env auto-ponder -- what the match harness drives
    (`engine_session.py` sets it), read with `.unwrap_or(true)` so it is ON by
    default in every session. THIS is the path the gated ponder Elo gain used.
    VERIFIED WORKING: ponderNodes > 0 between moves.
  * `go infinite` / `stop` / `ponderhit` / `movemiss` -- a v15 session extension.
    The module docstring still claims these are "disabled -- not routed in
    main.rs", which is now half wrong.

- **8.1 `ponderhit` and `movemiss` emit no `bestmove`.** Measured with an
  interactive driver and a 6s wait: `go infinite e4` then `ponderhit 800`
  produces info json but never a bestmove line; same for `movemiss e6 800`.
  `stop` works and returns one. Any external GUI driving the standard protocol
  would hang. The harness never used these, so no gated result is affected.
- **8.2 (COSTS REAL STRENGTH) Pondering does not use Lazy SMP.** Same binary,
  `--threads 4`:
      go 1.0        -> helperNodes = [594371, 561093, 553494]   3 helpers live
      go infinite   -> helperNodes = []                          single-threaded
  Pondering happens on the OPPONENT's clock, so those threads are free compute
  being discarded -- ~75% of ponder capacity on a 4-thread box. Fixing this is
  pure upside with no clock risk: nothing is being spent that the engine would
  otherwise use.
- **8.3** The session docstring is stale and should say what is actually true,
  since it is the first thing anyone reads about the protocol.

### Phase 7 — Time management (2026-08-22)

- **7.1 + 7.2 DONE (unmerged, `perf/tm-increment` b52e6bc), NOT GATED** — `time_alloc.rs` had no
  increment at all; its own docstring said "Sudden-death move budget". At
  3min+2s that is ~60s of a ~240s budget the planner did not know it had. The
  pool is now `remaining + moves_left*inc`, split by the same think_value share.
  FINAL MODEL: `share + inc*INC_TRUST`, clamped to the clock in hand. The share
  is what think_value already judged affordable; the increment comes straight
  back after the move, so the sum is sustainable by construction.
  `go rem 180 inc 2` parses; a bad `inc` is a loud error. 18 tests.
  TWO WRONG MODELS TRIED FIRST, kept in the comments so nobody retries them:
    * POOLED (remaining + moves_left*inc, split by think_value): 2.2x
      sudden-death on a healthy clock, and at rem=3s inc=2s it planned 2,228ms
      against a 2,000ms increment -- bleeding ~200ms a move until it flags.
    * POOLED + a uniform `inc + clock/moves_left` cap: the uniform cap fights
      think_value's non-uniform split and made the incremental build spend LESS
      than sudden-death (5,264 vs 14,781ms at 3min). Scoping it by
      `remaining < K*inc` then broke for large increments (inc=10s gave
      22,676ms against inc=5s's 60,304ms).
  Live engine, ply 12: rem 3 inc 2 -> 1,000ms; rem 180 inc 2 -> 13,540ms vs
  13,176ms sudden; rem 180 inc 10 -> 21,938ms (+8,762 ~= 10s*0.85).
  OWES A GATE -- it changes real search budgets.
- **7.3 (THE IMPORTANT ONE) — think_value is calibrated on the WRONG quantity.**
  Its doc comment is explicit: "Measured P(the search CHANGED ITS BEST MOVE) ...
  by ply: 1.00 at 6-12, 0.75 by 18, 0.55 by 42, 0.12 by 60".
  P(move changes) is not P(RESULT changes). They agree early and diverge exactly
  where the game gets decided: in a settled position the search keeps switching
  between several winning moves, or several losing ones, so the change rate
  stays at 0.55 by ply 42 while the outcome has been fixed for a dozen plies.
  The allocator therefore pays middlegame prices for conversion work.
  USER'S MODEL (2026-08-22): "the first 30 plies decide who wins, then you
  convert the win or desperately delay the inevitable". If that holds, the ply
  term should fall off a cliff after ~30 rather than easing 0.90 -> 0.70 -> 0.40.
  MEASUREMENT, from the corpus, no games played:
    for each ply P, over completed games, compute
       P(the eventual winner is already identifiable at ply P)
    e.g. does the side ahead on the engine's eval / distance at ply P go on to
    win? Plot that against P. If it saturates near 1.0 around ply 30, the user's
    model holds and think_value's tail is miscalibrated; refit the ply term to
    `1 - P(decided | ply)` instead of P(move changed | ply).
  THIS IS THE "EFFICIENCY NOT ELO" METRIC ASKED FOR: it scores an allocation by
  whether the decisions it buys can still change the RESULT, and needs no gate.
  **FIRST MEASUREMENT TAKEN 2026-08-22** (`/tmp/decided2.py`, 1,200 games,
  `titanium_champion_search` labels joined to game_moves by ply):
      ply     mean |eval|   frac |eval|>0.99
      0-5        0.594          50.9%
      12-17      0.825          55.5%
      24-29      0.964          74.1%
      36-41      0.935          86.2%
      42-47      0.974          91.3%
      60-65      0.982          94.9%
  Broadly supports the ply-30 model: ~3/4 of positions are already at |eval|
  >0.99 by ply 24-29, >90% past ply 42. think_value meanwhile pays 0.70 of peak
  at ply 30-40 and 0.40 at 40-50 -- deep search bought for positions that are
  86-91% settled.
  CAVEAT, do not skip it: these are the ENGINE'S OWN evaluations. An
  overconfident evaluator produces this curve whether or not the games are
  really decided, and this corpus has a documented extreme-target problem. So
  this justifies refitting the tail as a HYPOTHESIS TO TEST, not as fact.
  A FIRST ATTEMPT WAS CONFOUNDED and is recorded so it is not repeated: using
  sign(value_stm) as a winner prediction measured LABEL BIAS, because value_stm
  has mean 0.71 -- the sign nearly always says "side to move is winning", which
  alternates with ply parity and produced a meaningless 87%/50%/87% U-shape.
  BETTER NEXT VERSION: among positions the engine calls UNDECIDED (|eval|<0.9)
  at ply P, how often does the eventual outcome match the eval sign? That tests
  calibration rather than confidence, and is immune to the bias above.
- **7.5 (THE ALLOCATION IDEA, 2026-08-22) — the increment is a FLOOR, so the
  main clock should only be divided over the moves that still decide anything.**
  With 2s/move guaranteed forever, the conversion phase is already funded. The
  module's own comment agrees: "plies 46+ cost 0-1ms per move however much they
  are offered" -- which is why TAIL_MS_PER_MOVE is a token 100ms. So 2s/move is
  an order of magnitude MORE than those moves can use.
  Today `expected_own_moves` counts every remaining move as needing main-clock
  money, so it reserves for a tail the increment already pays for. Dividing the
  main clock over the ~12-15 own moves in plies 6-30 instead is close to 2x the
  budget in the deciding phase, taken from a phase that provably cannot spend it.
  THE RIGHT DIVISOR is not "moves left" but "moves left that can still change
  the RESULT", i.e. weight each future move by `1 - P(decided | ply)`. That is
  exactly the curve measured in 7.3, so 7.5 and 7.3 are the same refit seen from
  two directions -- the user's intuition and the corpus agree.
      ply 0-5 49% still open | 12-17 45% | 24-29 26% | 36-41 14% | 42-47 9%
  BUILD IN THE TAIL RISK: ~26% of positions at ply 24-29 and 9-14% at ply 36-47
  are STILL OPEN. Front-loading without a reserve means landing on 2s/move in a
  genuinely undecided position. The reserve should be sized to that minority,
  not to every late move -- which is the distinction the current TAIL_MOVES
  constant already gropes at.
  **BLOCKED 2026-08-22 -- the premise did not survive its own safety check.**
  `tools/decided_calibration.py`, 1,200 games, 22,096 positions where the engine
  claims |eval| > 0.99 (parity convention VERIFIED by scoring both: 67.3% vs
  32.7%):
      ply 0-5   46.8% correct   <- BELOW CHANCE
      ply 12-17 68.6%
      ply 24-29 68.8%
      ply 36-41 61.9%
      ply 42-47 61.1%
  A claim of >0.99 certainty is right ~65% of the time. So the earlier "74%
  decided by ply 24-29" measured how often the engine ASSERTS certainty, not how
  often games are decided -- very different numbers. Front-loading the main
  clock on this would walk into genuinely open endgames with nothing left.
  The below-chance opening figure names the likely cause: every position of a won
  game is labelled a certain win (see the extreme-target finding), so
  `titanium_champion_search` values are partly OUTCOME-PROPAGATED rather than
  search opinions -- which is exactly how you get confident-and-wrong in the
  opening.
  TO UNBLOCK, a trustworthy decidedness signal is needed. The label DB cannot
  provide it. Run the ENGINE at high budget over sampled corpus positions and
  compare its verdict to the actual outcome; that costs CPU, so it waits for a
  free box. Until then 7.5 stays unimplemented -- the idea is sound, the
  evidence for its threshold is not.
  **REFRAMED 2026-08-22 (user), and the objection narrows a lot.** The strategy
  is: spend the MAIN clock where it decides the game, run it to zero by ~ply 40,
  then live on the 2s increment. THE KEY PROPERTY I UNDER-WEIGHTED: with an
  increment you CANNOT FLAG. Running the main clock to zero is not a time-loss
  risk, it is a transition to a 2s/move regime. So the objection is not "you
  might lose on time", it is only "how much worse is the engine at 2s than at
  13s in that phase" -- a quantitative question, not a safety one.
  Measured already: 2s buys DEPTH 12 in a wall-heavy position (13s buys 17). So
  the cost is 5 plies of search in the tail, against roughly doubling the budget
  in plies 6-30. That trade is very plausibly positive.
  A FLAG MARGIN IS STILL NEEDED: spending exactly `inc` keeps the clock flat only
  if nothing else costs time; GUI/transport overhead drains it. Spending slightly
  under is required. INC_TRUST = 0.85 (chosen in 7.1 for an unrelated reason --
  unearned increment) gives 1.7s against a 2s increment, which is exactly that
  margin. The two requirements agree.
  MEASUREMENT THAT DECIDES IT (`tools/late_game_budget_cost.py`, written): real
  corpus positions at ply 40-60, best move at 2s vs 13s, with a 45s reference
  arbitrating. `agreement(2s, deep)` vs `agreement(13s, deep)` is the cost of the
  regime in decisions -- the "efficiency not Elo" metric, and it uses NO labels,
  so the calibration problem above cannot contaminate it.
  **FIRST RESULT 2026-08-22, ply 40-60, n=8: ZERO COST.** 8/8 identical best
  moves at 2s, 13s and 45s. The reported depths (d99, d128, d24, d22) are PROOF
  scores, not search depths -- the race certificates resolve those positions
  outright, so extra time buys literally nothing there. In that band the
  increment regime is not merely safe, it is free.
  n=8 and the band was already settled, so this does not yet give the CUTOFF.
  The number that decides 7.5 is where 2s STARTS to disagree; sweeping earlier
  bands (ply 22-34 running).
  NOTE THE SHAPE THIS IMPLIES: if the tail is resolved by certificates rather
  than by search, then time spent there is wasted regardless of the clock model,
  and think_value's 0.40-at-ply-40-50 term is paying for proofs that are instant.
  That is a stronger version of the same conclusion 7.3 reached from the other
  side, and it does NOT depend on the label calibration that blocked 7.5.
  **CUTOFF SWEEP DONE 2026-08-22** (engine vs itself, 45s deep arbiter, no
  labels -- so the calibration problem that blocked this cannot contaminate it):
      ply 40-60, n=8 :  2s / 13s / 45s agree 8/8.  ZERO cost.
      ply 22-34, n=12:  2s agrees with deep 66.7%, 13s agrees 75.0%.  -8.3 pts.
  The regime is FREE after ~ply 40 and costs real decisions before ~ply 34, so
  the front-loading cutoff sits nearer 35-40 than 30. SMALL SAMPLES -- 8.3 points
  on n=12 is one position. Directional, not precise; widen before writing a
  constant into the allocator.
  WHY the tail is free: the depths at ply 40-60 are PROOF scores (d99, d128),
  not search depths. The race certificates resolve those positions outright, so
  extra clock buys nothing there whatever the time model. That is the same
  conclusion 7.3 reached from the label side, reached here WITHOUT labels.
- **7.6 DONE (`perf/tm-increment` eb5717d)** — transport margin. The driver
  relaying a move is Python/JS, where a round trip is tens of ms, so spending
  exactly `inc` drains invisibly. INC_TRANSPORT_MARGIN_MS = 250 comes off every
  increment BEFORE INC_TRUST, so a sub-margin increment contributes nothing.
  Below LOW_CLOCK_MS = 10s the spend is additionally capped at `inc - margin` so
  every move nets the clock UPWARD -- caught by a test after the plain margin
  still left only 212ms of growth at rem=3s. Above 10s no cap: drawing the main
  clock down is the intended behaviour.
  ORDER: widen the cutoff sample -> 7.5 refit -> 7.4.

- **7.4 — a learned time-management function** (asked for: "some AI to train for
  time management ... so we don't have to find values ourselves"). Only worth
  doing AFTER 7.3: a net fitted to the same wrong target learns the same wrong
  curve faster. Once the target is P(result changes | position), the natural
  form is a small head over features the engine already computes (ply, walls in
  hand, both distances, eval margin, best-move stability) predicting that
  probability directly, with the schedule spending proportional to it. That
  replaces the hand-fitted ply/wall/lead terms with one fitted function, and it
  is trainable from corpus outcomes with no self-play.

### Phase 6 — Engine hot path (added 2026-08-21, from the search review)

Review of `src/titanium/search` at v19.8.3, NOW PROFILED (2026-08-21,
`search_bench profile --sec 25`, bench-instrument build, 4.09M nodes, depth 12,
commit ed44959). Percentages are `pct_measured` and THEY NEST — `evaluate`
contains nnue_prep/infer/misc/tail; treat siblings, not sums.

Caveat: the profile build carries the timers themselves, so absolute nps
(391k) is depressed vs a clean release build. The RANKING is what is valid.

MEASURED COSTS, biggest first:

| op | pct | calls/node | ns/call | finding |
|---|---|---|---|---|
| evaluate (outer) | 40.95 | 0.985 | 1063 | — |
| . eval_nnue_prep | 18.24 | 0.744 | 627 | — |
| nnue_incr_update | 9.72 | 0.599 | 415 | — |
| **order_moves** | **12.39** | 0.087 | 3649 | **6.1** |
| **. order_sort** | **10.03** | 0.087 | 2953 | **6.1** |
| refresh_dist | 11.15 | 1.601 | 178 | 6.2 |
| gen_moves | 8.14 | 0.087 | 2398 | — |
| wall_legality | 7.10 | 0.087 | 2092 | — |
| collect_wall_orientation | 6.51 | 0.172 | 966 | NEW |
| nnue_full_refresh | 5.60 | 0.094 | 1531 | NEW |
| qsearch reflood (sites 2+3) | ~3.4 | 0.818 | 73/140 | **6.7** |
| cat_heatmap | 3.25 | 0.026 | 3235 | 6.4 |
| wall_path_trial | 3.22 | 1.019 | 81 | — |
| make+unmake | 4.04 | 0.876 | 63/55 | — |

HEADLINE: **ordering costs more than move generation** (3649 vs 2398 ns per
interior node), and the insertion sort alone is 10% of measured search time.
6.1 is the confirmed top win, exactly as the static read guessed.

Only 8.7% of nodes generate moves (`calls_per_node` 0.087) — the tree is
overwhelmingly leaves, so anything charged per INTERIOR node is ~11x cheaper
than it looks per node, and anything per leaf is ~11x dearer.

DONE (merged to main):
- **6.0** Tablebase out of live search. Two null 1000-game gates (3000 nodes
  0.499 lb95 0.4681; 10 ms 0.500 lb95 0.4691). Merged ed44959. LEDGER T-001.
- **6.15** Eval score bands, proven outranks guessed, enforced by `const
  assert`. 3000 nodes 0.5050 lb95 0.4741; 10 ms 0.5210 lb95 0.4900. Both above
  even, NEITHER proven -> merged on the correctness argument with NO Elo claim.
  Merged 286c4c4. LEDGER T-002. Full entry retained below.
- **6.23** Three stale tests were failing on main and nobody had run the suite.
  Two froze facts about which nets existed (the champion is `tlv=true, h=64,
  wh_active=true`, so "shipped blobs are inert" and "no shipped blob is TLV"
  were both false). The third looked like a soundness bug and was not: the
  two-wall fixture's score oscillates (-576, +316, -432, -65) until depth 12
  then sits at +310; the assertion sampled depth 10, inside the oscillation.
  Diagnosed by printing score-vs-depth rather than nudging until green.
  Committed 647f679 on `fix/stale-wh-shipped-test` (test-only, needs no gate).
  PROCESS: the full lib suite is **63 s** on an idle box -- it only exceeded
  five minutes because training was saturating the CPU. Run it before EVERY
  merge; two merges went out today on targeted subsets, which is how three
  failures survived.

DONE (branch `perf/qsearch-no-reflood`, awaiting a gate — all three are
BEHAVIOUR-PRESERVING and were verified by fixed-depth node parity, which is
load-independent so it was valid while training ran. Node counts identical on
three wall-heavy lines: 2984 / 15815 / 2361, same moves, same scores. Gate the
three together for the combined speed number; they cannot change decisions, so
one gate suffices and a loss can be bisected):
- **6.7** qsearch no longer unmakes/refloods/remakes/refloods for one bool. The
  parent's distance layers already hold the pre-wall field (descendants only
  write slots at their own ply or deeper), so `ab` records (nd0, nd1) for its
  children once per node and qsearch reads it directly. Was 1,671,715 calls to
  EACH of two refresh sites per profile run, ~3.4%. `0e801f9`
  The cheap `wall_incr_refresh_flags` edge test is deliberately NOT used: it is
  only sound on the PRE-wall field, and the live field there is post-wall. That
  was the faster-looking wrong fix.
- **6.2** pre_d0/pre_d1 hoisted out of the move loop -- loop-invariant, and each
  read scans up to 81 u128 layers, so 2n scans per node became 2. `1b54ba7`
- **6.3 (half)** the parallel `cat_heats` array is gone -- 640 B zeroed plus an
  n-element copy per node for values already in heat_by_id. `01175cc`
  The other half (heat_by_id's own 1 KB, dead at depth 1) needs a restructure,
  not a deletion, because it is read from inside the move loop.

DONE (branch, gating now):
- **6.10 / 6.11** on `feat/wall-ignore-default`: the certificate's per-call
  `Instant::now()` and five contiguous shared AtomicU64s are compiled out of
  release (they shared one cache line and every Lazy SMP worker would have
  written it on ~44% of nodes), and `TITANIUM_WALL_IGNORE_LOSS_CERT` is gone --
  the certificate is ON by default per hard rule 2. The test that asserted the
  env var was REQUIRED (`feature_disabled_returns_none_without_env`) is
  replaced by one asserting it is on by default and fires with walls in hand.
  See 6.19 for the fire rate, which predicts this gate loses.

Behaviour-preserving (verify by node-count parity at fixed depth, then bench
nps — no strength gate needed to prove correctness, only to claim Elo):
- **6.1 — TRIED, NEGATIVE, DO NOT REDO (2026-08-21).** Lazy stable selection
  replacing the O(n^2) sort is **4.4% SLOWER**, measured twice at n=1000 games:
  3000-node gate 0.5010 (nodes identical 2791.5 both sides => ordering provably
  unchanged) but engine_ms 65.87 vs 65.07; 10 ms gate 0.4950 with 2315.9 vs
  2419.4 nodes/move. nps ratio 0.9544 and 0.9568 — two independent agreeing
  measurements over ~62,000 plies.
  WHY: insertion sort is ADAPTIVE. The scoring pass already puts TT move,
  killers and countermove near the front, so the list arrives nearly sorted and
  the sort runs close to O(n). Selection pays an unconditional O(n) scan plus a
  rotate per move consumed, and LMP `continue`s still consume indices, so nodes
  walk far enough down the list to lose. The premise "most nodes cut on move
  1-2" does not hold at this node count.
  The 10.03% `order_sort` cost is REAL but is not recoverable this way. If
  anyone retries: the win would have to come from not SCORING all 130 moves,
  not from changing the sort. Branch `perf/lazy-move-selection` kept, unmerged.
- **6.2** `search_impl.rs:6449` — `pre_d0`/`pre_d1` are loop-invariant but
  recomputed per move; `dist_in_layers` is a linear scan over up to 81 u128
  layers. 260 scans/node instead of 2.
- **6.3 STILL OPEN** `search_impl.rs:6359/6407` — `heat_by_id` (1 KB) +
  `cat_heats` (640 B) zeroed and zero-filled at every interior node, wholly
  dead at depth 1 where `cat_lmr_active` is false.
  CAUTION: the `cat_heats` deletion was implemented, but only as a passenger on
  `perf/lazy-move-selection`, which was REJECTED (4.4% slower). It is NOT on
  main. Redo it standalone -- it is behaviour-preserving on its own and was
  never the reason that branch lost.
- **6.4** `cat/build.rs:721` — `build_impact_heatmap` clones all 648 B of
  `CatV5Heatmaps` out of the RwLock cache and default-zeroes 405 B of
  `CorridorAttention` to keep 162 B.
- **6.5** `search_impl.rs:5759` — `&dyn Fn(u8) -> u8` distance lookup blocks
  inlining, one indirect call per pawn move.
- **6.13 (UNCONFIRMED, profile says 6.51%)** `collect_wall_orientation` —
  966 ns/call at 0.172 calls/node. Found by the profile, never examined.
  DO NOT TRUST THE 6.51%: see the observer-effect warning above. `order_sort`
  read 10.03% and replacing that sort moved end-to-end speed by -0.5%. Confirm
  with an A/B gate (`gate.py` prints per-ply engine ms) BEFORE spending a day
  here.
- **6.14 (UNCONFIRMED, profile says 5.60%)** `nnue_full_refresh` — 382k full
  refreshes (0.094/node) at 1531 ns vs 2.45M incremental at 415 ns. One full
  costs 3.7 incrementals; worth asking why 9.4% of eval calls need one. Same
  observer-effect caveat as 6.13 -- confirm by gate, not by profile.

Changes search results (each owes its own gate):
- **6.6** `search_impl.rs:6171` — `ab_pre_leaf_race_guards` runs BEFORE the TT
  probe, so a node the TT would cut instantly can first pay
  `one_side_broke_race_bound` -> `race_tbl(false)` -> a full retrograde build.
- **6.7 (measured ~3.4%, PROMOTED)** `search_impl.rs:5949` —
  `q_search_wall_dist_changed` unmakes, refloods, remakes, refloods for one
  bool. The profile shows 1,671,715 calls to EACH of the unmake/remake refresh
  sites (0.41/node) and every unmake-side call takes the FULL path
  (`full: 1671715`). `wall_incr_refresh_flags` answers "can the distance have
  changed" with zero floods and is already trusted for exactly that at 6503.
  Best cost/effort ratio after 6.1.

Correctness / soundness:
- **6.8 (HIGH)** `search_impl.rs:4723` — `pawns_are_race_separated` is a
  Chebyshev > 2 guard, the ONLY pawn-interaction guard on
  `one_wall_holder_winner`; `one_wall_nonholder_winner` has none. The sibling
  project RETRACTED race1w's soundness for exactly this ("Chebyshev guard
  insufficient", forced win flipped to a loss 10/10, wrong signs exported as
  perfect labels) while its +19.4 Elo measurement stood. Ours may be safe
  because it resolves through `race_tbl`'s retrograde solve rather than a
  topology rule — UNVERIFIED. Failure mode is label poisoning. Settle by
  enumeration, the way 6.0 was settled.
- **6.9 RESOLVED — NOT A BUG (measured 2026-08-22).** The two paths really do
  disagree, and often: instrumented on `diag/after-cat-refresh`, the after-CAT
  fast path skips while `dist_indices_valid_for_current_topology()` is FALSE on
  **801,243 of 2,464,444 skips (32.5%)** in one position and **393,948 of
  1,099,357 (35.8%)** in another. So the question was real. The answer is that
  the STRICT CHECK IS OVER-STRICT, not that the fast path is unsound.
  MECHANISM, confirmed in `refresh_dist_inner`: `dist0_idx` is redirected to the
  current ply ONLY when `refresh0` is true, i.e. only when the wall actually cut
  a shortest-path edge. When it cuts nothing, the incremental path deliberately
  keeps the PARENT's field -- correct, the distances did not change -- and never
  writes a key for it. The field is therefore valid as DATA while its key names
  an older topology, which is exactly what the key check reports as invalid.
  So the stale `pending_cat_child_ply` flag is harmless too: the worst it does
  is take a skip that is sound anyway.
  LEFTOVER (micro): the ordinary branch's extra check costs a
  `wall_topology_key()` Zobrist XOR plus two array compares per node, and when
  it fails it calls `refresh_dist_site`, which early-returns on the stamp check
  immediately. Skipping on the stamp alone there would be semantically
  identical. Small, and it is a search-behaviour-neutral change, so it belongs
  with the 6.2/6.3/6.7 batch if anyone wants it.

Reverse futility (RFP), measured 2026-08-21:
- **RFP is one of the most active things in the search.** Feature-gated counters
  on `exp/rfp-margin`: `rfp_eligible` 1,845,134 (0.452/node), `rfp_fire`
  1,503,982 (0.368/node), `rfp_beta_guard` 5. It prunes **81.5% of eligible
  nodes and 36.8% of ALL nodes** at the current 100*depth. Any claim that it is
  dead or marginal is wrong -- it was checked.
- **6.17 NEGATIVE: margin 60 (100*depth -> 60*depth).** Suggested externally;
  gated and does not ship.
    3000 nodes 509-491-0  0.5090  lb95 0.4780  (nodes 1.0006, depth 8.160/8.110)
    10 ms      480-517-3  0.4815  lb95 0.4507  (nodes 1.0148, depth 8.029/7.738)
  Over-pruning, and the telemetry SHOWS it rather than implying it: at 10 ms the
  candidate takes 1.5% MORE nodes and goes 0.29 plies DEEPER, and still scores
  worse. It buys depth and the depth is not worth the accuracy it prunes away.
  Neither result is proven (the 10 ms CI spans 0.5), but nothing recommends it.
  Branch `exp/rfp-60` kept as the record.
- **6.18 NEGATIVE: margin 140.** 3000 nodes 506-494-0 0.5060 lb95 0.4750;
  10 ms 488-509-3 0.4895 lb95 0.4586.
  **SWEEP COMPLETE — 100*depth is a local optimum, stop tuning it.** Both
  neighbours lose at the clock (60: 0.4815, 140: 0.4895) and both look mildly
  positive at fixed nodes (0.5090, 0.5060), which is the signature of a tuned
  parameter surrounded by +-3.1% noise. Branches `exp/rfp-60`, `exp/rfp-140`
  kept as the record. Do not retune the margin against THIS net; retune only
  if the eval scale changes (see 6.16 -- the margin is denominated in eval
  units, and ours are not anchored, so a net swap silently redefines it).
- Whatever wins is an EMPIRICAL number, not a principled one. 60 came from
  chess, where Stockfish sits at 75-80 because 100 ~ one pawn. See 6.16: our
  unit is anchored to nothing, so the winning margin is itself evidence about
  what a point MEANS here.

Extension heads + calibrated bounds (design, 2026-08-21):
- **6.19 — the wall-ignorance certificate starves because it demands a PROOF.**
  Measured with it switched on: `wall_ignore_calls` 1,059,979,
  `wall_ignore_decisive` **4**. It runs on ~44% of nodes to produce four cuts.
  The zero-delay-corridor condition needs EVERY edge of the shortest path to
  have no alternative, which essentially never holds on an open 9x9.
- **6.20 — extension heads are the way to make it fire, but they must not be
  fed into the PROVEN band.** `training/tools/ext_head/` already trains
  `ext_me`/`ext_opp` (softplus >= 0) with
  `eval = (d_opp + ext_opp) - (d_me + ext_me)` in PLIES, on the principle "BFS
  supplies a provable lower bound; the network only supplies the gap".
  ENGINE-SIDE INFERENCE DOES NOT EXIST ON MAIN: no `NNUE_DISTANCE_MODE`, no
  `extnnue`, no `ext_me`/`ext_opp` anywhere in `src/`. The README's
  `TITANIUM_NNUE_DISTANCE_MODE=adversarial` refers to a capability main does not
  have -- which is why the training readiness gate fails against main.
  DESIGN CONSTRAINT: a prediction-fed certificate is NOT a certificate. Emitting
  `RACE_WIN_FLOOR` from a learned estimate re-creates the 6.15 inversion with a
  learned component wearing a proof's score, and the const assert will NOT catch
  it because the score leaves through the proven path.
  SOUND FORM: predict an INTERVAL, not a point. Use the pessimistic extension
  for your own path and the optimistic one for the opponent's, and fire when
  `d_me + ext_me_hi < d_opp + ext_opp_lo`. Calibrate the quantile against the
  corpus so the empirical violation rate is known, then give it its OWN band
  between proven and guessed. This is also the two-sided distance bound asked
  for separately.
  BONUS: that eval is denominated in plies with no sigmoid and no cp scale, so
  adopting it resolves 6.16 as a side effect and makes every margin (RFP
  included) stable across net swaps.
- **6.23 — WHERE to call the extension head: once per depth at the PV LEAF.**
  This is the design decision that makes the whole idea affordable. The
  wall-ignorance certificate died at 1,059,979 calls per search to buy 4 cuts.
  One call per iterative-deepening iteration at the PV head is ~15-30 calls per
  MOVE -- three to four orders of magnitude cheaper, so it only has to be
  occasionally right to pay for itself. Cost stops being the constraint the
  moment it leaves the per-node path.
  LEAF-ONLY BEATS PATH-ACCUMULATED, and not merely because it is easier to
  train: the extension still available from a position is a function OF THAT
  POSITION -- wall layout, both hands, both pawns, side to move. How the search
  arrived does not change what can still be done to the runner. Accumulating
  per-ply extensions along the PV would re-derive information the leaf already
  encodes: more parameters, harder targets, no extra signal.
  CONSTRAINT THAT FALLS OUT OF IT: a value computed only at the PV leaf CANNOT
  serve as an alpha-beta pruning bound at arbitrary nodes -- a bound may only
  cut where it has been evaluated. So it does not tighten alpha/beta the way
  `one_wall_race_bound` and friends do. What it CAN do:
      * root move selection / tiebreak -- "this line is unstoppable" overriding
        a mediocre eval, which is the endgame-with-walls case this is for
      * search EXTENSION trigger -- spend depth verifying a line it flags
      * aspiration window shaping -- confident bound narrows, uncertain widens
      * a score in the UNPROVEN band (6.15), never wearing a proof's score
  Combine with 6.22's clamp, `ext_bound = min(provable_ceiling(walls),
  learned_quantile(tau))`, and the learned part can only tighten inside a proof.

- **6.21 — the extension head was the right answer to the WRONG question.**
  It was pointed at EVAL (`eval = (d_opp+ext_opp) - (d_me+ext_me)`), where it
  competes with the NNUE at the NNUE's own job. The certificate is what needs
  it: the certificate needs better BOUNDS, the eval needs STRENGTH, and those
  are different objectives with different losses.
    * as an evaluator: mean regression, judged by eval error / AUC
    * as a bound:      QUANTILE regression (pinball loss at tau), judged by
                       VIOLATION RATE -- how often reality beat the bound
  Retraining the same architecture against the second objective is most of the
  work already done, pointed somewhere useful.
- **6.22 — walls in hand is a PROVABLE CEILING on extension, and the 121
  buckets are a ladder of them.** With `w` opponent walls left, extension is
  capped by what `w` walls can physically cost; at **w = 0 the extension is
  provably ZERO**. The hands-empty race we already solve exactly is therefore
  the CORNER CELL of the 121-table, not a separate mechanism -- the general
  bound degenerates to it.
  This makes the learned component safe by construction:
      ext_bound(bucket) = min( provable_ceiling(walls_in_hand),
                               learned_quantile(tau) )
  The head can only TIGHTEN inside a proven envelope, never exceed it. Worst
  case it contributes nothing and we keep today's sound-but-weak bound; best
  case it tightens hard in the buckets where it is calibrated. That is how a
  learned predictor earns a place beside a certificate WITHOUT the 6.15
  inversion -- it is clamped by the proof rather than trusted over it.
  CURRICULUM: train where ground truth exists (endgames -- the tablebase gives
  TRUE extension), then stretch outward, using the 121 buckets to measure
  per-cell violation rate. That per-cell number is exactly "when should it
  blend and by how much", measured rather than guessed.

Score units / comparability (added 2026-08-21):
- **6.15 (HIGH) — the static score ladder is inverted w.r.t. evidence.**
  `evaluate()` can return, for the same side, any of:
    unproven distance heuristic  3000 + 50*delta  (up to ~3900)   search_impl.rs:4900
    PROVEN win certificate       2500                             search_impl.rs:5196
    PROVEN broke-race bound      1800/-1800                       search_impl.rs:5186
  The comment on 4900 calls it "Distance heuristic fallback (unproven)" and it
  still outranks both certificates. The three are mutually exclusive WITHIN a
  node (they key off wall counts: both-zero / exactly-one-zero / 1-2 walls), so
  this is not a self-contradiction at one node — it is a cross-node
  COMPARABILITY bug. The parent compares siblings, so "I am ahead on distance
  with empty hands" (guess, 3000+) beats "I have a PROVEN won race with one
  wall left" (1800). The search will steer toward the unproven branch.
  Fix direction: proven scores must dominate unproven ones by construction, the
  way the ORD_* move-ordering tiers already do (see the comment at
  search_impl.rs:104 — "These are bands, not points: every score a tier can
  emit lies strictly inside its own range"). The eval has no such discipline.
  Same class of bug, already solved once in this file for ordering.
- **6.16** While there: the unit itself. Bands in use are net ~+-100..500
  (trained at `--scale 400`), guards at +-2000 (RFP, correction history,
  null-move admissibility), soft race 1800/2500, unproven race 3000+,
  RACE_MATE 32_000 (RACE_MAX_PLIES 1_024 so proven races occupy
  30_976..32_000), MATE 100_000. Nothing anchors "one step of distance" to a
  fixed number of points: ordering uses 1000/step, the hands-empty heuristic
  uses 50/step, and the net learned its own scale. Worth deciding what the unit
  MEANS in a game with no pawns before tuning anything against it.

Hygiene:
- **6.10** `wall_ignore_cert.rs:226` — two `Instant::now()` + shared-atomic
  counters per call, not feature-gated; the 5 AtomicU64s share a cache line,
  so under Lazy SMP every worker writes it every node. Latent only because
  of 6.11.
- **6.11** `TITANIUM_WALL_IGNORE_LOSS_CERT` is an opt-in strength switch
  (hard rule 2). The certificate has never run in any gate. Default it and
  gate it, or delete it.
- **6.12** `search_impl.rs:7086` — stray `[0i32; 264]` where three other sites
  use `HIST_SPAN` (256). Not a bug; ids are 0..=208.

Do not expect matches to resolve endgame-certificate questions: `E-017` gated
the same both-hands-zero subgame over 4000 games at 50 ms and got
Elo +5.6 [-5.2, +16.3], no decision at cap. Enumerate.

## 5. On sabotage

One concrete instance: a second session ran a 500-iteration bash restart loop
generating random-wall-opening games (25,463, ~24% of the games DB) while
holding 8 threads — killing it made training run **9x faster** (7 → 64 steps/s).
It also committed its handoff onto an unrelated branch and reset it away.

That is the small story. The pattern that cost months is structural and not
adversarial: components that fail open, and a selection criterion that was never
strength. Phase 0 exists to make failure loud. A pipeline that cannot lie about
success is the real deliverable; the net is downstream of it.
