## BACKLOG — designed this session, none of it built yet

Ranked by (measured evidence) x (cost). Items 1-2 use assets already on disk.

### 1. RE-GATE THE EXISTING POLICY HEAD AT 1000 GAMES  <- do this first
`HANDOFF_POLICY_HEAD.md` records it as "parity, does not merge". That verdict is
a MEASUREMENT FAILURE, not a result:

    nodes  76,611 vs 88,139  (-13%)
    nps    747k   vs 627k    (+19%)
    => 0.1026s vs 0.1406s to the same depth = 27% faster = +0.29 ply
    judged by 100 games, whose 95% interval is +/-68 Elo

A +20 Elo effect is invisible at 100 games. The branch and weights exist; the
run costs ~20 min. Also untested and flagged in that handoff: LMR thresholds are
still tuned for CAT's heat distribution, not policy's `exp(-gap)` -- "a likely
source of free Elo".

Trained on 10,304 zero.ink labels and still hit 55.7% top-1 / mean_rank 3.32.
That is a floor, not a ceiling.

### 2. STORE ROOT MOVE ORDERINGS (the missing policy training data)
The engine ALREADY emits per search and we throw away:

    "rootMoves":[{"move":"e8","score":-153,"rank":1}, ...]

`labels` stores one scalar per (pos_key, source); there is NO move-level table.
Proposed, deduplicated like everything else:

    CREATE TABLE move_policy (
        pos_key TEXT, source TEXT, move_id INTEGER,
        score INTEGER,   -- cp from the deep search
        rank  INTEGER,
        PRIMARY KEY (pos_key, source, move_id)
    ) WITHOUT ROWID

Gives a policy net both targets: WHICH move and HOW MUCH better. This is what
removes the "trained on almost no data" problem.

### 3. CLAUSTROPHOBIA CHAMPION AS A POLICY+VALUE TEACHER
`~/Downloads/champion_3a2d6d70.pt` -- TorchScript, 20x256 residual tower with
Squeeze-Excitation, ~25M params, THREE heads:

    input  16 planes x 9x9
    output policy 209 logits (81 pawn dests + 128 walls) + value + aux
    CPU    3 pos/s   <- unusable for bulk labelling on this box

Known blocker, with the fix already written down: 45% of walls are unmappable
from its policy indices. Do NOT hand-derive the transform (three attempts, all
half-right, tops out 14.4%). Use `index_to_move` from claustrophobia's
`action.rs` and read the mapping off PER POSITION.

This is also the ONLY real GPU case in the project -- a 25M-param conv net is
compute-bound, unlike our NNUE. DirectML would pay here and nowhere else.

### 4. PATHMIX-STYLE WALL ORDERING (nearly free)
Ordering's tier chain ends `else { 0 }`, so an unseen wall with no CAT heat
scores EXACTLY 0 -- ~110 mutually unordered moves at fresh nodes. `NodeWitness`
already caches shortest-path witnesses for BOTH players ("Eval can use this
instead of doing its own flood"), so:

    delta ~= (cuts opponent witness) - (cuts own witness)
    score += K * delta        # log-space form of prior * exp(0.4*delta)

Applied ONLY in the zero tier, so it re-orders within plausibility and cannot
promote a move the real heuristics rank. Competes with item 1 for the same slot;
1 is the learned version, this is the free hand-crafted one.

### 5. LAZY EVAL / DUAL NET
Measured ceiling: the net is 35.6% of search wall time, so a FREE eval buys
1.55x nodes = +0.41 ply at b_eff 2.94. Realistic capture ~1.25x = +0.2 ply.
Stockfish's trigger is per-POSITION (small net when simpleEval is lopsided);
the per-MOVE variant maps better onto alpha-beta. Note int16 already buys
h=64 -> h=128 for +16% NNUE time, i.e. a BIGGER net is nearly free first.

### 6. SKIP-AHEAD ITERATIVE DEEPENING
ID bundles five services; policy replaces only the first:

    move ordering (TT)          <- policy can replace
    anytime move                <- cannot; needs a completed search
    aspiration window seed      <- not from policy; the VALUE net could
    time feedback (lastIterMs)  <- cannot; needs iterations
    best-move stability         <- cannot; needs iterations

Cost is concentrated in the LAST shallow iteration: at b_eff 2.94 and depth 13,
depth 12 alone is ~22% of total, depths 7-11 are ~4%, depths 1-6 are ~0.06%.
So the insurance is nearly free (1% of the clock still reaches depth ~8-9) but
the saving requires policy to substitute for depth-(D-1) ordering.

MEASURE FIRST, it sets the bar: how much slower is a DIRECT depth-D search than
ID-to-D today? 1.3x slower means the scheme pays; 4x means only the
insurance-only version is worth building.

### 7. ENGINE CORRECTNESS (highest historical value)
6.8 race certificates -- `pawns_are_race_separated` is a Chebyshev>2 guard,
`one_wall_nonholder_winner` has no pawn-interaction guard, barrier-race RETRACTED
race1w's soundness. Same family as tonight's illegal-wall bug. Every large Elo
gain this project ever measured came from correctness: +187 (movetime capped at
depth 1), +136 (v19.7.3), and tonight's root-cause fix.

Also open: the arena adjudicates draws by a 400-MOVE CAP that the engine does
not model at all (no move cap anywhere in engine/src).

## SESSION 2026-08-23/24 — READ THIS FIRST

### Engine: v19.8.2 -> v19.8.9, ALL PUSHED (origin/main `565150b`, 383 tests)

The arena still runs **v19.8.2**. Pointing the watcher at
`engines/pinned/titanium-v19.8.9.exe` is the single highest-value action left
and needs a human.

| ver | what |
|---|---|
| 19.8.6 | multi-thread pondering. Was merged locally for a DAY and never pushed. main pondered 14 nodes at 4 threads (a busy spin) vs ~419,000 after. |
| 19.8.7 | refuse to emit a move movegen rejects |
| 19.8.8 | that guard validated against the WRONG position while pondering (my own bug, found in self-review) |
| 19.8.9 | **ROOT CAUSE**: the root witness was never cleared |

### THE BUG WORTH KNOWING — search could play ILLEGAL walls

    let p = ply.min(WITNESS_PLIES - 1);
    if uses_walls && p > 0 { cur[0] = parent[p - 1]; }   // inherit
    else if p > 0          { witness[p].clear(); }       // clear
    // p == 0 matched NEITHER

`witness[0]` was never cleared and never inherited — it persisted for the life
of the SESSION, across positions and games. A witness is a set of known shortest
paths and the cached generator's whole optimisation is that *a wall cutting none
of them is proven legal WITHOUT a flood*. Stale witnesses meant a wall that
seals the opponent cut no path that was still real, so it was declared legal
having never been checked.

    line   e2 e3h d2 c3h c2 e8 c3 e7 f1h a3h d3 f7 h1h g7 d1h g6 e3 g5
    before c2v -- opponent left with distP1=255, NO path to goal.
           Deterministic at every budget 10ms..3s, depth 11, rootScore 36364.
    after  f4h / h6h / h4h, all legal; the emit-time guard never fires.
    cost   +1.3% wall time at fixed nodes, i.e. inside run-to-run noise.

Found by gating against ACE, where it aborted the match as "FATAL engine crash"
— neither a crash nor ACE's fault. Three independent generators agreed the move
was illegal. Pinned by `legal.rs::illegal_wall_regression` (383 tests, was 382).

### Training: STILL NEGATIVE, and one loss was self-inflicted

    -61.4 Elo   outcome-only, no arena data      (1000 games)
   -220.9 Elo   + search blend + arena data      (1000 games)

**I enabled the lam=0.25 search blend on an argument, against an existing
measurement** (`barrier-race`: OUTCOME beats SEARCH25/SEARCH50) and it cost 160
Elo. Reverted; `*_search` sources are now excluded BY NAME so the silent-drop
guard can tell a decision from an oversight.

RUNNING NOW: `training/run_ablation_chain.py` — same corpus, `_outcome` only,
WITH the arena data, so the teacher data is measured alone against -61.4.
Result lands in `training/runs/ablation_chain.log`.

### Corpus: repaired, verified, and the repair did NOT fix training

    LABELLED BUT NO POSITION ROW   699,985 -> 0
    strong-teacher share             0.401% -> 14.81%
    extreme targets                   46.0% -> 23.7%
    positions stored             4,143,439 -> 4,843,424

Four silent drops found and fixed: positions never materialized; a materializer
that drained the cache builder's queue; a gamma-discount read as an ambiguity
(97.6% of the graded corpus); and 340,410 arena outcomes discarded by
INSERT OR IGNORE instead of averaged. `training/corpus_health.py` is the
standing guard — one command, exits non-zero on a breach.

### ACE/QBR is 41 Elo WEAKER than us — not a teacher

1000 games, 50ms both sides, 1 thread both sides: 557W 439L 4D, **+41.2 Elo
(lb95 +19.5)**. Its "+127 Elo" is against its own previous champion, exactly
like zquoridor's "+46.9". Second engine in a row whose wider net (256 accumulator
vs our NET_H=64) and SCReLU did not become strength.

`tools/binary_match/ace_adapter.py` is the reusable pattern: make a foreign
engine speak Titanium's session protocol and gate it with the EXISTING harness
rather than writing a second one. ACE's real interface is `qbp` on stdin —
`genmove <budget_ms> <state>`; its browser server (hardcoded port 8642, /api/new
ignoring a start position, 50ms clamp) is a demo limit, not an engine limit.

### Generation: DAG exploration verified ON before any cycle runs

88,713 prefixes; temperature 1.0 at ply 5 decaying 0.95^n on KNOWN branches,
0 and deterministic once a game leaves the DAG. Both silent-fallback paths in
`_opening_prefix_index` now announce themselves — either could have turned
exploration off with nothing in the log saying so.

### What I would do next

1. **Ship v19.8.9 to the arena.** Free, already gated by tests, and the arena
   is 7 patch versions behind.
2. Read the ablation result before touching training again.
3. Engine, not training. Every measured strength gain this project has ever had
   came from the engine (+187, +136, +115); training has never once produced one.
4. `6.8` race certificates and the 400-move cap are the two open engine leads.

## In flight (2026-08-23 ~00:50) — READ THIS FIRST

**A SECOND SESSION (`engine-05`) IS WORKING THIS REPO AND BOX.** It owns
`engine/` and `TRAINING_RESET_BACKLOG.md`; this session owned `STATE.md`,
`LEDGER.md` and the worktree `work/engine-gorem`. Before starting compute:
`Get-CimInstance Win32_Process | ? CommandLine -match 'cargo|gate|flywheel|materialize'`.
We collided once by both using the shared engine worktree — use your own
worktree, do not rely on being careful.

### The one lead worth continuing

`overnight_selfplay_discounted_outcome` — 2,275,818 value-discounted REAL game
outcomes, **2.2% extreme targets, std 0.3996**. It is the only graded training
signal in this corpus with no model opinion in it, and **76.5% of it has never
reached the trainer**: its positions were never written to `positions`, so the
cache builder's INNER JOIN drops them silently. 1,746,891 keys sit in
`cache_pending_positions`. Measured 100% recoverable.

This is the most plausible cause of the training decline still standing, and it
explains why value-discount looked like a dead end before.

    NEXT ACTION: it is running. When it finishes, rebuild the cache
    incrementally and read the 12.4 drop breakdown it now prints.

**UPDATE 2026-08-23 01:40 — rewritten, proven, and RUNNING.** Commit
`00ee098a` on `pipeline/trustworthy-generation`. Log:
`training/runs/materialize_20260823.log`, ~90 min, 10 workers, 1,746,891 rows.

The resume-scan defect is fixed: an indexed `LEFT JOIN` driven by the 1.7M
pending keys returns in **16.5 s**, against a full scan of the 22 GB table that
did not finish in 12 minutes. Dry run over 20,000 keys: **0 missing records,
0 unusable, 333 rows/s.**

The draft's DESIGN, however, was not sound, and the reason is worth keeping:

### The materializer also drained the cache builder's queue (caught, fixed)

`cache_pending_positions` is `build_cache_from_labels_db`'s work queue — with
`bootstrapped=1`, `--incremental` sets `pending_only=True` and the build's
position query is driven ENTIRELY by that table. The builder deletes a key only
once the row reaches `positions.bin`.

The materializer deleted on write. 168,000 positions got a row, a feature
vector, and **no path into the cache** — materialized and then silently never
trained on, with every downstream count still looking fine. That is the same
silent drop Phase 12.2 exists to fix, reproduced by the tool written to fix it.

Its success check demanded the queue SHRINK, so the drain would have been
reported as proof of work. **A proof-of-work check that asserts the wrong
invariant will certify the bug.** It now refuses when the pending count changes
at all.

Recovered exactly: `INSERT OR IGNORE INTO cache_pending_positions(pos_key)
SELECT pos_key FROM positions WHERE state_schema IS NOT NULL` took
1,578,891 -> 1,746,891, and the rows keep their columns so the resume skips
them. Fix is `3d06cda7`.

Also: run 1 died at 01:47 with a multiprocessing spawn error the moment the
session dropped — same disease as the flywheel loop. Run 2 is launched
DETACHED via `Start-Process`, log `training/runs/materialize_20260823.log`.

### The blob was hiding two invisible bugs — state is in COLUMNS now

`position_data` as an unlabelled blob forced every reader to guess a
convention, and this repo has two that disagree. Measured across all 17 sources:

    QuoridorBoard.pack_state()   engine space, absolute
    pack_record()                record space, vertically MIRRORED

They agree on **0% of odd plies**, and on even plies only until the first
asymmetric wall. `verify_record_packing.py` FAILS at its own default
`--games 25` (`selfplay_train_000053`, ply 1) — the "prove the packing" claim
in `8554da27` never held.

What that would have cost, both invisible after the fact:

  * **`side_to_move` inverted on all 1.74M new rows.** The corpus stores
    `side_to_move == rec['turn']` in **100%** of 4,000 sampled rows; both
    packing paths emit `1 - turn`.
  * packed bytes contradicting the `feature_vec` on their own row, since
    `record_to_fv` consumes record space.

The stored record is the engine board flipped **vertically** — cell
`row -> 8-row`, wall slot `row -> 7-row`, players NOT swapped, so `turn` is the
engine turn either way.

Fix: typed columns on the position row. A column has no convention to guess.
`training/position_state_columns.py` states it once;
`training/verify_state_columns.py` PROVES it by transcribing the same positions
along two independent paths — stored record vs replayed `game_moves` — and
asserting equality. **7,118 positions, 17 sources, 100% agreement.** The
materializer runs that proof as a PRECONDITION on every run and refuses on
mismatch. No JSON is written; `position_data` stays NULL for new rows.

**12.4 is instrumented too.** Every silent exit in
`build_cache_from_labels_db.flush_position` now has a counter and the totals
must close or it raises. That is the uncounted 935,792 — it will name itself on
the next cache build rather than being guessed at.

### The cache outgrew RAM, and that crashed the box twice

`positions.bin` is 15.6 GB, the train split 14.8 GB, this machine has 16 GB.
Training read it at RANDOM:

    847 pos/s        (recorded 6,183 cold / 17,017 warm)
    17% of ONE core  23,548 page faults/s
    disk 391% busy, queue depth 3

That is not slow training, it is the box being driven into the ground, and it
went down shortly after the sample. `assert_training_dominated` CANNOT catch
this — the time is inside the optimizer loop, waiting on faults.

Two causes, the second worth knowing:
  1. `DataLoader(shuffle=True)` over a memmap.
  2. `epoch_indices_low_visits_first` tie-broke with a RANDOM permutation. With
     100% of 4,099,897 rows at visits=0 its lexsort degenerated to a pure
     shuffle — carrying NO priority information at all while scattering every
     read across 14.8 GB. It was doing nothing but destroying locality.

Fixed in `345b9f14`: tie-break by row index (same semantics, verified same
membership, epoch array now in reading order) and a `BlockShuffleSampler` —
2,048-row blocks, block order shuffled, rows shuffled inside a 32-block window,
reshuffled per epoch, every position still visited exactly once. Not a flag.

    MEASURED: 847 -> 8,056 pos/s (9.5x). Epoch 71 min -> ~8 min.

The trainer now prints train-set bytes against available RAM at startup, so
paging is visible before it costs an hour and a reboot.

### `champion.bin` IS NOT THE CHAMPION

    champion.bin              acbcf9d6c5de   ladder rank 2, +85.6
    pool/net_9534c43053d1.bin 9534c43053d1   ladder rank 1, +92.5

`champion.bin` is byte-identical to `pool/net_acbcf9d6c5de.bin`. `9534c43053d1`
took the top rating on cycle 4 and the file was never repointed, though
CLAUDE.md says it follows the RATING. So the training seed, any gate baseline
and any deploy reading that path silently use the SECOND-best net.

Re-read cycle 8's "trained FROM the champion, gated -95.4 Elo" with this in
mind — check which file it actually loaded. Use `py -3.12 training/ladder.py`
for the rating and `pool/net_<id>.bin` for the weights; the pool keeps every net.

### 12.2 WAS BLOCKED TWICE — materialization was necessary, NOT sufficient

With all 1,746,891 positions present, the cache build still dropped
**1,704,655 of them (97.6%)** at `no_label_bundle`. That was visible ONLY
because the drop counters went in hours earlier; the old build would have said
`"failed_rows": 0`.

`resolve_pool_selfplay_target` reads any `|value| < 0.999` as "the games
disagreed about who won" and demands a confident engine anchor to pick a side.
For `overnight_selfplay_discounted_outcome` the fraction is `gamma^plies`
applied to a SINGLE real result — nothing is ambiguous, so there is nothing for
an anchor to resolve. Under the `_outcome` allowlist there are no soft rows, so
the anchor is always None and every row was discarded.

**The line that caused it was sitting UNCOMMITTED in the working tree** from an
earlier session: `overnight_selfplay_discounted_outcome` added to
`_POOL_SELFPLAY_SOURCES` beside its rank entry. Never committed, never
measured, and it silently disabled the only graded opinion-free signal we have.

**This supersedes 12.6's "refuted".** 12.6 measured the mixed-pool anchor
mechanism at 1.7% (10,206 of 598,065) on `pool_*_outcome` rows and called it
negligible. On the discounted source it is ~100%, because every value there is
fractional by design. Right mechanism, wrong population. Do not cite 12.6 to
dismiss anchor loss again without checking which source it was measured on.

MEASURED after the fix (`7e4e2d09`), 59,996 real pending positions:

    resolve rate   0%  ->  99.9%
    mean 0.5071 (12.2 predicted 0.5071)   std 0.4003 (predicted 0.3996)
    extreme 2.5% (predicted 2.2%)
    48.4% in (0.001,0.25)   47.7% in (0.75,0.999)

9 tests in `training/tests/test_value_discounted_outcomes.py` pin both halves:
the discounted source survives with no anchor, and genuine mixed-winner
rejection is unweakened. Any NEW value-discounted source must be added to
`_VALUE_DISCOUNTED_OUTCOME_SOURCES` or it is silently discarded the same way.

### 12.1 REFRAMED — the `_outcome` allowlist was STARVED, not wrong

`build_cache_from_labels_db.py --allow-source-suffix` defaults to `_outcome`,
and that default is what produced 12.1's useless cache: 433,676 rows at 99.9%
extreme. The conclusion drawn was "outcomes are binary, so removing
`*_engine`/`*_search` removes the only graded target". That is only true while
the graded outcomes are missing.

`overnight_selfplay_discounted_outcome` ALSO ends in `_outcome`, and it is
value-discounted: 2.2% extreme, std 0.3996. The allowlist should have admitted
2.28M graded rows. It admitted almost none of them because 76.5% of their
positions had never been materialized — so the join dropped exactly the rows
that would have made the allowlist correct.

So the two findings are the same finding. Materializing the 1.74M is what makes
the allowlist a good filter rather than a degenerate one. Do NOT reach for
`*_engine`/`*_search` re-admission (self-distillation) on the strength of 12.1.

MEASURED 2026-08-23 06:18 — materialization complete: **1,746,891 rows** now
carry state columns and feature vectors, 0 missing records, 0 unusable, in
26.3 min at 1,000/s. The pending queue is UNCHANGED at 1,746,891, which is the
invariant the script now enforces.

### Do NOT train on `training/runs/flywheel/cache_outcome_only`

Measured: **99.9% extreme targets** against the old cache's 46.0%, and 433,676
rows against 4,020,622. Outcomes are binary, so removing `*_engine`/`*_search`
labels removed self-distillation and the only graded target in one act. Kept as
the record. Full numbers in backlog Phase 12.1.

### Cycle 8 falsified the seed hypothesis

Trained FROM the champion, gated against it: **519 games, 0.3661, lb95 0.3246 =
-95.4 Elo (lb95 -127.3)**. Prediction was "near 0". `gate_elo ~= seed - champion`
is WRONG. Keep the 5b.3 guard, do not credit it as the fix.

### Engine: main is 2223ab5, v19.8.4, 382 lib tests green

Merged this session: multi-thread ponder fix + 3 guard tests, and
`strength_integrity.rs` — the session REFUSES to start weakened without
`TITANIUM_ALLOW_WEAKENED=1`. Verified live: clean env prints `info strength ok`
then plays; `TITANIUM_HCE_ONLY=1` exits 2; `TITANIUM_PONDERING=0` still starts,
so every gate is unaffected.

Pondering, measured via plain `go` (no ponder protocol, as an arena drives it):

    main @ 51a93d9   threads=4   ponderNodes  14   ponderMs 0   (a BUSY SPIN)
    this @ 2223ab5   threads=4   ponderNodes ~419,000, helpers alive

Null-control gate 3000n 0.5010 / 10ms 0.4910 — correct for a change gate.py
structurally cannot see (1 thread, pondering off).

### The bug class that explains most of today

Four instances, none a logic error, all found only by comparing two sides
nobody had compared:

    TITANIUM_BOOK_MODE      set by 9 Python call sites, read by zero Rust
    ponderhit TIME_MS       documented ms, parser took seconds
    go rem 180 2            increment sent positionally, silently discarded --
                            every --increment-sec match was sudden death
    dataset vs engine       stored records are MIRRORED and mix index spaces;
                            mis-packing is invisible afterwards

Plus three env vars that look like strength switches and change nothing
(`WALL_IGNORE_LOSS_CERT`, `LAZY_SEAL_MODE`, `LMR_THREAD_AGGRESSION`).

**Hard rule 1 had no enforcement at all** — `positions.position_data` is 100%
JSON. `training/no_json_in_the_data_path.py` now refuses a JSON write; its test
asserts against the SOURCE of both live readers so the packed-sniff cannot
drift. Still TODO: wire it into every writer, starting `db_import.py:854`.

### Refuted this session — do not re-derive

- *Mixed pool outcomes losing their engine anchor caused the row loss.* Real
  mechanism, wrong by two orders of magnitude: 10,206 of 598,065 (1.7%).
- *`TITANIUM_OPENING_TEMPERATURE`/`SEARCH_SEED` are read by no Rust, so
  generation temperature is broken.* Read by no Rust: TRUE. Broken: FALSE —
  `worker.py:385` documents them as provenance-only and sampling happens in
  Python. Both sessions reached this independently.
- *935,792 rows dropped by the resolver.* LOCALIZED to an early return in
  `flush_position` reported as "0 failed", NOT identified. Instrument it;
  do not guess (I did, and was wrong).

### External: zquoridor

`github.com/gitzambrano/zquoridor`. Played 2026-08-23: the user cannot beat
Titanium at 1 s/move but beat zquoridor at MAX strength decisively. Their net is
better ON PAPER (256 accumulator vs our NET_H=64, SCReLU vs clipped ReLU, QAT vs
post-hoc i16) and it did not become strength. Worth stealing those three as
ideas, gated like anything else — not because their README looks stronger.
Their CAT is "Corridor Attention Table", identical coined name and role to ours.

## Merged to main (2026-08-21)
- `286c4c4` **6.15 eval score bands** — proven now outranks guessed, enforced by
  `const assert`. 3000 nodes 0.5050 (lb95 0.4741), 10 ms 0.5210 (lb95 0.4900).
  Both above even, NEITHER proven; merged on correctness, no Elo claim.
  LEDGER T-002. Candidate is 0.7% slower and wins anyway -> decision quality.
- `ed44959` v19.8.3 — zero-wall tablebase out of live search. Two null gates
  (3000 nodes 0.499 / 10 ms 0.500). LEDGER T-001. Cleanup, no Elo claim.

## THE BIG IDEA (2026-08-21, worth more than any micro-optimisation)
Hands-empty is not a special case — it is the `w = 0` CORNER of a general
extension bound over the 121 walls-in-hand buckets. Walls in hand is a PROVABLE
CEILING on extension; at w = 0 the ceiling is zero, which is the exact race we
already solve. So:

    ext_bound(bucket) = min(provable_ceiling(walls), learned_quantile(tau))

The learned head can only TIGHTEN inside a proven envelope, never exceed it.
Train where ground truth exists (endgames, exact tablebase extension), stretch
outward, and use per-bucket VIOLATION RATE to decide where to trust it.
The extension head already exists but was aimed at EVAL (mean regression); as a
BOUND it wants quantile/pinball loss judged by violation rate. Engine-side
inference does not exist on main at all. Backlog 6.19-6.22.
## Branches that exist and why
- `fix/eval-score-bands` (422374a) — 6.15, gating now.
- `perf/lazy-move-selection` — NEGATIVE, 4.3% slower. Keep as the record.
- `perf/packed-key-sort` — NEGATIVE, 0.5% slower. Keep as the record.
- `perf/measure-order-moves` — the order_moves/order_sort/cat_heatmap timers.
  Useful, but see the observer-effect warning before trusting its numbers.
- `perf/packed-key-sort` — NEGATIVE, 0.5% slower. pdqsort on a packed
  (score, index) key. Kept as the record.
- `exp/rfp-margin` — feature-gated RFP fire counters. RFP prunes 36.8% of ALL
  nodes; keep these, they are the only way to see it.
- `exp/rfp-60`, `exp/rfp-140` — both NEGATIVE. Sweep complete, 100*depth is a
  local optimum. Do not retune against this net.
- `feat/wall-ignore-default` — 6.10 + 6.11, gating now.
- `fix/stale-wh-shipped-test` — 647f679, three stale tests greened.
- `review/search-wasted-cycles` — the review worktree at ../work/.

## Closed, do not reopen
- **Move ordering.** Three measured negatives. Our insertion sort already IS
  the partial sort Stockfish and barrier-race use, because ties exit its inner
  loop after one comparison and most walls score exactly 0.
- **The profiler overstates small hot loops.** order_sort said 10.03%;
  replacing that sort with pdqsort moved speed -0.5%. Phase 6 items ranked from
  `pct_measured` (6.13 collect_wall_orientation, 6.14 nnue_full_refresh) are
  UNCONFIRMED until an A/B gate says otherwise.

## The one command for each question
- Did this change what the search DECIDES, and is it faster?
  `py -3.12 tools/binary_match/gate.py CANDIDATE.exe BASELINE.exe`
  Two args, no flags. Runs 3000 nodes + 10 ms, 1000 games each, prints per-ply
  speed telemetry, and refuses to report anything it cannot prove.
- Are these two binaries actually different engines? `verify_binaries_differ.py`
  — but its budget is TIME, so "diverged" is trivially true for a speed change.

## Next, in order
1. Finish the wall-ignore gate above and dispose of it per the plan.
2. Merge `fix/stale-wh-shipped-test` (test-only, no gate needed).
3. **6.8 (HIGH, correctness)** `pawns_are_race_separated` is a Chebyshev > 2
   guard and the only pawn-interaction guard on `one_wall_holder_winner`;
   `one_wall_nonholder_winner` has none. barrier-race RETRACTED race1w's
   soundness for exactly this ("Chebyshev guard insufficient", forced win
   flipped to a loss 10/10, wrong signs exported as perfect labels) while its
   +19.4 Elo measurement stood. Settle by enumeration, like the tablebase.
4. **6.16** decide what a score UNIT means. Ordering uses 1000/step, the
   hands-empty heuristic 50/step, the net learned its own at `--scale 400`.
   Nothing anchors one step of distance to a number of points.
5. 6.9 after-CAT refresh: the two branches cannot both be right.

Full list: `TRAINING_RESET_BACKLOG.md` Phase 6. Results: `LEDGER.md`.
