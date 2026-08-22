# Where things stand — 2026-08-22 (read this first)

Written so a fresh session loses nothing. Newest first.

## DATA INCIDENT — resolved, guarded (2026-08-21/22)
~7.6 GB of labels were lost when a live SQLite WAL was **renamed** aside
(`labels_turso.db-wal.orphaned_2026-08-21`, 1.99M frames, checkpoint seq 0 --
none of it ever reached the DB). Not recoverable: the database advanced ~20 h
past it, so replaying would corrupt 17 GB. Preserved, not deleted, in
`training/data/quarantine/wal_orphaned_2026-08-21/` with a full record.

This was the SECOND WAL loss in two days (08-20: a deleted 16.5 GB WAL corrupted
a 55 GB DB). `safe_db_ops.py` existed after the first one and still did not
prevent the second, because:
  1. it was UNTRACKED in git, and
  2. NOTHING ON THE TRAINING PATH IMPORTED IT -- only
     build_cache_from_labels_db did; flywheel_loop.py had no reference at all.

Fixed (`1f95cdee`, `c5e36d61`): guards 4-7 added, and
`flywheel_loop.main()` now runs `preflight_canonical(GAMES_DB, LABELS_DB,
cache_dir=RUN_DIR/"cache")` before argparse, before any stage, no skip flag.
  4. refuse any RENAME whose source or dest is a WAL (the 08-21 door)
  5. refuse to start beside an orphaned WAL (open incident)
  6. checkpoint a live WAL into its DB at start of run (bounds exposure)
  7. prove positions.bin/(FV_LEN*4) == len(row_position_keys.npy) == n_total
     -- CLAUDE.md rule 5, which until now existed only as prose
VERIFIED CLEAN: cache 3,819,714 rows == keys == meta; both canonical DBs pass.

## TRAINING — RUNNING (cycle 8, started 2026-08-22 01:30)
    py -3.12 training/flywheel_loop.py --games-per-cycle 1500 --gen-nodes 3000
Preflight passed (WAL guards + cache invariant). Progress:
  generate  1500 games @ 3000 nodes            done ~02:18
  cache     3,881,902 positions, failed 0, only 1.6% recomputed   done 02:18
  train     2 epochs, val_loss 0.40818 (new best), 85 min          done 03:43
  gauntlet  1000 games vs champion @ 10k nodes                     running
Champion `9534c43053d1` (+88.5), patience 1/3.

CURRENT TRAINING THROUGHPUT (cycle 8, trainer alone on the box):
~1,145-1,615 pos/s, ~4-6 step/s, 14,406 steps/epoch, ~85 min for 2 epochs,
~165 min/cycle. The 6,183/17,017 pos/s figures in the older memory note are
from a SMALLER config and do not apply -- I compared against them, concluded
training was 5x slow, and was wrong. Check the process list before blaming
contention. The durable signal is `assert_training_dominated`'s RATIO, not any
absolute pos/s.

WATCH: val_loss hit a new best while the gauntlet opened at 0.346 (recovering
to ~0.43 by game 58). That is the documented "training improves eval but
weakens play" shape. Too early to conclude at n<100.

Leave `training/runs/flywheel/engine_netbranch.exe` (Aug 18) PINNED.

## In flight RIGHT NOW
- **`perf/qsearch-no-reflood`** — three BEHAVIOUR-PRESERVING speedups awaiting a
  batch gate when the box frees (the gauntlet has it now). All verified by
  fixed-depth node parity, which is load-independent: identical counts, moves
  and scores on three wall-heavy lines (2984 / 15815 / 2361).
    `0e801f9` 6.7 qsearch stops rebuilding the pre-wall distance field
    `1b54ba7` 6.2 loop-invariant pre_d0/pre_d1 hoisted out of the move loop
    `01175cc` 6.3 the parallel cat_heats array deleted
  Gate all three together; none can change decisions, so a loss is bisectable.
  Command: `py -3.12 tools/binary_match/gate.py CANDIDATE.exe BASELINE.exe`
- **`diag/after-cat-refresh`** — instrumentation only, kept as the record for
  the 6.9 resolution. Not for merging.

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
