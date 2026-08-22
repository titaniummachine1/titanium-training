## In flight RIGHT NOW (2026-08-22 17:20)

**TWO SESSIONS ARE WORKING THIS BOX.** Peer session `engine-05` is doing file
edits; it owns `TRAINING_RESET_BACKLOG.md`. This session owns `STATE.md`,
`LEDGER.md` and `engine/`. Coordinate before starting compute — check
`Get-CimInstance Win32_Process | ? CommandLine -match 'cargo|gate|flywheel'`.

- **Null-control gate running** (started 17:07) — `perf/ponder-lazy-smp`
  @ 8fd5f60 vs main @ 51a93d9. This is a REGRESSION CHECK, not an Elo claim:
  `gate.py` runs 1 thread with pondering off, and at `threads <= 1`
  `think_with_threads` clears the Lazy SMP state and calls `think()` — the
  exact old call. A 0.50 here means "not measured", never "no gain".
  Read the A/B nodes-per-move parity too; if it is not ~1.0000 the fix
  changed a decision somewhere.

- **The flywheel loop is DEAD** and cycle 8 is lost. It died at 15:29:59 as a
  child of the chat session that launched it, 519/1000 games into the rung-1
  gauntlet. The `ENGINE CRASH ... exit=1` line in loop.log is TEARDOWN, not an
  engine bug — the stderr tail was never written because the writer died
  mid-record, and exit 1 is not a Rust panic's 101. Do not hunt it.
  **Start any future loop detached, or it dies with the session.**

## CYCLE 8 FALSIFIED THE SEED HYPOTHESIS — read before touching training

Cycle 8 trained **from the champion itself** (`net_9534c43053d1.bin`, loop.log
line 9023) and gated against that same champion. The 5b.3 guard worked: it
refused the deficient `pending_seed.bin`.

    519 games   score 0.3661   lb95 0.3246   =>  -95.4 Elo (lb95 -127.3)

The pre-registered prediction was "near 0, not -61". It landed at **-95**.
`gate_elo ~= seed - champion` is WRONG. **The training step itself takes the
best net available and makes it ~95 Elo worse.** Keep the 5b.3 guard — it
prevents a real pathology — but do not credit it as a fix and do not spend more
cycles on seed selection.

Corroboration from the same run: epoch 2 train loss ROSE 0.37355 -> 0.41380
while the trainer logged "** new best val_loss" throughout. The metric being
optimised improved as strength collapsed.

This promotes **5b.0** to the only remaining suspect, and `engine-05` has now
implemented it in `d604f269`: the label denylist is inverted to a COMPOSING
allowlist (`--allow-source-suffix=_outcome` AND the old denylist, because the
suffix allowlist alone re-admits `oracle_selfplay_outcome`, which is 99.7% P0
wins over 14,069 games). Sampled on 400k rows: 43.6% model opinion -> 0.0%.
**Not yet run.** It needs a cache rebuild and a cycle to validate, and it drops
label volume ~44% — that spend is the user's call, and neither session has
started it.

## ENGINE: pondering, measured both ways (2026-08-22)

Driving `titanium session` exactly as an arena does — plain `go`, never
`go infinite` / `ponderhit` / `stop`:

    main @ 51a93d9   threads=1   ponderNodes ~250,000   ponderMs 250    exit 0
    main @ 51a93d9   threads=4   ponderNodes        14   ponderMs   0    exit 0
    fix  @ 8fd5f60   threads=1   ponderNodes ~212,000   helpers []      exit 0
    fix  @ 8fd5f60   threads=4   ponderNodes ~419,000   helpers alive   exit 0

Above one thread main was not slow, it was a **busy spin**: 14 chunks, 14
nodes, 0 ms, burning the opponent's clock for nothing. **No crash and no hang
in either build** — the failure is silent, which is why it survived. Guarded by
three tests in `session.rs`; `helper_nodes` non-empty at 4 threads is the
categorical witness, so the guard cannot flake on a busy box.

Auto-pondering already needs no ponder protocol: after every `bestmove` the
session applies its own move and issues `GoInfinite` itself whenever
`TITANIUM_PONDERING != "0"`.

## Three unmerged engine branches, each needs a gate on a FREE box

    perf/ponder-lazy-smp    @ 8fd5f60, v19.8.4 -- null gate running now,
                            merge on mechanism + the table above
    perf/qsearch-no-reflood 6.7+6.2+6.3, node-parity verified -- gate.py CAN
                            see this one (pure speed, shows in the 10 ms half)
    perf/tm-increment       increment TM + 250 ms transport margin -- gate.py
                            CANNOT see it: it runs fixed nodes / fixed
                            movetime and never a game clock with increment.
                            Needs its own clock harness or it gates as a null.

Merge order agreed with `engine-05`: ponder first (it has the measured effect),
then it rebases the other two — all three touch `Cargo.toml` lineage from main.

## OPEN, decided 2026-08-22: measure the opening book, do not guess

The native session leaves the book at `OpeningBookMode::Off` permanently --
`session.rs` and `main.rs` never call `set_opening_book`. `src/wasm.rs` sets
`Order`. **So the arena bot and the website are not the same engine**, and
which is stronger has never been measured.

Decision: change nothing until there is a number. Gate book-`Order` vs
book-`Off` on the native session when the box is free, then set the arena
default from the result.

Related and already handled: `TITANIUM_BOOK_MODE` is set by nine Python call
sites (`training/engine_session.py:148` and friends) and read by NOTHING in
the engine, which reads `TITANIUM_BOOK_DB`. Every one of those harnesses
believed it had switched the book off. It is harmless only by luck, because
the native default is already Off. The new startup audit in
`strength_integrity.rs` now reports any unrecognised `TITANIUM_*` variable,
so the next dead knob announces itself instead of waiting to be noticed.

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
