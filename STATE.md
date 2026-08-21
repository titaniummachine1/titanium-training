# Where things stand — 2026-08-21/22 (read this first)

Written so a fresh session loses nothing. Newest first.

## In flight RIGHT NOW
- **Gating `feat/wall-ignore-default` vs main.** The wall-ignorance certificate
  turned ON by default (6.10 telemetry compiled out, 6.11 env switch removed).
  `py -3.12 tools/binary_match/gate.py /tmp/ti_wicert.exe /tmp/ti_main2.exe`
  MEASURED FIRST: `wall_ignore_calls` 1,059,979 vs `wall_ignore_decisive` **4**.
  It runs on ~44% of nodes to buy four cuts, so it will very likely LOSE.
  IF IT LOSES the disposition is decided: take it out of the LIVE path exactly
  as the tablebase was (keep module + tests), and record that the TRIGGER was
  too strict, not the idea wrong. The loosened version is 6.20-6.22.
- **Unmerged, test-only, needs no gate:** `fix/stale-wh-shipped-test` (647f679)
  greens three stale tests. See backlog 6.23.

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
