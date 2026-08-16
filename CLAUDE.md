# Titanium — operating rules

Read this before touching anything. These are standing rules, not preferences.
Every one of them was learned by breaking it and measuring the damage.

## Hard rules

1. **No JSON in the data path. Ever.** Turso/sqlite tables or packed binary.
   `positions.position_data` being JSON is why `games_turso.db` is 15.8 GB and
   why a cache build took 28 minutes. Reading JSON a third-party tool already
   emits is tolerated at the boundary; never write or store new JSON.
2. **No opt-in strength switches.** There is ONE engine and one session path.
   Never add a flag that must be set to get the strongest behaviour — an
   unknown flag once fell through to a 6x weaker search silently.
3. **Gate before merging to main.** 1000 games, fixed move time, no pondering.
   Promote only when the Wilson lower bound clears 0.5. One change per gate.
4. **Prove two binaries differ before gating them:**
   `py -3.12 tools/binary_match/verify_binaries_differ.py A.exe B.exe`.
   An uncommitted edit rides silently across `git checkout` when the file is
   identical at HEAD, so both "different" binaries can be the same engine.
   Never chain `git checkout && build && cp` — a failed checkout does not stop
   the chain.
5. **Nothing is "ready" until a full cycle has run and produced a number.**
   Code that looks right is not evidence. This project lost months to
   components that returned success having done nothing.
6. **Save findings immediately, to memory.** Anything that exists only in a
   conversation is lost at session end. Negative results matter most — they are
   what stops the next session redoing a dead end.

## Where things are

| what | where |
|---|---|
| training loop | `training/flywheel_loop.py` |
| live progress | `training/runs/flywheel/loop.log` (fsync'd) |
| cycle metrics | `training/runs/flywheel/flywheel_metrics.db`, `cycle_metrics` |
| merge signal | `training/runs/flywheel/BEATS_MAIN.txt` appears when branch beats main |
| full audit + backlog | `TRAINING_RESET_BACKLOG.md` |
| match harness | `tools/binary_match/parallel_engine_match.py` (`--fixed-movetime-sec`) |

## Current work

Training `net/pre-retrain-inputs` (h=64, int16, 121-row walls-in-hand
embedding), NOT main. The loop gates candidate-vs-champion on one binary to
isolate the net, then branch-vs-main to decide a merge.

The engine binary the loop uses is a PINNED copy at
`training/runs/flywheel/engine_netbranch.exe` — never `engine/target/release`,
which another branch's build overwrites silently.

## STATE AS OF 2026-08-17 01:25 — read this before acting

The flywheel is running but **three cycles have all gated BELOW even**
(0.4815 / 0.4695 / 0.4750). Training makes the net worse than its own seed
while validation loss improves every epoch.

Diagnosed and measured: **89.5% of training targets are hard 0.0 or 1.0**,
because every position of a won game is labelled a certain win. That drags the
evaluator toward its output ceiling and flattens the ranking the search needs.

- `--scale` 400 is NOT the bug. Only 8.2% of outputs saturate; raising it is
  strictly worse. Leave it.
- Confidence IS phase-dependent, measured: the side ahead on distance wins
  80.4% of the time with 18-21 walls in hand, rising to 96.0% with 0-2 left.
  So cap or discount the target by game phase.
- LR is flat: `--schedule` defaults to "flat" and the loop never passes it.

NEXT ACTION: fix the targets (phase-based discount/cap), then cosine schedule +
1 epoch at lr 2e-5. Not more cycles at current settings — they only produce more
losses. Full detail in memory: `why-training-loses-89-percent-extreme-targets`.

## Things already measured — do not redo

- Quiescence extension cap sweep (4/8/16, swing filter off): all flat,
  0.486-0.509. Search-side tuning is spent; move ordering is saturated too.
- ACE `ace1-fast` is a WORSE evaluator than ours (68.0% vs 75.7% on independent
  positions, encoder verified against the engine). Do not distill it.
- Fixed move time was capped at depth 1 before v19.7.1 — every "10 ms" gate in
  this project's history measured depth 1. Fixing it gated ~+187 Elo.
- 27,890 corpus games recorded wins that never happened (truncated games with an
  outcome attached). Purged; quarantined and restorable.
