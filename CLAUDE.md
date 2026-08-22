# Titanium — operating rules

Read this before touching anything. These are standing rules, not preferences.
Every one of them was learned by breaking it and measuring the damage.

## Rule 0 — build the guardrail, do not write the warning

**Assume whoever runs this next WILL make the mistake, including you, including
today.** Do not design for a careful operator; there isn't one. A note in this
file, a comment, or a memory entry is the WEAKEST possible protection — it works
only if someone reads it, believes it, and remembers it at the exact moment.

So, in order of preference:

1. **Make the wrong thing impossible** — remove the flag, delete the second code
   path, make the ambiguous invocation exit non-zero.
2. **Make it fail loudly and immediately** — refuse with a message that names the
   cheap correct command. Never warn-and-continue for something expensive.
3. **Make it measure itself** — a stage that claims to have done work proves it
   from its own instrumentation (`train_seconds`, rows added, prefixes stored),
   and fails when the proof is absent. Silent success is the enemy; every
   component in this project that ate months returned success having done
   nothing.
4. Only then write it down.

Every fix ships with the guard that would have caught it. "I'll be careful" is
not a mitigation, and neither is documentation. If a mistake cost hours once, it
gets a test or a refusal, not a paragraph.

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

7. **Never rebuild the feature cache in full.** Use `--incremental`.
   Feature vectors live on `positions.feature_vec`, are a pure function of the
   record, and are computed once ever; a full rebuild re-reads 1.9M positions
   (~25 min) to add one cycle. `--force` now REFUSES without
   `--rebuild-features`. **A changed engine binary hash is NOT a reason to
   rebuild** — only eval/CAT/feature-schema/`record_to_fv` changes are.
8. **Never start long work without checking what is already running.** Two
   cache builds collided on `positions.bin`, and an engine rebuild mid-cache-build
   invalidated the result. Check processes first; one job at a time on this box.
9. **Save findings to files as you go.** A session can end at any moment and
   everything not written to `CLAUDE.md`, memory, or the repo is gone.
10. **A train stage that is not training is BROKEN, not slow.** Real numbers:
    an epoch over 380k rows is **61 s** (6,183 pos/s cold, 17,017 warm) — the
    trainer writes them to `epoch_diagnostics_*.json` itself. Cycle 1's stage
    took **2,688 s**, i.e. 3% training and 43 minutes re-featurizing positions
    the corpus had already featurized. Never divide a stage's wall clock by its
    rows and call it throughput; read `train_seconds`. Three guards now enforce
    this and all three are tested:
    - `flywheel_loop.assert_training_dominated` FAILS the stage below 20%
      training time and warns below 50% (used by the loop and by
      `train_gate_ab.py`).
    - `trainer.py` REFUSES `--cache-dir` together with `--labels-db`; the
      streaming branch used to win silently and re-featurize.
    - `build_cache_from_labels_db.py` REFUSES to run when stored vectors are the
      wrong length (a silent full recompute) unless `--rebuild-features` says so.
11. **`training/data/engine_stamp.json` rewrites itself on every trainer run**,
    so the "current" engine hash drifts between two consecutive commands. Never
    gate anything durable on it. `check_fingerprint` now only warns about
    `engine_sha256` for `labels-db:` caches — features never touch the engine.
12. **Every stage proves its own work (Rule 0 applied).** Tested guards now in
    `flywheel_loop.py`: generation FAILS if it reports >=100 new prefixes while
    `dag_nodes_total()` did not grow (the Windows .tmp discard, which ran flat
    for four cycles while the log claimed exploration); the gate REFUSES when
    candidate and champion weights are byte-identical (scores ~0.5 and reads as
    "no improvement" instead of "the net never reached the gate").
13. **Real work is gated by `TRAINING_PREP_ONLY`.** It defaults to `1` and every
    pipeline entry point exits 2. The loop passes `TRAINING_PREP_ONLY=0` plus
    `TITANIUM_ENGINE_BIN` in its subprocess env (`flywheel_loop.py:162`); a
    hand-run command must do the same or it dies looking like a code failure.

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

## SUPERSEDED — read the 2026-08-18 block below first

The section immediately below is kept for the target analysis, but its headline
is STALE. Five cycles on 2026-08-18 gated **0.4995 / 0.5095 / 0.5110 / 0.5205 /
0.5040** — mean +6.2 Elo, four of five above even. Training is no longer making
the net worse than its seed. The old gate rejected all five anyway, including a
**+14.3 Elo** net, which is what the ladder fixes. Do not reach for target
engineering (value discount, phase cap) on the strength of the paragraph below;
the phase cap was already measured at 0.4245 and lost.

## STATE AS OF 2026-08-17 01:25 — read this before acting

The flywheel was running and **three cycles all gated BELOW even**
(0.4815 / 0.4695 / 0.4750). Training made the net worse than its own seed
while validation loss improved every epoch. (No longer reproducing — see above.)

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

## PROMOTION IS A LADDER NOW (2026-08-18)

The old rule was `gate_lb95 > 0.5`, which over 1000 games means a **proven +21
Elo in one cycle**, and a candidate that missed it was **deleted** — the next
cycle retrained from the same champion, so no optimisation work ever
accumulated. That is a large part of why three cycles in a row produced nothing.

`training/ladder.py` replaces it:

- **+5 Elo dethrones** (`--promote-elo`). A block that clears +5 but whose lb95
  does not clear even is inside this box's measured ±3.1% noise, so it buys a
  second block and the two are **pooled** (not best-of-two) before the crown.
- **A pool of the 4 best** (`--pool-size`). Trimmed members are RETIRED, never
  deleted — weights and match history stay on disk.
- **A gauntlet**: rung 1 is the champion over `--gate-games`; rungs 2..N are the
  rest of the pool over the cheaper `--rung-games`. Beating any lower rung earns
  a seat but not the crown.
- **Patience** (`--patience`, default 3): a candidate that beats nobody becomes
  the next cycle's **training seed** instead of being thrown away. After N
  failures the seed resets to the champion.
- Ratings are a **Bradley-Terry fit over every match ever recorded**, not an
  incremental Elo. That is what makes a +5 bar safe: a crown won on noise is
  taken straight back when the next block contradicts it, with nothing having to
  notice. `champion.bin` follows the RATING, not the last verdict.
- Gauntlet matches run on a **node budget** (`--gate-nodes`, default 10,000),
  not a clock. 10 ms buys ~2,800 nodes on an idle box and fewer on a busy one,
  so a timed gate measured machine load too. The match must prove the budget
  reached the engine (`fixed_nodes` in status.json) or the stage fails.

Inspect it with `py -3.12 training/ladder.py`. `--promote-lb` no longer exists;
passing it is now an argparse error rather than a silent fallback.

## Things already measured — do not redo

- Quiescence extension cap sweep (4/8/16, swing filter off): all flat,
  0.486-0.509. Search-side tuning is spent; move ordering is saturated too.
- ACE `ace1-fast` is a WORSE evaluator than ours (68.0% vs 75.7% on independent
  positions, encoder verified against the engine). Do not distill it.
- Fixed move time was capped at depth 1 before v19.7.1 — every "10 ms" gate in
  this project's history measured depth 1. Fixing it gated ~+187 Elo.
- 27,890 corpus games recorded wins that never happened (truncated games with an
  outcome attached). Purged; quarantined and restorable.

## CANONICAL DATA PATH — fail closed (2026-08-20)

1. The only live game DAG is `training/data/canonical/games_turso.db`. The only
   live training corpus is `training/data/canonical/labels_turso.db`. Production
   import, label, cache and training commands MUST refuse every other database;
   never silently fall back to `games.db`, `labels.db`, `labels_train_clean.db`,
   an arena sidecar, or a newly invented database.
2. No JSON in the position data path. New positions are canonical 24-byte packed
   records; feature vectors are binary float32 blobs; labels are scalar SQL rows.
   JSON emitted by an engine and parsed by Python is not an acceptable bulk
   import path. Use native Rust extraction and direct SQLite/Turso transactions.
3. Import each accepted game once into the game DAG, then materialize its unique
   positions and labels directly into the live corpus in resumable committed
   batches. Do not maintain a second label lineage or a separate NN-value DB.
4. Every importer must be idempotent, validate source filtering and DAG
   referential integrity before writing, store durable progress in the canonical
   DB, and prove final source-game/position/label/feature counts before success.
5. Cache updates are incremental only. Before resuming, prove
   `positions.bin / (FV_LEN*4) == len(row_position_keys.npy)`; a mismatch is a
   failed partial append and MUST refuse rather than silently rebuild or train.
6. Current recovery state: `claustrophobia_dev` has 16,971 accepted games,
   1,066,927 move rows and 714,261 unique DAG positions; denied-bot rows and
   missing DAG-position references are both zero. `labels_turso.db` already has
   5,053,474 `titanium_champion_search` labels and the same number of pending
   cache keys; do not repeat that relabel pass. The interrupted cache tail was
   repaired on 2026-08-20: `positions.bin` was truncated from 3,704,951 rows to
   its 2,781,409 committed key rows; incremental recovery must resume from there.
   The arena DAG also contained 16,013 disconnected packed positions; the native
   importer quarantines them from training without deleting the source DAG.
