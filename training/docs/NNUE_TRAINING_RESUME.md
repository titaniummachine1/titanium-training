# NNUE training — how to resume this run

**Started:** 2026-08-08 (overnight)
**Read first:** `ARENA_STRENGTH_FINDINGS.md` (v19 is +115 Elo over v18 — do not undo it)

---

## What is running

```
python training/overnight_loop.py --max-cycles 1 --eval-games 6 --data-games 6 \
    --data-games-large 6 --time 0.3 --threads 6
```

This is a **smoke test**, not the real run — tiny game counts to prove the
pipeline end-to-end before committing a night to it. It is currently blocked
on a feature-cache rebuild (see below).

Live progress: `training/data/overnight_logs/loop.log`

```bash
tail -f "training/data/overnight_logs/loop.log"
```

The 8080 dashboard (`tools/policy_head/training_coordinator.py`) is for the
POLICY head and does NOT show this run. Different system, log file only.

---

## Blocker found on first cycle

```
TRAIN FAILED rc=1
Feature cache missing/stale (fv_len mismatch: cache=628 current=952)
  — building from teacher dataset...
```

The cached feature vectors are 628 wide; the current model wants 952. The loop
handles this automatically by re-running `build_feature_cache.py --force`, but
on this corpus that is a long job. **Nothing can train until it finishes.**

---

## Deliberate setup choices (do not silently change)

1. **`net_weights_best.bin` was seeded from the LIVE v19 net**, not from frozen:
   ```
   cp engine/src/weights/net_weights.bin training/runs/value_oracle/net_weights_best.bin
   ```
   `overnight_loop.py --from-frozen` reverts live+best to
   `net_weights_frozen.bin`, which would DISCARD v19's net and restart from an
   older lineage — throwing away a measured +115 Elo. **Do not pass
   `--from-frozen` on this run.**

2. **The net must stay CAT-free.** v19's gain comes from NOT computing
   `ws[16]`-`ws[19]`. Retraining with those features present would reintroduce
   the ~2/3-of-search-time cost and undo the gain. The retrain targets the
   eval as actually served (four inputs absent).

3. **Defaults are far too heavy for one night.** Stock settings are 512 eval +
   512 data games at 4s/move — roughly 37 hours of engine time per cycle. Size
   any real run at ~1s/move and check the arithmetic first.

---

## Architecture questions still open (measure, do not guess)

Current NNUE:

```
WSKIP_LEN   = 20 scalars      <- ws[16..19] are DEAD, 4 reclaimable slots
W1C         = 9 buckets x 128 features x h
PO, PX      = 81 x h  (two cell planes)
field planes= 81 x FIELD_PLANE_COUNT  (per-cell scalar readout)
NET_H       = 32              <- hidden width, likely under-capacity
```

Planned sweep once the cache is rebuilt: `h` in {32, 64, 128}, buckets in
{9, alternatives}. Let validation loss decide, then SPRT >= 400 games.

### Missing inputs vs Claustrophobia (source: `barrier-race/CLAUSTROPHOBIA_INPUTS.md`)

That 16-plane spec (external net by "plasma") is the strongest known input
design in this ecosystem. We match planes 0-8 and 11-13 but lack:

- **planes 9-10: shortest-path masks** — cells lying on >=1 shortest path.
  Our policy encoder has these slots literally commented "intentionally left
  zero". Same quantity measured this session at a 2.2x monotonic signal.
- **planes 14-15: wall-impact threat fields** — each player's distance field
  UNDER the opponent's single most-delaying legal wall. No analogue at all.
  *"J_a says WHICH walls delay; 14-15 give the distance field UNDER the worst
  wall — the consequence field."*

The spec names NNUE-feasible distillates (full fields are conv-natural but
expensive to update incrementally):
per-cell on-shortest-path BITS as sparse features; bucketed distance-at-pawn;
threat-field DELTAS at the pawn cells only.

**Sequencing: A then B.** (A) train current architecture on the full corpus
for a clean baseline; (B) add the missing inputs as a measured delta. Doing
both at once repeats this session's stacked-attribution mistake.

---

## Corpus

```
training/data/canonical/games_turso.db
  games      73,065      (outcome_p0 gives the WDL label)
  positions  1,145,264
  game_moves 2,818,036
```

16x the 68,963 positions used by the last training run, which also froze every
weight and trained only 243 distance-field parameters — hence "almost
untrained" is accurate.

---

## Gate before anything ships

v19 is the measured baseline at +115 Elo over v18. Any new net must clear an
SPRT of **>= 400 games** against current main before deployment. A 100-game
match is not a gate — this session had one read +56 Elo on a candidate that
scored -14 over 390 games.
