# Handoff — Titanium policy head / champion distillation

Session ended Aug 3 2026. Branch: `feat/policy-head-accumulator` (engine submodule
worktree at `scratchpad/polhead`, based on 95da12f "Remove the CATv5 plane from
evaluation: +78 Elo").

---

## 1. THE ONE THING THAT IS BROKEN

**Wall decode from champion's policy indices into our move codes.**

- Pawns decode correctly: 72.7% top-5 agreement with our engine's chosen move.
- Walls do not: **45% of walls our engine selects are absent from champion's legal
  code list** after `champ_to_code`. Our engine only plays legal moves, so under a
  correct mapping that should be ~0%.
- Walls are ~91% of the move mass, so this poisons the labels.

### Do NOT derive the transform by hand
Three successive hand-derived fixes were each half-right. Sweeping row/col-flip and
H/V-base hypotheses tops out at 14.4% top-5 — no simple transform works.

### The correct fix
`training/external_sources/claustrophobia/repo/src/action.rs` exposes:

```rust
pub fn index_to_move(state: &GameState, idx: usize) -> Option<Move>
// documented round-trip: index_to_move(state, move_to_index(state, m)) == Some(m)
```

Have `claustro_encode_worker` emit `(index, algebraic)` pairs from `index_to_move`
for every legal move in the position. Then the mapping is **read off per position**
instead of inferred. No flips, no frame reasoning, no possibility of a half-right
transform. This is the authority; use it.

The worker already accepts our packed states (`state_from_fields`) and already emits
a `legal` list — extend that to carry algebraic too.

---

## 2. STATE OF THE DATA

| artifact | state |
|---|---|
| `training/data/feature_cache_h64/` | ✅ GOOD. 1,411,376 rows, 0 failed, CAT-free, fv_len 952 |
| `.../row_position_keys.npy` | ✅ regenerated + verified (packed states byte-identical) |
| `training/data/policy_head/policy_targets_v1.npz` | ✅ GOOD. zero.ink labels, 1,401,161 positions |
| `training/data/champion_labels_v1/` | ⚠️ raw champion indices, top-32 TRUNCATED — superseded |
| `training/data/champion_labels_v2/` | ❌ 313k rows, correct pawns, WRONG walls — regenerate after fix |

`build_feature_cache.py` does NOT write `row_position_keys.npy`; regenerate with
`training/tools/policy_head/rebuild_row_keys.py` (replays Pass 1 only, ~10 min, and
verifies every packed state byte-for-byte).

525 positions exist in `teacher_positions` but not the cache — that is the entire
explanation for the relabel's "rejected" count. Benign.

---

## 3. VERIFIED FINDINGS — do not re-derive

### Architecture (all on zero.ink labels, same game-split, real measurements)

| arch | params | MACs/call | val | top1 | mean_rank |
|---|---|---|---|---|---|
| linear (accumulator only) | 8,840 | 8,320 | 2.1084 | 49.0% | 4.16 |
| spatial (1 plane + FC) | 19,856 | 19,336 | 2.0591 | 54.4% | 3.94 |
| conv (champion-shaped) | 22,554 | 52,488 | 1.9775 | 55.0% | 3.37 |
| **hybrid (conv + accumulator)** | 31,394 | 60,808 | **1.9613** | **55.7%** | **3.32** |

- **Spatial information, not width, was the missing ingredient.** Champion's head is
  small (~34k params) but keeps all 81 cells; our accumulator collapses space.
- Encoder width barely matters (ch 2 vs 16 = 3.42 vs 3.37).
- Encoder DEPTH is HARMFUL: 4 blocks at ch=2 collapses to 4.24, worse than no spatial
  features at all — a 2-channel bottleneck compounds information loss per layer.
- Bottleneck `bn=2` is the knee, which is **exactly what the champion uses** —
  arrived at independently by sweep.
- The decoder FC is ~58% of cost and is architecturally required.
- The accumulator adds only ~1.5% once spatial features exist (3.37 → 3.32), versus
  being the whole signal without them.
- **Unmeasured idea:** per-move local gather (read planes at the cells a move touches)
  would replace the FC with O(1)-per-move lookups, ~5x cheaper. May lose global
  context the FC captures. Worth testing.

### Engine

- Policy head fully replaces CAT at ordering AND LMR: **50–50 vs main** (100 games).
  Parity, not a win, so per standing rule it does NOT merge.
- Ordering-only (CAT still doing LMR) was 48–52 (0.480); removing the double-pay
  moved it to 0.500, exactly as predicted.
- Nodes 76,611 vs 88,139 (−13%); startpos nps 747k vs 627k (+19%).
- LMR thresholds are still tuned for CAT's heat distribution, not policy's
  `exp(−gap)` — a likely source of free Elo, untested.

### Champion facts

- Weights are current: GitHub release v1.0.0 (2026-07-12), digest matches manifest.
- 16 input planes; ablation by zeroing each (policy KL):
  SIDE_TO_MOVE 3.94, OWN_PAWN 3.84, OWN_WALLS_LEFT 3.67, OPP_WALLS_LEFT 2.29,
  LEGAL_H 1.77, LEGAL_V 1.31, OWN_PATH 0.87, OWN_DIST 0.74, OWN_DIST_THREAT 0.71,
  OPP_PATH 0.41, OPP_PAWN 0.33, OPP_DIST_THREAT 0.22, OPP_DIST 0.20, H_WALL 0.11,
  V_WALL 0.06, **DIST_DIFF 0.02 (dead weight — their CAT)**.
- OWN-side beats OPP-side in **all five** pairs. Prefer own-side features.
- LEGAL_H/LEGAL_V rank high for them but are FREE for us — we only score the legal
  move list, so legality is structural, not learned.
- Relabel throughput is inference-bound: encode 0.5% / inference 99.5%. Giving them
  Titanium's movegen would save minutes out of ~4h — not worth it.
- Champion policy is PEAKED (top move ~0.8), which defeated three statistical
  validation attempts — every wall reads as near-zero under any mapping.

### Frame conventions (hard-won, verified)

- Our NNUE accumulator is **side-to-move canonical** (turn 1 uses `np_acc1` with
  `NET_MIRC`-mirrored squares). Move codes MUST be mirrored to match, or the head
  sees identical inputs for "north" and "south" — this affected 49.7% of positions
  and is already fixed in `extract_policy_labels.canonical_code`.
  **The engine must apply the same mirror at lookup time.**
  (User note: the Ka engine is weaker than most *for exactly this reason* — this is
  the empirical failure mode, not a theoretical worry.)
- `g.pawn[p]` is a **MOVE ID**, not a cell: `self.pawn[p] = to`. Its row is
  `8 - pawn/9`. This caused a real engine bug in the ordering wiring.
- `encode_into` canonicalises; `legal_moves()` does NOT. Mixing them put the policy
  argmax outside the legal set on 81% of side-1 positions (58.8% overall) while side 0
  looked perfect. Fixed in the worker; after the fix, 99.7% on both sides.

---

## 4. THE CEILING QUESTION — unresolved and important

Champion ranks our engine's chosen move: mean **38.3**, random baseline **26.6**.
Worse than random. **But this is contaminated by the wall bug**, so it is not yet
evidence about champion's value.

Re-run after the wall fix. If champion still ranks our search's move poorly, then its
preferences diverge enough from our search that ordering by it helps less than hoped —
and the whole distillation direction is capped. This is the cheapest way to avoid
pouring effort into a bounded win. **Do it before more architecture tuning.**

The stronger version needs an engine hook: at the ordering site
(`search_impl.rs` ~6031), query a persistent champion process and count nodes to
depth 4–5. Ordering fires at only ~0.068 calls/node, so a depth-5 tree needs ~50–200
champion queries per position (~0.5–2 s) — far too slow to play, fine for counting
nodes. Compare CAT vs distilled head vs champion oracle on identical positions.

---

## 5. ORDER OF WORK

1. **Fix wall decode via `index_to_move`** (section 1). Validate: our engine's chosen
   wall must be present in champion's legal codes ~100% of the time (currently 55%).
2. **Re-run relabel** — `champion_relabel.py` is resumable and already emits value +
   legal-move policy in our codes, full distribution. ~4 h, ~95 pos/s.
   Delete `champion_labels_v2/` first; its walls are wrong.
3. **Re-run the ceiling probe.** If champion's ranking of our engine's move is not
   clearly better than random, STOP and reconsider.
4. **Value retrain FIRST** — `--value-targets` with Muon. The policy head is a probe
   on the value net's hidden layer, so retraining value AFTER policy silently
   invalidates the head.
5. **Policy retrain** on the new accumulator, `--arch hybrid --conv-ch 4 --conv-bn 2`.
6. **Match vs main.** Merge only if it beats main.

### Commands

```bash
# regenerate row keys if the cache is rebuilt
python training/tools/policy_head/rebuild_row_keys.py

# relabel (resumable; skips completed rows)
python -u training/tools/policy_head/champion_relabel.py \
    --out training/data/champion_labels_v2/champion_labels.jsonl

# pack for the policy trainer (container change only; codes are already ours)
python training/tools/policy_head/pack_champion_targets.py

# value targets
python training/tools/policy_head/champion_value_targets.py

# value retrain (NOTE: trainer is gated behind TRAINING_PREP_ONLY)
cd training && TRAINING_PREP_ONLY=0 python -u -m titanium_training.training.trainer \
    --cache-dir <abs>/training/data/feature_cache_h64 \
    --weights <abs>/training/runs/h64_policy/net_weights_h64.bin \
    --value-targets <abs>/training/data/champion_labels_v2/value_targets.npy \
    --out-dir <abs>/training/runs/value_champion \
    --optimizer muon --no-parity --epochs 20

# policy retrain
python training/tools/policy_head/train_policy_head.py \
    --arch hybrid --conv-ch 4 --conv-bn 2 --optimizer muon \
    --targets training/data/policy_head/policy_targets_champion.npz

# match (8 workers, 100 games)
python tools/binary_match/parallel_engine_match.py \
    --engine-a titanium-v17 --engine-b titanium-v17 \
    --engine-bin-a <policy build>/titanium.exe \
    --engine-bin-b <base95 build>/titanium.exe \
    --games 100 --clock-sec 10 --workers 8 \
    --shard-count 8 --shard-offset 0 --shard-span 8 \
    --out-dir <out> --stop-file <stop>
```

Engine builds need `RUSTFLAGS='-C target-cpu=native'` (there is a guard that refuses
suboptimal builds).

---

## 6. STANDING RULES

- Branch must **BEAT MAIN** in a match before merging. Parity is not enough.
- No feature toggles — experiments get a branch.
- Nothing under `training/data/` gets deleted, overwritten, or UPDATE'd without
  asking. New outputs go to new directories.
- Answers short; no walls of text.
- `TRAINING_PREP_ONLY=1` gates the trainer deliberately. Set to 0 per-run only.

## 7. PROCESS LESSON

Three bugs this session shared one shape: a transform that was *derived by reasoning*
rather than *read from the authority*, then validated by a statistic too weak to
discriminate. Champion's policy is peaked enough that agreement/mass tests cannot tell
a correct mapping from a wrong one. Use structural checks — legality, round-trip
identities, byte-identical tensors — never argmax agreement between two strong engines,
which disagree legitimately.
