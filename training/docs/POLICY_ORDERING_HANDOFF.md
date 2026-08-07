# Move-ordering policy — project state and resume notes

**Last updated:** 2026-08-07
**Branch:** `feat/policy-ordering-replaces-cat` — exists in **both** repos
**Read next:** `training/tools/policy_head/ORDERING_TRAINING_NOTES.md` (technical postmortem)

If you are a new session picking this up, read this file top to bottom before
running anything. It is written so you never have to reconstruct context from
the code again.

---

## 1. The goal, stated once

> Titanium's alpha-beta search already orders moves. Capture that ordering,
> train a small policy head to reproduce it from the board alone, and use it
> instead of CAT for move ordering (and later LMR) at cold start.

It is supervised ranking. Not AlphaZero, not MCTS distillation, not a
match-strength experiment.

**Ship rule: nothing merges to main until the policy beats CAT.** The engine
tree is for playing strength only — see §6.

---

## 2. Where things stand

### Repo layout — two separate git repos

| Repo | Path | Branch |
|---|---|---|
| Parent (training lives here) | `Quoridor best AI/` | `feat/policy-ordering-replaces-cat` |
| Engine (own repo) | `Quoridor best AI/engine/` | `feat/policy-ordering-replaces-cat` |

`engine/` is **not** a subdirectory of the parent repo — it is a submodule
with its own history. Always check `git -C engine branch --show-current`
before editing engine code.

### Commits on the branch

```
engine  9a1c799  feat(policy): ordering-policy capture + inference, moved off main
parent  d31cd95e feat(policy): preserve the move-ordering training toolchain
parent  ec76101b fix(policy): the "CAT baseline" was the label prior, not CAT
```

Engine `main` is clean and untouched. Engine working tree is clean.

The parent still has ~49 modified files from earlier sessions (claustro
teacher, ka teacher, `binary_match`, research READMEs). They are unrelated to
ordering policy and were deliberately left uncommitted — do not fold them into
policy commits.

---

## 3. The finding that invalidates every run so far

**There is no CAT baseline. There never was one.**

The number that drove all the work — "CAT baseline 81.2% / 85.4%, the bar to
beat" — was this line in `train_order_policy.py`:

```python
cat_top1 = float((val["target"] == 0).mean())   # mislabelled "CAT baseline"
```

`target` is `best_idx`, so this is the **majority-class rate of the label**:
how often the engine's *full* ordering pipeline — TT move (scored 2e9),
killers, countermove, history, **and** CAT — already had the best move first.
No CAT code runs in the trainer. `build_dataset.py` prints the identical
statistic honestly as `best_idx top1`.

**It is also unreachable by construction.** The net emits one score per action
(209 outputs); slot ordering is applied *afterwards* by
`logits.gather(1, top)`. The net never observes which action sits in slot 0,
so "always answer slot 0" — the predictor that scores 85.4% — is outside its
hypothesis space. The `--min-val-acc 0.80` gate therefore failed every run
regardless of quality.

### What this voids

- **"FC256 and FC512 both plateau at ~65%, so the architecture is the
  bottleneck."** Unfounded. They converge to the same place because that is
  roughly where *board-only information* runs out, not where the architecture
  does. Width was already ruled out (2× params bought 0.6 points); depth was
  the wrong next experiment.
- **All three run results.** None of the runs finished — there is no
  `metrics.json` in any run directory, meaning all were killed by hand, not
  stopped by `--patience`. "Plateaued at epoch 49" is a human reading a curve.

### What survives

65% top-1 with `mean_rank_distance` 0.63 — ranking the search-best move first
among ≤16 candidates, from the board alone — is a genuinely decent result. It
was simply never compared against anything meaningful.

### Fixes already applied (commit `ec76101b`)

- `cat_top1` → `label_prior_top1` everywhere; printout relabelled
- `metrics.json`: `cat_baseline_top1 = None`, `beats_cat = None` (undecidable)
- `--min-val-acc` default `0.80` → `0.0`

---

## 4. The plan, in order

Do these in sequence. Step 2 before step 1 produces another number with
nothing valid to compare it against.

### Step 1 — Measure CAT for real  ← START HERE

#### 1a. WHEN does CAT order moves? (answered from source, 2026-08-07)

Read `order_moves_prior` in `search_impl.rs:5744`. CAT's heat affects a move's
ordering score only when **all** of these hold:

1. the move is a **wall** move — pawn moves never reach CAT, they score
   `1_000_000 - dist_to_goal*1000 + history`;
2. it is not the TT move, not `killers[0]`, not the countermove, not
   `killers[1]` (those are hard-scored 2e9 / 900K / 870K / 850K);
3. no conv policy net is active (`policy_available` false);
4. `no_cat` is false;
5. **`history == 0`** — `move_hist + cont_hist/2` takes priority; CAT only
   fills in for walls the search has not scored yet;
6. `cat_prior` is `Some`, and
7. the heat clears a floor: `heat * 10 > max_heat` (else the move scores 0).

And `cat_prior` is built at **exactly one call site** — `ab()`, gated on
`cat_lmr_active = !no_cat && depth >= 2 && n > 0` (`search_impl.rs:6338`).
Every other `order_moves(...)` caller passes `None`. So CAT is not computed at
depth 0/1 at all.

**Conclusion: CAT is a last-resort tiebreaker for unseen wall moves at
depth>=2 nodes.** It is not "the move orderer". Its second job is LMR, where
`attention_ratio = cat_heat / max_wall_impact` (`search_impl.rs:6468`) drives
reduction decisions.

Note also that CAT's **eval** features (`ws[18]`/`ws[19]`) are already
disabled — hardcoded 0. The comment at `search_impl.rs:5397` records that
computing them per leaf was ~2/3 of total search time, so they were decoupled.
Any "CAT is 47% of search time" figure predates that and should not be reused
without re-measuring.

#### Why this matters more than the baseline bug

The policy was trained to predict top-1 of the **entire** ordered list — a
list dominated by TT moves and pawn-progress scores, which CAT never touches.
CAT's actual job is "rank the walls history hasn't seen yet." The two were
never measuring the same task, in either direction. Replacing CAT does not
require predicting `best_idx` over all moves; it requires beating CAT **on
CAT-eligible wall moves**.

#### 1b. HOW precise is CAT there? (not yet measured)

The right number is conditional: among nodes where CAT is eligible, and where
the search-best move is one of the walls CAT scores, how often does CAT rank
it first?

This needs no recapture. CAT heat is a pure function of the board, and the
corpus already stores the packed state plus the ordered candidate list
(`order_log.rs:111-127` — packed, turn, depth, ply, node_type, best_action,
best_idx, n_legal, visits, score_cp, top_actions[16]). Recompute CAT offline
over the stored candidates.

Proposed: an engine subcommand `cat-order-eval` modelled on the existing
`encode-features` (see `rust_encode.py` for the file-in/file-out protocol),
emitting per row: CAT heat per candidate, `max_heat`, and an eligibility flag
per candidate. Then all the conditional statistics are computable in Python
without touching the engine again.

Every captured row qualifies on depth: the dataset filter is `--min-depth 4`
and `cat_lmr_active` needs only `depth >= 2`.

#### 1c. Built: `cat-order-eval` + `measure_cat_ordering.py`

- `engine/src/main.rs` — `titanium cat-order-eval --input F --output F`
- `training/tools/policy_head/measure_cat_ordering.py` — the analysis

**Two bugs found in the first version of this measurement. Do not reintroduce
them.**

**Bug A — CAT scored on an EMPTY board.** The first version built the board
with `TiBridge::from_game(&g)`. That function replays `g.hist_m`, and
`titanium_game_from_packed` sets `hist_len = 0` (`packed_state.rs`), so it
returns `Board::new()` — the empty starting board — for every single row. It
fails silently: no error, plausible-looking numbers. A 24-byte packed state
cannot carry a move history. Build the board from the decoded fields instead,
the same way `parse_packed_board` does (`main.rs:1320`).

The invalid run this produced reported "CAT vs walls top1 12.0%" against a
7.6% random baseline. **That number is void.** It is recorded here only so
nobody cites it.

**Bug B — canonical actions are not move ids.** `top_actions` stores the
output of `order_log::canonical_action_index`, which rotates the board 180°
when `engine_turn == 1`. Move ids and canonical actions share the 0..208
layout, so passing one as the other type-checks and runs — it just silently
scores the wrong move on half the corpus. `action_to_move_id(a, turn)` in
`main.rs` is the inverse; the input record carries `engine_turn` for it.

#### 1d. STILL REQUIRED before trusting any number: a differential test

The board built from decoded fields uses the **dataset** frame
(`player0_cell -> pawns[0]`), while in live search `TiBridge` builds the board
by replaying **engine** move ids through `move_id_to_board`, which applies a
row flip. These two must be verified equivalent — reasoning about it is not
enough, and a frame mismatch would again fail silently with plausible numbers.

The test: dump `(packed, engine_turn, candidates, heats)` from a live search
via `order_log`, run `cat-order-eval` over the same packed states, and assert
the heats match exactly. Until that passes, treat any output of
`measure_cat_ordering.py` as unverified.

Cheap partial check available immediately: the `wall_mask` returned by the
engine must agree with `(81 <= action <= 208)` computed in Python. That
validates the action decode (bug B) but says nothing about the board frame.
It is wired into `measure_cat_ordering.py` and currently PASSES on all slots.

#### 1e. First result (200,000 val rows, self-check passing, frame test pending)

```
corpus shape
  mean candidates / row          11.56
  mean wall candidates / row      8.76
  best move is a WALL            16.4%
  best move is a PAWN            83.6%   <- CAT never scores these

how often CAT gets to speak
  walls clearing heat*10>max      6.59 per row
  best move clears the floor     75.9%

CAT ordering precision
  CAT vs ALL candidates          top1 27.8%   rank_dist 1.831   (pessimistic)
  CAT vs WALLS, wall-best rows   top1 15.5%   rank_dist 2.103   (n=32,895)  <- THE BAR
  ... of which clear the floor   top1 18.1%   rank_dist 1.924   (n=28,046)
  random-wall baseline           top1  7.6%

for reference, NOT a baseline
  label prior (best_idx == 0)    85.3%
```

**CAT ranks the best wall first 15.5% of the time, against 7.6% for random.**
It is roughly 2x random — real signal, but weak. That is the bar, and it is
far lower than the 85% the project spent months chasing.

Two further consequences:

- **83.6% of nodes have a pawn best move**, which CAT never scores. Any policy
  that replaces CAT only needs to be good on the 16.4% wall-best slice; pawn
  ordering is already handled by distance-to-goal + history.
- The buggy empty-board version of this run reported 12.0% / 7.6%. The
  corrected numbers moved materially (15.5% / 18.1%), which is itself evidence
  the fix mattered. Do not compare against the old figures.

Raw output: `training/docs/cat_ordering_measurement.json`.

### Step 2 — Give the net the route, not just the field

`policy_encoding.py` plane layout:

```
0-1    own / opp pawn
2-3    h-walls / v-walls
4-5    own / opp wall count (broadcast)
6      constant 1.0                     <- 81 dead features, bias covers it
7-8    own / opp BFS distance field
9-10   ZERO — "intentionally left blank"
11-12  legal h / v wall slots
13     scalar (d_opp - d_own) broadcast to 81 cells
```

The net gets the distance **field** but never the **shortest path**. The
search-best move is nearly always a pawn step along own shortest path, or a
wall on the opponent's shortest path. To recover either from planes 7/8 the
net must compare each cell against its neighbours — i.e. reconstruct board
adjacency. A flat 2-layer FC over 1134 inputs has no locality prior and must
learn all 81 adjacencies independently from data. That is a much better
explanation for the 65% ceiling than "needs a third layer."

Why it is cheap:

- **Zero extra MACs.** Planes 9/10 are already in the 1134 and already
  multiplied by W1. They just carry zeros today.
- **Near-free to compute.** A shortest path falls out of an already-finished
  distance field by descent — step to any neighbour with `d-1`, ~8–16 steps.
  No second flood. Planes 7/8 already pay for that flood.
- **Cheaper than CAT**, which does board-wide corridor-heat interpolation
  (~47% of search time).
- **Already implemented.** Reuse movegen's existing witness paths:
  `archive/route-witness-fused` ("one Lee-wave pass gives distance + path +
  edge filter"), `perf/route-witness-wire`, `perf/straight-line-witness`.

Also worth reclaiming: plane 6 is constant `1.0` (the bias already covers it)
and plane 13 broadcasts one scalar across 81 cells. Counting 9/10, ~21% of the
input dimension carries no per-cell information.

### Step 3 — Retrain and compare against the real number

FC256, route planes filled, judged against CAT's measured top-1.

### Step 4 — Wire in and benchmark inference

Only if step 3 wins. Open items:

- `mod.rs` loads **POLO (2-layer) only**. The POL3 3-layer format is defined
  in Python but has no Rust loader. If a 3-layer net ever wins, that must be
  written.
- `score_all` uses naive scalar loops, no SIMD. FC256 is 345K MACs/forward.
  Benchmark real Rust inference against CAT's ~47% share before believing any
  estimate.

---

## 5. Key files

| File | Purpose |
|---|---|
| `training/tools/policy_head/train_order_policy.py` | The live trainer (FC, cached features, CE+DCG loss, POLO/POL3 export) |
| `training/tools/policy_head/ORDERING_TRAINING_NOTES.md` | Technical postmortem, bug list, non-negotiables |
| `training/tools/policy_head/build_dataset.py` | Turso → packed-state corpus, `best_idx` labels |
| `training/tools/policy_head/policy_encoding.py` | The 14-plane encoder (Python reference) |
| `training/tools/policy_head/rust_encode.py` | Bridge to engine `encode-features` (fast path) |
| `training/tools/policy_head/training_coordinator.py` | Run harness + dashboard on :8080 |
| `engine/src/titanium/policy/order_log.rs` | Alpha-beta ordering capture |
| `engine/src/titanium/policy/mod.rs` | Rust `SpatialPolicyNet` (POLO loader) |
| `engine/src/titanium/policy/conv_policy.rs` | **Dead.** Conv head, 20–58× slower on CPU, zero gain |
| `training/runs/policy_order_fc256_cached/feat_cache/` | Reusable f16 feature cache, 8.4 GB, 3.7M positions |

There are **five** trainers in `policy_head/` (`train_conv_policy`,
`train_nnue_dist_fields`, `train_order_policy`, `train_policy_head`,
`train_spatial_policy`). Only `train_order_policy.py` is live. Do not
resurrect the others by accident.

---

## 6. Rules learned the hard way

1. **The engine tree is for strength only.** Training scaffolding, log dumps,
   and handoff docs go in `training/`. Engine changes for in-progress
   experiments never sit on engine `main` — use a feature branch.
2. **Nothing ships until it beats the incumbent.** The policy does not replace
   CAT until it out-scores CAT on a measured number.
3. **A baseline you did not compute is not a baseline.** If a number is
   printed as "X baseline", find the code that computes X. This whole detour
   came from a variable rename.
4. **Commit early.** The entire toolchain sat untracked in a repo with 61
   untracked paths — one `git clean -fd` from deletion.
5. **Data lives in Turso only** (`training/data/canonical/labels_turso.db`,
   table `titanium_order_games_fresh_1s`). No JSON/JSONL/NPZ corpora.
6. Zero-wall tablebase positions stay excluded (logger and dataset builder).
7. Checkpoint selection is by ordering quality (top-1, then log rank
   distance), never by last epoch.

---

## 7. Environment gotchas

```bash
# Engine build — build.rs HARD-FAILS without BMI2/PEXT. This is deliberate.
RUSTFLAGS='-C target-cpu=native' cargo check --lib --bins
```

- `cargo check --all-targets` **fails**: `benches/` and `examples/` carry stale
  `titanium::path` and `pbff_*_wall_legal` references from the namespace
  rename. Pre-existing rot, unrelated to policy. Use `--lib --bins`.
- `engine/dtm/` is a **worktree checkout** of `perf/cert-dtm-score`, now
  gitignored. Never commit it.
- Machine has 16 GB RAM. The feature cache is 8.4 GB memory-mapped; watch free
  memory before starting a run.
- `training/runs/` is gitignored — checkpoints and caches never get committed.

### Resume training (only after step 1 above)

```powershell
python training/tools/policy_head/training_coordinator.py --port 8080 -- `
  --turso-db training/data/canonical/labels_turso.db `
  --turso-table titanium_order_games_fresh_1s `
  --min-depth 4 --epochs 60 --batch 8192 --super-chunk 262144 `
  --hidden 256 --patience 10 --lr 0.05 --tail-weight 0.3 `
  --torch-threads 8 --out-dir training/runs/policy_order_fc256_route
```

### Check progress

```bash
python -c "import json;h=json.load(open('training/runs/<run>/history.json'));[print('ep',e['epoch'],'top1',round(e['val_acc']*100,2)) for e in h]"
```

---

## 8. Known remaining mess (not yet cleaned — scope was left to the user)

1. ~49 modified files in the parent from earlier sessions, unrelated to
   ordering policy.
2. Five competing trainers in `policy_head/` (23 `.py` files total).
3. `conv_policy.rs` is dead but wired into `search_impl` at ~10 sites plus
   `wasm.rs` and `uci/session.rs`. Committed deliberately so its removal is
   one revertible commit.
4. `benches/` and `examples/` do not compile (see §7).
5. Disk: `engine/target` 20 GB, feature cache 8.4 GB, 8 stale
   `policy_order_*` run directories.

#### 1f. The "unordered tail" is real but nearly worthless (measured)

Idea: at a COLD node the TT is empty and killers/countermove/history are
silent, so every wall below CAT's floor scores exactly 0 — a block of ties
broken by movegen order. That regime has NO ordering signal at all, so a
policy could own it outright without competing with search-proven heuristics.
It is also the natural place to apply the converge/split principle, which
failed as a pawn tie-break precisely because it competed with signals that
already work.

Measured, 200,000 val rows:

```
mean candidates / row        11.56
mean UNORDERED (score 0)      2.18   (18.8% of the move list)
rows with a non-empty tail   52.0%
BEST MOVE IS IN THE TAIL      2.4%   <- the entire opportunity
  of wall-best rows only     14.7%   (n=32,895)
random pick within tail      26.9%
```

**Verdict: do not build it.** The tail exists — 2.18 moves on half of all
nodes — but the best move lands there only **2.4%** of the time, and random
order inside the tail already gets it first 26.9% of the time. A *perfect*
tail policy would therefore improve first-move accuracy on roughly
2.4% x (1 - 0.269) ~= **1.75% of nodes**. That is not worth a network, an
inference budget, and a blob format.

The tail is where the junk moves are. That is why nothing scores them.

CORRECTION: an earlier note cited "the best move fails the floor 24.1% of the
time" as evidence the tail was large. That figure is computed over ALL rows,
including the 83.6% whose best move is a PAWN, for which the CAT floor is
irrelevant. The correct conditional numbers are the 2.4% / 14.7% above.

Where the value actually is, by the same measurements: **wall ordering**.
16.4% of nodes have a wall best move, and CAT ranks it first only 15.5% of the
time against a 7.6% random baseline. That is a large, well-populated regime
with a weak incumbent — unlike the tail, which is a small regime with a
near-random ceiling.

