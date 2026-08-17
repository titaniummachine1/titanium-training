# Research handoff — how the three reference projects train their nets

**Opened:** 2026-08-17 · **Status:** RESEARCH CLOSED 2026-08-17 — findings in
`training_methods/`; what remains is implementation, in the order in Part 3.

> **Read the findings before this plan.** `research/training_methods/` now holds
> the source-backed results (`RESEARCH_FINDINGS_2026-08-17.md`,
> `claustrophobia.md`, `stockfish_nnue.md`, `ka_sugiyama.md`). Where they
> disagree with this document, **they win** — this is the plan, they are the
> evidence. Two corrections are already folded in below (C2, C2b). Three
> results that supersede parts of this plan:
> - Claustrophobia's discount is confirmed as
>   `target = winner_sign * gamma^(total_plies - 1 - sample_ply)`, gamma 0.99.
> - Their target **histogram cannot be recovered** — the release ships
>   `champion.pt` but no replay corpus, so question A2 below is unanswerable.
>   Prove the formula, do not claim their distribution.
> - The discount is **blocked on schema**: labels aggregate by `pos_key` and
>   drop `(game_id, ply, terminal_length)`. Discount per game observation
>   BEFORE aggregation; never derive the exponent from cache row order.

**Question this exists to answer:** our net trains to better validation loss and
better AUC on held-out positions, and then *loses* the strength gate. Three
projects solved value-target design before us. What did they do that we don't?

---

## TL;DR

Read this first, then Part 0.

1. **The likely answer is already sitting on this disk.** Claustrophobia's
   production config sets `selfplay.value_discount = 0.99` — a decisive game's
   value target decays by `gamma^(plies-to-end)`, so a win in 20 plies outvalues
   a win in 80. That is a *direct* fix for our measured "89.5% of targets are
   hard 0.0/1.0" and it is **not** the walls-in-hand cap we already tried and
   that failed (0.4245). Different axis: distance-to-end, not phase.
2. **Stockfish's equivalent is `lambda`** — it never trains on pure game results;
   it blends search eval with outcome and works in WDL space. We train on a
   50/50 mixture of outcomes and self-opinion with no blend parameter at all.
3. **We do not need to scrape anything for Track A.** The Claustrophobia repo is
   cloned locally (MIT, commit `285e78d`) at
   `training/external_sources/claustrophobia/repo`. Track A is a *reading* task.
4. **One identity question blocks Track B:** we call the same thing "KA", "Ace",
   and "Sugiyama" in different files, and they may be two or three different
   engines. Settle that before spending a day on the wrong one.

Research order: **A → C → B.** A is cheap and probably decisive; C is the
deepest well; B is the least likely to change what we do next.

---

## Part 0 — Where the training actually stands (2026-08-17 20:45)

Read this so you don't misdiagnose a stale number.

| Fact | Value | Source |
|---|---|---|
| Branch | `net/pre-retrain-inputs` (h=64, int16, 121-row walls-in-hand embedding) | — |
| Last three real gates | **0.4815 / 0.4695 / 0.4750** — all below even | `flywheel_metrics.db` |
| Gate noise floor | ±3.1% @ 1000 games; null control passed at 0.521 | `flywheel-gate-null-control-passes` |
| Currently running | **generate-only**, cycles 1–4, no gate columns populated | `cycle_metrics` |
| `BEATS_MAIN.txt` | absent — branch has never beaten main | — |
| Corpus | 4.21M positions, 1.87M cache rows | `data-is-not-the-blocker-2026-08-17` |
| DAG widening | **fixed and working**: cycle 1 added 38,912 new prefixes, ply7 638 | `cycle_metrics` |

Two things worth noticing before you trust the loop:

- **DAG widening regressed after cycle 1.** Cycle 1 (08:40) produced 38,912 new
  prefixes and pushed ply7 from 455 → 638. Cycles 2, 3 and 4 produced ~505
  prefixes each and ply7 stayed pinned at 455. Either the tree genuinely
  saturated in one cycle, or the Windows `.tmp` discard is back for the
  *incremental* path. **Check this before generating more data** — four flat
  cycles is exactly the failure mode that ran undetected before.
- The current run is generate-only, so nothing in it can confirm or refute a
  training change. Data volume is already ruled out as the blocker
  (`bigger-corpus-does-not-fix-the-gate`: 3.4× the rows, still 0.4855).

**Bottom line: data is not the problem, search is saturated, the objective is
the problem.** That is what this research is for.

---

## Track A — Claustrophobia (Plaaasma/Claustrophobia)

**Priority: HIGHEST. Effort: ~half a day. Everything is local.**

### What it is

An AlphaZero-style Quoridor engine — Rust self-play + PyTorch training.
MIT licensed. Public training telemetry on Weights & Biases under
`lmedley092/quoridor-az` ("Claustrophobia Test Run", Liam Medley, last updated
2026-08-07). We hold `champion.pt`, a TorchScript 20×256 QuoridorNet (~25.5M
params, hash-verified against the release).

| Asset | Path |
|---|---|
| Source clone | `training/external_sources/claustrophobia/repo` |
| Second copy | `reference/Claustrophobia` (check whether these diverge) |
| Provenance + hashes | `training/external_sources/claustrophobia/source_manifest.json` |
| Saved W&B report | `research/claustrophobixc trraining.txt` (raw HTML dump) |
| Training configs | `repo/configs/production.kv`, `production2.kv`, `production8.kv` |
| Training loop | `repo/src/bin/train_loop.rs`, `selfplay.rs`, `train.rs`, `sprt.rs` |
| Net + MCTS | `repo/python/quoridor_az/{network,mcts,inference}.py` |

The configs are **heavily commented with the reasoning for each value**,
including which settings were adopted after an audit and which were reverted.
This is the single richest document in the whole reference set. Read
`production.kv` top to bottom before anything else.

### What the configs already tell us (extracted, not yet acted on)

Value-target design — **this is the money**:

- `selfplay.value_discount = 0.99` — decisive value targets decay
  `gamma^(plies-to-end)`. Their stated rationale: the value head learns to
  *convert* won positions instead of shuffling, "the classic AZ blind spot".
- `selfplay.resign_threshold = -0.8` with `resign_playout_fraction = 0.1` —
  hopeless games are abandoned, but 10% are played out so the false-resign rate
  stays *measurable in the data*. That is a Rule-0 guard, in their config.
- `selfplay.race_shortcut = true` — once walls are gone the game is a decided
  foot race, so play the shortest path with a one-hot policy target rather than
  searching. Free perfect supervision on exactly the endgame band where our
  targets are most saturated.
- `move_cap = 100`, raised from 60 because at 60 "~19% of games" hit the cap and
  got proxy values — they *measured* truncation-induced label noise. We purged
  27,890 fabricated wins for a related reason; they engineered around it.

Optimization — we differ on every line:

- `train.lr = 0.0003` with the comment that a full-peak cosine restart on a
  **resumed** champion "demonstrably wrecked the net (0.146 eval win-rate
  post-resume)"; fresh runs use `1e-3`. **We resume the champion every cycle and
  run a flat LR** (`--schedule` defaults to flat and the loop never passes it).
- `train.schedule = cosine:total=128000,min_lr=0.00005,warmup=500`
- `buffer_capacity = 150000` with W&B tracking `buffer/evicted` and
  `buffer/occupancy` — a bounded replay buffer with eviction. We train on an
  ever-growing corpus with no recency weighting.
- `train.mirror_prob = 0.5`, `grad_clip_norm = 2.0`, `weight_decay = 1e-4`.

Gating — they hit our exact bug and wrote the fix in a comment:

- `eval.n_games = 100`, `gating.win_threshold = 0.55`. The comment: at 24 games
  the old gate "promoted an EQUAL challenger ~27% of the time (SE ~0.10)"; at
  100 games a 50-Elo-worse challenger passes <1%. **Eval sims are set equal to
  self-play sims deliberately** — same search regime as data generation.
- `eval_every = 6`.

Search / data efficiency (`production2`/`production8`, the later reworks):

- `selfplay.dirichlet_alpha = 0.15`, scaled by branching factor (~131 legal
  moves at the Quoridor start vs chess's ~35 → 0.3). They explicitly call 0.3
  "chess-scale and over-noised".
- KataGo **playout-cap randomization**: 25% of moves get a full 800-sim noisy
  search and produce a training sample; the rest run 128-sim cheap noiseless
  searches that only steer the game. ~2.5–3× games/s at equal target quality.
- **Gumbel** sequential-halving roots: "full-move budget drops 800 → 256 at equal
  learning signal".
- KataGo forced playouts + policy-target pruning; Lc0 FPU reduction; Lc0 tree
  reuse (`~1.5–2× effective sims per move for free`).

### Questions Track A must answer

1. **Exactly how is `value_discount` applied** in `selfplay.rs`/`train.rs` — to
   both sides, to draws, before or after the WDL/tanh squash? Write the formula
   down, with the file:line.
2. What is the **resulting target histogram**? Ours is 89.5% at hard 0/1. Load
   `champion.pt` or replay their self-play and measure theirs. **This is the
   single comparison that matters** — if their distribution is materially softer,
   the discount is our fix.
3. Does `race_shortcut` **exclude** those positions from value training, or
   include them with a one-hot policy and a computed value? Ours has no such
   concept and the endgame is where our targets saturate hardest.
4. What does `buffer/evicted` do to the training mix — pure FIFO, or reservoir?
5. `production.kv` vs `production2.kv` vs `production8.kv`: what did the
   **post-audit** diff change, and does any comment record a *negative* result?
   Their negative results are worth more than their positive ones.
6. Is `reference/Claustrophobia` the same commit as
   `training/external_sources/claustrophobia/repo`? If not, why do we hold two.

### Deliverable A

`research/training_methods/claustrophobia.md` — a table of every training-
relevant setting, its value, their stated reason, **our current equivalent**, and
a verdict of `adopt` / `reject` / `test`. Plus the target-histogram comparison
as a number.

---

## Track B — KA / Ace / "Sugiyama"

**Priority: LOW-MEDIUM. Blocked on an identity question. Effort: ~2h to unblock.**

### Settle this first

We use three names and it is not established that they are one engine:

- **`Sugiyama`** — a *bot on the arena ladder* at `quoridor-arena.sparky.qzz.io`,
  **1425 Elo**, the strongest player there (Titanium v18 = 1207, v19 = 1149).
  Source: `progress.txt` §arena, 96 verified games in
  `training/runs/arena_games2.db`.
- **`KA` / `Ace`** — a browser engine we extracted from `reference/ace.html`,
  with an **epoch-15000** network, ONNX-exported and run through native ONNX
  Runtime as an offline labeller (`training/tools/ka_teacher/`, labels written
  under source `ka_nn`). Weights and JS in `reference/ka_weights_export/`.
- Claustrophobia **also ships a `ka/` directory** (`repo/ka/ka_server.py`,
  `export_ka_onnx.py`, `ladder.py`) — so a third project independently treats KA
  as a reference opponent. That is a strong hint KA is the shared public
  baseline, and worth reading for how *they* wire it up.

**Answer before proceeding:** is the arena's "Sugiyama" the same program as
`ace.html`'s KA net? Check `reference/ka_weights_export/ace_runtime_manifest.json`
and the arena bot's about/source page. If they are different engines, the 1425
Elo number does **not** transfer to KA, and our teacher-quality reasoning built
on it needs revisiting.

### Why this is lower priority

We have already measured the KA/ACE family twice and it went badly both times:

- `ace-distilled-net-evaluates-better` — **superseded/NEGATIVE.** Remeasured with
  a verified encoder: ACE `ace1-fast` scores **68.0%** vs our **75.7%** on
  independent positions. **Do not distill it.**
- `ace-full-v3-two-nets` — its encoder costs 128 path floods per position.
  Teacher-only, never a live eval.
- `claustro-nn-labels-are-not-a-teacher` — a raw AZ value head is ~1 rollout;
  Titanium search is worth dozens, so training on it *drifts* the model.
- `zero-ink-is-the-strongest-teacher` — quoridor-zero.ink is ~300 Elo above us
  and is the teacher that actually earns its place.

So Track B's value is **not** "get a better teacher". It is:

1. Settle the identity question above (cheap, and it corrects our records).
2. If Sugiyama ≠ KA and Sugiyama really is 1425: **it is the strongest thing on
   the ladder and we have only 96 of its games.** Scaling that specific source
   is a data question worth costing out.
3. Read how Claustrophobia's `ka/ladder.py` runs KA as a *gate opponent* — an
   external, non-self-referential strength check. Our gate is candidate-vs-
   champion, which cannot detect the whole net drifting in one direction.

### Deliverable B

`research/training_methods/ka_sugiyama.md` — the identity question answered with
evidence, and a one-paragraph verdict on whether more Sugiyama games are worth
collecting. **No distillation work without a new measurement** overturning the
68.0%/75.7% result.

---

## Track C — Stockfish NNUE training

**Priority: HIGH. Effort: 1–2 days. This is the deepest well and the one whose
mistakes are best documented.**

Stockfish is the only one of the three that has run this loop for years with
public post-mortems. Everything below is **a hypothesis to verify against
source**, not established fact — some of it is from general knowledge and may be
out of date. Verify each against `official-stockfish/nnue-pytorch` (docs +
trainer), the Stockfish repo, and the fishtest/discord development history.

### C1 — The target blend (`lambda`). Verify first; likeliest transferable win.

Stockfish does **not** train the value head on pure game outcomes. It interpolates
between the search evaluation and the game result, controlled by `lambda`
(commonly ~0.7–1.0, sometimes scheduled across training). Our labels are already
52.8% engine/AZ evals and 47.2% outcomes
(`training-labels-are-half-self-opinion`) — but **mixed as separate rows, not
blended per position, with no parameter and no schedule.** Two positions from the
same game can carry contradictory targets; we measured 20% of repeated positions
contradicting.

**Verify:** the exact formula, the default value, whether it is scheduled, and
whether outcome-only (`lambda=0`) was ever tested and rejected.

### C2 — WDL space and the loss function

> **CORRECTED 2026-08-17.** An earlier draft of this section claimed we train
> with MSE. **We do not.** `trainer.py:761` `wdl_loss` is
> `binary_cross_entropy(sigmoid(eval_cp / scale), target)` — we are already in
> WDL space with cross-entropy. Swapping the loss is NOT an available win, and
> the "loss geometry" argument below does not apply to us. What remains open is
> the *target construction* (C1) and the *ply-dependence* of the WDL model.

Stockfish converts centipawn evals into win probability via a
`NormalizeToPawnValue`-style sigmoid and trains with cross-entropy in WDL space.
We match on that. The open question is whether their WDL model is
**ply/material-dependent** — Stockfish's WDL model is a function of material and
move number, which is directly analogous to our measured "side ahead on distance
wins 80.4% with 18-21 walls, 96.0% with 0-2".

**Verify:** the loss, the eval→WDL conversion, and whether the WDL model is
ply-dependent (Stockfish's contempt/WDL model is a function of material and move
number — the ply-dependence is directly analogous to our measured
"side-ahead-on-distance wins 80.4% with 18–21 walls, 96.0% with 0–2").

> This is the most important thing in Track C. Our own measurement says
> confidence is phase-dependent, and we tried to express that as a **hard cap by
> walls-in-hand** and it *failed* (0.4245, verified applied). Stockfish expresses
> the same idea as a **smooth ply/material-dependent WDL model inside the loss**.
> Same insight, different mechanism, and ours was the crude one.

### C2b — OPEN DEFECT found while verifying C2 (2026-08-17)

`CachedDataset.__init__` defaults `phase_cap: bool = True` (`trainer.py:571`)
while the CLI defaults it **False** (`trainer.py:1010`). `flywheel_loop.py` never
passes the flag, so **the real training path runs uncapped** — but two live call
sites omit the kwarg and silently get the cap **on**:

- `training/tools/preflight_controlled_restart.py:239` and `:259`
- `training/train_linear_only.py:135` and `:136`

The cap is a **measured-worse** setting (0.4245 vs 0.475 uncapped), so the
preflight check that is meant to confirm pipeline health evaluates a
configuration the trainer never uses. Inverse of the "no opt-in strength
switches" rule: a known-bad behaviour you must remember to opt *out* of.

**Rule 0 fix:** make `phase_cap` a REQUIRED argument with no default, so no call
site can silently pick a polarity. Ship it with a test.

Consequence for the experiment plan: any target-distribution statistic must
state which path measured it. The 63.54%-extreme figure for
`training/data/cache_clean_v1` is the raw distribution and **is** what the
flywheel trains on; a "0.00% after cap" figure describes a path the flywheel
does not run. Do not combine them, and do not design the gamma experiment
against the capped number.

### C3 — Data filtering

Stockfish's `sfen`/binpack generation filters aggressively. Believed rules to
confirm: skip positions in check; skip positions whose best move is a capture or
promotion (they are tactically volatile and the eval is unstable); ply filters
that drop the opening book region; depth or node minimums per label; deduping.

**Our filtering is essentially "the position was in a game we recorded."** We
have a corpus with 7 root moves and two lines at 99.6%
(`corpus-has-no-opening-diversity`), a source that is 99.7% P0 wins
(`oracle-selfplay-is-997-percent-p0-wins`), and we purged 27,890 fabricated wins
only after they had been training the net.

**Verify:** the actual filter list and *why each one was added* — each is a bug
someone shipped first.

### C4 — Binpack / data format

Stockfish moved from `.bin` to `binpack` (delta-encoded chained positions),
roughly an order of magnitude smaller. Relevant to us because our data path is a
standing hard rule (no JSON, Rule 1) and our cache is already the largest single
cost in a cycle. Confirm the format and whether the compression changes what can
be held in RAM per epoch.

### C5 — The testing discipline

This is the part most likely to be worth more than any hyperparameter:

- **Fishtest SPRT** with explicit `elo0`/`elo1` bounds and configured Type-I/II
  error, not a fixed game count with a Wilson bound. Our gate is 1000 games at a
  fixed threshold; SPRT stops early on clear results and refuses to stop on
  noise. `research/qbr_lmr/` is already **SPRT LOCKED** (Elo1=+10, 1t, 50ms/move)
  — so the machinery exists here and the flywheel gate simply doesn't use it.
- **STC → LTC promotion**: a patch passing short time control must then pass long
  time control. We gate at one fixed 10 ms movetime — and this project has
  already been burned once by a movetime bug that made every historical "10 ms"
  gate secretly depth-1 (`fixed-movetime-was-capped-at-depth-1`, worth +187 Elo
  when fixed). **A single-TC gate cannot see a change that only helps at depth.**
- **Non-regression testing** and the practice of publishing failed patches. The
  archive of *rejected* Stockfish NNUE patches is the highest-value artifact in
  Track C: it is a list of things that sound right and measure worse.

### Questions Track C must answer

1. The exact `lambda` formula and default, with a source link.
2. The exact loss + eval→WDL conversion, and whether it is ply/material-dependent.
3. The full data-filter list, with the reason each was added.
4. Whether outcome-only training was ever tried, and what it did. (If Stockfish
   explicitly rejected it, that is our result too, already paid for.)
5. Which NNUE changes were *rejected* despite looking right.
6. What SPRT bounds they use, and what our flywheel gate should use instead of
   "1000 games, Wilson LB > 0.5".

### Deliverable C

`research/training_methods/stockfish_nnue.md` — every claim above marked
CONFIRMED (with a link) or REFUTED, plus a "what we do differently and whether it
is defensible" table.

---

## Part 2 — Already measured. Do not redo these.

Burning a day re-deriving one of these is the main risk to this research.

| Finding | Verdict |
|---|---|
| `--scale 400` | **NOT the bug.** Only 8.2% of outputs saturate; raising it is strictly worse. |
| Phase target cap by walls-in-hand | **NEGATIVE.** Gated 0.4245 vs 0.475 uncapped. Verified applied. Do not retry *this* mechanism. |
| Bigger corpus | **NEGATIVE.** 3.4× rows, still 0.4855. |
| ACE `ace1-fast` as teacher | **NEGATIVE.** 68.0% vs our 75.7%, verified encoder. |
| `claustro_nn` raw value head as teacher | **NEGATIVE.** ~1 rollout; drifts the model. |
| Quiescence extension cap sweep | **FLAT** (0.486–0.509). Search tuning is spent. |
| Move ordering | **SATURATED.** Best move first at 84.6% of nodes. |
| Training improves eval but weakens play | **MEASURED.** AUC +0.023 (p<0.001) while the gate falls. |
| Gate itself | **SOUND.** Null control 0.521/1000, noise floor ±3.1%. |

The last two together are the whole thesis of this handoff: **the gate is not
lying, and the net really is getting better at the thing we train it on. The
thing we train it on is the wrong thing.**

---

## Part 3 — Order of work, and the guard on the research itself

1. **Check the DAG regression** (Part 0) — 15 min, and it invalidates new data if broken.
2. **Track A read-through** — `production.kv` cover to cover, then
   `selfplay.rs` for the discount formula. Half a day.
3. **The one measurement that decides everything:** target histogram, theirs vs
   ours. If Claustrophobia's targets are materially softer than our 89.5%, stop
   researching and go implement `value_discount`.
4. **Track C** on `lambda` + WDL loss, in parallel with (3) if there's time.
5. **Track B identity question** — 2h, do it when blocked on something else.
6. Track B/C remainder only if 3 and 4 don't produce an obvious action.

### Guards on this work (Rule 0 applies to research too)

- **Nothing from this handoff ships without a gate.** Every candidate change is
  one change, one gate, `Wilson LB > 0.5` (or SPRT if C5 lands first).
  `gate-one-change-at-a-time`.
- **Write findings to `research/training_methods/*.md` as you go**, not at the
  end. A session can end at any moment. Negative results get written *first* —
  they are what stops the next session redoing a dead end.
- **Every adopted setting cites file:line in the source repo.** "Claustrophobia
  does X" without a line number is a rumour, and this project has already been
  burned by a "baseline" that turned out to be the label prior
  (`policy-ordering-cat-baseline-was-fake`).
- **No strength claim without opponent, games, CI, TC and commit hash** →
  `LEDGER.md`. `ledger-is-the-experiment-record`.
- **This document lives in the workspace repo, never in `engine/`.**
  `engine/tests/repo_hygiene.rs` will fail `cargo test` if it drifts there.

---

## Appendix — the W&B metric list (what Claustrophobia thinks is worth watching)

Recovered from the saved report. Useful as a checklist against our own telemetry:

```
eval/       wins losses draws win_rate score elo_diff decisive_rate promoted
buffer/     len capacity occupancy evicted
iter/       step champion_elo promotion_gain
selfplay/   games_played mean_plies plies_hist samples_added
            samples_per_game_hist win_p0_fraction
            result_win result_cap_goal_distance
train/      total value_mse policy_ce policy_kl
train_epoch/ mean_policy_ce mean_policy_kl mean_lr
sys/        positions positions_per_sec mean_batch train_secs selfplay_secs
```

Three of these we do not track and should:

- **`selfplay/win_p0_fraction`** — we discovered `oracle_selfplay` was 99.7% P0
  wins *after* it was 17% of the store. They watch it every iteration.
- **`buffer/evicted`** — we have no bounded buffer at all.
- **`eval/decisive_rate`** — a gate at 0.50 with a rising draw rate and a gate at
  0.50 with a rising loss rate are completely different situations, and our
  `gate_score` alone cannot tell them apart.

Report URL is in `research/claustrophobixc trraining.txt` (public accessToken
link, `wandb.ai/lmedley092/quoridor-az`). Re-open it for the actual *curves* —
the saved dump captured only the metric names, not the data.
