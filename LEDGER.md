# LEDGER — the experiment record

Append-only. **No strength claim without opponent, games, CI, time control and
commit hash.** A number without those is a rumour.

---

## 2026-08-23 — arena teacher + search blend: -220.9 Elo, STRONGLY NEGATIVE

| field | value |
|---|---|
| A | candidate `7386a5061007` — 2 epochs on the repaired corpus |
| B | seed `acbcf9d6c5de` = `training/runs/flywheel/champion.bin` |
| engine | `titanium-v19.8.8.exe`, IDENTICAL both sides, so this isolates the NET |
| games | 1000, seed 20260823, 6 workers, fixed 10,000 nodes, resumed 0, errors 0 |
| result | **219 W – 781 L – 0 D** |
| score | **0.2190**  lb95 **0.1945** |
| approx Elo | **-220.9** (lb95 -246.9) |

**Worse than the -61.4 baseline by 160 Elo.** Three things changed at once and
I said so in advance, so this cannot attribute blame on its own:

    1. arena teacher data       0.401% -> 14.81% strong-teacher share
    2. the lambda=0.25 SEARCH blend enabled (allowlist `_outcome,_search`)
    3. repeated arena outcomes averaged instead of first-wins

**The blend is the prime suspect, and enabling it was my error.** `barrier-race`
had ALREADY measured this: OUTCOME beats SEARCH25 and SEARCH50. I changed the
default to `_outcome,_search` on the argument that the allowlist was "starved",
which was a good argument about the GRADED outcomes and an unjustified extension
to the search labels. I overrode a measured negative with reasoning, and it cost
160 Elo. Reverted.

Corpus state was verified sound before training, so this is not a plumbing
failure: cache 4,799,882 rows all four sidecars consistent, 100% of vectors
reused (0 recomputed), `LABELLED BUT NO POSITION ROW` 0, accounting closing
exactly, targets 23.7% extreme against the 46.0% baseline.

val_loss 0.79678 against the previous run's 0.46937 — not comparable across a
changed target distribution, and another reminder that val_loss says nothing
about strength: it FELL all the way through the run that gated -61.4.

Next: ablate. Same corpus, `_outcome` only, so the arena data is measured on its
own instead of confounded with the blend.

---

## 2026-08-23 — Titanium vs ACE/QBR barrier-race: +41.2 Elo, PROVEN

| field | value |
|---|---|
| A | `titanium-v19.8.7` @ `eda8d8a`, pinned `engines/pinned/titanium-v19.8.7.exe` |
| B | ACE/QBR barrier-race `gen_r3.qnn` (sha 8f2eace6), via `tools/binary_match/ace_adapter.py` |
| games | 1000, seed 20260823, 8 workers, canonical 39-line arena opening book |
| time control | fixed 50 ms/move BOTH sides, 1 thread both sides |
| result | **557 W – 439 L – 4 D** |
| score | **0.5590** |
| Wilson lb95 | **0.5281** (clears 0.5) |
| approx Elo | **+41.2** (lb95 **+19.5**) |
| integrity | errors 0, early_stop None, resumed_games 0 |

**ACE/QBR is NOT a stronger teacher.** Its README claims "+127 Elo", but that is
against its OWN previous champion; measured against us it is 41 Elo weaker. This
is the same verdict already recorded for the JS `ace1-fast` (68.0% vs our 75.7%
on independent positions), now established for the NATIVE engine, which is a
different artifact with a different net (dims 547,8,256,32,1, a 256-wide
accumulator against our NET_H=64). A wider net and SCReLU did not become
strength — the second engine in a row where that is true.

So the teacher search is back to Claustrophobia (an AlphaZero engine that beats
Ka and Zero-Ink), whose 726,517 arena outcomes were labelled earlier today.

Caveats, stated rather than buried: 50 ms is a fast control and ACE was held to
1 thread to match Titanium (its own default is 4). A longer control or a
thread-for-thread comparison could move this; it does not move the sign at
50 ms.

Method note: ACE was gated through the EXISTING harness via an adapter that
speaks Titanium's session protocol, not a bespoke match loop, so this result
inherits the harness's opening enforcement, colour balancing, stale-resume
refusal and budget proof.

---

## 2026-08-23 — graded targets do NOT fix training: -61.4 Elo, NEGATIVE

| field | value |
|---|---|
| A | candidate `6686cc3ebba1` — 2 epochs from the seed on the repaired corpus |
| B | seed/baseline `acbcf9d6c5de` = `training/runs/flywheel/champion.bin` |
| engine | `engine_netbranch.exe` — **IDENTICAL on both sides**, so this isolates the NET |
| games | 1000, seed 20260823, 6 workers, no early elimination, `resumed_games` 0 |
| budget | **fixed 10,000 nodes/move**, proven present in status.json; 0 errors |
| result | **412 W – 587 L – 1 D** |
| score | **0.4125** |
| Wilson lb95 | **0.3824** |
| approx Elo | **-61.4** (lb95 -83.3) |
| code | `da8accc2` corpus/cache, `345b9f14` trainer, gate `e7e1d734` |

**The hypothesis this was built to test is refuted.** Phase 12's theory was that
training fails because the target distribution is degenerate (89.5%, later
remeasured 46.0%, hard 0/1). The distribution was repaired end to end this
session:

    cache targets   46.0% extreme, std 0.4473   ->   27.3% extreme, std 0.4195
    graded middle   ~54%                        ->   72.7%
    resolve rate on the graded source   0%      ->   99.9%

and the candidate is still 61 Elo WORSE than its own seed. Cycle 8 measured
-95.4 Elo on the old corpus, so the repair bought ~34 Elo of the gap and did not
change the sign.

**val_loss fell monotonically 0.48416 -> 0.46937 across the same run.** That is
`training-improves-eval-but-weakens-play` reproduced on a corpus whose targets
were fixed — so the objective, not the target distribution, is what disagrees
with strength.

Training was real, not a stalled stage: 2,031 s of ~2,520 s wall inside the
optimizer (81%), 3,894,902 train rows, 15,215 steps/epoch, QAT on, NET_H=64.

Caveat recorded, not swept: the seed `acbcf9d6c5de` is the ladder's **#2** net,
not #1 (`9534c43053d1`, +92.5). `champion.bin` never followed the rating. This
gate is still valid — A and B differ only by the training step — but "champion"
in earlier cycle logs may not mean what it says.

---

## 2026-08-18 — v19.7.3 vs published v19.4.8: +136 Elo, PUSHED

| field | value |
|---|---|
| A | `titanium-v19.7.3` @ `faef87c` (local main) |
| B | `titanium-v19.4.8` @ `3e3d6a9` (`origin/main` — what was live on GitHub) |
| net | `src/weights/net_weights.bin` `a7bd88a5…` — **IDENTICAL on both sides** |
| games | 1000, seed 20260818, 8 workers, no early elimination |
| time control | fixed 10 ms/move, **pondering off**, 0 errors |
| result | **686 W – 314 L – 0 D** |
| score | **0.6860** |
| Wilson lb95 | **0.6566** (clears 0.5) |
| approx Elo | **+136** |
| wall clock | 625 s (1.6 games/s — resumed_games 0, so genuinely played) |

Same net on both sides, so this isolates the ENGINE. The gap is dominated by
`04ea303 v19.7.1 — go TIME_SEC spends the budget it was given`: before it, a
fixed move time was capped at depth 1, so every "10 ms" measurement in this
project's history was really depth 1.

Both binaries built from clean trees (`origin/main` via a detached worktree, not
a `git checkout` in place) and proven behaviourally different first —
`verify_binaries_differ.py`, diverged on 5/5 positions.

**Published**: `origin/main` moved v19.4.8 → v19.7.3 (6 commits). It had been
stale since 2026-08-15 while the fix sat locally from 2026-08-16.

### Same day, for context (NOT a merge claim)

`net/pre-retrain-inputs` + its champion net vs the **v19.4.8** binary scored
0.7275 (lb95 0.6991, 1000 games). Measured against the OLD published main, so
most of that margin is the engine work above, not the branch's net. The branch
net still loses to its own seed (0.4855 baseline / 0.5010 cosine). Re-run
branch-vs-main against v19.7.3 before treating it as a merge candidate.

## T-001 (2026-08-21) — tablebase out of live search — GATED NEUTRAL, MERGED as cleanup

Change: `cert_bridge::hands_empty_race_stm_wins` no longer probes the exact
zero-wall retrograde table; it always uses the analytic
`hands_empty_race_stm_wins_oracle`. The process-wide probe cache
(`probe_global`, `table_for`, `ZERO_WALL_TB`, `TB_BY_WALLS`) is deleted, and
`tb_zero.rs`/`tb_layers.rs` moved from the live `endgame` module to `research`.
The table remains a test oracle and the offline `tb-*` CLI.

Binaries: A = candidate b398d55 (no TB), B = pre-ablation fe6ef60.
`verify_binaries_differ.py`: searches diverged on 5/5 wall-heavy positions —
these are genuinely different engines.

  gate 1 (decision quality) 1000 games, fixed 3000 nodes, no pondering,
    0 errors, resumed 0: 499-501-0, score_a 0.499, Wilson lb95 0.4681
  gate 2 (throughput)       1000 games, fixed 10 ms, no pondering,
    0 errors, resumed 0: 499-499-2, score_a 0.500, Wilson lb95 0.4691

Both null. Node-equalized isolates what the search concludes; time-equalized
isolates whether the probe was burning compute. Neither moved. **No Elo claim.**
Merged at ed44959 as a cleanup under a non-inferiority reading of the
"lb95 > 0.5" rule — a neutral removal can never clear 0.5, so the literal rule
would forbid merging any cleanup forever. Flagged as a judgement call, not a
pass.

Load-bearing evidence is enumeration, not the matches: 71,694 hands-empty
states over 7 topologies (bare + 6 walled), the analytic oracle declined 0 —
the table never had unique coverage. The 5/5 divergence is explained by the OLD
code returning the table's `Draw` as "no answer" without consulting the oracle,
so the search now decides strictly more positions.

Why matches could not settle this alone: the sibling project gated the same
both-hands-zero subgame (`E-017 race_exact retest`) over 4000 games at 50 ms and
got Elo +5.6 [-5.2, +16.3], no decision at cap.

Artifacts: gates/tb-removal/{A_pre_tb_fe6ef60.exe, B_no_tb_b398d55.exe,
status_3000nodes.json}, results/gate_tb_removal_10ms/status.json.
Guardrail: tests/repo_hygiene.rs::tablebase_is_not_reachable_from_live_search.

## T-002 (2026-08-21) — eval score bands: proven must outrank guessed — GATED POSITIVE, NOT PROVEN, MERGED

Change: `evaluate()` could return an UNPROVEN distance heuristic at 2980..4000
while a PROVEN win certificate scored 2500 and a PROVEN refuse-to-place race
bound scored 1800. Mutually exclusive within a node (they key off wall counts),
so nothing contradicted itself locally — but the parent compares SIBLINGS, so
"ahead on distance with empty hands" (a guess) outranked "proven won race with
one wall left". Fixed with named bands + `const _: () = assert!(...)`; the
heuristic keeps its exact internal shape (only the base moves, 3000 -> 700) and
now lands at 680..1700, below the 1800 proven floor.

  gate 1  1000 games, fixed 3000 nodes, no ponder, 0 errors, resumed 0:
          505-495-0, score_a 0.5050, Wilson lb95 0.4741
  gate 2  1000 games, fixed 10 ms,     no ponder, 0 errors, resumed 0:
          520-478-2, score_a 0.5210, Wilson lb95 0.4900
  telemetry: A/B nodes 0.9998 / 0.9971, A/B engine_ms 1.0076 / 1.0073
             (61,841 and 62,759 plies)

**NO ELO CLAIM.** Both budgets sit above even and neither lb95 clears 0.5;
0.5210 with lb95 0.4900 is the same shape this repo already files as "no
decision" (backlog 3.2). Claiming the apparent +14.6 Elo needs a second block
pooled. Merged at 286c4c4 on the correctness argument — a guess outranking a
proof is a bug whatever the Elo says.

Notable: the candidate is 0.7% SLOWER and takes FEWER nodes at 10 ms
(2354.4 vs 2361.3) yet scores higher, so the gain is decision quality, not
speed. The slowdown was predicted before the gate: the band now falls inside
the +-2000 guard, so reverse futility and correction history apply to it where
they previously did not.

Guardrail: restoring the old 3000 base is now a BUILD ERROR
(`error[E0080]: a guessed race score must never reach a proven one`), verified
by doing it.

## T-003 (2026-08-21) — wall-ignorance certificate ON by default — REJECTED at -118 Elo

Change: the wall-ignorance loss certificate is the only certificate that can
fire while walls are still IN HAND. It compares the winner's ceiling (a
zero-delay corridor: a shortest path where every edge is irreplaceable, so no
wall can lengthen it) against the loser's floor (their BFS distance). Ceiling
beats floor => the opponent's walls are irrelevant => proven win.

It had never run in a single recorded gate, being behind
`TITANIUM_WALL_IGNORE_LOSS_CERT`. Turned on (hard rule 2: no opt-in strength
switches), with its per-call `Instant::now()` and five shared AtomicU64s first
compiled out of release so the gate would measure the certificate rather than
its own instrumentation.

FIRE RATE, measured BEFORE gating: `wall_ignore_calls` 1,059,979 against
`wall_ignore_decisive` **4**. It ran on ~44% of nodes -- each call a BFS path
reconstruction plus a Vec allocation per side, then a flood per path edge -- to
buy four cuts per million.

  gate 1  1000 games, fixed 3000 nodes: 492-508-0, 0.4920, lb95 0.4611
          A/B engine_ms 1.2256 -> 22.6% SLOWER at equal nodes
  gate 2  1000 games, fixed 10 ms:      382-618-0, 0.3820, lb95 0.3524
          A/B nodes 0.4254, depth 6.08 vs 7.31 -> 58% of the baseline's nodes

**-118 Elo.** Cleanest demonstration yet of why both budgets are run: at equal
nodes the certificate looks nearly harmless, because it almost never fires;
only the clock reveals it is burning a fifth of the search. Either gate alone
would have misled.

The IDEA is sound and unique. The TRIGGER is what fails -- requiring EVERY edge
of the shortest path to be irreplaceable essentially never holds on an open
9x9. Backlog 6.19-6.22 is the loosened form: bound the extension rather than
prove it zero, clamped per walls-in-hand bucket by
`ext_bound = min(provable_ceiling(walls), learned_quantile(tau))` so a learned
head can only tighten inside a proof.

Removal merged at 51a93d9 and separately gated NEUTRAL (3000 nodes 0.5140,
10 ms 0.4775, pooled 0.4958 over 2000 games, equal nodes and equal speed --
what removing never-executed code looks like). `research::wall_ignore_*` keeps
the module and every test; the hygiene guard now covers it alongside the
tablebase.
