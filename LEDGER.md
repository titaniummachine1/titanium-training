# LEDGER — the experiment record

Append-only. **No strength claim without opponent, games, CI, time control and
commit hash.** A number without those is a rumour.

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
