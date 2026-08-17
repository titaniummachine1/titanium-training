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
