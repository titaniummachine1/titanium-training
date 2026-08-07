# Where Titanium actually stands — arena data + v18/v19 gate

**Date:** 2026-08-07
**Source:** `https://claustrophobia.dev/api/arena/state` (live bot arena, 3min+2s clocks)
**Read with:** `WALL_ORDERING_HEURISTIC_PLAN.md` (the ordering work, all rejected)

---

## 1. v19 is NOT weaker than v18. It is +115 Elo STRONGER.

The session started from a premise that v19 had regressed. It had not.

```
main (v19) vs v18 tag, 400 games, 10s, mirrored openings, separate binaries
  264W 0D 136L    score 0.660    Elo +115.2    95% CI [+80, +153]
```

Large sample, CI nowhere near zero. **Do not "repair" v19 back toward v18.**

### What v19 traded, and why it won

v19 zeroed four NNUE eval inputs — `ws[16]`/`ws[17]` (path-cross, "retired
from live search") and `ws[18]`/`ws[19]` (CAT). The code comment says
computing the CAT pair per leaf was *"~2/3 of total search time"*.

Measured speed at a fixed 5s budget, nodes and depth reached:

| stage | v18 nodes | v19 nodes | speedup | v18 depth | v19 depth |
|---|---|---|---|---|---|
| opening | 221,317 | 1,638,990 | 7.4x | 12 | 14 |
| early | 371,640 | 984,552 | 2.6x | 12 | 13 |
| mid | 189,115 | 1,468,793 | 7.8x | 10 | 12 |
| late | 472,384 | 1,256,216 | 2.7x | 10 | 11 |

2.6-7.8x more nodes, +1 to +2 ply. That bought the +115 Elo.

**Consequence for the NNUE retrain:** it is an UPGRADE on a winner, not a
repair. The train/serve mismatch is real (the net was trained with four
features it is no longer given), so retraining on CAT-free data should still
help — but the goal is to keep v19's speed and recover eval quality, NOT to
re-enable the CAT eval features.

---

## 2. Arena standings — Titanium is last, but the profile is clean

```
1  Claustrophobia v2   1851   155W   5L   2D
2  ACE Ishtar 16       1649
3  Ka                  1577
4  SigmaQuoridor 321   1482
5  ACE QBR             1466
6  Gorisanson 0.3      1266
7  Titanium v19        1209    27W  124L  8D
```

Head-to-head for Titanium:

| opponent | Titanium record |
|---|---|
| Claustrophobia v2 | **0W - 50L - 0D** |
| Ka | 0W - 6L |
| ACE Ishtar 16 | 0W - 7L - 1D |
| ACE QBR | 5W - 35L - 7D |
| **Gorisanson 0.3** | **22W - 27L** (near even) |

**This is a strength gradient, not a bug profile.** A broken adapter, clock or
notation layer loses uniformly to everyone. Titanium is competitive with
Gorisanson and falls off progressively against stronger engines — exactly what
a genuinely weaker engine looks like.

The arena operator independently verified the adapter: `go movetime 5000` runs
the full 5s to depth 8+, a position with a wall over the pawn was read
correctly, and **all 117 losses were by goal — zero illegal-move or timeout
forfeits**. Confirmed: the losses are on merit.

Clock is 3min+2s per game; at ~65 plies that is ~5s/move, matching their
`movetime 5000` testing.

### Calibrate expectations

Titanium sits ~640 Elo below Claustrophobia v2, which is an AlphaZero-style
engine with trained policy AND value networks. No eval retrain closes 640 Elo.
Realistic near-term targets: beat Gorisanson consistently (+57 needed) and
close on ACE QBR (+257). Catching the leader is a different project.

---

## 3. Observations from the game records (not yet diagnosed)

The API returns full move lists. Two things worth chasing:

**Wall dumping.** In a Claustrophobia loss, Titanium played eight walls in
close succession (`d7h f7h g8v e7v b7h a1h a7v c1h`) and had none left
afterwards. Whether that is bad is testable against the corpus.

**400-ply move-cap draw vs QBR**, ending in a clean 2-cycle shuffle:
`… a1 b4 a2 a4 a1 b4 a2 a4 a1 b4`. In a lost position that is *rational*
draw-seeking, not necessarily a bug — but confirm it is deliberate rather than
an inability to find progress.

### Highest-value next step

**Replay the 124 arena losses through our engine** and find where our chosen
move diverges from a better one. Full move lists are available from
`/api/arena/state`. This is a far tighter feedback loop than self-play,
because the positions come from opponents 250-640 Elo stronger than us.

---

## 4. Release hygiene — the `v19` tag is unusable

Two independent problems:

1. **The tag points at the wrong commit.** `origin/tags/v19` = `31f35c0`
   ("rename gen_legal_ace to gen_legal"), which PREDATES `ecfbebc`, the commit
   that actually set `ENGINE_VERSION = "titanium-v19"`. main is 4 commits
   ahead of the tag.
2. **That commit does not compile:**
   ```
   error[E0425]: cannot find function `wall_occupied_from_game` in `crate::movegen`
   error[E0425]: cannot find function `wall_has_seal_potential` in `crate::movegen`
   error[E0609]: no field `dist_field_active` on type `&Net`
   ```

So nothing was ever built from tag `v19` — whatever is deployed as "v19" has
no reproducible provenance. The tag is published on origin, so moving it would
leave two different `v19`s in circulation; cut a new tag instead.

Version unification is done on branch `chore/version-19` (unmerged):
Cargo `19.0.0`, and `ENGINE_VERSION` derived from `CARGO_PKG_VERSION_MAJOR` so
`wasm.rs` and `search_bench.rs` can no longer disagree (search_bench had been
hardcoded to `"titanium-v18"`, mislabelling every profile it produced).

---

## 5. Trap for whoever builds tag binaries next

Building an old tag that FAILS to compile leaves the previous binary in
`target/release/`. A follow-up `cp` then silently copies the WRONG binary.
This produced a `titanium_tag_v19.exe` that was byte-identical to v18 and
would have made "v18 vs v19" compare v18 against itself.

**Always `sha256sum` the artifacts and assert they differ before running any
A/B.**
