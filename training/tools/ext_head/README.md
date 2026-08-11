# Distance-to-Goal extension head — how to run it

The network does **not** evaluate positions. It predicts how much longer than
their shortest path each player will actually take to reach their goal. The
evaluation is the difference of the two arrival times, in plies.

```
d_me, d_opp        exact shortest paths        adversarial BFS, in the engine
ext_me, ext_opp    predicted extension          the network, softplus >= 0
eval = (d_opp + ext_opp) - (d_me + ext_me)      plies; no sigmoid, no cp scale
```

BFS supplies a provable lower bound; the network only supplies the gap. It does
not need to be strong, only precise — minimax does the rest.

---

## Quick start

Everything below assumes `C:/tbstore/` for data and the engine built at
`engine/target/release/titanium.exe`.

```bash
# 1. extract game move lists (once)
python - <<'PY'
import sqlite3, collections
c = sqlite3.connect('file:training/data/canonical/games_turso.db?mode=ro', uri=True)
g = collections.defaultdict(list)
for gid, mn, alg in c.execute('select game_id, move_num, move_alg from game_moves order by game_id, move_num'):
    g[gid].append(alg)
with open('C:/tbstore/turso_moves.txt', 'w') as f:
    for mv in g.values():
        if len(mv) >= 4:
            f.write(' '.join(mv) + '\n')
PY
cat C:/tbstore/turso_moves.txt C:/tbstore/arena_moves.txt > C:/tbstore/all_moves.txt

# 2. exact tablebase labels + per-player distance-to-goal   (~3 min)
titanium tblabels --games C:/tbstore/all_moves.txt --max-tier 0 --stride 6 \
                  --out C:/tbstore/dtg.bin --delay C:/tbstore/dtg.delay

# 3. observed arrivals from real games                      (~25 s)
titanium tbgames  --games C:/tbstore/all_moves.txt --out C:/tbstore/gamelab.bin

# 4. train                                                  (~40 s/epoch)
cd training/tools/ext_head
python train_extension.py --labels C:/tbstore/dtg.bin --delay C:/tbstore/dtg.delay \
       --rows 4000000 --chunks 600 --epochs 3 --hidden 384 --batch 8192 \
       --out C:/tbstore/dtg_head.pt

# 5. is it reading the board, or just the scalars?
python diagnose_extension.py --model C:/tbstore/dtg_head.pt
```

**Use 3 epochs, never more than 6.** Validation bottoms out at epoch 2–3 and
degrades after while training loss keeps falling — that is memorisation of
specific boards, not learning.

---

## Data commands

### `tblabels` — exact tablebase labels

```
titanium tblabels --games FILE --out FILE.bin [--max-tier K] [--stride N]
                  [--cache N] [--delay FILE] [--cat FILE]
```

Solves every wall configuration the games reach and emits exact labels.

| flag | meaning |
|---|---|
| `--max-tier K` | walls in hand: 0 = both broke, 1 = one wall between them |
| `--stride N` | emit every Nth legal state. **Raise this to get more boards per row budget** — generalisation is bounded by distinct boards, not rows |
| `--cache N` | tables held in memory (default 40k ≈ 3 GB). Lower it if RAM is tight |
| `--delay F` | per-player distance-to-goal sidecar. **Tier 0 only** — errors above it rather than emitting an approximation |
| `--cat F` | CAT wall-impact heatmap sidecar, 405 bytes/row |

**Label record, 28 bytes:**
```
0..24   packed state (the schema the teacher store uses)
24..26  i16 score: +(k+1) win in k plies, -(k+1) loss, 0 draw
26      u8  d0   player 0 shortest path, jump-aware
27      u8  d1   player 1 shortest path, jump-aware
```

**Delay sidecar, 4 bytes/row**, same row order: `u16 arrive0, u16 arrive1` —
plies until that player reaches goal with the opponent obstructing maximally.

**CAT sidecar, 405 bytes/row:** witness p0/p1 (u8), propagated p0/p1 (u16 ÷ 4),
propagated combined (u16 ÷ 8), 81 cells each.

### `tbgames` — observed arrivals from real games

```
titanium tbgames --games FILE --out FILE.bin
```

**Record, 32 bytes:** packed(24), d0, d1, `u16 arrive0`, `u16 arrive1`, flags, pad.
Flags bit 0/1 mean that player's arrival is **exact** (they reached goal);
otherwise it is a **lower bound** (elapsed plies + their remaining shortest path).

Filters, deliberately: games that never reach a goal (35% of the corpus —
resigned, timed out, truncated) and games past 128 moves, which under optimal
play are drawn rather than slow. Both would otherwise teach a finite distance
for a game that never ends.

### `tbdelta` — the ranking floor

```
titanium tbdelta --games FILE --max-tier 1 --limit N
```

Scores a pure BFS ply-delta against the tablebase's proven best move. **This is
the bar that matters**, not MAE:

```
top-1 against the proven best move   65.5%
throws the win outright              30.2%
```

---

## Training

```
python train_extension.py [options]

  --labels FILE     28-byte label file
  --delay FILE      delay sidecar -> DTG mode, BOTH heads exact (recommended)
  --rows N          rows to load
  --chunks N        read positions spread across the file (default 600).
                    RAISE THIS for more distinct boards -- each board is ~2,000
                    consecutive rows, so few fat chunks sample few boards
  --epochs N        use 3. never above 6
  --hidden N        384 is fine; capacity is not the constraint
  --buckets flat|adaptive
  --no-buckets      ablate the hand buckets to two scalars
```

**Two modes.** With `--delay` (preferred) both heads get exact targets — one per
player, no winner/loser roles. Without it, the winner's head gets the exact DTM
extension and the loser's only a censored bound, because DTM gives no ply count
for a player who never arrives.

**Splitting is by wall CONFIGURATION, not position.** Every pawn placement on a
board shares that board's walls, so a random position split tests layouts the
model trained on. That difference is a factor of 7 in the reported number
(0.64 vs 4.51 on one early run) — it is not a detail.

---

## Results so far

| target | boards | baseline MAE | best val MAE | reduction |
|---|---|---|---|---|
| DTM + censored bound | 6,218 | 3.60 | 1.14 | 68.3% |
| DTG, both heads exact | 2,060 | 2.75 | 1.39 | 49.6% |

Not directly comparable — different corpora and different quantities.

**Is it reading the board, or just the scalars?** Scored against lookup tables of
increasing information (position-split run):

```
B0  predict 0                          MAE 3.13
B2  E[ext | d_win]                     MAE 2.27
B4  E[ext | d_win, hands, d_diff]      MAE 1.97   best board-blind
NET                                    MAE 0.64   +67.7%
```

It also tracks the tail instead of hedging: where the true extension is 0 it
predicts 0.21, where it is 11+ it predicts 13.6.

---

## Known limits

- **DTG labels are tier 0 only.** Above that the obstructing side can place a
  wall, which changes the configuration, so the delay game needs child tables per
  placement. `--delay` refuses rather than emitting a walls-frozen approximation.
- **Hand buckets are untested.** Tier 0–1 populates 3 of 121 cells. Real-game
  labels populate all 121, so the bucket question needs the combined corpus.
- **The two label sources must not be blended.** Observed extension averages 18.6
  plies against the tablebase's 3.6 — real play is sloppy, not wrong. Keep a
  source flag or separate heads.
- **CAT is measured but inconclusive** (+8.9% over two validation boards — not a
  result). Re-run on the full corpus.
- **Nothing is wired into the engine yet.** There is no Rust inference for the
  head and no strength measurement.

---

## Traps that already cost time

- **`HashSet::iter().next()` is not a stable pick.** Rust randomises hash seeds
  per process, so it selects a different board every run. This made a whole round
  of measurements irreproducible. Use `tb_layers::pick`.
- **A strided 2-D numpy slice cannot be `.view()`-ed.** It reported a 302-ply
  extension that game length makes impossible. Use `ascontiguousarray`.
- **The wall-only flood is not a lower bound on arrival.** A jump covers two
  cells in one move, so the base must be jump-aware or the extension goes
  negative and `softplus` cannot represent the target.
- **A census cannot detect the symmetric collapse.** `(2,0)` and `(0,2)` return
  identical win/loss totals while differing on 55% of states. Compare per state.
- **Random seed boards share nothing with real play.** 1,000 of them produced
  zero collisions, and a store built that way covered 0.00% of arena games.
  Always seed from games.

---

## Next steps, in order

1. **Self-play generator.** The binding constraint is distinct boards — 5,888 is
   all 78k real games reach. Node limit 1000 (not depth; consistent effort per
   position) with opening variety. Game strength barely matters: labels come from
   the tablebase, so weak play only changes which positions appear.
2. **Combined-corpus training**, tablebase and game labels source-flagged.
3. **Ranking, via `tbdelta` with the head in the loop.** MAE that does not move
   top-1 off 65.5% or throws-win off 30.2% is not worth deploying.
4. **Engine integration** — Rust inference, blob tags (`HMAP`/`HNDB`/`HNDE`
   already reserved in the TLV format), then an SPRT gate.
