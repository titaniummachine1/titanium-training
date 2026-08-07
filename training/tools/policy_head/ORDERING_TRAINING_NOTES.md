# Move-ordering policy training — postmortem and rules

> **Resuming this work in a new session?** Read
> `training/docs/POLICY_ORDERING_HANDOFF.md` first — it holds the current
> project state, branch layout, and the ordered plan. This file is the
> technical postmortem behind it.

Task, stated once so it is never re-scoped again:

> Titanium's alpha-beta search already orders moves. Capture that ordering,
> train a small policy/attention head to reproduce it from the board alone, and
> use it instead of CAT for move ordering (and later LMR) at cold start.

It is supervised ranking. It is not AlphaZero, not MCTS distillation, not
Claustrophobia policy distillation, and not a match-strength experiment.

## Measured ground truth (fresh 1s corpus, 128 games, all nodes, depth>=4)

```
raw captured rows        12,149,724
unique positions          8,355,926
after depth>=4 filter     4,373,428
train / val               3,754,507 / 618,921
train best_idx mean              0.8
train best_idx top1             85.0%
train best_idx top3             93.9%
```

`best_idx` = where the search's proven-best move sat in the engine's own
ordered list. `best_idx == 0` means the ordering was already right.

### CAT has never been measured. There is no baseline yet.

Earlier revisions of this file listed "CAT baseline top1 81.2% / 85.4% <- the
bar to beat". **That number is not CAT.** It is this line in
`train_order_policy.py`:

```python
cat_top1 = float((val["target"] == 0).mean())   # mislabelled "CAT baseline"
```

`target` is `best_idx`, so the number is simply the fraction of validation
rows whose label is class 0 — the majority-class rate of the label. No CAT
code runs anywhere in the trainer. `build_dataset.py` prints the identical
statistic honestly as `best_idx top1`.

Two consequences, both of which invalidated every run so far:

1. `best_idx == 0` means *the whole ordering pipeline* — TT move (scored 2e9),
   killers, countermove, history, **and** CAT — already had the best move
   first. Switching the label to `best_idx` fixed bug 3 below but relocated
   the same search-state leak into the baseline.
2. The net cannot represent the predictor that scores 85%. It emits one score
   per action (209) and the slot ordering is applied afterwards by
   `logits.gather(1, top)`; it never observes which action occupies slot 0.
   "Always answer slot 0" is outside its hypothesis space, so the 85% target
   and the `--min-val-acc 0.80` gate are unreachable **by construction**.

So "FC256 and FC512 both plateau at 65%, therefore the architecture is the
bottleneck" is unfounded — they converge to the same place because that is
roughly where board-only information runs out, not where the architecture
does. 65% top-1 (mean_rank_distance 0.63) at ranking the search-best move
first among <=16 candidates, from the board alone, may already be near the
achievable limit for this feature set.

**Before another epoch is run:** score CAT itself over the same stored
candidate lists and count how often it ranks the search-best move first.
That is the only number that can say whether the policy is ready to replace
CAT. Until it exists, reset or drop `--min-val-acc`.

## What actually broke (in order of damage)

### 1. Feature pre-encoding blew up RAM 189x  → epochs never finished

The trainer pre-encoded 14-plane float32 features and held them all in RAM.

```
packed state per position        24 bytes
encoded float32 per position   4,536 bytes   (14*81*4)
3.75M positions packed            90 MB
3.75M positions encoded         17.0 GB
2M-position cap                  9.07 GB     <-- on a 16 GB box
```

Result: `feature tensors: 9072 MB on CPU`, then `0 batch/s`, then the process
died. It also wrote a **9.07 GB `.npz` cache** and then rejected it with
`cache size mismatch, re-encoding...`, so the 96 s encode was repaid every run
for nothing.

RULE: never hold encoded features for the whole corpus. Keep the 24-byte packed
states in RAM and encode per super-chunk on the fly. Every epoch must still
visit the whole corpus.

### 2. The rank-importance target made top-1 mathematically untrainable

`logarithmic_rank_importance` was copied from the engine's LMR
`move_index_pressure`, which deliberately returns 0 pressure for
`move_rank <= 1` (the first two moves are never reduced). As a target
distribution that is fatal:

```
rank      0       1       2       3     ...
target  0.1684  0.1684  0.1263  0.1017
ratio rank0/rank1 = 1.0
```

Rank 0 and rank 1 had **identical** target probability, so the loss-optimal
model is indifferent between them. Top-1 accuracy is a coin flip between the
top two moves and cannot exceed ~50%. That is the entire reason every run
plateaued at 31-52% while CAT sat at 81.2%. LMR pressure and ranking targets
are not the same function.

RULE: a ranking target must be strictly decreasing and strongly peaked at the
label. Use the standard DCG discount `1/log2(r+2)` for the tail and a separate
hard cross-entropy term for the move that must come first.

### 3. The label was the TT slot, not the search's answer

With `--order-all-nodes`, `top_actions[0]` is usually the transposition-table
move (scored 2e9 in `order_moves_prior`), plus killers/countermove/history.
None of that is visible in the 14 board planes, so a board-only network is
being asked to predict hidden search state. Irreducible label noise.

RULE: the primary target is `best_idx` — the position of the move the search
proved best. That is board-derivable and it is the number that predicts node
count. `cold_order_capture` (TT/history suppression) only applies to
`--order-root-only`, so all-node captures must use `best_idx`.

### 4. Earlier self-inflicted wounds (already fixed, do not repeat)

- Trained on ~800 root positions and treated 50% as a result.
- Mixed three different targets across runs (`top_actions[0]`, `best_action`,
  candidate ranking) and compared their accuracies to each other.
- Divided an unweighted correct-count by the *weighted* sample mass, printing
  validation accuracy above 100%.
- Left warm TT/history in root captures while feeding the net board-only planes.
- Left solved zero-wall tablebase positions in the corpus.
- Mixed legacy root-only rows and fresh all-node rows in one Turso table.
- Reduced the dataset when asked to increase throughput.

## Non-negotiables

- Data lives in Turso only (`training/data/canonical/labels_turso.db`,
  table `titanium_order_games_fresh_1s`). No JSON/JSONL/NPZ corpora.
- Zero-wall tablebase positions excluded (logger and dataset builder).
- Accept a checkpoint only if validation top-1 beats the CAT baseline and
  clears the 80% gate.
- Policy inference must stay inside ~40% of search time (CAT's current share).
- Checkpoint selection is by ordering quality (top-1, then log rank distance),
  never by the last epoch.

## Metric definitions

```
top1                 fraction where the policy ranks the search-best move first
mean_rank_distance   mean of log2(1 + position the policy gave the best move)
                     0.000 perfect, 1.000 one move wrongly ahead,
                     1.585 two ahead, 2.000 three ahead
```

## Size sweep results (in progress)

All runs use the same 3.7M-position corpus, same loss (CE + DCG tail 0.3),
same LR (0.05 SGD momentum 0.9), same batch (8192), same feature cache.

```
Model        Params    MACs    s/epoch   Best top1   label prior
FC 256       344K      0.34M      67s      64.99%      85.40%
FC 512       688K      0.69M     101s      65.60%      85.40%
FC 256/128   350K      0.35M      74s      61.93%      85.40%
```

The "85.40%" column is the label prior, NOT a CAT baseline — see the section
above. It is not a bar the net can reach.

None of these three runs finished. There is no `metrics.json` in any of the
run directories: all were killed by hand, not stopped by `--patience`. So
"FC256 plateaued at epoch 49" is a human reading a curve, not a trainer
verdict, and no gate result was ever produced.

Width is genuinely ruled out (2x the params bought 0.6 points). Depth was the
wrong next experiment. The open question is the **feature set**, not the
architecture — see below.

## Next lever: give the net the route, not just the field

`policy_encoding.py` planes:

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

The net gets the distance *field* but never the *shortest path*. The
search-best move is nearly always a pawn step along own shortest path or a
wall on the opponent's shortest path; to recover either from planes 7/8 the
net must compare each cell against its neighbours, i.e. reconstruct board
adjacency. A flat 2-layer FC over 1134 inputs has no locality prior and must
learn all 81 adjacencies independently from data.

Route masks in planes 9/10 cost **zero extra MACs** (the slots are already in
the 1134 and already multiplied by W1) and are near-free to compute: a
shortest path falls out of an already-finished distance field by descent
(step to any neighbour with `d-1`, ~8-16 steps), with no second flood. The
engine already has this machinery — see branches `archive/route-witness-fused`
("one Lee-wave pass gives distance + path + edge filter"),
`perf/route-witness-wire`, `perf/straight-line-witness`. Reusing movegen's
existing witness paths is strictly cheaper than CAT's board-wide corridor-heat
interpolation (~47% of search time).

Do this **after** the CAT measurement above, not before — otherwise the result
is another number with nothing valid to compare it against.

## Throughput reality (CPU, measured)

```
Conv 32ch x 3 blocks, batch 8192, 8 threads   ~4,200 positions/sec fwd+bwd
  BUT: conv on CPU in PyTorch is 20-58x slower than FC for same accuracy
  Conv 32x3: 1973 ms/batch   4,152 pos/s   78K params   0.90M MACs
  FC 256:      97 ms/batch  84,173 pos/s  344K params   0.35M MACs   20x faster
  FC 128:      53 ms/batch 153,224 pos/s  156K params   0.16M MACs   37x faster
  FC 64:       34 ms/batch 241,697 pos/s   82K params   0.08M MACs   58x faster
```

**Use FC, not conv.** The engine already has SpatialPolicyNet (POLO blob)
for FC inference. Conv was a 20x speed penalty for zero accuracy gain on a
9x9 board where spatial receptive fields barely matter.

### Real bottleneck: feature encoding, not the neural net

```
epoch 1 breakdown (3.7M positions, FC256, batch 8192):
  train (fwd+bwd+step): 103s   (24%)
  encode (Rust BFS):    325s   (76%)
  total:                431s
```

The Rust encoder does BFS flood fills for distance fields per position.
That's 3x slower than the neural training itself. Prefetching (encoding
the next chunk in a background thread while training on the current one)
partially hides this but the first chunk blocks.

### Engine inference cost (measured)

```
CAT baseline: ~3,000 MACs/node, ~47% of search time at 800K nodes/sec
FC 256:       345K MACs/forward  (1134*256 + 256*209)
FC 128:       160K MACs/forward
FC 64:         82K MACs/forward

At 2.8 GHz with AVX2 (8 FLOPS/cycle):
  FC 256: 15.4 us/forward  ->  12% of 1.25us node budget at 800K nps
  FC 128:  7.1 us/forward  ->   6% of node budget
  FC 64:   3.7 us/forward  ->   3% of node budget
```

The engine's SpatialPolicyNet Rust code does naive scalar loops (no SIMD),
so real inference will be slower than the AVX2 estimate. Benchmarking the
Rust inference path is the next step after training converges.
