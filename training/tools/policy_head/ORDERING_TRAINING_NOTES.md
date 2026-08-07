# Move-ordering policy training — postmortem and rules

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
CAT baseline top1              81.2%     <-- the bar to beat
CAT mean best_idx                1.5
train best_idx mean              0.8
train best_idx top1             85.0%
train best_idx top3             93.9%
```

`best_idx` = where the search's proven-best move sat in the engine's own
ordered list. `best_idx == 0` means the ordering was already right.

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
Model        Params    MACs    s/epoch   Best top1   CAT baseline
FC 256       344K      0.34M      67s      64.99%      85.40%
FC 512       688K      0.69M     101s      65.60%      85.40%
FC 256/128   350K      0.35M      74s      61.93%*     85.40%  (*epoch 12, still running)
```

FC256 and FC512 both plateau at ~65% — the 2-layer architecture is the
bottleneck, not hidden width. FC 256/128 (3-layer) is still running at
epoch 13 and tracking ahead of FC256 at the same epoch.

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
