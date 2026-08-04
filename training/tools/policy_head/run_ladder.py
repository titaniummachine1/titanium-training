#!/usr/bin/env python3
"""Run the policy-head architecture ladder as parallel single-thread workers.

Pattern borrowed from ACE's 60-worker cluster: the arms are INDEPENDENT, so the
right parallelism is separate single-threaded processes, not threads inside one
process. Each arm already pins `torch.set_num_threads(1)` (measured optimum on
this box: 1t=129ms/step vs 4t=177ms vs 8t=276ms), so N arms on N cores scale
almost linearly -- unlike a single gradient run, which would need per-step
gradient sync and nets ~2x at best on 4 physical cores.

MEMORY, not cores, is the binding constraint here. Per arm, at 1.4M rows and
--max-moves 136:

    hidden   1.4M x 64  x 4B = 358 MB   (every arm)
    targets  codes 192 MB + probs 767 MB + mask 192 MB = ~1.15 GB   (every arm)
    plane    linear 0 | spatial 1.4M x 81 x 4B = 454 MB | hybrid 1.4M x 405 x 4B = 2.27 GB

    => linear ~1.5 GB, spatial ~2.0 GB, hybrid ~3.8 GB

positions.bin is 5 GB and wants to stay in page cache, so running all three at
once (~7.3 GB) would evict it and thrash. Waves are sized to stay under budget.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
TRAIN = _REPO / "training/tools/policy_head/train_policy_head.py"

# (name, extra args, approx resident GB)
ARMS = [
    ("linear",  ["--arch", "linear"], 1.5),
    ("spatial", ["--arch", "spatial"], 2.0),
    ("hybrid",  ["--arch", "hybrid", "--conv-ch", "4", "--conv-bn", "2"], 3.8),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True,
                    help="the NEW value net; the head is a probe on its hidden layer")
    ap.add_argument("--targets", type=Path,
                    default=_REPO / "training/data/policy_head/policy_targets_champion.npz")
    ap.add_argument("--out-root", type=Path, default=_REPO / "training/runs/policy_ladder")
    ap.add_argument("--max-moves", type=int, default=136,
                    help="136 = no truncation; 61.5%% of champion rows list >64 moves")
    ap.add_argument("--epochs", type=int, default=50,
                    help="Cap, not a plan -- train_policy_head early-stops on a "
                         "plateau (no val gain > 1e-5 for --patience epochs).")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--optimizer", default="muon")
    ap.add_argument("--mem-budget-gb", type=float, default=4.5,
                    help="max combined resident GB per wave")
    ap.add_argument("--only", default="", help="comma-separated arm names")
    args = ap.parse_args()

    arms = [a for a in ARMS if not args.only or a[0] in args.only.split(",")]
    if not args.weights.is_file():
        print(f"ERROR: value net not found: {args.weights}", file=sys.stderr)
        return 1

    # Pack arms into waves that fit the budget, largest first (best packing).
    waves: list[list] = []
    for arm in sorted(arms, key=lambda a: -a[2]):
        for w in waves:
            if sum(x[2] for x in w) + arm[2] <= args.mem_budget_gb:
                w.append(arm)
                break
        else:
            waves.append([arm])

    args.out_root.mkdir(parents=True, exist_ok=True)
    print(f"value net : {args.weights}")
    print(f"targets   : {args.targets}")
    print(f"waves     : {[[a[0] for a in w] for w in waves]}  "
          f"(budget {args.mem_budget_gb} GB/wave)", flush=True)

    results = {}
    t_all = time.time()
    for wi, wave in enumerate(waves, 1):
        print(f"\n=== wave {wi}/{len(waves)}: {[a[0] for a in wave]} ===", flush=True)
        procs = []
        for name, extra, _gb in wave:
            out = args.out_root / name
            out.mkdir(parents=True, exist_ok=True)
            log = open(out / "train.log", "w", encoding="utf-8")
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            cmd = [sys.executable, "-u", str(TRAIN),
                   "--targets", str(args.targets),
                   "--weights", str(args.weights),
                   "--out-dir", str(out),
                   "--max-moves", str(args.max_moves),
                   "--epochs", str(args.epochs),
                   "--patience", str(args.patience),
                   "--batch", str(args.batch),
                   "--warmup", str(args.warmup),
                   "--optimizer", args.optimizer, *extra]
            procs.append((name, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                                 cwd=str(_REPO), env=env), log, out))
            print(f"  launched {name} (pid {procs[-1][1].pid})", flush=True)

        for name, p, log, out in procs:
            rc = p.wait()
            log.close()
            m = out / "policy_head_metrics.json"
            results[name] = json.loads(m.read_text()) if m.is_file() else {"error": f"rc={rc}"}
            print(f"  {name} finished rc={rc}", flush=True)

    print(f"\n=== ladder done in {(time.time()-t_all)/60:.1f} min ===")
    hdr = f"{'arch':<9}{'params':>9}{'MACs/call':>11}{'/node':>8}{'val':>9}{'top1':>8}{'mean_rank':>11}  blob"
    print(hdr); print("-" * len(hdr))
    for name, _e, _g in ARMS:
        r = results.get(name)
        if not r or "error" in (r or {}):
            print(f"{name:<9}{'FAILED':>9}  {r.get('error','') if r else 'not run'}")
            continue
        blob = "yes" if name in ("linear", "spatial") else "no (conv)"
        print(f"{name:<9}{r['params']:>9,}{r['macs_per_call']:>11,}"
              f"{r['macs_per_call']*0.068:>8.0f}{r['val_loss']:>9.4f}"
              f"{r['top1']*100:>7.1f}%{r['mean_rank']:>11.2f}  {blob}")
    print("\nCAT budget is 220 MACs/node. 'blob no' = engine's flat reader cannot")
    print("load a conv tower, so that arm is a research number only.")
    (args.out_root / "ladder_results.json").write_text(json.dumps(results, indent=2))
    print(f"wrote {args.out_root / 'ladder_results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
