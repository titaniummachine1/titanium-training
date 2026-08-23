"""Second overnight experiment: anneal the learning rate.

    py -3.12 training/run_cosine_experiment.py

WHY THIS, AND WHY IT WAS NEVER RUN
----------------------------------
`trainer.py --schedule` has offered `cosine` for a long time. It defaults to
`flat` and NOTHING EVER PASSES IT -- not the flywheel loop, not any hand-run
command. So every cycle this project has ever gated trained at a constant
learning rate. A session in 2026-08-17 wrote its next action as "cosine
schedule + 1 epoch at lr 2e-5" and it was never done.

That matters because of what the failures look like. Training reliably drives
val_loss DOWN while driving strength DOWN (-61.4 Elo with loss falling
monotonically). A constant LR that is too large for the end of training is one
of the few mechanisms that produces exactly that: the net keeps reducing average
error while thrashing the fine ranking the search depends on.

WHAT IS ALREADY ELIMINATED, so this is not a shot in the dark
-------------------------------------------------------------
  * the export path -- load champion.bin, export unchanged: BYTE-IDENTICAL,
    so QAT/int16 does not silently degrade a candidate
  * target distribution -- repaired 46.0% -> 23.7% extreme, still -61.4
  * label orientation -- corr(mover advantage, target) = +0.5719
  * position coverage -- LABELLED BUT NO POSITION ROW = 0
  * the search blend -- measured, -220.9 Elo, reverted
  * `--scale 400` -- previously measured, not the bug

RECIPE
------
Same seed, same corpus, same 2-epoch budget as the -61.4 run. ONE variable: a
cosine schedule and a lower peak LR. Anything else changing would make the
result unattributable, which is the mistake that produced -220.9.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "training" / "runs" / "flywheel" / "cache"
OUT = REPO / "training" / "runs" / "flywheel" / "candidate_cosine"
LOGS = REPO / "training" / "runs"
PY = ["py", "-3.12", "-u"]
LR = "2e-5"


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def running(pattern: str) -> bool:
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
         f"Where-Object {{ $_.CommandLine -match '{pattern}' }}).Count"],
        capture_output=True, text=True).stdout.strip()
    return out not in ("0", "")


def main() -> int:
    env = dict(os.environ)
    env["TRAINING_PREP_ONLY"] = "0"
    env["PYTHONIOENCODING"] = "utf-8"
    env["TITANIUM_ENGINE_BIN"] = str(REPO / "engines" / "pinned" / "titanium-v19.8.9.exe")

    # Do not contend with the ablation: same box, and a training stage that
    # shares CPU measures the box as much as the recipe.
    while running("run_ablation_chain|trainer.py|build_cache_from_labels"):
        time.sleep(120)
    log("box is free")

    meta = json.loads((CACHE / "meta.json").read_text(encoding="utf-8"))
    if int(meta.get("n_total", 0)) <= 0:
        log("REFUSING: cache is empty")
        return 1
    log(f"cache n_total={int(meta['n_total']):,}")

    if OUT.exists():
        shutil.rmtree(OUT)
    log(f"training: cosine schedule, lr {LR}, 2 epochs, seed 1 "
        f"(one variable vs the -61.4 run)")
    with open(LOGS / "train_cosine.log", "w", encoding="utf-8") as fh:
        rc = subprocess.run(
            PY + [str(REPO / "training/titanium_training/training/trainer.py"),
                  "--cache-dir", str(CACHE), "--out-dir", str(OUT),
                  "--weights", str(REPO / "training/runs/flywheel/champion.bin"),
                  "--qat", "--cpu", "--epochs", "2", "--batch", "256",
                  "--lr", LR, "--schedule", "cosine",
                  "--val-split", "0.05", "--min-val", "64", "--seed", "1"],
            cwd=str(REPO), env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    cand = OUT / "net_weights_best.bin"
    if rc != 0 or not cand.is_file():
        log(f"REFUSING to gate: training exited {rc}, candidate "
            f"{'present' if cand.is_file() else 'MISSING'}")
        return 1

    log("gating vs the same seed, 1000 games @ 10,000 nodes")
    with open(LOGS / "gate_cosine.log", "w", encoding="utf-8") as fh:
        subprocess.run(
            PY + [str(REPO / "tools/binary_match/gate_nets.py"), str(cand),
                  str(REPO / "training/runs/flywheel/champion.bin"),
                  "--games", "1000", "--nodes", "10000", "--workers", "6",
                  "--engine", env["TITANIUM_ENGINE_BIN"]],
            cwd=str(REPO), env=env, stdout=fh, stderr=subprocess.STDOUT)
    for line in (LOGS / "gate_cosine.log").read_text(
            encoding="utf-8", errors="replace").splitlines()[-6:]:
        log("   " + line)
    log("compare: -61.4 (flat lr 5e-5, no arena data) | -220.9 (blend) | "
        "and the ablation result in gate_ablation.log")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
