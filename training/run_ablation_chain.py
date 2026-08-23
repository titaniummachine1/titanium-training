"""Overnight chain: wait for the cache build, retrain, gate. One command.

    py -3.12 training/run_ablation_chain.py

THE EXPERIMENT
--------------
On 2026-08-23 the same corpus gated:

    -61.4 Elo   `_outcome` only, WITHOUT the arena teacher data
   -220.9 Elo   `_outcome,_search` blend, WITH the arena teacher data

Three things moved together (arena outcomes 0.401% -> 14.81% strong-teacher
share, the lam=0.25 search blend, and averaging repeated arena outcomes), so the
blend is the prime suspect but the ARENA DATA IS NOT CLEARED -- it is confounded,
not convicted.

This run isolates it: same corpus, same seed, same recipe, `_outcome` only, WITH
the arena data. Against -61.4 it answers one question -- did the strong-teacher
data help, hurt, or do nothing once the blend is removed?

Each stage refuses to start unless the one before it actually produced what it
claimed, because a chain that carries on after a failed stage is how a run ends
up reporting a number for work it did not do.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "training" / "runs" / "flywheel" / "cache"
OUT = REPO / "training" / "runs" / "flywheel" / "candidate_ablation"
LOGS = REPO / "training" / "runs"
PY = ["py", "-3.12", "-u"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def running(pattern: str) -> bool:
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
         f"Where-Object {{ $_.CommandLine -match '{pattern}' }}).Count"],
        capture_output=True, text=True).stdout.strip()
    return out not in ("0", "")


def wait_for(pattern: str, what: str) -> None:
    while running(pattern):
        time.sleep(60)
    log(f"{what} finished")


def main() -> int:
    env = dict(os.environ)
    env["TRAINING_PREP_ONLY"] = "0"
    env["PYTHONIOENCODING"] = "utf-8"
    env["TITANIUM_ENGINE_BIN"] = str(REPO / "engines" / "pinned" / "titanium-v19.8.9.exe")

    wait_for("build_cache_from_labels", "cache build")

    meta = json.loads((CACHE / "meta.json").read_text(encoding="utf-8"))
    rows = int(meta.get("n_total", 0))
    keys = len(__import__("numpy").load(CACHE / "row_position_keys.npy",
                                        allow_pickle=True))
    log(f"cache n_total={rows:,} keys={keys:,}")
    if rows <= 0 or rows != keys:
        log("REFUSING to train: cache is inconsistent (partial append)")
        return 1

    if OUT.exists():
        import shutil
        shutil.rmtree(OUT)
    log("training (2 epochs, lr 5e-5, seed 1 -- identical recipe to the -61.4 run)")
    with open(LOGS / "train_ablation.log", "w", encoding="utf-8") as fh:
        rc = subprocess.run(
            PY + [str(REPO / "training/titanium_training/training/trainer.py"),
                  "--cache-dir", str(CACHE), "--out-dir", str(OUT),
                  "--weights", str(REPO / "training/runs/flywheel/champion.bin"),
                  "--qat", "--cpu", "--epochs", "2", "--batch", "256",
                  "--lr", "5e-5", "--val-split", "0.05", "--min-val", "64",
                  "--seed", "1"],
            cwd=str(REPO), env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    cand = OUT / "net_weights_best.bin"
    if rc != 0 or not cand.is_file():
        log(f"REFUSING to gate: training exited {rc}, candidate "
            f"{'present' if cand.is_file() else 'MISSING'}")
        return 1
    log("training done")

    log("gating candidate vs its own seed, 1000 games @ 10,000 nodes")
    with open(LOGS / "gate_ablation.log", "w", encoding="utf-8") as fh:
        subprocess.run(
            PY + [str(REPO / "tools/binary_match/gate_nets.py"), str(cand),
                  str(REPO / "training/runs/flywheel/champion.bin"),
                  "--games", "1000", "--nodes", "10000", "--workers", "6",
                  "--engine", env["TITANIUM_ENGINE_BIN"]],
            cwd=str(REPO), env=env, stdout=fh, stderr=subprocess.STDOUT)
    tail = (LOGS / "gate_ablation.log").read_text(encoding="utf-8",
                                                  errors="replace").splitlines()[-6:]
    log("GATE RESULT:")
    for line in tail:
        log("   " + line)
    log("compare against: -61.4 Elo (outcome-only, no arena data) and "
        "-220.9 Elo (blend + arena data)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
