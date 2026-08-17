"""Train + gate a list of variants against ONE fixed cache. No generation.

A flywheel cycle costs ~100 minutes, of which ~70 is self-play generation and
~25 is a cache rebuild -- neither of which changes when the question is "does
this TRAINING setting produce a stronger net?". This harness skips both: it
trains each variant from the same seed weights on the same cache and gates each
candidate against the same champion with the same match seed, so the only thing
that differs between two rows is the trainer arguments named in the variant.

Cost is ~12 minutes per variant instead of ~100.

    py -3.12 training/train_gate_ab.py --variants baseline,phase_cap
    py -3.12 training/train_gate_ab.py --list

Results append to `ab_results` in flywheel_metrics.db and to ab.log. Every stage
still has to prove it worked -- `stage_train` and `stage_gate` are imported from
flywheel_loop unchanged, including the "gate played ZERO decided games" check
that caught the harness which never played a game.

DO NOT run this while the flywheel loop is in its own gate stage: both would
take 8 worker processes and each would measure a machine under contention rather
than a net. `--wait-for-idle` blocks until no gate is running.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

_TRAINING = Path(__file__).resolve().parent
if str(_TRAINING) not in sys.path:
    sys.path.insert(0, str(_TRAINING))

import flywheel_loop as fw

RUN_DIR = fw.RUN_DIR
AB_DIR = RUN_DIR / "ab"
LOG_FILE = AB_DIR / "ab.log"

# Each variant is ONLY a list of extra trainer flags. Everything else -- cache,
# seed weights, gate opponent, gate seed, engine binary -- is held fixed by the
# harness, which is what makes two rows comparable.
VARIANTS: dict[str, list[str]] = {
    # The control: raw 0/1 targets, flat LR. This is exactly what cycles 1-3 ran
    # (0.4815 / 0.4695 / 0.4750), re-run on THIS cache so the comparison is not
    # confounded by corpus size.
    "baseline":      [],
    # The phase target cap. MEASURED WORSE (gate 0.4245 vs 0.475) -- kept only
    # so the A/B can be reproduced, not as a candidate.
    "phase_cap":     ["--phase-cap"],
    # Cosine schedule + warmup on raw targets. The loop has always run a flat
    # 5e-5 with no annealing; this is the next untested lever.
    "cosine":        ["--schedule", "cosine", "--warmup-steps", "300"],
}


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    AB_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()


AB_SCHEMA = """
CREATE TABLE IF NOT EXISTS ab_results (
    started      TEXT,
    variant      TEXT,
    trainer_args TEXT,
    cache_dir    TEXT,
    cache_rows   INTEGER,
    seed_weights TEXT,
    epochs       INTEGER,
    lr           REAL,
    gate_games   INTEGER,
    gate_w       INTEGER,
    gate_l       INTEGER,
    gate_d       INTEGER,
    gate_score   REAL,
    gate_lb95    REAL,
    elapsed_sec  REAL,
    PRIMARY KEY (started, variant)
);
"""


def record(rec: dict) -> None:
    try:
        con = sqlite3.connect(str(fw.METRICS_DB))
        con.executescript(AB_SCHEMA)
        cols = [c for c in rec if c in {
            "started", "variant", "trainer_args", "cache_dir", "cache_rows",
            "seed_weights", "epochs", "lr", "gate_games", "gate_w", "gate_l",
            "gate_d", "gate_score", "gate_lb95", "elapsed_sec"}]
        con.execute(
            f"INSERT OR REPLACE INTO ab_results({','.join(cols)}) "
            f"VALUES ({','.join('?' * len(cols))})", [rec[c] for c in cols])
        con.commit()
        con.close()
    except Exception as exc:
        log(f"  WARNING: could not record result: {exc}")


def gate_in_progress() -> bool:
    """True while a parallel_engine_match is running anywhere on the box."""
    import subprocess
    try:
        out = subprocess.run(
            ["wmic", "process", "get", "CommandLine"],
            capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return False
    return "parallel_engine_match.py" in out


def stage_train_with(cache_dir: Path, out_dir: Path, seed_weights: Path,
                     epochs: int, lr: float, batch: int,
                     extra: list[str]) -> dict:
    """`fw.stage_train` with extra trainer flags appended.

    Deliberately a copy of the command rather than a monkeypatch: if
    flywheel_loop's training command changes, this one should be updated to
    match on purpose, not silently inherit a different experiment.
    """
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [*fw.PY, "-u",
           str(_TRAINING / "titanium_training" / "training" / "trainer.py"),
           "--cache-dir", str(cache_dir), "--out-dir", str(out_dir),
           "--weights", str(seed_weights), "--qat", "--cpu",
           "--epochs", str(epochs), "--batch", str(batch), "--lr", str(lr),
           "--val-split", "0.05", "--min-val", "64", "--seed", "1", *extra]
    rc, tail = fw.run(cmd, timeout=12 * 3600)
    cand = out_dir / "net_weights_best.bin"
    if rc != 0 or not cand.is_file():
        raise fw.StageFailed(
            f"training exited {rc}; candidate "
            f"{'exists' if cand.is_file() else 'MISSING'}\n{tail}")
    # Proof the flag actually reached the trainer, rather than being silently
    # dropped by an argparse rename. An unread flag is how this project once ran
    # two 'different' binaries that were the same engine.
    if "phase target cap" not in tail:
        log("    NOTE: trainer tail did not echo the phase-cap line "
            "(tail is only the last 25 lines; check the full log if unsure)")
    return {"candidate": str(cand), "train_tail": tail}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default="baseline,phase_cap",
                    help="comma-separated names from VARIANTS")
    ap.add_argument("--list", action="store_true", help="print variants and exit")
    ap.add_argument("--cache-dir", default=str(RUN_DIR / "cache"))
    ap.add_argument("--seed-weights", default=str(RUN_DIR / "champion.bin"),
                    help="both the training seed AND the gate opponent")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    # Matches flywheel_loop's own defaults (--batch 256, --epochs 2, --lr 5e-5)
    # so a row here is comparable to a loop cycle, not just to other rows here.
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--gate-games", type=int, default=1000)
    ap.add_argument("--gate-move-time", type=float, default=0.01)
    ap.add_argument("--gate-workers", type=int, default=8)
    ap.add_argument("--gate-seed", type=int, default=1341,
                    help="held fixed across variants on purpose. Defaults to the "
                         "flywheel's own cycle-4 seed (1337+cycle) so a variant "
                         "here plays the SAME openings and pairings as that "
                         "cycle -- a paired comparison, not an independent one.")
    ap.add_argument("--wait-for-idle", action="store_true",
                    help="block until no other gate is running")
    args = ap.parse_args()

    if args.list:
        for name, extra in VARIANTS.items():
            print(f"  {name:<12} {' '.join(extra) or '(loop defaults)'}")
        return 0

    names = [n.strip() for n in args.variants.split(",") if n.strip()]
    unknown = [n for n in names if n not in VARIANTS]
    if unknown:
        print(f"unknown variants: {unknown}. Known: {list(VARIANTS)}")
        return 2

    cache_dir = Path(args.cache_dir)
    meta = cache_dir / "meta.json"
    if not meta.is_file():
        print(f"ERROR: {meta} missing -- the cache is absent or still building. "
              f"A trainer pointed at a cache without meta.json waits forever.")
        return 2
    cache_rows = int(json.loads(meta.read_text(encoding="utf-8"))["n_total"])

    seed_weights = Path(args.seed_weights)
    if not seed_weights.is_file():
        print(f"ERROR: seed weights {seed_weights} missing")
        return 2

    AB_DIR.mkdir(parents=True, exist_ok=True)
    log(f"cache {cache_dir} ({cache_rows:,} rows), seed {seed_weights.name}, "
        f"{len(names)} variant(s): {', '.join(names)}")
    log(f"gate: {args.gate_games} games @ {args.gate_move_time*1000:.0f}ms, "
        f"{args.gate_workers} workers, seed {args.gate_seed}, opponent = seed weights")

    if args.wait_for_idle:
        while gate_in_progress():
            log("  another gate is running; waiting 60s (a contended gate "
                "measures the box, not the net)")
            time.sleep(60)

    for name in names:
        extra = VARIANTS[name]
        started = datetime.now().isoformat(timespec="seconds")
        t0 = time.time()
        rec = {"started": started, "variant": name,
               "trainer_args": " ".join(extra), "cache_dir": str(cache_dir),
               "cache_rows": cache_rows, "seed_weights": str(seed_weights),
               "epochs": args.epochs, "lr": args.lr}
        log(f"===== {name} =====  trainer args: {' '.join(extra) or '(defaults)'}")
        try:
            log("  train ...")
            tr = stage_train_with(cache_dir, AB_DIR / f"train_{name}",
                                  seed_weights, args.epochs, args.lr,
                                  args.batch, extra)
            log("  gate ...")
            g = fw.stage_gate(Path(tr["candidate"]), seed_weights,
                              args.gate_games, args.gate_move_time,
                              args.gate_workers, AB_DIR / f"gate_{name}",
                              args.gate_seed)
            rec |= g
            rec["elapsed_sec"] = round(time.time() - t0, 1)
            log(f"    score={rec['gate_score']}  lb95={rec['gate_lb95']}  "
                f"({rec['gate_w']}W {rec['gate_l']}L {rec['gate_d']}D)  "
                f"in {rec['elapsed_sec']/60:.1f} min")
            verdict = ("BEATS its seed" if rec["gate_lb95"] > 0.5 else
                       "not proven better" if rec["gate_score"] >= 0.5 else
                       "WORSE than its seed")
            log(f"    verdict: {verdict}")
        except fw.StageFailed as exc:
            rec["elapsed_sec"] = round(time.time() - t0, 1)
            log(f"  STAGE FAILED: {exc}")
        record(rec)

    log(f"done. results: sqlite3 \"{fw.METRICS_DB}\" 'select variant,gate_score,"
        f"gate_lb95,cache_rows from ab_results order by started'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
