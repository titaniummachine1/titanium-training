#!/usr/bin/env python3
"""Unattended generate -> train -> gate -> promote loop.

Run it and leave it. One cycle is:

  1. GENERATE   self-play games into the canonical DBs, with DAG book openings
                and known-branch temperature. Each ply stores the game outcome
                AND the root score of the search that chose the move.
  2. CACHE      featurize the labels DB into a training cache (outcome sources
                only by default; `*_search` rides along and is blended in by
                label_resolution at lambda 0.25).
  3. TRAIN      from the current champion weights.
  4. GATE       challenger vs champion, same binary, fixed move time, no
                pondering.
  5. PROMOTE    only if the Wilson lower bound clears 0.5.

DESIGN RULE: every stage must prove it did something, or the loop STOPS.

That rule is the whole point. This project spent months on a pipeline where
`match_eval.py` scored games it never played, self-play wrote zero rows, the
opening sampler was fed a startpos move list, a cache finished and never wrote
its meta, and every gate ran at depth 1 because a 20ms floor capped iterative
deepening. Each of those reported success. A loop that runs for two days and
reports progress it did not make is worse than one that halts in ten minutes.

  py -3.12 training/flywheel_loop.py --cycles 50
  sqlite3 training/runs/flywheel/flywheel_metrics.db 'select * from cycle_metrics'
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_TRAINING = Path(__file__).resolve().parent
_REPO = _TRAINING.parent
if str(_TRAINING) not in sys.path:
    sys.path.insert(0, str(_TRAINING))

PY = ["py", "-3.12"]
RUN_DIR = _TRAINING / "runs" / "flywheel"
# Cycle metrics live in the DB, not a .jsonl. No JSON in this pipeline.
METRICS_DB = RUN_DIR / "flywheel_metrics.db"
METRICS_SCHEMA = """
CREATE TABLE IF NOT EXISTS cycle_metrics (
    cycle              INTEGER PRIMARY KEY,
    started            TEXT,
    games_added        INTEGER,
    labels_added       INTEGER,
    sampled_moves      INTEGER,
    left_dag           INTEGER,
    new_prefixes       INTEGER,
    dag_ply7_after     INTEGER,
    cache_positions    INTEGER,
    cache_mode         TEXT,
    holdout_n          INTEGER,
    holdout_agreement  REAL,
    gate_games         INTEGER,
    gate_w             INTEGER,
    gate_l             INTEGER,
    gate_d             INTEGER,
    gate_score         REAL,
    gate_lb95          REAL,
    gate_box_contended INTEGER,
    promoted           INTEGER,
    beat_main          INTEGER,
    beat_main_score    REAL,
    beat_main_lb95     REAL,
    elapsed_sec        REAL,
    halted             TEXT
);
"""


def record_cycle(rec: dict) -> None:
    """Append one cycle to the metrics DB. Unknown keys are ignored, so adding
    a measurement does not require a migration before it can be logged."""
    import sqlite3

    cols = [
        "cycle", "started", "games_added", "labels_added", "sampled_moves",
        "left_dag", "new_prefixes", "dag_ply7_after", "cache_positions",
        "cache_mode", "holdout_n", "holdout_agreement", "gate_games", "gate_w",
        "gate_l", "gate_d", "gate_score", "gate_lb95", "gate_box_contended",
        "promoted", "beat_main", "beat_main_score", "beat_main_lb95",
        "elapsed_sec", "halted",
    ]
    try:
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(METRICS_DB))
        con.executescript(METRICS_SCHEMA)
        vals = []
        for c in cols:
            v = rec.get(c)
            if isinstance(v, bool):
                v = int(v)
            vals.append(v)
        con.execute(
            f"INSERT OR REPLACE INTO cycle_metrics({','.join(cols)}) "
            f"VALUES ({','.join('?' * len(cols))})", vals)
        con.commit()
        con.close()
    except Exception as exc:
        log(f"  WARNING: could not record cycle metrics: {exc}")
CANON = _TRAINING / "data" / "canonical"
GAMES_DB = CANON / "games_turso.db"
LABELS_DB = CANON / "labels_turso.db"
DAG_DIR = CANON / "opening_dag"
# The binary this loop trains AGAINST, pinned to a private copy.
#
# Never point this at engine/target/release/titanium.exe: checking out another
# branch and building -- to produce a main binary for the beat-main gate, say --
# overwrites that path, and the loop would silently switch engines mid-run.
# Feature caches record the engine sha256, so a swap invalidates every cache
# and, worse, mixes features from two encodings.
ENGINE_BIN = _TRAINING / "runs" / "flywheel" / "engine_netbranch.exe"

# Baseline for the "can the branch beat main yet?" check.
MAIN_BIN = _REPO / "tools" / "binary_match" / "bin" / "titanium_main_19408.exe"
MAIN_WEIGHTS = _REPO / "engine" / "src" / "weights" / "net_weights.bin"


class StageFailed(RuntimeError):
    """A stage could not prove it did its job. The loop halts."""


LOG_FILE = RUN_DIR / "loop.log"


def log(msg: str) -> None:
    """Print AND append to loop.log.

    stdout is fully buffered when the loop is piped or run detached -- measured:
    zero bytes reached the pipe while the process was demonstrably alive. For a
    run left going for days, "is it still working?" has to be answerable with
    `tail -f`, so the answer goes to a file that is flushed every line.
    """
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    try:
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
    except Exception:
        pass


def run(cmd: list[str], *, timeout: int, tail: int = 25) -> tuple[int, str]:
    p = subprocess.run(
        cmd, cwd=str(_REPO), capture_output=True, text=True, timeout=timeout,
        env={**os.environ,
             "TRAINING_PREP_ONLY": "0",
             # Generation, featurization and gating must ALL use the branch
             # binary. titanium_training.paths reads this.
             "TITANIUM_ENGINE_BIN": str(ENGINE_BIN)})
    out = (p.stdout or "") + (p.stderr or "")
    return p.returncode, "\n".join(out.splitlines()[-tail:])


def wilson_lb(wins: float, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.0
    p = wins / n
    d = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return (centre - margin) / d


def corpus_counts() -> tuple[int, int]:
    g = sqlite3.connect(f"file:{GAMES_DB}?mode=ro", uri=True)
    games = g.execute("SELECT COUNT(*) FROM games").fetchone()[0]
    g.close()
    l = sqlite3.connect(f"file:{LABELS_DB}?mode=ro", uri=True)
    labels = l.execute("SELECT COUNT(*) FROM labels").fetchone()[0]
    l.close()
    return int(games), int(labels)


def dag_width(ply: int = 6, min_visits: int = 10) -> int:
    """Nodes at `ply` with at least `min_visits`. THE number to watch.

    If this is not rising, generation is not widening the tree and no amount of
    training time will help -- every game is a near-copy of the last.
    """
    try:
        import numpy as np
        from opening_dag import MOVE_ALPHABET, OpeningDag

        d = OpeningDag(DAG_DIR)
        keys = np.asarray(d._keys)
        child = np.asarray(d._child)
        visits = np.asarray(d._visits)
        level = [0]
        for _ in range(ply):
            nxt: list[int] = []
            for n in level:
                lo = n * MOVE_ALPHABET
                a = int(np.searchsorted(keys, lo))
                b = int(np.searchsorted(keys, lo + MOVE_ALPHABET))
                nxt.extend(child[a:b].tolist())
            if not nxt:
                return 0
            level = nxt
        return int((visits[level] >= min_visits).sum())
    except Exception as exc:
        log(f"  (dag width unavailable: {exc})")
        return -1


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------

def foreign_engine_procs() -> int:
    """Engine processes this loop did not start.

    A gate is a TIMED measurement: at 10 ms/move, anything else eating cores
    makes both sides slower, and unevenly. That does not merely add noise, it can
    invert a result -- and a falsified gate promotes a worse net, which is the
    one failure this whole pipeline exists to prevent.
    """
    # Match the ACTUAL binary name, not a guess. The pinned engine is
    # `engine_netbranch.exe`, so a hardcoded "titanium*" filter matched nothing
    # and the guard silently never waited -- the exact failure it exists to
    # prevent, in the guard itself.
    names = {ENGINE_BIN.name.lower(), MAIN_BIN.name.lower(), "titanium.exe"}
    try:
        out = subprocess.run(["tasklist", "/NH"], capture_output=True,
                             text=True, timeout=120).stdout
        count = 0
        for ln in out.splitlines():
            first = ln.strip().split()
            if first and first[0].lower() in names:
                count += 1
        return count
    except Exception:
        # FAIL CLOSED. `tasklist` itself times out when the box is saturated --
        # measured, at exactly the 100% load this guard exists to detect. An
        # `except: return 0` reads that as "all clear" and starts a timed gate on
        # a contended machine, which is the failure it was written to prevent.
        # Report busy instead; the caller waits, then proceeds with the
        # contention recorded in the metrics.
        return 1


def wait_for_quiet_box(max_wait_sec: int = 300) -> dict:
    """Let the box go quiet before a timed measurement.

    Waits rather than halting: a stray process should cost a few minutes, not
    kill a two-day run. If it will not settle, the gate still runs but the
    metrics record says the box was busy, so a surprising result can be
    questioned instead of believed.
    """
    waited = 0
    n = foreign_engine_procs()
    while n > 0 and waited < max_wait_sec:
        if waited == 0:
            log(f"    waiting for {n} foreign engine process(es) to finish "
                f"before timing anything")
        time.sleep(10)
        waited += 10
        n = foreign_engine_procs()
    if n > 0:
        log(f"    WARNING: {n} foreign engine process(es) STILL running; this "
            f"gate is timed on a contended box and may be unreliable")
    elif waited:
        log(f"    box quiet after {waited}s")
    return {"gate_wait_sec": waited, "gate_box_contended": bool(n > 0)}


def stage_generate(games: int, threads: int, move_time: float, champion: Path,
                   previous: Path) -> dict:
    g0, l0 = corpus_counts()
    w0 = dag_width()
    cmd = [*PY, str(_TRAINING / "self_play_overnight.py"),
           "--games", str(games), "--threads", str(threads),
           "--time", str(move_time), "--stream-db",
           "--current", str(champion), "--previous", str(previous)]
    rc, tail = run(cmd, timeout=6 * 3600)
    g1, l1 = corpus_counts()
    w1 = dag_width()
    added_games, added_labels = g1 - g0, l1 - l0

    if rc != 0:
        raise StageFailed(f"generation exited {rc}\n{tail}")
    if added_games <= 0:
        raise StageFailed(
            "generation added ZERO games. The batch ran and stored nothing -- "
            "this is the failure mode that hid for months.\n" + tail)
    if "temperature never fired" in tail:
        raise StageFailed("temperature never fired: games are deterministic "
                          "and this batch is worthless as data.\n" + tail)
    # Pull generation's own summary into the record. It was captured and
    # discarded, so the numbers that say WHETHER exploration is working -- moves
    # sampled per game, games that left the known tree, new prefixes -- were
    # invisible, and "is the tree widening?" could not be answered from the log.
    stats: dict = {}
    for ln in tail.splitlines():
        if "opening exploration:" in ln:
            import re
            m = re.search(r"([\d,]+) sampled moves over ([\d,]+) games", ln)
            if m:
                stats["sampled_moves"] = int(m.group(1).replace(",", ""))
            m = re.search(r"([\d,]+) games left the known DAG", ln)
            if m:
                stats["left_dag"] = int(m.group(1).replace(",", ""))
            m = re.search(r"([\d,]+) new prefixes", ln)
            if m:
                stats["new_prefixes"] = int(m.group(1).replace(",", ""))
    return {"games_added": added_games, "labels_added": added_labels,
            "dag_width_before": w0, "dag_width_after": w1,
            "dag_ply7_after": dag_width(ply=7, min_visits=1), **stats}


def stage_cache(cache_dir: Path, cycle: int, full_every: int = 10) -> dict:
    """Append this cycle's new positions; rebuild in full only occasionally.

    Feature vectors already live on the position rows, so a full rebuild spends
    its time re-reading and re-writing the ENTIRE corpus in order to add one
    cycle's games -- ~10 minutes to add ~3 minutes of new data, growing every
    cycle. Incremental touches only what is new.

    The cost of appending is that an already-cached position keeps the target it
    had; new games shift a repeated position's empirical outcome slightly. A
    full rebuild every `full_every` cycles refreshes them.
    """
    # Full ONLY when there is no usable cache, or every `full_every` cycles to
    # refresh targets. `cycle % full_every == 1` made cycle 1 of every run a
    # full rebuild even with a perfectly good cache sitting there -- re-reading
    # the entire corpus to add one cycle of games, which is the exact work the
    # incremental path exists to avoid.
    have_cache = (cache_dir / "meta.json").is_file() and                  (cache_dir / "positions.bin").is_file() and                  (cache_dir / "row_position_keys.npy").is_file()
    full = (not have_cache) or (cycle > 1 and cycle % full_every == 0)
    cmd = [*PY, str(_TRAINING / "build_cache_from_labels_db.py"),
           "--labels-db", str(LABELS_DB), "--cache-dir", str(cache_dir)]
    cmd += ["--force"] if full else ["--incremental"]
    rc, tail = run(cmd, timeout=6 * 3600)
    meta = cache_dir / "meta.json"
    if rc != 0 or not meta.is_file():
        raise StageFailed(
            f"cache build exited {rc} and meta.json {'exists' if meta.is_file() else 'is MISSING'}. "
            f"A cache without meta.json makes the trainer wait forever.\n{tail}")
    m = json.loads(meta.read_text(encoding="utf-8"))
    if int(m.get("n_total", 0)) <= 0:
        raise StageFailed(f"cache has n_total={m.get('n_total')}\n{tail}")
    return {"cache_positions": int(m["n_total"]), "cache_train": int(m.get("n_train", 0)),
            "cache_mode": "full" if full else "incremental"}


def stage_train(cache_dir: Path, out_dir: Path, seed_weights: Path,
                epochs: int, lr: float, batch: int) -> dict:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [*PY, "-u", str(_TRAINING / "titanium_training" / "training" / "trainer.py"),
           "--cache-dir", str(cache_dir), "--out-dir", str(out_dir),
           "--weights", str(seed_weights), "--qat", "--cpu",
           "--epochs", str(epochs), "--batch", str(batch), "--lr", str(lr),
           "--val-split", "0.05", "--min-val", "64", "--seed", "1"]
    rc, tail = run(cmd, timeout=12 * 3600)
    cand = out_dir / "net_weights_best.bin"
    if rc != 0 or not cand.is_file():
        raise StageFailed(f"training exited {rc}; candidate "
                          f"{'exists' if cand.is_file() else 'MISSING'}\n{tail}")
    return {"candidate": str(cand)}


def stage_gate(candidate: Path, champion: Path, games: int, move_time: float,
               workers: int, out_dir: Path, seed: int) -> dict:
    cmd = [*PY, str(_REPO / "tools" / "binary_match" / "parallel_engine_match.py"),
           "--engine-a", "titanium-v19", "--engine-b", "titanium-v19",
           "--engine-bin-a", str(ENGINE_BIN), "--engine-bin-b", str(ENGINE_BIN),
           "--weights-a", str(candidate), "--weights-b", str(champion),
           "--games", str(games), "--fixed-movetime-sec", str(move_time),
           "--workers", str(workers), "--shard-count", "1", "--shard-offset", "0",
           "--shard-span", "1", "--seed", str(seed), "--no-early-elimination",
           "--out-dir", str(out_dir)]
    rc, tail = run(cmd, timeout=12 * 3600, tail=6)
    status = out_dir / "status.json"
    if not status.is_file():
        raise StageFailed(f"gate produced no status.json (exit {rc})\n{tail}")
    st = json.loads(status.read_text(encoding="utf-8"))
    w = int(st.get("wins_a", st.get("a_wins", 0)) or 0)
    l = int(st.get("losses_a", st.get("b_wins", 0)) or 0)
    d = int(st.get("draws", 0) or 0)
    n = w + l + d
    if n == 0:
        raise StageFailed(
            "gate played ZERO decided games. A gate that scores nothing is the "
            "match_eval.py failure repeating.\n" + tail)
    if st.get("ponder_a") or st.get("ponder_b"):
        raise StageFailed(f"pondering was ON during the gate: {st}")
    score = (w + 0.5 * d) / n
    return {"gate_games": n, "gate_w": w, "gate_l": l, "gate_d": d,
            "gate_score": round(score, 4), "gate_lb95": round(wilson_lb(w + 0.5 * d, n), 4)}


def stage_beat_main(champion: Path, games: int, move_time: float, workers: int,
                   out_dir: Path, seed: int) -> dict:
    """Branch engine + its champion net vs MAIN engine + main's net.

    This is the question that decides a merge, and it is NOT the same as the
    per-cycle gate. The cycle gate holds the binary fixed and varies the net, so
    it measures the net alone. This varies both, because that is what merging
    the branch into main actually ships.
    """
    if not MAIN_BIN.is_file():
        return {"beat_main": None, "beat_main_note": f"missing {MAIN_BIN.name}"}
    cmd = [*PY, str(_REPO / "tools" / "binary_match" / "parallel_engine_match.py"),
           "--engine-a", "titanium-v19", "--engine-b", "titanium-v19",
           "--engine-bin-a", str(ENGINE_BIN), "--engine-bin-b", str(MAIN_BIN),
           "--weights-a", str(champion), "--weights-b", str(MAIN_WEIGHTS),
           "--games", str(games), "--fixed-movetime-sec", str(move_time),
           "--workers", str(workers), "--shard-count", "1", "--shard-offset", "0",
           "--shard-span", "1", "--seed", str(seed), "--no-early-elimination",
           "--out-dir", str(out_dir)]
    rc, tail = run(cmd, timeout=12 * 3600, tail=6)
    status = out_dir / "status.json"
    if not status.is_file():
        return {"beat_main": None, "beat_main_note": f"no status.json (exit {rc})"}
    st = json.loads(status.read_text(encoding="utf-8"))
    w = int(st.get("wins_a", st.get("a_wins", 0)) or 0)
    l = int(st.get("losses_a", st.get("b_wins", 0)) or 0)
    d = int(st.get("draws", 0) or 0)
    n = w + l + d
    if n == 0:
        return {"beat_main": None, "beat_main_note": "zero decided games"}
    lb = wilson_lb(w + 0.5 * d, n)
    return {"beat_main_games": n, "beat_main_score": round((w + 0.5 * d) / n, 4),
            "beat_main_lb95": round(lb, 4), "beat_main": bool(lb > 0.5)}


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cycles", type=int, default=50)
    ap.add_argument("--games-per-cycle", type=int, default=3000)
    ap.add_argument("--gen-threads", type=int, default=8)
    ap.add_argument("--gen-move-time", type=float, default=0.05,
                    help="Seconds per move during generation. Higher = better "
                         "labels (deeper search behind every *_search value).")
    ap.add_argument("--gate-games", type=int, default=1000)
    ap.add_argument("--gate-move-time", type=float, default=0.01)
    ap.add_argument("--gate-workers", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--champion", type=Path,
                    default=_TRAINING / "runs" / "wide" / "net_h64.bin",
                    help="Champion seed. The h=64 widened net, NOT the shipped "
                         "h=32 blob: int16 exists to make this width affordable, "
                         "and seeding from h=32 trains the old architecture and "
                         "leaves the 121 walls-in-hand rows at h=32.")
    ap.add_argument("--promote-lb", type=float, default=0.5)
    ap.add_argument("--beat-main-games", type=int, default=1000,
                    help="Games for the branch-vs-main check after a promotion.")
    args = ap.parse_args()

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    champion = RUN_DIR / "champion.bin"
    if not champion.is_file():
        shutil.copy2(args.champion, champion)
        log(f"champion seeded from {args.champion}")
    previous = RUN_DIR / "previous.bin"
    if not previous.is_file():
        shutil.copy2(champion, previous)

    if not ENGINE_BIN.is_file():
        log(f"FATAL: engine binary missing at {ENGINE_BIN}")
        return 2
    if not DAG_DIR.is_dir():
        log(f"FATAL: opening DAG missing at {DAG_DIR}. Build it first:")
        log("  py -3.12 training/opening_dag.py --rebuild")
        return 2

    # PREFLIGHT: pin the engine identity for the whole run.
    #
    # Every feature cache records the sha256 of the binary that featurized it,
    # and the trainer refuses a cache built by a different binary. That guard is
    # right -- features from two different engines are not comparable -- but it
    # means a rebuilt engine silently invalidates every existing cache. Rather
    # than let the loop discover that mid-cycle, stamp the CURRENT binary once,
    # here, loudly, and build every cache in this run against it.
    from titanium_training.validation.engine_identity import (
        binary_stamp, load_expected_stamp, write_expected_stamp,
    )

    current = binary_stamp(ENGINE_BIN)
    expected = load_expected_stamp() or {}
    if expected.get("sha256") != current["sha256"]:
        log(f"engine stamp CHANGED: {str(expected.get('sha256'))[:12]} -> "
            f"{current['sha256'][:12]}")
        log("  re-stamping; caches built before this run are now invalid by design")
        write_expected_stamp(current)
    else:
        log(f"engine stamp OK: {current['sha256'][:12]}")

    promotions = 0
    for cycle in range(1, args.cycles + 1):
        t0 = time.time()
        rec: dict = {"cycle": cycle, "started": datetime.now(timezone.utc).isoformat()}
        log(f"===== cycle {cycle}/{args.cycles} =====")
        try:
            log(f"  generate {args.games_per_cycle} games @ {args.gen_move_time*1000:.0f}ms ...")
            rec |= stage_generate(args.games_per_cycle, args.gen_threads,
                                  args.gen_move_time, champion, previous)
            log(f"    +{rec['games_added']:,} games, +{rec['labels_added']:,} labels")
            log(f"    exploration: {rec.get('sampled_moves','?')} sampled moves, "
                f"{rec.get('left_dag','?')} games left the tree, "
                f"{rec.get('new_prefixes','?')} new prefixes; "
                f"tree ply7={rec.get('dag_ply7_after','?')} (widening is here, "
                f"NOT plies 1-6 which the book only replays)")

            log("  build cache ...")
            rec |= stage_cache(RUN_DIR / "cache", cycle)
            log(f"    {rec['cache_positions']:,} positions")

            log("  train ...")
            rec |= stage_train(RUN_DIR / "cache", RUN_DIR / f"train_c{cycle}",
                               champion, args.epochs, args.lr, args.batch)

            # Drift probe BEFORE the gate: agreement with real outcomes on a
            # frozen set of positions from sources Titanium never generated.
            # Validation loss cannot see this -- val comes from the same corpus,
            # which gains ~2,800 self-play games a cycle while the external data
            # stays fixed. A net quietly overfitting its own play keeps a healthy
            # val loss the whole way down.
            try:
                from holdout_check import agreement as _holdout
                rec |= _holdout(Path(rec["candidate"]))
                log(f"    independent holdout: {rec.get('holdout_agreement')} "
                    f"on {rec.get('holdout_n')} positions "
                    f"(falling while the corpus grows = drifting toward self-play)")
            except Exception as exc:
                log(f"    holdout check unavailable: {exc}")

            rec |= wait_for_quiet_box()
            log(f"  gate {args.gate_games} games @ {args.gate_move_time*1000:.0f}ms, "
                f"{args.gate_workers} workers, no pondering ...")
            rec |= stage_gate(Path(rec["candidate"]), champion, args.gate_games,
                              args.gate_move_time, args.gate_workers,
                              RUN_DIR / f"gate_c{cycle}", 1337 + cycle)
            log(f"    score={rec['gate_score']}  lb95={rec['gate_lb95']}  "
                f"({rec['gate_w']}W {rec['gate_l']}L {rec['gate_d']}D)")

            if rec["gate_lb95"] > args.promote_lb:
                shutil.copy2(champion, previous)
                shutil.copy2(rec["candidate"], champion)
                promotions += 1
                rec["promoted"] = True
                log(f"    PROMOTED (lb95 {rec['gate_lb95']} > {args.promote_lb}). "
                    f"total promotions: {promotions}")
                # A new champion is worth asking the merge question about.
                wait_for_quiet_box()
                log(f"  beat-main check: branch+champion vs main ...")
                rec |= stage_beat_main(champion, args.beat_main_games,
                                       args.gate_move_time, args.gate_workers,
                                       RUN_DIR / f"beatmain_c{cycle}", 7000 + cycle)
                if rec.get("beat_main"):
                    log(f"    *** BRANCH BEATS MAIN *** score={rec['beat_main_score']} "
                        f"lb95={rec['beat_main_lb95']} over {rec['beat_main_games']} games")
                    log("    -> ready to merge net/pre-retrain-inputs into main")
                    (RUN_DIR / "BEATS_MAIN.txt").write_text(
                        "\n".join(f"{k}={v}" for k, v in sorted(rec.items())),
                        encoding="utf-8")
                else:
                    log(f"    not yet: {rec.get('beat_main_score')} "
                        f"lb95={rec.get('beat_main_lb95')} {rec.get('beat_main_note','')}")
            else:
                rec["promoted"] = False
                log("    not promoted; champion unchanged")

        except StageFailed as exc:
            rec["halted"] = str(exc)
            rec["elapsed_sec"] = round(time.time() - t0, 1)
            record_cycle(rec)
            log("STOPPED -- a stage could not prove it did its job:")
            log(str(exc))
            log(f"metrics: {METRICS_DB}")
            return 1
        except subprocess.TimeoutExpired as exc:
            rec["halted"] = f"timeout: {exc}"
            record_cycle(rec)
            log(f"STOPPED -- stage timed out: {exc}")
            return 1

        rec["elapsed_sec"] = round(time.time() - t0, 1)
        rec["promotions_total"] = promotions
        record_cycle(rec)
        log(f"  cycle done in {rec['elapsed_sec']/60:.1f} min")

    log(f"finished {args.cycles} cycles, {promotions} promotions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
