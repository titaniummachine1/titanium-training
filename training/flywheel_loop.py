#!/usr/bin/env python3
"""Unattended generate -> train -> gate -> promote loop.

Run it and leave it. One cycle is:

  1. GENERATE   self-play games into the canonical DBs, with DAG book openings
                and known-branch temperature. Each ply stores the game outcome
                AND the root score of the search that chose the move.
  2. CACHE      featurize the labels DB into a training cache (outcome sources
                only by default; `*_search` rides along and is blended in by
                label_resolution at lambda 0.25).
  3. TRAIN      from the ladder's training seed -- the champion, or the last
                candidate when a lineage is being given patience.
  4. GAUNTLET   challenger vs the champion first, then down the ladder, same
                binary, a fixed NODE budget, no pondering.
  5. PROMOTE    dethrone the champion on +5 Elo; earn a pool seat by beating
                any lower rung; beat nobody and the candidate still becomes the
                next cycle's seed until patience runs out.

Promotion used to be `wilson_lb95 > 0.5`, which over 1000 games means a proven
+21 Elo in ONE cycle, and a candidate that missed it was deleted so the next
cycle retrained from the same champion. Three cycles in a row rejected, no
progress kept. See `ladder.py` for what replaced it and why.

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
import itertools
import json
import math
import os
import threading
from collections import deque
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

import ladder as ladder_mod  # noqa: E402  (needs _TRAINING on sys.path first)
from ladder import FAIL, NEEDS_CONFIRM, PASS, Ladder, rung_verdict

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
    gate_nodes         INTEGER,
    gate_opponent      TEXT,
    admitted_by        TEXT,
    gate_elo           REAL,
    gauntlet_rungs     INTEGER,
    outcome            TEXT,
    pool_size          INTEGER,
    champion_sha       TEXT,
    seed_sha           TEXT,
    patience_fails     INTEGER,
    champion_rating    REAL,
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
        "gate_nodes", "gate_opponent", "admitted_by", "gate_elo",
        "gauntlet_rungs", "outcome",
        "pool_size", "champion_sha", "seed_sha", "patience_fails",
        "champion_rating",
        "promoted", "beat_main", "beat_main_score", "beat_main_lb95",
        "elapsed_sec", "halted",
    ]
    try:
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(METRICS_DB))
        con.executescript(METRICS_SCHEMA)
        # CREATE TABLE IF NOT EXISTS does nothing to a table that already has
        # rows, so a run started before the ladder existed keeps the old six
        # columns and every INSERT below fails on "no such column". Losing the
        # metrics is not fatal to the run, which is worse -- it hides for
        # cycles. Add whatever is missing instead.
        have = {r[1] for r in con.execute("PRAGMA table_info(cycle_metrics)")}
        for name, decl in (("gate_nodes", "INTEGER"), ("gate_opponent", "TEXT"),
                           ("admitted_by", "TEXT"),
                           ("gate_elo", "REAL"), ("gauntlet_rungs", "INTEGER"),
                           ("outcome", "TEXT"), ("pool_size", "INTEGER"),
                           ("champion_sha", "TEXT"), ("seed_sha", "TEXT"),
                           ("patience_fails", "INTEGER"),
                           ("champion_rating", "REAL")):
            if name not in have:
                con.execute(f"ALTER TABLE cycle_metrics ADD COLUMN {name} {decl}")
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


def cycle_numbers(cycles: int, start: int = 1):
    if cycles < 0:
        raise ValueError("cycles must be non-negative; 0 means unlimited")
    if start < 1:
        raise ValueError("cycle start must be positive")
    return (itertools.count(start) if cycles == 0
            else range(start, start + cycles))


def next_cycle_number() -> int:
    """Resume the last interrupted cycle, otherwise advance past completed work."""
    if not METRICS_DB.is_file():
        return 1
    try:
        con = sqlite3.connect(str(METRICS_DB))
        row = con.execute(
            "SELECT cycle, halted FROM cycle_metrics ORDER BY cycle DESC LIMIT 1"
        ).fetchone()
        con.close()
    except sqlite3.Error as exc:
        log(f"WARNING: cycle state unavailable ({exc}); starting at cycle 1")
        return 1
    if row is None:
        return 1
    cycle, halted = int(row[0]), row[1]
    return cycle if halted else cycle + 1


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
    """Run a stage while streaming child output into the durable loop log."""
    p = subprocess.Popen(
        cmd, cwd=str(_REPO), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
        env={**os.environ,
             "TRAINING_PREP_ONLY": "0",
             # Generation, featurization and gating must ALL use the branch
             # binary. titanium_training.paths reads this.
             "TITANIUM_ENGINE_BIN": str(ENGINE_BIN)})
    recent: deque[str] = deque(maxlen=tail)

    def drain() -> None:
        assert p.stdout is not None
        for line in p.stdout:
            text = line.rstrip()
            if text:
                recent.append(text)
                log(f"  [stage] {text}")

    reader = threading.Thread(target=drain, name="flywheel-stage-log", daemon=True)
    reader.start()
    deadline = time.monotonic() + timeout
    while reader.is_alive():
        if time.monotonic() >= deadline:
            p.kill()
            reader.join(timeout=5)
            raise subprocess.TimeoutExpired(cmd, timeout, output="\n".join(recent))
        reader.join(timeout=0.2)
    rc = p.wait()
    reader.join()
    return rc, "\n".join(recent)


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


def dag_nodes_total() -> int:
    """Total nodes stored in the opening DAG, any ply, any visit count.

    Exists to prove a save actually landed. On Windows the worker mmaps blocked
    the rmtree/rename, so ~500 new lines per cycle were written to `.tmp` and
    silently discarded -- generation reported "507 new prefixes" for four
    straight cycles while the tree never grew by one node. A per-ply width can
    legitimately stay flat; the TOTAL cannot, if anything was really stored.
    """
    try:
        import numpy as np
        from opening_dag import OpeningDag

        return int(np.asarray(OpeningDag(DAG_DIR)._keys).size)
    except Exception as exc:
        log(f"  (dag node count unavailable: {exc})")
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
                   previous: Path, gen_nodes: int | None = None) -> dict:
    g0, l0 = corpus_counts()
    w0 = dag_width()
    nodes0 = dag_nodes_total()
    # Budget: nodes if given, else the clock. Nodes is preferred for generation
    # because 8 workers on a loaded box get fewer nodes per move at a fixed time,
    # so label quality would silently track machine load; a node budget is
    # load-invariant and every game in the corpus gets the same search.
    budget = (["--nodes", str(gen_nodes)] if gen_nodes
              else ["--time", str(move_time)])
    cmd = [*PY, str(_TRAINING / "self_play_overnight.py"),
           "--games", str(games), "--threads", str(threads),
           *budget, "--stream-db",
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
    # A reported new prefix that did not reach the DAG is worse than useless: the
    # log says exploration is working, the tree is frozen, and every later cycle
    # regenerates the same games. Prove the save landed.
    nodes1 = dag_nodes_total()
    new_prefixes = int(stats.get("new_prefixes") or 0)
    if nodes0 >= 0 and nodes1 >= 0:
        log(f"    dag nodes {nodes0:,} -> {nodes1:,} (+{nodes1 - nodes0:,})")
        if new_prefixes >= 100 and nodes1 <= nodes0:
            raise StageFailed(
                f"generation reported {new_prefixes:,} new prefixes but the DAG "
                f"still holds {nodes1:,} nodes ({nodes0:,} before).\n"
                f"The save did not land -- on Windows a worker mmap blocks the "
                f"rename and the new lines go to .tmp and are discarded. The "
                f"tree cannot widen, so the next cycles would regenerate the "
                f"same games. Fix the save before generating more.")

    return {"games_added": added_games, "labels_added": added_labels,
            "dag_width_before": w0, "dag_width_after": w1,
            "dag_nodes_before": nodes0, "dag_nodes_after": nodes1,
            "dag_ply7_after": dag_width(ply=7, min_visits=1), **stats}


def stage_cache(cache_dir: Path, cycle: int) -> dict:
    """Append this cycle's new positions. Never rebuilds an existing cache.

    Feature vectors already live on the position rows, so a full rebuild spends
    its time re-reading and re-writing the ENTIRE corpus in order to add one
    cycle's games -- ~10 minutes to add ~3 minutes of new data, growing every
    cycle. Incremental touches only what is new.

    The cost of appending is that an already-cached position keeps the target it
    had; new games shift a repeated position's empirical outcome slightly. That
    drift is accepted. It is NOT worth a corpus-wide re-featurization to correct,
    and the loop no longer schedules one -- see the comment below.
    """
    # Full ONLY when there is no usable cache. There is no periodic full
    # rebuild any more, and this loop must never ask for one.
    #
    # It used to rebuild every `full_every` cycles to refresh the targets of
    # positions that recur in later games, passing `--force --rebuild-features`
    # to satisfy the builder's confirmation guard. That is the one thing hard
    # rule 7 forbids: it re-computes ~2.3M feature vectors, which are a PURE
    # FUNCTION of the record and never change, in order to rewrite `fv[0]`.
    # Paying a 25+ minute corpus-wide re-featurization to refresh a single
    # float per row is not a trade-off, it is the bug the rule was written
    # about -- and scheduling it made it arrive unattended, at 3am, in a run
    # nobody was watching. A target refresh, if it is ever wanted, is a
    # deliberate hand-run command and a targets-only code path.
    have_cache = (cache_dir / "meta.json").is_file() and                  (cache_dir / "positions.bin").is_file() and                  (cache_dir / "row_position_keys.npy").is_file()
    full = not have_cache
    cmd = [*PY, str(_TRAINING / "build_cache_from_labels_db.py"),
           "--labels-db", str(LABELS_DB), "--cache-dir", str(cache_dir)]
    if full:
        # Only reachable with NO cache on disk, where there is nothing to
        # recompute because there is nothing stored yet.
        cmd += ["--force", "--rebuild-features"]
    else:
        cmd += ["--incremental"]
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


def training_seconds(out_dir: Path) -> tuple[float, int]:
    """Seconds the trainer reports it spent training, and how many epochs.

    Read from the trainer's own `epoch_diagnostics_*.json`, so it is the
    optimizer's measurement rather than the stage's wall clock.
    """
    total = 0.0
    n = 0
    for p in sorted(out_dir.glob("epoch_diagnostics_*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        total += float(d.get("train_seconds") or 0.0)
        total += float(d.get("val_seconds") or 0.0)
        n += 1
    return total, n


def assert_training_dominated(out_dir: Path, stage_seconds: float) -> dict:
    """Refuse a 'training' stage that mostly did not train.

    Cycle 1's train stage took 2,688 s. Its own diagnostics say 61 s + 31 s of
    that was training; the other 43 MINUTES was re-featurizing 400k positions
    the corpus had already featurized. Nothing failed, nothing warned, and the
    number was read for weeks as "training is slow". A stage that spends its
    time somewhere other than the optimizer now says so and stops.
    """
    train_s, n_ep = training_seconds(out_dir)
    if n_ep == 0:
        log("    WARNING: no epoch_diagnostics_*.json -- cannot verify the stage "
            "spent its time training")
        return {"train_seconds": None, "train_time_share": None}
    share = train_s / stage_seconds if stage_seconds > 0 else 1.0
    log(f"    training {train_s:.0f}s of {stage_seconds:.0f}s stage "
        f"({share:.0%}) over {n_ep} epoch(s)")
    if share < 0.20:
        raise StageFailed(
            f"only {share:.0%} of the {stage_seconds:.0f}s train stage was "
            f"training ({train_s:.0f}s over {n_ep} epochs).\n"
            f"The rest went somewhere else -- featurization, loading or an "
            f"engine call. Feature vectors are a pure function of the record "
            f"and are computed ONCE, ever; a train stage that recomputes them "
            f"is broken, not slow. Find where the time went before running "
            f"more cycles.")
    if share < 0.50:
        log(f"    WARNING: {1 - share:.0%} of the train stage was not training. "
            f"Expected for a cold 12 GB memmap, suspicious otherwise.")
    return {"train_seconds": round(train_s, 1),
            "train_time_share": round(share, 4)}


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
    _t0 = time.time()
    rc, tail = run(cmd, timeout=12 * 3600)
    _stage_s = time.time() - _t0
    cand = out_dir / "net_weights_best.bin"
    if rc != 0 or not cand.is_file():
        raise StageFailed(f"training exited {rc}; candidate "
                          f"{'exists' if cand.is_file() else 'MISSING'}\n{tail}")
    return {"candidate": str(cand),
            **assert_training_dominated(out_dir, _stage_s)}


def prepare_match_dir(out_dir: Path, identity: dict) -> bool:
    """Make `out_dir` safe to run a match in. Returns True if a resume is legitimate.

    parallel_engine_match.py RESUMES from results_shard_*.jsonl left in its
    out-dir. That is correct after a crash and catastrophic otherwise: on
    2026-08-18 a re-run of train_gate_ab reported 485W/514L in 0.5 SECONDS with
    "resumed_games": 1000, having replayed nothing -- it re-reported the previous
    run's games as this run's result, with a plausible duration in the log.

    That time it was harmless (deterministic training, byte-identical nets, so
    the resumed score was the right score). The failure it hides is not: run a
    DIFFERENT net into the same directory -- which is exactly what an A/B does,
    one dir per variant name, re-run after every change -- and it reports the old
    net's score as the new one's. A byte-identical-WEIGHTS check cannot catch it;
    the weights differ, it is the GAMES that are stale.

    So a resume is allowed only when the run being resumed is provably the SAME
    measurement. `identity` should name everything that changes the answer: both
    weight files, the engine binary, and the match parameters.
    """
    id_file = out_dir / "match_identity.json"
    prior = None
    if out_dir.is_dir():
        if id_file.is_file():
            try:
                prior = json.loads(id_file.read_text(encoding="utf-8"))
            except Exception:
                prior = None
        if prior != identity:
            stale = sorted(out_dir.glob("results_shard_*.jsonl")) + \
                    sorted(out_dir.glob("status.json"))
            if stale:
                why = "no match_identity.json" if prior is None else "identity changed"
                print(f"    discarding {len(stale)} stale match file(s) in "
                      f"{out_dir.name} ({why}) -- they were played by a "
                      f"different net/engine/seed, and resuming them would "
                      f"report that run's score as this one's", flush=True)
            for p in stale:
                p.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)
    id_file.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    return prior == identity


def budget_args(nodes: int | None, move_time: float | None) -> list[str]:
    """Search budget for one ply of a match. Nodes when given, else the clock.

    A node budget is load-invariant: 8 workers on a busy box each get fewer
    nodes per move at a fixed 10 ms, so a timed gate silently measures machine
    load as well as net strength, and the loop has to idle waiting for the box
    to go quiet before it can believe anything. Nodes removes that whole class
    of error -- the same 10,000 nodes is the same search on any machine.
    """
    if nodes:
        return ["--fixed-nodes", str(int(nodes))]
    return ["--fixed-movetime-sec", str(move_time)]


def budget_label(nodes: int | None, move_time: float | None) -> str:
    return f"nodes:{int(nodes)}" if nodes else f"movetime:{move_time}"


def play_match(a_weights: Path, b_weights: Path, games: int, workers: int,
               out_dir: Path, seed: int, nodes: int | None,
               move_time: float | None) -> "ladder_mod.MatchResult":
    """One block of games, A = challenger, B = opponent. Guards, then the score.

    Every guard here is a failure this project actually shipped: a gate that
    scored a previous run's games, a gate at depth 1, a gate between two
    byte-identical nets, and a node budget that was silently ignored.
    """
    import hashlib

    def _sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    if not a_weights.is_file() or not b_weights.is_file():
        raise StageFailed(
            f"a match needs two weight files; A "
            f"{'ok' if a_weights.is_file() else 'MISSING'} ({a_weights}), B "
            f"{'ok' if b_weights.is_file() else 'MISSING'} ({b_weights})")
    # Two identical nets score 0.5 and the run reads as "the change did nothing"
    # rather than "the change never reached the binary". That is the same class of
    # error as gating two 'different' engine binaries that were byte-identical --
    # cheap to check, expensive to misread.
    if _sha(a_weights) == _sha(b_weights):
        raise StageFailed(
            f"the two sides are BYTE-IDENTICAL ({a_weights.name} == "
            f"{b_weights.name}).\n"
            f"This match would score ~0.5 and be read as 'no improvement' when "
            f"the truth is that training's output never reached the gate. Check "
            f"the export step.")
    # The match tool RESUMES from results_shard_*.jsonl left in out_dir. That is
    # correct after a crash and catastrophic otherwise: on 2026-08-18 a re-run of
    # train_gate_ab reported 485W/514L in 0.5 SECONDS with "resumed_games": 1000,
    # having replayed nothing. The numbers happened to be right that time only
    # because training is deterministic and the nets were identical -- gate a
    # DIFFERENT candidate into the same out_dir and it reports the previous net's
    # score as this net's, with full confidence and a plausible duration.
    #
    # So resuming is allowed only when the run being resumed is provably the SAME
    # measurement: same two nets, same engine, same games/time/seed. Anything else
    # is a different question and its games are discarded.
    identity = {
        "candidate_sha": _sha(a_weights),
        "champion_sha": _sha(b_weights),
        "engine_sha": _sha(Path(ENGINE_BIN)),
        "games": games, "move_time": move_time, "nodes": nodes, "seed": seed,
    }
    resumable = prepare_match_dir(out_dir, identity)

    cmd = [*PY, str(_REPO / "tools" / "binary_match" / "parallel_engine_match.py"),
           "--engine-a", "titanium-v19", "--engine-b", "titanium-v19",
           "--engine-bin-a", str(ENGINE_BIN), "--engine-bin-b", str(ENGINE_BIN),
           "--weights-a", str(a_weights), "--weights-b", str(b_weights),
           "--games", str(games), *budget_args(nodes, move_time),
           "--workers", str(workers), "--shard-count", "1", "--shard-offset", "0",
           "--shard-span", "1", "--seed", str(seed), "--no-early-elimination",
           "--out-dir", str(out_dir)]
    rc, tail = run(cmd, timeout=12 * 3600, tail=6)
    status = out_dir / "status.json"
    if not status.is_file():
        raise StageFailed(f"gate produced no status.json (exit {rc})\n{tail}")
    try:
        st = json.loads(status.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StageFailed(f"gate status is unreadable: {exc}") from exc
    if rc != 0:
        raise StageFailed(f"gate exited {rc}; refusing partial results\n{tail}")
    errors = int(st.get("errors", 0) or 0)
    early_stop = st.get("early_stop_reason")
    if errors or early_stop:
        raise StageFailed(
            f"gate reported errors={errors} early_stop={early_stop!r}; "
            "refusing to rate an invalid match")
    w = int(st.get("wins_a", st.get("a_wins", 0)) or 0)
    l = int(st.get("losses_a", st.get("b_wins", 0)) or 0)
    d = int(st.get("draws", 0) or 0)
    n = w + l + d
    if n != games:
        raise StageFailed(
            f"gate completed {n} games but the target was {games}; refusing "
            "an incomplete measurement")
    # A fresh measurement cannot have resumed anything: we just deleted the only
    # results files in this directory. If the tool still reports resumed games,
    # it found them somewhere we did not clear, and this score belongs to some
    # other run.
    _resumed = int(st.get("resumed_games", 0) or 0)
    if not resumable and _resumed:
        raise StageFailed(
            f"gate reported {_resumed:,} RESUMED games on a run whose stale "
            f"results were just discarded. It is scoring games this candidate "
            f"never played. out_dir={out_dir}")
    if st.get("ponder_a") or st.get("ponder_b"):
        raise StageFailed(f"pondering was ON during the gate: {st}")
    # A node budget that is not honoured is the worst kind of silent failure:
    # `--fixed-nodes` was accepted and ignored for months, and every match run
    # under it was really a 4-second search. The match tool records the budget
    # it actually configured; make it prove the budget reached the engine.
    if nodes:
        if int(st.get("fixed_nodes") or 0) != int(nodes):
            raise StageFailed(
                f"asked for a {nodes:,}-node budget; the match reports "
                f"fixed_nodes={st.get('fixed_nodes')!r}. The budget did not "
                f"reach the engine and these games were played at some other "
                f"search depth.")
        if st.get("fixed_movetime_sec") is not None:
            raise StageFailed(
                f"a node-budget match also reports "
                f"fixed_movetime_sec={st['fixed_movetime_sec']!r}; the two are "
                f"mutually exclusive and the games ran under an unknown budget.")
    elif st.get("fixed_movetime_sec") is None:
        raise StageFailed(
            "a timed match reports no fixed_movetime_sec, so it ran on the "
            "sudden-death clock, not the budget asked for.")
    return ladder_mod.MatchResult(w, l, d)


def stage_gauntlet(lad: Ladder, candidate: Path, cycle: int, args) -> dict:
    """Run the candidate down the ladder and decide what it earned.

    Rung 1 is the champion, over `--gate-games`, and clearing +`--promote-elo`
    there takes the crown. Rungs 2..N are the rest of the pool over the cheaper
    `--rung-games`, and clearing the bar against any of them earns a pool seat
    without the crown. Beating nobody earns patience, not deletion.

    The candidate is admitted to the ladder BEFORE it plays, so every result is
    part of the Bradley-Terry fit whatever the outcome. That is what makes the
    +5 bar safe: a net that took the crown on a lucky block is rated on all of
    its games, and `trim()` drops it again as soon as the evidence says so.
    """
    cand_sha = ladder_mod.sha256_file(candidate)
    roster = lad.members()
    if not roster:
        raise StageFailed("the ladder is empty -- nothing to gate against. "
                          "Seed it with --champion.")
    existing = next((m for m in roster if m.sha == cand_sha), None)
    if existing is not None:
        if existing.cycle != cycle or existing.note != f"candidate c{cycle}":
            raise StageFailed(
                f"the candidate is BYTE-IDENTICAL to pool member {existing.short} "
                f"({existing.note}). Training produced no new net this cycle -- "
                f"gating it would score ~0.5 and read as 'no improvement'.")
        cand = existing
        log(f"    resuming admitted candidate {cand.short} from cycle {cycle}")
    else:
        cand = lad.admit(candidate, cycle, note=f"candidate c{cycle}")
    nodes, mt, workers = args.gate_nodes, args.gate_move_time, args.gate_workers
    blabel = budget_label(nodes, mt)
    rec: dict = {"gate_nodes": nodes or None, "outcome": "none",
                 "gauntlet_rungs": 0}
    rungs = 0

    def _play(opponent, games: int, tag: str, bump: int, force_new: bool = False):
        nonlocal rungs
        rungs += 1
        log(f"    rung {rungs}: vs {opponent.short} (rating {opponent.rating:+.1f}) "
            f"-- {games} games @ {blabel}")
        blocks = lad.cycle_matches(cycle, cand.sha, opponent.sha, blabel)
        if blocks and not force_new:
            res = blocks[0]
            for block in blocks[1:]:
                res = res + block
            log(f"      resumed {len(blocks)} durable match block(s)")
        else:
            res = play_match(candidate, opponent.path, games, workers,
                             RUN_DIR / f"gate_c{cycle}_{tag}",
                             1337 + cycle * 17 + bump, nodes, mt)
            lad.record_match(cycle, cand.sha, opponent.sha, res, blabel)
        log(f"      {res.w}W {res.l}L {res.d}D  score={res.score:.4f}  "
            f"elo={res.elo:+.1f}  lb95={res.lb95:.4f}")
        return res

    champ = roster[0]
    res = _play(champ, args.gate_games, "r1", 0)
    verdict = rung_verdict(res, args.promote_elo)

    # A +5 Elo bar is a 0.5072 score, and this box's measured gate noise floor
    # is +-3.1% -- the champion scored 0.521 against ITSELF over 1000 games. So
    # a block that clears the bar without its lower bound clearing even is a
    # coin flip, and buys a second block rather than the crown. The two blocks
    # are POOLED, so this is a bigger measurement and not a best-of-two.
    if verdict == NEEDS_CONFIRM:
        champ_blocks = lad.cycle_matches(cycle, cand.sha, champ.sha, blabel)
        if args.confirm_games > 0 and len(champ_blocks) == 1:
            log(f"      +{res.elo:.1f} Elo but lb95={res.lb95:.4f} does not "
                f"clear even -- inside the noise band, playing "
                f"{args.confirm_games} more before believing it")
            res = res + _play(champ, args.confirm_games, "r1_confirm", 1,
                               force_new=True)
            verdict = PASS if res.elo >= args.promote_elo else FAIL
            log(f"      pooled over {res.n} games: score={res.score:.4f} "
                f"elo={res.elo:+.1f} lb95={res.lb95:.4f} -> {verdict}")
        elif args.confirm_games > 0 and len(champ_blocks) > 1:
            verdict = PASS if res.elo >= args.promote_elo else FAIL
            log(f"      resumed pooled result over {res.n} games: "
                f"elo={res.elo:+.1f} lb95={res.lb95:.4f} -> {verdict}")
        else:
            log(f"      +{res.elo:.1f} Elo with lb95={res.lb95:.4f} -- inside "
                f"the noise band, and --confirm-games 0 waived the second "
                f"block. Taking the crown UNCONFIRMED.")
            verdict = PASS

    rec |= {"gate_games": res.n, "gate_w": res.w, "gate_l": res.l,
            "gate_d": res.d, "gate_score": round(res.score, 4),
            "gate_lb95": round(res.lb95, 4), "gate_elo": round(res.elo, 1),
            "gate_opponent": f"champion {champ.short}"}

    if verdict == PASS:
        rec["outcome"] = "dethroned"
    else:
        log(f"    did not dethrone ({res.elo:+.1f} Elo, bar is "
            f"+{args.promote_elo:g}); trying the lower rungs")
        for i, m in enumerate(roster[1:], start=2):
            r = _play(m, args.rung_games, f"r{i}", i)
            # A lower rung only awards a SEAT, never the crown, so the marginal
            # case is taken as-is -- a confirmation block would cost as much as
            # the champion match to defend a seat the ladder can revoke for free.
            if rung_verdict(r, args.promote_elo) != FAIL:
                # `gate_*` stays the CHAMPION match in every cycle, so the
                # metrics table holds one comparable series. Overwriting it with
                # whichever rung happened to admit the net made "gate_score over
                # time" a mix of two different questions.
                rec["outcome"] = "admitted"
                rec["admitted_by"] = f"rung{i} {m.short}"
                break

    rec["gauntlet_rungs"] = rungs
    return rec


def per_side_effort(out_dir: Path, sample_games: int = 20) -> dict[str, dict]:
    """Mean nodes / think_ms / depth per side, from the match's own ply log.

    The only honest proof that both engines obeyed the budget. status.json
    echoes what the HARNESS was configured with, not what the engines did --
    which is exactly how a 282x search asymmetry passed every existing check.
    """
    import collections

    shards = sorted(out_dir.glob("results_shard_*.jsonl"))
    if not shards:
        return {}
    agg = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for ln_no, ln in enumerate(shards[0].open(encoding="utf-8")):
        if ln_no >= sample_games:
            break
        try:
            g = json.loads(ln)
        except Exception:
            continue
        for e in g.get("ply_log", []):
            a = agg[str(e.get("side"))]
            a[0] += 1
            a[1] += float(e.get("nodes") or 0)
            a[2] += float(e.get("think_ms") or 0)
            a[3] += float(e.get("depth") or 0)
    return {s: {"plies": c, "nodes": n / c, "think_ms": t / c, "depth": d / c}
            for s, (c, n, t, d) in agg.items() if c}


def assert_both_sides_obeyed_the_clock(out_dir: Path, move_time: float,
                                       slack: float = 10.0) -> dict:
    """Refuse a cross-binary result where one side ignored the time budget.

    2026-08-18: the beat-main check ran at `--fixed-nodes 3000` and
    `titanium_main_19408.exe` -- built before node budgets existed -- ignored it
    and searched 794,969 nodes per ply at depth 16.6, against the branch's 2,815
    at depth 9.1. A 282x search advantage, reported as the branch losing 7-119,
    with nothing in any log calling it out. The score was pure budget asymmetry.

    A shared TIME budget is the only one both binaries are known to honour, and
    this proves they did.
    """
    eff = per_side_effort(out_dir)
    if not eff:
        return {"beat_main_effort": None}
    budget_ms = move_time * 1000.0
    detail = "  ".join(
        f"{s}: {v['nodes']:,.0f}n/{v['think_ms']:,.0f}ms/d{v['depth']:.1f}"
        for s, v in sorted(eff.items()))
    for side, v in eff.items():
        if v["think_ms"] > budget_ms * slack:
            raise StageFailed(
                f"side {side} spent {v['think_ms']:,.0f} ms per ply against a "
                f"{budget_ms:.0f} ms budget ({v['think_ms'] / budget_ms:.0f}x).\n"
                f"  {detail}\n"
                f"That engine is not honouring the budget, so this match "
                f"measures search time, not strength. An unpatched binary "
                f"ignoring `go nodes` is the known case -- beat-main must run "
                f"on the CLOCK.")
    log(f"    budget honoured by both sides -- {detail}")
    return {"beat_main_effort": detail}


def stage_beat_main(champion: Path, games: int, move_time: float,
                    workers: int, out_dir: Path, seed: int) -> dict:
    """Branch engine + its champion net vs MAIN engine + main's net.

    This is the question that decides a merge, and it is NOT the same as the
    per-cycle gate. The cycle gate holds the binary fixed and varies the net, so
    it measures the net alone. This varies both, because that is what merging
    the branch into main actually ships.
    """
    if not MAIN_BIN.is_file():
        return {"beat_main": None, "beat_main_note": f"missing {MAIN_BIN.name}"}
    # Same stale-resume hazard as stage_gate, and worse here: this is the number
    # that decides a MERGE, and the champion net changes every cycle while the
    # out_dir name does not.
    import hashlib

    def _sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    resumable = prepare_match_dir(out_dir, {
        "branch_weights_sha": _sha(champion),
        "main_weights_sha": _sha(Path(MAIN_WEIGHTS)),
        "branch_engine_sha": _sha(Path(ENGINE_BIN)),
        "main_engine_sha": _sha(Path(MAIN_BIN)),
        "games": games, "move_time": move_time, "seed": seed,
    })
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
        raise StageFailed(f"beat-main produced no status.json (exit {rc})\n{tail}")
    try:
        st = json.loads(status.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StageFailed(f"beat-main status is unreadable: {exc}") from exc
    if rc != 0:
        raise StageFailed(f"beat-main exited {rc}; refusing partial results\n{tail}")
    errors = int(st.get("errors", 0) or 0)
    early_stop = st.get("early_stop_reason")
    if errors or early_stop:
        raise StageFailed(
            f"beat-main reported errors={errors} early_stop={early_stop!r}; "
            "refusing an invalid merge measurement")
    w = int(st.get("wins_a", st.get("a_wins", 0)) or 0)
    l = int(st.get("losses_a", st.get("b_wins", 0)) or 0)
    d = int(st.get("draws", 0) or 0)
    n = w + l + d
    if n != games:
        raise StageFailed(
            f"beat-main completed {n} games but the target was {games}; "
            "refusing an incomplete measurement")
    if not resumable and int(st.get("resumed_games", 0) or 0):
        raise StageFailed(
            "beat-main resumed stale games after its identity changed; refusing "
            "to use another net's measurement")
    effort = assert_both_sides_obeyed_the_clock(out_dir, move_time)
    lb = wilson_lb(w + 0.5 * d, n)
    return {**effort, "beat_main_games": n, "beat_main_score": round((w + 0.5 * d) / n, 4),
            "beat_main_lb95": round(lb, 4), "beat_main": bool(lb > 0.5)}


# ---------------------------------------------------------------------------

def main() -> int:
    # DATA PREFLIGHT -- runs before argparse does anything, before any stage,
    # and cannot be skipped by a flag.
    #
    # `safe_db_ops` has existed since the 2026-08-20 incident (a deleted 16.5 GB
    # WAL corrupted a 55 GB database) but NOTHING ON THE TRAINING PATH IMPORTED
    # IT -- only `build_cache_from_labels_db.py` did. So on 2026-08-21 the same
    # class of failure happened again through the door Guard 1 left open: the
    # WAL was RENAMED rather than deleted, stranding ~7.6 GB of labels that
    # were unrecoverable by the time anyone looked, because the database had
    # advanced twenty hours past them.
    #
    # A guard that the failing path does not import is not a guard. This is the
    # import.
    from safe_db_ops import preflight_canonical

    preflight_canonical(GAMES_DB, LABELS_DB, cache_dir=RUN_DIR / "cache")

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--cycles", type=int, default=0,
        help="Cycles to run; 0 means unlimited until a stage fails (default: 0).",
    )
    ap.add_argument("--games-per-cycle", type=int, default=3000)
    ap.add_argument("--gen-threads", type=int, default=8)
    ap.add_argument("--gen-move-time", type=float, default=0.05,
                    help="Seconds per move during generation. Higher = better "
                         "labels (deeper search behind every *_search value).")
    ap.add_argument("--gate-games", type=int, default=1000)
    ap.add_argument("--gen-nodes", type=int, default=10000,
                    help="node budget per move during generation (load-invariant; "
                         "0 falls back to --gen-move-time)")
    ap.add_argument("--gate-nodes", type=int, default=10000,
                    help="Node budget per ply for every gauntlet match. "
                         "Load-invariant, so the result does not depend on what "
                         "else the box is doing -- 10 ms buys ~2,800 nodes when "
                         "the box is idle and fewer when it is not. 1000 is the "
                         "cheap setting; 0 falls back to --gate-move-time.")
    ap.add_argument("--gate-move-time", type=float, default=None,
                    help="Seconds per ply, ONLY when --gate-nodes 0. A timed "
                         "gate measures machine load as well as strength.")
    ap.add_argument("--gate-workers", type=int, default=8)
    ap.add_argument("--rung-games", type=int, default=400,
                    help="Games per lower-rung gauntlet match. Shorter than the "
                         "champion match because a lower rung only awards a pool "
                         "seat, which the ladder can revoke at no cost.")
    ap.add_argument("--confirm-games", type=int, default=1000,
                    help="Extra games played against the champion when the first "
                         "block clears the Elo bar but its lb95 does not clear "
                         "even. The blocks are POOLED, not best-of-two. 0 "
                         "disables and promotes on the single block.")
    ap.add_argument("--promote-elo", type=float, default=5.0,
                    help="Elo the candidate must show to dethrone the champion "
                         "or earn a pool seat. The old rule was lb95 > 0.5, "
                         "which over 1000 games demands a PROVEN +21 Elo in one "
                         "cycle and rejected everything.")
    ap.add_argument("--pool-size", type=int, default=4,
                    help="Seats on the ladder. Trimmed members are retired, "
                         "never deleted -- weights and match history stay.")
    ap.add_argument("--patience", type=int, default=3,
                    help="Cycles a candidate lineage may keep training after "
                         "beating nobody. The candidate becomes the next "
                         "cycle's training seed instead of being thrown away; "
                         "after this many failures the seed resets to the "
                         "champion.")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--champion", type=Path,
                    default=_TRAINING / "runs" / "wide" / "net_h64.bin",
                    help="Champion seed. The h=64 widened net, NOT the shipped "
                         "h=32 blob: int16 exists to make this width affordable, "
                         "and seeding from h=32 trains the old architecture and "
                         "leaves the 121 walls-in-hand rows at h=32.")
    ap.add_argument("--generate-only", action="store_true",
                    help="Generate games and stop there -- no cache, train or "
                         "gate. Use when the TARGETS are known-broken: the games "
                         "and outcomes stay fully usable (the phase discount is "
                         "computed later from move_num and move_count, which are "
                         "already stored), while training on them only produces "
                         "another loss. Puts ~100%% of wall time into data "
                         "instead of ~65%%.")
    ap.add_argument("--beat-main-move-time", type=float, default=0.01,
                    help="Seconds per ply for the branch-vs-main check. This "
                         "gate is ALWAYS on the clock and never on nodes: the "
                         "pinned main binary predates node budgets and ignores "
                         "`go nodes`, which on 2026-08-18 handed it 794,969 "
                         "nodes/ply against the branch's 2,815 and reported the "
                         "branch losing 7-119. A time budget is the only one "
                         "both binaries honour.")
    ap.add_argument("--beat-main-games", type=int, default=1000,
                    help="Games for the branch-vs-main check after a promotion.")
    args = ap.parse_args()
    if args.cycles < 0:
        ap.error("--cycles must be non-negative; 0 means unlimited")
    if args.gate_nodes and args.gate_move_time is not None:
        ap.error("--gate-nodes and --gate-move-time are mutually exclusive; a "
                 "match runs under ONE budget and the match tool rejects both")
    if not args.gate_nodes and args.gate_move_time is None:
        ap.error("--gate-nodes 0 disables the node budget, so --gate-move-time "
                 "must say what to gate on instead")

    RUN_DIR.mkdir(parents=True, exist_ok=True)

    # ONE loop on this box. Never two, and never while another process is
    # mutating the canonical labels/cache inputs.
    from pool_lock import acquire_pool_lock, find_processes_by_command, release_pool_lock

    conflicts = find_processes_by_command(
        "import_champion_relabels.py",
        "champion_search_relabel.py",
        "import_arena_games.py",
        "backfill_claustro_arena_outcomes",
        "build_cache_from_labels_db.py",
    )
    conflicts = [(pid, cmd) for pid, cmd in conflicts if pid != os.getpid()]
    if conflicts:
        log("REFUSING TO START -- canonical data work is already running:")
        for pid, cmd in conflicts:
            log(f"  pid={pid} cmd={cmd}")
        return 2

    # 2026-08-18 17:01: a second loop was started to change the node budget
    # without stopping the first. Both generated self-play into the same
    # labels DB and 90 seconds later one died with
    # `sqlite3.OperationalError: database is locked`, losing its in-flight
    # batch. That is hard rule 8, and a human checking `tasklist` first is
    # exactly the mitigation rule 0 says does not work -- it worked for three
    # restarts and failed on the fourth. So the loop refuses instead.
    #
    # The lock stores a pid and is ignored when that pid is dead, so a crashed
    # or killed run never leaves the box unusable.
    _LOCK = RUN_DIR / "flywheel_loop.lock.json"
    try:
        acquire_pool_lock(repo=_REPO, lock_path=_LOCK)
    except RuntimeError as exc:
        log("REFUSING TO START -- another flywheel loop is already running.\n"
            f"{exc}\n"
            "Two loops share one corpus, one DAG and one cache, and they "
            "collide on the labels DB. Stop the other one first:\n"
            "  Get-CimInstance Win32_Process | Where-Object "
            "{ $_.CommandLine -match 'flywheel_loop\\.py' }")
        return 2
    import atexit
    atexit.register(release_pool_lock, _LOCK)

    champion = RUN_DIR / "champion.bin"
    if not champion.is_file():
        shutil.copy2(args.champion, champion)
        log(f"champion seeded from {args.champion}")
    previous = RUN_DIR / "previous.bin"
    if not previous.is_file():
        shutil.copy2(champion, previous)

    # The ladder owns promotion from here. Seeding it with the current champion
    # makes that net rating 0 by definition, so every later rating reads as
    # "Elo over the net this run started from".
    lad = Ladder(RUN_DIR / "ladder.db", RUN_DIR / "pool", size=args.pool_size)
    if not lad.members():
        lad.admit(champion, 0, note="seed", is_seed=True)
        log(f"ladder seeded from champion.bin")
    log("ladder:\n" + lad.table())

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
    start_cycle = next_cycle_number()
    cycle_limit = "unlimited" if args.cycles == 0 else str(args.cycles)
    log(f"resuming at cycle {start_cycle} ({cycle_limit} requested)")
    for cycle in cycle_numbers(args.cycles, start=start_cycle):
        t0 = time.time()
        rec: dict = {"cycle": cycle, "started": datetime.now(timezone.utc).isoformat()}
        # Persist an in-progress marker before any expensive subprocess starts.
        # A crash can then resume this cycle instead of silently skipping it.
        record_cycle({**rec, "halted": "in_progress"})
        log(f"===== cycle {cycle}/{cycle_limit} =====")
        try:
            log(f"  generate {args.games_per_cycle} games @ "
                f"{str(args.gen_nodes)+' nodes' if args.gen_nodes else str(int(args.gen_move_time*1000))+'ms'} ...")
            rec |= stage_generate(args.games_per_cycle, args.gen_threads,
                                  args.gen_move_time, champion, previous,
                                  gen_nodes=args.gen_nodes or None)
            log(f"    +{rec['games_added']:,} games, +{rec['labels_added']:,} labels")
            log(f"    exploration: {rec.get('sampled_moves','?')} sampled moves, "
                f"{rec.get('left_dag','?')} games left the tree, "
                f"{rec.get('new_prefixes','?')} new prefixes; "
                f"tree ply7={rec.get('dag_ply7_after','?')} (widening is here, "
                f"NOT plies 1-6 which the book only replays)")

            if args.generate_only:
                rec["elapsed_sec"] = round(time.time() - t0, 1)
                rec["cache_mode"] = "skipped (generate-only)"
                record_cycle(rec)
                log(f"  generate-only: cycle done in {rec['elapsed_sec']/60:.1f} min")
                continue

            log("  build cache ...")
            rec |= stage_cache(RUN_DIR / "cache", cycle)
            log(f"    {rec['cache_positions']:,} positions")

            # The seed is the champion, EXCEPT while a lineage is being given
            # patience -- then it is last cycle's candidate, so its optimisation
            # work carries forward instead of being re-rolled from scratch.
            seed = lad.training_seed()
            rec["seed_sha"] = ladder_mod.sha256_file(seed)[:12]
            log(f"  train from {seed.name} ({rec['seed_sha']}"
                f"{f', patience {lad.patience_fails}/{args.patience}' if lad.patience_fails else ''}) ...")
            rec |= stage_train(RUN_DIR / "cache", RUN_DIR / f"train_c{cycle}",
                               seed, args.epochs, args.lr, args.batch)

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

            # A node budget is load-invariant, so a busy box costs wall clock
            # but cannot bias the result. Only a TIMED gate has to wait.
            if not args.gate_nodes:
                rec |= wait_for_quiet_box()
            log(f"  gauntlet: {args.gate_games} games vs the champion @ "
                f"{budget_label(args.gate_nodes, args.gate_move_time)}, then "
                f"{args.rung_games} per lower rung, {args.gate_workers} workers, "
                f"no pondering ...")
            prev_champ = lad.champion()
            rec |= stage_gauntlet(lad, Path(rec["candidate"]), cycle, args)

            # Ratings, then seats. A lower-rung win earns a seat only; it must
            # never retire the current champion or crown the candidate without
            # passing the direct champion gate.
            prev_champ = lad.champion()
            protected = (set() if rec["outcome"] == "dethroned"
                         else {prev_champ.sha})
            for m in lad.trim(protected=protected):
                log(f"    retired from the pool: {m.short} (rating {m.rating:+.1f}) "
                    f"-- weights and match history kept")
            new_champ = (lad.champion() if rec["outcome"] == "dethroned"
                         else prev_champ)
            rec |= {"pool_size": len(lad.members()),
                    "champion_sha": new_champ.short,
                    "champion_rating": new_champ.rating}
            log("  ladder:\n" + lad.table())

            cand_path = lad.get(ladder_mod.sha256_file(Path(rec["candidate"]))).path
            if rec["outcome"] == "dethroned":
                log(f"    DETHRONED: +{rec['gate_elo']:.1f} Elo over the champion "
                    f"(bar +{args.promote_elo:g})")
            elif rec["outcome"] == "admitted":
                log(f"    admitted to the pool by beating {rec['admitted_by']}; "
                    f"the champion keeps its seat")

            if rec["outcome"] == "none":
                carried, fails, why = lad.keep_trying(cand_path, args.patience)
                if carried:
                    log(f"    beat nobody -- patience {fails}/{args.patience}: "
                        f"next cycle trains ON this candidate, not from the "
                        f"champion. Nothing is discarded.")
                elif fails == 0:
                    # Too far below the champion to seed from. Not "stuck" --
                    # drifted. See ladder.MAX_SEED_DEFICIT.
                    log(f"    beat nobody -- {why}")
                else:
                    log(f"    beat nobody {fails} cycles running -- this lineage "
                        f"is stuck; the seed resets to the champion.")
            else:
                lad.reset_patience(None if rec["outcome"] == "dethroned" else cand_path)

            # champion.bin / previous.bin are what generation and the beat-main
            # check read. They follow the RATING, not the last verdict: the fit
            # sees every game the pool has played, so it corrects a crown won on
            # a lucky block without anything having to notice.
            if rec["outcome"] == "dethroned" and new_champ.sha == prev_champ.sha:
                # The cycle's block cleared +5, the full history says otherwise.
                # Say so out loud rather than logging DETHRONED and then quietly
                # leaving the same champion in place.
                log(f"    ...but the rating fit over ALL games still puts "
                    f"{prev_champ.short} on top ({prev_champ.rating:+.1f} vs "
                    f"{lad.get(ladder_mod.sha256_file(Path(rec['candidate']))).rating:+.1f}). "
                    f"The crown follows the evidence, not one block.")

            if new_champ.sha != prev_champ.sha:
                # `previous` is generation's second engine, so it should be the
                # runner-up, not "whoever used to be champion" -- otherwise a
                # few cycles of churn leave self-play sparring with a net the
                # pool has already retired.
                runner_up = ([m for m in lad.members() if m.sha != new_champ.sha]
                             or [prev_champ])[0]
                shutil.copy2(runner_up.path, previous)
                shutil.copy2(new_champ.path, champion)
                promotions += 1
                rec["promoted"] = True
                log(f"    champion is now {new_champ.short} "
                    f"(rating {new_champ.rating:+.1f}, was {prev_champ.short} at "
                    f"{prev_champ.rating:+.1f}). total changes: {promotions}")
            else:
                rec["promoted"] = False
                log(f"    champion unchanged: {new_champ.short} "
                    f"(rating {new_champ.rating:+.1f})")

            if rec["promoted"]:
                # A new champion is worth asking the merge question about.
                if not args.gate_nodes:
                    wait_for_quiet_box()
                log(f"  beat-main check: branch+champion vs main ...")
                rec |= stage_beat_main(champion, args.beat_main_games,
                                       args.beat_main_move_time, args.gate_workers,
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
            rec["patience_fails"] = lad.patience_fails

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

        # gate_elo has always been recorded; nothing ever read it as a SERIES.
        # Four cycles ran at -16.7, -17.4, -36.3, -64.7 before a human noticed.
        from decline_guard import DecliningCandidates, check_not_declining
        try:
            check_not_declining(METRICS_DB)
        except DecliningCandidates as exc:
            log(str(exc))
            return 1

    log(f"finished {cycle_limit} cycles, {promotions} promotions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
