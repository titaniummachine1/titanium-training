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
    # The loop's periodic full rebuild is a DELIBERATE target refresh, so it
    # carries the confirmation the builder now demands. Nothing else should.
    cmd += ["--force", "--rebuild-features"] if full else ["--incremental"]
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


def stage_gate(candidate: Path, champion: Path, games: int, move_time: float,
               workers: int, out_dir: Path, seed: int) -> dict:
    # Two identical nets score 0.5 and the run reads as "the change did nothing"
    # rather than "the change never reached the binary". That is the same class of
    # error as gating two 'different' engine binaries that were byte-identical --
    # cheap to check, expensive to misread. 1000 games at 10 ms is ~2 minutes of
    # measurement; this costs milliseconds.
    import hashlib

    def _sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    if not candidate.is_file() or not champion.is_file():
        raise StageFailed(
            f"gate needs two weight files; candidate "
            f"{'ok' if candidate.is_file() else 'MISSING'}, champion "
            f"{'ok' if champion.is_file() else 'MISSING'}")
    if _sha(candidate) == _sha(champion):
        raise StageFailed(
            f"candidate and champion weights are BYTE-IDENTICAL "
            f"({candidate.name} == {champion.name}).\n"
            f"This gate would score ~0.5 and be read as 'no improvement' when "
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
        "candidate_sha": _sha(candidate),
        "champion_sha": _sha(champion),
        "engine_sha": _sha(Path(ENGINE_BIN)),
        "games": games, "move_time": move_time, "seed": seed,
    }
    resumable = prepare_match_dir(out_dir, identity)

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
        return {"beat_main": None, "beat_main_note": f"no status.json (exit {rc})"}
    st = json.loads(status.read_text(encoding="utf-8"))
    w = int(st.get("wins_a", st.get("a_wins", 0)) or 0)
    l = int(st.get("losses_a", st.get("b_wins", 0)) or 0)
    d = int(st.get("draws", 0) or 0)
    n = w + l + d
    if n == 0:
        return {"beat_main": None, "beat_main_note": "zero decided games"}
    if not resumable and int(st.get("resumed_games", 0) or 0):
        return {"beat_main": None,
                "beat_main_note": "scored RESUMED games after its stale results "
                                  "were discarded -- these are not this net's games"}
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
    ap.add_argument("--gen-nodes", type=int, default=10000,
                    help="node budget per move during generation (load-invariant; "
                         "0 falls back to --gen-move-time)")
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
    ap.add_argument("--generate-only", action="store_true",
                    help="Generate games and stop there -- no cache, train or "
                         "gate. Use when the TARGETS are known-broken: the games "
                         "and outcomes stay fully usable (the phase discount is "
                         "computed later from move_num and move_count, which are "
                         "already stored), while training on them only produces "
                         "another loss. Puts ~100%% of wall time into data "
                         "instead of ~65%%.")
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
