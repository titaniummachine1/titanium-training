"""Label the Claustrophobia arena games from their REAL outcomes.

WHY THIS EXISTS
---------------
Measured 2026-08-23, the training corpus is:

    our own self-play                99.599%
    stronger-than-Titanium teacher    0.401%   (17,244 of 4,297,089)

A strong net trained toward the outcomes of games weaker than itself regresses
toward the strength of those games. That is the symptom this project has had
since the corpus was lost: every cycle loses Elo and lands below the net it was
seeded from. It looked like a training bug; it is a data-composition bug, and
nothing in the pipeline measures composition, which is why it survived.

Meanwhile the strongest teacher data we hold is sitting unlabelled:

    claustrophobia_dev   16,971 games   1,066,927 move rows
                         714,261 unique positions
                         9,047 P0 wins / 7,924 P1 wins  (balanced, real)
    labelled so far      26,532  (3.7%)

Claustrophobia is an AlphaZero Quoridor engine that beats Ka and Zero-Ink --
`label_resolution._lambda_for_tier` already cites its config as the reference
for the 0.25 search blend. These are real game results from a stronger player,
which is exactly the signal a corpus of our own self-play does not contain.

WHAT IT WRITES
--------------
One `claustrophobia_arena_outcome` label per position, value discounted toward
the game result the same way `overnight_selfplay_discounted_outcome` is --
gamma^(plies to the end), side-to-move relative. A discount is used rather than
a hard +/-1 because a position 60 plies from the end did not cause the result,
and hard labels are what made 46% of the old corpus extreme.

    value_stm = +gamma^d   if the side to move went on to win
                -gamma^d   otherwise

Idempotent (INSERT OR IGNORE), resumable, and it proves its own work: it
refuses to report success having written nothing, and it reports the corpus
composition shift it actually achieved.

    py -3.12 training/label_arena_outcomes.py [--gamma 0.99] [--source ...]

Requires TRAINING_PREP_ONLY=0.
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

REPO = Path(__file__).resolve().parents[1]
CANON = REPO / "training" / "data" / "canonical"
GAMES_DB = CANON / "games_turso.db"
LABELS_DB = CANON / "labels_turso.db"

# Refuse anything that is not a canonical corpus. canonical/ also holds 25 GB of
# superseded stores that open cleanly and are WRONG; the rule used to live only
# in CLAUDE.md, which protects nothing at the moment a path is typed.
from safe_db_ops import assert_canonical_db  # noqa: E402
assert_canonical_db(GAMES_DB, writing=False)
assert_canonical_db(LABELS_DB)

LABEL_SOURCE = "claustrophobia_arena_outcome"
BATCH = 200000


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma", type=float, default=0.99,
                    help="per-ply discount toward the result (default 0.99, "
                         "matching the value-discount already in the corpus)")
    ap.add_argument("--source", default="claustrophobia_dev",
                    help="games.source to label")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if os.environ.get("TRAINING_PREP_ONLY", "1") != "0":
        print("REFUSED: set TRAINING_PREP_ONLY=0 to do real work.", file=sys.stderr)
        return 2
    for p in (GAMES_DB, LABELS_DB):
        if not p.is_file():
            print(f"missing canonical db: {p}", file=sys.stderr)
            return 2

    t0 = time.time()

    def log(m):
        print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

    games = sqlite3.connect(f"file:{GAMES_DB}?mode=ro", uri=True)
    games.execute("PRAGMA query_only = 1")
    labels = sqlite3.connect(LABELS_DB, timeout=120.0)
    labels.execute("PRAGMA journal_mode = WAL")
    labels.execute("PRAGMA synchronous = NORMAL")
    # Wait for a busy writer rather than failing instantly. Both libsql and
    # sqlite3 serialize writers on a local file (measured: BEGIN CONCURRENT is
    # a syntax error on this build, wal2 falls back to wal, second writer blocks
    # at ~5.8s either way), so contention is expected when another stage is
    # writing -- it is not a reason to serialize the whole pipeline.
    labels.execute("PRAGMA busy_timeout = 120000")

    before = labels.execute(
        "SELECT COUNT(*) FROM labels WHERE source = ?", (LABEL_SOURCE,)).fetchone()[0]
    total_outcomes = labels.execute(
        "SELECT COUNT(*) FROM labels WHERE source LIKE '%_outcome'").fetchone()[0]
    log(f"existing {LABEL_SOURCE} labels: {before:,}")
    log(f"corpus outcome labels: {total_outcomes:,}")

    rows = games.execute(
        "SELECT game_id, outcome_p0, move_count FROM games WHERE source = ?",
        (args.source,)).fetchall()
    log(f"{args.source}: {len(rows):,} games")
    if not rows:
        print("no games for that source", file=sys.stderr)
        return 2

    written = skipped = 0
    # pos_key -> [sum of values, count]. A position reached in more than one
    # arena game gets the MEAN of its outcomes, not whichever game the scan hit
    # first.
    #
    # The first version used INSERT OR IGNORE against the (pos_key, source)
    # primary key, so 340,410 of 1,066,927 move rows (32%) were silently
    # discarded: a position that appeared in a win and a loss kept a hard +/-1
    # instead of the ~0 the evidence supports, and the run still reported
    # success. `label_resolution.merge_outcome_sample` documents this running
    # mean; it just was not used.
    acc: dict[str, list] = {}

    # ONE ordered scan, not 16,971 per-game queries.
    #
    # The first version issued a `WHERE game_id = ?` per game and committed every
    # 20k rows. That is ~17k index seeks plus ~53 commits, each fsyncing a 30 GB
    # WAL, and it did not finish 1.07M inserts in 10 minutes. Threads do not fix
    # it -- SQLite has a single writer -- the query pattern does.
    outcome_of = {g: o for g, o, _ in rows if o in (1, -1)}
    last_ply = {g: m for g, m in games.execute(
        "SELECT gm.game_id, MAX(gm.move_num) FROM game_moves gm "
        "JOIN games ga ON ga.game_id = gm.game_id WHERE ga.source = ? "
        "GROUP BY gm.game_id", (args.source,))}
    skipped = len(rows) - len(outcome_of)
    log(f"scanning move rows for {len(outcome_of):,} decided games "
        f"({skipped:,} skipped: no decisive outcome)")

    cur = games.execute(
        "SELECT gm.game_id, gm.move_num, gm.pos_key FROM game_moves gm "
        "JOIN games ga ON ga.game_id = gm.game_id WHERE ga.source = ? "
        "ORDER BY gm.game_id, gm.move_num", (args.source,))
    seen = 0
    for game_id, move_num, pos_key in cur:
        outcome_p0 = outcome_of.get(game_id)
        if outcome_p0 is None:
            continue
        # game_moves.pos_key is the position BEFORE this move, so the side to
        # move at ply k is p0 when k is even (engine turn order).
        stm_is_p0 = (move_num % 2 == 0)
        stm_won = (outcome_p0 == 1) if stm_is_p0 else (outcome_p0 == -1)
        d = last_ply[game_id] - move_num
        v = (args.gamma ** d) * (1.0 if stm_won else -1.0)
        slot = acc.get(str(pos_key))
        if slot is None:
            acc[str(pos_key)] = [float(v), 1]
        else:
            slot[0] += float(v)
            slot[1] += 1
        seen += 1
        if seen % 200000 == 0:
            log(f"  {seen:,} move rows  {len(acc):,} distinct positions")

    dupes = seen - len(acc)
    log(f"scanned {seen:,} move rows -> {len(acc):,} distinct positions "
        f"({dupes:,} repeats averaged rather than discarded)")

    # UPSERT: this reruns over rows an earlier first-wins pass already wrote, so
    # it must overwrite them, not skip them.
    items = [(k, LABEL_SOURCE, tot / n, n) for k, (tot, n) in acc.items()]
    deferred = 0
    if not args.dry_run:
        for i in range(0, len(items), BATCH):
            chunk = items[i:i + BATCH]
            try:
                labels.executemany(
                    "INSERT INTO labels(pos_key, source, value_stm, n_samples) "
                    "VALUES (?,?,?,?) "
                    "ON CONFLICT(pos_key, source) DO UPDATE SET "
                    "value_stm=excluded.value_stm, n_samples=excluded.n_samples",
                    chunk)
                labels.commit()
                written += len(chunk)
            except sqlite3.OperationalError as exc:
                # SKIP, do not serialize and do not fail. This whole job is
                # idempotent and deterministic: the value for a position is a
                # pure function of the games it appears in, so a batch another
                # writer locked us out of is simply re-computed identically on
                # the next run. Waiting for exclusive access to a 30 GB database
                # costs far more than redoing a batch.
                labels.rollback()
                deferred += len(chunk)
                log(f"  DEFERRED {len(chunk):,} rows (db busy: {exc}); re-run to "
                    f"apply -- the values are deterministic, nothing is lost")
            if (i // BATCH) % 4 == 0:
                log(f"  wrote {written:,}/{len(items):,}"
                    + (f"  deferred {deferred:,}" if deferred else ""))
    else:
        written = len(items)

    after = labels.execute(
        "SELECT COUNT(*) FROM labels WHERE source = ?", (LABEL_SOURCE,)).fetchone()[0]
    now_total = labels.execute(
        "SELECT COUNT(*) FROM labels WHERE source LIKE '%_outcome'").fetchone()[0]
    log(f"attempted {written:,} labels in {(time.time()-t0)/60:.1f} min "
        f"({skipped:,} games skipped)")
    log(f"{LABEL_SOURCE}: {before:,} -> {after:,}  (+{after-before:,} new)")
    log(f"corpus outcome labels: {total_outcomes:,} -> {now_total:,}")
    if now_total:
        log(f"strong-teacher share of outcomes: "
            f"{before/max(1,total_outcomes):.3%} -> {after/now_total:.3%}")

    if args.dry_run:
        return 0
    # Prove it did something. `after <= before` is the WRONG invariant now:
    # this upserts in place, so a corrective re-run legitimately leaves the row
    # count unchanged and would have been reported as failure. What must be
    # true is that repeated positions carry their MEAN, which shows up as
    # n_samples > 1 -- impossible under the old first-wins insert, where every
    # row had n_samples = 1.
    multi = labels.execute(
        "SELECT COUNT(*) FROM labels WHERE source = ? AND n_samples > 1",
        (LABEL_SOURCE,)).fetchone()[0]
    log(f"  positions with averaged repeats (n_samples>1): {multi:,}")
    if deferred:
        log(f"  {deferred:,} rows deferred to a later run (db was busy)")
    if written == 0:
        print("FAILED: wrote no labels", file=sys.stderr)
        return 1
    if dupes > 0 and multi == 0:
        print(f"FAILED: {dupes:,} repeated positions were seen but none stored "
              f"n_samples>1 -- the averaging did not reach the database",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
