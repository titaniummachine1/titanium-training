#!/usr/bin/env python3
"""Fixed independent-position probe: is the net drifting toward its own play?

Validation loss cannot answer this. The val split is drawn from the same corpus
as training, and that corpus gains ~2,800 self-play games per cycle while the
external data (zeroink, wallz, claustrophobia) stays fixed. A net that quietly
overfits its own self-play distribution keeps a healthy val loss the whole way
down -- which is precisely the failure that has to be caught here.

So this scores the net against REAL GAME OUTCOMES on a frozen sample of
positions from sources Titanium did not generate. The sample is written once and
reused, so the number is comparable across cycles: if agreement falls while the
corpus grows, the net is trading external generality for self-play fit.

  py -3.12 training/holdout_check.py --net path/to/net.bin
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from pathlib import Path

_TRAINING = Path(__file__).resolve().parent
if str(_TRAINING) not in sys.path:
    sys.path.insert(0, str(_TRAINING))

from db_import import GAMES_DB_PATH  # noqa: E402

# The frozen sample lives in the database, not a file. No JSON anywhere in
# this pipeline: it costs parse time and several times the bytes for data that
# is already relational.
HOLDOUT_SCHEMA = """
CREATE TABLE IF NOT EXISTS holdout_positions (
    pos_key    TEXT PRIMARY KEY,
    outcome_p0 INTEGER NOT NULL
);
"""

# Sources Titanium never generated. Its own self-play cannot flatter these.
INDEPENDENT = ("claustrophobia_dev", "zeroink", "wallz", "pool_vs_ka")


def build_sample(n: int = 1200, seed: int = 20260816) -> list[dict]:
    """Freeze a position sample so the metric means the same thing every cycle."""
    conn = sqlite3.connect(f"file:{GAMES_DB_PATH}?mode=ro", uri=True)
    q = ",".join("?" for _ in INDEPENDENT)
    games = conn.execute(
        f"SELECT game_id, outcome_p0 FROM games "
        f"WHERE source IN ({q}) AND outcome_p0 != 0", INDEPENDENT).fetchall()
    rng = random.Random(seed)
    rng.shuffle(games)

    out: list[dict] = []
    for gid, outcome in games:
        if len(out) >= n:
            break
        rows = conn.execute(
            "SELECT pos_key FROM game_moves WHERE game_id=? ORDER BY move_num",
            (gid,)).fetchall()
        if len(rows) < 12:
            continue
        # Mid-game: openings are near-even and endings are trivially decided;
        # neither separates a good evaluator from a bad one.
        lo, hi = 8, max(9, int(len(rows) * 0.8))
        pos_key = rows[rng.randrange(lo, hi)][0]
        rec = conn.execute(
            "SELECT position_data FROM positions WHERE pos_key=?", (pos_key,)).fetchone()
        if not rec or not rec[0]:
            continue
        # `position_data` holds EITHER the JSON record or a 24-byte packed
        # state, depending on which importer wrote the row first -- and a
        # position shared by an independent game and a self-play game keeps
        # whichever came first. Only the JSON form can be scored in Python, so
        # select for it here rather than silently dropping 91% of the sample
        # later inside an `except`.
        if bytes(rec[0])[:1] != b"{":
            continue
        out.append({"pos_key": pos_key, "outcome_p0": int(outcome)})
    conn.close()
    return out


def load_sample(n: int = 1200) -> list[dict]:
    """Read the frozen sample from the DB, building it once if absent."""
    conn = sqlite3.connect(str(GAMES_DB_PATH))
    conn.executescript(HOLDOUT_SCHEMA)
    rows = conn.execute(
        "SELECT pos_key, outcome_p0 FROM holdout_positions").fetchall()
    if rows:
        conn.close()
        return [{"pos_key": k, "outcome_p0": int(o)} for k, o in rows]
    sample = build_sample(n)
    conn.executemany(
        "INSERT OR IGNORE INTO holdout_positions(pos_key, outcome_p0) VALUES (?,?)",
        [(r["pos_key"], r["outcome_p0"]) for r in sample])
    conn.commit()
    conn.close()
    return sample


def agreement(net_path: Path, sample: list[dict] | None = None) -> dict:
    """Fraction where the net's sign matches who actually won."""
    from titanium_training.models.halfpw import Net, forward

    sample = sample if sample is not None else load_sample()
    if not sample:
        return {"holdout_n": 0, "holdout_agreement": None}

    conn = sqlite3.connect(f"file:{GAMES_DB_PATH}?mode=ro", uri=True)
    net = Net.load(str(net_path))
    hit = seen = skipped = 0
    for row in sample:
        r = conn.execute("SELECT position_data, side_to_move FROM positions "
                         "WHERE pos_key=?", (row["pos_key"],)).fetchone()
        if not r or not r[0]:
            continue
        try:
            rec = json.loads(bytes(r[0]).decode("utf-8")
                             if isinstance(r[0], (bytes, bytearray)) else r[0])
            cp = float(forward(net, rec))
        except Exception:
            skipped += 1
            continue
        stm = int(rec.get("turn", r[1] or 0))
        # forward() is side-to-move relative; convert to P0's view to compare
        # against outcome_p0.
        p0_view = cp if stm == 0 else -cp
        seen += 1
        if (p0_view > 0) == (row["outcome_p0"] > 0):
            hit += 1
    conn.close()
    if skipped > seen * 0.1:
        print(f"  WARNING: holdout skipped {skipped} of {skipped + seen} positions; "
              f"the metric is measured on a biased subset", flush=True)
    return {"holdout_n": seen, "holdout_skipped": skipped,
            "holdout_agreement": round(hit / seen, 4) if seen else None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--rebuild-sample", action="store_true")
    args = ap.parse_args()
    if args.rebuild_sample:
        c = sqlite3.connect(str(GAMES_DB_PATH))
        c.executescript(HOLDOUT_SCHEMA)
        c.execute("DELETE FROM holdout_positions")
        c.commit()
        c.close()
    r = agreement(args.net)
    print("  ".join(f"{k}={v}" for k, v in r.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
