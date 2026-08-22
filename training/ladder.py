#!/usr/bin/env python3
"""A promotion LADDER: a pool of the best nets, rated against each other.

Why this exists
---------------
The old rule was one line: promote the candidate if its Wilson lower bound beat
0.5, otherwise throw it away and retrain from the champion next cycle. Two
things were wrong with that.

1. The bar was much higher than it looked. `lb95 > 0.5` over 1000 games needs a
   score of ~0.531, i.e. **+21 Elo, proven**, in a single cycle. Real training
   does not move 21 Elo per cycle, so the loop rejected everything and made no
   progress for three cycles running.
2. A rejected candidate was DELETED. The next cycle retrained from the same
   champion on a slightly bigger corpus, so the loop could never cross a valley
   -- it kept re-rolling the same dice from the same seed, and every cycle's
   optimisation work was discarded.

The ladder fixes both:

* **A +5 Elo bar to dethrone** the champion, not +21.
* **The pool keeps the N best nets, forever.** Nothing is deleted, so a
  promotion can never lose progress -- the worst case is that a lucky net sits
  at the top for a cycle and loses the seat back.
* **A gauntlet.** A candidate that cannot beat the champion still plays the
  lower rungs; beating any of them earns a pool seat.
* **Patience.** A candidate that beats nobody becomes the next cycle's training
  SEED anyway, for up to `patience` cycles, so learning accumulates instead of
  restarting.

Ratings are a Bradley-Terry fit over EVERY match the ladder has ever recorded,
not a per-cycle verdict. That is what makes a loose +5 bar safe: a net promoted
on noise plays again next cycle, loses, and its rating falls back on its own.

No JSON in the data path -- the ladder is a sqlite DB (project hard rule 1).
"""
from __future__ import annotations

import hashlib
import math
import shutil
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

# A Bradley-Terry fit over a handful of players with a few undefeated results is
# degenerate: an unbeaten net has infinite rating. Every player therefore gets
# PRIOR_GAMES virtual games (half won, half lost) against a fixed anchor at 0
# Elo. It keeps ratings finite and shrinks a short result toward the seed.
PRIOR_GAMES = 2.0
_MM_ITERS = 2000
_MM_TOL = 1e-12

SCHEMA = """
CREATE TABLE IF NOT EXISTS members (
    sha      TEXT PRIMARY KEY,
    path     TEXT NOT NULL,
    cycle    INTEGER,
    created  TEXT,
    rating   REAL DEFAULT 0.0,
    played   INTEGER DEFAULT 0,
    active   INTEGER DEFAULT 1,
    is_seed  INTEGER DEFAULT 0,
    note     TEXT
);
CREATE TABLE IF NOT EXISTS matches (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    cycle   INTEGER,
    created TEXT,
    a_sha   TEXT NOT NULL,
    b_sha   TEXT NOT NULL,
    games   INTEGER,
    w       INTEGER,
    l       INTEGER,
    d       INTEGER,
    score   REAL,
    lb95    REAL,
    elo     REAL,
    budget  TEXT
);
CREATE TABLE IF NOT EXISTS lineage (
    k TEXT PRIMARY KEY,
    v TEXT
);
"""


# ---------------------------------------------------------------------------
# score <-> Elo
# ---------------------------------------------------------------------------

def score_to_elo(score: float) -> float:
    """Elo difference implied by an expected score. Clamped, not infinite."""
    s = min(max(float(score), 1e-4), 1 - 1e-4)
    return -400.0 * math.log10(1.0 / s - 1.0)


def elo_to_score(elo: float) -> float:
    """Expected score implied by an Elo difference."""
    return 1.0 / (1.0 + 10.0 ** (-float(elo) / 400.0))


def wilson_lb(wins: float, n: int, z: float = 1.96) -> float:
    if n <= 0:
        return 0.0
    p = wins / n
    d = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return (centre - margin) / d


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# one gauntlet match
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MatchResult:
    """One block of games between a candidate (A) and an opponent (B)."""
    w: int
    l: int
    d: int

    @property
    def n(self) -> int:
        return self.w + self.l + self.d

    @property
    def points(self) -> float:
        return self.w + 0.5 * self.d

    @property
    def score(self) -> float:
        return self.points / self.n if self.n else 0.0

    @property
    def lb95(self) -> float:
        return wilson_lb(self.points, self.n)

    @property
    def elo(self) -> float:
        return score_to_elo(self.score)

    def __add__(self, other: "MatchResult") -> "MatchResult":
        """Pool two blocks of the same pairing into one measurement."""
        return MatchResult(self.w + other.w, self.l + other.l, self.d + other.d)


# The decision a gauntlet rung produces.
PASS = "pass"                 # cleared the bar outright
NEEDS_CONFIRM = "confirm"     # cleared the bar but inside the noise band
FAIL = "fail"


def rung_verdict(res: MatchResult, promote_elo: float) -> str:
    """Did this block clear the promotion bar, and is the answer trustworthy?

    Deliberately two-tiered. A +5 Elo bar is a score of 0.5072, and the measured
    noise floor of a 1000-game gate on this box is +-3.1% -- a champion gated
    against ITSELF scored 0.521. So a single block that clears +5 but whose
    lower bound does not clear even is a coin flip, and gets a second block
    before it is believed. A block that clears +5 AND whose lb95 clears even is
    already evidence and is taken as it stands.
    """
    if res.n <= 0:
        return FAIL
    if res.elo < promote_elo:
        return FAIL
    return PASS if res.lb95 > 0.5 else NEEDS_CONFIRM


# ---------------------------------------------------------------------------

# How far below the champion a candidate may be and still seed the next cycle.
#
# Patience is meant to let optimisation work ACCUMULATE. It cannot resurrect a
# lineage: a seed 61 Elo down gated -64.7 on 2026-08-22 because two epochs at
# lr 5e-5 do not recover that. Roughly, gate_elo ~= seed_rating - champion_rating.
# 25 Elo is inside a single gate's error bar (~+-22 at 1000 games), so a
# candidate that merely lost a close match still carries forward.
MAX_SEED_DEFICIT = 25.0


@dataclass
class Member:
    sha: str
    path: Path
    cycle: int
    rating: float
    played: int
    is_seed: bool
    note: str

    @property
    def short(self) -> str:
        return self.sha[:12]


class Ladder:
    """The pool of best nets plus every match ever played between them."""

    def __init__(self, db_path: Path, pool_dir: Path, size: int = 4):
        if size < 1:
            raise ValueError("ladder size must be >= 1")
        self.db_path = Path(db_path)
        self.pool_dir = Path(pool_dir)
        self.size = int(size)
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        con = self._con()
        con.executescript(SCHEMA)
        con.commit()
        con.close()

    def _con(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path))
        con.row_factory = sqlite3.Row
        return con

    # -- membership ---------------------------------------------------------

    def admit(self, weights: Path, cycle: int, note: str = "",
              is_seed: bool = False) -> Member:
        """Copy `weights` into the pool and give it a seat.

        The file is COPIED, never referenced in place: the trainer's output
        directory is wiped at the start of every cycle, so a pool that pointed
        at `train_c7/net_weights_best.bin` would hold four dangling paths by
        cycle 8 and could not replay a single match.
        """
        weights = Path(weights)
        sha = sha256_file(weights)
        dest = self.pool_dir / f"net_{sha[:12]}.bin"
        if not dest.is_file() or sha256_file(dest) != sha:
            shutil.copy2(weights, dest)
        con = self._con()
        row = con.execute("SELECT sha FROM members WHERE sha=?", (sha,)).fetchone()
        if row is None:
            con.execute(
                "INSERT INTO members(sha,path,cycle,created,rating,played,active,"
                "is_seed,note) VALUES(?,?,?,?,0.0,0,1,?,?)",
                (sha, str(dest), int(cycle),
                 datetime.now(timezone.utc).isoformat(), int(is_seed), note))
        else:
            con.execute("UPDATE members SET active=1, path=? WHERE sha=?",
                        (str(dest), sha))
        con.commit()
        con.close()
        self.recompute_ratings()
        return self.get(sha)

    def get(self, sha: str) -> Member:
        con = self._con()
        r = con.execute("SELECT * FROM members WHERE sha=?", (sha,)).fetchone()
        con.close()
        if r is None:
            raise KeyError(f"no ladder member {sha[:12]}")
        return self._row(r)

    @staticmethod
    def _row(r: sqlite3.Row) -> Member:
        return Member(r["sha"], Path(r["path"]), int(r["cycle"] or 0),
                      float(r["rating"] or 0.0), int(r["played"] or 0),
                      bool(r["is_seed"]), r["note"] or "")

    def members(self, active_only: bool = True) -> list[Member]:
        """Pool members, strongest first.

        Ties break on games played then sha, never on insertion order: a fresh
        net and the champion both sit at exactly 0.0 before any match is
        recorded, and an unstable order there would make `champion()` flip
        between two files at random.
        """
        con = self._con()
        q = "SELECT * FROM members"
        if active_only:
            q += " WHERE active=1"
        rows = con.execute(q).fetchall()
        con.close()
        out = [self._row(r) for r in rows]
        out.sort(key=lambda m: (-m.rating, -m.played, m.sha))
        return out

    def champion(self) -> Member:
        ms = self.members()
        if not ms:
            raise RuntimeError("ladder is empty; seed it first")
        return ms[0]

    def trim(self, protected: set[str] | None = None) -> list[Member]:
        """Retire the weakest members beyond `size`, preserving protected seats.

        Retired means `active=0`, NOT deleted: the weights file and every match
        it played stay on disk. Protected seats are used while a candidate is
        being evaluated so a lower-rung result cannot retire the current
        champion before the direct champion gate has passed.
        """
        protected = protected or set()
        ms = self.members()
        excess = max(0, len(ms) - self.size)
        retired = [m for m in reversed(ms) if m.sha not in protected][:excess]
        if not retired:
            return []
        con = self._con()
        con.executemany("UPDATE members SET active=0 WHERE sha=?",
                        [(m.sha,) for m in retired])
        con.commit()
        con.close()
        return retired

    # -- matches ------------------------------------------------------------

    def record_match(self, cycle: int, a_sha: str, b_sha: str,
                     res: MatchResult, budget: str) -> None:
        if a_sha == b_sha:
            raise ValueError("a match of a net against itself carries no rating "
                             "information and would corrupt the fit")
        con = self._con()
        con.execute(
            "INSERT INTO matches(cycle,created,a_sha,b_sha,games,w,l,d,score,"
            "lb95,elo,budget) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (int(cycle), datetime.now(timezone.utc).isoformat(), a_sha, b_sha,
             res.n, res.w, res.l, res.d, round(res.score, 6),
             round(res.lb95, 6), round(res.elo, 3), budget))
        con.commit()
        con.close()
        self.recompute_ratings()

    def cycle_matches(self, cycle: int, a_sha: str, b_sha: str,
                      budget: str | None = None) -> list[MatchResult]:
        """Return durable blocks for one cycle/pair, for safe gauntlet resume."""
        con = self._con()
        if budget is None:
            rows = con.execute(
                "SELECT w,l,d FROM matches WHERE cycle=? AND a_sha=? AND b_sha=? "
                "ORDER BY id", (int(cycle), a_sha, b_sha)).fetchall()
        else:
            rows = con.execute(
                "SELECT w,l,d FROM matches WHERE cycle=? AND a_sha=? AND b_sha=? "
                "AND budget=? ORDER BY id", (int(cycle), a_sha, b_sha, budget)
            ).fetchall()
        con.close()
        return [MatchResult(int(r["w"]), int(r["l"]), int(r["d"])) for r in rows]

    def recompute_ratings(self) -> dict[str, float]:
        """Bradley-Terry fit over the FULL match history, anchored on the seed.

        Not an incremental Elo update. An incremental K-factor bakes in the
        order results arrived and cannot revise a rating when later evidence
        contradicts an early lucky block -- which is exactly the case a +5 Elo
        promotion bar creates. Refitting from the whole table means a net that
        won its seat on noise loses it as soon as it plays again.
        """
        con = self._con()
        shas = [r["sha"] for r in con.execute("SELECT sha FROM members")]
        if not shas:
            con.close()
            return {}
        rows = con.execute("SELECT a_sha,b_sha,w,l,d FROM matches").fetchall()
        idx = {s: i for i, s in enumerate(shas)}
        n = len(shas)
        wins = [PRIOR_GAMES / 2.0] * n          # fractional wins, incl. prior
        pair = [[0.0] * n for _ in range(n)]    # games between i and j
        played = [0] * n
        for r in rows:
            a, b = r["a_sha"], r["b_sha"]
            if a not in idx or b not in idx:
                continue
            i, j = idx[a], idx[b]
            ga = float(r["w"]) + 0.5 * float(r["d"])
            gb = float(r["l"]) + 0.5 * float(r["d"])
            tot = ga + gb
            wins[i] += ga
            wins[j] += gb
            pair[i][j] += tot
            pair[j][i] += tot
            played[i] += int(tot)
            played[j] += int(tot)

        gamma = [1.0] * n
        for _ in range(_MM_ITERS):
            delta = 0.0
            for i in range(n):
                denom = PRIOR_GAMES / (gamma[i] + 1.0)   # virtual anchor at 0 Elo
                for j in range(n):
                    if pair[i][j]:
                        denom += pair[i][j] / (gamma[i] + gamma[j])
                new = wins[i] / denom if denom > 0 else gamma[i]
                delta = max(delta, abs(new - gamma[i]))
                gamma[i] = new
            if delta < _MM_TOL:
                break

        ratings = {s: 400.0 * math.log10(max(gamma[idx[s]], 1e-9)) for s in shas}
        # Anchor on the seed so "+12" reads as "+12 Elo over the net we started
        # from" rather than an arbitrary offset that drifts with every fit.
        seed_row = con.execute(
            "SELECT sha FROM members WHERE is_seed=1 ORDER BY cycle LIMIT 1"
        ).fetchone()
        if seed_row is not None and seed_row["sha"] in ratings:
            off = ratings[seed_row["sha"]]
            ratings = {s: v - off for s, v in ratings.items()}
        con.executemany("UPDATE members SET rating=?, played=? WHERE sha=?",
                        [(round(ratings[s], 3), played[idx[s]], s) for s in shas])
        con.commit()
        con.close()
        return ratings

    def head_to_head(self, a_sha: str, b_sha: str) -> MatchResult:
        """Everything A and B have ever played, from A's side."""
        con = self._con()
        rows = con.execute(
            "SELECT a_sha,w,l,d FROM matches WHERE (a_sha=? AND b_sha=?) "
            "OR (a_sha=? AND b_sha=?)", (a_sha, b_sha, b_sha, a_sha)).fetchall()
        con.close()
        tot = MatchResult(0, 0, 0)
        for r in rows:
            tot = tot + (MatchResult(int(r["w"]), int(r["l"]), int(r["d"]))
                         if r["a_sha"] == a_sha
                         else MatchResult(int(r["l"]), int(r["w"]), int(r["d"])))
        return tot

    # -- lineage / patience -------------------------------------------------

    def _get(self, k: str, default: str = "") -> str:
        con = self._con()
        r = con.execute("SELECT v FROM lineage WHERE k=?", (k,)).fetchone()
        con.close()
        return r["v"] if r is not None else default

    def _set(self, k: str, v) -> None:
        con = self._con()
        con.execute("INSERT OR REPLACE INTO lineage(k,v) VALUES(?,?)", (k, str(v)))
        con.commit()
        con.close()

    @property
    def patience_fails(self) -> int:
        try:
            return int(self._get("patience_fails", "0") or 0)
        except ValueError:
            return 0

    def training_seed(self) -> Path:
        """Where the next cycle's training starts.

        Normally the champion. After a cycle that beat nobody, the CANDIDATE --
        that is the whole point of patience. Retraining from the champion after
        every failure re-rolls the same dice from the same place; the loop did
        exactly that for three cycles and moved nowhere.
        """
        p = self._get("seed_path", "")
        if p and Path(p).is_file():
            return Path(p)
        return self.champion().path

    def keep_trying(self, candidate: Path, patience: int,
                    max_seed_deficit: float = MAX_SEED_DEFICIT
                    ) -> tuple[bool, int, str]:
        """The candidate beat nobody. Carry it forward, or give up on the line?

        Returns (carried_forward, fails_after, reason).

        Patience exists so optimisation work accumulates: retraining from the
        champion after every failure re-rolls the same dice from the same place,
        and the loop did exactly that for three cycles and moved nowhere. That
        reasoning holds only while the candidate is somewhere NEAR the champion.

        It stopped holding on 2026-08-22. The pool RETIRED a candidate at rating
        +31.3 -- too weak for a four-net pool whose weakest member was +54.1 --
        and patience seeded the next cycle from that same net, 61.2 Elo below
        the champion it would then be gated against. Two mechanisms each doing
        their job: trimming says "not good enough to keep", patience says "train
        on it anyway". The candidate duly gated -64.7, almost exactly its seed's
        own deficit, because two epochs at lr 5e-5 cannot recover 61 Elo.

        So carrying forward is now conditional on the candidate being within
        `max_seed_deficit` of the champion. Beyond that the line has not
        "not yet succeeded", it has drifted, and the only useful thing to do is
        start again from the champion.
        """
        fails = self.patience_fails + 1
        cand_sha = sha256_file(candidate)
        rated = {m.sha: m for m in self.members(active_only=False)}
        champ = self.champion()
        cand = rated.get(cand_sha)

        if cand is not None:
            deficit = champ.rating - cand.rating
            if deficit > max_seed_deficit:
                self._set("seed_path", "")
                self._set("patience_fails", 0)
                return False, 0, (
                    f"seed reset: candidate {cand_sha[:12]} is {deficit:.1f} Elo "
                    f"below the champion (limit {max_seed_deficit:.0f}). Training "
                    f"from it cannot reach the champion in one cycle; patience "
                    f"carries a line forward, it does not resurrect one.")

        if fails < max(1, int(patience)):
            keep = self.pool_dir / "pending_seed.bin"
            shutil.copy2(candidate, keep)
            self._set("seed_path", str(keep))
            self._set("patience_fails", fails)
            return True, fails, "carried forward"
        self._set("seed_path", "")
        self._set("patience_fails", 0)
        return False, fails, "patience exhausted"

    def reset_patience(self, seed: Path | None = None) -> None:
        self._set("patience_fails", 0)
        self._set("seed_path", str(seed) if seed else "")

    # -- reporting ----------------------------------------------------------

    def table(self, active_only: bool = True) -> str:
        lines = ["  rank  rating   games  cycle  net           note"]
        for i, m in enumerate(self.members(active_only=active_only), 1):
            lines.append(f"  {i:>4}  {m.rating:+7.1f}  {m.played:>6}  "
                         f"{m.cycle:>5}  {m.short}  {m.note}")
        return "\n".join(lines)


def _main() -> int:
    """Read-only view of the pool. Never mutates -- the loop owns promotion."""
    import argparse

    _RUN = Path(__file__).resolve().parent / "runs" / "flywheel"
    ap = argparse.ArgumentParser(description="Show the promotion ladder.")
    ap.add_argument("--db", type=Path, default=_RUN / "ladder.db")
    ap.add_argument("--pool", type=Path, default=_RUN / "pool")
    ap.add_argument("--all", action="store_true",
                    help="include retired members (retired means dropped from "
                         "the pool, never deleted)")
    ap.add_argument("--matches", type=int, default=10,
                    help="how many recent matches to show")
    a = ap.parse_args()
    if not a.db.is_file():
        print(f"no ladder at {a.db} -- the loop creates it on its first cycle")
        return 1
    lad = Ladder(a.db, a.pool)
    print(lad.table(active_only=not a.all))
    seed = lad._get("seed_path", "")
    print(f"\npatience fails: {lad.patience_fails}"
          f"{f'   pending seed: {Path(seed).name}' if seed else ''}")
    if a.matches > 0:
        con = lad._con()
        rows = con.execute(
            "SELECT cycle,a_sha,b_sha,games,w,l,d,elo,budget FROM matches "
            "ORDER BY id DESC LIMIT ?", (a.matches,)).fetchall()
        con.close()
        if rows:
            print("\n  cycle  challenger    opponent      games       elo  budget")
            for r in rows:
                print(f"  {r['cycle']:>5}  {r['a_sha'][:12]}  {r['b_sha'][:12]}  "
                      f"{r['games']:>5}  {r['elo']:+8.1f}  {r['budget']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
