"""Is the training corpus contaminated, starved, or missing labels?

    py -3.12 training/corpus_health.py

One command, no flags, read-only. It exists because this project's training
failures have all been DATA-COMPOSITION failures that no stage reported:

  * 1,740,014 graded outcomes whose positions were never materialized, dropped
    silently by an inner join
  * 1,704,655 of those then discarded because a gamma-discount was read as an
    ambiguity
  * 1,495,875 blendable positions with the Stockfish blend switched off
  * 26,532 Claustrophobia arena OUTCOMES excluded because the source was NAMED
    `claustrophobia_arena` and matched no allowlist suffix
  * and the headline: the corpus is our own self-play almost end to end, so a
    strong net trained on it regresses toward the strength of the games

Every one of those was invisible in every number the pipeline printed. A corpus
that cannot describe itself is how a training process stays fragile: it kept
"working" right up until the data changed, and then failed in a way that looked
like a bug in the trainer.

THE THREE QUESTIONS
-------------------
CONTAMINATION -- how much of the target signal is the model's own opinion
    rather than a game result? Self-distillation cannot exceed the evaluator it
    already is. `*_engine` / `*_nn` are raw eval and must not be trained on;
    `*_search` is the improvement operator and is legitimate at a blend weight,
    which is why it is reported separately rather than lumped in.

TEACHER SHARE -- how much comes from a player STRONGER than us? Train on games
    weaker than the seed and the seed gets worse. This is the number that was
    0.401% when every cycle was losing Elo.

MISSING -- positions the corpus holds but cannot train on, because they carry
    no admissible label at all.

Exit code is 1 when a threshold is breached, so it can gate a pipeline rather
than merely inform one.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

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

# Sources produced by a player measurably stronger than Titanium.
# zero.ink is ~300 Elo above us; Claustrophobia is an AlphaZero engine that
# beats Ka and Zero-Ink; wallz is human/Ishtar-assisted play.
STRONG_MARKERS = ("zeroink", "claustro", "wallz")

MIN_TEACHER_SHARE = 0.05   # below this, training regresses toward self-play
MAX_OPINION_SHARE = 0.50   # above this, the target is mostly the net's own view


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-teacher-share", type=float, default=MIN_TEACHER_SHARE)
    ap.add_argument("--max-opinion-share", type=float, default=MAX_OPINION_SHARE)
    args = ap.parse_args()

    if not LABELS_DB.is_file():
        print(f"missing {LABELS_DB}", file=sys.stderr)
        return 2
    con = sqlite3.connect(f"file:{LABELS_DB}?mode=ro", uri=True)
    con.execute("PRAGMA query_only = 1")

    counts = dict(con.execute("SELECT source, COUNT(*) FROM labels GROUP BY source"))
    total = sum(counts.values())
    if not total:
        print("corpus has no labels", file=sys.stderr)
        return 2

    def bucket(src: str) -> str:
        if src.endswith("_outcome"):
            return "outcome"
        if src.endswith("_search"):
            return "search"
        return "eval"          # *_engine, *_nn, anything else

    by = {"outcome": 0, "search": 0, "eval": 0}
    for s, n in counts.items():
        by[bucket(s)] += n

    print(f"CORPUS  {total:,} labels across {len(counts)} sources\n")
    print("  by kind")
    for k in ("outcome", "search", "eval"):
        role = {"outcome": "game result -- ground truth",
                "search":  "our search -- improvement operator, blend at lambda",
                "eval":    "raw model opinion -- self-distillation, must be excluded"}[k]
        print(f"    {by[k]:>10,}  {by[k]/total:>6.2%}  {k:<8}  {role}")

    outcome_total = by["outcome"] or 1
    strong = {s: n for s, n in counts.items()
              if s.endswith("_outcome") and any(m in s for m in STRONG_MARKERS)}
    strong_n = sum(strong.values())
    print(f"\n  teacher share of OUTCOMES (a player stronger than us)")
    for s, n in sorted(strong.items(), key=lambda kv: -kv[1]):
        print(f"    {n:>10,}  {n/outcome_total:>6.2%}  {s}")
    if not strong:
        print("    (none)")
    print(f"    {strong_n:>10,}  {strong_n/outcome_total:>6.2%}  TOTAL")
    print(f"    {outcome_total-strong_n:>10,}  "
          f"{(outcome_total-strong_n)/outcome_total:>6.2%}  our own play")

    failures_pending: list[str] = []
    blendable = con.execute("""SELECT COUNT(*) FROM (
        SELECT pos_key FROM labels WHERE source LIKE '%_outcome'
        INTERSECT
        SELECT pos_key FROM labels WHERE source LIKE '%_search')""").fetchone()[0]
    trainable = con.execute(
        "SELECT COUNT(DISTINCT pos_key) FROM labels "
        "WHERE source LIKE '%_outcome' OR source LIKE '%_search'").fetchone()[0]
    stored = con.execute("SELECT COUNT(*) FROM positions").fetchone()[0]
    # Both directions matter and they are DIFFERENT failures. A label with no
    # position row is dropped by the cache builder's inner join without a word
    # -- that is how 1,740,014 graded outcomes went missing. A position with no
    # label is simply dead weight. Reporting only the difference hides which.
    labelled_no_row = con.execute("""SELECT COUNT(*) FROM (
        SELECT pos_key FROM labels
         WHERE source LIKE '%_outcome' OR source LIKE '%_search'
        EXCEPT SELECT pos_key FROM positions)""").fetchone()[0]
    row_no_label = con.execute("""SELECT COUNT(*) FROM (
        SELECT pos_key FROM positions
        EXCEPT SELECT pos_key FROM labels
         WHERE source LIKE '%_outcome' OR source LIKE '%_search')""").fetchone()[0]
    print(f"\n  coverage")
    print(f"    {stored:>10,}  positions stored")
    print(f"    {trainable:>10,}  distinct positions carrying an admissible label")
    print(f"    {labelled_no_row:>10,}  LABELLED BUT NO POSITION ROW -- the cache "
          f"builder's inner join drops these SILENTLY")
    print(f"    {row_no_label:>10,}  stored but unlabelled (dead weight, harmless)")
    print(f"    {blendable:>10,}  blendable (outcome AND search present)")
    if labelled_no_row:
        failures_pending.append(
            f"{labelled_no_row:,} labelled positions have no row in `positions`. "
            f"They will be dropped by the cache build without appearing in any "
            f"count. Run materialize_pending_positions.py after enqueuing them.")

    failures = list(failures_pending)
    teacher_share = strong_n / outcome_total
    opinion_share = by["eval"] / total
    if teacher_share < args.min_teacher_share:
        failures.append(
            f"teacher share {teacher_share:.2%} < {args.min_teacher_share:.0%}. "
            f"The corpus is essentially our own self-play, so training pulls the "
            f"net toward the strength of the games rather than past it. Label "
            f"more games from a stronger player before training.")
    if opinion_share > args.max_opinion_share:
        failures.append(
            f"raw-eval share {opinion_share:.2%} > {args.max_opinion_share:.0%}. "
            f"These must stay excluded from targets; if they are being trained "
            f"on, the net is being taught to reproduce itself.")

    print()
    if failures:
        for f in failures:
            print(f"  FAIL: {f}\n")
        return 1
    print("  OK: composition is within thresholds.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
