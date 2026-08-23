#!/usr/bin/env python3
"""Build a ws20 feature cache from a db_import labels.db.

This is for isolated segments such as generated self-play.  It keeps those
segments trainable with CachedDataset + position_usage retirement without
promoting them into the main teacher Parquet dataset.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

_TRAINING = Path(__file__).resolve().parent
if str(_TRAINING) not in sys.path:
    sys.path.insert(0, str(_TRAINING))

from build_feature_cache import FV_LEN, FEATURE_SCHEMA, make_fingerprint, record_to_fv
from label_resolution import resolve_position_label_bundle
from label_weights import (game_phase_from_packed, game_phase_from_record,
                           game_phase_from_walls)
from safe_db_ops import assert_not_wal_or_journal, assert_wal_not_bloated
from titanium_training.validation.engine_identity import load_expected_stamp


_PENDING_SCHEMA = """
CREATE TABLE IF NOT EXISTS cache_pending_positions (
    pos_key TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS cache_pending_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    bootstrapped INTEGER NOT NULL DEFAULT 0
);
INSERT OR IGNORE INTO cache_pending_state(id, bootstrapped) VALUES (1, 0);
"""


def main() -> int:
    from prep_guard import guard_real_work

    guard_real_work("dataset_finalization", detail="build_cache_from_labels_db.py")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels-db", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20260625)
    ap.add_argument("--force", action="store_true",
                    help="DELETE the cache and rebuild every position from "
                         "scratch. Almost never what you want -- see "
                         "--rebuild-features. Refuses to run on its own.")
    ap.add_argument("--rebuild-features", action="store_true",
                    help="Confirms you really mean --force. Required with it.")
    ap.add_argument("--incremental", action="store_true",
                    help="THE DEFAULT when a complete cache already exists -- you "
                         "do not need to pass this. Appends only positions not "
                         "already cached. Feature vectors live on the position "
                         "rows, so a full rebuild re-reads the ENTIRE corpus to "
                         "add one cycle's games. Targets of already-cached "
                         "positions keep the value they had; --force "
                         "--rebuild-features refreshes them corpus-wide.")
    ap.add_argument("--allow-source-suffix",
                    default="_outcome",
                    help="Comma-separated SUFFIXES a label source must end with "
                         "to be trained on. Default `_outcome`: only real game "
                         "outcomes. This is an ALLOWLIST and it takes precedence "
                         "over --exclude-sources, because a denylist fails OPEN "
                         "-- the old one missed every *_search source, so ~42%% "
                         "of labels were model opinion including the champion's "
                         "own search. Pass an empty string to fall back to the "
                         "denylist. "
                         "DO NOT add `_search` here. It was tried on 2026-08-23 "
                         "(1,495,875 positions carry both an outcome and a search "
                         "value, so lam=0.25 blending becomes possible) and the "
                         "net gated **-220.9 Elo**, against -61.4 for the same "
                         "corpus without it. `barrier-race` had already measured "
                         "OUTCOME beating SEARCH25 and SEARCH50; enabling it "
                         "overrode a measured negative with an argument and cost "
                         "160 Elo. `*_engine` and `*_nn` never match this suffix "
                         "and must not be added either.")
    ap.add_argument("--exclude-sources",
                    default="oracle_mixed_outcome,oracle_selfplay_outcome,"
                            "oracle_selfplay_engine,oracle_mixed_engine,"
                            "claustro_nn,ka_nn,"
                            "overnight_selfplay_engine,overnight_mixed_engine,"
                            "pool_selfplay_engine,pool_prior_epoch_engine,"
                            "pool_generation_engine,pool_v17_vs_v16_engine,"
                            "zeroink_engine,zeroink_nn,wallz_engine,"
                            "claustro_selfplay_engine,"
                            # Raw self-eval, i.e. self-distillation. Excluded
                            # DELIBERATELY and by name -- it was previously
                            # dropped only because it matched no allowed suffix,
                            # which is an accident that happens to be right and
                            # is therefore worse than a decision.
                            "overnight_selfplay_discounted_engine,"
                            "selfplay_teacher_eval,"
                            # Our own SEARCH output. Excluded BY NAME, not by
                            # accident, because it was measured: blending it at
                            # lam=0.25 gated -220.9 Elo against -61.4 without it
                            # (2026-08-23, 1000 games), and barrier-race had
                            # already found OUTCOME beating SEARCH25/SEARCH50.
                            # Naming them here is what lets the silent-drop guard
                            # tell a decision from an oversight.
                            "titanium_champion_search,"
                            "overnight_selfplay_search,"
                            "overnight_selfplay_discounted_search,"
                            "overnight_mixed_search",
                    help="Comma-separated label sources to leave out. The default "
                         "excludes every source that is NOT a game outcome: all "
                         "`*_engine` sources (the engine's own eval), claustro_nn and "
                         "ka_nn (raw AZ value heads), and the oracle family "
                         "(oracle_selfplay is 99.7%% P0 over 14,069 games). "
                         "Measured 2026-08-16: 54.4%% of labels were model opinion "
                         "rather than outcomes, which is self-distillation -- the net "
                         "is taught to reproduce the evaluator it already is, so it "
                         "cannot exceed it. This is the DEFAULT rather than a flag "
                         "because the corpus that produced a strength collapse is the "
                         "one you get by forgetting to pass it.")
    args = ap.parse_args()

    # ── Guard: never operate on a DB with a bloated WAL. ─────────────────────
    # A WAL > 2 GB means a previous operation didn't commit properly. Operating
    # now risks the same corruption that destroyed labels_turso.db on 2026-08-20
    # (16.5 GB WAL deleted mid-connection → 55 GB DB corrupted).
    assert_wal_not_bloated(args.labels_db)

    # ── STOP. A full rebuild is almost never what you want. ──────────────────
    #
    # Feature vectors live on the position rows (positions.feature_vec) and are
    # a pure function of the record, so they are computed ONCE, EVER. A full
    # rebuild re-reads and re-writes the entire corpus -- ~25 minutes at 1.9M
    # positions -- to add one cycle's games. `--incremental` appends only what
    # is new and takes seconds.
    #
    # A CHANGED ENGINE HASH IS NOT A REASON TO REBUILD. That mistake cost ~50
    # minutes on 2026-08-17: the engine was rebuilt for a node-limit fix that
    # touches the `go` parser and the search stop condition, nothing that feeds
    # featurization, and the cache was nuked anyway "because the stamp moved".
    # Rebuild only when something that actually PRODUCES features changed --
    # eval, CAT, the feature schema, or record_to_fv itself.
    if args.force and not args.rebuild_features:
        raise SystemExit(
            "\n"
            "  REFUSING --force.\n"
            "\n"
            "  This DELETES the cache and re-reads every position in the corpus.\n"
            "  You almost certainly want --incremental instead: feature vectors\n"
            "  are stored on the position rows, so new games cost seconds.\n"
            "\n"
            "  A full rebuild is correct ONLY when the features themselves changed:\n"
            "    - eval / CAT / field-plane code\n"
            "    - the feature schema or record_to_fv\n"
            "    - targets need refreshing corpus-wide\n"
            "\n"
            "  A different engine binary hash on its own is NOT a reason.\n"
            "\n"
            "  If you are certain, re-run with:  --force --rebuild-features\n")
    if args.force and args.rebuild_features:
        print("  FULL REBUILD: discarding the cache and re-reading the entire "
              "corpus. This is the slow path; --incremental is the normal one.",
              flush=True)

    # ── One build at a time, enforced. ───────────────────────────────────────
    #
    # A note in CLAUDE.md does not stop a second build being launched. On
    # 2026-08-17 two collided on positions.bin (PermissionError, WinError 32)
    # and killing them discarded 600k positions of finished work. The lock
    # carries the owning pid so a crashed build does not wedge the next one.
    _lock = args.cache_dir / "BUILD_IN_PROGRESS.lock"
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    if _lock.is_file():
        try:
            _owner = int(_lock.read_text(encoding="utf-8").split()[0])
        except Exception:
            _owner = -1
        _alive = False
        if _owner > 0:
            try:
                import subprocess as _sp
                _out = _sp.run(["tasklist", "/FI", f"PID eq {_owner}", "/NH"],
                               capture_output=True, text=True, timeout=30).stdout
                _alive = str(_owner) in _out
            except Exception:
                _alive = True          # cannot tell -> assume it is running
        if _alive:
            raise SystemExit(
                f"\n  REFUSING: another cache build (pid {_owner}) is already "
                f"running against\n  {args.cache_dir}\n\n"
                f"  Two builds collide on positions.bin and BOTH lose their work.\n"
                f"  Wait for it, or kill pid {_owner} first.\n")
        print(f"  stale lock from dead pid {_owner}; taking over", flush=True)
    _lock.write_text(f"{os.getpid()} {datetime.now().isoformat(timespec='seconds')}\n",
                     encoding="utf-8")
    import atexit as _atexit
    _atexit.register(lambda: _lock.unlink(missing_ok=True))

    if not args.labels_db.is_file():
        raise FileNotFoundError(args.labels_db)
    cache_dir = args.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    # --incremental EXPECTS a populated cache dir -- appending to it is the
    # whole point. Without this exemption the guard rejected every incremental
    # run, and a test that only compared the resulting files "passed" because
    # the failed run left the previous build untouched.
    # INCREMENTAL IS THE DEFAULT. Appending is the correct action in every
    # routine case, so it is what happens when nobody says otherwise -- the
    # operator should have to ask for the expensive path, not remember to avoid
    # it. Requiring a flag for the cheap behaviour is what put `--force` in
    # people's fingers, and `--force` deletes a finished cache.
    _usable_cache = all((cache_dir / n).is_file() for n in
                        ("positions.bin", "row_position_keys.npy", "meta.json"))
    if _usable_cache and not args.force and not args.incremental:
        args.incremental = True
        print("  no mode given -> INCREMENTAL (the default): keeping the "
              "existing cache and appending only new positions.\n"
              "  A full rebuild would re-read the entire corpus to add one "
              "cycle; it needs --force --rebuild-features and a real reason "
              "(schema or record_to_fv changed).", flush=True)
    # The concurrency lock (BUILD_IN_PROGRESS.lock) is written by THIS process
    # further up, before we get here, so it must not count as pre-existing
    # content -- otherwise a build into a brand-new empty directory sees one
    # file, concludes "partial cache from a dead build", and refuses. That made
    # a first-ever build of any new cache dir impossible, and the suggested fix
    # (--force --rebuild-features) is the expensive full-rebuild path, on a
    # directory that had nothing in it to rebuild.
    _residue = sorted(p.name for p in cache_dir.iterdir()
                      if p.name != "BUILD_IN_PROGRESS.lock")
    if _residue and not _usable_cache and not args.force and not args.incremental:
        # Non-empty but NOT usable: a partial/dead build. Appending to it would
        # produce a cache whose rows do not match its keys, so this one case
        # genuinely needs a decision.
        raise RuntimeError(
            f"{cache_dir} holds a PARTIAL cache (no complete "
            f"positions.bin/row_position_keys.npy/meta.json set): {_residue}.\n"
            f"  Appending to it would misalign rows against keys. A previous "
            f"build died here.\n"
            f"  Finish it deliberately: --force --rebuild-features to start "
            f"over (stored feature_vec on the position rows is REUSED, so this "
            f"re-reads but does not re-featurize).")
    if args.force:
        for name in (
            "positions.bin",
            "row_position_keys.npy",
            "observation_counts.npy",
            "train_indices.npy",
            "val_indices.npy",
            "usage_counts.npy",
            "meta.json",
        ):
            (cache_dir / name).unlink(missing_ok=True)

    # Incremental: keep what is already cached and append only new positions.
    prior_keys: set[str] = set()
    prior_row_by_key: dict[str, int] = {}
    prior_rows = 0
    append_mode = False
    if args.incremental and not args.force:
        rpk = cache_dir / "row_position_keys.npy"
        pos_bin = cache_dir / "positions.bin"
        if rpk.is_file() and pos_bin.is_file():
            try:
                existing = np.load(rpk, allow_pickle=True)
                prior_keys = {str(k) for k in existing}
                prior_row_by_key = {str(k): i for i, k in enumerate(existing)}
                prior_rows = len(existing)
            except Exception as exc:
                raise RuntimeError(
                    "incremental cache metadata is unreadable; refusing to rebuild or append"
                ) from exc
            expected_bytes = prior_rows * FV_LEN * 4
            actual_bytes = pos_bin.stat().st_size
            if actual_bytes != expected_bytes:
                raise RuntimeError(
                    "incremental cache is inconsistent; refusing to rebuild or train: "
                    f"positions.bin={actual_bytes:,} bytes, expected={expected_bytes:,} "
                    f"for {prior_rows:,} row_position_keys"
                )
            append_mode = True
            print(f"  incremental: {prior_rows:,} positions already cached", flush=True)

    con = sqlite3.connect(str(args.labels_db))
    con.executescript(_PENDING_SCHEMA)
    bootstrapped = bool(con.execute(
        "SELECT bootstrapped FROM cache_pending_state WHERE id=1"
    ).fetchone()[0])
    pending_only = append_mode and bootstrapped
    if pending_only:
        pending_count = con.execute(
            "SELECT COUNT(*) FROM cache_pending_positions"
        ).fetchone()[0]
        if pending_count == 0:
            con.close()
            print("  incremental: no pending positions", flush=True)
            return 0

    # Sources excluded by default, each for a measured reason:
    #   oracle_mixed_outcome / oracle_selfplay_* -- the oracle_selfplay games are
    #     99.7% P0 wins across 14,069 games. Quoridor's first-player edge is a few
    #     percent, so that is a generation defect, and training on it teaches a
    #     first-player prior that does not exist.
    #   oracle_mixed_outcome -- 28.4% P0 wins over 35,342 games, ~900k labels.
    #     These are current-net vs previous-net games, so the outcome reflects
    #     which ENGINE sat on which side, not the value of the position. That is
    #     a confounded label, and it is the single largest skew in the store.
    #   claustro_nn, ka_nn -- raw AlphaZero value heads, roughly one rollout deep.
    #     Titanium's own search is worth far more, so these labels drag the net
    #     toward a weaker signal (model drift). It also adds exactly 1 position
    #     not already covered by another source.
    # ALLOWLIST, not a denylist.
    #
    # `--exclude-sources` was a hand-maintained denylist whose own help text
    # said it "excludes every source that is NOT a game outcome". It listed
    # every `*_engine` source that existed when it was written, and missed every
    # `*_search` source -- including `titanium_champion_search`, the CHAMPION'S
    # OWN SEARCH OUTPUT, 987,136 rows imported 2026-08-21. Measured on a 400k
    # sample: ~42% of surviving labels were model opinion.
    #
    # A denylist fails OPEN. Every new source name is admitted by default, and
    # nobody notices until a net trained on it loses. Measured 2026-08-22:
    # training from the CHAMPION still produced a candidate ~95 Elo worse
    # (gauntlet 0.3661 over 519 games), i.e. the training step was actively
    # harmful -- and this filter is the reason the objective was contaminated.
    #
    # The allowlist below fails CLOSED: a source is used only if it names an
    # OUTCOME, which is what the documented intent always was.
    allow_suffix = tuple(x.strip() for x in (args.allow_source_suffix or "").split(",") if x.strip())
    excluded = [x.strip() for x in (args.exclude_sources or "").split(",") if x.strip()]
    where = ""
    params: list = []
    if allow_suffix:
        # The two filters COMPOSE. The denylist was not all wrong -- it had two
        # jobs and only failed at one. It excluded model opinion (badly, missing
        # every *_search) AND it excluded degenerate OUTCOME sources for
        # measured reasons: `oracle_selfplay` is 99.7% P0 wins over 14,069
        # games. A suffix allowlist alone re-admits those, silently trading a
        # self-distillation bias for a first-player one.
        clauses = " OR ".join("l.source LIKE ?" for _ in allow_suffix)
        where = f"WHERE ({clauses})"
        params = [f"%{suf}" for suf in allow_suffix]
        if excluded:
            where += " AND l.source NOT IN (%s)" % ",".join("?" * len(excluded))
            params = params + excluded
    elif excluded:
        where = "WHERE l.source NOT IN (%s)" % ",".join("?" * len(excluded))
        params = excluded
    if pending_only:
        query = f"""
            SELECT l.pos_key, l.source, l.value_stm, l.n_samples,
                   -- Do NOT drag position_data through the sort. It is a
                   -- ~6 KB JSON blob per row, and for any row that already has
                   -- a stored feature_vec AND typed state columns it is pure
                   -- ballast: the vector is reused verbatim and the phase comes
                   -- from p0_walls/p1_walls. At 1.75M pending rows that is
                   -- ~10 GB of needless read + ORDER BY sort traffic, which is
                   -- most of what an "incremental" build was spending its time
                   -- on. The blob is still fetched for rows that genuinely
                   -- need featurizing.
                   CASE WHEN p.feature_vec IS NOT NULL AND p.p0_walls IS NOT NULL
                        THEN NULL ELSE p.position_data END AS position_data,
                   p.feature_vec,
                   p.p0_walls, p.p1_walls
            FROM cache_pending_positions q
            JOIN labels l ON l.pos_key = q.pos_key
            JOIN positions p ON p.pos_key = l.pos_key
            {where}
            ORDER BY l.pos_key, l.source
        """
    else:
        query = f"""
            SELECT l.pos_key, l.source, l.value_stm, l.n_samples,
                   -- Do NOT drag position_data through the sort. It is a
                   -- ~6 KB JSON blob per row, and for any row that already has
                   -- a stored feature_vec AND typed state columns it is pure
                   -- ballast: the vector is reused verbatim and the phase comes
                   -- from p0_walls/p1_walls. At 1.75M pending rows that is
                   -- ~10 GB of needless read + ORDER BY sort traffic, which is
                   -- most of what an "incremental" build was spending its time
                   -- on. The blob is still fetched for rows that genuinely
                   -- need featurizing.
                   CASE WHEN p.feature_vec IS NOT NULL AND p.p0_walls IS NOT NULL
                        THEN NULL ELSE p.position_data END AS position_data,
                   p.feature_vec,
                   p.p0_walls, p.p1_walls
            FROM labels l
            JOIN positions p ON p.pos_key = l.pos_key
            {where}
            ORDER BY l.pos_key, l.source
        """
    # ── No source may be dropped SILENTLY. ───────────────────────────────────
    #
    # Every filter in this file fails quiet, and it has cost the project twice
    # in one day: `_outcome` alone starved the Stockfish blend (1,495,875
    # blendable positions unused), and `claustrophobia_arena` -- 26,532 REAL
    # outcomes from the strongest teacher in the corpus -- matched neither
    # allowlist suffix and vanished because of how it was NAMED.
    #
    # So the build now enumerates what it is about to throw away. A source named
    # in --exclude-sources is a deliberate choice and passes. A source excluded
    # merely because nobody thought about it is a REFUSAL: that is the accident,
    # and it is invisible in every number downstream.
    _all_sources = {s: n for s, n in con.execute(
        "SELECT source, COUNT(*) FROM labels GROUP BY source")}
    _deliberate = set(excluded)
    _kept, _dropped = {}, {}
    for _s, _n in _all_sources.items():
        _in = (any(_s.endswith(suf) for suf in allow_suffix) if allow_suffix
               else _s not in _deliberate)
        if _in and _s not in _deliberate:
            _kept[_s] = _n
        else:
            _dropped[_s] = _n
    print(f"  label sources: {len(_kept)} kept ({sum(_kept.values()):,} labels), "
          f"{len(_dropped)} dropped ({sum(_dropped.values()):,})", flush=True)
    _accidental = {s: n for s, n in _dropped.items()
                   if s not in _deliberate and n >= 1000}
    for _s, _n in sorted(_dropped.items(), key=lambda kv: -kv[1]):
        _why = "named in --exclude-sources" if _s in _deliberate else \
               "MATCHES NO ALLOWED SUFFIX"
        print(f"      dropped {_n:>10,}  {_s}  ({_why})", flush=True)
    if _accidental:
        raise SystemExit(
            "\n  REFUSING: these sources are excluded by NAMING ACCIDENT, not by "
            "choice.\n\n"
            + "".join(f"    {n:>10,}  {s}\n" for s, n in
                      sorted(_accidental.items(), key=lambda kv: -kv[1]))
            + "\n  They match none of the allowed suffixes "
            f"({', '.join(allow_suffix) or 'n/a'}) and are not named in\n"
            "  --exclude-sources, so they would be dropped without a word -- the\n"
            "  exact way 26,532 Claustrophobia arena OUTCOMES disappeared from a\n"
            "  corpus that is 99.6% our own self-play.\n\n"
            "  Either add the suffix, rename the source, or name it explicitly in\n"
            "  --exclude-sources to say you meant it.\n")

    cur = con.execute(query, params)
    if allow_suffix:
        print(f"  ALLOWLIST -- label sources must end with: {', '.join(allow_suffix)}",
              flush=True)
    elif excluded:
        print(f"  excluded label sources: {', '.join(excluded)}", flush=True)

    # Stream. The ORDER BY guarantees all labels for a pos_key are adjacent, so a
    # single pass can close out each position and immediately forget its blob.
    pos_path = cache_dir / "positions.bin"
    fout = open(pos_path, "ab" if append_mode else "wb")
    keys: list[str] = []
    obs: list[int] = []
    if append_mode:
        keys = [str(k) for k in np.load(cache_dir / "row_position_keys.npy",
                                        allow_pickle=True)]
        try:
            obs = [int(v) for v in np.load(cache_dir / "observation_counts.npy")]
        except Exception:
            obs = [1] * len(keys)
    n_total = prior_rows
    failed = 0
    seen_positions = 0

    cur_key = None
    cur_data = None
    cur_feat = None
    cur_walls = None
    reused = [0]
    computed = [0]
    # A stored vector whose length is not FV_LEN falls through to a recompute.
    # Silently. That is how a schema change turns into re-featurizing the whole
    # corpus with nothing in the log saying so, so it is counted and it fails
    # the build unless --rebuild-features says the recompute was the intent.
    stale_fv = [0]
    # 12.4: every exit from flush_position that is not a written row. The build
    # used to report "0 failed" while 935,792 joinable positions vanished,
    # because `failed` was incremented on the featurization path ONLY and the
    # other three exits were bare `return`s. Nothing is allowed to leave this
    # function uncounted now, and the totals are asserted to close below.
    drops = {"undecodable_record": 0, "no_label_bundle": 0,
             "already_cached": 0, "no_state_at_all": 0}
    backfill: list[tuple] = []
    cur_labels: list[tuple[str, float, int]] = []
    cur_n = 0

    stored = [0]

    pending_drain: list[str] = []

    def flush_backfill():
        """Persist pending vectors AND drain the pending queue in the same
        transaction. Loud on failure: a silent miss here means every future
        cycle recomputes the whole corpus again.

        The pending queue drain is here (not as a second pass) because the
        old design deleted 2.96M rows in batches of 5000 AFTER featurization
        finished — a 10+ minute second pass that bloated the WAL to 16 GB.
        Draining during featurization means the queue empties as the cache
        fills, and a crash leaves only un-processed positions in the queue.
        """
        if not backfill and not pending_drain:
            return
        try:
            if backfill:
                con.executemany(
                    "UPDATE positions SET feature_vec=? WHERE pos_key=?",
                    backfill)
                stored[0] += len(backfill)
            if pending_drain:
                con.executemany(
                    "DELETE FROM cache_pending_positions WHERE pos_key=?",
                    [(k,) for k in pending_drain])
            con.commit()
        except Exception as exc:
            print(f"    WARNING: batch commit failed ({exc}); next cycle "
                  f"will recompute affected positions", flush=True)
        backfill.clear()
        pending_drain.clear()

    updated_existing = [0]
    target_mmap = (
        np.memmap(pos_path, dtype=np.float32, mode="r+", shape=(prior_rows, FV_LEN))
        if pending_only else None
    )

    def flush_position():
        nonlocal n_total, failed, seen_positions
        if cur_key is None:
            return
        seen_positions += 1
        key = str(cur_key)
        existing_row = prior_row_by_key.get(key) if append_mode else None
        raw = cur_data
        packed = (
            bytes(raw)
            if (
                isinstance(raw, (bytes, bytearray, memoryview))
                and len(raw) == 24
                and raw[0] == 1
            )
            else None
        )
        rec = None
        if cur_walls is not None:
            # Typed state columns. A column has no convention to guess, which is
            # the whole reason they exist -- see position_state_columns.py.
            phase = game_phase_from_walls(*cur_walls)
        elif packed is not None:
            phase = game_phase_from_packed(packed)
        elif raw is None:
            # No state at all: neither columns nor a blob. Nothing can be done
            # with this row, and it must be COUNTED rather than vanish.
            drops["no_state_at_all"] += 1
            return
        else:
            try:
                rec = json.loads(bytes(raw).decode("utf-8") if isinstance(raw, bytes) else raw)
                phase = game_phase_from_record(rec)
            except (json.JSONDecodeError, UnicodeDecodeError):
                drops["undecodable_record"] += 1
                return
        bundle = resolve_position_label_bundle(cur_labels, game_phase=phase)
        if bundle is None:
            drops["no_label_bundle"] += 1
            return
        target = (float(bundle.target) + 1.0) / 2.0
        if existing_row is not None:
            if not pending_only or target_mmap is None:
                drops["already_cached"] += 1
                return
            target_mmap[existing_row, 0] = target
            obs[existing_row] = int(bundle.position_occurrence_count or 1)
            pending_drain.append(key)
            updated_existing[0] += 1
            return
        # Reuse the vector stored on the position row when it is there. It is a
        # pure function of the record, so recomputing it every cycle was ~11
        # minutes per cycle of identical work. Only fv[0] (the target) differs
        # between cycles, and that is filled in here.
        fv = None
        if cur_feat:
            arr = np.frombuffer(cur_feat, dtype=np.float32)
            if arr.size == FV_LEN:
                fv = arr.copy()
                fv[0] = target
                reused[0] += 1
            else:
                stale_fv[0] += 1
        if fv is None and packed is None and rec is not None:
            fv = record_to_fv(rec, target)
            if fv is not None:
                computed[0] += 1
                # Write it back so it is computed exactly once, ever. This makes
                # the FIRST build after the column was added the backfill, with
                # no separate backfill script to run and forget. fv[0] is the
                # target, which is per-cycle, so it is zeroed before storing.
                store = np.asarray(fv, dtype=np.float32).copy()
                store[0] = 0.0
                backfill.append((store.tobytes(), str(cur_key)))
                # Flush in batches. Holding every blob until the end meant
                # ~415k x 3808 bytes = 1.6 GB resident before a single row was
                # written, and the first real backfill stored nothing at all.
                if len(backfill) >= 5000:
                    flush_backfill()
        if fv is None:
            failed += 1
            return
        fout.write(np.asarray(fv, dtype=np.float32).tobytes())
        keys.append(str(cur_key))
        obs.append(int(bundle.position_occurrence_count or 1))
        n_total += 1
        if pending_only:
            pending_drain.append(str(cur_key))
        if n_total % 100_000 == 0:
            print(f"    featurized {n_total:,} positions "
                  f"({seen_positions:,} seen, {failed:,} failed)", flush=True)

    for pos_key, source, value_stm, n_samples, data, feat, w0, w1 in cur:
        k = str(pos_key)
        if k != cur_key:
            flush_position()
            cur_key = k
            cur_data = data
            cur_feat = feat
            cur_walls = None if (w0 is None or w1 is None) else (float(w0), float(w1))
            cur_labels = []
            cur_n = 0
        cur_labels.append((str(source), float(value_stm), int(n_samples or 1)))
        cur_n += int(n_samples or 1)
    flush_position()
    fout.close()
    if target_mmap is not None:
        target_mmap.flush()
        del target_mmap
    # Persist the tail of the backfill AND drain the last pending batch
    # BEFORE closing the connection. Closing first made the final flush
    # raise "Cannot operate on a closed database", so every vector computed
    # after the last 5,000-row batch was thrown away.
    flush_backfill()
    # The pending queue was drained DURING featurization (in flush_backfill),
    # not as a second pass. The old second-pass deletion of 2.96M rows in
    # batches of 5000 bloated the WAL to 16 GB and took 10+ minutes.
    # That design is gone. There is no second pass.
    if not bootstrapped:
        con.execute(
            "UPDATE cache_pending_state SET bootstrapped=1 WHERE id=1"
        )
    con.commit()
    con.close()
    if updated_existing[0]:
        np.save(cache_dir / "observation_counts.npy", np.array(obs, dtype=np.int32))

    # ---- 12.4: the accounting must close, and it must be visible ----
    # A stage that reports "0 failed" while three quarters of its input
    # disappears is worse than one that crashes. Every position the query
    # returned lands in exactly one bucket below, and the sum is checked.
    # `n_total` STARTS at prior_rows in append mode, so the newly written rows
    # are the difference. Counting n_total itself made the check fail by exactly
    # prior_rows -- and it failed AFTER the append, leaving positions.bin longer
    # than row_position_keys.npy, which is the partial-append state rule 5 is
    # about. A guard that corrupts what it is guarding is worse than none.
    newly_written = n_total - prior_rows
    accounted = (newly_written + failed + updated_existing[0]
                 + sum(drops.values()))
    print(f"  rows seen {seen_positions:,} -> written {newly_written:,} "
          f"(cache {prior_rows:,} -> {n_total:,})", flush=True)
    for reason, n in sorted(drops.items(), key=lambda kv: -kv[1]):
        if n:
            print(f"    dropped {n:,}  {reason}", flush=True)
    if failed:
        print(f"    dropped {failed:,}  unfeaturizable", flush=True)
    if updated_existing[0]:
        print(f"    updated {updated_existing[0]:,}  target refreshed in place",
              flush=True)
    # Deliberately NOT raised here. Raising between the append and the metadata
    # write is what left positions.bin 6,575 rows longer than
    # row_position_keys.npy on 2026-08-23 -- the guard produced the corruption
    # it exists to detect. It is reported now and enforced at the very end,
    # once the cache on disk is self-consistent again.
    accounting_gap = seen_positions - accounted
    if accounting_gap:
        print(f"    ACCOUNTING DOES NOT CLOSE: {accounting_gap:+,} unexplained "
              f"({seen_positions:,} seen, {accounted:,} accounted)", flush=True)

    if append_mode and n_total == prior_rows:
        print("  incremental: pending positions were already cached", flush=True)
        return 0
    if n_total == 0:
        raise RuntimeError("no positions featurized")
    print(f"  featurized {n_total:,} positions ({failed:,} failed)", flush=True)
    # Say where the vectors came from. If `reused` stays 0 while the corpus
    # grows, positions are being stored without their feature_vec and every
    # cycle is paying the full recompute again -- the exact waste this column
    # exists to remove.
    _touched = reused[0] + computed[0]
    print(f"    reused {reused[0]:,} stored vectors, computed {computed[0]:,} fresh"
          f"  ({reused[0] / max(_touched, 1):.1%} of vectors needed)", flush=True)
    if computed[0]:
        print(f"    stored {stored[0]:,} of {computed[0]:,} computed vectors "
              f"for reuse next cycle", flush=True)
        if stored[0] < computed[0]:
            print("    WARNING: not every computed vector was stored -- the next "
                  "cycle will recompute the difference", flush=True)
    # ---- fail loudly rather than re-featurize what is already featurized ----
    # Recomputing a vector that is already on the row is pure waste, and it has
    # cost this project entire evenings while looking like "training". The build
    # refuses instead of paying it twice.
    if stale_fv[0] and not args.rebuild_features:
        raise SystemExit(
            f"\n  REFUSING: {stale_fv[0]:,} positions carry a stored feature_vec "
            f"whose length is not {FV_LEN}.\n\n"
            f"  Those would be silently RE-FEATURIZED, which is the waste the "
            f"feature_vec column exists to prevent.\n"
            f"  Either the feature schema changed (then re-run with "
            f"--rebuild-features, deliberately),\n"
            f"  or something wrote a malformed vector (then fix the writer, do "
            f"NOT rebuild).\n")
    # Not a refusal: the FIRST build after the column was added legitimately
    # reuses nothing and backfills everything. It is only wrong if it happens
    # twice, which the stored-count above is what makes visible.
    if reused[0] == 0 and computed[0] > 50_000:
        print(f"    NOTE: zero vectors reused, {computed[0]:,} computed. Correct "
              f"only for the FIRST build after feature_vec was added -- if the "
              f"NEXT build also reuses zero, the writer is dropping them and "
              f"every build is paying full featurization.", flush=True)

    # positions.bin was written incrementally above.

    rng = np.random.default_rng(args.seed)
    all_idx = np.arange(n_total, dtype=np.int32)
    rng.shuffle(all_idx)
    n_val = max(1, int(round(n_total * max(0.0, min(0.5, args.val_fraction))))) if n_total > 1 else 0
    val_idx = np.sort(all_idx[:n_val]).astype(np.int32)
    train_idx = np.sort(all_idx[n_val:]).astype(np.int32)

    np.save(cache_dir / "row_position_keys.npy", np.array(keys, dtype=object))
    np.save(cache_dir / "observation_counts.npy", np.array(obs, dtype=np.int32))
    np.save(cache_dir / "train_indices.npy", train_idx)
    np.save(cache_dir / "val_indices.npy", val_idx)
    np.save(cache_dir / "usage_counts.npy", np.zeros(n_total, dtype=np.uint8))

    stamp = load_expected_stamp() or {}
    # make_fingerprint takes four positional args and fills manifest_hash itself;
    # passing manifest_hash=/cohort_prefixes= raised TypeError AFTER the whole
    # corpus had been featurized, throwing away ~40 minutes for a signature slip.
    meta = make_fingerprint(stamp, n_total, len(train_idx), len(val_idx))
    meta["manifest_hash"] = f"labels-db:{args.labels_db.name}"
    meta["cohort_prefixes"] = ["isolated_selfplay"]
    meta["schema"] = FEATURE_SCHEMA
    meta["source_labels_db"] = str(args.labels_db)
    meta["failed_rows"] = failed
    (cache_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # Now that the cache on disk is consistent, enforce the accounting.
    if accounting_gap:
        raise RuntimeError(
            f"position accounting does not close: {seen_positions:,} seen but "
            f"{accounted:,} accounted for ({accounting_gap:+,} unexplained). "
            f"An uncounted exit was added to flush_position; give it a bucket "
            f"in `drops` rather than letting rows vanish.")

    print(json.dumps({
        "cache_dir": str(cache_dir),
        "n_total": n_total,
        "train": int(len(train_idx)),
        "val": int(len(val_idx)),
        "failed": failed,
        "fv_len": FV_LEN,
        "schema": FEATURE_SCHEMA,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
