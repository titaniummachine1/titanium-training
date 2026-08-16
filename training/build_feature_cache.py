#!/usr/bin/env python3
"""
Build full-corpus feature cache for value-NNUE training.

Featurizes all teacher-dataset positions via titanium eval-packed-batch
and stores compact float32 feature vectors in a versioned disk cache.
Training then streams from the cache each epoch without re-calling the engine.

Cache layout:
  <cache_dir>/meta.json          -- version fingerprint + shape
  <cache_dir>/positions.bin      -- float32 memmap, shape (N, FV_LEN=952)
  <cache_dir>/train_indices.npy  -- int32 (N_train,), shuffled
  <cache_dir>/val_indices.npy    -- int32 (N_val,)

Feature vector offsets (FV_LEN = 952):
  [0]        target               win-prob, side-to-move perspective
  [1]        d_me
  [2]        d_opp
  [3]        w_me
  [4]        w_opp
  [5]        legal_wall_norm      legal_wall_count / 128
  [6]        width_opp            corridor width (raw count)
  [7]        cross_me_norm        legal walls crossing my path / 128
  [8]        cross_opp_norm
  [9..72]    hw[64]               horizontal wall bitmask (P1-mirrored)
  [73..136]  vw[64]               vertical wall bitmask (P1-mirrored)
  [137..217] route_me[81]
  [218..298] route_opp[81]
  [299..379] route_near_me[81]
  [380..460] route_near_opp[81]
  [461..541] route_contested[81]
  [542]      bucket               pawn bucket 0-8
  [543]      pawn_me              pawn cell 0-80
  [544]      pawn_opp

Usage:
    python training/build_feature_cache.py
    python training/build_feature_cache.py --cache-dir training/data/feature_cache
    python training/build_feature_cache.py --force   # rebuild even if current
"""
from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Bootstrap sys.path
# ---------------------------------------------------------------------------
_TRAINING = Path(__file__).resolve().parent
if str(_TRAINING) not in sys.path:
    sys.path.insert(0, str(_TRAINING))

from titanium_training.data.eval_packed import FEATURE_SCHEMA, canonical_feature_env
from titanium_training.models.field_planes import (
    GOAL_INV_P0, GOAL_INV_P1,
    compact_route_vectors,
    rec_field,
)
from titanium_training.paths import ENGINE_BIN, REPO_ROOT, ACTIVE_TEACHER_DATASET
from titanium_training.data.teacher_value import iter_value_only_rows
from titanium_training.validation.engine_identity import load_expected_stamp

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FV_LEN    = 952
VAL_FRAC  = 0.05
CACHE_SEED = 42
BATCH_SIZE = 4096  # large batch amortizes per-subprocess LUT startup cost
PACKED_RECORD = struct.Struct("<I24s")

NET_MIRC = [(8 - i // 9) * 9 + (8 - i % 9) for i in range(81)]
NET_MIRS = [(7 - i // 8) * 8 + (7 - i % 8) for i in range(64)]
NET_BKT  = [(i // 9 // 3) * 3 + (i % 9) // 3 for i in range(81)]

# ---------------------------------------------------------------------------
# Engine call
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# CAT_EXCLUDED_FROM_TRAINING
#
# Titanium removed the CATv5 plane from evaluation entirely (engine main
# 95da12f): measured 100 games @60s, 61-39, score 0.610, wilson_lb 0.512,
# about +78 Elo. The previous net WAS trained with these planes and learned to
# ignore them -- they shifted eval by a mean |0.13| cp while costing 47% of
# search time.
#
# So CAT must not re-enter training. The plane slots remain in the feature
# vector (the weight blob is positional; the engine still loads five CAT
# planes) but are fed as ZERO. Gradient w.r.t. a weight whose input is always
# zero is always zero, so those weights stay at their initial value.
#
# If you ever want CAT back, do NOT just re-enable these slices: the engine
# must first be changed to consume the plane again, and the change has to win
# a match against a no-CAT build.
# ---------------------------------------------------------------------------
CAT_EXCLUDED_FROM_TRAINING = True
CAT_FV_SLICE = (544, 949)


def eval_packed_batch_raw(items: list[tuple[bytes, float, int]]) -> list[dict | None]:
    """
    Call titanium eval-packed-batch.  items = [(packed_state, target, side_to_move)].
    Returns list of result dicts (or None on failure).
    """
    payload = bytearray()
    for i, (ps, _, _) in enumerate(items):
        payload.extend(PACKED_RECORD.pack(i, ps))
    proc = subprocess.run(
        [str(ENGINE_BIN), "eval-packed-batch"],
        input=bytes(payload),
        capture_output=True,
        cwd=str(REPO_ROOT),
        env=canonical_feature_env(),
        timeout=300,
    )
    if proc.returncode != 0:
        return [None] * len(items)
    lines = [ln for ln in proc.stdout.decode(errors="replace").splitlines() if ln.strip()]
    results: list[dict | None] = [None] * len(items)
    for ln in lines:
        try:
            rec = json.loads(ln)
            idx = int(rec.get("row", -1))
            if 0 <= idx < len(items) and rec.get("ok"):
                if rec.get("nnue_distance_mode") != "adversarial":
                    raise RuntimeError("eval-packed-batch returned non-adversarial NNUE distances")
                results[idx] = rec
        except Exception:
            pass
    return results

# ---------------------------------------------------------------------------
# Record → feature vector
# ---------------------------------------------------------------------------

def record_to_fv(rec: dict, target: float) -> np.ndarray | None:
    """Convert one eval-packed-batch result to a flat float32 feature vector."""
    try:
        me  = int(rec["turn"])

        d_me  = float(rec["d0"] if me == 0 else rec["d1"])
        d_opp = float(rec["d1"] if me == 0 else rec["d0"])
        w_me  = float(rec["wl0"] if me == 0 else rec["wl1"])
        w_opp = float(rec["wl1"] if me == 0 else rec["wl0"])

        # ws[15]: opponent corridor width
        gi0 = rec_field(rec, GOAL_INV_P0)
        gi1 = rec_field(rec, GOAL_INV_P1)
        p0 = int(rec["pawn0"])
        p1 = int(rec["pawn1"])
        d0i = int(gi0[p0]) if gi0 and p0 < len(gi0) else 0
        d1i = int(gi1[p1]) if gi1 and p1 < len(gi1) else 0
        cw0 = sum(1 for v in gi0 if v == d0i)
        cw1 = sum(1 for v in gi1 if v == d1i)
        width_opp = float(cw1 if me == 0 else cw0)

        legal_wall_norm = float(rec["legal_wall_count"]) / 128.0
        if me == 0:
            cross_me  = float(rec.get("legal_path_cross_p0", 0)) / 128.0
            cross_opp = float(rec.get("legal_path_cross_p1", 0)) / 128.0
        else:
            cross_me  = float(rec.get("legal_path_cross_p1", 0)) / 128.0
            cross_opp = float(rec.get("legal_path_cross_p0", 0)) / 128.0

        hw = rec["hw"]; vw = rec["vw"]
        if me == 0:
            wall_hw = [float(hw[s]) for s in range(64)]
            wall_vw = [float(vw[s]) for s in range(64)]
            bucket   = NET_BKT[rec["pawn0"]]
            pawn_me  = rec["pawn0"]
            pawn_opp = rec["pawn1"]
        else:
            wall_hw = [float(hw[NET_MIRS[s]]) for s in range(64)]
            wall_vw = [float(vw[NET_MIRS[s]]) for s in range(64)]
            pawn_me  = NET_MIRC[rec["pawn1"]]
            pawn_opp = NET_MIRC[rec["pawn0"]]
            bucket   = NET_BKT[pawn_me]

        rm, ro, nm, no, rc = compact_route_vectors(rec, NET_MIRC)

        fv = np.empty(FV_LEN, dtype=np.float32)
        fv[0]         = target
        fv[1]         = d_me
        fv[2]         = d_opp
        fv[3]         = w_me
        fv[4]         = w_opp
        fv[5]         = legal_wall_norm
        fv[6]         = width_opp
        fv[7]         = cross_me
        fv[8]         = cross_opp
        fv[9]         = 0.0
        fv[10]        = 0.0
        fv[11:75]     = wall_hw
        fv[75:139]    = wall_vw
        fv[139:220]   = rm
        fv[220:301]   = ro
        fv[301:382]   = nm
        fv[382:463]   = no
        fv[463:544]   = rc
        # CAT planes excluded from training — slots exist for weight blob
        # positional compatibility but are always zero. Skip computation entirely.
        fv[544:949]   = 0.0
        fv[949]       = float(bucket)
        fv[950]       = float(pawn_me)
        fv[951]       = float(pawn_opp)
        return fv
    except Exception:
        return None

# ---------------------------------------------------------------------------
# Fingerprint
# ---------------------------------------------------------------------------

# The manifest the canonical teacher dataset hashes to. A cache built from any
# other source records its own provenance instead, and will therefore fail
# check_fingerprint -- correctly, because it IS a different dataset.
CANONICAL_MANIFEST_HASH = "31a422f25a8c701ebfa72410f59fab9dff52c2717e30985a3f8e6929be007d02"


def make_fingerprint(engine_stamp: dict, n_total: int, n_train: int, n_val: int,
                     *, manifest_hash: str = CANONICAL_MANIFEST_HASH,
                     cohort_prefixes: tuple[str, ...] = ()) -> dict:
    """Cache provenance. `manifest_hash` identifies the dataset this came from.

    build_cache_from_labels_db has always passed manifest_hash and
    cohort_prefixes; this signature did not accept them, so that builder raised
    TypeError after writing every array -- a full featurization pass finished,
    then died before meta.json, leaving a cache that looks incomplete to every
    consumer and a retrain that waits for a file which never arrives.
    """
    return {
        "fv_len":         FV_LEN,
        "schema":         FEATURE_SCHEMA,
        "engine_sha256":  engine_stamp.get("sha256", "unknown"),
        "manifest_hash":  manifest_hash,
        "cohort_prefixes": list(cohort_prefixes),
        "n_total":        n_total,
        "n_train":        n_train,
        "n_val":          n_val,
        "val_frac":       VAL_FRAC,
        "seed":           CACHE_SEED,
    }


def check_fingerprint(cache_dir: Path) -> tuple[bool, str]:
    meta_path = cache_dir / "meta.json"
    if not meta_path.exists():
        return False, "meta.json missing"
    try:
        stored = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"meta.json unreadable: {e}"
    stamp = load_expected_stamp() or {}
    checks = {
        "fv_len":        (stored.get("fv_len"),        FV_LEN),
        "schema":        (stored.get("schema"),         FEATURE_SCHEMA),
        "engine_sha256": (stored.get("engine_sha256"),  stamp.get("sha256", "unknown")),
    }
    # The manifest hash pins a cache to the teacher dataset it was built from.
    # A cache built by build_cache_from_labels_db has no teacher manifest -- it
    # comes from a labels DB -- so it declares its own provenance instead, and
    # pinning it to a teacher hash would make that path permanently unusable.
    # (The hardcoded value below is also stale: teacher_dataset_good now hashes
    # to 810fe8c5..., not 31a422f2....)
    stored_manifest = stored.get("manifest_hash")
    if not (isinstance(stored_manifest, str) and stored_manifest.startswith("labels-db:")):
        checks["manifest_hash"] = (
            stored_manifest,
            "31a422f25a8c701ebfa72410f59fab9dff52c2717e30985a3f8e6929be007d02",
        )
    for k, (got, want) in checks.items():
        if got != want:
            return False, f"{k} mismatch: cache={got!r} current={want!r}"
    pos_path = cache_dir / "positions.bin"
    ti_path  = cache_dir / "train_indices.npy"
    vi_path  = cache_dir / "val_indices.npy"
    for p in (pos_path, ti_path, vi_path):
        if not p.exists():
            return False, f"{p.name} missing"
    return True, "ok"

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build(cache_dir: Path, dataset_dir: Path, max_positions: int = 0) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    stamp = load_expected_stamp() or {}

    print(f"Building feature cache -> {cache_dir}")
    print(f"  schema  : {FEATURE_SCHEMA}")
    print(f"  engine  : {stamp.get('sha256','?')[:16]}...")
    print(f"  dataset : {dataset_dir}")
    print(f"  fv_len  : {FV_LEN}")
    if max_positions > 0:
        print(f"  max_positions: {max_positions:,} (subsampled)")
    print()

    # Pass 1: scan all labels, deduplicate by position_key, average multiple labels.
    # The dataset has 2.28M label rows for 1.4M unique positions.  Averaging reduces
    # the cache to unique positions only while preserving the expected value signal.
    print("Pass 1: scanning Parquet, deduplicating by position_key...", flush=True)
    pos_data: dict[Any, list] = {}  # key -> [packed_state, side_to_move, [value_i16, ...]]
    n_labels = 0
    for r in iter_value_only_rows(dataset_dir, root=REPO_ROOT):
        if r.get("_missing_position"):
            continue
        packed = bytes(r["packed_state"])
        if len(packed) != 24:
            continue
        key = r["position_key"]
        if key not in pos_data:
            pos_data[key] = [packed, int(r["side_to_move"]), []]
        pos_data[key][2].append(int(r["value_i16"]))
        n_labels += 1
    rows = [
        (d[0], (sum(d[2]) / len(d[2]) / 100.0 + 1.0) / 2.0, d[1])
        for d in pos_data.values()
    ]
    del pos_data
    print(f"  {n_labels:,} labels -> {len(rows):,} unique positions (avg {n_labels/len(rows):.2f} labels/pos)", flush=True)

    if max_positions > 0 and len(rows) > max_positions:
        rng = np.random.default_rng(CACHE_SEED)
        sel = rng.choice(len(rows), size=max_positions, replace=False)
        rows = [rows[i] for i in sorted(sel)]
        print(f"  subsampled to {len(rows):,} positions", flush=True)

    # Pass 2: featurize in batches, write directly to memmap
    N_MAX = len(rows)
    pos_path = cache_dir / "positions.bin"
    print(f"\nPass 2: featurizing {N_MAX:,} positions in batches of {BATCH_SIZE}...", flush=True)

    mmap = np.memmap(pos_path, dtype="float32", mode="w+", shape=(N_MAX, FV_LEN))
    packed_path = cache_dir / "row_packed_states.bin"
    packed_fh = open(packed_path, "wb")
    stm_buf: list[int] = []
    n_written  = 0
    n_failed   = 0
    t0 = time.perf_counter()

    for start in range(0, N_MAX, BATCH_SIZE):
        chunk    = rows[start : start + BATCH_SIZE]
        results  = eval_packed_batch_raw(chunk)

        for (packed, target_p0, side_to_move), rec in zip(chunk, results):
            if rec is None:
                n_failed += 1
                continue
            # Convert target to side-to-move perspective (matches __getitem__)
            me = int(rec.get("turn", side_to_move))
            target = target_p0 if me == 0 else (1.0 - target_p0)
            fv = record_to_fv(rec, target)
            if fv is None:
                n_failed += 1
                continue
            mmap[n_written] = fv
            packed_fh.write(packed)
            stm_buf.append(int(side_to_move))
            n_written += 1

        if (start // BATCH_SIZE) % 100 == 0:
            elapsed = time.perf_counter() - t0
            done    = start + len(chunk)
            rate    = done / elapsed if elapsed > 0 else 0
            eta     = (N_MAX - done) / rate if rate > 0 else 0
            print(f"  {done:>8,}/{N_MAX:,}  written={n_written:,}  "
                  f"failed={n_failed:,}  {rate:.0f} pos/s  ETA {eta:.0f}s",
                  flush=True)

    mmap.flush()
    del mmap
    packed_fh.close()
    # Truncate packed sidecar and feature memmap to written rows; save STM audit vector.
    with open(packed_path, "rb+") as fh:
        fh.truncate(n_written * 24)
    pos_bytes = n_written * FV_LEN * 4
    with open(pos_path, "rb+") as fh:
        fh.truncate(pos_bytes)
    np.save(cache_dir / "row_side_to_move.npy", np.asarray(stm_buf[:n_written], dtype=np.int8))
    elapsed = time.perf_counter() - t0
    print(f"\n  Done: {n_written:,} written, {n_failed:,} failed in {elapsed:.1f}s", flush=True)
    coverage = 100.0 * n_written / N_MAX if N_MAX else 0
    print(f"  Coverage: {coverage:.2f}%", flush=True)

    # Pass 3: shuffle and split train/val
    print("\nPass 3: shuffle + train/val split...", flush=True)
    rng = np.random.default_rng(CACHE_SEED)
    perm = rng.permutation(n_written).astype(np.int32)
    n_val   = max(1, int(n_written * VAL_FRAC))
    n_train = n_written - n_val
    train_idx = perm[:n_train]
    val_idx   = perm[n_train:]
    np.save(cache_dir / "train_indices.npy", train_idx)
    np.save(cache_dir / "val_indices.npy",   val_idx)
    print(f"  train={n_train:,}  val={n_val:,}", flush=True)

    # Write meta
    fp = make_fingerprint(stamp, n_written, n_train, n_val)
    (cache_dir / "meta.json").write_text(json.dumps(fp, indent=2) + "\n", encoding="utf-8")
    print(f"\nCache ready: {cache_dir}", flush=True)
    print(json.dumps(fp, indent=2))


def build_from_db(cache_dir: Path, labels_db: Path, max_positions: int = 0, keep_list: Path | None = None) -> None:
    """Build feature cache from pre-computed engine output stored in SQLite.

    The positions table has a position_data BLOB containing the same JSON dict
    that titanium eval-packed-batch would return. This skips the engine subprocess
    entirely — no BFS, no pathfinding, just JSON parse + feature vector layout.

    Labels are averaged per position_key (same dedup logic as the Parquet path).
    """
    import sqlite3

    cache_dir.mkdir(parents=True, exist_ok=True)
    stamp = load_expected_stamp() or {}

    print(f"Building feature cache from DB -> {cache_dir}")
    print(f"  schema    : {FEATURE_SCHEMA}")
    print(f"  engine    : {stamp.get('sha256','?')[:16]}...")
    print(f"  labels_db : {labels_db}")
    print(f"  fv_len    : {FV_LEN}")
    if max_positions > 0:
        print(f"  max_positions: {max_positions:,} (subsampled)")
    print()

    con = sqlite3.connect(str(labels_db))
    cur = con.cursor()

    keep_set: set[str] | None = None
    if keep_list is not None and keep_list.exists():
        keep_set = set()
        with open(keep_list, "r") as kf:
            for line in kf:
                key = line.strip()
                if key:
                    keep_set.add(key)
        print(f"  keep-list: {len(keep_set):,} pos_keys from {keep_list}", flush=True)

    print("Pass 1a: reading labels from DB, deduplicating...", flush=True)
    cur.execute("SELECT pos_key, value_stm FROM labels")
    label_values: dict[str, list[float]] = {}
    n_labels = 0
    n_filtered = 0
    for pos_key, value_stm in cur:
        key = str(pos_key)
        if keep_set is not None and key not in keep_set:
            n_filtered += 1
            continue
        if key not in label_values:
            label_values[key] = []
        label_values[key].append(float(value_stm))
        n_labels += 1
    print(f"  {n_labels:,} labels -> {len(label_values):,} unique position keys", flush=True)
    if n_filtered > 0:
        print(f"  {n_filtered:,} labels filtered out by keep-list", flush=True)

    # Pass 1b+2 (streamed): fetch each key batch, featurize it, write it, drop it.
    #
    # This used to buffer every row's position_data BLOB in a `rows` list and
    # featurize afterwards. At 941k positions that peaked over 5.5 GB; the
    # canonical Turso corpus is 1.5M positions, which does not fit in 16 GB
    # alongside anything else. The JSON for a batch is the only thing that needs
    # to be resident, so nothing is gained by holding all of it. Subsampling now
    # happens on the key list up front, which is equivalent — the keys were
    # already deduplicated, so a random subset of keys is a random subset of rows.
    pos_keys = list(label_values.keys())
    if max_positions > 0 and len(pos_keys) > max_positions:
        rng = np.random.default_rng(CACHE_SEED)
        sel = rng.choice(len(pos_keys), size=max_positions, replace=False)
        pos_keys = [pos_keys[i] for i in sorted(sel)]
        print(f"  subsampled to {len(pos_keys):,} keys", flush=True)

    N_MAX = len(pos_keys)
    pos_path = cache_dir / "positions.bin"
    print(f"\nPass 1b+2: streaming {N_MAX:,} positions from cached engine output...",
          flush=True)

    mmap = np.memmap(pos_path, dtype="float32", mode="w+", shape=(N_MAX, FV_LEN))
    packed_path = cache_dir / "row_packed_states.bin"
    packed_fh = open(packed_path, "wb")
    stm_buf: list[int] = []
    n_written = 0
    n_failed = 0
    n_missing = 0
    BATCH_KEYS = 500
    t0 = time.perf_counter()

    for batch_start in range(0, N_MAX, BATCH_KEYS):
        batch = pos_keys[batch_start : batch_start + BATCH_KEYS]
        placeholders = ",".join("?" * len(batch))
        cur.execute(
            f"SELECT pos_key, position_data, side_to_move FROM positions WHERE pos_key IN ({placeholders})",
            batch,
        )
        for pos_key, position_data, side_to_move in cur.fetchall():
            key = str(pos_key)
            if position_data is None:
                n_missing += 1
                continue
            values = label_values.get(key)
            if not values:
                continue
            try:
                rec = json.loads(position_data)
                target_p0 = (sum(values) / len(values) + 1.0) / 2.0
                me = int(rec.get("turn", side_to_move))
                target = target_p0 if me == 0 else (1.0 - target_p0)
                fv = record_to_fv(rec, target)
                if fv is None:
                    n_failed += 1
                    continue
                mmap[n_written] = fv
                packed_fh.write(_extract_packed_state(rec, side_to_move))
                stm_buf.append(int(side_to_move))
                n_written += 1
            except Exception:
                n_failed += 1

        if (batch_start // BATCH_KEYS) % 200 == 0:
            elapsed = time.perf_counter() - t0
            done = batch_start + len(batch)
            rate = done / elapsed if elapsed > 0 else 0
            eta = (N_MAX - done) / rate if rate > 0 else 0
            print(f"  {done:>9,}/{N_MAX:,}  written={n_written:,}  "
                  f"failed={n_failed:,}  missing={n_missing:,}  "
                  f"{rate:.0f} pos/s  ETA {eta:.0f}s",
                  flush=True)

    con.close()
    del label_values

    mmap.flush()
    del mmap
    packed_fh.close()
    with open(packed_path, "rb+") as fh:
        fh.truncate(n_written * 24)
    pos_bytes = n_written * FV_LEN * 4
    with open(pos_path, "rb+") as fh:
        fh.truncate(pos_bytes)
    np.save(cache_dir / "row_side_to_move.npy", np.asarray(stm_buf[:n_written], dtype=np.int8))
    elapsed = time.perf_counter() - t0
    print(f"\n  Done: {n_written:,} written, {n_failed:,} failed in {elapsed:.1f}s", flush=True)
    coverage = 100.0 * n_written / N_MAX if N_MAX else 0
    print(f"  Coverage: {coverage:.2f}%", flush=True)

    # Pass 3: shuffle and split train/val
    print("\nPass 3: shuffle + train/val split...", flush=True)
    rng = np.random.default_rng(CACHE_SEED)
    perm = rng.permutation(n_written).astype(np.int32)
    n_val = max(1, int(n_written * VAL_FRAC))
    n_train = n_written - n_val
    train_idx = perm[:n_train]
    val_idx = perm[n_train:]
    np.save(cache_dir / "train_indices.npy", train_idx)
    np.save(cache_dir / "val_indices.npy", val_idx)
    print(f"  train={n_train:,}  val={n_val:,}", flush=True)

    # Write meta
    fp = make_fingerprint(stamp, n_written, n_train, n_val)
    (cache_dir / "meta.json").write_text(json.dumps(fp, indent=2) + "\n", encoding="utf-8")
    print(f"\nCache ready: {cache_dir}", flush=True)
    print(json.dumps(fp, indent=2))


def _extract_packed_state(rec: dict, side_to_move: int) -> bytes:
    """Reconstruct the canonical 24-byte packed state from position_data JSON.

    Layout must match ``PositionState.packed_state()`` exactly:

        [0]      POSITION_SCHEMA_VERSION
        [1]      player0_cell
        [2]      player1_cell
        [3]      player0_walls
        [4]      player1_walls
        [5]      side_to_move
        [6:8]    padding
        [8:16]   horizontal wall mask, u64 little-endian
        [16:24]  vertical wall mask, u64 little-endian

    The previous implementation invented a different layout — no version byte,
    fields shifted down one, masks at [5:13]/[13:21] — and approximated the wall
    counts with `walls_p1 = walls_p0`. Every packed state it wrote was therefore
    unreadable: `PositionState.unpack_state` rejected 100% of them ("unsupported
    position schema version"), and the engine returned None for every row, so
    `audit_feature_cache_parity.py` could never pass on a --from-db cache. That
    is worth knowing when reading the 2026-08-08 history: the audit was being
    worked around, and this is a large part of what it was reporting.

    Nothing needs approximating — the JSON carries `wl0`/`wl1` (walls in hand
    per player) directly.
    """
    from titanium_training.store.state import POSITION_SCHEMA_VERSION

    hw = rec.get("hw") or [0] * 64
    vw = rec.get("vw") or [0] * 64
    h_mask = 0
    v_mask = 0
    for slot in range(64):
        if hw[slot]:
            h_mask |= 1 << slot
        if vw[slot]:
            v_mask |= 1 << slot

    head = bytes(
        [
            POSITION_SCHEMA_VERSION,
            int(rec.get("pawn0", 0)) & 0xFF,
            int(rec.get("pawn1", 0)) & 0xFF,
            int(rec.get("wl0", 0)) & 0xFF,
            int(rec.get("wl1", 0)) & 0xFF,
            int(rec.get("turn", side_to_move)) & 0xFF,
            0,
            0,
        ]
    )
    return (
        head
        + h_mask.to_bytes(8, "little", signed=False)
        + v_mask.to_bytes(8, "little", signed=False)
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", default="training/data/feature_cache",
                    help="Cache output directory")
    ap.add_argument("--dataset",   default=str(ACTIVE_TEACHER_DATASET),
                    help="Teacher dataset directory (default: active)")
    ap.add_argument("--from-db",   type=Path, default=None,
                    help="Build from SQLite labels DB (pre-computed engine output) instead of calling engine")
    ap.add_argument("--force",     action="store_true",
                    help="Rebuild even if cache fingerprint matches")
    ap.add_argument("--max-positions", type=int, default=0,
                    help="Cap unique positions (0 = all). Subsamples randomly after dedup.")
    ap.add_argument("--keep-list", type=Path, default=None,
                    help="File with pos_keys to keep (one per line). Filters out all others.")
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)

    if not args.force:
        ok, reason = check_fingerprint(cache_dir)
        if ok:
            print(f"Cache is up-to-date ({cache_dir}). Use --force to rebuild.")
            return 0
        print(f"Cache invalid: {reason}. Rebuilding...")

    if args.from_db:
        build_from_db(cache_dir, args.from_db, max_positions=args.max_positions, keep_list=args.keep_list)
    else:
        build(cache_dir, Path(args.dataset), max_positions=args.max_positions)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
