"""Hard rule 1 has to be a guard, not a paragraph.

The rule "No JSON in the data path. Ever." predates this file by months and was
violated in 100% of `positions.position_data` rows the whole time, because
nothing ever checked. These tests exist so the check itself cannot rot.

The most important test here is `test_sniff_matches_the_live_readers`: if this
module's idea of "packed" ever drifts from what the readers actually do, rows
silently change code path instead of failing, and in `_featurize_records` that
path ends in a bare `continue` that drops the row without counting it.
"""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import pytest

from no_json_in_the_data_path import (
    JsonInTheDataPath,
    PACKED_LEN,
    PACKED_SCHEMA_VERSION,
    audit_existing,
    is_packed,
    looks_like_json,
    packed_position_blob,
)

TRAINING = Path(__file__).resolve().parents[1]


def packed(version: int = PACKED_SCHEMA_VERSION) -> bytes:
    return bytes([version]) + bytes(PACKED_LEN - 1)


# ── the guard itself ─────────────────────────────────────────────────────────

def test_a_packed_record_passes_through_unchanged():
    blob = packed()
    assert packed_position_blob(blob) == blob
    assert is_packed(blob)


def test_json_is_refused_and_the_error_says_what_it_costs():
    record = json.dumps({"choke_p0_field": [0] * 81, "pawn": [4, 76]}).encode()
    with pytest.raises(JsonInTheDataPath) as e:
        packed_position_blob(record)
    msg = str(e.value)
    assert "REFUSING" in msg
    # The one thing that reliably stops this being re-added is the size at scale.
    assert "GB" in msg and "MB" in msg
    assert "pack_state" in msg


def test_a_json_string_is_refused_too_not_just_bytes():
    with pytest.raises(JsonInTheDataPath):
        packed_position_blob('{"pawn": [4, 76]}')


@pytest.mark.parametrize("bad", [None, 42, b"", b"short", bytes(PACKED_LEN + 1)])
def test_anything_that_is_not_a_packed_record_is_refused(bad):
    with pytest.raises(JsonInTheDataPath):
        packed_position_blob(bad)


def test_the_wrong_schema_version_is_refused():
    """A 24-byte blob with the wrong byte 0 is the nastiest case: it is the
    right SIZE, so a length-only check would pass it, and both live readers
    would then route it to the JSON fallback and lose it."""
    assert not is_packed(packed(version=0))
    assert not is_packed(packed(version=2))
    with pytest.raises(JsonInTheDataPath):
        packed_position_blob(packed(version=2))


def test_a_24_byte_blob_that_is_not_json_still_names_the_packed_form():
    with pytest.raises(JsonInTheDataPath) as e:
        packed_position_blob(bytes([9]) + bytes(23))
    assert str(PACKED_LEN) in str(e.value)


def test_looks_like_json_ignores_binary_that_merely_starts_oddly():
    assert looks_like_json(b'{"a":1}')
    assert looks_like_json(b'  [1,2]')
    assert not looks_like_json(packed())
    assert not looks_like_json(b"\xff\xfe\x00\x01")


# ── the part that must never drift ───────────────────────────────────────────

def test_sniff_matches_the_live_readers():
    """Both real readers detect packed as `len(raw) == 24 and raw[0] == 1`.

    Asserted against their SOURCE rather than restated, so that changing one of
    them without changing this module fails here instead of silently sending
    1.7M rows down the JSON fallback.
    """
    cache = (TRAINING / "build_cache_from_labels_db.py").read_text(encoding="utf-8")
    loader = (TRAINING / "streaming_db_loader.py").read_text(encoding="utf-8")

    assert re.search(r"len\(raw\)\s*==\s*24", cache), "cache builder sniff changed"
    assert re.search(r"raw\[0\]\s*==\s*1", cache), "cache builder version byte changed"
    assert re.search(r"len\(raw\)\s*==\s*24\s*and\s*raw\[0\]\s*==\s*1", loader), \
        "streaming loader sniff changed"

    assert PACKED_LEN == 24
    assert PACKED_SCHEMA_VERSION == 1


# ── the historical violation, reported not gated ─────────────────────────────

def test_audit_counts_each_kind():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE positions (pos_key TEXT, position_data BLOB)")
    con.executemany(
        "INSERT INTO positions VALUES (?,?)",
        [
            ("a", packed()),
            ("b", b'{"pawn":[4,76]}'),
            ("c", b'{"pawn":[0,80]}'),
            ("d", None),
            ("e", b"\xff\x00\x01"),
        ],
    )
    got = audit_existing(con)
    assert got == {"sampled": 5, "packed": 1, "json": 2, "other": 1, "null": 1}


def test_audit_does_not_raise_on_a_corpus_full_of_json():
    """The corpus predates the guard. A build must not refuse on history, or it
    refuses everything -- the audit reports so the number can be ratcheted."""
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE positions (pos_key TEXT, position_data BLOB)")
    con.executemany(
        "INSERT INTO positions VALUES (?,?)",
        [(str(i), b'{"pawn":[4,76]}') for i in range(100)],
    )
    got = audit_existing(con)
    assert got["json"] == 100 and got["packed"] == 0
