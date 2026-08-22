"""Hard rule 1, enforced instead of documented.

CLAUDE.md has said "No JSON in the data path. Ever." since the day
`positions.position_data` being JSON was identified as the reason
`games_turso.db` is 33 GB and a cache build takes half an hour. The rule was
obeyed by whoever happened to remember it, which -- measured 2026-08-22 --
means it was not obeyed at all: 20,000 sampled rows of
`labels_turso.db.positions`, every one of them JSON, zero packed.

That is the failure hard rule 0 is about. A paragraph only works if somebody
reads it, believes it, and remembers it at the exact moment they are writing a
row. This module is the guardrail that does not need any of those things.

Use it at the WRITE, not in a review:

    from no_json_in_the_data_path import packed_position_blob

    rows = [(key, packed_position_blob(data), stm, fv) for ...]

`packed_position_blob` returns the blob unchanged when it is a canonical
24-byte packed record and RAISES when it is JSON. It does not warn and it does
not convert silently -- a silent conversion would be one more thing that
quietly does something other than what the caller asked, which is the disease
this whole file exists to treat.

The 24-byte layout is the engine's `pack_state`; byte 0 is the schema version.
Both live readers sniff exactly `len(raw) == 24 and raw[0] == 1`
(`build_cache_from_labels_db.py`, `streaming_db_loader.py`), so a record that
fails this check is not merely ugly -- it takes a different code path, and in
`_featurize_records` that path ends in a bare `continue` that drops the row
without counting it.
"""
from __future__ import annotations

PACKED_LEN = 24
PACKED_SCHEMA_VERSION = 1


class JsonInTheDataPath(Exception):
    """Raised when something tries to write JSON where a packed record belongs."""


def is_packed(blob: object) -> bool:
    """True for a canonical 24-byte packed record.

    Deliberately identical to the sniff both live readers use. If this ever
    disagrees with them, rows silently change code path -- so it is asserted
    against them in the tests rather than merely written the same way here.
    """
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        return False
    raw = bytes(blob)
    return len(raw) == PACKED_LEN and raw[0] == PACKED_SCHEMA_VERSION


def looks_like_json(blob: object) -> bool:
    if isinstance(blob, str):
        text = blob.lstrip()
    elif isinstance(blob, (bytes, bytearray, memoryview)):
        try:
            text = bytes(blob).decode("utf-8", "strict").lstrip()
        except UnicodeDecodeError:
            return False
    else:
        return False
    return text[:1] in ("{", "[")


def packed_position_blob(blob: object, *, where: str = "positions.position_data"):
    """Return `blob` if it is a packed record; raise if it is JSON.

    The error names the caller and the size cost, because the one thing that
    reliably stops this being re-added is knowing what it costs at 1.7M rows.
    """
    if is_packed(blob):
        return bytes(blob)
    if looks_like_json(blob):
        size = len(bytes(blob)) if not isinstance(blob, str) else len(blob)
        raise JsonInTheDataPath(
            f"REFUSING to write JSON to {where}.\n"
            f"  This blob is {size:,} bytes of JSON. The canonical form is a "
            f"{PACKED_LEN}-byte packed record -- {size / PACKED_LEN:.0f}x smaller.\n"
            f"  At 1.7M rows that difference is ~{size * 1_740_029 / 1e9:.1f} GB "
            f"against ~{PACKED_LEN * 1_740_029 / 1e6:.0f} MB.\n"
            f"  Pack it with the engine's pack_state before writing. If you are "
            f"copying a record out of games_turso.db, convert it -- do not "
            f"propagate the JSON."
        )
    raise JsonInTheDataPath(
        f"REFUSING to write an unrecognised blob to {where}: "
        f"type={type(blob).__name__}, "
        f"len={len(blob) if hasattr(blob, '__len__') else 'n/a'}. "
        f"Expected a {PACKED_LEN}-byte packed record (byte 0 == "
        f"{PACKED_SCHEMA_VERSION})."
    )


def audit_existing(con, table: str = "positions", column: str = "position_data",
                   limit: int = 20_000) -> dict:
    """Count how much JSON is already stored. For reporting, not for gating.

    The corpus predates the guard, so a build cannot refuse on history without
    refusing everything. This exists so the number is visible and can be
    ratcheted down rather than quietly tolerated.
    """
    packed = json_rows = other = null = 0
    for (blob,) in con.execute(f"SELECT {column} FROM {table} LIMIT {int(limit)}"):
        if blob is None:
            null += 1
        elif is_packed(blob):
            packed += 1
        elif looks_like_json(blob):
            json_rows += 1
        else:
            other += 1
    return {"sampled": packed + json_rows + other + null, "packed": packed,
            "json": json_rows, "other": other, "null": null}
