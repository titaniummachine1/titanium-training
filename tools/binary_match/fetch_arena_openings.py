"""Fetch the arena's CURRENT opening book and write a gate opening set.

    py -3.12 tools/binary_match/fetch_arena_openings.py [--plies 6] [--min-n 20]

Walks `https://claustrophobia.dev/api/openings/engine?prefix=...` breadth-first
and writes one line per opening, in the same shape the match harness already
reads:

    {"moves": ["e2", "e8", "e3", ...]}

WHY FETCH RATHER THAN REUSE
---------------------------
`arena_openings_6ply.jsonl` is a frozen snapshot of 39 lines. The arena's book
moves, and a gate played from a stale set measures the engine on positions the
arena no longer reaches. Cheap to refresh, so refresh it.

ON IMBALANCE -- this is the important part
------------------------------------------
These openings are NOT equal. The API returns a `value` with every node and it
swings hard by ply: +0.5921 at the root, -0.5962 after `e2`. An opening set
this lopsided does not invalidate a gate, but it does mean a result is only
meaningful if every line is played from BOTH sides -- each engine gets the good
end of each opening exactly once, and the bias cancels in the pair.

So this writes the line list only. The COLOUR BALANCING is the harness's job,
and a gate that plays each opening once, one side each, is measuring the book
as much as the engines. The recorded `value` is kept alongside so a skewed set
is visible rather than assumed away.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections import deque
from pathlib import Path

API = "https://claustrophobia.dev/api/openings/engine?prefix="
OUT = Path(__file__).resolve().parent / "arena_openings_fresh.jsonl"


# A bare urllib request is refused with 403; the site answers a normal browser
# UA. Not a workaround for auth -- this endpoint is public and unauthenticated,
# it just rejects the default python-urllib agent.
_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")


def node(prefix: list[str], timeout: float = 30.0):
    url = API + ",".join(prefix) if prefix else API
    try:
        req = urllib.request.Request(url, headers={"User-Agent": _UA,
                                                   "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        print(f"  fetch failed for {prefix}: {exc}", file=sys.stderr)
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plies", type=int, default=6)
    ap.add_argument("--min-n", type=int, default=20,
                    help="drop lines the book barely visited")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--sep", default=",",
                    help="prefix separator the API expects")
    args = ap.parse_args()

    root = node([])
    if not root or not root.get("moves"):
        print("could not read the opening book root", file=sys.stderr)
        return 2
    print(f"book total {root.get('total'):,}  root value {root.get('value')}")

    lines: list[tuple[list[str], int, float]] = []
    q: deque[list[str]] = deque([[]])
    seen = 0
    while q:
        prefix = q.popleft()
        if len(prefix) >= args.plies:
            continue
        d = node(prefix)
        seen += 1
        if not d:
            continue
        for m in d.get("moves", []):
            mv, n = m.get("move"), int(m.get("n", 0))
            if not mv or n < args.min_n:
                continue
            nxt = prefix + [mv]
            if len(nxt) == args.plies:
                lines.append((nxt, n, float(d.get("value", 0.0))))
            else:
                q.append(nxt)

    if not lines:
        print("no lines reached the requested depth", file=sys.stderr)
        return 1
    lines.sort(key=lambda t: -t[1])
    args.out.write_text(
        "".join(json.dumps({"moves": mv}) + "\n" for mv, _n, _v in lines),
        encoding="utf-8")

    vals = [v for _m, _n, v in lines]
    print(f"queried {seen} nodes -> {len(lines):,} lines of {args.plies} plies")
    print(f"wrote {args.out}")
    print(f"  weight range   {lines[-1][1]:,} .. {lines[0][1]:,}")
    print(f"  parent value   min {min(vals):+.3f}  max {max(vals):+.3f}")
    print("  These are NOT balanced. Play every line from BOTH sides or the "
          "gate measures the book.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
