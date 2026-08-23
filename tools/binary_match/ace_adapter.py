"""Make the ACE/QBR barrier-race engine speak Titanium's session protocol.

So that `parallel_engine_match.py` can gate against it directly -- same
openings, same worker pool, same status.json, same Wilson bound -- instead of
anyone writing a second bespoke harness for one measurement.

    tools/binary_match/ace_adapter.cmd session [--threads N]

WHY AN ADAPTER RATHER THAN A NEW HARNESS
----------------------------------------
The gate already enforces the opening set, balances colours, refuses stale
resumes and proves the budget reached the engine. Rebuilding that around ACE's
interface would mean re-earning every one of those guarantees. Teaching ACE to
answer `position` / `go` is ~100 lines and inherits all of them.

ACE'S REAL INTERFACE
--------------------
The shipped exe hides its search behind a browser server on a HARDCODED port
(8642), whose /api/new refuses a starting position and whose think time clamps
up to 50 ms -- so through HTTP there is no parallelism, no forced opening and
no sub-50ms budget. None of that is a property of the engine; it is a property
of the demo server. The `qbp` subcommand is a plain stdin protocol:

    genmove <budget_ms> <state>   ->  info ...\\n move <token>
    genmove nodes=<N> <state>     ->  info ...\\n move <token>

which takes an arbitrary state, so openings ARE forceable, and needs no port,
so it parallelises. That is what this drives.

STATE FRAME
-----------
`QuoridorBoard` is engine space and so is ACE's state string (p0 starts e1 and
moves toward row 9) -- verified against ACE's own game log, where a human `e2`
produces `p0=e2`. No mirroring here. The corpus records ARE mirrored, which is
a different frame entirely; see position_state_columns.py before reusing any of
this on stored positions.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "training"))

from import_arena_games import QuoridorBoard  # noqa: E402

QBR_DIR = Path(os.environ.get(
    "ACE_QBR_DIR", str(Path.home() / "Downloads" / "qbr-play")))
QBR_EXE = QBR_DIR / "qbr_play.exe"
QBR_NET = QBR_DIR / "gen_r3.qnn"
# 1 thread by default: the gate runs Titanium single-threaded, and 8 workers
# each spawning a 4-thread ACE would measure the box, not the engines.
QBR_THREADS = os.environ.get("ACE_QBR_THREADS", "1")


def cell_alg(cell: int) -> str:
    return f"{chr(ord('a') + cell % 9)}{cell // 9 + 1}"


def wall_alg(mask: int) -> str:
    out = [f"{chr(ord('a') + s % 8)}{s // 8 + 1}"
           for s in range(64) if mask >> s & 1]
    return ",".join(out) if out else "-"


def state_of(b: QuoridorBoard) -> str:
    return (f"p0={cell_alg(b.pawns[0])};p1={cell_alg(b.pawns[1])};"
            f"w0={b.walls_remaining[0]};w1={b.walls_remaining[1]};"
            f"h={wall_alg(b.hw_mask)};v={wall_alg(b.vw_mask)};t={b.turn}")


class Ace:
    def __init__(self) -> None:
        self.p = subprocess.Popen(
            [str(QBR_EXE), "qbp",
             "--feature", f"nnue3={QBR_NET}",
             "--feature", f"threads={QBR_THREADS}"],
            cwd=str(QBR_DIR), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def genmove(self, budget: str, state: str) -> str | None:
        if self.p.poll() is not None:
            return None
        try:
            self.p.stdin.write(f"genmove {budget} {state}\n")
            self.p.stdin.flush()
        except (BrokenPipeError, OSError):
            return None
        while True:
            line = self.p.stdout.readline()
            if not line:
                return None
            line = line.strip()
            if line.startswith("move "):
                return line.split(None, 1)[1].strip()
            if line.startswith("error"):
                return None
            # "info ..." diagnostics: keep reading until the move


def main() -> int:
    if "session" not in sys.argv[1:]:
        print("usage: ace_adapter session [--threads N]", file=sys.stderr)
        return 2
    if not QBR_EXE.is_file() or not QBR_NET.is_file():
        print(f"error missing ACE at {QBR_DIR}", flush=True)
        return 2

    ace = Ace()
    board = QuoridorBoard()
    # Deliberately NO startup banner. Titanium prints `info strength ok`, but
    # EngineSession's reader thread queues it and the first `sync` pops it
    # instead of the `ready` it is waiting for -- so the first sync reports
    # failure. Staying silent until spoken to keeps the very first position
    # honest, which matters because a gate's opening is applied by that sync.

    for raw in sys.stdin:
        cmd = raw.strip()
        if not cmd:
            continue
        if cmd == "reset":
            board = QuoridorBoard()
            print("ready", flush=True)
        elif cmd.startswith("position"):
            board = QuoridorBoard()
            for mv in cmd.split()[1:]:
                board.apply_move(mv)
            print("ready", flush=True)
        elif cmd.startswith("go"):
            parts = cmd.split()
            try:
                if len(parts) >= 3 and parts[1] == "nodes":
                    budget = f"nodes={int(parts[2])}"
                elif len(parts) >= 3 and parts[1] == "rem":
                    # `go rem <remaining_sec> [inc <inc_sec>]` -- the CLOCK form
                    # gate_clock.py uses. The old parser did float("rem") and
                    # died with an uncaught ValueError, killing the adapter, so
                    # every clock gate against ACE failed instantly and looked
                    # like an ACE fault. ACE has no clock concept, only a
                    # per-move budget, so spend the same fraction Titanium's
                    # allocator does: remaining/20, plus the increment.
                    rem = float(parts[2])
                    inc = 0.0
                    if "inc" in parts:
                        i = parts.index("inc")
                        if i + 1 < len(parts):
                            inc = float(parts[i + 1])
                    budget = str(max(1, int(round((rem / 20.0 + inc) * 1000))))
                elif len(parts) >= 2:
                    # Titanium's `go <sec>`; ACE takes whole milliseconds.
                    budget = str(max(1, int(round(float(parts[1]) * 1000))))
                else:
                    budget = "50"
            except (ValueError, IndexError):
                # Never die on an unparsed budget: a dead adapter is reported by
                # the harness as an engine crash and aborts the whole match.
                print(f"info adapter: unparsed budget {cmd!r}, using 50ms",
                      flush=True)
                budget = "50"
            mv = ace.genmove(budget, state_of(board))
            print(f"bestmove {mv if mv else '(none)'}", flush=True)
        elif cmd in ("quit", "exit"):
            break
        else:
            print("ready", flush=True)

    try:
        ace.p.kill()
    except Exception:  # noqa: BLE001
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
