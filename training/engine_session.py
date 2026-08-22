"""Warm engine session: one persistent titanium process per game side.

Self-play used to spawn a brand-new `titanium genmove` process for every
single ply -- cold transposition table, cold dist-topology LRU, cold NNUE
weight load, every move. `titanium session --engine ...` is a long-lived REPL
that keeps one warm TitaniumSearch (TT, killers, history, countermove tables,
dist LRU) for the life of the process. This wrapper drives that REPL so a
whole game reuses one process per side instead of one process per ply.

Wire protocol (see engine/src/titanium/session.rs):
  position MOVES...   -> "ready N"      (cheap incremental apply if it extends)
  go TIME_SEC          -> "info json {...}" then "bestmove MOVE"
  go rem REMAINING_SEC -> position-aware move budget from remaining clock, then same
  quit                 -> process exits

Weights are loaded once at process start (env TITANIUM_NET_WEIGHTS_PATH) and
never touched again for the life of the session -- consistent with freezing
one side's weights for the whole game (see freeze_worker_game_weights in
streaming_checkpoint_chain.py).

Timing: `go TIME_SEC` is sent to an already-synced, already-warm process, so
the wall-clock time from sending "go" to reading "bestmove" is search time
only. Process spawn and weight load happen once at session start, outside
any per-move timing.
"""
from __future__ import annotations

import os
import collections
import queue
import time
import subprocess
import json
import sys
import threading
from pathlib import Path
from typing import Optional

try:
    from titanium_training.paths import ENGINE_BIN, REPO_ROOT
except ModuleNotFoundError:
    # Standalone match bundles only need this wrapper plus an explicit binary.
    # Keep them independent of the full training package.
    REPO_ROOT = Path(
        os.environ.get("TITANIUM_GAME_FACTORY_ROOT", Path(__file__).resolve().parent.parent)
    )
    ENGINE_BIN = Path(
        os.environ.get(
            "TITANIUM_ENGINE_BIN",
            REPO_ROOT / "engine" / "target" / "release" / "titanium",
        )
    )


def _apply_engine_process_priority(proc: subprocess.Popen) -> None:
    """Optional RealTime/High + fixed affinity from env (picked once by the harness).

    TITANIUM_PROCESS_PRIORITY=realtime|high
    TITANIUM_AFFINITY_MASK=0x... or decimal (Windows/Linux bit mask of logical CPUs)
    """
    prio = (os.environ.get("TITANIUM_PROCESS_PRIORITY") or "").strip().lower()
    mask_raw = (os.environ.get("TITANIUM_AFFINITY_MASK") or "").strip()
    if not prio and not mask_raw:
        return
    try:
        if sys.platform == "win32":
            import ctypes

            handle = int(proc._handle)  # type: ignore[attr-defined]
            kernel32 = ctypes.windll.kernel32
            if prio in ("realtime", "real_time", "rt"):
                # REALTIME_PRIORITY_CLASS
                kernel32.SetPriorityClass(handle, 0x00000100)
            elif prio == "high":
                kernel32.SetPriorityClass(handle, 0x00000080)
            if mask_raw:
                mask = int(mask_raw, 0)
                kernel32.SetProcessAffinityMask(handle, mask)
        else:
            if hasattr(os, "sched_setaffinity") and mask_raw:
                mask = int(mask_raw, 0)
                cpus = [i for i in range(mask.bit_length()) if mask & (1 << i)]
                if cpus:
                    os.sched_setaffinity(proc.pid, cpus)
            if prio in ("realtime", "real_time", "rt", "high"):
                try:
                    if hasattr(os, "setpriority") and hasattr(os, "PRIO_PROCESS"):
                        os.setpriority(os.PRIO_PROCESS, proc.pid, -20)
                except OSError:
                    pass
                scheduler_ok = False
                max_prio = 50
                if hasattr(os, "sched_get_priority_max"):
                    try:
                        max_prio = int(os.sched_get_priority_max(1))
                    except Exception:
                        pass
                try:
                    import ctypes
                    import ctypes.util

                    libname = ctypes.util.find_library("c")
                    if libname:
                        libc = ctypes.CDLL(libname, use_errno=True)

                        class SchedParam(ctypes.Structure):
                            _fields_ = [("sched_priority", ctypes.c_int)]

                        param = SchedParam(max_prio)
                        result = int(
                            libc.sched_setscheduler(
                                int(proc.pid), 1, ctypes.byref(param)
                            )
                        )
                        scheduler_ok = result == 0
                        if scheduler_ok and hasattr(libc, "sched_getscheduler"):
                            scheduler_ok = (
                                int(libc.sched_getscheduler(int(proc.pid))) == 1
                            )
                except Exception:
                    pass
                if not scheduler_ok:
                    try:
                        subprocess.run(
                            ["chrt", "-f", "-p", str(max_prio), str(proc.pid)],
                            check=False,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                    except Exception:
                        pass
    except Exception:
        # Never fail session start because of priority/affinity.
        pass


class EngineSession:
    def __init__(
        self,
        engine: str | None,
        weights: Path | None,
        threads: int = 1,
        engine_bin: Path | None = None,
        pondering: bool | None = None,
        extra_env: dict[str, str] | None = None,
    ):
        env = os.environ.copy()
        env["TITANIUM_BOOK_MODE"] = "off"
        if pondering is not None:
            env["TITANIUM_PONDERING"] = "1" if pondering else "0"
        if weights is not None and Path(weights).is_file():
            env["TITANIUM_NET_WEIGHTS_PATH"] = str(Path(weights).resolve())
        else:
            env.pop("TITANIUM_NET_WEIGHTS_PATH", None)
        # Per-side overrides. Lets one binary be gated against itself with a
        # single setting flipped, so the comparison cannot be contaminated by a
        # build difference — the failure mode that made several gates
        # uninterpretable.
        if extra_env:
            env.update({str(k): str(v) for k, v in extra_env.items()})
        binary = Path(engine_bin) if engine_bin is not None else ENGINE_BIN
        env = dict(env) if env else dict(os.environ)
        # A panic with no backtrace tells us the engine died, not where.
        env.setdefault("RUST_BACKTRACE", "1")
        cmd = [str(binary), "session"]
        if threads > 1:
            cmd += ["--threads", str(threads)]
        self.engine = "default"
        self._applied: list[str] = []
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        _apply_engine_process_priority(self._proc)
        self._q: "queue.Queue[str]" = queue.Queue()
        self._stderr: "collections.deque[str]" = collections.deque(maxlen=400)
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        # An unread stderr pipe eventually fills and blocks the writer, so this
        # must be drained whether or not anyone reads the buffer.
        self._err_reader = threading.Thread(target=self._read_err_loop, daemon=True)
        self._err_reader.start()

    def _read_err_loop(self) -> None:
        try:
            stderr = self._proc.stderr
            if stderr is None:
                return
            for line in stderr:
                self._stderr.append(line.rstrip())
        except Exception:
            pass

    def stderr_tail(self, n: int = 40) -> list[str]:
        """Last stderr lines -- the panic message, when there is one."""
        return list(self._stderr)[-n:]

    @property
    def exit_code(self):
        """None while running; the process exit status once it has died."""
        try:
            return self._proc.poll()
        except Exception:
            return None

    def _read_loop(self) -> None:
        try:
            stdout = self._proc.stdout
            if stdout is None:
                return
            for line in stdout:
                self._q.put(line.rstrip("\n"))
        except Exception:
            pass

    def _readline(self, timeout: float) -> Optional[str]:
        # Poll in slices so a dead engine is noticed at once instead of after the
        # full deadline. A crash used to burn `remaining + 20s` of wall clock and
        # then get scored as an ordinary loss on time.
        deadline = time.monotonic() + timeout
        while True:
            slice_s = min(0.25, max(0.0, deadline - time.monotonic()))
            try:
                return self._q.get(timeout=slice_s if slice_s > 0 else 0.01)
            except queue.Empty:
                pass
            if self._proc.poll() is not None:
                try:
                    return self._q.get_nowait()
                except queue.Empty:
                    return None
            if time.monotonic() >= deadline:
                return None

    def _send(self, cmd: str) -> bool:
        try:
            assert self._proc.stdin is not None
            self._proc.stdin.write(cmd + "\n")
            self._proc.stdin.flush()
            return True
        except Exception:
            return False

    @property
    def pid(self) -> Optional[int]:
        """OS pid of the engine process, for resource sampling."""
        try:
            return self._proc.pid
        except Exception:
            return None

    def alive(self) -> bool:
        return self._proc.poll() is None

    def sync(self, moves: list[str], *, timeout: float = 30.0) -> bool:
        """Push the full current move list. Cheap incremental apply when it
        only extends the previously synced list -- the warm state (TT, dist
        LRU, killers) is preserved across the call either way."""
        if not self.alive():
            return False
        if not self._send("position " + " ".join(moves)):
            return False
        line = self._readline(timeout)
        if line and line.startswith("ready"):
            self._applied = list(moves)
            return True
        return False

    def reset(self, *, timeout: float = 30.0) -> bool:
        if not self.alive() or not self._send("reset"):
            return False
        line = self._readline(timeout)
        if line and line.startswith("ready"):
            self._applied.clear()
            return True
        return False

    def go_nodes(self, nodes: int, *, overhead_sec: float = 20.0) -> Optional[str]:
        """Search from the already-synced position using a fixed node budget."""
        if not self.alive():
            return None
        if not self._send(f"go nodes {nodes}"):
            return None
        deadline = max(overhead_sec, 10.0)
        while True:
            line = self._readline(deadline)
            if line is None:
                return None
            if line.startswith("bestmove "):
                tok = line.split()[1]
                return None if tok == "(none)" else tok
            if line.startswith("error"):
                return None

    def go(self, time_sec: float, *, overhead_sec: float = 20.0) -> Optional[str]:
        """Search from the already-synced position. Returns the chosen move,
        or None on timeout/crash/no-move. Time budget is pure search time --
        the process is already warm and already at the right position."""
        if not self.alive():
            return None
        if not self._send(f"go {time_sec}"):
            return None
        deadline = max(time_sec + overhead_sec, 10.0)
        while True:
            line = self._readline(deadline)
            if line is None:
                return None
            if line.startswith("bestmove "):
                tok = line.split()[1]
                return None if tok == "(none)" else tok
            if line.startswith("error"):
                return None
            # "info json ..." or other diagnostics -- keep waiting for bestmove

    def go_remaining(
        self,
        remaining_sec: float,
        increment_sec: float = 0.0,
        *,
        overhead_sec: float = 20.0,
    ) -> Optional[str]:
        """Allocate a move from remaining time plus a per-move increment."""
        if not self.alive():
            return None
        # Keyword, not positional -- see go_remaining_detailed. A trailing bare
        # number is silently discarded by the engine's parser.
        if not self._send(f"go rem {remaining_sec} inc {increment_sec}"): 
            return None
        # Deadline must accommodate the full remaining clock plus overhead.
        deadline = max(remaining_sec + overhead_sec, 10.0)
        while True:
            line = self._readline(deadline)
            if line is None:
                return None
            if line.startswith("bestmove "):
                tok = line.split()[1]
                return None if tok == "(none)" else tok
            if line.startswith("error"):
                return None

    def go_nodes_detailed(self, nodes: int, *, overhead_sec: float = 20.0) -> dict:
        """Search exactly a fixed node budget and return info plus bestmove."""
        result: dict = {"bestmove": None, "info": {}, "raw_info": []}
        if not self.alive() or not self._send(f"go nodes {nodes}"):
            return result
        deadline = max(overhead_sec, 10.0)
        while True:
            line = self._readline(deadline)
            if line is None:
                return result
            if line.startswith("info json "):
                raw = line[len("info json "):]
                result["raw_info"].append(raw)
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        result["info"] = parsed
                except json.JSONDecodeError:
                    pass
            elif line.startswith("bestmove "):
                tok = line.split()[1]
                result["bestmove"] = None if tok == "(none)" else tok
                return result
            elif line.startswith("error"):
                return result

    def go_detailed(self, time_sec: float, *, overhead_sec: float = 20.0) -> dict:
        """Return the final info JSON plus bestmove without changing go()."""
        result: dict = {"bestmove": None, "info": {}, "raw_info": []}
        if not self.alive() or not self._send(f"go {time_sec}"):
            return result
        deadline = max(time_sec + overhead_sec, 10.0)
        while True:
            line = self._readline(deadline)
            if line is None:
                return result
            if line.startswith("info json "):
                raw = line[len("info json "):]
                result["raw_info"].append(raw)
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        result["info"] = parsed
                except json.JSONDecodeError:
                    pass
            elif line.startswith("bestmove "):
                tok = line.split()[1]
                result["bestmove"] = None if tok == "(none)" else tok
                return result
            elif line.startswith("error"):
                return result

    def go_remaining_detailed(
        self,
        remaining_sec: float,
        increment_sec: float = 0.0,
        *,
        overhead_sec: float = 20.0,
    ) -> dict:
        """Use engine allocation from remaining time and per-move increment."""
        result: dict = {"bestmove": None, "info": {}, "raw_info": []}
        # `inc` is a KEYWORD, not a positional. The engine's `go` parser is
        # keyword-driven: `rem` consumes its value, and a trailing bare number
        # falls through to the generic numeric arm and lands in `time_sec` --
        # which `rem_arg` then overrides. So `go rem 180 2` parsed the increment
        # into a dead variable and discarded it SILENTLY.
        #
        # Every match run with --increment-sec before 2026-08-22 was therefore
        # played as sudden death, and any result attributed to increment
        # behaviour is void. Same disease as TITANIUM_BOOK_MODE: a value the
        # caller sets that the callee never reads.
        if not self.alive() or not self._send(
            f"go rem {remaining_sec} inc {increment_sec}"
        ): 
            return result
        # Deadline must accommodate the full remaining clock plus overhead,
        # not an arbitrary 60s cap. With 3-minute games the engine can legitimately
        # think for 2+ minutes on a single critical move.
        deadline = max(remaining_sec + overhead_sec, 10.0)
        while True:
            line = self._readline(deadline)
            if line is None:
                return result
            if line.startswith("info json "):
                raw = line[len("info json "):]
                result["raw_info"].append(raw)
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        result["info"] = parsed
                except json.JSONDecodeError:
                    pass
            elif line.startswith("bestmove "):
                tok = line.split()[1]
                result["bestmove"] = None if tok == "(none)" else tok
                return result
            elif line.startswith("error"):
                return result

    def close(self, *, timeout: float = 5.0) -> None:
        try:
            if self.alive():
                self._send("quit")
        except Exception:
            pass
        try:
            self._proc.wait(timeout=timeout)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
