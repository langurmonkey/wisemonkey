"""Periodic agent runs (the "heartbeat").

A beat is a **separate ``wmk -p`` process** aimed at its own session, not a turn
in the daemon. Two reasons, both structural:

- ``Memory`` is a process-wide singleton, so a second session cannot live inside
  one process. Swapping its chat history around a beat would work until the
  first exception left it swapped.
- A turn running while the terminal belongs to an idle ``prompt_toolkit`` prompt
  would be a second writer on fd 1, which is the one invariant the footer code
  spends paragraphs defending.

A separate process also turns a confirmation into a denial rather than a
question put to somebody who is not expecting one: ``agent.output.interactive()``
is False under ``-p``. What it costs is the daemon's live state -- a beat gets
its own session directory, and therefore its own notes, chat history and vector
store -- which is exactly what keeps beats out of the user's window.

The schedule itself is a monotonic deadline in a daemon thread. Configuration is
re-read on every tick, so ``/heartbeat every 15m`` takes effect without a
restart, and ``enabled: false`` stops firing without stopping the daemon.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "every": "30m",
    "prompt": "",
    "prompt_file": "",
    "session": "",
    "mode": "notify",
    "on_busy": "skip",
    "run_on_start": False,
    "max_runs": 0,
    "timeout": 900,
    "keep_history": True,
}

#: Modes a beat may run in. `stream` is deliberately absent: the beat is another
#: process, so its output cannot be streamed into a REPL that owns the terminal.
MODES = ("quiet", "notify")

_UNITS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}

#: A beat faster than this is a process-spawning loop, not a heartbeat.
MIN_INTERVAL = 1.0

#: How often the scheduler wakes to re-check its config and its stop flag.
POLL = 0.5

_current: "Heartbeat | None" = None


def parse_interval(text: Any) -> float:
    """Parse ``30s`` / ``15m`` / ``2h`` / ``1d`` / bare seconds into seconds."""
    raw = str(text if text is not None else "").strip().lower()
    if not raw:
        raise ValueError("empty interval")
    if raw[-1] in _UNITS:
        number, factor = raw[:-1], _UNITS[raw[-1]]
    else:
        number, factor = raw, 1.0
    try:
        value = float(number)
    except ValueError:
        raise ValueError(
            f"invalid interval {text!r}: use 30s, 15m, 2h, 1d or a number of seconds"
        ) from None
    if value <= 0:
        raise ValueError(f"invalid interval {text!r}: must be positive")
    return max(value * factor, MIN_INTERVAL)


def human_interval(seconds: float | None) -> str:
    """Render a duration the way an interval was written."""
    if seconds is None:
        return "-"
    seconds = int(round(seconds))
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds >= size and seconds % size == 0:
            return f"{seconds // size}{unit}"
    return f"{seconds}s"


def current() -> "Heartbeat | None":
    """The scheduler running in this process, if any (daemon mode only)."""
    return _current


class Heartbeat:
    """Schedules and runs the periodic turns of one daemon session."""

    def __init__(
        self,
        session: str,
        config=None,
        busy: Callable[[], bool] | None = None,
        notify: Callable[..., None] | None = None,
    ) -> None:
        from agent.config import get_config

        self.session = session
        self.config = config if config is not None else get_config()
        self._busy = busy or (lambda: False)
        self._notify = notify or (lambda text, level="info": None)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._run_lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self.runs = 0
        self.skips = 0
        self.last: dict | None = None
        self.next_at: float | None = None  # monotonic deadline, None = not scheduled

    # ── configuration ────────────────────────────────────────────────────────

    def setting(self, key: str) -> Any:
        return self.config.get(f"agent.heartbeat.{key}", DEFAULTS[key])

    def interval(self) -> float:
        return parse_interval(self.setting("every"))

    def beat_session(self) -> str:
        return str(self.setting("session") or "").strip() or f"{self.session}::heartbeat"

    def prompt_text(self) -> str:
        """The beat's instruction: inline `prompt`, else the `prompt_file`.

        The file is read on every beat, so editing it takes effect without a
        restart.
        """
        text = str(self.setting("prompt") or "").strip()
        if text:
            return text
        name = str(self.setting("prompt_file") or "").strip()
        if not name:
            return ""
        path = Path(name).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        try:
            return path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise RuntimeError(f"cannot read heartbeat prompt file {path}: {exc}") from exc

    def log_path(self, session: str | None = None) -> Path:
        from agent.memory import SESSIONS_DIR

        return SESSIONS_DIR / (session or self.beat_session()) / "heartbeat.log"

    # ── one beat ─────────────────────────────────────────────────────────────

    def run_once(self, force: bool = False) -> dict:
        """Run a single beat and return a summary of what happened."""
        if not self._run_lock.acquire(blocking=False):
            return {"ok": False, "skipped": "a beat is already running"}
        try:
            return self._beat(force)
        finally:
            self._run_lock.release()

    def _beat(self, force: bool) -> dict:
        if not force and str(self.setting("on_busy")) == "skip" and self._busy():
            self.skips += 1
            self.last = {"ok": False, "skipped": "busy", "at": time.time()}
            return self.last

        try:
            prompt = self.prompt_text()
        except RuntimeError as exc:
            return self._failed(str(exc))
        if not prompt:
            return self._failed("agent.heartbeat.prompt is empty")

        session = self.beat_session()
        log = self.log_path(session)
        log.parent.mkdir(parents=True, exist_ok=True)
        if not bool(self.setting("keep_history")):
            # A beat with no memory of the previous one: the transcript stays in
            # the log, the chat window starts empty.
            (log.parent / "chat_history.json").unlink(missing_ok=True)

        command = [sys.executable, "-m", "agent", "-p", prompt, session]
        config_path = getattr(self.config, "_config_path", None)
        if config_path is not None:
            command += ["-c", str(config_path)]

        timeout = float(self.setting("timeout") or DEFAULTS["timeout"])
        started = time.monotonic()
        timed_out = False
        proc: subprocess.Popen | None = None
        duration = 0.0
        try:
            with open(log, "ab") as handle:
                handle.write(
                    f"\n=== beat {datetime.now().isoformat(timespec='seconds')} ===\n"
                    f"{prompt}\n---\n".encode("utf-8")
                )
                handle.flush()
                proc = subprocess.Popen(
                    command,
                    cwd=os.getcwd(),
                    stdin=subprocess.DEVNULL,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,  # its own group, so a timeout kills it all
                )
                self._proc = proc
                timed_out = self._wait(proc, timeout)
                duration = time.monotonic() - started
                handle.write(
                    f"\n=== {'timeout' if timed_out else 'done'} "
                    f"exit={proc.returncode} in {duration:.1f}s ===\n".encode("utf-8")
                )
        except OSError as exc:
            return self._failed(f"could not start the beat process: {exc}")
        finally:
            self._proc = None

        if proc is None:
            return self._failed("the beat process did not start")
        self.runs += 1
        ok = proc.returncode == 0 and not timed_out
        self.last = {
            "ok": ok,
            "at": time.time(),
            "duration": duration,
            "exit": proc.returncode,
            "timed_out": timed_out,
            "log": str(log),
        }
        if str(self.setting("mode")) == "notify":
            stamp = datetime.now().strftime("%H:%M")
            if ok:
                self._notify(f"⚡ heartbeat {stamp} — done in {duration:.0f}s", "info")
            elif timed_out:
                self._notify(
                    f"⚡ heartbeat {stamp} — timed out after {timeout:.0f}s (see {log})",
                    "warn",
                )
            else:
                self._notify(
                    f"⚡ heartbeat {stamp} — failed (exit {proc.returncode}, see {log})",
                    "err",
                )
        return self.last

    def _wait(self, proc: subprocess.Popen, timeout: float) -> bool:
        """Wait for *proc*; kill its group on timeout. True if it timed out."""
        from agent.subagent import kill_process_group

        try:
            proc.wait(timeout=timeout)
            return False
        except subprocess.TimeoutExpired:
            kill_process_group(proc)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            return True

    def _failed(self, error: str) -> dict:
        self.last = {"ok": False, "error": error, "at": time.time()}
        if str(self.setting("mode")) == "notify":
            self._notify(f"⚡ heartbeat — {error}", "err")
        return self.last

    # ── scheduling ───────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the scheduler thread."""
        global _current
        if self._thread is not None:
            return
        _current = self
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="wisemonkey-heartbeat", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Stop the scheduler and kill a beat that is still running."""
        global _current
        from agent.subagent import kill_process_group

        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=timeout)
        proc = self._proc
        if proc is not None and proc.poll() is None:
            kill_process_group(proc)
        if _current is self:
            _current = None

    def should_run(self) -> bool:
        if not bool(self.setting("enabled")):
            return False
        max_runs = int(self.setting("max_runs") or 0)
        return max_runs <= 0 or self.runs < max_runs

    def _loop(self) -> None:
        try:
            interval = self.interval()
        except ValueError:
            interval = 60.0
        first = 0.0 if bool(self.setting("run_on_start")) else interval
        self.next_at = time.monotonic() + first

        while not self._stop.is_set():
            wait = max(0.0, (self.next_at or 0.0) - time.monotonic())
            if self._stop.wait(min(wait, POLL)):
                break
            if time.monotonic() < (self.next_at or 0.0):
                continue
            try:
                interval = self.interval()
            except ValueError:
                interval = 60.0
            if self.should_run():
                try:
                    self.run_once()
                except Exception as exc:  # a bad beat must not kill the schedule
                    self._failed(str(exc))
            # From *now*, so a suspended laptop produces one beat on wake
            # rather than one per missed tick.
            self.next_at = time.monotonic() + interval
        self.next_at = None

    # ── reporting ────────────────────────────────────────────────────────────

    def status(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.setting("enabled")),
            "interval": self.setting("every"),
            "session": self.beat_session(),
            "mode": self.setting("mode"),
            "runs": self.runs,
            "skips": self.skips,
            "last": self.last,
            "next_in": (
                max(0.0, self.next_at - time.monotonic())
                if self.next_at is not None
                else None
            ),
            "log": str(self.log_path()),
        }
