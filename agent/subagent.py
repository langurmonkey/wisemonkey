"""Sub-agent identity: role, session marking and housekeeping.

A sub-agent is a separate ``wmk`` process started with the hidden ``--sub``
flag. The flag is the declaration; the environment variables below are the
propagation channel, so a grandchild cannot forget to say what it is.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# The process-wide channel: a child exports these, and its own children inherit
# them without the parent having to remember a flag per grandchild.
DEPTH_ENV = "WM_SUBAGENT_DEPTH"
PARENT_ENV = "WM_SUBAGENT_PARENT"

# Written into the child's `.session-metadata`, so a session is identified by
# what wrote it rather than by a name pattern.
ROLE_KEY = "role"
PARENT_KEY = "parent"
DEPTH_KEY = "depth"
SUBAGENT_ROLE = "sub"

DEFAULT_MAX_DEPTH = 1
DEFAULT_RETAIN = 10
DEFAULT_TIMEOUT = 600
DEFAULT_MAX_CONCURRENT = 4

# Delegation tools. A child must not have them: depth is the belt, this is the
# braces, and it is enforced where the registry is built rather than in a prompt.
DELEGATE_TOOLS = ("delegate_task", "delegate_tasks")
TASK_PREFIX = "::task-"


def inherited_depth() -> int:
    """The depth of this process's parent (0 when a human launched it)."""
    try:
        return max(0, int(os.environ.get(DEPTH_ENV, "0") or 0))
    except ValueError:
        return 0


def resolve_depth(explicit: int | None, max_depth: int) -> tuple[int | None, str | None]:
    """Validate a sub-agent's depth; return it, or ``(None, why not)``.

    The check lives here rather than in the parent: a child that is told to
    stop is one a buggy or over-eager parent cannot talk past.
    """
    depth = explicit if explicit is not None else inherited_depth() + 1
    if depth < 1:
        return None, "sub-agent depth must be at least 1"
    if max_depth > 0 and depth > max_depth:
        return None, (
            f"sub-agent depth limit reached ({depth} > {max_depth}); "
            "raise model.sub.max_depth to allow deeper delegation"
        )
    return depth, None


def export(depth: int, parent: str | None) -> None:
    """Publish this process's role, so the children it starts inherit it."""
    os.environ[DEPTH_ENV] = str(depth)
    if parent:
        os.environ[PARENT_ENV] = parent


def mark_session(memory: Any, parent: str | None, depth: int) -> None:
    """Tag the child's session directory as a sub-agent's.

    Merged into the existing metadata rather than replacing it: the file also
    holds the timestamps `Memory` updates on every save.
    """
    read = getattr(memory, "_read_metadata", None)
    write = getattr(memory, "_write_metadata", None)
    if read is None or write is None:
        return
    metadata = read()
    metadata.update({ROLE_KEY: SUBAGENT_ROLE, PARENT_KEY: parent or "", DEPTH_KEY: depth})
    write(metadata)


def is_subagent_session(info: dict) -> bool:
    """Whether one :func:`agent.memory.session_info` record is a sub-agent's."""
    return info.get(ROLE_KEY) == SUBAGENT_ROLE


def list_subagent_sessions(parent: str | None = None) -> list[dict]:
    """Every sub-agent session, newest first, optionally only *parent*'s."""
    from agent.memory import list_sessions

    sessions = [s for s in list_sessions() if is_subagent_session(s)]
    if parent is not None:
        sessions = [s for s in sessions if s.get(PARENT_KEY) == parent]
    return sessions


def prune_subagent_sessions(keep: int) -> list[str]:
    """Delete sub-agent sessions beyond the newest *keep*; return their names.

    A negative *keep* deletes every one. Only sub-agent sessions are touched:
    the user's own sessions are never housekeeping's business.
    """
    import shutil

    sessions = list_subagent_sessions()
    doomed = sessions if keep < 0 else sessions[keep:]
    removed = []
    for info in doomed:
        try:
            shutil.rmtree(info["dir"])
        except OSError:
            continue
        removed.append(info["name"])
    return removed


def write_result(path: str | Path, payload: dict) -> bool:
    """Write *payload* to *path* atomically; False when it could not be written.

    Atomic because the parent polls for the file: a half-written result must
    not read as a finished one.
    """
    import json
    import os

    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, path)
        return True
    except OSError:
        return False


def result_payload(result: Any, session: str, duration: float) -> dict:
    """The JSON contract a parent parses: outcome, cost, and why it stopped."""
    incomplete = bool(getattr(result, "incomplete", False))
    cancelled = bool(getattr(result, "cancelled", False))
    error = getattr(result, "error", "") or ""
    return {
        "ok": not (cancelled or error or incomplete),
        "response": getattr(result, "response", ""),
        "error": error,
        "cancelled": cancelled,
        "incomplete": incomplete,
        "incomplete_reason": getattr(result, "incomplete_reason", "") or "",
        "max_turns_reached": bool(getattr(result, "max_turns_reached", False)),
        "tools": int(getattr(result, "n_tools", 0)),
        "tokens": int(getattr(result, "total_tokens", 0)),
        "prompt_tokens": int(getattr(result, "prompt_tokens", 0)),
        "gen_time": round(float(getattr(result, "gen_time", 0.0)), 2),
        "session": session,
        "duration": round(duration, 2),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Delegation: spawning a child and collecting its result
# ─────────────────────────────────────────────────────────────────────────────


def strip_delegate_tools() -> list[str]:
    """Remove the delegation tools from the registry; return what was removed.

    A sub-agent must not delegate. The depth check would refuse it anyway, but
    a tool the model cannot see is one it cannot waste a turn trying.
    """
    from agent.tools import discover_tools, get_registry

    discover_tools()
    registry = get_registry()
    return [name for name in DELEGATE_TOOLS if registry.pop(name, None) is not None]


def compose_brief(task: str, constraints: str = "", context_files: list[str] | None = None) -> str:
    """The sub-agent's whole context: its task, the limits, and its files.

    The child starts with an empty chat history on purpose -- forking the
    parent's would make the prompt unbounded and non-deterministic. Files are
    attached as ``@path`` references, which the child expands itself (capped
    per file, unresolvable paths left alone).
    """
    parts = [task.strip()]
    if constraints and constraints.strip():
        parts.append(f"Constraints (from the caller):\n{constraints.strip()}")
    if context_files:
        refs = " ".join(f"@{path}" for path in context_files if str(path).strip())
        if refs:
            parts.append(f"Relevant files:\n{refs}")
    return "\n\n".join(parts)


def next_task_session(parent: str) -> str:
    """``<parent>::task-N``, one past the highest N already present.

    A sibling of the parent's session, never a subdirectory: `_is_within_session`
    trusts everything under a session directory, so a nested child would find
    the parent's notes and history on its trusted side of the boundary.
    """
    from agent.memory import list_sessions

    used = 0
    for info in list_sessions():
        name = info["name"]
        if name.startswith(parent + TASK_PREFIX):
            try:
                used = max(used, int(name.rsplit(TASK_PREFIX, 1)[1]))
            except ValueError:
                continue
    return f"{parent}{TASK_PREFIX}{used + 1}"


def _wmk_command() -> list[str]:
    """The command that runs wisemonkey, preferring the installed entry point."""
    import sys

    candidate = Path(sys.executable).with_name("wmk")
    if candidate.is_file():
        return [str(candidate)]
    return [sys.executable, "-m", "agent"]


def _child_env() -> dict[str, str]:
    """The parent's environment plus a private TMPDIR, as tool subprocesses get."""
    from agent.memory import current_session_temp_dir

    env = dict(os.environ)
    scratch = current_session_temp_dir()
    if scratch is not None:
        try:
            scratch.mkdir(parents=True, exist_ok=True)
            env["TMPDIR"] = str(scratch)
        except OSError:
            pass
    return env


def _start(spec: dict, parent: str, depth: int, timeout: float, config_path: str | None) -> dict:
    """Start one child; return a handle the wait step finishes."""
    import subprocess

    from agent.memory import current_session_temp_dir

    session = next_task_session(parent)
    scratch = current_session_temp_dir()
    workdir = (scratch / "subagent" / session.replace(":", "_")) if scratch else Path(
        os.environ.get("TMPDIR", "/tmp")
    ) / session.replace(":", "_")
    workdir.mkdir(parents=True, exist_ok=True)
    result_file = workdir / "result.json"
    log_file = workdir / "stdout.log"

    brief = compose_brief(
        spec.get("task", ""), spec.get("constraints", ""), spec.get("context_files")
    )
    argv = _wmk_command()
    if config_path:
        argv += ["-c", str(config_path)]
    argv += [
        "-p", brief, session,
        "--sub", "--parent", parent, "--depth", str(depth),
        "--result-file", str(result_file),
    ]

    with open(log_file, "wb") as sink:
        popen = subprocess.Popen(
            argv,
            cwd=os.getcwd(),
            env=_child_env(),
            stdin=subprocess.DEVNULL,
            stdout=sink,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return {
        "session": session,
        "task": spec.get("task", ""),
        "popen": popen,
        "result_file": result_file,
        "log_file": log_file,
        "deadline": _now() + timeout,
    }


def _now() -> float:
    import time

    return time.monotonic()


def _log_tail(path: Path, limit: int = 1200) -> str:
    """The last *limit* characters of *path*, for an error message."""
    try:
        text = path.read_text(errors="replace").strip()
    except OSError:
        return ""
    return text[-limit:]


def kill_process_group(popen, grace: float = 5.0) -> None:
    """SIGTERM a child's own process group; SIGKILL if it refuses.

    The child was started with `start_new_session=True`, so the group is its
    own and killing it takes a shell wrapper's grandchildren with it.
    """
    import signal
    import subprocess

    if popen is None or popen.poll() is not None:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(os.getpgid(popen.pid), sig)
        except OSError:
            return
        try:
            popen.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            continue


def _kill_group(handle: dict, grace: float = 5.0) -> None:
    """Kill the process group of a delegation handle."""
    kill_process_group(handle.get("popen"), grace)


def _finish(handle: dict) -> dict:
    """Wait for one child and read its result file."""
    import json
    import subprocess

    popen = handle["popen"]
    timed_out = False
    try:
        remaining = max(1.0, handle["deadline"] - _now())
        popen.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_group(handle)

    payload = None
    try:
        payload = json.loads(Path(handle["result_file"]).read_text())
    except (OSError, ValueError):
        payload = None

    base = {
        "session": handle["session"],
        "task": handle["task"],
        "log": str(handle["log_file"]),
        "exit_code": popen.returncode,
    }
    if payload is None:
        reason = "timed out" if timed_out else f"exit code {popen.returncode}"
        return {
            **base,
            "ok": False,
            "error": (
                f"sub-agent {handle['session']} {reason} without writing a result; "
                f"its output is in {handle['log_file']}"
            ),
            "output_tail": _log_tail(Path(handle["log_file"])),
        }

    payload.update(base)
    payload["ok"] = bool(payload.get("ok"))
    if timed_out:
        payload["ok"] = False
        payload["error"] = payload.get("error") or "sub-agent timed out"
    return payload


def _limits(timeout: float | None, config_path: str | None):
    """Depth, timeout, endpoint and concurrency cap from `model.sub`."""
    from agent.config import get_config

    config = get_config()
    max_depth = int(config.get("model.sub.max_depth", DEFAULT_MAX_DEPTH) or 0)
    depth, problem = resolve_depth(None, max_depth)
    if timeout is None:
        timeout = float(config.get("model.sub.timeout", DEFAULT_TIMEOUT) or DEFAULT_TIMEOUT)
    if config_path is None:
        config_path = config.config_path
    cap = int(config.get("model.sub.max_concurrent", DEFAULT_MAX_CONCURRENT) or 0)
    return depth, problem, timeout, config_path, cap


def delegate(tasks: list[dict], parent: str, timeout: float | None = None,
             config_path: str | None = None) -> list[dict]:
    """Run every task in *tasks* to completion; return one payload per task.

    All children start together and are awaited in order, so a batch costs one
    wall-clock wait rather than the sum of them. Synchronous by design: the
    caller blocks, and a child that hangs is killed at the deadline.
    """
    depth, problem, timeout, config_path, cap = _limits(timeout, config_path)
    if problem:
        return [{"ok": False, "error": problem} for _ in tasks]
    if cap > 0 and len(tasks) > cap:
        return [{"ok": False, "error": f"model.sub.max_concurrent is {cap}"}] * len(tasks)

    assert depth is not None
    handles, out = [], []
    for spec in tasks:
        try:
            handles.append(_start(spec, parent, depth, timeout, config_path))
        except OSError as exc:
            out.append({"ok": False, "error": f"could not start a sub-agent: {exc}"})
    try:
        for handle in handles:
            out.append(_finish(handle))
    except BaseException:
        # Ctrl+C, or a cancel that unwound this far: no child may survive the
        # call that started it. One cancel path, and it kills the group.
        for handle in handles:
            _kill_group(handle)
        raise
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Background delegations
# ─────────────────────────────────────────────────────────────────────────────
# A sub-agent lives only as long as the turn that started it. The turn loop
# collects it before the turn can end, and `kill_all()` aborts whatever is
# still running when it does end -- from a `finally`, so cancellation reaches
# it too. A child whose result nobody will read is worse than a dead one, so
# nothing is left running behind a finished turn.

_running: dict[int, dict] = {}
_atexit_armed = False


def pending() -> int:
    """How many delegations the current turn still has to collect."""
    return len(_running)


def collect_finished() -> list[dict]:
    """Remove and return the payloads of children that have exited."""
    out = []
    for key, handle in list(_running.items()):
        if handle["popen"].poll() is None:
            continue
        del _running[key]
        out.append(_finish(handle))
    return out


def kill_all() -> int:
    """Kill every uncollected child's process group; return how many."""
    count = 0
    for key, handle in list(_running.items()):
        _running.pop(key, None)
        _kill_group(handle)
        count += 1
    return count


def _arm_atexit() -> None:
    global _atexit_armed
    if _atexit_armed:
        return
    import atexit

    atexit.register(kill_all)
    _atexit_armed = True


def start_background(tasks: list[dict], parent: str, timeout: float | None = None,
                     config_path: str | None = None) -> list[dict]:
    """Start every task without waiting; return one handle per task.

    A handle carries ``error`` instead of ``popen`` when the child could not be
    started. Handles stay in the registry until they are collected or killed.
    """
    depth, problem, timeout, config_path, cap = _limits(timeout, config_path)
    if problem:
        return [{"error": problem} for _ in tasks]
    if cap > 0 and pending() + len(tasks) > cap:
        return [
            {"error": f"model.sub.max_concurrent is {cap} and {pending()} already run"}
            for _ in tasks
        ]

    assert depth is not None
    _arm_atexit()
    handles = []
    for spec in tasks:
        try:
            handle = _start(spec, parent, depth, timeout, config_path)
        except OSError as exc:
            handles.append({"error": f"could not start a sub-agent: {exc}"})
            continue
        _running[id(handle)] = handle
        handles.append(handle)
    return handles
