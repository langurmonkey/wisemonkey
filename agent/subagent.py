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

DEFAULT_MAX_DEPTH = 2
DEFAULT_RETAIN = 10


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
