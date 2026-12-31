"""Unattended multi-turn tasks (`wmk --task`).

A long job rarely fits in one turn: a turn ends the moment the model emits a
text answer, and what to do next is only known after reading what came back.
So this driver runs a sequence of turns in one process, each one continuing
from a *plan file on disk* rather than from the transcript, until the model
declares the task over.

The completion signal is a file written by the `finish_task` tool, never a
phrase in the answer: prose is the model's own text, and "TASK COMPLETED" can
appear in a sentence that quotes it. The sentinel line is still accepted as a
fallback for a model that forgets the tool -- matched strictly, against the
whole last line only, and always under the iteration cap.
"""

from __future__ import annotations

import datetime
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from agent.agent import Agent

# Where `tools/task.py` leaves the outcome; read by the driver after each turn.
RESULT_FILE = "task_result.json"
# Fallback stop signal, the whole of the last line of an answer.
SENTINEL = "TASK COMPLETED"

DEFAULT_MAX_ITERATIONS = 25
DEFAULT_MAX_SECONDS = 3600.0

# Injected into the system prompt, not the per-turn prompt: the chat history is
# compacted and summarised when it grows, so a rule repeated in each prompt is
# gone by iteration 15 while this stays.
UNATTENDED_NOTICE = """\
# Unattended mode

This run is UNATTENDED. Nobody can answer a question, and every request for
confirmation is refused automatically. Do not ask anything and do not wait for
an answer: decide yourself, and say briefly what you decided and why.

A task may be continued over several turns. Anything that has to survive
between them must be written down (a session plan, files in the working
directory) -- only the goal and the plan file are carried over, not your
answer."""


def result_path(session_dir) -> Path:
    return Path(session_dir) / RESULT_FILE


def read_result(session_dir) -> dict | None:
    """The recorded outcome of the last `finish_task` call, if any."""
    try:
        data = json.loads(result_path(session_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_result(session_dir, status: str, summary: str = "") -> Path:
    """Record the outcome atomically, so a crash cannot leave half a file."""
    path = result_path(session_dir)
    payload = {
        "status": status,
        "summary": summary,
        "finished": datetime.datetime.now().isoformat(),
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


def clear_result(session_dir) -> None:
    try:
        result_path(session_dir).unlink()
    except OSError:
        pass


def reached_sentinel(response: str) -> bool:
    """True when the whole last line of the answer is the sentinel.

    Deliberately strict: anything else (a sentence containing it, a trailing
    comment) is prose, not a signal.
    """
    lines = [ln.strip() for ln in (response or "").strip().splitlines() if ln.strip()]
    if not lines:
        return False
    return lines[-1].strip(" *`_") == SENTINEL


def first_prompt(goal: str) -> str:
    return (
        f"Goal of this unattended task:\n\n{goal.strip()}\n\n"
        "This task runs over as many turns as it needs, and you are the first "
        "turn of it. Work as follows:\n\n"
        "1. Write the plan for the goal with save_session_plan: a markdown "
        "checklist of concrete, verifiable steps. Keep the steps small enough "
        "to finish and check one at a time.\n"
        "2. Then start working on it -- do the first step(s) now, do not just "
        "describe them.\n"
        "3. Tick off steps in the plan file as you verify them "
        "(update_session_plan_content) and keep the plan the truth about what "
        "is done and what is left.\n"
        f"4. When the whole goal is done and verified, call finish_task with "
        f"status \"done\", a short summary, and end your answer with the single "
        f"line: {SENTINEL}\n"
        "5. If you cannot go on without a decision only the user may make, call "
        "finish_task with status \"blocked\" and say what blocks you.\n\n"
        "Do not ask questions: nobody will answer them. A continuation prompt "
        "follows unless you finish."
    )


def continuation_prompt(goal: str, plan: str | None) -> str:
    plan_line = (
        f"Plan file: {plan}\nRead it with read_session_plan and hold to it."
        if plan
        else "No plan file exists yet: write one with save_session_plan first."
    )
    return (
        f"Continue the unattended task. Goal, restated verbatim:\n\n"
        f"{goal.strip()}\n\n"
        f"{plan_line}\n\n"
        "The previous turn ended without finishing the task. Pick the next "
        "unchecked step and carry on from there -- verify that earlier steps "
        "really are done rather than assuming it. Do not ask questions.\n\n"
        f"When the goal is complete and verified: finish_task(status=\"done\") "
        f"and end your answer with the single line: {SENTINEL}\n"
        "If blocked: finish_task(status=\"blocked\", summary=\"...\")."
    )


def _newest_plan(session_dir) -> str | None:
    """Newest plan in the session, or None. Its path is what we hand back."""
    plans_dir = Path(session_dir) / "plans"
    try:
        plans = sorted(
            plans_dir.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True
        )
    except OSError:
        return None
    return str(plans[0]) if plans else None


def _reset_turn_state(agent: "Agent") -> None:
    """Clear the outcome of the previous turn.

    A one-shot turn only sets these on failure, so without this a turn that
    succeeded after a failed one would still look like the failed one.
    """
    agent.last_turn_error = None
    agent.last_turn_result = None


@dataclass
class TaskOutcome:
    """How a task ended. `ok` is the exit code's source."""

    status: str  # done | blocked | max_iterations | max_seconds | error | cancelled | incomplete
    iterations: int = 0
    seconds: float = 0.0
    summary: str = ""
    sessions: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "done"


def run_task(
    agent: "Agent",
    goal: str,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    max_seconds: float = DEFAULT_MAX_SECONDS,
) -> TaskOutcome:
    """Drive the turns until the model finishes, the caps bite, or a turn fails.

    One turn per iteration, each one a fresh prompt against the same core. The
    stop conditions are checked after every turn, in this order: the recorded
    outcome, a failed turn, an interrupted or truncated stream, the sentinel,
    and finally the wall clock.
    """
    session_dir = agent.core.memory.session_dir
    clear_result(session_dir)
    started = time.monotonic()
    iterations = 0
    status = "max_iterations"
    summary = ""

    while iterations < max_iterations:
        if time.monotonic() - started > max_seconds:
            status = "max_seconds"
            break

        iterations += 1
        if iterations == 1:
            prompt = first_prompt(goal)
        else:
            agent.output.print(
                f"[weak]task: iteration {iterations} -- continuing[/weak]"
            )
            prompt = continuation_prompt(goal, _newest_plan(session_dir))

        _reset_turn_state(agent)
        response = agent._run_once_local(prompt, header=(iterations == 1))

        recorded = read_result(session_dir)
        if recorded and recorded.get("status") in ("done", "blocked"):
            status = str(recorded["status"])
            summary = str(recorded.get("summary") or "")
            break

        if agent.last_turn_error:
            status = "error"
            summary = agent.last_turn_error
            break

        turn = agent.last_turn_result
        # A truncated stream is a fragment, not an answer: continuing from it
        # would build on text the model never finished.
        if turn is not None and getattr(turn, "incomplete", False):
            status = "incomplete"
            summary = str(getattr(turn, "incomplete_reason", "") or "")
            break
        if turn is not None and getattr(turn, "cancelled", False):
            status = "cancelled"
            break

        if reached_sentinel(response):
            status = "done"
            break

    if status == "max_iterations":
        summary = f"no finish after {max_iterations} iterations"

    return TaskOutcome(
        status=status,
        iterations=iterations,
        seconds=time.monotonic() - started,
        summary=summary,
    )
