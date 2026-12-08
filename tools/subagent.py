"""Delegation tools: hand a self-contained task to a sub-agent process."""

from agent.output import get_output_or_ipc
from agent.subagent import delegate, start_background
from agent.tools import tool

# Kept out of a sub-agent's registry: strip_delegate_tools() removes these.
_TASK_SCHEMA = {
    "type": "object",
    "properties": {
        "task": {
            "type": "string",
            "description": "A self-contained instruction. The sub-agent sees only this.",
        },
        "context_files": {
            "type": "array",
            "items": {"type": "string"},
            "description": "File or directory paths the sub-agent must read.",
        },
        "constraints": {
            "type": "string",
            "description": "Limits: what not to touch, which approach to avoid.",
        },
    },
    "required": ["task"],
}


def _run(tasks: list[dict], core_session: str) -> dict | list:
    """Delegate *tasks* and shape the result for the model."""
    results = delegate(tasks, parent=core_session)
    if len(tasks) == 1:
        return _as_tool_result(results[0])
    return {"results": [_as_tool_result(r) for r in results]}


def _as_tool_result(payload: dict) -> dict:
    """A failed sub-agent is a tool error, not an answer the model may trust."""
    if payload.get("ok"):
        return {
            "ok": True,
            "response": payload.get("response", ""),
            "session": payload.get("session"),
            "tokens": payload.get("tokens", 0),
            "tools": payload.get("tools", 0),
            "duration": payload.get("duration", 0),
        }
    return {
        "error": payload.get("error") or "the sub-agent did not finish its task",
        "ok": False,
        "response": payload.get("response", ""),
        "session": payload.get("session"),
    }


def _parent_session() -> str:
    """The session the children are siblings of."""
    from agent.memory import Memory

    try:
        return str(Memory().session)
    except Exception:
        return "default"


_BACKGROUND_SCHEMA = {
    "type": "boolean",
    "description": (
        "Start the sub-agent and return at once instead of waiting for it. "
        "The turn cannot end until it finishes, so you can start several and "
        "keep working; each result arrives as a message."
    ),
}


def _start_detached(specs: list[dict], parent: str) -> dict:
    """Start sub-agents without waiting; the turn collects them later."""
    handles = start_background(specs, parent=parent)
    started = [h["session"] for h in handles if not h.get("error")]
    failed = [h["error"] for h in handles if h.get("error")]
    if not started:
        return {"error": "; ".join(failed) or "no sub-agent could be started"}
    result: dict = {
        "ok": True,
        "started": started,
        "note": (
            "Each sub-agent's final answer will arrive as a message. The turn "
            "cannot end until they all finish, so keep working or wait."
        ),
    }
    if failed:
        result["failed"] = failed
    return result


def _announce(task: str, count: int = 1) -> None:
    output = get_output_or_ipc()
    what = f"{count} sub-agents" if count > 1 else "sub-agent"
    output.print(f"[weak]Delegating to {what}:[/weak] {task.splitlines()[0][:120]}")


@tool(
    name="delegate_task",
    description=(
        "Hand a self-contained task to a sub-agent: a separate wisemonkey "
        "process with its own session and its own model (model.sub). It "
        "starts with an EMPTY chat history -- it does not see this "
        "conversation, so everything it needs must be in 'task', "
        "'context_files' or 'constraints'. Blocks until it finishes and "
        "returns its final answer. Use it for work that is independently "
        "checkable (surveying files, a focused search, a small self-contained "
        "patch) or that would flood this conversation with output you do not "
        "need. A sub-agent cannot delegate further."
    ),
    parameters={
        **_TASK_SCHEMA,
        "properties": {**_TASK_SCHEMA["properties"], "background": _BACKGROUND_SCHEMA},
    },
)
def delegate_task_handler(args):
    """Delegate one task to a sub-agent process."""
    task = (args.get("task") or "").strip()
    if not task:
        return {"error": "No task provided"}
    _announce(task)
    spec = {
        "task": task,
        "constraints": args.get("constraints", ""),
        "context_files": args.get("context_files") or [],
    }
    if args.get("background"):
        return _start_detached([spec], _parent_session())
    result = _run(
        [{
            "task": task,
            "constraints": args.get("constraints", ""),
            "context_files": args.get("context_files") or [],
        }],
        _parent_session(),
    )
    assert isinstance(result, dict)
    output = get_output_or_ipc()
    if result.get("ok"):
        output.ok(f"Sub-agent {result['session']} finished in {result['duration']}s")
    return result


@tool(
    name="delegate_tasks",
    description=(
        "Run several independent tasks on sub-agents at the same time, each "
        "in its own session with its own empty context, and wait for all of "
        "them. Same rules as 'delegate_task'. Returns one entry per task, in "
        "the order given. Only use it for tasks that do not depend on each "
        "other's results."
    ),
    parameters={
        "type": "object",
        "properties": {
            "tasks": {
                "type": "array",
                "items": _TASK_SCHEMA,
                "description": "One entry per sub-agent.",
            },
            "background": _BACKGROUND_SCHEMA,
        },
        "required": ["tasks"],
    },
)
def delegate_tasks_handler(args):
    """Delegate several independent tasks in parallel."""
    tasks = args.get("tasks") or []
    if not isinstance(tasks, list) or not tasks:
        return {"error": "No tasks provided"}
    specs = []
    for entry in tasks:
        task = (entry.get("task") or "").strip() if isinstance(entry, dict) else ""
        if not task:
            return {"error": "Every task needs a 'task' string"}
        specs.append({
            "task": task,
            "constraints": entry.get("constraints", ""),
            "context_files": entry.get("context_files") or [],
        })
    _announce(str(specs[0]["task"]), count=len(specs))
    if args.get("background"):
        return _start_detached(specs, _parent_session())
    return _run(specs, _parent_session())
