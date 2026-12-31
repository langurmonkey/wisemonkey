"""Task tool: declare an unattended multi-turn task finished.

The outcome is written to the session directory, where the `wmk --task`
driver reads it after every turn. A file rather than a phrase in the answer:
`TASK COMPLETED` is model-authored prose and cannot be told apart from a
sentence quoting it, whereas this is a structured record with a summary.
"""

from agent.memory import Memory
from agent.output import get_output_or_ipc
from agent.task import write_result
from agent.tools import tool

VALID_STATUSES = ("done", "blocked")


@tool(
    name="finish_task",
    description=(
        "Declare an unattended multi-turn task (wmk --task) finished. Use "
        "status 'done' when the goal is complete and verified, or 'blocked' "
        "when it cannot continue without a decision only the user can make. "
        "Give a short 'summary' of what was done, or of what blocks it. The "
        "task driver reads this and stops; outside a task run the outcome is "
        "only recorded."
    ),
    parameters={
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": list(VALID_STATUSES),
                "description": "'done' or 'blocked'.",
            },
            "summary": {
                "type": "string",
                "description": (
                    "Short summary: what was accomplished, or what blocks the "
                    "task and what decision is needed."
                ),
            },
        },
        "required": ["status", "summary"],
    },
)
def finish_task_handler(args):
    """Record the task outcome for the `wmk --task` driver."""
    status = str(args.get("status") or "").strip().lower()
    if status not in VALID_STATUSES:
        return {
            "finished": False,
            "error": f"status must be one of {', '.join(VALID_STATUSES)}; got '{status}'",
        }
    summary = str(args.get("summary") or "").strip()

    output = get_output_or_ipc()
    output.print(f"[weak]finish_task[/weak]: {status}", indent=2)
    if summary:
        output.print(f"  [dim]{summary}[/dim]", indent=2)

    path = write_result(Memory().session_dir, status, summary)
    return {
        "finished": True,
        "status": status,
        "summary": summary,
        "file": str(path),
    }
