"""Tests for agent/task.py and tools/task.py: the unattended task driver."""

from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

from agent.output import OutputAdapter, set_output
from agent.task import (
    RESULT_FILE,
    UNATTENDED_NOTICE,
    clear_result,
    first_prompt,
    read_result,
    reached_sentinel,
    run_task,
    write_result,
)
from agent.tools import discover_tools, get_registry
from tests.conftest import BaseTest


class _Output:
    """Records what was printed; structurally an OutputAdapter for our needs."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def print(self, text: str, end: str = "\n", indent: int = 0) -> None:
        self.lines.append(text)


class _FakeAgent:
    """Stands in for `Agent` in the driver: one canned outcome per turn."""

    def __init__(self, session_dir, turns: list[dict] | None = None) -> None:
        self.core = SimpleNamespace(
            memory=SimpleNamespace(session_dir=session_dir, session="t::task")
        )
        self.output = _Output()
        self.turns = list(turns or [])
        self.prompts: list[str] = []
        self.headers: list[bool] = []
        self.last_turn_error: str | None = None
        self.last_turn_result = None

    def _run_once_local(self, user_input: str, header: bool = True) -> str:
        self.prompts.append(user_input)
        self.headers.append(header)
        spec = self.turns.pop(0) if self.turns else {"response": "still working"}
        if spec.get("finish"):
            status, summary = spec["finish"]
            write_result(self.core.memory.session_dir, status, summary)
        self.last_turn_error = spec.get("error")
        self.last_turn_result = SimpleNamespace(
            cancelled=spec.get("cancelled", False),
            incomplete=spec.get("incomplete", False),
            incomplete_reason=spec.get("incomplete_reason", ""),
        )
        return str(spec.get("response", ""))


class TestResultFile(BaseTest):
    def test_round_trip(self):
        write_result(self._tmpdir, "done", "all good")
        recorded = read_result(self._tmpdir)
        assert recorded is not None
        assert recorded["status"] == "done"
        assert recorded["summary"] == "all good"
        assert recorded["finished"]

    def test_missing_or_corrupt_file_reads_as_none(self):
        assert read_result(self._tmpdir) is None
        (self._tmpdir / RESULT_FILE).write_text("{not json", encoding="utf-8")
        assert read_result(self._tmpdir) is None

    def test_clear_removes_it_and_is_safe_when_absent(self):
        write_result(self._tmpdir, "done")
        clear_result(self._tmpdir)
        assert read_result(self._tmpdir) is None
        clear_result(self._tmpdir)


class TestSentinel(BaseTest):
    def test_the_whole_last_line_counts(self):
        assert reached_sentinel("Work is finished.\n\nTASK COMPLETED")
        assert reached_sentinel("TASK COMPLETED\n\n")
        # A model that bolds it is still signalling.
        assert reached_sentinel("Done.\n**TASK COMPLETED**")

    def test_a_sentence_containing_it_is_not_a_signal(self):
        assert not reached_sentinel("I will write TASK COMPLETED when finished.")
        assert not reached_sentinel("TASK COMPLETED, and here is more prose.")
        assert not reached_sentinel("")
        assert not reached_sentinel("task completed")


class TestPrompts(BaseTest):
    def test_first_prompt_carries_the_goal_and_the_protocol(self):
        prompt = first_prompt("  refactor the parser  ")
        assert "refactor the parser" in prompt
        assert "save_session_plan" in prompt
        assert "finish_task" in prompt
        assert "TASK COMPLETED" in prompt


class TestDriver(BaseTest):
    def _agent(self, turns):
        return _FakeAgent(self._tmpdir, turns)

    def test_finish_task_done_stops_after_one_turn(self):
        agent = self._agent([{"response": "done", "finish": ("done", "shipped")}])
        outcome = run_task(agent, "do the thing", max_iterations=5)
        assert outcome.status == "done"
        assert outcome.ok
        assert outcome.iterations == 1
        assert outcome.summary == "shipped"

    def test_blocked_stops_but_is_not_success(self):
        agent = self._agent([{"finish": ("blocked", "needs a password")}])
        outcome = run_task(agent, "do the thing")
        assert outcome.status == "blocked"
        assert not outcome.ok
        assert outcome.summary == "needs a password"

    def test_continuation_restates_the_goal_and_skips_the_header(self):
        agent = self._agent([
            {"response": "step 1 done"},
            {"finish": ("done", "ok")},
        ])
        outcome = run_task(agent, "do the thing")
        assert outcome.iterations == 2
        assert agent.headers == [True, False]
        assert "do the thing" in agent.prompts[0]
        assert "Continue the unattended task" in agent.prompts[1]
        assert "do the thing" in agent.prompts[1]
        assert "No plan file exists yet" in agent.prompts[1]

    def test_continuation_names_the_newest_plan(self):
        plans = self._tmpdir / "plans"
        plans.mkdir()
        old = plans / "PLAN_20200101_000000.md"
        old.write_text("---\nstatus: active\n---\nold", encoding="utf-8")
        newest = plans / "PLAN_20260101_000000.md"
        newest.write_text("---\nstatus: active\n---\nnew", encoding="utf-8")

        agent = self._agent([{"response": "step 1 done"}, {"finish": ("done", "ok")}])
        run_task(agent, "do the thing")
        assert str(newest) in agent.prompts[1]

    def test_sentinel_ends_the_task(self):
        agent = self._agent([{"response": "All done.\n\nTASK COMPLETED"}])
        outcome = run_task(agent, "do the thing")
        assert outcome.status == "done"
        assert outcome.iterations == 1

    def test_sentinel_in_prose_does_not(self):
        agent = self._agent([{"response": "I will write TASK COMPLETED later."}])
        outcome = run_task(agent, "do the thing", max_iterations=2)
        assert outcome.status == "max_iterations"
        assert outcome.iterations == 2

    def test_iteration_cap(self):
        agent = self._agent([{"response": "still going"} for _ in range(5)])
        outcome = run_task(agent, "do the thing", max_iterations=3)
        assert outcome.status == "max_iterations"
        assert outcome.iterations == 3

    def test_time_cap_stops_before_the_first_turn(self):
        agent = self._agent([{"response": "x"}])
        outcome = run_task(agent, "do the thing", max_seconds=-1)
        assert outcome.status == "max_seconds"
        assert outcome.iterations == 0
        assert agent.prompts == []

    def test_a_failed_turn_stops_the_run(self):
        agent = self._agent([{"error": "connection refused"}])
        outcome = run_task(agent, "do the thing", max_iterations=5)
        assert outcome.status == "error"
        assert outcome.iterations == 1
        assert "connection refused" in outcome.summary

    def test_a_truncated_stream_stops_the_run(self):
        agent = self._agent([
            {"incomplete": True, "incomplete_reason": "stream_ended"}
        ])
        outcome = run_task(agent, "do the thing", max_iterations=5)
        assert outcome.status == "incomplete"
        assert outcome.summary == "stream_ended"
        assert outcome.iterations == 1

    def test_a_cancelled_turn_stops_the_run(self):
        agent = self._agent([{"cancelled": True}])
        outcome = run_task(agent, "do the thing", max_iterations=5)
        assert outcome.status == "cancelled"
        assert outcome.iterations == 1

    def test_a_stale_result_file_from_an_earlier_run_is_cleared(self):
        write_result(self._tmpdir, "done", "previous run")
        agent = self._agent([{"response": "still going"}])
        outcome = run_task(agent, "do the thing", max_iterations=1)
        assert outcome.status == "max_iterations"


class TestFinishTaskTool(BaseTest):
    def setUp(self):
        super().setUp()
        discover_tools()
        self.handler = get_registry()["finish_task"]["handler"]
        self.output = _Output()
        set_output(cast(OutputAdapter, self.output))
        self.addCleanup(set_output, None)

    def _call(self, args):
        session_dir = self._tmpdir / "session"
        session_dir.mkdir(exist_ok=True)
        fake_memory = SimpleNamespace(session_dir=session_dir)
        with patch.dict(self.handler.__globals__, {"Memory": lambda: fake_memory}):
            result = self.handler(args)
        return session_dir, result

    def test_done_is_recorded_for_the_driver(self):
        session_dir, result = self._call({"status": "done", "summary": "all set"})
        assert result["finished"] is True
        recorded = read_result(session_dir)
        assert recorded is not None
        assert recorded["status"] == "done"
        assert recorded["summary"] == "all set"

    def test_blocked_is_recorded(self):
        session_dir, result = self._call({"status": "BLOCKED", "summary": "stuck"})
        assert result["status"] == "blocked"
        assert (read_result(session_dir) or {}).get("status") == "blocked"

    def test_an_unknown_status_is_an_error_and_writes_nothing(self):
        session_dir, result = self._call({"status": "finished", "summary": "x"})
        assert result["finished"] is False
        assert "error" in result
        assert read_result(session_dir) is None


class _PromptCore:
    """Just enough of `Core` for `_build_system_prompt`."""

    _load_soul_files = lambda self: ""  # type: ignore[assignment]
    _load_context_files = lambda self: ""  # type: ignore[assignment]
    skills = SimpleNamespace(load_all=lambda: "")
    memory = SimpleNamespace(
        get_user_profile_formatted=lambda **kw: "",
        get_chat_history_formatted=lambda **kw: "",
    )

    def __init__(self, unattended: bool):
        self.system_prompt = "base prompt"
        self.unattended = unattended


class TestUnattendedSystemPrompt(BaseTest):
    def _prompt(self, unattended: bool) -> str:
        from agent.core import Core

        prompt = Core._build_system_prompt(
            cast(Core, _PromptCore(unattended))  # a stand-in for self
        )
        assert isinstance(prompt, str)
        return prompt

    def test_the_notice_is_absent_by_default(self):
        assert UNATTENDED_NOTICE not in self._prompt(False)

    def test_the_notice_is_present_when_unattended(self):
        assert UNATTENDED_NOTICE in self._prompt(True)
