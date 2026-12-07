"""Tests for agent/subagent.py: depth, session marking, listing and cleanup."""

import json
import os
import unittest
from typing import Any
from unittest import mock

from agent import subagent
from agent.memory import SESSION_METADATA_FILE, session_info
from agent.subagent import (
    DEPTH_ENV,
    PARENT_ENV,
    inherited_depth,
    list_subagent_sessions,
    mark_session,
    prune_subagent_sessions,
    resolve_depth,
    result_payload,
    write_result,
)
from tests.conftest import BaseTest


class TestDepth(unittest.TestCase):
    """The depth guard lives in the child, so a parent cannot talk past it."""

    def test_depth_is_inherited_capped_and_exported(self):
        for explicit, env, max_depth, expected in (
            (1, {}, 2, 1),                    # a user's direct --sub
            (None, {DEPTH_ENV: "1"}, 2, 2),   # spawned by a sub-agent
            (None, {DEPTH_ENV: "7"}, 0, 8),   # 0 turns the limit off
        ):
            with mock.patch.dict(os.environ, env, clear=False):
                assert resolve_depth(explicit, max_depth) == (expected, None)
        with mock.patch.dict(os.environ, {DEPTH_ENV: "garbage"}, clear=False):
            assert inherited_depth() == 0

        for explicit, max_depth, fragment in ((0, 2, "at least 1"),
                                              (3, 2, "depth limit reached")):
            depth, problem = resolve_depth(explicit, max_depth)
            assert depth is None, explicit
            assert problem is not None and fragment in problem, explicit

        with mock.patch.dict(os.environ, {}, clear=True):
            subagent.export(2, "parent")
            assert (os.environ[DEPTH_ENV], os.environ[PARENT_ENV]) == ("2", "parent")


class _Metadata:
    """A directory whose metadata accessors `mark_session` writes through."""

    def __init__(self, path):
        self.path = path

    def _read_metadata(self):
        return {
            key: value.strip()
            for key, _, value in (
                line.partition(":") for line in self.path.read_text().splitlines()
            )
        }

    def _write_metadata(self, metadata):
        self.path.write_text(
            "".join(f"{k}: {v}\n" for k, v in metadata.items()), encoding="utf-8"
        )


class TestSessionHousekeeping(BaseTest):
    def test_marking_listing_and_pruning_spare_the_users_own_sessions(self):
        from agent import memory as memory_mod

        root = self._tmpdir / "sessions"
        root.mkdir()
        saved = memory_mod.SESSIONS_DIR  # capture first: addCleanup reads now
        memory_mod.SESSIONS_DIR = root
        self.addCleanup(setattr, memory_mod, "SESSIONS_DIR", saved)

        mine = root / "mine"
        mine.mkdir()
        (mine / SESSION_METADATA_FILE).write_text("created: 2026-01-05T10:00:00\n")
        for index in range(4):
            child = root / f"mine::task-{index}"
            child.mkdir()
            (child / SESSION_METADATA_FILE).write_text(
                f"role: sub\nparent: mine\ndepth: 1\ncreated: 2026-01-0{index + 1}T10:00:00\n"
            )

        assert session_info(mine)["role"] == "main"
        # Marking merges into the metadata, keeping the timestamps it holds.
        deep = root / "mine::deep"
        deep.mkdir()
        (deep / SESSION_METADATA_FILE).write_text("created: 2026-01-09T10:00:00\n")
        mark_session(_Metadata(deep / SESSION_METADATA_FILE), "mine", 2)
        info = session_info(deep)
        assert (info["role"], info["parent"], info["depth"]) == ("sub", "mine", 2)
        assert info["created"].year == 2026

        # Newest first, so pruning drops the tail.
        listed = list_subagent_sessions("mine")
        assert [s["name"] for s in listed] == [
            "mine::deep", "mine::task-3", "mine::task-2", "mine::task-1", "mine::task-0",
        ]
        assert list_subagent_sessions("someone-else") == []
        assert len(prune_subagent_sessions(1)) == 4
        assert mine.is_dir(), "the user's session was deleted"
        assert prune_subagent_sessions(-1) == ["mine::deep"]
        assert prune_subagent_sessions(10) == []


class TestResultFile(BaseTest):
    def _result(self, **kw) -> Any:
        from agent.core import TurnResult

        return TurnResult(**kw)

    def test_the_payload_names_the_outcome_and_the_file_lands_atomically(self):
        done = result_payload(self._result(response="ok", total_tokens=10, n_tools=2),
                              session="p::t", duration=1.234)
        assert (done["ok"], done["tokens"], done["tools"], done["duration"]) == (
            True, 10, 2, 1.23
        )
        for kwargs in ({"cancelled": True}, {"error": "boom"},
                       {"incomplete": True, "incomplete_reason": "length"}):
            assert result_payload(self._result(**kwargs), session="s", duration=0)[
                "ok"
            ] is False, kwargs

        path = self._tmpdir / "nested" / "result.json"
        assert write_result(path, {"ok": True}) is True
        assert json.loads(path.read_text()) == {"ok": True}
        # No temp file survives, so a polling parent cannot read a partial write.
        assert [p.name for p in path.parent.iterdir()] == ["result.json"]
        blocked = self._write_file("file", "x")
        assert write_result(blocked / "sub" / "result.json", {}) is False


class TestHiddenCliFlags(unittest.TestCase):
    """The flags exist, are usable, and are not advertised."""

    def test_they_parse_and_stay_out_of_the_help_text(self):
        from agent.__main__ import build_parser

        parser = build_parser("Wisemonkey", "test", "0.0.0")
        args = parser.parse_args(
            ["-p", "hi", "p::t", "--sub", "--parent", "p", "--depth", "2",
             "--result-file", "/tmp/r.json"]
        )
        assert (args.subagent, args.parent, args.depth, args.result_file) == (
            True, "p", 2, "/tmp/r.json"
        )
        help_text = parser.format_help()
        for flag in ("--sub", "--parent", "--depth", "--result-file"):
            assert flag not in help_text, flag


class TestDelegation(BaseTest):
    """The brief, the session name, and the tools a child must not have."""

    def test_the_brief_carries_the_task_the_limits_and_the_file_references(self):
        from agent.subagent import compose_brief

        assert compose_brief("Do it") == "Do it"
        brief = compose_brief("Do it", "no y", ["a.py", "src/"])
        assert brief.startswith("Do it")
        assert "no y" in brief and "@a.py @src/" in brief

        # Siblings of the parent, one past the highest task number in use.
        from agent import memory as memory_mod
        from agent.subagent import next_task_session

        root = self._tmpdir / "sessions"
        root.mkdir()
        saved = memory_mod.SESSIONS_DIR
        memory_mod.SESSIONS_DIR = root
        self.addCleanup(setattr, memory_mod, "SESSIONS_DIR", saved)
        assert next_task_session("p") == "p::task-1"
        for name in ("p::task-1", "p::task-7", "other::task-9"):
            (root / name).mkdir()
        assert next_task_session("p") == "p::task-8"

    def test_a_child_cannot_delegate_and_a_deep_one_is_refused(self):
        from unittest import mock

        from agent import subagent
        from agent.config import Config
        from agent.tools import discover_tools, get_registry

        discover_tools()
        self.assertIn("delegate_task", get_registry())
        saved = {n: get_registry()[n] for n in subagent.DELEGATE_TOOLS}
        self.addCleanup(lambda: get_registry().update(saved))
        assert set(subagent.strip_delegate_tools()) == {
            "delegate_task", "delegate_tasks"
        }
        assert "delegate_task" not in get_registry()
        discover_tools()  # a re-discovery must not resurrect them mid-run
        assert "delegate_task" not in get_registry()

        # The depth guard lives in the child, so the parent's tool refuses
        # before spawning anything when the limit is already reached.
        config = Config()
        with mock.patch.object(config, "get", side_effect=lambda k, d=None: (
            1 if k == "model.sub.max_depth" else d
        )), mock.patch.dict("os.environ", {subagent.DEPTH_ENV: "1"}), \
                mock.patch("subprocess.Popen") as popen:
            out = subagent.delegate([{"task": "x"}], parent="p")
        popen.assert_not_called()
        assert out[0]["ok"] is False and "depth limit" in out[0]["error"]
