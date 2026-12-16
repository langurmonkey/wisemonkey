"""Tests for agent/update.py and the non-blocking startup update check."""

import os
import unittest
from datetime import datetime, timedelta
from unittest import mock

import agent.startup as startup
from agent.update import UpdatesManager, _git_env


class TestGitEnv(unittest.TestCase):
    def test_sets_no_prompt_defaults(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            env = _git_env()
        self.assertEqual(env["GIT_TERMINAL_PROMPT"], "0")
        self.assertEqual(env["GIT_SSH_COMMAND"], "ssh -o BatchMode=yes")

    def test_an_existing_value_is_kept(self):
        with mock.patch.dict(
            os.environ,
            {"GIT_TERMINAL_PROMPT": "1", "GIT_SSH_COMMAND": "ssh -v"},
            clear=True,
        ):
            env = _git_env()
        self.assertEqual(env["GIT_TERMINAL_PROMPT"], "1")
        self.assertEqual(env["GIT_SSH_COMMAND"], "ssh -v")


class TestIsCheckDue(unittest.TestCase):
    def _manager(self, last) -> UpdatesManager:
        um = UpdatesManager.__new__(UpdatesManager)
        um._data = {}
        if last is not None:
            um._data["last_update_check"] = last.isoformat()
        return um

    def test_no_previous_check_is_due(self):
        self.assertTrue(self._manager(None).is_check_due())

    def test_an_old_check_is_due(self):
        old = datetime.now().astimezone() - timedelta(days=5)
        self.assertTrue(self._manager(old).is_check_due())

    def test_a_recent_check_is_not_due(self):
        recent = datetime.now().astimezone() - timedelta(hours=1)
        self.assertFalse(self._manager(recent).is_check_due())


class TestStartupCheckIsNonBlocking(unittest.TestCase):
    def setUp(self):
        startup._bg_check_started.clear()
        self.addCleanup(startup._bg_check_started.clear)

    def _fake_manager(self, due: bool):
        um = mock.MagicMock()
        um.current_commit.return_value = "abc1234"
        um.get_commit_hash.return_value = "old0000"
        um.get_updates_available.return_value = False
        um.get_last_check.return_value = None
        um.is_check_due.return_value = due
        return um

    def test_returns_cached_values_and_spawns_a_thread_when_due(self):
        um = self._fake_manager(due=True)
        with mock.patch("agent.update.UpdatesManager", return_value=um), \
             mock.patch("agent.startup.threading.Thread") as thread:
            result = startup.check_updates("/repo")
        self.assertEqual(result, (False, "abc1234", None))
        # The full fetch was not run inline; a daemon thread was started.
        um.check_updates.assert_not_called()
        thread.assert_called_once()
        self.assertTrue(thread.call_args.kwargs.get("daemon"))

    def test_no_thread_when_not_due(self):
        um = self._fake_manager(due=False)
        with mock.patch("agent.update.UpdatesManager", return_value=um), \
             mock.patch("agent.startup.threading.Thread") as thread:
            startup.check_updates("/repo")
        thread.assert_not_called()


if __name__ == "__main__":
    unittest.main()
