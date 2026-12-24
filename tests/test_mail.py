"""Tests for tools/mail.py: config, recipient allowlist, confirmation, SMTP."""

import os
from email.message import EmailMessage
from typing import cast
from unittest.mock import patch

from tests.conftest import BaseTest
from agent.output import OutputAdapter, set_output
from agent.tools import discover_tools, get_registry


class _RecordingOutput:
    """Output adapter stub that records prompts and answers them."""

    def __init__(self, answer: bool = True):
        self.answer = answer
        self.confirmations: list[str] = []
        self.lines: list[str] = []

    def print(self, *args, **kwargs):
        if args:
            self.lines.append(str(args[0]))

    def err(self, *args, **kwargs):
        pass

    def ok(self, *args, **kwargs):
        pass

    def newline(self, *args, **kwargs):
        pass

    def ask_confirm(self, message, default=False):
        self.confirmations.append(message)
        return self.answer


class _Config:
    """Config stub answering from a flat dict of dotted keys."""

    def __init__(self, values: dict | None = None):
        self.values = values or {}

    def get(self, key, default=None):
        return self.values.get(key, default)


def _base_config(**overrides):
    values = {
        "agent.mail.host": "smtp.mailbox.org",
        "agent.mail.port": 465,
        "agent.mail.ssl": True,
        "agent.mail.username": "me@mailbox.org",
        "agent.mail.from": "me@mailbox.org",
        "agent.mail.to": ["me@mailbox.org"],
        "agent.mail.password_env": "WM_TEST_SMTP",
        "agent.unsafe": False,
    }
    values.update(overrides)
    return _Config(values)


class _FakeSMTP:
    """Context-manager stub standing in for smtplib.SMTP / SMTP_SSL."""

    instances: list["_FakeSMTP"] = []

    def __init__(self, host, port, timeout=None):
        self.host, self.port = host, port
        self.logged_in: tuple | None = None
        self.starttls_called = False
        self.message: EmailMessage | None = None
        _FakeSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def starttls(self):
        self.starttls_called = True

    def login(self, username, password):
        self.logged_in = (username, password)

    def send_message(self, msg):
        self.message = msg


class _MailCase(BaseTest):
    def setUp(self):
        super().setUp()
        _FakeSMTP.instances = []
        discover_tools()
        self.handler = get_registry()["send_mail"]["handler"]
        self.globals = self.handler.__globals__
        self.output = _RecordingOutput()
        set_output(cast(OutputAdapter, self.output))
        self.addCleanup(set_output, None)

    def _send(self, config=None, answer=True, env_password="app-password",
              guard=None, **args):
        output = _RecordingOutput(answer=answer)
        set_output(cast(OutputAdapter, output))
        payload = {"subject": "Hi", "body": "Body text", **args}
        patched = {
            "get_config": lambda: config or _base_config(),
            "_guard_outside_session": guard or (lambda *a, **k: None),
        }
        with patch.dict(self.globals, patched), \
                patch.dict(os.environ, {"WM_TEST_SMTP": env_password}), \
                patch("smtplib.SMTP", _FakeSMTP), \
                patch("smtplib.SMTP_SSL", _FakeSMTP):
            result = self.handler(payload)
        return output, result


class TestMailConfiguration(_MailCase):
    def test_unconfigured_host_is_an_error_not_a_send(self):
        output, result = self._send(config=_Config({}))
        self.assertIn("agent.mail.host", result["error"])
        self.assertEqual(_FakeSMTP.instances, [])
        self.assertEqual(output.confirmations, [])

    def test_missing_password_names_the_variable(self):
        output, result = self._send(env_password="")
        self.assertIn("WM_TEST_SMTP", result["error"])
        self.assertEqual(_FakeSMTP.instances, [])

    def test_no_recipient_at_all_is_an_error(self):
        config = _base_config(**{"agent.mail.to": []})
        output, result = self._send(config=config)
        self.assertIn("No recipient", result["error"])


class TestMailSending(_MailCase):
    def test_sends_through_implicit_tls_and_logs_in(self):
        output, result = self._send()
        self.assertTrue(result["sent"])
        self.assertEqual(result["to"], ["me@mailbox.org"])
        (smtp,) = _FakeSMTP.instances
        self.assertEqual((smtp.host, smtp.port), ("smtp.mailbox.org", 465))
        self.assertEqual(smtp.logged_in, ("me@mailbox.org", "app-password"))
        self.assertIsNotNone(smtp.message)
        assert smtp.message is not None
        self.assertEqual(smtp.message["To"], "me@mailbox.org")
        self.assertFalse(smtp.starttls_called)
        self.assertEqual(len(output.confirmations), 1)

    def test_ssl_false_uses_plain_smtp_with_starttls(self):
        config = _base_config(**{"agent.mail.port": 587, "agent.mail.ssl": False})
        output, result = self._send(config=config)
        self.assertTrue(result["sent"])
        (smtp,) = _FakeSMTP.instances
        self.assertEqual(smtp.port, 587)
        self.assertTrue(smtp.starttls_called)

    def test_a_model_chosen_recipient_is_flagged_in_the_prompt(self):
        output, result = self._send(to="someone@example.com")
        self.assertTrue(result["sent"])
        self.assertTrue(any("Not in agent.mail.to" in line
                            for line in output.lines))
        self.assertIn("someone@example.com", "".join(output.lines))

    def test_decline_sends_nothing_and_tells_the_model_not_to_retry(self):
        output, result = self._send(answer=False)
        self.assertTrue(result["user_cancelled"])
        self.assertIn("Do not retry", result["error"])
        self.assertEqual(_FakeSMTP.instances, [])

    def test_unsafe_skips_the_prompt(self):
        output, result = self._send(config=_base_config(**{"agent.unsafe": True}))
        self.assertTrue(result["sent"])
        self.assertEqual(output.confirmations, [])

    def test_auth_failure_mentions_the_app_password(self):
        class _Rejecting(_FakeSMTP):
            def login(self, username, password):
                import smtplib
                raise smtplib.SMTPAuthenticationError(535, b"bad credentials")

        with patch.dict(self.globals, {"get_config": _base_config}), \
                patch.dict(os.environ, {"WM_TEST_SMTP": "wrong"}), \
                patch("smtplib.SMTP", _Rejecting), \
                patch("smtplib.SMTP_SSL", _Rejecting):
            result = self.handler({"subject": "Hi", "body": "Body"})
        self.assertIn("app password", result["error"])

    def test_missing_attachment_is_an_error(self):
        output, result = self._send(attachments=["/nope/missing.pdf"])
        self.assertIn("Attachment not found", result["error"])
        self.assertEqual(_FakeSMTP.instances, [])

    def test_attachment_is_added_to_the_message(self):
        path = self._write_file("report.txt", "hello")
        output, result = self._send(attachments=[str(path)])
        self.assertTrue(result["sent"])
        self.assertEqual(result["attachments"], ["report.txt"])
        (smtp,) = _FakeSMTP.instances
        self.assertIsNotNone(smtp.message)
        assert smtp.message is not None
        self.assertEqual(len(list(smtp.message.iter_attachments())), 1)

    def test_an_outside_session_attachment_is_refused_on_a_decline(self):
        def guard(tool_name, action, path):
            return {"error": "declined", "user_cancelled": True}

        output, result = self._send(attachments=["/etc/hostname"], guard=guard)
        self.assertTrue(result["user_cancelled"])
        self.assertEqual(_FakeSMTP.instances, [])
