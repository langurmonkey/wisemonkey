"""Mail tool: send an email through an authenticated SMTP submission endpoint.

Mail is always delivered server-to-server, so there is no "direct" send from a
laptop that receivers will accept. This tool therefore hands the message to
your mail provider's SMTP submission endpoint (465 implicit TLS, or 587
STARTTLS) with credentials read from an environment variable -- never from
config.yaml.

Configuration, under `agent.mail`:

    mail:
      host: smtp.mailbox.org
      port: 465
      ssl: true                  # false = STARTTLS on 587
      username: you@mailbox.org
      from: you@mailbox.org
      to: [you@mailbox.org]      # allowlist: recipients that need no extra ask
      password_env: WM_SMTP_PASSWORD   # names the variable, never the secret

The allowlist is the security boundary: an address the model chose itself is
only sent after an interactive confirmation that names it.
"""

from __future__ import annotations

import mimetypes
import os
import smtplib
from email.message import EmailMessage
from pathlib import Path

from agent.config import get_config
from agent.output import get_output_or_ipc
from agent.tools import tool
from tools.files import _guard_outside_session

DEFAULT_PASSWORD_ENV = "WM_SMTP_PASSWORD"


def _addresses(value) -> list[str]:
    """Normalise an address, or a list of them, into a list."""
    if not value:
        return []
    if isinstance(value, str):
        parts = value.replace(";", ",").split(",")
    elif isinstance(value, (list, tuple)):
        parts = [str(v) for v in value]
    else:
        parts = [str(value)]
    return [p.strip() for p in parts if p.strip()]


def _confirm_send(
    recipients: list[str],
    subject: str,
    attachments: list[str],
    outside: list[str],
) -> bool:
    """Confirm the send. A recipient outside `agent.mail.to` is called out."""
    if get_config().get("agent.unsafe", False):
        return True

    output = get_output_or_ipc()
    output.newline()
    output.print("📨 [warn]Sending mail requires confirmation[/warn]", indent=2)
    output.print(f"[weak]To[/weak]: [cmd]{', '.join(recipients)}[/cmd]", indent=2)
    output.print(f"[weak]Subject[/weak]: {subject or '(no subject)'}", indent=2)
    if attachments:
        output.print(f"[weak]Attachments[/weak]: {', '.join(attachments)}", indent=2)
    if outside:
        # The model picked this address, the user did not: say so plainly.
        output.print(
            f"[warn]Not in agent.mail.to[/warn]: {', '.join(outside)}",
            indent=2,
        )
    output.newline()

    confirmed = output.ask_confirm("[bold]Send this mail?[/bold]", default=False)

    if confirmed:
        output.ok("Confirmed", indent=2)
    else:
        output.err("Cancelled by user", indent=2)

    return confirmed


def _attach(msg: EmailMessage, path: Path) -> None:
    ctype, encoding = mimetypes.guess_type(str(path))
    if ctype is None:
        ctype = "application/octet-stream"
    maintype, subtype = ctype.split("/", 1)
    msg.add_attachment(
        path.read_bytes(),
        maintype=maintype,
        subtype=subtype,
        filename=path.name,
    )


@tool(
    name="send_mail",
    description=(
        "Send an email through the user's configured SMTP submission "
        "endpoint. Use this when the user asks to be mailed something -- a "
        "report, a summary, a file. Takes 'subject' and 'body' (plain "
        "text). Optional 'to' (an address or comma-separated addresses); "
        "omitting it sends to the addresses in `agent.mail.to`. Optional "
        "'attachments' (a list of file paths). Sending always requires the "
        "user's confirmation, and an address not in `agent.mail.to` is "
        "flagged in that prompt. Attachments outside the session require "
        "confirmation too."
    ),
    parameters={
        "type": "object",
        "properties": {
            "subject": {
                "type": "string",
                "description": "Subject line of the mail.",
            },
            "body": {
                "type": "string",
                "description": "Plain-text body of the mail.",
            },
            "to": {
                "type": "string",
                "description": (
                    "Recipient address, or comma-separated addresses. "
                    "Omit to use the configured `agent.mail.to`."
                ),
            },
            "attachments": {
                "type": "array",
                "items": {"type": "string"},
                "description": "File paths to attach.",
            },
        },
        "required": ["subject", "body"],
    },
)
def send_mail(args):
    """Send one email through the configured SMTP submission endpoint."""
    cfg = get_config()
    host = cfg.get("agent.mail.host")
    if not host:
        return {
            "error": (
                "Mail is not configured: set `agent.mail.host`, "
                "`agent.mail.username`, `agent.mail.from` and "
                "`agent.mail.password_env` in config.yaml."
            )
        }

    port = int(cfg.get("agent.mail.port", 465) or 465)
    use_ssl = bool(cfg.get("agent.mail.ssl", port == 465))
    sender = cfg.get("agent.mail.from") or cfg.get("agent.mail.username")
    username = cfg.get("agent.mail.username") or sender
    if not sender:
        return {
            "error": (
                "Mail is not configured: set `agent.mail.from` (and "
                "`agent.mail.username`) in config.yaml."
            )
        }

    password_env = cfg.get("agent.mail.password_env") or DEFAULT_PASSWORD_ENV
    password = os.environ.get(password_env, "")
    if not password:
        return {
            "error": (
                f"Missing SMTP password: set the environment variable "
                f"`{password_env}` to the account's app password. "
                "mailbox.org and most providers issue one per application "
                "under Security -> Application passwords."
            )
        }

    recipients = _addresses(args.get("to")) or _addresses(cfg.get("agent.mail.to"))
    if not recipients:
        return {
            "error": (
                "No recipient: pass `to`, or set `agent.mail.to` in "
                "config.yaml."
            )
        }

    allowlist = {a.lower() for a in _addresses(cfg.get("agent.mail.to"))}
    outside = [r for r in recipients if r.lower() not in allowlist]

    subject = str(args.get("subject") or "").strip()
    body = str(args.get("body") or "")

    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = ", ".join(recipients)
    msg["Subject"] = subject
    msg.set_content(body)

    attached: list[str] = []
    for raw in args.get("attachments") or []:
        path = Path(os.path.expanduser(str(raw)))
        if not path.is_file():
            return {"error": f"Attachment not found: {raw}"}
        refused = _guard_outside_session("send_mail", "attach", path)
        if refused:
            return refused
        try:
            _attach(msg, path)
        except OSError as exc:
            return {"error": f"Could not read attachment {raw}: {exc}"}
        attached.append(path.name)

    if not _confirm_send(recipients, subject, attached, outside):
        return {
            "user_cancelled": True,
            "error": (
                "The user declined to send this mail. Do not retry: ask "
                "them what to change, or explain why the mail matters."
            ),
        }

    try:
        if use_ssl:
            with smtplib.SMTP_SSL(host, port, timeout=30) as smtp:
                smtp.login(username, password)
                smtp.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=30) as smtp:
                smtp.starttls()
                smtp.login(username, password)
                smtp.send_message(msg)
    except smtplib.SMTPAuthenticationError as exc:
        return {
            "error": (
                f"SMTP authentication failed at {host}:{port}: {exc}. Check "
                f"`agent.mail.username` and `{password_env}` -- providers "
                "want an app password here, not the account password."
            )
        }
    except (smtplib.SMTPException, OSError) as exc:
        return {
            "error": (
                f"Could not send mail via {host}:{port}: {exc}. Outbound "
                "port 25 is usually blocked, so use the submission port "
                "(465 or 587) of your provider."
            )
        }

    return {
        "sent": True,
        "to": recipients,
        "subject": subject,
        "attachments": attached,
    }
