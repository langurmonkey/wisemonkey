#!/usr/bin/env python3
"""
Wisemonkey main.

This file contains the main, which parses the CLI arguments and routes the actions to
the proper modules. It also creates the actual agent and runs it.
"""

import argparse
import datetime
import os
import sys
import time
import traceback
from importlib.metadata import metadata
from importlib.metadata import version as get_version
from pathlib import Path

from rich.prompt import Confirm
from xdg_base_dirs import xdg_data_home

from agent.config import MODEL_SECTION, SUBAGENT_SECTION
from agent.console import console, err, newline, ok, print
from agent.utils import contractuser

# Ensure the project root (parent of agent/) is on the path
# This handles both pip-installed and direct execution
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


def build_parser(pkg_name: str, pkg_summary: str, pkg_version: str) -> argparse.ArgumentParser:
    """The CLI surface. Sub-agent flags are hidden, not advertised."""
    parser = argparse.ArgumentParser(
        description=f"{pkg_name} - {pkg_summary}",
    )
    parser.add_argument(
        "session",
        type=str,
        default="default",
        nargs="?",
        help="Name of the session to create or continue",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        metavar="PATH",
        help="Path to the configuration file",
    )
    parser.add_argument(
        "-o",
        "--onboard",
        action="store_true",
        help="Interactively configure the agent",
    )
    parser.add_argument(
        "--edit-config",
        action="store_true",
        help="Open the default configuration file in $EDITOR",
    )
    parser.add_argument(
        "-V",
        "-v",
        "--version",
        action="version",
        version="%(prog)s (" + pkg_version + ")",
    )
    parser.add_argument(
        "-u",
        "--update",
        action="store_true",
        help="Update wmk from upstream and reinstall",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        type=str,
        metavar="TEXT",
        help="Run a single prompt non-interactively, print the answer and exit",
    )
    parser.add_argument(
        "-d",
        "--daemon",
        "--server",
        dest="server",
        action="store_true",
        help=(
            "Run this session's server as a daemon (client/server mode). "
            "Required for heartbeats, which are scheduled inside the daemon"
        ),
    )
    parser.add_argument(
        "--task",
        type=str,
        metavar="GOAL",
        help=(
            "Run an unattended multi-turn task for GOAL: turns follow one "
            "another, each continuing from the session plan, until the model "
            "calls finish_task('done'/'blocked'). Uses the session "
            "'<session>::task' and never attaches to a daemon"
        ),
    )
    parser.add_argument(
        "-ls",
        "--ls",
        action="store_true",
        help="List existing sessions",
    )
    parser.add_argument(
        "-rm",
        "--rm",
        type=str,
        help="Delete a session by name",
    )
    # Sub-agent flags: internal. Hidden rather than removed because there is no
    # capability to withhold -- `-p` already runs a turn unattended -- and a
    # hidden flag is honest where a secret one is not. The guard that matters
    # is the depth limit, enforced below.
    parser.add_argument(
        "--sub",
        action="store_true",
        dest="subagent",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--parent",
        type=str,
        metavar="NAME",
        dest="parent",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--depth",
        type=int,
        metavar="N",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--result-file",
        type=str,
        metavar="PATH",
        dest="result_file",
        help=argparse.SUPPRESS,
    )
    return parser


def _write_subagent_result(args, agent, duration: float) -> None:
    """Hand the one-shot outcome to the parent that spawned this process."""
    if not args.result_file:
        return

    from agent.subagent import result_payload, write_result

    payload = result_payload(
        agent.last_turn_result, session=args.session, duration=duration
    )
    if not write_result(args.result_file, payload):
        err(f"could not write the result file: {args.result_file}")


def can_update() -> bool:
    # Common env vars used by launchers (may vary by uv version)
    installed_markers = ["WISEMONKEY_INSTALLED"]

    return bool(any(k in os.environ for k in installed_markers))


def main():
    """Run the agent interactively or as a one-shot query."""
    try:
        pkg_version = get_version("wisemonkey")
        pkg_name = metadata("wisemonkey")["Name"].capitalize()
        pkg_summary = metadata("wisemonkey")["Summary"]
    except Exception:
        # Fallback for development/uninstalled cases
        from agent import __version__

        pkg_version = __version__
        pkg_name = "Wisemonkey"
        pkg_summary = "Simple and hackable AI agent"

    parser = build_parser(pkg_name, pkg_summary, pkg_version)
    args = parser.parse_args()

    if args.task and args.prompt:
        err("--task supplies its own prompts: --task and -p/--prompt are exclusive")
        sys.exit(2)

    # Resolve the sub-agent role before anything is created: a child over the
    # depth limit should cost nothing to refuse.
    section = MODEL_SECTION
    sub_depth: int | None = None
    if args.result_file and not args.subagent:
        err("--result-file is only meaningful for a sub-agent (--sub)")
        sys.exit(2)
    if args.subagent:
        from agent.config import Config as _Config
        from agent.subagent import DEFAULT_MAX_DEPTH, resolve_depth

        if args.task:
            err("a sub-agent runs one prompt: --sub and --task are exclusive")
            sys.exit(2)
        if not args.prompt:
            err("a sub-agent runs one task: --sub requires -p/--prompt")
            sys.exit(2)
        if args.server:
            err(
                "a sub-agent runs one task, not a daemon: --sub and --server are exclusive"
            )
            sys.exit(2)
        config = _Config()
        config.load(args.config)
        max_depth = int(config.get("model.sub.max_depth", DEFAULT_MAX_DEPTH) or 0)
        sub_depth, problem = resolve_depth(args.depth, max_depth)
        if problem:
            err(problem)
            sys.exit(2)
        section = SUBAGENT_SECTION

    SESSIONS_DIR = xdg_data_home() / "wisemonkey" / "sessions"

    # Check if program runs within the uvx environment
    upd: bool = can_update()

    # Handle --update
    if args.update:
        if not upd:
            print(
                "[accent]--update[/accent] flag not needed when running via [accent-bold]uv[/accent-bold]/[accent-bold]uvx[/accent-bold]."
            )
            return

        from agent.update import UpdatesManager

        UpdatesManager().perform_update()
        return

    # Handle --onboard
    if args.onboard:
        newline()
        console.rule(f"[accent-bold]{pkg_name.upper()}[/accent-bold] ONBOARDING")
        newline()
        # Load configuration
        from agent.core import Core

        core = Core(args.config, args.session, full_startup=False)

        from agent.commands import registry
        from agent.output import RichOutputAdapter

        cool, msg, _, _, _ = registry.run_command(core, "/config", RichOutputAdapter())
        if cool:
            ok(msg)
            newline()
            print(
                "Start the agent with [accent-bold]wmk \\[session-name][/accent-bold]"
            )
        else:
            err(msg)

        return

    # Edit configuration
    if args.edit_config:
        from agent.config import edit_base_config_visual

        edit_base_config_visual()
        return

    # List sessions
    if args.ls:
        from agent.memory import list_sessions
        from agent.utils import pretty_timedelta

        sessions = list_sessions()
        if not sessions:
            print("No sessions found.")
            return

        now = datetime.datetime.now().astimezone()
        print("Sessions:")
        for info in sessions:
            line = f"- [accent-bold]{info['name']}[/accent-bold] - [dim]{contractuser(info['dir'])}[/dim]"
            if info.get("role") == "sub":
                line += f" [dim]\u00b7 sub-agent of {info.get('parent') or '?'}[/dim]"
            accessed = info["accessed"]
            if accessed is not None:
                if accessed.tzinfo is None:
                    accessed = accessed.astimezone()
                # `pretty_timedelta` returns None for a zero delta, so a
                # session touched this very second reads "None ago".
                delta = pretty_timedelta(now - accessed)
                line += f" [time]({delta + ' ago' if delta else 'just now'})[/time]"
            print(line)
        return

    # Delete session
    if args.rm:
        session_dir = os.path.join(SESSIONS_DIR, args.rm)
        if os.path.isdir(session_dir):
            remove = Confirm.ask(
                f"Are you sure you want to [red bold]permanently delete[/red bold] the session [accent-bold]{args.rm}[/accent-bold]?",
                console=console,
            )

            if remove:
                import shutil

                shutil.rmtree(session_dir)
                ok(f"Session deleted: [accent-bold]{args.rm}[/]")
        else:
            err(f"Session does not exist: [accent-bold]{args.rm}[/]")

        return

    # Run as server (client/server mode)
    if args.server:
        from agent.server import main as server_main

        sys.exit(server_main(config_path=args.config, session=args.session))

    # An unattended task gets its own session, so its transcript never lands
    # in the interactive history, and never attaches to a daemon: the
    # unattended rules live in the Core's system prompt, which a daemon's Core
    # would not have.
    task_session = f"{args.session}::task" if args.task else args.session

    # Create agent
    try:
        from agent import Agent

        agent = Agent(
            config_path=args.config,
            session=task_session,
            section=section,
            attach_remote=not args.task,
        )
    except Exception as e:
        err(f"Agent creation failed: {e}")
        traceback.print_exc()
        sys.exit(1)

    if args.subagent:
        # From here on this process *is* a sub-agent: its children inherit the
        # role through the environment, and its session says so permanently.
        from agent import subagent

        assert sub_depth is not None
        subagent.export(sub_depth, args.parent)
        # The depth check would refuse a delegation anyway; a tool the model
        # cannot see is one it will not spend a turn on.
        subagent.strip_delegate_tools()
        subagent.mark_session(agent.core.memory, args.parent, sub_depth)

    # One-shot prompt mode
    if args.prompt:
        started = time.monotonic()
        try:
            agent.run_once(args.prompt)
        except Exception as e:
            print(e)
            traceback.print_exc()
            _write_subagent_result(args, agent, time.monotonic() - started)
            sys.exit(1)
        _write_subagent_result(args, agent, time.monotonic() - started)
        # A one-shot turn can fail without raising (the turn handler prints the
        # error and returns), so the exit code has to be set from the outcome:
        # an unattended run that reported an error is not a successful one.
        if agent.last_turn_error:
            sys.exit(1)
        return

    # Unattended multi-turn task mode
    if args.task:
        if not agent.core.config.get("agent.unsafe", False):
            print(
                "[warn]Unattended: agent.unsafe is false, so a tool that asks for "
                "confirmation will be refused[/warn]"
            )
        print(f"[weak]Task session:[/weak] [path]{task_session}[/path]")
        outcome = agent.run_task(args.task)
        newline()
        line = (
            f"Task {outcome.status} after {outcome.iterations} iteration(s) "
            f"in {outcome.seconds:.1f}s"
        )
        if outcome.summary:
            line += f"\n[dim]{outcome.summary}[/dim]"
        if outcome.ok:
            ok(line)
            return
        err(line)
        sys.exit(1)

    # Interactive mode
    try:
        agent.run_interactive()
    except Exception as e:
        print(e)
        traceback.print_exc()


if __name__ == "__main__":
    main()
