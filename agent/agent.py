"""The agent loop of Wisemonkey.

The agent orchestrates the 'user-assistant' turns and delegates the actual turn
handling to the core.
"""

import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any, cast

from pubsub import pub
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Prompt

from agent.at_files import expand_at_references
from agent.commands import registry
from agent.completion import SmartPathCompleter
from agent.config import MODEL_SECTION
from agent.console import err, info, newline, print
from agent.core import Core
from agent.emitter import TurnEmitter
from agent.footer import (
    _ACCENT,
    _DIM,
    _LABEL,
    _RESET,
    block_cursor,
    steer_window,
)
from agent.history import PromptHistory
from agent.ipc import (
    ContentPayload,
    Event,
    InjectedPayload,
    InjectWhen,
    LoopbackTransport,
    ProtocolError,
    ReasoningPayload,
    StageKind,
    StagePayload,
    ToolCallPayload,
    ToolResultPayload,
    TransportClosed,
    loopback_pair,
    payload_as,
)
from agent.keys import (
    disable_kitty_keyboard,
    enable_kitty_keyboard,
    ensure_readline,
    install_enter_bindings,
)
from agent.mdstream import MarkdownStreamRenderer
from agent.output import (
    HOOK_BLOCK_KIND,
    HOOK_DECLINED_KIND,
    RichOutputAdapter,
    hook_notice,
    incomplete_message,
    set_output,
)
from agent.palette import PALETTE
from agent.startup import startup_info
from agent.utils import add_command, collapse_none_dicts, format_tool_args, term_width

# Try to import prompt_toolkit for rich input; fall back to plain input.
try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
    from prompt_toolkit.clipboard import InMemoryClipboard
    from prompt_toolkit.completion import NestedCompleter
    from prompt_toolkit.formatted_text import HTML
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.keys import Keys
    from prompt_toolkit.lexers import PygmentsLexer
    from prompt_toolkit.styles import Style
    from pygments.lexers.markup import MarkdownLexer

    _HAS_PROMPT_TOOLKIT = True

except ImportError:
    err("Could not initialize prompt toolkit")
    _HAS_PROMPT_TOOLKIT = False


# Constants
txt_goodbye = "\n[accent-bold]Goodbye![/accent-bold]"
PASTE_THRESHOLD = 1500


class Agent:
    def __init__(self, config_path=None, session="default", section: str | None = None,
                 attach_remote: bool = True):
        self.session = session
        # `model.main` normally, `model.sub` in a sub-agent process.
        self.section = section or MODEL_SECTION
        # The last one-shot turn's outcome, for `--result-file` (agent.subagent).
        self.last_turn_result = None
        self.spinner_prompt = None
        self.spinner_thinking = None
        # Set by `_reasoning_start`; read by `_reasoning_stop` to place the
        # "Done thinking" marker. See there for why.
        # Whether reasoning is currently active. `output.footer_thinking`
        # reads this to show a "💡 Thinking..." indicator on the footer's
        # key-hints row. No "Done thinking" marker: it simply disappears.
        self._reasoning_active = False
        # Whether the streamed reasoning left the cursor mid-line, i.e. the
        # last visible chunk did not end in a newline. Reasoning is printed
        # with ``end=""`` (see `_handle_event`), so a block ending mid-line
        # would make the answer start on the same line and in the same dim
        # grey as the thinking text; `_reasoning_stop` emits the missing
        # newline when this is set.
        self._reasoning_mid_line = False
        # While the sticky footer is armed, stage spinners are drawn in the
        # footer input row rather than as a Rich `Live` display (see _spinner).
        self._footer_spinner: str | None = None
        # Whether the spinner currently on the footer row is one we started.
        # `_spinner()` returns None while the footer owns the row, so
        # `spinner_prompt`/`spinner_thinking` cannot be used to tell whether
        # there is something to clear.
        self._footer_spinner_mine = False
        # Prompt handed back by a slash command's reply (`/retry`, `/edit` in
        # remote mode) for the turn loop to run; see _take_pending_prompt.
        self._client_pending_prompt: str | None = None
        self._last_ctrl_c_time = (
            0  # Timestamp of last Control+C for double-tap detection
        )
        self.output = RichOutputAdapter()
        set_output(self.output)
        self._turn_in_progress = False
        self._md_stream = None
        # Live token accounting for the footer. `_turn_start_mem` is the
        # chat-memory size when the turn began, so the footer can show how
        # much *this turn* added (the delta is the number that climbs while
        # the model streams; the cumulative figure alone does not move).
        # `_live_chars` accumulates streamed response text and is converted
        # with the chars/token estimate -- exact per-chunk tiktoken counts
        # would cost more than they are worth for a progress readout. The
        # real number replaces the estimate at turn end.
        self._turn_start_mem = 0
        self._live_chars = 0
        # (timestamp, chars) samples of streamed text, pruned to RATE_WINDOW.
        # This is what makes the live rate a *current* speed rather than the
        # turn average, which only exists once the turn is over.
        self._rate_samples: deque[tuple[float, int]] = deque()
        self._last_footer_tick = 0.0
        self._prompt_reported = False
        # Whether we pushed the kitty keyboard protocol in _create_prompt_session
        # and still owe the terminal a pop. See agent/keys.py.
        self._kitty_enabled = False
        # Number of LLM rounds already requested this turn. `Core.run_turn`
        # loops back to the model once per tool batch, and each pass fires
        # STAGE.START again, so this is what tells "processing the user's
        # prompt" (round 1) apart from "waiting for the model after tools".
        self._prompt_rounds = 0
        # Set when a tool is announced, cleared when content is first streamed
        # afterwards: it is what draws the rule that separates the answer from
        # the tool log (see content_callback).
        self._answer_rule_pending = False

        # Unsolicited notices from the daemon (heartbeat results), queued by the
        # reader thread and printed between prompts.
        self._notices: list[tuple[str, str]] = []
        # Set by a failed one-shot turn. `-p` prints the error and carries on,
        # which used to mean a failed unattended run (a heartbeat) exited 0.
        self.last_turn_error: str | None = None

        # Client/server phase 3: if a daemon server is already running for
        # this session, attach to it and run as a thin remote client. If not,
        # fall back to the local mode (Core in-process, loopback emitter).
        self.remote = None
        try:
            if not attach_remote:
                # An unattended task drives its own turns in-process: the
                # daemon owns a Core we could not put in unattended mode.
                raise RuntimeError("remote attach disabled")
            from agent.client import ServerConnection

            conn = ServerConnection.connect(
                session, spawn=False, config_path=config_path
            )
            conn.attach(client="cli")
            self.remote: ServerConnection | None = conn
        except Exception:
            self.remote = None

        if self.remote is not None:
            # Remote mode: the server owns the real Core. The client still
            # needs a config and a session-scoped Memory for purely local UI
            # concerns (prompt session, completions, paste files, history).
            from types import SimpleNamespace

            from agent.config import Config as _Config
            from agent.memory import Memory as _Memory

            cfg = _Config()
            cfg.load(config_path)
            self.core = cast(
                Core, SimpleNamespace(config=cfg, memory=_Memory(session=session))
            )
            self.emitter = cast(TurnEmitter, None)
            self._event_peer = cast(LoopbackTransport, None)
            self._event_thread = None
            self._events_running = False
            return

        self.core = Core(config_path, session, section=self.section)
        # Event emitter (phase 1 of the client/server split): core callbacks
        # are translated into IPC events on a loopback transport and dispatched
        # by an event pump running on a background thread.
        transport, peer = loopback_pair()
        self.emitter = TurnEmitter(transport=transport)
        self._event_peer = peer
        self._event_thread = None
        self._events_running = False
        pub.subscribe(self._create_prompt_session, "prompt-update")

    # ── event handling (IPC phase 1) ────────────────────────────────────────

    def start_events(self) -> None:
        """Start the event pump that renders IPC events from the emitter."""
        if self._event_thread is not None:
            return
        self._events_running = True
        self._event_thread = threading.Thread(
            target=self._event_loop, name="wisemonkey-events", daemon=True
        )
        self._event_thread.start()

    def stop_events(self, timeout: float = 2.0) -> None:
        """Stop the event pump and close the loopback transport."""
        self._events_running = False
        transport = self.emitter.transport
        if transport is not None:
            try:
                transport.close()
            except Exception:
                pass
        if self._event_thread is not None:
            self._event_thread.join(timeout=timeout)
            self._event_thread = None

    def _event_loop(self) -> None:
        """Drain events from the loopback peer until stopped.

        This runs on a dedicated thread; every UI mutation is funnelled back
        onto the main thread via ``call_soon_threadsafe``-style helpers.
        """
        peer = self._event_peer
        while self._events_running:
            try:
                message = peer.recv(timeout=0.1)
            except Exception:
                break
            if message is None:
                continue
            try:
                self._handle_event(message)
            except Exception:
                # A rendering error must never take down the event pump.
                pass

    def _handle_event(self, message) -> None:
        """Dispatch a single protocol event to the UI."""
        if message.name == Event.STAGE:
            payload = payload_as(StagePayload, message)
            if payload.name == "prompt":
                if payload.stage == StageKind.START:
                    self._prompt_start()
                elif payload.stage == StageKind.STOP:
                    self._prompt_stop()

        elif message.name == Event.REASONING:
            payload = payload_as(ReasoningPayload, message)
            if payload.stage == StageKind.START:
                self._reasoning_start(payload.visible)
            elif payload.stage == StageKind.PROCESS:
                if payload.text and payload.visible:
                    # The model's own reasoning: the dimmest readable grey, so
                    # it never competes with the answer or with `[weak]`
                    # annotations.
                    print(f"[thinking]{escape(payload.text)}[/]", end="")
                    # Remember whether the cursor is left mid-line so the
                    # block can be closed with a newline at STOP.
                    self._reasoning_mid_line = not payload.text.endswith("\n")
            elif payload.stage == StageKind.STOP:
                self._reasoning_stop()

        elif message.name == Event.CONTENT:
            self.content_callback(payload_as(ContentPayload, message).text)

        elif message.name == Event.TOOL_CALL:
            payload = payload_as(ToolCallPayload, message)
            self.tool_callback(payload.name, payload.arguments)

        elif message.name == Event.TOOL_RESULT:
            payload = payload_as(ToolResultPayload, message)
            self.tool_result_callback(
                payload.id,
                payload.name,
                payload.content,
                payload.is_error,
                payload.duration,
                kind=payload.kind,
                hook=payload.hook,
            )

        elif message.name == Event.INJECTED:
            payload = payload_as(InjectedPayload, message)
            self._handle_injected(payload.text, payload.when)
        elif message.name == Event.CANCELLED:
            print("[warn]⏹  Turn cancelled by user  ⏹[/warn]")

        # TURN_START / TURN_END / STATUS are consumed by the turn runner
        # (run_interactive), which reads the TurnResult directly in phase 1.

    # ── stage handlers (extracted from the old callbacks) ───────────────────

    def _spinner(self, text: str):
        """Start a status spinner on the active output adapter, if supported.

        A Rich ``Status`` is a ``Live`` display, and ``Live`` wraps
        ``sys.stdout`` in a ``FileProxy`` for its whole lifetime. While the
        footer is armed that proxy is in the way: the footer's
        cursor-addressing escapes would be *decoded and printed as literal
        text* by the proxy instead of being interpreted by the terminal.

        So while the sticky footer owns the bottom rows, the label is handed
        to :meth:`OutputAdapter.footer_spinner` instead, and the footer
        animates it on the right of its key-hints row. No ``Live`` is started
        at all.
        """
        if self.output.footer_active():
            self._footer_spinner = text
            self._footer_spinner_mine = True
            self.output.footer_spinner(text)
            return None
        console = getattr(self.output, "_console", None)
        return console.status(text) if console else None

    def _spinner_clear(self) -> None:
        """Clear the footer-borne spinner, if we are the one showing it.

        A real Rich spinner is left alone: those are stopped by their own
        ``spinner_*`` handle, not here. Spinners belonging to a later stage
        (a tool, say) are also left alone, since only their owner may clear
        them.
        """
        if self._footer_spinner_mine:
            self._footer_spinner = None
            self._footer_spinner_mine = False
            self.output.footer_spinner("")
            self._footer_refresh()

    def _prompt_start(self) -> None:
        # The prompt stage fires once per LLM round: once for the user's
        # prompt, then again after every tool batch. Only the first is the
        # user's prompt; the rest are the model working on tool results,
        # which needs no spinner — and repeating "Processing prompt..."
        # there was actively misleading.
        first = self._prompt_rounds == 0
        self._prompt_rounds += 1
        if not first:
            return
        self.spinner_prompt = self._spinner("⏳ Processing prompt...")
        if self.spinner_prompt:
            self.spinner_prompt.start()

    def _prompt_stop(self) -> None:
        if self.spinner_prompt:
            self.spinner_prompt.stop()
            self.spinner_prompt = None
        self._spinner_clear()
        # The prompt stage fires once per LLM round (each tool round
        # re-enters the LLM). No completion marker — the footer carries the
        # model name and the response itself signals that the turn started.
        # Printing "✓ Prompt processed" on a full screen overwrites the last
        # line of the prompt text, which is why it was removed.

    def _reasoning_start(self, visible: bool) -> None:
        """Mark reasoning as active; the footer shows it on the key-hints row.

        The thinking status is shown on the footer's bottom row rather than
        as a chat-output marker, so the response area stays clean. The
        *visible* flag is accepted for API compatibility but no longer
        affects rendering — both modes use the same footer indicator.
        """
        self._reasoning_active = True
        # A fresh block starts at a line boundary; clear any mid-line state a
        # previous block (e.g. one cancelled before its STOP) left behind.
        self._reasoning_mid_line = False
        self.output.footer_thinking(True)

    def _reasoning_stop(self) -> None:
        """Clear the thinking status; the footer indicator disappears.

        Reasoning is streamed mid-line (``print(..., end="")``), so a block
        that ends without a trailing newline would leave the answer starting
        on the same line — and in the same dim grey — as the thinking text.
        Emit the missing newline so the two never share a line.
        """
        if self._reasoning_mid_line:
            newline()
            self._reasoning_mid_line = False
        self._reasoning_active = False
        self.output.footer_thinking(False)

    def content_callback(self, content: str = ""):
        """Called when new chunks arrive in streaming mode."""
        if content:
            # getattr: harnesses build an Agent without running __init__.
            if getattr(self, "_answer_rule_pending", False):
                self._answer_rule_pending = False
                self._draw_answer_rule()
            self._live_chars += len(content)
            self._rate_note(len(content))
            self._footer_live_tick()
        if self._md_stream is not None:
            # Live streaming markdown rendering: complete lines are rendered
            # incrementally with theme styles; the trailing partial line is
            # held back until complete.
            self._md_stream.feed(content)
            return
        print(escape(content), end="")

    def _md_stream_start(self) -> None:
        """Start live markdown rendering if enabled by config."""
        # New turn: reset per-turn UI state.
        self._prompt_reported = False
        self._prompt_rounds = 0
        self._answer_rule_pending = False
        if self.core is None or not self.core.config.get("agent.markdown_stream", True):
            return
        console = getattr(self.output, "_console", None)
        if console is not None:
            self._md_stream = MarkdownStreamRenderer(console)

    def _md_stream_stop(self) -> None:
        """Finish live markdown rendering."""
        if self._md_stream is not None:
            self._md_stream.flush()
            self._md_stream = None

    def _flush_md_stream(self) -> None:
        """Emit any held-back partial line before non-content output.

        Narration between tool calls usually has no trailing newline, so
        the streaming renderer holds it back. Tool lines must not appear
        above it — flush first so interleaving stays in order.
        """
        if self._md_stream is not None:
            self._md_stream.flush()

    def _draw_answer_rule(self) -> None:
        """Separate the answer from the tool log above it.

        The model's final message cannot be recognised *before* it streams
        (finality is "the round ended without tool calls"), so this marks the
        closest observable thing: the model speaking again after a tool ran.
        A turn that narrates between tool batches therefore gets a rule per
        batch, which is the same sentence boundary a reader would draw.
        """
        self._flush_md_stream()
        newline()
        self.output.rule(style="rule")
        newline()

    def tool_callback(self, tool_name: str, tool_args):
        self._flush_md_stream()
        newline()
        args_str = format_tool_args(tool_args)
        if args_str:
            info(
                f"🛠️ [tool]{tool_name}[/tool]  [weak]{escape(args_str)}[/weak]"
            )
        else:
            info(f"🛠️ [tool]{tool_name}[/tool]")
        # Whatever the model streams next comes after tool output, so it earns
        # the separating rule.
        self._answer_rule_pending = True

    def tool_result_callback(
        self, tool_id, tool_name, content, is_error, duration, kind="", hook=""
    ):
        """Called after a tool finishes (event: TOOL_RESULT).

        A successful tool that finished fast prints nothing: its activation
        line is already on screen, and a "finished in 0.0s" line under every
        single call turns a fifteen-tool turn into fifteen lines of noise.
        Errors are always reported, and a tool slow enough to have made you
        wait gets its duration so it can be spotted as the culprit.

        An external hook that stopped the call (``kind``) is neither of those:
        it gets a framed notice naming the guard, because the same text on a
        plain error line read as the agent reporting a failure of its own.
        """
        if kind in (HOOK_BLOCK_KIND, HOOK_DECLINED_KIND):
            self._flush_md_stream()
            newline()
            self.output.print_rich(hook_notice(kind, hook, tool_name, content))
            return
        if is_error:
            self.output.err(
                f"Tool {tool_name} failed ({duration:.1f}s): {content}")
            return
        if duration >= self._tool_slow_threshold():
            self.output.ok(f"Tool {tool_name} finished in {duration:.1f}s")

    def _tool_slow_threshold(self) -> float:
        """Seconds after which a successful tool earns a result line.

        Set ``agent.tool_slow_threshold`` to 0 to always print, or to a large
        value to never print anything but errors.
        """
        value = self.core.config.get("agent.tool_slow_threshold", 1.0)
        try:
            threshold = float(value)
        except (TypeError, ValueError):
            return 1.0
        return max(0.0, threshold)

    @staticmethod
    def _fmt_k(n: int) -> str:
        """823 -> '823', 12400 -> '12.4k'. Footer/statusline token counts."""
        return f"{n / 1000:.1f}k" if n >= 10000 else str(n)

    def _turn_cost(self, prompt_tokens: int, completion_tokens: int) -> str:
        """Cost string for the turn, or '' when it cannot be known.

        Token prices are provider- and model-specific and change without
        notice, so they are never hard-coded: the figure is shown only when
        the user configured `model.main.pricing` (per million tokens, in
        currency units)::

            model:
              pricing:
                input: 3.0
                output: 15.0

        A made-up price would be worse than no price.
        """
        pricing = self.core.config.get(f"{MODEL_SECTION}.pricing", None)
        if not pricing or not prompt_tokens:
            return ""
        try:
            in_price = float(pricing.get("input", 0) or 0)
            out_price = float(pricing.get("output", 0) or 0)
        except (AttributeError, TypeError, ValueError):
            return ""
        if in_price <= 0 and out_price <= 0:
            return ""
        cost = (prompt_tokens * in_price + completion_tokens * out_price) / 1e6
        return f"${cost:.4f}"

    # Below this many seconds of measured streaming the tok/s figure says more
    # about the chunk size than about the model: a response that arrived in one
    # chunk has a "generation time" of one network round trip. Omit it rather
    # than print a number that is off by orders of magnitude.
    MIN_RATE_WINDOW = 0.05

    def _tok_per_sec(self, total_tokens, total_gen_time) -> str:
        """Decode rate for the turn, or "" when it cannot be measured.

        ``total_gen_time`` is first-chunk-to-last-chunk time summed over the
        turn's rounds (core._send_to_llm), so prompt building, time-to-first-
        token and tool execution are already excluded from the denominator.
        """
        if total_tokens <= 0 or total_gen_time < self.MIN_RATE_WINDOW:
            return ""
        return f"  {total_tokens / total_gen_time:.0f} tok/s"

    def _statusline_width(self) -> int:
        """Usable width for the status line's title.

        A ``Rule`` puts a space either side of its title, so the title has
        ``width - 2`` columns. Rich truncates an over-long title with an
        ellipsis, which is how the memory figure used to be cut off mid-number;
        the caller picks a terse enough variant instead.
        """
        console = getattr(self.output, "_console", None)
        width = getattr(console, "width", 80) or 80
        return max(20, width - 2)

    def _statusline(self, total_tokens, ntools, total_gen_time, prompt_tokens=0):
        if self.remote is not None:
            length, max, rate = self.remote.memory_stats()
        else:
            length, max, rate = self.core.memory.get_chat_stats()
        # The delta is what this turn added to chat memory. It is the
        # number the user watches climb; without it the cumulative figure
        # looks identical whether the turn was trivial or enormous.
        delta = length - self._turn_start_mem
        delta_s = f"  Δ+{self._fmt_k(delta)}" if delta > 0 else ""
        cost = self._turn_cost(prompt_tokens, total_tokens)
        cost_s = f"  {cost}" if cost else ""
        prompt_s = f"  p:{self._fmt_k(prompt_tokens)}" if prompt_tokens else ""
        rate_s = self._tok_per_sec(total_tokens, total_gen_time)
        # Segments in display order, tagged with how much they are worth.
        # A title wider than the terminal is truncated by Rich with an
        # ellipsis, which used to cut the memory figure mid-number; instead
        # the least valuable segments are dropped until it fits. Time and
        # token count are the floor and are never dropped.
        segments: list[tuple[int, str]] = [
            (99, f" {total_gen_time:.1f}s"),
            (95, f" | {total_tokens} tokens"),
            (40, rate_s),
            (30, prompt_s),
            (50, delta_s),
            (55, f" | {ntools} tools{cost_s}"),
            (20, f" | Mem: {length}/{max}"),
            (15, " tks"),
            (10, f" ({rate:.2f}%)"),
        ]
        budget = self._statusline_width()
        kept = list(segments)
        while len("".join(text for _, text in kept)) > budget:
            cheapest = min(kept, key=lambda seg: seg[0])
            if cheapest[0] >= 95:
                break
            kept.remove(cheapest)
        title = "".join(text for _, text in kept)
        self.output.rule(title=title, style="status")
        # Refresh the sticky footer with the final memory stats.
        self._footer_refresh()

    def _warn_incomplete(self, result) -> None:
        """Say so when the answer is a fragment rather than a whole one.

        Two shapes reach here and they need different words: the provider
        stopped at the output-token limit (the stream was well formed, the
        answer is simply cut), or the stream ended with no terminal marker at
        all -- a connection cut at a chunk boundary, which raises nothing and
        so used to be shown and stored as if it were a finished answer. The
        stored exchange is flagged (``incomplete``) by the core either way.
        """
        if not getattr(result, "incomplete", False):
            return
        self.output.print(
            f"  [warn]{incomplete_message(getattr(result, 'incomplete_reason', ''))}[/warn]"
        )

    #: Seconds of streaming the live rate is averaged over. Long enough to
    #: ride out chunk-size jitter, short enough to feel "current".
    RATE_WINDOW = 5.0
    #: Below this much measured streaming a rate is not meaningful: a response
    #: that arrived in one chunk has a "span" of one round trip, and dividing
    #: by it reports a speed the model never produced.
    RATE_MIN_SPAN = 0.5

    def _rate_samples_deque(self) -> deque[tuple[float, int]]:
        """The rate window, created lazily.

        ``getattr`` because harnesses build an Agent without running
        ``__init__`` (tests/test_agent_stages.py does exactly that).
        """
        win = getattr(self, "_rate_samples", None)
        if win is None:
            win = self._rate_samples = deque()
        return win

    def _rate_note(self, chars: int) -> None:
        """Record that ``chars`` more characters were just streamed."""
        if chars <= 0:
            return
        win = self._rate_samples_deque()
        now = time.monotonic()
        win.append((now, chars))
        self._rate_prune(win, now)

    @classmethod
    def _rate_prune(cls, win: deque[tuple[float, int]], now: float) -> None:
        cutoff = now - cls.RATE_WINDOW
        while win and win[0][0] < cutoff:
            win.popleft()

    def _live_rate(self) -> float | None:
        """Current decode rate in tokens/s, or None when not measurable.

        Averaged over the last ``RATE_WINDOW`` seconds of streaming, using the
        same chars/4 estimate as the live token delta (exact per-chunk tiktoken
        counts would cost more than a progress readout is worth; the exact
        figure replaces it in the turn-end status line).

        The span runs to *now*, not to the newest chunk, so the number decays
        while the model is silent — during a tool call it fades towards zero
        instead of freezing at the speed of the answer that caused the call.
        The window empties on its own after RATE_WINDOW seconds of silence,
        which is when the segment disappears.
        """
        win = self._rate_samples_deque()
        if not win:
            return None
        now = time.monotonic()
        self._rate_prune(win, now)
        if not win:
            return None
        span = now - win[0][0]
        if span < self.RATE_MIN_SPAN:
            return None
        chars = sum(c for _, c in win)
        return (chars / 4) / span

    def _footer_status(self) -> str:
        """Build the sticky footer status line (model, session, memory).

        The line is always the same during a turn: the steering input has
        its own row, below this one (see :meth:`_footer_input`).
        """
        model = self.core.config.get(f"{MODEL_SECTION}.name")
        session = self.core.memory.session
        if self.remote is not None:
            used, limit, rate = self.remote.memory_stats()
        else:
            used, limit, rate = self.core.memory.get_chat_stats()
        line = (
            f" {_ACCENT}⇒{_RESET} {_LABEL}{model}{_RESET}  {_DIM}|{_RESET}  "
            f"{_LABEL}session:{_RESET} {_ACCENT}{session}{_RESET}  {_DIM}|{_RESET}  "
            f"{_LABEL}Mem:{_RESET} {used}/{limit} tks ({rate:.1f}%)"
        )
        # Live delta while the turn is running: what this turn has added so
        # far, estimated from the streamed text. The exact figure arrives
        # with the turn-end status line; this one exists so the number moves
        # *while* the model streams, which is the point of a live counter.
        if self._turn_in_progress:
            est = max(0, used - self._turn_start_mem) + self._live_chars // 4
            if est:
                line += f"  {_DIM}Δ+{_RESET}{self._fmt_k(est)}"
            # Current speed, after the delta: both are per-turn live figures,
            # and the row already ends there. `~` because it is the chars/4
            # estimate over a sliding window, not the provider's count.
            rate = self._live_rate()
            if rate is not None:
                line += f"  {_DIM}~{_RESET}{rate:.0f}{_DIM} tok/s{_RESET}"
        return line

    def _footer_input(self) -> str:
        """Build the steering input row shown under the status line.

        The row is an input field, so it always carries a prompt marker
        while a turn is running: an empty row gives no hint that typing
        there does anything, which is the one thing it has to convey. The
        block cursor is drawn at the caret's actual position while the
        reader is capturing keystrokes (``steer_active``) -- the terminal's
        own cursor cannot be used for it, because that one has to stay where
        the streamed answer is being written.

        The caret is painted *over* the character it points at rather than
        spliced in beside it (see :func:`block_cursor`), so moving it leaves
        the line exactly where it was. Inserting a cell shifted everything
        after the caret one column to the right on every arrow key.

        Priority for the text itself: what is being typed, then the oldest
        queued follow-up. The footer's own spinner animation lives on the
        key-hints row (see :meth:`Footer.set_spinner`), never on this one, so
        a partially typed line is never overwritten by an animation frame.
        """
        if not self._turn_in_progress:
            return ""
        # The focus can be on a question the agent asked (see
        # `OutputAdapter.steer_focus`): the row then shows *that* field, since
        # the caret can only honestly be in one place. getattr: harnesses build
        # a minimal output stub that predates the question focus.
        if getattr(self.output, "steer_focus", lambda: "line")() == "ask":
            return self._footer_question_input()
        line = self.output.steer_line()
        queued = self.output.steer_pending()
        # The caret is a promise: it says a keystroke now would land here. It
        # is dropped while the reader is paused (an ``ask_*`` question, an
        # editor owning the tty), because then nothing would happen.
        caret_visible = self.output.steer_active()
        # Priority: what is being typed, then the queued follow-up, then the
        # bare input marker. A queued line outranks the caret, because an
        # empty field would hide the text that is about to be delivered.
        if line or (caret_visible and not queued):
            # `steer_window` reserves the caret's own column, so the text it
            # returns plus the caret never exceeds the budget and the row
            # cannot wrap. Four columns go to the marker and the margins.
            text, caret = steer_window(
                line, self.output.steer_caret(), max(20, term_width() - 4)
            )
            if not caret_visible:
                return f" {_ACCENT}❯{_RESET} {_LABEL}{text}{_RESET}"
            under = text[caret:]
            return (
                f" {_ACCENT}❯{_RESET} {_LABEL}{text[:caret]}{_RESET}"
                f"{block_cursor(under[:1])}{_LABEL}{under[1:]}{_RESET}"
            )
        if queued:
            # A submitted line is handed to the running turn at its next tool
            # seam; if the turn ends before another tool call, the main loop
            # runs it as an ordinary next prompt.
            return (
                f" {_ACCENT}↳{_RESET} {_LABEL}queued: {queued}{_RESET}"
                f"  {_DIM}(next tool result){_RESET}"
            )
        if not caret_visible:
            # Nothing typed, nothing queued, and steering is off (or paused):
            # the row has nothing to advertise, so leave it blank rather than
            # inviting keystrokes into a buffer nobody is reading.
            return ""
        # Nothing typed yet: the marker and the caret *are* the message.
        return f" {_ACCENT}❯{_RESET} {block_cursor()}"

    def _footer_question_input(self) -> str:
        """The input row while the focus is on a question the agent asked.

        Everything the user had typed is still in the steering line; this row
        is borrowed for as long as Tab has moved the keyboard onto the
        question, because one row and one caret cannot honestly represent two
        fields. Tab (or Escape) gives it back.
        """
        text, caret = self.output.steer_answer()
        text, caret = steer_window(text, caret, max(20, term_width() - 4))
        under = text[caret:]
        return (
            f" {_ACCENT}❓{_RESET} {_LABEL}{text[:caret]}{_RESET}"
            f"{block_cursor(under[:1])}{_LABEL}{under[1:]}{_RESET}"
        )

    # ── mid-turn steering ───────────────────────────────────────────────────

    def _steer_submit(self, line: str) -> None:
        """A line was submitted into the footer (reader thread).

        The line itself already sits in the adapter's FIFO. In remote mode the
        running turn lives in the daemon, so the line is forwarded to it here
        and the local copy is kept until the server confirms delivery with an
        ``injected`` event (see :meth:`_handle_injected`). In local mode the
        turn's injection seam drains the FIFO directly, so there is nothing to
        do but redraw the footer.
        """
        if self.remote is not None and self._turn_in_progress:
            try:
                self.remote.inject(line, when=InjectWhen.AFTER_TOOL)
            except (TransportClosed, ProtocolError) as e:
                # The daemon is gone or refused the line; it stays queued
                # locally and runs as an ordinary next prompt.
                self.output.steer_ack(line)
                self.output.err(f"Could not steer this turn: {e}")
        self._footer_refresh()

    def _steer_refresh(self) -> None:
        """Redraw the footer when the steering line or caret moves (reader)."""
        if self._turn_in_progress:
            self._footer_refresh()

    def _steer_start(self) -> None:
        """Arm mid-turn steering for the duration of a turn."""
        if not self.core.config.get("agent.steer_midturn", True):
            return
        self.output.steer_start(self._steer_submit, self._steer_refresh)

    def _handle_injected(self, text: str, when: str = "") -> None:
        """The server delivered a submitted line mid-turn: confirm it.

        The local copy is dropped here and nowhere else, so a line is echoed
        on stdout exactly once, at the moment the model actually receives it.
        """
        self.output.steer_ack(text)
        self._announce_steered(text, when=when or "mid-turn")
        self._footer_refresh()

    def _steer_inject(self) -> list[str]:
        """Injection seam for a local turn: hand queued lines to the model.

        Called by ``Core.run_turn`` at every tool-loop seam, so a line
        submitted while a tool is running reaches the model on the *next*
        request instead of waiting for the whole turn to end.

        The lines are announced as they leave the queue, so the
        `↳ queued: <text>` row in the footer has its visible counterpart at
        the moment of delivery rather than minutes later.
        """
        lines = self.output.steer_take_all()
        for line in lines:
            self._announce_steered(line, when="mid-turn")
        # The queue is empty now, so the `↳ queued: <text>` row is stale and
        # has to be redrawn away. The remote path does this in
        # _handle_injected; doing it here as well is what keeps local mode
        # from leaving "queued: ..." on screen after the line was delivered
        # (and printed in blue on stdout). Redrawing when nothing was drained
        # is harmless -- the row is rebuilt from the current state, which is
        # the input marker and cursor (or nothing, while steering is off).
        self._footer_refresh()
        return lines

    def _take_pending_prompt(self) -> str | None:
        """Take a prompt a slash command asked to run (`/retry`, `/edit`).

        The frontend owns the turn loop, so a command cannot start a turn
        itself: it stores the text on the core and returns, and the loop picks
        it up here. Reading it clears it, so a request can never be run twice
        nor leak into the next prompt.

        Two slots, because the text is produced in two places: locally the
        command sets it on the core, while in remote mode the daemon owns the
        core and hands the text back in the command's reply, so the client
        stashes it in ``_client_pending_prompt``.
        """
        prompt = getattr(self, "_client_pending_prompt", None)
        self._client_pending_prompt = None
        if not prompt:
            prompt = getattr(self.core, "pending_prompt", None)
            if prompt:
                self.core.pending_prompt = None
        if not prompt:
            return None
        return str(prompt)

    def _steer_requeue(self) -> str:
        """Carry steering lines the finished turn never consumed to the prompt.

        A line typed during a turn is *steering* only while the turn is still
        on its way to another model call: it is injected at the next tool-loop
        seam. If the model answers without calling another tool, the line
        arrives after the answer it meant to redirect -- and feeding it
        straight back in, as the main loop used to, silently started a new
        turn from text the user typed as a mid-sentence remark and never had
        the chance to review.

        So the leftovers are pasted into the prompt as its default text
        instead: editable, submittable, or discarded with Ctrl+U. Returns that
        text, which is ``""`` when nothing was queued (the ordinary case).
        """
        lines = self.output.steer_take_all()
        if not lines:
            return ""
        self.output.newline()
        plural = "line" if len(lines) == 1 else "lines"
        # No square brackets in the text: `OutputAdapter.print` renders Rich
        # markup, and a bracketed phrase it does not recognise as a tag is
        # dropped *silently* -- the note would be invisible.
        self.output.print(
            f"[weak]steering: the turn ended before using {len(lines)} queued "
            f"{plural} — pasted into the prompt, edit or clear with Ctrl+U[/weak]"
        )
        # One queue entry per submitted line, so the author's line breaks are
        # the honest join: Enter still submits, a modified Enter adds a line.
        return "\n".join(lines)

    def _announce_steered(self, line: str, when: str = "mid-turn") -> None:
        """Echo a steering line as it enters the turn path.

        Called the moment the line leaves the queue, so the `↳ queued:
        <text>` row in the footer always has a visible counterpart on
        stdout once the line is really fed to the turn.
        """
        remaining = self.output.steer_pending()
        label = f"steered {when.replace('_', ' ')}"
        if remaining:
            label += ", 1 more queued"
        self.output.newline()
        # The bracketed label is escaped: `[steered ...]` is not a theme tag,
        # and Rich drops an unknown tag -- and the text inside it -- silently.
        self.output.print(
            f"[user]↳ {escape(line)}[/user]  [weak][{escape(label)}][/weak]"
        )

    def _footer_refresh(self) -> None:
        """Redraw the footer (status line + steering input row)."""
        self.output.footer_update(self._footer_status(), self._footer_input())

    def _footer_live_tick(self) -> None:
        """Refresh the footer's live token counter, throttled.

        Called from the content callback on every streamed chunk. Redrawing
        per chunk would fight the footer's own spinner thread for the lock
        and burn CPU on a fast stream; ~4 Hz is fast enough for a number
        that is read by eye. The throttle is what makes "live" affordable,
        not a second render path.
        """
        now = time.time()
        if now - self._last_footer_tick < 0.25:
            return
        self._last_footer_tick = now
        if self._turn_in_progress and self.output.footer_active():
            self._footer_refresh()

    def _cancel_all_spinners(self):
        self._footer_spinner = None
        self._footer_spinner_mine = False
        if self.spinner_prompt:
            self.spinner_prompt.stop()
            self.spinner_prompt = None
        if self.spinner_thinking:
            self.spinner_thinking.stop()
            self.spinner_thinking = None

    def _create_prompt_session(self):
        # Key bindings:
        kb = KeyBindings()

        # Ask the terminal to stop sending a bare 0x0D for Shift/Ctrl+Enter.
        # Terminals that do not understand it ignore the sequence, so this is
        # safe to attempt unconditionally; the atexit hook registered inside
        # pops it again if we are killed. Guarded because this method is
        # re-run whenever `prompt-update` fires (e.g. after `/resume`), and a
        # second push would need a second pop to unwind.
        if not getattr(self, "_kitty_enabled", False):
            self._kitty_enabled = enable_kitty_keyboard()

        # Load readline once, at REPL start. The builtin input() only has a
        # line editor when the readline module is imported, and CPython does
        # not import it for a script -- so without this, any question asked
        # mid-session echoes arrow keys as `^[[C` instead of moving the cursor.
        ensure_readline()

        # Enter submits; a modified Enter inserts a newline. Installed from
        # agent/keys.py so the rule lives in one place.
        install_enter_bindings(kb)

        @kb.add("c-c")
        def _(event):
            """Control+C: first press clears input, second press (within 1s) quits."""
            buffer = event.current_buffer
            now = time.time()

            if buffer.text:
                # First press with text: clear the buffer
                buffer.reset()
                self._last_ctrl_c_time = int(now)
            else:
                # Buffer is empty: check for double-tap
                if now - self._last_ctrl_c_time < 1.0:
                    # Double Control+C: quit
                    raise KeyboardInterrupt
                else:
                    # Single press on empty: just reset and record time
                    buffer.reset()
                    self._last_ctrl_c_time = int(now)

        def _handle_paste(text):
            """Intercept large pastes and save them to a file."""
            if len(text) > PASTE_THRESHOLD:
                file_path = self.core.memory.create_pasted_file(text)
                return f"*Pasted file: {file_path}*\n"
            return text

        # Bracketed paste: catches middle-click, Shift+Insert, and
        # Control+Shift+V
        @kb.add(Keys.BracketedPaste)
        def _(event):
            """Bracketed paste: intercept large pastes from any paste method."""
            text = event.data
            event.current_buffer.insert_text(_handle_paste(text))

        # Create prompt session now
        style = Style.from_dict(PALETTE.prompt_toolkit_dict())

        # Vi mode
        vi_mode = self.core.config.get("agent.vi_mode", False)

        # Build slash command dict
        commands = [cmd.name for cmd in registry.list_commands()]
        commands_dict = {}
        for command in commands:
            add_command(commands_dict, command)
        commands_dict = collapse_none_dicts(commands_dict)
        slash_completer = NestedCompleter.from_nested_dict(commands_dict)

        # Smart path completer: completes the last token, handles ~/ expansion
        # and paths embedded mid-sentence (see agent/completion.py).
        path_completer = SmartPathCompleter()

        # Hybrid completer: slash commands when the line starts with '/',
        # smart path completion otherwise.
        from prompt_toolkit.completion import Completer

        class HybridCompleter(Completer):
            def __init__(self, slash_comp, path_comp):
                self.slash_completer = slash_comp
                self.path_completer = path_comp

            def get_completions(self, document, complete_event):
                text = document.text_before_cursor

                # Slash commands: always check first when line starts with '/'
                if text.startswith("/"):
                    cmds = list(
                        self.slash_completer.get_completions(document, complete_event)
                    )
                    if cmds:
                        return cmds
                    # If no slash completions match, fall through to path check

                return self.path_completer.get_completions(document, complete_event)

        completer = HybridCompleter(slash_completer, path_completer)

        # History path
        history_path = self.core.memory.session_dir / "history.txt"
        history_path.parent.mkdir(parents=True, exist_ok=True)

        # Toolbar
        def prompt_toolbar():
            return HTML(
                "  <kbd>Alt</kbd>/<kbd>Shift</kbd>+<kbd>↵</kbd>: new line"
                " | <kbd>Ctrl</kbd>+<kbd>C</kbd>: clear / double-tap to quit"
            )

        model = self.core.config.get(f"{MODEL_SECTION}.name")
        unsafe = self.core.config.get("agent.unsafe", False)
        unsafe_warn = "  <unsafe-warn> ⚠ UNSAFE </unsafe-warn>" if unsafe else ""
        # `/resume` rebinds the memory singleton under us; keep the agent's own
        # copy in step, since it names the session for the daemon lookup and
        # for the REPL banner.
        self.session = self.core.memory.session
        self._session = PromptSession(
            style=style,
            message=HTML(
                f"⩥ You ⩤   <weak>model:</weak> <model>{model}</model>  <weak>session:</weak> <model>{self.core.memory.session}</model>{unsafe_warn}\n❯ "
            ),
            history=PromptHistory(history_path),
            show_frame=True,
            multiline=True,
            key_bindings=kb,
            vi_mode=vi_mode,
            clipboard=InMemoryClipboard(),
            enable_open_in_editor=vi_mode,
            complete_while_typing=True,
            complete_in_thread=True,
            completer=completer,
            auto_suggest=AutoSuggestFromHistory(),
            lexer=PygmentsLexer(MarkdownLexer),
            bottom_toolbar=prompt_toolbar,
        )

    def run_interactive(self):
        """Run the agent in interactive mode."""

        if self.remote is not None:
            self._run_interactive_remote()
            return

        startup_info(self.core, self.output)

        if _HAS_PROMPT_TOOLKIT:
            self._create_prompt_session()

            def get_input(default: str = ""):
                # `default` pre-fills the buffer, so text queued during the
                # previous turn is carried over as editable input rather than
                # run on the user's behalf (see _steer_requeue).
                return str(self._session.prompt(default=default)).strip()
        else:
            # Rich
            def get_input(default: str = ""):
                if not default:
                    return Prompt.ask(
                        prompt="[user]⪥ [bold]You[/bold] ⪤[/user]\n❯",
                        console=self.output._console,
                    )
                # Nothing to pre-fill here, so the carried-over text becomes
                # the prompt's default: a bare Enter accepts it.
                return Prompt.ask(
                    prompt="[user]⪥ [bold]You[/bold] ⪤[/user]\n❯",
                    console=self.output._console,
                    default=default.replace("\n", " "),
                )

        # Phase 1 (client/server): the turn is driven through the event
        # emitter. The core's callbacks are wired to the emitter, whose events
        # are rendered by the event pump (self._event_loop). Cancellation is
        # state: Ctrl+C calls emitter.cancel(), which poll() surfaces to the
        # core between streamed chunks. The TurnResult reports the outcome.
        self.emitter.reset()
        self.start_events()

        # Main loop
        while True:
            # A command from the previous pass (`/retry`, `/edit`) leaves the
            # prompt it wants re-run on the core. It is taken here, before the
            # prompt, and run as an ordinary turn: it cannot run itself (the
            # frontend owns the turn loop) and routing it back through
            # get_input would silently discard it.
            queued = self._take_pending_prompt()
            if queued is not None:
                user_input = queued
            else:
                # Text typed into the footer during the previous turn that the
                # turn never consumed is pasted into the prompt as its default,
                # so the user can edit or discard it instead of having it run
                # for them (see _steer_requeue). Usually empty.
                carried = self._steer_requeue()
                try:
                    user_input = get_input(carried)
                except (EOFError, KeyboardInterrupt):
                    self.output.print(txt_goodbye)
                    break

            if not user_input:
                continue

            user_input = str(user_input)

            # No cancel-on-empty-prompt branch here: Ctrl+C during a turn is
            # caught inside the turn handler above and sets
            # _turn_in_progress = False before the prompt is shown again.
            # By the time we reach the prompt no turn is running. Canceling
            # from here would be dead code.

            # Process user-invoked shell commands (`!` prefix)
            if user_input.startswith("!"):
                from agent.shellcmd import append_to_memory, run_shell_command

                command = user_input[1:].strip()
                if command:
                    result = run_shell_command(command, self.output)
                    append_to_memory(self.core, command, result)
                    self.output.newline()
                else:
                    self.output.err("Empty shell command")
                continue

            # Conflate ? with help command
            if user_input == "?":
                user_input = "/help"

            # Process slash commands
            if user_input.startswith("/"):
                tokens = user_input.split()
                command, params = registry.lookup(tokens)

                if command:
                    no_errors, msg, content, md, should_exit = registry.execute(
                        self.core, command, params, self.output
                    )

                    if should_exit:
                        self.output.print(txt_goodbye)
                        break

                    if no_errors:
                        # Content in rich or Markdown format
                        if content or md:
                            if params:
                                param_list = " ".join(params)
                            else:
                                param_list = ""

                            if content:
                                cont = content
                            elif md:
                                cont = Markdown(md)
                            self.output.print_rich(
                                Panel(
                                    cont,
                                    border_style="output-frame",
                                    title=f"{command.name} {param_list}",
                                    subtitle=f"{command.name} {param_list}",
                                    highlight=True,
                                )
                            )

                        # Short status message
                        if msg:
                            self.output.ok(msg)
                        self.output.newline()

                        # `/retry` and `/edit` cannot run a turn themselves
                        # (the frontend owns the turn loop); they leave the
                        # prompt on the core, and the next pass takes it and
                        # runs it through the same path as a typed prompt.
                        continue

                    else:
                        # Error
                        if msg:
                            self.output.err(f"{msg}")
                        continue

                else:
                    self.output.err(f"Command not found: {user_input}")
                    continue

            else:
                # Arm the sticky footer before the turn starts.
                # start() blanks the bottom FOOTER_LINES rows, so anything
                # printed first is erased whenever the screen was already
                # full and it landed on one of those rows.
                # Push the prompt box above the footer zone first: a tall
                # prompt leaves its last lines inside the FOOTER_LINES rows
                # that start() would blank and streamed output would
                # overwrite. The newlines scroll the box clear of the zone.
                self.output.footer_clear_prompt()
                self.output.footer_start()
                self._turn_start_mem = self.core.memory.get_chat_stats()[0]
                self._live_chars = 0
                self._rate_samples_deque().clear()
                # No newline here: footer_start() leaves the cursor at the
                # bottom of the scroll region, so \r\n would advance the cursor
                # onto the first footer row and overwrite the separator.
                try:
                    self._turn_in_progress = True
                    # Reset the emitter so a previously cancelled turn does
                    # not poison this one (poll() must start out False).
                    self.emitter.reset()
                    self._md_stream_start()
                    # Capture mid-turn keystrokes so the user can steer.
                    self._steer_start()
                    # Draw the footer last: the steering row (prompt marker +
                    # block cursor) is rendered only while a turn is running
                    # *and* the reader is armed, so refreshing before either
                    # is set would leave the row blank until the next
                    # keystroke or streamed chunk.
                    self._footer_refresh()
                    # Expand @file references into attached context (model
                    # sees the content; the typed text stays as-is on screen).
                    max_at = self.core.config.get("agent.at_file_max_chars", 8000)
                    prompt = (
                        expand_at_references(user_input, max_at)
                        if max_at > 0
                        else user_input
                    )
                    result = self.core.run_turn(
                        prompt,
                        self.emitter.prompt,
                        self.emitter.reasoning,
                        self.emitter.content,
                        self.emitter.tool_call,
                        self.emitter.cancelled,
                        self.emitter.error,
                        tool_result_callback=self.emitter.tool_result,
                        inject_callback=self._steer_inject,
                        poll=self.emitter.poll,
                    )
                    total_tokens = result.total_tokens
                    ntools = result.n_tools
                    total_gen_time = result.gen_time
                    # Flush the streaming renderer before the statusline so
                    # the trailing partial line doesn't land after it.
                    self._md_stream_stop()
                    self.output.newline()

                    if result.cancelled:
                        continue  # skip status line, go straight back to prompt

                    if result.max_turns_reached:
                        self.output.err(
                            f"Turn stopped: maximum number of turns reached "
                            f"(agent.max_turns = "
                            f"{self.core.config.get('agent.max_turns', 50)}). "
                            "The model kept requesting tools without a final answer."
                        )

                    self._warn_incomplete(result)

                    self._statusline(
                        total_tokens, ntools, total_gen_time,
                        prompt_tokens=result.prompt_tokens,
                    )
                    self.output.newline()

                    if (
                        self.core.config.get("agent.markdown", False)
                        and self._md_stream is None
                    ):
                        # Print markdown (skipped when the streaming renderer
                        # already rendered the response live).
                        md = self.core.memory.get_chat_history_unformatted()[-1][
                            "content"
                        ]
                        md = Panel(
                            Markdown(md),
                            border_style="output-frame",
                            title="Markdown",
                            subtitle="Markdown",
                            highlight=True,
                        )
                        self.output.print_rich(md)
                        self._statusline(
                            total_tokens, ntools, total_gen_time,
                            prompt_tokens=result.prompt_tokens,
                        )
                except Exception as e:
                    self._cancel_all_spinners()
                    self.emitter.cancel("error")
                    self.last_turn_error = str(e)
                    self.output.err(f"Error sending prompt: {e}")
                    # The turn's partial conversation has already been persisted
                    # by core.run_turn(), so we just continue to the next prompt.
                    self.output.print(
                        "  [dim]Partial response was saved to chat history.[/dim]"
                    )
                finally:
                    self._md_stream_stop()
                    self._turn_in_progress = False
                    self._cancel_all_spinners()
                    # Disarm mid-turn steering and the sticky footer before
                    # the prompt returns (queued lines survive the restart).
                    self.output.steer_stop()
                    self.output.footer_spinner("")
                    self.output.footer_stop()
                    self._footer_spinner = None
                    self._footer_spinner_mine = False

        # Persist memory, stop the event pump, and shut down core on exit
        self._pop_kitty_keyboard()
        if self.core:
            self.stop_events()
            self.core.save_memory()
            self.core.shutdown()
        if self.remote is not None:
            self.remote.close()

    # ── remote (daemon) mode ────────────────────────────────────────────────

    def run_once(self, prompt: str) -> str:
        """Run a single turn with the given prompt, then return the response.

        Non-interactive counterpart of run_interactive(): no prompt_toolkit
        session, no prompt loop, no mid-turn steering or footer (a one-shot
        run has no user at the keyboard). Works in both local and remote
        (daemon) mode, and cleans up events/connections before returning.
        """
        user_input = str(prompt).strip()
        if not user_input:
            return ""

        if self.remote is not None:
            response = self._run_once_remote(user_input)
        else:
            response = self._run_once_local(user_input)

        # Persist memory, stop the event pump, and shut down core.
        if self.core:
            self.stop_events()
            self.core.save_memory()
            self.core.shutdown()
        if self.remote is not None:
            self.remote.close()

        return response

    def run_task(self, goal: str):
        """Run an unattended multi-turn task (`wmk --task`); see agent/task.py.

        Each iteration is one ordinary local turn against the same core, so the
        chat history, the plan files and the tools are the normal ones. The
        core is marked unattended for the whole run, which puts the "nobody
        will answer" rule in the system prompt where compaction cannot reach
        it. Memory is saved and the core shut down once, at the end.
        """
        from agent.task import (
            DEFAULT_MAX_ITERATIONS,
            DEFAULT_MAX_SECONDS,
            run_task,
        )

        cfg = self.core.config
        self.core.unattended = True
        raw_iterations = cfg.get("agent.task.max_iterations", DEFAULT_MAX_ITERATIONS)
        try:
            outcome = run_task(
                self,
                goal,
                max_iterations=int(raw_iterations or DEFAULT_MAX_ITERATIONS),
                max_seconds=float(
                    cfg.get("agent.task.max_seconds", DEFAULT_MAX_SECONDS)
                    or DEFAULT_MAX_SECONDS
                ),
            )
        finally:
            self.core.unattended = False
            if self.core:
                self.stop_events()
                self.core.save_memory()
                self.core.shutdown()
        return outcome

    def _run_once_local(self, user_input: str, header: bool = True) -> str:
        """One turn against the in-process Core."""
        # No startup_info(): a one-shot run is meant for scripting, so the
        # banner, update check and session report would just be noise.
        self.emitter.reset()
        self.start_events()

        if header:
            self.output.newline()
            self.output.rule(style="agent")
            self.output.print(
                f"[agent]⩥ [bold]Wisemonkey[/bold] ⩤ [/agent]  "
                f"[accent]⇒ {self.core.config.get(f'{MODEL_SECTION}.name')}[/accent]"
            )
            self.output.print("  [kbd]Ctrl[/kbd]+[kbd]C[/kbd]: Cancel turn\n")

        response = ""
        try:
            self._turn_in_progress = True
            self.emitter.reset()
            self._md_stream_start()
            # Expand @file references into attached context, exactly as the
            # interactive loop does.
            max_at = self.core.config.get("agent.at_file_max_chars", 8000)
            prompt = (
                expand_at_references(user_input, max_at) if max_at > 0 else user_input
            )
            result = self.core.run_turn(
                prompt,
                self.emitter.prompt,
                self.emitter.reasoning,
                self.emitter.content,
                self.emitter.tool_call,
                self.emitter.cancelled,
                self.emitter.error,
                tool_result_callback=self.emitter.tool_result,
            )
            response = result.response
            self.last_turn_result = result
            self._md_stream_stop()
            self.output.newline()

            if result.max_turns_reached:
                self.output.err(
                    f"Turn stopped: maximum number of turns reached "
                    f"(agent.max_turns = "
                    f"{self.core.config.get('agent.max_turns', 50)}). "
                    "The model kept requesting tools without a final answer."
                )

            if not result.cancelled:
                self._warn_incomplete(result)
                self._statusline(
                    result.total_tokens, result.n_tools, result.gen_time,
                    prompt_tokens=result.prompt_tokens,
                )
                self.output.newline()

            if (
                self.core.config.get("agent.markdown", False)
                and self._md_stream is None
            ):
                md = Panel(
                    Markdown(response),
                    border_style="output-frame",
                    title="Markdown",
                    subtitle="Markdown",
                    highlight=True,
                )
                self.output.print_rich(md)
        except Exception as e:
            self._cancel_all_spinners()
            self.emitter.cancel("error")
            self.last_turn_error = str(e)
            self.output.err(f"Error sending prompt: {e}")
        finally:
            self._md_stream_stop()
            self._turn_in_progress = False
            self._cancel_all_spinners()

        return response

    def _run_once_remote(self, user_input: str) -> str:
        """One turn against a remote daemon server."""
        from agent.client import ServerConnection
        from agent.ipc import HandshakePayload

        remote = cast(ServerConnection, self.remote)
        handshake = cast(HandshakePayload, remote.handshake)
        self.output.print(
            f"[server]One-shot run against daemon server for session "
            f"[accent-bold]{handshake.session}[/accent-bold] "
            f"(pid {handshake.server_pid}, model [accent]{handshake.model}[/accent])[/server]"
        )
        self.output.newline()

        self._remote_stop = False
        remote.on_disconnect = self._on_server_lost
        rpc_thread = threading.Thread(
            target=self._remote_serve_requests, name="wisemonkey-rpc", daemon=True
        )
        rpc_thread.start()

        response = ""
        try:
            self.output.newline()
            self.output.rule(style="agent")
            self.output.print(
                f"[agent]⩥ [bold]Wisemonkey[/bold] ⩤ [/agent]  "
                f"[accent]⇒ {handshake.model}[/accent]"
            )
            self.output.print("  [kbd]Ctrl[/kbd]+[kbd]C[/kbd]: Cancel turn\n")
            self._turn_in_progress = True
            self._md_stream_start()
            end = remote.prompt(text=user_input, on_event=self._handle_event)
            response = end.response
            self.last_turn_result = end
            self._md_stream_stop()
            self.output.newline()
            if not end.cancelled:
                if end.max_turns_reached:
                    self.output.err(
                        f"Turn stopped: maximum number of turns reached "
                        f"(agent.max_turns = "
                        f"{self.core.config.get('agent.max_turns', 50)}). "
                        "The model kept requesting tools without a final answer."
                    )
                self._warn_incomplete(end)
                self._statusline(
                    end.total_tokens, end.n_tools, end.gen_time,
                    prompt_tokens=end.prompt_tokens,
                )
                self.output.newline()
        except Exception as e:
            self._cancel_all_spinners()
            self.last_turn_error = str(e)
            self.output.err(f"Error sending prompt: {e}")
        finally:
            self._md_stream_stop()
            self._turn_in_progress = False
            self._cancel_all_spinners()
            self._remote_stop = True

        return response

    # ── remote (daemon) mode ─────────────────────────────────────────

    def _run_interactive_remote(self):
        """Run the REPL against a remote daemon server."""
        from agent.client import ServerConnection
        from agent.ipc import HandshakePayload

        remote = cast(ServerConnection, self.remote)
        handshake = cast(HandshakePayload, remote.handshake)
        # Startup banner: reuse the standard one, but with server-side
        # memory stats (the client's stub Memory has no chat history).
        startup_info(self.core, self.output)
        remote_stats = remote.memory_stats()
        self.output.print(
            f"[server]Attached to daemon server for session "
            f"[accent-bold]{handshake.session}[/accent-bold] "
            f"(pid {handshake.server_pid}, model [accent]{handshake.model}[/accent])[/server]"
        )
        self.output.newline()

        if _HAS_PROMPT_TOOLKIT:
            self._create_prompt_session()

            def get_input(default: str = ""):
                # Same contract as the local loop: queued steering text the
                # turn did not consume is pre-filled, not submitted.
                return str(self._session.prompt(default=default)).strip()
        else:

            def get_input(default: str = ""):
                if not default:
                    return Prompt.ask(
                        prompt="[user]⨯ [bold]You[/bold] ⨯[/user]\n❯",
                        console=self.output._console,
                    )
                return Prompt.ask(
                    prompt="[user]⨯ [bold]You[/bold] ⨯[/user]\n❯",
                    console=self.output._console,
                    default=default.replace("\n", " "),
                )

        # Background thread answering ServerRequest RPCs (confirmations,
        # questions, subprocess runs) relayed by the server.
        self._remote_stop = False
        remote.on_disconnect = self._on_server_lost
        # Notices the daemon sends between turns (heartbeats) arrive on the
        # reader thread; the loop below prints them.
        remote.idle_event_handler = self._handle_idle_event
        rpc_thread = threading.Thread(
            target=self._remote_serve_requests, name="wisemonkey-rpc", daemon=True
        )
        rpc_thread.start()

        try:
            while True:
                # A beat that finished while we were idle: the reader thread
                # could only queue it, so it is printed here, before the prompt
                # takes the tty again.
                self._flush_notices()
                # A command from the previous pass (`/retry`, `/edit`) has left
                # the prompt to re-run in _client_pending_prompt (the daemon
                # owns the core, so it hands the text back rather than storing
                # it here). Taken before get_input, so it runs instead of being
                # asked for again and lost.
                queued = self._take_pending_prompt()
                if queued is not None:
                    user_input = queued
                else:
                    # Same as the local loop: leftover steering text is pasted
                    # into the prompt rather than run as a new turn.
                    carried = self._steer_requeue()
                    try:
                        user_input = get_input(carried)
                    except (EOFError, KeyboardInterrupt):
                        self.output.print(txt_goodbye)
                        break

                if not user_input:
                    continue

                if user_input.startswith("!"):
                    from agent.shellcmd import run_shell_command

                    command = user_input[1:].strip()
                    if command:
                        # Run locally with full terminal control, then record
                        # the exchange in the server's chat history.
                        result = run_shell_command(command, self.output)
                        try:
                            remote.record("user", result.get("_chat_content", ""))
                        except Exception as e:
                            self.output.err(
                                f"Could not record command in server history: {e}"
                            )
                        self.output.newline()
                    else:
                        self.output.err("Empty shell command")
                    continue

                if user_input == "?":
                    user_input = "/help"

                if user_input.startswith("/"):
                    try:
                        result = remote.command(user_input)
                    except TransportClosed:
                        self.output.err("Connection to server lost.")
                        self.output.print(txt_goodbye)
                        break
                    if result.should_exit:
                        self.output.print(txt_goodbye)
                        break
                    if result.ok:
                        if result.command == "/config-edit":
                            # The daemon reloads its authoritative config; refresh
                            # this client's UI-only config shadow as well.
                            self.core.config.reload()
                            if _HAS_PROMPT_TOOLKIT:
                                self._create_prompt_session()
                        if result.content or result.markdown:
                            cont = (
                                result.content
                                if result.content
                                else Markdown(result.markdown)
                            )
                            self.output.print_rich(
                                Panel(
                                    cont,
                                    border_style="output-frame",
                                    title=f"{result.command}",
                                    subtitle=f"{result.command}",
                                    highlight=True,
                                )
                            )
                        if result.msg:
                            self.output.ok(result.msg)
                        self.output.newline()

                        # `/retry` and `/edit` run in the daemon but need the
                        # client to drive the turn, so the server hands the
                        # prompt back. Stashed for the next pass to take at the
                        # top of the loop; running it from here would skip the
                        # turn body below.
                        if result.pending_prompt:
                            self._client_pending_prompt = result.pending_prompt
                    else:
                        if result.msg:
                            self.output.err(result.msg)
                    continue

                # Arm the sticky footer before the turn starts.
                # start() blanks the bottom FOOTER_LINES rows, so anything
                # printed first is erased whenever the screen was already
                # full and it landed on one of those rows.
                # Push the prompt box above the footer zone (same reason as
                # the local path), then arm the footer.
                self.output.footer_clear_prompt()
                self.output.footer_start()
                self._turn_start_mem = remote.memory_stats()[0]
                self._live_chars = 0
                self._rate_samples_deque().clear()
                # No newline here: footer_start() leaves the cursor at the
                # bottom of the scroll region, so \r\n would advance the cursor
                # onto the first footer row and overwrite the separator.
                self._turn_in_progress = True
                self._md_stream_start()
                # Capture mid-turn keystrokes so the user can steer.
                self._steer_start()
                # Same ordering as the local path: the steering row needs the
                # turn flag and an armed reader to render.
                self._footer_refresh()
                try:
                    end = remote.prompt(text=user_input, on_event=self._handle_event)
                    # Flush the streaming renderer before the statusline so
                    # the trailing partial line doesn't land after it.
                    self._md_stream_stop()
                    self.output.newline()
                    if not end.cancelled:
                        if end.max_turns_reached:
                            self.output.err(
                                f"Turn stopped: maximum number of turns reached "
                                f"(agent.max_turns = "
                                f"{self.core.config.get('agent.max_turns', 50)}). "
                                "The model kept requesting tools without a final answer."
                            )
                        self._warn_incomplete(end)
                        self._statusline(
                            end.total_tokens, end.n_tools, end.gen_time,
                            prompt_tokens=end.prompt_tokens,
                        )
                        self.output.newline()

                        # Markdown summary (same as local mode), using the
                        # response carried in the turn-end payload. Skipped
                        # when the streaming renderer already rendered it live.
                        if (
                            self.core.config.get("agent.markdown", False)
                            and self._md_stream is None
                        ):
                            md = Panel(
                                Markdown(end.response),
                                border_style="output-frame",
                                title="Markdown",
                                subtitle="Markdown",
                                highlight=True,
                            )
                            self.output.print_rich(md)
                            self._statusline(
                                end.total_tokens, end.n_tools, end.gen_time,
                                prompt_tokens=end.prompt_tokens,
                            )
                            self.output.newline()
                except Exception as e:
                    self._cancel_all_spinners()
                    self.output.err(f"Error sending prompt: {e}")
                finally:
                    self._md_stream_stop()
                    self._turn_in_progress = False
                    self._cancel_all_spinners()
                    # Disarm mid-turn steering and the sticky footer before
                    # the prompt returns (queued lines survive the restart).
                    self.output.steer_stop()
                    self.output.footer_spinner("")
                    self.output.footer_stop()
                    self._footer_spinner = None
                    self._footer_spinner_mine = False
        finally:
            self._remote_stop = True
            remote.close()
            self._pop_kitty_keyboard()

    def _pop_kitty_keyboard(self) -> None:
        """Restore the terminal's default key mode before we hand it back.

        A terminal left in disambiguate mode keeps prefixing key codes with
        the ``CSI 27 ; mods ;`` wrapper, which would break whatever the user
        runs next -- in the common case, their shell. Idempotent, and called
        from both interactive loops plus ``run_once``.
        """
        if getattr(self, "_kitty_enabled", False):
            self._kitty_enabled = False
            disable_kitty_keyboard()

    def _on_server_lost(self):
        """Called on the reader thread when the daemon connection drops."""
        self._remote_stop = True
        self._cancel_all_spinners()
        self.output.err("Connection to server lost (server exited or was killed).")
        self._turn_in_progress = False

    # ── unsolicited notices (heartbeats) ─────────────────────────────────────

    def _handle_idle_event(self, message):
        """Collect events the daemon sends while no turn is running.

        They arrive on the reader thread, which must not touch the terminal:
        the prompt owns it between turns, and writing from here would corrupt
        the line being typed. So the text is queued and printed by the REPL
        loop at its next safe point (`_flush_notices`).
        """
        try:
            name = Event(message.name)
        except ValueError:
            return
        if name != Event.OUTPUT:
            return
        from agent.ipc import OutputPayload

        payload = payload_as(OutputPayload, message)
        if payload.text:
            self._notices.append((payload.text, payload.level))

    def _flush_notices(self):
        """Print queued notices; safe only while no prompt is active."""
        while self._notices:
            text, level = self._notices.pop(0)
            style = {"err": "error", "warn": "warn", "ok": "ok"}.get(level, "weak")
            self.output.print(f"[{style}]{escape(text)}[/]")


    def _remote_serve_requests(self):
        """Answer ServerRequest RPCs from the daemon until shutdown."""
        from agent.client import ServerConnection
        from agent.ipc import ServerRequest

        def handle_confirm(payload):
            return self.output.ask_confirm(payload.message, payload.default)

        def handle_ask_string(payload):
            return self.output.ask_string(payload.message, payload.default)

        def handle_ask_float(payload):
            return self.output.ask_float(payload.message, payload.default)

        def handle_ask_choice(payload):
            return self.output.ask_choice(
                payload.message,
                [(o[0], o[1]) for o in payload.options],
                payload.default or None,
            )

        def handle_run_subprocess(payload):
            # Client-local: run with full terminal control here.
            import subprocess

            return subprocess.run(payload.cmd, check=False)

        handlers: dict[ServerRequest, Callable[[Any], Any]] = {
            ServerRequest.CONFIRM: handle_confirm,
            ServerRequest.ASK_STRING: handle_ask_string,
            ServerRequest.ASK_FLOAT: handle_ask_float,
            ServerRequest.ASK_CHOICE: handle_ask_choice,
            ServerRequest.RUN_SUBPROCESS: handle_run_subprocess,
        }
        remote = cast(ServerConnection, self.remote)
        remote.serve_requests(handlers, should_stop=lambda: self._remote_stop)
