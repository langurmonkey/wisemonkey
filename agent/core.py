"""Core logic of the Wisemonkey agent.

The core:
1. Builds a system prompt (personality + skills + tools + memory)
2. Sends messages to the LLM using the router
3. Handles tool calls or returns the final text response
4. Loops until max turns or a text response
"""

import json
import logging
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from agent import tokens
from agent.config import (
    BASE_CONFIG_DIR,
    MODEL_SECTION,
    get_config,
    get_mcp_config_path,
)
from agent.mcp import MCPClient
from agent.memory import Memory
from agent.router import ModelRouter
from agent.skills import SkillLoader
from agent.tools import execute_tool, get_tool_schemas

log = logging.getLogger(__name__)

# Regex matching ANSI escape sequences (SGR codes and all CSI sequences).
_ANSI_RE = re.compile(r'\x1b\[[0-9;]*[a-zA-Z]')


def _strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences from *text*."""
    return _ANSI_RE.sub('', text)

class TurnCancelled(Exception):
    """Raised when the user cancels an LLM turn during inference."""
    pass

class Stage(Enum):
    START = 0
    PROCESS = 1
    STOP = 2


@dataclass
class TurnResult:
    """Outcome of a single agent turn.

    Unpacks as ``(response, total_tokens, n_tools, gen_time)``, so existing
    callers that do ``response, tokens, tools, gen_time = core.run_turn(...)``
    keep working, while newer drivers (and the IPC server) can read
    :attr:`cancelled` and :attr:`error` directly instead of string-matching on
    ``"[Cancelled]"``.
    """

    response: str = ""
    total_tokens: int = 0
    n_tools: int = 0
    gen_time: float = 0.0
    cancelled: bool = False
    error: str = ""
    # Set when the turn ended because agent.max_turns was exhausted, so the
    # UI can tell the user why the response stopped (like max_tool_calls).
    max_turns_reached: bool = False
    # Set when the final answer is a fragment rather than a whole one: the
    # provider stopped at the output-token limit, or the stream ended with no
    # terminal marker at all (a dropped connection). The UI says so instead of
    # presenting a half-sentence as the answer, and the stored exchange is
    # flagged so the recap can mark it too.
    incomplete: bool = False
    # "length" or "stream_ended"; empty when ``incomplete`` is False.
    incomplete_reason: str = ""
    # Prompt tokens reported by the provider, summed over the turn's LLM
    # rounds. 0 when the provider reports no usage (the UI then omits the
    # cost figure rather than showing a wrong one).
    prompt_tokens: int = 0

    def __iter__(self) -> Iterator[Any]:
        return iter((self.response, self.total_tokens, self.n_tools, self.gen_time))

    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: Any) -> Any:
        return (self.response, self.total_tokens, self.n_tools, self.gen_time)[index]

class Core:
    """Agent core, which manages tools, skills, memory, and API communication."""

    # One-shot request from a slash command to the frontend: run this text as
    # the next prompt. Commands cannot run a turn themselves (the frontend owns
    # the turn loop, the emitter, the footer and the spinner), so `/retry` and
    # `/edit` use this to hand a prompt back. The frontend clears it after use.
    pending_prompt: str | None = None

    def __init__(self, config_path=None, session='default', full_startup=True,
                 section: str | None = None):
        self.config = get_config()
        self.config.load(config_path)
        self.session = session
        # Which `model.*` block this agent reads: `model.main` for the agent
        # the user runs, `model.sub` for a sub-agent process.
        self.section = section or MODEL_SECTION
        # External tool hooks (agent.hooks), parsed lazily from the config and
        # cached: see _hook_groups() and agent/hooks.py.
        self._hooks = None

        # Unattended mode (`wmk --task`): nobody can answer a question, so the
        # system prompt says so. A per-turn prompt line would not survive chat
        # compaction; this does.
        self.unattended = False

        # Initialize API router
        ok, msg = self.initialize_router()
        if not ok:
            raise RuntimeError(msg)

        # Agent settings
        self.system_prompt = self.config.get("agent.system_prompt", "You are a helpful assistant, expert in many areas of science. Respond concisely and to the point. No fluff.")

        # In case of onboarding we do not need a full startup
        if full_startup:
            # Response buffer
            self.response_buffer = ""
            # Initialize MCP
            self.initialize_mcp()

            # Initialize memory
            max_chat_history = self.config.get("agent.max_chat_history", 150000)
            window_turns = self.config.get("agent.memory_rolling_window_turns", 0)
            self.memory = Memory(max_chat_history=max_chat_history,
                                 window_turns=window_turns, session=session)

            # Initialize skills (can be disabled via config)
            skills_enabled = self.config.get("agent.skills", True)
            self.skills = SkillLoader(enabled=skills_enabled)

            # Conversation history
            self.messages = []

            # Status
            self.thinking = False
            self.generating = False
            # Set when the current turn's stream was interrupted. Cancellation
            # is observable state rather than an exception, so that it can
            # survive a process boundary (see agent/emitter.py).
            self._turn_cancelled = False
            # Whether the model has reasoned at all during this turn. DeepSeek's
            # thinking mode requires ``reasoning_content`` on *every* assistant
            # message it is sent back, not only on the one that carried the
            # reasoning, so once this is True the field rides along on all of
            # them (see ``_ensure_reasoning_content``).
            self._thinking_seen = False
            # Whether the last stream ended without the provider's terminal
            # marker (a dropped connection), and the marker when it sent one
            # ("stop", "tool_calls", "length"). Set by
            # ``_note_stream_completeness()``.
            self.stream_incomplete = False
            self.finish_reason: str | None = None

            # Pending image to attach to the next user prompt
            self._pending_image: dict | None = None

            # Per-instance, so a stale request can never leak between turns.
            self.pending_prompt = None

            # Initialize tokenizer for token-counting
            encoding_name = "cl100k_base"
            try:
                self.encoding = tokens.load_encoding(encoding_name)
            except Exception as e:
                # A download that timed out (or an offline start) must not
                # block start-up; streaming counts fall back to chars/4.
                log.warning(
                    "tiktoken encoding unavailable (%s); using chars/4 estimate", e
                )
                self.encoding = None

    def initialize_mcp(self):
        """Initialize the MCP client"""
        if hasattr(self, 'mcp') and self.mcp:
            self.mcp.stop_all()

        self.mcp = MCPClient()
        self.mcp.load_config(get_mcp_config_path())
        self.mcp.start_all()

    def initialize_router(self):
        # `getattr`: a Core built through __new__ (tests, harnesses) never ran
        # __init__, so the section is not there to read.
        section = getattr(self, "section", MODEL_SECTION)
        self.router = ModelRouter(self.config, session=self.session, section=section)
        return self.router.initialize()

    def reload_config(self) -> tuple[bool, str | None]:
        """Reload the edited config file and refresh config-derived Core state."""
        previous_config = self.config.to_dict()
        previous_router = getattr(self, "router", None)
        try:
            self.config.reload()
            ok, message = self.initialize_router()
        except Exception as exc:
            ok, message = False, str(exc)

        if not ok:
            self.config._config = previous_config
            if previous_router is not None:
                self.router = previous_router
            else:
                self.initialize_router()
            return False, message or "Could not initialize model router from edited config"

        self.system_prompt = self.config.get(
            "agent.system_prompt",
            "You are a helpful assistant, expert in many areas of science. "
            "Respond concisely and to the point. No fluff.",
        )
        if hasattr(self, "memory"):
            self.memory._chat_history.max_tokens = self.config.get(
                "agent.max_chat_history", 80000
            )
            self.memory._chat_history._trim()
        if hasattr(self, "skills"):
            self.skills = SkillLoader(enabled=self.config.get("agent.skills", True))

        # These prompt sections are cached, but depend on config paths/content.
        for cache_name in ("_context_files_cache", "_soul_files_cache"):
            if hasattr(self, cache_name):
                delattr(self, cache_name)
        # The hook set is config-derived too, so an edited `agent.hooks` block
        # takes effect on the next tool call rather than the next restart.
        self._hooks = None
        return True, None

    def reset_session_state(self) -> None:
        """Drop turn state so a session switch cannot leak into the next turn.

        ``self.messages`` is rebuilt at the start of every turn from the
        system prompt, so it is not strictly necessary -- but the response
        and thinking buffers hold text from the *previous* session, and the
        rolling-window/caches derived from them do not belong to the new
        session's history either.
        """
        self.messages = []
        self.response_buffer = ""
        self.thinking_buffer = ""
        self._pending_image = None
        self.pending_prompt = None
        self._turn_cancelled = False
        self._thinking_seen = False
        self.stream_incomplete = False
        self.finish_reason = None
        # Reset session-specific router state
        if hasattr(self, "router"):
            self.router.session = self.session

    def shutdown(self):
        """Shutdown the agent core."""
        if self.mcp:
            self.mcp.stop_all()

    def _find_workspace_root(self, start: Path | None = None) -> Path:
        """Search for context files starting from start (or cwd) and walking up.

        Returns the deepest directory that contains at least one configured
        context file, or ``start`` (or cwd) if none are found.
        """
        context_files = self.config.get("agent.context_files", ["AGENTS.md"])
        return self._walk_up_for(context_files, start)

    def _walk_up_for(self, names: list[str], start: Path | None = None) -> Path:
        """Walk up from *start* (or cwd) and return the deepest directory
        containing at least one of *names*.

        Falls back to *start* (or cwd) if none of the names are found.
        """
        current = (start or Path.cwd()).resolve()
        for parent in [current, *current.parents]:
            for name in names:
                if name and (parent / name).is_file():
                    return parent
        return current

    def _load_context_files(self) -> str:
        """Load and cache the contents of all configured context files.

        Returns the concatenated file contents separated by headings, or an
        empty string if none are found.
        """
        if hasattr(self, "_context_files_cache"):
            return self._context_files_cache

        context_files = self.config.get("agent.context_files", ["AGENTS.md"])
        workspace_root = self._find_workspace_root()

        parts: list[str] = []
        for name in context_files:
            path = workspace_root / name
            if path.is_file():
                try:
                    content = path.read_text(encoding="utf-8")
                except OSError:
                    continue
                if content:
                    parts.append(f"## Workspace Instructions ({name})\n{content}")

        self._context_files_cache = "\n\n".join(parts) if parts else ""
        return self._context_files_cache

    def _load_soul_files(self) -> str:
        """Load and cache the global and workspace soul files.

        The soul file defines the agent's identity/persona. Two files are
        considered, in order:

        1. The global soul (``agent.global_soul_file``) in the wisemonkey
           config directory.
        2. The workspace soul (``agent.soul_file``), discovered by walking up
           from the working directory (same lookup as context files).

        Returns the concatenated contents separated by headings, or an empty
        string if none are found.
        """
        if hasattr(self, "_soul_files_cache"):
            return self._soul_files_cache

        parts: list[str] = []

        global_soul = self.config.get("agent.global_soul_file", "SOUL.md")
        if global_soul:
            path = BASE_CONFIG_DIR / global_soul
            content = self._read_text(path)
            if content:
                parts.append(f"## Global Soul ({global_soul})\n{content}")

        soul_file = self.config.get("agent.soul_file", "SOUL.md")
        if soul_file:
            workspace_root = self._walk_up_for([soul_file])
            path = workspace_root / soul_file
            content = self._read_text(path)
            if content:
                parts.append(f"## Workspace Soul ({soul_file})\n{content}")

        self._soul_files_cache = "\n\n".join(parts) if parts else ""
        return self._soul_files_cache

    @staticmethod
    def _read_text(path: Path) -> str:
        """Read a text file, returning an empty string if it is missing or unreadable."""
        if not path.is_file():
            return ""
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            return ""

    def _build_system_prompt(self):
        """Build the system prompt with personality, skills, and memory."""
        parts = [self.system_prompt]

        # `wmk --task`: no user at the keyboard for the whole run.
        if getattr(self, "unattended", False):
            from agent.task import UNATTENDED_NOTICE

            parts.append(UNATTENDED_NOTICE)

        # Add soul (identity/persona) before workspace instructions
        soul = self._load_soul_files()
        if soul:
            parts.append(soul)

        # Add workspace context files
        context = self._load_context_files()
        if context:
            parts.append(context)

        # Add formatted memory
        # Only user profile, no notes
        memory_text = self.memory.get_user_profile_formatted(notes=False)
        if memory_text:
            parts.append(memory_text)

        # Add skills
        # NOTE: skills come before the chat history so that the static prefix
        # of the prompt (identity, context, memory, skills) stays stable and
        # prompt caches are not invalidated on every turn.
        skills_text = self.skills.load_all()
        if skills_text:
            parts.append(skills_text)

        # Add chat history last: it changes every turn, so it must be the
        # tail of the prompt to keep the prefix cacheable.
        chat_text = self.memory.get_chat_history_formatted(timestamps=False)
        if chat_text:
            parts.append(chat_text)

        return "\n".join(parts)

    def get_context_breakdown(self) -> list[tuple[str, int]]:
        """Break down the full context (system prompt + tool schemas) in tokens.

        Returns a list of ``(name, tokens)`` tuples, one per section of the
        assembled context, in the same order as ``_build_system_prompt()``
        plus the tool schemas. Token counts use ``agent.tokens.count_tokens``
        (exact with tiktoken, chars/4 estimate otherwise).
        """
        from agent.tokens import count_tokens

        sections: list[tuple[str, int]] = []

        sections.append(("Base system prompt", count_tokens(self.system_prompt)))

        if getattr(self, "unattended", False):
            from agent.task import UNATTENDED_NOTICE

            sections.append(("Unattended notice", count_tokens(UNATTENDED_NOTICE)))

        soul = self._load_soul_files()
        if soul:
            sections.append(("Soul files", count_tokens(soul)))

        context = self._load_context_files()
        if context:
            sections.append(("Context files (AGENTS.md)", count_tokens(context)))

        memory_text = self.memory.get_user_profile_formatted(notes=False)
        if memory_text:
            sections.append(("Memory (user profile)", count_tokens(memory_text)))

        skills_text = self.skills.load_all()
        if skills_text:
            sections.append(("Skills", count_tokens(skills_text)))

        chat_text = self.memory.get_chat_history_formatted(timestamps=False)
        if chat_text:
            sections.append(("Chat history", count_tokens(chat_text)))

        schemas = json.dumps(get_tool_schemas(), indent=2)
        if schemas:
            sections.append(("Tool schemas", count_tokens(schemas)))

        return sections

    def _stream_handler(self,
                        response,
                        prompt_callback=None,
                        reasoning_callback=None,
                        content_callback=None,
                        poll=None):
        self.thinking_buffer = ""
        self.response_buffer = ""
        # Whether this round's stream ended on the provider's own terms, and
        # which marker it sent. Reset per round (not only per turn) so the
        # state read when the final answer is built belongs to the round that
        # produced it. See _note_stream_completeness().
        self.finish_reason: str | None = None
        self.stream_incomplete = False

        tool_calls = {}
        first_chunk_time = None
        thinking_end = False
        prompt_stopped = False
        stream_error: Exception | None = None
        # Token usage reported by the provider, when it reports any. Only
        # the final chunk carries it; None means the caller must estimate.
        usage: dict | None = None

        thinking_display = self.config.get(f"{MODEL_SECTION}.thinking.display", False)

        try:
            for chunk in response:
                if poll and poll():
                    # Cancellation is state, not an exception: record it, close
                    # the stream and stop, so the caller can unwind cleanly and
                    # the transport never has to carry a raised exception.
                    self._turn_cancelled = True
                    response.close()
                    break

                # Stop prompt spinner
                if not prompt_stopped and prompt_callback:
                    prompt_callback(Stage.STOP)
                    prompt_stopped = True

                # Provider-reported token usage, when a chunk carries it.
                # Recorded *before* the empty-choices guard, since OpenAI with
                # `include_usage` puts it on a choices-less chunk -- but never
                # *instead of* the delta: a provider that attaches usage to its
                # last content chunk used to have that text dropped, because
                # this branch `continue`d.
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    if isinstance(chunk_usage, dict):
                        usage = {
                            "prompt_tokens": chunk_usage.get("prompt_tokens", 0) or 0,
                            "completion_tokens": chunk_usage.get("completion_tokens", 0) or 0,
                        }
                    else:
                        # OpenAI SDK returns a CompletionUsage dataclass.
                        usage = {
                            "prompt_tokens": getattr(chunk_usage, "prompt_tokens", 0) or 0,
                            "completion_tokens": getattr(chunk_usage, "completion_tokens", 0) or 0,
                        }

                # Guard against empty choices (keepalive chunks, metadata, etc.)
                if not getattr(chunk, "choices", None):
                    continue

                delta = chunk.choices[0].delta
                # The provider's terminal marker for this round ("stop",
                # "tool_calls", "length"), absent from every intermediate chunk.
                finish_reason = getattr(chunk.choices[0], "finish_reason", None)
                if finish_reason:
                    self.finish_reason = finish_reason
                now = time.time()

                # Track when first chunk arrives (excludes request send time)
                if first_chunk_time is None:
                    first_chunk_time = now

                # Thinking
                if (
                    hasattr(delta, 'reasoning_content')
                    and delta.reasoning_content
                ):
                
                    if not self.thinking:
                        if reasoning_callback:
                            reasoning_callback(Stage.START, None, thinking_display)

                    self.thinking_buffer += delta.reasoning_content
                    # The turn is a thinking-mode conversation from now on:
                    # every assistant message in it must carry the field back.
                    self._thinking_seen = True

                    if reasoning_callback:
                        reasoning_callback(Stage.PROCESS, delta.reasoning_content, thinking_display)

                    self.thinking = True

                # Collect response text
                if delta.content:
                    if self.thinking and not thinking_end:
                        # End thinking
                        self.thinking = False
                        thinking_end = True
                        if reasoning_callback:
                            reasoning_callback(Stage.STOP, None, thinking_display)
                    
                    self.response_buffer += delta.content
                    if content_callback:
                        content_callback(delta.content)

                    self.generating = True

                # Collect tool calls
                if delta.tool_calls:
                    for tc in delta.tool_calls:
                        idx = tc.index
                        if idx not in tool_calls:
                            tool_calls[idx] = {
                                "id": tc.id,
                                "type": tc.type,
                                "function": {"name": "", "arguments": ""},
                            }
                        if tc.function.name:
                            tool_calls[idx]["function"]["name"] += tc.function.name
                        if tc.function.arguments:
                            existing = tool_calls[idx]["function"]["arguments"]
                            incoming = tc.function.arguments
                            if isinstance(incoming, dict):
                                # Ollama delivers the full dict in one chunk
                                tool_calls[idx]["function"]["arguments"] = json.dumps(incoming)
                            else:
                                # OpenAI/Anthropic stream partial JSON strings
                                tool_calls[idx]["function"]["arguments"] = existing + incoming

        except Exception as e:
            # Malformed SSE chunk (e.g. "JSON error injected into SSE stream").
            # Store the error so we can still return whatever we collected.
            stream_error = e

        self._note_stream_completeness(stream_error, bool(tool_calls))

        return (first_chunk_time, tool_calls, stream_error, usage)

    def _note_stream_completeness(self, stream_error, saw_tool_calls: bool) -> None:
        """Record whether the stream ended on the provider's own terms.

        A stream that stops without ever sending a terminal ``finish_reason``
        delivered a *prefix*, not an answer: the connection was cut at a chunk
        boundary (a gateway timeout, a proxy closing the socket), which raises
        no exception and so is indistinguishable from success unless the
        absence of the marker is checked. ``length`` is a terminal marker the
        provider did send -- the output budget ran out -- and is recorded
        separately, because it is not a fault, only a truncated answer.

        Sets ``self.stream_incomplete``; ``self.finish_reason`` (accumulated
        by the stream loop) says which case it was.
        """
        if self._turn_cancelled or stream_error is not None:
            # Cancellation is reported through its own channel, and an error
            # is raised to the caller: neither is an incomplete *answer*.
            return
        if self.finish_reason == "length":
            self.stream_incomplete = True
        elif self.finish_reason is None and (self.response_buffer or saw_tool_calls):
            self.stream_incomplete = True

    def llm_chat_raw(self,
                    messages,
                    error_callback=None):
        """
        Send a single interaction to the LLM and get the non-streaming response.
        """
        
        model_name = self.config.get(f"{MODEL_SECTION}.name", "qwen/qwen3.6-35b-a3b")
        try:
            return self.router.chat(
                messages=messages,
                stream=False,
                tools=None,
            )
        except Exception as e:
            if error_callback:
                error_callback(e, f"API connection error. Please, check the endpoint (model={model_name}, base_url={self.router._base_url}): {e}")
            else:
                raise RuntimeError(f"API connection error. Please, check the endpoint (model={model_name}, base_url={self.router._base_url}): {e}") from e
                

    def _cancel_prompts(self,
                        prompt_callback=None,
                        reasoning_callback=None):
        if prompt_callback:
            prompt_callback(Stage.STOP)
        if reasoning_callback:
            reasoning_callback(Stage.STOP)

    def _ensure_reasoning_content(self) -> None:
        """Give every assistant message the ``reasoning_content`` field.

        DeepSeek's thinking mode rejects the whole request with a 400 unless
        *every* assistant message sent back carries the field:

            The `reasoning_content` in the thinking mode must be passed back
            to the API.

        Attaching it in ``_tool_calls`` is not enough: it only covers the round
        that reasoned, while a turn can hold several assistant messages -- one
        per tool round -- and a later round often reasons about nothing (it
        just calls the next tool). That message was then sent without the key
        and the request that followed it failed, which is why the error was
        intermittent rather than constant.

        Once the turn has shown reasoning at all it is a thinking-mode
        conversation, so the key is present on every assistant message, with
        an empty string where a round produced none: presence is what the API
        checks, and inventing reasoning would be a lie. A turn that never
        reasoned sends nothing extra, so providers without thinking mode are
        untouched.
        """
        if not getattr(self, "_thinking_seen", False):
            return
        for msg in self.messages:
            if msg.get("role") == "assistant" and not msg.get("reasoning_content"):
                msg["reasoning_content"] = ""

    def _send_to_llm(self,
                     prompt_callback=None,
                     reasoning_callback=None,
                     content_callback=None,
                     cancel_callback=None,
                     error_callback=None,
                     poll=None):
        """
        Send messages to the LLM and get a response.
        """
        tools = get_tool_schemas()
        start = time.time()
        model_name = self.config.get(f"{MODEL_SECTION}.name", "qwen/qwen3.6-35b-a3b")
        response = None
        first_chunk_time = None
        tool_calls: dict = {}
        stream_error: Exception | None = None

        try:

            if prompt_callback:
                prompt_callback(Stage.START)

            response = self.router.chat(
                messages=self.messages,
                stream=True,
                tools=tools if tools else None,
            )

        except KeyboardInterrupt as e:
            response = None
            self._cancel_prompts(prompt_callback, reasoning_callback)
            if cancel_callback:
                cancel_callback(e)

        except Exception as e:
            self._cancel_prompts(prompt_callback, reasoning_callback)
            
            if error_callback:
                error_callback(e, f"API connection error. Please, check the endpoint (model={model_name}, base_url={self.router._base_url}): {e}")
            else:
                raise RuntimeError(f"API connection error. Please, check the endpoint (model={model_name}, base_url={self.router._base_url}): {e}") from e

        if response:
            try:
                (first_chunk_time, tool_calls, stream_error, usage) = self._stream_handler(
                                                                                    response,
                                                                                    prompt_callback,
                                                                                    reasoning_callback,
                                                                                    content_callback,
                                                                                    poll=poll)
            except KeyboardInterrupt as e:
                # Close the response stream to stop the API call
                response.close()
                self._cancel_prompts(prompt_callback, reasoning_callback)
                if cancel_callback:
                    cancel_callback(e)
                stream_error = None
            except Exception as e:
                # A malformed SSE chunk mid-stream: keep whatever we collected.
                stream_error = e

            if self._turn_cancelled:
                # Poll-driven cancellation: stop the spinners but leave
                # unwinding to run_turn(), which owns the cancellation state.
                self._cancel_prompts(prompt_callback, reasoning_callback)

        return self._finish_inference(start, first_chunk_time, tool_calls, stream_error, usage)

    def _finish_inference(self, start, first_chunk_time, tool_calls, stream_error=None, usage=None):
        self.thinking = False
        self.generating = False
        now = time.time()

        # Token count. Provider-reported usage is the truth; the tiktoken
        # estimate is the fallback for backends that report nothing (LM
        # Studio streaming, older Ollama). The estimate covers only the
        # response text, so it undercounts by the prompt and the tool
        # plumbing -- which is exactly why a real number is preferred.
        prompt_tokens = 0
        completion_tokens = 0
        if usage:
            if isinstance(usage, dict):
                prompt_tokens = usage.get("prompt_tokens", 0) or 0
                completion_tokens = usage.get("completion_tokens", 0) or 0
            else:
                # OpenAI SDK CompletionUsage dataclass.
                prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
                completion_tokens = getattr(usage, "completion_tokens", 0) or 0
        tokens = completion_tokens
        if not tokens and self.encoding and self.response_buffer:
            tokens = len(self.encoding.encode(self.response_buffer))

        # Elapsed time: from first chunk to last chunk (generation time only)
        if first_chunk_time is not None:
            gen_elapsed = now - first_chunk_time
        else:
            gen_elapsed = time.time() - start
        # Clamp to a small epsilon rather than 1s. This value is a rate
        # denominator as well as a duration: a floor of one second turned a
        # sub-second round into "N tok/s" and made a fast turn look slow.
        # A genuinely zero-width round is reported as 0.0s, which is honest.
        if gen_elapsed <= 0:
            gen_elapsed = 1e-3
        
        # Convert indexed dict to list
        tc_list = list(tool_calls.values()) if tool_calls else None
        # A cancelled stream must not look like a normal completion with tools.
        if self._turn_cancelled:
            tc_list = None

        return ({"text": self.response_buffer, "tool_calls": tc_list}, tokens, gen_elapsed, stream_error, prompt_tokens)


    @staticmethod
    def _format_subagent_notes(payloads: list[dict]) -> list[str]:
        """Turn sub-agent results into messages the model can act on."""
        notes = []
        for payload in payloads:
            session = payload.get("session", "sub-agent")
            if payload.get("ok"):
                notes.append(
                    f"Sub-agent {session} finished its task. Its final answer:\n"
                    f"{payload.get('response') or '(no answer)'}"
                )
            else:
                notes.append(
                    f"Sub-agent {session} failed: {payload.get('error')}\n"
                    "Do not retry it blindly; tell the user what went wrong."
                )
        return notes

    def _collect_subagents(self) -> list[str]:
        """Notes for the children that finished since the last round."""
        from agent import subagent

        return self._format_subagent_notes(subagent.collect_finished())

    @staticmethod
    def _subagent_pending() -> int:
        """How many delegations this turn still has to collect."""
        from agent import subagent

        return subagent.pending()

    def _await_subagents(self, poll=None, interval: float = 0.15) -> tuple[list[str], bool]:
        """Block until every background sub-agent has reported.

        Returns ``(notes, cancelled)``. Cancelling kills the children here: a
        child that outlives the turn is one nobody will ever read the result
        of. ``poll`` is the shared cancel channel, so it is checked between
        short sleeps rather than once.
        """
        import time as _time

        from agent import subagent

        notes: list[str] = []
        while True:
            notes.extend(self._collect_subagents())
            if not subagent.pending():
                return notes, False
            if poll is not None and poll():
                subagent.kill_all()
                return notes, True
            _time.sleep(interval)

    def run_turn(self,
            user_input,
            prompt_callback=None,
            reasoning_callback=None,
            content_callback=None,
            tool_callback=None,
            cancel_callback=None,
            error_callback=None,
            tool_result_callback=None,
            inject_callback=None,
            poll=None) -> TurnResult:
        """
        Run a turn interaction with a user message. All callbacks are Agent methods, so
        they take the agent as the first parameter.

        Args:
            user_input: The user's message string.
            prompt_callback: Callback for prompt processing. Gets Stage.
            reasoning_callback: Callback for reasoning updates. Gets Stage and optional message.
            content_callback: Callback for content updates. Gets message.
            tool_callback: Callback to run during tool activations. Gets tool name and args.
            cancel_callback: Callback for user-canceled inference.
            error_callback: Callback on error.
            tool_result_callback: Callback after each tool finishes. Gets
                ``(tool_id, tool_name, content, is_error, duration)``.
            inject_callback: Callable polled at every tool-loop seam (after
                the tool results have been recorded, just before the model is
                called again). It returns a list of lines the user submitted
                mid-turn ("steering"); each becomes a ``user`` message ahead
                of the next request. Returning ``None`` or an empty list
                means nothing is pending.
            poll: Callable returning True to request cancellation of the turn.

        Returns:
            A :class:`TurnResult`. It unpacks as the historical
            ``(response, total_tokens, n_tools, gen_time)`` tuple, and
            additionally reports ``cancelled`` and ``error``.
        """

        # Reset per-turn cancellation state. Cancellation is observable state
        # (see agent/emitter.py) so that it can cross a process boundary.
        self._turn_cancelled = False
        # Whether this turn has reasoned yet. Reset here because it describes
        # the conversation being *built* below (see _ensure_reasoning_content).
        self._thinking_seen = False
        # Reset the stream-completeness state too: it is read when the final
        # answer is built, and a stale True from an earlier turn would flag a
        # complete answer as a fragment.
        self.stream_incomplete = False
        self.finish_reason = None

        # Initialize with system prompt
        system_msg = {"role": "system", "content": self._build_system_prompt()}

        # Build user message — attach pending image if one exists
        if self._pending_image:
            user_msg = {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{self._pending_image['mime_type']};base64,{self._pending_image['image_base64']}",
                        },
                    },
                    {"type": "text", "text": user_input},
                ],
            }
            self._pending_image = None  # consumed
        else:
            user_msg = {"role": "user", "content": user_input}

        self.messages = [system_msg, user_msg]

        # Record the user prompt to chat history immediately, so that all
        # intermediate steps (assistant narration, tool calls, tool results)
        # are ordered after it. The final assistant answer is appended last.
        self.memory.add_chat_exchange(self, "user", user_input)

        # Total token count
        total_tokens = 0
        # Prompt tokens reported by the provider, summed over the turn's
        # LLM rounds. Each round re-sends the whole conversation, so this
        # grows superlinearly with tool use -- which is the number that
        # makes "why did this turn cost so much" answerable.
        total_prompt_tokens = 0
        # Total generation time (excludes network latency, prompt building, etc.)
        total_gen_time = 0
        # Number of tool calls
        n_tools = 0
        # Waiting for a sub-agent does not consume a turn, so the budget is
        # counted explicitly rather than by iterating a range.
        max_turns = int(self.config.get("agent.max_turns", 50) or 50)
        rounds = 0
        try:
            while rounds < max_turns:
                rounds += 1
                # Send to LLM. DeepSeek's thinking mode wants the field on
                # every assistant message of the conversation, not just on the
                # one that reasoned (see _ensure_reasoning_content), and this
                # is the single point where a request is about to be made.
                self._ensure_reasoning_content()
                try:
                    (result, tokens, gen_elapsed, stream_error, prompt_tokens) = self._send_to_llm(
                                                                                    prompt_callback,
                                                                                    reasoning_callback,
                                                                                    content_callback,
                                                                                    cancel_callback,
                                                                                    error_callback,
                                                                                    poll=poll)
                except TurnCancelled:
                    # User canceled turn: don't persist anything, return immediately
                    return TurnResult(response="[Cancelled]", cancelled=True)

                total_tokens += tokens
                total_prompt_tokens += prompt_tokens
                total_gen_time += gen_elapsed

                # Poll-driven cancellation: the stream was cut short. Do not
                # persist a partial answer, but report it as cancelled so the
                # caller can skip the status line without string matching.
                if self._turn_cancelled:
                    # Same reasoning as the KeyboardInterrupt handler below:
                    # the frontend learns "cancelled" from this result and skips
                    # its status line, so the only way the user learns *why*
                    # the turn stopped is the cancel event.
                    if cancel_callback:
                        cancel_callback()
                    return TurnResult(
                        response=self.response_buffer or "[Cancelled]",
                        total_tokens=total_tokens,
                        n_tools=n_tools,
                        gen_time=total_gen_time,
                        prompt_tokens=total_prompt_tokens,
                        cancelled=True,
                    )

                # Normalize tool calls from both streaming (plain dicts) and
                # non-streaming (OpenAI API objects) into a common format
                if isinstance(result, dict):
                    # Streaming mode: result is {"text": ..., "tool_calls": ...}
                    response_text = result.get("text", "")
                    raw_tool_calls = result.get("tool_calls")
                else:
                    # Non-streaming mode: result is a message object
                    response_text = result.content or ""
                    raw_tool_calls = result.tool_calls

                # Normalize tool calls to plain dicts
                tool_calls = []
                if raw_tool_calls:
                    for tc in raw_tool_calls:
                        if isinstance(tc, dict):
                            # Already a plain dict from streaming
                            tool_calls.append(tc)
                        else:
                            # OpenAI API object — convert to dict
                            tool_calls.append({
                                "id": tc.id,
                                "type": tc.type,
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            })

                # Handle tool calls
                if tool_calls:
                    # Record intermediate assistant narration (if any)
                    if response_text:
                        self.memory.add_chat_exchange(self, "assistant", response_text)

                    # Per-turn tool call cap: if executing all of these would
                    # exceed the limit, tell the model to stop and answer.
                    max_tool_calls = self.config.get("agent.max_tool_calls", 0)
                    if max_tool_calls > 0 and n_tools + len(tool_calls) > max_tool_calls:
                        note = (
                            f"Tool call limit reached "
                            f"(agent.max_tool_calls = {max_tool_calls}). "
                            "No further tools will be executed this turn. "
                            "Answer the user's request with the information "
                            "you already have."
                        )
                        self.messages.append({"role": "user", "content": note})
                        self.memory.add_chat_exchange(self, "user", note)
                        continue

                    n_tools += self._tool_calls(tool_calls, tool_callback, tool_result_callback)

                    # Steering seam: the user can submit lines while a turn is
                    # running (agent/steer.py). Anything submitted so far is
                    # handed to the model with this next request rather than
                    # waiting for the whole turn to end. All pending lines are
                    # drained at once, in submission order.
                    if inject_callback is not None:
                        for line in self._drain_injections(inject_callback):
                            self.messages.append({"role": "user", "content": line})
                            self.memory.add_chat_exchange(self, "user", line)

                    # Sub-agent seam: children that reported while these tools
                    # ran are handed over now, so the model can act on an early
                    # result without waiting for the slowest one.
                    for note in self._collect_subagents():
                        self.messages.append({"role": "user", "content": note})
                        self.memory.add_chat_exchange(self, "user", note)

                    continue  # Loop back to LLM with tool results

                # No tool calls - this is the final response, unless a
                # sub-agent this turn started is still running. A child lives
                # only as long as its turn, so ending here would strand its
                # result or kill its work. What the model said is stored as
                # narration -- never as the answer -- and the turn goes round
                # again once the children have reported.
                if self._subagent_pending():
                    if response_text:
                        self.messages.append({"role": "assistant", "content": response_text})
                        self.memory.add_chat_exchange(self, "assistant", response_text)
                    notes, cancelled = self._await_subagents(poll)
                    if cancelled:
                        if cancel_callback:
                            cancel_callback()
                        return TurnResult(
                            response=self.response_buffer or "[Cancelled]",
                            total_tokens=total_tokens,
                            n_tools=n_tools,
                            gen_time=total_gen_time,
                            prompt_tokens=total_prompt_tokens,
                            cancelled=True,
                        )
                    for note in notes:
                        self.messages.append({"role": "user", "content": note})
                        self.memory.add_chat_exchange(self, "user", note)
                    rounds -= 1  # waiting is not a turn
                    continue

                self.messages.append({"role": "assistant", "content": response_text})

                # Did the provider end the stream on its own terms? A fragment
                # is stored flagged rather than silently presented as a whole
                # answer (see _note_stream_completeness).
                incomplete = getattr(self, "stream_incomplete", False)
                incomplete_reason = (
                    (self.finish_reason or "stream_ended") if incomplete else ""
                )

                # Record the final assistant answer to chat history
                self.memory.add_chat_exchange(
                    self, "assistant", response_text,
                    **({"incomplete": True} if incomplete else {}),
                )

                # Persist memory
                self.memory.save()

                # If the stream had a partial error, check if it was caused
                # by an unsupported image in a previous tool result.  If so,
                # replace the image with a text-only fallback and retry.
                # Otherwise, let the error propagate.
                if stream_error is not None:
                    # Look backwards through tool results for an image block
                    image_fallback_applied = False
                    for msg in reversed(self.messages):
                        if msg.get("role") == "tool" and isinstance(msg.get("content"), list):
                            has_image = any(
                                isinstance(block, dict) and block.get("type") == "image_url"
                                for block in msg["content"]
                            )
                            if has_image:
                                # Replace the multimodal content with a
                                # text-only fallback so the model can still
                                # respond without receiving an image it
                                # doesn't support.
                                msg["content"] = (
                                    "[Screenshot was captured but the current model "
                                    "does not support vision/image inputs. Describe "
                                    "what you would expect to see on screen.]"
                                )
                                # Remove the last (errored) assistant message
                                # so we can retry cleanly.
                                if self.messages and self.messages[-1].get("role") == "assistant":
                                    self.messages.pop()
                                image_fallback_applied = True
                                break
                    if image_fallback_applied:
                        # Retry the LLM call with the text-only fallback
                        # instead of the image
                        continue
                    # Not image-related — propagate the error
                    raise stream_error

                return TurnResult(
                    response=response_text,
                    total_tokens=total_tokens,
                    n_tools=n_tools,
                    gen_time=total_gen_time,
                    prompt_tokens=total_prompt_tokens,
                    incomplete=incomplete,
                    incomplete_reason=incomplete_reason,
                )

            # Max turns reached!
            # Persist memory
            self.memory.save()
            return TurnResult(
                response="I've reached the maximum number of turns. Please rephrase your request.",
                total_tokens=total_tokens,
                n_tools=n_tools,
                gen_time=total_gen_time,
                prompt_tokens=total_prompt_tokens,
                max_turns_reached=True,
            )

        except Exception as e:
            # Cancellation may surface as a TurnCancelled raised by a
            # raise_on_cancel emitter; treat it as a clean cancellation.
            if isinstance(e, TurnCancelled) or self._turn_cancelled:
                return TurnResult(
                    response=self.response_buffer or "[Cancelled]",
                    total_tokens=total_tokens,
                    n_tools=n_tools,
                    gen_time=total_gen_time,
                    prompt_tokens=total_prompt_tokens,
                    cancelled=True,
                )
            # An error occurred mid-turn (e.g. SSE/JSON parse error from provider).
            # Persist whatever we have so the partial conversation is not lost.
            self._persist_partial_turn(user_input)
            raise

        except KeyboardInterrupt:
            # Ctrl+C that escaped the streaming/tool paths (e.g. raised inside
            # a tool handler). A cancelled turn persists nothing, so the chat
            # history is not left with a dangling tool call.
            #
            # Notify the cancel callback here too. `_send_to_llm` only calls it
            # when the interrupt arrives while talking to the LLM, so a Ctrl+C
            # that lands during a tool -- exactly when a long-running command
            # is most likely to be interrupted -- produced a silently
            # cancelled turn: `TurnResult(cancelled=True)` with no event, and
            # the frontends, which skip the status line on `cancelled`, showed
            # nothing at all. Cancellation is state, so every path that ends a
            # turn cancelled must report it the same way.
            if cancel_callback:
                cancel_callback()
            return TurnResult(
                response=self.response_buffer or "[Cancelled]",
                total_tokens=total_tokens,
                n_tools=n_tools,
                gen_time=total_gen_time,
                prompt_tokens=total_prompt_tokens,
                cancelled=True,
            )

        finally:
            # Sub-agents live only as long as the turn. Whatever is still
            # running when it ends -- cancelled, errored, out of turns -- is
            # killed here, so nothing outlives the turn that started it.
            from agent import subagent as _subagent

            _subagent.kill_all()

    def _persist_partial_turn(self, user_input: str) -> None:
        """Persist a partially completed turn to chat history and save memory.

        Called when an error (e.g. malformed SSE JSON) interrupts a turn
        mid-way.  This ensures that whatever exchanges have already been
        appended to ``self.messages`` — plus any partial streaming response
        still in the buffer — are not lost.

        We check the existing chat history to avoid duplicating exchanges
        that were already recorded in previous successful turns.
        """
        # Check whether this user message has already been saved to chat history
        # (the user prompt is recorded at the start of every turn, so it will
        # normally already be present).
        history = self.memory.get_chat_history_unformatted()
        last_user = next((e for e in reversed(history) if e.get("role") == "user"), None)
        if not last_user or last_user.get("content") != user_input:
            self.memory.add_chat_exchange(self, "user", user_input)

        # Check whether the last assistant message in self.messages has content
        # that was already appended during the turn (e.g. after a tool call round).
        for msg in reversed(self.messages):
            if msg.get("role") == "assistant" and msg.get("content"):
                last_exchange = history[-1] if history else None
                if not last_exchange or last_exchange.get("content") != msg["content"]:
                    self.memory.add_chat_exchange(self, "assistant", msg["content"])
                break

        # If the error happened during streaming, the partial response text is
        # in self.response_buffer but was never appended to self.messages.
        # Save it so the user can see what was generated before the error.
        if self.response_buffer:
            last_exchange = history[-1] if history else None
            if not last_exchange or last_exchange.get("content") != self.response_buffer:
                # Whatever streamed before the error is a fragment by
                # definition, so it is stored flagged (the recap and the UI
                # mark such an answer rather than presenting it as complete).
                self.memory.add_chat_exchange(
                    self, "assistant", self.response_buffer, incomplete=True
                )

        self.memory.save()

    @staticmethod
    def _drain_injections(inject_callback) -> list[str]:
        """Collect every pending steering line from *inject_callback*.

        The callback normally returns a list, but a plain string is accepted
        too (handy for callers and tests with a single line). Anything the
        callback raises is swallowed: a UI-level failure to collect typed text
        must not abort a turn that is otherwise fine. A raise after a partial
        drain keeps whatever was already returned — losing those lines would
        mean silently dropping something the user typed.
        """
        try:
            pending = inject_callback()
        except Exception:
            return []
        if not pending:
            return []
        if isinstance(pending, str):
            pending = [pending]
        lines = []
        for line in pending:
            if isinstance(line, str) and line.strip():
                lines.append(line)
        return lines

    # ── external tool hooks (agent.hooks) ───────────────────────────────────
    # The config block and the wire protocol live in agent/hooks.py; what is
    # here is only the seam. Every tool call -- local, daemon and MCP alike --
    # funnels through _tool_calls, so one pair of calls covers all frontends.

    def _hook_groups(self) -> list:
        """The configured hook groups, parsed once and cached.

        Parsed lazily rather than in ``__init__`` so a session that never runs
        a tool pays nothing, and so the parse warnings appear next to the turn
        that first needs them.
        """
        # `getattr` rather than `self._hooks`: a Core built through __new__
        # (tests, tools harnesses) never runs __init__, and a missing cache
        # must mean "parse it", not "AttributeError".
        hooks = getattr(self, "_hooks", None)
        if hooks is None:
            from agent.hooks import load_hook_groups

            hooks = load_hook_groups(self.config)
            self._hooks = hooks
        return hooks

    def _unsafe(self) -> bool:
        """Whether ``agent.unsafe`` is set (hooks may opt out; see honor_unsafe)."""
        return bool(self.config.get("agent.unsafe", False))

    def _run_pre_hooks(self, tool_name: str, args):
        """Run ``agent.hooks.pre_tool_use``; return a blocking verdict or None."""
        groups = self._hook_groups()
        if not groups:
            return None
        from agent.hooks import run_pre_hooks

        verdict = run_pre_hooks(groups, tool_name, args, unsafe=self._unsafe())
        return None if verdict.decision == "allow" else verdict

    def _run_post_hooks(self, tool_name: str, args, result) -> None:
        """Run ``agent.hooks.post_tool_use``; the result is informational."""
        groups = self._hook_groups()
        if not groups:
            return
        from agent.hooks import run_post_hooks

        run_post_hooks(groups, tool_name, args, result, unsafe=self._unsafe())

    def _hook_block_message(self, tool_name: str, verdict):
        """The tool error for a hook that stopped a call, or None to proceed.

        Returns ``(message, kind)``: the dict the model receives as its tool
        result, and which of the two UI kinds this is -- a guard *denying* the
        call or the user *declining* after a guard asked for review. ``None``
        means proceed, which only happens when the user approved an ``ask``.

        Two audiences, two wordings. What the model is told carries
        instructions ("do not retry, explain the block"); what the human sees
        is the guard's own reason, framed by the REPL so it is clear who is
        speaking (see ``agent.output.hook_notice``).
        """
        from agent.output import HOOK_BLOCK_KIND, HOOK_DECLINED_KIND

        if verdict.decision == "ask":
            if self._hook_ask(tool_name, verdict):
                return None
            err = (
                f"Tool call '{tool_name}' was not run: the user declined after a "
                "hook requested review"
            )
            if verdict.reason:
                err += f" ({verdict.reason})"
            err += ". Do not retry; ask the user how to proceed."
            return {"error": err, "user_cancelled": True}, HOOK_DECLINED_KIND

        err = f"Tool call '{tool_name}' was blocked by a hook"
        if verdict.reason:
            err += f": {verdict.reason}"
        err += (
            ". Do not retry the same call; explain the block to the user or "
            "use a safer approach."
        )
        return {"error": err, "blocked_by_hook": True}, HOOK_BLOCK_KIND

    def _hook_ask(self, tool_name: str, verdict) -> bool:
        """Prompt the user after a hook asked for review. True = proceed."""
        # Imported here rather than at module scope: agent.output pulls in
        # prompt_toolkit/textual, and the core's import graph should not grow
        # for a path that only an `ask` verdict reaches.
        from agent.output import get_output_or_ipc
        from rich.markup import escape

        output = get_output_or_ipc()
        output.newline()
        output.print("🔒 [warn]Tool call requires confirmation[/warn]", indent=2)
        output.print(f"[weak]Hook[/weak]: [tool]{escape(verdict.source or 'hook')}[/tool]", indent=2)
        output.print(f"[weak]Reason[/weak]: {escape(verdict.reason)}", indent=2)
        output.print(f"[weak]Tool[/weak]: [cmd]{tool_name}[/cmd]", indent=2)
        output.newline()
        confirmed = output.ask_confirm("[bold]Run this tool call?[/bold]", default=False)
        if confirmed:
            output.ok("Confirmed", indent=2)
        else:
            output.err("Cancelled by user", indent=2)
        return confirmed

    def _tool_calls(self, tool_calls, tool_callback=None, tool_result_callback=None):
        """Handle tool calls"""
        # Append the assistant message with tool calls as plain dictionaries.
        # The reasoning collected during this round rides along as
        # ``reasoning_content``: DeepSeek's thinking mode *requires* it to be
        # passed back with the assistant message and rejects the whole request
        # with a 400 otherwise. Providers that do not know the key ignore it
        # (the OpenAI-compatible SDK forwards unknown message keys verbatim).
        assistant: dict = {
            "role": "assistant",
            "content": None,
            "tool_calls": tool_calls,
        }
        if getattr(self, "thinking_buffer", ""):
            assistant["reasoning_content"] = self.thinking_buffer
        self.messages.append(assistant)

        n_tools = 0
        # Execute each tool call
        for tc in tool_calls:
            n_tools += 1
            tool_name = tc["function"]["name"]
            tool_args = tc["function"]["arguments"]

            # Record the tool call to chat history
            self.memory.add_chat_exchange(
                self, "tool_call", "", name=tool_name,
                arguments=tool_args if isinstance(tool_args, str) else json.dumps(tool_args),
                tool_call_id=tc["id"],
            )

            if tool_callback:
                tool_callback(tool_name, tool_args)

            started = time.time()

            # Tool arguments arrive as a JSON string from the API. A model can
            # also emit a truncated or malformed call (e.g. just `{`), which
            # used to raise here and abort the whole turn with a misleading
            # "Error sending prompt". Feed the failure back to the model as a
            # tool error instead, so it can re-issue the call.
            try:
                tool_args_parsed = (
                    json.loads(tool_args) if isinstance(tool_args, str) else tool_args
                )
            except json.JSONDecodeError as e:
                err = (
                    f"Tool call aborted: arguments are not valid JSON "
                    f"({e}). Received arguments: {tool_args!r}. "
                    "Re-issue this tool call with a complete JSON object."
                )
                result_str = json.dumps({"error": err})
                self.messages.append(
                    {"role": "tool", "tool_call_id": tc["id"], "content": result_str}
                )
                self.memory.add_chat_exchange(
                    self,
                    "tool_result",
                    result_str,
                    name=tool_name,
                    tool_call_id=tc["id"],
                )
                if tool_result_callback:
                    tool_result_callback(tc["id"], tool_name, err, True, 0.0)
                continue

            # External pre-tool hooks (agent.hooks.pre_tool_use): an outside
            # guard -- dcg today, any Claude/Codex hook tomorrow -- answers
            # before the tool runs. A deny, or an ask the user declines, stops
            # the call exactly the way a malformed argument does: the reason
            # goes back to the model as a tool error and the loop continues,
            # so the model adapts instead of the turn aborting.
            verdict = self._run_pre_hooks(tool_name, tool_args_parsed)
            if verdict is not None:
                blocked = self._hook_block_message(tool_name, verdict)
                if blocked is not None:
                    message, kind = blocked
                    result_str = json.dumps(message)
                    self.messages.append(
                        {"role": "tool", "tool_call_id": tc["id"], "content": result_str}
                    )
                    self.memory.add_chat_exchange(
                        self, "tool_result", result_str, name=tool_name,
                        tool_call_id=tc["id"],
                    )
                    if tool_result_callback:
                        # `content` here is the guard's own reason, not the
                        # model-facing message: the UI frames it with the
                        # hook's name so it cannot be mistaken for the model
                        # speaking (`kind`/`hook` carry that provenance).
                        tool_result_callback(
                            tc["id"], tool_name, verdict.reason, True, 0.0,
                            kind=kind, hook=verdict.source,
                        )
                    continue

            try:
                result = execute_tool(tool_name, tool_args_parsed)
            except KeyboardInterrupt:
                # Ctrl+C while a tool is running. Mark the turn cancelled so
                # run_turn() unwinds cleanly instead of persisting a partial
                # tool batch, then re-raise for the turn-level handler.
                self._turn_cancelled = True
                raise
            duration = time.time() - started

            # External post-tool hooks (agent.hooks.post_tool_use) see the
            # result but cannot veto it; the runner swallows their failures so
            # an audit hook cannot break a turn that already did its work.
            self._run_post_hooks(tool_name, tool_args_parsed, result)

            # `execute_tool` serializes dict results to JSON, so what comes
            # back is usually a *string* even when the handler returned a
            # dict. The image and error checks below need the structured
            # form, so parse it back. Without this the multimodal branch
            # never fired and images reached the model as a raw base64
            # string it could not see -- and a dict-shaped `{"error": ...}`
            # was never flagged as an error either. Only objects are
            # promoted: a handler that returns a plain string ("ok") or a
            # JSON list stays exactly as it was.
            if isinstance(result, str):
                try:
                    parsed = json.loads(result)
                except (ValueError, TypeError):
                    parsed = None
                if isinstance(parsed, dict):
                    result = parsed

            # Check if the result contains an image (e.g. screenshot tool)
            if isinstance(result, dict) and "image_base64" in result:
                mime_type = result.get("mime_type", "image/png")
                b64_data = result["image_base64"]

                # Some tools (read_image) return "_pending": True to attach
                # the image to the *next* user prompt rather than emitting it
                # immediately as a multimodal content block. The pending image
                # is consumed by _send_to_llm when building the user message.
                if result.get("_pending"):
                    self._pending_image = {
                        "image_base64": b64_data,
                        "mime_type": mime_type,
                    }
                    summary = f"[Tool '{tool_name}' loaded an image — will be sent with your next message]"
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps({"success": True, "message": summary}),
                    })
                    self.memory.add_chat_exchange(
                        self, "tool_result", summary, name=tool_name,
                        tool_call_id=tc["id"],
                    )
                    if tool_result_callback:
                        tool_result_callback(
                            tc["id"], tool_name, summary, False, duration,
                        )
                else:
                    # Immediate multimodal content block (screenshot behaviour)
                    content = [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime_type};base64,{b64_data}",
                            },
                        },
                        {
                            "type": "text",
                            "text": result.get("text", f"[Tool '{tool_name}' returned an image]"),
                        },
                    ]
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": content,
                    })
                    # Record a short placeholder for the image tool result
                    summary = result.get("text", f"[Tool '{tool_name}' returned an image]")
                    self.memory.add_chat_exchange(
                        self, "tool_result", summary, name=tool_name,
                        tool_call_id=tc["id"],
                    )
                    if tool_result_callback:
                        tool_result_callback(
                            tc["id"], tool_name, summary, False, duration,
                            b64_data, mime_type,
                        )
            else:
                # Standard text/JSON tool result
                is_error = isinstance(result, dict) and bool(result.get("error"))
                result_str = result if isinstance(result, str) else json.dumps(result)
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result_str,
                })
                # Record the tool result to chat history
                self.memory.add_chat_exchange(
                    self, "tool_result", result_str, name=tool_name,
                    tool_call_id=tc["id"],
                )
                if tool_result_callback:
                    tool_result_callback(
                        tc["id"], tool_name, result_str, is_error, duration,
                    )

        return n_tools

    def save_memory(self):
        """Persists the memory"""
        self.memory.save()
        
    def get_models(self):
        """Gets a list with all the available models."""
        try:
            models =  self.router.list_models()
            models = sorted(models, key=lambda model: model['id'])
            return models
        except Exception as e:
            print(e)
            raise RuntimeError("Error getting models. Please check the endpoint is up and reachable.") from e

    def set_model(self, model_name):
        """Sets the model to use."""
        models = self.get_models()
        for model in models:
            if model_name == model['id']:
                # Match, set and return
                self.router.model_name = model_name
                return True

        raise NameError(f"the model '{model_name}' does not exist")
