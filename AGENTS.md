# Wisemonkey — Project Guide

## What is this project?

Wisemonkey is a simple, extensible CLI AI agent for Linux and macOS terminals. It connects to any OpenAI/Anthropic/Ollama-compatible endpoint and provides session management, persistent memory, vector store document embedding, native + MCP tools, and skills.

## Project Structure

```
wisemonkey/
├── agent/                  # Core agent code.
│   ├── __main__.py         # CLI entry point: argument parsing, one-shot and daemon modes.
│   ├── agent.py            # REPL frontend: agent loop, prompt handling, key bindings.
│   ├── client.py           # Client-side connection to a daemon server.
│   ├── server.py           # Daemon server (UDS) owning the session Core.
│   ├── ipc.py              # Client/server protocol: messages, payloads, transports.
│   ├── emitter.py          # Turn event emitter: core callbacks -> IPC events.
│   ├── footer.py           # Sticky REPL footer via ANSI scroll regions (DECSTBM).
│   ├── commands.py         # Slash commands (e.g. /embed, /quit).
│   ├── completion.py       # Smart path completion for the prompt.
│   ├── keys.py             # Terminal key protocol (modified Enter, kitty keys).
│   ├── at_files.py         # @file/@dir reference expansion.
│   ├── shellcmd.py         # `!` shell command handling.
│   ├── startup.py          # Startup banner and info rendering.
│   ├── steer.py            # Mid-turn steering: cbreak reader and line editor.
│   ├── tokens.py           # Token counting (tiktoken).
│   ├── history.py          # Input history handling.
│   ├── hooks.py            # External pre/post tool hooks (Claude Code protocol).
│   ├── config.py           # Configuration loading and handling.
│   ├── console.py          # Rich console output with themed formatting.
│   ├── output.py           # Output adapter protocol (REPL, IPC).
│   ├── core.py             # Core agent functions, like API connection and tool calls.
│   ├── mcp.py              # MCP server support.
│   ├── mdstream.py         # Streaming markdown renderer for the REPL.
│   ├── palette.py         # The one source of truth for every colour drawn.
│   ├── memory.py           # Session memory, paste file creation.
│   ├── router.py           # API router implementation for OpenAI, Ollama, and Anthropic.
│   ├── skills.py           # Skill loading and management.
│   ├── subagent.py         # Sub-agent identity, delegation and session housekeeping.
│   ├── task.py             # Unattended multi-turn task driver (`wmk --task`).
│   ├── tools.py            # Tool definitions.
│   ├── update.py           # Update management.
│   ├── utils.py            # Utility functions.
│   └── vectorstore.py      # Vector store wrapper.
├── tools/                  # Tool implementations available to the model.
│   ├── basic.py            # Basic and example tools.
│   ├── files.py            # File read/write tools.
│   ├── images.py           # read_image and screenshot (base64, user-confirmed).
│   ├── jobs.py              # Background commands: spawn / poll_job / kill_job.
│   ├── mail.py             # send_mail: SMTP submission, allowlist, confirmation.
│   ├── memory.py            # search_knowledge tool.
│   ├── network.py          # URL fetching.
│   ├── subagent.py         # delegate_task / delegate_tasks: run a sub-agent process.
│   ├── task.py             # finish_task: the stop signal for an unattended task.
│   ├── terminal.py         # Shell command execution.
│   └── vectorstore.py      # Vector store tool handler.
├── skills/                 # Skill definitions. Add new skills here.
│   ├── example.md
│   └── rolldice.md
├── tests/                  # Contains all `unittest` tests.
│   └── [...]
├── config.yaml             # Default config file.
├── README.md
├── pyproject.toml
├── install.sh              # Installer script.
└── .env.example
```

## Key Architectural Patterns

### System Prompt Construction (`agent/core.py`)

The system prompt is built in `Core._build_system_prompt()` each turn. It assembles, in order:
1. Base system prompt from config
2. Soul files (`Core._load_soul_files()`: global `$XDG_CONFIG_HOME/wisemonkey/SOUL.md`, then workspace `SOUL.md`) — identity/persona
3. `AGENTS.md` workspace instructions (if found)
4. Formatted memory (user profile, notes)
5. Loaded skills
6. Chat history (last — it changes every turn, keeping the static prefix cacheable)

### IPC Protocol (`agent/ipc.py`)

Phase 0 of the client/server split (see the `CLIENT_SERVER` session plan). Defines the wire protocol that lets a client talk to a server that owns `Core`/`Memory`/`Config`:

- `Message` envelope: `kind` (`event`/`request`/`response`/`error`), `name`, `payload`, `id`, `reply_to`, `turn_id`, `ts`.
- Framing: newline-delimited JSON via `encode_message()` / `decode_message()`.
- `PROTOCOL_VERSION` + `check_protocol_version()` (major must match).
- Events (`Event`), client requests (`ClientRequest`), server requests (`ServerRequest`, mirrors `OutputAdapter`), `InjectWhen` for mid-turn/between-turn injection.
- `OutputPayload` carries pre-rendered output (`format`, `level`, `indent`, panel/rule fields) so the server needs no Rich console.
- `Transport` Protocol (`send`/`recv(timeout)`/`close`/`closed`) with an in-process `LoopbackTransport` / `loopback_pair()` for phase-1 work.
- `payload_as()` reconstructs a payload dataclass, ignoring unknown keys (forward compatibility).
- **Full wire specification:** `docs/PROTOCOL.md` — message envelope, all requests/events/RPCs with payloads, handshake flow, transports, and the single-reader-thread rule. Keep it in sync when changing `agent/ipc.py`.

### Client/server modes (`agent/server.py`, `agent/client.py`, `agent/agent.py`, `agent/tui.py`)

Phase 2/3 of the client/server split. The **server owns the session authoritatively**: `Core`, `ChatMemory`, profile/notes, vector store, tool execution, and persistence all live in the daemon process.

- `wmk -d [session]` (`--daemon`, legacy spelling `--server`) runs the daemon: binds a UDS at `$XDG_RUNTIME_DIR/wisemonkey/$SESSION.sock`, serves requests until stopped.
- Clients (REPL `agent.py`) try `ServerConnection.connect(session, spawn=False)` at startup. On success they run as thin remote clients (turns via `remote.prompt`, commands via `remote.command`, cancel via `remote.cancel`, memory stats via `MEMORY_STATS`); on failure they fall back to local mode (in-process `Core` + loopback emitter).
- `ServerConnection` uses a **single reader thread** that dispatches all incoming messages: replies → per-request queues, events → the current turn's `on_event`, server requests → RPC handlers. Never `recv()` from multiple threads.
- Client requests: `PROMPT`, `COMMAND`, `CANCEL`, `PING`, `MEMORY_STATS`, `RECORD` (records a client-side exchange, e.g. a locally run `!` shell command, into the server's chat history), `SHUTDOWN`.
- `ServerRequest` RPCs (confirmations, questions, subprocess runs) are relayed to the attached client and answered there; `run_subprocess` executes client-side with full terminal control.
- In remote mode, frontends build a lightweight stub `Core` (`SimpleNamespace(config=local Config, memory=session-scoped Memory)`) for purely client-side UI concerns (prompt session, completions, paste files, startup banner). The stub never runs turns or persists chat history — the server does.
- Session matching is by name: a client only attaches to a daemon running the **same session name**; otherwise it starts its own independent session.

### Turn results and cancellation (`agent/core.py`, `agent/emitter.py`)

`Core.run_turn()` returns a `TurnResult` (`response`, `total_tokens`, `n_tools`, `gen_time`, plus `cancelled` and `error`). It **unpacks as the historical 4-tuple**, so existing callers keep working, but new drivers should read `.cancelled` instead of string-matching on `"[Cancelled]"`.

Cancellation is **observable state, not an exception**: `_stream_handler()` sets `self._turn_cancelled` and stops the stream when `poll()` returns True, and `run_turn()` returns `TurnResult(cancelled=True)` without persisting a partial answer. `cancel_callback` remains supported (legacy `raise_on_cancel` emitters still raise `TurnCancelled`, which `run_turn()` converts into a cancelled result).

`run_turn()` accepts an optional `tool_result_callback` invoked as `(tool_id, tool_name, content, is_error, duration[, image_base64, mime_type])` after each tool finishes, so tool results can be streamed as events.

Frontends must not print a line per successful tool. The `TOOL_CALL` event ("Activating tool: X") already says the tool ran, so a "finished in 0.0s" line under every call is pure noise: `Agent.tool_result_callback` and `Tui._append_tool_result` stay silent below `agent.tool_slow_threshold` (default `1.0` s, inclusive) and print the duration only above it. Errors are always reported. The tool's own result text is still streamed to the model and stored in chat history; this is only about what the human sees.

### Incomplete streams (`agent/core.py`)

A truncated answer used to be indistinguishable from a finished one. The provider's terminal `finish_reason` is the only thing that separates "the model finished" from "the connection was cut": a gateway or proxy that closes the socket at a chunk boundary raises **nothing**, so the fragment was streamed, shown and persisted exactly like a whole answer (the reported symptom: the last sentence of an answer missing a few words, in both the display and `chat_history.json` — one string, so one bug).

`_stream_handler()` accumulates `self.finish_reason` from the chunks and then `_note_stream_completeness()` decides:

- `finish_reason == "length"` → `stream_incomplete = True`; a terminal marker the provider *did* send, so it is a budget, not a fault.
- `finish_reason is None` with content or tool calls → `stream_incomplete = True`; no terminal marker ever arrived, which is what a cut looks like. All three adapters in `agent/router.py` emit one ("stop" for Anthropic and Ollama, the server's own for generic/OpenAI), so the absence is genuinely abnormal.
- cancelled or errored → not flagged: neither is an incomplete *answer* (one has its own channel, the other is raised).

`run_turn()` builds `TurnResult.incomplete` / `.incomplete_reason` (`"length"` or `"stream_ended"`), flags the stored exchange (`incomplete: True`) and reports it. The flag is metadata: the content the model sees is untouched, and `_render_history()` honours it when `mark_incomplete` is on, so the startup recap says `(continued)` for a fragment that happens to *look* finished — the punctuation heuristic `_ends_mid_sentence()` cannot. `_persist_partial_turn()` flags what it stores too: whatever streamed before an error is a fragment by definition.

**Do not read a usage-bearing chunk and `continue`.** OpenAI's `include_usage` puts usage on a choices-less chunk, but a provider that attaches it to its last *content* chunk would have that text silently dropped — the usage branch used to `continue` before the delta was read. Record usage, then fall through to the empty-choices guard.

### Modified Enter (`agent/keys.py`)

A terminal sends the *same* byte (`0x0D`) for Enter, Shift+Enter and Ctrl+Enter, so "Shift+Enter inserts a newline" is only possible when the terminal sends something distinguishable. Two mechanisms do that, and both decode to `c-m` — the raw sequence survives in `event.data`, which is what the bindings test:

- **xterm `modifyOtherKeys`** (`CSI 27 ; mods ; 13 ~`) — already in prompt_toolkit's table.
- **Kitty keyboard protocol** (`CSI > 1 u` to push the disambiguate flag, `CSI < u` to pop) — kitty, Ghostty, Alacritty, WezTerm, foot, Rio. `enable_kitty_keyboard()` writes the push and registers an `atexit` pop; `_pop_kitty_keyboard()` runs it on the normal exit path too, because a terminal left in disambiguate mode breaks the shell that takes over. Terminals that ignore the sequence degrade silently, so nothing is gated on TERM on the send path.

prompt_toolkit 3.0.52 does not parse the `CSI u` form, so `extend_ansi_sequences()` adds those sequences to its table (idempotent, never clobbering an existing mapping). `install_enter_bindings(kb)` is the single definition of the rule — **Enter submits, a modified Enter inserts a newline** — including an explicit `c-j` binding: prompt_toolkit's default for Ctrl+J is a newline, but the `enter` binding resolves the same key on some terminals and a bound handler wins, which made Ctrl+J submit the prompt instead of continuing the line.

**Not every reader understands the protocol.** The flag is a *terminal* mode, so anything else reading the tty inherits it, and only prompt_toolkit has been taught the sequences. `rich.prompt` (`ask_string`/`ask_float`/`ask_confirm`) goes through the builtin `input()`, i.e. readline, which knows only `CSI D`; under the flag a Left arrow arrives as `CSI 1;129D` and is **typed into the line as escape characters** instead of moving the cursor. `legacy_key_encoding()` (in `agent/keys.py`) pops the flag for the duration and re-pushes on exit, and it wraps exactly those three plus `run_subprocess` (a `$EDITOR` that never asked for the protocol has the same problem). It deliberately does **not** wrap `ask_choice`, which is prompt_toolkit and parses them itself — dropping the flag there would only cost Shift+Enter. The pushed state lives in `keys.py` (`_protocol_pushed`), not on whoever pushed it, because the flag outlives the prompt that set it; the atexit pop is registered once rather than per push, so repeated push/pop cycles cannot unbalance it.

**`rich.prompt` also needs readline imported, and that was the actual arrow-key bug.** CPython only gives the builtin `input()` a line editor when the `readline` module has been *imported*; it imports it for an interactive interpreter, never for a script. Wisemonkey is a script, so every question it asked degraded to a bare canonical read: the kernel echoed each byte it received, and Right/Left typed `^[[C`/`^[[D` into the line. Popping the kitty flag was necessary but not sufficient — the bytes arrived in their *legacy* encoding and still had no line editor to interpret them. `ensure_readline()` (`agent/keys.py`) imports it once, called both at REPL start and before each of the three prompts, and returns False rather than raising when readline is genuinely absent. Do not remove it on the grounds that the protocol work covers arrow keys.

**A line editor is not enough: readline must be told what the prompt is.** `rich.prompt` prints the question itself and then calls `input()` with an *empty* prompt, so readline believes the line buffer begins at column 1. Every redraw it performs — Backspace above all, and equally an insert in the middle of the line or any character typed after a Left — then rewrites from column 1 and issues an erase-to-end-of-line, which wipes the question. The symptom is precise: press Backspace once and the whole question disappears, leaving only the typed text. Typing and even arrow keys look fine, because readline can patch those in place; only a redraw exposes it.

`_ReadlinePromptMixin` (`agent/output.py`) overrides Rich's `get_input` to hand readline the prompt instead, and `readline_prompt()` (`agent/keys.py`) builds it. Three things in there are load-bearing:

- **ANSI escapes must be marked non-printing.** readline counts the *characters* of its prompt to work out where the buffer starts, so an SGR escape it does not know about is counted as if it were visible and every column afterwards is wrong. `mark_prompt_nonprinting()` wraps each escape in `\001`/`\002` (`RL_PROMPT_START_IGNORE`/`END_IGNORE`, honoured by both GNU readline and libedit).
- **The prompt must not be wrapped.** Rich would break a long question at the console width; readline does its own wrapping and knows how to undo its own, whereas an embedded newline is read as a character of the prompt and skews the arithmetic permanently. `Text.render()` is used rather than `Console.render()` for exactly this reason — the latter applies the width and appends a line break.
- **A non-terminal console gets plain text with no delimiters.** `input()` prints a prompt verbatim when readline is not in play, so the raw SOH/STX bytes would reach the output.

Do not "simplify" this back to `RichPrompt.ask()`: the prompt looks right until the first Backspace. `tests/test_readline_prompt.py` drives a real pty and replays the bytes with a cursor tracker, because no mocked test can see this; it also asserts that Rich's own behaviour still reproduces the bug, so the fix cannot pass for the wrong reason.

### Sticky footer (`agent/footer.py`)

During an assistant turn the REPL pins a status line (model, session, memory usage) to the bottom of the terminal using the ANSI scroll region (`DECSTBM`, `\x1b[1;<H-4>r`): the bottom four rows (separator, status, steering input, key hints with the stage/thinking indicators on its right) are excluded from scrolling, so they stay put while output streams. No cursor-position queries, no Rich file swapping — output code is untouched. Both modules degrade to no-ops when stdout is not a TTY or the terminal is too small.

Two invariants matter here:

- **One writer at a time.** `Footer.start()` swaps `sys.stdout` for a `_LockedWriter` proxy guarded by the module-level `WRITE_LOCK`, and `stop()` restores it. Once the footer is armed there are two independent writers on fd 1 (the footer and whatever is streaming the response), and without serialization a redraw can be split mid-escape-sequence by a streamed chunk. Rich resolves `sys.stdout` lazily (`Console.file` is a property), so the proxy is picked up without recreating the console.
- **Never write the footer through a Rich `FileProxy`.** `console.status()` builds a `Live` display, and `Live` replaces `sys.stdout` with a `FileProxy` for its lifetime. A `FileProxy` *interprets* ANSI escapes: the footer's `\x1b[24;1H` cursor addressing would be decoded, markup-parsed and re-emitted as the literal text `[24;1H`. All footer write sites therefore go through `real_stream()`, which follows `rich_proxied_file` to skip any proxy while stopping at our own `_LockedWriter` (so the lock is still taken). `Agent._spinner()` avoids the conflict at the source: while `output.footer_active()` it returns `None` and hands the label to `OutputAdapter.footer_spinner()` instead of starting a `Live` at all.
- **The footer animates its own spinner.** `Footer.set_spinner(label)` starts a daemon thread that ticks the braille frames (`SPINNER_FRAMES`, every `SPINNER_INTERVAL`) and redraws the right of the *key-hints* row — the bottom one, where the stage label sits left of the `💡 Thinking...` indicator. Each indicator carries its own frame and the same thread drives both, so `set_spinner("")` leaves the animation running while `Footer.set_thinking` is still on (and vice versa: reasoning alone starts the thread). Each tick takes `WRITE_LOCK` and only ever addresses rows inside the reserved zone, so it cannot disturb the streaming response. That row belongs to the footer alone, so a tick never competes with the typed steering line on the row above it; both indicators are clipped to the terminal width so the row cannot wrap. `set_spinner("")` joins the thread before blanking. `stop()` clears the indicator first and then calls it, so no thread can redraw into a torn-down footer.
- **Re-read the geometry, and re-apply the margins.** `update_status()` re-reads the terminal size on every redraw. Re-reading is not enough on its own: the terminal keeps the *absolute* DECSTBM margins across a resize, so a shrink leaves the bottom margin below the last screen row (the region degrades to the whole screen, streamed text scrolls through the footer, and every redraw paints a separator that the next scroll carries up into the answer — the "wall of horizontal lines"), while a grow leaves the bottom rows permanently unused. `_sync_geometry()` therefore re-applies the region whenever the size differs from the last one it set, and it is called from *both* `update_status()` and the `_LockedWriter`'s write hook, because output can resume long before the next redraw — a tool printing its result after a minute of silence must not be written into the broken layout. A **grow** restores the cursor with DECRC (it only gained rows, so the old position is still inside the region); a **shrink**, or any width change, cannot (`\\r\\n` may have reflowed the cursor into or below the footer), so it parks on the last content row and starts a fresh line there. A terminal too short to reserve rows gets the whole screen back (`_release_region`). Every line is passed through `clip_ansi()` so it can never wrap into the row below.

**Arm the footer *before* printing anything for the turn.** `start()` blanks the bottom `FOOTER_LINES` rows (`_blank_footer_rows`). Output printed first therefore vanishes whenever the screen was already full and it landed on one of those rows — which is how the `Wisemonkey ⇒ model` turn header used to disappear intermittently. The header itself is gone now (the model lives in the footer; printing it every turn was repeated chrome), but the invariant is not: `run_interactive()` and `_run_interactive_remote()` still call `output.footer_start()` before the `newline()` that separates the turn from the prompt above it, and that blank line would vanish the same way. The one-shot paths (`_run_once_local`, `_run_once_remote`) keep the header — they are for scripting, where each run is self-describing. `tests/test_agent_stages.py::TestTurnHeaderOrdering` pins the ordering in the source.

Set `agent.footer_debug_bytes: true` to append every byte written to the footer (repr'd) to `$XDG_STATE_HOME/wisemonkey/footer.log` — useful when a terminal renders something unexpected.

**Never blank the reserved rows with `\x1b[2K\r\n`.** That is the obvious spelling — go to the first footer row, erase, CR, LF, repeat — but the final `\n` puts the cursor *below the last screen row*, and leaving the bottom margin scrolls the viewport up by one. In `stop()` the scroll region has just been reset to the full screen, so the whole visible screen shifts and the REPL's turn header is the line that gets eaten (it looks like "Prompt processed" overwriting the banner; the two are unrelated). `_blank_footer_rows()` addresses each row explicitly (`CUP` + `EL`) so no write ever lands past the last row. `tests/test_footer.py` pins the invariant: no newline in the blanking output, and no row addressed beyond the screen height.

### Live token counter (`agent/agent.py`)

The token count is shown twice, on purpose:

- **Live in the footer, during the turn.** `_footer_status()` appends a `Δ+…` segment while `_turn_in_progress` is set. The number is `used - _turn_start_mem` plus `_live_chars // 4` — the streamed response text converted with the chars/token estimate. It is refreshed by `_footer_live_tick()`, called from `content_callback` on every chunk but **throttled to ~4 Hz** (`_last_footer_tick`): a redraw per chunk would fight the footer's spinner thread for `WRITE_LOCK` and burn CPU on a fast stream. The estimate is deliberately cheap; the exact figure replaces it at turn end.
- **Exactly in the status line, at turn end.** `_statusline()` shows `Δ+…` (chat memory now minus `_turn_start_mem`, snapshotted at `footer_start()` time in both the local and remote turn loops) and `p:…` — provider-reported prompt tokens, summed over the turn's LLM rounds in `Core.run_turn` (`total_prompt_tokens`). Each round re-sends the whole conversation, so this grows superlinearly with tool use; it is the number that answers "why did this turn cost so much". It also shows `N tok/s`: `total_tokens / total_gen_time`, where `gen_time` is first-chunk-to-last-chunk time summed over the rounds, so time-to-first-token, prompt building and tool execution are already excluded from the denominator. It is **omitted** below `MIN_RATE_WINDOW` (0.05 s), because a response that arrived in one chunk has a "generation time" of one round trip and the ratio would be off by orders of magnitude.

**The title is shed to fit the terminal, never truncated by Rich.** A `Rule` cuts an over-long title with an ellipsis, which is how the memory figure used to reach the screen as `(11…` — a number with no meaning left. `_statusline()` instead tags each segment with a worth and drops the cheapest until the join fits `_statusline_width()` (`console.width - 2`, the `Rule`'s own padding; 80 when there is no console). Drop order: the percentage, then `tks`, then the whole `Mem:` figure (the sticky footer shows it all turn), then `p:`, then `tok/s`, then `Δ+…`, then the tool count (the cost rides with it). Time and the token count are the floor and are never dropped — below ~22 columns nothing fits and the line is left long.

**The current speed is a separate figure from the turn average.** `_footer_status()` appends `~N tok/s` *after* the `Δ+…` delta — both are per-turn live figures and the row already ends there — averaged over `RATE_WINDOW` (5 s) of streaming from a deque of `(monotonic timestamp, chars)` samples fed by `_rate_note()` in `content_callback`, cleared at turn start in both turn loops. Three details:

- The span runs to *now*, not to the newest sample, so the rate **decays** while the model is silent: during a tool call it fades toward zero instead of freezing at the speed of the answer that caused the call, and after `RATE_WINDOW` seconds of silence the window empties and the segment disappears on its own. The redraw is still driven by the throttled tick in `content_callback`, so the fade becomes visible on the next chunk rather than on a timer.
- Below `RATE_MIN_SPAN` (0.5 s) of measured streaming nothing is shown: a single-chunk burst measures one round trip, not a decode rate.
- It is prefixed `~` because it is the same chars/4 estimate the live delta uses, not the provider's count; the exact `tok/s` replaces it in the turn-end status line.

**Provider usage plumbing.** `_StreamChunk` carries a `usage` field. The OpenAI adapter sends `stream_options: {include_usage: true}` (servers that predate the option ignore it); the Anthropic adapter surfaces `final_msg.usage` on the final chunk; Ollama surfaces `prompt_eval_count`/`eval_count` on the `done` part. `_stream_handler()` picks the usage chunk up (a choices-less chunk is `continue`d before the delta access) and `_finish_inference()` prefers it over the tiktoken estimate, which covers only the response text and undercounts by the prompt. `TurnResult.prompt_tokens` is 0 when the provider reports nothing, and the UI **omits** `p:` and cost rather than showing a wrong number.

**Cost is opt-in.** `_turn_cost()` reads `model.pricing` (`input`/`output` per million tokens) from config. Prices change without notice, so they are never hard-coded: no config, no cost figure. `config.yaml` documents the key, commented out.

`tests/test_agent_stages.py::TestLiveTokenCounter` pins the delta, the prompt-token and cost gating, the char accumulation, the throttle, and the rolling rate (placement after the delta, the single-burst and empty-window omissions, decay after the window expires, and that `content_callback` feeds the samples).

### Thinking status in the footer (`agent/agent.py`)

Visible reasoning is **not** marked in the chat output. Instead, the footer's bottom row — the key-hints row — shows a `💡 Thinking...` indicator on its right, after the stage spinner, while the model is reasoning (`Agent._reasoning_active`). The indicator animates with the same braille frames as the stage spinner, so reasoning is visibly *live* rather than a static label. This keeps the response area clean — no "Thinking..." / "Done thinking" markers — while still making the model's reasoning state visible at a glance.

`_reasoning_start` sets the flag and calls `output.footer_thinking(True)`; `_reasoning_stop` clears it and calls `output.footer_thinking(False)`. `Footer.set_thinking` redraws the hints row on the change; `Footer.start` clears the indicator, so a turn that ended mid-reasoning cannot leave it stuck on the next one. The stage spinner (`Footer.set_spinner`) and the thinking indicator share the right of the hints row, clipped to the terminal width; neither ever touches the transient row above, so typed steering text is never overwritten.

The reasoning text itself **is** printed to chat: `_handle_event` streams it with `print(..., end="")` in the `thinking` role. Because that leaves the cursor mid-line, `_reasoning_stop` emits the missing newline when the block ended without one (`_reasoning_mid_line`), so the dim thinking text and the answer never share a line. A block that already ended in a newline adds none.

### Mid-turn steering (`agent/steer.py`)

While a turn is running, `agent/steer.py` puts the tty in **cbreak** mode and reads keystrokes on a daemon thread. Enter queues the line; it reaches the model at the turn's next *tool-loop seam*, never later.

A line the turn never gets to — the model answered without calling another tool, so the seam never came — is **not** run on the user's behalf. `Agent._steer_requeue()` (called at the top of both REPL loops, local and remote) drains what is left and pastes it into the prompt as its **default text** (`PromptSession.prompt(default=...)`), so the user can edit it, submit it, or clear it with Ctrl+U. Auto-submitting it was the old behaviour, and it silently started a new turn from a mid-sentence remark the user had typed to redirect an answer they had already received. The Rich fallback (`Prompt.ask`) has no buffer to pre-fill, so there the same text becomes the prompt's default and a bare Enter accepts it. `_steer_inject` still drains at the tool seam and is the only path that feeds a line to the model directly.

This stays deliberately **not** prompt_toolkit: nothing is echoed to the terminal, the partial line is only surfaced on the footer's dedicated input row (`❯ <text>` while typing, `↳ queued: <text>` once submitted; the stage spinner and the thinking indicator live on the hints row below it, never on this one), and there is no history or completion. Keeping it out of stdout means no second writer on the cursor and no risk of corrupting the stream.

The buffer is a real, if small, **line editor**: the caret can sit anywhere in the line, and text is inserted, deleted and killed *around it*. `Backspace`/`Ctrl+H` and `Delete`/`Ctrl+D` delete on either side; arrows and Home/End move it, as do the readline aliases `Ctrl+A`/`Ctrl+E`/`Ctrl+B`/`Ctrl+F`; `Ctrl+W` and `Ctrl+Left`/`Ctrl+Right` move by word; `Ctrl+K` kills to the end; `Ctrl+U` **clears the whole line** rather than readline's kill-to-start (the field holds one steering line, and the key is the panic button). `SteerInput.caret()` publishes the position alongside `line()`, and `_edit` notifies the frontend only when something actually moved, so a no-op keypress does not redraw the row.

Two encodings have to be decoded, because the kitty protocol is pushed at REPL start and *stays* pushed: the legacy `CSI D` / `CSI 1~` / `ESC O H` spellings that a terminal ignoring the protocol sends, and the protocol's own `CSI 1;129D` (Left with num_lock) and `CSI 7;129~`. `_nav_action()` is the single table for both -- an unknown sequence stays swallowed, exactly as before, so a function key still cannot leak its bytes into the line. `ESC <key>` that is not a sequence is no longer dropped along with the ESC: a stray Escape used to eat the character that followed it, and the read loop now clears a stale escape state on its select timeout so a lone `ESC` cannot swallow a keystroke arriving later.

That row is an **input field**, so it renders a prompt marker and a block cursor (`❯ █`) even when nothing has been typed yet, and `Agent._footer_input()` drops the caret — never the marker alone — while steering is not actually capturing (`OutputAdapter.steer_active()`, which is False while an `ask_*` question or a subprocess owns the tty); with nothing typed and nothing queued, the row then goes blank rather than inviting keystrokes into a buffer nobody is reading. The terminal's own cursor cannot be used for this: it has to stay where the streamed answer is being written. The caret is therefore a cell drawn from the palette, one visible column wide, **painted over the character it points at rather than spliced in beside it**: inserting a cell pushed the rest of the line one column right every time the caret moved, which is not how a terminal or `readline` behaves. `footer.block_cursor(under)` builds it in its two forms — `footer_sgr()["cursor_over"]` over a character (reverse video, so the letter stays put inside the white block and is drawn through it, knocked out in the terminal's own background colour, which is the one colour the palette cannot know) and `footer_sgr()["cursor"]` past the end of the line, where there is no character to cover and the cell takes one column of its own.

`footer.steer_window()` is what makes the caret *visible* wherever it is, and it is the part that is easy to get subtly wrong. The old rule — truncate from the front, caret always last — stopped being right the moment arrow keys could move it. The window now reserves one column for the caret cell and one per `…` it actually draws, is centred on the caret (keeping the text *before* it, which is what is being edited), and only then measures the markers against the budget. That reservation stays as it was even though a caret sitting on a character no longer consumes a column: the surplus is one column of slack, whereas a budget that assumed the overlay would wrap the row on the one caret position that does need the column (the end of the line). `tests/test_footer.py::TestSteerWindow` sweeps every caret position on a long line across several widths and asserts the invariant that no other test can see: text + markers + caret never exceed the budget, and the caret never falls outside the window. `tests/test_footer.py::TestBlockCursor` pins the cell itself (one column, its own reset, the character kept inside it), and `tests/test_agent_stages.py::TestSteeringInputRow` pins the row-level consequence: the row's width does not change as the caret moves within the line. Ordering in the row is typed text → queued line → bare marker, so a queued follow-up is not hidden by an empty input field.

It clears `ICANON` and `ECHO` but deliberately **keeps `ISIG`**. With `ISIG` off the kernel never turns Ctrl+C into SIGINT: the reader thread would just see a literal `0x03` byte and set a flag, which the turn does not check while it is blocked in `router.chat()` or inside a tool — so Ctrl+C would silently do nothing during exactly the phases it is most needed. Keeping `ISIG` on means Ctrl+C raises `KeyboardInterrupt` in the main thread, which `core.py` already unwinds (`TurnResult(cancelled=True)`). `0x03` is dropped in `_handle_byte` as a belt-and-braces measure.

Lifecycle hooks in `agent/output.py`:

- `PromptHistory` (in `agent/history.py`) wraps `prompt_toolkit`'s `FileHistory` and filters lines whose first character is `/` out of `load_history_strings()`. Commands stay on disk; only what <kbd>↑</kbd> navigates is filtered, because commands cluster at the ends of a session and push real prompts out of reach.
- `RichOutputAdapter.steer_start/stop/take/take_all/ack/line/pending` — the real implementation; the protocol, `TuiOutputAdapter` and `IpcOutputAdapter` get no-op defaults. `take_all` drains everything at once (injection seam); `ack(text)` removes one line by value, which is how the remote path confirms delivery.
- `footer_update(status_line, input_line)` takes the status line and the steering input as two separate arguments; they are drawn on two separate rows by `agent/footer.py`.
- `footer_spinner(text)` starts/stops the footer's own animation for a stage label, drawn on the right of the key-hints row. `_spinner()` returns `None` while the footer is armed, so `spinner_prompt`/`spinner_thinking` stay `None` in that case — ownership of the label is tracked by `_footer_spinner_mine` instead, so only the stage that started a spinner clears it.
- `footer_thinking(active)` shows/hides the `💡 Thinking...` indicator, on the right of the same row. `Footer.set_thinking` redraws it on change and drives the animation thread when it is the only indicator around, and `Footer.start` clears it, so a turn that ended mid-reasoning cannot leave it stuck on the next one.
- `steer_paused()` — a context manager that suspends the reader while the terminal is handed to something else (`run_subprocess`, `ask_choice`, `ask_float`; `run_subprocess` additionally tears down and restores the scroll region). It re-arms the reader **only if it was armed on entry**: between turns the agent calls `steer_stop()`, so a command like `/config edit` or `/edit` runs with the reader already disarmed and prompt_toolkit owning the tty. Re-arming unconditionally would leave two threads reading the same fd, leave the tty in cbreak mode after the editor exited, and silently drop most keystrokes into a steering buffer nobody drains. On the way out it fires `on_change` once, because the row loses its caret (`steer_active()` is False) while the reader is down and would otherwise stay caret-less until the next streamed chunk. **`ask_confirm`/`ask_string` no longer go through it** — see the focus rule below.
- **`SteerInput` has `suspend`/`resume` as well as `stop`, and they are not the same call.** `stop()` is the end of a turn and drops the partial line; `suspend()` is an interruption and must not. They were one method (`suspend = stop`), so a tool asking for confirmation — or an editor, or a subprocess — cleared a half-written steering line, and the row came back empty once the tool had run. `test_steer.py::TestSteerPausedKeepsTheTypedLine` pins it. The rule the two encode: Enter submits and Ctrl+U clears; nothing the agent does to get the tty back is either.
- `Footer` writes are serialized with a `threading.Lock`, since status updates now come from the main thread and the steer reader.
- Disabled with `agent.steer_midturn: false` in `config.yaml`; a silent no-op when stdin is not a tty.

### Answering a tool's question without losing the keyboard

A tool that needs permission (`run_command`, `fetch_url`, the file tools' session boundary) asks through `OutputAdapter.ask_confirm`. Handing the tty to `readline` for the duration is what the old code did, and it produced a bug with no visible cause: the user was mid-sentence in the steering line, the question appeared, and **the next character they typed was swallowed as an answer to a question they had not seen yet**. Any modal alternative has the same defect — a mode the *agent* switches on its own is one the user's fingers cannot know about.

So the rule is: **while a turn runs, the steering line keeps the keyboard.** A question never takes it.

- `RichOutputAdapter._ask_steered()` uses the steering reader (and never `steer_paused`) when a reader is **armed** and the footer is **active**; otherwise the Rich prompt is still the right one — between turns (`/model`, `/edit`), over IPC, and without a terminal.
- `SteerInput.ask_question(kind, message, default)` blocks on a `threading.Event` in the asking thread (the turn's own thread, inside a tool), sets `SteerInput._question`, and returns `"yes"`/`"no"`, the typed text, or `None`.
- **Tab is the focus key** — and the *only* way onto a question when the line has anything in it. `_toggle_focus()` moves between `_focus == "line"` and `"ask"`; it is free because `0x09` was an ignored control byte, and the kitty protocol's `CSI 9 u` (plus legacy `CSI Z`) is decoded by `_is_tab_sequence()`. A lone Escape (the read loop's timeout) and `Esc <char>` both return to the line. While focused, `y`/`n` answer a confirmation, Enter takes its default, and a string question gets the same line editor as the steering line (`_edit` dispatches on the focus; `_apply_action()` mutates whichever buffer is live).
- **An empty line starts focused**, so a fresh prompt costs one keystroke instead of three. `ask_question()` picks the initial focus from what the user has in flight: nothing typed *and* nothing queued means there is no text to protect, so the question takes the keyboard immediately; a partial line — or a queued follow-up, which means the user is actively steering this turn — keeps it. The rule lives in one place (`ask_question`), and the footer follows it: `set_question_focus()` (called from the on_change wrapper in `RichOutputAdapter.steer_start`) swaps the hints row between "Tab to answer" and "Tab/Esc back to the line".
- **Notice is mandatory**, because silence is the actual bug. `Footer.set_question()` emits BEL and turns the key-hints row into `❓ <question> [y/N]  |  Tab to answer, Esc to leave it`. That row is the footer's own, so no geometry changes and the steering row is untouched — the user can see their text was not lost. The question carries its **accepted answers** (`[y/N]`, capitalised letter = the Enter default; `(default)` for a string question), built by `_ask_steered` and drawn dim after the text: a one-row question is the only place the keys can be named, and the width budget reserves their columns before truncating the question.
- While focused, the *input* row shows the question's answer field with the caret (`Agent._footer_question_input`, `OutputAdapter.steer_focus`/`steer_answer`). One row cannot honestly represent two editable fields, so the row is borrowed, not shared. Tab gives it back.
- `SteerInput._resolve()` clears the question and the focus in one step and wakes the asker; `_cancel_question()` runs from `_disarm()`, so a turn that ends or is interrupted with a question pending answers it as declined (`None`) instead of hanging the tool forever. `Ctrl+C` while waiting re-resolves in the `except BaseException` branch, for the same reason.
- `ask_choice` and `ask_float` are **not** converted: a selectable list needs more than one row, and both are configuration-time (between turns) rather than mid-turn questions.


A submitted line normally reaches the model at the *next tool-loop seam*, not at the end of the turn. The seam is the single point in `Core.run_turn` where the loop is about to call the LLM again after a tool batch; `inject_callback` is polled there, and every pending line is drained at once and appended as a `user` message plus a `memory.add_chat_exchange`, so it persists and counts tokens like any other user message.

Ownership differs by mode, because the queue lives in the client but the turn lives wherever it was started:

- **local** — `Agent._steer_inject` pops the client's FIFO (`SteerInput.take_all`) and announces each line as it leaves.
- **remote** — the client sends `INJECT(after_tool)`; the server queues it (`WisemonkeyServer._injections`) and its injection seam emits `Event.INJECTED`; the client pops its own copy on that event (`Agent._handle_injected`). `BETWEEN_TURNS` and `INTERRUPT` are rejected server-side — the first needs no queue, the second is unimplemented.

In both modes the line stays in the client FIFO until delivery is confirmed, so a turn that ends before another tool call loses nothing: the leftover is pasted into the prompt by `_steer_requeue` as editable text rather than run. A new turn also clears the server queue, so injections never leak across turns. A callback that raises is swallowed by `Core._drain_injections` — a UI failure to collect typed text must not abort a working turn.

### Images from tools (`tools/screenshot.py`, `tools/read_image.py`)

`execute_tool()` serializes dict results to JSON, so what `Core._tool_calls()` receives is usually a **string** even when the handler returned a dict. The result is parsed back (`json.loads`, dicts only) before the image/error branches — without that, `isinstance(result, dict)` was never true, the multimodal branch was dead code, and images reached the model as a raw base64 string it could not see. A dict-shaped `{"error": ...}` was never flagged as an error either. A handler returning a plain string or a JSON list is untouched.

An image result (`image_base64` + `mime_type`) becomes a multimodal `tool` message with an `image_url` data-URL block. The routers translate it per provider:

- **OpenAI/LM Studio/generic** — sent as-is (`image_url` blocks).
- **Anthropic** — `_adapt_messages_for_anthropic()` converts `image_url` blocks to `{type: image, source: {type: base64, ...}}` in **tool results and user messages** (the pending-image path attaches to user prompts too).
- **Ollama** — has no image blocks at all: `_chat_ollama()` extracts the base64 data out of the blocks into a separate `images: [...]` list on the message and flattens content to plain text.

`tools/read_image.py` loads an image file from disk and returns the same shape as `screenshot`, so both reach the vision decoder through the identical path. `tests/test_core_turn.py::TestImageToolResults` pins the parse-back, the multimodal block, the error flag and the plain-string pass-through.

### Streaming markdown (`agent/mdstream.py`)

Most constructs are rendered a line at a time, as soon as the line is
complete. Three are not, and all three are **held back** instead.

#### Tables

A table cannot be rendered line by line: its column widths come from *every*
row, and the
delimiter row that identifies a table at all arrives **after** its header. So a
line containing `|` is **held** rather than printed, until the next line proves
whether it is a header — a matching delimiter row starts a table, anything else
means it was an ordinary line after all. Once a table has started, every
subsequent line containing `|` is a row; the first that does not ends the table
and is then rendered normally. The cost is that a `|`-bearing line reaches the
screen one line late; the benefit is that a header is never printed in a shape
the finished table would contradict.

The header and the delimiter must have the **same cell count**. That is not
pedantry: without it, a thematic break (`---`) following any line with a pipe in
it becomes a one-column table. `_is_delimiter_row` takes the count as an
argument for exactly this reason. Fenced code is checked first, so a pipe inside
a fence stays verbatim, and `\|` is a literal pipe rather than a cell boundary.

The finished table is a Rich `Table` (`box.SIMPLE`, header in `accent-bold`,
border in `weak`), so it is laid out to the console width; cell contents are
inline-rendered, alignment comes from the delimiter's colons, and the column
count is the widest row so a ragged one cannot misalign what follows. A layout
failure falls back to printing the raw lines: a rendering bug must not lose
content.

`flush()` renders a table still open — `Agent._flush_md_stream()` calls it
mid-turn before tool output, and `_md_stream_stop()` at the end. That is the
right thing in both cases: mid-turn, the model stopped generating to call a
tool, so whatever rows arrived *are* the whole table.

`tests/test_mdstream.py` pins both halves: nothing of the table reaches the
console while it streams, and the whole of it does once it ends, plus the false
positives above (a lone pipe line, a thematic break, a mismatched delimiter
count, a pipe inside a fence).

#### Buffered code blocks

A fenced code block is held for a simpler reason than a table: highlighting is
a property of the *whole* block, not of one line of it, so the body is
accumulated (`_code_lines`) and handed to `rich.syntax.Syntax` in one piece when
the closing fence arrives (`_close_code()`). What makes this much less delicate
than the table hold-back is that the language is known **the moment the fence
opens** — only the body waits — which is why `Syntax` can be given a lexer name
that a half-read block could not supply. The opening marker is still printed
immediately; the closing one is printed *after* the body, since the code has to
sit between the two `───` lines.

`flush()` closes a fence that never closed, exactly as it closes a table: a
truncated stream still gets its code. The fence-marker line is not part of what
`_close_code()` draws — the caller emits it — so a block whose closing fence
never arrived simply ends without a lower marker.

The theme is **derived from the palette**, never named. `Syntax(theme="monokai")`
would be a two-line change and would drag in fifteen colours the agent has never
seen, which is the one thing `agent/palette.py` exists to prevent. So
`Palette.syntax_theme()` maps Pygments tokens onto fields the palette already
has — keywords and types to the accent blue, strings to `ok`, numbers to `warn`,
comments to `faint`, function names to the saturated `blue` — and the block
background is `bar_bg`, the same surface the inline `code` style sits on.
`SyntaxTheme` is an ABC with two methods and no state, so it is subclassed
inline; the lookup walks `token.parent` so `Name.Function` beats `Name` without
either having to be enumerated exhaustively. `_syntax_theme()` builds it once.

An unknown lexer name, or a layout failure, falls back to printing the raw lines
in the `code` style — the same rule as the table: a rendering bug must not lose
content.

#### Setext headings

`Sub` followed by `---` is an **H2**, not a paragraph cut in half by a thematic
break — and until the line below arrives, the two are indistinguishable: a `---`
is a setext underline *and* a horizontal rule, and only its predecessor decides
which. So an ordinary paragraph line is held back **one line** (`_para`), and
the line that follows resolves it: a setext underline (`_setext_level`, `=+` for
H1 or `-+` for H2) turns it into a heading, anything else means it was prose and
it is emitted then, with the current line re-processed from the top (and
possibly held in turn).

This is the cheapest of the three hold-backs — one line, not a whole block — and
it only costs a line of latency, because the deciding line is the very next one.
Two consequences are worth knowing:

- `_could_be_setext_text()` is what makes it affordable. Only a line that could
  plausibly *be* a heading's text is held; a fence, an ATX heading, a list, a
  quote or a rule is emitted the moment it arrives, so the hold never applies to
  block structure, only to prose.
- **The table check still wins.** A `|`-bearing line is offered to the table
  first, and `|---|` is a delimiter row before it is ever a setext underline;
  with no table the line falls through to the same paragraph hold. A one-column
  table whose delimiter is a bare `---` is therefore still a table.

A multi-line paragraph underlines only its **last** line, where CommonMark would
make the whole paragraph one heading — the earlier lines were emitted as prose
before the underline arrived, and nothing is ever rendered twice.

`flush()` emits a paragraph line still held, exactly as it closes a table or a
fence: the line was prose, its underline simply never came.

#### The inline scanner

`_render_inline()` is a flat regex scanner, and a few constructs need care
around it:

- **Backslash escapes.** Markdown makes any ASCII punctuation after `\`
  literal (`\*` is a star, not emphasis), but a flat regex cannot be told to
  skip one character. `_protect_escapes()` swaps each escaped punctuation
  character for a private-use sentinel *before* scanning — one character for
  one character, so offsets do not shift — and `_restore_escapes()` puts the
  punctuation back in every piece of text appended to the `Text`.
- **Images.** `![alt](url)` has its own alternative *before* the link one, so
  the `!` is consumed instead of leaking through as a stray literal. It
  renders as its alt text and source, styled like a link (empty alt → the
  word "image"). The alternatives use **named** groups: the image added two
  groups, and the positional `group(7)` would otherwise have come to mean
  something else.
- **Task lists.** `- [x]` / `- [ ]` is recognised in the list branch of
  `render_line()` *before* inline rendering, which would otherwise leave the
  `[x]` as literal text, and drawn as `☑` / `☐`.
- **Code fences** are matched by `_fence_match()`: three or more backticks
  **or tildes**, and a closing fence must use the same character for *at least*
  the opening length and carry nothing after it. That is what lets a block
  opened with four backticks contain a line of three — the reason a code
  sample about code fences is written with four — and a tilde fence contain a
  backtick one.

### Chat memory rolling window (`agent/memory.py`)

`ChatMemory` supports a turn-based rolling window via `agent.memory_rolling_window_turns` (default `0` = disabled). When > 0, only the last n exchanges (a user message plus everything after it until the next user message) are kept; older exchanges leave the live history. Trimming happens after each `add_exchange()` and at load time (reconciling a lowered setting), before the token-cap compaction, which remains as a backstop.

Trimmed entries are **never destroyed**: both `_trim_to_window()` and `_trim()` append what they drop to `chat_archive.jsonl` in the session directory (`ChatMemory._archive`). That file is append-only, is never read back into the prompt, and never affects token accounting or window state — it exists purely so the user can recover anything that aged out. Archive write failures are swallowed: the archive is a convenience, not state the agent depends on. Note that `_clear()` / `/history-clear` and `drop_last()` (used by `/edit`, `/retry`, `/undo`) are deliberate user actions and still remove entries without archiving.

### Tool System (`agent/tools.py` + `tools/`)

Tools are defined using the `@tool(name, description, parameters)` decorator. They are auto-discovered on startup. Each tool file in `tools/` contains one or more decorated handler functions.

**Malformed tool arguments are a tool error, never a crashed turn.** A model can emit a truncated or invalid `arguments` string (a bare `{` is common). `Core._tool_calls()` parses the arguments *before* calling the handler; a `JSONDecodeError` becomes a `tool` message carrying the error plus the raw text, recorded in chat history like any other result, and the loop continues so the model can re-issue the call. The router's Ollama adapter uses the same tolerance when re-serializing past calls. Without this, the parse error propagated to the turn handler and printed a misleading `Error sending prompt: Expecting property name enclosed in double quotes...` — the prompt was never the problem, the model's output was. `tests/test_core_turn.py::TestMalformedToolArguments` pins that the turn completes, the handler is never called, and the error reaches both history and the result callback.

`read_file` reads a *window* of a file. Three optional parameters:

- `max_lines` — at most N lines, like `head`. Keeps the tool result small and avoids flooding the chat history.
- `offset` — a 1-based line to start at, like `tail -n +N`. The skipped prefix is streamed past, never buffered, so a window near the end of a large file does not load it.
- `show_line_numbers` — prepend numbers, always at their **real** positions in the file and padded to the width of the file's line count. Numbering a window 1..n would make the numbers useless as an anchor for a later edit.

`offset` and `max_lines` compose as a window (start, then how many): `offset: 700, max_lines: 90` is lines 700-789, not 0-89 and not an empty range. Either may be omitted for "no limit" on that side.

Every result carries `start_line` and `end_line`. When the file was not returned whole it also carries `truncated`, `total_lines` (the file's real length, not the window's) and `shown_lines`. `offset` accepts a string, since models send numbers as strings; a negative `offset` is ignored rather than read as `tail -n -N`.

`patch_file` also has two modes, both line-based:

- **Text mode** (default) — `old_string` + `new_string`. Matching is whitespace-tolerant: *trailing* whitespace is ignored, leading indentation is not, so a block retyped by hand still matches. It must occur exactly once; if it occurs more than once, `start_line`/`end_line` narrow the search to disambiguate.
- **Line mode** — `start_line` (+ optional `end_line`) with no `old_string`, and `new_string` replaces exactly those lines. This is the mode that removes the re-read round trip: the characters do not have to be right, only the line numbers. `start_line = total_lines + 1` appends.

In text mode `start_line`/`end_line` are a search *window*, not a replacement range; the two are different parameters for different jobs, and `end_line` is inclusive. A window that excludes the real match reports where the text actually is rather than claiming it is gone. Both modes write atomically and report the line numbers changed; `new_string: ""` deletes.

`search_content` takes a literal substring by default and a **Python regex** with `regex: true`, so a pattern like `^def ` or `self\.\w+ = ` needs no shell quoting, and `^`/`$` are per-line anchors (`re.MULTILINE`). Metacharacters in a default literal query stay literal, so `config.yaml` matches itself. An invalid regex is an error, never a silent fallback to a literal search: a query that looks like a pattern and fails to compile is a mistake worth reporting, not something to quietly reinterpret. `multiline: true` matches across newlines and requires `regex`.

`max_results` (default 500) is reported in `omitted`, and the rendered `content` says how many matches were dropped. The cap used to slice silently, so "Found 500" could not be told apart from "Found 5000" — a caller would conclude the pattern is rarer than it is.

`spawn` / `poll_job` / `kill_job` (`tools/jobs.py`) run a command in the background. Use them for work that outlasts the turn — a test suite, a build — and `run_command` for anything short, since its `timeout` is all-or-nothing: either the command finishes inside it or you get nothing and have to guess how long to sleep.

Output goes to a **temp file, not a pipe**. A pipe is a fixed buffer that blocks the child when nobody is reading it, so a job meant to outlive the call that started it would deadlock against its own output. `poll_job` returns only what appeared since the previous poll, and a finished job stays pollable afterwards — the common shape is "is it done? yes — what did it say?", and a registry that forgets the job on exit answers the second half with "no such job". `all_output: true` re-reads from the start.

`output_bytes` is what the job has written **in total**, not what this poll returned; `omitted_bytes` is what is still unread and waiting for the next poll. A per-poll cap of 20k characters is what makes polling a chatty job affordable, and the two fields keep a truncated tail from reading like a complete one.

The child gets its own **process group**, so `kill_job` signals the whole group: a shell pipeline does not leave its second half running after the first half is dead. `kill_job` returns the output produced before dying (a killed test run still says which test failed) and, with `force: true`, uses `SIGKILL` for a command that traps `SIGTERM`. A process that ignores `SIGTERM` is reported as still running rather than claimed as killed. Jobs live in the agent's process and are killed by an `atexit` hook, so a job cannot outlive the session; the last 8 finished jobs are kept (logs included) and older ones reaped.

#### Confirmation policy (`tools/terminal.py`, `tools/network.py`, `tools/files.py`)

A tool asks the user before it does something irreversible or that reaches
outside the session. The prompt is always `output.ask_confirm(...)` (so it works
identically in the REPL and the IPC/daemon path), never a bare
`input()`, and a decline returns a dict carrying `user_cancelled: True` plus an
`error` that tells the model to explain itself rather than retry.

- **`run_command`** prompts when `_confirmation_reasons()` returns anything:
  a dangerous pattern, a `timeout > 60`, a redirect into a system directory, or
  a path outside the session. That last check is `_outside_session_paths()` --
  a static, best-effort scan (`shlex.split`, then each path-like token expanded
  and resolved against the cwd), because no shell is run to expand the command.
  URLs and `$VAR` tokens are skipped, `KEY=value` is split, and bare names
  (`notes.txt`) are *not* candidates since they are relative to the cwd. A
  missed path only means a missed prompt, never a blocked command;
  over-flagging is deliberate, so a command that reads `/etc/hostname` prompts
  just as one that writes there does.
- **The session's open directories are `pasted/` and `tmp/`, and nothing else.**
  `_is_within_session()` counts the working directory plus two directories of
  the current session (`~/.local/share/wisemonkey/sessions/<name>`):
  `pasted/` (long prompts the REPL spilled to a file -- the user's own text)
  and `tmp/` (the scratch space tool subprocesses get as `TMPDIR`). Everything
  else in the session directory is **agent state reached through its own
  tool**, so a path to it still asks: `plans/` via `/plan-read`, `notes.json`
  and `user_profile.json` via the memory tools, `chat_history.json` written
  internally, the vector store via `search_knowledge`. Reaching those by path
  is reaching around the tool -- and the model has no business rewriting the
  history the agent is reading from. A sibling session's directory is outside
  too, `pasted/` included. Roots come from
  `Memory.pasted_dir`/`Memory.temp_dir` (`current_session_pasted_dir()`,
  `current_session_temp_dir()`) and never from a path pattern.
- **Scratch space is inside the session.** Every tool subprocess gets
  `TMPDIR=<session_dir>/tmp` (`tools.terminal._tool_env()`, used by both
  `run_command` and `spawn`), created `0700` on first use. A command that writes
  to `$TMPDIR` -- anything using `mktemp` or `tempfile` -- therefore lands in
  the session rather than in the shared, world-readable `/tmp`, so a literal
  path under it needs no prompt while a literal `/tmp` path still asks. Both
  roots are derived from the session and never hard-coded literals: the check
  stays one rule rather than a list of trusted locations to which `/var/tmp`,
  `~/Downloads` and the rest would be appended one at a time. A scratch
  directory that cannot be created is not a reason to refuse the command -- the
  child keeps the inherited `TMPDIR`.
- **Scratch space is inside the session.** Every tool subprocess gets
  `TMPDIR=<session_dir>/tmp` (`tools.terminal._tool_env()`, used by both
  `run_command` and `spawn`), created `0700` on first use. A command that writes
  to `$TMPDIR` -- anything using `mktemp` or `tempfile` -- therefore lands in
  the session rather than in the shared, world-readable `/tmp`, so a literal
  path under it needs no prompt while a literal `/tmp` path still asks. Both
  roots are derived from the session and never hard-coded literals: the check
  stays one rule rather than a list of trusted locations to which `/var/tmp`,
  `~/Downloads` and the rest would be appended one at a time. A scratch
  directory that cannot be created is not a reason to refuse the command -- the
  child keeps the inherited `TMPDIR`.
- **`fetch_url` / `web_search`** always prompt, because every call leaves the
  machine.
- **`send_mail`** always prompts, because a mail cannot be unsent. The
  credential is an environment variable named by `agent.mail.password_env`
  (never the secret in `config.yaml`), and `agent.mail.to` is an **allowlist**:
  a recipient the model chose itself is sent only after a confirmation that
  names it and says it is not in the list, because a fetched page plus a mail
  tool is an exfiltration path. Attachments go through
  `_guard_outside_session()` like any other path.
- **With no terminal, a question is a denial.** `agent.output.interactive()` is
  False when stdin is not a tty — a `-p` one-shot run, a sub-agent — and
  `ask_confirm` then returns False and says so instead of blocking on a prompt
  nobody can see (it used to raise `EOFError` out of the middle of a turn,
  which killed a sub-agent whose tool touched an outside path). `agent.unsafe`
  is the opt-out: the tools skip the ask entirely. `ask_string` returns its
  default on the same rule.
- **The opt-out is one flag**: `agent.unsafe` (`/unsafe`) skips all of these, so
  unattended runs stay possible. `run_command` additionally honours the internal
  `_skip_confirmation` argument, which `spawn` uses.
- **The file tools ask on the same boundary.** `read_file`, `write_file`,
  `patch_file`, `list_dir`, `find_files` and `search_content` each go through
  `_guard_outside_session()` (`tools/files.py`) -- one resolved check
  (`_is_within_session()`, symlinks included) rather than six hand-rolled
  `samefile`/`parents` tests that drift apart. A path outside the session asks
  once, naming it; a decline returns `user_cancelled` with a message telling the
  model to work inside the session or explain itself, never a bare failure it
  can retry past. The check sits *after* the tool's own argument and existence
  validation -- a typo still reports "does not exist" instead of asking about a
  file that is not there -- and *before* any side effect: `write_file` asks
  before `makedirs`, so a declined write leaves no directory behind. Reaching an
  outside path is therefore an explicit decision whichever tool names it;
  `run_command` was only ever the first tool able to reach one.

#### External tool hooks (`agent/hooks.py`, `Core._tool_calls`)

`agent.hooks` shells out to guard programs around every tool call, in both REPL
and daemon mode and covering MCP tools, because every call funnels through the
single `Core._tool_calls` seam. The protocol is byte-compatible with Claude Code
/ Codex (JSON on stdin, `hookSpecificOutput.permissionDecision` on stdout, exit
codes honoured), so an installed `dcg` and any existing Claude hook script work
unchanged: the config is a generic command runner, not a `dcg` integration.

- `pre_tool_use` groups run *before* `execute_tool`; a `deny` (or an `ask` the
  user declines) becomes a `tool` error message the model can react to, exactly
  like malformed tool arguments, and the loop continues. `post_tool_use` groups
  run after and are fire-and-forget: they see the result but cannot veto it, and
  their failures are swallowed so an audit hook cannot break a finished turn.
- A `matcher` is a regex over the **wisemonkey** tool name (`run_command`,
  `spawn`, ...); empty or `*` means all. Shell tools are presented to the hook
  under the Claude name `Bash` with the command in `tool_input.command`, which
  is what a stock `dcg` matches on.
- **A block is framed, and the frame is the point.** The text a guard emits is
  *not* the model's, and on the ordinary `✗ Tool X failed: ...` error line it
  read exactly like the agent reporting a failure of its own. So a blocked call
  reaches the frontend as a *provenance-tagged* result: `kind` is
  `output.HOOK_BLOCK_KIND` (`HOOK_DECLINED_KIND` when the user declined after an
  `ask`), `hook` names the guard, and `content` is the guard's own reason
  verbatim -- not the model-facing message, which carries instructions ("do not
  retry, explain the block") that are meant for the model. `agent.output.hook_notice()`
  builds the one framed `Panel`, so the title cannot drift between frontends,
  and it builds the body as `Text` rather than markup: a guard's reason is
  arbitrary text and its own brackets must not be reinterpreted as Rich markup
  (an unknown tag is dropped silently, mangling the message).
- A hook's name in that frame is its `name:` if set, otherwise the basename of
  its command (`hook_label()`: `/usr/local/bin/dcg` -> `dcg`, skipping a leading
  interpreter so `python3 /opt/guard.py` is `guard`). Display only, so it errs
  towards something readable rather than failing.
- Failure policy is pinned in `agent/hooks.py`, not scattered: a hook that
  **cannot start** fails open (a broken install warns, it does not refuse every
  call -- exit 127 is a non-blocking error per Claude's contract); a hook that
  **hangs past `timeout` or prints garbage** fails closed, because it has not
  cleared the call. `fail_open: true` on a handler inverts the second case.
- `agent.unsafe` silences wisemonkey's own confirmations but **not** hooks: a
  handler runs under unsafe unless it sets `honor_unsafe: true`. The default
  keeps a security hook from being switched off by a flag it never asked to
  respect.
- The group set is parsed once per session and cached; `Core.reload_config()`
  drops the cache (`self._hooks = None`) so an edited `agent.hooks` block takes
  effect on the next tool call. `_hook_groups()` reads the cache with `getattr`
  because a `Core` built through `__new__` (tests, harnesses) never runs
  `__init__`.
- `tests/test_hooks.py::TestRealDcg` drives the genuine `dcg` binary when one
  is found (`DCG_BIN`, or the usual checkout/`PATH` locations) and is skipped
  otherwise, so CI stays hermetic while the wire shape stays pinned against the
  real thing. Verified against dcg v0.15.3: a `Bash` payload with no `turn_id`
  is classified Claude-compatible, so a destructive command returns the
  structured `hookSpecificOutput` denial on exit 0 and a safe one is silent.

### Heartbeats (`agent/heartbeat.py`)

A heartbeat runs a configured prompt on an interval. It is scheduled by a
daemon thread inside `wmk -d` -- the only process that outlives the interval --
and each beat is a **separate `wmk -p` process** in session
`<session>::heartbeat`.

The process boundary is not a convenience, it is the design:

- **`Memory` is a singleton.** A second session cannot live inside one process
  without swapping the shared instance's chat history around a beat, which works
  until the first exception leaves it swapped.
- **A turn while nobody is watching is a second writer on fd 1.** The terminal
  belongs to the idle `prompt_toolkit` prompt between turns; a turn started in
  the daemon would contend with it for the cursor, which is the invariant the
  whole footer design protects.
- **Unattended means deny.** `agent.output.interactive()` is False under `-p`,
  so a tool that wants permission is refused rather than asking a human who is
  not expecting the question. The daemon's client would have answered it, on a
  prompt the user never opened.

The cost is that a beat does not see the user's session: its own directory means
its own notes, chat history and vector store. That isolation is also what keeps
beats out of the user's rolling chat window.

Scheduling is a monotonic deadline (`next_at`) recomputed **from now** after
each beat, so a laptop that slept for ten hours produces one beat on wake rather
than one per missed tick. The loop wakes every `POLL` (0.5 s) and re-reads
`agent.heartbeat.*` from the shared `Config` each time, which is why
`/heartbeat on|off|every ...` takes effect without restarting the daemon and why
`stop()` returns promptly. Everything that could hang is bounded: `timeout`
kills the beat's process group via `subagent.kill_process_group` (the same
group-kill the sub-agents use), and `on_busy: skip` drops a beat that comes due
while a turn holds `_turn_lock`.

`mode` is `notify` (one line in the attached REPL) or `quiet` (log only). There
is deliberately no `stream`: the beat is another process, so its output cannot
be streamed into a terminal the REPL owns. `notify` is delivered as an
`Event.OUTPUT` from the daemon, which the client's reader thread **queues**
(`Agent._handle_idle_event`) instead of printing -- writing to the terminal from
that thread would corrupt the line being typed. `Agent._flush_notices()` prints
it at the top of the REPL loop, before the prompt takes the tty back.

A beat is reported by **exit code**, so a failed turn inside `-p` had to become
one: `_run_once_local`/`_run_once_remote` set `Agent.last_turn_error` and
`__main__` exits 1 on it. Without that, a heartbeat whose model endpoint was
down reported success every time.

### Unattended tasks (`wmk --task`)

`wmk --task "<goal>"` runs a **sequence of turns** in one process until the goal
is declared finished. A single turn cannot carry a long job: it ends the moment
the model emits a text answer, and a turn boundary is what gives the driver a
place to look at the state and decide whether to go again.

- **State is the plan file, not the transcript.** Each iteration after the first
  sends a short continuation prompt: the goal restated verbatim plus the path of
  the newest file in `$SESSION_DIR/plans/`, which the model maintains with the
  ordinary `save_session_plan` / `update_session_plan_content` tools. Restating
  the goal is what survives `agent.max_chat_history` compaction -- the summary
  that replaces the older turns does not reliably keep it.
- **The stop signal is a file, not a phrase.** `tools/task.py::finish_task`
  writes `$SESSION_DIR/task_result.json` (`status`: `done` | `blocked`, plus a
  `summary`), and the driver reads it after every turn. `TASK COMPLETED` in the
  answer is accepted too, but strictly: only when it is the whole of the last
  line, because "I will write TASK COMPLETED when done" is the same string. The
  prose sentinel cannot express `blocked`, which is why the tool is primary.
- **The unattended rule lives in the system prompt**
  (`agent/task.py::UNATTENDED_NOTICE`, added by `Core._build_system_prompt` when
  `Core.unattended` is set). Repeating it per turn would put it in the part of
  the prompt that compaction summarises away.
- **One turn, one failure, stop.** After each `_run_once_local` the driver
  checks, in order: the recorded outcome, `last_turn_error`, an `incomplete`
  stream (a fragment is not an answer -- continuing would build on text the
  model never finished), `cancelled`, the sentinel, and finally the wall clock.
  The caps are `agent.task.max_iterations` (25) and `agent.task.max_seconds`
  (3600); hitting either is a failure, not a success.
- **Its own session** (`<session>::task`) and **a local Core**
  (`Agent(attach_remote=False)`): the multi-turn transcript never lands in the
  interactive history, and the unattended flag is on the Core, which a daemon's
  Core would not have. A daemon cannot run it for the same reason heartbeats
  spawn a process rather than run inside one.
- **Confirmations are denials** unless `agent.unsafe: true` -- `interactive()`
  is False for a non-TTY run -- so `wmk --task` warns at startup when unsafe is
  off. The warning is not an opt-in: `unsafe` stays the user's decision.
- Exit code is 0 only for `done`; `blocked`, the caps, and every error exit 1.

### Chat memory accounting

`ChatMemory` tracks `total_tokens` and triggers `/history-compact` when it exceeds `agent.max_chat_history`. `total_tokens` is computed by tokenizing the exact rendered history returned by `get_formatted(timestamps=False, width=0)`, including tool-result truncation and compact adjacent tool call/result blocks. Recount after changes to stored exchanges, loading, trimming, or clearing. Both `get_formatted()` and `exchange_info()` (the per-interaction timestamps and sizes behind `/history-info`) render through the one `_render_history()` helper, so keep this accounting in sync with that renderer if its output changes.

`num_exchanges` means *exchanges* on both ends of the history. `get_formatted()` slices with `_newest_cutoff()`, the mirror of `_oldest_cutoff()`: `0` or an over-large count means "everything", and entries before the first `user` message (a summary from an earlier compaction) come with the oldest part rather than off the front. Slicing stored entries instead lands mid-turn, which is how `/history 3` came to print two tool calls and an answer with no question in sight. The conversational path groups turns with `conversational_turns()`, which carries those leading entries in a `leading` bucket whenever the slice reaches back to the oldest exchange — the same rule as `_newest_cutoff()` — and `conversational_count()` counts questions rather than buckets, so a heading never claims one more interaction than the history holds.

`/history [n]` prints turns, not entries: `n` is a count of prompts, and the panel is the conversational view (`roles=CONVERSATIONAL_ROLES`), so tool calls and results stay out of it and each turn is its prompt plus its final answer. It is the same reduction the startup recap uses, which is why one renderer serves both.

`/history-compact [n]` summarizes in place: no argument summarizes every interaction **except the most recent one**, so the task being worked on stays in the live context, while `n` summarizes and replaces only the **oldest** *n* interactions, keeping the newer ones (an explicit `0` or an over-large `n` means "all"). `get_formatted_oldest()` and `replace_oldest()` share the `_oldest_cutoff()` helper so the slice that is summarized is exactly the slice that is replaced; the cut includes any leading entries before the first `user` message, so repeated partial compactions fold a previous summary into the next one instead of stacking summaries. Replaced entries go to `chat_archive.jsonl`.

### API key resolution (`agent/router.py`)

Wisemonkey is typically driven through routers (OpenRouter, OpenCode, a local vLLM) that all speak the OpenAI dialect but each want their own key. A single global key variable is therefore the wrong shape: it must be rewritten on every provider switch (so it ends up in shell history), and one endpoint's key would be sent to another the moment the provider changed. `_get_api_key()` is instead an ordered, per-provider chain, first non-empty wins:

1. `model.api_key_env` — an environment variable **name** from `config.yaml`. Explicit always wins. It is a name and never the key itself, so `config.yaml` stays safe to share or commit; the key lives in the environment or `.env`.
2. `WM_API_KEY_<PROVIDER>` — namespaced per provider (`WM_API_KEY_GENERIC`, `WM_API_KEY_OPENAI`, `WM_API_KEY_ANTHROPIC`). This is what actually solves the router case: several endpoint keys coexist without any of them moving.
3. The provider's conventional variable — `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`. This step is what keeps the `openai`/`anthropic` SDKs' own auto-discovery and every existing user setup working.
4. `WM_API_KEY` — a generic fallback, tried **last** for every key-bearing provider.

Local providers (`OLLAMA`, `LMSTUDIO`) resolve to no chain at all and get a `dummy` key. `api_key_candidates()` is the single definition of the order and is also what the missing-key error and `get_status()` render, so the message names every variable actually tried instead of guessing one. Two invariants the tests pin: only step 4 is shared (so `WM_API_KEY_GENERIC` never satisfies an Anthropic request), and an empty value anywhere in the chain is skipped rather than treated as a stop.

Do not collapse the chain into one variable, and do not cache the resolved key on the router: the point of the design is that switching `model.main.provider` / `model.main.base_url` re-resolves correctly.

### The endpoint is one decision (`agent/commands.py`)

`/model` configures a whole endpoint: URL → provider → key variable → model, with `/url` as an alias for the same flow. URL, provider, key and model are not four independent settings. OpenRouter, OpenCode and a local vLLM are all `generic` but need three *different* keys, and the key belongs to the endpoint, not to the model — switching from `deepseek-v4` to `gpt-5.1` on OpenRouter must never touch `api_key_env`. Asking for the URL first also decides what else is relevant: a local endpoint (`api_key_candidates` returns `[]`) asks no key question at all.

Two details worth preserving:

- `_match_provider_url()` returns `None` for an unknown host, while `_detect_provider()` collapses to `GENERIC`. The command needs the distinction: a **known** URL (`api.anthropic.com`, `localhost:11434`) decides the provider with no question — asking is how an Anthropic key ends up being offered to a generic host — while an **unknown** host must ask, defaulting to `generic`.
- `@cmd` registers the handler and returns `None`, so no command function name survives the decorator. Both `/model` and `/url` therefore delegate to the plain `_configure_endpoint()`; calling the decorated name raises `TypeError: 'NoneType' object is not callable`.

`/config` runs the merged flow exactly once (it used to run `/url` and then `/model`, asking for the URL twice).

The key step is a **choice list**, not free text. For an OpenAI-compatible host the variable name is genuinely arbitrary — one per endpoint — and having to recall it is the failure mode, so the options are the host's conventional name first (`suggest_key_env()`, matched longest-fragment-first over `_HOST_KEY_HINTS`), then the resolution chain, then whatever is already configured; variables actually present in the environment are marked `(set)`. `suggest_key_env()` is advisory only and never enters `api_key_candidates()`, which is the single definition of the order. "Auto-detect" (empty) stays the default so existing setups are unaffected.

### Reasoning / thinking effort across providers

One config vocabulary (`model.thinking.effort`: `none, minimal, low, medium, high, xhigh, max`) meets three providers with different dialects, so each path translates it separately:

- **OpenAI / generic** — `reasoning_effort` in `extra_body`, sent only when thinking is actually on. `none` is a valid value in the OpenAI spec (gpt-5.1+), but it is a 400 on older models and on strict OpenAI-compatible proxies, and the same config key feeds LM Studio/vLLM/OpenCode, so the field is **omitted** instead of sent as `"none"` — omitting is the only value every endpoint accepts.
- **Ollama** — a *top-level* `think` param (`bool | "low" | "medium" | "high"`), **not** an entry in `options`. `options` is serialized through the Pydantic `Options` model, which has no such field, so putting `reasoning_effort` there is silently dropped and Ollama thinking never turns on.
- **Anthropic** — no ladder at all: an absolute `budget_tokens`, and `max_tokens` is *derived* from it (`max(8192, budget + 4096)`) because the API requires `budget_tokens < max_tokens`. A fixed `max_tokens` makes every budget above it a guaranteed 400.

`_clamp_effort(effort, allowed)` snaps a *known* config level to the nearest one a provider accepts, up or down — asking for more than a provider has caps at its ceiling rather than silently meaning "off". An unknown value (a vendor extension like `ultra`) passes through untouched so an endpoint that does understand it still receives it.

`reasoning_content` must be echoed back on the assistant message for DeepSeek-style thinking mode (`Core._tool_calls`), and stripped on the Anthropic path (`_adapt_messages_for_anthropic`), whose SDK rejects unknown message keys and whose thinking blocks are signed and cannot be reconstructed from text.

### Colour (`agent/palette.py`)

`agent/palette.py` is the single source of truth for every colour the agent draws. Four frontends consume it, and **each is generated from the same fields**, so they cannot disagree:

| consumer | method | why it is not shared directly |
|---|---|---|
| Rich output | `rich_theme_dict()` | style *tags* (`[weak]`, `[patch-add]`, ...), not values |
| REPL prompt | `prompt_toolkit_dict()` | prompt_toolkit needs literal hex, not Rich style names |
| Sticky footer | `footer_sgr()` | the footer writes raw escape sequences and never goes through Rich |

The rules the palette encodes, each of which fixed a real defect:

- **One identity hue, stepped by weight, not by hue.** `blue` / `blue_mid` / `blue_dim` are what distinguish `user` from `accent` from `tool`. They used to be three near-identical blues (`deep_sky_blue3` for both `user` and `accent`), so your prompt and the model name were visually equivalent for no reason.
- **Orange means warning and nothing else.** `agent` used to be `orange3` while `warn` was `orange_red1`, so a warning read as though the agent itself were complaining. `agent` is now dim blue: it is chrome, not a speaker.
- **`patch-add`/`patch-remove` are the same green/red as `ok`/`error`.** They were `green` and `red` against `chartreuse4` and `bold red` — two greens and two reds doing one job each.
- **`path` is foreground-only.** It was `#999999 on #252525`, which drew a dark rectangle around every path and every `$ command` in a light terminal.
- **Yellow is keycaps only.** Keycaps are the one place a hue that means nothing semantic is worth the contrast.

Roles (`agent`, `user`, `tool`, `path`, ...) are **properties**, not fields, so they cannot be assigned independently and drift apart.

Two failure modes this structure prevents, both of which were live:

1. **An undefined style tag renders silently.** `[server]` is used in `agent.py`, `tui.py` and `server.py` but was never in the theme; Rich drops unknown tags, so those lines rendered unstyled. `tests/test_palette.py` pins that every referenced tag resolves.
2. **A hard-coded colour outside the palette.** A repo-wide test rejects any stray `steel_blue3` / `grey39` / `deep_sky_blue3` in `agent/`. It found four real ones in `tui.py`, `output.py` and `commands.py` that the theme did not control.

Colours are truecolor hex throughout; Rich, Textual and the footer all downsample to the terminal's actual palette when it is not a truecolor terminal, so a hex value means the same thing in all three.

### Slash Commands (`agent/commands.py`)

Commands use the `@cmd(name, description, aliases)` decorator and are auto-registered. Each returns `(ok: bool, msg: str, content: str, markdown: str)`.

A command **cannot run a turn**: the frontend owns the turn loop, the emitter, the footer and the spinners. Commands that need a prompt to run instead set `Core.pending_prompt` and return; `Agent._take_pending_prompt` (local) or `CommandResultPayload.pending_prompt` (remote) picks it up and sends it as the next prompt, through exactly the same path as a typed one.

### Correcting a turn (`/edit`, `/retry`, `/undo`)

`ChatMemory.drop_last(n)` removes the *n* most recent **exchanges** from the tail, where an exchange starts at a user message and runs to the next one (so tool calls and results go with their turn). It never removes a fragment: a tool result left without its matching call would be malformed in the prompt. `n <= 0` clears everything. `last_user_prompt()` returns the most recent user message, which is what `/retry` and `/edit` re-run.

`/edit` opens that prompt in `$EDITOR` on a temporary `.md` file, runs the editor through `OutputAdapter.run_subprocess` (so the sticky footer and steering are torn down around it), and replaces the old exchange. An unchanged, empty, or aborted edit re-runs nothing. `/retry --drop` is the same re-run from a clean context.

### Skills (`agent/skills.py` + `skills/`)

Skills are `.md` files with YAML frontmatter (`name`, `description`). The body is injected into the system prompt. Follows the agentskills.io standard. By default, `.md` files in the wisemonkey `skills/` directory, as well as `.md` files in `./skills/` (current working directory) are loaded.

### Memory (`agent/memory.py`)

- **User profile** (`user_profile.json`) — set via `set_user_profile` tool
- **Notes** (`notes.json`) — added via `save_note` tool
- **Chat history** (`chat_history.json`) — rolling window of recent exchanges
- **Scratch space** (`tmp/`) — the `TMPDIR` every tool subprocess gets, created on first use
- All stored per-session under `~/.local/share/wisemonkey/sessions/$SESSION_NAME/`

### Sessions

Sessions are directories under `~/.local/share/wisemonkey/sessions/`. Each session has its own memory, chat history, and vector store. Session name defaults to `default`.

### Sub-agent processes (`agent/subagent.py`)

A sub-agent is a **separate `wmk` process**, not a second `Core`: `wmk -p <brief> <parent>::task-N --sub --parent <parent>`. The process boundary is the whole point — `Memory` is a singleton and `set_output()` is global, so an in-process child would share the parent's chat history and print into its footer.

- The flags are hidden (`help=argparse.SUPPRESS`). There is no capability to withhold (`-p` already runs a turn unattended); what is guarded is *behaviour*, so the limits are real: `--sub` requires `-p`, refuses `--server`, and the **depth check runs in the child** (`WM_SUBAGENT_DEPTH`, incremented on each spawn) against `model.sub.max_depth` — a parent cannot talk past it. `--sub` also re-exports the role, so a grandchild inherits it without the parent passing anything.
- The child reads `model.sub` (`Core(section=...)` → `ModelRouter(section=...)`), which falls back to `model.main` when the block is absent, and writes to its own sibling session (`parent::task-N`, never a subdirectory of the parent — `_is_within_session()` trusts everything under a session dir).
- The session is marked in `.session-metadata` (`role: sub`, `parent`, `depth`), so listing is by provenance rather than by name pattern. `/subagents` lists them, `/subagents-clean [N|all]` prunes them (default `model.sub.retain_sessions`), and neither ever touches a user session.
- The result comes back through `--result-file PATH`, written atomically in a `finally` so even a crash leaves the shape; `result_payload()` is `TurnResult` plus `ok`/`duration`/`session`. Stdout stays human-readable, so the parent never parses its own chrome.
- The brief is the whole context: the child starts with an empty `chat_history` on purpose. Forking the parent's history would make the prompt unbounded and non-deterministic.
- **How a child is started.** `delegate_task(task, context_files, constraints)` / `delegate_tasks(tasks)` (`tools/subagent.py`) call `subagent.delegate()`, which starts every child at once and awaits them in order — synchronous by design, so a batch costs one wait rather than the sum. `delegate_tasks` is the fan-out: independent tasks only. `/subagent <task>` runs the same function for a human, between turns.
- **Background delegation holds the turn open.** `background: true` starts the child and returns a handle so the model keeps working, but a sub-agent lives only as long as the turn that started it, so `Core.run_turn` cannot end while one is uncollected: finished children are injected as `user` messages at the tool seam (the model can act on an early result), and at the `not tool_calls` branch, if any are still running, the model's text is stored as **narration** -- never as the answer -- the loop waits (polling `poll()` every 150 ms), injects every result, and goes round again without consuming a turn. `finally: subagent.kill_all()` is the single invariant: nothing outlives the turn, so cancellation reaches the children by the same path it reaches everything else. `model.sub.max_concurrent` (4) caps a fan-out; the registry kills on atexit too.
- Context is the **brief**, not a transcript: `compose_brief()` joins the task, the caller's constraints and `@path` references, which the child expands itself through the ordinary `@file` path (capped per file). Nothing else travels.
- **A child cannot delegate.** `strip_delegate_tools()` pops the delegation tools from the registry in `--sub` (braces), on top of the depth check (belt), which does run in the child so a parent cannot talk past it. `model.sub.max_depth` defaults to **1** — a sub-agent may not spawn another; `0` removes the limit. `model.sub.timeout` (600 s) is the per-task deadline, enforced by killing the child's process group.
- A failed child is a tool **error** (`{"error": …}` plus any partial answer), never a success the model may trust: exit code is the fast signal, the result file the detail, and a missing file means the child never reached its `finally`.

## How to Extend

### Adding a Tool

1. Create or edit a file in `tools/`
2. Decorate a function with `@tool(name, description, parameters)`
3. The tool is auto-discovered — no registration needed

### Adding a Slash Command

1. Add a function in `agent/commands.py`
2. Decorate with `@cmd(name, description, aliases=[], category="...")`
3. Return `(ok, msg, content, markdown)`

`category` places the command in a `/help` group. The groups are `CATEGORY_ORDER` in `agent/commands.py` (`General`, `Config`, `Session`, `History`, `Planning`, `Embedding & Images`, `Tools & Skills`, `MCP`); an unlisted category is not dropped, it sorts after the known ones, so a typo shows up at the bottom of `/help` rather than misfiling silently — `tests/test_command_categories.py` fails instead. Commands are alphabetical within a group, except `PINNED_FIRST` (`/help`).

`@cmd` returns `None`, so another command cannot call a decorated handler by name. Put the logic in a plain function and let each `@cmd` entry point delegate to it (as `/model` and `/url` do via `_configure_endpoint`).

### Adding a Skill

1. Create a `.md` file in `skills/` with YAML frontmatter (`name`, `description`)
2. The skill body is injected into the system prompt automatically

## Configuration

Configuration lives in `$XDG_CONFIG_HOME/wisemonkey/config.yaml` (created on first run). Key sections:
- `model.main` — the agent's own endpoint: provider, name, base_url, endpoints (usual URLs offered by `/model`), temperature, thinking, api_key_env, pricing
- `model.sub` — the same keys for sub-agents (absent = inherit `main`)
- `embedding` — embedding model name and endpoint
- `agent` — max_turns, system_prompt, max_chat_history, vi_mode, soul_file, global_soul_file, context_files

Run `wmk --onboard` for interactive configuration.

## Development

- Requires Python 3.13+ and `uv`
- Dependencies: `uv sync`
- Run from source: `uv run wmk`
- Build: `uv build`
- Entry point: `agent.__main__:main` → `wmk` CLI command (with a deprecated `wisemonkey` alias)

## Type checking

Whenever you make changes, always run the type checker. To run the type checker for all files in the project, execute:

```bash
just checkall
```

If you want to run the type checker for a particular file or directory:
```bash
# A single file
just check agent/agent.py

# A directory
just check agent
```


## Testing

Tests use the standard library `unittest` framework. Test files live in `tests/` at the project root, each mirroring the source module it tests.

### Test Structure

```
tests/
├── __init__.py
├── conftest.py          # Shared fixtures (mock config, temp dirs, singleton resets)
├── test_config.py       # Config singleton, load/save, dot-notation get/set
├── test_core.py         # Workspace root finding, context file loading, prompt building
├── test_core_turn.py    # run_turn: TurnResult, cancellation state, tool result callbacks, malformed tool arguments
├── test_memory.py       # Memory, ChatMemory persistence and trimming
├── test_skills.py       # SkillLoader frontmatter parsing, load_all
├── test_files.py        # read_file (full read, max_lines, offset window), patch_file (text/line modes), search_content (literal/regex)
├── test_jobs.py         # spawn / poll_job / kill_job: incremental output, process-group kill, reaping
├── test_mail.py         # send_mail: config, recipient allowlist, confirmation, SMTP (mocked)
├── test_task.py         # wmk --task driver: stop conditions, caps, finish_task, unattended prompt
├── test_palette.py      # The shared colour source: tag coverage, frontend agreement, no stray colours
├── test_ipc.py          # IPC protocol: message factories, serialization, loopback transport
├── test_emitter.py      # TurnEmitter: core callbacks -> events, cancel state
├── test_keys.py         # Terminal key protocol: modified Enter, newline bindings, readline prompt
├── test_output_prompts.py # Adapter prompts: readline loaded, kitty flag dropped, prompt passed to input()
├── test_readline_prompt.py # A Rich prompt survives a readline redraw (real pty + cursor replay)
├── test_tools.py        # Tool registration, discovery, execution
```

### Running Tests

```bash
# Run all tests
uv run python -m unittest discover -s tests -v

# Run a specific test file
uv run python -m unittest tests.test_core -v

# Run a specific test class
uv run python -m unittest tests.test_core.TestFindWorkspaceRoot -v

# Run a single test
uv run python -m unittest tests.test_core.TestFindWorkspaceRoot.test_finds_agents_md_in_parent -v
```

### Key Patterns

- **Reset singletons** — `Config` and `Memory` are singletons; reset them in `setUp`/`tearDown` or via fixtures (`Config._instance = None`, `Memory._instance = None`).
- **Use `tempfile.mkdtemp()`** — each test gets its own session directory for isolation.
- **Mock the LLM router** — never hit real API endpoints in tests.
- **`conftest.py`** — place shared fixtures here (temp dirs, mock config, singleton resets).

## Conventions

- Use `pathlib.Path` for filesystem operations
- Follow XDG Base Directory spec for data/config paths
- Use `rich` for all console output (via `agent.console`)
- Tools return plain dicts or strings; the agent serializes as needed
- Keep the agent loop in `agent/agent.py` separate from core logic in `agent/core.py`

## Startup stalls: tiktoken cache and the update fetch

Two startup steps reach the network, and both used to block start-up **silently** — which is what a "sometimes start-up takes a long time" report actually is. Both are now bounded, moved off the critical path, and announce themselves on stderr (never stdout, so a `-p` answer stays clean):

- **tiktoken encodings.** `tiktoken.load.read_file_cached` caches under `TIKTOKEN_CACHE_DIR`/`DATA_GYM_CACHE_DIR`, defaulting to `tempfile.gettempdir()/data-gym-cache` — `/tmp`, wiped by a reboot and by `systemd-tmpfiles`. On a miss it fetches `cl100k_base.tiktoken` (~1.7 MB) and `o200k_base.tiktoken` (~3.6 MB) with `requests.get` and **no timeout**, so start-up blocks. `agent.tokens.configure_cache_dir()` sets `TIKTOKEN_CACHE_DIR` to `<xdg_cache_home>/wisemonkey/tiktoken` (an already-set variable — the container image sets one — wins), creating the directory; it runs at module import of `agent/tokens.py` and again in `load_encoding()`, always before tiktoken is imported (nothing else imports it). `install.sh` pre-seeds both encodings into that cache once, so a fresh install never downloads on a run. `notice_downloads()` wraps `tiktoken.load.read_file` once (an `http(s)://` blob only; a local path is passed straight through), prints `Fetching tiktoken encoding '<name>'...` then the size and duration, and fetches the blob itself with `requests.get(..., timeout=FETCH_TIMEOUT=10)` — a stalled link raises, and the callers fall back to the chars/4 estimate (`_get_encoding` catches and logs; `core.py` sets `self.encoding = None` rather than killing start-up). `agent.tokens.load_encoding(name)` is the only way the agent calls `tiktoken.get_encoding` (`core.py`, `vectorstore.py`, and `tokens.py` itself); calling `get_encoding` directly bypasses the notice and the timeout.
- **The update check.** `agent/startup.py::check_updates` no longer runs the fetch inline. It returns the metadata cached in `.updates.yml` at once (that is what the banner shows) plus a fresh local `git rev-parse` for the commit hash, and when `UpdatesManager.is_check_due()` (older than `UPDATE_CHECK_INTERVAL`, 2 days) it starts the full check on a daemon thread so the next run reflects the result. The background `agent/update.py::check_updates` still runs `git fetch --quiet` with `timeout=15` (which holds even if a grandchild keeps the pipe open) and `_git_env()` — `GIT_TERMINAL_PROMPT=0` and `GIT_SSH_COMMAND=ssh -o BatchMode=yes` so a background thread with no tty can never hang on a prompt. It prints `Checking for updates (git fetch)...` and, when the fetch reached 1 s, its elapsed time.
