"""Interactive terminal CLI: fluid inline UI, live markdown/thinking/diff styling, zero slowdown."""
import argparse
import atexit
import base64
import json
import os
import re
import select
import shutil
import subprocess
import sys
import time

from .agent import LocalAgent
from .config import AgentConfig, EFFORT_BUDGETS, resolve_reasoning_effort
from .context import is_within_dir, truncate_middle
from .eval_runner import run_eval
from .tools import bwrap_available
from .tui import (
    _Style,
    _bot_face,
    _colorize_diff,
    _ctx_bar,
    _fmt_ctx,
    _laser_rule,
    _make_emitter,
    _print_startup_card,
    _render_box,
    _rl_wrap,
    _rule,
    _strip_terminal_escapes,
    _style_inline_md,
    _use_color,
)

AT_FILE_RX = re.compile(r"@([A-Za-z0-9_./-]+)")
CODE_BLOCK_RX = re.compile(r"```(?:[^\n]*)\n(.*?)```", re.S)
COMMAND_SPECS: list[tuple[str, str]] = [
    ("/plan", "Switch to read-only PLAN mode"),
    ("/build", "Switch to full BUILD mode"),
    ("/effort", "Set thinking budget: off | low | med | high | max | N"),
    ("/undo", "Revert file changes from the last turn"),
    ("/handoff", "Clear chat & keep task_state + git status"),
    ("/verify", "Run a fresh-context verification pass"),
    ("/resume", "Resume a saved session by id"),
    ("/rewind", "Fork session back before turn n"),
    ("/jobs", "List, inspect, or kill background jobs"),
    ("/copy", "Copy last reply (or '/copy code') to clipboard"),
    ("/anim", "Toggle blaster animation: on | off (off keeps copy smooth)"),
    ("/history", "Show user prompts in this session"),
    ("/state", "Print task_state.json"),
    ("/status", "Show session, mode, effort, context & guard counts"),
    ("/clear", "Clear screen and start a fresh session"),
    ("/help", "Show commands and shortcuts"),
    ("/exit", "Quit local-agent"),
]
COMMANDS = [cmd for cmd, _ in COMMAND_SPECS]
_SUBARG_SPECS: dict[str, list[tuple[str, str]]] = {
    "/effort": [
        ("off", "0 tokens (immediate answer)"),
        ("low", "128 tokens"),
        ("medium", "512 tokens (default)"),
        ("high", "1536 tokens"),
        ("max", "unlimited (-1)"),
        ("auto", "omit field (server default)"),
    ],
    "/copy": [("code", "Copy last fenced code block")],
    "/anim": [("on", "Animate blaster bolt"), ("off", "Static blaster (best for copy/paste)")],
    "/jobs": [("kill", "Terminate a background job by id")],
}


def _copy_to_clipboard(text: str) -> tuple[bool, str]:
    """Copy via wl-copy / xclip / xsel, falling back to OSC 52 terminal escape (works over SSH)."""
    for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]):
        if shutil.which(cmd[0]):
            try:
                subprocess.run(cmd, input=text, text=True, check=True, timeout=5)
                return True, f"Copied {len(text)} chars via {cmd[0]}."
            except (OSError, subprocess.SubprocessError):
                continue
    if sys.stdout.isatty():
        b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
        sys.stdout.write(f"\033]52;c;{b64}\a")
        sys.stdout.flush()
        return True, f"Sent {len(text)} chars to terminal clipboard (OSC 52)."
    return False, "No clipboard utility found (install wl-copy or xclip)."


def _extract_last_code_block(text: str) -> str | None:
    matches = CODE_BLOCK_RX.findall(text or "")
    return matches[-1].rstrip("\n") if matches else None


def _drain_typeahead() -> list[str]:
    """Non-blocking read of lines typed while the model was streaming (only called between turns)."""
    if not sys.stdin.isatty():
        return []
    queued: list[str] = []
    while True:
        try:
            rdy, _, _ = select.select([sys.stdin], [], [], 0.0)
        except (ValueError, OSError):
            break
        if not rdy:
            break
        extra = sys.stdin.readline()
        if not extra:
            break
        s = extra.strip()
        if s:
            queued.append(s)
    return queued


def _list_at_files(prefix: str, workspace: str) -> list[str]:
    """Return sorted '@relative/path' completion candidates matching prefix within workspace."""
    base_dir, name_pfx = os.path.split(prefix)
    search_dir = os.path.realpath(os.path.join(workspace, base_dir) if base_dir else workspace)
    if not is_within_dir(workspace, search_dir) or not os.path.isdir(search_dir):
        return []
    out: list[str] = []
    try:
        for entry in sorted(os.listdir(search_dir)):
            if entry.startswith(".") or not entry.startswith(name_pfx):
                continue
            rel = os.path.join(base_dir, entry) if base_dir else entry
            full = os.path.join(search_dir, entry)
            out.append("@" + rel + ("/" if os.path.isdir(full) else ""))
    except OSError:
        return []
    return out


def _completer(text: str, state: int, workspace: str) -> str | None:
    if text.startswith("/"):
        matches = [c for c in COMMANDS if c.startswith(text)]
    elif text.startswith("@"):
        matches = _list_at_files(text[1:], workspace)
    else:
        matches = []
    return matches[state] if state < len(matches) else None


def _setup_readline(history_path: str, workspace: str) -> None:
    try:
        import readline
        os.makedirs(os.path.dirname(history_path), exist_ok=True)
        if os.path.exists(history_path):
            readline.read_history_file(history_path)
        readline.set_history_length(1000)
        readline.set_completer_delims(" \t\n")
        readline.set_completer(lambda txt, idx: _completer(txt, idx, workspace))
        readline.parse_and_bind("tab: complete")

        def _save_hist() -> None:
            try:
                os.makedirs(os.path.dirname(history_path), exist_ok=True)
                readline.write_history_file(history_path)
            except OSError:
                pass

        atexit.register(_save_hist)
    except (ImportError, OSError):
        pass


def _build_prompt_session(history_path: str, workspace: str, sessions_fn=None, anim_state: dict | None = None):
    """Build an inline prompt_toolkit session with live Solarized Dark '/' command, '/resume', & '@file' menus."""
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        return None
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import Completer, Completion
        from prompt_toolkit.history import FileHistory
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.styles import Style as PTStyle
    except ImportError:
        return None

    class _SlashAndFileCompleter(Completer):
        def get_completions(self, document, complete_event):
            text = document.text_before_cursor
            # Sub-argument fill-in (e.g. "/effort low", "/copy code", "/jobs kill", "/resume <id>")
            if text.startswith("/") and " " in text:
                cmd, rest = text.split(" ", 1)
                if cmd == "/resume" and sessions_fn is not None:
                    q = rest.strip().lower()
                    for sid, title in sessions_fn()[:15]:
                        if not q or q in sid.lower() or q in title.lower():
                            yield Completion(sid, start_position=-len(rest), display_meta=title or "untitled")
                    return
                if " " not in rest and cmd in _SUBARG_SPECS:
                    for opt, desc in _SUBARG_SPECS[cmd]:
                        if opt.startswith(rest):
                            yield Completion(opt, start_position=-len(rest), display_meta=desc)
                return
            # Top-level /command dropdown menu
            if text.startswith("/"):
                for cmd, desc in COMMAND_SPECS:
                    if cmd.startswith(text):
                        yield Completion(cmd, start_position=-len(text), display_meta=desc)
                return
            # Inline @file completion
            word = document.get_word_before_cursor(WORD=True)
            if word.startswith("@"):
                for match in _list_at_files(word[1:], workspace):
                    yield Completion(match, start_position=-len(word))

    os.makedirs(os.path.dirname(history_path), exist_ok=True)
    pt_style = PTStyle.from_dict({
        "completion-menu.completion": "bg:#073642 #839496",
        "completion-menu.completion.current": "bg:#002b36 #2aa198 bold",
        "completion-menu.meta.completion": "bg:#073642 #586e75",
        "completion-menu.meta.completion.current": "bg:#002b36 #93a1a1",
        "scrollbar.background": "bg:#002b36",
        "scrollbar.button": "bg:#586e75",
    })
    kb = KeyBindings()
    if anim_state is not None:
        @kb.add("escape", "a")
        def _toggle_anim(event) -> None:
            anim_state["on"] = not anim_state["on"]
            event.app.invalidate()

    return PromptSession(
        history=FileHistory(history_path),
        completer=_SlashAndFileCompleter(),
        complete_while_typing=True,
        reserve_space_for_menu=7,
        refresh_interval=0,
        key_bindings=kb,
        style=pt_style,
    )


def _has_running_loop() -> bool:
    import asyncio
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


def _read_user_input(prompt_label, pt_session=None, rprompt: str = "", anim_state: dict | None = None, anim_interval: float = 0.10) -> str:
    """Single-line input with trailing backslash ('\\') multi-line continuation."""
    if pt_session is not None:
        from prompt_toolkit.formatted_text import ANSI
        in_thread = _has_running_loop()
        msg = (lambda: ANSI(prompt_label())) if callable(prompt_label) else ANSI(prompt_label)
        rp = ANSI(rprompt) if rprompt else None
        kwargs: dict = {"rprompt": rp, "in_thread": in_thread, "refresh_interval": 0}
        if anim_state is not None:
            import asyncio
            app = pt_session.app

            def _start_anim() -> None:
                async def _anim_loop() -> None:
                    while True:
                        await asyncio.sleep(anim_interval)
                        if anim_state["on"]:
                            app.invalidate()

                app.create_background_task(_anim_loop())

            kwargs["pre_run"] = _start_anim
        first = pt_session.prompt(msg, **kwargs)
    else:
        first = input(prompt_label() if callable(prompt_label) else prompt_label)
    if not first.rstrip().endswith("\\"):
        return first.strip()
    lines = [first.rstrip()[:-1]]
    while True:
        if pt_session is not None:
            from prompt_toolkit.formatted_text import ANSI
            nxt = pt_session.prompt(ANSI("  ... "), in_thread=_has_running_loop())
        else:
            nxt = input("  ... ")
        if nxt.rstrip().endswith("\\"):
            lines.append(nxt.rstrip()[:-1])
        else:
            lines.append(nxt)
            break
    return "\n".join(lines).strip()


def _format_user_history(messages: list[dict]) -> str:
    prompts = [str(m.get("content") or "").strip() for m in messages if m.get("role") == "user"]
    if not prompts:
        return "No user prompts yet in this session."
    lines = []
    for idx, p in enumerate(prompts, 1):
        flat = p.replace("\n", " ")
        if len(flat) > 100:
            flat = flat[:97] + "..."
        lines.append(f"  {idx:>2}. {flat}")
    return "\n".join(lines)


def _match_cmd(line: str, cmd: str) -> bool:
    return line == cmd or line.startswith(cmd + " ")


def expand_at_files(prompt: str, workspace: str) -> str:
    """Inline small @path/to/file references within workspace cleanly into the user message."""
    extras = []
    seen = set()
    for m in AT_FILE_RX.finditer(prompt):
        rel = m.group(1)
        if rel in seen:
            continue
        candidate = rel if os.path.isabs(rel) else os.path.join(workspace, rel)
        fp = os.path.realpath(candidate)
        if not is_within_dir(workspace, fp):
            continue
        if os.path.isfile(fp):
            seen.add(rel)
            try:
                with open(fp, encoding="utf-8", errors="replace") as f:
                    content = truncate_middle(f.read(), 3000)
                extras.append(f"\n\n--- @{rel} ---\n{content}")
            except OSError:
                pass
    return prompt + "".join(extras)


def _handle_slash_command(
    line: str,
    agent: LocalAgent,
    st: _Style,
    emit,
    prompt_queue: list[str],
    used: int,
    limit: int,
    ratio: float,
    anim_state: dict | None = None,
) -> str:
    """Dispatch built-in slash commands. Returns 'exit', 'handled', or 'prompt'."""
    if line in ("/exit", "/quit"):
        return "exit"
    if _match_cmd(line, "/anim"):
        if anim_state is None:
            print("Animation toggle unavailable in this mode.")
            return "handled"
        arg = line[len("/anim"):].strip().lower()
        if arg in ("on", "off"):
            anim_state["on"] = arg == "on"
        elif not arg:
            anim_state["on"] = not anim_state["on"]
        else:
            print("Usage: /anim [on|off]")
            return "handled"
        print(st.dim(f"  Blaster animation: {'on (Alt+A freezes for copy)' if anim_state['on'] else 'off (Alt+A resumes)'}"))
        return "handled"
    if line == "/clear":
        prev_id = agent.reset_session()
        prompt_queue.clear()
        if sys.stdout.isatty():
            sys.stdout.write("\033[2J\033[H")
            sys.stdout.flush()
        _print_startup_card(agent, st)
        print(st.dim(f"  Cleared context (previous session: /resume {prev_id})"))
        return "handled"
    if line == "/help":
        print(st.dim("  Commands:  " + " ".join(COMMANDS)))
        print(st.dim("  Shortcuts: Type / for command menu · Tab fills in · Up/Down history · trailing \\ = multiline · Ctrl+C cancels reply"))
        return "handled"
    if line in ("/copy", "/copy code"):
        src = agent.last_assistant_text
        if not src:
            print("Nothing to copy yet.")
            return "handled"
        payload = _extract_last_code_block(src) if line.endswith("code") else src
        if not payload:
            print("No code block found in last reply.")
            return "handled"
        _, msg = _copy_to_clipboard(payload)
        print(st.dim(f"  {msg}"))
        return "handled"
    if _match_cmd(line, "/jobs"):
        parts = line.split()
        if len(parts) == 1:
            print(agent.runtime.execute("job_status", {"action": "list"}))
        elif len(parts) == 2:
            print(agent.runtime.execute("job_status", {"action": "status", "job_id": parts[1]}))
        elif len(parts) == 3 and parts[1] == "kill":
            print(agent.runtime.execute("job_status", {"action": "kill", "job_id": parts[2]}))
        else:
            print("Usage: /jobs | /jobs <id> | /jobs kill <id>")
        return "handled"
    if _match_cmd(line, "/rewind"):
        arg = line[len("/rewind"):].strip()
        if not arg:
            turns = agent.list_user_turns()
            if not turns:
                print("No turns to rewind.")
            else:
                for num, _, prev in turns:
                    print(f"  {num:>2}. {prev}")
                print(st.dim("  Use /rewind <n> to fork before turn n (keeps current session file)."))
        else:
            try:
                print(agent.rewind_to_turn(int(arg)))
            except ValueError:
                print("Usage: /rewind <turn_number>")
        return "handled"
    if line == "/history":
        print(_format_user_history(agent.messages))
        return "handled"
    if line == "/plan":
        print(st.yellow(agent.set_mode("plan")))
        return "handled"
    if line == "/build":
        print(st.cyan(agent.set_mode("build")))
        return "handled"
    if _match_cmd(line, "/effort"):
        arg = line[len("/effort"):].strip()
        if not arg:
            norm, budget = resolve_reasoning_effort(agent.config.reasoning_effort) if agent.config.reasoning_effort != "auto" else ("auto", None)
            b_txt = "server default" if budget is None else ("unlimited" if budget == -1 else ("off" if budget == 0 else f"{budget} tokens"))
            opts = ", ".join(f"{k}={v}" for k, v in EFFORT_BUDGETS.items())
            print(f"Effort: {norm} ({b_txt})")
            print(st.dim(f"  Options: {opts} (or any integer >= -1)"))
        else:
            try:
                print(st.cyan(agent.set_effort(arg)))
            except ValueError as e:
                print(str(e))
        return "handled"
    if line == "/undo":
        print(agent.undo())
        return "handled"
    if _match_cmd(line, "/handoff"):
        print(agent.handoff(next_step=line[len("/handoff"):].strip()))
        return "handled"
    if line == "/verify":
        try:
            emit("assistant", agent.verify_fresh())
        except KeyboardInterrupt:
            emit("warn", "Cancelled /verify.")
        return "handled"
    if _match_cmd(line, "/resume"):
        sid = line[len("/resume"):].strip()
        if not sid:
            items = agent.state.list_sessions_with_titles()[:10]
            if not items:
                print("Sessions: (none)")
            else:
                for s_id, title in items:
                    print(f"  {s_id}" + (f"  {st.dim(title)}" if title else ""))
        else:
            try:
                print(agent.resume_session(sid))
            except FileNotFoundError as e:
                print(str(e))
        return "handled"
    if line == "/state":
        print(json.dumps(agent.state.load_task_state(), indent=2))
        return "handled"
    if line == "/status":
        title_part = f" title={agent.session_title!r}" if agent.session_title else ""
        sb_state = "bwrap" if bwrap_available() else "off"
        print(
            f"session={agent.state.session_id}{title_part} mode={agent.config.mode} sandbox={sb_state} effort={agent.config.reasoning_effort} "
            f"edit={agent.config.edit_mode} turns={agent.turn_count} ctx={used}/{limit} ({ratio*100:.0f}%) "
            f"memory={len(agent.loaded_memory_files)} guards={len(agent.custom_confirm_patterns)}"
        )
        return "handled"
    return "prompt"


def _prompt_plain(prompt_ansi: str, pt_session=None) -> str:
    if pt_session is not None:
        from prompt_toolkit.formatted_text import ANSI
        return pt_session.prompt(ANSI(prompt_ansi), in_thread=_has_running_loop())
    return input(_rl_wrap(prompt_ansi))


def _make_ask_fn(st: _Style, emit, pt_session=None):
    def ask(question: str) -> str:
        emit("stream_end", "")
        _render_box("? question", question, st, footer="Enter to reply · Ctrl+C cancels task", accent="cyan")
        return _prompt_plain(f"  {st.bold_cyan('❯')} ", pt_session=pt_session).strip()
    return ask


def _make_confirm_fn(st: _Style, emit, pt_session=None):
    def confirm(reason: str, pattern_key: str) -> str:
        emit("stream_end", "")
        one_time = pattern_key in ("", "outside_workspace_once")
        footer = "[y] once · [n] deny · Ctrl+C cancels task" if one_time else "[y] once · [a] always · [n] deny · Ctrl+C cancels task"
        _render_box("▲ confirm", reason, st, footer=footer, accent="yellow")
        return _prompt_plain(f"  {st.bold_yellow('❯')} ", pt_session=pt_session).strip().lower()
    return confirm


def _interactive(agent: LocalAgent) -> None:
    st = _Style(_use_color())
    emit = _make_emitter(st)
    agent.emit = emit
    hist_path = os.path.join(agent.state.root, "cli_history")
    anim_state = {"on": True}
    pt_session = _build_prompt_session(
        hist_path,
        agent.config.workspace,
        sessions_fn=agent.state.list_sessions_with_titles,
        anim_state=anim_state,
    )
    if pt_session is None:
        _setup_readline(hist_path, agent.config.workspace)
    agent.runtime.ask_fn = _make_ask_fn(st, emit, pt_session=pt_session)
    agent.confirm_fn = _make_confirm_fn(st, emit, pt_session=pt_session)
    _print_startup_card(agent, st, animate=True)
    if not bwrap_available():
        emit("warn", "Bubblewrap (bwrap) unavailable — bash commands will run WITHOUT OS sandboxing.")
    global_real = os.path.realpath(agent.config.global_agents_md) if agent.config.global_agents_md else ""
    local_mem = [fp for fp in agent.loaded_memory_files if os.path.realpath(fp) != global_real]
    if local_mem and not agent.state.is_workspace_trusted():
        names = ", ".join(os.path.relpath(fp, agent.config.workspace) for fp in local_mem[:5])
        try:
            ans = agent.confirm_fn(
                f"Untrusted workspace defines project memory ({names}). Load it into context?",
                "",
            )
        except (EOFError, KeyboardInterrupt):
            ans = "n"
        if ans.startswith("y"):
            agent.state.trust_workspace()
        else:
            agent.trust_project_memory = False
            agent._rebuild_system_prefix()
            emit("guard", "Skipped workspace project memory for this session.")

    prompt_queue: list[str] = []
    last_sigint_t = 0.0
    exit_window_s = 2.0
    while True:
        used, limit, ratio = agent.context_usage()
        mode_str = st.bold_yellow("PLAN") if agent.config.mode == "plan" else st.bold_blue("BUILD")
        eff_raw = agent.config.reasoning_effort
        eff_short = "med" if eff_raw == "medium" else (f"{eff_raw}t" if eff_raw.isdigit() else eff_raw)
        eff_str = st.violet(eff_short)
        meter = _ctx_bar(ratio, st)
        turn_tag = st.dim(f"t{agent.turn_count + 1}")
        if prompt_queue:
            line = prompt_queue.pop(0)
            print("\n" + _rule(st))
            print(f"  {st.dim(f'queued · {len(prompt_queue)} left')} {mode_str} {eff_str} {st.bold_blue('❯')} {line}")
        else:
            bot = _bot_face(agent.config.mode, ratio, st)
            raw_prompt = f" {bot} {turn_tag} {meter} {mode_str} {eff_str} {st.bold_blue('❯')} "
            if pt_session is not None:
                print()
                prompt_label = lambda rp=raw_prompt: _laser_rule(st, time.perf_counter(), animate=anim_state["on"]) + "\n" + rp
            else:
                print("\n" + _rule(st))
                prompt_label = _rl_wrap(raw_prompt)
            try:
                line = _read_user_input(prompt_label, pt_session=pt_session, anim_state=anim_state)
                last_sigint_t = 0.0
            except EOFError:
                print("\nExiting.")
                break
            except KeyboardInterrupt:
                now = time.monotonic()
                if now - last_sigint_t <= exit_window_s:
                    print("\nExiting.")
                    break
                last_sigint_t = now
                print("\n" + st.dim("  Press Ctrl+C again within 2s to exit (or /exit)."))
                continue
        if not line:
            continue
        action = _handle_slash_command(line, agent, st, emit, prompt_queue, used, limit, ratio, anim_state=anim_state)
        if action == "exit":
            break
        if action == "handled":
            continue

        expanded = expand_at_files(line, agent.config.workspace)
        try:
            reply = agent.run_turn(expanded)
            if reply and not agent.last_streamed:
                emit("assistant", reply)
            if not agent.session_title:
                named = agent.auto_name_session(line)
                if named:
                    print(st.dim(f"  session: {named}"))
            for q_line in _drain_typeahead():
                prompt_queue.append(q_line)
                print(st.dim(f"  [queued next: {q_line[:60]}]"))
        except KeyboardInterrupt:
            last_sigint_t = 0.0
            prompt_queue.clear()
            emit("stream_end", "")
            emit("warn", "Stopped current task (session kept intact).")
        except Exception as e:
            emit("stream_end", "")
            emit("warn", f"Error: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="local-agent")
    parser.add_argument("--url", default=None, help="OpenAI-compatible base URL (default: http://127.0.0.1:8080/v1)")
    parser.add_argument("--model", default=None)
    parser.add_argument("--workspace", default=os.getcwd())
    parser.add_argument("--mode", choices=["plan", "build"], default="build")
    parser.add_argument("--effort", default="medium", help="Thinking effort: off, low, med, high, max, auto, or token budget int")
    parser.add_argument("--edit-mode", choices=["exact", "hashline"], default="exact")
    parser.add_argument("--context-limit", type=int, default=None, help="Override detected server context limit")
    parser.add_argument("--no-stream", action="store_true", help="Disable live token streaming")
    parser.add_argument("--enable-docs", action=argparse.BooleanOptionalAction, default=True, help="Owned local docs fetcher/cache (use --no-enable-docs to disable)")
    parser.add_argument("--enable-browser", action=argparse.BooleanOptionalAction, default=True, help="Isolated local Playwright browser tool (use --no-enable-browser to disable)")
    parser.add_argument("--enable-screen", action="store_true", help="Enable future screen tool stub")
    sub = parser.add_subparsers(dest="cmd")

    ev = sub.add_parser("eval", help="Run evaluation over an eval JSONL file")
    ev.add_argument("--tasks", required=True)
    ev.add_argument("--out", required=True)
    ev.add_argument("--limit", type=int, default=None)
    ev.add_argument("--with-agents-md", action="store_true")

    args = parser.parse_args()
    norm_effort = "auto" if args.effort.strip().lower() == "auto" else resolve_reasoning_effort(args.effort)[0]
    cfg = AgentConfig(
        workspace=os.path.abspath(args.workspace),
        mode=args.mode,
        edit_mode=args.edit_mode,
        reasoning_effort=norm_effort,
        enable_docs_tool=args.enable_docs,
        enable_browser_tool=args.enable_browser,
        enable_screen_tool=args.enable_screen,
    )
    if args.url:
        cfg.base_url = args.url
    from .client import LocalLLMClient
    probe = LocalLLMClient(cfg)
    if args.model:
        cfg.model = args.model
    elif "LOCAL_AGENT_MODEL" not in os.environ:
        detected = probe.detect_model()
        if detected:
            cfg.model = os.path.basename(detected).removesuffix(".gguf")
    if args.context_limit is not None:
        cfg.context_limit = args.context_limit
    else:
        det_ctx = probe.detect_context_limit()
        if det_ctx:
            cfg.context_limit = det_ctx

    if args.cmd == "eval":
        sys_p = ""
        if args.with_agents_md and os.path.isfile(cfg.global_agents_md):
            with open(cfg.global_agents_md, encoding="utf-8") as f:
                sys_p = f.read()
        summary = run_eval(args.tasks, cfg, args.out, system_prompt=sys_p, limit=args.limit)
        print(json.dumps(summary, indent=2))
        return

    _interactive(LocalAgent(cfg, stream=not args.no_stream))


if __name__ == "__main__":
    main()
