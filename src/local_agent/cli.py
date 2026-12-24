"""Interactive terminal CLI: fluid streaming, visual turn separation, history, tab-complete, zero slowdown."""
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

from .agent import LocalAgent
from .config import AgentConfig
from .context import truncate_middle
from .eval_runner import run_eval

AT_FILE_RX = re.compile(r"@([A-Za-z0-9_./-]+)")
CODE_BLOCK_RX = re.compile(r"```(?:[^\n]*)\n(.*?)```", re.S)
COMMANDS = [
    "/plan", "/build", "/undo", "/handoff", "/verify",
    "/resume", "/rewind", "/jobs", "/copy", "/history", "/state", "/status", "/clear", "/help", "/exit",
]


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
    """Non-blocking read of lines typed while the model was streaming (safe: only called between turns)."""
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


def _use_color() -> bool:
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


class _Style:
    def __init__(self, enabled: bool):
        self.on = enabled

    def wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.on else text

    def dim(self, text: str) -> str: return self.wrap("2", text)
    def bold(self, text: str) -> str: return self.wrap("1", text)
    def cyan(self, text: str) -> str: return self.wrap("36", text)
    def bold_cyan(self, text: str) -> str: return self.wrap("1;36", text)
    def green(self, text: str) -> str: return self.wrap("32", text)
    def bold_green(self, text: str) -> str: return self.wrap("1;32", text)
    def red(self, text: str) -> str: return self.wrap("31", text)
    def yellow(self, text: str) -> str: return self.wrap("33", text)
    def magenta(self, text: str) -> str: return self.wrap("35", text)


def _rule(st: _Style, char: str = "─", max_w: int = 76) -> str:
    cols = shutil.get_terminal_size((80, 24)).columns
    return st.dim(char * min(max_w, max(24, cols - 2)))


def _colorize_diff(diff_text: str, st: _Style) -> str:
    if not st.on:
        return diff_text
    out = []
    for line in diff_text.splitlines():
        if line.startswith(("+++", "---", "@@")):
            out.append(st.cyan(line))
        elif line.startswith("+"):
            out.append(st.green(line))
        elif line.startswith("-"):
            out.append(st.red(line))
        else:
            out.append(line)
    return "\n".join(out)


def _completer(text: str, state: int, workspace: str) -> str | None:
    if text.startswith("/"):
        matches = [c for c in COMMANDS if c.startswith(text)]
    elif text.startswith("@"):
        prefix = text[1:]
        base_dir, name_pfx = os.path.split(prefix)
        search_dir = os.path.join(workspace, base_dir) if base_dir else workspace
        matches = []
        if os.path.isdir(search_dir):
            try:
                for entry in sorted(os.listdir(search_dir)):
                    if entry.startswith(".") or not entry.startswith(name_pfx):
                        continue
                    rel = os.path.join(base_dir, entry) if base_dir else entry
                    full = os.path.join(search_dir, entry)
                    matches.append("@" + rel + ("/" if os.path.isdir(full) else ""))
            except OSError:
                pass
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


def _read_user_input(prompt_label: str) -> str:
    """Single-line input with trailing backslash ('\\') multi-line continuation."""
    first = input(prompt_label)
    if not first.rstrip().endswith("\\"):
        return first.strip()
    lines = [first.rstrip()[:-1]]
    while True:
        nxt = input("  ... ")
        if nxt.rstrip().endswith("\\"):
            lines.append(nxt.rstrip()[:-1])
        else:
            lines.append(nxt)
            break
    return "\n".join(lines).strip()


def _format_user_history(messages: list[dict]) -> str:
    prompts = [
        str(m.get("content") or "").strip()
        for m in messages
        if m.get("role") == "user"
    ]
    if not prompts:
        return "No user prompts yet in this session."
    lines = []
    for idx, p in enumerate(prompts, 1):
        flat = p.replace("\n", " ")
        if len(flat) > 100:
            flat = flat[:97] + "..."
        lines.append(f"  {idx:>2}. {flat}")
    return "\n".join(lines)


def _make_emitter(st: _Style):
    # Track streaming state without redrawing or buffering (keeps stdout fluid and zero-overhead)
    s = {"mode": None, "wait_shown": False, "bol": True}

    def _clear_wait() -> None:
        if s["wait_shown"]:
            sys.stdout.write("\r\033[K" if st.on else "\n")
            sys.stdout.flush()
            s["wait_shown"] = False

    def _write_indented(text: str, prefix: str, dim: bool = False) -> None:
        out = []
        for ch in text:
            if s["bol"]:
                out.append(prefix)
                s["bol"] = False
            out.append(ch)
            if ch == "\n":
                s["bol"] = True
        chunk = "".join(out)
        if dim and st.on:
            sys.stdout.write(f"\033[2m{chunk}\033[0m")
        else:
            sys.stdout.write(chunk)
        sys.stdout.flush()

    def _end_stream() -> None:
        _clear_wait()
        mode = s["mode"]
        if mode == "reasoning":
            if not s["bol"]:
                sys.stdout.write("\n")
            sys.stdout.write(st.dim("  ╰─") + "\n")
            sys.stdout.flush()
        elif mode == "content":
            if not s["bol"]:
                sys.stdout.write("\n")
            sys.stdout.flush()
        elif mode == "tool":
            if not s["bol"]:
                sys.stdout.write("\n")
            sys.stdout.flush()
        s["mode"] = None
        s["bol"] = True

    try:
        from rich.console import Console
        from rich.markdown import Markdown
        from rich.panel import Panel
        from rich.syntax import Syntax
        console = Console()
    except ImportError:
        console = None

    def emit(kind: str, text: str) -> None:
        if kind == "wait":
            sys.stdout.write("\n" + st.dim(f"  … {text}"))
            sys.stdout.flush()
            s["wait_shown"] = True
            return

        if kind == "reasoning_delta":
            _clear_wait()
            if s["mode"] != "reasoning":
                if s["mode"] is not None:
                    _end_stream()
                sys.stdout.write("\n" + st.dim("  ╭─ thinking") + "\n")
                s["mode"] = "reasoning"
                s["bol"] = True
            _write_indented(text, "  │ ", dim=True)
            return

        if kind == "content_delta":
            _clear_wait()
            if s["mode"] != "content":
                if s["mode"] is not None:
                    _end_stream()
                sys.stdout.write("\n" + st.bold_green("● ") )
                s["mode"] = "content"
                s["bol"] = False
            sys.stdout.write(text)
            sys.stdout.flush()
            s["bol"] = text.endswith("\n")
            return

        if kind == "tool_delta":
            _clear_wait()
            if s["mode"] != "tool":
                if s["mode"] is not None:
                    _end_stream()
                sys.stdout.write("\n" + st.dim("  … preparing tool call: "))
                s["mode"] = "tool"
                s["bol"] = False
            sys.stdout.write(st.dim(text))
            sys.stdout.flush()
            return

        if kind == "stream_end":
            _end_stream()
            return

        _end_stream()
        if kind == "stats":
            print(st.dim(f"  ⏱ {text}"))
        elif kind == "tool":
            print(st.cyan(f"  → {text}"))
        elif kind == "tool_result":
            print(st.dim(f"    ← {text}"))
        elif kind == "diff":
            if console:
                console.print(Syntax(text, "diff", theme="monokai", word_wrap=False))
            else:
                print(_colorize_diff(text, st))
        elif kind == "assistant":
            if console:
                console.print(Markdown(text))
            else:
                print("\n" + st.bold_green("● ") + text)
        elif kind in ("guard", "warn"):
            if console:
                console.print(Panel(text, title=kind.upper(), border_style="yellow"))
            else:
                print(st.yellow(f"  [{kind.upper()}] {text}"))
        else:
            print(text)

    return emit


def expand_at_files(prompt: str, workspace: str) -> str:
    """Inline small @path/to/file references cleanly into the user message."""
    extras = []
    seen = set()
    for m in AT_FILE_RX.finditer(prompt):
        rel = m.group(1)
        if rel in seen:
            continue
        fp = rel if os.path.isabs(rel) else os.path.abspath(os.path.join(workspace, rel))
        if os.path.isfile(fp):
            seen.add(rel)
            try:
                with open(fp, encoding="utf-8", errors="replace") as f:
                    content = truncate_middle(f.read(), 3000)
                extras.append(f"\n\n--- @{rel} ---\n{content}")
            except OSError:
                pass
    return prompt + "".join(extras)


def _interactive(agent: LocalAgent) -> None:
    st = _Style(_use_color())
    emit = _make_emitter(st)
    agent.emit = emit
    _setup_readline(os.path.join(agent.state.root, "cli_history"), agent.config.workspace)

    print(_rule(st, "━"))
    print(st.bold("  local-agent v0.3") + st.dim(f"  ·  session {agent.state.session_id}"))
    print(
        st.dim("  ")
        + st.cyan(f"model={agent.config.model}")
        + st.dim(
            f"  |  mode={agent.config.mode.upper()}  |  edit={agent.config.edit_mode}"
            f"  |  mem={len(agent.loaded_memory_files)}  |  guards={len(agent.custom_confirm_patterns)}"
        )
    )
    print(st.dim("  Type /help for commands & shortcuts"))
    print(_rule(st, "━"))

    prompt_queue: list[str] = []
    while True:
        used, limit, ratio = agent.context_usage()
        mode_str = st.yellow("PLAN") if agent.config.mode == "plan" else st.cyan("BUILD")
        turn_tag = f"t{agent.turn_count + 1}"
        if prompt_queue:
            line = prompt_queue.pop(0)
            print("\n" + _rule(st))
            print(f"{st.dim(f'[queued · {len(prompt_queue)} left]')} {mode_str} {st.bold_cyan('❯')} {line}")
        else:
            print("\n" + _rule(st))
            prompt_label = f"{st.dim(f'[{turn_tag} · {ratio*100:.0f}%]')} {mode_str} {st.bold_cyan('❯')} "
            try:
                line = _read_user_input(prompt_label)
            except EOFError:
                print("\nExiting.")
                break
            except KeyboardInterrupt:
                print("\n" + st.dim("(Use /exit to quit.)"))
                continue
        if not line:
            continue
        if line in ("/exit", "/quit"):
            break
        if line == "/clear":
            if sys.stdout.isatty():
                sys.stdout.write("\033[2J\033[H")
                sys.stdout.flush()
            continue
        if line == "/help":
            print(st.dim("  Commands:  /plan /build /undo /handoff /verify /resume [id] /rewind [n] /jobs [id|kill id] /copy [code] /history /state /status /clear /exit"))
            print(st.dim("  Shortcuts: Tab completes /commands & @files · Up/Down recalls history · trailing \\ = multiline · Ctrl+C cancels reply · type ahead while streaming to queue"))
            continue
        if line == "/copy" or line == "/copy code":
            src = agent.last_assistant_text
            if not src:
                print("Nothing to copy yet."); continue
            payload = _extract_last_code_block(src) if line.endswith("code") else src
            if not payload:
                print("No code block found in last reply."); continue
            _, msg = _copy_to_clipboard(payload)
            print(msg); continue
        if line.startswith("/jobs"):
            parts = line.split()
            if len(parts) == 1:
                print(agent.runtime.execute("job_status", {"action": "list"}))
            elif len(parts) == 2:
                print(agent.runtime.execute("job_status", {"action": "status", "job_id": parts[1]}))
            elif len(parts) == 3 and parts[1] == "kill":
                print(agent.runtime.execute("job_status", {"action": "kill", "job_id": parts[2]}))
            else:
                print("Usage: /jobs | /jobs <id> | /jobs kill <id>")
            continue
        if line.startswith("/rewind"):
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
            continue
        if line == "/history":
            print(_format_user_history(agent.messages)); continue
        if line == "/plan":
            print(st.yellow(agent.set_mode("plan"))); continue
        if line == "/build":
            print(st.cyan(agent.set_mode("build"))); continue
        if line == "/undo":
            print(agent.undo()); continue
        if line.startswith("/handoff"):
            nxt = line[len("/handoff"):].strip()
            print(agent.handoff(next_step=nxt)); continue
        if line == "/verify":
            try:
                emit("assistant", agent.verify_fresh())
            except KeyboardInterrupt:
                emit("warn", "Cancelled /verify.")
            continue
        if line.startswith("/resume"):
            sid = line[len("/resume"):].strip()
            if not sid:
                print("Sessions:", ", ".join(agent.state.list_sessions()[-10:]) or "(none)")
            else:
                try:
                    print(agent.resume_session(sid))
                except FileNotFoundError as e:
                    print(str(e))
            continue
        if line == "/state":
            print(json.dumps(agent.state.load_task_state(), indent=2)); continue
        if line == "/status":
            print(
                f"session={agent.state.session_id} mode={agent.config.mode} edit={agent.config.edit_mode} "
                f"turns={agent.turn_count} ctx={used}/{limit} ({ratio*100:.0f}%) "
                f"memory={len(agent.loaded_memory_files)} guards={len(agent.custom_confirm_patterns)}"
            )
            continue

        # Clear divider separating the user prompt from the model output
        expanded = expand_at_files(line, agent.config.workspace)
        try:
            reply = agent.run_turn(expanded)
            if reply and not agent.last_streamed:
                emit("assistant", reply)
            # Pick up any lines the user typed ahead while streaming
            for q_line in _drain_typeahead():
                prompt_queue.append(q_line)
                print(st.dim(f"  [queued next: {q_line[:60]}]"))
        except KeyboardInterrupt:
            prompt_queue.clear()
            emit("stream_end", "")
            emit("warn", "Cancelled current generation (session kept intact).")
        except Exception as e:
            emit("stream_end", "")
            emit("warn", f"Error: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="local-agent")
    parser.add_argument("--url", default=None, help="OpenAI-compatible base URL (default: http://127.0.0.1:8080/v1)")
    parser.add_argument("--model", default=None)
    parser.add_argument("--workspace", default=os.getcwd())
    parser.add_argument("--mode", choices=["plan", "build"], default="build")
    parser.add_argument("--edit-mode", choices=["exact", "hashline"], default="exact")
    parser.add_argument("--context-limit", type=int, default=None, help="Override detected server context limit")
    parser.add_argument("--no-stream", action="store_true", help="Disable live token streaming")
    parser.add_argument("--enable-screen", action="store_true", help="Enable future screen tool stub")
    sub = parser.add_subparsers(dest="cmd")

    ev = sub.add_parser("eval", help="Run evaluation over an eval JSONL file")
    ev.add_argument("--tasks", required=True)
    ev.add_argument("--out", required=True)
    ev.add_argument("--limit", type=int, default=None)
    ev.add_argument("--with-agents-md", action="store_true")

    args = parser.parse_args()
    cfg = AgentConfig(
        workspace=os.path.abspath(args.workspace),
        mode=args.mode,
        edit_mode=args.edit_mode,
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
