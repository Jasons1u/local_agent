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
import threading
import time

from .agent import LocalAgent
from .config import AgentConfig, EFFORT_BUDGETS, resolve_reasoning_effort
from .context import truncate_middle
from .eval_runner import run_eval

AT_FILE_RX = re.compile(r"@([A-Za-z0-9_./-]+)")
CODE_BLOCK_RX = re.compile(r"```(?:[^\n]*)\n(.*?)```", re.S)
BOLD_RX = re.compile(r"\*\*([^*\n]+)\*\*")
INLINE_CODE_RX = re.compile(r"`([^`\n]+)`")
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
    "/jobs": [("kill", "Terminate a background job by id")],
}


def _use_color() -> bool:
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


class _Style:
    """Solarized Dark truecolor palette (falls back to plain text when NO_COLOR / non-TTY)."""

    def __init__(self, enabled: bool):
        self.on = enabled

    def wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.on else text

    def dim(self, text: str) -> str: return self.wrap("38;2;88;110;117", text)          # base01
    def dim_italic(self, text: str) -> str: return self.wrap("3;38;2;101;123;131", text)  # base00 italic
    def bold(self, text: str) -> str: return self.wrap("1;38;2;147;161;161", text)      # base1 bold
    def cyan(self, text: str) -> str: return self.wrap("38;2;42;161;152", text)         # cyan
    def bold_cyan(self, text: str) -> str: return self.wrap("1;38;2;42;161;152", text)  # cyan bold
    def green(self, text: str) -> str: return self.wrap("38;2;133;153;0", text)         # green
    def bold_green(self, text: str) -> str: return self.wrap("1;38;2;133;153;0", text)  # green bold
    def red(self, text: str) -> str: return self.wrap("38;2;220;50;47", text)           # red
    def yellow(self, text: str) -> str: return self.wrap("38;2;181;137;0", text)        # yellow
    def bold_yellow(self, text: str) -> str: return self.wrap("1;38;2;181;137;0", text) # yellow bold
    def bright_blue(self, text: str) -> str: return self.wrap("38;2;38;139;210", text)  # blue
    def bold_blue(self, text: str) -> str: return self.wrap("1;38;2;38;139;210", text)  # blue bold
    def violet(self, text: str) -> str: return self.wrap("38;2;108;113;196", text)      # violet


def _term_width(cap: int = 80) -> int:
    cols = shutil.get_terminal_size((80, 24)).columns
    return max(36, min(cap, cols - 2))


def _rule(st: _Style, char: str = "─") -> str:
    return st.dim(char * _term_width())


def _laser_rule(st: _Style, t: float, period_s: float = 2.2) -> str:
    """Three-line Star Wars blaster on the left firing a red bolt across the divider."""
    w = _term_width()
    if not st.on:
        return "─" * w
    phase = (t % period_s) / period_s

    s_dark = "\033[38;2;88;110;117m"
    s_mid = "\033[38;2;101;123;131m"
    s_hi = "\033[38;2;147;161;161m"
    rst = "\033[0m"

    if phase < 0.08:
        flash_top = f"\033[1;38;2;253;246;227m╲{rst}"
        flash_mid = f"\033[1;38;2;253;246;227m✦{rst}"
        flash_bot = f"\033[1;38;2;253;246;227m╱{rst}"
    elif phase < 0.14:
        flash_top = " "
        flash_mid = f"\033[1;38;2;203;75;22m•{rst}"
        flash_bot = " "
    else:
        flash_top = " "
        flash_mid = " "
        flash_bot = " "

    # E-11 silhouette: scope on risers + front sight / receiver + vented barrel / grip + trigger + mag
    row1 = f"    {s_mid}▄{s_hi}▀▀▀▀▀▀{s_mid}▄{rst}     {s_hi}▄{rst} {flash_top}"
    gun_mid = (
        f" {s_dark}▄{s_mid}██"
        f"{s_hi}███████{s_mid}███"
        f"{s_dark}▓▒▓▒{s_hi}▸{rst}"
    )
    row3 = f" {s_mid}██{s_dark}▀{rst}  {s_dark}╰─╯{rst}  {s_mid}▀{rst}       {flash_bot}"

    prefix = f"{gun_mid}{flash_mid} "
    # Visible width of prefix: 1 + 1 + 2 + 7 + 3 + 4 + 1 + 1 + 1 = 21
    track_w = max(4, w - 21)

    palette = (
        (255, 225, 220),  # hot tip
        (255, 110, 100),  # bright core
        (220, 50, 47),    # Solarized red
        (170, 42, 42),
        (125, 48, 52),
        (98, 70, 74),
    )
    tail = len(palette) + 1
    head = int(phase * (track_w + tail))
    parts: list[str] = [prefix]
    for i in range(track_w):
        dist = head - i
        if 0 <= dist < len(palette):
            r, g, b = palette[dist]
            glyph = "━" if dist <= 2 else "─"
            parts.append(f"\033[38;2;{r};{g};{b}m{glyph}{rst}")
        else:
            parts.append(f"{s_dark}─{rst}")
    return row1 + "\n" + "".join(parts) + "\n" + row3


def _fmt_ctx(tokens: int) -> str:
    return f"{tokens // 1024}k" if tokens >= 1024 and tokens % 1024 == 0 else (f"{tokens / 1000:.1f}k" if tokens >= 1000 else str(tokens))


def _ctx_bar(ratio: float, st: _Style, width: int = 8) -> str:
    clamped = max(0.0, min(1.0, ratio))
    filled = int(round(clamped * width))
    bar = "█" * filled + "░" * (width - filled)
    pct = f"{ratio * 100:.0f}%"
    if ratio >= 0.60:
        return st.red(bar) + " " + st.red(pct)
    if ratio >= 0.40:
        return st.yellow(bar) + " " + st.yellow(pct)
    return st.green(bar) + " " + st.dim(pct)


def _style_inline_md(line: str, st: _Style) -> str:
    if not st.on:
        return line
    if line.lstrip().startswith("#"):
        return st.bold(line.lstrip("# ").strip()) if line.startswith("#") else line
    line = INLINE_CODE_RX.sub(lambda m: st.cyan(m.group(1)), line)
    line = BOLD_RX.sub(lambda m: st.bold(m.group(1)), line)
    return line


def _colorize_diff(diff_text: str, st: _Style) -> str:
    if not st.on:
        return diff_text
    out = []
    for line in diff_text.splitlines():
        if line.startswith(("+++", "---", "@@")):
            out.append(st.dim("  │ ") + st.cyan(line))
        elif line.startswith("+"):
            out.append(st.dim("  │ ") + st.green(line))
        elif line.startswith("-"):
            out.append(st.dim("  │ ") + st.red(line))
        else:
            out.append(st.dim("  │ ") + st.dim(line))
    return st.dim("  ╭─ diff\n") + "\n".join(out) + "\n" + st.dim("  ╰─")


def _bot_sprite(st: _Style) -> list[str]:
    """Render a zoomed-in 20x10 truecolor half-block astromech dome (5 lines tall, matches card)."""
    palette = {
        ".": None,
        "s": (192, 200, 212),  # bright silver dome
        "d": (118, 128, 144),  # shaded dome rim
        "w": (244, 248, 252),  # crisp white collar / lens glint
        "g": (176, 186, 198),  # grey vent
        "b": (40, 104, 212),   # bold cobalt blue panels
        "k": (20, 26, 36),     # dark camera eye
        "r": (232, 62, 54),    # bright red sensor LED
    }
    grid = [
        "......ssssssss......",
        "....ssbbssssbbss....",
        "...ssbbsskkssbbss...",
        "..sssbsskkkkssbsss..",
        "..ssbbsskwwkssbbss..",
        ".ssbbbsskkkkssbbbss.",
        ".ddssssssbbssrssddd.",
        ".ddbbddbbssbbddbbdd.",
        ".dddddddddddddddddd.",
        ".wwwbbwwwggwwwbbwww.",
    ]
    rows: list[str] = []
    for y in range(0, len(grid), 2):
        top_r, bot_r = grid[y], grid[y + 1]
        if not st.on:
            rows.append("".join("█" if (t != "." or b != ".") else " " for t, b in zip(top_r, bot_r)))
            continue
        line = []
        for tc, bc in zip(top_r, bot_r):
            fg = palette[tc]
            bg = palette[bc]
            if fg is None and bg is None:
                line.append(" ")
            elif fg is not None and bg is None:
                line.append(f"\033[38;2;{fg[0]};{fg[1]};{fg[2]}m▀\033[0m")
            elif fg is None and bg is not None:
                line.append(f"\033[38;2;{bg[0]};{bg[1]};{bg[2]}m▄\033[0m")
            elif fg == bg:
                line.append(f"\033[38;2;{fg[0]};{fg[1]};{fg[2]}m█\033[0m")
            else:
                line.append(
                    f"\033[38;2;{fg[0]};{fg[1]};{fg[2]}m"
                    f"\033[48;2;{bg[0]};{bg[1]};{bg[2]}m▀\033[0m"
                )
        rows.append("".join(line))
    return rows


def _rl_wrap(ansi_str: str) -> str:
    """Wrap ANSI escapes with readline invisible markers so cursor/history editing stays aligned."""
    return re.sub(r"(\033\[[0-9;]*m)", "\001\\1\002", ansi_str)


def _bot_face(mode: str, ratio: float, st: _Style) -> str:
    if ratio >= 0.60:
        return st.red("[⊙_⊙]")
    if mode == "plan":
        return st.bold_yellow("[•_•]")
    return st.bold_blue("[•‿•]")


_ANSI_RX = re.compile(r"\033\[[0-9;]*m")


def _ansi_prefix(text: str, cols: int) -> str:
    """Return the first `cols` visible characters of an ANSI-styled string without breaking escapes."""
    out: list[str] = []
    seen = 0
    pos = 0
    for m in _ANSI_RX.finditer(text):
        seg = text[pos:m.start()]
        if seen + len(seg) >= cols:
            out.append(seg[: max(0, cols - seen)])
            out.append("\033[0m")
            return "".join(out)
        out.append(seg)
        out.append(m.group(0))
        seen += len(seg)
        pos = m.end()
    rem = text[pos:]
    out.append(rem[: max(0, cols - seen)])
    out.append("\033[0m")
    return "".join(out)


def _laser_print(lines: list[str], st: _Style) -> None:
    """Quick Solarized Dark horizontal laser-scan reveal (~0.4s) across the banner & card."""
    max_w = max((len(_ANSI_RX.sub("", ln)) for ln in lines), default=0)
    if not st.on or max_w == 0:
        for ln in lines:
            print(ln)
        return
    beam_tail = "\033[38;2;38;139;210m▓\033[0m"   # Solarized blue glow
    beam_core = "\033[1;38;2;42;161;152m┃\033[0m" # Solarized cyan core
    beam_tip = "\033[1;38;2;147;161;161m▏\033[0m"  # Solarized base1 edge
    step = max(2, max_w // 26)
    n = len(lines)
    sys.stdout.write("\033[?25l" + ("\n" * n))
    sys.stdout.flush()
    try:
        for col in range(0, max_w + 2, step):
            sys.stdout.write(f"\033[{n}A")
            for idx, ln in enumerate(lines):
                # Subtle diagonal skew so the laser feels dynamic
                c = max(0, min(max_w, col - idx))
                shown = _ansi_prefix(ln, c)
                beam = (beam_tail + beam_core + beam_tip) if 0 < c < max_w else ""
                sys.stdout.write(f"\r\033[K{shown}{beam}\n")
            sys.stdout.flush()
            time.sleep(0.014)
        sys.stdout.write(f"\033[{n}A")
        for ln in lines:
            sys.stdout.write(f"\r\033[K{ln}\n")
        sys.stdout.flush()
    except KeyboardInterrupt:
        sys.stdout.write(f"\033[{n}A")
        for ln in lines:
            sys.stdout.write(f"\r\033[K{ln}\n")
        sys.stdout.flush()
    finally:
        sys.stdout.write("\033[?25h")
        sys.stdout.flush()


def _print_startup_card(agent: LocalAgent, st: _Style, animate: bool = False) -> None:
    sprite = _bot_sprite(st)
    w = _term_width(60)
    inner = w - 2
    title = " local-agent "
    top = st.dim("╭──") + st.bold_blue(title) + st.dim("─" * max(1, inner - len(title) - 2) + "╮")
    bot = st.dim("╰" + "─" * inner + "╯")

    def row(raw_text: str, styled: str | None = None) -> str:
        pad = max(0, inner - 2 - len(raw_text))
        body = styled if styled is not None else raw_text
        return st.dim("│ ") + body + (" " * pad) + st.dim(" │")

    model = agent.config.model
    if len(model) > inner - 11:
        model = model[: inner - 14] + "..."
    ctx_s = _fmt_ctx(agent.config.context_limit)
    meta = f"{agent.config.mode.upper()} · {agent.config.edit_mode} · ctx {ctx_s} · mem {len(agent.loaded_memory_files)} · guards {len(agent.custom_confirm_patterns)}"
    card = [
        top,
        row(f"model: {model}", st.dim("model: ") + st.bold(model)),
        row(meta, st.dim(meta)),
        row("type /help for commands", st.dim("type /help for commands")),
        bot,
    ]
    print()
    # Center the 5-line card vertically alongside the sprite
    offset = max(0, (len(sprite) - len(card)) // 2)
    lines = []
    for i in range(max(len(sprite), len(card))):
        pix = sprite[i] if i < len(sprite) else (" " * 20)
        ci = i - offset
        c_line = card[ci] if 0 <= ci < len(card) else ""
        lines.append(f"  {pix}   {c_line}")
    if animate:
        _laser_print(lines, st)
    else:
        for ln in lines:
            print(ln)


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
    """Return sorted '@relative/path' completion candidates matching prefix."""
    base_dir, name_pfx = os.path.split(prefix)
    search_dir = os.path.join(workspace, base_dir) if base_dir else workspace
    if not os.path.isdir(search_dir):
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


def _build_prompt_session(history_path: str, workspace: str):
    """Build an inline prompt_toolkit session with live Solarized Dark '/' command & '@file' menus."""
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        return None
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import Completer, Completion
        from prompt_toolkit.history import FileHistory
        from prompt_toolkit.styles import Style as PTStyle
    except ImportError:
        return None

    class _SlashAndFileCompleter(Completer):
        def get_completions(self, document, complete_event):
            text = document.text_before_cursor
            # Sub-argument fill-in (e.g. "/effort low", "/copy code", "/jobs kill")
            if text.startswith("/") and " " in text:
                cmd, rest = text.split(" ", 1)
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
    return PromptSession(
        history=FileHistory(history_path),
        completer=_SlashAndFileCompleter(),
        complete_while_typing=True,
        reserve_space_for_menu=7,
        refresh_interval=0.06,
        style=pt_style,
    )


def _read_user_input(prompt_label, pt_session=None, rprompt: str = "") -> str:
    """Single-line input with trailing backslash ('\\') multi-line continuation."""
    if pt_session is not None:
        from prompt_toolkit.formatted_text import ANSI
        msg = (lambda: ANSI(prompt_label())) if callable(prompt_label) else ANSI(prompt_label)
        rp = ANSI(rprompt) if rprompt else None
        first = pt_session.prompt(msg, rprompt=rp)
    else:
        first = input(prompt_label() if callable(prompt_label) else prompt_label)
    if not first.rstrip().endswith("\\"):
        return first.strip()
    lines = [first.rstrip()[:-1]]
    while True:
        if pt_session is not None:
            from prompt_toolkit.formatted_text import ANSI
            nxt = pt_session.prompt(ANSI("  ... "))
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


class _Spinner:
    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, st: _Style):
        self.st = st
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, label: str) -> None:
        self.stop()
        if not self.st.on:
            sys.stdout.write(f"\n  … {label}\n")
            sys.stdout.flush()
            return
        self._stop.clear()
        t0 = time.perf_counter()

        def run() -> None:
            i = 0
            sys.stdout.write("\n")
            while not self._stop.is_set():
                elapsed = time.perf_counter() - t0
                fr = self.FRAMES[i % len(self.FRAMES)]
                sys.stdout.write(f"\r\033[K  {self.st.cyan(fr)} {self.st.dim(f'{label} {elapsed:.1f}s')}")
                sys.stdout.flush()
                i += 1
                self._stop.wait(0.12)

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=0.3)
            self._thread = None
            if self.st.on:
                sys.stdout.write("\r\033[K")
                sys.stdout.flush()


def _make_emitter(st: _Style):
    spinner = _Spinner(st)
    # Streaming state: mode in (None, "reasoning", "content", "tool")
    s = {"mode": None, "bol": True, "in_code": False, "line_buf": ""}

    def _write_indented(text: str, prefix: str, dim_italic: bool = False) -> None:
        out = []
        for ch in text:
            if s["bol"]:
                out.append(prefix)
                s["bol"] = False
            out.append(ch)
            if ch == "\n":
                s["bol"] = True
        chunk = "".join(out)
        sys.stdout.write(st.dim_italic(chunk) if dim_italic else chunk)
        sys.stdout.flush()

    def _flush_content_line(final_nl: bool, unsent: str = "") -> None:
        raw = s["line_buf"]
        s["line_buf"] = ""
        if not raw and not final_nl:
            return
        stripped = raw.strip()
        prefix = st.bold_green("● ") if s.get("first_line") else ""
        # Only rewrite in place when the line fits on one terminal row (avoids duplicate wrapped lines)
        cols = shutil.get_terminal_size((80, 24)).columns
        pad = 4 if s["in_code"] else (2 if s.get("first_line") else 0)
        single_row = (len(raw) + pad) < cols
        if stripped.startswith("```"):
            if st.on and single_row:
                sys.stdout.write("\r\033[K")
            if not s["in_code"]:
                lang = stripped[3:].strip()
                tag = f" {lang}" if lang else ""
                sys.stdout.write(st.dim("  ╭─ code") + st.cyan(tag) + ("\n" if final_nl else ""))
                s["in_code"] = True
            else:
                sys.stdout.write(st.dim("  ╰─") + ("\n" if final_nl else ""))
                s["in_code"] = False
        elif s["in_code"]:
            if st.on and single_row:
                sys.stdout.write("\r\033[K" + st.dim("  │ ") + st.cyan(raw) + ("\n" if final_nl else ""))
            else:
                sys.stdout.write(unsent + ("\n" if final_nl else ""))
        else:
            if st.on and single_row:
                sys.stdout.write("\r\033[K" + prefix + _style_inline_md(raw, st) + ("\n" if final_nl else ""))
            else:
                sys.stdout.write(unsent + ("\n" if final_nl else ""))
            s["first_line"] = False
        sys.stdout.flush()

    def _end_stream() -> None:
        spinner.stop()
        mode = s["mode"]
        if mode == "reasoning":
            if not s["bol"]:
                sys.stdout.write("\n")
            sys.stdout.write(st.dim("  ╰─") + "\n")
            sys.stdout.flush()
        elif mode == "content":
            if s["line_buf"]:
                _flush_content_line(final_nl=True)
            elif not s["bol"]:
                sys.stdout.write("\n")
                sys.stdout.flush()
            if s["in_code"]:
                sys.stdout.write(st.dim("  ╰─") + "\n")
                sys.stdout.flush()
                s["in_code"] = False
        elif mode == "tool":
            if not s["bol"]:
                sys.stdout.write("\n")
            sys.stdout.flush()
        s["mode"] = None
        s["bol"] = True
        s["line_buf"] = ""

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
            spinner.start(text)
            return

        if kind == "reasoning_delta":
            spinner.stop()
            if s["mode"] != "reasoning":
                if s["mode"] is not None:
                    _end_stream()
                sys.stdout.write("\n" + st.dim("  ╭─ thinking") + "\n")
                s["mode"] = "reasoning"
                s["bol"] = True
            _write_indented(text, "  │ ", dim_italic=True)
            return

        if kind == "content_delta":
            spinner.stop()
            if s["mode"] != "content":
                if s["mode"] is not None:
                    _end_stream()
                sys.stdout.write("\n" + st.bold_green("● "))
                s["mode"] = "content"
                s["bol"] = False
                s["first_line"] = True
            # Echo every token live right away; re-style completed line in place on newline
            if "\n" in text:
                parts = text.split("\n")
                s["line_buf"] += parts[0]
                _flush_content_line(final_nl=True, unsent=parts[0])
                for mid in parts[1:-1]:
                    s["line_buf"] = mid
                    _flush_content_line(final_nl=True, unsent=mid)
                s["line_buf"] = parts[-1]
                if parts[-1]:
                    sys.stdout.write(parts[-1])
                    sys.stdout.flush()
                s["bol"] = (parts[-1] == "")
            else:
                s["line_buf"] += text
                sys.stdout.write(text)
                sys.stdout.flush()
            return

        if kind == "tool_delta":
            spinner.stop()
            if s["mode"] != "tool":
                if s["mode"] is not None:
                    _end_stream()
                sys.stdout.write("\n" + st.dim("  … preparing "))
                s["mode"] = "tool"
                s["bol"] = False
            sys.stdout.write(st.cyan(text))
            sys.stdout.flush()
            return

        if kind == "stream_end":
            _end_stream()
            return

        _end_stream()
        if kind == "stats":
            print(st.dim(f"  ── {text}"))
        elif kind == "tool":
            print(st.bright_blue("  ⚡ ") + st.bold(text))
        elif kind == "tool_result":
            print(st.dim(f"     └─ {text}"))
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
                print(st.yellow(f"  ▲ [{kind.upper()}] {text}"))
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


def _handle_slash_command(
    line: str,
    agent: LocalAgent,
    st: _Style,
    emit,
    prompt_queue: list[str],
    used: int,
    limit: int,
    ratio: float,
) -> str:
    """Dispatch built-in slash commands. Returns 'exit', 'handled', or 'prompt'."""
    if line in ("/exit", "/quit"):
        return "exit"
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
        return "handled"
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
    if line.startswith("/effort"):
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
    if line.startswith("/handoff"):
        print(agent.handoff(next_step=line[len("/handoff"):].strip()))
        return "handled"
    if line == "/verify":
        try:
            emit("assistant", agent.verify_fresh())
        except KeyboardInterrupt:
            emit("warn", "Cancelled /verify.")
        return "handled"
    if line.startswith("/resume"):
        sid = line[len("/resume"):].strip()
        if not sid:
            print("Sessions:", ", ".join(agent.state.list_sessions()[-10:]) or "(none)")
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
        print(
            f"session={agent.state.session_id} mode={agent.config.mode} effort={agent.config.reasoning_effort} "
            f"edit={agent.config.edit_mode} turns={agent.turn_count} ctx={used}/{limit} ({ratio*100:.0f}%) "
            f"memory={len(agent.loaded_memory_files)} guards={len(agent.custom_confirm_patterns)}"
        )
        return "handled"
    return "prompt"


def _interactive(agent: LocalAgent) -> None:
    st = _Style(_use_color())
    emit = _make_emitter(st)
    agent.emit = emit
    hist_path = os.path.join(agent.state.root, "cli_history")
    pt_session = _build_prompt_session(hist_path, agent.config.workspace)
    if pt_session is None:
        _setup_readline(hist_path, agent.config.workspace)
    _print_startup_card(agent, st, animate=True)

    prompt_queue: list[str] = []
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
                prompt_label = lambda rp=raw_prompt: _laser_rule(st, time.perf_counter()) + "\n" + rp
            else:
                print("\n" + _rule(st))
                prompt_label = _rl_wrap(raw_prompt)
            try:
                line = _read_user_input(prompt_label, pt_session=pt_session)
            except EOFError:
                print("\nExiting.")
                break
            except KeyboardInterrupt:
                print("\n" + st.dim("  (Use /exit to quit.)"))
                continue
        if not line:
            continue
        action = _handle_slash_command(line, agent, st, emit, prompt_queue, used, limit, ratio)
        if action == "exit":
            break
        if action == "handled":
            continue

        expanded = expand_at_files(line, agent.config.workspace)
        try:
            reply = agent.run_turn(expanded)
            if reply and not agent.last_streamed:
                emit("assistant", reply)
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
