"""Solarized Dark terminal rendering helpers (sprites, laser divider, spinner, live streaming emitter)."""
import os
import re
import shutil
import sys
import textwrap
import threading
import time
import unicodedata

from .tools import bwrap_available

_TERM_ESC_RX = re.compile(
    r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-?]*[ -/]*[@-~]|[@-Z\\-_])"
    r"|\x9d[^\x07\x9c]*(?:\x07|\x9c|\x1b\\)"
    r"|\x9b[0-?]*[ -/]*[@-~]"
    r"|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]"
)
_ANSI_RX = re.compile(r"\033\[[0-9;]*m")
BOLD_RX = re.compile(r"\*\*([^*\n]+)\*\*")
INLINE_CODE_RX = re.compile(r"`([^`\n]+)`")


def _strip_terminal_escapes(text: str) -> str:
    """Strip ANSI/OSC and unsafe control characters from untrusted model/tool output."""
    return _TERM_ESC_RX.sub("", text or "")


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


def _laser_rule(st: _Style, t: float, period_s: float = 2.2, animate: bool = True) -> str:
    """Three-line Star Wars blaster on the left firing a red bolt across the divider."""
    w = _term_width()
    if not st.on:
        return "─" * w
    phase = 0.05 if not animate else (t % period_s) / period_s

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

    row1 = f"    {s_mid}▄{s_hi}▀▀▀▀▀▀{s_mid}▄{rst}     {s_hi}▄{rst} {flash_top}"
    gun_mid = (
        f" {s_dark}▄{s_mid}██"
        f"{s_hi}███████{s_mid}███"
        f"{s_dark}▓▒▓▒{s_hi}▸{rst}"
    )
    row3 = f" {s_mid}██{s_dark}▀{rst}  {s_dark}╰─╯{rst}  {s_mid}▀{rst}       {flash_bot}"

    prefix = f"{gun_mid}{flash_mid} "
    track_w = max(4, w - 21)

    palette = (
        (255, 225, 220),
        (255, 110, 100),
        (220, 50, 47),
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
        "s": (192, 200, 212),
        "d": (118, 128, 144),
        "w": (244, 248, 252),
        "g": (176, 186, 198),
        "b": (40, 104, 212),
        "k": (20, 26, 36),
        "r": (232, 62, 54),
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
    beam_tail = "\033[38;2;38;139;210m▓\033[0m"
    beam_core = "\033[1;38;2;42;161;152m┃\033[0m"
    beam_tip = "\033[1;38;2;147;161;161m▏\033[0m"
    step = max(2, max_w // 26)
    n = len(lines)
    sys.stdout.write("\033[?25l" + ("\n" * n))
    sys.stdout.flush()
    try:
        for col in range(0, max_w + 2, step):
            sys.stdout.write(f"\033[{n}A")
            for idx, ln in enumerate(lines):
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


def _print_startup_card(agent, st: _Style, animate: bool = False) -> None:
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
    sb_s = "bwrap" if bwrap_available() else "off"
    meta = f"{agent.config.mode.upper()} · {agent.config.edit_mode} · sb:{sb_s} · ctx {ctx_s} · mem {len(agent.loaded_memory_files)}"
    card = [
        top,
        row(f"model: {model}", st.dim("model: ") + st.bold(model)),
        row(meta, st.dim(meta)),
        row("type /help for commands", st.dim("type /help for commands")),
        bot,
    ]
    print()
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


def _display_width(text: str) -> int:
    """Approximate terminal column width (handles wide CJK/emoji and combining marks)."""
    w = 0
    for ch in text:
        if unicodedata.combining(ch):
            continue
        w += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return w


def _make_emitter(st: _Style):
    spinner = _Spinner(st)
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
        cols = shutil.get_terminal_size((80, 24)).columns
        pad = 4 if s["in_code"] else (2 if s.get("first_line") else 0)
        single_row = (_display_width(raw) + pad) < cols
        if stripped.startswith("```"):
            if st.on and single_row:
                sys.stdout.write("\r\033[K")
            if not s["in_code"]:
                lang = stripped[3:].strip()
                tag = f" {lang}" if lang else ""
                sys.stdout.write(st.dim("  ╭─ code") + st.cyan(tag) + ("\n" if final_nl else ""))
                s["in_code"] = True
                s["first_line"] = False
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
        if kind != "wait":
            text = _strip_terminal_escapes(text)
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
                from rich.markup import escape as rich_escape
                console.print(Panel(rich_escape(text), title=kind.upper(), border_style="yellow"))
            else:
                print(st.yellow(f"  ▲ [{kind.upper()}] {text}"))
        else:
            print(text)

    return emit


def _render_box(title: str, body: str, st: _Style, footer: str = "", accent: str = "cyan") -> None:
    """Print a clean Solarized Dark rounded box wrapped to terminal width."""
    title = _strip_terminal_escapes(title)
    body = _strip_terminal_escapes(body)
    footer = _strip_terminal_escapes(footer)
    w = _term_width(76)
    inner = w - 2
    color = st.bold_yellow if accent == "yellow" else st.bold_cyan
    border = st.dim
    t_str = f" {title} "
    print("\n" + border("╭──") + color(t_str) + border("─" * max(1, inner - len(t_str) - 2) + "╮"))
    for para in (body or "").splitlines() or [""]:
        wrapped = textwrap.wrap(para, width=max(16, inner - 2), replace_whitespace=False, drop_whitespace=False) or [""]
        for ln in wrapped:
            pad = max(0, inner - 2 - len(ln))
            print(border("│ ") + st.bold(ln) + (" " * pad) + border(" │"))
    if footer:
        f_str = f" {footer} "
        print(border("╰─") + st.dim(f_str) + border("─" * max(1, inner - len(f_str) - 1) + "╯"))
    else:
        print(border("╰" + "─" * inner + "╯"))
