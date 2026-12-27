"""Tool runtime with SWE-agent-style ACI guardrails and pluggable edit & screen backends."""
import ast
import difflib
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
from typing import Callable, Protocol

from .browser import BrowserBackend, PlaywrightBrowser
from .config import AgentConfig
from .context import is_within_dir, safe_png_path, truncate_middle
from .docs import DocsFetcher, web_search
from .jobs import JobManager, safe_subprocess_env
from .netbox import NetboxVM
from .state import StateStore

_BASH_STREAM_CAP_BYTES = 512 * 1024
_BWRAP_AVAILABLE: bool | None = None
_NET_ERR_RX = re.compile(
    r"temporary failure in name resolution|name or service not known|network is unreachable|"
    r"could not resolve host|failed to resolve|eai_again|enetunreach",
    re.I,
)


def build_bwrap_cmd(workspace: str, mode: str, cmd: str, allow_network: bool = False) -> list[str]:
    """Build a bubblewrap command wrapping a single bash tool call."""
    ws = os.path.realpath(workspace)
    home = os.path.expanduser("~")
    args = [
        "bwrap",
        "--die-with-parent",
        "--new-session",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--unshare-cgroup-try",
    ]
    if not allow_network:
        args.append("--unshare-net")
    args.extend([
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/etc", "/etc",
        "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64",
        "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/sbin", "/sbin",
        "--proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/tmp",
        "--tmpfs", home,
    ])
    local_lib = os.path.join(home, ".local", "lib")
    if os.path.isdir(local_lib):
        args.extend(["--ro-bind", local_lib, local_lib])
    if allow_network and os.path.isdir("/run/systemd/resolve"):
        args.extend(["--ro-bind", "/run/systemd/resolve", "/run/systemd/resolve"])
    bind_flag = "--ro-bind" if mode == "plan" else "--bind"
    args.extend([bind_flag, ws, ws, "--chdir", ws, "--", "/bin/sh", "-c", cmd])
    return args


def bwrap_available() -> bool:
    """Probe once whether bubblewrap can create isolated namespaces on this host."""
    global _BWRAP_AVAILABLE
    if _BWRAP_AVAILABLE is not None:
        return _BWRAP_AVAILABLE
    if not shutil.which("bwrap"):
        _BWRAP_AVAILABLE = False
        return False
    probe = build_bwrap_cmd("/tmp", "plan", "true", allow_network=False)
    try:
        res = subprocess.run(probe, capture_output=True, timeout=5)
        _BWRAP_AVAILABLE = res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        _BWRAP_AVAILABLE = False
    return _BWRAP_AVAILABLE


def _read_stream_bounded(stream, sink: list[bytes], cap: int = _BASH_STREAM_CAP_BYTES) -> None:
    """Drain stream completely (avoiding child pipe deadlocks) while keeping only head + tail."""
    head = bytearray()
    tail = bytearray()
    half = max(1, cap // 2)
    omitted = 0
    try:
        while True:
            chunk = stream.read(16384)
            if not chunk:
                break
            if len(head) < half:
                need = half - len(head)
                head.extend(chunk[:need])
                rest = chunk[need:]
            else:
                rest = chunk
            if rest:
                omitted += max(0, len(tail) + len(rest) - half)
                tail.extend(rest)
                if len(tail) > half:
                    del tail[:-half]
    except OSError:
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass
    if omitted > 0:
        marker = f"\n\n... [stream truncated {omitted} bytes] ...\n\n".encode("utf-8")
        sink.append(bytes(head) + marker + bytes(tail))
    else:
        sink.append(bytes(head) + bytes(tail))


def line_hash(line: str) -> str:
    """Short 2-char alphanumeric content hash for hashline anchored edits."""
    h = hashlib.blake2b(line.rstrip("\n").encode("utf-8"), digest_size=2).hexdigest()
    return h[:2].upper()


def format_paged_lines(lines: list[str], start_line: int, hashline: bool = False) -> str:
    out = []
    for idx, line in enumerate(lines, start=start_line):
        body = line.rstrip("\r\n")
        if hashline:
            out.append(f"{idx:>5}#{line_hash(body)}| {body}")
        else:
            out.append(f"{idx:>5}| {body}")
    return "\n".join(out)


def _atomic_write_bytes(abs_path: str, data: bytes) -> None:
    parent = os.path.dirname(abs_path) or "."
    os.makedirs(parent, exist_ok=True)
    orig_mode: int | None = None
    if os.path.exists(abs_path) and not os.path.islink(abs_path):
        try:
            orig_mode = stat.S_IMODE(os.stat(abs_path).st_mode)
        except OSError:
            orig_mode = None
    if orig_mode is None:
        um = os.umask(0o077)
        os.umask(um)
        orig_mode = 0o666 & ~um
    fd, tmp = tempfile.mkstemp(dir=parent, prefix=".la_tmp_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, orig_mode)
        os.replace(tmp, abs_path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _atomic_write(abs_path: str, content: str) -> None:
    _atomic_write_bytes(abs_path, content.encode("utf-8"))


def check_file_diagnostics(abs_path: str, content: str | None = None) -> tuple[bool, str]:
    """Run lightweight post-edit check: ruff if installed, else Python AST syntax check."""
    if not abs_path.endswith(".py"):
        return True, ""
    if content is not None:
        try:
            ast.parse(content, filename=abs_path)
        except SyntaxError as e:
            return False, f"SyntaxError at line {e.lineno}, col {e.offset}: {e.msg}"
    if shutil.which("ruff"):
        try:
            res = subprocess.run(
                ["ruff", "check", "--no-fix", "--output-format", "concise", abs_path],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if res.returncode != 0 and res.stdout.strip():
                return True, "ruff diagnostics:\n" + truncate_middle(res.stdout.strip(), 1200)
        except (OSError, subprocess.SubprocessError):
            pass
    return True, ""


def make_unified_diff(path_label: str, old: str, new: str, max_chars: int = 1800) -> str:
    diff = "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=f"a/{path_label}",
            tofile=f"b/{path_label}",
            n=2,
        )
    )
    return truncate_middle(diff, max_chars) if diff else "(no diff)"


# ---------- Future Screen / Computer-Use Plugin Interface ----------
class ScreenProvider(Protocol):
    """Interface for screenshot / GUI control backends."""
    def execute(self, action: str, params: dict) -> str: ...


class UnconfiguredScreenProvider:
    def execute(self, action: str, params: dict) -> str:
        return (
            f"Screen tool is a placeholder (action='{action}' not executed). "
            "Wire a ScreenProvider (e.g., scrot/grim + xdotool + vision model) in AgentConfig/ToolRuntime when ready."
        )


class LocalScreenProvider:
    """Minimal Linux GUI backend using installed scrot/grim + xdotool (fails loudly if missing)."""

    def __init__(self, screenshot_dir: str | None = None):
        self.screenshot_dir = screenshot_dir or os.path.expanduser("~/.local/share/local_agent/screenshots")

    def execute(self, action: str, params: dict) -> str:
        act = str(action or "").strip()
        if act == "screenshot":
            tool = shutil.which("scrot") or shutil.which("grim")
            if not tool:
                return "Error: screenshot requires 'scrot' (X11) or 'grim' (Wayland) installed."
            os.makedirs(self.screenshot_dir, exist_ok=True)
            dest = safe_png_path(self.screenshot_dir, params.get("name") or "screen.png", default="screen.png")
            if dest is None:
                return "Error: invalid screenshot name."
            try:
                res = subprocess.run([tool, dest], capture_output=True, text=True, timeout=10)
            except (OSError, subprocess.SubprocessError) as e:
                return f"Error taking screenshot: {e}"
            if res.returncode != 0:
                return f"Error taking screenshot ({res.returncode}): {(res.stderr or res.stdout).strip()}"
            return f"Saved screenshot to {dest}"

        if act in ("click", "type", "key", "drag"):
            xdotool = shutil.which("xdotool")
            if not xdotool:
                return f"Error: screen '{act}' requires 'xdotool' installed."
            if act in ("click", "drag"):
                try:
                    x, y = int(params["x"]), int(params["y"])
                except (KeyError, ValueError, TypeError):
                    return f"Error: {act} requires integer x and y."
                if act == "click":
                    cmd = [xdotool, "mousemove", "--sync", str(x), str(y), "click", "1"]
                else:
                    cmd = [xdotool, "mousedown", "1", "mousemove", "--sync", str(x), str(y), "mouseup", "1"]
            elif act == "type":
                text = str(params.get("text") or "")
                cmd = [xdotool, "type", "--clearmodifiers", "--", text]
            else:
                key = str(params.get("text") or "").strip()
                if not key:
                    return "Error: key requires text (e.g. 'Return')."
                cmd = [xdotool, "key", "--", key]
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            except (OSError, subprocess.SubprocessError) as e:
                return f"Error executing screen '{act}': {e}"
            if res.returncode != 0:
                return f"Error executing screen '{act}' ({res.returncode}): {(res.stderr or res.stdout).strip()}"
            return f"Executed screen '{act}'."

        return f"Error: unknown screen action '{act}'."


def build_tool_schemas(config: AgentConfig, netbox_available: bool = False) -> list[dict]:
    """OpenAI-compatible tool definitions."""
    if config.edit_mode == "hashline":
        edit_desc = (
            "Edit a file using line+hash anchors returned by read_file (format 'LINE#HH'). "
            "Replaces lines start_anchor..end_anchor inclusive with new_content. Fails loudly if file drifted."
        )
        edit_params = {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_anchor": {"type": "string", "description": "e.g. '42#AB'"},
                "end_anchor": {"type": "string", "description": "e.g. '45#CD' (same as start for single line)"},
                "new_content": {"type": "string"},
            },
            "required": ["path", "start_anchor", "end_anchor", "new_content"],
        }
    else:
        edit_desc = "Replace an exact unique string in a file. Read the file first; validates Python syntax on write."
        edit_params = {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
            },
            "required": ["path", "old_string", "new_string"],
        }

    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": (
                    "Run a shell command in the workspace. Set background=true for slow commands "
                    "so they don't block or time out; check them later with job_status."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "background": {"type": "boolean", "description": "Run asynchronously and return a job_id"},
                    },
                    "required": ["command"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "job_status",
                "description": "Check output, list, or kill a background bash job.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["list", "status", "kill"]},
                        "job_id": {"type": "string"},
                    },
                    "required": ["action"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": f"Read a file in pages (default {config.read_page_lines} lines) with line numbers.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "offset": {"type": "integer", "description": "1-based start line"},
                        "limit": {"type": "integer", "description": "Number of lines to return"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_files",
                "description": "Concise regex/text search returning matching file paths and line numbers only.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "path": {"type": "string", "description": "Directory or file (default '.')"},
                    },
                    "required": ["pattern"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": edit_desc,
                "parameters": edit_params,
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create or overwrite a file atomically. Validates Python syntax and returns diagnostics.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "ask_user",
                "description": (
                    "Ask the user clarifying questions when intent, scope, or trade-offs are ambiguous. "
                    "Prefer structured 'items' so each question is asked separately with numbered options."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "items": {
                            "type": "array",
                            "description": "List of questions to ask one at a time, each with optional short choices",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "question": {"type": "string"},
                                    "options": {"type": "array", "items": {"type": "string"}},
                                },
                                "required": ["question"],
                            },
                        },
                        "questions": {"type": "string", "description": "Fallback plain-text question(s)"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "explore",
                "description": (
                    "Run a sequential, read-only fresh-context search helper over the repo and return a concise summary "
                    "(keeps large searches out of the main context)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string", "description": "What to locate or summarize"},
                        "path": {"type": "string", "description": "Starting directory (default '.')"},
                    },
                    "required": ["question"],
                },
            },
        },
    ]

    if config.enable_docs_tool:
        if os.environ.get("LOCAL_AGENT_SEARCH_URL", "").strip():
            tools.append({
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "Quick web search returning top 5 titles, URLs, and snippets (prefer this before guessing URLs).",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            })
        tools.append({
            "type": "function",
            "function": {
                "name": "lookup_docs",
                "description": "Fetch and locally cache an official documentation URL or read a local doc file, optionally filtering by query.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "source": {"type": "string", "description": "http(s) URL or local file path"},
                        "query": {"type": "string", "description": "Optional keywords to focus matching sections"},
                    },
                    "required": ["source"],
                },
            },
        })

    if config.enable_browser_tool:
        tools.append({
            "type": "function",
            "function": {
                "name": "browser",
                "description": (
                    "Control an isolated local browser (open, read, click, type, screenshot). "
                    "Returns numbered interactive elements for click/type — click real links instead of guessing deep URLs."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["open", "read", "click", "type", "screenshot"]},
                        "url": {"type": "string"},
                        "element_id": {"type": "string"},
                        "text": {"type": "string"},
                        "press_enter": {"type": "boolean"},
                        "name": {"type": "string"},
                    },
                    "required": ["action"],
                },
            },
        })

    if config.enable_netbox_tool and netbox_available:
        tools.append({
            "type": "function",
            "function": {
                "name": "netbox",
                "description": (
                    "Run commands in a quarantined, internet-enabled throwaway VM with NO host workspace mounted. "
                    "Prefer this for untrusted downloads, web fetches, or testing sketchy files. "
                    "Use copy_out (user-confirmed) only when bringing a verified file into the workspace."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["run", "status", "stop", "copy_out"]},
                        "command": {"type": "string", "description": "Shell command to run inside the Netbox VM"},
                        "remote_path": {"type": "string", "description": "File path inside the Netbox VM (for copy_out)"},
                        "local_path": {"type": "string", "description": "Destination path inside workspace (for copy_out)"},
                    },
                    "required": ["action"],
                },
            },
        })

    if config.enable_screen_tool:
        tools.append({
            "type": "function",
            "function": {
                "name": "screen",
                "description": "Inspect or interact with the desktop screen (screenshot, click, type, key).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["screenshot", "click", "type", "key", "drag"]},
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                        "text": {"type": "string"},
                    },
                    "required": ["action"],
                },
            },
        })
    return tools


class ToolRuntime:
    def __init__(
        self,
        config: AgentConfig,
        state: StateStore,
        ask_fn: Callable[[str], str] | None = None,
        screen_provider: ScreenProvider | None = None,
        explore_fn: Callable[[str, str], str] | None = None,
        jobs: JobManager | None = None,
        docs: DocsFetcher | None = None,
        browser: BrowserBackend | None = None,
        netbox: NetboxVM | None = None,
    ):
        self.config = config
        self.state = state
        self.ask_fn = ask_fn or (lambda q: input(f"\n[Agent asks] {q}\n> "))
        self.screen_provider: ScreenProvider = screen_provider or (
            LocalScreenProvider() if config.enable_screen_tool else UnconfiguredScreenProvider()
        )
        self.explore_fn = explore_fn
        jobs_dir = os.path.join(self.state.root, "jobs")
        docs_dir = os.path.join(self.state.root, "docs_cache")
        for p in (jobs_dir, docs_dir):
            if os.path.islink(p) or not is_within_dir(self.config.workspace, p):
                raise PermissionError(f"Refusing to use symlinked/escaped runtime dir: {p}")
        self.jobs = jobs or JobManager(jobs_dir, self.config.workspace)
        self.docs = docs or DocsFetcher(docs_dir)
        self.browser: BrowserBackend = browser or PlaywrightBrowser(workspace=self.config.workspace)
        self.netbox: NetboxVM = netbox or NetboxVM()
        self.web_via_vm: bool = False
        self._last_edit_fingerprint: str | None = None
        self._noop_edit_streak: int = 0
        self._file_hashes: dict[str, str] = {}  # abs_path -> sha256 last seen/written by agent
        self.last_diff: str = ""
        self.last_bash_net_blocked: bool = False

    @staticmethod
    def _sha256_bytes(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def _record_file_hash(self, abs_path: str, data: bytes | str) -> None:
        raw = data if isinstance(data, bytes) else data.encode("utf-8")
        self._file_hashes[abs_path] = self._sha256_bytes(raw)

    def _check_external_change(self, abs_path: str, current_data: bytes | str) -> str | None:
        expected = self._file_hashes.get(abs_path)
        if expected is None:
            return None  # file not yet read in this session
        raw = current_data if isinstance(current_data, bytes) else current_data.encode("utf-8")
        actual = self._sha256_bytes(raw)
        if actual != expected:
            return (
                "Rejected: file changed externally since your last read_file. "
                "Re-read the file first so you don't overwrite hand edits."
            )
        return None

    def _resolve(self, path: str, allow_outside: bool = False) -> str:
        expanded = os.path.expanduser(path)
        candidate = expanded if os.path.isabs(expanded) else os.path.join(self.config.workspace, expanded)
        resolved = os.path.realpath(candidate)
        if not allow_outside and not is_within_dir(self.config.workspace, resolved):
            raise PermissionError(f"Path escapes workspace: {path}")
        return resolved

    def execute(self, name: str, args: dict, allow_outside: bool = False, allow_network: bool = False, expected_sha256: str = "") -> str:
        self.last_diff = ""
        self.last_bash_net_blocked = False
        try:
            return self._execute_inner(name, args, allow_outside=allow_outside, allow_network=allow_network, expected_sha256=expected_sha256)
        except PermissionError as e:
            return f"Error: {e}"

    def _execute_inner(self, name: str, args: dict, allow_outside: bool = False, allow_network: bool = False, expected_sha256: str = "") -> str:
        if name == "bash":
            return self._bash(args, allow_network=allow_network)
        if name == "job_status":
            return self._job_status(args)
        if name == "read_file":
            return self._read_file(args, allow_outside=allow_outside)
        if name == "search_files":
            return self._search_files(args, allow_outside=allow_outside)
        if name == "edit_file":
            return self._edit_file(args, allow_outside=allow_outside)
        if name == "write_file":
            return self._write_file(args, allow_outside=allow_outside)
        if name == "ask_user":
            return self._ask_user(args)
        if name == "explore":
            if not self.explore_fn:
                return "Error: explore helper is not configured."
            return self.explore_fn(str(args.get("question") or ""), str(args.get("path") or "."))
        if name == "web_search":
            if not self.config.enable_docs_tool:
                return "Error: web_search is disabled (pass --enable-docs)."
            return web_search(str(args.get("query") or ""))
        if name == "lookup_docs":
            if not self.config.enable_docs_tool:
                return "Error: lookup_docs is disabled (pass --enable-docs)."
            src = str(args.get("source") or "").strip()
            q = str(args.get("query") or "")
            if src.startswith(("http://", "https://")):
                if self.web_via_vm and self.netbox.available():
                    raw = self.netbox.fetch_url(src)
                    if q and not raw.startswith("Error:"):
                        from .docs import _extract_matching_sections
                        hdr, _, body = raw.partition("\n")
                        return f"{hdr}\n{_extract_matching_sections(body, q, 4000)}"
                    return raw
                return self.docs.fetch_url(src, query=q)
            return self.docs.read_local_doc(self._resolve(src, allow_outside=allow_outside), query=q)
        if name == "browser":
            if not self.config.enable_browser_tool:
                return "Error: browser tool is disabled (pass --enable-browser)."
            return self.browser.execute(str(args.get("action") or ""), args)
        if name == "netbox":
            if not self.config.enable_netbox_tool:
                return "Error: netbox tool is disabled."
            return self._netbox(args, allow_outside=allow_outside, expected_sha256=expected_sha256)
        if name == "screen":
            if not self.config.enable_screen_tool:
                return "Error: screen tool is disabled (set enable_screen_tool=True)."
            return self.screen_provider.execute(str(args.get("action", "")), args)
        return f"Error: unknown tool '{name}'."

    def _bash(self, args: dict, allow_network: bool = False) -> str:
        cmd = str(args.get("command") or "").strip()
        if not cmd:
            return "Error: empty command."
        use_bwrap = bwrap_available()
        popen_cmd = build_bwrap_cmd(self.config.workspace, self.config.mode, cmd, allow_network=allow_network) if use_bwrap else None
        if args.get("background"):
            job = self.jobs.start(cmd, popen_args=popen_cmd)
            return f"Started background job {job.job_id} (pid {job.pid}). Log: {job.log_path}"
        if popen_cmd is not None:
            proc = subprocess.Popen(
                popen_cmd,
                shell=False,
                cwd=self.config.workspace,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=safe_subprocess_env(),
                start_new_session=True,
            )
        else:
            proc = subprocess.Popen(
                cmd,
                shell=True,
                cwd=self.config.workspace,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=safe_subprocess_env(),
                start_new_session=True,
            )
        out_sink: list[bytes] = []
        err_sink: list[bytes] = []
        t_out = threading.Thread(target=_read_stream_bounded, args=(proc.stdout, out_sink), daemon=True)
        t_err = threading.Thread(target=_read_stream_bounded, args=(proc.stderr, err_sink), daemon=True)
        t_out.start()
        t_err.start()
        try:
            proc.wait(timeout=self.config.bash_timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                proc.kill()
            proc.wait()
            t_out.join(timeout=1.0)
            t_err.join(timeout=1.0)
            return f"Error: command timed out after {self.config.bash_timeout_s}s."
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        stdout = (out_sink[0] if out_sink else b"").decode("utf-8", errors="replace")
        stderr = (err_sink[0] if err_sink else b"").decode("utf-8", errors="replace")
        out = (stdout or "") + (("\n[stderr]\n" + stderr) if stderr else "")
        out = out.strip()
        if use_bwrap and not allow_network and proc.returncode != 0 and _NET_ERR_RX.search(out):
            self.last_bash_net_blocked = True
        if not out:
            # SWE-agent ACI lesson: never return total silence
            return f"Command completed (exit {proc.returncode}) with no output."
        prefix = f"Exit code {proc.returncode}\n" if proc.returncode != 0 else ""
        return prefix + truncate_middle(out, self.config.max_output_chars)

    def _job_status(self, args: dict) -> str:
        action = str(args.get("action") or "list")
        if action == "list":
            rows = self.jobs.list_jobs()
            if not rows:
                return "No background jobs."
            return "\n".join(f"{r['job_id']} [{r['status']}, {r['elapsed_s']}s] pid={r['pid']} {r['command']}" for r in rows)
        jid = str(args.get("job_id") or "").strip()
        if not jid:
            return "Error: missing job_id."
        if action == "kill":
            return self.jobs.kill(jid)
        return self.jobs.tail(jid)

    def _read_file(self, args: dict, allow_outside: bool = False) -> str:
        raw_path = str(args.get("path") or "").strip()
        if not raw_path:
            return "Error: missing path."
        fp = self._resolve(raw_path, allow_outside=allow_outside)
        if not os.path.isfile(fp):
            return f"Error: file not found: {raw_path}"
        offset = max(1, int(args.get("offset") or 1))
        limit = max(1, min(400, int(args.get("limit") or self.config.read_page_lines)))
        try:
            with open(fp, "rb") as fb:
                sample = fb.read(4096)
                if b"\x00" in sample:
                    return f"Error: binary file (not displayed): {raw_path} ({os.path.getsize(fp)} bytes)"
                raw_bytes = sample + fb.read()
            full_text = raw_bytes.decode("utf-8", errors="replace")
            all_lines = full_text.splitlines(keepends=True)
        except OSError as e:
            return f"Error reading file: {e}"
        self._record_file_hash(fp, raw_bytes)
        self._last_edit_fingerprint = None
        self._noop_edit_streak = 0
        total = len(all_lines)
        start_i = offset - 1
        end_i = min(total, start_i + limit)
        if start_i >= total and total > 0:
            return f"Error: offset {offset} beyond end of file ({total} lines)."
        chunk = format_paged_lines(all_lines[start_i:end_i], offset, hashline=(self.config.edit_mode == "hashline"))
        header = f"{raw_path} (lines {offset}-{end_i} of {total})"
        footer = f"\n... ({total - end_i} more lines; use offset={end_i + 1})" if end_i < total else ""
        return f"{header}\n{chunk}{footer}"

    def _search_files(self, args: dict, allow_outside: bool = False) -> str:
        pattern = str(args.get("pattern") or "")
        if not pattern:
            return "Error: missing pattern."
        target = self._resolve(str(args.get("path") or "."), allow_outside=allow_outside)
        if shutil.which("rg"):
            cmd = ["rg", "-n", "--no-follow", "--no-heading", "--max-count", "5", "--max-columns", "160", "-m", "5", "--", pattern, target]
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
                if res.returncode not in (0, 1):
                    detail = (res.stderr or res.stdout or f"exit {res.returncode}").strip()
                    return f"Search error: {detail}"
                if res.returncode == 1 or not res.stdout.strip():
                    return f"No matches for {pattern!r}."
                lines = res.stdout.strip().splitlines()[: self.config.search_max_matches]
                # Make paths relative to workspace for compactness without rewriting line text
                ws_pfx = self.config.workspace + os.sep
                ws_real_pfx = os.path.realpath(self.config.workspace) + os.sep
                rel_lines = [
                    ln.removeprefix(ws_pfx).removeprefix(ws_real_pfx)
                    for ln in lines
                ]
                return "\n".join(rel_lines)
            except (OSError, subprocess.SubprocessError) as e:
                return f"Search error: {e}"
        # Fallback pure-Python search
        try:
            rx = re.compile(pattern)
        except re.error as e:
            return f"Invalid regex: {e}"
        hits = []
        walk_root = [target] if os.path.isfile(target) else None
        if walk_root:
            files = walk_root
        else:
            files = []
            for r, dirs, fnames in os.walk(target):
                dirs[:] = [d for d in dirs if d not in (".git", ".agent_state", "__pycache__", "node_modules")]
                for fn in fnames:
                    files.append(os.path.join(r, fn))
        for fp in files:
            if os.path.islink(fp) or (not allow_outside and not is_within_dir(self.config.workspace, fp)):
                continue
            try:
                with open(fp, encoding="utf-8", errors="ignore") as f:
                    for lno, line in enumerate(f, 1):
                        if rx.search(line):
                            rel = os.path.relpath(fp, self.config.workspace)
                            hits.append(f"{rel}:{lno}: {line.strip()[:120]}")
                            if len(hits) >= self.config.search_max_matches:
                                return "\n".join(hits)
            except OSError:
                continue
        return "\n".join(hits) if hits else f"No matches for {pattern!r}."

    def _check_noop_loop(self, fingerprint: str) -> str | None:
        if fingerprint == self._last_edit_fingerprint:
            self._noop_edit_streak += 1
            if self._noop_edit_streak >= 2:
                return "E_NOOP_LOOP: identical edit repeated. Re-read the file or try a different approach."
        else:
            self._last_edit_fingerprint = fingerprint
            self._noop_edit_streak = 0
        return None

    def _parse_anchor(self, anchor: str) -> tuple[int, str] | None:
        m = re.match(r"^\s*(\d+)\s*#\s*([0-9A-Fa-f]{2})\s*$", str(anchor or ""))
        if not m:
            return None
        return int(m.group(1)), m.group(2).upper()

    def _edit_file(self, args: dict, allow_outside: bool = False) -> str:
        raw_path = str(args.get("path") or "").strip()
        if not raw_path:
            return "Error: missing path."
        fp = self._resolve(raw_path, allow_outside=allow_outside)
        if not os.path.isfile(fp):
            return f"Error: file not found: {raw_path}"
        fp_key = hashlib.sha1(json.dumps({"p": fp, "a": args}, sort_keys=True).encode()).hexdigest()
        loop_err = self._check_noop_loop(fp_key)
        if loop_err:
            return loop_err

        with open(fp, "rb") as fb:
            raw_bytes = fb.read()
        ext_err = self._check_external_change(fp, raw_bytes)
        if ext_err:
            return ext_err
        try:
            old_content = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as e:
            return f"Error: refusing to edit non-UTF-8 file '{raw_path}' ({e})."

        if self.config.edit_mode == "hashline":
            sa = self._parse_anchor(args.get("start_anchor", ""))
            ea = self._parse_anchor(args.get("end_anchor", ""))
            if not sa or not ea:
                return "Error: invalid anchor format. Use 'LINE#HH' from read_file."
            lines = old_content.splitlines(keepends=True)
            s_ln, s_h = sa
            e_ln, e_h = ea
            if s_ln < 1 or e_ln < s_ln or e_ln > len(lines):
                return f"Error: anchor line range {s_ln}-{e_ln} out of bounds (file has {len(lines)} lines)."
            if line_hash(lines[s_ln - 1].rstrip("\r\n")) != s_h or line_hash(lines[e_ln - 1].rstrip("\r\n")) != e_h:
                return "Error: stale anchor hash — file changed since read_file. Re-read the file and retry."
            eol = "\r\n" if lines[s_ln - 1].endswith("\r\n") else "\n"
            replacement = str(args.get("new_content", ""))
            if eol == "\r\n" and "\r\n" not in replacement:
                replacement = replacement.replace("\n", "\r\n")
            if replacement and not replacement.endswith(eol):
                replacement += eol
            new_content = "".join(lines[: s_ln - 1]) + replacement + "".join(lines[e_ln:])
        else:
            old_s = str(args.get("old_string", ""))
            new_s = str(args.get("new_string", ""))
            if not old_s:
                return "Error: old_string cannot be empty."
            if "\r\n" in old_content and "\r\n" not in old_s and old_s not in old_content:
                old_s = old_s.replace("\n", "\r\n")
                if "\r\n" not in new_s:
                    new_s = new_s.replace("\n", "\r\n")
            cnt = old_content.count(old_s)
            if cnt == 0:
                return "Error: old_string not found. Re-read the target lines with read_file and match whitespace exactly."
            if cnt > 1:
                return f"Error: old_string matched {cnt} times. Include 1–2 surrounding lines to make it unique."
            new_content = old_content.replace(old_s, new_s, 1)

        if new_content == old_content:
            return "No-op: edit produced identical content."

        # Pre-write AST validation (SWE-agent ACI lesson: reject broken syntax before saving!)
        if self.config.auto_lint and fp.endswith(".py"):
            ok, msg = check_file_diagnostics(fp, new_content)
            if not ok:
                return f"Rejected edit (file NOT modified) — {msg}"

        self.state.backup_before_write(fp)
        _atomic_write(fp, new_content)
        self._record_file_hash(fp, new_content)
        self.state.record_file_touched(fp)
        self.last_diff = make_unified_diff(raw_path, old_content, new_content)
        diag = ""
        if self.config.auto_lint and fp.endswith(".py"):
            _, diag = check_file_diagnostics(fp, None)
        return f"Edited {raw_path}.\n{self.last_diff}" + (f"\n\n{diag}" if diag else "")

    def _write_file(self, args: dict, allow_outside: bool = False) -> str:
        raw_path = str(args.get("path") or "").strip()
        content = str(args.get("content", ""))
        if not raw_path:
            return "Error: missing path."
        fp = self._resolve(raw_path, allow_outside=allow_outside)
        if self.config.auto_lint and fp.endswith(".py"):
            ok, msg = check_file_diagnostics(fp, content)
            if not ok:
                return f"Rejected write (file NOT modified) — {msg}"
        if os.path.isfile(fp):
            if fp not in self._file_hashes:
                return (
                    f"Rejected: '{raw_path}' already exists and has not been read in this session. "
                    "Call read_file first before overwriting it."
                )
            with open(fp, "rb") as fb:
                old_bytes = fb.read()
            ext_err = self._check_external_change(fp, old_bytes)
            if ext_err:
                return ext_err
            old_content = old_bytes.decode("utf-8", errors="replace")
        else:
            old_content = ""
        self.state.backup_before_write(fp)
        _atomic_write(fp, content)
        self._record_file_hash(fp, content)
        self.state.record_file_touched(fp)
        self.last_diff = make_unified_diff(raw_path, old_content, content)
        diag = ""
        if self.config.auto_lint and fp.endswith(".py"):
            _, diag = check_file_diagnostics(fp, None)
        return f"Wrote {raw_path} ({len(content)} chars)." + (f"\n\n{diag}" if diag else "")

    def _netbox(self, args: dict, allow_outside: bool = False, expected_sha256: str = "") -> str:
        act = str(args.get("action") or "status").strip()
        if act == "status":
            return self.netbox.status()
        if act == "stop":
            return self.netbox.stop()
        if act == "run":
            return self.netbox.run(
                str(args.get("command") or ""),
                timeout_s=self.config.bash_timeout_s,
                max_output_chars=self.config.max_output_chars,
            )
        if act == "copy_out":
            remote_path = str(args.get("remote_path") or "").strip()
            local_path = str(args.get("local_path") or "").strip()
            if not remote_path or not local_path:
                return "Error: copy_out requires remote_path and local_path."
            dest = self._resolve(local_path, allow_outside=allow_outside)
            if os.path.islink(dest):
                return f"Error: refusing to overwrite symlink '{local_path}'."
            try:
                if expected_sha256:
                    data, digest = self.netbox.read_file_bytes(remote_path, expected_sha256=expected_sha256)
                else:
                    data, digest = self.netbox.read_file_bytes(remote_path)
            except RuntimeError as e:
                return f"Error: {e}"
            self.state.backup_before_write(dest)
            _atomic_write_bytes(dest, data)
            self._record_file_hash(dest, data)
            self.state.record_file_touched(dest)
            return f"Copied '{remote_path}' from Netbox VM to '{local_path}' ({len(data)} bytes, sha256={digest})."
        return f"Error: unknown netbox action '{act}'."

    def _ask_user(self, args: dict) -> str:
        raw_items = args.get("items")
        if isinstance(raw_items, list) and raw_items:
            valid = [it for it in raw_items if isinstance(it, dict) and str(it.get("question") or "").strip()]
            if valid:
                total = len(valid)
                answers: list[str] = []
                for idx, it in enumerate(valid, 1):
                    q_txt = str(it.get("question") or "").strip()
                    opts = [str(o).strip() for o in (it.get("options") or []) if str(o).strip()]
                    lines = [f"[{idx}/{total}] {q_txt}"]
                    for o_i, opt in enumerate(opts, 1):
                        lines.append(f"  {o_i}) {opt}")
                    if opts:
                        lines.append("  (enter number or type your own)")
                    raw_ans = str(self.ask_fn("\n".join(lines)) or "").strip()
                    resolved = raw_ans
                    if opts and raw_ans.isdigit():
                        pick = int(raw_ans)
                        if 1 <= pick <= len(opts):
                            resolved = opts[pick - 1]
                    answers.append(f"Q{idx}: {q_txt}\nA{idx}: {resolved}")
                return "User answered:\n" + "\n".join(answers)

        q = str(args.get("questions") or "").strip()
        if not q:
            return "Error: empty questions."
        # Split multiple separate '?' paragraphs into individual prompts
        blocks = [b.strip() for b in re.split(r"\n\s*\n", q) if b.strip()]
        if len(blocks) >= 2 and all("?" in b for b in blocks):
            total = len(blocks)
            answers = []
            for idx, blk in enumerate(blocks, 1):
                raw_ans = str(self.ask_fn(f"[{idx}/{total}] {blk}") or "").strip()
                answers.append(f"Q{idx}: {blk}\nA{idx}: {raw_ans}")
            return "User answered:\n" + "\n".join(answers)
        ans = self.ask_fn(q)
        return f"User answered: {ans}"
