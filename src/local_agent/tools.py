"""Tool runtime with SWE-agent-style ACI guardrails and pluggable edit & screen backends."""
import ast
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
from typing import Callable, Protocol

from .browser import BrowserBackend, PlaywrightBrowser
from .config import AgentConfig
from .context import truncate_middle
from .docs import DocsFetcher, web_search
from .jobs import JobManager
from .state import StateStore


def line_hash(line: str) -> str:
    """Short 2-char alphanumeric content hash for hashline anchored edits."""
    h = hashlib.blake2b(line.rstrip("\n").encode("utf-8"), digest_size=2).hexdigest()
    return h[:2].upper()


def format_paged_lines(lines: list[str], start_line: int, hashline: bool = False) -> str:
    out = []
    for idx, line in enumerate(lines, start=start_line):
        body = line.rstrip("\n")
        if hashline:
            out.append(f"{idx:>5}#{line_hash(body)}| {body}")
        else:
            out.append(f"{idx:>5}| {body}")
    return "\n".join(out)


def _atomic_write(abs_path: str, content: str) -> None:
    os.makedirs(os.path.dirname(abs_path) or ".", exist_ok=True)
    tmp = abs_path + ".local_agent.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, abs_path)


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
    """Implement this later (e.g., mss/scrot + xdotool + VLM mmproj) to enable GUI control."""
    def execute(self, action: str, params: dict) -> str: ...


class UnconfiguredScreenProvider:
    def execute(self, action: str, params: dict) -> str:
        return (
            f"Screen tool is a placeholder (action='{action}' not executed). "
            "Wire a ScreenProvider (e.g., scrot/mss + xdotool + vision model) in AgentConfig/ToolRuntime when ready."
        )


def build_tool_schemas(config: AgentConfig) -> list[dict]:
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
                "description": "Ask the user clarifying questions when intent, scope, or trade-offs are ambiguous.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "questions": {"type": "string", "description": "Concise question(s) for the user"},
                    },
                    "required": ["questions"],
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
                    "Returns numbered interactive elements for click/type."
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
    ):
        self.config = config
        self.state = state
        self.ask_fn = ask_fn or (lambda q: input(f"\n[Agent asks] {q}\n> "))
        self.screen_provider: ScreenProvider = screen_provider or UnconfiguredScreenProvider()
        self.explore_fn = explore_fn
        self.jobs = jobs or JobManager(os.path.join(self.state.root, "jobs"), self.config.workspace)
        self.docs = docs or DocsFetcher(os.path.join(self.state.root, "docs_cache"))
        self.browser: BrowserBackend = browser or PlaywrightBrowser()
        self._last_edit_fingerprint: str | None = None
        self._noop_edit_streak: int = 0
        self._file_hashes: dict[str, str] = {}  # abs_path -> sha256 last seen/written by agent
        self.last_diff: str = ""

    @staticmethod
    def _sha256_bytes(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def _record_file_hash(self, abs_path: str, content: str) -> None:
        self._file_hashes[abs_path] = self._sha256_bytes(content.encode("utf-8"))

    def _check_external_change(self, abs_path: str, current_content: str) -> str | None:
        expected = self._file_hashes.get(abs_path)
        if expected is None:
            return None  # file not yet read in this session
        actual = self._sha256_bytes(current_content.encode("utf-8"))
        if actual != expected:
            return (
                "Rejected: file changed externally since your last read_file. "
                "Re-read the file first so you don't overwrite hand edits."
            )
        return None

    def _resolve(self, path: str) -> str:
        expanded = os.path.expanduser(path)
        return expanded if os.path.isabs(expanded) else os.path.abspath(os.path.join(self.config.workspace, expanded))

    def execute(self, name: str, args: dict) -> str:
        self.last_diff = ""
        if name == "bash":
            return self._bash(args)
        if name == "job_status":
            return self._job_status(args)
        if name == "read_file":
            return self._read_file(args)
        if name == "search_files":
            return self._search_files(args)
        if name == "edit_file":
            return self._edit_file(args)
        if name == "write_file":
            return self._write_file(args)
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
                return self.docs.fetch_url(src, query=q)
            return self.docs.read_local_doc(self._resolve(src), query=q)
        if name == "browser":
            if not self.config.enable_browser_tool:
                return "Error: browser tool is disabled (pass --enable-browser)."
            return self.browser.execute(str(args.get("action") or ""), args)
        if name == "screen":
            if not self.config.enable_screen_tool:
                return "Error: screen tool is disabled (set enable_screen_tool=True)."
            return self.screen_provider.execute(str(args.get("action", "")), args)
        return f"Error: unknown tool '{name}'."

    def _bash(self, args: dict) -> str:
        cmd = str(args.get("command") or "").strip()
        if not cmd:
            return "Error: empty command."
        if args.get("background"):
            job = self.jobs.start(cmd)
            return f"Started background job {job.job_id} (pid {job.pid}). Log: {job.log_path}"
        try:
            res = subprocess.run(
                cmd,
                shell=True,
                cwd=self.config.workspace,
                capture_output=True,
                text=True,
                timeout=self.config.bash_timeout_s,
            )
        except subprocess.TimeoutExpired:
            return f"Error: command timed out after {self.config.bash_timeout_s}s."
        out = (res.stdout or "") + (("\n[stderr]\n" + res.stderr) if res.stderr else "")
        out = out.strip()
        if not out:
            # SWE-agent ACI lesson: never return total silence
            return f"Command completed (exit {res.returncode}) with no output."
        prefix = f"Exit code {res.returncode}\n" if res.returncode != 0 else ""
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

    def _read_file(self, args: dict) -> str:
        raw_path = str(args.get("path") or "").strip()
        if not raw_path:
            return "Error: missing path."
        fp = self._resolve(raw_path)
        if not os.path.isfile(fp):
            return f"Error: file not found: {raw_path}"
        offset = max(1, int(args.get("offset") or 1))
        limit = max(1, min(400, int(args.get("limit") or self.config.read_page_lines)))
        try:
            with open(fp, encoding="utf-8", errors="replace") as f:
                full_text = f.read()
            all_lines = full_text.splitlines(keepends=True)
        except OSError as e:
            return f"Error reading file: {e}"
        self._record_file_hash(fp, full_text)
        total = len(all_lines)
        start_i = offset - 1
        end_i = min(total, start_i + limit)
        if start_i >= total and total > 0:
            return f"Error: offset {offset} beyond end of file ({total} lines)."
        chunk = format_paged_lines(all_lines[start_i:end_i], offset, hashline=(self.config.edit_mode == "hashline"))
        header = f"{raw_path} (lines {offset}-{end_i} of {total})"
        footer = f"\n... ({total - end_i} more lines; use offset={end_i + 1})" if end_i < total else ""
        return f"{header}\n{chunk}{footer}"

    def _search_files(self, args: dict) -> str:
        pattern = str(args.get("pattern") or "")
        if not pattern:
            return "Error: missing pattern."
        target = self._resolve(str(args.get("path") or "."))
        if shutil.which("rg"):
            cmd = ["rg", "-n", "--no-heading", "--max-count", "5", "--max-columns", "160", "-m", "5", pattern, target]
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
                if res.returncode == 1 or not res.stdout.strip():
                    return f"No matches for {pattern!r}."
                lines = res.stdout.strip().splitlines()[: self.config.search_max_matches]
                # Make paths relative to workspace for compactness
                rel_lines = [ln.replace(self.config.workspace + os.sep, "") for ln in lines]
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

    def _edit_file(self, args: dict) -> str:
        raw_path = str(args.get("path") or "").strip()
        if not raw_path:
            return "Error: missing path."
        fp = self._resolve(raw_path)
        if not os.path.isfile(fp):
            return f"Error: file not found: {raw_path}"
        fp_key = hashlib.sha1(json.dumps({"p": fp, "a": args}, sort_keys=True).encode()).hexdigest()
        loop_err = self._check_noop_loop(fp_key)
        if loop_err:
            return loop_err

        with open(fp, encoding="utf-8", errors="replace") as f:
            old_content = f.read()

        ext_err = self._check_external_change(fp, old_content)
        if ext_err:
            return ext_err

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
            if line_hash(lines[s_ln - 1]) != s_h or line_hash(lines[e_ln - 1]) != e_h:
                return "Error: stale anchor hash — file changed since read_file. Re-read the file and retry."
            replacement = str(args.get("new_content", ""))
            if replacement and not replacement.endswith("\n"):
                replacement += "\n"
            new_content = "".join(lines[: s_ln - 1]) + replacement + "".join(lines[e_ln:])
        else:
            old_s = str(args.get("old_string", ""))
            new_s = str(args.get("new_string", ""))
            if not old_s:
                return "Error: old_string cannot be empty."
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

    def _write_file(self, args: dict) -> str:
        raw_path = str(args.get("path") or "").strip()
        content = str(args.get("content", ""))
        if not raw_path:
            return "Error: missing path."
        fp = self._resolve(raw_path)
        if self.config.auto_lint and fp.endswith(".py"):
            ok, msg = check_file_diagnostics(fp, content)
            if not ok:
                return f"Rejected write (file NOT modified) — {msg}"
        if os.path.isfile(fp):
            with open(fp, encoding="utf-8", errors="replace") as f:
                old_content = f.read()
            ext_err = self._check_external_change(fp, old_content)
            if ext_err:
                return ext_err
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

    def _ask_user(self, args: dict) -> str:
        q = str(args.get("questions") or "").strip()
        if not q:
            return "Error: empty questions."
        ans = self.ask_fn(q)
        return f"User answered: {ans}"
