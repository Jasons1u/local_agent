"""Pre-tool safety & workflow guardrails (plan/build mode, shlex command parsing, custom confirm patterns)."""
from dataclasses import dataclass
import json
import os
import re

from .context import is_within_dir
from .shell_parse import (
    INTERPRETERS,
    command_needs_network,
    git_subcommand,
    has_short_flag,
    is_chmod_exec,
    is_git_destructive,
    is_mutating_segment,
    is_network_upload,
    parse_shell_pipelines,
    unwrap_command,
)

SLEEP_LOOP_RX = re.compile(r"\b(until|while)\b.*?\bdo\b(?:(?!\bdone\b).)*?\bsleep\s+(\d+(?:\.\d+)?)", re.S)
BACKGROUND_RX = re.compile(r"(?<![&>])&\s*(?:$|\n|\))|\bnohup\b|\bsetsid\b")
DANGEROUS_RM_RX = re.compile(r"(?:/[\w.-]+/)*\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+|--recursive\b|--force\b)", re.M)
BUILTIN_CONFIRM_PATTERNS: dict[str, tuple[re.Pattern, str]] = {
    "pipe_to_shell": (
        re.compile(r"(?:/[\w.-]+/)*\b(curl|wget)\b[^;&\n]*\|\s*(?:/[\w.-]+/)*(sh|bash|zsh|python3?)\b", re.I | re.M),
        "Piping network download directly into a shell or interpreter",
    ),
    "sudo_exec": (
        re.compile(r"(?:^|[;&|\n`\"]|\$\(|[']|\bexec\s+)\s*(?:/[\w.-]+/)*sudo\b", re.M),
        "Privileged command via sudo",
    ),
    "chmod_exec": (
        re.compile(r"(?:/[\w.-]+/)*\bchmod\s+(?:-[A-Za-z]+\s+)*(?:[ugoa]*\+[rwxXst]*x|[0-7]*[1357][0-7]{0,2})\b", re.M),
        "Marking a file executable with chmod",
    ),
}
# Defense-in-depth regex fallback for PLAN mode (used alongside shlex parser; OS ro-bind is real isolation).
MUTATING_BASH_RX = re.compile(
    r"(?:^|[;&|\n`]|\$\()\s*(?:(?:env|command|exec)\s+)*(?:/[\w.-]+/)*"
    r"(?:rm|mv|cp|mkdir|rmdir|touch|chmod|chown|dd|truncate|ln|install|patch|rsync|unzip|"
    r"tar\s+[^;&|\n]*-[a-zA-Z]*x|find\b[^;&|\n]*-delete\b|"
    r"git\s+(?:commit|push|reset|checkout|clean|rebase|merge|apply|am|cherry-pick|"
    r"branch\s+-[dDmM]|tag\b|stash\b|switch\b|restore\b|config\b|gc\b)|"
    r"pip\s+install|apt(?:-get)?\s+install|sed\s+-i|perl\s+-[ie]|awk\s+[^;&|\n]*-i\s*inplace|"
    r"tee\s+|curl\b[^;&|\n]*(?:-o|-O|--output)\b|wget\b[^;&|\n]*(?:-O|--output-document)\b|"
    r"(?:ba|z)?sh\s+-c|eval\b|xargs\b|python3?\s+-c|node\s+-e|ruby\s+-e)"
    r"|>{1,2}\s*(?!&|/dev/null(?:\s|[;&|\n)]|$))\S",
    re.M,
)
_SENSITIVE_PARTS = (".git", ".agent_memory", ".ssh", ".aws", ".gnupg", ".docker", ".kube")
_SENSITIVE_STATE_FILES = ("permissions.json", "guards.json")
_SENSITIVE_BASENAMES = ("AGENTS.md", ".netrc", ".git-credentials")
_SENSITIVE_BASH_PATH_RX = re.compile(
    r"(?:\.git/(?:config|hooks(?:/|$|\s|['\"])|info/attributes)|"
    r"\.agent_memory\b|"
    r"\.agent_state/(?:permissions|guards)\.json|"
    r"(?:^|[/\s'\"])AGENTS\.md\b)",
    re.I,
)
_SENSITIVE_CREDS_RX = re.compile(
    r"(?:~|\$HOME|/home/[^/\s'\"]+|/root)/?\.(?:ssh|aws|gnupg)\b|/etc/shadow\b",
    re.I,
)
_BASH_WRITE_HINT_RX = re.compile(
    r"(?:>{1,2}|\btee\b|\bsed\s+-[A-Za-z]*i|\bmv\b|\bcp\b|\brm\b|\bchmod\b|\bchown\b|\bln\b|"
    r"\bpatch\b|\binstall\b|\btruncate\b|\bdd\b|\bpython3?\b|\bperl\b|\bruby\b|\bnode\b)",
    re.I,
)

__all__ = [
    "GuardDecision",
    "check_tool_call",
    "check_tool_call_all",
    "command_needs_network",
    "load_custom_confirm_patterns",
]


@dataclass
class GuardDecision:
    action: str          # "allow" | "block" | "confirm"
    reason: str = ""
    pattern_key: str = ""


def _is_sensitive_candidate(raw_path: str) -> bool:
    norm = os.path.normpath(str(raw_path or "").strip().replace("\\", "/"))
    parts = [p for p in norm.split("/") if p and p != "."]
    if not parts:
        return False
    if any(p in _SENSITIVE_PARTS for p in parts):
        return True
    if parts[-1] in _SENSITIVE_BASENAMES:
        return True
    if norm in ("/etc/shadow", "/etc/gshadow", "/proc/self/environ"):
        return True
    if ".config" in parts and "local_agent" in parts:
        return True
    if ".agent_state" in parts and parts[-1] in _SENSITIVE_STATE_FILES:
        return True
    return False


def _is_sensitive_path(raw_path: str, workspace: str | None = None) -> bool:
    cleaned = str(raw_path or "").strip()
    if _is_sensitive_candidate(cleaned):
        return True
    if workspace and cleaned:
        expanded = os.path.expanduser(cleaned)
        candidate = expanded if os.path.isabs(expanded) else os.path.join(workspace, expanded)
        resolved = os.path.realpath(candidate)
        if _is_sensitive_candidate(resolved):
            return True
        ws_real = os.path.realpath(workspace)
        if is_within_dir(ws_real, resolved):
            rel = os.path.relpath(resolved, ws_real)
            if _is_sensitive_candidate(rel):
                return True
    return False


def _is_outside_workspace(tool_name: str, args: dict, workspace: str | None) -> str | None:
    if not workspace:
        return None
    raw = ""
    if tool_name in ("read_file", "search_files", "edit_file", "write_file"):
        raw = str(args.get("path") or ("." if tool_name == "search_files" else "")).strip()
    elif tool_name == "lookup_docs":
        src = str(args.get("source") or "").strip()
        if not src.startswith(("http://", "https://")):
            raw = src
    if not raw:
        return None
    expanded = os.path.expanduser(raw)
    candidate = expanded if os.path.isabs(expanded) else os.path.join(workspace, expanded)
    if not is_within_dir(workspace, candidate):
        return raw
    return None


def load_custom_confirm_patterns(paths: list[str]) -> dict[str, str]:
    """Load optional untracked JSON files mapping {key: regex}; earlier (global) files take precedence."""
    merged: dict[str, str] = {}
    for fp in paths:
        if not fp or not os.path.isfile(fp):
            continue
        try:
            with open(fp, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                for k, v in data.items():
                    if isinstance(k, str) and isinstance(v, str) and v.strip():
                        merged.setdefault(k, v)
        except (ValueError, OSError):
            continue
    return merged


def check_tool_call_all(
    tool_name: str,
    args: dict,
    mode: str = "build",
    allowed_patterns: set[str] | None = None,
    custom_confirm_patterns: dict[str, str] | None = None,
    workspace: str | None = None,
    auto_outside: bool = False,
) -> list[GuardDecision]:
    allowed = allowed_patterns or set()
    outside = _is_outside_workspace(tool_name, args, workspace)

    # 1. Plan mode: strictly read-only
    if mode == "plan":
        act = str(args.get("action") or "").strip()
        if tool_name in ("edit_file", "write_file"):
            return [GuardDecision("block", f"Blocked '{tool_name}' in PLAN mode. Switch to /build before modifying files.")]
        if tool_name == "screen" and act in ("click", "type", "key", "drag"):
            return [GuardDecision("block", "Blocked screen input action in PLAN mode.")]
        if tool_name == "job_status" and act == "kill":
            return [GuardDecision("block", "Blocked killing a background job in PLAN mode.")]
        if tool_name == "browser" and act in ("click", "type", "screenshot"):
            return [GuardDecision("block", f"Blocked browser '{act}' action in PLAN mode.")]
        if tool_name == "browser" and act == "open":
            return [GuardDecision("confirm", f"Outbound browser navigation in PLAN mode: {str(args.get('url') or '').strip()}", pattern_key="")]
        if tool_name == "netbox" and act == "copy_out":
            return [GuardDecision("block", "Blocked netbox 'copy_out' in PLAN mode. Switch to /build to copy files into workspace.")]
        if tool_name == "netbox" and act == "run":
            return [GuardDecision("confirm", f"Outbound command in quarantined Netbox VM (PLAN mode): {str(args.get('command') or '').strip()}", pattern_key="")]
        if tool_name == "lookup_docs" and str(args.get("source") or "").strip().startswith(("http://", "https://")):
            return [GuardDecision("confirm", f"Outbound doc fetch in PLAN mode: {str(args.get('source'))}", pattern_key="")]
        if tool_name == "web_search":
            return [GuardDecision("confirm", f"Outbound web search in PLAN mode: {str(args.get('query') or '')}", pattern_key="")]
        if tool_name == "bash":
            cmd = str(args.get("command") or "")
            pipelines, _ = parse_shell_pipelines(cmd)
            mutating = bool(MUTATING_BASH_RX.search(cmd))
            if not mutating:
                for pipe in pipelines:
                    for seg in pipe:
                        base, rest = unwrap_command(seg)
                        if is_mutating_segment(base, rest):
                            mutating = True
                            break
                    if mutating:
                        break
            if mutating:
                return [GuardDecision(
                    "block",
                    "Blocked potentially mutating bash command in PLAN mode. "
                    "Use read-only inspection commands or ask the user to switch to /build.",
                )]

    if outside is not None:
        if _is_sensitive_path(outside, workspace=workspace):
            return [GuardDecision(
                "confirm",
                f"Sensitive path outside workspace ({tool_name}): '{outside}' — confirm once before proceeding",
                pattern_key="",
            )]
        if not (auto_outside or mode == "auto"):
            return [GuardDecision(
                "confirm",
                f"Access path outside workspace ({tool_name}): '{outside}' — confirm once before proceeding",
                pattern_key="outside_workspace_once",
            )]

    if tool_name in ("edit_file", "write_file"):
        target = str(args.get("path") or "")
        if _is_sensitive_path(target, workspace=workspace):
            return [GuardDecision(
                "confirm",
                f"Modifying sensitive file '{target.strip()}' — confirm once before proceeding",
                pattern_key="",
            )]
        return [GuardDecision("allow")]

    if tool_name == "netbox":
        act = str(args.get("action") or "status").strip()
        if act == "copy_out":
            rp = str(args.get("remote_path") or "").strip()
            lp = str(args.get("local_path") or "").strip()
            note = " (SENSITIVE PATH)" if lp and _is_sensitive_path(lp, workspace=workspace) else ""
            return [GuardDecision(
                "confirm",
                f"Copy file from quarantined Netbox VM into workspace{note}: '{rp}' -> '{lp}'",
                pattern_key="",
            )]
        return [GuardDecision("allow")]

    if tool_name == "lookup_docs" and str(args.get("source") or "").strip().startswith(("http://", "https://")):
        return [GuardDecision("confirm", f"Outbound doc fetch: {str(args.get('source') or '').strip()}", pattern_key="")]

    if tool_name == "browser":
        act = str(args.get("action") or "").strip()
        if act == "open":
            return [GuardDecision("confirm", f"Outbound browser navigation: {str(args.get('url') or '').strip()}", pattern_key="")]
        if act in ("click", "type"):
            key = f"browser_{act}"
            if key not in allowed:
                return [GuardDecision(
                    "confirm",
                    f"Browser '{act}' action on element {args.get('element_id', '?')} — confirm before interacting: {str(args.get('text', ''))[:60]}",
                    pattern_key=key,
                )]
        return [GuardDecision("allow")]

    if tool_name != "bash":
        return [GuardDecision("allow")]

    cmd = str(args.get("command") or "").strip()

    # 2. Block bash sleep-wait loops
    m = SLEEP_LOOP_RX.search(cmd)
    if m:
        secs = float(m.group(2))
        if secs >= 20 or BACKGROUND_RX.search(cmd):
            return [GuardDecision(
                "block",
                f"Blocked bash sleep-wait loop (sleep {secs:g}s). Report status or wait explicitly instead of polling in a loop.",
                pattern_key="sleep_loop",
            )]

    confirms: list[GuardDecision] = []
    seen_keys: set[str] = set()

    def _add_confirm(key: str, reason: str) -> None:
        if key in allowed or key in seen_keys:
            return
        seen_keys.add(key)
        confirms.append(GuardDecision("confirm", reason, pattern_key=key))

    # 3. Parsed token checks (catches quoting, escaping, absolute paths, wrappers, nested sh -c, $(...))
    pipelines, _ = parse_shell_pipelines(cmd)
    for pipe in pipelines:
        prev_base = ""
        for seg in pipe:
            base, rest = unwrap_command(seg)
            if base == "rm" and (has_short_flag(rest, "rf") or "--recursive" in rest or "--force" in rest):
                _add_confirm("rm_destructive", f"Potentially destructive rm command: {cmd}")
            if base == "find" and "-delete" in rest:
                _add_confirm("find_delete", f"Deleting files with find -delete: {cmd}")
            if base in ("sudo", "doas"):
                _add_confirm("sudo_exec", f"Privileged command via {base}: {cmd}")
            if base == "chmod" and is_chmod_exec(rest):
                _add_confirm("chmod_exec", f"Marking a file executable with chmod: {cmd}")
            if prev_base in ("curl", "wget") and base in INTERPRETERS:
                _add_confirm("pipe_to_shell", f"Piping network download directly into a shell or interpreter: {cmd}")
            if base == "git":
                sub, srest = git_subcommand(rest)
                reason = is_git_destructive(sub, srest)
                if reason:
                    _add_confirm("git_destructive", f"{reason}: {cmd}")
                elif sub == "config" and not any(t in ("--get", "--get-all", "--get-regexp", "--list", "-l") for t in srest):
                    _add_confirm("", f"Modifying git config: {cmd}")
            if is_network_upload(base, rest):
                _add_confirm("network_upload", f"Sending data via {base}: {cmd}")
            prev_base = base

    # 3b. Regex fallback (catches malformed quotes / edge cases shlex can't tokenize)
    if DANGEROUS_RM_RX.search(cmd):
        _add_confirm("rm_destructive", f"Potentially destructive rm command: {cmd}")
    for key, (rx, label) in BUILTIN_CONFIRM_PATTERNS.items():
        if rx.search(cmd):
            _add_confirm(key, f"{label}: {cmd}")
    if _SENSITIVE_BASH_PATH_RX.search(cmd) and _BASH_WRITE_HINT_RX.search(cmd):
        _add_confirm("", f"Modifying sensitive file via bash: {cmd}")
    if _SENSITIVE_CREDS_RX.search(cmd):
        _add_confirm("sensitive_credentials", f"Accessing sensitive credential path: {cmd}")

    # 4. User-defined private confirmation patterns (loaded outside git)
    for key, regex in (custom_confirm_patterns or {}).items():
        if key in allowed or key in seen_keys:
            continue
        try:
            if re.search(regex, cmd, re.I | re.M):
                _add_confirm(key, f"Command matched guard '{key}' — confirm before running: {cmd}")
        except re.error:
            continue

    return confirms or [GuardDecision("allow")]


def check_tool_call(
    tool_name: str,
    args: dict,
    mode: str = "build",
    allowed_patterns: set[str] | None = None,
    custom_confirm_patterns: dict[str, str] | None = None,
    workspace: str | None = None,
    auto_outside: bool = False,
) -> GuardDecision:
    return check_tool_call_all(
        tool_name,
        args,
        mode=mode,
        allowed_patterns=allowed_patterns,
        custom_confirm_patterns=custom_confirm_patterns,
        workspace=workspace,
        auto_outside=auto_outside,
    )[0]
