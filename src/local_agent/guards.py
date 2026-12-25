"""Pre-tool safety & workflow guardrails (plan/build mode + configurable private confirm patterns)."""
from dataclasses import dataclass
import json
import os
import re

SLEEP_LOOP_RX = re.compile(r"\b(until|while)\b.*?\bdo\b(?:(?!\bdone\b).)*?\bsleep\s+(\d+(?:\.\d+)?)", re.S)
BACKGROUND_RX = re.compile(r"(?<![&>])&\s*(?:$|\n|\))|\bnohup\b|\bsetsid\b")
DANGEROUS_RM_RX = re.compile(r"\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+|--recursive\b|--force\b)")
MUTATING_BASH_RX = re.compile(
    r"(^|[;&|]\s*)(rm|mv|cp|mkdir|rmdir|touch|chmod|chown|git\s+(commit|push|reset|checkout|clean|rebase|merge|apply)|"
    r"pip\s+install|apt(-get)?\s+install|sed\s+-i|tee\s+|python3?\s+-c.*open\(.*['\"]w)|>{1,2}\s*[^&\s]"
)


@dataclass
class GuardDecision:
    action: str          # "allow" | "block" | "confirm"
    reason: str = ""
    pattern_key: str = ""


def load_custom_confirm_patterns(paths: list[str]) -> dict[str, str]:
    """Load optional untracked JSON files mapping {key: regex} so custom rules stay out of git."""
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
                        merged[k] = v
        except (ValueError, OSError):
            continue
    return merged


def check_tool_call(
    tool_name: str,
    args: dict,
    mode: str = "build",
    allowed_patterns: set[str] | None = None,
    custom_confirm_patterns: dict[str, str] | None = None,
) -> GuardDecision:
    allowed = allowed_patterns or set()

    # 1. Plan mode: strictly read-only
    if mode == "plan":
        if tool_name in ("edit_file", "write_file"):
            return GuardDecision("block", f"Blocked '{tool_name}' in PLAN mode. Switch to /build before modifying files.")
        if tool_name == "screen" and args.get("action") in ("click", "type", "key", "drag"):
            return GuardDecision("block", "Blocked screen input action in PLAN mode.")
        if tool_name == "job_status" and args.get("action") == "kill":
            return GuardDecision("block", "Blocked killing a background job in PLAN mode.")
        if tool_name == "browser" and args.get("action") in ("click", "type"):
            return GuardDecision("block", "Blocked browser click/type action in PLAN mode.")
        if tool_name == "bash":
            cmd = str(args.get("command") or "")
            if MUTATING_BASH_RX.search(cmd):
                return GuardDecision(
                    "block",
                    "Blocked potentially mutating bash command in PLAN mode. "
                    "Use read-only inspection commands or ask the user to switch to /build.",
                )

    if tool_name == "browser":
        act = str(args.get("action") or "")
        if act in ("click", "type"):
            key = f"browser_{act}"
            if key not in allowed:
                return GuardDecision(
                    "confirm",
                    f"Browser '{act}' action on element {args.get('element_id', '?')} — confirm before interacting: {str(args.get('text', ''))[:60]}",
                    pattern_key=key,
                )
        return GuardDecision("allow")

    if tool_name != "bash":
        return GuardDecision("allow")

    cmd = str(args.get("command") or "").strip()

    # 2. Block bash sleep-wait loops
    m = SLEEP_LOOP_RX.search(cmd)
    if m:
        secs = float(m.group(2))
        if secs >= 20 or BACKGROUND_RX.search(cmd):
            return GuardDecision(
                "block",
                f"Blocked bash sleep-wait loop (sleep {secs:g}s). Report status or wait explicitly instead of polling in a loop.",
                pattern_key="sleep_loop",
            )

    # 3. Confirm destructive rm
    if DANGEROUS_RM_RX.search(cmd):
        key = "rm_destructive"
        if key not in allowed:
            return GuardDecision("confirm", f"Potentially destructive rm command: {cmd[:140]}", pattern_key=key)

    # 4. User-defined private confirmation patterns (loaded outside git)
    for key, regex in (custom_confirm_patterns or {}).items():
        if key in allowed:
            continue
        try:
            if re.search(regex, cmd, re.I):
                return GuardDecision(
                    "confirm",
                    f"Command matched guard '{key}' — confirm before running: {cmd[:140]}",
                    pattern_key=key,
                )
        except re.error:
            continue

    return GuardDecision("allow")
