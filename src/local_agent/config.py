"""Configuration for local_agent."""
from dataclasses import dataclass, field
import os

EFFORT_BUDGETS: dict[str, int] = {
    "off": 0,
    "low": 128,
    "medium": 512,
    "high": 1536,
    "max": -1,
}
_EFFORT_ALIASES: dict[str, str] = {"none": "off", "med": "medium", "unlimited": "max"}


def resolve_reasoning_effort(value: str) -> tuple[str, int]:
    """Normalize an effort name ('off'|'low'|'med'|'high'|'max') or integer token budget."""
    key = str(value or "").strip().lower()
    key = _EFFORT_ALIASES.get(key, key)
    if key in EFFORT_BUDGETS:
        return key, EFFORT_BUDGETS[key]
    try:
        num = int(key)
    except ValueError as e:
        raise ValueError("Use off, low, med, high, max, or a token budget integer (>= -1).") from e
    if num < -1:
        raise ValueError("Token budget must be >= -1 (-1 = unlimited, 0 = off).")
    if num == -1:
        return "max", -1
    if num == 0:
        return "off", 0
    return str(num), num


@dataclass
class AgentConfig:
    # OpenAI-compatible backend (llama-server default)
    base_url: str = field(default_factory=lambda: os.environ.get("LOCAL_AGENT_URL", "http://127.0.0.1:8080/v1"))
    api_key: str = field(default_factory=lambda: os.environ.get("LOCAL_AGENT_API_KEY", "local"))
    model: str = field(default_factory=lambda: os.environ.get("LOCAL_AGENT_MODEL", "local-model"))
    temperature: float = 0.0
    repeat_penalty: float = 1.15
    max_tokens: int = 2048
    reasoning_effort: str = "medium"   # off | low | medium | high | max | auto | <int tokens>
    context_limit: int = 65536
    request_timeout_s: float = 300.0

    # Agent behavior
    workspace: str = field(default_factory=os.getcwd)
    mode: str = "build"                # "plan" (read-only) | "build" (full)
    edit_mode: str = "exact"           # "exact" (search/replace) | "hashline" (line+hash anchors)
    max_steps_per_turn: int = 25
    handoff_warn_ratio: float = 0.60   # nudge /handoff before context rot sets in
    auto_lint: bool = True             # run ruff (if available) or Python AST check after edits
    enable_docs_tool: bool = True      # owned local doc fetcher/cache (zero telemetry)
    enable_browser_tool: bool = True   # owned isolated Playwright wrapper
    enable_netbox_tool: bool = True    # lazy ephemeral QEMU/KVM quarantine VM (auto-shown when provisioned)
    enable_screen_tool: bool = False   # placeholder for future screenshot/GUI control backend
    # Optional untracked JSON file mapping pattern_key -> regex string for bash confirmations
    guards_file: str = field(
        default_factory=lambda: os.environ.get(
            "LOCAL_AGENT_GUARDS_FILE",
            os.path.expanduser("~/.config/local_agent/guards.json"),
        )
    )

    # Storage
    state_dir_name: str = ".agent_state"
    global_agents_md: str = field(
        default_factory=lambda: os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "AGENTS.md")
    )

    # Tool output limits (SWE-agent ACI discipline)
    read_page_lines: int = 150
    bash_timeout_s: int = 120
    max_output_chars: int = 14000
    search_max_matches: int = 40
    max_tool_json_retries: int = 2
