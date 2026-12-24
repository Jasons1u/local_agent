"""Configuration for local_agent."""
from dataclasses import dataclass, field
import os


@dataclass
class AgentConfig:
    # OpenAI-compatible backend (llama-server default)
    base_url: str = field(default_factory=lambda: os.environ.get("LOCAL_AGENT_URL", "http://127.0.0.1:8080/v1"))
    api_key: str = field(default_factory=lambda: os.environ.get("LOCAL_AGENT_API_KEY", "local"))
    model: str = field(default_factory=lambda: os.environ.get("LOCAL_AGENT_MODEL", "local-model"))
    temperature: float = 0.0
    repeat_penalty: float = 1.15
    max_tokens: int = 2048
    context_limit: int = 16384
    request_timeout_s: float = 300.0

    # Agent behavior
    workspace: str = field(default_factory=os.getcwd)
    mode: str = "build"                # "plan" (read-only) | "build" (full)
    edit_mode: str = "exact"           # "exact" (search/replace) | "hashline" (line+hash anchors)
    max_steps_per_turn: int = 25
    handoff_warn_ratio: float = 0.60   # nudge /handoff before context rot sets in
    auto_lint: bool = True             # run ruff (if available) or Python AST check after edits
    enable_screen_tool: bool = False   # placeholder for future screenshot/GUI control backend
    enable_web_tools: bool = False     # off by default for offline/local-first runs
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
    max_output_chars: int = 4000
    search_max_matches: int = 40
    max_tool_json_retries: int = 2
