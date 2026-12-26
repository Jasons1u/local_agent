# local-agent

Lean, readable Python harness for running local open-weights LLMs over an OpenAI-compatible server (`llama-server`, vLLM, etc.).

## Features
- **Mode enforcement:** `/plan` (read-only; blocks edits & mutating bash, uses `--ro-bind` in `bwrap`) vs `/build`.
- **Sandboxed `bash` (auto-enabled when `bwrap` works):** Foreground and background `bash` calls run inside Bubblewrap with `--unshare-pid/ipc/uts/cgroup-try`, `--tmpfs $HOME`, read-only `/usr` & `/etc`, stripped environment allowlist, and offline `--unshare-net` by default (prompts for `network_access` when needed, including automatic retry on DNS/network failure). Startup card and `/status` show `sandbox=bwrap` or `sandbox=off` (with a warning if unavailable). Use `scripts/local-agent-safe` to sandbox the entire Python process as well.
- **Guardrails (`shlex` parser + regex fallback):** Confirms `rm_destructive`, `pipe_to_shell`, `sudo_exec`, `chmod_exec`, `git_destructive`, `network_upload`, `browser_click`/`browser_type`, and custom patterns. Prompts once (never persisted as "always") for sensitive files (`.git/`, `.agent_memory/`, `AGENTS.md`, `.agent_state/{permissions,guards}.json`) and out-of-workspace path access (`outside_workspace_once`). Blocks bash sleep-wait loops.
- **Web & docs safety:** `lookup_docs` (`http`/`https`) and `browser` block non-public/loopback/private/link-local IPs (including redirects/subrequests). `lookup_docs` pins validated resolved IPs per connection to mitigate DNS rebinding. External docs and browser content are framed as untrusted data. Browser profiles/screenshots and doc/job caches are isolated per workspace and size-capped.
- **Anti-context-rot:** Structured `.agent_state/task_state.json`, `/handoff` (clears noisy history, keeps crisp handover + `git status`), context warning at 60%, automatic `/handoff` at 85%, and fresh-context `/verify` (checks `git diff` vs goal with safe git flags).
- **Per-turn `/undo`:** Automatic file backups before first write in each turn (restores modified files, removes newly created ones, ignores symlinks and out-of-workspace paths).
- **ACI tools:** Paged `read_file` (~150 lines, rejects binary files), concise `search_files`, `bash` with bounded head+tail streaming and explicit empty-stdout feedback, atomic `mkstemp` writes, unread-overwrite protection, pre-write Python AST syntax rejection, post-edit `ruff` diagnostics (if installed), and `E_NOOP_LOOP` detection.
- **Pluggable edit format:** `--edit-mode exact` (unique string replacement) or `--edit-mode hashline` (anchored `LINE#HH` edits).
- **Git-root memory loader:** Resolves `AGENTS.md` and `.agent_memory/*.md` from `git rev-parse --show-toplevel` (framed as untrusted repository memory), with an interactive workspace-trust prompt for new repos.
- **Single-flight lock:** Serializes requests to the local server to prevent KV prefix-cache thrashing.
- **Session logging & eval:** OpenAI-format JSONL logs in `.agent_state/sessions/` + `/resume` + `/rewind` + `local-agent eval`.
- **Terminal hygiene:** Strips untrusted ANSI/OSC control sequences from model and tool output before printing.
- **Optional screen/GUI hook:** Pass `--enable-screen` and plug in a `ScreenProvider` later without changing the agent loop.

## Quick Start
Core runs on Python stdlib (`playwright` and `prompt_toolkit` are default dependencies; optional `httpx` and `rich` add faster HTTP and syntax-highlighted diffs/markdown):

```bash
pip install -e ".[all]"
# Or without extra deps:
PYTHONPATH=src python3 -m local_agent.cli --url http://127.0.0.1:8080/v1 --model local-model
# Or wrap the whole process in Bubblewrap:
./scripts/local-agent-safe --workspace /path/to/project
```

Start your local server:
```bash
llama-server -m /path/to/model-Q4_K_M.gguf \
  -ngl 20 -c 16384 --jinja --host 127.0.0.1 --port 8080
```

## Permissions & Private Guard Patterns (Kept Out of Git)
"Always" approvals and trusted workspace entries are stored **outside the workspace** in `~/.config/local_agent/permissions.json` (scoped per workspace path). Workspace `.agent_state/permissions.json` files are never auto-trusted.

To require confirmation before running custom commands, create `~/.config/local_agent/guards.json` (global rules take precedence) or add extra keys in `<workspace>/.agent_state/guards.json`:

```json
{
  "long_job": "\\b(my_long_job\\.sh|batch_run)\\b"
}
```

Override the global guards path anytime with `LOCAL_AGENT_GUARDS_FILE=/path/to/guards.json`.

## Eval Mode
```bash
PYTHONPATH=src python3 -m local_agent.cli eval \
  --tasks /path/to/eval_tasks.jsonl \
  --out eval_results/run.jsonl \
  --with-agents-md
```

## Tests
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
