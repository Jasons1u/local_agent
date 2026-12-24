# local-agent

Lean, readable Python harness for running local open-weights LLMs over an OpenAI-compatible server (`llama-server`, vLLM, etc.).

## Features
- **Mode enforcement:** `/plan` (read-only; blocks edits & mutating bash in code) vs `/build`.
- **Anti-context-rot:** Structured `.agent_state/task_state.json`, `/handoff` (clears noisy history, keeps crisp handover + `git status`), context warning at 60%, and fresh-context `/verify` (checks `git diff` vs goal with zero sunk-cost bias).
- **Per-turn `/undo`:** Automatic file backups before first write in each turn (restores modified files, removes newly created ones) without touching git history.
- **ACI tools:** Paged `read_file` (~150 lines), concise `search_files`, `bash` with explicit empty-stdout feedback, atomic writes, pre-write Python AST syntax rejection, post-edit `ruff` diagnostics (if installed), and `E_NOOP_LOOP` detection.
- **Pluggable edit format:** `--edit-mode exact` (unique string replacement) or `--edit-mode hashline` (anchored `LINE#HH` edits).
- **Safety hooks (enforced in code):** Blocks bash sleep-wait loops; prompts before destructive `rm` or any custom regex patterns you keep locally outside git (`y` once / `a` always / `n` no).
- **Git-root memory loader:** Resolves `AGENTS.md` and `.agent_memory/*.md` from `git rev-parse --show-toplevel` so subdirectories always inherit project rules.
- **Single-flight lock:** Serializes requests to the local server to prevent KV prefix-cache thrashing.
- **Session logging & eval:** OpenAI-format JSONL logs in `.agent_state/sessions/` + `/resume` + `local-agent eval`.
- **Optional screen/GUI hook:** Pass `--enable-screen` and plug in a `ScreenProvider` later without changing the agent loop.

## Quick Start
Core runs on Python stdlib (optional `httpx` and `rich` add faster HTTP and syntax-highlighted diffs/markdown):

```bash
pip install -e ".[all]"
# Or without extra deps:
PYTHONPATH=src python3 -m local_agent.cli --url http://127.0.0.1:8080/v1 --model local-model
```

Start your local server:
```bash
llama-server -m /path/to/model-Q4_K_M.gguf \
  -ngl 20 -c 16384 --jinja --host 127.0.0.1 --port 8080
```

## Private Guard Patterns (Kept Out of Git)
To require confirmation before running custom commands, create `~/.config/local_agent/guards.json` (or `<workspace>/.agent_state/guards.json`, which is gitignored):

```json
{
  "long_job": "\\b(my_long_job\\.sh|batch_run)\\b"
}
```

Override the path anytime with `LOCAL_AGENT_GUARDS_FILE=/path/to/guards.json`.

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
