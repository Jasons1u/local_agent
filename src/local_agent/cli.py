"""Interactive terminal CLI (uses rich if installed, graceful plain-text fallback)."""
import argparse
import json
import os
import re

from .agent import LocalAgent
from .config import AgentConfig
from .context import truncate_middle
from .eval_runner import run_eval

AT_FILE_RX = re.compile(r"@([A-Za-z0-9_./-]+)")


def _make_emitter():
    try:
        from rich.console import Console
        from rich.markdown import Markdown
        from rich.panel import Panel
        from rich.syntax import Syntax

        console = Console()

        def emit(kind: str, text: str) -> None:
            if kind == "diff":
                console.print(Syntax(text, "diff", theme="monokai", word_wrap=False))
            elif kind == "assistant":
                console.print(Markdown(text))
            elif kind in ("guard", "warn"):
                console.print(Panel(text, title=kind.upper(), border_style="yellow"))
            elif kind == "tool":
                console.print(f"[dim]→ {text}[/dim]")
            else:
                console.print(text)

        return emit, console
    except ImportError:
        def emit(kind: str, text: str) -> None:
            print(f"[{kind}] {text}")
        return emit, None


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


def _interactive(agent: LocalAgent) -> None:
    emit, console = _make_emitter()
    agent.emit = emit
    print(
        f"local-agent v0.1 | mode={agent.config.mode.upper()} | edit={agent.config.edit_mode} | "
        f"model={agent.config.model} | session={agent.state.session_id}"
    )
    print("Commands: /plan /build /undo /handoff /verify /resume [id] /state /status /exit")

    while True:
        used, limit, ratio = agent.context_usage()
        tag = f"[{agent.config.mode.upper()} {ratio*100:.0f}%]"
        try:
            line = input(f"\n{tag} > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not line:
            continue
        if line in ("/exit", "/quit"):
            break
        if line == "/plan":
            print(agent.set_mode("plan")); continue
        if line == "/build":
            print(agent.set_mode("build")); continue
        if line == "/undo":
            print(agent.undo()); continue
        if line.startswith("/handoff"):
            nxt = line[len("/handoff"):].strip()
            print(agent.handoff(next_step=nxt)); continue
        if line == "/verify":
            emit("assistant", agent.verify_fresh()); continue
        if line.startswith("/resume"):
            sid = line[len("/resume"):].strip()
            if not sid:
                print("Sessions:", ", ".join(agent.state.list_sessions()[-10:]) or "(none)")
            else:
                try:
                    print(agent.resume_session(sid))
                except FileNotFoundError as e:
                    print(str(e))
            continue
        if line == "/state":
            print(json.dumps(agent.state.load_task_state(), indent=2)); continue
        if line == "/status":
            print(f"session={agent.state.session_id} mode={agent.config.mode} edit={agent.config.edit_mode} "
                  f"turns={agent.turn_count} ctx={used}/{limit} ({ratio*100:.0f}%) "
                  f"memory={len(agent.loaded_memory_files)} files")
            continue

        expanded = expand_at_files(line, agent.config.workspace)
        try:
            reply = agent.run_turn(expanded)
            if reply:
                emit("assistant", reply)
        except Exception as e:
            emit("warn", f"Error: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="local-agent")
    parser.add_argument("--url", default=None, help="OpenAI-compatible base URL (default: http://127.0.0.1:8080/v1)")
    parser.add_argument("--model", default=None)
    parser.add_argument("--workspace", default=os.getcwd())
    parser.add_argument("--mode", choices=["plan", "build"], default="build")
    parser.add_argument("--edit-mode", choices=["exact", "hashline"], default="exact")
    parser.add_argument("--context-limit", type=int, default=16384)
    parser.add_argument("--enable-screen", action="store_true", help="Enable future screen tool stub")
    sub = parser.add_subparsers(dest="cmd")

    ev = sub.add_parser("eval", help="Run evaluation over eval_curated.jsonl")
    ev.add_argument("--tasks", required=True)
    ev.add_argument("--out", required=True)
    ev.add_argument("--limit", type=int, default=None)
    ev.add_argument("--with-agents-md", action="store_true")

    args = parser.parse_args()
    cfg = AgentConfig(
        workspace=os.path.abspath(args.workspace),
        mode=args.mode,
        edit_mode=args.edit_mode,
        context_limit=args.context_limit,
        enable_screen_tool=args.enable_screen,
    )
    if args.url:
        cfg.base_url = args.url
    if args.model:
        cfg.model = args.model

    if args.cmd == "eval":
        sys_p = ""
        if args.with_agents_md and os.path.isfile(cfg.global_agents_md):
            with open(cfg.global_agents_md, encoding="utf-8") as f:
                sys_p = f.read()
        summary = run_eval(args.tasks, cfg, args.out, system_prompt=sys_p, limit=args.limit)
        print(json.dumps(summary, indent=2))
        return

    _interactive(LocalAgent(cfg))


if __name__ == "__main__":
    main()
