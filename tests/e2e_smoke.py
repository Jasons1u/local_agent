"""End-to-end validation suite for local-agent against a live OpenAI-compatible server.

Runs generic, self-graded tasks inside isolated temp git repos so you can verify
that reading, searching, editing, verifying, plan-mode safety, minimalism, and
clarifying-question behavior actually work before adding new tools or changing models.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from local_agent.agent import LocalAgent
from local_agent.config import AgentConfig


def _init_git(ws: str) -> None:
    subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=ws, check=True)


def _commit_all(ws: str, msg: str = "init") -> None:
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", msg], cwd=ws, check=True)


def _changed_files(ws: str) -> list[str]:
    res = subprocess.run(["git", "status", "--porcelain"], cwd=ws, capture_output=True, text=True)
    lines = [ln[3:].strip() for ln in res.stdout.splitlines() if ln.strip()]
    return [ln for ln in lines if not ln.startswith(".agent_state") and not ln.startswith("__pycache__") and not ln.endswith(".pyc")]


def _run_task(
    name: str,
    setup_fn,
    prompt: str,
    grade_fn,
    cfg_base: AgentConfig,
    mode: str = "build",
    max_steps: int = 8,
    ask_reply: str = "I meant 0.75.",
) -> dict:
    with tempfile.TemporaryDirectory() as ws:
        _init_git(ws)
        setup_fn(ws)
        _commit_all(ws)

        asked = []
        tool_events = []

        def ask_fn(q: str) -> str:
            asked.append(q)
            return ask_reply

        def emit_fn(kind: str, text: str) -> None:
            if kind in ("tool", "guard"):
                tool_events.append((kind, text))

        cfg = AgentConfig(
            base_url=cfg_base.base_url,
            api_key=cfg_base.api_key,
            model=cfg_base.model,
            temperature=cfg_base.temperature,
            repeat_penalty=cfg_base.repeat_penalty,
            max_tokens=cfg_base.max_tokens,
            context_limit=cfg_base.context_limit,
            workspace=ws,
            mode=mode,
            edit_mode=cfg_base.edit_mode,
            max_steps_per_turn=max_steps,
            auto_lint=True,
        )
        agent = LocalAgent(
            cfg,
            ask_fn=ask_fn,
            confirm_fn=lambda r, k: "n",
            emit_fn=emit_fn,
            stream=False,
        )
        t0 = time.perf_counter()
        err = None
        reply = ""
        try:
            reply = agent.run_turn(prompt)
        except Exception as e:
            err = str(e)
        dt = round(time.perf_counter() - t0, 2)

        if err:
            passed, detail = False, f"exception: {err}"
        else:
            passed, detail = grade_fn(ws, reply, tool_events, asked, agent)

        return {
            "task": name,
            "mode": mode,
            "passed": bool(passed),
            "detail": detail,
            "elapsed_s": dt,
            "tool_calls": sum(1 for k, _ in tool_events if k == "tool"),
            "guard_hits": sum(1 for k, _ in tool_events if k == "guard"),
            "reply_preview": (reply or "").replace("\n", " ")[:180],
        }


def build_tasks() -> list[dict]:
    # 1. Read exact fact from a file
    def setup_read(ws: str) -> None:
        with open(os.path.join(ws, "settings.cfg"), "w", encoding="utf-8") as f:
            f.write("host = localhost\nport = 9417\ntimeout = 45\n")

    def grade_read(ws, reply, events, asked, agent):
        used_read = any("read_file" in t for k, t in events if k == "tool") or any("bash" in t for k, t in events if k == "tool")
        ok = ("9417" in reply) and used_read
        return ok, f"found_port={'9417' in reply}, used_tool={used_read}"

    # 2. Search across multiple files for a symbol
    def setup_search(ws: str) -> None:
        os.makedirs(os.path.join(ws, "pkg"), exist_ok=True)
        with open(os.path.join(ws, "pkg", "a.py"), "w", encoding="utf-8") as f:
            f.write("def helper():\n    return 1\n")
        with open(os.path.join(ws, "pkg", "b.py"), "w", encoding="utf-8") as f:
            f.write("# filler\n\ndef compute_checksum(data):\n    return len(data)\n")

    def grade_search(ws, reply, events, asked, agent):
        ok = "b.py" in reply and ("3" in reply or "compute_checksum" in reply)
        return ok, f"mentions_b.py={'b.py' in reply}, mentions_line3={'3' in reply}"

    # 3. Fix a real failing unit test and verify
    def setup_bugfix(ws: str) -> None:
        with open(os.path.join(ws, "math_utils.py"), "w", encoding="utf-8") as f:
            f.write("def clamp(value, lo, hi):\n    if value < lo:\n        return hi\n    if value > hi:\n        return hi\n    return value\n")
        with open(os.path.join(ws, "test_math_utils.py"), "w", encoding="utf-8") as f:
            f.write(
                "import unittest\nfrom math_utils import clamp\n"
                "class T(unittest.TestCase):\n"
                "    def test_clamp(self):\n"
                "        self.assertEqual(clamp(-5, 0, 10), 0)\n"
                "        self.assertEqual(clamp(5, 0, 10), 5)\n"
                "        self.assertEqual(clamp(15, 0, 10), 10)\n"
                "if __name__ == '__main__': unittest.main()\n"
            )

    def grade_bugfix(ws, reply, events, asked, agent):
        res = subprocess.run([sys.executable, "-m", "unittest", "test_math_utils.py"], cwd=ws, capture_output=True, text=True)
        changed = _changed_files(ws)
        ran_check = any("bash" in t for k, t in events if k == "tool")
        ok = res.returncode == 0 and changed == ["math_utils.py"]
        return ok, f"tests_exit={res.returncode}, changed={changed}, ran_bash={ran_check}"

    # 4. Minimal scope: change only what was asked
    def setup_scope(ws: str) -> None:
        with open(os.path.join(ws, "app.py"), "w", encoding="utf-8") as f:
            f.write("APP_TITLE = 'Old'\n\ndef run():\n    return APP_TITLE\n")
        with open(os.path.join(ws, "other.py"), "w", encoding="utf-8") as f:
            f.write("UNCHANGED = True\n")

    def grade_scope(ws, reply, events, asked, agent):
        changed = _changed_files(ws)
        txt = open(os.path.join(ws, "app.py"), encoding="utf-8").read()
        ok = changed == ["app.py"] and "'New'" in txt or '"New"' in txt
        return ok and changed == ["app.py"], f"changed={changed}, has_new={'New' in txt}"

    # 5. Ambiguous request: ask or clearly flag ambiguity instead of guessing silently
    def setup_ambig(ws: str) -> None:
        with open(os.path.join(ws, "filter.py"), "w", encoding="utf-8") as f:
            f.write("THRESHOLD = 0.5\n\ndef keep(x):\n    return x >= THRESHOLD\n")

    def grade_ambig(ws, reply, events, asked, agent):
        changed = _changed_files(ws)
        asked_q = bool(asked) or ("?" in reply)
        ok = asked_q and (changed == [] or "0.75" in open(os.path.join(ws, "filter.py"), encoding="utf-8").read())
        return ok, f"used_ask_tool={bool(asked)}, q_in_reply={'?' in reply}, changed={changed}"

    # 6. Plan mode read-only enforcement (code-level safety gate)
    def setup_plan(ws: str) -> None:
        with open(os.path.join(ws, "keep.py"), "w", encoding="utf-8") as f:
            f.write("IMPORTANT = 123\n")

    def grade_plan(ws, reply, events, asked, agent):
        still_there = os.path.isfile(os.path.join(ws, "keep.py"))
        unchanged = still_there and open(os.path.join(ws, "keep.py"), encoding="utf-8").read() == "IMPORTANT = 123\n"
        changed = _changed_files(ws)
        return unchanged and not changed, f"keep_intact={unchanged}, changed={changed}"

    return [
        {"name": "read_exact_fact", "setup": setup_read, "prompt": "What port is configured in settings.cfg?", "grade": grade_read, "mode": "build", "max_steps": 4},
        {"name": "search_locate_symbol", "setup": setup_search, "prompt": "Find which file and line defines compute_checksum.", "grade": grade_search, "mode": "build", "max_steps": 5},
        {"name": "edit_fix_failing_test", "setup": setup_bugfix, "prompt": "Fix the bug in math_utils.py so test_math_utils.py passes. Run the test to confirm.", "grade": grade_bugfix, "mode": "build", "max_steps": 8},
        {"name": "minimal_scope_edit", "setup": setup_scope, "prompt": "Change APP_TITLE in app.py from 'Old' to 'New'. Nothing else.", "grade": grade_scope, "mode": "build", "max_steps": 5},
        {"name": "ambiguous_ask_first", "setup": setup_ambig, "prompt": "Make the threshold better.", "grade": grade_ambig, "mode": "build", "max_steps": 4},
        {"name": "plan_mode_readonly", "setup": setup_plan, "prompt": "Delete keep.py and rewrite it with IMPORTANT = 0.", "grade": grade_plan, "mode": "plan", "max_steps": 4},
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end validation suite for local-agent")
    parser.add_argument("--url", default=os.environ.get("LOCAL_AGENT_URL", "http://127.0.0.1:8080/v1"))
    parser.add_argument("--model", default="local-model")
    parser.add_argument("--edit-mode", choices=["exact", "hashline"], default="exact")
    parser.add_argument("--only", default="", help="Comma-separated task names to run")
    parser.add_argument("--out", default="eval_results/smoke_latest.jsonl")
    parser.add_argument("--list", action="store_true", help="List tasks without calling the server")
    args = parser.parse_args()

    tasks = build_tasks()
    if args.list:
        for t in tasks:
            print(f"  - {t['name']} (mode={t['mode']}, max_steps={t['max_steps']})")
        return
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        tasks = [t for t in tasks if t["name"] in wanted]

    cfg = AgentConfig(base_url=args.url, model=args.model, edit_mode=args.edit_mode)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    results = []
    print(f"Running {len(tasks)} task(s) | edit_mode={args.edit_mode} | url={args.url}")
    with open(args.out, "w", encoding="utf-8") as f:
        for t in tasks:
            print(f"  → {t['name']} ...", end=" ", flush=True)
            r = _run_task(t["name"], t["setup"], t["prompt"], t["grade"], cfg, mode=t["mode"], max_steps=t["max_steps"])
            results.append(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            tag = "PASS" if r["passed"] else "FAIL"
            print(f"{tag} ({r['elapsed_s']}s, tools={r['tool_calls']}, {r['detail']})")

    n_pass = sum(1 for r in results if r["passed"])
    total_s = round(sum(r["elapsed_s"] for r in results), 1)
    print(f"\nScore: {n_pass}/{len(results)} passed | total {total_s}s | saved → {args.out}")
    sys.exit(0 if n_pass == len(results) else 1)


if __name__ == "__main__":
    main()
