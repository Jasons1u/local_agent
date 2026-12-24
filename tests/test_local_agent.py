"""Unit tests for local_agent (runs fully offline without llama-server)."""
import json
import os
import subprocess
import tempfile
import unittest

from local_agent.agent import LocalAgent
from local_agent.cli import expand_at_files
from local_agent.client import parse_tool_calls
from local_agent.config import AgentConfig
from local_agent.context import build_pinned_system_prompt, load_project_memory
from local_agent.eval_runner import load_eval_tasks
from local_agent.guards import check_tool_call
from local_agent.state import StateStore
from local_agent.tools import ToolRuntime, line_hash


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, tools=None, temperature=None, max_tokens=None):
        self.calls.append({"messages": json.loads(json.dumps(messages)), "tools": tools})
        if not self.responses:
            return {"choices": [{"message": {"role": "assistant", "content": "done"}}]}
        return {"choices": [{"message": self.responses.pop(0)}]}


class TestLocalAgent(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = self.tmp.name
        self.cfg = AgentConfig(workspace=self.ws, auto_lint=True)
        self.state = StateStore(self.ws)
        self.rt = ToolRuntime(self.cfg, self.state, ask_fn=lambda q: "option B")

    def tearDown(self):
        self.tmp.cleanup()

    def test_guards_plan_mode_and_hooks(self):
        # Plan mode blocks edits and mutating bash, allows read-only
        self.assertEqual(check_tool_call("edit_file", {}, mode="plan").action, "block")
        self.assertEqual(check_tool_call("write_file", {}, mode="plan").action, "block")
        self.assertEqual(check_tool_call("bash", {"command": "rm foo.txt"}, mode="plan").action, "block")
        self.assertEqual(check_tool_call("bash", {"command": "ls -la"}, mode="plan").action, "allow")
        self.assertEqual(check_tool_call("screen", {"action": "click"}, mode="plan").action, "block")
        self.assertEqual(check_tool_call("screen", {"action": "screenshot"}, mode="plan").action, "allow")

        # Sleep loop blocked (>=20s or background)
        self.assertEqual(check_tool_call("bash", {"command": "while true; do sleep 30; done"}).action, "block")
        self.assertEqual(check_tool_call("bash", {"command": "nohup bash -c 'while true; do sleep 5; done' &"}).action, "block")
        self.assertEqual(check_tool_call("bash", {"command": "for i in 1 2; do sleep 2; done"}).action, "allow")

        # Destructive rm & user-defined private pattern confirm unless allowed
        self.assertEqual(check_tool_call("bash", {"command": "rm -rf build/"}).action, "confirm")
        self.assertEqual(check_tool_call("bash", {"command": "rm -rf build/"}, allowed_patterns={"rm_destructive"}).action, "allow")
        custom = {"long_job": r"\bmy_long_job\.sh\b"}
        self.assertEqual(check_tool_call("bash", {"command": "./my_long_job.sh --full"}, custom_confirm_patterns=custom).action, "confirm")
        self.assertEqual(
            check_tool_call("bash", {"command": "./my_long_job.sh --full"}, allowed_patterns={"long_job"}, custom_confirm_patterns=custom).action,
            "allow",
        )

    def test_bash_empty_stdout_feedback(self):
        out = self.rt.execute("bash", {"command": "true"})
        self.assertIn("no output", out.lower())
        self.assertIn("exit 0", out.lower())

    def test_read_search_edit_exact_and_undo(self):
        target = os.path.join(self.ws, "demo.py")
        self.state.begin_turn_snapshot(1)
        w = self.rt.execute("write_file", {"path": "demo.py", "content": "def add(a, b):\n    return a + b\n"})
        self.assertIn("Wrote demo.py", w)
        self.assertTrue(os.path.exists(target))

        # Paged read
        r = self.rt.execute("read_file", {"path": "demo.py", "offset": 1, "limit": 1})
        self.assertIn("1| def add", r)
        self.assertIn("more lines", r)

        # Search
        s = self.rt.execute("search_files", {"pattern": "return a"})
        self.assertIn("demo.py:2:", s)

        # Reject invalid Python syntax before writing
        bad = self.rt.execute("edit_file", {"path": "demo.py", "old_string": "return a + b", "new_string": "return a + ("})
        self.assertIn("Rejected edit", bad)
        self.assertIn("return a + b", open(target).read())

        # Valid edit
        ok = self.rt.execute("edit_file", {"path": "demo.py", "old_string": "return a + b", "new_string": "return a + b + 0"})
        self.assertIn("Edited demo.py", ok)
        self.state.finish_turn_snapshot()

        # Undo removes newly created file from turn 1
        undid, msg = self.state.undo_last_turn()
        self.assertTrue(undid)
        self.assertFalse(os.path.exists(target))

    def test_undo_restores_modified_file(self):
        target = os.path.join(self.ws, "orig.py")
        open(target, "w").write("x = 1\n")
        self.state.begin_turn_snapshot(1)
        self.rt.execute("edit_file", {"path": "orig.py", "old_string": "x = 1", "new_string": "x = 99"})
        self.state.finish_turn_snapshot()
        self.assertEqual(open(target).read(), "x = 99\n")
        ok, _ = self.state.undo_last_turn()
        self.assertTrue(ok)
        self.assertEqual(open(target).read(), "x = 1\n")

    def test_hashline_edit_and_stale_rejection(self):
        self.cfg.edit_mode = "hashline"
        target = os.path.join(self.ws, "h.py")
        open(target, "w").write("a = 1\nb = 2\n")
        r = self.rt.execute("read_file", {"path": "h.py"})
        h1 = line_hash("a = 1")
        self.assertIn(f"1#{h1}| a = 1", r)

        # Stale hash rejected loudly
        bad = self.rt.execute("edit_file", {"path": "h.py", "start_anchor": "1#FF", "end_anchor": "1#FF", "new_content": "a = 9"})
        self.assertIn("stale anchor", bad.lower())

        # Valid anchor succeeds
        ok = self.rt.execute("edit_file", {"path": "h.py", "start_anchor": f"1#{h1}", "end_anchor": f"1#{h1}", "new_content": "a = 10"})
        self.assertIn("Edited h.py", ok)
        self.assertEqual(open(target).read(), "a = 10\nb = 2\n")

    def test_noop_loop_detection(self):
        target = os.path.join(self.ws, "loop.py")
        open(target, "w").write("x = 1\n")
        args = {"path": "loop.py", "old_string": "missing", "new_string": "y = 2"}
        r1 = self.rt.execute("edit_file", args)
        r2 = self.rt.execute("edit_file", args)
        r3 = self.rt.execute("edit_file", args)
        self.assertIn("not found", r1)
        self.assertIn("not found", r2)
        self.assertIn("E_NOOP_LOOP", r3)

    def test_git_root_memory_resolution(self):
        # Initialize temp git repo with memory at root, agent started in subdir
        subprocess.run(["git", "init"], cwd=self.ws, check=True, capture_output=True)
        mem_dir = os.path.join(self.ws, ".agent_memory")
        os.makedirs(mem_dir)
        with open(os.path.join(mem_dir, "rules.md"), "w", encoding="utf-8") as f:
            f.write("Always check exit codes.")
        sub = os.path.join(self.ws, "sub", "deep")
        os.makedirs(sub)
        txt, sources = load_project_memory(sub)
        self.assertIn("check exit codes", txt)
        self.assertEqual(len(sources), 1)
        sys_prompt, _ = build_pinned_system_prompt(self.cfg.global_agents_md, sub, "plan", "exact")
        self.assertIn("MODE: PLAN", sys_prompt)

    def test_agent_loop_json_retry_handoff_resume_and_verify(self):
        llm = FakeLLM([
            # Bad JSON first → triggers auto-retry
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "bash", "arguments": "{bad"}}]},
            # Valid tool call next
            {"role": "assistant", "content": "Checking.", "tool_calls": [{"id": "c2", "function": {"name": "ask_user", "arguments": '{"questions": "A or B?"}'}}]},
            # Final answer
            {"role": "assistant", "content": "Going with B."},
            # Fresh /verify response
            {"role": "assistant", "content": "Pass: no unrequested changes."},
        ])
        agent = LocalAgent(self.cfg, llm_client=llm, state=self.state, ask_fn=lambda q: "B", emit_fn=lambda k, t: None)
        out = agent.run_turn("Do the task")
        self.assertEqual(out, "Going with B.")
        self.assertEqual(agent.verify_fresh(), "Pass: no unrequested changes.")

        # Handoff clears noisy history while keeping goal
        sid = self.state.session_id
        msg = agent.handoff(next_step="run tests")
        self.assertIn("fresh", msg.lower())
        self.assertEqual(len(agent.messages), 2)
        self.assertIn("Do the task", agent.messages[1]["content"])

        # Resume loads full saved session
        rm = agent.resume_session(sid)
        self.assertIn("Resumed", rm)
        self.assertGreater(len(agent.messages), 3)

    def test_parse_tool_calls_and_screen_plugin(self):
        ok, errs = parse_tool_calls({"tool_calls": [{"id": "1", "function": {"name": "bash", "arguments": '{"command":"ls"}'}}]})
        self.assertEqual(len(ok), 1)
        self.assertEqual(errs, [])

        # Disabled by default
        self.assertIn("disabled", self.rt.execute("screen", {"action": "screenshot"}).lower())

        # Custom provider works when enabled
        class DummyScreen:
            def execute(self, action, params):
                return f"mock_screen:{action}"

        self.cfg.enable_screen_tool = True
        rt2 = ToolRuntime(self.cfg, self.state, screen_provider=DummyScreen())
        self.assertEqual(rt2.execute("screen", {"action": "screenshot"}), "mock_screen:screenshot")

    def test_at_file_expansion_and_eval_loader(self):
        open(os.path.join(self.ws, "note.txt"), "w").write("hello world")
        exp = expand_at_files("check @note.txt please", self.ws)
        self.assertIn("hello world", exp)

        eval_path = os.path.join(self.ws, "eval_tasks.jsonl")
        with open(eval_path, "w", encoding="utf-8") as f:
            for i in range(3):
                f.write(json.dumps({"id": f"t{i}", "prompt": f"Task {i}"}) + "\n")
        tasks = load_eval_tasks(eval_path, limit=2)
        self.assertEqual(len(tasks), 2)
        self.assertEqual(tasks[0]["prompt"], "Task 0")

    def test_sse_stream_reassembly(self):
        from local_agent.client import LocalLLMClient

        client = LocalLLMClient(self.cfg)
        sse_lines = [
            'data: {"choices":[{"delta":{"reasoning_content":"think "}}]}',
            'data: {"choices":[{"delta":{"reasoning_content":"step"}}]}',
            'data: {"choices":[{"delta":{"content":"Hel"}}]}',
            'data: {"choices":[{"delta":{"content":"lo"}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"tc1","function":{"name":"ba","arguments":"{\\"com"}}]}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"sh","arguments":"mand\\":\\"ls\\"}"}}]}}]}',
            'data: {"timings":{"predicted_per_second":4.5}}',
            "data: [DONE]",
        ]
        client._iter_sse = lambda body, headers, cb: [cb(ln) for ln in sse_lines]
        events = []
        resp = client.chat_stream([{"role": "user", "content": "hi"}], on_event=lambda k, t: events.append((k, t)))
        msg = resp["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "think step")
        self.assertEqual(msg["content"], "Hello")
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "bash")
        self.assertEqual(json.loads(msg["tool_calls"][0]["function"]["arguments"]), {"command": "ls"})
        self.assertEqual(resp["local_stats"]["gen_tps"], 4.5)
        self.assertIn(("reasoning_delta", "think "), events)
        self.assertIn(("content_delta", "Hel"), events)

    def test_cli_history_completer_and_diff_color(self):
        from local_agent.cli import _Style, _colorize_diff, _completer, _format_user_history

        hist = _format_user_history([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "first task"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "second\ntask"},
        ])
        self.assertIn("1. first task", hist)
        self.assertIn("2. second task", hist)
        self.assertEqual(_completer("/hi", 0, self.ws), "/history")
        with open(os.path.join(self.ws, "sample_file.py"), "w", encoding="utf-8") as f:
            f.write("pass\n")
        self.assertEqual(_completer("@sam", 0, self.ws), "@sample_file.py")
        colored = _colorize_diff("@@ -1 +1 @@\n-old\n+new\n", _Style(True))
        self.assertIn("\033[32m+new\033[0m", colored)
        self.assertIn("\033[31m-old\033[0m", colored)

        from local_agent.cli import _ctx_bar, _fmt_ctx, _style_inline_md
        self.assertEqual(_fmt_ctx(65536), "64k")
        self.assertIn("25%", _ctx_bar(0.25, _Style(False)))
        self.assertIn("\033[36mfoo()\033[0m", _style_inline_md("call `foo()` now", _Style(True)))
        self.assertIn("\033[1mhi\033[0m", _style_inline_md("say **hi**", _Style(True)))

    def test_background_jobs_and_plan_guard(self):
        import time
        self.assertEqual(check_tool_call("job_status", {"action": "kill", "job_id": "abc"}, mode="plan").action, "block")
        self.assertEqual(check_tool_call("job_status", {"action": "list"}, mode="plan").action, "allow")

        started = self.rt.execute("bash", {"command": "echo bg_hello", "background": True})
        self.assertIn("Started background job", started)
        jid = started.split()[3]
        time.sleep(0.3)
        lst = self.rt.execute("job_status", {"action": "list"})
        self.assertIn(jid, lst)
        st = self.rt.execute("job_status", {"action": "status", "job_id": jid})
        self.assertIn("bg_hello", st)

    def test_rewind_branching_explore_and_copy_extract(self):
        from local_agent.cli import _extract_last_code_block
        with open(os.path.join(self.ws, "needle.py"), "w", encoding="utf-8") as f:
            f.write("ANSWER = 42\n")

        llm = FakeLLM([
            {"role": "assistant", "content": "First answer.\n```python\nprint(1)\n```"},
            {"role": "assistant", "content": "Second answer."},
            # Explore helper calls search_files then summarizes
            {"role": "assistant", "content": "", "tool_calls": [{"id": "e1", "function": {"name": "search_files", "arguments": '{"pattern":"ANSWER"}'}}]},
            {"role": "assistant", "content": "Found ANSWER = 42 in needle.py:1."},
        ])
        agent = LocalAgent(self.cfg, llm_client=llm, state=self.state, emit_fn=lambda k, t: None)
        agent.run_turn("Turn one")
        self.assertEqual(_extract_last_code_block(agent.last_assistant_text), "print(1)")
        agent.run_turn("Turn two")
        old_sid = self.state.session_id
        old_path = self.state.session_path

        # Rewind before turn 2 forks into a new session leaving old session intact
        msg = agent.rewind_to_turn(2)
        self.assertIn("Forked session", msg)
        self.assertNotEqual(self.state.session_id, old_sid)
        self.assertTrue(os.path.exists(old_path))
        self.assertEqual(len(agent.list_user_turns()), 1)

        # Sequential read-only explore helper
        summary = agent.explore_fresh("Where is ANSWER?")
        self.assertIn("needle.py:1", summary)

    def test_repo_map_and_external_change_guard(self):
        from local_agent.context import build_repo_map

        target = os.path.join(self.ws, "mod.py")
        with open(target, "w", encoding="utf-8") as f:
            f.write("class Widget:\n    pass\n\ndef compute(x):\n    return x + 1\n")

        rmap = build_repo_map(self.ws)
        self.assertIn("mod.py", rmap)
        self.assertIn("Widget", rmap)
        self.assertIn("compute", rmap)

        # Agent reads file -> user modifies it externally -> edit_file & write_file MUST reject
        self.rt.execute("read_file", {"path": "mod.py"})
        with open(target, "w", encoding="utf-8") as f:
            f.write("class Widget:\n    pass\n\ndef compute(x):\n    return x + 999  # hand edit\n")

        rej_edit = self.rt.execute("edit_file", {"path": "mod.py", "old_string": "return x + 1", "new_string": "return x + 2"})
        self.assertIn("changed externally", rej_edit)
        rej_write = self.rt.execute("write_file", {"path": "mod.py", "content": "x = 0\n"})
        self.assertIn("changed externally", rej_write)
        self.assertIn("hand edit", open(target, encoding="utf-8").read())

        # After re-reading, edit succeeds cleanly
        self.rt.execute("read_file", {"path": "mod.py"})
        ok = self.rt.execute("edit_file", {"path": "mod.py", "old_string": "return x + 999", "new_string": "return x + 1000"})
        self.assertIn("Edited mod.py", ok)


if __name__ == "__main__":
    unittest.main()
