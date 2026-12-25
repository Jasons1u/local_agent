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
        with open(target, encoding="utf-8") as f:
            self.assertIn("return a + b", f.read())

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
        with open(target, "w", encoding="utf-8") as f:
            f.write("x = 1\n")
        self.state.begin_turn_snapshot(1)
        self.rt.execute("edit_file", {"path": "orig.py", "old_string": "x = 1", "new_string": "x = 99"})
        self.state.finish_turn_snapshot()
        with open(target, encoding="utf-8") as f:
            self.assertEqual(f.read(), "x = 99\n")
        ok, _ = self.state.undo_last_turn()
        self.assertTrue(ok)
        with open(target, encoding="utf-8") as f:
            self.assertEqual(f.read(), "x = 1\n")

    def test_hashline_edit_and_stale_rejection(self):
        self.cfg.edit_mode = "hashline"
        target = os.path.join(self.ws, "h.py")
        with open(target, "w", encoding="utf-8") as f:
            f.write("a = 1\nb = 2\n")
        r = self.rt.execute("read_file", {"path": "h.py"})
        h1 = line_hash("a = 1")
        self.assertIn(f"1#{h1}| a = 1", r)

        # Stale hash rejected loudly
        bad = self.rt.execute("edit_file", {"path": "h.py", "start_anchor": "1#FF", "end_anchor": "1#FF", "new_content": "a = 9"})
        self.assertIn("stale anchor", bad.lower())

        # Valid anchor succeeds
        ok = self.rt.execute("edit_file", {"path": "h.py", "start_anchor": f"1#{h1}", "end_anchor": f"1#{h1}", "new_content": "a = 10"})
        self.assertIn("Edited h.py", ok)
        with open(target, encoding="utf-8") as f:
            self.assertEqual(f.read(), "a = 10\nb = 2\n")

    def test_noop_loop_detection(self):
        target = os.path.join(self.ws, "loop.py")
        with open(target, "w", encoding="utf-8") as f:
            f.write("x = 1\n")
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
        with open(os.path.join(self.ws, "note.txt"), "w", encoding="utf-8") as f:
            f.write("hello world")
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
        self.assertIn("\033[38;2;133;153;0m+new\033[0m", colored)
        self.assertIn("\033[38;2;220;50;47m-old\033[0m", colored)

        from local_agent.cli import COMMANDS, _build_prompt_session, _ctx_bar, _fmt_ctx, _style_inline_md
        self.assertEqual(_fmt_ctx(65536), "64k")
        self.assertIn("25%", _ctx_bar(0.25, _Style(False)))
        self.assertIn("\033[38;2;42;161;152mfoo()\033[0m", _style_inline_md("call `foo()` now", _Style(True)))
        self.assertIn("\033[1;38;2;147;161;161mhi\033[0m", _style_inline_md("say **hi**", _Style(True)))

        from unittest.mock import patch
        from prompt_toolkit.document import Document
        with patch("sys.stdin.isatty", return_value=True), patch("sys.stdout.isatty", return_value=True):
            sess = _build_prompt_session(os.path.join(self.ws, "hist"), self.ws)
        self.assertIsNotNone(sess)
        comp = sess.completer
        self.assertEqual([c.text for c in comp.get_completions(Document("/"), None)], COMMANDS)
        self.assertEqual([c.text for c in comp.get_completions(Document("/ef"), None)], ["/effort"])
        self.assertIn("low", [c.text for c in comp.get_completions(Document("/effort "), None)])
        self.assertEqual([c.text for c in comp.get_completions(Document("/copy "), None)], ["code"])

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
        with open(target, encoding="utf-8") as f:
            self.assertIn("hand edit", f.read())

        # After re-reading, edit succeeds cleanly
        self.rt.execute("read_file", {"path": "mod.py"})
        ok = self.rt.execute("edit_file", {"path": "mod.py", "old_string": "return x + 999", "new_string": "return x + 1000"})
        self.assertIn("Edited mod.py", ok)

    def test_owned_docs_and_browser_guards(self):
        from local_agent.docs import DocsFetcher, html_to_text

        txt = html_to_text("<html><script>bad()</script><h1>API</h1><p>Use flag --fast for speed.</p><p>Unrelated text.</p></html>")
        self.assertNotIn("bad()", txt)
        self.assertIn("--fast", txt)

        doc_fp = os.path.join(self.ws, "guide.md")
        with open(doc_fp, "w", encoding="utf-8") as f:
            f.write("# Setup\n\nInstall deps first.\n\n# Tuning\n\nUse batch_size=4 for memory balance.\n")
        docs = DocsFetcher(os.path.join(self.ws, ".agent_state", "docs_cache"))
        found = docs.read_local_doc(doc_fp, query="batch_size")
        self.assertIn("batch_size=4", found)
        self.assertNotIn("Install deps", found)

        # Enabled by default; explicitly disabling blocks calls
        self.assertTrue(self.cfg.enable_docs_tool)
        self.assertTrue(self.cfg.enable_browser_tool)
        off_cfg = AgentConfig(workspace=self.ws, enable_docs_tool=False, enable_browser_tool=False)
        rt_off = ToolRuntime(off_cfg, self.state)
        self.assertIn("disabled", rt_off.execute("lookup_docs", {"source": "guide.md"}).lower())
        self.assertIn("disabled", rt_off.execute("browser", {"action": "open", "url": "https://example.com"}).lower())

        # Browser guards: plan blocks click/type; build confirms click/type unless allowed
        self.assertEqual(check_tool_call("browser", {"action": "click", "element_id": "1"}, mode="plan").action, "block")
        self.assertEqual(check_tool_call("browser", {"action": "read"}, mode="plan").action, "allow")
        self.assertEqual(check_tool_call("browser", {"action": "click", "element_id": "1"}, mode="build").action, "confirm")
        self.assertEqual(
            check_tool_call("browser", {"action": "click", "element_id": "1"}, mode="build", allowed_patterns={"browser_click"}).action,
            "allow",
        )

        # Mocked browser backend works when enabled
        class MockBrowser:
            def execute(self, action, params):
                return f"mock_browser:{action}:{params.get('url', '')}"
            def close(self):
                pass

        self.cfg.enable_docs_tool = True
        self.cfg.enable_browser_tool = True
        rt2 = ToolRuntime(self.cfg, self.state, docs=docs, browser=MockBrowser())
        self.assertIn("batch_size=4", rt2.execute("lookup_docs", {"source": "guide.md", "query": "batch_size"}))
        self.assertEqual(rt2.execute("browser", {"action": "open", "url": "https://example.com"}), "mock_browser:open:https://example.com")

        # web_search requires LOCAL_AGENT_SEARCH_URL and is hidden from schemas when unset
        from unittest.mock import patch
        from local_agent.docs import web_search
        from local_agent.tools import build_tool_schemas

        with patch.dict(os.environ, {"LOCAL_AGENT_SEARCH_URL": ""}):
            names = {t["function"]["name"] for t in build_tool_schemas(self.cfg)}
            self.assertNotIn("web_search", names)
            self.assertIn("lookup_docs", names)
            self.assertIn("LOCAL_AGENT_SEARCH_URL", web_search("example"))
        with patch.dict(os.environ, {"LOCAL_AGENT_SEARCH_URL": "http://127.0.0.1:8888/search"}):
            names = {t["function"]["name"] for t in build_tool_schemas(self.cfg)}
            self.assertIn("web_search", names)

    def test_browser_snapshot_retries_on_navigation_and_tool_crash_isolated(self):
        from local_agent.browser import PlaywrightBrowser

        class FlakyPage:
            def __init__(self):
                self.n = 0
            def wait_for_load_state(self, state, timeout=5000):
                pass
            def wait_for_timeout(self, ms):
                pass
            def evaluate(self, js):
                self.n += 1
                if self.n == 1:
                    raise RuntimeError("Page.evaluate: Execution context was destroyed, most likely because of a navigation")
                return {"title": "Docs", "url": "https://example.com/latest", "items": ['[1] link "Home"'], "text": "Welcome"}

        pw = PlaywrightBrowser()
        page = FlakyPage()
        snap = pw._snapshot(page)
        self.assertIn("Title: Docs", snap)
        self.assertEqual(page.n, 2)

        # Agent isolates a crashing tool instead of aborting the whole turn
        llm = FakeLLM([
            {"role": "assistant", "content": "", "tool_calls": [{"id": "x1", "function": {"name": "bash", "arguments": '{"command":"ok"}'}}]},
            {"role": "assistant", "content": "Recovered after tool error."},
        ])
        agent = LocalAgent(self.cfg, llm_client=llm, state=self.state, emit_fn=lambda k, t: None)
        agent.runtime.execute = lambda name, args: (_ for _ in ()).throw(RuntimeError("boom"))
        out = agent.run_turn("Do something")
        self.assertEqual(out, "Recovered after tool error.")

    def test_effort_budget_switching_in_payload(self):
        from local_agent.client import LocalLLMClient

        agent = LocalAgent(self.cfg, llm_client=FakeLLM([]), state=self.state, emit_fn=lambda k, t: None)
        client = LocalLLMClient(self.cfg)
        self.assertEqual(client._build_payload([], None, None, None, False)["reasoning_budget_tokens"], 512)

        self.assertIn("off", agent.set_effort("off"))
        self.assertEqual(client._build_payload([], None, None, None, False)["reasoning_budget_tokens"], 0)
        self.assertIn("1536", agent.set_effort("high"))
        self.assertEqual(client._build_payload([], None, None, None, False)["reasoning_budget_tokens"], 1536)
        self.assertIn("unlimited", agent.set_effort("max"))
        self.assertEqual(client._build_payload([], None, None, None, False)["reasoning_budget_tokens"], -1)
        agent.set_effort("300")
        self.assertEqual(client._build_payload([], None, None, None, False)["reasoning_budget_tokens"], 300)
        with self.assertRaises(ValueError):
            agent.set_effort("turbo")
        self.cfg.reasoning_effort = "auto"
        self.assertNotIn("reasoning_budget_tokens", client._build_payload([], None, None, None, False))

    def test_reset_session_clears_context_and_keeps_previous(self):
        llm = FakeLLM([{"role": "assistant", "content": "Hello!"}])
        agent = LocalAgent(self.cfg, llm_client=llm, state=self.state, emit_fn=lambda k, t: None)
        agent.run_turn("Remember this long message " + ("x" * 800))
        used_before, _, _ = agent.context_usage()
        old_id = agent.state.session_id
        self.assertGreater(agent.turn_count, 0)

        prev = agent.reset_session()
        used_after, _, _ = agent.context_usage()
        self.assertEqual(prev, old_id)
        self.assertNotEqual(agent.state.session_id, old_id)
        self.assertEqual(agent.turn_count, 0)
        self.assertEqual(len(agent.messages), 1)
        self.assertEqual(agent.messages[0]["role"], "system")
        self.assertLess(used_after, used_before)


if __name__ == "__main__":
    unittest.main()
