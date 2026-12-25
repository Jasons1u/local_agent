"""Lean mini-swe-agent loop with plan/build, /undo, /handoff, /resume, and fresh-context /verify."""
import json
import os
import subprocess
from typing import Callable

from .client import LocalLLMClient, parse_tool_calls
from .config import AgentConfig, resolve_reasoning_effort
from .context import (
    build_handoff_message,
    build_pinned_system_prompt,
    find_git_root,
    messages_tokens,
    truncate_middle,
)
from .guards import check_tool_call, load_custom_confirm_patterns
from .state import StateStore
from .tools import ScreenProvider, ToolRuntime, build_tool_schemas


def _format_tool_banner(name: str, args: dict) -> str:
    if name == "bash":
        return f"bash: {str(args.get('command', '')).replace(chr(10), ' ')[:140]}"
    if name in ("read_file", "write_file", "edit_file"):
        return f"{name}: {args.get('path', '')}"
    if name == "search_files":
        return f"search_files: {args.get('pattern', '')!r} in {args.get('path', '.')}"
    if name == "ask_user":
        return "ask_user"
    if name == "browser":
        act = args.get("action", "")
        tgt = args.get("url") or args.get("element_id") or args.get("name") or ""
        return f"browser: {act} {tgt}".strip()
    if name == "lookup_docs":
        return f"lookup_docs: {args.get('source', '')}"
    if name == "web_search":
        return f"web_search: {args.get('query', '')!r}"
    return f"{name}({json.dumps(args, ensure_ascii=False)[:100]})"


class LocalAgent:
    def __init__(
        self,
        config: AgentConfig,
        llm_client: LocalLLMClient | None = None,
        state: StateStore | None = None,
        ask_fn: Callable[[str], str] | None = None,
        confirm_fn: Callable[[str, str], str] | None = None,
        screen_provider: ScreenProvider | None = None,
        emit_fn: Callable[[str, str], None] | None = None,
        stream: bool = True,
    ):
        self.config = config
        self.state = state or StateStore(config.workspace, config.state_dir_name)
        self.llm = llm_client or LocalLLMClient(config)
        self.confirm_fn = confirm_fn or self._default_confirm
        self.emit = emit_fn or (lambda kind, text: print(f"[{kind}] {text}"))
        self.stream = stream
        self.last_streamed = False
        self.last_assistant_text: str = ""
        self.runtime = ToolRuntime(
            config,
            self.state,
            ask_fn=ask_fn,
            screen_provider=screen_provider,
            explore_fn=self.explore_fresh,
        )
        self.tools = build_tool_schemas(config)
        self.messages: list[dict] = []
        self.loaded_memory_files: list[str] = []
        self.custom_confirm_patterns: dict[str, str] = load_custom_confirm_patterns([
            config.guards_file,
            os.path.join(self.state.root, "guards.json"),
        ])
        self.turn_count: int = 0
        self._rebuild_system_prefix()

    @staticmethod
    def _default_confirm(reason: str, pattern_key: str) -> str:
        ans = input(f"\n[GUARD] {reason}\nAllow? [y=once / a=always / n=no] ").strip().lower()
        return ans

    def _rebuild_system_prefix(self) -> None:
        sys_text, loaded = build_pinned_system_prompt(
            self.config.global_agents_md,
            self.config.workspace,
            self.config.mode,
            self.config.edit_mode,
        )
        self.loaded_memory_files = loaded
        sys_msg = {"role": "system", "content": sys_text}
        if self.messages and self.messages[0].get("role") == "system":
            self.messages[0] = sys_msg
        else:
            self.messages = [sys_msg] + self.messages

    # ---------- Mode & session commands ----------
    def set_mode(self, mode: str) -> str:
        if mode not in ("plan", "build"):
            return f"Unknown mode '{mode}'. Use 'plan' or 'build'."
        self.config.mode = mode
        self._rebuild_system_prefix()
        return f"Switched to {mode.upper()} mode."

    def set_effort(self, effort: str) -> str:
        """Swap thinking token budget per-request without touching the prompt prefix / KV cache."""
        norm, budget = resolve_reasoning_effort(effort)
        self.config.reasoning_effort = norm
        label = "unlimited" if budget == -1 else ("off" if budget == 0 else f"{budget} tokens")
        return f"Effort set to {norm} (thinking budget: {label})."

    def context_usage(self) -> tuple[int, int, float]:
        used = messages_tokens(self.messages)
        limit = max(1, self.config.context_limit)
        return used, limit, used / limit

    def handoff(self, next_step: str = "") -> str:
        """Clear stale chat history and keep only structured task_state.json + git status."""
        st = self.state.load_task_state()
        if next_step:
            st["next_step"] = next_step
            self.state.save_task_state(st)
        self.messages = []
        self._rebuild_system_prefix()
        ho = build_handoff_message(st, self.config.workspace)
        self.messages.append(ho)
        self.state.log_message(ho, meta={"event": "handoff"})
        return "Cleared chat history and injected fresh structured handover."

    def reset_session(self) -> str:
        """Clear conversation context and start a fresh session (keeps prior session resumable)."""
        prev_id = self.state.new_session()
        self.messages = []
        self.turn_count = 0
        self.last_assistant_text = ""
        self._rebuild_system_prefix()
        return prev_id

    def resume_session(self, session_id: str) -> str:
        hist = self.state.load_session_messages(session_id)
        self.state.session_id = session_id
        self.messages = []
        self._rebuild_system_prefix()
        self.messages.extend(m for m in hist if m.get("role") != "system")
        return f"Resumed session {session_id} ({len(hist)} messages)."

    def list_user_turns(self) -> list[tuple[int, int, str]]:
        """Returns [(turn_num, msg_index, preview), ...] for /rewind."""
        turns = []
        n = 0
        for idx, m in enumerate(self.messages):
            if m.get("role") == "user":
                n += 1
                flat = str(m.get("content") or "").replace("\n", " ").strip()
                turns.append((n, idx, flat[:80] + ("..." if len(flat) > 80 else "")))
        return turns

    def rewind_to_turn(self, turn_num: int) -> str:
        """Fork the session right BEFORE turn_num (keeps old session file intact!)."""
        turns = self.list_user_turns()
        if not turns:
            return "No turns to rewind."
        match = next((t for t in turns if t[0] == turn_num), None)
        if not match:
            return f"Invalid turn {turn_num}. Valid range: 1-{len(turns)}."
        _, cut_idx, _ = match
        old_sid = self.state.session_id
        kept = [m for m in self.messages[:cut_idx] if m.get("role") != "system"]
        import datetime, os, uuid
        new_sid = f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}_fork"
        self.state.session_id = new_sid
        self.state.session_path = os.path.join(self.state.sessions_dir, f"{new_sid}.jsonl")
        self.messages = []
        self._rebuild_system_prefix()
        for m in kept:
            self.messages.append(m)
            self.state.log_message(m, meta={"event": "rewind_copy", "from_session": old_sid})
        self.turn_count = sum(1 for m in kept if m.get("role") == "user")
        return f"Forked session before turn {turn_num}: {old_sid} → {new_sid} ({len(kept)} messages kept)."

    def explore_fresh(self, question: str, path: str = ".", max_steps: int = 6) -> str:
        """Sequential read-only fresh-context helper (shares single-flight lock; keeps main context lean)."""
        helper_tools = [t for t in self.tools if t["function"]["name"] in ("read_file", "search_files")]
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are a concise read-only code exploration helper. Use search_files and read_file to "
                    "answer the question with exact file paths and line numbers. Stay under 250 words."
                ),
            },
            {"role": "user", "content": f"Path scope: {path}\nQuestion: {question}"},
        ]
        for _ in range(max_steps):
            resp = self.llm.chat(msgs, tools=helper_tools, temperature=0.0, max_tokens=512)
            raw_msg = resp["choices"][0]["message"]
            valid_calls, _ = parse_tool_calls(raw_msg)
            content_str = (raw_msg.get("content") or "").strip()
            if not valid_calls:
                return content_str or "(explore returned empty summary)"
            msgs.append({"role": "assistant", "content": raw_msg.get("content"), "tool_calls": raw_msg.get("tool_calls")})
            for cid, tname, targs in valid_calls:
                if tname not in ("read_file", "search_files"):
                    out = f"Blocked '{tname}' in read-only explore helper."
                else:
                    out = self.runtime.execute(tname, targs)
                msgs.append({"role": "tool", "tool_call_id": cid, "content": out})
        return "Explore helper hit step cap without final summary."

    def undo(self) -> str:
        _, msg = self.state.undo_last_turn()
        return msg

    def verify_fresh(self) -> str:
        """Fresh-context verifier pass: checks git diff vs task goal with zero sunk-cost bias."""
        st = self.state.load_task_state()
        root = find_git_root(self.config.workspace)
        diff_txt = "(not a git repository)"
        if root:
            try:
                res = subprocess.run(["git", "diff"], cwd=root, capture_output=True, text=True, timeout=10)
                diff_txt = truncate_middle(res.stdout.strip() or "(no uncommitted diff)", 5000)
            except (OSError, subprocess.SubprocessError):
                diff_txt = "(could not read git diff)"
        prompt = (
            "You are an independent reviewer. Judge ONLY from the goal and git diff below.\n"
            f"Goal: {st.get('goal') or '(unspecified)'}\n\n"
            f"Git diff:\n{diff_txt}\n\n"
            "Report concisely:\n"
            "1. Does the diff match ONLY what was asked (flag any unrequested scope)?\n"
            "2. Any likely bugs, missing edge cases, or unverified claims?\n"
            "3. Pass / Needs fix."
        )
        resp = self.llm.chat(
            messages=[{"role": "system", "content": "Be strict, concise, and evidence-only."}, {"role": "user", "content": prompt}],
            tools=None,
            temperature=0.0,
            max_tokens=600,
        )
        return (resp["choices"][0]["message"].get("content") or "").strip()

    # ---------- Main turn loop ----------
    def run_turn(self, user_text: str) -> str:
        self.turn_count += 1
        self.state.begin_turn_snapshot(self.turn_count)
        try:
            return self._run_turn_inner(user_text)
        finally:
            self.state.finish_turn_snapshot()

    def _run_turn_inner(self, user_text: str) -> str:
        st = self.state.load_task_state()
        if not st.get("goal"):
            st["goal"] = user_text[:500]
            self.state.save_task_state(st)

        user_msg = {"role": "user", "content": user_text}
        self.messages.append(user_msg)
        self.state.log_message(user_msg)

        json_retries = 0
        final_answer = ""
        self.last_streamed = False
        for step in range(1, self.config.max_steps_per_turn + 1):
            use_stream = self.stream and hasattr(self.llm, "chat_stream")
            if use_stream:
                self.emit("wait", "Thinking...")
                resp = self.llm.chat_stream(self.messages, tools=self.tools, on_event=self.emit)
                self.emit("stream_end", "")
                st_info = resp.get("local_stats")
                if st_info:
                    parts = [f"{st_info['elapsed_s']:.1f}s"]
                    if st_info.get("ttft_s") is not None:
                        parts.append(f"ttft {st_info['ttft_s']:.1f}s")
                    if st_info.get("gen_tps"):
                        parts.append(f"{st_info['gen_tps']:.1f} t/s")
                    elif st_info.get("chunks"):
                        parts.append(f"{st_info['chunks']} chunks")
                    self.emit("stats", " · ".join(parts))
            else:
                resp = self.llm.chat(self.messages, tools=self.tools)
            raw_msg = resp["choices"][0]["message"]
            assistant_msg = {"role": "assistant", "content": raw_msg.get("content")}
            if raw_msg.get("tool_calls"):
                assistant_msg["tool_calls"] = raw_msg["tool_calls"]

            content_str = (raw_msg.get("content") or "").strip()
            valid_calls, parse_errs = parse_tool_calls(raw_msg)

            if parse_errs and not valid_calls:
                json_retries += 1
                self.messages.append(assistant_msg)
                err_feedback = "Tool call JSON error — fix and retry:\n" + "\n".join(parse_errs)
                self.emit("warn", err_feedback)
                if json_retries > self.config.max_tool_json_retries:
                    final_answer = content_str or err_feedback
                    break
                fb_msg = {"role": "user", "content": err_feedback}
                self.messages.append(fb_msg)
                self.state.log_message(fb_msg, meta={"event": "json_retry"})
                continue

            if not valid_calls:
                assistant_msg["content"] = content_str
                self.messages.append(assistant_msg)
                self.state.log_message(assistant_msg)
                final_answer = content_str
                self.last_assistant_text = content_str
                self.last_streamed = use_stream
                break

            json_retries = 0
            self.messages.append(assistant_msg)
            self.state.log_message(assistant_msg)
            if content_str and not use_stream:
                self.emit("assistant", content_str)

            for cid, tname, targs in valid_calls:
                decision = check_tool_call(
                    tname,
                    targs,
                    mode=self.config.mode,
                    allowed_patterns=self.state.allowed_patterns,
                    custom_confirm_patterns=self.custom_confirm_patterns,
                )
                if decision.action == "block":
                    result_txt = f"BLOCKED: {decision.reason}"
                    self.emit("guard", result_txt)
                elif decision.action == "confirm":
                    ans = self.confirm_fn(decision.reason, decision.pattern_key)
                    if ans.startswith("a") and decision.pattern_key:
                        self.state.allow_pattern(decision.pattern_key)
                        result_txt = self.runtime.execute(tname, targs)
                    elif ans.startswith("y"):
                        result_txt = self.runtime.execute(tname, targs)
                    else:
                        result_txt = f"User declined tool call '{tname}': {decision.reason}"
                        self.emit("guard", result_txt)
                else:
                    summary = _format_tool_banner(tname, targs)
                    self.emit("tool", summary)
                    try:
                        result_txt = self.runtime.execute(tname, targs)
                    except Exception as e:
                        result_txt = f"Error: tool '{tname}' crashed: {e}"
                    if self.runtime.last_diff:
                        self.emit("diff", self.runtime.last_diff)
                    else:
                        n_lines = len(result_txt.splitlines())
                        first = result_txt.splitlines()[0][:100] if result_txt else "(empty)"
                        self.emit("tool_result", f"{n_lines} line(s): {first}")

                tool_msg = {"role": "tool", "tool_call_id": cid, "content": result_txt}
                self.messages.append(tool_msg)
                self.state.log_message(tool_msg, meta={"tool_name": tname, "step": step})
        else:
            final_answer = f"Stopped after reaching max_steps_per_turn ({self.config.max_steps_per_turn}). Consider /handoff."

        # Context-rot early warning
        used, limit, ratio = self.context_usage()
        if ratio >= self.config.handoff_warn_ratio:
            self.emit("warn", f"Context at {ratio*100:.0f}% (~{used}/{limit} tok) — consider /handoff to stay sharp.")
        return final_answer
