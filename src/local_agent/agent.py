"""Lean mini-swe-agent loop with plan/build, /undo, /handoff, /resume, and fresh-context /verify."""
import json
import os
import subprocess
from typing import Callable

from .client import LocalLLMClient, parse_tool_calls
from .config import AgentConfig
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
    ):
        self.config = config
        self.state = state or StateStore(config.workspace, config.state_dir_name)
        self.llm = llm_client or LocalLLMClient(config)
        self.confirm_fn = confirm_fn or self._default_confirm
        self.emit = emit_fn or (lambda kind, text: print(f"[{kind}] {text}"))
        self.runtime = ToolRuntime(config, self.state, ask_fn=ask_fn, screen_provider=screen_provider)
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

    def resume_session(self, session_id: str) -> str:
        hist = self.state.load_session_messages(session_id)
        self.state.session_id = session_id
        self.messages = []
        self._rebuild_system_prefix()
        self.messages.extend(m for m in hist if m.get("role") != "system")
        return f"Resumed session {session_id} ({len(hist)} messages)."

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
        for step in range(1, self.config.max_steps_per_turn + 1):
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
                break

            json_retries = 0
            self.messages.append(assistant_msg)
            self.state.log_message(assistant_msg)
            if content_str:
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
                    self.emit("tool", f"{tname}({json.dumps(targs, ensure_ascii=False)[:180]})")
                    result_txt = self.runtime.execute(tname, targs)
                    if self.runtime.last_diff:
                        self.emit("diff", self.runtime.last_diff)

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
