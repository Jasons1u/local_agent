#!/usr/bin/env python3
"""Export clean OpenAI-format SFT trajectories from .agent_state/sessions/*.jsonl."""
import argparse
import json
import os
import sys

_SKIP_EVENTS = {"cancelled", "json_retry", "json_partial_error", "handoff"}


def load_clean_session_messages(path: str, keep_system: bool = False) -> list[dict]:
    msgs: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            meta = rec.get("meta") or {}
            if meta.get("source") == "vm_untrusted":
                return []  # never mix untrusted VM logs into SFT training data
            if meta.get("event") in _SKIP_EVENTS:
                continue
            msg = rec.get("message")
            if not isinstance(msg, dict) or "role" not in msg:
                continue
            role = msg["role"]
            if role == "system" and not keep_system:
                continue
            if role == "assistant" and not (msg.get("content") or msg.get("tool_calls")):
                continue
            msgs.append(msg)
    # Drop assistant tool_calls turns that lack matching tool responses (e.g., after skipped cancelled calls)
    cleaned: list[dict] = []
    i = 0
    while i < len(msgs):
        m = msgs[i]
        tcs = m.get("tool_calls") if m.get("role") == "assistant" else None
        if tcs:
            expected = {tc.get("id") for tc in tcs if isinstance(tc, dict) and tc.get("id")}
            j = i + 1
            answered: set[str] = set()
            while j < len(msgs) and msgs[j].get("role") == "tool":
                cid = msgs[j].get("tool_call_id")
                if cid:
                    answered.add(cid)
                j += 1
            if expected and not expected.issubset(answered):
                i = j
                continue
            cleaned.extend(msgs[i:j])
            i = j
            continue
        if m.get("role") == "tool":
            i += 1
            continue
        cleaned.append(m)
        i += 1
    return cleaned


def export_sft_jsonl(sessions_dir: str, out_path: str, min_turns: int = 1, keep_system: bool = False) -> dict:
    if not os.path.isdir(sessions_dir):
        raise FileNotFoundError(f"Sessions directory not found: {sessions_dir}")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    exported = 0
    skipped = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for fn in sorted(os.listdir(sessions_dir)):
            if not fn.endswith(".jsonl"):
                continue
            sid = fn[:-6]
            msgs = load_clean_session_messages(os.path.join(sessions_dir, fn), keep_system=keep_system)
            user_turns = sum(1 for m in msgs if m.get("role") == "user")
            has_assistant = any(m.get("role") == "assistant" for m in msgs)
            if user_turns < min_turns or not has_assistant:
                skipped += 1
                continue
            out.write(json.dumps({"session_id": sid, "messages": msgs}, ensure_ascii=False) + "\n")
            exported += 1
    return {"exported": exported, "skipped": skipped, "output": out_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export clean SFT JSONL from local-agent sessions")
    parser.add_argument("--sessions-dir", default=".agent_state/sessions")
    parser.add_argument("--out", required=True)
    parser.add_argument("--min-turns", type=int, default=1)
    parser.add_argument("--keep-system", action="store_true")
    args = parser.parse_args()
    try:
        summary = export_sft_jsonl(args.sessions_dir, args.out, min_turns=args.min_turns, keep_system=args.keep_system)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
