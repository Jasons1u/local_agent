"""Evaluate any local model / quant / LoRA adapter against eval_curated.jsonl."""
import json
import os
import re
import tempfile
import time

from .client import LocalLLMClient
from .config import AgentConfig
from .context import is_within_dir


def load_eval_tasks(path: str, limit: int | None = None) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    return tasks[:limit] if limit else tasks


def score_eval_response(task: dict, response: str) -> float | None:
    """Heuristic rubric scorer for tasks with optional expected/forbidden assertions.

    Returns a float in [0.0, 1.0], or None if the task defines no rubric fields.
    """
    text = response or ""
    low = text.lower()
    checks: list[bool] = []
    for sub in task.get("expected_substrings") or []:
        checks.append(str(sub).lower() in low)
    for bad in task.get("forbidden_substrings") or []:
        checks.append(str(bad).lower() not in low)
    rx = task.get("expected_regex")
    if rx:
        try:
            checks.append(bool(re.search(str(rx), text, re.S)))
        except re.error:
            checks.append(False)
    if not checks:
        return None
    return round(sum(1 for ok in checks if ok) / len(checks), 4)


def run_eval(
    eval_path: str,
    config: AgentConfig,
    output_path: str,
    system_prompt: str = "",
    limit: int | None = None,
) -> dict:
    """Runs single-turn baseline/prompted eval over locked tasks and records latency + responses."""
    tasks = load_eval_tasks(eval_path, limit=limit)
    client = LocalLLMClient(config)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    rows = []
    t_all = time.perf_counter()

    with open(output_path, "w", encoding="utf-8") as f:
        for idx, task in enumerate(tasks, 1):
            msgs = []
            if system_prompt:
                msgs.append({"role": "system", "content": system_prompt})
            msgs.append({"role": "user", "content": task["prompt"]})
            t0 = time.perf_counter()
            resp = client.chat(msgs, tools=None, temperature=config.temperature, max_tokens=min(1024, config.max_tokens))
            dt = round(time.perf_counter() - t0, 2)
            ans = (resp["choices"][0]["message"].get("content") or "").strip()
            score = score_eval_response(task, ans)
            rec = {
                "id": task["id"],
                "project": task.get("project", ""),
                "task_type": task.get("task_type", ""),
                "ground_truth_outcome": task.get("ground_truth_outcome", ""),
                "failure_tags": task.get("failure_tags", []),
                "latency_s": dt,
                "prompt": task["prompt"],
                "response": ans,
                "score": score,
            }
            rows.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{idx}/{len(tasks)}] {task['id']} ({task.get('task_type')}) {dt}s")

    latencies = sorted(r["latency_s"] for r in rows)
    scored = [r["score"] for r in rows if r["score"] is not None]
    return {
        "tasks": len(rows),
        "total_s": round(time.perf_counter() - t_all, 2),
        "median_s": latencies[len(latencies) // 2] if latencies else 0.0,
        "mean_score": round(sum(scored) / len(scored), 4) if scored else None,
        "output": output_path,
    }


def run_agentic_eval(
    eval_path: str,
    config: AgentConfig,
    output_path: str,
    limit: int | None = None,
    llm_client=None,
) -> dict:
    """Run multi-step tool-using eval tasks inside isolated temp workspaces."""
    from .agent import LocalAgent

    tasks = load_eval_tasks(eval_path, limit=limit)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    rows = []
    t_all = time.perf_counter()

    with open(output_path, "w", encoding="utf-8") as f:
        for idx, task in enumerate(tasks, 1):
            with tempfile.TemporaryDirectory() as ws:
                for rel, content in (task.get("files") or {}).items():
                    fp = os.path.realpath(os.path.join(ws, rel))
                    if not is_within_dir(ws, fp):
                        continue
                    os.makedirs(os.path.dirname(fp), exist_ok=True)
                    with open(fp, "w", encoding="utf-8") as tf:
                        tf.write(str(content))
                events: list[tuple[str, str]] = []
                cfg = AgentConfig(
                    base_url=config.base_url,
                    api_key=config.api_key,
                    model=config.model,
                    temperature=config.temperature,
                    repeat_penalty=config.repeat_penalty,
                    max_tokens=config.max_tokens,
                    reasoning_effort=config.reasoning_effort,
                    context_limit=config.context_limit,
                    workspace=ws,
                    mode=str(task.get("mode") or config.mode),
                    edit_mode=config.edit_mode,
                    max_steps_per_turn=int(task.get("max_steps") or 8),
                    enable_docs_tool=False,
                    enable_browser_tool=False,
                )
                agent = LocalAgent(
                    cfg,
                    llm_client=llm_client,
                    ask_fn=lambda q: str(task.get("ask_reply") or "ok"),
                    confirm_fn=lambda r, k: "n",
                    emit_fn=lambda k, t: events.append((k, t)),
                    stream=False,
                )
                t0 = time.perf_counter()
                ans = agent.run_turn(task["prompt"])
                dt = round(time.perf_counter() - t0, 2)
                score = score_eval_response(task, ans)
                rec = {
                    "id": task["id"],
                    "mode": cfg.mode,
                    "latency_s": dt,
                    "tool_calls": sum(1 for k, _ in events if k == "tool"),
                    "guard_hits": sum(1 for k, _ in events if k == "guard"),
                    "response": ans,
                    "score": score,
                }
                rows.append(rec)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    scored = [r["score"] for r in rows if r["score"] is not None]
    latencies = sorted(r["latency_s"] for r in rows)
    return {
        "tasks": len(rows),
        "total_s": round(time.perf_counter() - t_all, 2),
        "median_s": latencies[len(latencies) // 2] if latencies else 0.0,
        "mean_score": round(sum(scored) / len(scored), 4) if scored else None,
        "output": output_path,
    }
