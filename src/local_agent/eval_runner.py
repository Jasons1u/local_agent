"""Evaluate any local model / quant / LoRA adapter against eval_curated.jsonl."""
import json
import os
import time

from .client import LocalLLMClient
from .config import AgentConfig


def load_eval_tasks(path: str, limit: int | None = None) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    return tasks[:limit] if limit else tasks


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
            rec = {
                "id": task["id"],
                "project": task.get("project", ""),
                "task_type": task.get("task_type", ""),
                "ground_truth_outcome": task.get("ground_truth_outcome", ""),
                "failure_tags": task.get("failure_tags", []),
                "latency_s": dt,
                "prompt": task["prompt"],
                "response": ans,
                "score": None,  # fill manually or via separate rubric pass
            }
            rows.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{idx}/{len(tasks)}] {task['id']} ({task.get('task_type')}) {dt}s")

    latencies = sorted(r["latency_s"] for r in rows)
    return {
        "tasks": len(rows),
        "total_s": round(time.perf_counter() - t_all, 2),
        "median_s": latencies[len(latencies) // 2] if latencies else 0.0,
        "output": output_path,
    }
