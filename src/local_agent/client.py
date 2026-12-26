"""Single-flight locked OpenAI-compatible HTTP client with live SSE streaming."""
import json
import threading
import time
from typing import Callable
import urllib.error
import urllib.request

from .config import AgentConfig, resolve_reasoning_effort

# Process-wide lock so concurrent calls never thrash a single local llama-server slot
_SLOT_LOCK = threading.Lock()


def _extract_http_error(resp) -> str:
    try:
        data = resp.json()
        err = data.get("error") if isinstance(data, dict) else None
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str):
            return err
    except Exception:
        pass
    try:
        txt = (resp.text or "").strip()
        if txt:
            return txt[:300]
    except Exception:
        pass
    return f"HTTP {resp.status_code}"


class LocalLLMClient:
    def __init__(self, config: AgentConfig):
        self.config = config
        self._url = config.base_url.rstrip("/") + "/chat/completions"

    def _build_payload(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        temperature: float | None,
        max_tokens: int | None,
        stream: bool,
    ) -> dict:
        payload: dict = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": self.config.max_tokens if max_tokens is None else max_tokens,
            "repeat_penalty": self.config.repeat_penalty,
            "stream": stream,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        eff = (self.config.reasoning_effort or "").strip().lower()
        if eff and eff != "auto":
            _, budget = resolve_reasoning_effort(eff)
            payload["reasoning_budget_tokens"] = budget
        return payload

    def detect_model(self) -> str | None:
        """Query /v1/models so callers don't have to hardcode model names."""
        url = self.config.base_url.rstrip("/") + "/models"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self.config.api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            items = data.get("data") or []
            if items and isinstance(items[0], dict) and items[0].get("id"):
                return str(items[0]["id"])
        except (OSError, ValueError, urllib.error.URLError):
            pass
        return None

    def detect_context_limit(self) -> int | None:
        """Query llama-server /props for the active n_ctx so the % meter stays accurate."""
        root = self.config.base_url.rstrip("/")
        if root.endswith("/v1"):
            root = root[:-3]
        req = urllib.request.Request(root + "/props", headers={"Authorization": f"Bearer {self.config.api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            n_ctx = (data.get("default_generation_settings") or {}).get("n_ctx")
            if isinstance(n_ctx, int) and n_ctx > 0:
                return n_ctx
        except (OSError, ValueError, urllib.error.URLError):
            pass
        return None

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: dict | None = None,
    ) -> dict:
        payload = self._build_payload(messages, tools, temperature, max_tokens, stream=False)
        if extra_body:
            payload.update(extra_body)
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }
        with _SLOT_LOCK:
            return self._post_json(body, headers)

    def chat_stream(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        on_event: Callable[[str, str], None] | None = None,
    ) -> dict:
        """Stream SSE tokens live (reasoning, content, tool calls); returns assembled OpenAI response."""
        emit = on_event or (lambda kind, text: None)
        payload = self._build_payload(messages, tools, temperature, max_tokens, stream=True)
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Authorization": f"Bearer {self.config.api_key}",
        }
        t0 = time.perf_counter()
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_acc: dict[int, dict] = {}
        timings: dict | None = None
        usage: dict | None = None
        finish_reason: str | None = None
        first_token_s: float | None = None
        token_chunks = 0

        def handle_line(raw_line: str) -> None:
            nonlocal timings, usage, finish_reason, first_token_s, token_chunks
            line = raw_line.strip()
            if not line.startswith("data:"):
                return
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                return
            try:
                chunk = json.loads(data_str)
            except ValueError:
                return
            if chunk.get("timings"):
                timings = chunk["timings"]
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                return
            if choices[0].get("finish_reason"):
                finish_reason = choices[0]["finish_reason"]
            delta = choices[0].get("delta") or {}

            r_tok = delta.get("reasoning_content")
            if r_tok:
                if first_token_s is None:
                    first_token_s = time.perf_counter() - t0
                token_chunks += 1
                reasoning_parts.append(r_tok)
                emit("reasoning_delta", r_tok)

            c_tok = delta.get("content")
            if c_tok:
                if first_token_s is None:
                    first_token_s = time.perf_counter() - t0
                token_chunks += 1
                content_parts.append(c_tok)
                emit("content_delta", c_tok)

            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                slot = tool_acc.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    if not slot["function"]["name"] and tool_acc and len(tool_acc) > 1:
                        emit("tool_delta", ", ")
                    slot["function"]["name"] += fn["name"]
                    if first_token_s is None:
                        first_token_s = time.perf_counter() - t0
                    emit("tool_delta", fn["name"])
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]

        with _SLOT_LOCK:
            self._iter_sse(body, headers, handle_line)

        elapsed = time.perf_counter() - t0
        msg: dict = {"role": "assistant", "content": "".join(content_parts) or None}
        if reasoning_parts:
            msg["reasoning_content"] = "".join(reasoning_parts)
        if tool_acc:
            msg["tool_calls"] = [tool_acc[k] for k in sorted(tool_acc)]
        if not tool_acc and msg["content"] is None:
            msg["content"] = ""

        stats = {
            "elapsed_s": round(elapsed, 2),
            "ttft_s": round(first_token_s, 2) if first_token_s is not None else None,
            "chunks": token_chunks,
        }
        if timings and timings.get("predicted_per_second"):
            stats["gen_tps"] = round(float(timings["predicted_per_second"]), 2)
        if timings and timings.get("prompt_per_second"):
            stats["prompt_tps"] = round(float(timings["prompt_per_second"]), 2)
        choice_out: dict = {"message": msg}
        if finish_reason:
            choice_out["finish_reason"] = finish_reason
            stats["finish_reason"] = finish_reason
        out: dict = {"choices": [choice_out], "local_stats": stats}
        if usage:
            out["usage"] = usage
        return out

    def _post_json(self, body: bytes, headers: dict) -> dict:
        try:
            import httpx
            with httpx.Client(timeout=self.config.request_timeout_s) as client:
                r = client.post(self._url, content=body, headers=headers)
                if r.status_code >= 400:
                    raise RuntimeError(f"LLM HTTP {r.status_code}: {_extract_http_error(r)}")
                return r.json()
        except ImportError:
            req = urllib.request.Request(self._url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.config.request_timeout_s) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"LLM HTTP {e.code}: {detail}") from e
            except urllib.error.URLError as e:
                raise RuntimeError(f"Cannot reach server at {self._url}: {e.reason}") from e

    def _iter_sse(self, body: bytes, headers: dict, handle_line: Callable[[str], None]) -> None:
        try:
            import httpx
            with httpx.Client(timeout=self.config.request_timeout_s) as client:
                with client.stream("POST", self._url, content=body, headers=headers) as resp:
                    if resp.status_code >= 400:
                        resp.read()
                        raise RuntimeError(f"LLM HTTP {resp.status_code}: {_extract_http_error(resp)}")
                    for line in resp.iter_lines():
                        if line:
                            handle_line(line)
        except ImportError:
            req = urllib.request.Request(self._url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.config.request_timeout_s) as resp:
                    for raw in resp:
                        handle_line(raw.decode("utf-8", errors="replace"))
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"LLM HTTP {e.code}: {detail}") from e
            except urllib.error.URLError as e:
                raise RuntimeError(f"Cannot reach server at {self._url}: {e.reason}") from e


def parse_tool_calls(message: dict) -> tuple[list[tuple[str, str, dict]], list[str]]:
    """Parse tool_calls safely; returns (valid_calls, error_messages)."""
    valid: list[tuple[str, str, dict]] = []
    errors: list[str] = []
    for idx, tc in enumerate(message.get("tool_calls") or []):
        cid = tc.get("id") or f"call_{idx}"
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "").strip()
        raw_args = fn.get("arguments", "{}")
        if not name:
            errors.append(f"Tool call {cid} missing function name.")
            continue
        if isinstance(raw_args, dict):
            parsed = raw_args
        else:
            try:
                parsed = json.loads(raw_args or "{}")
                if not isinstance(parsed, dict):
                    errors.append(f"Tool call '{name}' arguments must be a JSON object.")
                    continue
            except ValueError as e:
                errors.append(f"Tool call '{name}' has invalid JSON arguments: {e}")
                continue
        valid.append((cid, name, parsed))
    return valid, errors
