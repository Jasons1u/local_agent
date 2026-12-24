"""Single-flight locked OpenAI-compatible HTTP client (prevents llama-server KV-cache thrashing)."""
import json
import threading
import urllib.error
import urllib.request

from .config import AgentConfig

# Process-wide lock so concurrent calls never thrash a single local llama-server slot
_SLOT_LOCK = threading.Lock()


class LocalLLMClient:
    def __init__(self, config: AgentConfig):
        self.config = config
        self._url = config.base_url.rstrip("/") + "/chat/completions"

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict:
        payload: dict = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": self.config.max_tokens if max_tokens is None else max_tokens,
            "repeat_penalty": self.config.repeat_penalty,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }
        with _SLOT_LOCK:
            return self._post_json(body, headers)

    def _post_json(self, body: bytes, headers: dict) -> dict:
        try:
            import httpx  # optional faster client
            with httpx.Client(timeout=self.config.request_timeout_s) as client:
                r = client.post(self._url, content=body, headers=headers)
                r.raise_for_status()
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
                raise RuntimeError(f"Cannot reach llama-server at {self._url}: {e.reason}") from e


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
