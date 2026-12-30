"""Open WebUI outlet Filter: strips reasoning/think blocks from assistant replies before TTS.

Install:
    Admin Panel -> Functions -> + New Function -> paste this file -> Save -> Enable (Global or per Model).
"""
from __future__ import annotations

import re
from typing import Optional

from pydantic import BaseModel, Field

_CLOSED_TAG_RX = re.compile(
    r"<(?:think|thought|reasoning)\b[^>]*>.*?</(?:think|thought|reasoning)>",
    re.DOTALL | re.IGNORECASE,
)
_OPEN_TAG_RX = re.compile(r"<(?:think|thought|reasoning)\b[^>]*>.*$", re.DOTALL | re.IGNORECASE)
_DETAILS_REASONING_RX = re.compile(
    r'<details\b[^>]*type=["\']reasoning["\'][^>]*>.*?</details>',
    re.DOTALL | re.IGNORECASE,
)


def strip_thinking(text: str) -> str:
    cleaned = _DETAILS_REASONING_RX.sub("", text)
    cleaned = _CLOSED_TAG_RX.sub("", cleaned)
    cleaned = _OPEN_TAG_RX.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


class Filter:
    class Valves(BaseModel):
        priority: int = Field(default=0, description="Execution order (lower runs first).")

    def __init__(self) -> None:
        self.valves = self.Valves()

    def outlet(self, body: dict, __user__: Optional[dict] = None) -> dict:
        messages = body.get("messages") or []
        for msg in messages:
            if msg.get("role") == "assistant" and isinstance(msg.get("content"), str):
                msg["content"] = strip_thinking(msg["content"])
        return body
