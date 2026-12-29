"""Minimal OpenAI-compatible HTTP client (stdlib urllib, zero required deps).

Works identically with:
- Colab vLLM server (OpenAI-compatible /v1/chat/completions)
- Local Ollama (http://127.0.0.1:11434/v1)
- Local unified router (http://127.0.0.1:4876/v1)
- Any OpenAI/OpenRouter/Groq/Together API
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class ChatResult:
    content: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    model: str = ""
    raw: dict[str, Any] | None = None


class LLMClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: Optional[str] = None,
        timeout: float = 120.0,
        max_retries: int = 4,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or "EMPTY"
        self.timeout = timeout
        self.max_retries = max_retries

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> ChatResult:
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if extra_body:
            payload.update(extra_body)

        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                choice = data["choices"][0]
                content = (choice.get("message", {}).get("content") or "").strip()
                usage = data.get("usage") or {}
                inp = int(usage.get("prompt_tokens") or 0)
                out = int(usage.get("completion_tokens") or 0)
                cached = int(
                    (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                )
                return ChatResult(
                    content=content,
                    input_tokens=inp,
                    output_tokens=out,
                    cached_input_tokens=cached,
                    model=data.get("model") or self.model,
                    raw=data,
                )
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
                last_err = e
                # If server rejected response_format json_object, retry without it
                if json_mode and isinstance(e, urllib.error.HTTPError) and e.code == 400:
                    payload.pop("response_format", None)
                    body = json.dumps(payload).encode("utf-8")
                wait = min(15.0, 1.5 * (2 ** attempt))
                if attempt < self.max_retries - 1:
                    time.sleep(wait)

        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts ({self.base_url}, {self.model}): {last_err}")

    def embed(self, texts: list[str], model: Optional[str] = None) -> list[list[float]]:
        """Optional OpenAI-compatible /embeddings call."""
        url = f"{self.base_url}/embeddings"
        payload = {"model": model or self.model, "input": texts}
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        items = sorted(data["data"], key=lambda x: x["index"])
        return [x["embedding"] for x in items]
