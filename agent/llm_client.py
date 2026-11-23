"""Minimal client for llama-server's OpenAI-compatible chat endpoint.

Standard library only (works on the Pi venv without extra packages).
`cache_prompt=False` makes every request re-process the whole prompt: that is the
spec's stateless BASELINE. `cache_prompt=True` lets llama-server reuse the KV cache
of the unchanged prefix (the Phase 7 prompt-caching optimization).
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    """Raised when the server returns an error (e.g. prompt longer than the context)."""


class LlamaServerClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8080", *, cache_prompt: bool = False,
                 temperature: float = 0.0, max_tokens: int = 512, enable_thinking: bool = False,
                 seed: int = 1234, timeout_s: float = 6 * 3600):
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.cache_prompt = cache_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.seed = seed
        self.timeout_s = timeout_s

    def config(self) -> dict:
        return {"cache_prompt": self.cache_prompt, "temperature": self.temperature,
                "max_tokens": self.max_tokens, "enable_thinking": self.enable_thinking,
                "seed": self.seed}

    def chat(self, messages: list[dict], tools: list[dict]) -> tuple[dict, float]:
        """One model call. Returns (response JSON, wall-clock seconds)."""
        payload = {
            "messages": messages,
            "tools": tools,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "cache_prompt": self.cache_prompt,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        request = urllib.request.Request(
            self.url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise LLMError(f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:500]}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"cannot reach llama-server at {self.url}: {exc.reason}") from exc
        return body, time.perf_counter() - t0
