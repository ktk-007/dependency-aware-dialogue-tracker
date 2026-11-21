"""Hosted-model backend for the cloud deployment only (any OpenAI-compatible API). Standard library only."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from darc2.backends import OllamaBackend


class OpenAICompatBackend(OllamaBackend):
    """Groq, Gemini, Mistral, OpenRouter, OpenAI... Key and endpoint come from the environment, never the repo."""
    name = "hosted"

    def __init__(self, model: str, base_url: str, api_key: str, timeout: int = 90):
        self.model, self.host, self.timeout, self.api_key = model, base_url.rstrip("/"), timeout, api_key

    def _post(self, messages, json_mode: bool, max_tokens: int, temperature: float) -> str:
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if "gpt-oss" in self.model:                                # thinking model: keep it short so the JSON is not cut off
            body["reasoning_effort"] = "low"
        if "gpt-oss" in self.model or "gemini" in self.model:     # Gemini hangs on reasoning_effort; just leave room for thinking
            body["max_tokens"] = max_tokens * 3
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(self.host + "/chat/completions", data=json.dumps(body).encode(), headers={
            "Content-Type": "application/json", "Authorization": "Bearer " + self.api_key, "Accept": "application/json",
            "User-Agent": "darc-middleware/2.0"})                  # Cloudflare-fronted APIs answer 403 to urllib's default agent
        for attempt in range(4):                                   # free tiers rate-limit: wait and retry
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as e:
                if e.code in (429, 503) and attempt < 3:
                    try:
                        wait = float(e.headers.get("Retry-After") or 0)
                    except ValueError:
                        wait = 0
                    time.sleep(min(max(wait, 3 * (attempt + 1)), 30))
                    continue
                raise RuntimeError(f"HTTP {e.code} from {self.host}: {e.read()[:200].decode('utf-8', 'replace')}") from None

    def _chat(self, messages, json_mode: bool, max_tokens: int = 500) -> str:
        return self._post(messages, json_mode, max_tokens, 0)

    def chat(self, messages, json_mode: bool = False, max_tokens: int = 400, temperature: float = 0.3) -> str:
        return self._post(messages, json_mode, max_tokens, 0 if json_mode else temperature)

    def models(self) -> list:
        return [self.model]
