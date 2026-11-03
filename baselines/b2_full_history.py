"""B2: Plain LLM with full history.

Sends the full conversation to an LLM and asks it to check for contradictions.
Slow, expensive, no structured graph, can miss subtle contradictions.
"""
from __future__ import annotations
import json
import urllib.request


class FullHistoryLLM:
    """Baseline that dumps full history to LLM and asks for contradictions."""
    def __init__(self, model: str = "qwen2.5:1.5b", host: str = "http://localhost:11434"):
        self.model = model
        self.host = host
        self.history: list[str] = []

    def process(self, message: str) -> dict:
        self.history.append(f"User: {message}")
        history_text = "\n".join(self.history)

        prompt = f"""You are a dialogue assistant. Here is the conversation so far:

{history_text}

Does this latest message contradict or change anything from before?
List any contradictions or things that need updating. Be brief.
If nothing changed, just say "No changes needed."
"""
        response = self._call_ollama(prompt)
        return {
            "response": response,
            "stale_detected": [],  # cannot reliably detect
            "history_length": len(self.history),
        }

    def _call_ollama(self, prompt: str) -> str:
        payload = json.dumps({
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": 256},
        }).encode()
        req = urllib.request.Request(
            f"{self.host}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read())
                return data.get("response", "No response")
        except Exception as e:
            return f"[Error: {e}]"

