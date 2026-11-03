"""B3: Rolling summary memory.

Maintains a rolling summary of the conversation. Cheaper than full history
but loses precision for dependency detection.
"""
from __future__ import annotations
import json
import urllib.request


class RollingSummaryTracker:
    """Maintains a compressed summary, updated each turn."""
    def __init__(self, model: str = "qwen2.5:1.5b", host: str = "http://localhost:11434",
                 max_summary_len: int = 300):
        self.model = model
        self.host = host
        self.max_summary_len = max_summary_len
        self.summary: str = ""
        self.turn_count: int = 0

    def process(self, message: str) -> dict:
        self.turn_count += 1
        # Update summary
        prompt = f"""Current summary (max {self.max_summary_len} chars):
{self.summary or "(empty)"}

New message: {message}

Update the summary to include this new information. Keep it under {self.max_summary_len} characters.
Summarize: budget, dates, decisions made. Just output the updated summary, nothing else."""

        new_summary = self._call_ollama(prompt)
        self.summary = new_summary[:self.max_summary_len]

        return {
            "summary": self.summary,
            "turn": self.turn_count,
            "stale_detected": [],  # cannot reliably detect
        }

    def _call_ollama(self, prompt: str) -> str:
        payload = json.dumps({
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 150},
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
                return data.get("response", self.summary)
        except Exception:
            return self.summary

