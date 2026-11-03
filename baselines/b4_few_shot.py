"""B4: Few-shot prompted extractor + same dependency pipeline.

Same graph engine, but uses few-shot prompting instead of fine-tuning.
Shows the value of fine-tuning over prompting alone.
"""
from __future__ import annotations
import json
import urllib.request

from graph.engine import DependencyGraph
from graph.schema import OpList, parse_ops
from graph.tracker import Tracker

FEW_SHOT_EXAMPLES = """
Example 1:
Graph: (empty)
User: Our budget is 50k and we're going in December
Output: {"ops": [{"op": "ADD_ASSUMPTION", "id": "A1", "label": "budget", "value": 50000}, {"op": "ADD_ASSUMPTION", "id": "A2", "label": "month", "value": "December"}]}

Example 2:
Graph: A1 [assumption|active] budget = 50000
       A2 [assumption|active] month = December
User: Book the beach hotel for 12k
Output: {"ops": [{"op": "ADD_DECISION", "id": "D1", "label": "hotel", "value": 12000, "depends_on": ["A1", "A2"], "constraints": [{"type": "budget_total", "budget_id": "A1"}]}]}

Example 3:
Graph: A1 [assumption|active] budget = 50000
       D1 [decision|active] hotel = 12000 <- A1
User: Actually our budget is only 30k
Output: {"ops": [{"op": "REVISE", "id": "A1", "value": 30000}]}

Example 4:
Graph: A1 [assumption|active] budget = 50000
       D1 [decision|active] hotel = 12000 <- A1
User: Cancel the hotel booking
Output: {"ops": [{"op": "RETRACT", "id": "D1"}]}
"""


class FewShotPipeline:
    """B4: Few-shot prompted extractor with full dependency graph pipeline."""
    def __init__(self, model: str = "qwen2.5:1.5b", host: str = "http://localhost:11434"):
        self.model = model
        self.host = host
        self.tracker = Tracker()

    def process(self, message: str) -> dict:
        graph_text = self.tracker.graph.to_text() or "(empty)"
        prompt = f"""You are a dependency tracker. Extract JSON ops from user messages.

{FEW_SHOT_EXAMPLES}

Now:
Graph: {graph_text}
User: {message}
Output:"""

        raw = self._call_ollama(prompt)
        try:
            import re
            m = re.search(r'\{.*\}', raw, re.DOTALL)
            ops_json = m.group(0) if m else '{"ops": []}'
            ops = parse_ops(ops_json)
        except Exception:
            ops = parse_ops('{"ops": []}')

        report = self.tracker.apply(ops)
        return {
            "ops": [op.model_dump() for op in ops.ops],
            "newly_stale": report.newly_stale,
            "results": [{"node_id": r.node_id, "verdict": r.verdict.value} for r in report.results],
            "graph": self.tracker.graph.snapshot(),
        }

    def _call_ollama(self, prompt: str) -> str:
        payload = json.dumps({
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 400},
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
                return data.get("response", '{"ops": []}')
        except Exception:
            return '{"ops": []}'

