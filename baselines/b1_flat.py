"""B1: Flat slot-value tracker (classic DST style).

No dependency graph. Just updates a flat dict of slot→value.
Cannot detect stale decisions.
"""
from __future__ import annotations
import re
from typing import Any


class FlatSlotTracker:
    """Classic flat state tracker."""
    def __init__(self):
        self.state: dict[str, Any] = {}
        self.history: list[dict] = []

    def process(self, message: str) -> dict:
        """Extract slots from message and update state."""
        # Simple pattern-based extraction
        slots = self._extract_slots(message)
        for k, v in slots.items():
            self.state[k] = v
        self.history.append({"message": message, "extracted": slots, "state": dict(self.state)})
        return {"state": dict(self.state), "changed": slots, "stale_detected": []}

    def _extract_slots(self, text: str) -> dict[str, Any]:
        slots = {}
        # Budget
        m = re.search(r"budget\s+(?:is\s+)?(\d[\d,]*k?)", text, re.I)
        if m:
            raw = m.group(1).replace(",", "")
            v = float(raw[:-1]) * 1000 if raw.endswith("k") else float(raw)
            slots["budget"] = v
        # Month
        m = re.search(r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\b", text, re.I)
        if m:
            slots["month"] = m.group(1).capitalize()
        # Hotel
        m = re.search(r"hotel.*?(\d[\d,]*k?)", text, re.I)
        if m:
            raw = m.group(1).replace(",", "")
            v = float(raw[:-1]) * 1000 if raw.endswith("k") else float(raw)
            slots["hotel_cost"] = v
        # Flight
        m = re.search(r"flight.*?(\d[\d,]*k?)", text, re.I)
        if m:
            raw = m.group(1).replace(",", "")
            v = float(raw[:-1]) * 1000 if raw.endswith("k") else float(raw)
            slots["flight_cost"] = v
        return slots

    def get_state_text(self) -> str:
        return ", ".join(f"{k}={v}" for k, v in self.state.items())

