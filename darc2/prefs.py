"""Preference State: what the user likes, dislikes, prefers, avoids or prioritises.

A first-class state beside the fact/assumption/constraint/decision graph (see the Preference State
Specification). The rules this module enforces:

* A preference is never a fact and never a hard constraint. It never enters constraint arithmetic and
  never makes a decision VIOLATED. It only guides ranking and replies.
* Scope matters. "I prefer Python" and "for this project I want Java" coexist: the second is scoped,
  not a contradiction.
* Explicit and inferred preferences are kept apart; inferred ones carry a confidence below 1.
* A change is recorded as history (the old record becomes "historical"), never silently overwritten.
* Materially incompatible, unscoped statements with no change cue are not guessed at: both are kept,
  the new one is "unresolved", and the user is asked.
* A trade-off (declared by the model) is shown as a trade-off, not as a logical contradiction.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Optional

from .types import norm, same_value

PRIORITY = {"low": 1, "medium": 2, "high": 3}


@dataclass
class Preference:
    id: str
    entity: str                  # what the preference is about: "programming language", "editor", "explanations"
    attribute: str               # "preferred_language", "weight", "style" ... ("preference" when unknown)
    value: str
    polarity: str = "positive"   # positive | negative
    ptype: str = "explicit"      # explicit | inferred
    priority: str = "medium"     # low | medium | high
    condition: Optional[str] = None      # scope: "for this project", "when travelling"
    confidence: float = 1.0
    source: str = "user_message"
    status: str = "active"       # active | historical | unresolved
    created_at: str = ""
    updated_at: str = ""
    created_turn: int = 0
    evidence: str = ""
    tradeoff_with: list = field(default_factory=list)
    mismatch: list = field(default_factory=list)     # items that may not fit this preference (soft, never a violation)
    history: list = field(default_factory=list)   # [{turn, op, value, polarity, note, at}]

    def label(self) -> str:
        sign = "+" if self.polarity == "positive" else "−"
        cond = f"  ({self.condition})" if self.condition else ""
        return f"{sign} {self.value}{cond}"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


_TOK = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "to", "for", "and", "or", "i", "my", "me", "is", "are", "it", "in", "on", "with",
         "that", "this", "be", "have", "want", "like", "what", "which", "should", "would", "can", "do", "does",
         "user", "preference", "preferred"}


def tokens(text: str) -> set[str]:
    out = set()
    for w in _TOK.findall((text or "").lower()):
        if w in _STOP or len(w) < 3:
            continue
        out.add(w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w)
    return out


class PreferenceStore:
    def __init__(self) -> None:
        self.items: dict[str, Preference] = {}
        self._n = 0
        self.log: list[dict] = []

    # ------------------------------------------------------------ basics
    def _new_id(self) -> str:
        self._n += 1
        return f"P{self._n}"

    def active(self) -> list[Preference]:
        return [p for p in self.items.values() if p.status in ("active", "unresolved")]

    def _same_slot(self, entity: str, attribute: str) -> list[Preference]:
        e, a = norm(entity), norm(attribute)
        return [p for p in self.items.values() if norm(p.entity) == e and norm(p.attribute) == a
                and p.status in ("active", "unresolved")]

    def _rec(self, p: Preference, turn: int, op: str, note: str = "") -> None:
        p.history.append({"turn": turn, "op": op, "value": p.value, "polarity": p.polarity,
                          "priority": p.priority, "note": note, "at": _now()})
        p.updated_at = _now()
        self.log.append({"turn": turn, "op": op, "id": p.id, "label": p.label(), "note": note})

    # ------------------------------------------------------------ the update rule (spec section 6)
    def apply(self, *, entity: str, attribute: str, value: str, polarity: str, ptype: str, priority: str,
              condition: Optional[str], confidence: float, evidence: str, turn: int, change_cue: bool,
              tradeoff_with: list, source: str = "user_message", strong_change: bool = False) -> dict:
        """Classify the statement and update state. Returns {"outcome", "pref", "ask", "before"}."""
        entity = entity or "user"
        attribute = attribute or "preference"
        polarity = polarity if polarity in ("positive", "negative") else "positive"
        ptype = ptype if ptype in ("explicit", "inferred") else "explicit"
        priority = priority if priority in PRIORITY else "medium"
        if ptype == "inferred":
            confidence = min(confidence, 0.7)          # an inference is never as firm as a statement

        peers = self._same_slot(entity, attribute)
        same_scope = [p for p in peers if norm(p.condition) == norm(condition)]
        same_val = [p for p in same_scope if same_value(p.value, value)]

        # 1. duplicate / reinforcement
        for p in same_val:
            if p.polarity == polarity:
                before = p.label()
                if ptype == "explicit" and p.ptype == "inferred":
                    p.ptype, p.confidence = "explicit", confidence       # the user confirmed what was only inferred
                    self._rec(p, turn, "PREFER_CONFIRM", "inferred preference confirmed explicitly")
                else:
                    p.confidence = min(1.0, max(p.confidence, confidence) + (0.1 if p.ptype == "inferred" else 0.0))
                    if PRIORITY[priority] > PRIORITY[p.priority]:
                        p.priority = priority
                    self._rec(p, turn, "PREFER_DUP", "restated; no change")
                return {"outcome": "duplicate", "pref": p, "ask": None, "before": before}

        pref = Preference(id="", entity=entity, attribute=attribute, value=str(value), polarity=polarity,
                          ptype=ptype, priority=priority, condition=condition, confidence=float(confidence),
                          source=source, created_at=_now(), updated_at=_now(), created_turn=turn,
                          evidence=evidence, tradeoff_with=list(tradeoff_with or []))

        # 2. same value, opposite polarity, same scope: a flip
        flips = [p for p in same_val if p.polarity != polarity]
        if flips:
            old = flips[0]
            if change_cue or ptype == "explicit" and condition is None and old.ptype == "inferred":
                return self._supersede(old, pref, turn, "polarity changed")
            return self._unresolved(old, pref, turn,
                                    f"Earlier you said {old.label()}; now the opposite. Has your preference changed, "
                                    "or does the new one apply only in some situation?")

        # 3. different value in the same slot and scope
        # (when the topic is unknown, the generic slot is shared by unrelated preferences, so only an explicit
        # replacement cue such as "instead" or "no longer" may supersede)
        if same_scope and change_cue and polarity == "positive" and (norm(attribute) != "preference" or strong_change):
            return self._supersede(same_scope[0], pref, turn, "preference changed")

        # 4. scoped preference beside an unscoped one: legitimate coexistence, not a contradiction (spec section 7)
        pref.id = self._new_id()
        self.items[pref.id] = pref
        if condition and peers:
            self._rec(pref, turn, "PREFER_SCOPED", f"applies only {condition}; coexists with {', '.join(p.id for p in peers)}")
            return {"outcome": "scoped", "pref": pref, "ask": None, "before": ""}
        self._rec(pref, turn, "PREFER", "new preference" if not peers else "compatible with existing preference")
        return {"outcome": "new" if not peers else "compatible", "pref": pref, "ask": None, "before": ""}

    def _supersede(self, old: Preference, pref: Preference, turn: int, why: str) -> dict:
        before = old.label()
        old.status = "historical"
        self._rec(old, turn, "PREFER_SUPERSEDED", why)
        pref.id = self._new_id()
        self.items[pref.id] = pref
        self._rec(pref, turn, "PREFER_CHANGE", f"{why}: replaces {old.id} ({before})")
        return {"outcome": "changed", "pref": pref, "ask": None, "before": before}

    def _unresolved(self, old: Preference, pref: Preference, turn: int, question: str) -> dict:
        pref.id = self._new_id()
        pref.status = "unresolved"
        self.items[pref.id] = pref
        self._rec(pref, turn, "PREFER_CONFLICT", f"conflicts with {old.id}; asked the user")
        return {"outcome": "conflict", "pref": pref, "ask": question, "before": old.label(), "other": old.id}

    # ------------------------------------------------------------ resolving an open conflict
    def resolve(self, keep_id: str, turn: int) -> Optional[Preference]:
        keep = self.items.get(keep_id)
        if not keep or keep.status != "unresolved":
            return None
        keep.status = "active"
        for p in self._same_slot(keep.entity, keep.attribute):
            if p.id != keep.id and norm(p.condition) == norm(keep.condition) and same_value(p.value, keep.value):
                p.status = "historical"
                self._rec(p, turn, "PREFER_SUPERSEDED", f"conflict resolved in favour of {keep.id}")
        self._rec(keep, turn, "PREFER_RESOLVE", "conflict resolved by the user")
        return keep

    # ------------------------------------------------------------ retrieval (PS-09)
    def relevant(self, text: str, k: int = 6) -> list[tuple[Preference, float, str]]:
        """Preferences worth showing to the response model for this message. Lexical on purpose:
        deterministic and inspectable. A scoped preference is only returned when its condition is in play."""
        q = tokens(text)
        scored = []
        for p in self.active():
            body = tokens(f"{p.entity} {p.attribute.replace('_', ' ')} {p.value}")
            cond = tokens(p.condition or "")
            overlap = q & body
            score = float(len(overlap))
            why = f"shares {', '.join(sorted(overlap))}" if overlap else ""
            if p.condition and not (q & cond):
                if not overlap:
                    continue
                score -= 0.5                       # scoped and only loosely on topic
            if p.condition and (q & cond):
                score += 1.0
                why = (why + "; " if why else "") + f"condition '{p.condition}' is in play"
            score += 0.2 * PRIORITY[p.priority] * (1 if score > 0 else 0)
            if score > 0:
                scored.append((p, score, why))
        scored.sort(key=lambda x: -x[1])
        return scored[:k]

    # ------------------------------------------------------------ views
    def text(self, items: Optional[list[Preference]] = None) -> str:
        items = self.active() if items is None else items
        if not items:
            return ""
        out = []
        for p in items:
            bits = [p.ptype, p.priority]
            if p.ptype == "inferred":
                bits.append(f"confidence {p.confidence:.2f}")
            if p.status == "unresolved":
                bits.append("UNRESOLVED")
            out.append(f"- [{p.id}] {p.entity}: {p.label()}  <{', '.join(bits)}>")
        return "\n".join(out)

    def to_list(self) -> list[dict]:
        return [dict(id=p.id, entity=p.entity, attribute=p.attribute, value=p.value, polarity=p.polarity,
                     preference_type=p.ptype, priority=p.priority, condition=p.condition,
                     confidence=round(p.confidence, 2), source=p.source, status=p.status,
                     created_at=p.created_at, updated_at=p.updated_at, created_turn=p.created_turn,
                     evidence=p.evidence, tradeoff_with=p.tradeoff_with, mismatch=p.mismatch, history=p.history)
                for p in self.items.values()]
