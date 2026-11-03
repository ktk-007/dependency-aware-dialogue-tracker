"""Three trackers over the SAME Qwen LM + shared post-processing:
  A  FullHistory : LM reads whole dialogue, outputs full state            (standard LM-DST)
  B  StateCarry  : LM gets previous state + current turn, outputs full state (stateful prompting control)
  C  DARC        : LM proposes per-turn updates; the DARC layer (dependency graph + evidence gating
                   + revision/contradiction handling + history) owns the state.
DARC itself is schema-free (any slot/value); the closed MultiWOZ schema only comes from the prompt."""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field

from darc.lm import QwenLM, parse_json
from darc.slots import normalize_value, ontology, slot_hints, utterances
from graph.engine import DependencyGraph, Status

SYSTEM = ("You are a precise dialogue state tracker for a Cambridge city assistant covering hotel, restaurant, "
          "attraction, train and taxi. Reply with JSON only.\nSlots you may use:\n" + slot_hints() +
          "\nUse 'dontcare' when the user says they have no preference. Never invent values the user did not say.")

EX_FULL = """Example
User: I'd like a cheap hotel in the north with free parking.
System: I found 2 options. Any other preferences?
User: Actually make it moderately priced, and book it for 3 people.
State: {"hotel-pricerange": "moderate", "hotel-area": "north", "hotel-parking": "yes", "hotel-book people": "3"}
"""
EX_STATE = """Example
Previous state: {"hotel-pricerange": "cheap", "hotel-area": "north", "hotel-parking": "yes"}
System: I found 2 options. Any other preferences?
User: Actually make it moderately priced, and book it for 3 people.
New state: {"hotel-pricerange": "moderate", "hotel-area": "north", "hotel-parking": "yes", "hotel-book people": "3"}
"""
EX_OPS = """Example
Previous state: {"hotel-pricerange": "cheap", "hotel-area": "north", "hotel-parking": "yes"}
System: I found 2 options. Any other preferences?
User: Actually make it moderately priced, and book it for 3 people.
Updates: {"set": {"hotel-pricerange": "moderate", "hotel-book people": "3"}, "remove": []}
Example
Previous state: {"restaurant-food": "thai", "restaurant-area": "centre"}
System: Shall I book Bangkok City?
User: Forget the area, anywhere is fine. And never mind Thai, I want Italian.
Updates: {"set": {"restaurant-area": "dontcare", "restaurant-food": "italian"}, "remove": []}
"""


def _clean(pred: dict) -> dict[str, str]:
    out = {}
    onto = ontology()
    for s, v in pred.items():
        if s not in onto or isinstance(v, (dict, list)) or v is None:
            continue
        nv = normalize_value(s, v)
        if nv and nv not in ("none", "not mentioned", "null", ""):
            out[s] = nv
    return out


def _p_full(users, systems, k):
    hist = []
    for i in range(k + 1):
        hist.append(f"User: {users[i]}")
        if i < k:
            hist.append(f"System: {systems[i]}")
    return (EX_FULL + "\nNow the real dialogue.\n" + "\n".join(hist) +
            "\nOutput the complete current belief state as JSON (slot -> value), only slots the user specified.\nState:")


def _p_state(prev, last_sys, user, ops: bool):
    head = EX_OPS if ops else EX_STATE
    tail = ("Output JSON with 'set' (slots newly specified or changed in THIS user turn) and 'remove' "
            "(slots the user withdrew). Do not repeat unchanged slots.\nUpdates:" if ops else
            "Output the complete updated state as JSON.\nNew state:")
    return (head + "\nNow the real turn.\nPrevious state: " + json.dumps(prev) +
            f"\nSystem: {last_sys}\nUser: {user}\n" + tail)


# ───────────────────────── DARC layer ─────────────────────────
_NUM = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
        "eight": "8", "nine": "9", "ten": "10"}
_DC_CUE = re.compile(r"(don'?t care|do not care|any\b|anything|anywhere|no preference|doesn'?t matter|"
                     r"does not matter|not (?:too )?(?:picky|fussy)|whatever|either)", re.I)
_RM_CUE = re.compile(r"(never ?mind|forget|cancel|no longer|don'?t need|do not need|scrap|drop|without)", re.I)
_STOP = {"the", "a", "an", "of", "in", "at", "to", "and", "for", "on", "is", "it"}


def _tokens(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9']+|\d{1,2}:\d{2}", text.lower())
    return [_NUM.get(t, t) for t in toks]


def grounded(slot: str, value: str, *texts: str) -> bool:
    """Evidence check: is the proposed value actually supported by the given utterance(s)?"""
    text = " ".join(texts).lower()
    toks = _tokens(text)
    if value == "dontcare":
        return bool(_DC_CUE.search(text))
    if value in ("yes", "no", "free") and slot.split("-", 1)[1] in ("parking", "internet"):
        kw = {"parking": ("park",), "internet": ("wifi", "wi-fi", "internet")}[slot.split("-", 1)[1]]
        return any(k in text for k in kw)
    if re.fullmatch(r"\d{2}:\d{2}", value):
        h, m = int(value[:2]), value[3:]
        nums = set(re.findall(r"\d+", text))
        hs = {str(h), f"{h:02d}", str(h % 12 or 12), f"{h % 12 or 12:02d}"}
        return any(x in nums for x in hs) and (m == "00" or m in nums or f"{m}" in text)
    if value in text:
        return True
    vt = [t for t in _tokens(value) if t not in _STOP]
    if not vt:
        return False
    pool = set(toks)
    for t in vt:
        if t in pool:
            continue
        if not difflib.get_close_matches(t, list(pool), n=1, cutoff=0.82):
            return False
    return True


@dataclass
class DarcMemory:
    """Dependency-graph-backed belief state. Each slot value is an assumption node with history."""
    gate: bool = True
    g: DependencyGraph = field(default_factory=DependencyGraph)
    cur: dict[str, str] = field(default_factory=dict)      # slot -> node id
    n: int = 0
    log: list[tuple[str, str, str]] = field(default_factory=list)  # (event, slot, detail)

    def state(self) -> dict[str, str]:
        return {s: str(self.g.value(nid)) for s, nid in self.cur.items()}

    def _new(self, slot, value):
        self.n += 1
        nid = f"A{self.n}"
        self.g.add_assumption(nid, slot, value)
        self.cur[slot] = nid

    def apply(self, updates: dict, removed: list, user: str, last_sys: str) -> None:
        for slot in removed:
            if slot in self.cur and (not self.gate or _RM_CUE.search(user)):
                self.g.retract(self.cur.pop(slot))
                self.log.append(("retract", slot, ""))
        for slot, raw in _clean(updates).items() if isinstance(updates, dict) else []:
            if slot not in self.cur:
                if not self.gate or grounded(slot, raw, user, last_sys):
                    self._new(slot, raw)
                    self.log.append(("add", slot, raw))
                else:
                    self.log.append(("reject_unsupported", slot, raw))
            elif str(self.g.value(self.cur[slot])) == raw:
                self.g.confirm(self.cur[slot])
            else:
                # revision vs. contradiction: only evidence in the CURRENT user turn may overwrite a belief
                if not self.gate or grounded(slot, raw, user):
                    self.g.revise(self.cur[slot], raw)
                    self.log.append(("revise", slot, raw))
                else:
                    self.log.append(("reject_contradiction", slot, raw))


# ───────────────────────── arms ─────────────────────────
def run_full(lm: QwenLM, dialogs: list[dict]):
    prompts, owners = [], []
    for di, d in enumerate(dialogs):
        users, systems = utterances(d)
        for k in range(len(systems)):
            prompts.append(_p_full(users, systems, k))
            owners.append((di, k))
    outs = lm.generate(SYSTEM, prompts)
    preds = [[{} for _ in utterances(d)[1]] for d in dialogs]
    for (di, k), o in zip(owners, outs):
        preds[di][k] = _clean(parse_json(o))
    return preds


def run_carry(lm: QwenLM, dialogs: list[dict]):
    preds = [[] for _ in dialogs]
    prev = [{} for _ in dialogs]
    for t in range(max(len(utterances(d)[1]) for d in dialogs)):
        idx = [i for i, d in enumerate(dialogs) if t < len(utterances(d)[1])]
        prompts = []
        for i in idx:
            users, systems = utterances(dialogs[i])
            prompts.append(_p_state(prev[i], systems[t - 1] if t else "", users[t], ops=False))
        for i, o in zip(idx, lm.generate(SYSTEM, prompts)):
            prev[i] = _clean(parse_json(o))
            preds[i].append(dict(prev[i]))
    return preds


def run_darc(lm: QwenLM, dialogs: list[dict], gate: bool = True, return_mem: bool = False):
    mems = [DarcMemory(gate=gate) for _ in dialogs]
    preds = [[] for _ in dialogs]
    for t in range(max(len(utterances(d)[1]) for d in dialogs)):
        idx = [i for i, d in enumerate(dialogs) if t < len(utterances(d)[1])]
        prompts = []
        for i in idx:
            users, systems = utterances(dialogs[i])
            prompts.append(_p_state(mems[i].state(), systems[t - 1] if t else "", users[t], ops=True))
        for i, o in zip(idx, lm.generate(SYSTEM, prompts)):
            users, systems = utterances(dialogs[i])
            obj = parse_json(o)
            mems[i].apply(obj.get("set", {}), obj.get("remove", []) if isinstance(obj.get("remove"), list) else [],
                          users[t], systems[t - 1] if t else "")
            preds[i].append(mems[i].state())
    return (preds, mems) if return_mem else preds

