"""MultiWOZ 2.4 loading, gold belief states, value canonicalisation (shared by ALL arms)."""
from __future__ import annotations

import difflib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
MWZ_DIR = ROOT / "data" / "external" / "MultiWOZ2.4" / "data" / "MULTIWOZ2.4"
DOMAINS = ["hotel", "restaurant", "attraction", "train", "taxi"]
EMPTY = {"", "not mentioned", "none", "?"}
CATEGORICAL_SUFFIX = ("area", "pricerange", "parking", "internet", "type", "stars", "day",
                      "book people", "book stay", "book day")

_onto: dict | None = None


def ontology() -> dict[str, list[str]]:
    global _onto
    if _onto is None:
        raw = json.loads((MWZ_DIR / "ontology.json").read_text(encoding="utf-8"))
        _onto = {k: [v.lower() for v in vals] for k, vals in raw.items() if k.split("-")[0] in DOMAINS}
    return _onto


def slot_names() -> list[str]:
    return sorted(ontology())


def slot_hints() -> str:
    lines = []
    for s, vals in sorted(ontology().items()):
        if len(vals) <= 12:
            lines.append(f"- {s}: one of {sorted(set(vals) | {'dontcare'})}")
        else:
            lines.append(f"- {s}: free text")
    return "\n".join(lines)


def _is_categorical(slot: str) -> bool:
    return slot.split("-", 1)[1] in CATEGORICAL_SUFFIX and len(ontology().get(slot, [])) <= 40


_WORD2NUM = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
             "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
_DONTCARE = {"dont care", "don't care", "any", "doesnt matter", "dontcare", "no preference"}


def normalize_value(slot: str, value) -> str:
    v = str(value).strip().lower()
    v = re.sub(r"\s+", " ", v)
    if v in _DONTCARE:
        return "dontcare"
    if slot in ontology() and slot.split("-", 1)[1] in ("book people", "book stay", "stars"):
        v = _WORD2NUM.get(v, v)
    if slot.endswith(("leaveat", "arriveby", "book time")) or slot.lower().endswith(("leaveat", "arriveby")):
        m = re.fullmatch(r"(\d{1,2})[:.]?(\d{2})\s*(am|pm)?", v)
        if m:
            h, mi, ap = int(m.group(1)), m.group(2), m.group(3)
            if ap == "pm" and h < 12:
                h += 12
            if ap == "am" and h == 12:
                h = 0
            v = f"{h:02d}:{mi}"
    if slot in ontology() and _is_categorical(slot):
        vals = ontology()[slot]
        if v not in vals and v != "dontcare":
            m = difflib.get_close_matches(v, vals, n=1, cutoff=0.8)
            if m:
                v = m[0]
    return v


def gold_states(dialog: dict) -> list[dict[str, set[str]]]:
    """Cumulative gold state after each user turn; values are sets of acceptable alternatives."""
    states = []
    for i in range(1, len(dialog["log"]), 2):
        meta = dialog["log"][i].get("metadata") or {}
        st: dict[str, set[str]] = {}
        for dom in DOMAINS:
            if dom not in meta:
                continue
            groups = [("semi", meta[dom].get("semi", {})), ("book", meta[dom].get("book", {}))]
            for kind, slots in groups:
                for s, val in slots.items():
                    if s == "booked" or not isinstance(val, str):
                        continue
                    v = val.strip().lower()
                    if v in EMPTY:
                        continue
                    name = f"{dom}-book {s}" if kind == "book" else f"{dom}-{s}"
                    if name not in ontology():
                        continue
                    alts = {normalize_value(name, a) for a in re.split(r"[|<>]", v) if a.strip()}
                    st[name] = alts
        states.append(st)
    return states


def utterances(dialog: dict) -> tuple[list[str], list[str]]:
    users = [dialog["log"][i]["text"] for i in range(0, len(dialog["log"]), 2)]
    systems = [dialog["log"][i]["text"] for i in range(1, len(dialog["log"]), 2)]
    return users, systems


def load_dialogs(split: str, n: int, seed: int = 0) -> list[dict]:
    data = json.loads((MWZ_DIR / "data.json").read_text(encoding="utf-8"))
    test = set((MWZ_DIR / "testListFile.json").read_text().split())
    val = set((MWZ_DIR / "valListFile.json").read_text().split())
    pick = {"test": test, "val": val}[split]
    keys = sorted(k for k in data if k in pick)
    random.Random(seed).shuffle(keys)
    out = []
    for k in keys:
        d = data[k]
        if len(d["log"]) % 2 != 0 or not any(dom in (d["log"][1].get("metadata") or {}) for dom in DOMAINS):
            continue
        d = dict(d)
        d["id"] = k
        if gold_states(d) and any(gold_states(d)):
            out.append(d)
        if len(out) >= n:
            break
    return out
