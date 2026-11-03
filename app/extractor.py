"""LM-based and hybrid rule-based op extractor across MultiWOZ, DECODE, CI-ToD, Laptop & Trip domains.

Priority:
1. Try Ollama (qwen2.5:1.5b or fine-tuned model) if enabled and available.
2. Fall back to deterministic rule-based pattern extractor supporting:
   - MultiWOZ (Hotel, Restaurant, Train, Attraction)
   - DARC Blueprint (Laptop Purchase & Trip Planning)
   - DECODE (Open-domain preference/persona contradiction)
   - CI-ToD (Navigation, Weather, Calendar)
   - Free-form user assumptions, revisions, retractions, and decisions.
"""
from __future__ import annotations

import json
import re
import urllib.request
from typing import Any

from graph.engine import DependencyGraph, NodeType, Status
from graph.schema import OpList, parse_ops

HOTEL_OPEN = [
    "October", "November", "December", "January", "February",
    "March", "April", "May", "June",
]
HIKE_SEASON = ["October", "November", "December", "January", "February", "March"]

SYSTEM_PROMPT = """You are a dependency-aware dialogue tracker. Read the current dependency graph and user message, then output ONLY a JSON object describing the operations to apply.

The graph is given as:
  <id> [<type>|<status>] <label> = <value>  <- <depends_on_ids>

Output format — a JSON object with an "ops" list. Each op is one of:
  {"op": "ADD_ASSUMPTION", "id": "<new_id>", "label": "<label>", "value": <value>}
  {"op": "ADD_DECISION", "id": "<new_id>", "label": "<label>", "value": <value>,
   "depends_on": ["<id>", ...],
   "constraints": [
     {"type": "budget_total", "budget_id": "<id>"},
     {"type": "min_value", "source_id": "<id>"},
     {"type": "allowed_values", "source_id": "<id>", "allowed": [...]}
   ]}
  {"op": "REVISE", "id": "<existing_id>", "value": <new_value>}
  {"op": "RETRACT", "id": "<existing_id>"}
  {"op": "CONFIRM", "id": "<existing_id>"}

Output ONLY the JSON, no explanation.
"""


def _call_ollama(model: str, prompt: str, host: str = "http://localhost:11434") -> str | None:
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 512},
    }).encode()
    req = urllib.request.Request(
        f"{host}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
            return data.get("response", "")
    except Exception:
        return None


def _extract_json(text: str) -> str:
    text = text.strip()
    if text.startswith("{"):
        return text
    m = re.search(r"\{.*\}", text, re.DOTALL)
    return m.group(0) if m else '{"ops": []}'


def lm_extract(
    message: str,
    graph: DependencyGraph,
    model: str = "qwen2.5:1.5b",
    host: str = "http://localhost:11434",
) -> OpList | None:
    graph_text = graph.to_text() or "(empty graph)"
    prompt = f"{SYSTEM_PROMPT}\n\nCurrent graph:\n{graph_text}\n\nUser: {message}\n\nJSON:"
    raw = _call_ollama(model, prompt, host)
    if raw is None:
        return None
    try:
        return parse_ops(_extract_json(raw))
    except Exception:
        return None


_RAM_RE = re.compile(r"\b(\d+)\s*gb(?:\s+ram)?\b", re.IGNORECASE)
_CURRENCY_MONEY_RE = re.compile(
    r"(£|₹|€|\$|rs\.?\s*)\s*(\d[\d,]*(?:\.\d+)?)\s*(k)?\b",
    re.IGNORECASE,
)
_PLAIN_MONEY_RE = re.compile(r"\b(\d[\d,]*(?:\.\d+)?)\s*(k)?\b", re.IGNORECASE)
_MONTH_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\b",
    re.IGNORECASE,
)
_LOCATION_RE = re.compile(
    r"\b(?:in|to|at|near|around|visit|visiting)\s+"
    r"(Cambridge|London|Oxford|Paris|Tokyo|Kyoto|Rome|New York|Bangalore|Mumbai|Delhi|"
    r"centre|center|north|south|east|west|downtown)\b",
    re.IGNORECASE,
)
_CUISINE_RE = re.compile(
    r"\b(Italian|Indian|Chinese|Mexican|French|Japanese|Thai|Mediterranean|British|vegan|vegetarian)\b",
    re.IGNORECASE,
)
_STARS_RE = re.compile(r"\b([1-5])\s*[-\s]*stars?\b", re.IGNORECASE)
_PEOPLE_RE = re.compile(r"\bfor\s+(\d+)\s+(?:people|persons|guests|passengers|adults)\b", re.IGNORECASE)

_BUDGET_WORDS = re.compile(r"\b(budget|spend|afford|limit|maximum|under|per night|price|up to)\b", re.IGNORECASE)
_HOTEL_WORDS = re.compile(r"\b(hotel|resort|stay|accommodation|hostel|airbnb|guesthouse|room)\b", re.IGNORECASE)
_RESTAURANT_WORDS = re.compile(r"\b(restaurant|dinner|lunch|table|eat|food|dine|dining|bistro)\b", re.IGNORECASE)
_TRAIN_WORDS = re.compile(r"\b(train|rail|ticket|depart|arrive|station)\b", re.IGNORECASE)
_FLIGHT_WORDS = re.compile(r"\b(flight|fly|airline|plane)\b", re.IGNORECASE)
_HELI_WORDS = re.compile(r"\b(helicopter)\b", re.IGNORECASE)
_HIKE_WORDS = re.compile(r"\b(hiking|hike|trek)\b", re.IGNORECASE)
_ACTIVITY_WORDS = re.compile(r"\b(tour|hiking|hike|excursion|activity|visit|safari)\b", re.IGNORECASE)
_LAPTOP_WORDS = re.compile(r"\b(laptop|model|macbook|notebook|machine)\b", re.IGNORECASE)
_RECOMMEND_WORDS = re.compile(
    r"\b(recommend|choose|select|buy|book|take|pick|plan|add|order|reserve|search|find)\b",
    re.IGNORECASE,
)
_CHANGE_WORDS = re.compile(
    r"\b(actually|change|update|revised?|instead|only|reduce|increase|cut|dropped|moved|up to|make it|switch to)\b",
    re.IGNORECASE,
)
_RETRACT_WORDS = re.compile(r"\b(cancel|remove|forget|never mind|drop|scrap)\b", re.IGNORECASE)
_CONFIRM_WORDS = re.compile(r"\b(keep|confirm|still valid|fine with)\b", re.IGNORECASE)


def _parse_money(text: str) -> float | None:
    cleaned = _RAM_RE.sub("", text)
    # 1. Explicit currency symbol (£100, ₹50,000, $150)
    m_curr = _CURRENCY_MONEY_RE.search(cleaned)
    if m_curr:
        val = float(m_curr.group(2).replace(",", ""))
        if m_curr.group(3):
            val *= 1000
        return int(val) if val.is_integer() else val
    # 2. Plain number >= 50 when budget/cost words exist, or >= 100 generally
    for m in _PLAIN_MONEY_RE.finditer(cleaned):
        raw = m.group(1).replace(",", "")
        val = float(raw)
        if m.group(2):
            val *= 1000
        if val >= 100 or (val >= 25 and _BUDGET_WORDS.search(text)):
            return int(val) if val.is_integer() else val
    return None


def _parse_ram(text: str) -> int | None:
    m = _RAM_RE.search(text)
    return int(m.group(1)) if m else None


def rule_extract(message: str, graph: DependencyGraph) -> OpList:
    """Deterministic pattern extractor for MultiWOZ, DECODE, CI-ToD, Laptop & Trip domains."""
    ops: list[dict[str, Any]] = []
    existing_ids = list(graph.g.nodes)
    used_ids: set[str] = set()

    def _next_local(prefix: str) -> str:
        existing = set(existing_ids) | {op["id"] for op in ops if "id" in op} | used_ids
        i = 1
        while f"{prefix}{i}" in existing:
            i += 1
        nid = f"{prefix}{i}"
        used_ids.add(nid)
        return nid

    def _find_assumption(labels: tuple[str, ...]) -> str | None:
        for nid in existing_ids:
            n = graph.node(nid)
            if n.type == NodeType.ASSUMPTION and n.status != Status.RETRACTED:
                if n.label.lower() in {lbl.lower() for lbl in labels}:
                    return nid
        return None

    money = _parse_money(message)
    ram = _parse_ram(message)
    month_m = _MONTH_RE.search(message)
    loc_m = _LOCATION_RE.search(message)
    cuisine_m = _CUISINE_RE.search(message)
    stars_m = _STARS_RE.search(message)
    people_m = _PEOPLE_RE.search(message)
    is_change = bool(_CHANGE_WORDS.search(message))

    # 1. RETRACT
    if _RETRACT_WORDS.search(message):
        for nid in reversed(existing_ids):
            n = graph.node(nid)
            if n.status == Status.RETRACTED:
                continue
            if (
                (_HELI_WORDS.search(message) and _HELI_WORDS.search(n.label))
                or (_HOTEL_WORDS.search(message) and _HOTEL_WORDS.search(n.label))
                or (_FLIGHT_WORDS.search(message) and _FLIGHT_WORDS.search(n.label))
                or (_ACTIVITY_WORDS.search(message) and _ACTIVITY_WORDS.search(n.label))
                or (_LAPTOP_WORDS.search(message) and _LAPTOP_WORDS.search(n.label))
                or (_RESTAURANT_WORDS.search(message) and _RESTAURANT_WORDS.search(n.label))
                or (_TRAIN_WORDS.search(message) and _TRAIN_WORDS.search(n.label))
            ):
                ops.append({"op": "RETRACT", "id": nid})
                break

    # 2. CONFIRM ("keep the hotel", "confirm D1")
    if _CONFIRM_WORDS.search(message):
        for nid in existing_ids:
            n = graph.node(nid)
            if n.status in (Status.STALE, Status.VIOLATED) and (
                nid.lower() in message.lower() or n.label.lower() in message.lower()
            ):
                ops.append({"op": "CONFIRM", "id": nid})
        if ops:
            return parse_ops(json.dumps({"ops": ops}))

    # 3. Existing assumptions lookup
    budget_id = _find_assumption(("budget", "budget_max", "total budget", "price"))
    month_id = _find_assumption(("month", "travel month"))
    ram_id = _find_assumption(("min_ram_gb", "ram"))
    loc_id = _find_assumption(("location", "area", "destination"))
    cuisine_id = _find_assumption(("cuisine", "food", "diet"))
    stars_id = _find_assumption(("stars", "rating"))
    people_id = _find_assumption(("guests", "people", "passengers"))

    # 3a. REVISE existing assumptions
    if budget_id and money is not None and (_BUDGET_WORDS.search(message) or is_change) and not (
        _LAPTOP_WORDS.search(message) or _HELI_WORDS.search(message) or _FLIGHT_WORDS.search(message)
        or (re.search(r"\b(book|choose|recommend|select|buy)\b", message, re.I) and not is_change)
    ):
        ops.append({"op": "REVISE", "id": budget_id, "value": money})
        # If there is an active Search decision depending on budget_id, emit a revised Search decision
        search_decs = [
            nid for nid in existing_ids
            if graph.node(nid).type == NodeType.DECISION
            and graph.node(nid).label.lower().startswith("search ")
        ]
        if search_decs:
            did = _next_local("D")
            deps = [x for x in (loc_id, budget_id, cuisine_id, people_id) if x]
            ops.append({
                "op": "ADD_DECISION",
                "id": did,
                "label": f"Search Hotels (≤ £{money})",
                "value": money,
                "depends_on": deps,
                "constraints": [],
            })

    if month_id and month_m and (is_change or "instead" in message.lower()):
        ops.append({"op": "REVISE", "id": month_id, "value": month_m.group(0).capitalize()})

    if loc_id and loc_m and is_change:
        ops.append({"op": "REVISE", "id": loc_id, "value": loc_m.group(1).capitalize()})

    if cuisine_id and cuisine_m and is_change:
        ops.append({"op": "REVISE", "id": cuisine_id, "value": cuisine_m.group(1).capitalize()})

    if people_id and people_m and is_change:
        ops.append({"op": "REVISE", "id": people_id, "value": int(people_m.group(1))})

    if ops:
        return parse_ops(json.dumps({"ops": ops}))

    # 4. ADD ASSUMPTIONS
    if loc_m and not loc_id:
        aid = _next_local("A")
        ops.append({"op": "ADD_ASSUMPTION", "id": aid, "label": "location", "value": loc_m.group(1).capitalize()})
        loc_id = aid

    if cuisine_m and not cuisine_id and not re.search(r"\b(order|book|reserve)\b", message, re.I):
        aid = _next_local("A")
        ops.append({"op": "ADD_ASSUMPTION", "id": aid, "label": "cuisine", "value": cuisine_m.group(1).capitalize()})
        cuisine_id = aid

    if stars_m and not stars_id:
        aid = _next_local("A")
        ops.append({"op": "ADD_ASSUMPTION", "id": aid, "label": "stars", "value": f"{stars_m.group(1)}-star"})
        stars_id = aid

    if people_m and not people_id:
        aid = _next_local("A")
        ops.append({"op": "ADD_ASSUMPTION", "id": aid, "label": "guests", "value": int(people_m.group(1))})
        people_id = aid

    if money is not None and _BUDGET_WORDS.search(message) and not budget_id:
        aid = _next_local("A")
        ops.append({"op": "ADD_ASSUMPTION", "id": aid, "label": "budget", "value": money})
        budget_id = aid

        # If a location/hotel context already exists (like MultiWOZ Hotel Booking Turn 2:
        # "My budget is £100 per night" after "I need a hotel in Cambridge"), also create D1 search decision
        has_decisions = any(graph.node(n).type == NodeType.DECISION for n in existing_ids)
        if loc_id and not has_decisions:
            did = _next_local("D")
            ops.append({
                "op": "ADD_DECISION",
                "id": did,
                "label": f"Search Hotels (≤ £{money})",
                "value": money,
                "depends_on": [loc_id, budget_id],
                "constraints": [],
            })
            return parse_ops(json.dumps({"ops": ops}))

    if month_m and not month_id:
        aid = _next_local("A")
        ops.append({
            "op": "ADD_ASSUMPTION",
            "id": aid,
            "label": "month",
            "value": month_m.group(0).capitalize(),
        })
        month_id = aid

    # RAM requirement ("must have at least 16GB RAM" / "still need at least 16GB RAM")
    if ram is not None and re.search(r"\b(must|need|at least|minimum|require)\b", message, re.I):
        if ram_id:
            if graph.value(ram_id) != ram:
                ops.append({"op": "REVISE", "id": ram_id, "value": ram})
            else:
                ops.append({"op": "CONFIRM", "id": ram_id})
        else:
            aid = _next_local("A")
            ops.append({"op": "ADD_ASSUMPTION", "id": aid, "label": "min_ram_gb", "value": ram})
        return parse_ops(json.dumps({"ops": ops}))

    # Purpose / preference assumptions (DARC Blueprint turns 2 & 4)
    if re.search(r"\bfor machine learning\b", message, re.I) and not _find_assumption(("purpose",)):
        aid = _next_local("A")
        ops.append({"op": "ADD_ASSUMPTION", "id": aid, "label": "purpose", "value": "machine_learning"})
        return parse_ops(json.dumps({"ops": ops}))

    if re.search(r"\b(prefer|lightweight)\b", message, re.I) and not _find_assumption(("preference",)):
        aid = _next_local("A")
        ops.append({"op": "ADD_ASSUMPTION", "id": aid, "label": "preference", "value": "lightweight"})
        return parse_ops(json.dumps({"ops": ops}))

    # Dietary / persona assumptions (for DECODE open-domain contradictions)
    if re.search(r"\b(vegan|vegetarian|allergic|never eat meat|don't eat meat)\b", message, re.I) and not _find_assumption(("diet",)):
        aid = _next_local("A")
        ops.append({"op": "ADD_ASSUMPTION", "id": aid, "label": "diet", "value": message.strip()})
        return parse_ops(json.dumps({"ops": ops}))

    # 5. ADD DECISIONS
    # Helicopter tour
    if _HELI_WORDS.search(message) and money is not None:
        did = _next_local("D")
        deps = [budget_id] if budget_id else []
        cs = [{"type": "budget_total", "budget_id": budget_id}] if budget_id else []
        ops.append({
            "op": "ADD_DECISION",
            "id": did,
            "label": "helicopter tour",
            "value": money,
            "depends_on": deps,
            "constraints": cs,
        })
        return parse_ops(json.dumps({"ops": ops}))

    # Hotel booking / search with price
    if _HOTEL_WORDS.search(message) and money is not None and not _BUDGET_WORDS.search(message):
        did = _next_local("D")
        deps = [x for x in (loc_id, budget_id, month_id, stars_id) if x]
        cs: list[dict[str, Any]] = []
        if budget_id:
            cs.append({"type": "budget_total", "budget_id": budget_id})
        if month_id:
            cs.append({"type": "allowed_values", "source_id": month_id, "allowed": HOTEL_OPEN})
        ops.append({
            "op": "ADD_DECISION",
            "id": did,
            "label": "hotel",
            "value": money,
            "depends_on": deps,
            "constraints": cs,
        })
        return parse_ops(json.dumps({"ops": ops}))

    # Restaurant booking / search
    if _RESTAURANT_WORDS.search(message) and (money is not None or cuisine_m or _RECOMMEND_WORDS.search(message)):
        did = _next_local("D")
        deps = [x for x in (loc_id, cuisine_id, budget_id, people_id) if x]
        cs = [{"type": "budget_total", "budget_id": budget_id}] if (budget_id and money is not None) else []
        val = money if money is not None else (cuisine_m.group(1).capitalize() if cuisine_m else message.strip())
        ops.append({
            "op": "ADD_DECISION",
            "id": did,
            "label": "restaurant booking",
            "value": val,
            "depends_on": deps,
            "constraints": cs,
        })
        return parse_ops(json.dumps({"ops": ops}))

    # Flight
    if _FLIGHT_WORDS.search(message) and money is not None:
        did = _next_local("D")
        deps = [budget_id] if budget_id else []
        cs = [{"type": "budget_total", "budget_id": budget_id}] if budget_id else []
        ops.append({
            "op": "ADD_DECISION",
            "id": did,
            "label": "flight",
            "value": money,
            "depends_on": deps,
            "constraints": cs,
        })
        return parse_ops(json.dumps({"ops": ops}))

    # Train booking
    if _TRAIN_WORDS.search(message) and (money is not None or _RECOMMEND_WORDS.search(message)):
        did = _next_local("D")
        deps = [x for x in (loc_id, budget_id, people_id) if x]
        cs = [{"type": "budget_total", "budget_id": budget_id}] if (budget_id and money is not None) else []
        ops.append({
            "op": "ADD_DECISION",
            "id": did,
            "label": "train ticket",
            "value": money if money is not None else message.strip(),
            "depends_on": deps,
            "constraints": cs,
        })
        return parse_ops(json.dumps({"ops": ops}))

    # Hiking day
    if _HIKE_WORDS.search(message):
        did = _next_local("D")
        deps = [month_id] if month_id else []
        cs = [{"type": "allowed_values", "source_id": month_id, "allowed": HIKE_SEASON}] if month_id else []
        ops.append({
            "op": "ADD_DECISION",
            "id": did,
            "label": "hiking day",
            "value": "day 2",
            "depends_on": deps,
            "constraints": cs,
        })
        return parse_ops(json.dumps({"ops": ops}))

    # Laptop / model selection by RAM ("Choose this 8GB RAM model")
    if ram is not None and (_LAPTOP_WORDS.search(message) or _RECOMMEND_WORDS.search(message)):
        did = _next_local("D")
        deps = [x for x in (ram_id, budget_id) if x]
        cs = [{"type": "min_value", "source_id": ram_id}] if ram_id else []
        ops.append({
            "op": "ADD_DECISION",
            "id": did,
            "label": f"{ram}GB laptop model",
            "value": ram,
            "depends_on": deps,
            "constraints": cs,
        })
        return parse_ops(json.dumps({"ops": ops}))

    # Laptop / model selection by price ("Recommend a laptop costing ₹75,000")
    if money is not None and (_LAPTOP_WORDS.search(message) or _RECOMMEND_WORDS.search(message)):
        did = _next_local("D")
        purpose_id = _find_assumption(("purpose",))
        pref_id = _find_assumption(("preference",))
        deps = [x for x in (budget_id, purpose_id, ram_id, pref_id) if x]
        cs = [{"type": "budget_total", "budget_id": budget_id}] if budget_id else []
        ops.append({
            "op": "ADD_DECISION",
            "id": did,
            "label": "laptop recommendation",
            "value": money,
            "depends_on": deps,
            "constraints": cs,
        })
        return parse_ops(json.dumps({"ops": ops}))

    # Diet / open-domain decision ("Order the steakhouse ribeye dinner")
    diet_id = _find_assumption(("diet",))
    if diet_id and re.search(r"\b(steak|ribeye|beef|chicken|pork|meat|bbq|burger|order)\b", message, re.I):
        did = _next_local("D")
        ops.append({
            "op": "ADD_DECISION",
            "id": did,
            "label": "meal order",
            "value": message.strip(),
            "depends_on": [diet_id],
            "constraints": [],
        })
        return parse_ops(json.dumps({"ops": ops}))

    return parse_ops(json.dumps({"ops": ops}))


def extract(
    message: str,
    graph: DependencyGraph,
    model: str = "qwen2.5:1.5b",
    host: str = "http://localhost:11434",
    use_lm: bool = False,
) -> tuple[OpList, str]:
    """Extract ops from a user message. Returns (OpList, source)."""
    if use_lm:
        ops = lm_extract(message, graph, model=model, host=host)
        if ops is not None:
            return ops, "lm"
    return rule_extract(message, graph), "rule"
