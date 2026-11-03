"""Hybrid Qwen LM + rich multi-attribute extractor across Laptop, MultiWOZ, DECODE, CI-ToD & Trip domains.

Tracks every attribute the user states (brand, model, processor/CPU, GPU, RAM, storage, screen size,
OS, color, budget, purpose, preference, location, cuisine, stars, parking, internet, guests, month, diet)
as assumption nodes in the dependency graph, and links decisions to all relevant assumptions with
symbolic + neural verification constraints.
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

_RAM_RE = re.compile(r"\b(\d+)\s*gb\s+ram\b|\bram\s*(?:of|:|=)?\s*(\d+)\s*gb\b", re.IGNORECASE)
_STORAGE_RE = re.compile(r"\b(\d+)\s*(gb|tb)\s*(?:ssd|nvme|hdd|storage)\b", re.IGNORECASE)
_GENERIC_GB_RE = re.compile(r"\b(\d+)\s*gb\b", re.IGNORECASE)
_SCREEN_RE = re.compile(r"\b(1[3-7](?:\.\d)?)\s*(?:-|\s)?(?:inch|in\b|\")", re.IGNORECASE)

_BRAND_RE = re.compile(
    r"\b(Dell|HP|Lenovo|ASUS|Acer|Apple|MSI|Samsung|Microsoft|Razer|LG)\b",
    re.IGNORECASE,
)
_MODEL_RE = re.compile(
    r"\b("
    r"(?:Dell\s+)?(?:Inspiron|XPS|Alienware|Latitude|Vostro)(?:\s+\d{1,4})?|"
    r"(?:HP\s+)?(?:Pavilion|Envy|Omen|Spectre|Victus|EliteBook)(?:\s+\d{1,4})?|"
    r"(?:Lenovo\s+)?(?:ThinkPad|IdeaPad|Legion|Yoga|LOQ)(?:\s+(?:X1|T\d+|E\d+|\d{1,4}|Pro|Slim))?|"
    r"(?:ASUS\s+)?(?:Vivobook|Zenbook|ROG(?:\s+Zephyrus|\s+Strix)?|TUF(?:\s+Gaming)?)(?:\s+(?:G\d+|M\d+|F\d+|\d{1,4}))?|"
    r"(?:Acer\s+)?(?:Swift|Aspire|Predator|Nitro)(?:\s+\d{1,4})?|"
    r"(?:Apple\s+)?MacBook\s+(?:Air|Pro)(?:\s+M[1-4](?:\s+Pro|\s+Max)?)?|"
    r"(?:MSI\s+)?(?:Katana|Stealth|Prestige|Cyborg)(?:\s+\d{1,4})?|"
    r"Surface\s+(?:Laptop|Pro)(?:\s+\d{1,2})?|"
    r"Galaxy\s+Book(?:\s*\d(?:\s*Pro)?)?|"
    r"LG\s+Gram(?:\s+\d{1,2})?"
    r")\b",
    re.IGNORECASE,
)
_MODEL_BRAND_MAP = {
    "inspiron": "Dell", "xps": "Dell", "alienware": "Dell", "latitude": "Dell", "vostro": "Dell",
    "pavilion": "HP", "envy": "HP", "omen": "HP", "spectre": "HP", "victus": "HP", "elitebook": "HP",
    "thinkpad": "Lenovo", "ideapad": "Lenovo", "legion": "Lenovo", "yoga": "Lenovo", "loq": "Lenovo",
    "vivobook": "ASUS", "zenbook": "ASUS", "rog": "ASUS", "zephyrus": "ASUS", "tuf": "ASUS",
    "swift": "Acer", "aspire": "Acer", "predator": "Acer", "nitro": "Acer",
    "macbook": "Apple",
    "katana": "MSI", "stealth": "MSI", "prestige": "MSI", "cyborg": "MSI",
    "surface": "Microsoft", "galaxy": "Samsung", "gram": "LG",
}

_CPU_RE = re.compile(
    r"\b(Intel\s+Core\s+i[3579]|Core\s+i[3579]|i[3579](?:-\d{4,5}[A-Z]*)?|"
    r"Core\s+Ultra\s+[579]|AMD\s+Ryzen\s+[3579]|Ryzen\s+[3579](?:\s+\d{4}[A-Z]*)?|"
    r"Apple\s+M[1-4](?:\s+Pro|\s+Max)?|\bM[1-4]\s+(?:Pro|Max|chip))\b",
    re.IGNORECASE,
)
_GPU_RE = re.compile(
    r"\b(RTX\s*\d{4}(?:\s*Ti)?|GTX\s*\d{4}|Radeon\s+RX\s*\d{4}|integrated\s+graphics|dedicated\s+gpu)\b",
    re.IGNORECASE,
)
_OS_RE = re.compile(r"\b(Windows(?:\s*11|\s*10)?|macOS|Linux|Ubuntu|ChromeOS)\b", re.IGNORECASE)
_COLOR_RE = re.compile(r"\b(silver|black|space\s+gr[ae]y|gr[ae]y|blue|white|gold|midnight|starlight)\b", re.IGNORECASE)
_PURPOSE_RE = re.compile(
    r"\bfor\s+(machine\s+learning|gaming|coding|programming|video\s+editing|office\s+work|college|students?|design|data\s+science)\b",
    re.IGNORECASE,
)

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
_PARKING_RE = re.compile(r"\b(free\s+parking|parking)\b", re.IGNORECASE)
_WIFI_RE = re.compile(r"\b(free\s+wifi|free\s+wi-fi|wifi|wi-fi|internet)\b", re.IGNORECASE)

_BUDGET_WORDS = re.compile(r"\b(budget|spend|afford|limit|maximum|under|per night|price|up to|below)\b", re.IGNORECASE)
_HOTEL_WORDS = re.compile(r"\b(hotel|resort|stay|accommodation|hostel|airbnb|guesthouse|room)\b", re.IGNORECASE)
_RESTAURANT_WORDS = re.compile(r"\b(restaurant|dinner|lunch|table|eat|food|dine|dining|bistro)\b", re.IGNORECASE)
_TRAIN_WORDS = re.compile(r"\b(train|rail|ticket|depart|arrive|station)\b", re.IGNORECASE)
_FLIGHT_WORDS = re.compile(r"\b(flight|fly|airline|plane)\b", re.IGNORECASE)
_HELI_WORDS = re.compile(r"\b(helicopter)\b", re.IGNORECASE)
_HIKE_WORDS = re.compile(r"\b(hiking|hike|trek)\b", re.IGNORECASE)
_ACTIVITY_WORDS = re.compile(r"\b(tour|hiking|hike|excursion|activity|visit|safari)\b", re.IGNORECASE)
_LAPTOP_WORDS = re.compile(r"\b(laptop|model|macbook|notebook|machine|pc|computer)\b", re.IGNORECASE)
_DECISION_WORDS = re.compile(
    r"\b(recommend|choose|select|buy|book|take|pick|plan|add|order|reserve|go\s+with|get\s+the|decide\s+on|settle\s+on)\b",
    re.IGNORECASE,
)
_CHANGE_WORDS = re.compile(
    r"\b(actually|change|update|revised?|instead|only|reduce|increase|cut|dropped|moved|up to|make it|switch(?:\s+to)?|rather|prefer\s+.*\s+instead)\b",
    re.IGNORECASE,
)
_RETRACT_WORDS = re.compile(r"\b(cancel|remove|forget|never mind|drop|scrap)\b", re.IGNORECASE)
_CONFIRM_WORDS = re.compile(r"\b(keep|confirm|still valid|fine with|still need)\b", re.IGNORECASE)


def _parse_ram(text: str) -> int | None:
    m = _RAM_RE.search(text)
    if m:
        return int(m.group(1) or m.group(2))
    # Fallback: "8GB laptop model" or "16GB" when not followed by SSD/storage
    cleaned = _STORAGE_RE.sub("", text)
    m2 = _GENERIC_GB_RE.search(cleaned)
    return int(m2.group(1)) if m2 else None


def _parse_storage(text: str) -> str | None:
    m = _STORAGE_RE.search(text)
    if not m:
        return None
    return f"{m.group(1)}{m.group(2).upper()} SSD"


def _parse_money(text: str) -> float | None:
    cleaned = _STORAGE_RE.sub("", _RAM_RE.sub("", _GENERIC_GB_RE.sub("", text)))
    cleaned = _MODEL_RE.sub("", _CPU_RE.sub("", _GPU_RE.sub("", cleaned)))
    m_curr = _CURRENCY_MONEY_RE.search(cleaned)
    if m_curr:
        val = float(m_curr.group(2).replace(",", ""))
        if m_curr.group(3):
            val *= 1000
        return int(val) if val.is_integer() else val
    for m in _PLAIN_MONEY_RE.finditer(cleaned):
        raw = m.group(1).replace(",", "")
        val = float(raw)
        if m.group(2):
            val *= 1000
        if val >= 100 or (val >= 25 and _BUDGET_WORDS.search(text)):
            return int(val) if val.is_integer() else val
    return None


def _canonical_brand(raw: str) -> str:
    low = raw.lower()
    for b in ("Dell", "HP", "Lenovo", "ASUS", "Acer", "Apple", "MSI", "Samsung", "Microsoft", "Razer", "LG"):
        if b.lower() == low:
            return b
    return raw.capitalize()


def _infer_brand_from_model(model_str: str) -> str | None:
    low = model_str.lower()
    for b in ("Dell", "HP", "Lenovo", "ASUS", "Acer", "Apple", "MSI", "Samsung", "Microsoft", "Razer", "LG"):
        if b.lower() in low.split():
            return b
    for kw, brand in _MODEL_BRAND_MAP.items():
        if kw in low:
            return brand
    return None


def _normalize_cpu(raw: str) -> str:
    s = re.sub(r"\s+", " ", raw.strip())
    low = s.lower()
    for tag in ("i3", "i5", "i7", "i9"):
        if tag in low:
            return f"Intel {tag}"
    for tag in ("ryzen 3", "ryzen 5", "ryzen 7", "ryzen 9"):
        if tag in low:
            return f"AMD {tag.title()}"
    for tag in ("m1", "m2", "m3", "m4"):
        if tag in low:
            return f"Apple {tag.upper()}" + (" Pro" if "pro" in low else (" Max" if "max" in low else ""))
    return s


def _normalize_gpu(raw: str) -> str:
    return re.sub(r"\s+", " ", raw.strip()).upper().replace("INTEGRATED GRAPHICS", "Integrated")


def rule_extract(message: str, graph: DependencyGraph) -> OpList:
    """Rich multi-attribute extractor across Laptop, MultiWOZ, DECODE, CI-ToD & Trip domains."""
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
        target = {lbl.lower() for lbl in labels}
        for nid in existing_ids:
            n = graph.node(nid)
            if n.type == NodeType.ASSUMPTION and n.status != Status.RETRACTED and n.label.lower() in target:
                return nid
        for op in ops:
            if op.get("op") == "ADD_ASSUMPTION" and op.get("label", "").lower() in target:
                return op["id"]
        return None

    def _upsert_assumption(label: str, value: Any, aliases: tuple[str, ...] = ()) -> str:
        aid = _find_assumption((label, *aliases))
        if aid and aid in existing_ids:
            if str(graph.value(aid)).lower() != str(value).lower():
                ops.append({"op": "REVISE", "id": aid, "value": value})
            elif _CONFIRM_WORDS.search(message):
                ops.append({"op": "CONFIRM", "id": aid})
            return aid
        if aid:
            return aid
        new_id = _next_local("A")
        ops.append({"op": "ADD_ASSUMPTION", "id": new_id, "label": label, "value": value})
        return new_id

    money = _parse_money(message)
    ram = _parse_ram(message)
    storage = _parse_storage(message)
    screen_m = _SCREEN_RE.search(message)
    brand_m = _BRAND_RE.search(message)
    model_m = _MODEL_RE.search(message)
    cpu_m = _CPU_RE.search(message)
    gpu_m = _GPU_RE.search(message)
    os_m = _OS_RE.search(message)
    color_m = _COLOR_RE.search(message)
    purpose_m = _PURPOSE_RE.search(message)
    month_m = _MONTH_RE.search(message)
    loc_m = _LOCATION_RE.search(message)
    cuisine_m = _CUISINE_RE.search(message)
    stars_m = _STARS_RE.search(message)
    people_m = _PEOPLE_RE.search(message)
    is_change = bool(_CHANGE_WORDS.search(message))
    is_decision_msg = bool(_DECISION_WORDS.search(message))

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
                or (_LAPTOP_WORDS.search(message) and (_LAPTOP_WORDS.search(n.label) or n.type == NodeType.DECISION))
                or (_RESTAURANT_WORDS.search(message) and _RESTAURANT_WORDS.search(n.label))
                or (_TRAIN_WORDS.search(message) and _TRAIN_WORDS.search(n.label))
                or (nid.lower() in message.lower())
            ):
                ops.append({"op": "RETRACT", "id": nid})
                break

    # 2. CONFIRM ("keep the hotel", "confirm D1", "I still need at least 16GB RAM")
    if _CONFIRM_WORDS.search(message) and not is_change:
        for nid in existing_ids:
            n = graph.node(nid)
            if n.status in (Status.STALE, Status.VIOLATED) and (
                nid.lower() in message.lower() or n.label.lower() in message.lower()
            ):
                ops.append({"op": "CONFIRM", "id": nid})
        if ram is not None:
            ram_id = _find_assumption(("min_ram_gb", "ram"))
            if ram_id and graph.value(ram_id) == ram:
                ops.append({"op": "CONFIRM", "id": ram_id})
        if ops:
            return parse_ops(json.dumps({"ops": ops}))

    # 3. Extract / revise ALL assumptions mentioned in the message
    # (Skip turning a decision's own attributes into assumption revisions when the user is choosing a model,
    # e.g. "Choose this 8GB RAM model" or "Recommend a laptop costing ₹75,000")
    choosing_specific_item = is_decision_msg and not is_change

    # Budget assumption
    budget_id = _find_assumption(("budget", "budget_max", "total budget", "price"))
    if money is not None and (_BUDGET_WORDS.search(message) or (budget_id and is_change)) and not choosing_specific_item:
        was_existing = budget_id is not None
        budget_id = _upsert_assumption("budget", money, ("budget_max", "total budget", "price"))
        loc_id_now = _find_assumption(("location", "area", "destination"))
        if was_existing and is_change:
            search_decs = [
                nid for nid in existing_ids
                if graph.node(nid).type == NodeType.DECISION
                and graph.node(nid).label.lower().startswith("search ")
            ]
            if search_decs:
                did = _next_local("D")
                deps = [x for x in (loc_id_now, budget_id) if x]
                ops.append({
                    "op": "ADD_DECISION",
                    "id": did,
                    "label": f"Search Hotels (≤ £{money})",
                    "value": money,
                    "depends_on": deps,
                    "constraints": [],
                })

    # Location / area
    if loc_m and (not choosing_specific_item or not _find_assumption(("location", "area"))):
        _upsert_assumption("location", loc_m.group(1).capitalize(), ("area", "destination"))

    # Month
    if month_m and (not choosing_specific_item or not _find_assumption(("month", "travel month"))):
        _upsert_assumption("month", month_m.group(0).capitalize(), ("travel month",))

    # Cuisine / food
    if cuisine_m and not re.search(r"\b(order|book|reserve)\b", message, re.I):
        _upsert_assumption("cuisine", cuisine_m.group(1).capitalize(), ("food",))

    # Hotel stars, guests, parking, wifi
    if stars_m and not choosing_specific_item:
        _upsert_assumption("stars", f"{stars_m.group(1)}-star", ("rating",))
    if people_m and not choosing_specific_item:
        _upsert_assumption("guests", int(people_m.group(1)), ("people", "passengers"))
    if _PARKING_RE.search(message) and not choosing_specific_item:
        _upsert_assumption("parking", "no" if re.search(r"\bno\s+parking\b", message, re.I) else "yes")
    if _WIFI_RE.search(message) and not choosing_specific_item:
        _upsert_assumption("internet", "no" if re.search(r"\bno\s+(?:wifi|internet)\b", message, re.I) else "yes")

    # Laptop / Tech assumptions: Brand, Processor, GPU, RAM, Storage, Screen, OS, Color, Purpose, Preference
    if brand_m and not choosing_specific_item:
        all_brands = [_canonical_brand(m.group(1)) for m in _BRAND_RE.finditer(message)]
        cur_brand_id = _find_assumption(("brand",))
        cur_brand_val = str(graph.value(cur_brand_id)).lower() if (cur_brand_id and cur_brand_id in existing_ids) else None
        chosen_b = next((b for b in all_brands if b.lower() != cur_brand_val), all_brands[-1])
        _upsert_assumption("brand", chosen_b)
    elif model_m and not choosing_specific_item and is_change:
        inferred = _infer_brand_from_model(model_m.group(1))
        if inferred:
            _upsert_assumption("brand", inferred)

    if cpu_m and not choosing_specific_item:
        _upsert_assumption("processor", _normalize_cpu(cpu_m.group(1)), ("cpu",))

    if gpu_m and not choosing_specific_item:
        _upsert_assumption("gpu", _normalize_gpu(gpu_m.group(1)), ("graphics",))

    if storage and not choosing_specific_item:
        _upsert_assumption("storage", storage, ("ssd",))

    if screen_m and not choosing_specific_item:
        _upsert_assumption("screen_size", f"{screen_m.group(1)}-inch", ("display", "screen"))

    if os_m and not choosing_specific_item:
        _upsert_assumption("os", os_m.group(1), ("operating_system",))

    if color_m and not choosing_specific_item:
        _upsert_assumption("color", color_m.group(1).lower(), ("colour",))

    if ram is not None and not choosing_specific_item and (
        re.search(r"\b(must|need|at least|minimum|require|want|with|have|change|update|actually)\b", message, re.I)
        or not _find_assumption(("min_ram_gb", "ram"))
    ):
        _upsert_assumption("min_ram_gb", ram, ("ram",))

    if purpose_m:
        val = re.sub(r"\s+", "_", purpose_m.group(1).strip().lower())
        _upsert_assumption("purpose", val)

    if re.search(r"\b(lightweight|portable|ultrabook|long\s+battery|touchscreen|2-in-1|backlit)\b", message, re.I) and not choosing_specific_item:
        pref_m = re.search(r"\b(lightweight|portable|ultrabook|long\s+battery|touchscreen|2-in-1|backlit)\b", message, re.I)
        if pref_m:
            _upsert_assumption("preference", pref_m.group(1).lower())

    # Dietary / persona assumptions (DECODE open-domain contradictions)
    if re.search(r"\b(vegan|vegetarian|allergic|never eat meat|don't eat meat)\b", message, re.I) and not _find_assumption(("diet",)):
        _upsert_assumption("diet", message.strip())

    # Refresh assumption IDs after all upserts
    budget_id = _find_assumption(("budget", "budget_max", "total budget", "price"))
    month_id = _find_assumption(("month", "travel month"))
    ram_id = _find_assumption(("min_ram_gb", "ram"))
    loc_id = _find_assumption(("location", "area", "destination"))
    cuisine_id = _find_assumption(("cuisine", "food", "diet"))
    stars_id = _find_assumption(("stars", "rating"))
    people_id = _find_assumption(("guests", "people", "passengers"))
    brand_id = _find_assumption(("brand",))
    cpu_id = _find_assumption(("processor", "cpu"))
    gpu_id = _find_assumption(("gpu", "graphics"))
    storage_id = _find_assumption(("storage", "ssd"))
    screen_id = _find_assumption(("screen_size", "display", "screen"))
    os_id = _find_assumption(("os", "operating_system"))
    color_id = _find_assumption(("color", "colour"))
    purpose_id = _find_assumption(("purpose",))
    pref_id = _find_assumption(("preference",))

    # MultiWOZ Hotel Booking Turn 2 auto-search ("My budget is £100 per night" after "I need a hotel in Cambridge")
    has_decisions = any(graph.node(n).type == NodeType.DECISION for n in existing_ids)
    if (
        loc_id and budget_id and not has_decisions
        and any(op.get("op") == "ADD_ASSUMPTION" and op.get("label") == "budget" for op in ops)
        and not _LAPTOP_WORDS.search(message)
        and not any(x in existing_ids for x in (brand_id, ram_id, purpose_id, cpu_id, gpu_id) if x)
    ):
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

    # 4. ADD DECISIONS
    # Helicopter tour
    if _HELI_WORDS.search(message) and money is not None and not _RETRACT_WORDS.search(message):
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

    # Hotel booking / decision with price
    if _HOTEL_WORDS.search(message) and money is not None and not _BUDGET_WORDS.search(message) and not _RETRACT_WORDS.search(message):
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

    # Restaurant booking
    if _RESTAURANT_WORDS.search(message) and (money is not None or is_decision_msg) and not _RETRACT_WORDS.search(message):
        did = _next_local("D")
        deps = [x for x in (loc_id, cuisine_id, budget_id, people_id) if x]
        cs = [{"type": "budget_total", "budget_id": budget_id}] if (budget_id and money is not None) else []
        if cuisine_id and cuisine_m:
            cs.append({"type": "allowed_values", "source_id": cuisine_id, "allowed": [cuisine_m.group(1).capitalize()]})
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
    if _FLIGHT_WORDS.search(message) and money is not None and not _RETRACT_WORDS.search(message):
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
    if _TRAIN_WORDS.search(message) and (money is not None or is_decision_msg) and not _RETRACT_WORDS.search(message):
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
    if _HIKE_WORDS.search(message) and not _RETRACT_WORDS.search(message):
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

    # Laptop / model selection (by model name, brand, RAM, CPU, GPU, or price)
    if (
        (is_decision_msg or _LAPTOP_WORDS.search(message) or model_m)
        and (model_m or (choosing_specific_item and (brand_m or ram is not None or money is not None or cpu_m or gpu_m)))
        and not _RETRACT_WORDS.search(message)
        and not (is_change and not is_decision_msg)
    ):
        did = _next_local("D")
        all_laptop_deps = [
            x for x in (
                brand_id, budget_id, purpose_id, ram_id, pref_id,
                cpu_id, gpu_id, storage_id, screen_id, os_id, color_id,
            ) if x
        ]
        cs: list[dict[str, Any]] = []

        # Determine brand of the chosen model if any
        chosen_brand = _canonical_brand(brand_m.group(1)) if brand_m else (
            _infer_brand_from_model(model_m.group(1)) if model_m else None
        )
        if brand_id and chosen_brand:
            cs.append({"type": "allowed_values", "source_id": brand_id, "allowed": [chosen_brand]})

        if cpu_id and cpu_m:
            cs.append({"type": "allowed_values", "source_id": cpu_id, "allowed": [_normalize_cpu(cpu_m.group(1))]})

        if gpu_id and gpu_m:
            cs.append({"type": "allowed_values", "source_id": gpu_id, "allowed": [_normalize_gpu(gpu_m.group(1))]})

        if storage_id and storage:
            cs.append({"type": "allowed_values", "source_id": storage_id, "allowed": [storage]})

        if os_id and os_m:
            cs.append({"type": "allowed_values", "source_id": os_id, "allowed": [os_m.group(1)]})

        if color_id and color_m:
            cs.append({"type": "allowed_values", "source_id": color_id, "allowed": [color_m.group(1).lower()]})

        # Keep exact compatibility with DARC Blueprint turns 5 & 8:
        # - Turn 8: "Choose this 8GB RAM model." -> label="8GB laptop model", value=8, depends_on=[A3, A1]
        if ram is not None and money is None and not model_m:
            deps = [x for x in (ram_id, budget_id, *all_laptop_deps) if x]
            # deduplicate preserving order
            deps = list(dict.fromkeys(deps))
            if ram_id:
                cs.append({"type": "min_value", "source_id": ram_id})
            ops.append({
                "op": "ADD_DECISION",
                "id": did,
                "label": f"{ram}GB laptop model",
                "value": ram,
                "depends_on": deps,
                "constraints": cs,
            })
            return parse_ops(json.dumps({"ops": ops}))

        # - Turn 5: "Recommend a laptop costing ₹75,000." -> label="laptop recommendation", value=75000
        # Or named model: "Let's go with the Dell Inspiron 15 (16GB RAM, ₹65,000)"
        if model_m:
            mod_name = re.sub(r"\s+", " ", model_m.group(1).strip())
            if chosen_brand and not mod_name.lower().startswith(chosen_brand.lower()):
                mod_name = f"{chosen_brand} {mod_name}"
            label = mod_name
        elif chosen_brand:
            label = f"{chosen_brand} laptop"
        else:
            label = "laptop recommendation"

        if budget_id and money is not None:
            cs.append({"type": "budget_total", "budget_id": budget_id})

        # If both price and RAM are specified on the decision and RAM < min_ram_gb, enforce RAM check too
        if ram_id and ram is not None and money is not None:
            req_ram = graph.value(ram_id) if ram_id in existing_ids else None
            if isinstance(req_ram, (int, float)) and ram < req_ram:
                cs.append({"type": "allowed_values", "source_id": ram_id, "allowed": [ram]})

        val: Any = money if money is not None else (ram if ram is not None else label)
        deps = list(dict.fromkeys([x for x in (budget_id, purpose_id, ram_id, pref_id, *all_laptop_deps) if x]))
        ops.append({
            "op": "ADD_DECISION",
            "id": did,
            "label": label,
            "value": val,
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
    """Extract ops from a user message.

    First runs deterministic multi-attribute extraction (`rule_extract`), and when `use_lm=True`
    augments or falls back to local Qwen2.5 open-schema extraction for any free-form attributes.
    """
    rule_ops = rule_extract(message, graph)
    if use_lm:
        try:
            from app.qwen_extractor import extract_ops

            q_ops = extract_ops(message, graph)
            if q_ops is not None and q_ops.ops:
                if not rule_ops.ops:
                    return q_ops, "qwen"
                # Merge any additional assumption/decision ops from Qwen not already covered by rule_ops
                merged = [op.model_dump() for op in rule_ops.ops]
                seen_labels = {
                    str(op.get("label", "")).lower()
                    for op in merged if op.get("label")
                } | {
                    graph.node(op["id"]).label.lower()
                    for op in merged if op.get("id") in graph.g
                }
                used_ids = set(graph.g.nodes) | {op["id"] for op in merged if "id" in op}
                for qop in (o.model_dump() for o in q_ops.ops):
                    lbl = str(qop.get("label", "")).lower()
                    if qop["op"] in ("ADD_ASSUMPTION", "ADD_DECISION") and lbl and lbl not in seen_labels:
                        prefix = "A" if qop["op"] == "ADD_ASSUMPTION" else "D"
                        i = 1
                        while f"{prefix}{i}" in used_ids:
                            i += 1
                        qop["id"] = f"{prefix}{i}"
                        used_ids.add(qop["id"])
                        seen_labels.add(lbl)
                        merged.append(qop)
                return parse_ops(json.dumps({"ops": merged})), "qwen"
            return rule_ops, "qwen"
        except Exception:
            pass
    return rule_ops, "rule"
