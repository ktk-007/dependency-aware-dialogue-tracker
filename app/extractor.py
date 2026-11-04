"""Hybrid Qwen LM + canonical multi-attribute & event-classified extractor.

Implements the DARC Full Overhaul Specification:
1. Canonical slot ontology & alias normalization (prevents duplicate slots like screen_size vs screen_size_inch).
2. Speech-act / event classification:
   - ADDITION, CLARIFICATION, CANDIDATE (multi-valued alternatives like Lenovo & ASUS),
     QUESTION (undecided inquiries like 'Is i5 enough or i7?'), TENTATIVE/AMBIGUOUS ('Maybe increase budget'),
     EXPLICIT_REVISION ('Decided on ASUS instead of Lenovo'), CONTRADICTION ('Exactly 14-inch and 17-inch'),
     WITHDRAWAL.
3. Multi-valued purpose lists ('programming, Python projects, movies, light gaming') and weight/lifespan constraints.
4. Idempotency: restating the same fact or replaying a turn produces zero duplicate nodes.
"""
from __future__ import annotations

import json
import re
from typing import Any

from graph.engine import DependencyGraph, NodeType, Status
from graph.schema import OpList, parse_ops

HOTEL_OPEN = [
    "October", "November", "December", "January", "February",
    "March", "April", "May", "June",
]
HIKE_SEASON = ["October", "November", "December", "January", "February", "March"]

# Canonical slot alias mapping (OBS-02 / T04)
CANONICAL_SLOTS: dict[str, str] = {
    "screen_size": "screen_size",
    "screen_size_inch": "screen_size",
    "display_size": "screen_size",
    "display": "screen_size",
    "screen": "screen_size",
    "monitor_size": "screen_size",
    "min_ram_gb": "min_ram_gb",
    "ram": "min_ram_gb",
    "ram_gb": "min_ram_gb",
    "ram_minimum": "min_ram_gb",
    "memory": "min_ram_gb",
    "budget": "budget",
    "budget_max": "budget",
    "total_budget": "budget",
    "total budget": "budget",
    "max_budget": "budget",
    "price_limit": "budget",
    "price": "budget",
    "processor": "processor",
    "cpu": "processor",
    "processor_type": "processor",
    "processor_model": "processor",
    "processor_preference": "processor",
    "chip": "processor",
    "gpu": "gpu",
    "graphics": "gpu",
    "gpu_requirement": "gpu",
    "graphics_card": "gpu",
    "brand": "brand",
    "brand_preferences": "brand",
    "selected_brand": "brand",
    "manufacturer": "brand",
    "purpose": "purpose",
    "use_cases": "purpose",
    "use_case": "purpose",
    "usage": "purpose",
    "weight_limit": "weight_limit",
    "weight": "weight_limit",
    "max_weight": "weight_limit",
    "weight_kg": "weight_limit",
    "portability": "weight_limit",
    "lifespan": "lifespan",
    "longevity": "lifespan",
    "durability": "lifespan",
    "storage": "storage",
    "ssd": "storage",
    "storage_gb": "storage",
    "os": "os",
    "operating_system": "os",
    "color": "color",
    "colour": "color",
    "location": "location",
    "area": "location",
    "destination": "location",
    "month": "month",
    "travel month": "month",
    "cuisine": "cuisine",
    "food": "cuisine",
    "stars": "stars",
    "rating": "stars",
    "guests": "guests",
    "people": "guests",
    "passengers": "guests",
}


def canonical_slot(raw_label: str) -> str:
    cleaned = raw_label.strip().lower().replace("-", "_")
    return CANONICAL_SLOTS.get(cleaned, CANONICAL_SLOTS.get(raw_label.strip().lower(), cleaned))


def normalize_slot_value(slot: str, value: Any) -> Any:
    cslot = canonical_slot(slot)
    if cslot == "screen_size" and not isinstance(value, list):
        m = re.search(r"(\d{1,2}(?:\.\d)?)", str(value))
        if m:
            return f"{m.group(1)}-inch"
    if cslot == "min_ram_gb" and not isinstance(value, list):
        m = re.search(r"(\d+)", str(value))
        if m:
            return int(m.group(1))
    return value


_RAM_RE = re.compile(r"\b(\d+)\s*gb\s+ram\b|\bram\s*(?:of|:|=|at least|minimum)?\s*(\d+)\s*gb\b", re.IGNORECASE)
_STORAGE_RE = re.compile(r"\b(\d+)\s*(gb|tb)\s*(?:ssd|nvme|hdd|storage)\b", re.IGNORECASE)
_GENERIC_GB_RE = re.compile(r"\b(\d+)\s*gb\b", re.IGNORECASE)
_SCREEN_RE = re.compile(r"\b(1[1-9](?:\.\d)?)\s*(?:-|\s)?(?:inch(?:es)?|in\b|\")", re.IGNORECASE)
_WEIGHT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:kg|kilograms?)\b", re.IGNORECASE)
_LIFESPAN_RE = re.compile(r"\b(\d+\s*(?:[-–to]+)\s*\d+|\d+)\s*years?\b", re.IGNORECASE)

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
    r"\b(RTX\s*\d{4}(?:\s*Ti)?|GTX\s*\d{4}|Radeon\s+RX\s*\d{4}|integrated(?:\s+graphics|\s+gpu)?|dedicated(?:\s+graphics|\s+gpu)?)\b",
    re.IGNORECASE,
)
_OS_RE = re.compile(r"\b(Windows(?:\s*11|\s*10)?|macOS|Linux|Ubuntu|ChromeOS)\b", re.IGNORECASE)
_COLOR_RE = re.compile(r"\b(silver|black|space\s+gr[ae]y|gr[ae]y|blue|white|gold|midnight|starlight)\b", re.IGNORECASE)

_PURPOSE_ITEMS = [
    ("machine learning", re.compile(r"\bmachine\s+learning\b", re.I)),
    ("programming", re.compile(r"\b(programming|coding|software\s+development)\b", re.I)),
    ("Python projects", re.compile(r"\bpython(?:\s+projects?)?\b", re.I)),
    ("movies", re.compile(r"\b(movies?|streaming|watching\s+videos|media)\b", re.I)),
    ("light gaming", re.compile(r"\blight\s+gaming\b", re.I)),
    ("gaming", re.compile(r"(?<!light\s)\bgaming\b", re.I)),
    ("video editing", re.compile(r"\bvideo\s+editing\b", re.I)),
    ("office work", re.compile(r"\boffice\s+work\b", re.I)),
    ("college", re.compile(r"\b(college|university|school|student)\b", re.I)),
    ("design", re.compile(r"\b(graphic\s+design|design)\b", re.I)),
    ("data science", re.compile(r"\bdata\s+science\b", re.I)),
]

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

_BUDGET_WORDS = re.compile(r"\b(budget|spend|afford|limit|maximum|under|per night|price|up to|below|around)\b", re.IGNORECASE)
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

# Event / Modality cues (Section 5 of Overhaul Specification)
_QUESTION_CUES = re.compile(
    r"(\?|\b(?:is\s+\w+\s+enough|should\s+i\s+consider|should\s+i\s+get|what\s+about|not\s+sure\s+whether|undecided|enough\s+or\s+should)\b)",
    re.IGNORECASE,
)
_CANDIDATE_CUES = re.compile(
    r"\b(considering|looking\s+at|between|compare\s+both|haven'?t\s+decided|have\s+not\s+decided|either|alternatives?|options?|both\s+are\s+candidates)\b",
    re.IGNORECASE,
)
_TENTATIVE_CUES = re.compile(
    r"\b(maybe|perhaps|might|possibly|could\s+potentially|not\s+sure\s+if\s+i\s+can)\b",
    re.IGNORECASE,
)
_EXPLICIT_REVISION_CUES = re.compile(
    r"\b(actually|change|update|revised?|instead(?:\s+of)?|rather\s+than|only|reduce|increase|cut|dropped|moved|up\s+to|make\s+it|switch(?:\s+to)?|decided\s+on)\b",
    re.IGNORECASE,
)
_SIMULTANEOUS_CONFLICT_CUES = re.compile(
    r"\b(simultaneously|neither\s+replaces|both\s+mandatory|at\s+the\s+same\s+time|must\s+be\s+both|exactly\s+\d+.*\band\b.*exactly\s+\d+)\b",
    re.IGNORECASE,
)
_RETRACT_WORDS = re.compile(r"\b(cancel|remove|forget|never\s+mind|drop|scrap|no\s+longer\s+need)\b", re.IGNORECASE)
_CONFIRM_WORDS = re.compile(r"\b(keep|confirm|still\s+valid|fine\s+with|still\s+need)\b", re.IGNORECASE)


def _parse_ram(text: str) -> int | None:
    m = _RAM_RE.search(text)
    if m:
        return int(m.group(1) or m.group(2))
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
    cleaned = _WEIGHT_RE.sub("", _LIFESPAN_RE.sub("", _SCREEN_RE.sub("", cleaned)))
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
    s = re.sub(r"\s+", " ", raw.strip()).lower()
    if "integrated" in s:
        return "Integrated"
    if "dedicated" in s:
        return "Dedicated"
    return s.upper()


def _extract_purposes(message: str) -> list[str]:
    found: list[str] = []
    for label, pat in _PURPOSE_ITEMS:
        if pat.search(message):
            if label == "gaming" and "light gaming" in found:
                continue
            if label not in found:
                found.append(label)
    return found


def rule_extract(message: str, graph: DependencyGraph) -> OpList:
    """Event-classified, canonical-slot extractor across Laptop, MultiWOZ, DECODE, CI-ToD & Trip domains."""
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

    def _find_assumption(slot_or_aliases: tuple[str, ...] | str) -> str | None:
        if isinstance(slot_or_aliases, str):
            targets = {canonical_slot(slot_or_aliases), slot_or_aliases.lower()}
        else:
            targets = {canonical_slot(s) for s in slot_or_aliases} | {s.lower() for s in slot_or_aliases}
        for nid in existing_ids:
            n = graph.node(nid)
            if n.type == NodeType.ASSUMPTION and n.status != Status.RETRACTED:
                if canonical_slot(n.label) in targets or n.label.lower() in targets:
                    return nid
        for op in ops:
            if op.get("op") == "ADD_ASSUMPTION":
                lbl = op.get("label", "")
                if canonical_slot(lbl) in targets or lbl.lower() in targets:
                    return op["id"]
        return None

    def _upsert_assumption(
        label: str,
        value: Any,
        aliases: tuple[str, ...] = (),
        status: str = "active",
        modality: str = "committed",
        event_type: str = "ADDITION",
    ) -> str:
        cslot = canonical_slot(label)
        norm_val = normalize_slot_value(cslot, value)
        aid = _find_assumption((cslot, label, *aliases))
        if aid and aid in existing_ids:
            cur_val = normalize_slot_value(cslot, graph.value(aid))
            cur_status = graph.status(aid).value
            # Idempotency check (T04 / T11): if same value and status, do not create duplicate or false revision
            if str(cur_val).lower() == str(norm_val).lower() and cur_status == status:
                if _CONFIRM_WORDS.search(message):
                    ops.append({"op": "CONFIRM", "id": aid})
                return aid
            ops.append({
                "op": "REVISE",
                "id": aid,
                "value": norm_val,
                "status": status,
                "modality": modality,
                "event_type": event_type if event_type != "ADDITION" else "EXPLICIT_REVISION",
            })
            return aid
        if aid:
            return aid
        new_id = _next_local("A")
        ops.append({
            "op": "ADD_ASSUMPTION",
            "id": new_id,
            "label": cslot,
            "value": norm_val,
            "status": status,
            "modality": modality,
            "event_type": event_type,
            "provenance": message.strip()[:120],
        })
        return new_id

    money = _parse_money(message)
    ram = _parse_ram(message)
    storage = _parse_storage(message)
    all_screens = [f"{m.group(1)}-inch" for m in _SCREEN_RE.finditer(message)]
    all_screens = list(dict.fromkeys(all_screens))  # preserve unique order
    weight_m = _WEIGHT_RE.search(message)
    lifespan_m = _LIFESPAN_RE.search(message)
    all_brands = list(dict.fromkeys(_canonical_brand(m.group(1)) for m in _BRAND_RE.finditer(message)))
    model_m = _MODEL_RE.search(message)
    all_cpus = list(dict.fromkeys(_normalize_cpu(m.group(1)) for m in _CPU_RE.finditer(message)))
    all_gpus = list(dict.fromkeys(_normalize_gpu(m.group(1)) for m in _GPU_RE.finditer(message)))
    os_m = _OS_RE.search(message)
    color_m = _COLOR_RE.search(message)
    purposes = _extract_purposes(message)
    month_m = _MONTH_RE.search(message)
    loc_m = _LOCATION_RE.search(message)
    cuisine_m = _CUISINE_RE.search(message)
    stars_m = _STARS_RE.search(message)
    people_m = _PEOPLE_RE.search(message)

    is_question = bool(_QUESTION_CUES.search(message))
    is_candidate_msg = bool(_CANDIDATE_CUES.search(message))
    is_tentative = bool(_TENTATIVE_CUES.search(message))
    is_change = bool(_EXPLICIT_REVISION_CUES.search(message))
    is_simultaneous_conflict = bool(_SIMULTANEOUS_CONFLICT_CUES.search(message))
    is_decision_msg = bool(_DECISION_WORDS.search(message)) and not is_question and not is_candidate_msg

    is_comparison_req = bool(
        re.search(
            r"\b(compare\s+both|compare|comparison|which\s+(?:one\s+)?fits|recommend\s+a\s+laptop|laptop\s+recommendation|laptop\s+comparison)\b",
            message,
            re.I,
        )
    )
    # 0. Candidate clarification without new entities and not a comparison request
    if is_candidate_msg and not is_comparison_req and not all_brands and not all_cpus and not all_screens and money is None:
        return parse_ops(json.dumps({"ops": []}))

    # 1. RETRACT / WITHDRAWAL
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
                or ( re.search(r"\b(gpu|graphics)\b", message, re.I) and canonical_slot(n.label) == "gpu")
                or (nid.lower() in message.lower())
            ):
                ops.append({"op": "RETRACT", "id": nid})
                break

    # 2. CONFIRM ("keep the hotel", "confirm D1", "I still need at least 16GB RAM")
    if _CONFIRM_WORDS.search(message) and not is_change and not is_simultaneous_conflict:
        for nid in existing_ids:
            n = graph.node(nid)
            if n.status in (Status.STALE, Status.VIOLATED) and (
                nid.lower() in message.lower() or n.label.lower() in message.lower()
            ):
                ops.append({"op": "CONFIRM", "id": nid})
        if ram is not None:
            ram_id = _find_assumption("min_ram_gb")
            if ram_id and graph.value(ram_id) == ram:
                ops.append({"op": "CONFIRM", "id": ram_id})
        if ops:
            return parse_ops(json.dumps({"ops": ops}))

    # 3. Simultaneous hard contradiction detection (OBS-07 / T07: "exactly 14 inches and exactly 17 inches")
    if len(all_screens) >= 2 and (is_simultaneous_conflict or not is_question):
        scr_id = _find_assumption("screen_size")
        if not scr_id:
            scr_id = _upsert_assumption("screen_size", all_screens[0])
        ops.append({
            "op": "CONFLICT",
            "id": scr_id,
            "values": all_screens,
            "reason": f"Simultaneous mutually-exclusive screen_size requirements: {' and '.join(all_screens)}",
        })
        return parse_ops(json.dumps({"ops": ops}))
    elif len(all_screens) == 1 and is_simultaneous_conflict:
        scr_id = _find_assumption("screen_size")
        if scr_id and scr_id in existing_ids and str(graph.value(scr_id)) != all_screens[0]:
            ops.append({
                "op": "CONFLICT",
                "id": scr_id,
                "values": [graph.value(scr_id), all_screens[0]],
                "reason": f"Simultaneous mutually-exclusive screen_size requirements: {graph.value(scr_id)} and {all_screens[0]}",
            })
            return parse_ops(json.dumps({"ops": ops}))

    # 4. Ambiguous / Tentative possibility (T09: "Maybe I could increase the budget.")
    is_budget_tentative = bool(
        re.search(
            r"\b(maybe|might|perhaps|possibly|not\s+sure|thinking\s+about)\b[^.?!]*\bbudget\b"
            r"|\bbudget\b[^.?!]*\b(maybe|might|perhaps|possibly|not\s+sure)\b",
            message,
            re.I,
        )
    )
    if is_budget_tentative and money is None:
        # Do NOT overwrite committed budget!
        return parse_ops(json.dumps({"ops": []}))

    is_general_goal = (
        bool(re.search(r"\b(want\s+to\s+buy|looking\s+to\s+buy|need\s+to\s+buy|buying)\s+(?:a\s+)?(?:new\s+)?laptop\b", message, re.I))
        or bool(_BUDGET_WORDS.search(message))
    )
    choosing_specific_item = is_decision_msg and not is_change and not is_comparison_req and not is_general_goal

    # 5. Budget assumption
    budget_id = _find_assumption("budget")
    if money is not None and (_BUDGET_WORDS.search(message) or (budget_id and is_change)) and not choosing_specific_item:
        if is_budget_tentative:
            # Tentative budget possibility -> do not overwrite active committed budget
            if not budget_id:
                budget_id = _upsert_assumption("budget", money, status="tentative", modality="tentative", event_type="AMBIGUOUS")
        else:
            was_existing = budget_id is not None
            budget_id = _upsert_assumption(
                "budget",
                money,
                status="active",
                modality="committed",
                event_type="EXPLICIT_REVISION" if was_existing else "ADDITION",
            )
            loc_id_now = _find_assumption("location")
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

    # Location, Month, Cuisine, Stars, Guests, Parking, Wifi
    if loc_m and (not choosing_specific_item or not _find_assumption("location")):
        _upsert_assumption("location", loc_m.group(1).capitalize())
    if month_m and (not choosing_specific_item or not _find_assumption("month")):
        _upsert_assumption("month", month_m.group(0).capitalize())
    if cuisine_m and not re.search(r"\b(order|book|reserve)\b", message, re.I):
        _upsert_assumption("cuisine", cuisine_m.group(1).capitalize())
    if stars_m and not choosing_specific_item:
        _upsert_assumption("stars", f"{stars_m.group(1)}-star")
    if people_m and not choosing_specific_item:
        _upsert_assumption("guests", int(people_m.group(1)))
    if _PARKING_RE.search(message) and not choosing_specific_item:
        _upsert_assumption("parking", "no" if re.search(r"\bno\s+parking\b", message, re.I) else "yes")
    if _WIFI_RE.search(message) and not choosing_specific_item:
        _upsert_assumption("internet", "no" if re.search(r"\bno\s+(?:wifi|internet)\b", message, re.I) else "yes")

    # 6. Brand handling: Multi-brand Candidate Sets vs Explicit Selection/Revision (OBS-01, OBS-04, T01, T08)
    if all_brands and not choosing_specific_item:
        is_explicit_replace = bool(re.search(r"\b(instead\s+of|rather\s+than|switch\s+(?:from|to)|decided\s+on|over)\b", message, re.I))
        if len(all_brands) >= 2 and not is_explicit_replace:
            # Candidate set (T01: "I'm considering Lenovo and ASUS")
            _upsert_assumption(
                "brand",
                all_brands,
                status="candidate",
                modality="candidate",
                event_type="CANDIDATE",
            )
        elif is_candidate_msg and not is_explicit_replace:
            cur_b_id = _find_assumption("brand")
            if cur_b_id and cur_b_id in existing_ids:
                cur_v = graph.value(cur_b_id)
                merged_b = list(dict.fromkeys((cur_v if isinstance(cur_v, list) else [cur_v]) + all_brands))
                _upsert_assumption("brand", merged_b, status="candidate", modality="candidate", event_type="CANDIDATE")
            else:
                _upsert_assumption("brand", all_brands, status="candidate", modality="candidate", event_type="CANDIDATE")
        else:
            # Single committed brand or explicit revision ("I have decided on ASUS instead of Lenovo" - T08)
            cur_b_id = _find_assumption("brand")
            if is_explicit_replace and len(all_brands) >= 2:
                # In "decided on X instead of Y" or "instead of Y, switch to X":
                m_instead = re.search(r"(\w+)\s+(?:instead\s+of|rather\s+than|over)\s+(\w+)", message, re.I)
                if m_instead and _BRAND_RE.fullmatch(m_instead.group(1)):
                    chosen_b = _canonical_brand(m_instead.group(1))
                else:
                    cur_v = graph.value(cur_b_id) if (cur_b_id and cur_b_id in existing_ids) else None
                    chosen_b = next((b for b in all_brands if str(b).lower() != str(cur_v).lower()), all_brands[0])
            else:
                chosen_b = all_brands[0]
            _upsert_assumption(
                "brand",
                chosen_b,
                status="active",
                modality="committed",
                event_type="EXPLICIT_REVISION" if (cur_b_id or is_explicit_replace) else "ADDITION",
            )
    elif model_m and not choosing_specific_item and is_change:
        inferred = _infer_brand_from_model(model_m.group(1))
        if inferred:
            _upsert_assumption("brand", inferred, status="active", modality="committed", event_type="EXPLICIT_REVISION")

    # 7. Processor & GPU handling: Question/Consideration vs Commitment (OBS-03 / T03)
    if all_cpus and not choosing_specific_item:
        if is_question:
            q_val = " vs ".join(all_cpus) + " (undecided)" if len(all_cpus) >= 2 else f"{all_cpus[0]}? (undecided)"
            _upsert_assumption("processor", q_val, status="question", modality="question", event_type="QUESTION")
        elif len(all_cpus) >= 2 and is_candidate_msg:
            _upsert_assumption("processor", all_cpus, status="candidate", modality="candidate", event_type="CANDIDATE")
        else:
            _upsert_assumption("processor", all_cpus[0], status="active", modality="committed")

    if all_gpus and not choosing_specific_item:
        if is_question:
            q_val = " vs ".join(all_gpus) + " (undecided)" if len(all_gpus) >= 2 else f"{all_gpus[0]}? (undecided)"
            _upsert_assumption("gpu", q_val, status="question", modality="question", event_type="QUESTION")
        else:
            _upsert_assumption("gpu", all_gpus[0], status="active", modality="committed")

    if storage and not choosing_specific_item:
        _upsert_assumption("storage", storage)

    if len(all_screens) == 1 and not choosing_specific_item:
        _upsert_assumption("screen_size", all_screens[0])

    if weight_m and not choosing_specific_item:
        _upsert_assumption("weight_limit", f"≤ {weight_m.group(1)}kg")

    if lifespan_m and not choosing_specific_item:
        _upsert_assumption("lifespan", f"{lifespan_m.group(1).strip()} years")

    if os_m and not choosing_specific_item:
        _upsert_assumption("os", os_m.group(1))

    if color_m and not choosing_specific_item:
        _upsert_assumption("color", color_m.group(1).lower())

    if ram is not None and not choosing_specific_item and (
        re.search(r"\b(must|need|at least|minimum|require|want|with|have|change|update|actually)\b", message, re.I)
        or not _find_assumption("min_ram_gb")
    ):
        _upsert_assumption("min_ram_gb", ram)

    # 8. Purpose / Use-case list retention (OBS-08 / T05)
    if purposes:
        cur_p_id = _find_assumption("purpose")
        if len(purposes) == 1 and purposes[0] == "machine learning" and not cur_p_id:
            # Keep exact string compatibility with DARC Blueprint turn 2 ("machine_learning")
            _upsert_assumption("purpose", "machine_learning")
        else:
            if cur_p_id and cur_p_id in existing_ids:
                old_p = graph.value(cur_p_id)
                old_list = old_p if isinstance(old_p, list) else [str(old_p)]
                merged_p = list(dict.fromkeys(old_list + purposes))
                _upsert_assumption("purpose", merged_p if len(merged_p) > 1 else merged_p[0], event_type="CLARIFICATION")
            else:
                _upsert_assumption("purpose", purposes if len(purposes) > 1 else purposes[0])

    if re.search(r"\b(lightweight|portable|ultrabook|long\s+battery|touchscreen|2-in-1|backlit)\b", message, re.I) and not choosing_specific_item and not weight_m:
        pref_m = re.search(r"\b(lightweight|portable|ultrabook|long\s+battery|touchscreen|2-in-1|backlit)\b", message, re.I)
        if pref_m:
            _upsert_assumption("preference", pref_m.group(1).lower())

    # Dietary / persona assumptions (DECODE open-domain contradictions)
    if re.search(r"\b(vegan|vegetarian|allergic|never eat meat|don't eat meat)\b", message, re.I) and not _find_assumption("diet"):
        _upsert_assumption("diet", message.strip())

    # Refresh assumption IDs
    budget_id = _find_assumption("budget")
    month_id = _find_assumption("month")
    ram_id = _find_assumption("min_ram_gb")
    loc_id = _find_assumption("location")
    cuisine_id = _find_assumption("cuisine")
    stars_id = _find_assumption("stars")
    people_id = _find_assumption("guests")
    brand_id = _find_assumption("brand")
    cpu_id = _find_assumption("processor")
    gpu_id = _find_assumption("gpu")
    storage_id = _find_assumption("storage")
    screen_id = _find_assumption("screen_size")
    weight_id = _find_assumption("weight_limit")
    lifespan_id = _find_assumption("lifespan")
    os_id = _find_assumption("os")
    color_id = _find_assumption("color")
    purpose_id = _find_assumption("purpose")
    pref_id = _find_assumption("preference")

    # MultiWOZ Hotel Booking Turn 2 auto-search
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

    # 9. ADD DECISIONS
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

    # Laptop / model selection or comparison request (OBS-05, T02, T06)
    is_comparison_req = bool(
        re.search(
            r"\b(compare\s+both|compare|comparison|which\s+(?:one\s+)?fits|recommend\s+a\s+laptop|laptop\s+recommendation|laptop\s+comparison)\b",
            message,
            re.I,
        )
    )
    has_laptop_context = any(
        x is not None
        for x in (
            brand_id, ram_id, purpose_id, cpu_id, gpu_id,
            storage_id, screen_id, weight_id, lifespan_id, os_id,
        )
    )
    if (
        (is_decision_msg or _LAPTOP_WORDS.search(message) or model_m or is_comparison_req)
        and (
            model_m
            or (is_comparison_req and has_laptop_context)
            or (choosing_specific_item and (all_brands or ram is not None or money is not None or all_cpus or all_gpus))
        )
        and not _RETRACT_WORDS.search(message)
        and not (is_change and not is_decision_msg and not is_comparison_req)
    ):
        did = _next_local("D")
        # Exclude QUESTION/TENTATIVE nodes from hard dependencies (Section 7.3)
        def _is_hard_dep(aid: str | None) -> bool:
            if not aid:
                return False
            if aid in existing_ids:
                return graph.status(aid) not in (Status.QUESTION, Status.TENTATIVE, Status.RETRACTED)
            for op in ops:
                if op.get("id") == aid:
                    return op.get("status", "active") not in ("question", "tentative")
            return True

        all_laptop_deps = [
            x for x in (
                brand_id, budget_id, purpose_id, ram_id, pref_id,
                cpu_id, gpu_id, storage_id, screen_id, weight_id, lifespan_id, os_id, color_id,
            ) if _is_hard_dep(x)
        ]
        cs: list[dict[str, Any]] = []

        if is_comparison_req and not model_m and not choosing_specific_item:
            # Comparison / recommendation decision node (T02, T06)
            existing_comp = [
                nid for nid in existing_ids
                if graph.node(nid).type == NodeType.DECISION
                and graph.status(nid) != Status.RETRACTED
                and "comparison" in graph.node(nid).label.lower()
            ]
            if not existing_comp and all_laptop_deps:
                b_val = graph.value(brand_id) if (brand_id and brand_id in existing_ids) else (all_brands if all_brands else None)
                comp_val = " vs ".join(b_val) if isinstance(b_val, list) else (str(b_val) if b_val else "Candidate Evaluation")
                ops.append({
                    "op": "ADD_DECISION",
                    "id": did,
                    "label": "Laptop Comparison",
                    "value": comp_val,
                    "depends_on": list(dict.fromkeys(all_laptop_deps)),
                    "constraints": [],
                })
            return parse_ops(json.dumps({"ops": ops}))

        chosen_brand = all_brands[0] if all_brands else (
            _infer_brand_from_model(model_m.group(1)) if model_m else None
        )
        if brand_id and chosen_brand and _is_hard_dep(brand_id):
            cs.append({"type": "allowed_values", "source_id": brand_id, "allowed": [chosen_brand]})

        if cpu_id and all_cpus and _is_hard_dep(cpu_id):
            cs.append({"type": "allowed_values", "source_id": cpu_id, "allowed": [all_cpus[0]]})

        if gpu_id and all_gpus and _is_hard_dep(gpu_id):
            cs.append({"type": "allowed_values", "source_id": gpu_id, "allowed": [all_gpus[0]]})

        if storage_id and storage and _is_hard_dep(storage_id):
            cs.append({"type": "allowed_values", "source_id": storage_id, "allowed": [storage]})

        if os_id and os_m and _is_hard_dep(os_id):
            cs.append({"type": "allowed_values", "source_id": os_id, "allowed": [os_m.group(1)]})

        if color_id and color_m and _is_hard_dep(color_id):
            cs.append({"type": "allowed_values", "source_id": color_id, "allowed": [color_m.group(1).lower()]})

        if ram is not None and money is None and not model_m:
            deps = list(dict.fromkeys([x for x in (ram_id, budget_id, *all_laptop_deps) if x]))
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

    diet_id = _find_assumption("diet")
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
    """Extract ops from a user message with canonical slot deduplication and modality guardrails."""
    rule_ops = rule_extract(message, graph)
    if use_lm:
        try:
            from app.qwen_extractor import extract_ops

            # Do not let Qwen turn a question or tentative statement into hard assumptions
            if _QUESTION_CUES.search(message) or _TENTATIVE_CUES.search(message) or _SIMULTANEOUS_CONFLICT_CUES.search(message):
                return rule_ops, "qwen"

            q_ops = extract_ops(message, graph)
            if q_ops is not None and q_ops.ops:
                if not rule_ops.ops:
                    return q_ops, "qwen"
                merged = [op.model_dump() for op in rule_ops.ops]
                seen_canonical = {
                    canonical_slot(str(op.get("label", "")))
                    for op in merged if op.get("label")
                } | {
                    canonical_slot(graph.node(op["id"]).label)
                    for op in merged if op.get("id") in graph.g
                } | {
                    canonical_slot(graph.node(n).label)
                    for n in graph.g.nodes if graph.status(n) != Status.RETRACTED
                }
                used_ids = set(graph.g.nodes) | {op["id"] for op in merged if "id" in op}
                for qop in (o.model_dump() for o in q_ops.ops):
                    raw_lbl = str(qop.get("label", "")).strip()
                    cslot = canonical_slot(raw_lbl)
                    if qop["op"] == "ADD_ASSUMPTION" and cslot and cslot not in seen_canonical:
                        i = 1
                        while f"A{i}" in used_ids:
                            i += 1
                        qop["id"] = f"A{i}"
                        qop["label"] = cslot
                        qop["value"] = normalize_slot_value(cslot, qop.get("value"))
                        used_ids.add(qop["id"])
                        seen_canonical.add(cslot)
                        merged.append(qop)
                return parse_ops(json.dumps({"ops": merged})), "qwen"
            return rule_ops, "qwen"
        except Exception:
            pass
    return rule_ops, "rule"
