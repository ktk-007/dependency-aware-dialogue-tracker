"""Pure helpers for the UI: domain detection, revision pairs, belief-state rows, impact analysis."""
from __future__ import annotations

import re

_DOMAINS = [
    ("Hotel", "MultiWOZ 2.4", r"\b(hotel|hostel|guesthouse|stay|room|accommodation)\b"),
    ("Restaurant", "MultiWOZ 2.4", r"\b(restaurant|dinner|lunch|cuisine|table|dine|food)\b"),
    ("Train", "MultiWOZ 2.4", r"\b(train|rail|station|depart|arrive)\b"),
    ("Navigation", "CI-ToD", r"\b(navigate|route|traffic|directions|weather|calendar|meeting|appointment)\b"),
    ("Laptop", "DARC Blueprint", r"\b(laptop|ram|macbook|notebook|lenovo|asus|dell|hp)\b"),
    ("Trip", "DARC Blueprint", r"\b(trip|flight|hiking|hike|helicopter|travel|vacation)\b"),
    ("Dialogue", "DECODE", r"\b(vegan|vegetarian|allergic|steak|persona|i never|i don't eat)\b"),
]


def detect_domain(text: str) -> tuple[str, str] | None:
    for domain, dataset, pat in _DOMAINS:
        if re.search(pat, text, re.IGNORECASE):
            return domain, dataset
    return None


def fmt_value(v) -> str:
    if isinstance(v, list):
        return ", ".join(fmt_value(x) for x in v)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return f"{v:,.0f}" if float(v).is_integer() else f"{v:,}"
    return str(v)


def revision_pairs(snap: list[dict]) -> list[tuple[str, str]]:
    """(old stale/violated decision, newer active decision with same dependencies)."""
    pairs = []
    decs = [n for n in snap if n["type"] == "decision"]
    for i, s in enumerate(decs):
        if s["status"] not in ("stale", "violated"):
            continue
        for a in decs[i + 1:]:
            if a["status"] == "active" and set(a["depends_on"]) == set(s["depends_on"]):
                pairs.append((s["id"], a["id"]))
                break
    return pairs


def belief_rows(graph, domain: str) -> list[dict]:
    rows = []
    for n in graph.snapshot():
        if n["type"] != "assumption" or n["status"] == "retracted":
            continue
        hist = graph.node(n["id"]).history
        status_tag = ""
        if n["status"] == "candidate":
            status_tag = " [candidates]"
        elif n["status"] == "question":
            status_tag = " [question]"
        elif n["status"] == "conflicted":
            status_tag = " [CONFLICT]"
        elif n["status"] == "tentative":
            status_tag = " [tentative]"
        rows.append({
            "domain": domain.lower(),
            "slot": n["label"],
            "current": fmt_value(n["value"]) + status_tag,
            "previous": fmt_value(hist[-1]) if hist else "–",
            "changed": bool(hist) and n["status"] == "active",
            "status": n["status"],
            "id": n["id"],
        })
    return rows


def impact(snap: list[dict], graph) -> dict:
    by_id = {n["id"]: n for n in snap}
    pairs = dict(revision_pairs(snap))
    stale = []
    conflicts = [
        {"id": n["id"], "label": n["label"], "value": fmt_value(n["value"])}
        for n in snap if n["status"] == "conflicted"
    ]
    for n in snap:
        if n["type"] == "decision" and n["status"] in ("stale", "violated"):
            drivers = [
                f"{d} ({by_id[d]['label']})" for d in n["depends_on"]
                if d in by_id and (graph.node(d).history or by_id[d]["status"] == "conflicted")
            ] or [f"{d} ({by_id[d]['label']})" for d in n["depends_on"] if d in by_id]
            stale.append({
                "id": n["id"], "label": n["label"], "status": n["status"],
                "drivers": drivers, "replacement": pairs.get(n["id"]),
            })
    return {
        "stale": stale,
        "conflicts": conflicts,
        "resolved": sum(1 for s in stale if s["replacement"]),
    }


def answer_historical_query(user_text: str, graph) -> str | None:
    """Answer queries about original/previous slot values from node revision history (T10)."""
    if not re.search(r"\b(original|previous|first|earlier|initial|history)\b", user_text, re.I):
        return None
    snap = graph.snapshot()
    hist_lines = []
    for n in snap:
        if n["type"] == "assumption" and (n["label"].lower() in user_text.lower() or "history" in user_text.lower()):
            h = graph.node(n["id"]).history
            if h:
                chain = " → ".join(fmt_value(v) for v in [*h, n["value"]])
                hist_lines.append(
                    f"**{n['label']}** (`{n['id']}`): original was **{fmt_value(h[0])}**, "
                    f"current is **{fmt_value(n['value'])}** (chain: `{chain}`)."
                )
            else:
                hist_lines.append(f"**{n['label']}** (`{n['id']}`): **{fmt_value(n['value'])}** (never revised).")
    return " ".join(hist_lines) if hist_lines else None

