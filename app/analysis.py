"""Pure helpers for the UI: domain detection, revision pairs, belief-state rows, impact analysis."""
from __future__ import annotations

import re

_DOMAINS = [
    ("Hotel", "MultiWOZ 2.4", r"\b(hotel|hostel|guesthouse|stay|room|accommodation)\b"),
    ("Restaurant", "MultiWOZ 2.4", r"\b(restaurant|dinner|lunch|cuisine|table|dine|food)\b"),
    ("Train", "MultiWOZ 2.4", r"\b(train|rail|station|depart|arrive)\b"),
    ("Navigation", "CI-ToD", r"\b(navigate|route|traffic|directions|weather|calendar|meeting|appointment)\b"),
    ("Laptop", "DARC Blueprint", r"\b(laptop|ram|macbook|notebook)\b"),
    ("Trip", "DARC Blueprint", r"\b(trip|flight|hiking|hike|helicopter|travel|vacation)\b"),
    ("Dialogue", "DECODE", r"\b(vegan|vegetarian|allergic|steak|persona|i never|i don't eat)\b"),
]


def detect_domain(text: str) -> tuple[str, str] | None:
    for domain, dataset, pat in _DOMAINS:
        if re.search(pat, text, re.IGNORECASE):
            return domain, dataset
    return None


def fmt_value(v) -> str:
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
        rows.append({
            "domain": domain.lower(),
            "slot": n["label"],
            "current": fmt_value(n["value"]),
            "previous": fmt_value(hist[-1]) if hist else "–",
            "changed": bool(hist),
            "id": n["id"],
        })
    return rows


def impact(snap: list[dict], graph) -> dict:
    by_id = {n["id"]: n for n in snap}
    pairs = dict(revision_pairs(snap))
    stale = []
    for n in snap:
        if n["type"] == "decision" and n["status"] in ("stale", "violated"):
            drivers = [
                f"{d} ({by_id[d]['label']})" for d in n["depends_on"]
                if d in by_id and graph.node(d).history
            ] or [f"{d} ({by_id[d]['label']})" for d in n["depends_on"] if d in by_id]
            stale.append({
                "id": n["id"], "label": n["label"], "status": n["status"],
                "drivers": drivers, "replacement": pairs.get(n["id"]),
            })
    return {"stale": stale, "resolved": sum(1 for s in stale if s["replacement"])}

