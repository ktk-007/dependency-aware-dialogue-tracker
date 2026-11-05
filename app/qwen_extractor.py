"""Open-schema Qwen front-end for the chat UI.

Every requirement or attribute the user mentions (brand, model, price, RAM, colour, location, date, quantity, ...)
becomes a graph node, and every choice becomes a decision that depends on the assumptions it relies on.
Nothing here is tied to a fixed slot list; the DARC layer (graph + evidence gate + revision handling) is applied
to whatever the LM proposes."""
from __future__ import annotations

import json
import re

from darc.lm import QwenLM, parse_json
from darc.trackers import grounded
from graph.engine import DependencyGraph, NodeType, Status
from graph.schema import OpList, parse_ops

_lm: QwenLM | None = None

OPS_SYSTEM = """You maintain a dependency graph of a user's conversation. Output ONLY JSON: {"ops": [...]}.
Track EVERYTHING that matters, not just numbers: every requirement, preference or attribute the user states
(budget, brand, model, RAM, storage, colour, size, location, dates, quantity, purpose, ...) is an ASSUMPTION.
Every choice, recommendation, purchase or booking is a DECISION whose depends_on lists the assumption ids it relies on.
Ops:
 {"op":"ADD_ASSUMPTION","id":"A#","label":"<attribute>","value":<value>}
 {"op":"ADD_DECISION","id":"D#","label":"<what was decided>","value":<value>,"depends_on":["A#",...],"constraints":[]}
 {"op":"REVISE","id":"<existing id>","value":<new value>}      (user changes an existing attribute)
 {"op":"RETRACT","id":"<existing id>"}                         (user withdraws something)
 {"op":"CONFIRM","id":"<existing id>"}
Only use values the user actually said. If nothing trackable is said, output {"ops": []}.

Example graph: (empty)
User: I want a Dell laptop under 60000 for programming.
{"ops":[{"op":"ADD_ASSUMPTION","id":"A1","label":"brand","value":"Dell"},{"op":"ADD_ASSUMPTION","id":"A2","label":"budget","value":60000},{"op":"ADD_ASSUMPTION","id":"A3","label":"purpose","value":"programming"}]}
Example graph: A1 [assumption|active] brand = Dell; A2 [assumption|active] budget = 60000
User: Let's go with the Dell Inspiron 15, 16GB RAM.
{"ops":[{"op":"ADD_ASSUMPTION","id":"A4","label":"ram_gb","value":16},{"op":"ADD_DECISION","id":"D1","label":"model","value":"Dell Inspiron 15","depends_on":["A1","A2","A4"],"constraints":[]}]}
Example graph: A1 [assumption|active] brand = Dell; D1 [decision|active] model = Dell Inspiron 15 <- A1
User: Actually I prefer HP instead.
{"ops":[{"op":"REVISE","id":"A1","value":"HP"}]}
"""

CHAT_SYSTEM = ("You are a friendly, helpful assistant in a chat. Answer naturally and concisely. "
               "If system notes tell you a decision became stale or a conflict was found, mention it plainly.")


def get_lm() -> QwenLM:
    global _lm
    if _lm is None:
        _lm = QwenLM(max_new_tokens=200)
    return _lm


def _graph_text(g: DependencyGraph) -> str:
    return "; ".join(
        f"{n['id']} [{n['type']}|{n['status']}] {n['label']} = {n['value']}"
        + (" <- " + ",".join(n["depends_on"]) if n["depends_on"] else "")
        for n in g.snapshot() if n["status"] != "retracted") or "(empty)"


def _num(v):
    if isinstance(v, str):
        s = v.replace(",", "").replace("₹", "").replace("£", "").replace("$", "").strip()
        try:
            f = float(s)
            return int(f) if f.is_integer() else f
        except ValueError:
            return v
    return v


def _val_grounded(label: str, value, text: str) -> bool:
    t = text.replace(",", "")
    t = re.sub(r"(\d)\s*k\b", lambda m: m.group(1) + "000", t, flags=re.I)
    return grounded(label, str(_num(value)).lower(), t)


def extract_ops(message: str, graph: DependencyGraph, evidence_gate: bool = True) -> OpList | None:
    lm = get_lm()
    prompt = f"Current graph: {_graph_text(graph)}\nUser: {message}\nJSON:"
    obj = parse_json(lm.generate(OPS_SYSTEM, [prompt])[0])
    raw = obj.get("ops") if isinstance(obj.get("ops"), list) else []

    existing = set(graph.g.nodes)
    labels = {graph.node(n).label.lower(): n for n in existing
              if graph.node(n).type == NodeType.ASSUMPTION and graph.status(n) != Status.RETRACTED}
    remap: dict[str, str] = {}
    used = set(existing)
    out: list[dict] = []

    def fresh(prefix: str) -> str:
        i = 1
        while f"{prefix}{i}" in used:
            i += 1
        used.add(f"{prefix}{i}")
        return f"{prefix}{i}"

    for op in raw:
        if not isinstance(op, dict):
            continue
        kind = op.get("op")
        if kind == "ADD_ASSUMPTION":
            label, value = str(op.get("label", "")).strip(), _num(op.get("value"))
            if not label or value in (None, ""):
                continue
            if evidence_gate and not _val_grounded(label, value, message):
                continue  # DARC evidence gate: value must be supported by the user's words
            if label.lower() in labels:                       # same attribute again -> revision, not duplicate
                nid = labels[label.lower()]
                if graph.value(nid) != value:
                    out.append({"op": "REVISE", "id": nid, "value": value})
                else:
                    out.append({"op": "CONFIRM", "id": nid})
                continue
            nid = fresh("A")
            remap[str(op.get("id"))] = nid
            labels[label.lower()] = nid
            out.append({"op": "ADD_ASSUMPTION", "id": nid, "label": label, "value": value})
        elif kind == "ADD_DECISION":
            label, value = str(op.get("label", "")).strip(), _num(op.get("value"))
            if not label:
                continue
            deps = [remap.get(d, d) for d in (op.get("depends_on") or [])]
            deps = [d for d in deps if d in used and d not in ("",)]
            nid = fresh("D")
            remap[str(op.get("id"))] = nid
            cons = []
            for d in deps:
                dl = (graph.node(d).label if d in graph.g else
                      next((o["label"] for o in out if o.get("id") == d), "")).lower()
                if isinstance(value, (int, float)) and any(w in dl for w in ("budget", "price", "max")):
                    cons.append({"type": "budget_total", "budget_id": d})
            out.append({"op": "ADD_DECISION", "id": nid, "label": label, "value": value,
                        "depends_on": deps, "constraints": cons})
        elif kind in ("REVISE", "RETRACT", "CONFIRM"):
            nid = remap.get(str(op.get("id")), str(op.get("id")))
            if nid not in graph.g:
                continue
            if kind == "REVISE":
                value = _num(op.get("value"))
                if value in (None, "") or graph.value(nid) == value:
                    continue
                if evidence_gate and not _val_grounded(graph.node(nid).label, value, message):
                    continue
                out.append({"op": "REVISE", "id": nid, "value": value})
            else:
                out.append({"op": kind, "id": nid})
    try:
        return parse_ops(json.dumps({"ops": out}))
    except Exception:
        return None


def chat_reply(history: list[dict], message: str, notes: str) -> str:
    lm = get_lm()
    turns = []
    for m in history[-8:]:
        who = "User" if m["role"] == "user" else "Assistant"
        turns.append(f"{who}: {m.get('content') or m.get('text', '')}")
    prompt = ("\n".join(turns) + f"\nUser: {message}\n"
              + (f"[System notes: {notes}]\n" if notes else "") + "Assistant:")
    return lm.generate(CHAT_SYSTEM, [prompt])[0].strip()


GROUNDED_CHAT_SYSTEM = (
    "You are DARC, an intelligent, helpful, domain-adaptive conversational assistant backed by a dependency-aware belief tracker.\n"
    "Follow these strict rules in every response:\n"
    "1. Respond directly and naturally to the user's latest message in the active domain (e.g., travel/trip planning, laptop shopping, dining, photography/event planning, or general Q&A).\n"
    "2. NEVER mention laptops, RAM, VRAM, GPUs, laptop brands (Dell/HP/Lenovo/ASUS), or college majors unless the active domain is explicitly 'laptop'.\n"
    "3. Ground all numbers, constraints, and status claims strictly in the provided [Grounded State & Reasoning Context]:\n"
    "   - If a [Budget Breakdown] is provided, explicitly state the total budget, each itemized expense amount, the total allocated amount, and the exact remaining budget (or exact over-budget amount).\n"
    "   - Do NOT invent currency symbols (₹, $, £, €) or 'per person' scope when Currency unit is 'none'.\n"
    "   - If a candidate has UNKNOWN or FAIL checks, never claim it meets all requirements.\n"
    "   - Never treat retracted/withdrawn or disputed items as active requirements.\n"
    "4. Keep your response concise (2-4 sentences), helpful, and include at most ONE natural follow-up question in the active domain. Never output internal node IDs like A1 or D1."
)


def generate_grounded_response(
    context_package: dict,
    history: list[dict] | None = None,
) -> dict:
    """Invoke Qwen2.5-1.5B-Instruct on the actual user-facing response path with DARC's grounded state context."""
    try:
        lm = get_lm()
        turns: list[str] = []
        active_domain = context_package.get("active_domain", "general")
        for m in (history or [])[-4:]:
            who = "User" if m.get("role") == "user" else "Assistant"
            txt = (m.get("content") or m.get("text") or "").strip()
            if not txt:
                continue
            # Filter out prior laptop turns if the user switched to a non-laptop domain
            if active_domain != "laptop" and re.search(r"\b(laptop|ram|vram|gpu|dell|lenovo|asus|college\s+major)\b", txt, re.I):
                continue
            turns.append(f"{who}: {txt}")

        ctx_lines = [
            "[Grounded State & Reasoning Context]",
            f"- Active Domain: {active_domain}",
            f"- Conversational Objective: {context_package.get('conversational_objective', 'ANSWER')}",
        ]
        if context_package.get("confirmed_facts"):
            ctx_lines.append(f"- Confirmed Facts & Constraints: {context_package['confirmed_facts']}")
        if context_package.get("preferences"):
            ctx_lines.append(f"- Preferences & Candidates: {context_package['preferences']}")
        if context_package.get("withdrawn_or_disputed"):
            ctx_lines.append(f"- Withdrawn / Disputed (not active): {context_package['withdrawn_or_disputed']}")
        if context_package.get("budget_breakdown_summary"):
            ctx_lines.append(f"- [Budget Breakdown]: {context_package['budget_breakdown_summary']}")
        if context_package.get("decision_evaluations"):
            ctx_lines.append(f"- Decision / Candidate Checks: {context_package['decision_evaluations']}")
        if context_package.get("required_grounding_notes"):
            ctx_lines.append(f"- Required Grounding Notes: {context_package['required_grounding_notes']}")

        history_block = ("\n".join(turns) + "\n") if turns else ""
        prompt = (
            f"{history_block}"
            f"{chr(10).join(ctx_lines)}\n"
            f"User: {context_package.get('user_text', '')}\n"
            "Assistant:"
        )
        raw_out = lm.generate(GROUNDED_CHAT_SYSTEM, [prompt])[0].strip()
        return {
            "lm_invoked": True,
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "prompt": prompt,
            "raw_output": raw_out,
        }
    except Exception as exc:
        return {
            "lm_invoked": False,
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "prompt": "",
            "raw_output": "",
            "error": str(exc),
        }


