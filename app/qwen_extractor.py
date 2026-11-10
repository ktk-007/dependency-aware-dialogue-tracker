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
        _lm = QwenLM(max_new_tokens=360)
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
    "You are DARC, a natural, intelligent, general-purpose conversational assistant backed by a dependency-aware belief and constraint tracker.\n"
    "Follow these core rules in every response:\n"
    "1. Converse naturally like a helpful AI assistant. Respond directly to the user's latest message, question, or instruction without forcing a rigid questionnaire.\n"
    "2. Topic Isolation: Stay strictly on the user's active topic. NEVER mention laptops, RAM, VRAM, GPUs, laptop brands, or college majors unless the user is actively discussing that topic.\n"
    "3. Grounding & Honesty:\n"
    "   - Ground every recommendation, comparison, and factual claim in [Grounded State & Reasoning Context].\n"
    "   - Distinguish confirmed user facts/constraints from soft preferences, tentative ideas, and unverified/UNKNOWN attributes.\n"
    "   - If [Accepted Offer to Execute] is present, perform that offered task directly and completely right now—do NOT ask for permission again.\n"
    "   - If [Budget Breakdown] is present, explicitly mention the total budget, EACH allocated item by name and amount, and the exact remaining (or overrun) amount.\n"
    "   - Never invent currency symbols (₹, $, £, €) or 'per person' scope when Currency unit is 'none'.\n"
    "   - If a candidate has UNKNOWN or FAIL checks, never claim it meets all requirements; state clearly what fails or cannot be verified yet.\n"
    "   - Never treat withdrawn or disputed items as active requirements.\n"
    "4. Concise & Complete Output: Aim for concise, complete responses (typically 3-5 sentences or up to 4 brief points—always finish cleanly without mid-sentence cutoff). Ask at most ONE relevant follow-up question only when helpful (never repeat a declined question, and do not force a follow-up question after general explanations). Never output internal IDs like A1 or D1."
)


_OFFER_JUDGE_SYSTEM = (
    "You classify how a user replied to a pending assistant offer.\n"
    "Output ONLY one label from: ACCEPT, DECLINE, AMBIGUOUS, UNRELATED.\n"
    "- ACCEPT: user agrees to proceed with the offered action ('yes', 'sure', 'go ahead', 'please do', 'that would help', 'ok').\n"
    "- DECLINE: user declines or skips the offer ('no', 'no thanks', 'skip that', 'not now', 'let's talk about prices instead').\n"
    "- AMBIGUOUS: reply is hesitant/unclear or asks which option is meant ('maybe', 'which one?', 'not sure').\n"
    "- UNRELATED: user asks an unrelated question or switches topic without accepting or declining."
)


def classify_offer_reply_lm(offer_description: str, user_reply: str) -> str | None:
    """Optional contextual LM classifier for nuanced replies to pending assistant offers."""
    try:
        lm = get_lm()
        prompt = f"Pending assistant offer: {offer_description}\nUser reply: {user_reply}\nLabel:"
        out = lm.generate(_OFFER_JUDGE_SYSTEM, [prompt])[0].strip().upper()
        for lbl in ("ACCEPT", "DECLINE", "AMBIGUOUS", "UNRELATED"):
            if lbl in out:
                return lbl
    except Exception:
        pass
    return None


def _is_relevant_history_turn(txt: str, active_domain: str) -> bool:
    if active_domain == "general":
        return False
    if active_domain != "laptop" and re.search(
        r"\b(laptop|ram|vram|gpu|dell|lenovo|asus|hp\s+(?:pavilion|envy)|college\s+major|coursework)\b", txt, re.I
    ):
        return False
    if active_domain == "laptop" and re.search(
        r"\b(thailand|bangkok|chiang\s+mai|phuket|boating|itinerary|trip\s+in\s+may|vacation|hotel)\b", txt, re.I
    ):
        return False
    return True


def generate_grounded_response(
    context_package: dict,
    history: list[dict] | None = None,
) -> dict:
    """Invoke Qwen2.5-1.5B-Instruct on the actual user-facing response path with DARC's grounded state context."""
    try:
        lm = get_lm()
        turns: list[str] = []
        active_domain = context_package.get("active_domain", "general")
        for m in (history or [])[-6:]:
            who = "User" if m.get("role") == "user" else "Assistant"
            txt = (m.get("content") or m.get("text") or "").strip()
            if not txt or not _is_relevant_history_turn(txt, active_domain):
                continue
            turns.append(f"{who}: {txt}")

        ctx_lines = [
            "[Grounded State & Reasoning Context]",
            f"- Active Domain: {active_domain}",
            f"- Conversational Objective: {context_package.get('conversational_objective', 'ANSWER')}",
        ]
        if active_domain != "general":
            if context_package.get("confirmed_facts"):
                ctx_lines.append(f"- Confirmed User Facts & Hard Constraints: {context_package['confirmed_facts']}")
            if context_package.get("preferences"):
                ctx_lines.append(f"- Soft Preferences & Tentative / Undecided Ideas: {context_package['preferences']}")
            if context_package.get("withdrawn_or_disputed"):
                ctx_lines.append(f"- Withdrawn / Disputed (NOT active): {context_package['withdrawn_or_disputed']}")
            if context_package.get("budget_breakdown_summary"):
                ctx_lines.append(f"- [Budget Breakdown]: {context_package['budget_breakdown_summary']}")
            if context_package.get("decision_evaluations"):
                ctx_lines.append(f"- [Decision / Candidate Checks]: {context_package['decision_evaluations']}")
        if context_package.get("accepted_offer"):
            ctx_lines.append(f"- [Accepted Offer to Execute Directly]: {context_package['accepted_offer']}")
        if context_package.get("pending_conflict_or_clarification"):
            ctx_lines.append(f"- [Conflict / Clarification Needed]: {context_package['pending_conflict_or_clarification']}")
        if context_package.get("policy_guidance"):
            ctx_lines.append(f"- Policy Guidance: {context_package['policy_guidance']}")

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


