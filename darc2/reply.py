"""Grounded replies.

The host reply may come from an LLM, but it is checked against committed state.
If it repeats a superseded value, ignores a violation / question the engine
raised, or presents a hypothetical as fact, it is replaced by the deterministic
template reply. The graph and the answer cannot silently diverge.
"""
from __future__ import annotations

import re

from .types import Kind, Status, to_number

_NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def _nums(text: str) -> set[float]:
    out = set()
    for m in _NUM.findall(text or ""):
        v = to_number(m)
        if v is not None:
            out.add(v)
    return out


def change_summary(engine, tr) -> str:
    g = engine.g
    lab = lambda i: g.nodes[i].label if i in g.nodes else str(i)
    lines = []
    for e in tr.events:
        op, nid = e["op"], e["node_id"]
        if op == "ADD":
            lines.append(f"Noted: {e['after']}.")
        elif op == "REVISE":
            lines.append(f"Updated: {e['before']}  →  {e['after']}.")
        elif op == "CORRECT":
            lines.append(f"Corrected: {e['before']} was wrong; now {e['after']}.")
        elif op == "CONTRADICT":
            lines.append(f"Conflict kept on record: {e['before']}  vs  {e['after']}.")
        elif op == "RETRACT":
            lines.append(f"Withdrawn: {e['before']}.")
        elif op == "STAGE":
            lines.append(f"Decision {lab(nid)}: {e['before']} → {e['after']}.")
        elif op == "DISPLACE":
            lines.append(f"No longer selected: {e['before']}  ({e['note']}).")
        elif op == "HYPOTHESIZE":
            lines.append(f"Exploring (not committed): {e['after']}.")
        elif op == "ADOPT":
            lines.append(f"Adopted into committed state: {e['before']}.")
        elif op == "CONFIRM":
            lines.append(f"Confirmed: {e['after']}.")
        elif op == "RESOLVE":
            lines.append(f"Dispute resolved: keeping {e['after']}.")
        elif op == "DISCARD":
            lines.append(f"Discarded: {e['before']}.")
    for nid, why in tr.impact.get("newly_stale", {}).items():
        lines.append(f"Needs re-check: {lab(nid)}: {'; '.join(why)}.")
    for nid, cids in tr.impact.get("newly_violated", {}).items():
        if g.nodes[nid].kind == Kind.CONSTRAINT:
            info = tr.flags["constraints"].get(nid, {})
            tot = f" (current total {info['total']:g})" if info.get("total") is not None else ""
            lines.append(f"Constraint violated: {lab(nid)}{tot}.")
        else:
            lines.append(f"Violates {', '.join(cids)}: {lab(nid)}.")
    for nid in tr.impact.get("cleared_violations", []):
        lines.append(f"Resolved: {lab(nid)} no longer violates a constraint.")
    for cid in tr.impact.get("unverifiable", []):
        ids = tr.flags["constraints"][cid]["uncertain"]
        lines.append(f"Cannot verify {lab(cid)} while {', '.join(ids)} is disputed.")
    for w in tr.whatif:
        bits = []
        if w.get("constraints_broken"):
            bits.append("would break " + ", ".join(lab(c) for c in w["constraints_broken"]))
        if w.get("constraints_fixed"):
            bits.append("would resolve " + ", ".join(lab(c) for c in w["constraints_fixed"]))
        if w.get("newly_stale"):
            bits.append("would make stale: " + ", ".join(v["label"] for v in w["newly_stale"].values()))
        lines.append(f"If so ({w['label']}): " + ("; ".join(bits) if bits else "no committed decision or constraint is affected") + ".")
    for q in tr.clarifications:
        lines.append(q)
    rejects = [d for d in tr.diagnostics if getattr(d, "level", "") == "reject"]
    if rejects:
        lines.append(f"({len(rejects)} proposed change(s) rejected: " + "; ".join(d.code for d in rejects) + ".)")
    return "\n".join(lines) if lines else "Nothing in that message changes the tracked state."


def check_reply(engine, tr, text: str) -> dict:
    g = engine.g
    issues: list[str] = []
    current: set[float] = set()
    stale_vals: set[float] = set()
    for n in g.nodes.values():
        if n.status in (Status.ACTIVE, Status.DISPUTED):
            for v in (n.bound if n.kind == Kind.CONSTRAINT else n.value, ):
                x = to_number(v)
                if x is not None:
                    current.add(x)
    for n in g.nodes.values():
        if n.status in (Status.ACTIVE, Status.DISPUTED) and len(n.history) > 1:
            for h in n.history[:-1]:
                x = to_number(h.value)
                if x is not None:
                    stale_vals.add(x)
    allowed = current | _nums(tr.user_text)
    # an old value may be mentioned when the reply also gives the new one ("changed from 80 to 120")
    reply_nums = _nums(text)
    for e in tr.events:
        if e["op"] in ("REVISE", "CORRECT") and (_nums(str(e["after"])) & reply_nums):
            allowed |= _nums(str(e["before"]))
    for x in reply_nums:
        if x in stale_vals and x not in allowed:
            issues.append(f"mentions superseded value {x:g}")
    lowered = text.lower()
    if tr.clarifications and "?" not in text:
        issues.append("did not ask the clarifying question")
    if tr.impact.get("newly_violated") and not re.search(r"violat|exceed|over|conflict|break|limit|budget|constraint|too", lowered):
        issues.append("ignored a newly violated constraint")
    if tr.impact.get("newly_stale") and not re.search(r"stale|re-?check|affect|depend|outdated|no longer|review|update", lowered):
        issues.append("ignored newly stale decisions")
    for n in g.nodes.values():
        if n.status == Status.HYPOTHETICAL and re.search(r"\b(is now|has been (set|changed)|updated to)\b.*" + re.escape(str(n.value)), lowered):
            issues.append("presented a hypothetical as committed")
    return {"ok": not issues, "issues": issues}


def build_reply(engine, tr) -> None:
    template = change_summary(engine, tr)
    text, source = template, "template"
    be = engine.backend
    if be is not None and hasattr(be, "reply"):
        try:
            cand = be.reply(tr.user_text, tr.state_context, template, engine.chat[-4:])
        except Exception as exc:
            tr.errors.append(f"reply_error: {type(exc).__name__}: {exc}")
            cand = None
        if cand:
            chk = check_reply(engine, tr, cand)
            tr.reply_check = chk
            if chk["ok"]:
                text, source = cand.strip(), "llm"
            else:
                source = "template (LLM reply failed grounding check)"
    if source == "template":
        tr.reply_check = tr.reply_check or check_reply(engine, tr, template)
    tr.reply, tr.reply_source = text, source
