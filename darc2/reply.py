"""Grounded replies.

The host reply may come from an LLM, but it is checked against committed state.
If it repeats a superseded value, ignores a violation / question the engine
raised, or presents a hypothetical as fact, it is replaced by the deterministic
template reply. The graph and the answer cannot silently diverge.
"""
from __future__ import annotations

import re

from .prefs import tokens
from .types import Kind, Status, fmt_num, to_number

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
        elif op == "PREFER":
            lines.append(f"Noted a preference (a soft preference, not a requirement): {e['after']}.")
        elif op == "PREFER_SCOPED":
            lines.append(f"Noted a preference that applies only in its own context: {e['after']}.")
        elif op == "PREFER_CHANGE":
            lines.append(f"Preference updated: {e['before']}  →  {e['after']}. The earlier one is kept in history.")
        elif op == "PREFER_CONFLICT":
            lines.append(f"Preference not applied yet, it conflicts with an earlier one: {e['after']}.")
        elif op == "PREFER_RESOLVE":
            lines.append(f"Preference conflict resolved: keeping {e['after']}.")
        elif op == "PREFER_MISMATCH":
            lines.append(f"Heads up (soft): {e['after']}.")
        elif op == "PREFER_TRADEOFF":
            lines.append(f"Noted a trade-off between preferences: {e['after']}.")
        elif op == "RESOLVE":
            lines.append(f"Dispute resolved: keeping {e['after']}.")
        elif op == "DISCARD":
            lines.append(f"Discarded: {e['before']}.")
    for nid, why in tr.impact.get("newly_stale", {}).items():
        lines.append(f"Needs re-check: {lab(nid)}: {'; '.join(why)}.")
    for nid, cids in tr.impact.get("newly_violated", {}).items():
        if g.nodes[nid].kind == Kind.CONSTRAINT:
            info = tr.flags["constraints"].get(nid, {})
            tot = f" (current total {fmt_num(info['total'])})" if info.get("total") is not None else ""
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


def _verify_with_nli(engine, tr, text: str) -> list[str]:
    """Each declarative sentence of the reply is tested against the most related committed statements.
    A contradiction fails the reply. Questions and sentences with no related statement are not tested."""
    from .engine import CONFLICT_TAU
    from .verifier import NullVerifier, split_sentences
    v = engine.verifier
    if isinstance(v, NullVerifier):
        return []
    live = engine._live_sentences()
    if not live:
        return []
    # a sentence about a what-if value is not a claim about committed state, so it is not tested against it
    hypo = set()
    for n in engine.g.nodes.values():
        if n.status == Status.HYPOTHETICAL:
            x = to_number(n.bound if n.kind == Kind.CONSTRAINT else n.value)
            if x is not None:
                hypo.add(x)
    # items the engine itself flags as violating / stale are exactly what a good reply should talk about:
    # a sentence reporting them is not a contradiction of the state
    flagged = engine.g.flags()
    reported = set(flagged["violated"]) | set(flagged["stale"])
    for ids in flagged["violated"].values():
        reported |= set(ids)
    rep_nums = set()
    for nid in reported:
        n = engine.g.nodes.get(nid)
        if n is not None:
            x = to_number(n.bound if n.kind == Kind.CONSTRAINT else n.value)
            if x is not None:
                rep_nums.add(x)
    live = [(nid, prem) for nid, prem in live if nid not in reported]
    if not live:
        return []
    pairs, meta = [], []
    for sent in split_sentences(text):
        if sent.endswith("?"):
            continue
        if rep_nums and rep_nums & {to_number(m.replace(",", "")) for m in re.findall(r"\d[\d,]*(?:\.\d+)?", sent)}:
            continue
        if hypo and hypo & {to_number(m.replace(",", "")) for m in re.findall(r"\d[\d,]*(?:\.\d+)?", sent)}:
            continue
        st = tokens(sent)
        ranked = sorted(live, key=lambda t: -len(tokens(t[1]) & st))
        for nid, prem in ranked[:3]:
            shared = tokens(prem) & st
            if len(shared) >= 2 or any(t.isdigit() for t in shared):
                pairs.append((prem, sent))
                meta.append((nid, sent))
    issues = []
    for cid in flagged["violated"]:
        c = engine.g.nodes.get(cid)
        if c is None or c.kind != Kind.CONSTRAINT or not c.alias:
            continue
        for sent in split_sentences(text):
            for m in re.finditer(re.escape(c.alias.lower()) + r"\W+(?:\w+\W+){0,3}?(\d[\d,]*(?:\.\d+)?)", sent.lower()):
                x = to_number(m.group(1).replace(",", ""))
                if x is not None and x != c.bound and x in rep_nums:
                    issues.append(f"states the {c.alias} as {m.group(1)}, but it is {fmt_num(c.bound)}")
    if pairs:
        for (nid, sent), (prem, _), r in zip(meta, pairs, v.relations(pairs)):
            if not r:
                continue
            tr.verifier.append({"task": "reply", "premise": prem, "hypothesis": sent,
                                "scores": {k: round(x, 3) for k, x in r.items()}})
            if r["contradiction"] >= CONFLICT_TAU:
                issues.append(f"contradicts tracked state ({nid}): \"{sent[:80]}\"")
    return issues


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
            issues.append(f"mentions superseded value {fmt_num(x)}")
    lowered = text.lower()
    if tr.clarifications and "?" not in text:
        issues.append("did not ask the clarifying question")
    elif tr.clarifications:
        # the question has to be about what is unclear, not a generic follow-up
        template_words = {"firm", "change", "still", "just", "thinking", "nothing", "been", "changed", "yet", "about"}
        topic = set()
        for c in tr.clarifications:
            topic |= tokens(c if isinstance(c, str) else str(c.get("text", c)))
        topic -= template_words
        qs = [x for x in re.split(r"(?<=[.!?])\s+", text) if x.strip().endswith("?")]
        if topic and qs and not any(tokens(q) & topic for q in qs):
            issues.append("asked a generic question instead of the clarifying one")
    # A reply must engage with what the engine says changed. "Engage" is tested against the state's own words
    # (the affected item's attribute / value tokens), never against a hand-written keyword list.
    said = tokens(text)

    def engages(ids) -> bool:
        words = set()
        for i in ids:
            if i in g.nodes:
                words |= tokens(g.nodes[i].label) | tokens(str(g.nodes[i].alias or ""))
        return not words or bool(words & said)

    if tr.impact.get("newly_violated"):
        ids = list(tr.impact["newly_violated"]) + [c for v in tr.impact["newly_violated"].values() for c in v]
        if not engages(ids):
            issues.append("ignored a newly violated limit")
    if tr.impact.get("newly_stale"):
        if not engages(list(tr.impact["newly_stale"])):
            issues.append("ignored newly stale decisions")
    for n in g.nodes.values():
        if n.status == Status.HYPOTHETICAL and re.search(r"\b(is now|has been (set|changed)|updated to)\b.*" + re.escape(str(n.value)), lowered):
            issues.append("presented a hypothetical as committed")
    issues += _verify_with_nli(engine, tr, text)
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
