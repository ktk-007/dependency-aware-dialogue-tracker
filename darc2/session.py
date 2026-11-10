"""DarcSession: the plugin layer.

A normal chat model stays the conversational voice. DARC sits around it:

    user text ─► DARC engine (state, preferences, flags) ─► prompt for the model (state + what must be said)
              ◄─ checked reply ◄─ grounding check ◄─ model reply (one regeneration, then a template as last resort)

Use it with any chat function:

    import darc2
    session = darc2.wrap(my_chat_fn)            # my_chat_fn(messages: list[dict]) -> str
    result = session.turn("Actually make the budget 120000")
    result.reply, result.tags, session.snapshot()

Already have a bot and only want the safety net? Call `session.observe(text)` before your bot and
`session.guard(trace, draft)` on its draft.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

from .backends import FnLLM, HeuristicBackend, HybridExtractor, LLMExtractor
from .engine import DarcEngine, TurnTrace
from .reply import change_summary, check_reply
from .types import Kind, Status, jsonable, norm, to_number

BOT_SYSTEM = """You are a friendly, capable assistant in a normal conversation. Answer whatever the user asks, as you usually would.

A separate system tracks the conversation's state. It is authoritative. When it contradicts your memory of the chat, trust it.
{state_block}
Rules for using it:
- Quote tracked values exactly. Never use a value marked as replaced; if you mention a change, give the new value.
- Preferences are soft guidance for personalising or ranking. Never present them as facts or as requirements.
- Items marked HYPOTHETICAL are what-ifs, not decisions. Do not describe them as done.
- Anything listed under REQUIRED must appear in your reply, in your own natural words. Paraphrase it. Never copy the wording of the state notes (for example 'Preview only'), and never show ids such as F1 or C2.
- Be brief unless the user asks for depth. No lists of internal ids."""

OFFLINE_NOTICE = ("(No language model is attached, so I can only track state right now. "
                  "Start Ollama and choose a model in the sidebar to chat freely.)")


@dataclass
class TurnResult:
    reply: str
    source: str                       # llm | llm (regenerated) | template (...) | offline
    trace: TurnTrace
    baseline_reply: Optional[str] = None
    seconds: float = 0.0
    llm_calls: int = 0
    notes: list = field(default_factory=list)

    @property
    def tags(self) -> list:
        return self.trace.tags

    @property
    def kind(self) -> str:
        return self.trace.kind

    @property
    def asks(self) -> list:
        return self.trace.asks


class DarcSession:
    def __init__(self, llm=None, extractor=None, system_prompt: str = BOT_SYSTEM, max_history: int = 12,
                 label: str = "", verifier=None) -> None:
        self.llm = llm
        self.system_prompt = system_prompt
        self.max_history = max_history
        self.label = label or (getattr(llm, "name", "") if llm else "offline")
        if extractor is None:
            fallback = HeuristicBackend()
            extractor = HybridExtractor(LLMExtractor(llm), fallback) if llm is not None else fallback
        self.extractor = extractor
        self.engine = DarcEngine(extractor, make_replies=False, verifier=verifier)
        self.messages: list[dict] = []          # the real conversation, as the model sees it
        self.baseline: list[dict] = []          # the same conversation with no DARC, for comparison
        self.results: list[TurnResult] = []
        self.created = time.time()

    # ================================================================ public API
    def set_llm(self, llm, label: str = "") -> None:
        """Swap the chat model mid-conversation; state is kept."""
        self.llm = llm
        self.label = label or (getattr(llm, "name", "") if llm else "offline")
        self.extractor = HybridExtractor(LLMExtractor(llm), HeuristicBackend()) if llm is not None else HeuristicBackend()
        self.engine.backend = self.extractor
        if hasattr(self.extractor, "bind"):
            self.extractor.bind(self.engine)

    def set_verifier(self, verifier) -> None:
        from .verifier import NullVerifier
        self.engine.verifier = verifier or NullVerifier()

    def observe(self, user_text: str) -> TurnTrace:
        """Update DARC state from a message without producing a reply."""
        return self.engine.process_turn(user_text)

    def context(self, trace: TurnTrace) -> str:
        """The block to add to ANY bot's prompt: tracked state, relevant preferences, what changed, what is required."""
        return self._state_block(trace)

    def guard(self, trace: TurnTrace, draft: str) -> tuple[str, str, dict]:
        """Check a draft reply from ANY bot against committed state; fall back to a template if it fails."""
        chk = check_reply(self.engine, trace, draft)
        if chk["ok"]:
            return draft.strip(), "llm", chk
        return change_summary(self.engine, trace), "template (draft failed grounding check)", chk

    def turn(self, user_text: str, compare: bool = False) -> TurnResult:
        t0 = time.time()
        tr = self.observe(user_text)
        text, source, calls, notes = self._compose(tr, user_text)
        tr.reply, tr.reply_source = text, source
        tr.reply_check = check_reply(self.engine, tr, text)
        base = None
        if compare and self.llm is not None:
            try:
                self.baseline.append({"role": "user", "content": user_text})
                base = self.llm.chat([{"role": "system", "content": "You are a helpful assistant."}] +
                                     self.baseline[-self.max_history:])
                self.baseline.append({"role": "assistant", "content": base})
            except Exception as exc:                      # noqa: BLE001
                notes.append(f"baseline_error: {exc}")
        self.messages += [{"role": "user", "content": user_text}, {"role": "assistant", "content": text}]
        if self.engine.chat:
            self.engine.chat[-1] = (user_text, text)
        tr.errors.extend(n for n in notes if "error" in n)
        res = TurnResult(text, source, tr, base, round(time.time() - t0, 3), calls, notes)
        self.results.append(res)
        return res

    # ================================================================ composing the reply
    def _required(self, tr: TurnTrace) -> list[str]:
        req = []
        for a in tr.asks:
            req.append(f"Ask the user exactly this (in your own words, but keep the meaning): {a['text']}")
        for nid, why in tr.impact.get("newly_stale", {}).items():
            n = self.engine.g.nodes[nid]
            req.append(f"Tell the user the decision \"{n.label}\" may no longer hold because: {'; '.join(why)}.")
        for nid, cids in tr.impact.get("newly_violated", {}).items():
            n = self.engine.g.nodes[nid]
            req.append(f"Tell the user \"{n.label}\" now breaks a limit ({', '.join(cids)}).")
        for w in tr.whatif:
            req.append(f"Preview only, nothing is committed: {w['label']} -> "
                       + (", ".join(filter(None, [("would break " + ", ".join(w.get("constraints_broken", []))) if w.get("constraints_broken") else "",
                                                  ("would resolve " + ", ".join(w.get("constraints_fixed", []))) if w.get("constraints_fixed") else "",
                                                  ("would make stale: " + ", ".join(v["label"] for v in w.get("newly_stale", {}).values())) if w.get("newly_stale") else ""]))
                          or "no committed decision or limit is affected"))
        for cid in tr.impact.get("unverifiable", []):
            req.append("A limit cannot be verified while a value is disputed. Say so.")
        return req

    def _state_block(self, tr: TurnTrace) -> str:
        parts = [f"\nTRACKED STATE:\n{tr.state_context}"]
        used = [p for p in tr.prefs_used]
        if used:
            parts.append("RELEVANT PREFERENCES for this message (soft guidance):\n" +
                         "\n".join(f"- [{p['id']}] {p['label']}" for p in used))
        summ = change_summary(self.engine, tr)
        if tr.events or tr.asks or tr.whatif:
            parts.append(f"WHAT JUST CHANGED (convey it naturally):\n{summ}")
        req = self._required(tr)
        if req:
            parts.append("REQUIRED in your reply:\n" + "\n".join(f"- {r}" for r in req))
        return "\n".join(parts) + "\n"

    def _messages(self, tr: TurnTrace, user_text: str) -> list[dict]:
        sys = self.system_prompt.replace("{state_block}", self._state_block(tr)) if "{state_block}" in self.system_prompt \
            else self.system_prompt + self._state_block(tr)
        return [{"role": "system", "content": sys}] + self.messages[-self.max_history:] + \
               [{"role": "user", "content": user_text}]

    def _compose(self, tr: TurnTrace, user_text: str):
        notes: list[str] = []
        template = change_summary(self.engine, tr)
        has_state = bool(tr.events or tr.asks or tr.whatif or tr.impact.get("newly_stale") or tr.impact.get("newly_violated"))
        if self.llm is None:
            return (template if has_state else OFFLINE_NOTICE,
                    "template (offline: no language model)" if has_state else "offline", 0, notes)
        msgs = self._messages(tr, user_text)
        calls = 0
        try:
            draft = (self.llm.chat(msgs) or "").strip()
            calls += 1
        except Exception as exc:                                  # noqa: BLE001
            notes.append(f"llm_error: {type(exc).__name__}: {exc}")
            return template if has_state else f"(language model unavailable: {exc})", "template (llm error)", calls, notes
        chk = check_reply(self.engine, tr, draft)
        if chk["ok"] and draft:
            return draft, "llm", calls, notes
        notes.append("first draft failed grounding: " + "; ".join(chk["issues"] or ["empty reply"]))
        retry = msgs + [{"role": "assistant", "content": draft},
                        {"role": "user", "content": "That reply was rejected by the state checker: "
                         + "; ".join(chk["issues"] or ["it was empty"]) + ". Rewrite it so it is consistent with the tracked "
                         "state and includes everything under REQUIRED. Reply with the new message only."}]
        try:
            draft2 = (self.llm.chat(retry) or "").strip()
            calls += 1
            chk2 = check_reply(self.engine, tr, draft2)
            if chk2["ok"] and draft2:
                return draft2, "llm (regenerated once)", calls, notes
            notes.append("second draft failed grounding: " + "; ".join(chk2["issues"] or ["empty reply"]))
        except Exception as exc:                                  # noqa: BLE001
            notes.append(f"llm_error: {type(exc).__name__}: {exc}")
        return (template if has_state else draft or template), "template (model reply failed grounding twice)", calls, notes

    # ================================================================ snapshot for UIs
    def _flat_memory(self) -> dict:
        """What a typical overwrite-style slot tracker would hold after the same proposals (no history, no
        flags, no scope, hypotheticals and hedges applied as if real)."""
        kv: dict[str, Any] = {}
        g = self.engine.g
        for tr in self.engine.traces:
            for p in tr.proposals:
                op, kind = p["op"], p["kind"]
                sub = "" if p["subject"] in ("", "_") else p["subject"] + "."
                attr = p["attribute"] or ""
                if op == "PREFER":
                    kv[f"pref: {p['value']}"] = p["polarity"]
                    continue
                if p.get("target") and not attr and p["target"] in g.nodes:
                    n = g.nodes[p["target"]]
                    sub, attr = ("" if n.subject in ("", "_") else n.subject + "."), n.attribute
                key = f"{sub}{attr}"
                if op == "RETRACT":
                    kv.pop(key, None)
                elif kind == "DECISION" and op in ("ADD", "DECIDE", "REVISE", "CORRECT", "CONFIRM"):
                    if (p.get("stage") or "") in ("SELECTED", "CONFIRMED", "COMMITTED") or op in ("DECIDE", "CONFIRM"):
                        kv[f"decision: {attr}"] = p["value"]
                elif kind == "CONSTRAINT" and p.get("bound") is not None:
                    nm = key if key not in ("*", "") else (p.get("alias") or "limit")
                    kv[f"{nm} {p['comparator']}"] = p["bound"]
                elif op in ("ADD", "REVISE", "CORRECT", "CONTRADICT", "HYPOTHESIZE") and p.get("value") is not None:
                    kv[key] = p["value"]
        return kv

    def snapshot(self) -> dict:
        g, eng = self.engine.g, self.engine
        f = g.flags()
        stale_edges = set()
        for e in g.edges:
            if e.dst in f["stale"] and e.relation != "conflicts_with":
                u = g.nodes.get(e.src)
                if u and (u.version > e.seen_version or u.status in (Status.RETRACTED, Status.DISPUTED)):
                    stale_edges.add((e.src, e.dst))
        nodes = []
        for nid, n in g.nodes.items():
            ops = [h.op for h in n.history]
            if n.status == Status.ACTIVE and any(o in ("REVISE", "CORRECT") for o in ops):
                display = "revised"
            elif n.status == Status.DISPUTED:
                display = "contradicted"
            else:
                display = n.status.value.lower()
            nodes.append({
                "id": nid, "kind": n.kind.value, "subject": n.subject, "attribute": n.attribute, "value": n.value,
                "unit": n.unit, "label": n.label, "status": n.status.value.lower(), "display": display,
                "stage": n.stage.value if n.stage else None, "group": n.group, "version": n.version,
                "scope": n.scope, "alias": n.alias, "certainty": n.certainty, "created_turn": n.created_turn,
                "comparator": n.comparator, "bound": n.bound, "aggregate": n.aggregate,
                "stale": f["stale"].get(nid, []), "violated_by": f["violated"].get(nid, []),
                "history": [{"turn": h.turn, "value": h.value, "unit": h.unit, "op": h.op, "reason": h.reason,
                             "wrong": h.wrong} for h in n.history],
                "whatif": g.whatif.get(nid),
            })
        traces = []
        for tr in eng.traces:
            traces.append({
                "turn": tr.turn, "user": tr.user_text, "reply": tr.reply, "source": tr.reply_source, "kind": tr.kind,
                "tags": tr.tags, "asks": tr.asks, "classifier": tr.decisions, "prefs_used": tr.prefs_used,
                "check": tr.reply_check, "errors": tr.errors, "raw_output": tr.raw_output, "verifier": tr.verifier,
                "diagnostics": [jsonable(d) for d in tr.diagnostics if d.level != "info"],
                "impact": {"newly_stale": tr.impact.get("newly_stale", {}), "newly_violated": tr.impact.get("newly_violated", {}),
                           "cleared_stale": tr.impact.get("cleared_stale", []), "cleared_violations": tr.impact.get("cleared_violations", [])},
                "whatif": tr.whatif})
        flat = self._flat_memory()
        stale_dec = [n for n in nodes if n["stale"] and n["kind"] == "DECISION"]
        counts = {
            "facts": sum(1 for n in nodes if n["kind"] in ("FACT",) and n["status"] in ("active", "disputed")),
            "assumptions": sum(1 for n in nodes if n["kind"] == "ASSUMPTION" and n["status"] in ("active", "disputed")),
            "constraints": sum(1 for n in nodes if n["kind"] == "CONSTRAINT" and n["status"] in ("active", "disputed")),
            "decisions": sum(1 for n in nodes if n["kind"] == "DECISION" and n["status"] == "active"),
            "dependencies": sum(1 for e in g.edges if e.relation != "conflicts_with"),
            "stale": len(f["stale"]), "violated": len(f["violated"]),
            "disputed": sum(1 for n in nodes if n["status"] == "disputed"),
            "preferences": len(eng.prefs.active()),
            "versions": sum(len(n["history"]) for n in nodes),
        }
        return {
            "turn": g.turn, "nodes": nodes,
            "edges": [{"src": e.src, "dst": e.dst, "relation": e.relation, "evidence": e.evidence,
                       "stale": (e.src, e.dst) in stale_edges} for e in g.edges],
            "constraints": f["constraints"], "conflicts": f["conflicts"],
            "events": [jsonable(e) for e in g.events], "traces": traces,
            "preferences": eng.prefs.to_list(), "flat_memory": flat, "counts": counts,
            "stale_decisions": [{"id": n["id"], "label": n["label"], "why": n["stale"]} for n in stale_dec],
            "backend": self.label, "verifier": getattr(eng.verifier, "name", "none"), "state_text": eng.state_text(),
        }


def wrap(chat_fn=None, *, llm=None, extractor=None, verifier=None, system_prompt: str = BOT_SYSTEM) -> DarcSession:
    """darc2.wrap(fn) puts DARC around any `fn(messages) -> str`. With no arguments it runs offline (state only)."""
    if llm is None and chat_fn is not None:
        llm = FnLLM(chat_fn)
    return DarcSession(llm=llm, extractor=extractor, system_prompt=system_prompt, verifier=verifier)
