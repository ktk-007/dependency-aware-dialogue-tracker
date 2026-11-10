"""DARC V2 engine.

Pipeline (each stage is recorded in the TurnTrace, nothing is hidden):
  user text -> backend.propose -> raw output -> schema.parse_operations
  -> validate -> classify/resolve identity -> apply to graph -> derive flags
  -> state context -> reply -> grounding check

The language model proposes meaning. This module enforces integrity.
"""
from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from .graph import DependencyGraph, ckey
from .prefs import PreferenceStore
from .schema import parse_operations
from .repair import repair
from .verifier import NullVerifier, decide_act, sentence_of
from .types import (Diagnostic, Kind, Node, Op, Proposal, SELECTED_STAGES, Stage, Status,
                    Version, fmt_num, jsonable, norm, same_entity, same_value, to_number)

CORRECTION_CUES = re.compile(
    r"\b(actually|i meant|i mean|sorry|my bad|my mistake|wrong|mistake|typo|correction|"
    r"that'?s incorrect|that was incorrect|scratch that|should have been|should be)\b", re.I)
CONTRADICT_CUES = re.compile(
    r"\b(but (earlier|before|you said|i said|we said)|conflict\w*|contradict\w*|inconsistent|"
    r"at the same time)\b", re.I)
HEDGE_CUES = re.compile(
    r"\b(maybe|perhaps|might|may be|could be|could we|i think|i guess|i suppose|not sure|unsure|probably|possibly|"
    r"around|roughly|approximately|something like|or so|thinking (?:of|about)|leaning|wondering|i'?m torn|"
    r"kind of|sort of|hmm+|not certain)\b", re.I)
DEICTIC = re.compile(
    r"^(?:the\s+)?(?P<w>it|that|this|that one|this one|one|either(?: one)?|whichever(?: one)?|(?:the )?other(?: one| option)?|"
    r"(?:cheap(?:er|est)?|less expensive|least expensive|more expensive|most expensive|pricier|priciest|costlier|costliest|"
    r"lowest|highest|better|best|bigger|biggest|smaller|smallest|faster|fastest|newer|newest|older|oldest|lighter|lightest|"
    r"first|second|third|last|latter|former)(?: one| option| choice)?)$", re.I)
# degree words whose direction on a quantity is unambiguous in ordinary English (grammar, not a domain)
LOWER_WORDS = {"cheaper", "cheapest", "cheap", "lowest", "smaller", "smallest", "lighter", "lightest",
               "less expensive", "least expensive", "shorter", "shortest"}
HIGHER_WORDS = {"more expensive", "most expensive", "pricier", "priciest", "costlier", "costliest", "highest",
                "bigger", "biggest", "larger", "largest", "heavier", "heaviest", "longer", "longest"}
CHANGE_CUES = re.compile(
    r"\b(change|changed|changing|switch|switching|instead|now|update|updated|make it|move (it )?to|"
    r"raise|lower|increase|decrease|bump|upgrade|downgrade|from .{1,30} to)\b", re.I)


ACT_TAU = 0.5          # min probability for the verifier's act label to be used instead of the regex cues
CONFLICT_TAU = 0.90    # min NLI contradiction probability to declare a semantic conflict between two items


@dataclass
class TurnTrace:
    turn: int
    user_text: str
    raw_output: str = ""
    proposals: list = field(default_factory=list)
    diagnostics: list = field(default_factory=list)      # parse + validation + rejections
    decisions: list = field(default_factory=list)        # classifier / reclassification records
    events: list = field(default_factory=list)           # committed graph events this turn
    whatif: list = field(default_factory=list)
    clarifications: list = field(default_factory=list)
    verifier: list = field(default_factory=list)         # every neural judgement used this turn (task, input, scores)
    prefs_used: list = field(default_factory=list)       # preferences retrieved for this message (why they influenced the reply)
    asks: list = field(default_factory=list)             # structured clarifications {type, text, nodes}
    tags: list = field(default_factory=list)             # what the turn did, for the chat UI
    kind: str = "chat"                                   # change_of_mind | correction | contradiction | ambiguous | ...
    impact: dict = field(default_factory=dict)           # newly stale / violated / cleared
    flags: dict = field(default_factory=dict)
    state_context: str = ""
    reply: str = ""
    reply_source: str = ""
    reply_check: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return jsonable(self)


class DarcEngine:
    def __init__(self, backend=None, make_replies: bool = True, verifier=None) -> None:
        self.verifier = verifier or NullVerifier()
        self._cur: Optional[TurnTrace] = None
        self._act_cache: dict = {}
        self.g = DependencyGraph()
        self.prefs = PreferenceStore()
        self.backend = backend
        self.make_replies = make_replies
        self.traces: list[TurnTrace] = []
        self.chat: list[tuple[str, str]] = []
        self._prev = {"stale": {}, "violated": {}}
        if backend is not None and hasattr(backend, "bind"):
            backend.bind(self)

    # ================================================================ public API
    def process_turn(self, user_text: str) -> TurnTrace:
        tr = TurnTrace(turn=self.g.turn + 1, user_text=user_text)
        raw: Any = ""
        if self.backend is not None:
            try:
                raw = self.backend.propose(user_text, self.state_text(), self.chat[-4:])
            except Exception as exc:  # backend failure must be visible, not fatal
                tr.errors.append(f"backend_error: {type(exc).__name__}: {exc}")
        return self.ingest(raw, user_text, tr)

    def ingest(self, raw: Any, user_text: str = "", tr: Optional[TurnTrace] = None) -> TurnTrace:
        g = self.g
        g.turn += 1
        if tr is None:
            tr = TurnTrace(turn=g.turn, user_text=user_text)
        tr.raw_output = raw if isinstance(raw, str) else json.dumps(raw, default=str)
        ev0 = len(g.events)

        if raw in ("", None, [], {}):
            props, diags = [], [Diagnostic("info", "no_operations", "Model proposed no state changes.")]
        else:
            props, diags = parse_operations(raw)
            props = repair(props, user_text, g, diags, [u for u, _ in self.chat])
        self._cur = tr
        self._act_cache = {}
        tr.diagnostics.extend(diags)
        tr.proposals = [jsonable(dataclasses.replace(p, raw={})) for p in props]

        for p in props:
            try:
                self._apply(p, user_text, tr)
            except Exception as exc:
                tr.errors.append(f"apply_error: {type(exc).__name__}: {exc} for {p.op.value} {p.attribute}")

        self._check_number_format(user_text, tr)
        self._retire_adopted_hypotheticals(tr)
        try:
            self._semantic_checks(tr)
        except Exception as exc:                       # a verifier failure must be visible, not fatal
            tr.errors.append(f"verifier_error: {type(exc).__name__}: {exc}")

        flags = g.flags()
        tr.flags = flags
        tr.impact = self._impact(flags)
        self._prev = {"stale": dict(flags["stale"]), "violated": dict(flags["violated"])}
        tr.events = [jsonable(e) for e in g.events[ev0:]]
        tr.prefs_used = [{"id": q.id, "label": q.label(), "entity": q.entity, "score": round(sc, 2), "why": why}
                         for q, sc, why in self.prefs.relevant(user_text)]
        tr.state_context = self.state_text()
        tr.tags, tr.kind = self._tags(tr)

        if self.make_replies:
            from .reply import build_reply
            build_reply(self, tr)
        self.traces.append(tr)
        self.chat.append((user_text, tr.reply))
        return tr

    _BAD_NUMBER = re.compile(r"(?<![\d,.])\d{1,3}(?:,\d{3})*,\d{1,2}(?![\d,])")

    def _check_number_format(self, text: str, tr) -> None:
        """'300,00' is neither 30000 nor 300000 under any grouping convention: do not guess, ask."""
        for m in self._BAD_NUMBER.finditer(text or ""):
            self._ask(tr, "number_format", f'You wrote "{m.group(0)}". Did you mean {m.group(0).replace(",", "")}0 or {m.group(0).replace(",", "")}00, '
                                           f'or something else?')
            break

    def _retire_adopted_hypotheticals(self, tr) -> None:
        """A what-if whose value has since been committed on the same item is finished: retire it."""
        g = self.g
        for h in list(g.nodes.values()):
            if h.status != Status.HYPOTHETICAL:
                continue
            if h.kind == Kind.DECISION:
                for n in g.nodes.values():
                    if n is not h and n.kind == Kind.DECISION and n.status == Status.ACTIVE \
                            and norm(n.value) == norm(h.value) and norm(n.attribute) == norm(h.attribute):
                        h.status = Status.RETRACTED
                        tr.diagnostics.append(Diagnostic("info", "hypothetical_adopted", f"{h.id} is now {n.id}; the what-if is closed."))
                        break
                continue
            hv = to_number(h.bound if h.kind == Kind.CONSTRAINT else h.value)
            if hv is None:
                continue
            for n in g.nodes.values():
                if n is h or n.status != Status.ACTIVE or n.kind != h.kind:
                    continue
                nv = to_number(n.bound if n.kind == Kind.CONSTRAINT else n.value)
                same_item = norm(n.attribute) == norm(h.attribute) or (n.alias and norm(n.alias) == norm(h.alias or h.attribute))
                if nv == hv and same_item:
                    h.status = Status.RETRACTED
                    tr.diagnostics.append(Diagnostic("info", "hypothetical_adopted",
                                                     f"{h.id} was committed as {n.id}; the what-if is closed."))
                    break

    # ================================================================ validation
    def _validate(self, p: Proposal) -> Optional[tuple[str, str]]:
        if p.op == Op.PREFER:
            if p.value in (None, ""):
                return "missing_value", "PREFER needs a value (what is liked, disliked or prioritised)."
            return None
        if p.op == Op.LINK:
            if not (p.depends_on or p.conflicts_with):
                return "link_without_dependencies", "LINK needs depends_on or conflicts_with."
            if not (p.target or p.attribute):
                return "link_without_dependent", "LINK needs a target or attribute."
            return None
        if not (p.target or p.attribute):
            return "missing_attribute", f"{p.op.value} needs an attribute or target."
        if p.op in (Op.ADD, Op.REVISE, Op.CORRECT, Op.CONTRADICT, Op.HYPOTHESIZE):
            if p.kind == Kind.CONSTRAINT:
                if not p.comparator or p.bound is None:
                    return "incomplete_constraint", "A constraint needs a comparator and a numeric bound."
            elif p.value is None and not p.target:
                return "missing_value", f"{p.op.value} needs a value."
        if p.kind == Kind.DECISION and p.op in (Op.ADD, Op.DECIDE) and p.value is None and not p.target:
            return "missing_option", "A decision needs the option being decided (value)."
        return None

    # ================================================================ dispatch
    def _apply(self, p: Proposal, text: str, tr: TurnTrace) -> None:
        err = self._validate(p)
        if err:
            tr.diagnostics.append(Diagnostic("reject", err[0], err[1], p.raw))
            return
        if p.op == Op.PREFER:
            return self._prefer(p, text, tr)
        if p.op == Op.CONFIRM and p.target:
            if str(p.target) in self.prefs.items:          # "yes, I do prefer that"
                keep = self.prefs.resolve(str(p.target), self.g.turn)
                if keep:
                    self.g.log("PREFER_RESOLVE", None, None, keep.label(), "preference conflict resolved", "model")
                return
            t, _ = self.g.resolve_ref(p.target)
            if t is not None and t.status == Status.HYPOTHETICAL:      # "yes, go with that"
                return self._adopt(t, tr)
        if p.hypothetical or p.op == Op.HYPOTHESIZE:
            return self._hypothesize(p, tr)
        if p.op == Op.LINK:
            return self._link(p, tr)
        if p.kind == Kind.DECISION:
            return self._decision(p, text, tr)
        return self._fact_like(p, text, tr)

    # ================================================================ helpers
    def _note(self, tr: TurnTrace, frm: str, to: str, reason: str, p: Proposal) -> None:
        tr.decisions.append({"from": frm, "to": to, "reason": reason,
                             "about": f"{p.subject}.{p.attribute}", "source": "classifier"})

    def _ask(self, tr: TurnTrace, kind: str, text: str, nodes=()) -> None:
        tr.clarifications.append(text)
        tr.asks.append({"type": kind, "text": text, "nodes": list(nodes)})

    def _act(self, text: str, earlier: Optional[str] = None) -> Optional[str]:
        """What is the user doing with an earlier statement? Verifier label, or None to use the regex cues."""
        if not text or isinstance(self.verifier, NullVerifier):
            return None
        key = (text, earlier)
        if key not in self._act_cache:
            acts = self.verifier.acts(text, earlier)
            label, scores = decide_act(acts, tau=ACT_TAU)
            self._act_cache[key] = label
            if acts and self._cur is not None:
                self._cur.verifier.append({"task": "act", "input": text, "earlier": earlier, "label": label,
                                           "scores": {k: round(v, 3) for k, v in scores.items()},
                                           "source": acts.get("source", "")})
        return self._act_cache[key]

    def _is_hedged(self, p: Proposal, text: str) -> bool:
        if p.certainty is not None and p.certainty < 0.6:
            return True
        cue = p.evidence or text
        label = self._act(cue)
        if label is not None:
            return label == "hedge"
        return bool(HEDGE_CUES.search(cue)) and not CORRECTION_CUES.search(cue)

    def _ambiguous(self, p: Proposal):
        """A reference that matches several things must be asked about, never silently guessed."""
        g = self.g
        if p.target:
            n, why = g.resolve_ref(p.target)
            if n is None and why.startswith("ambiguous"):
                ids = re.findall(r"[A-Z]\d+", why)
                names = ", ".join(g.nodes[i].label for i in ids if i in g.nodes)
                return f"'{p.target}' could mean more than one thing ({names}). Which one do you mean?", ids
            return None
        if p.kind in (Kind.FACT, Kind.ASSUMPTION) and p.attribute and p.subject in ("", "_"):
            pool = [n for n in g.nodes.values() if n.kind in (Kind.FACT, Kind.ASSUMPTION)
                    and n.status in (Status.ACTIVE, Status.DISPUTED) and norm(n.attribute) == norm(p.attribute)
                    and norm(n.scope) == norm(p.scope)]
            subs = {norm(n.subject) or "_" for n in pool}
            if len(subs) >= 2 and "_" not in subs:
                names = " or ".join(sorted({n.subject for n in pool}))
                return f"Which one do you mean for '{p.attribute}': {names}? Nothing was changed.", [n.id for n in pool]
        return None

    def _resolve_option(self, p: Proposal):
        """'the cheaper one', 'that one', 'the first': resolve from tracked state or ask."""
        g = self.g
        word = DEICTIC.match(str(p.value).strip()).group("w").lower()
        word = re.sub(r"\s+(one|option|choice)$", "", word)
        pool = [d for d in g.nodes.values() if d.kind == Kind.DECISION and d.status == Status.ACTIVE
                and d.stage in (Stage.MENTIONED, Stage.CONSIDERED, Stage.PROPOSED, Stage.SELECTED)]
        topical = [d for d in pool if p.attribute and norm(d.attribute) == norm(p.attribute)]
        pool = topical or pool
        pool.sort(key=lambda d: d.created_turn)
        names = ", ".join(str(d.value) for d in pool)
        ask = lambda extra="": (None, f"{extra}Which option do you mean: {names}? Nothing was changed.".strip()) if pool else \
            (None, "I don't have any options on record to pick from yet. Which one do you mean?")
        if not pool:
            return ask()
        if word in ("it", "that", "this", "one"):
            proposed = [d for d in pool if d.stage == Stage.PROPOSED]
            if len(proposed) == 1:
                return proposed[0], None
            return (pool[0], None) if len(pool) == 1 else ask(f"'{p.value}' is unclear. ")
        if word.startswith("other"):
            rest = [d for d in pool if d.stage not in SELECTED_STAGES]
            return (rest[0], None) if len(rest) == 1 else ask()
        order = {"first": 0, "former": 0, "second": 1, "third": 2, "last": -1, "latter": -1}
        if word in order:
            i = order[word]
            return (pool[i], None) if -len(pool) <= i < len(pool) else ask()
        if word in LOWER_WORDS or word in HIGHER_WORDS:
            # A quantity every option has in common, whatever it is called. Exactly one shared numeric
            # attribute is required; otherwise the comparison is itself ambiguous and the user is asked.
            per_opt: dict[str, dict[str, float]] = {}
            for d in pool:
                for f in g.nodes.values():
                    if f.kind in (Kind.FACT, Kind.ASSUMPTION) and f.status == Status.ACTIVE and not f.scope \
                            and same_entity(f.subject, d.value) and to_number(f.value) is not None:
                        per_opt.setdefault(d.id, {})[norm(f.attribute)] = to_number(f.value)
            shared = set.intersection(*[set(v) for v in per_opt.values()]) if len(per_opt) == len(pool) and per_opt else set()
            if len(shared) == 1:
                attr = next(iter(shared))
                vals = {d.id: per_opt[d.id][attr] for d in pool}
                if len(set(vals.values())) == len(vals):
                    best = (min if word in LOWER_WORDS else max)(pool, key=lambda d: vals[d.id])
                    return best, None
            missing = ", ".join(str(d.value) for d in pool if d.id not in per_opt)
            return ask(f"I can't tell which is '{p.value}' from what I have on record"
                       + (f" (nothing recorded for {missing})" if missing else "") + ". ")
        return ask(f"'{p.value}' could mean several things. ")

    def _classify_conflict(self, e: Node, text: str) -> tuple[Op, str]:
        if e.history and e.history[-1].turn == self.g.turn:
            return Op.CONTRADICT, "two different values were asserted within the same turn"
        label = self._act(text, e.label)
        if label == "correction":
            return Op.CORRECT, "verifier: the user is saying the earlier value was a mistake"
        if label == "change":
            return Op.REVISE, "verifier: the user is deliberately changing the earlier value"
        if label == "firm":
            return Op.CONTRADICT, "verifier: a firm statement that conflicts with the earlier one and does not acknowledge a change"
        if CORRECTION_CUES.search(text):
            return Op.CORRECT, "correction cue in the user message"
        if CONTRADICT_CUES.search(text):
            return Op.CONTRADICT, "contradiction cue in the user message"
        if CHANGE_CUES.search(text):
            return Op.REVISE, "change cue in the user message"
        return Op.CONTRADICT, "different value with no change or correction cue: both claims kept, user asked"

    def _new_node(self, p: Proposal) -> Node:
        g = self.g
        n = Node(id=g.new_id(p.kind), kind=p.kind, subject=p.subject or "_", attribute=p.attribute,
                 value=(p.bound if p.kind == Kind.CONSTRAINT else p.value), unit=p.unit,
                 comparator=p.comparator, bound=p.bound, aggregate=p.aggregate,
                 created_turn=g.turn, evidence=p.evidence, certainty=p.certainty, scope=p.scope, alias=p.alias)
        n.history.append(Version(g.turn, n.bound if p.kind == Kind.CONSTRAINT else n.value, n.unit, "ADD"))
        g.nodes[n.id] = n
        return n

    def _same(self, e: Node, p: Proposal) -> bool:
        if e.kind == Kind.CONSTRAINT:
            return e.comparator == p.comparator and p.bound is not None and abs((e.bound or 0) - p.bound) < 1e-9
        return same_value(e.value, p.value) and (not p.unit or not e.unit or norm(p.unit) == norm(e.unit))

    def _set_value(self, e: Node, p: Proposal) -> None:
        if e.kind == Kind.CONSTRAINT:
            e.comparator, e.bound, e.value = p.comparator, p.bound, p.bound
        else:
            e.value = p.value
        if p.unit:
            e.unit = p.unit

    def _link_deps(self, n: Node, p: Proposal, tr: TurnTrace) -> None:
        for ref in p.depends_on:
            src, why = self.g.resolve_ref(ref)
            if src is None:
                tr.diagnostics.append(Diagnostic("warn", "unresolved_dependency",
                                                 f"Dependency '{ref}' for {n.id} not linked: {why}.", p.raw))
                continue
            ok, msg = self.g.add_edge(src.id, n.id, "depends_on", p.evidence)
            if ok:
                self.g.log("LINK", n.id, None, f"{n.id} depends on {src.id}", p.evidence or "explicit dependency")
            elif msg != "exists":
                tr.diagnostics.append(Diagnostic("warn", "dependency_rejected", f"{src.id}→{n.id}: {msg}.", p.raw))
        self._link_conflicts(n, p, tr)

    def _link_conflicts(self, n: Node, p: Proposal, tr: TurnTrace) -> None:
        for ref in p.conflicts_with:
            other, why = self.g.resolve_ref(ref)
            if other is None:
                tr.diagnostics.append(Diagnostic("warn", "unresolved_conflict_ref",
                                                 f"conflicts_with '{ref}' for {n.id} not linked: {why}.", p.raw))
                continue
            ok, msg = self.g.add_edge(n.id, other.id, "conflicts_with", p.evidence)
            if ok:
                self.g.log("LINK", n.id, None, f"{n.id} conflicts with {other.id}", p.evidence or "declared incompatible")

    def _infer_entity_edges(self, n: Node) -> None:
        """Grounded inference only: a decision depends on facts about the very entity it picks."""
        g = self.g
        if n.kind == Kind.DECISION:
            ent = norm(n.value)
            for f in list(g.nodes.values()):
                if f.kind in (Kind.FACT, Kind.ASSUMPTION) and f.status == Status.ACTIVE and ent and same_entity(f.subject, n.value):
                    ok, _ = g.add_edge(f.id, n.id, "about_same_entity", f"both concern '{n.value}'")
                    if ok:
                        g.log("LINK", n.id, None, f"{n.id} depends on {f.id}", f"shares entity '{n.value}'", "engine")
        elif n.kind in (Kind.FACT, Kind.ASSUMPTION):
            s = norm(n.subject)
            for d in list(g.nodes.values()):
                if d.kind == Kind.DECISION and d.status == Status.ACTIVE and s and same_entity(n.subject, d.value):
                    ok, _ = g.add_edge(n.id, d.id, "about_same_entity", f"both concern '{d.value}'")
                    if ok:
                        g.log("LINK", d.id, None, f"{d.id} depends on {n.id}", f"shares entity '{d.value}'", "engine")

    # ================================================================ facts, assumptions, constraints
    def _existing(self, p: Proposal) -> list[Node]:
        g = self.g
        if p.target:
            n, _ = g.resolve_ref(p.target)
            return [n] if n and n.status in (Status.ACTIVE, Status.DISPUTED) else []
        if p.kind == Kind.CONSTRAINT:
            k = ckey(p.subject, p.attribute, p.aggregate, p.comparator)
            return [n for n in g.nodes.values() if n.kind == Kind.CONSTRAINT
                    and n.status in (Status.ACTIVE, Status.DISPUTED) and norm(n.scope) == norm(p.scope)
                    and ckey(n.subject, n.attribute, n.aggregate, n.comparator) == k]
        return g.find(p.subject, p.attribute, scope=p.scope)

    def _pick(self, cands: list[Node], p: Proposal) -> Node:
        if len(cands) == 1:
            return cands[0]
        for n in cands:
            if self._same(n, p):
                return n
        return max(cands, key=lambda n: n.version)

    def _fact_like(self, p: Proposal, text: str, tr: TurnTrace) -> None:
        g = self.g
        amb = self._ambiguous(p)
        if amb:
            self._note(tr, p.op.value, "ASK", "reference matches several items; asked instead of guessing", p)
            return self._ask(tr, "ambiguous_reference", amb[0], amb[1])
        cands = self._existing(p)
        op = p.op
        hedged = op in (Op.ADD, Op.REVISE, Op.CORRECT, Op.DECIDE) and self._is_hedged(p, text)

        if not cands:
            if op in (Op.RETRACT, Op.CONFIRM):
                tr.diagnostics.append(Diagnostic("reject", "no_target",
                                                 f"{op.value} found nothing to act on for '{p.attribute or p.target}'.", p.raw))
                return
            if op in (Op.REVISE, Op.CORRECT, Op.CONTRADICT, Op.DECIDE):
                self._note(tr, op.value, "ADD", "nothing existing to revise, so it is new information", p)
            n = self._new_node(p)
            if hedged and n.kind == Kind.FACT:
                n.kind = Kind.ASSUMPTION                      # a hedged statement is held as an assumption
                n.certainty = min(n.certainty, 0.5)
                self._note(tr, op.value, "ADD", "hedged wording: stored as an assumption, not a fact", p)
            g.log("ADD", n.id, None, n.label, p.evidence, "model" if op == Op.ADD else "classifier")
            self._link_deps(n, p, tr)
            self._infer_entity_edges(n)
            return

        e = self._pick(cands, p)
        disputed = [c for c in cands if c.status == Status.DISPUTED]

        if hedged and e.status == Status.ACTIVE and not self._same(e, p) and op in (Op.ADD, Op.REVISE, Op.CORRECT):
            # "maybe 150k?": not a firm change. Keep what is committed, preview the impact, ask.
            self._note(tr, op.value, "HYPOTHESIZE", "hedged wording ('maybe', 'I think', ...): not a firm change, nothing committed", p)
            self._hypothesize(dataclasses.replace(p, op=Op.HYPOTHESIZE, hypothetical=True), tr)
            new = Node(id="?", kind=p.kind, subject=p.subject or "_", attribute=p.attribute, value=p.value, unit=p.unit,
                       comparator=p.comparator, bound=p.bound, aggregate=p.aggregate, alias=p.alias, scope=p.scope).label
            return self._ask(tr, "hedged", f"Is \"{new}\" a firm change from \"{e.label}\", "
                                           "or are you still just thinking about it? Nothing has been changed yet.", [e.id])

        if op == Op.RETRACT:
            before = e.label
            e.status = Status.RETRACTED
            g.new_version(e, "RETRACT", p.evidence)
            others = [c for c in disputed if c.id != e.id]
            if len(others) == 1:
                others[0].status = Status.ACTIVE
                g.log("RESOLVE", others[0].id, None, others[0].label, "dispute resolved by retraction", "engine")
            g.log("RETRACT", e.id, before, None, p.evidence)
            return

        if op == Op.CONFIRM:
            return self._confirm_fact(e, disputed, p, text, tr)

        if op == Op.ADD:
            if self._same(e, p):
                if e.kind == Kind.ASSUMPTION and p.kind == Kind.FACT:
                    e.kind = Kind.FACT
                    g.log("CONFIRM", e.id, "ASSUMPTION", "FACT", "assumption restated as fact", "classifier")
                tr.diagnostics.append(Diagnostic("info", "duplicate_add",
                                                 f"'{e.label}' already known; no change.", p.raw))
                self._link_deps(e, p, tr)
                return
            op, why = self._classify_conflict(e, text)
            self._note(tr, "ADD", op.value, why, p)
        elif self._same(e, p) and op in (Op.REVISE, Op.CORRECT) and e.status == Status.ACTIVE:
            tr.diagnostics.append(Diagnostic("info", "no_change", f"{op.value} gave the value already held for '{e.label}'.", p.raw))
            self._link_deps(e, p, tr)
            return

        if op == Op.CONTRADICT:
            n = self._new_node(p)
            n.status = Status.DISPUTED
            for c in cands:
                if c.status == Status.ACTIVE:
                    c.status = Status.DISPUTED
                    g.new_version(c, "CONTRADICT", "challenged by an incompatible claim")
            g.log("CONTRADICT", n.id, e.label, n.label, p.evidence or "incompatible claim recorded beside the original")
            self._ask(tr, "contradiction",
                      f"You gave two different values for '{p.attribute}': {self._val(e)} and {self._val(n)}. Which one is right?",
                      [e.id, n.id])
            self._link_deps(n, p, tr)
            return

        # REVISE / CORRECT on an existing node (also resolves disputes)
        before = e.label
        if e.status == Status.DISPUTED and self._same(e, p):
            # the user picked a value that is already on record: it simply wins the dispute
            e.status = Status.ACTIVE
            g.new_version(e, "CONFIRM", "chosen to resolve dispute")
            g.log("RESOLVE", e.id, None, e.label, f"{op.value}: this value kept, dispute closed")
        else:
            self._set_value(e, p)
            e.status = Status.ACTIVE
            e.evidence = p.evidence or e.evidence
            g.new_version(e, op.value, p.evidence, wrong_prev=(op == Op.CORRECT))
            g.log(op.value, e.id, before, e.label, p.evidence)
        for c in disputed:
            if c.id != e.id:
                c.status = Status.RETRACTED
                g.new_version(c, "RETRACT", f"dispute resolved in favour of {e.id}", wrong_prev=(op == Op.CORRECT))
                g.log("DISCARD", c.id, c.label, None, f"dispute resolved in favour of {e.id}", "engine")
        self._link_deps(e, p, tr)

    def _val(self, n: Node) -> str:
        return f"{fmt_num(n.bound)} ({n.comparator})" if n.kind == Kind.CONSTRAINT else f"{n.value}{(' ' + n.unit) if n.unit else ''}"

    def _confirm_fact(self, e: Node, disputed: list[Node], p: Proposal, text: str, tr: TurnTrace) -> None:
        g = self.g
        # adopt a hypothetical for this key?
        hyp = [h for h in g.nodes.values() if h.status == Status.HYPOTHETICAL and h.kind == e.kind
               and h.key() == e.key() and (p.value is None or same_value(h.value, p.value))]
        if hyp and not self._same(e, dataclasses.replace(p, value=hyp[0].value, bound=hyp[0].bound,
                                                         comparator=hyp[0].comparator)):
            return self._adopt(hyp[0], tr)
        if disputed:
            chosen = next((c for c in disputed if p.value is not None and self._same(c, p)), None)
            if chosen is None and p.value is None:
                chosen = max(disputed, key=lambda n: n.created_turn)
            if chosen is None:
                tr.diagnostics.append(Diagnostic("reject", "ambiguous_confirm",
                                                 "CONFIRM did not say which disputed value is right.", p.raw))
                return
            chosen.status = Status.ACTIVE
            g.new_version(chosen, "CONFIRM", "chosen to resolve dispute")
            for c in disputed:
                if c.id != chosen.id:
                    c.status = Status.RETRACTED
                    g.new_version(c, "RETRACT", f"dispute resolved in favour of {chosen.id}")
                    g.log("DISCARD", c.id, c.label, None, f"dispute resolved in favour of {chosen.id}", "engine")
            g.log("RESOLVE", chosen.id, None, chosen.label, "dispute resolved by confirmation")
            return
        if p.value is not None and not self._same(e, p):
            return self._fact_like(dataclasses.replace(p, op=Op.REVISE), text, tr)
        n = g.acknowledge(e.id)
        g.log("CONFIRM", e.id, None, e.label, f"acknowledged; {n} upstream dependency stamp(s) refreshed")

    # ================================================================ decisions
    def _decision(self, p: Proposal, text: str, tr: TurnTrace) -> None:
        g = self.g
        if not p.target and isinstance(p.value, str) and p.op in (Op.DECIDE, Op.REVISE, Op.CORRECT, Op.CONFIRM) \
                and DEICTIC.match(p.value.strip()) and not any(norm(d.value) == norm(p.value) for d in g.nodes.values() if d.kind == Kind.DECISION):
            opt, q = self._resolve_option(p)
            if opt is None:
                self._note(tr, p.op.value, "ASK", f"'{p.value}' does not identify one option; asked instead of guessing", p)
                return self._ask(tr, "ambiguous_reference", q, [d.id for d in g.nodes.values() if d.kind == Kind.DECISION and d.status == Status.ACTIVE])
            self._note(tr, p.op.value, p.op.value, f"'{p.value}' resolved to '{opt.value}' from tracked state", p)
            p = dataclasses.replace(p, value=opt.value, attribute=opt.attribute, group=p.group or opt.group, target=None)
        sub = norm(p.subject) or "_"
        cands = []
        if p.target:
            n, _ = g.resolve_ref(p.target)
            cands = [n] if n and n.kind == Kind.DECISION else []
        else:
            cands = [d for d in g.nodes.values() if d.kind == Kind.DECISION and d.status == Status.ACTIVE
                     and (norm(d.subject) or "_") == sub and norm(d.attribute) == norm(p.attribute)
                     and (p.value is None or same_value(d.value, p.value))]
        d = cands[0] if cands else None
        op = p.op

        if op == Op.RETRACT:
            if d is None:
                tr.diagnostics.append(Diagnostic("reject", "no_target", f"No decision '{p.attribute}' {p.value or ''} to withdraw.", p.raw))
                return
            before = d.label
            d.status, d.stage = Status.RETRACTED, Stage.WITHDRAWN
            g.new_version(d, "RETRACT", p.evidence)
            g.log("RETRACT", d.id, before, None, p.evidence)
            return

        if op == Op.CONFIRM:
            if d is None:
                hyp = [h for h in g.nodes.values() if h.status == Status.HYPOTHETICAL and h.kind == Kind.DECISION
                       and norm(h.attribute) == norm(p.attribute) and (p.value is None or same_value(h.value, p.value))]
                if hyp:
                    return self._adopt(hyp[0], tr)
                tr.diagnostics.append(Diagnostic("reject", "no_target", f"No decision '{p.attribute}' to confirm.", p.raw))
                return
            n_ack = g.acknowledge(d.id)
            g.log("CONFIRM", d.id, None, d.label, f"acknowledged; {n_ack} upstream dependency stamp(s) refreshed")
            target = Stage.CONFIRMED
        elif op in (Op.REVISE, Op.CORRECT, Op.DECIDE, Op.CONTRADICT):
            target = p.stage or Stage.SELECTED
        else:  # ADD
            target = p.stage or Stage.CONSIDERED
        if op in (Op.DECIDE, Op.REVISE, Op.CORRECT) and target in (Stage.SELECTED,) and self._is_hedged(p, text):
            target = Stage.PROPOSED
            self._note(tr, op.value, "PROPOSED", "hedged wording: leaning, not a selection", p)
            self._ask(tr, "hedged", f"Is '{p.value}' your firm choice for '{p.attribute}', or are you still deciding?")

        group = p.group or (d.group if d else None) or (p.attribute if op in (Op.REVISE, Op.CORRECT) else None)
        exclusive = p.exclusive if p.exclusive is not None else (d.exclusive if d else bool(group))

        if d is None:
            d = Node(id=g.new_id(Kind.DECISION), kind=Kind.DECISION, subject=p.subject or "_",
                     attribute=p.attribute, value=p.value, unit=p.unit, stage=Stage.MENTIONED, group=group,
                     exclusive=exclusive, created_turn=g.turn, evidence=p.evidence)
            d.history.append(Version(g.turn, (target if target != Stage.WITHDRAWN else Stage.MENTIONED).value, None, "ADD", f"option {d.value}"))
            g.nodes[d.id] = d
            self._link_deps(d, p, tr)
            self._infer_entity_edges(d)
            d.stage = target if target != Stage.WITHDRAWN else Stage.MENTIONED
            g.log("ADD", d.id, None, f"{d.label} [{d.stage.value}]", p.evidence)
            if target in SELECTED_STAGES and d.group and d.exclusive:
                self._displace_others(d, op)
            return
        else:
            self._link_deps(d, p, tr)

        d.group, d.exclusive = group or d.group, exclusive
        cur = d.stage
        if target == Stage.WITHDRAWN:
            d.status = Status.RETRACTED
        order = {s: i for i, s in enumerate([Stage.MENTIONED, Stage.CONSIDERED, Stage.PROPOSED,
                                             Stage.SELECTED, Stage.CONFIRMED, Stage.COMMITTED, Stage.WITHDRAWN])}
        explicit = op != Op.ADD
        if cur == target or (not explicit and order[target] <= order[cur]):
            if cur == target:
                tr.diagnostics.append(Diagnostic("info", "no_change", f"Decision {d.id} already at {cur.value}.", p.raw))
            return
        if target in SELECTED_STAGES and d.group and d.exclusive:
            self._displace_others(d, op)
        d.stage = target
        g.new_version(d, op.value, p.evidence)
        g.log("STAGE", d.id, cur.value, target.value, p.evidence or f"{d.value}")

    def _displace_others(self, d: Node, op: Op) -> None:
        """Selecting an option in an exclusive group displaces the previous selection."""
        g = self.g
        for o in g.nodes.values():
            if o.id != d.id and o.kind == Kind.DECISION and o.status == Status.ACTIVE and o.group == d.group \
                    and norm(o.attribute) == norm(d.attribute) and (norm(o.subject) or "_") == (norm(d.subject) or "_") \
                    and o.stage in SELECTED_STAGES:
                old = o.stage
                o.stage = Stage.WITHDRAWN if op == Op.CORRECT else Stage.CONSIDERED
                g.new_version(o, "DISPLACE", f"replaced by {d.id}", wrong_prev=(op == Op.CORRECT))
                g.log("DISPLACE", o.id, f"{o.value} {old.value}", f"{o.value} {o.stage.value}",
                      f"{d.value} selected in group '{d.group}'", "engine")

    # ================================================================ hypotheticals & what-if
    def _hypothesize(self, p: Proposal, tr: TurnTrace) -> None:
        g = self.g
        h = Node(id=g.new_id(p.kind, hypothetical=True), kind=p.kind, subject=p.subject or "_",
                 attribute=p.attribute, value=(p.bound if p.kind == Kind.CONSTRAINT else p.value), unit=p.unit,
                 status=Status.HYPOTHETICAL, stage=p.stage if p.kind == Kind.DECISION else None,
                 group=p.group, comparator=p.comparator, bound=p.bound, aggregate=p.aggregate,
                 created_turn=g.turn, evidence=p.evidence, alias=p.alias, scope=p.scope)
        h.history.append(Version(g.turn, h.value, h.unit, "HYPOTHESIZE"))
        for old in [o for o in g.nodes.values() if o.status == Status.HYPOTHETICAL and o.key() == h.key()]:
            old.status = Status.RETRACTED
        g.nodes[h.id] = h
        g.log("HYPOTHESIZE", h.id, None, h.label, "explored only; committed state untouched")
        impact = self._simulate(p)
        g.whatif[h.id] = impact
        tr.whatif.append({"node": h.id, "label": h.label, **impact})

    def _simulate(self, p: Proposal) -> dict:
        """Apply the hypothetical to a cloned graph and diff the derived flags."""
        sim = DarcEngine(None, make_replies=False)
        sim.g = self.g.clone()
        sim.g.nodes = {k: v for k, v in sim.g.nodes.items() if v.status != Status.HYPOTHETICAL}
        before = sim.g.flags()
        stub = TurnTrace(turn=sim.g.turn, user_text="")
        existing = sim._existing(dataclasses.replace(p, hypothetical=False))
        if p.kind == Kind.DECISION:
            op = Op.DECIDE
        else:
            op = Op.REVISE if existing else Op.ADD
        committed = dataclasses.replace(p, op=op, hypothetical=False, target=None)
        sim.g.turn += 1
        try:
            sim._apply(committed, "", stub)
        except Exception as exc:
            return {"error": str(exc), "newly_stale": {}, "newly_violated": {}, "constraints_broken": []}
        after = sim.g.flags()
        ns = {k: v for k, v in after["stale"].items() if k not in before["stale"]}
        nv = {k: v for k, v in after["violated"].items() if k not in before["violated"]}
        broken = [c for c, i in after["constraints"].items() if not i["ok"] and before["constraints"].get(c, {}).get("ok", True)]
        fixed = [c for c, i in after["constraints"].items() if i["ok"] and not before["constraints"].get(c, {}).get("ok", True)]
        label = lambda i: sim.g.nodes[i].label if i in sim.g.nodes else i
        return {"newly_stale": {k: {"label": label(k), "why": v} for k, v in ns.items()},
                "newly_violated": {k: {"label": label(k), "by": v} for k, v in nv.items()},
                "constraints_broken": broken, "constraints_fixed": fixed,
                "totals": {c: i["total"] for c, i in after["constraints"].items()}}

    def _adopt(self, h: Node, tr: TurnTrace) -> None:
        g = self.g
        h.status = Status.RETRACTED
        g.whatif.pop(h.id, None)
        p = Proposal(op=Op.REVISE if h.kind != Kind.DECISION else Op.DECIDE, kind=h.kind, subject=h.subject,
                     attribute=h.attribute, value=h.value if h.kind != Kind.CONSTRAINT else None, unit=h.unit,
                     group=h.group, comparator=h.comparator, bound=h.bound, aggregate=h.aggregate, alias=h.alias,
                     evidence="adopted from hypothetical " + h.id)
        g.log("ADOPT", h.id, h.label, None, "hypothetical adopted into committed state", "engine")
        self._apply(p, "", tr)

    # ================================================================ explicit links
    def _link(self, p: Proposal, tr: TurnTrace) -> None:
        dst = None
        if p.target:
            dst, _ = self.g.resolve_ref(p.target)
        if dst is None:
            c = self._existing(p) if p.kind != Kind.DECISION else \
                [d for d in self.g.nodes.values() if d.kind == Kind.DECISION and norm(d.attribute) == norm(p.attribute)]
            dst = c[0] if c else None
        if dst is None:
            tr.diagnostics.append(Diagnostic("reject", "no_target", f"LINK dependent '{p.attribute or p.target}' not found.", p.raw))
            return
        self._link_deps(dst, p, tr)

    # ================================================================ neural checks between items
    def _live_sentences(self) -> list[tuple[str, str]]:
        g = self.g
        return [(n.id, sentence_of(n)) for n in g.nodes.values() if g._live(n) and not n.scope]

    def _semantic_checks(self, tr: TurnTrace) -> None:
        """Ask the verifier whether items touched this turn conflict with other live items, or with a stated
        preference. Hard conflicts become conflicts_with edges; preference mismatches stay soft."""
        if isinstance(self.verifier, NullVerifier):
            return
        g = self.g
        touched = set()
        for e in g.events:
            if e.turn == g.turn and e.node_id in g.nodes and e.op in ("ADD", "REVISE", "CORRECT", "STAGE", "ADOPT", "CONFIRM"):
                touched.add(e.node_id)
        if not touched:
            return
        live = {nid: sent for nid, sent in self._live_sentences()}
        pairs, meta = [], []
        for nid in touched:
            n = g.nodes[nid]
            if nid not in live:
                continue
            from .prefs import tokens
            tn = tokens(live[nid])
            others = [(oid, osent) for oid, osent in live.items() if oid != nid
                      and g.nodes[oid].key()[:2] != n.key()[:2]
                      and not any(x.relation == "conflicts_with" and {x.src, x.dst} == {nid, oid} for x in g.edges)]
            others.sort(key=lambda t: -len(tokens(t[1]) & tn))
            for oid, osent in others[:6]:
                # a real incompatibility holds in both directions; a one-way "contradiction" is usually noise
                pairs.append((osent, live[nid]))
                pairs.append((live[nid], osent))
                meta.append((nid, oid))
        if pairs:
            res = self.verifier.relations(pairs)
            for k, (nid, oid) in enumerate(meta):
                (prem, hyp), r, r2 = pairs[2 * k], res[2 * k], res[2 * k + 1]
                if not r or not r2:
                    continue
                tr.verifier.append({"task": "conflict", "a": oid, "b": nid, "premise": prem, "hypothesis": hyp,
                                    "scores": {k2: round(v, 3) for k2, v in r.items()},
                                    "reverse": {k2: round(v, 3) for k2, v in r2.items()}})
                if min(r["contradiction"], r2["contradiction"]) >= CONFLICT_TAU:
                    ok, _ = g.add_edge(oid, nid, "conflicts_with", f"NLI contradiction {r['contradiction']:.2f}")
                    if ok:
                        g.log("LINK", nid, None, f"{nid} conflicts with {oid}", f"verifier: contradiction {r['contradiction']:.2f}", "verifier")
        # soft: stated preferences vs what was just chosen / asserted
        prefs = self.prefs.active()
        ppairs, pmeta = [], []
        for nid in touched:
            n = g.nodes[nid]
            if nid not in live or n.kind not in (Kind.DECISION, Kind.FACT, Kind.ASSUMPTION):
                continue
            for pf in prefs:
                if pf.condition:
                    continue
                ppairs.append((f"The user {'likes' if pf.polarity == 'positive' else 'dislikes'} {pf.value}.", live[nid]))
                pmeta.append((nid, pf))
        if ppairs:
            for (nid, pf), (prem, hyp), r in zip(pmeta, ppairs, self.verifier.relations(ppairs)):
                if not r:
                    continue
                tr.verifier.append({"task": "preference_mismatch", "pref": pf.id, "node": nid, "premise": prem,
                                    "hypothesis": hyp, "scores": {k: round(v, 3) for k, v in r.items()}})
                if r["contradiction"] >= CONFLICT_TAU and nid not in pf.mismatch:
                    pf.mismatch.append(nid)
                    g.log("PREFER_MISMATCH", nid, None, f"{g.nodes[nid].label} may not match {pf.id} ({pf.label()})",
                          f"soft only: a preference is guidance, not a rule (contradiction {r['contradiction']:.2f})", "verifier")

    # ================================================================ preferences
    def _prefer(self, p: Proposal, text: str, tr: TurnTrace) -> None:
        g = self.g
        cue = p.evidence or text
        change = bool(CHANGE_CUES.search(cue) or CORRECTION_CUES.search(cue))
        ent = p.subject if p.subject not in ("", "_") else "user"
        res = self.prefs.apply(entity=ent, attribute=p.attribute or "preference", value=str(p.value),
                               polarity=p.polarity, ptype=p.ptype, priority=p.priority, condition=p.scope,
                               confidence=p.certainty, evidence=p.evidence, turn=g.turn, change_cue=change,
                               tradeoff_with=p.tradeoff_with,
                               strong_change=bool(re.search(r"\b(instead|switch\w*|no longer|anymore|any more|changed my mind|rather than|from .{1,30} to)\b", cue, re.I)))
        pref, outcome = res["pref"], res["outcome"]
        self._note(tr, "PREFER", outcome.upper(), {
            "new": "no earlier preference on this topic",
            "compatible": "a different value on the same topic with no change cue: kept alongside, not a contradiction",
            "scoped": f"applies only {p.scope}: coexists with the general preference",
            "duplicate": "already recorded; reinforced",
            "changed": "change cue present: old preference kept in history, new one active",
            "conflict": "opposite of an earlier preference and no change cue: both kept, user asked",
        }[outcome], p)
        if outcome == "duplicate":
            return
        op = {"changed": "PREFER_CHANGE", "conflict": "PREFER_CONFLICT", "scoped": "PREFER_SCOPED"}.get(outcome, "PREFER")
        g.log(op, pref.id, res["before"] or None, pref.label(), p.evidence or outcome)
        if res["ask"]:
            self._ask(tr, "preference_conflict", res["ask"], [pref.id, res.get("other", "")])
        for ref in p.tradeoff_with:
            other = self.prefs.items.get(str(ref))
            if other and other.id != pref.id:
                if other.id not in pref.tradeoff_with:
                    pref.tradeoff_with.append(other.id)
                if pref.id not in other.tradeoff_with:
                    other.tradeoff_with.append(pref.id)
                g.log("PREFER_TRADEOFF", pref.id, None, f"{pref.id} trades off against {other.id}",
                      "kept both: a trade-off, not a contradiction")

    # ================================================================ turn tags (what this turn *did*)
    _TAG = {"REVISE": "revised", "CORRECT": "corrected", "CONTRADICT": "contradiction", "RETRACT": "retracted",
            "STAGE": "decision", "DISPLACE": "displaced", "HYPOTHESIZE": "hypothetical", "ADOPT": "adopted",
            "CONFIRM": "confirmed", "RESOLVE": "resolved", "ADD": "new",
            "PREFER": "preference", "PREFER_CHANGE": "preference changed", "PREFER_SCOPED": "preference (scoped)",
            "PREFER_CONFLICT": "preference conflict", "PREFER_TRADEOFF": "trade-off",
            "PREFER_MISMATCH": "preference mismatch"}

    def _tags(self, tr: TurnTrace):
        g = self.g
        lab = lambda i: g.nodes[i].label if i in g.nodes else str(i)
        tags = []
        for e in tr.events:
            t = self._TAG.get(e["op"])
            if not t:
                continue
            detail = f"{e['before']} → {e['after']}" if e["before"] and e["after"] else str(e["after"] or e["before"] or "")
            tags.append({"type": t, "node": e["node_id"], "label": (lab(e["node_id"]) if e["node_id"] in g.nodes else str(e["after"] or "")) if e["node_id"] else "",
                         "detail": detail, "evidence": e.get("note", "") or ""})
        for a in tr.asks:
            if a["type"] in ("ambiguous_reference", "hedged", "preference_conflict"):
                tags.append({"type": "ambiguous", "node": (a["nodes"] or [None])[0], "label": "",
                             "detail": a["text"], "evidence": ""})
        for nid in tr.impact.get("newly_stale", {}):
            tags.append({"type": "stale", "node": nid, "label": lab(nid), "detail": "; ".join(tr.impact["newly_stale"][nid]), "evidence": ""})
        for nid in tr.impact.get("newly_violated", {}):
            tags.append({"type": "violated", "node": nid, "label": lab(nid), "detail": ", ".join(tr.impact["newly_violated"][nid]), "evidence": ""})
        kinds = {t["type"] for t in tags}
        if "ambiguous" in kinds:
            kind = "ambiguous"
        elif "contradiction" in kinds:
            kind = "contradiction"
        elif "corrected" in kinds:
            kind = "correction"
        elif "revised" in kinds:
            kind = "change_of_mind"
        elif "retracted" in kinds:
            kind = "retraction"
        elif "preference conflict" in kinds:
            kind = "ambiguous"
        elif "hypothetical" in kinds:
            kind = "hypothetical"
        elif kinds & {"preference", "preference changed", "preference (scoped)", "trade-off"} and not kinds & {"new", "decision", "revised"}:
            kind = "preference"
        elif "decision" in kinds:
            kind = "decision"
        elif "new" in kinds or kinds - {"stale", "violated"}:
            kind = "new_information"
        else:
            kind = "chat"
        return tags, kind

    # ================================================================ views for the host LLM and UI
    def _impact(self, flags: dict) -> dict:
        ps, pv = self._prev["stale"], self._prev["violated"]
        g = self.g
        uncertain = {c for c, i in flags["constraints"].items() if i.get("uncertain")}
        # a violation only counts as "cleared" if its cause was really removed,
        # not merely hidden because an input became disputed
        cleared = [k for k in pv if k not in flags["violated"] and k in g.nodes
                   and g.nodes[k].status == Status.ACTIVE
                   and not (k in uncertain or any(k in flags["constraints"].get(c, {}).get("uncertain", []) for c in uncertain))
                   and not (g.nodes[k].kind != Kind.CONSTRAINT and any(
                       g.nodes[k].id in i.get("contributors", []) and i.get("uncertain") for i in flags["constraints"].values()))]
        return {
            "newly_stale": {k: v for k, v in flags["stale"].items() if k not in ps},
            "newly_violated": {k: v for k, v in flags["violated"].items() if k not in pv},
            "cleared_stale": [k for k in ps if k not in flags["stale"]],
            "cleared_violations": cleared,
            "unverifiable": sorted(uncertain),
        }

    def state_text(self, max_items: int = 40) -> str:
        g = self.g
        f = g.flags()
        lines = []
        groups = [("Facts", (Kind.FACT,)), ("Assumptions", (Kind.ASSUMPTION,)),
                  ("Constraints", (Kind.CONSTRAINT,)), ("Decisions", (Kind.DECISION,))]
        for title, kinds in groups:
            items = [n for n in g.nodes.values() if n.kind in kinds and n.status in (Status.ACTIVE, Status.DISPUTED)]
            if not items:
                continue
            lines.append(f"{title}:")
            for n in items[:max_items]:
                tags = []
                if n.kind == Kind.DECISION:
                    tags.append(n.stage.value)
                if n.status == Status.DISPUTED:
                    tags.append("DISPUTED")
                if n.id in f["stale"]:
                    tags.append("STALE")
                if n.id in f["violated"]:
                    tags.append("VIOLATED")
                if n.kind == Kind.CONSTRAINT and n.id in f["constraints"]:
                    i = f["constraints"][n.id]
                    if i["total"] is not None:
                        tags.append(f"current total {fmt_num(i['total'])}")
                lines.append(f"- [{n.id}] {n.label}" + (f"  <{', '.join(tags)}>" if tags else ""))
        hyp = [n for n in g.nodes.values() if n.status == Status.HYPOTHETICAL]
        if hyp:
            lines.append("Hypotheticals (NOT committed):")
            lines += [f"- [{h.id}] {h.label}" for h in hyp]
        pt = self.prefs.text()
        if pt:
            lines.append("User preferences (soft guidance, NOT facts and NOT constraints):")
            lines.append(pt)
        return "\n".join(lines) if lines else "(no committed state yet)"
