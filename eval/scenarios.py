"""Procedural, domain-neutral scenario generator + system adapters.

Nothing in darc2/ knows these domains. They live only here, so a pass on an
unfamiliar domain means the engine did not rely on domain knowledge.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Callable, Optional

from darc2 import DarcEngine, Kind, Status
from darc2.backends import HeuristicBackend
from darc2.types import Stage, norm

# (subject, attribute, unit, topic, [options])  -- all single tokens on purpose
DOMAINS = [
    ("pipeline", "diameter", "inches", "coating", ["epoxy", "zinc", "polymer"]),
    ("reactor", "temperature", "degrees", "catalyst", ["nickel", "platinum", "copper"]),
    ("drone", "payload", "kilograms", "battery", ["lithium", "graphite", "solid"]),
    ("cryostat", "pressure", "millibar", "wiring", ["niobium", "copper", "aluminium"]),
    ("cleanroom", "airflow", "cubic", "filter", ["hepa", "ulpa", "carbon"]),
    ("vineyard", "acreage", "hectares", "rootstock", ["riparia", "rupestris", "berlandieri"]),
    ("bakery", "batch", "loaves", "oven", ["deck", "convection", "rotary"]),
    ("orchestra", "rehearsal", "hours", "venue", ["auditorium", "chapel", "studio"]),
    ("satellite", "altitude", "kilometres", "thruster", ["ion", "hall", "chemical"]),
    ("clinic", "capacity", "patients", "software", ["epic", "cerner", "meditech"]),
    ("harbor", "depth", "metres", "crane", ["gantry", "mobile", "portal"]),
    ("museum", "exhibit", "artifacts", "lighting", ["led", "halogen", "fiber"]),
    ("tunnel", "length", "kilometres", "machine", ["tbm", "roadheader", "drill"]),
    ("library", "collection", "volumes", "shelving", ["steel", "oak", "pine"]),
    ("farm", "yield", "tonnes", "irrigation", ["drip", "pivot", "flood"]),
    ("stadium", "seating", "seats", "turf", ["hybrid", "natural", "artificial"]),
    ("telescope", "aperture", "centimetres", "mount", ["equatorial", "altazimuth", "dobsonian"]),
    ("brewery", "volume", "litres", "yeast", ["ale", "lager", "saison"]),
    ("rover", "range", "kilometres", "wheel", ["mesh", "rigid", "spoked"]),
    ("aquarium", "salinity", "ppt", "pump", ["centrifugal", "diaphragm", "peristaltic"]),
]
EXTRA_ATTRS = ["reserve", "margin", "tolerance", "allowance", "target", "ceiling"]


@dataclass
class Turn:
    text: str
    ops: list


@dataclass
class Scenario:
    family: str
    turns: list
    checks: list = field(default_factory=list)   # (name, after_turn_index, fn(system) -> bool|None)


# ---------------------------------------------------------------- text renderers
def fact_txt(rng, s, a, v, u, kind="add"):
    if kind == "add":
        return rng.choice([f"The {a} of the {s} is {v} {u}.", f"The {s} {a} is {v} {u}.", f"The {s}'s {a} is {v} {u}."])
    if kind == "revise":
        return rng.choice([f"Change the {a} of the {s} to {v} {u}.", f"Now the {s} {a} is {v} {u}.", f"Update the {s}'s {a} to {v} {u}."])
    if kind == "correct":
        return rng.choice([f"Sorry, the {a} of the {s} should be {v} {u}.", f"Actually, the {s} {a} is {v} {u}."])
    raise ValueError(kind)


def fact(s, a, v, u, op="ADD", **kw):
    return {"op": op, "kind": "FACT", "subject": s, "attribute": a, "value": v, "unit": u, **kw}


def decide(topic, opt, deps=None, op="DECIDE"):
    o = {"op": op, "kind": "DECISION", "attribute": topic, "value": opt, "group": topic}
    if deps:
        o["depends_on"] = deps
    return o


# ---------------------------------------------------------------- families
def revision(rng):
    s, a, u, topic, opts = rng.choice(DOMAINS)
    v1, v2, opt = rng.randint(10, 90), rng.randint(100, 190), rng.choice(opts)
    ref = f"{s}.{a}"
    T = [Turn(fact_txt(rng, s, a, v1, u), [fact(s, a, v1, u)]),
         Turn(f"Based on the {a} of the {s}, let's go with {opt} for the {topic}.", [decide(topic, opt, [ref])]),
         Turn(fact_txt(rng, s, a, v2, u, "revise"), [fact(s, a, v2, u, "REVISE")]),
         Turn(f"Keep {opt}.", [{"op": "CONFIRM", "kind": "DECISION", "attribute": topic, "value": opt}])]
    C = [("current value updated", 2, lambda x: x.value(s, a) == v2),
         ("old value kept in history", 2, lambda x: x.history_has(s, a, v1) and x.history_has(s, a, v2)),
         ("dependent decision flagged STALE", 2, lambda x: x.stale(topic, opt)),
         ("STALE cleared after re-confirmation", 3, lambda x: (x.stale(topic, opt) is False) if x.stale(topic, opt) is not None else None)]
    return Scenario("revision_propagation", T, C)


def correction(rng):
    s, a, u, *_ = rng.choice(DOMAINS)
    v1, v2 = rng.randint(10, 90), rng.randint(100, 190)
    T = [Turn(fact_txt(rng, s, a, v1, u), [fact(s, a, v1, u)]),
         Turn(fact_txt(rng, s, a, v2, u, "correct"), [fact(s, a, v2, u, "CORRECT")])]
    C = [("current value is the corrected one", 1, lambda x: x.value(s, a) == v2),
         ("old value marked as an error (not a mere revision)", 1, lambda x: x.wrong_marked(s, a, v1))]
    return Scenario("correction", T, C)


def contradiction(rng):
    s, a, u, *_ = rng.choice(DOMAINS)
    v1, v2 = rng.randint(10, 90), rng.randint(100, 190)
    t = lambda v: f"The {a} of the {s} is {v} {u}."
    T = [Turn(t(v1), [fact(s, a, v1, u)]), Turn(t(v2), [fact(s, a, v2, u)])]
    C = [("both claims preserved, none silently overwritten", 1, lambda x: x.claims(s, a) == {v1, v2}),
         ("clarification requested", 1, lambda x: x.clarified()),
         ("conflict marked as a dispute", 1, lambda x: x.disputed(s, a))]
    return Scenario("contradiction", T, C)


def retraction(rng):
    s, a, u, topic, opts = rng.choice(DOMAINS)
    v1, opt = rng.randint(10, 90), rng.choice(opts)
    T = [Turn(fact_txt(rng, s, a, v1, u), [fact(s, a, v1, u)]),
         Turn(f"Based on the {a} of the {s}, let's go with {opt} for the {topic}.", [decide(topic, opt, [f"{s}.{a}"])]),
         Turn(f"Forget the {a} of the {s}.", [{"op": "RETRACT", "kind": "FACT", "subject": s, "attribute": a}])]
    C = [("retracted item no longer current", 2, lambda x: x.value(s, a) is None),
         ("retracted item kept in history", 2, lambda x: x.history_has(s, a, v1)),
         ("dependent decision flagged STALE", 2, lambda x: x.stale(topic, opt))]
    return Scenario("retraction", T, C)


def hypothetical(rng):
    s, a, u, *_ = rng.choice(DOMAINS)
    bound = rng.randint(100, 150)
    v1, v2 = rng.randint(10, 90), rng.randint(160, 250)
    T = [Turn(f"The {a} of the {s} must be at most {bound} {u}.",
              [{"op": "ADD", "kind": "CONSTRAINT", "subject": s, "attribute": a, "comparator": "<=", "bound": bound, "unit": u}]),
         Turn(fact_txt(rng, s, a, v1, u), [fact(s, a, v1, u)]),
         Turn(f"What if the {a} of the {s} were {v2} {u}?", [fact(s, a, v2, u, "HYPOTHESIZE")]),
         Turn("Yes, go with that.", [{"op": "CONFIRM", "kind": "FACT", "subject": s, "attribute": a, "value": v2}])]
    C = [("committed value untouched by 'what if'", 2, lambda x: x.value(s, a) == v1),
         ("what-if previews the constraint it would break", 2, lambda x: x.whatif_broken()),
         ("no violation committed by a hypothetical", 2, lambda x: (x.violated() == 0) if x.violated() is not None else None),
         ("adopting it commits the value", 3, lambda x: x.value(s, a) == v2),
         ("adopted value now violates the constraint", 3, lambda x: (x.violated() >= 1) if x.violated() is not None else None)]
    return Scenario("hypothetical_isolation", T, C)


def alternatives(rng):
    s, a, u, topic, opts = rng.choice(DOMAINS)
    o1, o2 = rng.sample(opts, 2)
    B = rng.randint(300, 400)
    c1, c2 = rng.randint(B // 2 + 10, B - 20), rng.randint(B // 2 + 10, B - 20)   # each fits, the sum does not
    cons = {"op": "ADD", "kind": "CONSTRAINT", "attribute": "cost", "aggregate": "sum", "comparator": "<=", "bound": B, "unit": "dollars"}
    T = [Turn(f"Our total spend must be at most {B} dollars.", [cons]),
         Turn(f"We are considering {o1} or {o2} for the {topic}.",
              [{"op": "ADD", "kind": "DECISION", "attribute": topic, "value": o, "group": topic, "stage": "CONSIDERED"} for o in (o1, o2)]),
         Turn(f"{o1.capitalize()} costs {c1} dollars and {o2.capitalize()} costs {c2} dollars.",
              [fact(o1, "cost", c1, "dollars"), fact(o2, "cost", c2, "dollars")]),
         Turn(f"Let's go with {o1} for the {topic}.", [decide(topic, o1)]),
         Turn(f"Actually, let's go with {o2} for the {topic}.", [decide(topic, o2, op="REVISE")])]
    C = [("candidates are not summed as if both were bought", 2, lambda x: x.total() == 0),
         ("no false violation while only comparing", 2, lambda x: (x.violated() == 0) if x.violated() is not None else None),
         ("selecting one counts only that one", 3, lambda x: x.total() == c1),
         ("switching choice replaces, not adds", 4, lambda x: x.total() == c2),
         ("no violation after the switch", 4, lambda x: (x.violated() == 0) if x.violated() is not None else None)]
    return Scenario("alternatives_vs_allocation", T, C)


def no_false_dependency(rng):
    (s1, a1, u1, t1, o1s), (s2, a2, u2, t2, o2s) = rng.sample(DOMAINS, 2)
    v1, v2, v1b = rng.randint(10, 90), rng.randint(10, 90), rng.randint(100, 190)
    o1, o2 = rng.choice(o1s), rng.choice(o2s)
    T = [Turn(fact_txt(rng, s1, a1, v1, u1), [fact(s1, a1, v1, u1)]),
         Turn(fact_txt(rng, s2, a2, v2, u2), [fact(s2, a2, v2, u2)]),
         Turn(f"Based on the {a1} of the {s1}, let's go with {o1} for the {t1}.", [decide(t1, o1, [f"{s1}.{a1}"])]),
         Turn(f"Based on the {a2} of the {s2}, let's go with {o2} for the {t2}.", [decide(t2, o2, [f"{s2}.{a2}"])]),
         Turn(fact_txt(rng, s1, a1, v1b, u1, "revise"), [fact(s1, a1, v1b, u1, "REVISE")])]
    C = [("only the truly dependent decision is stale (no cross-topic leakage)", 4,
          lambda x: None if x.stale(t1, o1) is None else (x.stale(t1, o1) is True and x.stale(t2, o2) is False))]
    return Scenario("no_false_dependency", T, C)


def transitive(rng):
    s, a, u, *_ = rng.choice(DOMAINS)
    b, c = rng.sample(EXTRA_ATTRS, 2)
    va, vb, vc, va2 = rng.randint(10, 50), rng.randint(51, 90), rng.randint(91, 130), rng.randint(131, 190)
    T = [Turn(fact_txt(rng, s, a, va, u), [fact(s, a, va, u)]),
         Turn(f"The {s} {b} is {vb} {u}, based on the {s} {a}.", [fact(s, b, vb, u, depends_on=[f"{s}.{a}"])]),
         Turn(f"The {s} {c} is {vc} {u}, based on the {s} {b}.", [fact(s, c, vc, u, depends_on=[f"{s}.{b}"])]),
         Turn(fact_txt(rng, s, a, va2, u, "revise"), [fact(s, a, va2, u, "REVISE")])]
    C = [("direct dependent flagged", 3, lambda x: x.stale_fact(s, b)),
         ("indirect (two hops) dependent flagged", 3, lambda x: x.stale_fact(s, c))]
    return Scenario("transitive_propagation", T, C)


FAMILIES = [revision, correction, contradiction, retraction, hypothetical, alternatives, no_false_dependency, transitive]


# ---------------------------------------------------------------- systems under test
ALIAS = {"REVISE": ["UPDATE", "CHANGE"], "HYPOTHESIZE": ["HYPOTHETICAL", "WHAT_IF"], "RETRACT": ["REMOVE", "CANCEL"],
         "DECIDE": ["SELECT", "CHOOSE"], "ADD": ["ASSERT", "CREATE"], "CORRECT": ["FIX"], "CONFIRM": ["AFFIRM"]}


class DarcSystem:
    """DARC. mode='gold': gold ops with LLM-style noise go through parser+engine.
    mode='text': user text goes through a language backend (offline heuristic by default)."""

    def __init__(self, mode="gold", backend=None, rng=None):
        self.mode, self.rng = mode, rng or random.Random(0)
        self.name = f"DARC V2 ({'text→backend→engine' if mode == 'text' else 'noisy ops→engine'})"
        self.e = DarcEngine(backend if mode == "text" else None, make_replies=False)
        self.traces, self.memory = [], {}

    def _noisy(self, ops):
        r, out, touched = self.rng, [], set()
        for op in ops:
            o = dict(op)
            touched.add((norm(o.get("subject", "_")), norm(o.get("attribute", ""))))
            if o["op"] in ALIAS and r.random() < 0.5:
                o["op"] = r.choice(ALIAS[o["op"]])
            if o.get("kind") == "FACT" and isinstance(o.get("value"), int) and o.get("unit") and r.random() < 0.5:
                o["value"] = f"{o['value']:,} {o.pop('unit')}"
            out.append(o)
        dups = [dict(m) for k, m in self.memory.items() if k not in touched and r.random() < 0.5]
        junk = [{"op": "FLY", "attribute": "x", "value": 1}] if r.random() < 0.2 else []
        raw = json.dumps({"operations": dups + out + junk})
        if r.random() < 0.3:
            raw = "Sure, here is the JSON:\n```json\n" + raw + "\n```"
        for op in ops:
            k = (norm(op.get("subject", "_")), norm(op.get("attribute", "")))
            if op.get("kind") == "FACT" and op["op"] in ("ADD", "REVISE", "CORRECT"):
                self.memory[k] = {kk: vv for kk, vv in op.items() if kk != "depends_on"} | {"op": "ADD"}
            elif op["op"] == "RETRACT":
                self.memory.pop(k, None)
        return raw

    def feed(self, turn: Turn):
        tr = self.e.process_turn(turn.text) if self.mode == "text" else self.e.ingest(self._noisy(turn.ops), turn.text)
        self.traces.append(tr)

    # -- queries
    def _nodes(self, s, a, kinds=(Kind.FACT, Kind.ASSUMPTION)):
        return [n for n in self.e.g.nodes.values() if n.kind in kinds and norm(n.attribute) == norm(a)
                and (norm(n.subject) or "_") == (norm(s) or "_") and n.status != Status.HYPOTHETICAL]

    def value(self, s, a):
        live = [n for n in self._nodes(s, a) if n.status == Status.ACTIVE]
        return live[0].value if live else None

    def claims(self, s, a):
        return {n.value for n in self._nodes(s, a) if n.status in (Status.ACTIVE, Status.DISPUTED)}

    def history_has(self, s, a, v):
        return any(h.value == v for n in self._nodes(s, a) for h in n.history)

    def wrong_marked(self, s, a, v):
        return any(h.value == v and h.wrong for n in self._nodes(s, a) for h in n.history)

    def disputed(self, s, a):
        return sum(n.status == Status.DISPUTED for n in self._nodes(s, a)) >= 2

    def stale(self, topic, opt):
        f = self.e.g.flags()
        for n in self.e.g.nodes.values():
            if n.kind == Kind.DECISION and norm(n.attribute) == norm(topic) and norm(n.value) == norm(opt) and n.status == Status.ACTIVE:
                return n.id in f["stale"]
        return False

    def stale_fact(self, s, a):
        f = self.e.g.flags()
        return any(n.id in f["stale"] for n in self._nodes(s, a) if n.status == Status.ACTIVE)

    def violated(self):
        return sum(1 for nid in self.e.g.flags()["violated"] if self.e.g.nodes[nid].kind == Kind.CONSTRAINT)

    def total(self):
        c = list(self.e.g.flags()["constraints"].values())
        return c[0]["total"] if c else None

    def whatif_broken(self):
        return any(w.get("constraints_broken") for t in self.traces for w in t.whatif)

    def clarified(self):
        return any(t.clarifications for t in self.traces)


class _Baseline:
    """Capabilities these memories simply do not have return None, which counts as a failure."""
    def feed(self, turn): ...
    def value(self, s, a): return None
    def claims(self, s, a): return set()
    def history_has(self, s, a, v): return False
    def wrong_marked(self, s, a, v): return None
    def disputed(self, s, a): return None
    def stale(self, t, o): return None
    def stale_fact(self, s, a): return None
    def violated(self): return None
    def total(self): return None
    def whatif_broken(self): return None
    def clarified(self): return None


def _key(o):
    if o.get("kind") == "DECISION":
        return ("decision", norm(o["attribute"]))
    if o.get("kind") == "CONSTRAINT":
        return ("constraint", norm(o.get("subject", "_")), norm(o["attribute"]))
    return (norm(o.get("subject", "_")), norm(o.get("attribute", "")))


class FlatKV(_Baseline):
    """The usual slot-filling memory: last write wins, hypotheticals are just writes."""
    name = "Flat key-value (overwrite)"

    def __init__(self): self.kv = {}

    def feed(self, turn):
        for o in turn.ops:
            k = _key(o)
            if o["op"] == "RETRACT":
                self.kv.pop(k, None)
            elif o["op"] != "CONFIRM":
                self.kv[k] = o.get("value", o.get("bound"))

    def value(self, s, a): return self.kv.get((norm(s), norm(a)))
    def claims(self, s, a): return {self.kv[(norm(s), norm(a))]} if (norm(s), norm(a)) in self.kv else set()
    def history_has(self, s, a, v): return self.value(s, a) == v


class AppendLog(_Baseline):
    """Keeps everything, resolves nothing: every statement appended, newest wins on read."""
    name = "Append-only log"

    def __init__(self): self.log = []

    def feed(self, turn):
        for o in turn.ops:
            self.log.append((_key(o), o["op"], o.get("value", o.get("bound"))))

    def value(self, s, a):
        for k, op, v in reversed(self.log):
            if k == (norm(s), norm(a)):
                return None if op == "RETRACT" else v
        return None

    def claims(self, s, a): return {v for k, op, v in self.log if k == (norm(s), norm(a)) and op != "RETRACT"}
    def history_has(self, s, a, v): return v in self.claims(s, a)


def run_scenario(sc: Scenario, system) -> list[tuple[str, Optional[bool]]]:
    results = []
    for i, turn in enumerate(sc.turns):
        system.feed(turn)
        for name, at, fn in sc.checks:
            if at == i:
                try:
                    r = fn(system)
                except Exception:
                    r = False
                results.append((name, None if r is None else bool(r)))
    return results
