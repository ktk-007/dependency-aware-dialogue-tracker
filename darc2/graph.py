"""Dependency graph with derived (not hand-propagated) STALE / VIOLATED flags.

Design choice: staleness is *computed* from edge version stamps, never pushed
through the graph by mutation. Each edge remembers the upstream version the
dependent last acknowledged. That makes propagation order-independent, easy to
audit, and impossible to leave half-updated.
"""
from __future__ import annotations

import copy
import re
from collections import defaultdict
from typing import Any, Optional

from .types import (Edge, Event, Kind, Node, SELECTED_STAGES, Status, Version,
                    norm, same_entity, same_value, to_number)

_PREFIX = {Kind.FACT: "F", Kind.ASSUMPTION: "A", Kind.CONSTRAINT: "C", Kind.DECISION: "D"}
_DIRECTION = {"<=": "U", "<": "U", ">=": "L", ">": "L", "==": "E"}


def cmp_ok(x: float, comparator: str, bound: float) -> bool:
    return {"<=": x <= bound, "<": x < bound, ">=": x >= bound, ">": x > bound,
            "==": abs(x - bound) < 1e-9}.get(comparator, True)


def ckey(subject: str, attribute: str, aggregate: str, comparator: Optional[str]) -> tuple:
    return (norm(subject) or "_", norm(attribute), aggregate, _DIRECTION.get(comparator or "", "?"))


class DependencyGraph:
    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []
        self.events: list[Event] = []
        self.turn = 0
        self._ctr: dict[str, int] = defaultdict(int)
        self._ev = 0
        self.whatif: dict[str, dict] = {}   # hypothetical node id -> impact preview

    # ------------------------------------------------------------ basics
    def new_id(self, kind: Kind, hypothetical: bool = False) -> str:
        p = "H" if hypothetical else _PREFIX[kind]
        self._ctr[p] += 1
        return f"{p}{self._ctr[p]}"

    def log(self, op: str, node_id: Optional[str], before: Any, after: Any,
            note: str = "", source: str = "model") -> Event:
        self._ev += 1
        e = Event(self._ev, self.turn, op, node_id, before, after, note, source)
        self.events.append(e)
        return e

    def clone(self) -> "DependencyGraph":
        return copy.deepcopy(self)

    # ------------------------------------------------------------ lookup
    def find(self, subject: str, attribute: str, kinds=(Kind.FACT, Kind.ASSUMPTION),
             statuses=(Status.ACTIVE, Status.DISPUTED), scope: Optional[str] = None) -> list[Node]:
        s, a = norm(subject) or "_", norm(attribute)
        pool = [n for n in self.nodes.values()
                if n.kind in kinds and n.status in statuses and norm(n.attribute) == a
                and norm(n.scope) == norm(scope)]
        exact = [n for n in pool if (norm(n.subject) or "_") == s]
        if exact:
            return exact
        if s == "_" and len({norm(n.subject) for n in pool}) == 1:
            return pool            # subject omitted, attribute unambiguous
        return []

    def resolve_ref(self, ref: str) -> tuple[Optional[Node], str]:
        ref = str(ref).strip()
        if ref in self.nodes:
            return self.nodes[ref], "id"
        live = [n for n in self.nodes.values() if n.status != Status.HYPOTHETICAL]
        sub = attr = None
        m = re.split(r"\s*(?:\.|·|->|::)\s*", ref, maxsplit=1)
        if len(m) == 2:
            sub, attr = m
        want_attr = norm(attr if attr else ref)
        cand = [n for n in live if n.status != Status.RETRACTED and
                (norm(n.attribute) == want_attr or
                 (n.kind == Kind.DECISION and norm(n.value) == want_attr))]
        if sub:
            cand = [n for n in cand if (norm(n.subject) or "_") == (norm(sub) or "_")]
        if len(cand) == 1:
            return cand[0], "label"
        if len(cand) > 1:
            return None, f"ambiguous reference '{ref}' matches {[n.id for n in cand]}"
        return None, f"no node matches '{ref}'"

    # ------------------------------------------------------------ edges
    def downstream(self, nid: str) -> set[str]:
        out, stack = set(), [nid]
        while stack:
            cur = stack.pop()
            for e in self.edges:
                if e.relation == "conflicts_with":
                    continue
                if e.src == cur and e.dst not in out:
                    out.add(e.dst)
                    stack.append(e.dst)
        return out

    def add_edge(self, src: str, dst: str, relation: str = "depends_on",
                 evidence: str = "") -> tuple[bool, str]:
        if src == dst:
            return False, "self-dependency"
        if relation == "conflicts_with":
            if any(e.relation == "conflicts_with" and {e.src, e.dst} == {src, dst} for e in self.edges):
                return False, "exists"
            self.edges.append(Edge(src, dst, relation, evidence, self.nodes[src].version))
            return True, "ok"
        if any(e.src == src and e.dst == dst and e.relation != "conflicts_with" for e in self.edges):
            return False, "exists"
        if src in self.downstream(dst):
            return False, f"would create a cycle ({dst} already feeds {src})"
        self.edges.append(Edge(src, dst, relation, evidence, self.nodes[src].version))
        return True, "ok"

    def acknowledge(self, dst: str) -> int:
        n = 0
        for e in self.edges:
            if e.dst == dst and e.relation != "conflicts_with":
                u = self.nodes.get(e.src)
                if u and (e.seen_version != u.version or (u.status == Status.RETRACTED and not e.ack_dead)):
                    e.seen_version = u.version
                    e.ack_dead = u.status == Status.RETRACTED
                    n += 1
        return n

    # ------------------------------------------------------------ derived flags
    def stale_reasons(self) -> dict[str, list[str]]:
        incoming: dict[str, list[Edge]] = defaultdict(list)
        for e in self.edges:
            if e.relation != "conflicts_with":
                incoming[e.dst].append(e)
        memo: dict[str, list[str]] = {}

        def rec(nid: str) -> list[str]:
            if nid in memo:
                return memo[nid]
            memo[nid] = []
            n = self.nodes[nid]
            if n.status in (Status.RETRACTED, Status.HYPOTHETICAL):
                return []
            if n.kind == Kind.DECISION and n.stage not in SELECTED_STAGES:
                return []          # an option that is merely being compared is not actionable
            reasons: list[str] = []
            for e in incoming[nid]:
                u = self.nodes.get(e.src)
                if u is None or u.status == Status.HYPOTHETICAL:
                    continue
                if u.status == Status.RETRACTED:
                    if not e.ack_dead:
                        reasons.append(f"{u.id} was retracted ({u.label})")
                elif u.status == Status.DISPUTED:
                    reasons.append(f"{u.id} is disputed ({u.label})")
                elif u.version > e.seen_version:
                    reasons.append(f"{u.id} changed v{e.seen_version}→v{u.version} ({u.label})")
                elif rec(u.id):
                    reasons.append(f"{u.id} is itself stale")
            memo[nid] = reasons
            return reasons

        return {nid: r for nid in self.nodes if (r := rec(nid))}

    def counted(self, n: Node) -> bool:
        """Does this node take part in constraint arithmetic right now?"""
        if n.status != Status.ACTIVE or n.kind == Kind.CONSTRAINT or n.scope:
            return False          # temporary (scoped) values are shown but never enter the arithmetic
        if n.kind == Kind.DECISION:
            return n.stage in SELECTED_STAGES
        s = norm(n.subject)
        if s and s != "_":
            owners = [d for d in self.nodes.values()
                      if d.kind == Kind.DECISION and d.group and d.status != Status.HYPOTHETICAL
                      and same_entity(d.value, n.subject)]
            # facts about an option only count once that option is selected
            if owners and not any(d.status == Status.ACTIVE and d.stage in SELECTED_STAGES for d in owners):
                return False
        return True

    def _is_option(self, subject) -> bool:
        """Is this subject one of the alternatives being chosen between? A limit on the thing being chosen
        applies to each of its options (a limit on 'the item' also binds a particular named item)."""
        return any(d.kind == Kind.DECISION and d.group and d.status != Status.RETRACTED and same_entity(d.value, subject)
                   for d in self.nodes.values())

    def evaluate_constraints(self) -> tuple[dict[str, list[str]], dict[str, dict]]:
        violated: dict[str, list[str]] = defaultdict(list)
        info: dict[str, dict] = {}
        for c in self.nodes.values():
            if c.kind != Kind.CONSTRAINT or c.status != Status.ACTIVE:
                continue
            if c.bound is None:   # a constraint without a numeric bound cannot be evaluated; never crash the turn
                continue
            attr, subj = norm(c.attribute), norm(c.subject)
            any_attr = c.attribute.strip() == "*"   # "*": every amount in the constraint's unit
            contrib, warns = [], []
            for n in self.nodes.values():
                if n.kind == Kind.CONSTRAINT:
                    continue
                if any_attr:
                    if not (c.unit and n.unit and norm(c.unit) == norm(n.unit)):
                        continue
                elif norm(n.attribute) != attr:
                    continue
                if subj not in ("", "_") and norm(n.subject) != subj and not self._is_option(n.subject):
                    continue
                if not self.counted(n):
                    continue
                if c.unit and n.unit and norm(c.unit) != norm(n.unit):
                    warns.append(f"{n.id}: unit '{n.unit}' ≠ constraint unit '{c.unit}', skipped")
                    continue
                contrib.append(n)
            nums = [(n, to_number(n.value)) for n in contrib]
            nums = [(n, x) for n, x in nums if x is not None]
            if c.aggregate == "count":
                total = float(len(contrib))
                ok = cmp_ok(total, c.comparator, c.bound)
                bad = [] if ok else contrib
            elif c.aggregate == "sum":
                total = sum(x for _, x in nums)
                ok = cmp_ok(total, c.comparator, c.bound) if nums else True
                bad = [] if ok else [n for n, _ in nums]
            else:
                total = None
                bad = [n for n, x in nums if not cmp_ok(x, c.comparator, c.bound)]
                ok = not bad
            for n in bad:
                violated[n.id].append(c.id)
            if not ok:
                violated[c.id].append(c.id)
            disputed = [n.id for n in self.nodes.values()
                        if n.status == Status.DISPUTED and n.kind != Kind.CONSTRAINT
                        and ((any_attr and c.unit and n.unit and norm(c.unit) == norm(n.unit)) or
                             (not any_attr and norm(n.attribute) == attr))
                        and (subj in ("", "_") or norm(n.subject) == subj)]
            info[c.id] = {"ok": ok, "total": total, "contributors": [n.id for n in contrib],
                          "violators": [n.id for n in bad], "warnings": warns,
                          "uncertain": disputed}
        return dict(violated), info

    def _live(self, n: Node) -> bool:
        if n.status != Status.ACTIVE:
            return False
        if n.kind == Kind.DECISION:
            return n.stage in SELECTED_STAGES
        if n.kind in (Kind.FACT, Kind.ASSUMPTION):
            s = norm(n.subject)
            if s and s != "_":
                owners = [d for d in self.nodes.values() if d.kind == Kind.DECISION and d.group
                          and d.status != Status.HYPOTHETICAL and same_entity(d.value, n.subject)]
                if owners and not any(d.status == Status.ACTIVE and d.stage in SELECTED_STAGES for d in owners):
                    return False
        return True

    def evaluate_conflicts(self) -> list[dict]:
        """Semantic incompatibilities the model declared (conflicts_with edges). The model supplies the
        judgement ("a steak order is incompatible with 'vegetarian'"); the engine only tracks whether both
        sides are currently live."""
        out = []
        for e in self.edges:
            if e.relation != "conflicts_with":
                continue
            a, b = self.nodes.get(e.src), self.nodes.get(e.dst)
            if a and b and self._live(a) and self._live(b):
                out.append({"a": a.id, "b": b.id, "evidence": e.evidence})
        return out

    def flags(self) -> dict:
        v, info = self.evaluate_constraints()
        conflicts = self.evaluate_conflicts()
        for c in conflicts:
            v.setdefault(c["a"], []).append(c["b"])
            v.setdefault(c["b"], []).append(c["a"])
        return {"stale": self.stale_reasons(), "violated": v, "constraints": info, "conflicts": conflicts}

    # ------------------------------------------------------------ views
    def committed(self) -> list[Node]:
        return [n for n in self.nodes.values() if n.status in (Status.ACTIVE, Status.DISPUTED)]

    def snapshot(self) -> dict:
        f = self.flags()
        return {
            "turn": self.turn,
            "nodes": {nid: {"label": n.label, "kind": n.kind.value, "status": n.status.value,
                            "stage": n.stage.value if n.stage else None, "version": n.version,
                            "stale": f["stale"].get(nid, []), "violated_by": f["violated"].get(nid, [])}
                      for nid, n in self.nodes.items()},
            "edges": [(e.src, e.dst, e.relation) for e in self.edges],
        }

    def new_version(self, n: Node, op: str, reason: str = "", wrong_prev: bool = False) -> None:
        if wrong_prev and n.history:
            n.history[-1].wrong = True
        n.version += 1
        if n.kind == Kind.CONSTRAINT:
            v = n.bound
        elif n.kind == Kind.DECISION:
            v = n.stage.value if n.stage else n.value      # a decision's history is its lifecycle
        else:
            v = n.value
        n.history.append(Version(self.turn, v, n.unit, op, reason))
