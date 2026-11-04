"""Constraint checker: decides whether a STALE (or newly added) decision still holds."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from numbers import Number
from typing import Iterable

import networkx as nx

from graph.engine import DependencyGraph, NodeType, Status


class Verdict(str, Enum):
    VALID = "valid"
    VIOLATED = "violated"
    UNCLEAR = "unclear"


@dataclass
class Result:
    node_id: str
    verdict: Verdict
    reason: str


def _is_num(x) -> bool:
    return isinstance(x, Number) and not isinstance(x, bool)


@dataclass
class BudgetTotal:
    """Sum of the cost decisions must not exceed the budget assumption."""
    budget_id: str
    cost_ids: list[str]

    @property
    def nodes(self) -> set[str]:
        return set(self.cost_ids)

    @property
    def covers(self) -> set[str]:
        return {self.budget_id}

    def check(self, g: DependencyGraph) -> list[Result]:
        members = [c for c in self.cost_ids if c in g.g]
        if g.status(self.budget_id) == Status.CONFLICTED:
            return [Result(c, Verdict.VIOLATED, f"{self.budget_id} has an unresolved conflict") for c in members]
        budget = g.value(self.budget_id)
        if not _is_num(budget):
            return [Result(c, Verdict.UNCLEAR, f"{self.budget_id} has no numeric value")
                    for c in members]
        active_or_stale = [
            c for c in members
            if g.status(c) in (Status.ACTIVE, Status.STALE) and _is_num(g.value(c))
        ]
        live = active_or_stale or [
            c for c in members
            if g.status(c) != Status.RETRACTED and _is_num(g.value(c))
        ]
        total = sum(g.value(c) for c in live)
        if total <= budget:
            verdict, reason = Verdict.VALID, f"total cost {total} <= budget {budget}"
        else:
            verdict, reason = Verdict.VIOLATED, f"total cost {total} > budget {budget}"
        return [Result(c, verdict, reason) for c in members]


@dataclass
class AllowedValues:
    """A decision is only valid while a source assumption has an allowed value."""
    node_id: str
    source_id: str
    allowed: frozenset

    @property
    def nodes(self) -> set[str]:
        return {self.node_id}

    @property
    def covers(self) -> set[str]:
        return {self.source_id}

    def check(self, g: DependencyGraph) -> list[Result]:
        if g.status(self.source_id) == Status.CONFLICTED:
            return [Result(self.node_id, Verdict.VIOLATED, f"{self.source_id} has an unresolved conflict: {g.value(self.source_id)}")]
        v = g.value(self.source_id)
        if v is None:
            return [Result(self.node_id, Verdict.UNCLEAR, f"{self.source_id} has no value")]
        if isinstance(v, (list, tuple, set)):
            if any(item in self.allowed for item in v):
                return [Result(self.node_id, Verdict.VALID, f"{self.source_id} candidates {list(v)} match allowed {sorted(self.allowed)}")]
            return [Result(self.node_id, Verdict.VIOLATED, f"{self.source_id} = {list(v)} is not allowed")]
        if v in self.allowed:
            return [Result(self.node_id, Verdict.VALID, f"{self.source_id} = {v} is allowed")]
        return [Result(self.node_id, Verdict.VIOLATED, f"{self.source_id} = {v} is not allowed")]


@dataclass
class MinValue:
    """A decision's numeric value must be >= the source assumption's minimum requirement."""
    node_id: str
    source_id: str

    @property
    def nodes(self) -> set[str]:
        return {self.node_id}

    @property
    def covers(self) -> set[str]:
        return {self.source_id}

    def check(self, g: DependencyGraph) -> list[Result]:
        if self.node_id not in g.g:
            return []
        if g.status(self.source_id) == Status.CONFLICTED:
            return [Result(self.node_id, Verdict.VIOLATED, f"{self.source_id} has an unresolved conflict")]
        req = g.value(self.source_id)
        val = g.value(self.node_id)
        if not _is_num(req) or not _is_num(val):
            return [Result(self.node_id, Verdict.UNCLEAR, f"{self.source_id} or {self.node_id} is non-numeric")]
        if val >= req:
            return [Result(self.node_id, Verdict.VALID, f"{val} >= required min {req} ({self.source_id})")]
        return [Result(self.node_id, Verdict.VIOLATED, f"{val} < required min {req} ({self.source_id})")]


@dataclass
class Exclusive:
    """At most one of these decisions can be active at the same time."""
    ids: list[str]

    @property
    def nodes(self) -> set[str]:
        return set(self.ids)

    @property
    def covers(self) -> set[str]:
        return set()

    def check(self, g: DependencyGraph) -> list[Result]:
        live = [i for i in self.ids if i in g.g and g.status(i) != Status.RETRACTED]
        if len(live) > 1:
            return [Result(i, Verdict.VIOLATED, f"{live} cannot all be chosen") for i in live]
        return [Result(i, Verdict.VALID, "no conflicting choice") for i in live]


def _decide(g: DependencyGraph, constraints: list, nid: str, found: list[Result]) -> Result:
    stale = g.status(nid) == Status.STALE

    ancestors = nx.ancestors(g.g, nid)
    conflicted = sorted(a for a in ancestors if g.status(a) == Status.CONFLICTED)
    if conflicted:
        return Result(nid, Verdict.VIOLATED, f"blocked by unresolved conflict on {conflicted}")

    violated = [r for r in found if r.verdict == Verdict.VIOLATED]
    if violated:
        return Result(nid, Verdict.VIOLATED, "; ".join(r.reason for r in violated))

    blocked = sorted(a for a in ancestors
                     if g.status(a) in (Status.RETRACTED, Status.VIOLATED))
    if blocked:
        return Result(nid, Verdict.UNCLEAR, f"depends on {blocked}, which are retracted or violated")

    unclear = [r for r in found if r.verdict == Verdict.UNCLEAR]
    if unclear:
        return Result(nid, Verdict.UNCLEAR, "; ".join(r.reason for r in unclear))

    if not found and g.depends_on(nid):
        return Result(nid, Verdict.UNCLEAR, "no constraint covers this decision")

    if stale:
        covered = set().union(*(c.covers for c in constraints if nid in c.nodes))
        needed = {
            a for a in ancestors
            if g.node(a).type == NodeType.ASSUMPTION and g.status(a) not in (Status.QUESTION, Status.TENTATIVE)
        }
        missing = sorted(needed - covered)
        if missing:
            return Result(nid, Verdict.UNCLEAR, f"no check covers {missing}")

    reasons = "; ".join(r.reason for r in found) or "no applicable constraint"
    return Result(nid, Verdict.VALID, reasons)


def verify(g: DependencyGraph, constraints: list,
           extra_nodes: Iterable[str] = ()) -> list[Result]:
    """Check every STALE node (plus extra_nodes, e.g. a decision just added).

    VALID -> back to active, VIOLATED -> marked violated, UNCLEAR -> stays as is.
    """
    targets = [n for n in g.g.nodes if g.status(n) == Status.STALE]
    for n in extra_nodes:
        if n not in targets and g.status(n) != Status.RETRACTED:
            targets.append(n)

    by_node: dict[str, list[Result]] = {}
    for c in constraints:
        for r in c.check(g):
            by_node.setdefault(r.node_id, []).append(r)

    results = [_decide(g, constraints, n, by_node.get(n, [])) for n in targets]
    for r in results:
        if r.verdict == Verdict.VALID:
            g.confirm(r.node_id)
        elif r.verdict == Verdict.VIOLATED:
            g.mark_violated(r.node_id)
    return results
