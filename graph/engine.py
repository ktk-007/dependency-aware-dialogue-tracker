"""Dependency graph of assumptions and decisions with modality, candidate sets, questions, and conflicts."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import networkx as nx


class NodeType(str, Enum):
    ASSUMPTION = "assumption"
    DECISION = "decision"


class Status(str, Enum):
    ACTIVE = "active"
    CANDIDATE = "candidate"      # multi-valued alternatives under consideration (neither selected yet)
    QUESTION = "question"        # user asked a question / undecided option (not a commitment)
    TENTATIVE = "tentative"      # ambiguous / 'maybe' possibility (not committed)
    CONFLICTED = "conflicted"    # simultaneous mutually-exclusive hard claims (unresolved conflict)
    STALE = "stale"              # possibly affected by an upstream change
    VIOLATED = "violated"        # verified broken (set by the constraint checker)
    RETRACTED = "retracted"      # user withdrew it


@dataclass
class Node:
    id: str
    type: NodeType
    label: str
    value: Any = None
    status: Status = Status.ACTIVE
    history: list = field(default_factory=list)  # previous values
    modality: str = "committed"                  # committed | candidate | question | tentative | conflict
    event_type: str = "ADDITION"                 # ADDITION | CANDIDATE | QUESTION | EXPLICIT_REVISION | CONTRADICTION | ...
    provenance: str = ""                         # source utterance snippet


class DependencyGraph:
    """Edge u -> v means: v depends on u."""

    def __init__(self) -> None:
        self.g = nx.DiGraph()

    # ---------- access ----------
    def node(self, nid: str) -> Node:
        if nid not in self.g:
            raise KeyError(f"Unknown node: {nid}")
        return self.g.nodes[nid]["data"]

    def status(self, nid: str) -> Status:
        return self.node(nid).status

    def value(self, nid: str) -> Any:
        return self.node(nid).value

    def depends_on(self, nid: str) -> list[str]:
        return list(self.g.predecessors(nid))

    def dependents(self, nid: str) -> list[str]:
        return list(self.g.successors(nid))

    # ---------- building ----------
    def _add(self, node: Node, depends_on: list[str]) -> None:
        if node.id in self.g:
            raise ValueError(f"Node already exists: {node.id}")
        for d in depends_on:
            self.node(d)  # raises KeyError if missing
        self.g.add_node(node.id, data=node)
        for d in depends_on:
            self.g.add_edge(d, node.id)

    def add_assumption(
        self,
        nid: str,
        label: str,
        value: Any,
        status: Status = Status.ACTIVE,
        modality: str = "committed",
        event_type: str = "ADDITION",
        provenance: str = "",
    ) -> None:
        self._add(
            Node(
                nid,
                NodeType.ASSUMPTION,
                label,
                value,
                status=status,
                modality=modality,
                event_type=event_type,
                provenance=provenance,
            ),
            [],
        )

    def add_decision(
        self,
        nid: str,
        label: str,
        depends_on: list[str],
        value: Any = None,
        provenance: str = "",
    ) -> None:
        self._add(
            Node(
                nid,
                NodeType.DECISION,
                label,
                value,
                status=Status.ACTIVE,
                modality="committed",
                event_type="DECISION",
                provenance=provenance,
            ),
            depends_on,
        )

    # ---------- changes ----------
    def _mark_downstream(self, nid: str) -> list[str]:
        """Mark every ACTIVE node that depends (directly or not) on nid as STALE."""
        downstream = nx.descendants(self.g, nid)
        marked = []
        for other in self.g.nodes:  # insertion order = valid dependency order
            if other in downstream and self.status(other) == Status.ACTIVE:
                self.node(other).status = Status.STALE
                marked.append(other)
        return marked

    def revise(
        self,
        nid: str,
        new_value: Any,
        status: Status = Status.ACTIVE,
        modality: str = "committed",
        event_type: str = "EXPLICIT_REVISION",
    ) -> list[str]:
        """Change a node's value. Returns ids newly marked STALE."""
        n = self.node(nid)
        if n.value == new_value and n.status == status:
            return []
        if n.value != new_value:
            n.history.append(n.value)
        n.value = new_value
        n.status = status
        n.modality = modality
        n.event_type = event_type
        return self._mark_downstream(nid)

    def mark_conflicted(self, nid: str, conflicting_values: list[Any], provenance: str = "") -> list[str]:
        """Record an unresolved hard conflict on an assumption without overwriting prior evidence."""
        n = self.node(nid)
        if n.value not in n.history:
            n.history.append(n.value)
        n.value = conflicting_values
        n.status = Status.CONFLICTED
        n.modality = "conflict"
        n.event_type = "CONTRADICTION"
        if provenance:
            n.provenance = provenance
        return self._mark_downstream(nid)

    def retract(self, nid: str) -> list[str]:
        """User withdraws a node. Returns ids newly marked STALE."""
        self.node(nid).status = Status.RETRACTED
        self.node(nid).event_type = "WITHDRAWAL"
        return self._mark_downstream(nid)

    def confirm(self, nid: str) -> None:
        """User says: keep this node as it is."""
        n = self.node(nid)
        if n.status in (Status.STALE, Status.VIOLATED, Status.CANDIDATE, Status.TENTATIVE):
            n.status = Status.ACTIVE
            n.modality = "committed"

    def mark_violated(self, nid: str) -> None:
        self.node(nid).status = Status.VIOLATED

    # ---------- output ----------
    def snapshot(self) -> list[dict]:
        return [
            {
                "id": nid,
                "type": self.node(nid).type.value,
                "label": self.node(nid).label,
                "value": self.node(nid).value,
                "status": self.node(nid).status.value,
                "modality": self.node(nid).modality,
                "event_type": self.node(nid).event_type,
                "history": list(self.node(nid).history),
                "depends_on": self.depends_on(nid),
            }
            for nid in self.g.nodes
        ]

    def to_text(self) -> str:
        """Compact text form (also the future input format for the LM)."""
        lines = []
        for nid in self.g.nodes:
            n = self.node(nid)
            line = f"{nid} [{n.type.value}|{n.status.value}] {n.label} = {n.value}"
            deps = self.depends_on(nid)
            if deps:
                line += " <- " + ", ".join(deps)
            lines.append(line)
        return "\n".join(lines)
