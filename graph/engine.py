"""Dependency graph of assumptions and decisions with typed slots, immutable event history, typed edges, and audit checks."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from numbers import Number
from typing import Any

import networkx as nx


class NodeType(str, Enum):
    ASSUMPTION = "assumption"
    DECISION = "decision"


class Status(str, Enum):
    ACTIVE = "active"
    CANDIDATE = "candidate"                  # multi-valued alternatives under consideration (neither selected yet)
    SELECTED = "selected"                    # explicitly chosen decision
    QUESTION = "question"                    # user asked a question / undecided option (not a commitment)
    TENTATIVE = "tentative"                  # ambiguous / 'maybe' possibility (not committed)
    CONFLICTED = "conflicted"                # simultaneous mutually-exclusive hard claims (unresolved conflict)
    DISPUTED = "disputed"                    # user disputed a previously attributed value (preserved in history)
    STALE = "stale"                          # possibly affected by an upstream change (needs revalidation)
    NEEDS_REVALIDATION = "needs_revalidation"
    UNCERTAIN = "uncertain"                  # evidence is missing or ambiguous (UNKNOWN checks)
    VIOLATED = "violated"                    # verified broken (one or more hard constraints fail)
    SUPERSEDED = "superseded"                # replaced by a newer user selection
    ALTERNATIVE = "alternative"              # candidate retained but not currently selected
    RETRACTED = "retracted"                  # user withdrew it


class EdgeRelation(str, Enum):
    CONSTRAINS = "CONSTRAINS"
    REQUIRES = "REQUIRES"
    SUPPORTS = "SUPPORTS"
    PREFERS = "PREFERS"
    CONFLICTS_WITH = "CONFLICTS_WITH"
    DERIVED_FROM = "DERIVED_FROM"
    SUPERSEDES = "SUPERSEDES"
    ALTERNATIVE_TO = "ALTERNATIVE_TO"
    EVIDENCES = "EVIDENCES"


NUMERIC_SLOTS = frozenset({"budget", "max_budget", "target_budget", "min_ram_gb", "gpu_vram_gb", "guests"})
SOFT_PREFERENCE_SLOTS = frozenset({
    "brand", "brand_openness", "color", "os", "preference",
    "product_preference", "aesthetic_preference", "spending_preference",
})
SUPPORT_SLOTS = frozenset({
    "purpose", "workload_current", "workload_future", "course",
    "lifespan", "budget_flexibility", "goal",
})


def infer_semantic_class(label: str, status: Status, modality: str, node_type: NodeType) -> str:
    """Classify node into canonical semantic_class per Section 5 of the architecture specification."""
    slot = label.strip().lower()
    if node_type == NodeType.DECISION:
        return "DECISION" if status == Status.SELECTED else "CANDIDATE"
    if slot == "goal":
        return "GOAL"
    if status == Status.QUESTION or modality == "question":
        return "QUESTION"
    if slot in ("purpose", "workload_current", "workload_future", "course"):
        return "CONTEXT"
    if status == Status.CANDIDATE or modality == "candidate":
        return "CANDIDATE"
    if modality == "hard_constraint" or slot in ("min_ram_gb", "gpu_vram_gb", "storage", "screen_size", "weight_limit"):
        return "HARD_CONSTRAINT"
    if modality == "preference" or slot in SOFT_PREFERENCE_SLOTS or slot == "budget_flexibility":
        return "SOFT_PREFERENCE"
    if slot == "budget":
        return "HARD_CONSTRAINT" if modality == "hard_constraint" else "ASSUMPTION"
    return "ASSUMPTION"


def validate_slot_value(label: str, value: Any) -> None:
    """Prevent cross-slot value contamination (e.g. writing 'Dell XPS 15' into numeric 'budget')."""
    slot = label.strip().lower()
    if slot in NUMERIC_SLOTS:
        if isinstance(value, bool) or not isinstance(value, Number):
            raise ValueError(f"Numeric slot '{label}' cannot accept non-numeric value: {value!r}")
        if float(value) <= 0:
            raise ValueError(f"Numeric slot '{label}' must be positive, got: {value!r}")


def infer_edge_relation(src_node: Node) -> str:
    """Determine semantic relation type for an edge from src_node to a decision."""
    slot = src_node.label.strip().lower()
    if src_node.modality in ("preference", "candidate") or slot in SOFT_PREFERENCE_SLOTS:
        if src_node.modality == "hard_constraint":
            return EdgeRelation.CONSTRAINS.value
        return EdgeRelation.PREFERS.value
    if slot in SUPPORT_SLOTS:
        return EdgeRelation.SUPPORTS.value
    return EdgeRelation.CONSTRAINS.value


@dataclass
class Node:
    id: str
    type: NodeType
    label: str
    value: Any = None
    status: Status = Status.ACTIVE
    history: list = field(default_factory=list)  # previous values (in chronological order)
    disputed_values: list = field(default_factory=list)  # values explicitly disputed by user (not deleted)
    modality: str = "committed"                  # committed | hard_constraint | preference | candidate | question | tentative | possible | conflict
    event_type: str = "ADDITION"                 # ADD | REVISE | RELAX | TIGHTEN | CONTRADICT | CLARIFY | REAFFIRM | DISPUTE_HISTORY | ...
    semantic_class: str = "ASSUMPTION"           # GOAL | HARD_CONSTRAINT | SOFT_PREFERENCE | CANDIDATE | DECISION | CONTEXT | ASSUMPTION | QUESTION | EVIDENCE
    valid_time: str = "current"                  # current | future | historical
    provenance: str = ""                         # source utterance snippet
    unit: str = ""                               # INR | GBP | USD | GB | TB | inch | kg
    specs: dict[str, Any] = field(default_factory=dict)          # verified/stated candidate specs
    check_results: dict[str, dict[str, str]] = field(default_factory=dict)  # per-constraint PASS/FAIL/UNKNOWN
    source_turn: int = 0


class DependencyGraph:
    """Edge u -> v means: v depends on (or is constrained/supported by) u."""

    def __init__(self) -> None:
        self.g = nx.DiGraph()
        self.state_version: int = 0
        self.turn_counter: int = 0
        self.event_log: list[dict[str, Any]] = []
        self.clarifications: dict[str, dict[str, Any]] = {}

    def add_clarification(self, slot: str, question: str, reason: str = "") -> str:
        """Register or return an open clarification with a stable clarification_id."""
        for cid, c in self.clarifications.items():
            if c["slot"] == slot and c["status"] == "open":
                return cid
        cid = f"CL{len(self.clarifications) + 1}"
        self.clarifications[cid] = {
            "clarification_id": cid,
            "slot": slot,
            "question": question,
            "reason": reason,
            "status": "open",
            "source_turn": self.turn_counter,
            "resolved_turn": None,
            "resolution_value": None,
        }
        return cid

    def resolve_clarification(self, slot: str, resolution_value: Any) -> list[str]:
        """Mark any open clarification for slot (or related slot) as resolved."""
        resolved_ids = []
        related_slots = {slot}
        if slot in ("gpu_vram_gb", "gpu"):
            related_slots |= {"gpu", "gpu_vram_gb"}
        if slot in ("budget", "max_budget", "target_budget"):
            related_slots |= {"budget", "max_budget", "target_budget"}
        for cid, c in self.clarifications.items():
            if c["slot"] in related_slots and c["status"] == "open":
                c["status"] = "resolved"
                c["resolved_turn"] = self.turn_counter
                c["resolution_value"] = resolution_value
                resolved_ids.append(cid)
        return resolved_ids

    def open_clarifications(self) -> list[dict[str, Any]]:
        return [dict(c) for c in self.clarifications.values() if c["status"] == "open"]

    def _record_event(self, event_type: str, target_id: str, old_val: Any, new_val: Any, provenance: str = "") -> None:
        self.state_version += 1
        self.event_log.append({
            "event_id": f"E{self.state_version}",
            "state_version": self.state_version,
            "turn": self.turn_counter,
            "event_type": event_type,
            "target_id": target_id,
            "old_value": old_val,
            "new_value": new_val,
            "provenance": provenance,
        })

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

    def edge_info(self, u: str, v: str) -> dict[str, str]:
        if not self.g.has_edge(u, v):
            return {}
        return dict(self.g.edges[u, v])

    # ---------- building ----------
    def _add(self, node: Node, depends_on: list[str]) -> None:
        if node.id in self.g:
            raise ValueError(f"Node already exists: {node.id}")
        if node.type == NodeType.ASSUMPTION:
            validate_slot_value(node.label, node.value)
        for d in depends_on:
            self.node(d)  # raises KeyError if missing
        self.g.add_node(node.id, data=node)
        for d in depends_on:
            src = self.node(d)
            rel = infer_edge_relation(src)
            self.g.add_edge(
                d,
                node.id,
                relation=rel,
                rationale=f"{src.label} ({d}) {rel.lower()} {node.label} ({node.id})",
                provenance=node.provenance or src.provenance,
            )
        self._record_event(node.event_type, node.id, None, node.value, node.provenance)
        if node.type == NodeType.ASSUMPTION and "underspecified" not in str(node.value).lower():
            self.resolve_clarification(node.label, node.value)

    def add_assumption(
        self,
        nid: str,
        label: str,
        value: Any,
        status: Status = Status.ACTIVE,
        modality: str = "committed",
        event_type: str = "ADDITION",
        provenance: str = "",
        unit: str = "",
        valid_time: str = "current",
        semantic_class: str = "",
    ) -> None:
        sem_cls = semantic_class or infer_semantic_class(label, status, modality, NodeType.ASSUMPTION)
        self._add(
            Node(
                nid,
                NodeType.ASSUMPTION,
                label,
                value,
                status=status,
                modality=modality,
                event_type=event_type,
                semantic_class=sem_cls,
                valid_time=valid_time,
                provenance=provenance,
                unit=unit,
                source_turn=self.turn_counter,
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
        unit: str = "",
        specs: dict[str, Any] | None = None,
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
                semantic_class="CANDIDATE",
                provenance=provenance,
                unit=unit,
                specs=dict(specs or {}),
                source_turn=self.turn_counter,
            ),
            depends_on,
        )

    # ---------- changes ----------
    def _mark_downstream(self, nid: str) -> list[str]:
        """Mark every ACTIVE/UNCERTAIN node that depends (directly or not) on nid as STALE for re-evaluation."""
        src = self.node(nid)
        # Relaxing budget_flexibility alone without changing numeric budget does not invalidate decisions
        if src.label == "budget_flexibility" and src.event_type == "RELAX":
            return []
        downstream = nx.descendants(self.g, nid)
        marked = []
        for other in self.g.nodes:  # insertion order = valid dependency order
            if other in downstream and self.status(other) in (Status.ACTIVE, Status.UNCERTAIN):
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
        provenance: str = "",
    ) -> list[str]:
        """Change a node's value. Returns ids newly marked STALE."""
        n = self.node(nid)
        if n.type == NodeType.ASSUMPTION:
            validate_slot_value(n.label, new_value)
        if n.value == new_value and n.status == status and n.modality == modality:
            return []
        old_val = n.value
        if n.value != new_value:
            n.history.append(n.value)
        # Auto-classify numeric TIGHTEN vs RELAX if generic EXPLICIT_REVISION was passed
        if event_type == "EXPLICIT_REVISION" and isinstance(old_val, Number) and isinstance(new_value, Number):
            if n.label in ("min_ram_gb", "gpu_vram_gb"):
                event_type = "TIGHTEN" if float(new_value) > float(old_val) else "RELAX"
            elif n.label == "budget":
                event_type = "TIGHTEN" if float(new_value) < float(old_val) else "EXPLICIT_REVISION"
        n.value = new_value
        n.status = status
        n.modality = modality
        n.event_type = event_type
        n.semantic_class = infer_semantic_class(n.label, status, modality, n.type)
        if provenance:
            n.provenance = provenance
        self._record_event(event_type, nid, old_val, new_value, provenance)
        if n.type == NodeType.ASSUMPTION and "underspecified" not in str(new_value).lower():
            self.resolve_clarification(n.label, new_value)
        # Update outgoing edge relations if modality changed (e.g. preference -> hard_constraint)
        for succ in self.g.successors(nid):
            rel = infer_edge_relation(n)
            self.g.edges[nid, succ]["relation"] = rel
        return self._mark_downstream(nid)

    def dispute_history(self, nid: str, disputed_value: Any = None, provenance: str = "") -> list[str]:
        """Mark a previously attributed value as DISPUTED without erasing evidence (Section 6 / C9)."""
        n = self.node(nid)
        old_val = n.value
        target_disputed = disputed_value if disputed_value is not None else old_val
        if target_disputed not in n.disputed_values:
            n.disputed_values.append(target_disputed)
        if old_val not in n.history:
            n.history.append(old_val)
        n.status = Status.DISPUTED
        n.event_type = "DISPUTE_HISTORY"
        if provenance:
            n.provenance = provenance
        self._record_event("DISPUTE_HISTORY", nid, old_val, {"disputed": target_disputed}, provenance)
        return self._mark_downstream(nid)

    def mark_conflicted(self, nid: str, conflicting_values: list[Any], provenance: str = "") -> list[str]:
        """Record an unresolved hard conflict on an assumption without overwriting prior evidence."""
        n = self.node(nid)
        old_val = n.value
        if n.value not in n.history:
            n.history.append(n.value)
        n.value = conflicting_values
        n.status = Status.CONFLICTED
        n.modality = "conflict"
        n.event_type = "CONTRADICTION"
        if provenance:
            n.provenance = provenance
        self._record_event("CONTRADICTION", nid, old_val, conflicting_values, provenance)
        return self._mark_downstream(nid)

    def retract(self, nid: str) -> list[str]:
        """User withdraws a node. Returns ids newly marked STALE."""
        n = self.node(nid)
        old_val = n.value
        n.status = Status.RETRACTED
        n.event_type = "WITHDRAWAL"
        self._record_event("WITHDRAWAL", nid, old_val, None, n.provenance)
        return self._mark_downstream(nid)

    def confirm(self, nid: str) -> None:
        """User or verifier confirms that this node holds."""
        n = self.node(nid)
        if n.status in (Status.STALE, Status.NEEDS_REVALIDATION, Status.VIOLATED, Status.CANDIDATE, Status.TENTATIVE, Status.UNCERTAIN):
            n.status = Status.ACTIVE
            n.modality = "committed"

    def mark_violated(self, nid: str) -> None:
        self.node(nid).status = Status.VIOLATED

    def mark_uncertain(self, nid: str) -> None:
        self.node(nid).status = Status.UNCERTAIN

    # ---------- output ----------
    def snapshot(self) -> list[dict]:
        return [
            {
                "id": nid,
                "type": self.node(nid).type.value,
                "label": self.node(nid).label,
                "value": self.node(nid).value,
                "unit": self.node(nid).unit,
                "status": self.node(nid).status.value,
                "modality": self.node(nid).modality,
                "event_type": self.node(nid).event_type,
                "semantic_class": self.node(nid).semantic_class,
                "valid_time": self.node(nid).valid_time,
                "provenance": self.node(nid).provenance,
                "source_turn": self.node(nid).source_turn,
                "history": list(self.node(nid).history),
                "disputed_values": list(self.node(nid).disputed_values),
                "depends_on": self.depends_on(nid),
                "specs": dict(self.node(nid).specs),
                "check_results": dict(self.node(nid).check_results),
                "edge_relations": {
                    pred: self.g.edges[pred, nid].get("relation", "CONSTRAINS")
                    for pred in self.depends_on(nid)
                },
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
