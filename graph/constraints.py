"""Constraint checker: decides whether a STALE (or newly added) decision holds, with per-constraint PASS/FAIL/UNKNOWN auditing."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from numbers import Number
from typing import Any, Iterable

import networkx as nx

from graph.engine import DependencyGraph, EdgeRelation, NodeType, Status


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
            if g.status(c) in (Status.ACTIVE, Status.STALE, Status.UNCERTAIN, Status.NEEDS_REVALIDATION)
            and _is_num(g.value(c))
        ]
        live = active_or_stale or [
            c for c in members
            if g.status(c) not in (Status.RETRACTED, Status.SUPERSEDED) and _is_num(g.value(c))
        ]
        total = sum(g.value(c) for c in live)
        if total <= budget:
            verdict, reason = Verdict.VALID, f"total cost {total} <= budget {budget}"
            for c in members:
                if g.g.has_edge(self.budget_id, c):
                    g.g.edges[self.budget_id, c]["relation"] = EdgeRelation.CONSTRAINS.value
        else:
            verdict, reason = Verdict.VIOLATED, f"total cost {total} > budget {budget}"
            for c in members:
                if g.g.has_edge(self.budget_id, c):
                    g.g.edges[self.budget_id, c]["relation"] = EdgeRelation.CONFLICTS_WITH.value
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


def evaluate_decision_checks(g: DependencyGraph, nid: str) -> dict[str, dict[str, str]]:
    """Compute auditable PASS / FAIL / UNKNOWN status for each upstream constraint on decision nid."""
    if nid not in g.g or g.node(nid).type != NodeType.DECISION:
        return {}
    nd = g.node(nid)
    specs = nd.specs or {}
    checks: dict[str, dict[str, str]] = {}

    for pred in g.depends_on(nid):
        pa = g.node(pred)
        slot = pa.label.strip().lower()
        pval = pa.value
        if pa.status == Status.CONFLICTED:
            checks[slot] = {"status": "FAIL", "detail": f"Unresolved conflict on {slot}: {pval}"}
            continue
        if pa.status in (Status.QUESTION, Status.TENTATIVE):
            checks[slot] = {"status": "UNKNOWN", "detail": f"{slot} is an uncommitted {pa.status.value}: {pval}"}
            continue

        if slot in ("budget", "max_budget"):
            c_price = specs.get("price", nd.value if _is_num(nd.value) else None)
            if _is_num(c_price) and _is_num(pval):
                if specs.get("expense_item"):
                    sibling_expenses = [
                        d for d in g.g.successors(pred)
                        if g.node(d).type == NodeType.DECISION
                        and g.status(d) != Status.RETRACTED
                        and g.node(d).specs.get("expense_item")
                        and _is_num(g.value(d))
                    ]
                    total_alloc = sum(float(g.value(d)) for d in sibling_expenses) if sibling_expenses else float(c_price)
                    num_total = int(total_alloc) if float(total_alloc).is_integer() else total_alloc
                    if total_alloc <= float(pval):
                        rem = float(pval) - total_alloc
                        num_rem = int(rem) if float(rem).is_integer() else rem
                        checks["budget"] = {
                            "status": "PASS",
                            "detail": (
                                f"Expense {c_price:,} fits within budget {pval:,} "
                                f"(total allocated {num_total:,} <= {pval:,}, remaining {num_rem:,})"
                            ),
                        }
                    else:
                        over = total_alloc - float(pval)
                        num_over = int(over) if float(over).is_integer() else over
                        checks["budget"] = {
                            "status": "FAIL",
                            "detail": (
                                f"Total allocated {num_total:,} exceeds active budget {pval:,} by {num_over:,} "
                                f"(item {nd.label}={c_price:,})"
                            ),
                        }
                elif float(c_price) <= float(pval):
                    checks["budget"] = {
                        "status": "PASS",
                        "detail": f"Price {c_price:,} <= budget {pval:,} ({specs.get('evidence_source', 'user-provided')})",
                    }
                else:
                    checks["budget"] = {
                        "status": "FAIL",
                        "detail": f"Price {c_price:,} exceeds active budget {pval:,}",
                    }
            else:
                checks["budget"] = {"status": "UNKNOWN", "detail": "Candidate price or numeric budget not specified"}

        elif slot == "min_ram_gb":
            c_ram = specs.get("ram_gb")
            if c_ram is None and _is_num(nd.value) and "gb" in nd.label.lower():
                c_ram = nd.value
            if _is_num(c_ram) and _is_num(pval):
                if float(c_ram) >= float(pval):
                    checks["min_ram_gb"] = {"status": "PASS", "detail": f"RAM {c_ram}GB >= required {pval}GB"}
                else:
                    checks["min_ram_gb"] = {"status": "FAIL", "detail": f"RAM {c_ram}GB < required {pval}GB"}
            else:
                checks["min_ram_gb"] = {
                    "status": "UNKNOWN",
                    "detail": f"Candidate RAM configuration not verified against required >= {pval}GB",
                }

        elif slot == "storage":
            c_storage = specs.get("storage")
            if c_storage:
                if str(c_storage).lower() == str(pval).lower():
                    checks["storage"] = {"status": "PASS", "detail": f"Storage {c_storage} matches required {pval}"}
                else:
                    checks["storage"] = {"status": "FAIL", "detail": f"Storage {c_storage} != required {pval}"}
            else:
                checks["storage"] = {
                    "status": "UNKNOWN",
                    "detail": f"Candidate storage configuration not verified against required {pval}",
                }

        elif slot == "gpu":
            c_gpu = specs.get("gpu")
            if "underspecified" in str(pval).lower() or "decent vram" in str(pval).lower():
                checks["gpu"] = {
                    "status": "UNKNOWN",
                    "detail": f"GPU requirement ({pval}) has underspecified VRAM minimum and candidate GPU is unverified",
                }
            elif c_gpu:
                if str(c_gpu).lower() == str(pval).lower():
                    checks["gpu"] = {"status": "PASS", "detail": f"GPU {c_gpu} matches {pval}"}
                else:
                    checks["gpu"] = {"status": "FAIL", "detail": f"GPU {c_gpu} != required {pval}"}
            else:
                checks["gpu"] = {
                    "status": "UNKNOWN",
                    "detail": f"Candidate GPU/VRAM configuration not verified against required {pval}",
                }

        elif slot == "gpu_vram_gb":
            c_vram = specs.get("gpu_vram_gb")
            if _is_num(c_vram) and _is_num(pval):
                if float(c_vram) >= float(pval):
                    checks["gpu_vram_gb"] = {"status": "PASS", "detail": f"Candidate VRAM {c_vram}GB >= required {pval}GB"}
                else:
                    checks["gpu_vram_gb"] = {"status": "FAIL", "detail": f"Candidate VRAM {c_vram}GB < required {pval}GB"}
            else:
                checks["gpu_vram_gb"] = {
                    "status": "UNKNOWN",
                    "detail": f"Candidate GPU VRAM configuration not verified against required >= {pval}GB",
                }

        elif slot == "brand":
            c_brand = specs.get("brand")
            allowed_list = pval if isinstance(pval, list) else [pval]
            if c_brand:
                if any(str(c_brand).lower() == str(b).lower() for b in allowed_list):
                    checks["brand"] = {
                        "status": "PASS",
                        "detail": f"Brand {c_brand} matches {pa.modality} {pval}",
                    }
                else:
                    checks["brand"] = {
                        "status": "FAIL",
                        "detail": f"Brand {c_brand} does not match {pval}",
                    }
            else:
                checks["brand"] = {"status": "PASS" if isinstance(pval, list) else "UNKNOWN", "detail": f"Brand preference: {pval}"}

        elif slot in ("purpose", "product_preference", "aesthetic_preference"):
            checks[slot] = {"status": "PASS", "detail": f"Preference/rationale recorded: {pval}"}

    if specs.get("unverified_specs"):
        checks["configuration"] = {
            "status": "UNKNOWN",
            "detail": f"Exact SKU/generation configuration for '{nd.label}' is not proven in evidence",
        }
        checks["evidence"] = {
            "status": "PASS",
            "detail": f"Price/candidate source: {specs.get('evidence_source', 'user-provided figure')}",
        }

    nd.check_results = checks
    return checks


def _decide(g: DependencyGraph, constraints: list, nid: str, found: list[Result]) -> Result:
    stale = g.status(nid) in (Status.STALE, Status.NEEDS_REVALIDATION, Status.UNCERTAIN)
    checks = evaluate_decision_checks(g, nid)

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

    # Do not allow UNKNOWN hardware/configuration checks on candidate evaluations to silently pass
    nd = g.node(nid)
    if nd.specs.get("unverified_specs"):
        unknown_slots = [k for k, v in checks.items() if v["status"] == "UNKNOWN"]
        if unknown_slots:
            passed_slots = [k for k, v in checks.items() if v["status"] == "PASS"]
            return Result(
                nid,
                Verdict.UNCLEAR,
                f"Checked {passed_slots or ['price']}: PASS, but required checks {unknown_slots} are UNKNOWN (unverified configuration)",
            )

    if not found and g.depends_on(nid):
        return Result(nid, Verdict.UNCLEAR, "no constraint covers this decision")

    if stale:
        covered = set().union(*(c.covers for c in constraints if nid in c.nodes))
        needed = {
            a for a in ancestors
            if g.node(a).type == NodeType.ASSUMPTION
            and g.status(a) not in (Status.QUESTION, Status.TENTATIVE)
            and g.node(a).label not in ("budget_flexibility", "goal")
        }
        missing = sorted(needed - covered)
        if missing:
            return Result(nid, Verdict.UNCLEAR, f"no check covers {missing}")

    reasons = "; ".join(r.reason for r in found) or "no applicable constraint"
    return Result(nid, Verdict.VALID, reasons)


def verify(g: DependencyGraph, constraints: list,
           extra_nodes: Iterable[str] = ()) -> list[Result]:
    """Check every STALE/UNCERTAIN node (plus extra_nodes, e.g. a decision just added).

    VALID -> back to active, VIOLATED -> marked violated, UNCLEAR -> marked uncertain (if unverified_specs) or stays stale.
    """
    targets = [n for n in g.g.nodes if g.status(n) in (Status.STALE, Status.NEEDS_REVALIDATION, Status.UNCERTAIN)]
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
        elif r.verdict == Verdict.UNCLEAR and g.node(r.node_id).specs.get("unverified_specs"):
            g.mark_uncertain(r.node_id)
    return results


def compute_budget_breakdown(g: DependencyGraph) -> dict[str, Any] | None:
    """Deterministically compute itemized expense allocations and remaining budget from the active graph."""
    budget_node = None
    for nid in g.g.nodes:
        nd = g.node(nid)
        if (
            nd.type == NodeType.ASSUMPTION
            and nd.status not in (Status.RETRACTED, Status.DISPUTED)
            and nd.label.strip().lower() in ("budget", "max_budget", "total_budget")
            and _is_num(nd.value)
        ):
            budget_node = nd
            break
    if budget_node is None:
        return None

    expense_items: list[dict[str, Any]] = []
    for nid in g.g.nodes:
        nd = g.node(nid)
        if nd.type != NodeType.DECISION or nd.status == Status.RETRACTED:
            continue
        if not _is_num(nd.value):
            continue
        is_expense = bool(nd.specs.get("expense_item")) or (
            budget_node.id in g.depends_on(nid)
            and not nd.specs.get("brand")
            and not nd.specs.get("ram_gb")
            and not nd.label.lower().startswith("search ")
            and "laptop" not in nd.label.lower()
        )
        if is_expense:
            amt = int(nd.value) if float(nd.value).is_integer() else float(nd.value)
            expense_items.append({
                "id": nid,
                "label": nd.label,
                "amount": amt,
                "category": nd.specs.get("category", "expense"),
                "status": nd.status.value,
                "unit": nd.unit or budget_node.unit or "",
            })

    if not expense_items:
        return None

    total_b = int(budget_node.value) if float(budget_node.value).is_integer() else float(budget_node.value)
    total_alloc = sum(item["amount"] for item in expense_items)
    if isinstance(total_alloc, float) and total_alloc.is_integer():
        total_alloc = int(total_alloc)
    rem = total_b - total_alloc
    if isinstance(rem, float) and rem.is_integer():
        rem = int(rem)
    over = max(0, total_alloc - total_b)
    if isinstance(over, float) and over.is_integer():
        over = int(over)

    return {
        "budget_id": budget_node.id,
        "total_budget": total_b,
        "unit": budget_node.unit or "",
        "items": expense_items,
        "total_allocated": total_alloc,
        "remaining_budget": rem,
        "within_budget": total_alloc <= total_b,
        "over_budget_by": over,
    }
