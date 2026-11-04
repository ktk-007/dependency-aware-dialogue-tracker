"""Applies model-produced ops to the graph and runs the hybrid (symbolic + neural) checker."""
from dataclasses import dataclass, field
import networkx as nx

from graph.constraints import AllowedValues, BudgetTotal, Exclusive, MinValue, Result, Verdict, verify
from graph.engine import DependencyGraph, NodeType, Status
from graph.schema import (AddAssumption, AddDecision, AllowedValuesSpec, BudgetTotalSpec,
                          Confirm, Conflict, ExclusiveSpec, MinValueSpec, OpList, Retract, Revise)


@dataclass
class Report:
    newly_stale: list[str] = field(default_factory=list)
    results: list[Result] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    conflicts: list[dict] = field(default_factory=list)


class Tracker:
    def __init__(self, use_neural: bool = False) -> None:
        self.graph = DependencyGraph()
        self.constraints: list = []
        self.use_neural = use_neural

    def _check_refs(self, spec) -> None:
        if isinstance(spec, BudgetTotalSpec):
            self.graph.node(spec.budget_id)
        elif isinstance(spec, (AllowedValuesSpec, MinValueSpec)):
            self.graph.node(spec.source_id)

    def _register(self, nid: str, spec) -> None:
        if isinstance(spec, BudgetTotalSpec):
            for c in self.constraints:
                if isinstance(c, BudgetTotal) and c.budget_id == spec.budget_id:
                    if nid not in c.cost_ids:
                        c.cost_ids.append(nid)
                    return
            self.constraints.append(BudgetTotal(spec.budget_id, [nid]))
        elif isinstance(spec, AllowedValuesSpec):
            self.constraints.append(AllowedValues(nid, spec.source_id, frozenset(spec.allowed)))
        elif isinstance(spec, MinValueSpec):
            self.constraints.append(MinValue(nid, spec.source_id))
        elif isinstance(spec, ExclusiveSpec):
            self.constraints.append(Exclusive([nid, *spec.other_ids]))

    def _neural_verify(self, results: list[Result], newly_stale: list[str] = ()) -> list[Result]:
        """Layer B: Run fine-tuned DeBERTa-v3 cross-encoder on UNCLEAR decisions."""
        stale_set = set(newly_stale)
        pre_checked: list[Result] = []
        for r in results:
            if r.verdict != Verdict.UNCLEAR:
                pre_checked.append(r)
                continue
            nd = self.graph.node(r.node_id)
            dec_text = f"{nd.label} {nd.value}".lower()
            conflict_reason = None
            for a in nx.ancestors(self.graph.g, r.node_id):
                na = self.graph.node(a)
                if na.status == Status.CONFLICTED:
                    conflict_reason = f"blocked by unresolved conflict on {a} ({na.label}: {na.value})"
                    break
                if na.history and str(na.value).lower() not in dec_text:
                    for old_v in reversed(na.history):
                        candidates = old_v if isinstance(old_v, list) else [old_v]
                        for item in candidates:
                            old_s = str(item).strip().lower()
                            if len(old_s) >= 2 and old_s in dec_text and str(na.value).lower() not in dec_text:
                                conflict_reason = (
                                    f"{nd.label} was chosen under {na.label}={old_v}, "
                                    f"which was revised to {na.value}"
                                )
                                break
                        if conflict_reason:
                            break
                if conflict_reason:
                    break
            if conflict_reason:
                self.graph.mark_violated(r.node_id)
                pre_checked.append(Result(r.node_id, Verdict.VIOLATED, conflict_reason))
            else:
                pre_checked.append(r)

        if not self.use_neural:
            return pre_checked
        from graph.neural_verifier import get_neural_verifier

        nv = get_neural_verifier()
        if not nv.is_available:
            return pre_checked

        updated: list[Result] = []
        for r in pre_checked:
            if r.verdict != Verdict.UNCLEAR:
                updated.append(r)
                continue
            ancestors = nx.ancestors(self.graph.g, r.node_id)
            if any(self.graph.status(a) in (Status.RETRACTED, Status.VIOLATED, Status.CONFLICTED) for a in ancestors):
                updated.append(r)
                continue
            prem_texts = []
            for a in sorted(ancestors):
                na = self.graph.node(a)
                if na.status in (Status.QUESTION, Status.TENTATIVE):
                    continue
                v_str = str(na.value)
                prem_texts.append(
                    f"driver: {v_str}" if len(v_str.split()) > 2 else f"driver: {na.label} is {v_str}"
                )
            if len(prem_texts) == 1:
                prem_texts = [
                    "assistant: which option would you like to choose",
                    prem_texts[0],
                ]
            nd = self.graph.node(r.node_id)
            if nd.label.lower().startswith("search ") and any(
                other != r.node_id
                and self.graph.node(other).label.lower().startswith("search ")
                for other in self.graph.g.nodes
            ):
                updated.append(r)
                continue
            dv_str = str(nd.value)
            ctx = " [SEP] ".join(prem_texts) if prem_texts else "driver: general plan"
            stmt = f"assistant: {dv_str}" if len(dv_str.split()) > 2 else f"assistant: {nd.label} is {dv_str}"
            score = nv.score_pair(ctx, stmt)
            if score.label == "contradiction":
                self.graph.mark_violated(r.node_id)
                updated.append(Result(
                    r.node_id,
                    Verdict.VIOLATED,
                    f"DeBERTa-v3 neural verifier flagged contradiction (p={score.contradiction_prob:.2f})",
                ))
            elif score.label == "consistent" and r.node_id not in stale_set:
                self.graph.confirm(r.node_id)
                updated.append(Result(
                    r.node_id,
                    Verdict.VALID,
                    f"DeBERTa-v3 neural verifier confirmed compatible (p={1.0 - score.contradiction_prob:.2f})",
                ))
            else:
                updated.append(Result(
                    r.node_id,
                    Verdict.UNCLEAR,
                    f"{r.reason}; needs re-check after upstream change",
                ))
        return updated

    def apply(self, ops: OpList) -> Report:
        g, report, extra_verify = self.graph, Report(), []
        for op in ops.ops:
            try:
                if isinstance(op, AddAssumption):
                    st_enum = Status(op.status) if op.status in Status._value2member_map_ else Status.ACTIVE
                    g.add_assumption(
                        op.id,
                        op.label,
                        op.value,
                        status=st_enum,
                        modality=op.modality,
                        event_type=op.event_type,
                        provenance=op.provenance,
                    )
                elif isinstance(op, AddDecision):
                    for spec in op.constraints:
                        self._check_refs(spec)
                    g.add_decision(op.id, op.label, op.depends_on, op.value, provenance=op.provenance)
                    for spec in op.constraints:
                        self._register(op.id, spec)
                    extra_verify.append(op.id)
                elif isinstance(op, Revise):
                    prev_violated = [
                        d for d in nx.descendants(g.g, op.id)
                        if g.status(d) == Status.VIOLATED
                    ]
                    st_enum = Status(op.status) if op.status in Status._value2member_map_ else Status.ACTIVE
                    stale = g.revise(
                        op.id,
                        op.value,
                        status=st_enum,
                        modality=op.modality,
                        event_type=op.event_type,
                    )
                    report.newly_stale += stale
                    for d in prev_violated:
                        if d not in report.newly_stale:
                            report.newly_stale.append(d)
                        if d not in extra_verify:
                            extra_verify.append(d)
                elif isinstance(op, Conflict):
                    for d in list(g.g.nodes):
                        if g.node(d).type == NodeType.DECISION and g.status(d) != Status.RETRACTED:
                            if not g.g.has_edge(op.id, d) and not nx.has_path(g.g, d, op.id):
                                g.g.add_edge(op.id, d)
                    stale = g.mark_conflicted(op.id, op.values, provenance=op.reason)
                    report.newly_stale += stale
                    report.conflicts.append({
                        "id": op.id,
                        "label": g.node(op.id).label,
                        "values": op.values,
                        "reason": op.reason or f"Mutually exclusive claims on {g.node(op.id).label}: {op.values}",
                    })
                    for d in nx.descendants(g.g, op.id):
                        if d not in extra_verify:
                            extra_verify.append(d)
                elif isinstance(op, Retract):
                    report.newly_stale += g.retract(op.id)
                elif isinstance(op, Confirm):
                    g.confirm(op.id)
            except (KeyError, ValueError) as e:  # bad model output must not crash the app
                report.errors.append(f"{op.op} {op.id}: {e}")
        report.results = verify(g, self.constraints, extra_nodes=extra_verify)
        report.results = self._neural_verify(report.results, newly_stale=report.newly_stale)
        return report
