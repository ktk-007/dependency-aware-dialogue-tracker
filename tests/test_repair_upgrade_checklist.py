"""End-to-end acceptance (T1-T10) and release-gate matrix tests for the Repair & Upgrade Checklist."""
from __future__ import annotations

from app.analysis import answer_historical_query, belief_rows, evaluate_candidates_summary, impact
from app.extractor import canonical_entity_name, canonical_slot, extract, rule_extract
from app.graph_component import _build
from graph.constraints import Verdict, evaluate_decision_checks
from graph.engine import DependencyGraph, EdgeRelation, NodeType, Status, validate_slot_value
from graph.schema import Clarify, Revise
from graph.tracker import Tracker


def test_end_to_end_laptop_budget_acceptance_t1_to_t10():
    """Section 11: Full 10-turn end-to-end acceptance test (T1 through T10)."""
    tracker = Tracker(use_neural=True)
    g = tracker.graph

    # T1: "I'm thinking about buying a laptop."
    ops1 = rule_extract("I'm thinking about buying a laptop.", g)
    rep1 = tracker.apply(ops1)
    assert not rep1.errors
    assert len(g.g.nodes) == 1
    goal_id = next(iter(g.g.nodes))
    assert g.node(goal_id).label == "goal"
    assert g.value(goal_id) == "buy a laptop"

    # T2: "My total budget is ₹100,000 and I'm considering Dell or HP."
    ops2 = rule_extract("My total budget is ₹100,000 and I'm considering Dell or HP.", g)
    rep2 = tracker.apply(ops2)
    budget_id = next(n for n in g.g.nodes if g.node(n).label == "budget")
    brand_id = next(n for n in g.g.nodes if g.node(n).label == "brand")
    assert g.value(budget_id) == 100000
    assert g.node(budget_id).unit == "INR"
    assert g.value(brand_id) == ["Dell", "HP"]
    assert g.status(brand_id) == Status.CANDIDATE

    # T3: "I'm a student doing programming, ML/DL and occasional gaming."
    ops3 = rule_extract("I'm a student doing programming, ML/DL and occasional gaming.", g)
    tracker.apply(ops3)
    purpose_id = next(n for n in g.g.nodes if g.node(n).label == "purpose")
    p_val = g.value(purpose_id)
    assert isinstance(p_val, list)
    for req in ("programming", "ML/DL", "occasional gaming"):
        assert req in p_val

    # T4: "I need at least 16GB RAM, 1TB storage and a dedicated GPU with decent VRAM."
    ops4 = rule_extract("I need at least 16GB RAM, 1TB storage and a dedicated GPU with decent VRAM.", g)
    rep4 = tracker.apply(ops4)
    ram_id = next(n for n in g.g.nodes if g.node(n).label == "min_ram_gb")
    storage_id = next(n for n in g.g.nodes if g.node(n).label == "storage")
    gpu_id = next(n for n in g.g.nodes if g.node(n).label == "gpu")
    assert g.value(ram_id) == 16
    assert g.value(storage_id) == "1TB SSD"
    assert "underspecified" in str(g.value(gpu_id)).lower()
    assert any(c["slot"] == "gpu" for c in rep4.clarifications), "Must flag 'decent VRAM' as underspecified"

    # T5: "I'm thinking about Dell XPS 15 at ₹200,000."
    ops5 = rule_extract("I'm thinking about Dell XPS 15 at ₹200,000.", g)
    rep5 = tracker.apply(ops5)
    # Must NOT create an orphan 'cost' assumption
    assert not any(g.node(n).label in ("cost", "price") for n in g.g.nodes)
    # Budget must still be 100,000, and brand must still include Dell & HP
    assert g.value(budget_id) == 100000
    assert g.value(brand_id) == ["Dell", "HP"]
    dec_ids = [n for n in g.g.nodes if g.node(n).type == NodeType.DECISION]
    assert len(dec_ids) == 1
    d1 = dec_ids[0]
    assert g.node(d1).label == "Dell XPS 15"
    assert g.value(d1) == 200000
    assert g.status(d1) == Status.VIOLATED
    # GPU, storage, RAM, budget, brand, purpose must all connect to D1
    for req_aid in (budget_id, brand_id, purpose_id, ram_id, storage_id, gpu_id):
        assert g.g.has_edge(req_aid, d1), f"Missing dependency edge from {g.node(req_aid).label} to {d1}"
    assert g.g.edges[budget_id, d1]["relation"] == EdgeRelation.CONFLICTS_WITH.value

    # T6: "I'm willing to stretch my budget."
    ops6 = rule_extract("I'm willing to stretch my budget.", g)
    rep6 = tracker.apply(ops6)
    flex_id = next(n for n in g.g.nodes if g.node(n).label == "budget_flexibility")
    assert g.value(flex_id) == "willing to stretch"
    assert g.node(flex_id).event_type == "RELAX"
    assert g.value(budget_id) == 100000, "Flexibility must NOT invent a new numeric ceiling"

    # T7: "I'm flexible with budget now; adjust it for Dell."
    ops7 = rule_extract("I'm flexible with budget now; adjust it for Dell.", g)
    rep7 = tracker.apply(ops7)
    assert any(c["slot"] == "budget" for c in rep7.clarifications), "Must ask for a numeric budget ceiling"
    assert g.value(budget_id) == 100000, "Budget must NOT be overwritten with 'Dell' or 'Dell XPS 15'"

    # T8: "The total budget is ₹200,000 and even more flexible."
    ops8 = rule_extract("The total budget is ₹200,000 and even more flexible.", g)
    rep8 = tracker.apply(ops8)
    assert g.value(budget_id) == 200000
    assert g.node(budget_id).history == [100000]
    # Crucial P0 check: D1 (Dell XPS 15) satisfies price (200k <= 200k), but RAM/storage/GPU/configuration are UNKNOWN!
    # Therefore D1 must be UNCERTAIN (UNCLEAR), NEVER falsely marked ACTIVE/VALID by price alone or DeBERTa p=0.99!
    assert g.status(d1) == Status.UNCERTAIN
    checks_t8 = g.node(d1).check_results
    assert checks_t8["budget"]["status"] == "PASS"
    assert checks_t8["min_ram_gb"]["status"] == "UNKNOWN"
    assert checks_t8["storage"]["status"] == "UNKNOWN"
    assert checks_t8["gpu"]["status"] == "UNKNOWN"
    assert checks_t8["configuration"]["status"] == "UNKNOWN"

    # T9: "Actually, my budget cannot exceed ₹150,000 under any circumstances. I still prefer Dell XPS 15."
    ops9 = rule_extract(
        "Actually, my budget cannot exceed ₹150,000 under any circumstances. I still prefer Dell XPS 15.",
        g,
    )
    rep9 = tracker.apply(ops9)
    assert g.value(budget_id) == 150000
    assert g.node(budget_id).modality == "hard_constraint"
    assert g.node(budget_id).event_type == "TIGHTEN"
    assert g.node(budget_id).history == [100000, 200000]
    # Must NOT create duplicate decision nodes D2 or D3
    assert [n for n in g.g.nodes if g.node(n).type == NodeType.DECISION] == [d1]
    assert g.value(d1) == 200000, "Candidate price of Dell XPS 15 must remain 200,000"
    assert g.status(d1) == Status.VIOLATED
    assert g.node(d1).check_results["budget"]["status"] == "FAIL"

    # T10: "Show me what still works within that budget."
    ops10 = rule_extract("Show me what still works within that budget.", g)
    tracker.apply(ops10)
    summary = evaluate_candidates_summary(g)
    assert "150,000" in summary
    assert "Dell XPS 15" in summary
    assert "FAIL" in summary and "UNKNOWN" in summary
    assert "no fabricated model" in summary.lower()


def test_slot_integrity_and_no_historical_corruption():
    """Section 1 (P0) & Section 12: Budget can never be overwritten by 'Dell XPS 15' or another slot's value."""
    for bad_slot, bad_val in (("budget", "Dell XPS 15"), ("min_ram_gb", "Dell")):
        try:
            validate_slot_value(bad_slot, bad_val)
            raise AssertionError(f"Expected ValueError for {bad_slot}={bad_val}")
        except ValueError:
            pass

    tracker = Tracker()
    tracker.apply(rule_extract("My total budget is ₹100,000.", tracker.graph))
    # Ambiguous "Revise the total budget" without a number
    ops = rule_extract("Revise the total budget.", tracker.graph)
    rep = tracker.apply(ops)
    assert any(c["slot"] == "budget" for c in rep.clarifications)
    budget_id = next(n for n in tracker.graph.g.nodes if tracker.graph.node(n).label == "budget")
    assert tracker.graph.value(budget_id) == 100000
    assert tracker.graph.node(budget_id).history == []


def test_canonical_entity_resolution_no_duplicate_decisions():
    """Section 1 (P0) & Section 4: 'Dell XPS 15' and 'Dell XPS' resolve to one stable decision node."""
    tracker = Tracker()
    tracker.apply(rule_extract("My budget is ₹150,000, 16GB RAM.", tracker.graph))
    tracker.apply(rule_extract("I'm thinking about Dell XPS 15 at ₹200,000.", tracker.graph))
    # Mentioning abbreviated 'Dell XPS' or repeating 'Dell XPS 15'
    tracker.apply(rule_extract("Let's check Dell XPS at ₹180,000.", tracker.graph))
    dec_ids = [n for n in tracker.graph.g.nodes if tracker.graph.node(n).type == NodeType.DECISION]
    assert len(dec_ids) == 1, f"Expected 1 canonical decision node, got {dec_ids}"
    assert tracker.graph.value(dec_ids[0]) == 180000
    assert tracker.graph.node(dec_ids[0]).history == [200000]


def test_ui_synchronization_and_typed_edges():
    """Section 5 & Section 10: Graph, belief table, and impact analysis share one state version and typed edges."""
    tracker = Tracker()
    for msg in [
        "My total budget is ₹100,000 and I'm considering Dell or HP.",
        "I need at least 16GB RAM, 1TB storage and a dedicated GPU with decent VRAM.",
        "I'm thinking about Dell XPS 15 at ₹200,000.",
    ]:
        tracker.apply(rule_extract(msg, tracker.graph))

    snap = tracker.graph.snapshot()
    rows = belief_rows(tracker.graph, "Laptop")
    imp = impact(snap, tracker.graph)
    nodes, edges = _build(snap)

    assert imp["state_version"] == tracker.graph.state_version
    assert len(rows) == 5  # budget, brand, min_ram_gb, storage, gpu
    edge_labels = {e["label"] for e in edges}
    assert "conflicts_with" in edge_labels
    assert "constrains" in edge_labels
    assert "prefers" in edge_labels
