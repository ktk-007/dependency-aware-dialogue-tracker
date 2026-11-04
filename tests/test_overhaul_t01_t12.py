"""Full regression test suite for DARC Overhaul Specification (T01 - T12 & Appendix A)."""
import json
from pathlib import Path

from app.analysis import answer_historical_query
from app.extractor import canonical_slot, extract, normalize_slot_value, rule_extract
from app.graph_component import _build
from graph.engine import NodeType, Status
from graph.schema import AddAssumption, AddDecision, Conflict, Revise, parse_ops
from graph.tracker import Tracker


def test_t01_multi_brand_candidate_set():
    """T01: 'I'm considering Lenovo and ASUS.' -> Single brand node with status=CANDIDATE and value=['Lenovo', 'ASUS']; no REVISE op."""
    tracker = Tracker()
    ops = rule_extract("For brands, I'm considering Lenovo and ASUS.", tracker.graph)
    assert not any(isinstance(op, Revise) for op in ops.ops), "Must not emit REVISE on initial candidate set"
    rep = tracker.apply(ops)
    brand_nodes = [n for n in tracker.graph.g.nodes if canonical_slot(tracker.graph.node(n).label) == "brand"]
    assert len(brand_nodes) == 1
    b_node = tracker.graph.node(brand_nodes[0])
    assert b_node.status == Status.CANDIDATE
    assert b_node.value == ["Lenovo", "ASUS"]
    assert not rep.newly_stale


def test_t02_compare_both_request():
    """T02: 'Can you compare both and tell me which fits best?' -> No REVISE op emitted; both brands remain candidates; comparison decision depends on brand, budget, RAM, screen_size, etc."""
    tracker = Tracker()
    for msg in [
        "My budget is around ₹65,000. I prefer around 14 inches.",
        "For brands, I'm considering Lenovo and ASUS. I need at least 16GB RAM and 512GB SSD.",
    ]:
        tracker.apply(rule_extract(msg, tracker.graph))

    ops = rule_extract("Can you compare both and tell me which one fits my requirements best?", tracker.graph)
    assert not any(isinstance(op, Revise) for op in ops.ops), "Compare both must NOT emit a false REVISE op"
    rep = tracker.apply(ops)
    assert not rep.newly_stale, "Compare both must NOT mark nodes stale"

    brand_id = next(n for n in tracker.graph.g.nodes if tracker.graph.node(n).label == "brand")
    assert tracker.graph.status(brand_id) == Status.CANDIDATE
    assert tracker.graph.value(brand_id) == ["Lenovo", "ASUS"]

    dec_ids = [n for n in tracker.graph.g.nodes if tracker.graph.node(n).type == NodeType.DECISION]
    assert len(dec_ids) == 1
    d_id = dec_ids[0]
    preds = set(tracker.graph.g.predecessors(d_id))
    for req_label in ("brand", "budget", "min_ram_gb", "storage", "screen_size"):
        req_id = next(n for n in tracker.graph.g.nodes if tracker.graph.node(n).label == req_label)
        assert req_id in preds, f"Comparison decision must depend on {req_label}"


def test_t03_question_non_commitment():
    """T03: 'Is Intel i5 enough, or should I consider i7?' -> Processor stored as QUESTION/CANDIDATE, not committed ACTIVE=i5."""
    tracker = Tracker()
    ops = rule_extract("Is an Intel i5 enough, or should I consider i7?", tracker.graph)
    tracker.apply(ops)
    cpu_id = next(n for n in tracker.graph.g.nodes if tracker.graph.node(n).label == "processor")
    cpu_node = tracker.graph.node(cpu_id)
    assert cpu_node.status == Status.QUESTION
    assert cpu_node.modality == "question"
    assert cpu_node.value != "Intel i5"
    assert "Intel i5" in str(cpu_node.value) and "Intel i7" in str(cpu_node.value)


def test_t04_slot_alias_deduplication():
    """T04: 'I want a 14-inch screen.' followed by 'Yes, 14 inches display.' -> Exactly one screen_size node exists with normalized value '14-inch'."""
    tracker = Tracker()
    ops1 = rule_extract("I want a 14-inch screen.", tracker.graph)
    tracker.apply(ops1)
    ops2 = rule_extract("Yes, 14 inches display.", tracker.graph)
    tracker.apply(ops2)

    screen_nodes = [
        n for n in tracker.graph.g.nodes
        if canonical_slot(tracker.graph.node(n).label) == "screen_size"
    ]
    assert len(screen_nodes) == 1
    assert tracker.graph.node(screen_nodes[0]).label == "screen_size"
    assert tracker.graph.node(screen_nodes[0]).value == "14-inch"
    assert canonical_slot("screen_size_inch") == "screen_size"
    assert canonical_slot("display_size") == "screen_size"
    assert normalize_slot_value("screen_size", 14) == "14-inch"


def test_t05_compound_purpose_retention():
    """T05: 'Use for programming, Python projects, movies, and light gaming.' -> Purpose node contains all four activities."""
    tracker = Tracker()
    ops = rule_extract(
        "I'll mostly use it for programming, Python projects, watching movies, and maybe light gaming.",
        tracker.graph,
    )
    tracker.apply(ops)
    p_id = next(n for n in tracker.graph.g.nodes if tracker.graph.node(n).label == "purpose")
    p_val = tracker.graph.value(p_id)
    assert isinstance(p_val, list)
    for item in ("programming", "Python projects", "movies", "light gaming"):
        assert item in p_val, f"Missing {item} from purpose value {p_val}"


def test_t06_dependency_attachment():
    """T06: Add budget, RAM, SSD, brand, and screen size, then generate a laptop comparison -> Decision depends on all relevant active assumptions; edge count > 0."""
    tracker = Tracker()
    tracker.apply(rule_extract(
        "My budget is ₹65,000. I need 16GB RAM, 512GB SSD, Lenovo or ASUS brand, and a 14-inch screen.",
        tracker.graph,
    ))
    tracker.apply(rule_extract("Can you compare both and recommend which laptop fits best?", tracker.graph))
    assert tracker.graph.g.number_of_edges() >= 5
    dec_nodes = [n for n in tracker.graph.g.nodes if tracker.graph.node(n).type == NodeType.DECISION]
    assert len(dec_nodes) == 1
    assert len(list(tracker.graph.g.predecessors(dec_nodes[0]))) >= 5


def test_t07_simultaneous_hard_contradiction():
    """T07: 'The screen must be 14 inches, and it must also be 17 inches at the same time.' -> screen_size marked CONFLICTED; dependent recommendation marked VIOLATED/blocked."""
    tracker = Tracker()
    tracker.apply(rule_extract("My budget is ₹65,000, 16GB RAM, 14-inch screen, considering Lenovo and ASUS.", tracker.graph))
    tracker.apply(rule_extract("Can you compare both and tell me which fits best?", tracker.graph))

    ops = rule_extract("The screen must be 14 inches, and it must also be 17 inches at the same time.", tracker.graph)
    assert any(isinstance(op, Conflict) for op in ops.ops), "Must emit CONFLICT op"
    rep = tracker.apply(ops)
    assert len(rep.conflicts) == 1

    scr_id = next(n for n in tracker.graph.g.nodes if tracker.graph.node(n).label == "screen_size")
    assert tracker.graph.status(scr_id) == Status.CONFLICTED
    assert tracker.graph.value(scr_id) == ["14-inch", "17-inch"]

    dec_id = next(n for n in tracker.graph.g.nodes if tracker.graph.node(n).type == NodeType.DECISION)
    assert tracker.graph.status(dec_id) == Status.VIOLATED


def test_t08_explicit_revision():
    """T08: 'Actually I have decided on ASUS instead of Lenovo.' -> REVISE emitted on brand; Lenovo moved to history; ASUS becomes active; Lenovo-dependent decisions become STALE/VIOLATED."""
    tracker = Tracker()
    tracker.apply(rule_extract("For brands, I'm considering Lenovo and ASUS. Budget ₹65,000, 16GB RAM.", tracker.graph))
    tracker.apply(rule_extract("Choose the Lenovo IdeaPad Slim 5 for ₹62,000.", tracker.graph))

    ops = rule_extract("Actually I have decided on ASUS instead of Lenovo.", tracker.graph)
    assert any(isinstance(op, Revise) for op in ops.ops), "Must emit REVISE op on explicit brand selection"
    rep = tracker.apply(ops)

    brand_id = next(n for n in tracker.graph.g.nodes if tracker.graph.node(n).label == "brand")
    b_node = tracker.graph.node(brand_id)
    assert b_node.status == Status.ACTIVE
    assert b_node.value == "ASUS"
    assert ["Lenovo", "ASUS"] in b_node.history

    dec_id = next(n for n in tracker.graph.g.nodes if tracker.graph.node(n).type == NodeType.DECISION)
    assert tracker.graph.status(dec_id) in (Status.STALE, Status.VIOLATED)
    assert dec_id in rep.newly_stale


def test_t09_ambiguous_budget_possibility():
    """T09: 'Maybe I could increase the budget.' -> Marked AMBIGUOUS/no-op; committed budget ₹65,000 is not overwritten."""
    tracker = Tracker()
    tracker.apply(rule_extract("My budget is around ₹65,000.", tracker.graph))
    ops = rule_extract("Maybe I could increase the budget.", tracker.graph)
    tracker.apply(ops)

    b_id = next(n for n in tracker.graph.g.nodes if tracker.graph.node(n).label == "budget")
    assert tracker.graph.value(b_id) == 65000
    assert tracker.graph.status(b_id) == Status.ACTIVE


def test_t10_historical_retrieval():
    """T10: Budget revised ₹65,000 -> ₹55,000; ask 'What was my original budget?' -> System answers ₹65,000 from node history and states current budget is ₹55,000."""
    tracker = Tracker()
    tracker.apply(rule_extract("My budget is ₹65,000.", tracker.graph))
    rep = tracker.apply(rule_extract("Actually, change my budget to ₹55,000.", tracker.graph))

    q_msg = "What was my original budget?"
    ops = rule_extract(q_msg, tracker.graph)
    tracker.apply(ops)
    reply = answer_historical_query(q_msg, tracker.graph)
    assert reply is not None
    assert "65000" in reply or "65,000" in reply
    assert "55000" in reply or "55,000" in reply


def test_t11_idempotent_turn_replay():
    """T11: Re-run the same 4-turn conversation twice -> Identical node count, edge count, node IDs, and values; no duplicate nodes."""
    turns = [
        "I want to buy a new laptop for college. My budget is around ₹65,000. I'll mostly use it for programming, Python projects, watching movies, and maybe light gaming.",
        "I prefer something lightweight, around 14 inches, under 1.5 kg. Battery life is also important because I carry it to classes all day.",
        "For brands, I'm considering Lenovo and ASUS. I need at least 16GB RAM and 512GB SSD so it lasts 4–5 years. Is an Intel i5 enough, or should I consider i7?",
        "Can you compare both and tell me which one fits my requirements best?",
    ]
    tracker = Tracker()
    for t in turns:
        tracker.apply(rule_extract(t, tracker.graph))
    snap1_nodes = {n: (tracker.graph.node(n).label, tracker.graph.node(n).value, tracker.graph.status(n)) for n in tracker.graph.g.nodes}
    snap1_edges = set(tracker.graph.g.edges)

    # Re-run exact same turns on the same tracker
    for t in turns:
        ops = rule_extract(t, tracker.graph)
        tracker.apply(ops)
    snap2_nodes = {n: (tracker.graph.node(n).label, tracker.graph.node(n).value, tracker.graph.status(n)) for n in tracker.graph.g.nodes}
    snap2_edges = set(tracker.graph.g.edges)

    assert snap1_nodes == snap2_nodes
    assert snap1_edges == snap2_edges


def test_t12_ui_layout_staggering_and_replays():
    """T12: Render graph with 8+ assumptions and 2 decisions -> Staggered levels exist and all existing replays pass."""
    tracker = Tracker()
    turns = [
        "I want to buy a new laptop for college. My budget is around ₹65,000. I'll mostly use it for programming, Python projects, watching movies, and maybe light gaming.",
        "I prefer something lightweight, around 14 inches, under 1.5 kg. Battery life is also important because I carry it to classes all day.",
        "For brands, I'm considering Lenovo and ASUS. I need at least 16GB RAM and 512GB SSD so it lasts 4–5 years. Is an Intel i5 enough, or should I consider i7?",
        "Can you compare both and tell me which one fits my requirements best?",
    ]
    for t in turns:
        tracker.apply(rule_extract(t, tracker.graph))
    nodes, edges = _build(tracker.graph.snapshot())
    levels = {nd["level"] for nd in nodes}
    assert 0 in levels and 1 in levels, "Assumptions must be staggered across levels 0 and 1"

    # Also verify existing replay scenarios still pass without error
    for replay_name in ("laptop_replay.json", "hotel_replay.json", "demo_replay.json"):
        p = Path("replay") / replay_name
        turns_data = json.loads(p.read_text(encoding="utf-8"))
        tr = Tracker()
        for td in turns_data:
            ops = rule_extract(td["user"], tr.graph)
            rep = tr.apply(ops)
            assert not rep.errors, f"Replay {replay_name} had errors on turn {td['user']}: {rep.errors}"
