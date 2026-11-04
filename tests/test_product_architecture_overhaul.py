"""Acceptance test suite for DARC Product Architecture Overhaul, Conversational Repair & Graph Integration (Section 12: C1-C12 & G1-G12)."""
from __future__ import annotations

import copy
import re

from app.dialogue_manager import DialogueAction, generate_turn_response
from app.extractor import rule_extract
from app.graph_component import (
    DEFAULT_GRAPH_HEIGHT,
    EXPANDED_GRAPH_HEIGHT,
    LayoutStore,
    _build,
    _HTML,
    inspect_node,
)
from graph.engine import NodeType, Status
from graph.tracker import Tracker


def _slot_node(tracker: Tracker, slot: str):
    for nid in tracker.graph.g.nodes:
        nd = tracker.graph.node(nid)
        if nd.type == NodeType.ASSUMPTION and nd.label == slot and nd.status != Status.RETRACTED:
            return nd
    return None


def _decision_nodes(tracker: Tracker):
    return [
        tracker.graph.node(nid)
        for nid in tracker.graph.g.nodes
        if tracker.graph.node(nid).type == NodeType.DECISION and tracker.graph.node(nid).status != Status.RETRACTED
    ]


# ───────────────────────── Section 12: Conversational & State Acceptance Tests (C1–C12) ─────────────────────────

def test_c01_college_laptop_unsure_what_to_look_for():
    """C1: College laptop; user unsure what to look for -> Guides; asks course/workload; no invented specs."""
    tracker = Tracker(use_neural=False)
    msg = "I'm looking for a laptop for college, and I'm not really sure what specs to look for."
    ops = rule_extract(msg, tracker.graph)
    rep = tracker.apply(ops)
    plan = generate_turn_response(msg, ops, rep, tracker.graph, mode="normal")

    goal_nd = _slot_node(tracker, "goal")
    assert goal_nd is not None and "college" in str(goal_nd.value)
    assert _slot_node(tracker, "min_ram_gb") is None
    assert _slot_node(tracker, "gpu") is None
    assert _slot_node(tracker, "storage") is None
    assert _slot_node(tracker, "budget") is None

    assert plan.dialogue_action == DialogueAction.EXPLAIN.value
    assert "course" in plan.natural_text.lower() or "studying" in plan.natural_text.lower()
    assert not re.search(r"\b[AD]\d+\b", plan.natural_text)


def test_c02_current_vs_future_workload_separated():
    """C2: CS programming now; might explore ML/DL later -> Current/future separated; no automatic GPU constraint."""
    tracker = Tracker(use_neural=False)
    msg = "I'm studying computer science—mostly programming and assignments right now, though I might explore ML/DL later."
    ops = rule_extract(msg, tracker.graph)
    rep = tracker.apply(ops)
    plan = generate_turn_response(msg, ops, rep, tracker.graph, mode="normal")

    cur_nd = _slot_node(tracker, "purpose")
    fut_nd = _slot_node(tracker, "workload_future")
    gpu_nd = _slot_node(tracker, "gpu")

    assert cur_nd is not None
    assert "programming" in cur_nd.value
    assert "ML/DL" not in (cur_nd.value if isinstance(cur_nd.value, list) else [cur_nd.value])
    assert fut_nd is not None
    assert fut_nd.value == "ML/DL"
    assert fut_nd.valid_time == "future"
    assert fut_nd.modality == "possible"
    assert fut_nd.status == Status.TENTATIVE
    assert gpu_nd is None, "Must not auto-commit a hard GPU constraint from 'might explore ML/DL later'"

    assert "cloud" in plan.natural_text.lower() or "colab" in plan.natural_text.lower()
    assert plan.dialogue_action == DialogueAction.EXPLAIN.value


def test_c03_no_budget_flexible_for_value_avoids_overspending():
    """C3: No budget; willing to stretch for value; avoids overspending -> Amount UNKNOWN; flexibility and preference separate."""
    tracker = Tracker(use_neural=False)
    msg = "I don't have a fixed budget yet—I'm flexible if it's worth the value, but I want to avoid overspending."
    ops = rule_extract(msg, tracker.graph)
    rep = tracker.apply(ops)
    plan = generate_turn_response(msg, ops, rep, tracker.graph, mode="normal")

    assert _slot_node(tracker, "budget") is None, "Numeric budget must remain UNKNOWN (not invented)"
    flex_nd = _slot_node(tracker, "budget_flexibility")
    spend_nd = _slot_node(tracker, "spending_preference")
    assert flex_nd is not None and flex_nd.value == "willing to stretch"
    assert spend_nd is not None and spend_nd.value == "avoid overspending"
    assert "₹55,000" in plan.natural_text
    assert "let me know which specifications or laptop models you'd like to explore next" not in plan.natural_text


def test_c04_likes_dell_hp_open_to_other_brands():
    """C4: Likes Dell/HP but open to other brands -> Soft preferences; alternatives allowed; no single brand selection."""
    tracker = Tracker(use_neural=False)
    for t in [
        "I'm looking for a laptop for college, and I'm not really sure what specs to look for.",
        "I'm studying computer science—mostly programming and assignments right now, though I might explore ML/DL later.",
        "I don't have a fixed budget yet—I'm flexible if it's worth the value, but I want to avoid overspending.",
    ]:
        ops_t = rule_extract(t, tracker.graph)
        rep_t = tracker.apply(ops_t)
        generate_turn_response(t, ops_t, rep_t, tracker.graph)

    msg = "I generally like Dell and HP, but I'm open to other brands too if they're reliable."
    ops = rule_extract(msg, tracker.graph)
    rep = tracker.apply(ops)
    plan = generate_turn_response(msg, ops, rep, tracker.graph, mode="normal")

    brand_nd = _slot_node(tracker, "brand")
    open_nd = _slot_node(tracker, "brand_openness")
    rel_nd = _slot_node(tracker, "product_preference")

    assert brand_nd is not None and brand_nd.value == ["Dell", "HP"]
    assert brand_nd.status == Status.CANDIDATE
    assert open_nd is not None and open_nd.value == "open to alternatives"
    assert rel_nd is not None and rel_nd.value == "reliable"
    assert _decision_nodes(tracker) == []
    assert "Dell" in plan.natural_text and "HP" in plan.natural_text
    assert "let me know which specifications or laptop models you'd like to explore next" not in plan.natural_text


def test_c05_user_answers_different_question_than_pending():
    """C5: User answers a different question than the pending one -> Incorporates new info; does not repeat unchanged question."""
    tracker = Tracker(use_neural=False)
    t1 = "I need a dedicated GPU with decent VRAM."
    ops1 = rule_extract(t1, tracker.graph)
    rep1 = tracker.apply(ops1)
    plan1 = generate_turn_response(t1, ops1, rep1, tracker.graph)
    pending_q = plan1.follow_up_question
    assert pending_q is not None and "VRAM" in pending_q

    # User answers with screen size and weight instead of VRAM
    t2 = "I want a 14-inch screen and under 1.5 kg so it's easy to carry."
    ops2 = rule_extract(t2, tracker.graph)
    rep2 = tracker.apply(ops2)
    plan2 = generate_turn_response(t2, ops2, rep2, tracker.graph)

    assert _slot_node(tracker, "screen_size").value == "14-inch"
    assert _slot_node(tracker, "weight_limit").value == "≤ 1.5kg"
    assert "screen size" in plan2.natural_text.lower() or "14-inch" in plan2.natural_text.lower()
    assert plan2.follow_up_question != pending_q, "Must not repeat the exact same unanswered question verbatim"


def test_c06_several_intents_in_one_message():
    """C6: Several intents in one message -> All supported facts extracted; one coherent response."""
    tracker = Tracker(use_neural=False)
    msg = "My budget is ₹100,000, I'm considering Dell or HP, I need 16GB RAM and 1TB SSD for programming and ML/DL."
    ops = rule_extract(msg, tracker.graph)
    rep = tracker.apply(ops)
    plan = generate_turn_response(msg, ops, rep, tracker.graph, mode="normal")

    assert _slot_node(tracker, "budget").value == 100000
    assert _slot_node(tracker, "brand").value == ["Dell", "HP"]
    assert _slot_node(tracker, "min_ram_gb").value == 16
    assert _slot_node(tracker, "storage").value == "1TB SSD"
    assert _slot_node(tracker, "purpose").value == ["programming", "ML/DL"]
    assert plan.natural_text and not re.search(r"\b[AD]\d+\b", plan.natural_text)


def test_c07_answers_vram_clarification_and_mentions_xps_design_build():
    """C7: Answers VRAM clarification and mentions XPS design/build -> Closes question; captures candidate & preferences; no slot contamination."""
    tracker = Tracker(use_neural=False)
    for t in [
        "My budget is ₹100,000 and I'm considering Dell or HP.",
        "I'll use it for programming, ML/DL, and occasional gaming.",
        "I need at least 16GB RAM, 1TB SSD, and a dedicated GPU with decent VRAM.",
    ]:
        tracker.apply(rule_extract(t, tracker.graph))

    msg = "8 GB VRAM. I've been looking at the Dell XPS 15. I like its build quality and design, and I'm seriously considering buying it."
    ops = rule_extract(msg, tracker.graph)
    rep = tracker.apply(ops)
    plan = generate_turn_response(msg, ops, rep, tracker.graph, mode="normal")

    assert tracker.graph.open_clarifications() == []
    assert rep.resolved_clarifications == ["CL1"]
    assert _slot_node(tracker, "gpu_vram_gb").value == 8
    assert _slot_node(tracker, "min_ram_gb").value == 16
    assert _slot_node(tracker, "purpose").value == ["programming", "ML/DL", "occasional gaming"]
    assert _slot_node(tracker, "product_preference").value == "build quality"
    assert _slot_node(tracker, "aesthetic_preference").value == "design"

    d1 = _decision_nodes(tracker)[0]
    assert d1.label == "Dell XPS 15"
    assert d1.value == "Dell XPS 15"
    assert "8GB" in plan.natural_text and "Dell XPS 15" in plan.natural_text


def test_c08_ram_minimum_tighten_and_relax_with_history():
    """C8: RAM minimum changes from 16GB to 32GB (TIGHTEN) and back to 16GB (RELAX) -> History retained; candidates revalidated."""
    tracker = Tracker(use_neural=False)
    tracker.apply(rule_extract("My budget is ₹100,000 and I need at least 16GB RAM.", tracker.graph))
    tracker.apply(rule_extract("Choose the Dell Inspiron 15 for ₹75,000 with 16GB RAM.", tracker.graph))

    ops_tight = rule_extract("Make RAM at least 32GB.", tracker.graph)
    rep_tight = tracker.apply(ops_tight)
    ram_nd = _slot_node(tracker, "min_ram_gb")
    assert ram_nd.value == 32
    assert ram_nd.event_type == "TIGHTEN"
    assert ram_nd.history == [16]
    assert len(rep_tight.newly_stale) >= 1

    ops_relax = rule_extract("Actually, 16GB RAM is enough.", tracker.graph)
    tracker.apply(ops_relax)
    assert ram_nd.value == 16
    assert ram_nd.event_type == "RELAX"
    assert ram_nd.history == [16, 32]


def test_c09_user_disputes_previously_attributed_budget():
    """C9: 'I never said my budget was ₹200,000' -> DISPUTED history; no silent deletion."""
    tracker = Tracker(use_neural=False)
    tracker.apply(rule_extract("My budget is ₹100,000.", tracker.graph))
    tracker.apply(rule_extract("Change my budget to ₹200,000.", tracker.graph))

    msg = "I never said my budget was ₹200,000."
    ops = rule_extract(msg, tracker.graph)
    rep = tracker.apply(ops)
    plan = generate_turn_response(msg, ops, rep, tracker.graph, mode="normal")

    b_nd = _slot_node(tracker, "budget")
    assert b_nd.status == Status.DISPUTED
    assert b_nd.event_type == "DISPUTE_HISTORY"
    assert 200000 in b_nd.disputed_values
    assert 100000 in b_nd.history
    assert "disputed" in plan.natural_text.lower()
    assert plan.dialogue_action == DialogueAction.CONFIRM.value


def test_c10_user_reaffirms_same_candidate_no_duplicate():
    """C10: User reaffirms same candidate -> Same canonical node; no duplicate."""
    tracker = Tracker(use_neural=False)
    tracker.apply(rule_extract("My budget is ₹100,000 and I'm considering Dell or HP.", tracker.graph))
    tracker.apply(rule_extract("I'm thinking about Dell XPS 15 at ₹200,000.", tracker.graph))

    ops = rule_extract("I still prefer Dell XPS 15.", tracker.graph)
    rep = tracker.apply(ops)
    plan = generate_turn_response("I still prefer Dell XPS 15.", ops, rep, tracker.graph, mode="normal")

    decs = _decision_nodes(tracker)
    assert len(decs) == 1
    assert decs[0].id == "D1"
    assert "Dell XPS 15" in plan.natural_text


def test_c11_show_what_still_works_within_budget():
    """C11: 'Show what still works within that budget.' -> Evaluate candidates; no fabricated alternative; UNKNOWN preserved."""
    tracker = Tracker(use_neural=False)
    for t in [
        "My budget is ₹100,000 and I'm considering Dell or HP.",
        "I need at least 16GB RAM and 1TB SSD.",
        "I'm thinking about Dell XPS 15 at ₹200,000.",
        "Actually, my budget cannot exceed ₹150,000 under any circumstances.",
    ]:
        tracker.apply(rule_extract(t, tracker.graph))

    q = "Show me what still works within that budget."
    ops = rule_extract(q, tracker.graph)
    rep = tracker.apply(ops)
    plan = generate_turn_response(q, ops, rep, tracker.graph, mode="normal")

    assert "Dell XPS 15" in plan.natural_text
    assert "UNKNOWN" in plan.natural_text
    assert "HP" in plan.natural_text
    assert not any(fab in plan.natural_text for fab in ("MacBook", "ThinkPad", "Acer"))


def test_c12_no_three_consecutive_generic_fallbacks():
    """C12: Three distinct turns after generic/open remarks never produce three consecutive identical generic fallbacks."""
    tracker = Tracker(use_neural=False)
    turns = [
        "Hello there, I'd like some advice.",
        "I travel between classes on campus every day.",
        "What should I think about next?",
    ]
    responses = []
    for t in turns:
        ops = rule_extract(t, tracker.graph)
        rep = tracker.apply(ops)
        plan = generate_turn_response(t, ops, rep, tracker.graph, mode="normal")
        responses.append(plan.natural_text)
        assert plan.turn_trace["consistency_gate"]["no_three_consecutive_fallbacks"] is True

    assert len(set(responses)) == 3, f"Responses must not repeat a static fallback loop: {responses}"


# ───────────────────────── Section 12.1: Graph Acceptance Tests (G1–G12) ─────────────────────────

def _build_rich_tracker() -> Tracker:
    tracker = Tracker(use_neural=False)
    for t in [
        "I'm looking for a laptop for college, and I'm not really sure what specs to look for.",
        "I'm studying computer science—mostly programming and assignments right now, though I might explore ML/DL later.",
        "My budget is ₹100,000 and I'm considering Dell or HP.",
        "I need at least 16GB RAM, 1TB SSD, and a dedicated GPU with decent VRAM.",
        "8 GB VRAM. I've been looking at the Dell XPS 15. I like its build quality and design, and I'm seriously considering buying it.",
    ]:
        ops = rule_extract(t, tracker.graph)
        rep = tracker.apply(ops)
        generate_turn_response(t, ops, rep, tracker.graph)
    return tracker


def test_g01_expand_graph_panel():
    """G1: Expand graph panel -> Uses most viewport (>= 720px height); chat remains accessible."""
    assert DEFAULT_GRAPH_HEIGHT >= 520
    assert EXPANDED_GRAPH_HEIGHT >= 720


def test_g02_drag_node_in_all_directions():
    """G2: Drag node in all directions -> Free 2D drag horizontally, vertically, diagonally."""
    tr = _build_rich_tracker()
    store = LayoutStore(graph_id="g02")
    _build(tr.graph.snapshot(), layout_store=store)
    p0 = dict(store.positions["A1"])

    p_right = store.drag_node("A1", 150.0, 0.0)
    p_down = store.drag_node("A1", 0.0, 120.0)
    p_diag = store.drag_node("A1", -80.0, -60.0)

    assert p_right == {"x": p0["x"] + 150.0, "y": p0["y"]}
    assert p_down == {"x": p0["x"] + 150.0, "y": p0["y"] + 120.0}
    assert p_diag == {"x": p0["x"] + 70.0, "y": p0["y"] + 60.0}


def test_g03_move_node_with_connected_edges():
    """G3: Move node with connected edges -> Edges stay attached; no semantic changes."""
    tr = _build_rich_tracker()
    snap = tr.graph.snapshot()
    store = LayoutStore(graph_id="g03")
    _, edges_before = _build(snap, layout_store=store)
    store.drag_node("D1", 220.0, -140.0)
    _, edges_after = _build(snap, layout_store=store)

    assert edges_before == edges_after
    d1_edges = [e for e in edges_after if e["to"] == "D1"]
    assert len(d1_edges) >= 5


def test_g04_pan_canvas_vs_drag_node():
    """G4: Pan canvas vs drag node -> Gestures and modes reliably distinguishable."""
    tr = _build_rich_tracker()
    store = LayoutStore(graph_id="g04")
    _build(tr.graph.snapshot(), layout_store=store)
    assert store.set_interaction_mode("pan") == "pan"
    assert store.set_interaction_mode("select") == "select"
    assert "setMode('pan')" in _HTML and "setMode('select')" in _HTML


def test_g05_zoom_and_fit_to_view():
    """G5: Zoom and fit-to-view -> Coordinates and layout remain stable across zoom levels."""
    tr = _build_rich_tracker()
    store = LayoutStore(graph_id="g05")
    _build(tr.graph.snapshot(), layout_store=store)
    p0 = dict(store.positions["A2"])
    store.zoom = 0.5
    p1 = store.drag_node("A2", 60.0, -40.0)
    assert p1 == {"x": p0["x"] + 120.0, "y": p0["y"] - 80.0}


def test_g06_reload_conversation_persists_manual_positions():
    """G6: Reload conversation -> Manual positions persist via LayoutStore JSON / localStorage."""
    tr = _build_rich_tracker()
    store = LayoutStore(graph_id="g06")
    _build(tr.graph.snapshot(), layout_store=store)
    store.set_position("A1", 515.0, -210.0)
    store.set_position("D1", 840.0, 310.0)

    reloaded = LayoutStore.from_json(store.to_json())
    assert reloaded.positions["A1"] == {"x": 515.0, "y": -210.0}
    assert reloaded.positions["D1"] == {"x": 840.0, "y": 310.0}


def test_g07_auto_layout_after_manual_layout_with_undo():
    """G7: Auto-layout after manual layout -> Explicit action only; undo available."""
    tr = _build_rich_tracker()
    snap = tr.graph.snapshot()
    store = LayoutStore(graph_id="g07")
    _build(snap, layout_store=store)
    store.set_position("A1", 777.0, -444.0)
    manual_pos = dict(store.positions["A1"])

    store.auto_arrange(snap)
    assert store.positions["A1"] != manual_pos
    assert store.undo() is True
    assert store.positions["A1"] == manual_pos


def test_g08_select_node_inspector():
    """G8: Select node -> Inspector shows provenance, type, semantic_class, status, history, and dependencies."""
    tr = _build_rich_tracker()
    snap = tr.graph.snapshot()
    info_a = inspect_node(snap, "A2")
    info_d = inspect_node(snap, "D1")

    assert info_a["id"] == "A2"
    assert info_a["provenance"] != ""
    assert info_a["semantic_class"] in ("CONTEXT", "ASSUMPTION", "HARD_CONSTRAINT", "SOFT_PREFERENCE", "CANDIDATE")
    assert len(info_d["depends_on"]) >= 5
    assert "budget" in info_d["check_results"]


def test_g09_change_belief_through_chat_updates_graph():
    """G9: Change belief through chat -> Graph updates from canonical state."""
    tr = _build_rich_tracker()
    v_before = tr.graph.state_version
    ops = rule_extract("Actually, my budget cannot exceed ₹150,000 under any circumstances.", tr.graph)
    tr.apply(ops)
    assert tr.graph.state_version > v_before
    nodes, _ = _build(tr.graph.snapshot())
    budget_node = next(n for n in nodes if "Budget" in n["label"])
    assert "150,000" in budget_node["label"] and "[Hard Max]" in budget_node["label"]


def test_g10_drag_rearrange_never_mutates_semantic_state():
    """G10: Drag/rearrange graph node -> Beliefs, values, statuses, and semantic edges do NOT change."""
    tr = _build_rich_tracker()
    sem_before = copy.deepcopy(tr.graph.snapshot())
    v_before = tr.graph.state_version

    store = LayoutStore(graph_id="g10")
    _build(sem_before, layout_store=store)
    for nid in list(store.positions.keys()):
        store.drag_node(nid, 135.0, -95.0)
    store.nudge_selected("ArrowRight", step=32.0)

    sem_after = tr.graph.snapshot()
    assert tr.graph.state_version == v_before
    assert sem_before == sem_after


def test_g11_large_graph_search_minimap_and_readable_labels():
    """G11: Large graph -> Search, filters, minimap, grouping, and readable labels present."""
    tr = _build_rich_tracker()
    nodes, edges = _build(tr.graph.snapshot())
    assert len(nodes) >= 8 and len(edges) >= 5
    assert "id=\"searchBox\"" in _HTML
    assert "id=\"minimap\"" in _HTML
    assert "filterNodes" in _HTML


def test_g12_chat_graph_inspector_trace_synchronization():
    """G12: Chat, graph, inspector, and turn trace agree on the exact same state_version; 0 orphan or duplicate nodes."""
    tr = _build_rich_tracker()
    last_trace = tr.graph.turn_traces[-1]
    assert last_trace["ui_sync"]["state_version"] == tr.graph.state_version
    assert last_trace["ui_sync"]["synchronized"] is True

    # Verify zero orphan cost/price nodes and zero duplicate slot nodes
    seen_slots = set()
    for nid in tr.graph.g.nodes:
        nd = tr.graph.node(nid)
        if nd.type == NodeType.ASSUMPTION and nd.status != Status.RETRACTED:
            assert nd.label not in ("cost", "price", "candidate_price")
            assert nd.label not in seen_slots, f"Duplicate canonical slot node: {nd.label}"
            seen_slots.add(nd.label)


def run_all() -> None:
    funcs = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in funcs:
        fn()
    print(f"ALL {len(funcs)} PRODUCT ARCHITECTURE OVERHAUL TESTS (C1-C12 & G1-G12) PASSED!")


if __name__ == "__main__":
    run_all()

