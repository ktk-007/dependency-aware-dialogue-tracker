"""Verification suite for the Conversational Intelligence (C1-C10) & 2D Graph Workspace (G1-G12) Upgrade."""
from __future__ import annotations

import re

from app.dialogue_manager import generate_turn_response
from app.extractor import rule_extract
from app.graph_component import DEFAULT_GRAPH_HEIGHT, EXPANDED_GRAPH_HEIGHT, LayoutStore, _build, _HTML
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


# ───────────────────────── Conversational Intelligence Tests (C1–C10) ─────────────────────────

def test_c1_natural_goal_opening():
    """C1: Opening goal statement produces a warm, natural response with a follow-up question and zero tracker jargon."""
    tracker = Tracker(use_neural=False)
    msg = "I'm thinking about buying a laptop."
    ops = rule_extract(msg, tracker.graph)
    rep = tracker.apply(ops)
    plan = generate_turn_response(msg, ops, rep, tracker.graph, mode="normal")

    goal_nd = _slot_node(tracker, "goal")
    assert goal_nd is not None and goal_nd.value == "buy a laptop"
    assert "Got it — noted" not in plan.natural_text
    assert not re.search(r"\b[AD]\d+\b", plan.natural_text)
    assert "?" in plan.natural_text
    assert "laptop" in plan.natural_text.lower()


def test_c2_budget_and_brand_candidates_natural_ack():
    """C2: Budget + multi-brand consideration is acknowledged naturally in plain language."""
    tracker = Tracker(use_neural=False)
    for msg in [
        "I'm thinking about buying a laptop.",
        "My budget is ₹100,000 and I'm considering Dell or HP.",
    ]:
        ops = rule_extract(msg, tracker.graph)
        rep = tracker.apply(ops)
        plan = generate_turn_response(msg, ops, rep, tracker.graph, mode="normal")

    assert _slot_node(tracker, "budget").value == 100000
    assert _slot_node(tracker, "brand").value == ["Dell", "HP"]
    assert "Got it — noted" not in plan.natural_text
    assert not re.search(r"\b[AD]\d+\b", plan.natural_text)
    assert "100,000" in plan.natural_text and "Dell" in plan.natural_text and "HP" in plan.natural_text


def test_c3_multi_purpose_retention_and_natural_reply():
    """C3: Multi-item workload is retained as a list and answered conversationally."""
    tracker = Tracker(use_neural=False)
    msg = "I'll use it for programming, ML/DL, and occasional gaming."
    ops = rule_extract(msg, tracker.graph)
    rep = tracker.apply(ops)
    plan = generate_turn_response(msg, ops, rep, tracker.graph, mode="normal")

    p_node = _slot_node(tracker, "purpose")
    assert p_node is not None
    assert p_node.value == ["programming", "ML/DL", "occasional gaming"]
    assert "programming" in plan.natural_text and "ML/DL" in plan.natural_text
    assert "Got it — noted" not in plan.natural_text


def test_c4_preference_vs_purpose_separation():
    """C4: 'build quality' and 'design' are routed to product_preference and aesthetic_preference, never contaminating purpose."""
    tracker = Tracker(use_neural=False)
    for msg in [
        "I'll use it for programming, ML/DL, and occasional gaming.",
        "I've been looking at the Dell XPS 15. I like its build quality and design.",
    ]:
        ops = rule_extract(msg, tracker.graph)
        tracker.apply(ops)

    p_node = _slot_node(tracker, "purpose")
    prod_pref = _slot_node(tracker, "product_preference")
    aesth_pref = _slot_node(tracker, "aesthetic_preference")

    assert p_node.value == ["programming", "ML/DL", "occasional gaming"], f"Purpose contaminated: {p_node.value}"
    assert "design" not in p_node.value
    assert prod_pref is not None and prod_pref.value == "build quality"
    assert aesth_pref is not None and aesth_pref.value == "design"


def test_c5_multi_intent_vram_candidate_and_preferences():
    """C5 (Section 3.1): '8 GB VRAM. I've been looking at the Dell XPS 15. I like its build quality and design, and I'm seriously considering buying it.'"""
    tracker = Tracker(use_neural=False)
    setup_turns = [
        "I'm thinking about buying a laptop.",
        "My budget is ₹100,000 and I'm considering Dell or HP.",
        "I'll use it for programming, ML/DL, and occasional gaming.",
        "I need at least 16GB RAM, 1TB SSD, and a dedicated GPU with decent VRAM.",
    ]
    for t in setup_turns:
        tracker.apply(rule_extract(t, tracker.graph))

    assert len(tracker.graph.open_clarifications()) == 1
    turn5 = "8 GB VRAM. I've been looking at the Dell XPS 15. I like its build quality and design, and I'm seriously considering buying it."
    ops = rule_extract(turn5, tracker.graph)
    rep = tracker.apply(ops)
    plan = generate_turn_response(turn5, ops, rep, tracker.graph, mode="normal")

    # 1. VRAM extracted as gpu_vram_gb = 8, GPU updated, open clarification resolved
    vram_nd = _slot_node(tracker, "gpu_vram_gb")
    gpu_nd = _slot_node(tracker, "gpu")
    ram_nd = _slot_node(tracker, "min_ram_gb")
    assert vram_nd is not None and vram_nd.value == 8
    assert gpu_nd is not None and "8GB VRAM" in str(gpu_nd.value)
    assert ram_nd is not None and ram_nd.value == 16  # Never overwritten with 8!
    assert tracker.graph.open_clarifications() == []
    assert len(rep.resolved_clarifications) == 1

    # 2. Candidate decision D1 is Dell XPS 15, never corrupted to D1=8
    decs = _decision_nodes(tracker)
    assert len(decs) == 1
    d1 = decs[0]
    assert d1.label == "Dell XPS 15"
    assert d1.value == "Dell XPS 15", f"Decision value corrupted to {d1.value}!"
    assert d1.status == Status.UNCERTAIN

    # 3. Preferences separated from purpose
    assert _slot_node(tracker, "purpose").value == ["programming", "ML/DL", "occasional gaming"]
    assert _slot_node(tracker, "product_preference").value == "build quality"
    assert _slot_node(tracker, "aesthetic_preference").value == "design"

    # 4. Natural response checks
    txt = plan.natural_text
    assert "8GB" in txt and "Dell XPS 15" in txt
    assert "build quality" in txt and "design" in txt
    assert "configuration" in txt.lower()
    assert "?" in txt
    assert "Got it — noted" not in txt
    assert not re.search(r"\b[AD]\d+\b", txt)


def test_c6_grounded_candidate_price_and_unverified_specs():
    """C6: Priced candidate exceeding budget with unverified specs is explained naturally without false validation."""
    tracker = Tracker(use_neural=False)
    for t in [
        "My budget is ₹100,000 and I'm considering Dell or HP.",
        "I need at least 16GB RAM, 1TB SSD, and a dedicated GPU with 8GB VRAM.",
    ]:
        tracker.apply(rule_extract(t, tracker.graph))

    msg = "I'm thinking about Dell XPS 15 at ₹200,000."
    ops = rule_extract(msg, tracker.graph)
    rep = tracker.apply(ops)
    plan = generate_turn_response(msg, ops, rep, tracker.graph, mode="normal")

    d1 = _decision_nodes(tracker)[0]
    assert d1.label == "Dell XPS 15"
    assert d1.value == 200000
    assert d1.status == Status.VIOLATED
    assert "200,000" in plan.natural_text and "100,000" in plan.natural_text
    assert not re.search(r"\b[AD]\d+\b", plan.natural_text)


def test_c7_general_question_answered_without_state_mutation():
    """C7: General conceptual question is answered directly without mutating DST state or emitting robotic fallback."""
    tracker = Tracker(use_neural=False)
    tracker.apply(rule_extract("My budget is ₹100,000 and I'll use it for programming and ML/DL.", tracker.graph))
    v_before = tracker.graph.state_version

    q = "What is the difference between integrated and dedicated graphics?"
    ops = rule_extract(q, tracker.graph)
    assert ops.ops == []
    rep = tracker.apply(ops)
    plan = generate_turn_response(q, ops, rep, tracker.graph, mode="normal")

    assert tracker.graph.state_version == v_before
    assert "integrated" in plan.natural_text.lower() and "dedicated" in plan.natural_text.lower()
    assert "VRAM" in plan.natural_text
    assert "Keeping your current state unchanged" not in plan.natural_text


def test_c8_clarification_lifecycle_no_repeat():
    """C8: Open clarification is created once, resolved when answered, and never re-asked on subsequent turns."""
    tracker = Tracker(use_neural=False)
    ops1 = rule_extract("I need a dedicated GPU with decent VRAM.", tracker.graph)
    rep1 = tracker.apply(ops1)
    plan1 = generate_turn_response("I need a dedicated GPU with decent VRAM.", ops1, rep1, tracker.graph)
    assert len(tracker.graph.open_clarifications()) == 1
    assert "VRAM" in plan1.natural_text

    ops2 = rule_extract("8 GB VRAM.", tracker.graph)
    rep2 = tracker.apply(ops2)
    plan2 = generate_turn_response("8 GB VRAM.", ops2, rep2, tracker.graph)
    assert tracker.graph.open_clarifications() == []
    assert rep2.resolved_clarifications == ["CL1"]

    ops3 = rule_extract("I also want a 14-inch screen.", tracker.graph)
    rep3 = tracker.apply(ops3)
    plan3 = generate_turn_response("I also want a 14-inch screen.", ops3, rep3, tracker.graph)
    assert "decent VRAM" not in plan3.natural_text


def test_c9_constraint_revision_and_remaining_candidates_natural_reply():
    """C9: Tightening budget and asking what still works produces natural, accurate candidate comparisons."""
    tracker = Tracker(use_neural=False)
    for t in [
        "My budget is ₹100,000 and I'm considering Dell or HP.",
        "I'm thinking about Dell XPS 15 at ₹200,000.",
        "What about HP Pavilion 15 at ₹95,000 with 16GB RAM and 1TB SSD?",
        "Actually, my budget cannot exceed ₹150,000 under any circumstances.",
    ]:
        tracker.apply(rule_extract(t, tracker.graph))

    q = "Show me what still works within that budget."
    ops = rule_extract(q, tracker.graph)
    rep = tracker.apply(ops)
    plan = generate_turn_response(q, ops, rep, tracker.graph, mode="normal")

    assert "HP Pavilion 15" in plan.natural_text
    assert "Dell XPS 15" in plan.natural_text
    assert not re.search(r"\([AD]\d+\)", plan.natural_text)


def test_c10_normal_vs_debug_mode_state_equivalence():
    """C10: Normal mode and Debug mode share the exact same committed state_version while separating developer diagnostics."""
    tracker = Tracker(use_neural=False)
    for t in [
        "My budget is ₹100,000 and I'm considering Dell or HP.",
        "I need at least 16GB RAM and 1TB SSD.",
    ]:
        tracker.apply(rule_extract(t, tracker.graph))

    msg = "I'm thinking about Dell XPS 15 at ₹200,000."
    ops = rule_extract(msg, tracker.graph)
    rep = tracker.apply(ops)
    v_committed = tracker.graph.state_version

    normal_plan = generate_turn_response(msg, ops, rep, tracker.graph, mode="normal")
    debug_plan = generate_turn_response(msg, ops, rep, tracker.graph, mode="debug")

    assert tracker.graph.state_version == v_committed
    assert normal_plan.state_version == debug_plan.state_version == v_committed
    assert not re.search(r"\b[AD]\d+\b", normal_plan.natural_text)
    assert "[Debug Diagnostics" in debug_plan.debug_text
    assert "state_version=v" in debug_plan.debug_text
    assert "budget=FAIL" in debug_plan.debug_text


# ───────────────────────── 2D Graph Workspace Tests (G1–G12) ─────────────────────────

def _sample_snapshot() -> list[dict]:
    tracker = Tracker(use_neural=False)
    for t in [
        "My budget is ₹100,000 and I'm considering Dell or HP.",
        "I'll use it for programming, ML/DL, and occasional gaming.",
        "I need at least 16GB RAM, 1TB SSD, and a dedicated GPU with decent VRAM.",
        "8 GB VRAM. I've been looking at the Dell XPS 15. I like its build quality and design, and I'm seriously considering buying it.",
    ]:
        tracker.apply(rule_extract(t, tracker.graph))
    return tracker.graph.snapshot()


def test_g1_increased_graph_workspace_dimensions():
    """G1: Graph workspace default and expanded heights are significantly enlarged (>= 520px and >= 720px)."""
    assert DEFAULT_GRAPH_HEIGHT >= 520
    assert EXPANDED_GRAPH_HEIGHT >= 720


def test_g2_unrestricted_horizontal_drag():
    """G2: Any node can be dragged horizontally (+X and -X) without hierarchical column locking."""
    snap = _sample_snapshot()
    store = LayoutStore(graph_id="g2")
    nodes, _ = _build(snap, layout_store=store)
    a1 = next(n for n in nodes if n["id"] == "A1")
    assert a1["fixed"] == {"x": False, "y": False}
    assert a1["physics"] is False
    assert "hierarchical: {{ enabled: false }}" in _HTML

    orig_y = store.positions["A1"]["y"]
    pos_right = store.drag_node("A1", delta_screen_x=180.0, delta_screen_y=0.0)
    assert pos_right["x"] == a1["x"] + 180.0 and pos_right["y"] == orig_y

    pos_left = store.drag_node("A1", delta_screen_x=-95.0, delta_screen_y=0.0)
    assert pos_left["x"] == a1["x"] + 85.0 and pos_left["y"] == orig_y


def test_g3_unrestricted_vertical_and_diagonal_drag():
    """G3: Any node can be dragged vertically (+Y, -Y) and diagonally (+dX, +dY) in 2D space."""
    snap = _sample_snapshot()
    store = LayoutStore(graph_id="g3")
    _build(snap, layout_store=store)
    start = dict(store.positions["D1"])

    pos_vert = store.drag_node("D1", delta_screen_x=0.0, delta_screen_y=-140.0)
    assert pos_vert["x"] == start["x"] and pos_vert["y"] == start["y"] - 140.0

    pos_diag = store.drag_node("D1", delta_screen_x=125.0, delta_screen_y=210.0)
    assert pos_diag["x"] == start["x"] + 125.0 and pos_diag["y"] == start["y"] + 70.0


def test_g4_drag_accuracy_across_zoom_levels():
    """G4: Dragging nodes at 50%, 100%, and 200% zoom converts screen deltas accurately to world coordinates."""
    snap = _sample_snapshot()
    store = LayoutStore(graph_id="g4")
    _build(snap, layout_store=store)

    # 50% zoom: 100px screen delta = 200px world delta
    store.zoom = 0.5
    p0 = dict(store.positions["A1"])
    p_half = store.drag_node("A1", delta_screen_x=100.0, delta_screen_y=-50.0)
    assert p_half["x"] == p0["x"] + 200.0 and p_half["y"] == p0["y"] - 100.0

    # 200% zoom: 100px screen delta = 50px world delta
    store.zoom = 2.0
    p_double = store.drag_node("A1", delta_screen_x=100.0, delta_screen_y=60.0)
    assert p_double["x"] == p_half["x"] + 50.0 and p_double["y"] == p_half["y"] + 30.0


def test_g5_drag_accuracy_after_canvas_pan():
    """G5: Dragging a node after panning the canvas preserves exact world delta without jump/offset."""
    snap = _sample_snapshot()
    store = LayoutStore(graph_id="g5")
    _build(snap, layout_store=store)
    store.pan = {"x": -240.0, "y": 130.0}
    p0 = dict(store.positions["A2"])
    p1 = store.drag_node("A2", delta_screen_x=75.0, delta_screen_y=-45.0)
    assert p1 == {"x": p0["x"] + 75.0, "y": p0["y"] - 45.0}


def test_g6_all_node_types_draggable_and_edges_attached():
    """G6: Every node type (assumption, candidate, preference, decision) is draggable and edges remain attached."""
    snap = _sample_snapshot()
    store = LayoutStore(graph_id="g6")
    nodes, edges = _build(snap, layout_store=store)

    for nd in nodes:
        assert nd["draggable"] is True
        assert nd["fixed"] == {"x": False, "y": False}
        assert nd["physics"] is False
        p_after = store.drag_node(nd["id"], 40.0, -30.0)
        assert p_after["x"] == nd["x"] + 40.0 and p_after["y"] == nd["y"] - 30.0

    nodes_after, edges_after = _build(snap, layout_store=store)
    assert len(edges_after) == len(edges) > 0
    node_ids = {n["id"] for n in nodes_after}
    for e in edges_after:
        assert e["from"] in node_ids and e["to"] in node_ids


def test_g7_layout_persistence_serialization():
    """G7: Custom node positions, pinned set, zoom, and pan persist across serialization/reload."""
    snap = _sample_snapshot()
    store = LayoutStore(graph_id="conv_persist")
    _build(snap, layout_store=store)
    store.set_position("A1", 412.0, -88.0)
    store.set_position("D1", 780.0, 245.0)
    store.zoom = 1.35
    store.pan = {"x": -50.0, "y": 25.0}

    payload = store.to_json()
    restored = LayoutStore.from_json(payload)
    assert restored.positions["A1"] == {"x": 412.0, "y": -88.0}
    assert restored.positions["D1"] == {"x": 780.0, "y": 245.0}
    assert "A1" in restored.pinned and "D1" in restored.pinned
    assert restored.zoom == 1.35
    assert restored.pan == {"x": -50.0, "y": 25.0}


def test_g8_incremental_update_preserves_manual_positions():
    """G8: Adding new nodes in a later turn preserves all existing manual node coordinates untouched."""
    tracker = Tracker(use_neural=False)
    tracker.apply(rule_extract("My budget is ₹100,000 and I'm considering Dell or HP.", tracker.graph))
    store = LayoutStore(graph_id="g8")
    _build(tracker.graph.snapshot(), layout_store=store)

    # Manually position A1 and A2
    store.set_position("A1", 123.0, 456.0)
    store.set_position("A2", 321.0, 654.0)

    # Add a new turn with new nodes
    tracker.apply(rule_extract("I need at least 16GB RAM and 1TB SSD.", tracker.graph))
    nodes_after, _ = _build(tracker.graph.snapshot(), layout_store=store)
    pos_map = {n["id"]: (n["x"], n["y"]) for n in nodes_after}

    assert pos_map["A1"] == (123.0, 456.0)
    assert pos_map["A2"] == (321.0, 654.0)
    assert "A3" in pos_map and "A4" in pos_map


def test_g9_auto_arrange_with_undo_and_redo():
    """G9: Auto-Arrange saves manual layout on the undo stack; Undo restores manual positions; Redo re-applies Auto-Arrange."""
    snap = _sample_snapshot()
    store = LayoutStore(graph_id="g9")
    _build(snap, layout_store=store)

    store.set_position("A1", 999.0, -333.0)
    store.set_position("D1", 111.0, 777.0)
    manual_a1 = dict(store.positions["A1"])
    manual_d1 = dict(store.positions["D1"])

    arranged = store.auto_arrange(snap)
    assert arranged["A1"] != manual_a1

    assert store.undo() is True
    assert store.positions["A1"] == manual_a1
    assert store.positions["D1"] == manual_d1

    assert store.redo() is True
    assert store.positions["A1"] == arranged["A1"]


def test_g10_select_move_vs_pan_mode_toggle():
    """G10: Switching between Select/Move mode and Pan mode updates interaction state without altering node positions."""
    snap = _sample_snapshot()
    store = LayoutStore(graph_id="g10")
    _build(snap, layout_store=store)
    before = dict(store.positions["A1"])

    assert store.set_interaction_mode("pan") == "pan"
    assert store.set_interaction_mode("select") == "select"
    assert store.positions["A1"] == before


def test_g11_keyboard_arrow_key_node_movement():
    """G11: ArrowUp, ArrowDown, ArrowLeft, ArrowRight nudge selected node(s) and support Undo."""
    snap = _sample_snapshot()
    store = LayoutStore(graph_id="g11")
    _build(snap, layout_store=store)
    store.selected_nodes = ["A1"]
    p0 = dict(store.positions["A1"])

    store.nudge_selected("ArrowRight", step=16.0)
    store.nudge_selected("ArrowDown", step=16.0)
    assert store.positions["A1"] == {"x": p0["x"] + 16.0, "y": p0["y"] + 16.0}

    store.nudge_selected("ArrowLeft", step=16.0)
    store.nudge_selected("ArrowUp", step=16.0)
    assert store.positions["A1"] == p0


def test_g12_edge_of_viewport_auto_pan_during_drag():
    """G12: Dragging a node near the edge of the viewport automatically pans the canvas and advances world coordinates."""
    snap = _sample_snapshot()
    store = LayoutStore(graph_id="g12")
    _build(snap, layout_store=store)
    pan_before = dict(store.pan)
    pos_before = dict(store.positions["D1"])

    # Cursor at x=885 inside a 900px-wide viewport (< 45px from right edge)
    pos_after = store.drag_node(
        "D1",
        delta_screen_x=50.0,
        delta_screen_y=0.0,
        viewport_width=900.0,
        viewport_height=520.0,
        cursor_screen_x=885.0,
        cursor_screen_y=260.0,
    )
    assert store.pan["x"] < pan_before["x"], "Viewport must auto-pan when dragging near right boundary"
    assert pos_after["x"] > pos_before["x"] + 50.0


def run_all() -> None:
    funcs = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in funcs:
        fn()
    print(f"ALL {len(funcs)} CONVERSATIONAL & GRAPH UPGRADE TESTS PASSED!")


if __name__ == "__main__":
    run_all()
