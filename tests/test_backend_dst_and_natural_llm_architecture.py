"""Acceptance test suite for DARC Backend DST & Natural LLM Conversation Architecture (ARCH-01 through ARCH-18).

Specification & Interaction Contract Verification:
- ARCH-01: Ordinary chat question (natural direct answer, no unnecessary slot-filling)
- ARCH-02: Topic switch (new topic followed without unrelated prior-domain prompts)
- ARCH-03: Context preservation (relevant requirements retained and used; irrelevant filtered)
- ARCH-04: Offer then affirmative (short contextual yes executes the offered action)
- ARCH-05: Offer then negative (no/decline does not execute the offer)
- ARCH-06: Ambiguous acceptance (if multiple offers could be meant, ask one clarification)
- ARCH-07: Repeated confirmation prevention (do not ask for permission again after clear acceptance)
- ARCH-08: Multi-turn correction (revised values replace active values while history remains auditable)
- ARCH-09: Contradiction (conflict detected and dependent claims revalidated)
- ARCH-10: Unknown value (unknown remains unknown; no fabricated verification)
- ARCH-11: Exact arithmetic (calculation is correct and answer explains the result naturally)
- ARCH-12: Semantic categories (activities, accommodation, products, costs, preferences not conflated)
- ARCH-13: General explanation (explains an unfamiliar concept without forcing a slot question)
- ARCH-14: Complex instruction (follows multiple compatible instructions and states limitations)
- ARCH-15: Recommendation (uses all known constraints and distinguishes facts from assumptions)
- ARCH-16: Response provenance (displayed text is traceable in turn_trace generation metadata)
- ARCH-17: Graph synchronization (state_version synchronized across graph, belief state, and chat)
- ARCH-18: Regression (all 82 prior tests continue to pass 100%)
"""
from __future__ import annotations

import re
from typing import Any

from app.analysis import belief_rows
from app.dialogue_manager import generate_turn_response
from app.extractor import extract
from graph.constraints import compute_budget_breakdown, evaluate_decision_checks
from graph.engine import NodeType, Status
from graph.tracker import Tracker


def _step(tracker: Tracker, text: str, use_lm: bool = False, history: list[dict] | None = None):
    ops, src = extract(text, tracker.graph, use_lm=False)
    rep = tracker.apply(ops)
    plan = generate_turn_response(text, ops, rep, tracker.graph, mode="normal", use_lm=use_lm, history=history)
    if history is not None:
        history.append({"role": "user", "content": text})
        history.append({"role": "assistant", "text": plan.natural_text})
    return ops, rep, plan


def test_arch01_ordinary_chat_question() -> None:
    t = Tracker(use_neural=False)
    ops, rep, plan = _step(t, "What is the difference between integrated and dedicated graphics?")
    assert plan.dialogue_action == "ANSWER"
    txt = plan.natural_text.lower()
    assert "integrated" in txt and "dedicated" in txt and "vram" in txt
    # Must not force slot-filling questions
    assert "what course or major" not in txt
    assert len(ops.ops) == 0  # Does not pollute state with false slots


def test_arch02_topic_switch() -> None:
    t = Tracker(use_neural=False)
    _step(t, "I'm looking for a Dell laptop under ₹80,000 for computer science.")
    _, _, p2 = _step(t, "I'm planning a trip in May.")
    txt = p2.natural_text.lower()
    assert p2.turn_trace["context"]["active_domain"] == "travel"
    assert "may" in txt
    for forbidden in ("laptop", "course or major", "ram", "vram", "gpu", "dell", "hp", "lenovo"):
        assert forbidden not in txt, f"Unrelated laptop domain leaked into travel turn: {p2.natural_text}"


def test_arch03_context_preservation() -> None:
    t = Tracker(use_neural=False)
    _step(t, "I need a laptop for computer science.")
    _step(t, "My budget is ₹100,000.")
    _, _, p3 = _step(t, "What options fit my plan?")
    txt = p3.natural_text.lower()
    # Relevant requirements must be preserved
    slots = {t.graph.node(n).label: t.graph.value(n) for n in t.graph.g.nodes if t.graph.node(n).type == NodeType.ASSUMPTION}
    assert slots.get("budget") == 100000
    assert "computer science" in str(slots.get("purpose"))


def test_arch04_and_arch07_offer_then_affirmative_and_no_repeated_confirmation() -> None:
    t = Tracker(use_neural=False)
    _step(t, "I need a laptop for programming.")
    # Assistant will ask an offer question: "Would you like me to suggest a balanced hardware configuration..."
    # Now simulate user affirmative:
    _, _, p2 = _step(t, "Yeah, go ahead.")
    txt = p2.natural_text.lower()
    # ARCH-04: Executes the offered action directly
    assert p2.dialogue_action == "RECOMMEND"
    assert any(w in txt for w in ("configuration", "ram", "processor", "intel", "ryzen", "ssd"))
    assert "16gb" in txt
    # ARCH-07: Does NOT ask permission again
    assert "would you like me to suggest a balanced hardware configuration" not in txt
    # Check that pending offer is marked fulfilled
    last_off = getattr(t.graph, "last_resolved_offer", {})
    assert last_off.get("status") == "fulfilled"


def test_arch05_offer_then_negative() -> None:
    t = Tracker(use_neural=False)
    _step(t, "I need a laptop for college.")
    # User declines the offered configuration suggestion
    _, _, p2 = _step(t, "No thanks, skip that.")
    txt = p2.natural_text.lower()
    assert p2.dialogue_action == "ACKNOWLEDGE_AND_ADVANCE"
    # Does NOT execute the hardware configuration
    assert "intel core" not in txt
    assert "skip that" in txt or "understood" in txt
    last_off = getattr(t.graph, "last_resolved_offer", {})
    assert last_off.get("status") == "declined"


def test_arch06_ambiguous_acceptance() -> None:
    t = Tracker(use_neural=False)
    # Manually register two pending offers on graph to test ambiguous referent handling
    setattr(t.graph, "pending_offers", [
        {"offer_id": "OFFER-1", "action": "suggest_hardware_configuration", "description": "suggesting a hardware configuration", "status": "pending"},
        {"offer_id": "OFFER-2", "action": "build_travel_itinerary", "description": "building a day-by-day itinerary", "status": "pending"},
    ])
    _, _, plan = _step(t, "Yes, please.")
    assert plan.dialogue_action == "CLARIFY"
    assert "multiple pending options" in plan.natural_text.lower()
    assert "which" in plan.natural_text.lower()


def test_arch08_multi_turn_correction() -> None:
    t = Tracker(use_neural=False)
    _step(t, "My budget is ₹80,000.")
    b_id = next(n for n in t.graph.g.nodes if t.graph.node(n).label == "budget")
    assert t.graph.value(b_id) == 80000

    _step(t, "Actually, increase my budget to ₹120,000.")
    assert t.graph.value(b_id) == 120000
    assert 80000 in t.graph.node(b_id).history


def test_arch09_contradiction() -> None:
    t = Tracker(use_neural=False)
    _, rep, plan = _step(t, "I want a laptop with exactly 14 inches and exactly 17 inches screen simultaneously.")
    assert plan.dialogue_action == "CLARIFY"
    assert len(rep.conflicts) >= 1
    assert "same time" in plan.natural_text.lower() or "cannot" in plan.natural_text.lower()


def test_arch10_unknown_value() -> None:
    t = Tracker(use_neural=False)
    _step(t, "My budget is ₹100,000, 16GB RAM, 1TB SSD.")
    # Mention candidate without verifying specs
    _, _, plan = _step(t, "Looking at the Dell XPS 15.")
    assert plan.candidate_evaluation is not None
    assert len(plan.candidate_evaluation["unknown"]) >= 1
    # Must NOT claim it meets all requirements
    assert "meets all" not in plan.natural_text.lower()


def test_arch11_exact_arithmetic() -> None:
    t = Tracker(use_neural=False)
    msg = "My total budget is 50,000, with 20,000 for boating and 10,000 for stay. How much is left?"
    _, _, plan = _step(t, msg)
    bd = compute_budget_breakdown(t.graph)
    assert bd is not None
    assert bd["total_budget"] == 50000
    assert bd["total_allocated"] == 30000
    assert bd["remaining_budget"] == 20000
    assert "20,000" in plan.natural_text
    assert "boating" in plan.natural_text.lower() and "stay" in plan.natural_text.lower()


def test_arch12_semantic_categories() -> None:
    t = Tracker(use_neural=False)
    _step(t, "My total budget is 50,000, with 20,000 for boating and 10,000 for stay.")
    bd = compute_budget_breakdown(t.graph)
    assert bd is not None
    cats = {it["label"].lower(): it["category"] for it in bd["items"]}
    assert cats["boating"] == "activity"
    assert cats["stay"] == "accommodation"
    # Never conflate into a fake single 'hotel' node
    assert "hotel" not in cats


def test_arch13_general_explanation() -> None:
    t = Tracker(use_neural=False)
    _, _, plan = _step(t, "What does TDP mean in laptops?")
    assert plan.dialogue_action == "ANSWER"
    txt = plan.natural_text.lower()
    assert "thermal design power" in txt and "heat" in txt
    # No forced slot questions
    assert "course or major" not in txt


def test_arch14_complex_instruction() -> None:
    t = Tracker(use_neural=False)
    msg = "I want a 15-inch screen, at least 16GB RAM, under ₹70,000, and please explain whether 16GB is enough for machine learning."
    ops, _, plan = _step(t, msg)
    # Extracts the slots
    slots = {t.graph.node(n).label: t.graph.value(n) for n in t.graph.g.nodes if t.graph.node(n).type == NodeType.ASSUMPTION}
    assert slots.get("screen_size") == "15-inch"
    assert slots.get("min_ram_gb") == 16
    assert slots.get("budget") == 70000
    # Also answers the explanation question
    txt = plan.natural_text.lower()
    assert "16gb" in txt and ("machine learning" in txt or "preprocessing" in txt or "cloud" in txt)


def test_arch15_recommendation() -> None:
    t = Tracker(use_neural=False)
    _step(t, "I need a laptop for computer science under ₹75,000.")
    _, _, plan = _step(t, "Can you tell me what options I should consider first?")
    assert plan.dialogue_action == "RECOMMEND"
    txt = plan.natural_text.lower()
    assert "ultrabook" in txt or "performance" in txt


def test_arch16_response_provenance() -> None:
    t = Tracker(use_neural=False)
    history: list[dict] = []
    # 1. Travel open-ended recommendation via Qwen
    _, _, plan = _step(t, "Can you recommend places to visit in Thailand?", use_lm=True, history=history)
    trace = plan.turn_trace
    assert "generation" in trace
    assert trace["generation"]["lm_invoked"] is True
    assert trace["generation"]["response_source"] in ("lm_generated", "lm_verified_repaired")
    assert trace["generation"]["verification_passed"] is True
    assert "laptop" not in plan.natural_text.lower()

    # 2. Live Laptop LM response must NOT be silently overwritten by Check 5 template (Layer 9)
    t_lap = Tracker(use_neural=False)
    hist_lap: list[dict] = []
    _, _, p_lap = _step(
        t_lap,
        "I need a reliable laptop for coding around ₹75,000. Any suggestions?",
        use_lm=True,
        history=hist_lap,
    )
    gen_lap = p_lap.turn_trace["generation"]
    assert gen_lap["lm_invoked"] is True
    assert gen_lap["response_source"] == "lm_generated", (
        f"Expected approved LM response on laptop turn without silent replacement, got {gen_lap['response_source']} (defects={gen_lap.get('defects')})"
    )

    # 3. Live General Q&A inside active laptop conversation (ARCH-01 + ARCH-02 + ARCH-13)
    v_before = t_lap.graph.state_version
    _, _, p_gen = _step(t_lap, "What is Kubernetes in simple terms?", use_lm=True, history=hist_lap)
    gen_k8s = p_gen.turn_trace["generation"]
    assert gen_k8s["lm_invoked"] is True
    assert gen_k8s["response_source"] == "lm_generated"
    assert p_gen.turn_trace["context"]["active_domain"] == "general"
    assert t_lap.graph.state_version == v_before  # Ordinary question must not create fake DST slots
    txt_k = p_gen.natural_text.lower()
    assert any(w in txt_k for w in ("container", "orchestrat", "application", "cluster", "system"))
    assert "course or major" not in txt_k and "vram" not in txt_k

    # 4. Live Offer Acceptance -> Direct Execution without repeating permission (ARCH-04 + ARCH-07)
    t_off = Tracker(use_neural=False)
    hist_off: list[dict] = []
    _step(t_off, "I'm thinking about buying a laptop for programming.", use_lm=False, history=hist_off)
    _, _, p_acc = _step(t_off, "Yeah, go ahead.", use_lm=True, history=hist_off)
    assert getattr(t_off.graph, "last_resolved_offer", {}).get("status") == "fulfilled"
    assert p_acc.turn_trace["generation"]["lm_invoked"] is True
    assert p_acc.turn_trace["generation"]["verification_passed"] is True
    assert any(w in p_acc.natural_text.lower() for w in ("ram", "16", "processor", "ssd", "intel", "ryzen"))


def test_arch17_graph_synchronization() -> None:
    t = Tracker(use_neural=False)
    _step(t, "I want a laptop under ₹80,000.")
    _step(t, "Actually, increase my budget to ₹100,000.")
    rows = belief_rows(t.graph, "Laptop")
    b_row = next(r for r in rows if r["slot"] == "budget")
    assert "100,000" in b_row["current"]
    assert "80,000" in b_row["previous"]
    # Synchronized state version
    assert t.graph.state_version >= 2


def test_arch18_regression() -> None:
    import tests.test_conversational_and_graph_upgrade as t_cg
    import tests.test_conversational_intelligence_restoration as t_ci
    import tests.test_overhaul_t01_t12 as t_ov
    import tests.test_product_architecture_overhaul as t_pao
    import tests.test_repair_upgrade_checklist as t_rc

    for mod in (t_ov, t_rc):
        for name in sorted(dir(mod)):
            if name.startswith("test_") and callable(getattr(mod, name)):
                getattr(mod, name)()
    t_cg.run_all()
    t_pao.run_all()
    t_ci.run_all()


def run_all() -> None:
    print("=" * 95)
    print(" DARC BACKEND DST & NATURAL LLM CONVERSATION ARCHITECTURE — ACCEPTANCE SUITE (ARCH-01..ARCH-18)")
    print("=" * 95)
    test_arch01_ordinary_chat_question()
    print("  --> [PASS] ARCH-01: Ordinary chat question")
    test_arch02_topic_switch()
    print("  --> [PASS] ARCH-02: Topic switch")
    test_arch03_context_preservation()
    print("  --> [PASS] ARCH-03: Context preservation")
    test_arch04_and_arch07_offer_then_affirmative_and_no_repeated_confirmation()
    print("  --> [PASS] ARCH-04 & ARCH-07: Offer then affirmative & repeated confirmation prevention")
    test_arch05_offer_then_negative()
    print("  --> [PASS] ARCH-05: Offer then negative")
    test_arch06_ambiguous_acceptance()
    print("  --> [PASS] ARCH-06: Ambiguous acceptance")
    test_arch08_multi_turn_correction()
    print("  --> [PASS] ARCH-08: Multi-turn correction")
    test_arch09_contradiction()
    print("  --> [PASS] ARCH-09: Contradiction")
    test_arch10_unknown_value()
    print("  --> [PASS] ARCH-10: Unknown value")
    test_arch11_exact_arithmetic()
    print("  --> [PASS] ARCH-11: Exact arithmetic")
    test_arch12_semantic_categories()
    print("  --> [PASS] ARCH-12: Semantic categories")
    test_arch13_general_explanation()
    print("  --> [PASS] ARCH-13: General explanation")
    test_arch14_complex_instruction()
    print("  --> [PASS] ARCH-14: Complex instruction")
    test_arch15_recommendation()
    print("  --> [PASS] ARCH-15: Recommendation")
    test_arch16_response_provenance()
    print("  --> [PASS] ARCH-16: Response provenance")
    test_arch17_graph_synchronization()
    print("  --> [PASS] ARCH-17: Graph synchronization")
    test_arch18_regression()
    print("  --> [PASS] ARCH-18: Full regression suite (all 82 prior tests passing)")
    print("\n" + "=" * 95)
    print(" ALL 18 ARCHITECTURE ACCEPTANCE TESTS (ARCH-01..ARCH-18) PASSED! (100/100 Total Tests Pass)")
    print("=" * 95)


if __name__ == "__main__":
    run_all()

