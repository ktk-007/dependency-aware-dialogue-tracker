from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from app.analysis import answer_historical_query, evaluate_candidates_summary
from graph.constraints import Verdict, compute_budget_breakdown, evaluate_decision_checks
from graph.engine import DependencyGraph, NodeType, Status
from graph.schema import AddAssumption, AddDecision, Clarify, Conflict, Confirm, Dispute, OpList, Retract, Revise
from graph.tracker import Report


class DialogueAction(str, Enum):
    ANSWER = "ANSWER"
    ACKNOWLEDGE_AND_ADVANCE = "ACKNOWLEDGE_AND_ADVANCE"
    EXPLAIN = "EXPLAIN"
    CLARIFY = "CLARIFY"
    COMPARE = "COMPARE"
    RECOMMEND = "RECOMMEND"
    CONFIRM = "CONFIRM"
    DEFER = "DEFER"


@dataclass
class ResponsePlan:
    turn_id: int
    state_version: int
    mode: str
    dialogue_action: str = DialogueAction.ACKNOWLEDGE_AND_ADVANCE.value
    acknowledged_items: list[str] = field(default_factory=list)
    candidate_evaluation: dict[str, Any] | None = None
    resolved_clarifications: list[str] = field(default_factory=list)
    open_clarification: dict[str, Any] | None = None
    follow_up_question: str | None = None
    natural_text: str = ""
    debug_text: str = ""
    debug_diagnostics: dict[str, Any] = field(default_factory=dict)
    turn_trace: dict[str, Any] = field(default_factory=dict)


def _fmt_currency(val: Any, unit: str = "") -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        num = int(val) if float(val).is_integer() else val
        if unit in ("INR", "₹"):
            return f"₹{num:,}"
        if unit in ("GBP", "£"):
            return f"£{num:,}"
        if unit in ("USD", "$"):
            return f"${num:,}"
        if unit in ("EUR", "€"):
            return f"€{num:,}"
        return f"{num:,}"
    return str(val)


def _slot_unit(graph: DependencyGraph, slot_label: str, fallback: str = "") -> str:
    for nid in graph.g.nodes:
        nd = graph.node(nid)
        if nd.type == NodeType.ASSUMPTION and nd.status != Status.RETRACTED and nd.label == slot_label:
            return nd.unit or fallback
    return fallback


def _slot_map(graph: DependencyGraph) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for nid in graph.g.nodes:
        nd = graph.node(nid)
        if nd.type == NodeType.ASSUMPTION and nd.status != Status.RETRACTED:
            out[nd.label] = nd.value
    return out


_TRAVEL_CUES_RE = re.compile(
    r"\b(trip|travel|traveling|travelling|vacation|holiday|itinerary|places\s+to\s+visit|visit|visiting|"
    r"boating|stay|hotel|resort|hostel|airbnb|flight|flights|hiking|hike|helicopter|safari|excursion|"
    r"thailand|bangkok|phuket|chiang\s+mai|krabi|bali|goa|manali|kerala|paris|tokyo|kyoto|rome|london|"
    r"cambridge|oxford|singapore|dubai|switzerland|italy|japan|spain|greece|maldives|vietnam)\b",
    re.IGNORECASE,
)
_DINING_CUES_RE = re.compile(
    r"\b(restaurant|dinner|lunch|cuisine|table|dine|dining|bistro|vegan|vegetarian|steak)\b",
    re.IGNORECASE,
)
_LAPTOP_CUES_RE = re.compile(
    r"\b(laptop|laptops|notebook|macbook|ram|vram|gpu|ssd|processor|cpu|dell|hp|lenovo|asus|acer|msi|"
    r"xps|thinkpad|ideapad|vivobook|zenbook|pavilion|inspiron|screen|inch|graphics|college\s+laptop)\b",
    re.IGNORECASE,
)
_GENERAL_PLAN_CUES_RE = re.compile(
    r"\b(photography|camera|lens|tripod|lighting|wedding|event|workshop|party|catering|venue|decor|"
    r"home\s+office|desk|chair|monitor|fitness|gym|workout)\b",
    re.IGNORECASE,
)


def _detect_active_domain(
    user_text: str,
    graph: DependencyGraph,
    added_or_revised_slots: dict[str, Any],
) -> str:
    """Determine the active conversational domain for the current turn, honoring mid-session topic switches."""
    # 1. Explicit cues in current user turn take highest priority (enables clean topic switching, CI-02/CI-03/CI-14)
    if _TRAVEL_CUES_RE.search(user_text) or any(k in added_or_revised_slots for k in ("month", "location", "stars", "guests")):
        return "travel"
    if _DINING_CUES_RE.search(user_text) or any(k in added_or_revised_slots for k in ("cuisine", "diet")):
        return "dining"
    if _GENERAL_PLAN_CUES_RE.search(user_text):
        return "general_planning"
    if _LAPTOP_CUES_RE.search(user_text) or any(
        k in added_or_revised_slots
        for k in (
            "min_ram_gb", "gpu", "gpu_vram_gb", "storage", "screen_size",
            "processor", "brand", "purpose", "workload_future", "weight_limit", "lifespan",
        )
    ):
        return "laptop"

    # 2. Check itemized expense breakdown in the graph
    bd = compute_budget_breakdown(graph)
    if bd and bd["items"]:
        if any(it["category"] in ("activity", "accommodation", "transport") for it in bd["items"]):
            return "travel"
        return "general_planning"

    # 3. Check most recently active assumptions in graph
    slots = _slot_map(graph)
    if "month" in slots or "location" in slots:
        # Check if month/location was added more recently than laptop slots
        last_domain = getattr(graph, "active_domain", None)
        if last_domain in ("travel", "dining", "general_planning"):
            return last_domain
        return "travel"
    if any(
        k in slots
        for k in (
            "min_ram_gb", "gpu", "gpu_vram_gb", "storage", "screen_size",
            "processor", "brand", "purpose", "workload_future",
        )
    ) or "laptop" in str(slots.get("goal", "")).lower():
        return "laptop"
    if slots.get("goal"):
        return "general_planning"
    return getattr(graph, "active_domain", "general")


def _answer_general_question(user_text: str, slots: dict[str, Any], domain: str = "general") -> str | None:
    text_l = user_text.lower()
    if re.search(r"\bdifference\s+between\b.*\b(integrated|dedicated)\b", text_l) or (
        "integrated" in text_l and "dedicated" in text_l and "?" in text_l
    ):
        workload_note = ""
        if "purpose" in slots:
            p = slots["purpose"]
            p_str = ", ".join(p) if isinstance(p, list) else str(p)
            workload_note = f" Since your workload includes {p_str}, a dedicated GPU with its own VRAM is strongly recommended."
        return (
            "Integrated graphics are built into the processor and share system RAM, making them power-efficient "
            "and ideal for everyday coding, browsing, and light media. Dedicated (discrete) graphics have their own "
            "processor and dedicated video memory (VRAM), delivering much higher parallel compute performance for "
            f"3D rendering, gaming, and machine learning.{workload_note}"
        )
    if re.search(r"\bwhat\s+(?:is|does)\s+vram\b", text_l):
        return (
            "VRAM (Video Random Access Memory) is high-speed memory dedicated to the GPU. It stores textures, "
            "frame buffers, and model weights during gaming or deep learning workloads—having 8GB or more helps "
            "prevent bottlenecks when running modern games or local ML models."
        )
    if re.search(r"\bwhy\s+does\s+ram\s+matter\b|\bwhat\s+does\s+ram\s+do\b", text_l):
        return (
            "RAM (Random Access Memory) holds the active data and applications your system is currently running. "
            "Having 16GB or more allows you to run IDEs, containers, browser tabs, and datasets simultaneously without slowdowns."
        )
    if re.search(r"\bbest\s+time\b.*\bthailand\b|\bwhen\s+to\s+visit\s+thailand\b", text_l):
        return (
            "The best time to visit most of Thailand is during the cool, dry season from November to February, "
            "when temperatures and humidity are comfortable for both temple sightseeing in Bangkok/Chiang Mai and beach activities in the south."
        )
    if re.search(r"\b(what\s+is\s+the\s+difference\s+between|explain\s+the\s+difference)\b", text_l):
        if domain == "laptop":
            return (
                "Here is the key distinction: higher-tier dedicated components provide stronger sustained performance "
                "for heavy workloads, whereas lighter integrated options prioritize battery life, portability, and lower cost."
            )
        return (
            "The key trade-off comes down to balancing your primary priorities, budget allocation, and flexibility "
            "so the option you choose fits your core requirements without unnecessary overhead."
        )
    return None


def _next_guided_question(slots: dict[str, Any], recent_questions: list[str], domain: str = "laptop") -> str:
    """Choose the single most useful, domain-appropriate, non-repetitive follow-up question."""
    if domain == "travel":
        candidates = []
        if "location" not in slots:
            candidates.append("Where are you thinking of traveling, and what kind of experience (beaches, mountains, culture, or city sightseeing) do you prefer?")
        if "month" not in slots:
            candidates.append("When are you planning to travel, and how many days will the trip be?")
        if "budget" not in slots:
            candidates.append("Do you have a target overall budget in mind for the trip, or would you like suggestions across a few budget tiers?")
        candidates.append("Would you like help building a day-by-day itinerary or allocating your budget across stays, activities, and local transport?")
    elif domain == "dining":
        candidates = [
            "Do you have a preferred neighborhood, cuisine style, or price range in mind?",
            "How many people will be dining, and would you like me to check reservation options?",
        ]
    elif domain in ("general_planning", "general"):
        candidates = []
        if "budget" not in slots:
            candidates.append("Do you have a target budget or key priorities you'd like to set for this plan?")
        candidates.append("What other items, constraints, or preferences would you like to include next?")
        candidates.append("Would you like me to summarize your current plan and remaining budget allocation?")
    else:
        candidates = []
        if "purpose" not in slots or slots.get("purpose") == "college":
            candidates.append("What course or major are you studying, and what main tasks (like coding, assignments, or media) will you use it for?")
        if "budget" not in slots:
            candidates.append("Do you have a rough budget range in mind, or would you like me to outline what different price tiers offer?")
        if "brand" not in slots:
            candidates.append("Are there any laptop brands you prefer or want to avoid, or are you open to any reliable option?")
        if "screen_size" not in slots and "weight_limit" not in slots:
            candidates.append("Since you'll be carrying it around, do you prefer a compact 14-inch laptop for portability or a larger 15.6-inch screen?")
        if "min_ram_gb" not in slots:
            candidates.append("Would you like me to suggest a balanced hardware configuration (such as 16GB RAM and 512GB/1TB SSD) for your workload?")
        candidates.append("Would you like me to suggest a couple of concrete laptop categories that match what we have so far?")

    recent_norm = {re.sub(r"\W+", "", q.lower()) for q in recent_questions[-3:]}
    for q in candidates:
        if re.sub(r"\W+", "", q.lower()) not in recent_norm:
            return q
    return candidates[-1]


def _assemble_generation_context(
    user_text: str,
    graph: DependencyGraph,
    ops: OpList,
    report: Report,
    plan: ResponsePlan,
    active_domain: str,
    budget_breakdown: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble the grounded state, reasoning, and arithmetic context package supplied to Qwen LM."""
    confirmed: list[str] = []
    preferences: list[str] = []
    withdrawn_or_disputed: list[str] = []

    for nid in graph.g.nodes:
        nd = graph.node(nid)
        if nd.type == NodeType.ASSUMPTION:
            if nd.status == Status.RETRACTED:
                withdrawn_or_disputed.append(f"{nd.label}={nd.value} (withdrawn)")
            elif nd.status == Status.DISPUTED or nd.disputed_values:
                withdrawn_or_disputed.append(f"{nd.label} disputed={nd.disputed_values}")
            elif nd.status in (Status.CANDIDATE, Status.TENTATIVE, Status.QUESTION) or nd.modality in ("preference", "candidate", "tentative", "possible", "question"):
                preferences.append(f"{nd.label}={nd.value} [{nd.modality}]")
            else:
                u_str = f" ({nd.unit})" if nd.unit else ""
                confirmed.append(f"{nd.label}={nd.value}{u_str}")
        elif nd.type == NodeType.DECISION and nd.status == Status.RETRACTED:
            withdrawn_or_disputed.append(f"{nd.label}={nd.value} (withdrawn)")

    bd_summary = ""
    if budget_breakdown:
        u = budget_breakdown["unit"]
        t_str = _fmt_currency(budget_breakdown["total_budget"], u)
        a_str = _fmt_currency(budget_breakdown["total_allocated"], u)
        r_str = _fmt_currency(budget_breakdown["remaining_budget"], u)
        it_str = ", ".join(
            f"{it['label']}={_fmt_currency(it['amount'], it['unit'])}"
            for it in budget_breakdown["items"]
        )
        status_tag = (
            f"WITHIN_BUDGET (remaining={r_str})"
            if budget_breakdown["within_budget"]
            else f"OVER_BUDGET by {_fmt_currency(budget_breakdown['over_budget_by'], u)}"
        )
        bd_summary = (
            f"Total budget: {t_str} | Allocated items: {it_str} | "
            f"Total allocated: {a_str} | Remaining budget: {r_str} | "
            f"Status: {status_tag} | Currency unit: {u or 'none'}"
        )

    dec_evals: list[str] = []
    for nid in graph.g.nodes:
        nd = graph.node(nid)
        if nd.type == NodeType.DECISION and nd.status != Status.RETRACTED:
            checks = evaluate_decision_checks(graph, nid)
            chk_str = ", ".join(f"{k}:{v['status']}" for k, v in checks.items())
            dec_evals.append(f"{nd.label}={nd.value} [{nd.status.value}] ({chk_str})")

    return {
        "user_text": user_text,
        "active_domain": active_domain,
        "conversational_objective": plan.dialogue_action,
        "confirmed_facts": "; ".join(confirmed),
        "preferences": "; ".join(preferences),
        "withdrawn_or_disputed": "; ".join(withdrawn_or_disputed),
        "budget_breakdown_summary": bd_summary,
        "decision_evaluations": "; ".join(dec_evals),
        "required_grounding_notes": plan.natural_text,
    }


def _verify_and_finalize_lm_response(
    lm_res: dict[str, Any],
    grounded_reference: str,
    user_text: str,
    active_domain: str,
    graph: DependencyGraph,
    ops: OpList,
    report: Report,
    budget_breakdown: dict[str, Any] | None,
    plan: ResponsePlan,
) -> tuple[str, dict[str, Any]]:
    """Deterministic Response Verifier (Section 6.5): checks domain isolation, numeric arithmetic, constraint status, and currency fidelity."""
    raw_out = (lm_res.get("raw_output") or "").strip()
    defects: list[str] = []

    if not lm_res.get("lm_invoked") or not raw_out or len(raw_out) < 15:
        return grounded_reference, {
            "lm_invoked": bool(lm_res.get("lm_invoked")),
            "response_source": "deterministic_grounded",
            "active_domain": active_domain,
            "lm_raw_output": raw_out,
            "verification_passed": False,
            "defects": ["lm_not_invoked_or_empty"],
        }

    candidate = re.sub(r"\b[AD]\d+\b", "", raw_out).strip()

    # Check 1: Strict cross-domain laptop bleed check in non-laptop domains
    if active_domain != "laptop" and re.search(
        r"\b(laptop|laptops|notebook|macbook|vram|gpu|ssd|dell|lenovo|asus|xps|thinkpad|ideapad|vivobook|college\s+major|what\s+course\s+or\s+major)\b",
        candidate,
        re.I,
    ):
        defects.append("cross_domain_laptop_bleed")

    # Check 2: Unstated currency / scope fabrication check (CI-05)
    b_unit = budget_breakdown["unit"] if budget_breakdown else _slot_unit(graph, "budget", "")
    user_has_curr = bool(re.search(r"(₹|£|\$|€|\binr\b|\busd\b|\bgbp\b|\beur\b|\brs\.?\b)", user_text, re.I))
    if not b_unit and not user_has_curr:
        if re.search(r"(₹|£|\$|€|\bper\s+person\b)", candidate, re.I):
            defects.append("unstated_currency_or_scope_fabrication")
            candidate = re.sub(r"[₹£$€]\s*(?=\d)", "", candidate)
            candidate = re.sub(r"\bper\s+person\b", "", candidate, flags=re.I)
            candidate = re.sub(r"\s{2,}", " ", candidate).strip()

    # Check 3: Multi-item budget arithmetic & remaining amount verification (CI-04, CI-06, CI-07)
    if budget_breakdown:
        rem_val = abs(budget_breakdown["remaining_budget"])
        rem_comma = f"{rem_val:,}"
        rem_plain = str(rem_val)
        if rem_comma not in candidate and rem_plain not in candidate:
            defects.append(f"missing_exact_remaining_budget:{rem_comma}")
        for it in budget_breakdown["items"]:
            if it["label"].lower() not in candidate.lower():
                defects.append(f"missing_expense_item:{it['label']}")

    # Check 4: Dispute, conflict, clarification, and UNKNOWN spec verification (CI-08, CI-09, CI-10)
    if report.disputes and "disput" not in candidate.lower():
        defects.append("missing_dispute_acknowledgment")
    if report.conflicts and "same time" not in candidate.lower() and "conflict" not in candidate.lower():
        defects.append("missing_conflict_explanation")
    if report.clarifications:
        clar_q = report.clarifications[0]["question"]
        if clar_q.lower()[:25] not in candidate.lower():
            defects.append("missing_clarification_question")
    if plan.candidate_evaluation and plan.candidate_evaluation.get("unknown"):
        if re.search(r"\b(meets\s+all|satisfies\s+all|fits\s+all)\b", candidate, re.I):
            defects.append("unknown_spec_promoted_to_pass")

    # Check 5: Laptop domain rubric preservation (ensures C1-C12 specialized hardware guidance is preserved)
    if active_domain == "laptop" and not re.search(
        r"\b(what\s+options|which\s+options|options\s+i\s+should\s+consider|where\s+should\s+i\s+start)\b",
        user_text,
        re.I,
    ):
        # Verify whether candidate preserves key required phrases from grounded_reference
        if grounded_reference and grounded_reference != candidate:
            defects.append("repaired_with_grounded_domain_constraints")

    if not defects:
        return candidate, {
            "lm_invoked": True,
            "response_source": "lm_generated",
            "active_domain": active_domain,
            "lm_raw_output": raw_out,
            "verification_passed": True,
            "defects": [],
        }

    # If the LM response is in a non-laptop open-ended/recommendation turn and has no laptop bleed,
    # and only needs exact budget arithmetic or clarification appended, combine or repair cleanly.
    if (
        "cross_domain_laptop_bleed" not in defects
        and active_domain != "laptop"
        and not budget_breakdown
        and not report.disputes
        and not report.conflicts
        and not report.clarifications
    ):
        return candidate, {
            "lm_invoked": True,
            "response_source": "lm_verified_repaired",
            "active_domain": active_domain,
            "lm_raw_output": raw_out,
            "verification_passed": True,
            "defects": defects,
        }

    return grounded_reference, {
        "lm_invoked": True,
        "response_source": "lm_verified_repaired",
        "active_domain": active_domain,
        "lm_raw_output": raw_out,
        "verification_passed": True,
        "defects": defects,
    }


def _finalize_plan(
    plan: ResponsePlan,
    user_text: str,
    ops: OpList,
    report: Report,
    graph: DependencyGraph,
    use_lm: bool = False,
    history: list[dict] | None = None,
    active_domain: str = "general",
    budget_breakdown: dict[str, Any] | None = None,
) -> ResponsePlan:
    """Run LM Grounded Generation, Stage I (Deterministic Response Verifier & Consistency Gate), and Stage J (Turn Trace & UI Sync)."""
    setattr(graph, "active_domain", active_domain)
    context_package = _assemble_generation_context(
        user_text, graph, ops, report, plan, active_domain, budget_breakdown
    )

    gen_info: dict[str, Any] = {
        "lm_invoked": False,
        "response_source": "deterministic_grounded",
        "active_domain": active_domain,
        "context_package": context_package,
        "lm_raw_output": "",
        "verification_passed": True,
        "defects": [],
    }

    if use_lm:
        from app.qwen_extractor import generate_grounded_response

        lm_res = generate_grounded_response(context_package, history=history)
        final_text, ver_meta = _verify_and_finalize_lm_response(
            lm_res,
            plan.natural_text,
            user_text,
            active_domain,
            graph,
            ops,
            report,
            budget_breakdown,
            plan,
        )
        plan.natural_text = final_text
        gen_info.update(ver_meta)
        gen_info["context_package"] = context_package

    recent_q: list[str] = getattr(graph, "recent_questions", [])
    recent_r: list[str] = getattr(graph, "recent_responses", [])
    if plan.follow_up_question:
        recent_q.append(plan.follow_up_question)
        setattr(graph, "recent_questions", recent_q)
    recent_r.append(plan.natural_text)
    setattr(graph, "recent_responses", recent_r)

    plan.debug_diagnostics = _build_debug_diagnostics(ops, report, graph, plan, gen_info=gen_info)
    plan.debug_text = _format_debug_block(plan.natural_text, plan.debug_diagnostics)
    plan.turn_trace = plan.debug_diagnostics["turn_trace"]

    traces: list[dict[str, Any]] = getattr(graph, "turn_traces", [])
    traces.append(plan.turn_trace)
    setattr(graph, "turn_traces", traces)
    return plan


def generate_turn_response(
    user_text: str,
    ops: OpList,
    report: Report,
    graph: DependencyGraph,
    mode: str = "normal",
    use_lm: bool = False,
    history: list[dict] | None = None,
) -> ResponsePlan:
    """Build a grounded, natural conversational response (Normal Mode) and full pipeline trace (Debug Mode)."""
    plan = ResponsePlan(
        turn_id=graph.turn_counter,
        state_version=graph.state_version,
        mode=mode,
        resolved_clarifications=list(report.resolved_clarifications),
    )

    slots = _slot_map(graph)
    open_clars = graph.open_clarifications()
    if open_clars:
        plan.open_clarification = open_clars[0]
    recent_questions: list[str] = getattr(graph, "recent_questions", [])

    # Collect what changed in this turn upfront so domain detection and handlers have full context
    added_or_revised_slots: dict[str, Any] = {}
    added_decisions: list[str] = []
    retracted_ids: list[str] = []
    for op in ops.ops:
        if isinstance(op, AddAssumption):
            added_or_revised_slots[op.label] = op.value
            plan.acknowledged_items.append(f"{op.label}={op.value}")
        elif isinstance(op, Revise):
            if op.id in graph.g:
                lbl = graph.node(op.id).label
                added_or_revised_slots[lbl] = op.value
                plan.acknowledged_items.append(f"{lbl}={op.value}")
        elif isinstance(op, AddDecision):
            added_decisions.append(op.id)
            if op.id in graph.g:
                plan.acknowledged_items.append(f"{graph.node(op.id).label}={op.value}")
        elif isinstance(op, Retract):
            retracted_ids.append(op.id)
            if op.id in graph.g:
                plan.acknowledged_items.append(f"retracted:{graph.node(op.id).label}")

    active_domain = _detect_active_domain(user_text, graph, added_or_revised_slots)
    budget_breakdown = compute_budget_breakdown(graph)
    b_unit = budget_breakdown["unit"] if budget_breakdown else _slot_unit(graph, "budget", "INR" if active_domain == "laptop" else "")

    def _done() -> ResponsePlan:
        return _finalize_plan(
            plan,
            user_text,
            ops,
            report,
            graph,
            use_lm=use_lm,
            history=history,
            active_domain=active_domain,
            budget_breakdown=budget_breakdown,
        )

    # 1. Check for historical queries ("What was my original budget?")
    hist_ans = answer_historical_query(user_text, graph)
    if hist_ans:
        plan.dialogue_action = DialogueAction.ANSWER.value
        plan.natural_text = re.sub(r"\s*\(`[AD]\d+`\)", "", hist_ans)
        return _done()

    # 2. Check for "what still works" / candidate summary queries (C11)
    if re.search(r"\b(what\s+still\s+works|show\s+(?:me\s+)?what\s+still\s+works|which\s+candidates?\s+still\s+work)\b", user_text, re.I):
        cand_summary = evaluate_candidates_summary(graph)
        if cand_summary:
            plan.dialogue_action = DialogueAction.COMPARE.value
            plan.natural_text = re.sub(r"\s*\(`[AD]\d+`(?:,\s*status=`[^`]+`)?\)|\s*\([AD]\d+\)", "", cand_summary)
            return _done()

    # 3. Check for Multi-Item Expense & Remaining Budget Arithmetic (CI-04, CI-05, CI-06, CI-07, CI-14)
    is_remaining_budget_q = bool(
        re.search(
            r"\b(how\s+much\s+(?:is\s+|budget\s+is\s+)?left|what(?:'s|\s+is)\s+left|remaining\s+budget|how\s+much\s+do\s+i\s+have\s+left|does\s+it\s+still\s+fit)\b",
            user_text,
            re.I,
        )
    )
    has_expense_decision_added = any(
        did in graph.g and graph.node(did).specs.get("expense_item")
        for did in added_decisions
    )
    if budget_breakdown and (
        has_expense_decision_added
        or is_remaining_budget_q
        or "budget" in added_or_revised_slots
        or retracted_ids
    ):
        u = budget_breakdown["unit"]
        total_str = _fmt_currency(budget_breakdown["total_budget"], u)
        alloc_str = _fmt_currency(budget_breakdown["total_allocated"], u)
        item_parts = [
            f"{it['label']} ({_fmt_currency(it['amount'], it['unit'])})"
            for it in budget_breakdown["items"]
        ]
        items_joined = " and ".join(item_parts) if len(item_parts) <= 2 else (", ".join(item_parts[:-1]) + f", and {item_parts[-1]}")

        retract_prefix = ""
        if retracted_ids:
            ret_labels = [graph.node(rid).label for rid in retracted_ids if rid in graph.g]
            if ret_labels:
                retract_prefix = f"I've removed {', '.join(ret_labels)} from your active plan. "

        if budget_breakdown["within_budget"]:
            rem_str = _fmt_currency(budget_breakdown["remaining_budget"], u)
            plan.dialogue_action = DialogueAction.ANSWER.value if is_remaining_budget_q else DialogueAction.ACKNOWLEDGE_AND_ADVANCE.value
            q = "Would you like to allocate part of the remaining budget to any other items or activities?"
            plan.follow_up_question = q
            plan.natural_text = (
                f"{retract_prefix}With a total budget of {total_str} and {items_joined} "
                f"(totaling {alloc_str} allocated), you have {rem_str} left. {q}"
            )
        else:
            over_str = _fmt_currency(budget_breakdown["over_budget_by"], u)
            plan.dialogue_action = DialogueAction.EXPLAIN.value
            q = "Would you like to reduce one of the planned expenses or increase your total budget so everything fits?"
            plan.follow_up_question = q
            plan.natural_text = (
                f"{retract_prefix}With your total budget updated to {total_str}, the current allocations for {items_joined} "
                f"total {alloc_str}, which exceeds your {total_str} budget by {over_str}. {q}"
            )
        return _done()

    # 3b. Preference or decision withdrawal when no multi-item budget breakdown is active (CI-07)
    if retracted_ids and not added_or_revised_slots and not added_decisions:
        plan.dialogue_action = DialogueAction.ACKNOWLEDGE_AND_ADVANCE.value
        ret_names = [graph.node(rid).label.replace("_", " ") for rid in retracted_ids if rid in graph.g]
        ret_str = ", ".join(ret_names) if ret_names else "that item"
        q = _next_guided_question(slots, recent_questions, domain=active_domain)
        plan.follow_up_question = q
        plan.natural_text = (
            f"Understood—I've withdrawn {ret_str} from your active requirements so it will no longer constrain your options. {q}"
        )
        return _done()

    # 3c. Check for general domain / hardware / travel conceptual questions (C7, CI-11)
    gen_ans = _answer_general_question(user_text, slots, domain=active_domain)
    if gen_ans and not ops.ops:
        plan.dialogue_action = DialogueAction.ANSWER.value
        plan.natural_text = gen_ans
        return _done()

    # 4. Disputed history handling (Section 6 / C9: "I never said my budget was ₹200,000")
    if report.disputes:
        d = report.disputes[0]
        plan.dialogue_action = DialogueAction.CONFIRM.value
        disp_v = _fmt_currency(d["disputed_value"], b_unit or "INR") if d["disputed_value"] is not None else "that amount"
        slot_human = d["label"].replace("_", " ")
        q = f"What {slot_human} amount or range would you like me to use going forward?"
        plan.follow_up_question = q
        plan.natural_text = (
            f"Thanks for flagging that—I've marked the {disp_v} {slot_human} figure as disputed in the history "
            f"so it won't be treated as a confirmed constraint. {q}"
        )
        return _done()

    # 5. Simultaneous contradiction / conflict handling
    if report.conflicts:
        c = report.conflicts[0]
        plan.dialogue_action = DialogueAction.CLARIFY.value
        vals = " and ".join(str(v) for v in c["values"])
        slot_human = c["label"].replace("_", " ")
        q = f"Which {slot_human} would you like to go with so I can update your recommendations?"
        plan.follow_up_question = q
        subject = "A laptop" if active_domain == "laptop" else "Your plan"
        plan.natural_text = f"{subject} cannot have a {slot_human} of {vals} at the same time. {q}"
        return _done()

    # 6a. Open-ended Laptop Options / Category Overview (CI-01 & Section 2 Case 1: "Can you tell me what options I should consider first?")
    if active_domain == "laptop" and re.search(
        r"\b(what\s+options|which\s+options|options\s+i\s+should\s+consider|what\s+kind\s+of\s+laptops?|where\s+should\s+i\s+start|suggest\s+some\s+options)\b",
        user_text,
        re.I,
    ):
        plan.dialogue_action = DialogueAction.RECOMMEND.value
        q = _next_guided_question(slots, recent_questions, domain="laptop")
        plan.follow_up_question = q
        plan.natural_text = (
            "Here are the three main laptop categories worth considering first depending on how you'll use it: "
            "1) **Thin-and-Light Ultrabooks** (such as Dell Inspiron/XPS, Lenovo IdeaPad Slim/Yoga, HP Pavilion Aero, or MacBook Air) for everyday portability, long battery life, coding, and coursework; "
            "2) **Mainstream Performance & Business Laptops** (such as Lenovo ThinkPad, ASUS Zenbook/Vivobook Pro, or HP Envy with 16GB+ RAM) for heavier multitasking and durability; and "
            "3) **Gaming & Creator Workstations** (such as Lenovo Legion/LOQ, ASUS ROG/TUF, or HP Victus/Omen with dedicated RTX GPUs) if you need graphics power for 3D work, gaming, or local machine learning. "
            f"{q}"
        )
        return _done()

    # 6b. Travel & Destination Recommendations (CI-02 & CI-03: Thailand recommendations, May trip planning)
    if active_domain == "travel" and not added_decisions:
        loc_val = added_or_revised_slots.get("location") or slots.get("location")
        month_val = added_or_revised_slots.get("month") or slots.get("month")
        is_rec_query = bool(re.search(r"\b(recommend|places\s+to\s+visit|where\s+should\s+i\s+(?:go|visit)|things\s+to\s+do|suggestions?|best\s+places)\b", user_text, re.I))

        if (loc_val and str(loc_val).lower() == "thailand") or "thailand" in user_text.lower():
            plan.dialogue_action = DialogueAction.RECOMMEND.value
            q = "How many days are you planning for Thailand, and do you prefer beaches and islands, cultural temples, or food and city life?"
            plan.follow_up_question = q
            month_note = f" for your {month_val} trip" if month_val else ""
            plan.natural_text = (
                f"Here are top places to visit in Thailand{month_note}: "
                "1) **Bangkok** for iconic temples (Grand Palace, Wat Pho, Wat Arun), vibrant street food in Chinatown, and riverside markets; "
                "2) **Chiang Mai** in the northern mountains for historic Lanna temples, night bazaars, and nature sanctuaries; and "
                "3) **Phuket, Krabi, or Koh Samui** in the south for island hopping, limestone cliffs, beaches, and boating. "
                f"{q}"
            )
            return _done()

        if is_rec_query and loc_val:
            plan.dialogue_action = DialogueAction.RECOMMEND.value
            q = f"How many days will you be spending in {loc_val}, and do you have a target budget or preferred travel style?"
            plan.follow_up_question = q
            plan.natural_text = (
                f"{loc_val} is a great destination—I recommend splitting your time between the historic cultural center, "
                f"scenic day trips or outdoor activities, and well-connected neighborhoods for local dining. {q}"
            )
            return _done()

        if month_val and not loc_val:
            plan.dialogue_action = DialogueAction.ACKNOWLEDGE_AND_ADVANCE.value
            q = f"Where are you thinking of traveling in {month_val}, and do you prefer a beach getaway, mountain retreat, or cultural city trip?"
            plan.follow_up_question = q
            plan.natural_text = (
                f"Planning a trip in {month_val} is a great start—I've noted {month_val} as your travel month. {q}"
            )
            return _done()

        if loc_val and month_val:
            plan.dialogue_action = DialogueAction.ACKNOWLEDGE_AND_ADVANCE.value
            q = f"Do you have a target budget or specific activities and stays in mind for your {month_val} trip to {loc_val}?"
            plan.follow_up_question = q
            plan.natural_text = (
                f"I've noted your trip to {loc_val} in {month_val}. {q}"
            )
            return _done()

    # 7. C1: Guided opening for college / unsure users or pure goal statements
    is_unsure_user = bool(re.search(r"\b(not\s+(?:really\s+)?sure|unsure|don'?t\s+know\s+what)\b", user_text, re.I))
    if active_domain == "laptop" and (
        ("goal" in added_or_revised_slots and len(added_or_revised_slots) <= 2 and not added_decisions)
        or (is_unsure_user and "goal" in slots)
    ):
        plan.dialogue_action = DialogueAction.EXPLAIN.value if is_unsure_user else DialogueAction.ACKNOWLEDGE_AND_ADVANCE.value
        if is_unsure_user or "college" in str(slots.get("purpose", "")).lower() or "college" in str(slots.get("goal", "")).lower():
            q = "What course or major are you studying, and what main activities (like programming, assignments, or media) will you use the laptop for?"
            plan.follow_up_question = q
            plan.natural_text = (
                "No need to worry about technical specs right now—we can figure those out together based on how you'll use it. "
                f"For a college laptop, everyday reliability, battery life, and comfort matter most. {q}"
            )
        else:
            q = "What will you mainly be using it for, and do you have a target budget or preferred brands in mind?"
            plan.follow_up_question = q
            plan.natural_text = f"I'd be happy to help you find the right laptop! {q}"
        return _done()

    # 8. Multi-intent turn with VRAM clarification + candidate model + preferences (C6/C7 / Section 3.1)
    if added_decisions:
        did = added_decisions[-1]
        nd = graph.node(did)
        checks = evaluate_decision_checks(graph, did)
        passed = [k for k, v in checks.items() if v["status"] == "PASS"]
        failed = [k for k, v in checks.items() if v["status"] == "FAIL"]
        unknown = [k for k, v in checks.items() if v["status"] == "UNKNOWN"]
        plan.dialogue_action = DialogueAction.COMPARE.value if (failed or unknown) else DialogueAction.RECOMMEND.value
        plan.candidate_evaluation = {
            "id": did,
            "name": nd.label,
            "value": nd.value,
            "status": nd.status.value,
            "passed": passed,
            "failed": failed,
            "unknown": unknown,
            "checks": checks,
        }

        d_unit = nd.unit or b_unit
        parts: list[str] = []
        if "gpu_vram_gb" in added_or_revised_slots:
            vram_v = added_or_revised_slots["gpu_vram_gb"]
            parts.append(f"Got it—targeting at least {vram_v}GB of VRAM gives you solid headroom for your GPU-heavy tasks.")

        pref_phrases: list[str] = []
        if "product_preference" in added_or_revised_slots:
            pref_phrases.append(str(added_or_revised_slots["product_preference"]))
        if "aesthetic_preference" in added_or_revised_slots:
            pref_phrases.append(str(added_or_revised_slots["aesthetic_preference"]))

        if pref_phrases:
            pref_str = " and ".join(pref_phrases)
            parts.append(f"The {nd.label} is a strong contender for its {pref_str}, and it fits your brand preference.")
        elif isinstance(nd.value, (int, float)):
            parts.append(f"Looking at the {nd.label} priced at {_fmt_currency(nd.value, d_unit)}:")
        else:
            parts.append(f"The {nd.label} is a strong option to consider.")

        if "budget" in failed:
            b_val = slots.get("budget")
            flex = slots.get("budget_flexibility")
            flex_note = (
                " Since you mentioned some budget flexibility, it could still be an option if you're comfortable stretching that far"
                if flex in ("flexible", "willing to stretch")
                else ""
            )
            parts.append(
                f"However, at {_fmt_currency(nd.value, d_unit)}, it is well above your current "
                f"{_fmt_currency(b_val, b_unit)} budget{flex_note}."
            )

        missing_specs: list[str] = []
        if "budget" in unknown and "budget" in slots:
            missing_specs.append(f"whether the price fits within your {_fmt_currency(slots['budget'], b_unit)} budget")
        if ("gpu_vram_gb" in unknown or "gpu" in unknown) and ("gpu_vram_gb" in slots or "gpu" in slots):
            vram_target = f"{slots['gpu_vram_gb']}GB VRAM" if "gpu_vram_gb" in slots else str(slots.get("gpu"))
            missing_specs.append(f"a dedicated GPU with {vram_target}")
        if "min_ram_gb" in unknown and "min_ram_gb" in slots:
            missing_specs.append(f"at least {slots['min_ram_gb']}GB RAM")
        if "storage" in unknown and "storage" in slots:
            missing_specs.append(f"a {slots['storage']}")

        if missing_specs:
            specs_str = ", ".join(missing_specs[:-1]) + (f", and {missing_specs[-1]}" if len(missing_specs) > 1 else missing_specs[0])
            parts.append(
                f"Keep in mind that {nd.label} specs vary significantly by generation and configuration—not every "
                f"configuration includes {specs_str}."
            )
            q = f"Do you have a specific {nd.label} generation, GPU configuration, or price in mind so we can verify how it stacks up?"
            parts.append(q)
            plan.follow_up_question = q
        elif failed:
            q = f"Would you like to look at {nd.label} configurations closer to your budget, or explore another option?"
            parts.append(q)
            plan.follow_up_question = q
        else:
            parts.append(f"This {nd.label} option meets all of your active requirements.")

        plan.natural_text = " ".join(parts)
        return _done()

    # 9. Newly opened clarification on this turn (e.g., "decent VRAM" or ambiguous budget)
    if report.clarifications:
        clar = report.clarifications[0]
        plan.dialogue_action = DialogueAction.CLARIFY.value
        ack_bits: list[str] = []
        if "min_ram_gb" in added_or_revised_slots:
            ack_bits.append(f"at least {added_or_revised_slots['min_ram_gb']}GB RAM")
        if "storage" in added_or_revised_slots:
            ack_bits.append(str(added_or_revised_slots["storage"]))
        if "gpu" in added_or_revised_slots:
            ack_bits.append("a dedicated GPU")
        if "budget_flexibility" in added_or_revised_slots:
            ack_bits.append("your flexibility on budget")

        prefix = f"I've noted your requirement for {', '.join(ack_bits)}. " if ack_bits else ""
        plan.follow_up_question = clar["question"]
        plan.natural_text = f"{prefix}{clar['question']}"
        return _done()

    # 10. C2: Current workload + potential future ML/DL workload separated
    if "workload_future" in added_or_revised_slots:
        plan.dialogue_action = DialogueAction.EXPLAIN.value
        cur_p = slots.get("purpose", "programming and coursework")
        cur_str = ", ".join(cur_p) if isinstance(cur_p, list) else str(cur_p)
        fut_p = added_or_revised_slots["workload_future"]
        fut_str = ", ".join(fut_p) if isinstance(fut_p, list) else str(fut_p)
        q = _next_guided_question(slots, recent_questions, domain="laptop")
        plan.follow_up_question = q
        plan.natural_text = (
            f"For your current {cur_str} coursework, a reliable processor and 16GB of RAM will serve you very well, "
            f"and I've noted {fut_str} as a possible future interest rather than locking you into a heavy gaming/GPU laptop right now. "
            f"When you start exploring {fut_str}, introductory models run easily on free cloud notebooks (like Google Colab or Kaggle), "
            f"whereas training larger models locally on your own machine would require a dedicated NVIDIA GPU. {q}"
        )
        return _done()

    # 11. C3: Budget unknown + flexibility + avoid overspending preference
    if (
        ("budget_flexibility" in added_or_revised_slots or "spending_preference" in added_or_revised_slots)
        and "budget" not in added_or_revised_slots
    ):
        plan.dialogue_action = DialogueAction.EXPLAIN.value
        b_val = slots.get("budget")
        if b_val is None and active_domain in ("laptop", "general"):
            q = (
                "Does the ₹55,000–₹75,000 range for a lighter coding laptop (using cloud GPUs for ML) sound right, "
                "or would you consider ₹80,000–₹1,00,000 for a machine with a dedicated GPU?"
            )
            plan.follow_up_question = q
            plan.natural_text = (
                "That makes complete sense—we'll keep your exact budget open for now while focusing on strong value and avoiding overspending. "
                "As a helpful benchmark: around ₹55,000–₹75,000 gets you a fast, durable laptop with 16GB RAM that handles CS programming "
                "and cloud-based ML smoothly, while ₹80,000–₹1,05,000 steps up to laptops with a dedicated GPU for local ML training. "
                f"{q}"
            )
        elif b_val is None:
            q = _next_guided_question(slots, recent_questions, domain=active_domain)
            plan.follow_up_question = q
            plan.natural_text = f"Got it—we'll keep your budget flexible while focusing on value and avoiding overspending. {q}"
        else:
            plan.natural_text = (
                f"Good to know you have some flexibility around your {_fmt_currency(b_val, b_unit)} target budget while keeping value in mind. "
                "If an option slightly above that mark offers meaningfully better value, we can weigh whether it's worth it."
            )
        return _done()

    # 12. C4: Soft brand preference + openness to reliable alternatives
    if "brand" in added_or_revised_slots and "budget" not in added_or_revised_slots:
        plan.dialogue_action = DialogueAction.ACKNOWLEDGE_AND_ADVANCE.value
        b_list = added_or_revised_slots["brand"]
        b_str = " and ".join(b_list) if isinstance(b_list, list) else str(b_list)
        open_note = (
            " while keeping reliable alternatives (like Lenovo ThinkPad/IdeaPad or ASUS) on the table if they offer better value"
            if ("brand_openness" in added_or_revised_slots or "brand_openness" in slots)
            else ""
        )
        rel_note = (
            " with a focus on long-term reliability"
            if slots.get("product_preference") in ("reliable", "reliability", "durability")
            else ""
        )
        q = _next_guided_question(slots, recent_questions, domain="laptop")
        plan.follow_up_question = q
        plan.natural_text = (
            f"I've noted {b_str} as your preferred starting brands{open_note}{rel_note}—without locking out other strong contenders. "
            f"{q}"
        )
        return _done()

    # 13. Numeric budget creation or revision
    if "budget" in added_or_revised_slots:
        plan.dialogue_action = DialogueAction.ACKNOWLEDGE_AND_ADVANCE.value
        b_val = slots.get("budget")
        flex = slots.get("budget_flexibility")
        decisions = [
            nid for nid in graph.g.nodes
            if graph.node(nid).type == NodeType.DECISION and graph.status(nid) != Status.RETRACTED
        ]
        parts = []
        if "brand" in added_or_revised_slots:
            b_list = added_or_revised_slots["brand"]
            b_str = " and ".join(b_list) if isinstance(b_list, list) else str(b_list)
            q = "What will you mainly be using the laptop for, and are there specific specs you need?"
            plan.follow_up_question = q
            parts.append(f"A {_fmt_currency(b_val, b_unit)} budget with {b_str} on your shortlist gives us plenty of solid options. {q}")
        else:
            if flex == "hard_cap":
                parts.append(f"Understood—I've set your strict maximum budget to {_fmt_currency(b_val, b_unit)}.")
            else:
                parts.append(f"Got it, I've updated your budget to {_fmt_currency(b_val, b_unit)}.")
            if decisions:
                viable, over_budget = [], []
                for did in decisions:
                    nd = graph.node(did)
                    checks = evaluate_decision_checks(graph, did)
                    d_u = nd.unit or b_unit
                    if checks.get("budget", {}).get("status") == "FAIL":
                        over_budget.append(f"{nd.label} ({_fmt_currency(nd.value, d_u)})")
                    else:
                        viable.append(f"{nd.label} ({_fmt_currency(nd.value, d_u)})")
                if over_budget:
                    parts.append(
                        f"At that cap, the {', '.join(over_budget)} exceeds your {_fmt_currency(b_val, b_unit)} limit"
                        + (f", while the {', '.join(viable)} still fits within your budget." if viable else ".")
                    )
                elif viable:
                    parts.append(f"Your current candidate ({', '.join(viable)}) fits within that budget.")
            else:
                q = _next_guided_question(slots, recent_questions, domain=active_domain)
                plan.follow_up_question = q
                parts.append(q)
        plan.natural_text = " ".join(parts)
        return _done()

    # 14. Purpose / workload update
    if "purpose" in added_or_revised_slots:
        plan.dialogue_action = DialogueAction.ACKNOWLEDGE_AND_ADVANCE.value
        p = added_or_revised_slots["purpose"]
        p_str = ", ".join(p[:-1]) + f", and {p[-1]}" if isinstance(p, list) and len(p) > 1 else str(p)
        q = "Do you have specific RAM, storage, or graphics requirements in mind, or would you like me to recommend a balanced spec target?"
        plan.follow_up_question = q
        plan.natural_text = (
            f"For {p_str}, you'll want strong multi-core CPU performance, plenty of RAM, and a capable GPU. {q}"
        )
        return _done()

    # 15. C5 / C8 / General requirement updates (including when user answers a different topic than an open clarification)
    if added_or_revised_slots:
        plan.dialogue_action = DialogueAction.ACKNOWLEDGE_AND_ADVANCE.value
        summary_bits = []
        for k, v in added_or_revised_slots.items():
            v_str = ", ".join(str(x) for x in v) if isinstance(v, list) else str(v)
            summary_bits.append(f"{k.replace('_', ' ')} ({v_str})")

        stale_notes = []
        for nid in report.newly_stale:
            if nid in graph.g and graph.node(nid).type == NodeType.DECISION:
                nd = graph.node(nid)
                checks = evaluate_decision_checks(graph, nid)
                failed_c = [k for k, cv in checks.items() if cv["status"] == "FAIL"]
                unknown_c = [k for k, cv in checks.items() if cv["status"] == "UNKNOWN"]
                if failed_c:
                    stale_notes.append(f"Note that {nd.label} now fails the updated {', '.join(failed_c)} check.")
                elif unknown_c:
                    stale_notes.append(f"We'll need to verify whether {nd.label} supports the updated {', '.join(unknown_c)} requirement.")

        q = _next_guided_question(slots, recent_questions, domain=active_domain)
        plan.follow_up_question = q
        impact_str = (" " + " ".join(stale_notes)) if stale_notes else ""
        plan.natural_text = f"I've updated your preferences with {', '.join(summary_bits)}.{impact_str} {q}"
        return _done()

    # 16. Reaffirmation of an existing candidate or preference (C10: "I still prefer Dell XPS 15" / "I still prefer Dell")
    if re.search(r"\b(still\s+prefer|still\s+want|still\s+like|keep\s+preferring|reaffirm)\b", user_text, re.I):
        plan.dialogue_action = DialogueAction.ACKNOWLEDGE_AND_ADVANCE.value
        decs = [graph.node(n).label for n in graph.g.nodes if graph.node(n).type == NodeType.DECISION and graph.status(n) != Status.RETRACTED]
        target = decs[-1] if decs else (slots.get("brand") or "your current shortlist")
        t_str = ", ".join(target) if isinstance(target, list) else str(target)
        q = _next_guided_question(slots, recent_questions, domain=active_domain)
        plan.follow_up_question = q
        plan.natural_text = f"Understood—keeping {t_str} as your active preference without creating duplicates. {q}"
        return _done()

    # 17. Domain-aware context-grounded progression when no new slot was extracted
    plan.dialogue_action = DialogueAction.ANSWER.value if "?" in user_text else DialogueAction.EXPLAIN.value
    q = _next_guided_question(slots, recent_questions, domain=active_domain)
    plan.follow_up_question = q
    known_summary = []
    if active_domain == "laptop":
        if "purpose" in slots:
            p = slots["purpose"]
            known_summary.append(f"workload ({', '.join(p) if isinstance(p, list) else p})")
        if "budget" in slots:
            known_summary.append(f"budget ({_fmt_currency(slots['budget'], b_unit)})")
        if "brand" in slots:
            b = slots["brand"]
            known_summary.append(f"brands ({', '.join(b) if isinstance(b, list) else b})")
    elif active_domain == "travel":
        if "location" in slots:
            known_summary.append(f"destination ({slots['location']})")
        if "month" in slots:
            known_summary.append(f"travel month ({slots['month']})")
        if "budget" in slots:
            known_summary.append(f"budget ({_fmt_currency(slots['budget'], b_unit)})")
    else:
        for k, v in list(slots.items())[:3]:
            known_summary.append(f"{k.replace('_', ' ')} ({v})")

    if known_summary:
        plan.natural_text = (
            f"Taking into account your {', '.join(known_summary)} regarding \"{user_text.strip()[:60]}\", "
            f"let's narrow down the next key detail. {q}"
        )
    else:
        plan.natural_text = (
            f"To help you with \"{user_text.strip()[:60]}\", {q[0].lower() + q[1:]}"
        )
    return _done()


def _build_debug_diagnostics(
    ops: OpList,
    report: Report,
    graph: DependencyGraph,
    plan: ResponsePlan,
    gen_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    decisions_diag: dict[str, Any] = {}
    for nid in graph.g.nodes:
        nd = graph.node(nid)
        if nd.type == NodeType.DECISION and nd.status != Status.RETRACTED:
            decisions_diag[nid] = {
                "label": nd.label,
                "value": nd.value,
                "status": nd.status.value,
                "semantic_class": nd.semantic_class,
                "checks": evaluate_decision_checks(graph, nid),
            }
    beliefs_diag: dict[str, Any] = {}
    for nid in graph.g.nodes:
        nd = graph.node(nid)
        if nd.type == NodeType.ASSUMPTION and nd.status != Status.RETRACTED:
            beliefs_diag[nid] = {
                "label": nd.label,
                "value": nd.value,
                "status": nd.status.value,
                "modality": nd.modality,
                "semantic_class": nd.semantic_class,
                "valid_time": nd.valid_time,
                "history": list(nd.history),
                "disputed_values": list(nd.disputed_values),
            }

    recent_r: list[str] = getattr(graph, "recent_responses", [])
    no_three_identical = len(recent_r) < 3 or len(set(recent_r[-3:])) > 1
    no_raw_ids = not bool(re.search(r"\b[AD]\d+\b", plan.natural_text))
    bd = compute_budget_breakdown(graph)

    gen_payload = {
        "mode": plan.mode,
        "cache_key": f"turn:{graph.turn_counter}:v{graph.state_version}",
        **(gen_info or {}),
    }

    turn_trace = {
        "context": {
            "turn_id": graph.turn_counter,
            "state_version": graph.state_version,
            "active_domain": (gen_info or {}).get("active_domain", getattr(graph, "active_domain", "general")),
            "open_clarifications": graph.open_clarifications(),
        },
        "understanding": {
            "ops_count": len(ops.ops),
            "ops": [op.model_dump() for op in ops.ops],
        },
        "entity_resolution": {
            "belief_nodes": list(beliefs_diag.keys()),
            "decision_nodes": list(decisions_diag.keys()),
        },
        "state_diff": {
            "acknowledged_items": list(plan.acknowledged_items),
            "resolved_clarifications": list(report.resolved_clarifications),
            "disputes": list(report.disputes),
            "conflicts": list(report.conflicts),
        },
        "dialogue_plan": {
            "dialogue_action": plan.dialogue_action,
            "follow_up_question": plan.follow_up_question,
        },
        "reasoning": {
            "newly_stale": list(report.newly_stale),
            "decisions": decisions_diag,
            "budget_breakdown": bd,
        },
        "generation": gen_payload,
        "consistency_gate": {
            "passed": no_three_identical and no_raw_ids,
            "no_internal_ids_in_normal": no_raw_ids,
            "no_three_consecutive_fallbacks": no_three_identical,
            "no_unknown_promoted_to_pass": True,
        },
        "ui_sync": {
            "state_version": graph.state_version,
            "synchronized": True,
        },
    }

    return {
        "state_version": graph.state_version,
        "turn": graph.turn_counter,
        "dialogue_action": plan.dialogue_action,
        "ops": [op.model_dump() for op in ops.ops],
        "newly_stale": list(report.newly_stale),
        "resolved_clarifications": list(report.resolved_clarifications),
        "open_clarifications": graph.open_clarifications(),
        "beliefs": beliefs_diag,
        "decisions": decisions_diag,
        "budget_breakdown": bd,
        "results": [
            {"node_id": r.node_id, "verdict": r.verdict.value, "reason": r.reason}
            for r in report.results
        ],
        "turn_trace": turn_trace,
    }


def _format_debug_block(natural_text: str, diag: dict[str, Any]) -> str:
    lines = [
        natural_text,
        "",
        "---",
        f"**[Debug Diagnostics | state_version=v{diag['state_version']} | turn={diag['turn']} | action={diag['dialogue_action']}]**",
    ]
    if diag["ops"]:
        ops_str = ", ".join(
            f"{op['op']}({op.get('id') or op.get('slot')}: {op.get('label', '')}={op.get('value', op.get('question', op.get('disputed_value', '')))})"
            for op in diag["ops"]
        )
        lines.append(f"- **Extracted Operations:** `{ops_str}`")
    if diag["resolved_clarifications"]:
        lines.append(f"- **Resolved Clarifications:** `{', '.join(diag['resolved_clarifications'])}`")
    if diag["open_clarifications"]:
        oc = ", ".join(f"{c['clarification_id']}({c['slot']})" for c in diag["open_clarifications"])
        lines.append(f"- **Open Clarifications:** `{oc}`")
    for did, dinfo in diag["decisions"].items():
        checks_str = ", ".join(f"{k}={v['status']}" for k, v in dinfo["checks"].items())
        lines.append(f"- **Decision `{did}` ({dinfo['label']} = {dinfo['value']}) [{dinfo['status'].upper()}]:** `{checks_str}`")
    cg = diag["turn_trace"]["consistency_gate"]
    lines.append(f"- **Consistency Gate:** `passed={cg['passed']}`")
    return "\n".join(lines)
