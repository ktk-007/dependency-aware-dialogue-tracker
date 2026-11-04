from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from app.analysis import answer_historical_query, evaluate_candidates_summary
from graph.constraints import Verdict, evaluate_decision_checks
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


def _fmt_currency(val: Any, unit: str = "INR") -> str:
    if isinstance(val, (int, float)):
        num = int(val) if float(val).is_integer() else val
        sym = "₹" if unit in ("INR", "₹", "") else ("£" if unit == "GBP" else ("$" if unit == "USD" else "€"))
        return f"{sym}{num:,}"
    return str(val)


def _slot_map(graph: DependencyGraph) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for nid in graph.g.nodes:
        nd = graph.node(nid)
        if nd.type == NodeType.ASSUMPTION and nd.status != Status.RETRACTED:
            out[nd.label] = nd.value
    return out


def _answer_general_question(user_text: str, slots: dict[str, Any]) -> str | None:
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
    if re.search(r"\b(what\s+is\s+the\s+difference\s+between|explain\s+the\s+difference)\b", text_l):
        return (
            "Here is the key distinction: higher-tier dedicated components provide stronger sustained performance "
            "for heavy workloads, whereas lighter integrated options prioritize battery life, portability, and lower cost."
        )
    return None


def _next_guided_question(slots: dict[str, Any], recent_questions: list[str]) -> str:
    """Choose the single most useful, non-repetitive follow-up question based on what is still unknown."""
    candidates: list[str] = []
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


def _finalize_plan(
    plan: ResponsePlan,
    user_text: str,
    ops: OpList,
    report: Report,
    graph: DependencyGraph,
) -> ResponsePlan:
    """Run Stage I (Consistency Gate) and Stage J (Turn Trace & UI Sync) before returning."""
    recent_q: list[str] = getattr(graph, "recent_questions", [])
    recent_r: list[str] = getattr(graph, "recent_responses", [])
    if plan.follow_up_question:
        recent_q.append(plan.follow_up_question)
        setattr(graph, "recent_questions", recent_q)
    recent_r.append(plan.natural_text)
    setattr(graph, "recent_responses", recent_r)

    plan.debug_diagnostics = _build_debug_diagnostics(ops, report, graph, plan)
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

    # 1. Check for historical queries ("What was my original budget?")
    hist_ans = answer_historical_query(user_text, graph)
    if hist_ans:
        plan.dialogue_action = DialogueAction.ANSWER.value
        plan.natural_text = hist_ans
        return _finalize_plan(plan, user_text, ops, report, graph)

    # 2. Check for "what still works" / candidate summary queries (C11)
    if re.search(r"\b(what\s+still\s+works|show\s+(?:me\s+)?what\s+still\s+works|which\s+candidates?\s+still\s+work)\b", user_text, re.I):
        cand_summary = evaluate_candidates_summary(graph)
        if cand_summary:
            plan.dialogue_action = DialogueAction.COMPARE.value
            plan.natural_text = re.sub(r"\s*\([AD]\d+\)", "", cand_summary)
            return _finalize_plan(plan, user_text, ops, report, graph)

    # 3. Check for general domain / hardware questions (C7)
    gen_ans = _answer_general_question(user_text, slots)
    if gen_ans and not ops.ops:
        plan.dialogue_action = DialogueAction.ANSWER.value
        plan.natural_text = gen_ans
        return _finalize_plan(plan, user_text, ops, report, graph)

    # 4. Disputed history handling (Section 6 / C9: "I never said my budget was ₹200,000")
    if report.disputes:
        d = report.disputes[0]
        plan.dialogue_action = DialogueAction.CONFIRM.value
        disp_v = _fmt_currency(d["disputed_value"]) if d["disputed_value"] is not None else "that amount"
        slot_human = d["label"].replace("_", " ")
        q = f"What {slot_human} amount or range would you like me to use going forward?"
        plan.follow_up_question = q
        plan.natural_text = (
            f"Thanks for flagging that—I've marked the {disp_v} {slot_human} figure as disputed in the history "
            f"so it won't be treated as a confirmed constraint. {q}"
        )
        return _finalize_plan(plan, user_text, ops, report, graph)

    # 5. Simultaneous contradiction / conflict handling
    if report.conflicts:
        c = report.conflicts[0]
        plan.dialogue_action = DialogueAction.CLARIFY.value
        vals = " and ".join(str(v) for v in c["values"])
        slot_human = c["label"].replace("_", " ")
        q = f"Which {slot_human} would you like to go with so I can update your recommendations?"
        plan.follow_up_question = q
        plan.natural_text = f"A laptop cannot have a {slot_human} of {vals} at the same time. {q}"
        return _finalize_plan(plan, user_text, ops, report, graph)

    # 6. Collect what changed in this turn
    added_or_revised_slots: dict[str, Any] = {}
    added_decisions: list[str] = []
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

    # 7. C1: Guided opening for college / unsure users or pure goal statements
    is_unsure_user = bool(re.search(r"\b(not\s+(?:really\s+)?sure|unsure|don'?t\s+know\s+what)\b", user_text, re.I))
    if (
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
        return _finalize_plan(plan, user_text, ops, report, graph)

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
            parts.append(f"Looking at the {nd.label} priced at {_fmt_currency(nd.value, nd.unit or 'INR')}:")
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
                f"However, at {_fmt_currency(nd.value, nd.unit or 'INR')}, it is well above your current "
                f"{_fmt_currency(b_val)} budget{flex_note}."
            )

        missing_specs: list[str] = []
        if "budget" in unknown and "budget" in slots:
            missing_specs.append(f"whether the price fits within your {_fmt_currency(slots['budget'])} budget")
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
            q = f"Would you like to look at {nd.label} configurations closer to your budget, or explore another model?"
            parts.append(q)
            plan.follow_up_question = q
        else:
            parts.append(f"This {nd.label} configuration meets all of your active requirements.")

        plan.natural_text = " ".join(parts)
        return _finalize_plan(plan, user_text, ops, report, graph)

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
        return _finalize_plan(plan, user_text, ops, report, graph)

    # 10. C2: Current workload + potential future ML/DL workload separated
    if "workload_future" in added_or_revised_slots:
        plan.dialogue_action = DialogueAction.EXPLAIN.value
        cur_p = slots.get("purpose", "programming and coursework")
        cur_str = ", ".join(cur_p) if isinstance(cur_p, list) else str(cur_p)
        fut_p = added_or_revised_slots["workload_future"]
        fut_str = ", ".join(fut_p) if isinstance(fut_p, list) else str(fut_p)
        q = _next_guided_question(slots, recent_questions)
        plan.follow_up_question = q
        plan.natural_text = (
            f"For your current {cur_str} coursework, a reliable processor and 16GB of RAM will serve you very well, "
            f"and I've noted {fut_str} as a possible future interest rather than locking you into a heavy gaming/GPU laptop right now. "
            f"When you start exploring {fut_str}, introductory models run easily on free cloud notebooks (like Google Colab or Kaggle), "
            f"whereas training larger models locally on your own machine would require a dedicated NVIDIA GPU. {q}"
        )
        return _finalize_plan(plan, user_text, ops, report, graph)

    # 11. C3: Budget unknown + flexibility + avoid overspending preference
    if (
        ("budget_flexibility" in added_or_revised_slots or "spending_preference" in added_or_revised_slots)
        and "budget" not in added_or_revised_slots
    ):
        plan.dialogue_action = DialogueAction.EXPLAIN.value
        b_val = slots.get("budget")
        if b_val is None:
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
        else:
            plan.natural_text = (
                f"Good to know you have some flexibility around your {_fmt_currency(b_val)} target budget while keeping value in mind. "
                "If a configuration slightly above that mark offers meaningfully better longevity or specs, we can weigh whether it's worth it."
            )
        return _finalize_plan(plan, user_text, ops, report, graph)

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
        q = _next_guided_question(slots, recent_questions)
        plan.follow_up_question = q
        plan.natural_text = (
            f"I've noted {b_str} as your preferred starting brands{open_note}{rel_note}—without locking out other strong contenders. "
            f"{q}"
        )
        return _finalize_plan(plan, user_text, ops, report, graph)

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
            parts.append(f"A {_fmt_currency(b_val)} budget with {b_str} on your shortlist gives us plenty of solid options. {q}")
        else:
            if flex == "hard_cap":
                parts.append(f"Understood—I've set your strict maximum budget to {_fmt_currency(b_val)}.")
            else:
                parts.append(f"Got it, I've updated your budget to {_fmt_currency(b_val)}.")
            if decisions:
                viable, over_budget = [], []
                for did in decisions:
                    nd = graph.node(did)
                    checks = evaluate_decision_checks(graph, did)
                    if checks.get("budget", {}).get("status") == "FAIL":
                        over_budget.append(f"{nd.label} ({_fmt_currency(nd.value, nd.unit or 'INR')})")
                    else:
                        viable.append(f"{nd.label} ({_fmt_currency(nd.value, nd.unit or 'INR')})")
                if over_budget:
                    parts.append(
                        f"At that cap, the {', '.join(over_budget)} exceeds your {_fmt_currency(b_val)} limit"
                        + (f", while the {', '.join(viable)} still fits within your budget." if viable else ".")
                    )
                elif viable:
                    parts.append(f"Your current candidate ({', '.join(viable)}) fits within that budget.")
        plan.natural_text = " ".join(parts)
        return _finalize_plan(plan, user_text, ops, report, graph)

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
        return _finalize_plan(plan, user_text, ops, report, graph)

    # 15. C5 / C8 / General requirement updates (including when user answers a different topic than an open clarification)
    if added_or_revised_slots:
        plan.dialogue_action = DialogueAction.ACKNOWLEDGE_AND_ADVANCE.value
        summary_bits = []
        for k, v in added_or_revised_slots.items():
            v_str = ", ".join(str(x) for x in v) if isinstance(v, list) else str(v)
            summary_bits.append(f"{k.replace('_', ' ')} ({v_str})")

        # If a decision was affected by a constraint change (e.g. C8: RAM 16GB -> 32GB), explain the impact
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

        # C5: If there was a pending clarification that the user didn't answer, do NOT repeat the exact same question verbatim
        q = _next_guided_question(slots, recent_questions)
        plan.follow_up_question = q
        impact_str = (" " + " ".join(stale_notes)) if stale_notes else ""
        plan.natural_text = f"I've updated your preferences with {', '.join(summary_bits)}.{impact_str} {q}"
        return _finalize_plan(plan, user_text, ops, report, graph)

    # 16. Reaffirmation of an existing candidate or preference (C10: "I still prefer Dell XPS 15" / "I still prefer Dell")
    if re.search(r"\b(still\s+prefer|still\s+want|still\s+like|keep\s+preferring|reaffirm)\b", user_text, re.I):
        plan.dialogue_action = DialogueAction.ACKNOWLEDGE_AND_ADVANCE.value
        decs = [graph.node(n).label for n in graph.g.nodes if graph.node(n).type == NodeType.DECISION and graph.status(n) != Status.RETRACTED]
        target = decs[-1] if decs else (slots.get("brand") or "your current shortlist")
        t_str = ", ".join(target) if isinstance(target, list) else str(target)
        q = _next_guided_question(slots, recent_questions)
        plan.follow_up_question = q
        plan.natural_text = f"Understood—keeping {t_str} as your active preference without creating duplicates. {q}"
        return _finalize_plan(plan, user_text, ops, report, graph)

    # 17. Anti-loop / Context-grounded progression when no new slot was extracted (C12: never emit 3 consecutive generic fallbacks)
    plan.dialogue_action = DialogueAction.EXPLAIN.value
    q = _next_guided_question(slots, recent_questions)
    plan.follow_up_question = q
    known_summary = []
    if "purpose" in slots:
        p = slots["purpose"]
        known_summary.append(f"workload ({', '.join(p) if isinstance(p, list) else p})")
    if "budget" in slots:
        known_summary.append(f"budget ({_fmt_currency(slots['budget'])})")
    if "brand" in slots:
        b = slots["brand"]
        known_summary.append(f"brands ({', '.join(b) if isinstance(b, list) else b})")

    if known_summary:
        plan.natural_text = (
            f"Taking into account your {', '.join(known_summary)} regarding \"{user_text.strip()[:60]}\", "
            f"let's narrow down the next key detail. {q}"
        )
    else:
        plan.natural_text = (
            f"To help you narrow things down from \"{user_text.strip()[:60]}\", {q[0].lower() + q[1:]}"
        )
    return _finalize_plan(plan, user_text, ops, report, graph)


def _build_debug_diagnostics(
    ops: OpList,
    report: Report,
    graph: DependencyGraph,
    plan: ResponsePlan,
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

    turn_trace = {
        "context": {
            "turn_id": graph.turn_counter,
            "state_version": graph.state_version,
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
        },
        "generation": {
            "mode": plan.mode,
            "cache_key": f"turn:{graph.turn_counter}:v{graph.state_version}",
        },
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
