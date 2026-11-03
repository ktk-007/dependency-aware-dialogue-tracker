"""Stateful multi-turn evaluation of DARC against baselines and ablations.

Evaluates:
  Part 1: Pairwise & dialogue-level contradiction detection on held-out human benchmarks
          (DECODE Test + CI-ToD Test).
  Part 2: Multi-turn dependency & decision-impact evaluation across 4 domains
          (Trip Planning, Event Planning, Software Project, Shopping / Laptop Purchase),
          reporting:
            - Stale / Affected-Decision Precision, Recall, F1
            - Final Decision Validity Accuracy
            - DADC (Dependency-Aware Decision Consistency, Blueprint §11.3)
            - False Contradiction Rate on Legitimate Revisions (Hypothesis H2)
            - Active State Accuracy
"""
from __future__ import annotations

import io
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

sys.path.insert(0, str(Path(__file__).parent.parent))

import networkx as nx
from sklearn.metrics import precision_recall_fscore_support

from baselines.b1_flat import FlatSlotTracker
from graph.constraints import AllowedValues, BudgetTotal, Exclusive, MinValue, Verdict
from graph.engine import DependencyGraph, NodeType, Status
from graph.neural_verifier import get_neural_verifier
from graph.schema import OpList, parse_ops
from graph.tracker import Tracker


@dataclass
class SystemMetrics:
    system: str
    stale_precision: float
    stale_recall: float
    stale_f1: float
    decision_validity_acc: float
    dadc_score: float
    revision_fp_rate: float
    state_accuracy: float
    avg_latency_ms: float
    n_dialogues: int
    n_turns: int


# ── Held-out multi-turn evaluation dialogues covering Blueprint §10.4 phenomena ──

HOTEL_OPEN = [
    "October", "November", "December", "January", "February",
    "March", "April", "May", "June",
]
HIKE_SEASON = ["October", "November", "December", "January", "February", "March"]


def build_benchmark_dialogues() -> list[dict]:
    """Held-out multi-turn dialogues across 4 domains with gold ops, affected decisions,
    and expected final decision validity statuses."""
    dialogues = [
        # 1. DARC Blueprint Laptop Scenario (Shopping / Hardware)
        {
            "id": "laptop_blueprint_01",
            "domain": "shopping",
            "turns": [
                {
                    "user": "My maximum budget is ₹50,000.",
                    "ops": [{"op": "ADD_ASSUMPTION", "id": "A1", "label": "budget", "value": 50000}],
                    "is_revision": False,
                    "gold_affected": [],
                    "gold_status": {},
                },
                {
                    "user": "I need a laptop for machine learning.",
                    "ops": [{"op": "ADD_ASSUMPTION", "id": "A2", "label": "purpose", "value": "machine_learning"}],
                    "is_revision": False,
                    "gold_affected": [],
                    "gold_status": {},
                },
                {
                    "user": "It must have at least 16GB RAM.",
                    "ops": [{"op": "ADD_ASSUMPTION", "id": "A3", "label": "min_ram_gb", "value": 16}],
                    "is_revision": False,
                    "gold_affected": [],
                    "gold_status": {},
                },
                {
                    "user": "I prefer something lightweight.",
                    "ops": [{"op": "ADD_ASSUMPTION", "id": "A4", "label": "preference", "value": "lightweight"}],
                    "is_revision": False,
                    "gold_affected": [],
                    "gold_status": {},
                },
                {
                    "user": "Recommend a laptop costing ₹75,000.",
                    "ops": [{
                        "op": "ADD_DECISION", "id": "D1", "label": "laptop recommendation", "value": 75000,
                        "depends_on": ["A1", "A2", "A3", "A4"],
                        "constraints": [{"type": "budget_total", "budget_id": "A1"}],
                    }],
                    "is_revision": False,
                    "gold_affected": ["D1"],
                    "gold_status": {"D1": "violated"},
                },
                {
                    "user": "Actually, I can increase my budget to ₹80,000.",
                    "ops": [{"op": "REVISE", "id": "A1", "value": 80000}],
                    "is_revision": True,
                    "gold_affected": ["D1"],
                    "gold_status": {"D1": "active"},
                },
                {
                    "user": "Choose this 8GB RAM model.",
                    "ops": [{
                        "op": "ADD_DECISION", "id": "D2", "label": "8GB laptop model", "value": 8,
                        "depends_on": ["A3", "A1"],
                        "constraints": [{"type": "min_value", "source_id": "A3"}],
                    }],
                    "is_revision": False,
                    "gold_affected": ["D2"],
                    "gold_status": {"D1": "active", "D2": "violated"},
                },
            ],
        },
        # 2. Trip Planning Scenario (with budget revision + helicopter + month revision)
        {
            "id": "trip_planning_01",
            "domain": "trip_planning",
            "turns": [
                {
                    "user": "Our budget is 50k and we're going in December.",
                    "ops": [
                        {"op": "ADD_ASSUMPTION", "id": "A1", "label": "budget", "value": 50000},
                        {"op": "ADD_ASSUMPTION", "id": "A2", "label": "month", "value": "December"},
                    ],
                    "is_revision": False,
                    "gold_affected": [],
                    "gold_status": {},
                },
                {
                    "user": "Book the beach hotel, it's 12k.",
                    "ops": [{
                        "op": "ADD_DECISION", "id": "D1", "label": "hotel", "value": 12000,
                        "depends_on": ["A1", "A2"],
                        "constraints": [
                            {"type": "budget_total", "budget_id": "A1"},
                            {"type": "allowed_values", "source_id": "A2", "allowed": HOTEL_OPEN},
                        ],
                    }],
                    "is_revision": False,
                    "gold_affected": [],
                    "gold_status": {"D1": "active"},
                },
                {
                    "user": "Take the 18k flight.",
                    "ops": [{
                        "op": "ADD_DECISION", "id": "D2", "label": "flight", "value": 18000,
                        "depends_on": ["A1"],
                        "constraints": [{"type": "budget_total", "budget_id": "A1"}],
                    }],
                    "is_revision": False,
                    "gold_affected": [],
                    "gold_status": {"D1": "active", "D2": "active"},
                },
                {
                    "user": "Let's plan a hiking day.",
                    "ops": [{
                        "op": "ADD_DECISION", "id": "D3", "label": "hiking day", "value": "day 2",
                        "depends_on": ["A2"],
                        "constraints": [{"type": "allowed_values", "source_id": "A2", "allowed": HIKE_SEASON}],
                    }],
                    "is_revision": False,
                    "gold_affected": [],
                    "gold_status": {"D1": "active", "D2": "active", "D3": "active"},
                },
                {
                    "user": "Actually our budget is only 30k.",
                    "ops": [{"op": "REVISE", "id": "A1", "value": 30000}],
                    "is_revision": True,
                    "gold_affected": ["D1", "D2"],
                    "gold_status": {"D1": "active", "D2": "active", "D3": "active"},
                },
                {
                    "user": "Also add a helicopter tour for 25k.",
                    "ops": [{
                        "op": "ADD_DECISION", "id": "D4", "label": "helicopter tour", "value": 25000,
                        "depends_on": ["A1"],
                        "constraints": [{"type": "budget_total", "budget_id": "A1"}],
                    }],
                    "is_revision": False,
                    "gold_affected": ["D4"],
                    "gold_status": {"D1": "active", "D2": "active", "D3": "active", "D4": "violated"},
                },
                {
                    "user": "Never mind the helicopter, and let's go in May instead.",
                    "ops": [
                        {"op": "RETRACT", "id": "D4"},
                        {"op": "REVISE", "id": "A2", "value": "May"},
                    ],
                    "is_revision": True,
                    "gold_affected": ["D1", "D3"],
                    "gold_status": {"D1": "active", "D2": "active", "D3": "violated", "D4": "retracted"},
                },
            ],
        },
        # 3. Trip Planning — Severe Budget Cut Invalidating Both Hotel & Flight
        {
            "id": "trip_planning_02",
            "domain": "trip_planning",
            "turns": [
                {
                    "user": "We have a budget of 60k and are travelling in January.",
                    "ops": [
                        {"op": "ADD_ASSUMPTION", "id": "A1", "label": "budget", "value": 60000},
                        {"op": "ADD_ASSUMPTION", "id": "A2", "label": "month", "value": "January"},
                    ],
                    "is_revision": False,
                    "gold_affected": [],
                    "gold_status": {},
                },
                {
                    "user": "Reserve the resort hotel at 22k.",
                    "ops": [{
                        "op": "ADD_DECISION", "id": "D1", "label": "hotel", "value": 22000,
                        "depends_on": ["A1", "A2"],
                        "constraints": [
                            {"type": "budget_total", "budget_id": "A1"},
                            {"type": "allowed_values", "source_id": "A2", "allowed": HOTEL_OPEN},
                        ],
                    }],
                    "is_revision": False,
                    "gold_affected": [],
                    "gold_status": {"D1": "active"},
                },
                {
                    "user": "Book flights for 20k.",
                    "ops": [{
                        "op": "ADD_DECISION", "id": "D2", "label": "flight", "value": 20000,
                        "depends_on": ["A1"],
                        "constraints": [{"type": "budget_total", "budget_id": "A1"}],
                    }],
                    "is_revision": False,
                    "gold_affected": [],
                    "gold_status": {"D1": "active", "D2": "active"},
                },
                {
                    "user": "Actually our budget dropped to 25k.",
                    "ops": [{"op": "REVISE", "id": "A1", "value": 25000}],
                    "is_revision": True,
                    "gold_affected": ["D1", "D2"],
                    "gold_status": {"D1": "violated", "D2": "violated"},
                },
            ],
        },
        # 4. Event Planning — Corporate Conference Venue & Catering
        {
            "id": "event_planning_01",
            "domain": "event_planning",
            "turns": [
                {
                    "user": "Planning a conference with a budget of 80k and at least 200 capacity.",
                    "ops": [
                        {"op": "ADD_ASSUMPTION", "id": "A1", "label": "budget", "value": 80000},
                        {"op": "ADD_ASSUMPTION", "id": "A2", "label": "min_capacity", "value": 200},
                    ],
                    "is_revision": False,
                    "gold_affected": [],
                    "gold_status": {},
                },
                {
                    "user": "Book the main hall for 45k.",
                    "ops": [{
                        "op": "ADD_DECISION", "id": "D1", "label": "venue", "value": 45000,
                        "depends_on": ["A1", "A2"],
                        "constraints": [{"type": "budget_total", "budget_id": "A1"}],
                    }],
                    "is_revision": False,
                    "gold_affected": [],
                    "gold_status": {"D1": "active"},
                },
                {
                    "user": "Arrange catering for 25k.",
                    "ops": [{
                        "op": "ADD_DECISION", "id": "D2", "label": "catering", "value": 25000,
                        "depends_on": ["A1"],
                        "constraints": [{"type": "budget_total", "budget_id": "A1"}],
                    }],
                    "is_revision": False,
                    "gold_affected": [],
                    "gold_status": {"D1": "active", "D2": "active"},
                },
                {
                    "user": "We need to cut the budget to 50k.",
                    "ops": [{"op": "REVISE", "id": "A1", "value": 50000}],
                    "is_revision": True,
                    "gold_affected": ["D1", "D2"],
                    "gold_status": {"D1": "violated", "D2": "violated"},
                },
                {
                    "user": "Actually the sponsor increased our budget to 90k.",
                    "ops": [{"op": "REVISE", "id": "A1", "value": 90000}],
                    "is_revision": True,
                    "gold_affected": ["D1", "D2"],
                    "gold_status": {"D1": "active", "D2": "active"},
                },
            ],
        },
        # 5. Software Project Planning — Deadline & Team Size Dependencies
        {
            "id": "software_project_01",
            "domain": "software_project",
            "turns": [
                {
                    "user": "We have 10 sprint weeks available and need at least 4 engineers.",
                    "ops": [
                        {"op": "ADD_ASSUMPTION", "id": "A1", "label": "sprint_budget_weeks", "value": 10},
                        {"op": "ADD_ASSUMPTION", "id": "A2", "label": "min_engineers", "value": 4},
                    ],
                    "is_revision": False,
                    "gold_affected": [],
                    "gold_status": {},
                },
                {
                    "user": "Schedule backend rewrite taking 6 weeks.",
                    "ops": [{
                        "op": "ADD_DECISION", "id": "D1", "label": "backend_rewrite", "value": 6,
                        "depends_on": ["A1"],
                        "constraints": [{"type": "budget_total", "budget_id": "A1"}],
                    }],
                    "is_revision": False,
                    "gold_affected": [],
                    "gold_status": {"D1": "active"},
                },
                {
                    "user": "Schedule mobile app feature taking 3 weeks.",
                    "ops": [{
                        "op": "ADD_DECISION", "id": "D2", "label": "mobile_feature", "value": 3,
                        "depends_on": ["A1"],
                        "constraints": [{"type": "budget_total", "budget_id": "A1"}],
                    }],
                    "is_revision": False,
                    "gold_affected": [],
                    "gold_status": {"D1": "active", "D2": "active"},
                },
                {
                    "user": "The deadline moved up so we only have 7 sprint weeks.",
                    "ops": [{"op": "REVISE", "id": "A1", "value": 7}],
                    "is_revision": True,
                    "gold_affected": ["D1", "D2"],
                    "gold_status": {"D1": "violated", "D2": "violated"},
                },
                {
                    "user": "Assign a 2-engineer subteam to the release.",
                    "ops": [{
                        "op": "ADD_DECISION", "id": "D3", "label": "release_subteam", "value": 2,
                        "depends_on": ["A2"],
                        "constraints": [{"type": "min_value", "source_id": "A2"}],
                    }],
                    "is_revision": False,
                    "gold_affected": ["D3"],
                    "gold_status": {"D1": "violated", "D2": "violated", "D3": "violated"},
                },
            ],
        },
        # 6. Semantic Dependency Scenario (Task-Oriented Semantic Assumption Checked by DeBERTa-v3)
        {
            "id": "semantic_dependency_01",
            "domain": "trip_planning",
            "turns": [
                {
                    "user": "i want the quickest route available with no traffic please",
                    "ops": [
                        {"op": "ADD_ASSUMPTION", "id": "A1", "label": "route_preference", "value": "would you prefer to go at safeway or at trader_joes [SEP] driver: i want the quickest one available please"},
                        {"op": "ADD_ASSUMPTION", "id": "A2", "label": "budget", "value": 50000},
                    ],
                    "is_revision": False,
                    "gold_affected": [],
                    "gold_status": {},
                },
                {
                    "user": "take the four_seasons route with heavy_traffic",
                    "ops": [{
                        "op": "ADD_DECISION", "id": "D1", "label": "route_choice",
                        "value": "four_seasons with heavy_traffic is better",
                        "depends_on": ["A1"],
                        "constraints": [],
                    }],
                    "is_revision": False,
                    "gold_affected": ["D1"],
                    "gold_status": {"D1": "violated"},
                },
                {
                    "user": "actually i need directions via the route with least traffic",
                    "ops": [{"op": "REVISE", "id": "A1", "value": "there is a car_collision_nearby would you still like directions there [SEP] driver: yes please give directions via the route with least traffic"}],
                    "is_revision": True,
                    "gold_affected": ["D1"],
                    "gold_status": {"D1": "violated"},
                },
            ],
        },
    ]
    return dialogues


def _eval_dialogue_suite(dialogues: list[dict], mode: str) -> SystemMetrics:
    """Run one system mode across all multi-turn dialogues and compute metrics.

    modes:
      - 'b0_flat_dst': Flat slot-value tracker (no dependency edges, no constraint checks)
      - 'b1_prev_turn': Checks only against the immediately preceding turn (t-1)
      - 'b2_flat_nli': DeBERTa-v3 over full flat history without dependency graph or revision policy
      - 'b3_symbolic_only': Graph + deterministic constraints only (no DeBERTa-v3)
      - 'b4_neural_only': Graph + DeBERTa-v3 only (no deterministic constraint rules)
      - 'darc_full': Full DARC (Typed Graph + Symbolic Constraints + DeBERTa-v3 + Revision Policy)
    """
    stale_tp = stale_fp = stale_fn = 0
    valid_correct = valid_total = 0
    dadc_correct = dadc_total = 0
    rev_fp = rev_total = 0
    state_correct = state_total = 0
    total_ms = 0.0
    n_turns = 0

    nv = get_neural_verifier()

    for dlg in dialogues:
        tracker = Tracker(use_neural=(mode in ("b4_neural_only", "darc_full")))
        prev_utterance = ""
        history_utterances: list[str] = []
        flat_state: dict[str, object] = {}

        for turn in dlg["turns"]:
            n_turns += 1
            t0 = time.perf_counter()
            ops_raw = json.loads(json.dumps(turn["ops"]))

            if mode == "b4_neural_only":
                # Strip symbolic constraints so only graph + neural verifier run
                for op in ops_raw:
                    if op.get("op") == "ADD_DECISION":
                        op["constraints"] = []

            ops = parse_ops(json.dumps({"ops": ops_raw}))
            rep = tracker.apply(ops)

            # Update flat state for B0 comparison
            for op in turn["ops"]:
                if op["op"] in ("ADD_ASSUMPTION", "ADD_DECISION", "REVISE"):
                    flat_state[op["id"]] = op.get("value")

            pred_affected: list[str] = []
            flagged_revision_as_contradiction = False

            if mode == "b0_flat_dst":
                pred_affected = []
                # Flat DST keeps all decisions as 'active' blindly
                pred_status = {
                    nid: "active"
                    for nid in tracker.graph.g.nodes
                    if tracker.graph.node(nid).type == NodeType.DECISION
                }
                pred_deps_ok = False

            elif mode == "b1_prev_turn":
                # Only checks if the immediately preceding turn was the dependency
                if prev_utterance and nv.is_available:
                    sc = nv.score_pair(prev_utterance, turn["user"])
                    if sc.label == "contradiction" and turn["is_revision"]:
                        flagged_revision_as_contradiction = True
                pred_affected = []
                pred_status = {
                    nid: ("retracted" if tracker.graph.status(nid) == Status.RETRACTED else "active")
                    for nid in tracker.graph.g.nodes
                    if tracker.graph.node(nid).type == NodeType.DECISION
                }
                pred_deps_ok = False

            elif mode == "b2_flat_nli":
                # Scores turn against concatenated history; flags revisions as contradictions,
                # and cannot isolate which specific downstream decision nodes are affected
                if history_utterances and nv.is_available:
                    sc = nv.score_pair(" [SEP] ".join(history_utterances), turn["user"])
                    if sc.label == "contradiction":
                        if turn["is_revision"]:
                            flagged_revision_as_contradiction = True
                        # Without dependency edges, flat NLI marks all active decisions suspect
                        pred_affected = [
                            nid for nid in tracker.graph.g.nodes
                            if tracker.graph.node(nid).type == NodeType.DECISION
                        ]
                pred_status = {
                    nid: ("violated" if nid in pred_affected else "active")
                    for nid in tracker.graph.g.nodes
                    if tracker.graph.node(nid).type == NodeType.DECISION
                }
                pred_deps_ok = False

            else:
                # Graph-based modes: b3_symbolic_only, b4_neural_only, darc_full
                # Tracker.apply already ran symbolic verify() and (for b4/darc_full) _neural_verify()
                violated_now = [r.node_id for r in rep.results if r.verdict == Verdict.VIOLATED]
                pred_affected = sorted(set(rep.newly_stale) | set(violated_now))
                pred_status = {
                    nid: tracker.graph.status(nid).value
                    for nid in tracker.graph.g.nodes
                    if tracker.graph.node(nid).type == NodeType.DECISION
                }
                pred_deps_ok = True

            total_ms += (time.perf_counter() - t0) * 1000.0
            prev_utterance = turn["user"]
            history_utterances.append(turn["user"])

            # 1. Affected / Stale decision P/R/F1
            g_aff = set(turn["gold_affected"])
            p_aff = set(pred_affected)
            stale_tp += len(g_aff & p_aff)
            stale_fp += len(p_aff - g_aff)
            stale_fn += len(g_aff - p_aff)

            # 2. Revision False Positive Rate
            if turn["is_revision"]:
                rev_total += 1
                if flagged_revision_as_contradiction:
                    rev_fp += 1

            # 3. Decision Validity & DADC (Blueprint §11.3)
            for did, gold_st in turn["gold_status"].items():
                valid_total += 1
                dadc_total += 1
                got_st = pred_status.get(did, "unknown")
                if got_st == gold_st:
                    valid_correct += 1
                    if pred_deps_ok and set(tracker.graph.depends_on(did)) == set(
                        next(
                            op["depends_on"]
                            for t_ in dlg["turns"]
                            for op in t_["ops"]
                            if op.get("id") == did and op.get("op") == "ADD_DECISION"
                        )
                    ):
                        dadc_correct += 1

            # 4. State slot value accuracy
            for nid in tracker.graph.g.nodes:
                if tracker.graph.node(nid).type == NodeType.ASSUMPTION:
                    state_total += 1
                    if flat_state.get(nid) == tracker.graph.value(nid):
                        state_correct += 1

    sp = stale_tp / (stale_tp + stale_fp) if (stale_tp + stale_fp) else 0.0
    sr = stale_tp / (stale_tp + stale_fn) if (stale_tp + stale_fn) else 0.0
    sf1 = 2 * sp * sr / (sp + sr) if (sp + sr) else 0.0

    names = {
        "b0_flat_dst": "B0: Latest-Slot DST (Flat)",
        "b1_prev_turn": "B1: Previous-Turn NLI",
        "b2_flat_nli": "B2: Flat-History DeBERTa-v3",
        "b3_symbolic_only": "B3: Symbolic-Only Graph",
        "b4_neural_only": "B4: Neural-Only Graph",
        "darc_full": "DARC Full (Hybrid + Revision)",
    }
    return SystemMetrics(
        system=names[mode],
        stale_precision=round(sp, 3),
        stale_recall=round(sr, 3),
        stale_f1=round(sf1, 3),
        decision_validity_acc=round(valid_correct / max(1, valid_total), 3),
        dadc_score=round(dadc_correct / max(1, dadc_total), 3),
        revision_fp_rate=round(rev_fp / max(1, rev_total), 3),
        state_accuracy=round(state_correct / max(1, state_total), 3),
        avg_latency_ms=round(total_ms / max(1, n_turns), 2),
        n_dialogues=len(dialogues),
        n_turns=n_turns,
    )


def run_evaluation() -> dict:
    dialogues = build_benchmark_dialogues()
    Path("data/ad_consistency_gold.json").write_text(
        json.dumps(dialogues, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    modes = [
        "b0_flat_dst",
        "b1_prev_turn",
        "b2_flat_nli",
        "b3_symbolic_only",
        "b4_neural_only",
        "darc_full",
    ]
    rows = [_eval_dialogue_suite(dialogues, m) for m in modes]

    print("=" * 96)
    print("PART 1: MULTI-TURN DEPENDENCY & DECISION IMPACT BENCHMARK (AD-Consistency Suite)")
    print("=" * 96)
    hdr = (
        f"{'System':<30} {'Impact-P':>8} {'Impact-R':>8} {'Impact-F1':>9} "
        f"{'Valid-Acc':>9} {'DADC':>7} {'Rev-FPR':>8} {'State-Acc':>9} {'Lat(ms)':>8}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r.system:<30} {r.stale_precision:>8.3f} {r.stale_recall:>8.3f} {r.stale_f1:>9.3f} "
            f"{r.decision_validity_acc:>9.3f} {r.dadc_score:>7.3f} {r.revision_fp_rate:>8.3f} "
            f"{r.state_accuracy:>9.3f} {r.avg_latency_ms:>8.2f}"
        )

    verifier_metrics_path = Path("checkpoints/verifier/metrics.json")
    verifier_report = {}
    if verifier_metrics_path.exists():
        verifier_report = json.loads(verifier_metrics_path.read_text(encoding="utf-8"))
        print("\n" + "=" * 96)
        print("PART 2: FINE-TUNED DeBERTa-v3 CROSS-ENCODER ON HELD-OUT DECODE & CI-ToD TEST SETS")
        print("=" * 96)
        print(json.dumps(verifier_report, indent=2))

    out = {
        "ad_consistency_benchmark": [asdict(r) for r in rows],
        "verifier_benchmark": verifier_report,
    }
    Path("eval/results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_evaluation()
