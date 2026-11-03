"""Programmatic data generator for training and evaluation.

Generates dialogues from known dependency graphs in 4 domains:
  - trip_planning
  - event_planning
  - software_project
  - shopping

Each dialogue comes with exact JSON op labels (free, since we built the graph).
"""
from __future__ import annotations

import json
import random
import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SEED = 42
random.seed(SEED)

# ── Domain templates ──────────────────────────────────────────────────────────

@dataclass
class Turn:
    user: str           # paraphrased utterance
    ops: list[dict]     # ground-truth ops
    graph_text: str     # compact graph BEFORE this turn


@dataclass
class Dialogue:
    domain: str
    turns: list[Turn]
    graph_snapshots: list[list[dict]]  # snapshot AFTER each turn


# ── Trip planning domain ──────────────────────────────────────────────────────

TRIP_BUDGETS = [30_000, 40_000, 50_000, 60_000, 80_000]
TRIP_MONTHS = ["October", "November", "December", "January", "February", "March", "May", "June"]
HOTEL_COSTS = [8_000, 10_000, 12_000, 15_000, 18_000]
FLIGHT_COSTS = [12_000, 15_000, 18_000, 20_000, 25_000]
ACTIVITY_COSTS = [2_000, 3_000, 5_000, 7_000]
HOTEL_OPEN = {"October", "November", "December", "January", "February", "March", "April", "May", "June"}
HIKE_SEASON = {"October", "November", "December", "January", "February", "March"}

BUDGET_PHRASES = [
    "Our budget is {v}",
    "We have {v} to spend",
    "The total spend limit is {v}",
    "We're working with a budget of {v}",
    "We can afford up to {v}",
]
MONTH_PHRASES = [
    "we're going in {v}",
    "our trip is in {v}",
    "travelling in {v}",
    "the trip is planned for {v}",
]
HOTEL_PHRASES = [
    "Book the beach hotel for {v}",
    "We'll stay at the resort, costs {v}",
    "Reserve the hotel at {v}",
    "The hotel comes to {v}",
]
FLIGHT_PHRASES = [
    "Take the {v} flight",
    "Book flights for {v}",
    "Our flight will cost {v}",
    "The airline ticket is {v}",
]
BUDGET_REVISE_PHRASES = [
    "Actually our budget is only {v}",
    "We need to cut the budget to {v}",
    "Revised budget: {v}",
    "The budget dropped to {v}",
]
MONTH_REVISE_PHRASES = [
    "Let's go in {v} instead",
    "Change the month to {v}",
    "Actually we'll travel in {v}",
]
RETRACT_PHRASES = {
    "hotel": ["Cancel the hotel booking", "Never mind the hotel", "Drop the hotel"],
    "flight": ["Cancel the flight", "Forget the flight", "Remove the flight booking"],
    "activity": ["Never mind the activity", "Drop the activity", "Skip the tour"],
}


def _fmt_money(v: float) -> str:
    if v >= 1000:
        return f"{int(v / 1000)}k" if v % 1000 == 0 else f"{v:,}"
    return str(int(v))


def _random(phrases, **kwargs) -> str:
    return random.choice(phrases).format(**kwargs)


def generate_trip_dialogue(
    budget: float | None = None,
    month: str | None = None,
    hotel_cost: float | None = None,
    flight_cost: float | None = None,
    revised_budget: float | None = None,
    revised_month: str | None = None,
    retract_hotel: bool = False,
) -> list[dict]:
    """Generate a trip-planning dialogue with known ops."""
    budget = budget or random.choice(TRIP_BUDGETS)
    month = month or random.choice(TRIP_MONTHS)
    hotel_cost = hotel_cost or random.choice(HOTEL_COSTS)
    flight_cost = flight_cost or random.choice(FLIGHT_COSTS)

    turns = []
    graph: list[dict] = []

    def graph_text() -> str:
        lines = []
        for n in graph:
            line = f"{n['id']} [{n['type']}|{n['status']}] {n['label']} = {n['value']}"
            if n.get("depends_on"):
                line += " <- " + ", ".join(n["depends_on"])
            lines.append(line)
        return "\n".join(lines) or "(empty)"

    def snap():
        return [dict(n) for n in graph]

    def find(nid):
        return next((n for n in graph if n["id"] == nid), None)

    def add_node(nid, ntype, label, value, depends_on=None):
        graph.append({"id": nid, "type": ntype, "label": label, "value": value,
                      "status": "active", "depends_on": depends_on or []})

    def revise_node(nid, new_value):
        n = find(nid)
        if n:
            n["value"] = new_value
            # mark descendants stale
            for other in graph:
                if nid in other.get("depends_on", []):
                    other["status"] = "stale"

    def retract_node(nid):
        n = find(nid)
        if n:
            n["status"] = "retracted"

    # Turn 1: budget + month
    gt = graph_text()
    user = _random(BUDGET_PHRASES, v=_fmt_money(budget))
    user += " and " + _random(MONTH_PHRASES, v=month)
    ops = [
        {"op": "ADD_ASSUMPTION", "id": "A1", "label": "budget", "value": budget},
        {"op": "ADD_ASSUMPTION", "id": "A2", "label": "month", "value": month},
    ]
    add_node("A1", "assumption", "budget", budget)
    add_node("A2", "assumption", "month", month)
    turns.append({"user": user, "ops": ops, "graph_before": gt, "graph_after": snap()})

    # Turn 2: hotel
    gt = graph_text()
    user = _random(HOTEL_PHRASES, v=_fmt_money(hotel_cost))
    ops = [{"op": "ADD_DECISION", "id": "D1", "label": "hotel", "value": hotel_cost,
             "depends_on": ["A1", "A2"],
             "constraints": [{"type": "budget_total", "budget_id": "A1"},
                              {"type": "allowed_values", "source_id": "A2",
                               "allowed": list(HOTEL_OPEN)}]}]
    add_node("D1", "decision", "hotel", hotel_cost, ["A1", "A2"])
    turns.append({"user": user, "ops": ops, "graph_before": gt, "graph_after": snap()})

    # Turn 3: flight
    gt = graph_text()
    user = _random(FLIGHT_PHRASES, v=_fmt_money(flight_cost))
    ops = [{"op": "ADD_DECISION", "id": "D2", "label": "flight", "value": flight_cost,
             "depends_on": ["A1"],
             "constraints": [{"type": "budget_total", "budget_id": "A1"}]}]
    add_node("D2", "decision", "flight", flight_cost, ["A1"])
    turns.append({"user": user, "ops": ops, "graph_before": gt, "graph_after": snap()})

    # Optional: revise budget (creates stale decisions)
    if revised_budget is not None:
        gt = graph_text()
        user = _random(BUDGET_REVISE_PHRASES, v=_fmt_money(revised_budget))
        ops = [{"op": "REVISE", "id": "A1", "value": revised_budget}]
        revise_node("A1", revised_budget)
        turns.append({"user": user, "ops": ops, "graph_before": gt, "graph_after": snap()})

    # Optional: revise month
    if revised_month is not None:
        gt = graph_text()
        user = _random(MONTH_REVISE_PHRASES, v=revised_month)
        ops = [{"op": "REVISE", "id": "A2", "value": revised_month}]
        revise_node("A2", revised_month)
        turns.append({"user": user, "ops": ops, "graph_before": gt, "graph_after": snap()})

    # Optional: retract hotel
    if retract_hotel:
        gt = graph_text()
        user = _random(RETRACT_PHRASES["hotel"])
        ops = [{"op": "RETRACT", "id": "D1"}]
        retract_node("D1")
        turns.append({"user": user, "ops": ops, "graph_before": gt, "graph_after": snap()})

    return turns


# ── Event planning domain ─────────────────────────────────────────────────────

EVENT_BUDGETS = [20_000, 30_000, 50_000, 80_000, 100_000]
EVENT_TYPES = ["wedding", "birthday party", "corporate conference", "product launch", "gala dinner"]
VENUE_COSTS = [10_000, 15_000, 20_000, 30_000, 40_000]
CATERING_COSTS = [5_000, 8_000, 12_000, 15_000, 20_000]
ATTENDEE_COUNTS = [50, 100, 150, 200, 300]

EVENT_TEMPLATES = [
    # (user_text_template, ops_builder)
    ("Planning a {event_type} with a budget of {budget}",
     lambda d: [{"op": "ADD_ASSUMPTION", "id": "A1", "label": "budget", "value": d["budget"]},
                {"op": "ADD_ASSUMPTION", "id": "A2", "label": "event_type", "value": d["event_type"]}]),
    ("Expecting {attendees} guests",
     lambda d: [{"op": "ADD_ASSUMPTION", "id": "A3", "label": "attendees", "value": d["attendees"]}]),
    ("Book the venue for {venue_cost}",
     lambda d: [{"op": "ADD_DECISION", "id": "D1", "label": "venue", "value": d["venue_cost"],
                  "depends_on": ["A1", "A3"],
                  "constraints": [{"type": "budget_total", "budget_id": "A1"}]}]),
    ("Arrange catering for {catering_cost}",
     lambda d: [{"op": "ADD_DECISION", "id": "D2", "label": "catering", "value": d["catering_cost"],
                  "depends_on": ["A1", "A3"],
                  "constraints": [{"type": "budget_total", "budget_id": "A1"}]}]),
    ("We need to reduce the budget to {revised_budget}",
     lambda d: [{"op": "REVISE", "id": "A1", "value": d["revised_budget"]}]),
]


def generate_event_dialogue() -> list[dict]:
    data = {
        "budget": random.choice(EVENT_BUDGETS),
        "event_type": random.choice(EVENT_TYPES),
        "attendees": random.choice(ATTENDEE_COUNTS),
        "venue_cost": random.choice(VENUE_COSTS),
        "catering_cost": random.choice(CATERING_COSTS),
        "revised_budget": random.choice(EVENT_BUDGETS),
    }

    turns = []
    graph: list[dict] = []

    def snap():
        return [dict(n) for n in graph]

    def graph_text():
        lines = []
        for n in graph:
            line = f"{n['id']} [{n['type']}|{n['status']}] {n['label']} = {n['value']}"
            if n.get("depends_on"):
                line += " <- " + ", ".join(n["depends_on"])
            lines.append(line)
        return "\n".join(lines) or "(empty)"

    node_map = {}

    for template, ops_fn in EVENT_TEMPLATES:
        gt = graph_text()
        user = template.format(**{k: _fmt_money(v) if isinstance(v, (int, float)) and k in
                                  ("budget", "venue_cost", "catering_cost", "revised_budget") else v
                                  for k, v in data.items()})
        ops = ops_fn(data)
        for op in ops:
            if op["op"] == "ADD_ASSUMPTION":
                graph.append({"id": op["id"], "type": "assumption", "label": op["label"],
                               "value": op["value"], "status": "active", "depends_on": []})
            elif op["op"] == "ADD_DECISION":
                graph.append({"id": op["id"], "type": "decision", "label": op["label"],
                               "value": op["value"], "status": "active",
                               "depends_on": op.get("depends_on", [])})
            elif op["op"] == "REVISE":
                for n in graph:
                    if n["id"] == op["id"]:
                        n["value"] = op["value"]
                        for other in graph:
                            if op["id"] in other.get("depends_on", []):
                                other["status"] = "stale"
        turns.append({"user": user, "ops": ops, "graph_before": gt, "graph_after": snap()})

    return turns


# ── Software project domain ───────────────────────────────────────────────────

def generate_software_dialogue() -> list[dict]:
    sprint_count = random.choice([2, 3, 4, 5])
    team_size = random.choice([3, 5, 7, 10])
    deadline_weeks = random.choice([6, 8, 10, 12])
    feature_a_cost = random.choice([2, 3, 4])   # weeks
    feature_b_cost = random.choice([2, 3, 4])
    revised_deadline = deadline_weeks - random.choice([1, 2])

    graph: list[dict] = []
    turns = []

    def snap():
        return [dict(n) for n in graph]

    def graph_text():
        lines = []
        for n in graph:
            line = f"{n['id']} [{n['type']}|{n['status']}] {n['label']} = {n['value']}"
            if n.get("depends_on"):
                line += " <- " + ", ".join(n["depends_on"])
            lines.append(line)
        return "\n".join(lines) or "(empty)"

    steps = [
        (f"We have a team of {team_size} and a deadline of {deadline_weeks} weeks",
         [{"op": "ADD_ASSUMPTION", "id": "A1", "label": "team_size", "value": team_size},
          {"op": "ADD_ASSUMPTION", "id": "A2", "label": "deadline_weeks", "value": deadline_weeks}]),
        (f"Implement feature A, estimated {feature_a_cost} weeks",
         [{"op": "ADD_DECISION", "id": "D1", "label": "feature_A", "value": feature_a_cost,
           "depends_on": ["A1", "A2"], "constraints": []}]),
        (f"Also build feature B, {feature_b_cost} weeks",
         [{"op": "ADD_DECISION", "id": "D2", "label": "feature_B", "value": feature_b_cost,
           "depends_on": ["A1", "A2"], "constraints": []}]),
        (f"The deadline has been moved up to {revised_deadline} weeks",
         [{"op": "REVISE", "id": "A2", "value": revised_deadline}]),
    ]

    for user, ops in steps:
        gt = graph_text()
        for op in ops:
            if op["op"] == "ADD_ASSUMPTION":
                graph.append({"id": op["id"], "type": "assumption", "label": op["label"],
                               "value": op["value"], "status": "active", "depends_on": []})
            elif op["op"] == "ADD_DECISION":
                graph.append({"id": op["id"], "type": "decision", "label": op["label"],
                               "value": op["value"], "status": "active",
                               "depends_on": op.get("depends_on", [])})
            elif op["op"] == "REVISE":
                for n in graph:
                    if n["id"] == op["id"]:
                        n["value"] = op["value"]
                        for other in graph:
                            if op["id"] in other.get("depends_on", []):
                                other["status"] = "stale"
        turns.append({"user": user, "ops": ops, "graph_before": gt, "graph_after": snap()})

    return turns


# ── Shopping domain ───────────────────────────────────────────────────────────

def generate_shopping_dialogue() -> list[dict]:
    budget = random.choice([5_000, 10_000, 15_000, 20_000, 30_000])
    laptop_cost = random.choice([40_000, 50_000, 60_000, 70_000]) // 10 * 10  # round
    phone_cost = random.choice([15_000, 20_000, 25_000, 30_000])
    accessories_cost = random.choice([2_000, 3_000, 5_000])
    revised_budget = budget - random.choice([1_000, 2_000, 3_000])

    # Use smaller values to avoid all being violated
    budget = max(budget, laptop_cost + accessories_cost) * 2

    graph: list[dict] = []
    turns = []

    def snap():
        return [dict(n) for n in graph]

    def graph_text():
        lines = []
        for n in graph:
            line = f"{n['id']} [{n['type']}|{n['status']}] {n['label']} = {n['value']}"
            if n.get("depends_on"):
                line += " <- " + ", ".join(n["depends_on"])
            lines.append(line)
        return "\n".join(lines) or "(empty)"

    steps = [
        (f"My electronics budget is {_fmt_money(budget)}",
         [{"op": "ADD_ASSUMPTION", "id": "A1", "label": "budget", "value": budget}]),
        (f"I want to buy a laptop for {_fmt_money(laptop_cost)}",
         [{"op": "ADD_DECISION", "id": "D1", "label": "laptop", "value": laptop_cost,
           "depends_on": ["A1"], "constraints": [{"type": "budget_total", "budget_id": "A1"}]}]),
        (f"Also get accessories worth {_fmt_money(accessories_cost)}",
         [{"op": "ADD_DECISION", "id": "D2", "label": "accessories", "value": accessories_cost,
           "depends_on": ["A1"], "constraints": [{"type": "budget_total", "budget_id": "A1"}]}]),
        (f"Actually my budget is {_fmt_money(revised_budget)}",
         [{"op": "REVISE", "id": "A1", "value": revised_budget}]),
    ]

    for user, ops in steps:
        gt = graph_text()
        for op in ops:
            if op["op"] == "ADD_ASSUMPTION":
                graph.append({"id": op["id"], "type": "assumption", "label": op["label"],
                               "value": op["value"], "status": "active", "depends_on": []})
            elif op["op"] == "ADD_DECISION":
                graph.append({"id": op["id"], "type": "decision", "label": op["label"],
                               "value": op["value"], "status": "active",
                               "depends_on": op.get("depends_on", [])})
            elif op["op"] == "REVISE":
                for n in graph:
                    if n["id"] == op["id"]:
                        n["value"] = op["value"]
                        for other in graph:
                            if op["id"] in other.get("depends_on", []):
                                other["status"] = "stale"
        turns.append({"user": user, "ops": ops, "graph_before": gt, "graph_after": snap()})

    return turns


# ── Master generator ──────────────────────────────────────────────────────────

DOMAIN_GENERATORS = {
    "trip_planning": lambda: generate_trip_dialogue(
        revised_budget=random.choice(TRIP_BUDGETS),
        revised_month=random.choice(TRIP_MONTHS) if random.random() > 0.5 else None,
        retract_hotel=random.random() > 0.7,
    ),
    "event_planning": generate_event_dialogue,
    "software_project": generate_software_dialogue,
    "shopping": generate_shopping_dialogue,
}


def generate_dataset(
    n_per_domain: int = 200,
    out_dir: str = "data",
    seed: int = SEED,
) -> None:
    """Generate JSONL training data for all domains."""
    random.seed(seed)
    Path(out_dir).mkdir(exist_ok=True)

    all_examples = []
    per_domain = {}

    for domain, gen_fn in DOMAIN_GENERATORS.items():
        examples = []
        for _ in range(n_per_domain):
            turns = gen_fn()
            for turn in turns:
                example = {
                    "domain": domain,
                    "graph_context": turn["graph_before"],
                    "user_message": turn["user"],
                    "target_ops": json.dumps({"ops": turn["ops"]}),
                }
                examples.append(example)
                all_examples.append(example)
        per_domain[domain] = examples
        domain_path = Path(out_dir) / f"{domain}.jsonl"
        with open(domain_path, "w") as f:
            for ex in examples:
                f.write(json.dumps(ex) + "\n")
        print(f"  {domain}: {len(examples)} examples -> {domain_path}")

    # Train/val/test splits: train on 3 domains, test on 4th (rotating)
    domains = list(DOMAIN_GENERATORS.keys())
    for test_domain in domains:
        train_domains = [d for d in domains if d != test_domain]
        train_examples = [ex for d in train_domains for ex in per_domain[d]]
        test_examples = per_domain[test_domain]
        random.shuffle(train_examples)

        split_dir = Path(out_dir) / f"split_test_{test_domain}"
        split_dir.mkdir(exist_ok=True)
        with open(split_dir / "train.jsonl", "w") as f:
            for ex in train_examples:
                f.write(json.dumps(ex) + "\n")
        with open(split_dir / "test.jsonl", "w") as f:
            for ex in test_examples:
                f.write(json.dumps(ex) + "\n")
        print(f"  Split (test={test_domain}): {len(train_examples)} train, {len(test_examples)} test")

    # Full combined
    random.shuffle(all_examples)
    split = int(0.9 * len(all_examples))
    with open(Path(out_dir) / "train_all.jsonl", "w") as f:
        for ex in all_examples[:split]:
            f.write(json.dumps(ex) + "\n")
    with open(Path(out_dir) / "val_all.jsonl", "w") as f:
        for ex in all_examples[split:]:
            f.write(json.dumps(ex) + "\n")

    print(f"\nTotal: {len(all_examples)} examples")
    return per_domain


if __name__ == "__main__":
    print("Generating dataset...")
    generate_dataset(n_per_domain=300, out_dir="data")
    print("Done.")
