HOTEL_OPEN = ["October", "November", "December", "January", "February",
              "March", "April", "May", "June"]
HIKE_SEASON = ["October", "November", "December", "January", "February", "March"]

TURNS = [
    ("Our budget is 50k and we're going in December.", [
        {"op": "ADD_ASSUMPTION", "id": "A1", "label": "budget", "value": 50000},
        {"op": "ADD_ASSUMPTION", "id": "A2", "label": "month", "value": "December"},
    ]),
    ("Book the beach hotel, it's 12k.", [
        {"op": "ADD_DECISION", "id": "D1", "label": "hotel", "value": 12000,
         "depends_on": ["A1", "A2"],
         "constraints": [{"type": "budget_total", "budget_id": "A1"},
                         {"type": "allowed_values", "source_id": "A2", "allowed": HOTEL_OPEN}]},
    ]),
    ("Take the 18k flight.", [
        {"op": "ADD_DECISION", "id": "D2", "label": "flight", "value": 18000,
         "depends_on": ["A1"],
         "constraints": [{"type": "budget_total", "budget_id": "A1"}]},
    ]),
    ("Let's plan a hiking day.", [
        {"op": "ADD_DECISION", "id": "D3", "label": "hiking day", "value": "day 2",
         "depends_on": ["A2"],
         "constraints": [{"type": "allowed_values", "source_id": "A2", "allowed": HIKE_SEASON}]},
    ]),
    ("Actually our budget is only 30k.", [
        {"op": "REVISE", "id": "A1", "value": 30000},
    ]),
    ("Also add a helicopter tour for 25k.", [
        {"op": "ADD_DECISION", "id": "D4", "label": "helicopter tour", "value": 25000,
         "depends_on": ["A1"],
         "constraints": [{"type": "budget_total", "budget_id": "A1"}]},
    ]),
    ("Never mind the helicopter, and let's go in May instead.", [
        {"op": "RETRACT", "id": "D4"},
        {"op": "REVISE", "id": "A2", "value": "May"},
    ]),
]