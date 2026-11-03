from graph.constraints import AllowedValues, BudgetTotal, verify
from graph.engine import DependencyGraph

HOTEL_OPEN = frozenset({"October", "November", "December", "January", "February",
                        "March", "April", "May", "June"})
HIKE_SEASON = frozenset({"October", "November", "December", "January", "February", "March"})

g = DependencyGraph()
g.add_assumption("A1", "budget", 50000)
g.add_assumption("A2", "month", "December")
g.add_decision("D1", "hotel", ["A1", "A2"], 12000)
g.add_decision("D2", "flight", ["A1"], 18000)
g.add_decision("D3", "hiking day", ["A2"], "day 2")

constraints = [
    BudgetTotal("A1", ["D1", "D2", "D4"]),
    AllowedValues("D1", "A2", HOTEL_OPEN),
    AllowedValues("D3", "A2", HIKE_SEASON),
]


def show(title, results=()):
    print(f"\n=== {title} ===")
    for r in results:
        print(f"  {r.node_id}: {r.verdict.value} - {r.reason}")
    print(g.to_text())


show("Start")

print("\nUser: 'Our budget is only 30k'  -> affected:", g.revise("A1", 30000))
show("Verify", verify(g, constraints))

g.add_decision("D4", "helicopter tour", ["A1"], 25000)
print("\nUser: 'Also add a helicopter tour'")
show("Verify new decision", verify(g, constraints, extra_nodes=["D4"]))

g.retract("D4")
print("\nUser: 'Never mind the helicopter'")
show("After retract")

print("\nUser: 'Let's go in May instead'  -> affected:", g.revise("A2", "May"))
show("Verify", verify(g, constraints))