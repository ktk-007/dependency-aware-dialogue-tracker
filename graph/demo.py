from graph.engine import DependencyGraph

g = DependencyGraph()
g.add_assumption("A1", "budget", 50000)
g.add_assumption("A2", "month", "December")
g.add_decision("D1", "hotel", ["A1", "A2"], 12000)
g.add_decision("D2", "flight", ["A1"], 18000)
g.add_decision("D3", "hiking day", ["A2"], "day 2")

print(g.to_text())
print("\nUser: 'Actually our budget is only 30k'")
print("Possibly affected:", g.revise("A1", 30000), "\n")
print(g.to_text())