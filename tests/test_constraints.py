import pytest

from graph.constraints import AllowedValues, BudgetTotal, Exclusive, Verdict, verify
from graph.engine import DependencyGraph, Status

HOTEL_OPEN = frozenset({"October", "November", "December", "January", "February",
                        "March", "April", "May", "June"})
HIKE_SEASON = frozenset({"October", "November", "December", "January", "February", "March"})


@pytest.fixture
def trip():
    g = DependencyGraph()
    g.add_assumption("A1", "budget", 50000)
    g.add_assumption("A2", "month", "December")
    g.add_decision("D1", "hotel", ["A1", "A2"], 12000)
    g.add_decision("D2", "flight", ["A1"], 18000)
    g.add_decision("D3", "hiking day", ["A2"], "day 2")
    cs = [
        BudgetTotal("A1", ["D1", "D2", "D4"]),
        AllowedValues("D1", "A2", HOTEL_OPEN),
        AllowedValues("D3", "A2", HIKE_SEASON),
    ]
    return g, cs


def verdicts(results):
    return {r.node_id: r.verdict for r in results}


def test_budget_exactly_met_clears_stale(trip):
    g, cs = trip
    g.revise("A1", 30000)
    assert verdicts(verify(g, cs)) == {"D1": Verdict.VALID, "D2": Verdict.VALID}
    assert g.status("D1") == Status.ACTIVE and g.status("D2") == Status.ACTIVE


def test_budget_exceeded_flags_members(trip):
    g, cs = trip
    g.revise("A1", 20000)
    assert verdicts(verify(g, cs)) == {"D1": Verdict.VIOLATED, "D2": Verdict.VIOLATED}
    assert g.status("D3") == Status.ACTIVE


def test_new_decision_over_budget_is_flagged(trip):
    g, cs = trip
    g.revise("A1", 30000)
    verify(g, cs)
    g.add_decision("D4", "helicopter", ["A1"], 25000)
    assert verdicts(verify(g, cs, extra_nodes=["D4"])) == {"D4": Verdict.VIOLATED}
    assert g.status("D4") == Status.VIOLATED
    assert g.status("D1") == Status.ACTIVE


def test_retracted_decision_not_counted(trip):
    g, cs = trip
    g.revise("A1", 30000)
    verify(g, cs)
    g.add_decision("D4", "helicopter", ["A1"], 25000)
    verify(g, cs, extra_nodes=["D4"])
    g.retract("D4")
    g.revise("A2", "May")
    assert verdicts(verify(g, cs)) == {"D1": Verdict.VALID, "D3": Verdict.VIOLATED}
    assert g.status("D1") == Status.ACTIVE and g.status("D3") == Status.VIOLATED


def test_season_violation(trip):
    g, cs = trip
    g.revise("A2", "July")
    assert verdicts(verify(g, cs)) == {"D1": Verdict.VIOLATED, "D3": Verdict.VIOLATED}


def test_uncovered_assumption_is_unclear(trip):
    g, cs = trip
    g.revise("A1", 30000)
    res = verify(g, [BudgetTotal("A1", ["D1", "D2", "D4"])])
    assert verdicts(res) == {"D1": Verdict.UNCLEAR, "D2": Verdict.VALID}
    assert g.status("D1") == Status.STALE and g.status("D2") == Status.ACTIVE


def test_decision_without_constraint_is_unclear(trip):
    g, cs = trip
    g.add_decision("D5", "city tour", ["A1"])
    g.revise("A1", 30000)
    assert verdicts(verify(g, cs))["D5"] == Verdict.UNCLEAR
    assert g.status("D5") == Status.STALE


def test_exclusive_pair():
    g = DependencyGraph()
    g.add_assumption("A1", "budget", 50000)
    g.add_decision("D6", "train", ["A1"])
    g.add_decision("D7", "flight", ["A1"])
    cs = [Exclusive(["D6", "D7"])]
    assert verdicts(verify(g, cs, extra_nodes=["D6", "D7"])) == {
        "D6": Verdict.VIOLATED, "D7": Verdict.VIOLATED}
    g.retract("D6")
    assert verdicts(verify(g, cs, extra_nodes=["D7"])) == {"D7": Verdict.VALID}
    assert g.status("D7") == Status.ACTIVE