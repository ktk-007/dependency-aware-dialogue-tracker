import pytest

from graph.engine import DependencyGraph, Status


@pytest.fixture
def trip():
    g = DependencyGraph()
    g.add_assumption("A1", "budget", 50000)
    g.add_assumption("A2", "month", "December")
    g.add_decision("D1", "hotel", ["A1", "A2"], 12000)
    g.add_decision("D2", "flight", ["A1"], 18000)
    g.add_decision("D3", "hiking day", ["A2"], "day 2")
    return g


def test_revise_marks_only_dependents(trip):
    assert set(trip.revise("A1", 30000)) == {"D1", "D2"}
    assert trip.status("D3") == Status.ACTIVE
    assert trip.status("A1") == Status.ACTIVE


def test_same_value_changes_nothing(trip):
    assert trip.revise("A1", 50000) == []
    assert all(trip.status(n) == Status.ACTIVE for n in trip.g.nodes)


def test_propagation_is_transitive(trip):
    trip.add_decision("D4", "spa package", ["D1"])
    assert set(trip.revise("A2", "July")) == {"D1", "D3", "D4"}


def test_confirm_restores_active(trip):
    trip.revise("A1", 30000)
    trip.confirm("D1")
    assert trip.status("D1") == Status.ACTIVE
    assert trip.status("D2") == Status.STALE


def test_retract_marks_dependents(trip):
    assert set(trip.retract("A2")) == {"D1", "D3"}
    assert trip.status("A2") == Status.RETRACTED


def test_violated_is_not_overwritten(trip):
    trip.mark_violated("D1")
    assert trip.revise("A1", 30000) == ["D2"]
    assert trip.status("D1") == Status.VIOLATED


def test_unknown_dependency_raises(trip):
    with pytest.raises(KeyError):
        trip.add_decision("D9", "x", ["Z"])
    assert "D9" not in trip.g


def test_duplicate_id_raises(trip):
    with pytest.raises(ValueError):
        trip.add_assumption("A1", "again", 1)


def test_history_records_old_values(trip):
    trip.revise("A1", 30000)
    trip.revise("A1", 20000)
    assert trip.node("A1").history == [50000, 30000]