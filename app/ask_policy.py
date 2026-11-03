"""Ask policy: decides how to respond after applying ops."""
from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from graph.tracker import Report
    from graph.engine import DependencyGraph
    from graph.constraints import Verdict


class Policy(str, Enum):
    SILENT = "silent"               # update silently, no question
    UPDATE_THEN_ASK = "update_then_ask"  # update, then ask about broken nodes
    ASK_BEFORE = "ask_before"       # unclear / conflicting, ask first


def decide(report: "Report", graph: "DependencyGraph") -> tuple[Policy, list[str]]:
    """Return (policy, list_of_node_ids_to_ask_about)."""
    from graph.constraints import Verdict  # local to avoid circular
    from graph.engine import Status

    violated = [r.node_id for r in report.results if r.verdict == Verdict.VIOLATED]
    unclear = [r.node_id for r in report.results if r.verdict == Verdict.UNCLEAR]
    stale = report.newly_stale

    if report.errors:
        return Policy.ASK_BEFORE, []

    if violated:
        return Policy.UPDATE_THEN_ASK, violated

    if stale and not violated:
        # stale but not yet violated – prompt user before blindly keeping
        return Policy.UPDATE_THEN_ASK, stale

    if unclear:
        return Policy.ASK_BEFORE, unclear

    return Policy.SILENT, []


def format_question(policy: Policy, node_ids: list[str], graph: "DependencyGraph") -> str:
    """Generate a natural question for the user."""
    if policy == Policy.SILENT or not node_ids:
        return ""

    nodes = []
    for nid in node_ids:
        try:
            n = graph.node(nid)
            nodes.append(f"**{n.label}** ({nid}={n.value})")
        except KeyError:
            nodes.append(nid)

    items = ", ".join(nodes)

    if policy == Policy.UPDATE_THEN_ASK:
        return (
            f"\u26a0\ufe0f This change affects: {items}. "
            "Would you like to keep, revise, or remove these?"
        )
    else:  # ASK_BEFORE
        return (
            f"\U0001f914 I'm not sure how this affects: {items}. "
            "Could you clarify?"
        )
