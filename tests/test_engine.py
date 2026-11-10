"""Deterministic regression tests for the V2 engine. Run: python -m unittest discover -s tests -v"""
import json
import unittest

from darc2 import DarcEngine, Kind, Status
from darc2.schema import parse_operations
from darc2.types import Stage


def run(e, ops, text=""):
    return e.ingest(json.dumps({"operations": ops}), text)


def node(e, subj, attr, kinds=(Kind.FACT, Kind.ASSUMPTION), statuses=None):
    for n in e.g.nodes.values():
        if n.kind in kinds and n.attribute == attr and n.subject == subj and (statuses is None or n.status in statuses):
            return n


def stale_labels(tr):
    return {tr_id for tr_id in tr.flags["stale"]}


class SchemaNeverDropsSilently(unittest.TestCase):
    def test_hypothetical_alias_is_mapped_not_dropped(self):
        props, diags = parse_operations('{"operations":[{"op":"HYPOTHETICAL","subject":"s","attribute":"a","value":9}]}')
        self.assertEqual(len(props), 1)
        self.assertEqual(props[0].op.value, "HYPOTHESIZE")
        self.assertTrue(any(d.code == "op_alias" for d in diags))

    def test_unknown_op_is_rejected_with_reason(self):
        props, diags = parse_operations('[{"op":"TELEPORT","attribute":"a","value":1}]')
        self.assertEqual(props, [])
        self.assertEqual(diags[0].code, "unknown_op")

    def test_garbage_is_reported(self):
        props, diags = parse_operations("I think the user wants to change the date.")
        self.assertEqual(props, [])
        self.assertEqual(diags[0].code, "unparseable_output")

    def test_prose_and_fences_around_json(self):
        raw = 'Sure!\n```json\n{"operations":[{"op":"ADD","subject":"x","attribute":"y","value":"5,000 dollars"}]}\n```'
        props, _ = parse_operations(raw)
        self.assertEqual((props[0].value, props[0].unit), (5000, "dollars"))

    def test_every_operation_accounted_for(self):
        raw = [{"op": "ADD", "attribute": "a", "value": 1}, {"op": "NOPE", "attribute": "b"},
               {"op": "update", "attribute": "a", "value": 2}, "not-an-object", {"attribute": "z"}]
        props, diags = parse_operations(raw)
        rejected = [d for d in diags if d.level == "reject"]
        self.assertEqual(len(props) + len(rejected), len(raw))


class Transitions(unittest.TestCase):
    def setUp(self):
        self.e = DarcEngine(make_replies=False)

    def test_revision_keeps_history_and_marks_dependents_stale_until_confirmed(self):
        e = self.e
        run(e, [{"op": "ADD", "subject": "plan", "attribute": "length", "value": 5, "unit": "units"}])
        run(e, [{"op": "DECIDE", "kind": "DECISION", "attribute": "route", "value": "R1",
                 "depends_on": ["plan.length"]}])
        tr = run(e, [{"op": "REVISE", "subject": "plan", "attribute": "length", "value": 8, "unit": "units"}], "change it")
        f = node(e, "plan", "length")
        self.assertEqual([h.value for h in f.history], [5, 8])
        d = [n for n in e.g.nodes.values() if n.kind == Kind.DECISION][0]
        self.assertIn(d.id, tr.flags["stale"])
        tr = run(e, [{"op": "CONFIRM", "kind": "DECISION", "attribute": "route", "value": "R1"}], "still good")
        self.assertNotIn(d.id, tr.flags["stale"])

    def test_correction_marks_old_value_wrong(self):
        e = self.e
        run(e, [{"op": "ADD", "subject": "s", "attribute": "a", "value": 10}])
        run(e, [{"op": "CORRECT", "subject": "s", "attribute": "a", "value": 12}])
        n = node(e, "s", "a")
        self.assertEqual(n.value, 12)
        self.assertTrue(n.history[0].wrong)

    def test_contradiction_preserves_both_and_asks(self):
        e = self.e
        run(e, [{"op": "ADD", "subject": "s", "attribute": "a", "value": 10}], "s a is 10")
        tr = run(e, [{"op": "ADD", "subject": "s", "attribute": "a", "value": 20}], "s a is 20")
        claims = [n for n in e.g.nodes.values() if n.attribute == "a"]
        self.assertEqual(sorted(n.value for n in claims), [10, 20])
        self.assertTrue(all(n.status == Status.DISPUTED for n in claims))
        self.assertTrue(tr.clarifications)
        run(e, [{"op": "CONFIRM", "subject": "s", "attribute": "a", "value": 20}], "20 is right")
        live = [n for n in e.g.nodes.values() if n.attribute == "a" and n.status == Status.ACTIVE]
        self.assertEqual([n.value for n in live], [20])

    def test_same_turn_conflict_is_contradiction_even_with_change_cue(self):
        e = self.e
        tr = run(e, [{"op": "ADD", "subject": "s", "attribute": "a", "value": 1},
                     {"op": "ADD", "subject": "s", "attribute": "a", "value": 2}], "now it is 1 and it is 2")
        self.assertEqual(len([n for n in e.g.nodes.values() if n.status == Status.DISPUTED]), 2)

    def test_retraction_keeps_node_and_stales_dependents(self):
        e = self.e
        run(e, [{"op": "ADD", "subject": "s", "attribute": "a", "value": 1}])
        run(e, [{"op": "DECIDE", "kind": "DECISION", "attribute": "t", "value": "X", "depends_on": ["s.a"]}])
        tr = run(e, [{"op": "RETRACT", "subject": "s", "attribute": "a"}])
        self.assertEqual(node(e, "s", "a").status, Status.RETRACTED)
        self.assertEqual(len(tr.flags["stale"]), 1)

    def test_revise_without_target_is_recorded_as_add(self):
        e = self.e
        tr = run(e, [{"op": "REVISE", "subject": "s", "attribute": "a", "value": 3}])
        self.assertEqual(node(e, "s", "a").value, 3)
        self.assertTrue(any(d["from"] == "REVISE" and d["to"] == "ADD" for d in tr.decisions))

    def test_duplicate_add_is_a_noop(self):
        e = self.e
        run(e, [{"op": "ADD", "subject": "s", "attribute": "a", "value": 3}])
        tr = run(e, [{"op": "ADD", "subject": "s", "attribute": "a", "value": 3}])
        self.assertEqual(node(e, "s", "a").version, 1)
        self.assertTrue(any(d.code == "duplicate_add" for d in tr.diagnostics))

    def test_transitive_staleness(self):
        e = self.e
        run(e, [{"op": "ADD", "subject": "s", "attribute": "a", "value": 1}])
        run(e, [{"op": "ADD", "subject": "s", "attribute": "b", "value": 2, "depends_on": ["s.a"]}])
        run(e, [{"op": "ADD", "subject": "s", "attribute": "c", "value": 3, "depends_on": ["s.b"]}])
        tr = run(e, [{"op": "REVISE", "subject": "s", "attribute": "a", "value": 9}])
        self.assertEqual({e.g.nodes[i].attribute for i in tr.flags["stale"]}, {"b", "c"})

    def test_cycles_are_refused(self):
        e = self.e
        run(e, [{"op": "ADD", "subject": "s", "attribute": "a", "value": 1}])
        run(e, [{"op": "ADD", "subject": "s", "attribute": "b", "value": 2, "depends_on": ["s.a"]}])
        tr = run(e, [{"op": "LINK", "subject": "s", "attribute": "a", "depends_on": ["s.b"]}])
        self.assertTrue(any(d.code == "dependency_rejected" for d in tr.diagnostics))


class ConstraintsAndAlternatives(unittest.TestCase):
    def setUp(self):
        self.e = DarcEngine(make_replies=False)
        run(self.e, [{"op": "ADD", "kind": "CONSTRAINT", "attribute": "cost", "aggregate": "sum",
                      "comparator": "<=", "bound": 300, "unit": "usd"}])
        run(self.e, [{"op": "ADD", "kind": "DECISION", "attribute": "venue", "value": "A", "group": "venue", "stage": "CONSIDERED"},
                     {"op": "ADD", "kind": "DECISION", "attribute": "venue", "value": "B", "group": "venue", "stage": "CONSIDERED"},
                     {"op": "ADD", "subject": "A", "attribute": "cost", "value": 180, "unit": "usd"},
                     {"op": "ADD", "subject": "B", "attribute": "cost", "value": 250, "unit": "usd"}])

    def total(self):
        return list(self.e.g.flags()["constraints"].values())[0]

    def test_alternatives_are_not_summed(self):
        self.assertEqual(self.total()["total"], 0)
        self.assertTrue(self.total()["ok"])

    def test_selecting_one_counts_only_that_option(self):
        run(self.e, [{"op": "DECIDE", "kind": "DECISION", "attribute": "venue", "value": "B"}])
        self.assertEqual(self.total()["total"], 250)
        run(self.e, [{"op": "DECIDE", "kind": "DECISION", "attribute": "venue", "value": "A"}])
        self.assertEqual(self.total()["total"], 180)           # exclusive group: B displaced, not added
        b = [n for n in self.e.g.nodes.values() if n.kind == Kind.DECISION and n.value == "B"][0]
        self.assertEqual(b.stage, Stage.CONSIDERED)

    def test_non_exclusive_selection_sums_and_violates(self):
        for v in ("A", "B"):
            run(self.e, [{"op": "DECIDE", "kind": "DECISION", "attribute": "venue", "value": v, "exclusive": False}])
        self.assertEqual(self.total()["total"], 430)
        self.assertFalse(self.total()["ok"])

    def test_revising_cost_of_selected_option_breaks_constraint(self):
        run(self.e, [{"op": "DECIDE", "kind": "DECISION", "attribute": "venue", "value": "B"}])
        tr = run(self.e, [{"op": "REVISE", "subject": "B", "attribute": "cost", "value": 320, "unit": "usd"}])
        self.assertTrue(tr.impact["newly_violated"])
        self.assertTrue(any(i.stage == Stage.SELECTED for i in self.e.g.nodes.values() if i.kind == Kind.DECISION and i.id in tr.flags["stale"]))

    def test_unrelated_decision_is_not_dragged_in(self):
        run(self.e, [{"op": "DECIDE", "kind": "DECISION", "attribute": "colour", "value": "red"}])
        tr = run(self.e, [{"op": "REVISE", "subject": "A", "attribute": "cost", "value": 1, "unit": "usd"}])
        red = [n for n in self.e.g.nodes.values() if n.value == "red"][0]
        self.assertNotIn(red.id, tr.flags["stale"])
        self.assertFalse([x for x in self.e.g.edges if x.dst == red.id])

    def test_unit_mismatch_is_reported_not_summed(self):
        run(self.e, [{"op": "ADD", "subject": "q", "attribute": "cost", "value": 99999, "unit": "eur"}])
        info = self.total()
        self.assertTrue(any("unit" in w for w in info["warnings"]))


class Hypotheticals(unittest.TestCase):
    def test_hypothetical_never_touches_committed_state_and_previews_impact(self):
        e = DarcEngine(make_replies=False)
        run(e, [{"op": "ADD", "kind": "CONSTRAINT", "subject": "p", "attribute": "w", "comparator": "<=", "bound": 10, "unit": "kg"},
                {"op": "ADD", "subject": "p", "attribute": "w", "value": 8, "unit": "kg"}])
        tr = run(e, [{"op": "HYPOTHETICAL", "subject": "p", "attribute": "w", "value": 12, "unit": "kg"}], "what if w were 12")
        self.assertEqual(node(e, "p", "w", statuses=(Status.ACTIVE,)).value, 8)
        self.assertEqual(len(tr.whatif[0]["constraints_broken"]), 1)
        self.assertFalse(tr.flags["violated"])
        run(e, [{"op": "CONFIRM", "subject": "p", "attribute": "w", "value": 12}], "go with that")
        self.assertEqual(node(e, "p", "w", statuses=(Status.ACTIVE,)).value, 12)
        self.assertTrue(e.g.flags()["violated"])


class GroundedReply(unittest.TestCase):
    class Liar:
        name = "liar"
        def propose(self, *a, **k):
            return ""
        def reply(self, user_text, state_text, summary, chat=None):
            return "Great, the length is still 5, nothing else to do."

    def test_reply_repeating_superseded_value_is_replaced(self):
        e = DarcEngine(self.Liar())
        run(e, [{"op": "ADD", "subject": "s", "attribute": "length", "value": 5}])
        e.backend = self.Liar()
        e.make_replies = True
        tr = e.ingest(json.dumps([{"op": "REVISE", "subject": "s", "attribute": "length", "value": 8}]), "change it to 8")
        self.assertIn("template", tr.reply_source)
        self.assertNotIn("still 5", tr.reply)
        self.assertIn("8", tr.reply)


class ChangeFraming(unittest.TestCase):
    class Good:
        name = "good"
        def propose(self, *a, **k):
            return ""
        def reply(self, user_text, state_text, summary, chat=None):
            return "Done: the length changed from 5 to 8."

    def test_old_value_is_fine_when_framed_as_a_change(self):
        e = DarcEngine(None, make_replies=False)
        run(e, [{"op": "ADD", "subject": "s", "attribute": "length", "value": 5}])
        e.backend, e.make_replies = self.Good(), True
        tr = e.ingest(json.dumps([{"op": "REVISE", "subject": "s", "attribute": "length", "value": 8}]), "make it 8")
        self.assertEqual(tr.reply_source, "llm")
        self.assertTrue(tr.reply_check["ok"])


if __name__ == "__main__":
    unittest.main()
