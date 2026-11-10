"""Replays real small-model slips (captured from Qwen 7B) and checks the engine repairs them."""
import json, unittest
from darc2.engine import DarcEngine

T1 = ("I want to buy a widget under 60000 rupees",
      {"operations": [{"op": "ADD", "kind": "CONSTRAINT", "attribute": "budget", "value": 60000, "unit": "rupees"}]})
T2 = ("I like lightweight ones",
      {"operations": [{"op": "HYPOTHESIZE", "kind": "PREFER", "subject": "widget", "attribute": "weight",
                       "value": "lightweight", "certainty": 0.8}]})
T3 = ("Actually make the budget 80000",
      {"operations": [{"op": "RETRACT", "kind": "CONSTRAINT", "target": "C1"},
                      {"op": "ADD", "kind": "FACT", "subject": "widget", "attribute": "max_budget", "value": 80000, "unit": "rupees"}]})


class Repair(unittest.TestCase):
    def run_turns(self, turns):
        e = DarcEngine(None, make_replies=False)
        for text, raw in turns:
            e.ingest(json.dumps(raw), text)
        return e

    def test_missing_comparator_taken_from_words(self):
        e = self.run_turns([T1])
        n = e.g.nodes["C1"]
        self.assertEqual((n.comparator, n.bound), ("<", 60000))

    def test_preference_filed_under_wrong_kind(self):
        e = self.run_turns([T1, T2])
        self.assertEqual(len(e.prefs.active()), 1)
        self.assertEqual(e.prefs.active()[0].value, "lightweight")

    def test_retract_plus_add_is_one_revision(self):
        e = self.run_turns([T1, T2, T3])
        c = e.g.nodes["C1"]
        self.assertEqual(c.bound, 80000)
        self.assertEqual(c.status.value.lower(), "active")
        self.assertEqual(len([n for n in e.g.nodes.values() if n.kind.value == "CONSTRAINT"]), 1)


if __name__ == "__main__":
    unittest.main()


class ItemPriceVsLimit(unittest.TestCase):
    def setUp(self):
        self.e = DarcEngine(None, make_replies=False)
        j = lambda t, ops: self.e.ingest(json.dumps({"operations": ops}), t)
        self.j = j
        j("my budget is 120,000", [{"op": "ADD", "kind": "CONSTRAINT", "subject": "widget", "attribute": "price",
                                    "comparator": "<", "bound": 120000, "unit": "rupees"}])

    def test_considered_item_over_budget_is_not_yet_a_violation(self):
        self.j("how about the Alpha", [{"op": "ADD", "kind": "DECISION", "attribute": "widget", "value": "Alpha",
                                        "stage": "CONSIDERED", "group": "widget"}])
        self.j("Alpha costs 200,000", [{"op": "ADD", "kind": "FACT", "subject": "Alpha", "attribute": "price",
                                        "value": 200000, "unit": "rupees"}])
        self.assertEqual(self.e.g.flags()["violated"], {})

    def test_selected_item_over_budget_is_flagged_and_budget_unchanged(self):
        self.j("how about the Alpha", [{"op": "ADD", "kind": "DECISION", "attribute": "widget", "value": "Alpha",
                                        "stage": "CONSIDERED", "group": "widget"}])
        self.j("I want to buy Alpha for 200,000",
               [{"op": "DECIDE", "kind": "DECISION", "attribute": "widget", "value": "Alpha", "stage": "SELECTED", "group": "widget"},
                {"op": "ADD", "kind": "FACT", "subject": "Alpha", "attribute": "price", "value": 200000, "unit": "rupees"}])
        v = self.e.g.flags()["violated"]
        self.assertTrue(v, "an over-budget selected item must be flagged")
        self.assertEqual(self.e.g.nodes["C1"].bound, 120000)

    def test_mistyped_number_asks(self):
        tr = self.e.ingest(json.dumps({"operations": []}), "I prefer the Beta for 300,00")
        self.assertTrue(any(a["type"] == "number_format" for a in tr.asks))


class Restatement(unittest.TestCase):
    def test_restating_the_limit_as_contradiction_is_ignored(self):
        e = DarcEngine(None, make_replies=False)
        e.ingest(json.dumps({"operations": [{"op": "ADD", "kind": "CONSTRAINT", "subject": "widget", "attribute": "price",
                                             "comparator": "<", "bound": 120000}]}), "my budget is 120000")
        tr = e.ingest(json.dumps({"operations": [{"op": "CONTRADICT", "kind": "CONSTRAINT", "target": "C1", "attribute": "price",
                                                  "comparator": "<", "bound": 120000, "aggregate": "none"}]}), "i want one with a dedicated card")
        self.assertEqual(e.g.nodes["C1"].status.value.lower(), "active")
        self.assertFalse(tr.asks)


class GuessedUnit(unittest.TestCase):
    def test_unit_never_said_is_dropped(self):
        e = DarcEngine(None, make_replies=False)
        e.ingest(json.dumps({"operations": [{"op": "ADD", "kind": "CONSTRAINT", "subject": "widget", "attribute": "price",
                                             "comparator": "<", "bound": 120000, "unit": "yen"}]}), "my budget is 120,000")
        self.assertIsNone(e.g.nodes["C1"].unit)

    def test_unit_the_user_said_is_kept(self):
        e = DarcEngine(None, make_replies=False)
        e.ingest(json.dumps({"operations": [{"op": "ADD", "kind": "CONSTRAINT", "subject": "widget", "attribute": "price",
                                             "comparator": "<", "bound": 500, "unit": "dollars"}]}), "under 500 dollars")
        self.assertEqual(e.g.nodes["C1"].unit, "dollars")


class ReplyMisattribution(unittest.TestCase):
    def test_reply_that_calls_an_item_price_the_budget_is_flagged(self):
        from darc2.reply import check_reply
        from darc2.verifier import NullVerifier
        e = DarcEngine(None, make_replies=False)
        j = lambda t, ops: e.ingest(json.dumps({"operations": ops}), t)
        j("my budget is 120000", [{"op": "ADD", "kind": "CONSTRAINT", "subject": "widget", "attribute": "price",
                                   "comparator": "<", "bound": 120000, "alias": "budget"}])
        j("I want to buy Alpha for 200000", [
            {"op": "DECIDE", "kind": "DECISION", "attribute": "widget", "value": "Alpha", "stage": "SELECTED", "group": "widget"},
            {"op": "ADD", "kind": "FACT", "subject": "Alpha", "attribute": "price", "value": 200000}])
        class V:
            def relations(self, pairs): return [{"entailment": 0.0, "neutral": 1.0, "contradiction": 0.0} for _ in pairs]
        e.verifier = V()
        from darc2.reply import _verify_with_nli
        class T: verifier = []
        bad = _verify_with_nli(e, T(), "Given your budget of 200000, Alpha is a great pick.")
        self.assertTrue(any("budget" in x for x in bad), bad)
        good = _verify_with_nli(e, T(), "Alpha at 200000 is above your budget of 120000.")
        self.assertFalse(good, good)


class ConvertedUnit(unittest.TestCase):
    def test_model_converted_number_keeps_no_stale_unit(self):
        e = DarcEngine(None, make_replies=False)
        e.ingest(json.dumps({"operations": [{"op": "ADD", "kind": "CONSTRAINT", "subject": "car", "attribute": "price",
                                             "comparator": "<", "bound": 1500000, "unit": "lakhs"}]}), "my budget is 15 lakhs")
        self.assertIsNone(e.g.nodes["C1"].unit)

    def test_unit_kept_when_number_matches(self):
        e = DarcEngine(None, make_replies=False)
        e.ingest(json.dumps({"operations": [{"op": "ADD", "kind": "CONSTRAINT", "subject": "car", "attribute": "price",
                                             "comparator": "<", "bound": 15, "unit": "lakhs"}]}), "my budget is 15 lakhs")
        self.assertEqual(e.g.nodes["C1"].unit, "lakhs")


class SelectDoesNotRetractAlternatives(unittest.TestCase):
    def test_select_beside_retract_is_dropped(self):
        from darc2.engine import DarcEngine as Engine
        from darc2.types import Proposal, Op, Kind, Diagnostic
        from darc2.repair import repair
        e = Engine(make_replies=False)
        e.g.turn = 1
        props = [Proposal(op=Op.DECIDE, kind=Kind.DECISION, attribute="item", value="Beta"),
                 Proposal(op=Op.RETRACT, kind=Kind.DECISION, target="D1", attribute="item")]
        diags = []
        out = repair(props, "let's go with Beta", e.g, diags)
        self.assertEqual([p.op for p in out], [Op.DECIDE])
        diags = []
        out = repair(props, "let's go with Beta and forget Alpha", e.g, diags)
        self.assertEqual(len(out), 2)
