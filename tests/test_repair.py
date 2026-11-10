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
