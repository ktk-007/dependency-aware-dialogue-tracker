"""The seven failures from the project record's controlled trace, turned into regression tests.

Model outputs are replayed verbatim (ScriptedBackend), so the engine, schema and
validator are tested against the exact kind of messy output a small LLM produces.
"""
import unittest

from darc2 import DarcEngine, Kind, Status
from darc2.backends import ScriptedBackend

OUT = [
    # T1: constraint + facts
    '{"operations":[{"op":"ADD","kind":"CONSTRAINT","attribute":"cost","aggregate":"sum","comparator":"<=","bound":"1,000","unit":"usd"},'
    '{"op":"ADD","subject":"trip","attribute":"duration","value":"5 days"},{"op":"ADD","subject":"trip","attribute":"destination","value":"Lisbon"}]}',
    # T2: two alternatives (old engine summed them and attached unrelated constraints)
    'Here you go: {"operations":[{"op":"ADD","kind":"DECISION","attribute":"hotel","value":"Sea View","group":"hotel","stage":"OPTION"},'
    '{"op":"ADD","kind":"DECISION","attribute":"hotel","value":"City Inn","group":"hotel","stage":"OPTION"},'
    '{"op":"ADD","subject":"Sea View","attribute":"cost","value":700,"unit":"usd"},'
    '{"op":"ADD","subject":"City Inn","attribute":"cost","value":600,"unit":"usd"}]}',
    # T3: revision
    '{"operations":[{"op":"UPDATE","subject":"trip","attribute":"duration","value":"7 days"}]}',
    # T4: user states the opposite without a cue; model says ADD (old engine rejected it as stale)
    '{"operations":[{"op":"ADD","subject":"trip","attribute":"destination","value":"Porto"}]}',
    # T5: correction
    '{"operations":[{"op":"CORRECT","subject":"trip","attribute":"destination","value":"Porto"}]}',
    # T6: the operation the old parser silently discarded
    '{"operations":[{"op":"HYPOTHETICAL","subject":"trip","attribute":"duration","value":3,"unit":"days"}]}',
    # T7: retraction
    '{"operations":[{"op":"RETRACT","subject":"trip","attribute":"destination"}]}',
]
TEXT = ["budget 1000, 5 days in Lisbon", "hotel options", "make it 7 days", "the destination is Porto",
        "sorry, Porto I mean", "what if it were only 3 days", "forget the destination"]


class SevenTurnTrace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = DarcEngine(ScriptedBackend(OUT))
        cls.t = [cls.e.process_turn(x) for x in TEXT]

    def test_t2_alternatives_not_aggregated_and_not_cross_linked(self):
        info = list(self.t[1].flags["constraints"].values())[0]
        self.assertEqual(info["total"], 0)
        decisions = [n.id for n in self.e.g.nodes.values() if n.kind == Kind.DECISION]
        self.assertFalse([x for x in self.e.g.edges if x.dst in decisions and self.e.g.nodes[x.src].kind == Kind.CONSTRAINT])

    def test_t3_revision_recorded_with_history(self):
        n = next(n for n in self.e.g.nodes.values() if n.attribute == "duration" and n.status == Status.ACTIVE)
        self.assertEqual([h.value for h in n.history], [5, 7])

    def test_t4_contradiction_recorded_not_dropped(self):
        self.assertTrue(any(ev["op"] == "CONTRADICT" for ev in self.t[3].events))
        self.assertTrue(self.t[3].clarifications)
        claims = [n for n in self.e.g.nodes.values() if n.attribute == "destination"]
        self.assertEqual(sorted(str(n.value) for n in claims), ["Lisbon", "Porto"])   # nothing was overwritten
        # T5's "sorry, Porto I mean" then resolves the dispute in favour of Porto
        self.assertTrue(any(ev["op"] == "RESOLVE" for ev in self.t[4].events))

    def test_t5_reply_is_grounded_in_the_graph(self):
        r = self.t[4].reply
        self.assertIn("Porto", r)
        self.assertNotIn("Lisbon is", r)

    def test_t6_hypothetical_is_kept_separate_and_visible(self):
        h = [n for n in self.e.g.nodes.values() if n.status == Status.HYPOTHETICAL]
        self.assertEqual([n.value for n in h], [3])
        self.assertTrue(any(d.code == "op_alias" for d in self.t[5].diagnostics))
        dur = next(n for n in self.e.g.nodes.values() if n.attribute == "duration" and n.status == Status.ACTIVE)
        self.assertEqual(dur.value, 7)

    def test_t7_retraction_keeps_node_in_snapshot(self):
        snap = self.e.g.snapshot()
        statuses = {v["label"]: v["status"] for v in snap["nodes"].values() if "destination" in v["label"]}
        self.assertIn("RETRACTED", statuses.values())

    def test_every_turn_exposes_all_stages(self):
        for tr in self.t:
            d = tr.to_dict()
            for k in ("user_text", "raw_output", "proposals", "diagnostics", "events", "state_context", "reply"):
                self.assertIn(k, d)


if __name__ == "__main__":
    unittest.main()
