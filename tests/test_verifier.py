"""The neural verifier is exercised through a stand-in scorer: these tests prove the wiring, thresholds and fallbacks.
Real DeBERTa quality is measured by eval/verifier_eval.py on a machine that has the weights."""
import unittest

import darc2
from darc2 import DarcEngine
from darc2.backends import HeuristicBackend, ScriptedBackend
from darc2.verifier import NullVerifier, decide_act, sentence_of


class FakeVerifier:
    """Scores by a tiny scripted table. Test-only; nothing like this ships in darc2/."""
    name = "fake"

    def __init__(self, act=None, contradict=()):
        self.act, self.contradict, self.seen = act or {}, set(contradict), []

    def acts(self, text, earlier=None):
        self.seen.append(("act", text))
        for key, label in self.act.items():
            if key in text:
                scores = {"change": 0.05, "correction": 0.05, "hedge": 0.05, "firm": 0.05}
                scores[label] = 0.85
                return {"source": "fake", "scores": scores}
        return {"source": "fake", "scores": {"change": 0.25, "correction": 0.25, "hedge": 0.25, "firm": 0.25}}

    def relations(self, pairs):
        out = []
        for prem, hyp in pairs:
            c = 0.97 if any(a in prem and b in hyp or b in prem and a in hyp for a, b in self.contradict) else 0.02
            out.append({"entailment": 0.01, "neutral": 1 - c - 0.01, "contradiction": c})
        return out

    def relation(self, p, h):
        return self.relations([(p, h)])[0]


def ops(*items):
    return {"operations": list(items)}


class VerifierWiring(unittest.TestCase):
    def test_decide_act_needs_confidence_and_margin(self):
        self.assertEqual(decide_act({"scores": {"change": 0.8, "correction": 0.1, "hedge": 0.05, "firm": 0.05}})[0], "change")
        self.assertIsNone(decide_act({"scores": {"change": 0.4, "correction": 0.35, "hedge": 0.15, "firm": 0.1}})[0])
        self.assertIsNone(decide_act(None)[0])

    def test_verifier_label_replaces_regex_cues(self):
        # no cue word anywhere: regex alone would call this a CONTRADICT; the verifier says it is a deliberate change
        v = FakeVerifier(act={"reconsidered": "change"})
        e = DarcEngine(ScriptedBackend([
            ops({"op": "ADD", "kind": "FACT", "subject": "plan", "attribute": "length", "value": 5, "unit": "days"}),
            ops({"op": "ADD", "kind": "FACT", "subject": "plan", "attribute": "length", "value": 8, "unit": "days", "evidence": "reconsidered it all"}),
        ]), verifier=v, make_replies=False)
        e.process_turn("The plan length is 5 days.")
        tr = e.process_turn("reconsidered it all, 8 days")
        self.assertEqual([x["op"] for x in tr.events], ["REVISE"])
        self.assertEqual(tr.kind, "change_of_mind")
        self.assertTrue(any(r["task"] == "act" and r["label"] == "change" for r in tr.verifier))

    def test_without_verifier_the_same_message_is_a_contradiction_and_asks(self):
        e = DarcEngine(ScriptedBackend([
            ops({"op": "ADD", "kind": "FACT", "subject": "plan", "attribute": "length", "value": 5, "unit": "days"}),
            ops({"op": "ADD", "kind": "FACT", "subject": "plan", "attribute": "length", "value": 8, "unit": "days", "evidence": "eight days"}),
        ]), make_replies=False)
        e.process_turn("The plan length is 5 days.")
        tr = e.process_turn("eight days")
        self.assertEqual(tr.kind, "contradiction")
        self.assertEqual(tr.asks[0]["type"], "contradiction")

    def test_verifier_hedge_turns_a_change_into_a_question(self):
        v = FakeVerifier(act={"wondering": "hedge"})
        e = DarcEngine(ScriptedBackend([
            ops({"op": "ADD", "kind": "FACT", "subject": "plan", "attribute": "length", "value": 5, "unit": "days"}),
            ops({"op": "REVISE", "kind": "FACT", "subject": "plan", "attribute": "length", "value": 8, "unit": "days", "evidence": "wondering about eight"}),
        ]), verifier=v, make_replies=False)
        e.process_turn("The plan length is 5 days.")
        tr = e.process_turn("wondering about eight")
        self.assertEqual(tr.kind, "ambiguous")
        self.assertEqual(e.g.find("plan", "length")[0].value, 5)          # committed value untouched

    def test_semantic_conflict_between_items_becomes_a_tracked_edge(self):
        v = FakeVerifier(contradict=[("meat-free", "steak")])
        e = DarcEngine(ScriptedBackend([
            ops({"op": "ADD", "kind": "FACT", "subject": "guest", "attribute": "diet", "value": "meat-free"}),
            ops({"op": "DECIDE", "kind": "DECISION", "attribute": "main", "value": "steak", "stage": "SELECTED"}),
        ]), verifier=v, make_replies=False)
        e.process_turn("The guest eats a meat-free diet.")
        tr = e.process_turn("Order the steak.")
        self.assertTrue(any(x.relation == "conflicts_with" for x in e.g.edges))
        self.assertTrue(tr.flags["conflicts"])
        self.assertTrue(tr.impact["newly_violated"])
        self.assertTrue(any(r["task"] == "conflict" for r in tr.verifier))

    def test_preference_mismatch_is_soft_never_a_violation(self):
        v = FakeVerifier(contradict=[("dislikes bulky", "bulky")])
        e = DarcEngine(ScriptedBackend([
            ops({"op": "PREFER", "value": "bulky devices", "polarity": "negative"}),
            ops({"op": "DECIDE", "kind": "DECISION", "attribute": "device", "value": "bulky tower", "stage": "SELECTED"}),
        ]), verifier=FakeVerifier(contradict=[("dislikes bulky devices", "bulky tower")]), make_replies=False)
        e.process_turn("I dislike bulky devices.")
        tr = e.process_turn("Take the bulky tower.")
        self.assertEqual(e.prefs.active()[0].mismatch, ["D1"])
        self.assertFalse(tr.impact["newly_violated"])                    # a preference is not a constraint
        self.assertIn("preference mismatch", {t["type"] for t in tr.tags})

    def test_reply_contradicting_state_fails_and_is_regenerated(self):
        v = FakeVerifier(contradict=[("must be at most 100", "at most 500")])
        replies = iter(["Great, the limit is at most 500 dollars.", "Done, I have kept your limit in place."])

        def bot(messages):
            return next(replies)
        s = darc2.wrap(bot, verifier=v, extractor=ScriptedBackend([
            ops({"op": "ADD", "kind": "CONSTRAINT", "subject": "_", "attribute": "*", "comparator": "<=", "bound": 100, "unit": "dollars", "aggregate": "sum", "alias": "limit"})]))
        r = s.turn("The limit is at most 100 dollars.")
        self.assertEqual(r.source, "llm (regenerated once)")
        self.assertTrue(any("contradicts tracked state" in n for n in r.notes))

    def test_sentence_of_is_structural(self):
        e = DarcEngine(ScriptedBackend([ops({"op": "ADD", "kind": "FACT", "subject": "plan", "attribute": "length", "value": 5, "unit": "days"})]), make_replies=False)
        e.process_turn("x")
        self.assertEqual(sentence_of(next(iter(e.g.nodes.values()))), "The plan's length is 5 days.")

    def test_null_verifier_changes_nothing(self):
        self.assertIsInstance(DarcEngine(None).verifier, NullVerifier)


if __name__ == "__main__":
    unittest.main()
