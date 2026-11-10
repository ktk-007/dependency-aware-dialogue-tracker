"""Hard cases end to end (offline engine, a fake chat model) plus the no-domain-words guard."""
import json, re, threading, unittest, urllib.request
from pathlib import Path
from darc2 import DarcSession

ROOT = Path(__file__).resolve().parents[1]


def run(lines):
    s = DarcSession()
    out = [s.observe(t) for t in lines]
    return s, out


def tags(s, i=-1):
    return {t["type"] for t in s.snapshot()["traces"][i]["tags"]}


class HardCases(unittest.TestCase):
    base = ["The budget is at most 1000 dollars.", "Alpha costs 900 dollars.", "Let's go with Alpha for the laptop."]

    def test_change_of_mind_makes_decision_violated(self):
        s, _ = run(self.base + ["I changed my mind, make the budget 700 dollars."])
        t = tags(s)
        self.assertIn("revised", t)
        self.assertIn("violated", t)

    def test_hedge_asks_and_changes_nothing(self):
        s, _ = run(self.base + ["Maybe make the budget 700 dollars."])
        sn = s.snapshot()
        self.assertTrue(sn["traces"][-1]["asks"])
        live = [n for n in sn["nodes"] if n["kind"] == "CONSTRAINT" and n["status"] == "active"]
        self.assertEqual(live[0]["bound"], 1000)

    def test_scoped_preference_coexists(self):
        s, _ = run(["I prefer Python.", "For this project, I want Java."])
        p = s.snapshot()["preferences"]
        self.assertEqual(sum(1 for x in p if x["status"] == "active"), 2)

    def test_preference_is_never_a_violation(self):
        s, _ = run(["I really don't like bulky laptops.", "Alpha weighs 3 kg."])
        self.assertEqual(s.snapshot()["counts"]["violated"], 0)


class Guard(unittest.TestCase):
    def test_no_domain_words_in_engine(self):
        banned = ["laptop", "flight", "hotel", "restaurant", "pizza", "ticket", "vacation", "recipe"]
        for f in (ROOT / "darc2").glob("*.py"):
            txt = f.read_text().lower()
            for w in banned:
                self.assertNotIn(w, txt, f"domain word '{w}' in {f.name}")


class Server(unittest.TestCase):
    def test_api_roundtrip(self):
        from darc2.server import serve
        srv, _ = serve("127.0.0.1", 0, backend="offline", block=False)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        def call(p, b=None):
            r = urllib.request.Request(f"http://127.0.0.1:{port}{p}", json.dumps(b).encode() if b is not None else None,
                                       {"Content-Type": "application/json"})
            return json.load(urllib.request.urlopen(r))
        c = call("/api/conversations", {})
        r = call(f"/api/conversations/{c['id']}/turn", {"text": "The limit is at most 10 units."})
        self.assertEqual(r["snapshot"]["counts"]["constraints"], 1)
        srv.shutdown()


if __name__ == "__main__":
    unittest.main()


class RecordedDemos(unittest.TestCase):
    def test_saved_demos_load_and_are_read_only(self):
        from pathlib import Path
        from darc2.server import App
        app = App("offline", "", "http://localhost:11434", "off", "")
        n = app.load_saved(Path(__file__).resolve().parent.parent / "ui" / "saved")
        self.assertGreaterEqual(n, 3)
        c = next(iter(app.convs.values()))
        d = app.detail(c)
        self.assertTrue(d["recorded"])
        self.assertTrue(d["snapshot"]["nodes"])
        with self.assertRaises(PermissionError):
            app.turn(c["id"], "hello", False)
