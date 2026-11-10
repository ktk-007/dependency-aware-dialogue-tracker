import tempfile
import unittest
from pathlib import Path

from eval.run_eval import main


class EvalSmoke(unittest.TestCase):
    def test_engine_beats_baselines_on_unseen_seed(self):
        with tempfile.TemporaryDirectory() as d:
            out = main(["--n", "8", "--seed", "99", "--out", str(Path(d) / "r.json")])
        r = out["results"]
        self.assertGreaterEqual(r["darc_gold"]["rate"], 0.98)
        self.assertGreaterEqual(r["darc_text"]["rate"], 0.95)
        self.assertLess(r["flat_kv"]["rate"], 0.5)
        self.assertLess(r["append_log"]["rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
