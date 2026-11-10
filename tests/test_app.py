import unittest
from pathlib import Path

APP = str(Path(__file__).resolve().parent.parent / "app.py")

try:
    from streamlit.testing.v1 import AppTest
except Exception:  # streamlit not installed: the engine tests still run
    AppTest = None


@unittest.skipIf(AppTest is None, "streamlit not installed")
class AppSmoke(unittest.TestCase):
    def test_app_runs_and_plays_demo(self):
        at = AppTest.from_file(APP, default_timeout=60).run()
        self.assertFalse(at.exception, at.exception)
        # press "Play all" in the sidebar
        [b for b in at.sidebar.button if b.label == "Play all"][0].click()
        at.run()
        self.assertFalse(at.exception, at.exception)
        self.assertGreaterEqual(len(at.session_state["engine"].traces), 9)
        flags = at.session_state["engine"].g.flags()
        self.assertTrue(at.session_state["engine"].g.nodes)

    def test_chat_input(self):
        at = AppTest.from_file(APP, default_timeout=60).run()
        at.chat_input[0].set_value("The budget is at most 100 dollars.").run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(len(at.session_state["engine"].traces), 1)


if __name__ == "__main__":
    unittest.main()
