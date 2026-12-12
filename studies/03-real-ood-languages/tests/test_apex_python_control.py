"""Unit tests for Study 03 Matched Classical Python 3 Controls."""

import sys
import unittest
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks import apex_python_control as apc


class TestApexPythonControl(unittest.TestCase):
    def test_verify_all_12_controls_pass(self) -> None:
        rep = apc.verify_all()
        self.assertEqual(len(rep), 12)
        for tid, res in rep.items():
            self.assertTrue(res["passed"], f"{tid} failed: {res}")

    def test_wrong_answer_and_syntax_error_rejected(self) -> None:
        r1 = apc.evaluate_py_control("py_ta03_palindrome", "def solve(s): return False\n")
        self.assertFalse(r1["passed"])
        self.assertEqual(r1["error_type"], "WrongAnswer")

        r2 = apc.evaluate_py_control("py_ta03_palindrome", "def solve(s) return\n")
        self.assertFalse(r2["passed"])
        self.assertEqual(r2["error_type"], "SyntaxError")

        r3 = apc.evaluate_py_control("py_ta03_palindrome", "x = 1\n")
        self.assertFalse(r3["passed"])
        self.assertEqual(r3["error_type"], "MissingFunction")


if __name__ == "__main__":
    unittest.main()
