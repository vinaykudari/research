"""End-to-end verification of all 30 PotetoBench-30 reference solutions across Python, PotetoLang, and PotetoThon."""

from __future__ import annotations

import unittest

from benchmark.ref_potetolang import POTETOLANG_SOLUTIONS
from benchmark.ref_potetothon import POTETOTHON_SOLUTIONS
from benchmark.ref_python import PYTHON_SOLUTIONS
from benchmark.tasks import TASKS
from languages import potetolang, potetothon, python_runner


class TestReferenceSolutions(unittest.TestCase):
    def test_all_python_references(self) -> None:
        for task in TASKS:
            with self.subTest(task=task.id):
                res = python_runner.evaluate_tests(PYTHON_SOLUTIONS[task.id], list(task.all_tests))
                self.assertTrue(res["passed"], f"Python ref failed on {task.id}: {res}")

    def test_all_potetolang_references(self) -> None:
        for task in TASKS:
            with self.subTest(task=task.id):
                res = potetolang.evaluate_tests(POTETOLANG_SOLUTIONS[task.id], list(task.all_tests))
                self.assertTrue(res["passed"], f"PotetoLang ref failed on {task.id}: {res}")

    def test_all_potetothon_full_references(self) -> None:
        for task in TASKS:
            with self.subTest(task=task.id):
                res = potetothon.evaluate_tests(POTETOTHON_SOLUTIONS[task.id], list(task.all_tests), mode="full")
                self.assertTrue(res["passed"], f"PotetoThon ref failed on {task.id}: {res}")


if __name__ == "__main__":
    unittest.main()
