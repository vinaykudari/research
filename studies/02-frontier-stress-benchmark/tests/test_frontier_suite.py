"""Unit tests for `languages.python_eval` and `benchmarks.frontier_suite`."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks import frontier_suite as fs
from harness.screener import load_candidate_items
from languages import python_eval as py_eval


class TestPythonEval(unittest.TestCase):
    """Tests for the isolated subprocess Python 3 evaluator."""

    def test_passing_solution_schema(self) -> None:
        src = "def solve(x):\n    return x * 2\n"
        tests = [((3,), 6), ((0,), 0), ((-5,), -10)]
        res = py_eval.evaluate_tests(src, tests)
        self.assertTrue(res["passed"])
        self.assertEqual(res["num_passed"], 3)
        self.assertEqual(res["num_total"], 3)
        self.assertIsNone(res["error_type"])
        self.assertIsNone(res["error_message"])
        self.assertIsNone(res["first_failure"])

    def test_syntax_error(self) -> None:
        src = "def solve(x)\n    return x\n"
        tests = [((1,), 1), ((2,), 2)]
        res = py_eval.evaluate_tests(src, tests)
        self.assertFalse(res["passed"])
        self.assertEqual(res["num_passed"], 0)
        self.assertEqual(res["num_total"], 2)
        self.assertEqual(res["error_type"], "SyntaxError")
        self.assertIsNotNone(res["error_message"])
        self.assertIsNotNone(res["first_failure"])
        self.assertEqual(res["first_failure"]["error_type"], "SyntaxError")

    def test_runtime_error_and_partial_pass(self) -> None:
        src = "def solve(x):\n    return 10 // x\n"
        tests = [((2,), 5), ((0,), 0), ((5,), 2)]
        res = py_eval.evaluate_tests(src, tests)
        self.assertFalse(res["passed"])
        self.assertEqual(res["num_passed"], 2)
        self.assertEqual(res["num_total"], 3)
        self.assertEqual(res["error_type"], "ZeroDivisionError")
        self.assertIsNotNone(res["error_message"])
        self.assertIsNotNone(res["first_failure"])
        self.assertEqual(res["first_failure"]["test_index"], 1)
        self.assertEqual(res["first_failure"]["error_type"], "ZeroDivisionError")

    def test_missing_solve_function(self) -> None:
        src = "def other(x):\n    return x\n"
        res = py_eval.evaluate_tests(src, [((1,), 1)])
        self.assertFalse(res["passed"])
        self.assertEqual(res["num_passed"], 0)
        self.assertEqual(res["num_total"], 1)
        self.assertEqual(res["error_type"], "NameError")
        self.assertIsNotNone(res["error_message"])

    def test_wrong_answer_error_type(self) -> None:
        src = "def solve(x):\n    return x + 1\n"
        tests = [((1,), 2), ((2,), 99), ((3,), 4)]
        res = py_eval.evaluate_tests(src, tests)
        self.assertFalse(res["passed"])
        self.assertEqual(res["num_passed"], 2)
        self.assertEqual(res["num_total"], 3)
        self.assertEqual(res["error_type"], "WrongAnswer")
        self.assertIsNotNone(res["error_message"])
        self.assertIsNotNone(res["first_failure"])
        self.assertEqual(res["first_failure"]["test_index"], 1)
        self.assertEqual(res["first_failure"]["expected"], 99)
        self.assertEqual(res["first_failure"]["actual"], 3)
        self.assertEqual(res["first_failure"]["error_type"], "WrongAnswer")

    def test_strict_bool_vs_int_equality(self) -> None:
        self.assertFalse(py_eval.strict_equal(True, 1))
        self.assertFalse(py_eval.strict_equal(False, 0))
        self.assertFalse(py_eval.strict_equal([True, False], [1, 0]))
        self.assertFalse(py_eval.strict_equal([1, 2], (1, 2)))
        self.assertTrue(py_eval.strict_equal([True, False], [True, False]))

        src_bool = "def solve(x):\n    return [True, False]\n"
        res = py_eval.evaluate_tests(src_bool, [((0,), [1, 0])])
        self.assertFalse(res["passed"])
        self.assertEqual(res["num_passed"], 0)
        self.assertEqual(res["error_type"], "WrongAnswer")

        src_int = "def solve(x):\n    return 1\n"
        res2 = py_eval.evaluate_tests(src_int, [((0,), True)])
        self.assertFalse(res2["passed"])
        self.assertEqual(res2["error_type"], "WrongAnswer")

    def test_infinite_loop_timeout(self) -> None:
        src = "def solve(x):\n    while True:\n        pass\n"
        res = py_eval.evaluate_tests(src, [((1,), 1)], timeout_s=0.3)
        self.assertFalse(res["passed"])
        self.assertEqual(res["num_passed"], 0)
        self.assertEqual(res["num_total"], 1)
        self.assertEqual(res["error_type"], "TimeoutError")
        self.assertIn("timed out", res["error_message"].lower())
        self.assertIsNotNone(res["first_failure"])
        self.assertEqual(res["first_failure"]["error_type"], "TimeoutError")

    def test_input_mutation_does_not_leak_between_runs(self) -> None:
        src = (
            "COUNT = 0\n"
            "def solve(xs):\n"
            "    global COUNT\n"
            "    COUNT += 1\n"
            "    xs.append(99)\n"
            "    return [COUNT, len(xs)]\n"
        )
        raw_arg = [1, 2]
        tests = [((raw_arg,), [1, 3]), ((raw_arg,), [1, 3])]
        res = py_eval.evaluate_tests(src, tests)
        self.assertTrue(res["passed"])
        self.assertEqual(raw_arg, [1, 2])


class TestFrontierSuiteStructure(unittest.TestCase):
    """Tests for the 32-task OOD manifest + 22-task matched Python control suite."""

    def test_exact_32_core_ood_tasks_8_per_pillar(self) -> None:
        self.assertEqual(tuple(fs.FRONTIER_MANIFEST.keys()), ("markov", "ca_sync", "grid2d", "deep_trace"))
        all_task_ids: list[str] = []
        for pillar, entries in fs.FRONTIER_MANIFEST.items():
            self.assertEqual(len(entries), 8, f"Pillar {pillar} must have exactly 8 tasks")
            for cand_id, task_id in entries:
                task = fs.get_ood_task(cand_id, task_id)
                self.assertEqual(task.id, task_id)
                self.assertEqual(fs.PILLAR_BY_TASK[task_id], pillar)
                self.assertEqual(fs.CORE_PILLAR_BY_TASK[task_id], pillar)
                all_task_ids.append(task_id)
        self.assertEqual(len(all_task_ids), 32)
        self.assertEqual(len(set(all_task_ids)), 32)
        self.assertEqual(len(fs.CORE_PILLAR_BY_TASK), 32)

    def test_exact_22_matched_python_controls(self) -> None:
        self.assertEqual(len(fs.PYTHON_CONTROL_TASKS), 22)
        ctrl_ids = [t.id for t in fs.PYTHON_CONTROL_TASKS]
        self.assertEqual(len(set(ctrl_ids)), 22)

        by_paired_pillar: dict[str, list[str]] = {}
        for t in fs.PYTHON_CONTROL_TASKS:
            self.assertEqual(t.id, f"py__{t.paired_task_id}")
            self.assertEqual(fs.PILLAR_BY_TASK[t.id], "python_ctrl")
            self.assertEqual(fs.CORE_PILLAR_BY_TASK[t.paired_task_id], t.paired_pillar)
            by_paired_pillar.setdefault(t.paired_pillar, []).append(t.paired_task_id)

            # Verify exact test identity with the paired OOD task
            paired_task = fs.get_ood_task(t.paired_candidate, t.paired_task_id)
            self.assertEqual(t.public_tests, paired_task.public_tests)
            self.assertEqual(t.hidden_tests, paired_task.hidden_tests)
            self.assertEqual(len(t.public_tests), 2)
            self.assertEqual(len(t.hidden_tests), 5)
            self.assertEqual(len(t.all_tests), 7)

            # Verify param_name convention
            if t.paired_pillar in ("markov", "ca_sync"):
                self.assertEqual(t.param_name, "s")
            else:
                self.assertEqual(t.param_name, "nums")

        self.assertEqual(len(by_paired_pillar["markov"]), 8)
        self.assertEqual(len(by_paired_pillar["ca_sync"]), 6)
        self.assertEqual(len(by_paired_pillar["grid2d"]), 8)
        self.assertNotIn("deep_trace", by_paired_pillar)
        self.assertNotIn("sync01_firing_squad_fssp", by_paired_pillar["ca_sync"])
        self.assertNotIn("sync04_generalized_fssp", by_paired_pillar["ca_sync"])
        self.assertEqual(len(fs.PILLAR_BY_TASK), 54)

    def test_python_control_prompts_have_no_ood_leakage(self) -> None:
        forbidden = (
            "poteto",
            "markov",
            "cellular automaton",
            "fixed point",
            "fixed-point",
            "tick",
            "tape",
            "grid2d",
            "wall",
        )
        for task in fs.PYTHON_CONTROL_TASKS:
            prompt = fs.build_python_control_prompt(task)
            low = prompt.lower()
            for term in forbidden:
                self.assertNotIn(
                    term,
                    low,
                    f"Python control prompt for {task.id} leaked OOD term {term!r}",
                )

    def test_all_22_python_control_references_pass_154_tests(self) -> None:
        total_passed = 0
        total_tests = 0
        for task in fs.PYTHON_CONTROL_TASKS:
            paired = fs.get_ood_task(task.paired_candidate, task.paired_task_id)
            expected_tests = list(paired.public_tests) + list(paired.hidden_tests)
            self.assertEqual(list(task.all_tests), expected_tests)
            res = py_eval.evaluate_tests(
                task.reference_solution,
                expected_tests,
                func_name="solve",
            )
            self.assertTrue(
                res["passed"],
                f"Reference solution for {task.id} failed: {res}",
            )
            self.assertEqual(res["num_passed"], 7)
            self.assertEqual(res["num_total"], 7)
            self.assertIsNone(res["error_type"])
            total_passed += res["num_passed"]
            total_tests += res["num_total"]
        self.assertEqual(total_passed, 154)
        self.assertEqual(total_tests, 154)

    def test_get_frontier_items_54_items_and_prompt_parity(self) -> None:
        ood_only = fs.get_frontier_items(include_python_ctrl=False)
        self.assertEqual(len(ood_only), 32)

        all_items = fs.get_frontier_items(include_python_ctrl=True)
        self.assertEqual(len(all_items), 54)
        self.assertEqual(len({it["task_id"] for it in all_items}), 54)

        # Verify 100% prompt parity with harness.screener.load_candidate_items for all 32 OOD items
        screener_cache: dict[str, dict[str, dict]] = {}
        for item in ood_only:
            cand = item["candidate"]
            if cand not in screener_cache:
                screener_cache[cand] = {
                    x["task_id"]: x for x in load_candidate_items(cand)
                }
            orig = screener_cache[cand][item["task_id"]]
            self.assertEqual(item["prompt"], orig["prompt"])
            self.assertEqual(item["kind"], orig["kind"])
            self.assertEqual(item["title"], orig["title"])
            if item["kind"] == "synthesis":
                self.assertTrue(callable(item["evaluate"]))
            else:
                self.assertEqual(item["expected"], orig["expected"])

        # Verify all 22 python_ctrl items have valid prompts & callable evaluators
        ctrl_items = [it for it in all_items if it["pillar"] == "python_ctrl"]
        self.assertEqual(len(ctrl_items), 22)
        for item in ctrl_items:
            self.assertEqual(item["candidate"], "python_ctrl")
            self.assertEqual(item["kind"], "synthesis")
            self.assertTrue(item["prompt"].strip())
            self.assertIn("def solve(", item["prompt"])
            self.assertTrue(callable(item["evaluate"]))
            task = fs.PYTHON_CONTROL_BY_ID[item["task_id"]]
            ev = item["evaluate"](task.reference_solution)
            self.assertTrue(ev["passed"], f"Evaluator failed for {item['task_id']}: {ev}")
            self.assertEqual(ev["num_passed"], 7)

    def test_get_frontier_items_pillar_filtering(self) -> None:
        markov_only = fs.get_frontier_items(pillars=["markov"])
        self.assertEqual(len(markov_only), 8)
        self.assertTrue(all(it["pillar"] == "markov" for it in markov_only))

        markov_with_ctrl = fs.get_frontier_items(
            pillars=["markov"], include_python_ctrl=True
        )
        self.assertEqual(len(markov_with_ctrl), 16)
        self.assertEqual(sum(1 for it in markov_with_ctrl if it["pillar"] == "markov"), 8)
        self.assertEqual(sum(1 for it in markov_with_ctrl if it["pillar"] == "python_ctrl"), 8)

        ctrl_only = fs.get_frontier_items(pillars=["python_ctrl"])
        self.assertEqual(len(ctrl_only), 22)
        self.assertTrue(all(it["pillar"] == "python_ctrl" for it in ctrl_only))

        ctrl_no_dup = fs.get_frontier_items(
            pillars=["python_ctrl"], include_python_ctrl=True
        )
        self.assertEqual(len(ctrl_no_dup), 22)

        with self.assertRaises(ValueError):
            fs.get_frontier_items(pillars=["nonexistent_pillar"])

    def test_verify_all_full_suite(self) -> None:
        report = fs.verify_all()
        self.assertEqual(len(report), 54)
        for task_id, res in report.items():
            self.assertTrue(
                res["passed"],
                f"verify_all() failed on {task_id}: {res}",
            )


if __name__ == "__main__":
    unittest.main()
