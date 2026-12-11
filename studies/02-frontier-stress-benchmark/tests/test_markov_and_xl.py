"""Comprehensive unit tests for Candidate H (PotetoMarkov) and Candidate I (PotetoThon-Deep-XL)."""

from __future__ import annotations

import itertools
import json
import os
import random
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from candidates import cand_b1_deep_trace as b1
from candidates import cand_h_markov as ch
from candidates import cand_i_deep_trace_xl as ci
from languages import potetomarkov as pm
from languages import potetothon_deep as ptd


class TestPotetoMarkovCore(unittest.TestCase):
    """Exact Markov Normal Algorithm semantics, limits, parser, and evaluator."""

    def test_rule_priority_beats_leftmost_position(self) -> None:
        # Rule 1 ('b') matches later in string than Rule 2 ('a'), but Rule 1 has higher priority!
        src = """
        // Higher priority rule matches rightmost 'b' before lower priority 'a'
        b ->. B
        a ->. A
        """
        out, stats = pm.run_markov_with_stats(src, "aaab")
        self.assertEqual(out, "aaaB")
        self.assertEqual(stats["steps"], 1)
        self.assertTrue(stats["halted_by_rule"])

    def test_leftmost_occurrence_only_and_restart_from_top(self) -> None:
        # Replaces only leftmost 'aa' per step and restarts at top so 'Xaa' fires before second 'aa'
        src = """
        Xa -> Y
        aa -> X
        """
        # "aaaa" -> "Xaa" -> "Ya" -> no match -> halts with "Ya" (NOT "XX")
        out, stats = pm.run_markov_with_stats(src, "aaaa")
        self.assertEqual(out, "Ya")
        self.assertEqual(stats["steps"], 2)
        self.assertFalse(stats["halted_by_rule"])

    def test_eps_semantics_and_literal_eps_substring(self) -> None:
        # EPS prepends at index 0 (even on empty string) and deletes when on RHS
        src = """
        @@ ->. EPS
        EPS -> @
        """
        self.assertEqual(pm.run_markov(src, ""), "")
        self.assertEqual(pm.run_markov(src, "xyz"), "xyz")

        # EPSa is literal "EPSa", NOT empty + "a"
        src_lit = "EPSa ->. OK"
        self.assertEqual(pm.run_markov(src_lit, "a"), "a")
        self.assertEqual(pm.run_markov(src_lit, "xxEPSayy"), "xxOKyy")

    def test_halting_vs_nonhalting_and_dot_marker(self) -> None:
        # Dot '.' is freely usable as a symbol because whitespace separates arrow
        src = """
        .. ->. !
        a -> .
        """
        out, stats = pm.run_markov_with_stats(src, "aaa")
        # "aaa" -> ".aa" -> "..a" -> "!a" (halted immediately by ->., leaving trailing 'a')
        self.assertEqual(out, "!a")
        self.assertEqual(stats["steps"], 3)
        self.assertTrue(stats["halted_by_rule"])

        # Halting rule with '.' as RHS
        self.assertEqual(pm.run_markov("a ->. .", "aa"), ".a")

    def test_comments_blank_lines_and_special_ascii_markers(self) -> None:
        src = """
        // Full-line comment with # $ @ ^ * ! ~
        #a -> $a
        $a -> ^a
        ^a -> *a
        *a -> !a
        !a -> ~a
        ~a ->. OK
        // Another comment
        EPS -> #
        """
        self.assertEqual(pm.run_markov(src, "a"), "OK")

        # Empty program (comments only) halts in 0 steps returning input unchanged
        out, stats = pm.run_markov_with_stats("// only comment\n\n", "hello")
        self.assertEqual(out, "hello")
        self.assertEqual(stats["steps"], 0)
        self.assertFalse(stats["halted_by_rule"])

    def test_spec_tiny_example_doubler(self) -> None:
        m = re.search(r"```potetomarkov\n(.*?)```", ch.POTETOMARKOV_SPEC, flags=re.DOTALL)
        self.assertIsNotNone(m, "POTETOMARKOV_SPEC should contain a fenced example")
        example_src = m.group(1)
        for k in range(8):
            self.assertEqual(pm.run_markov(example_src, "1" * k), "1" * (2 * k))

    def test_step_limit_exact_boundary_and_overflow(self) -> None:
        src = "a -> b"
        # "aaa" requires exactly 3 steps
        self.assertEqual(pm.run_markov(src, "aaa", max_steps=3), "bbb")
        with self.assertRaises(pm.PotetoMarkovStepLimitError):
            pm.run_markov(src, "aaa", max_steps=2)

        # Infinite loop via EPS -> EPS
        with self.assertRaises(pm.PotetoMarkovStepLimitError):
            pm.run_markov("EPS -> EPS", "x", max_steps=25)

    def test_length_limit_initial_and_growth(self) -> None:
        with self.assertRaises(pm.PotetoMarkovLengthError):
            pm.run_markov("a -> b", "12345", max_len=4)
        with self.assertRaises(pm.PotetoMarkovLengthError):
            pm.run_markov("a -> aa", "a", max_len=16)

    def test_parse_errors_and_type_errors(self) -> None:
        bad_sources = [
            "ab->ba",          # missing spaces around arrow
            "a ->",            # missing RHS
            "-> b",            # missing LHS
            "a ->.",           # missing RHS on halting
            "a b -> c",        # space in LHS
            "a -> b c",        # space in RHS
            "a -> b // note",  # inline comment forbidden
            "a => b",          # wrong arrow
            "a --> b",         # wrong arrow
            "a ->.. b",        # wrong arrow
            "a -> é",          # non-ASCII
            "a -> \x07",       # control char
            "just_one_token",  # malformed line
        ]
        for bad in bad_sources:
            with self.subTest(bad=bad):
                with self.assertRaises(pm.PotetoMarkovParseError):
                    pm.parse(bad)

        with self.assertRaises(pm.PotetoMarkovParseError):
            pm.parse(123)  # type: ignore[arg-type]

        with self.assertRaises(pm.PotetoMarkovTypeError):
            pm.run_markov("a -> b", 123)  # type: ignore[arg-type]

        with self.assertRaises(pm.PotetoMarkovTypeError):
            pm.run_markov("a -> b", "a", max_steps=-1)

    def test_evaluate_tests_schema(self) -> None:
        # Parse error returns standard failure dict
        res_parse = pm.evaluate_tests("bad line", [(("a",), "a")])
        self.assertFalse(res_parse["passed"])
        self.assertEqual(res_parse["num_passed"], 0)
        self.assertEqual(res_parse["num_total"], 1)
        self.assertEqual(res_parse["error_type"], "PotetoMarkovParseError")
        self.assertIsNone(res_parse["first_failure"])

        # Partial pass captures first_failure cleanly
        res_partial = pm.evaluate_tests("a -> b", [(("aa",), "bb"), (("ab",), "aa")])
        self.assertFalse(res_partial["passed"])
        self.assertEqual(res_partial["num_passed"], 1)
        self.assertEqual(res_partial["num_total"], 2)
        self.assertIsNone(res_partial["error_type"])
        self.assertEqual(res_partial["first_failure"]["test_index"], 1)
        self.assertEqual(res_partial["first_failure"]["actual"], "bb")

        # Runtime error captured cleanly
        res_loop = pm.evaluate_tests("a -> aa", [(("a",), "a")], max_len=20)
        self.assertFalse(res_loop["passed"])
        self.assertEqual(res_loop["error_type"], "PotetoMarkovLengthError")


class TestCandidateHMarkovTasks(unittest.TestCase):
    """Verify all 6 Candidate H tasks, 42 tests, step budgets, and Python oracles."""

    def test_task_suite_structure(self) -> None:
        self.assertEqual(len(ch.TASKS), 6)
        self.assertTrue(len(ch.POTETOMARKOV_SPEC) > 200)
        expected_ids = [
            "mk01_reverse_ab",
            "mk02_palindrome_ab",
            "mk03_anbncn",
            "mk04_binary_add",
            "mk05_unary_divmod",
            "mk06_unary_sort_blocks",
        ]
        self.assertEqual([t.id for t in ch.TASKS], expected_ids)
        total_tests = 0
        for t in ch.TASKS:
            self.assertEqual(len(t.public_tests), 2, f"{t.id} should have 2 public tests")
            self.assertEqual(len(t.hidden_tests), 5, f"{t.id} should have 5 hidden tests")
            self.assertIn(t.id, ch.REFERENCE_SOLUTIONS)
            total_tests += len(t.all_tests)
        self.assertEqual(total_tests, 42)

    def test_all_reference_solutions_pass_42_of_42_under_50k_steps(self) -> None:
        report = ch.verify_all(max_steps=50_000)
        for task in ch.TASKS:
            info = report[task.id]
            self.assertTrue(info["passed"], f"{task.id} failed: {info['first_failure']}")
            self.assertEqual(info["num_passed"], 7)
            self.assertEqual(info["num_total"], 7)
            self.assertLess(info["max_steps_used"], 50_000)

    def test_oracle_mk01_reverse_ab(self) -> None:
        sol = ch.REFERENCE_SOLUTIONS["mk01_reverse_ab"]
        for length in range(7):
            for chars in itertools.product("ab", repeat=length):
                s = "".join(chars)
                out, stats = pm.run_markov_with_stats(sol, s, max_steps=50_000)
                self.assertEqual(out, s[::-1], f"Failed on {s!r}")
                self.assertLess(stats["steps"], 50_000)
        # Max length 14 check
        s14 = "abbaababaabbba"
        out, stats = pm.run_markov_with_stats(sol, s14, max_steps=50_000)
        self.assertEqual(out, s14[::-1])
        self.assertLess(stats["steps"], 50_000)

    def test_oracle_mk02_palindrome_ab(self) -> None:
        sol = ch.REFERENCE_SOLUTIONS["mk02_palindrome_ab"]
        for length in range(7):
            for chars in itertools.product("ab", repeat=length):
                s = "".join(chars)
                expected = "1" if s == s[::-1] else "0"
                out, stats = pm.run_markov_with_stats(sol, s, max_steps=50_000)
                self.assertEqual(out, expected, f"Failed on {s!r}")
                self.assertLess(stats["steps"], 50_000)
        # Length-15 palindrome and near-palindrome checks
        for s in ("ababbabbbabbaba", "ababbabababbaba", "aabbaabbbbaabaa"):
            expected = "1" if s == s[::-1] else "0"
            self.assertEqual(pm.run_markov(sol, s, max_steps=50_000), expected)

    def test_oracle_mk03_anbncn(self) -> None:
        sol = ch.REFERENCE_SOLUTIONS["mk03_anbncn"]

        def oracle(s: str) -> str:
            if not s:
                return "1"
            if len(s) % 3 != 0:
                return "0"
            n = len(s) // 3
            return "1" if s == ("a" * n + "b" * n + "c" * n) else "0"

        for length in range(6):
            for chars in itertools.product("abc", repeat=length):
                s = "".join(chars)
                out, stats = pm.run_markov_with_stats(sol, s, max_steps=50_000)
                self.assertEqual(out, oracle(s), f"Failed on {s!r}")
                self.assertLess(stats["steps"], 50_000)

        for n in range(7):
            self.assertEqual(pm.run_markov(sol, "a" * n + "b" * n + "c" * n), "1")
        for neg in ("aabbccc", "aaabbcc", "aabbbcc", "abcabc", "ba", "ca", "cb", "aaabbbcc"):
            self.assertEqual(pm.run_markov(sol, neg), "0")

    def test_oracle_mk04_binary_add(self) -> None:
        sol = ch.REFERENCE_SOLUTIONS["mk04_binary_add"]
        rng = random.Random(2026)
        pairs = [(x, y) for x in range(10) for y in range(10)]
        pairs += [(rng.randint(0, 255), rng.randint(0, 255)) for _ in range(80)]
        pairs += [(255, 255), (255, 1), (1, 255), (0, 255), (255, 0), (128, 128)]
        for x, y in pairs:
            inp = f"{x:b}+{y:b}"
            exp = f"{x + y:b}"
            out, stats = pm.run_markov_with_stats(sol, inp, max_steps=50_000)
            self.assertEqual(out, exp, f"Failed on {inp!r}")
            self.assertLess(stats["steps"], 50_000)

    def test_oracle_mk05_unary_divmod(self) -> None:
        sol = ch.REFERENCE_SOLUTIONS["mk05_unary_divmod"]
        for a in range(16):
            for b in range(1, 8):
                inp = "1" * a + "/" + "1" * b
                exp = "1" * (a // b) + "r" + "1" * (a % b)
                out, stats = pm.run_markov_with_stats(sol, inp, max_steps=50_000)
                self.assertEqual(out, exp, f"Failed on {inp!r}")
                self.assertLess(stats["steps"], 50_000)

    def test_oracle_mk06_unary_sort_blocks(self) -> None:
        sol = ch.REFERENCE_SOLUTIONS["mk06_unary_sort_blocks"]
        rng = random.Random(2026)
        cases = [
            [1],
            [8],
            [8, 7, 6, 5, 4, 3],
            [3, 3, 3, 3, 3, 3],
            [1, 8, 1, 8, 1, 8],
        ]
        for _ in range(50):
            k = rng.randint(1, 6)
            cases.append([rng.randint(1, 8) for _ in range(k)])

        for lens in cases:
            inp = "|".join("1" * n for n in lens)
            exp = "|".join("1" * n for n in sorted(lens))
            out, stats = pm.run_markov_with_stats(sol, inp, max_steps=50_000)
            self.assertEqual(out, exp, f"Failed on {inp!r}")
            self.assertLess(stats["steps"], 50_000)


class TestCandidateIDeepTraceXL(unittest.TestCase):
    """Verify all 6 Candidate I (PotetoThon-Deep-XL) long-horizon trace tasks."""

    def test_suite_schema_and_specs(self) -> None:
        self.assertIs(ci.POTETOTHON_DEEP_SPEC, b1.POTETOTHON_DEEP_SPEC)
        self.assertIs(ci.TraceTask, b1.TraceTask)
        self.assertEqual(len(ci.TRACE_XL_TASKS), 6)
        expected_ids = [
            "btx01_nested_thunk_pipeline",
            "btx02_dynamic_recursive_tree",
            "btx03_double_jensen_matrix",
            "btx04_state_machine_bytecode",
            "btx05_mutual_recursion_thunks",
            "btx06_grand_gauntlet_xl",
        ]
        self.assertEqual([t.id for t in ci.TRACE_XL_TASKS], expected_ids)

    def test_line_counts_function_counts_and_rules(self) -> None:
        for task in ci.TRACE_XL_TASKS:
            with self.subTest(task=task.id):
                lines = task.code.splitlines()
                nonempty = [ln for ln in lines if ln.strip()]
                self.assertGreaterEqual(len(nonempty), 50, f"{task.id} too short ({len(nonempty)})")
                self.assertLessEqual(len(nonempty), 85, f"{task.id} too long ({len(nonempty)})")
                self.assertLessEqual(len(lines), 85, f"{task.id} total lines > 85 ({len(lines)})")

                defs = [ln for ln in nonempty if ln.lstrip().startswith("def ")]
                self.assertGreaterEqual(len(defs), 4, f"{task.id} needs >= 4 functions")
                self.assertLessEqual(len(defs), 6, f"{task.id} has too many functions")

                self.assertEqual(
                    set(task.rules_exercised),
                    {"D1", "D2", "D3", "D4", "D5"},
                    f"{task.id} must exercise all 5 rules D1..D5",
                )
                # Ensure JSON serializable for harness comparison
                json.dumps(task.expected_output)

    def test_exact_outputs_and_step_budgets(self) -> None:
        for task in ci.TRACE_XL_TASKS:
            with self.subTest(task=task.id):
                actual, steps = ptd.run_function_with_stats(
                    task.code,
                    task.func_name,
                    task.args,
                    max_steps=5_000,
                )
                self.assertTrue(
                    ptd.strict_equal(actual, task.expected_output),
                    f"{task.id}: expected {task.expected_output!r}, got {actual!r}",
                )
                self.assertGreaterEqual(steps, 300, f"{task.id} too few steps ({steps})")
                self.assertLessEqual(steps, 2_500, f"{task.id} too many steps ({steps})")

    def test_verify_all_helper(self) -> None:
        report = ci.verify_all(max_steps=5_000)
        self.assertEqual(len(report), 6)
        for task_id, info in report.items():
            self.assertTrue(info["passed"], f"{task_id} failed verify_all: {info}")
            self.assertGreaterEqual(info["steps"], 300)
            self.assertLessEqual(info["steps"], 2_500)


if __name__ == "__main__":
    unittest.main()
