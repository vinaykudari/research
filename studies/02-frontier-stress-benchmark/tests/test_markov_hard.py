"""Comprehensive unit tests for Candidate K (PotetoMarkov-Hard)."""

from __future__ import annotations

import itertools
import math
import os
import random
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from candidates import cand_h_markov as ch
from candidates import cand_k_markov_hard as ck
from languages import potetomarkov as pm

STEP_BUDGET = 60_000
LEN_BUDGET = 4_000


# ---------------------------------------------------------------------------
# Independent Python Oracles
# ---------------------------------------------------------------------------


def oracle_k01_copy_language_ww(s: str) -> str:
    if len(s) % 2 != 0:
        return "0"
    half = len(s) // 2
    return "1" if s[:half] == s[half:] else "0"


def oracle_k02_binary_mul(s: str) -> str:
    x_str, y_str = s.split("*")
    return f"{int(x_str, 2) * int(y_str, 2):b}"


def oracle_k03_sort_binary_blocks(s: str) -> str:
    nums = [int(tok, 2) for tok in s.split("|")]
    return "|".join(f"{n:b}" for n in sorted(nums))


def oracle_k04_binary_divmod(s: str) -> str:
    x_str, y_str = s.split("/")
    x, y = int(x_str, 2), int(y_str, 2)
    return f"{x // y:b}r{x % y:b}"


def oracle_k05_unary_expr_eval(expr: str) -> str:
    """Independent recursive-descent parser for parenthesized unary arithmetic."""
    pos = 0
    n = len(expr)

    def parse_expr() -> int:
        nonlocal pos
        val = parse_term()
        while pos < n and expr[pos] == "+":
            pos += 1
            val += parse_term()
        return val

    def parse_term() -> int:
        nonlocal pos
        val = parse_factor()
        while pos < n and expr[pos] == "*":
            pos += 1
            val *= parse_factor()
        return val

    def parse_factor() -> int:
        nonlocal pos
        if pos < n and expr[pos] == "(":
            pos += 1
            val = parse_expr()
            if pos >= n or expr[pos] != ")":
                raise ValueError(f"Unmatched '(' in {expr!r}")
            pos += 1
            return val
        start = pos
        while pos < n and expr[pos] == "1":
            pos += 1
        if pos == start:
            raise ValueError(f"Expected unary integer at index {pos} in {expr!r}")
        return pos - start

    result = parse_expr()
    if pos != n:
        raise ValueError(f"Trailing characters at index {pos} in {expr!r}")
    return "1" * result


def oracle_k06_binary_gcd(s: str) -> str:
    x_str, y_str = s.split(",")
    return f"{math.gcd(int(x_str, 2), int(y_str, 2)):b}"


ORACLES = {
    "k01_copy_language_ww": oracle_k01_copy_language_ww,
    "k02_binary_mul": oracle_k02_binary_mul,
    "k03_sort_binary_blocks": oracle_k03_sort_binary_blocks,
    "k04_binary_divmod": oracle_k04_binary_divmod,
    "k05_unary_expr_eval": oracle_k05_unary_expr_eval,
    "k06_binary_gcd": oracle_k06_binary_gcd,
}


def _gen_random_unary_expr(rng: random.Random, max_val: int) -> tuple[str, int]:
    """Generate a random valid parenthesized unary expression with value <= max_val."""
    kind = rng.choice(["num", "add", "mul", "paren"])
    if max_val <= 1 or kind == "num":
        v = rng.randint(1, min(max_val, 5))
        return "1" * v, v
    if kind == "paren":
        e, v = _gen_random_unary_expr(rng, max_val)
        return f"({e})", v
    if kind == "add" and max_val >= 2:
        a_max = rng.randint(1, max_val - 1)
        b_max = max_val - a_max
        e1, v1 = _gen_random_unary_expr(rng, a_max)
        e2, v2 = _gen_random_unary_expr(rng, b_max)
        return f"{e1}+{e2}", v1 + v2
    if kind == "mul" and max_val >= 2:
        a_max = rng.randint(1, min(max_val, 6))
        e1, v1 = _gen_random_unary_expr(rng, a_max)
        b_max = max(1, max_val // v1)
        e2, v2 = _gen_random_unary_expr(rng, b_max)
        if v1 * v2 <= max_val:
            if "+" in e1 and not (e1.startswith("(") and e1.endswith(")")):
                e1 = f"({e1})"
            if "+" in e2 and not (e2.startswith("(") and e2.endswith(")")):
                e2 = f"({e2})"
            return f"{e1}*{e2}", v1 * v2
    v = rng.randint(1, min(max_val, 5))
    return "1" * v, v


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------


class TestCandidateKMarkovHard(unittest.TestCase):
    """Verify all 6 Candidate K (PotetoMarkov-Hard) tasks, 42 tests, budgets, and oracles."""

    def test_suite_structure_exports_and_schema(self) -> None:
        self.assertEqual(ck.CANDIDATE_ID, "cand_k_markov_hard")
        self.assertEqual(ck.LANGUAGE_NAME, "PotetoMarkov")
        self.assertIs(ck.POTETOMARKOV_SPEC, ch.POTETOMARKOV_SPEC)
        self.assertIs(ck.LANGUAGE_SPEC, ch.POTETOMARKOV_SPEC)
        self.assertIs(ck.Task, ch.Task)
        self.assertEqual(len(ck.TASKS), 6)

        expected_ids = [
            "k01_copy_language_ww",
            "k02_binary_mul",
            "k03_sort_binary_blocks",
            "k04_binary_divmod",
            "k05_unary_expr_eval",
            "k06_binary_gcd",
        ]
        self.assertEqual([t.id for t in ck.TASKS], expected_ids)

        total_tests = 0
        for task in ck.TASKS:
            with self.subTest(task=task.id):
                self.assertEqual(task.params, ("s",))
                self.assertGreater(len(task.title.strip()), 5)
                self.assertGreater(len(task.description.strip()), 40)
                self.assertEqual(len(task.public_tests), 2, f"{task.id} must have 2 public tests")
                self.assertEqual(len(task.hidden_tests), 5, f"{task.id} must have 5 hidden tests")
                self.assertEqual(len(task.all_tests), 7)
                self.assertIs(ck.get_task(task.id), task)
                self.assertIn(task.id, ck.REFERENCE_SOLUTIONS)
                self.assertEqual(ck.REFERENCE_SOLUTIONS[task.id], task.reference_solution)

                # All test inputs within a task should be unique 1-tuples of strings
                seen_inputs: set[str] = set()
                for args, expected in task.all_tests:
                    self.assertIsInstance(args, tuple)
                    self.assertEqual(len(args), 1)
                    self.assertIsInstance(args[0], str)
                    self.assertIsInstance(expected, str)
                    self.assertNotIn(args[0], seen_inputs, f"Duplicate test input in {task.id}: {args[0]!r}")
                    seen_inputs.add(args[0])

                # Reference solution must parse cleanly with zero syntax issues
                prog = pm.parse(task.reference_solution)
                self.assertGreater(len(prog.rules), 0)

                total_tests += len(task.all_tests)

        self.assertEqual(total_tests, 42)
        with self.assertRaises(KeyError):
            ck.get_task("nonexistent_task")

    def test_all_42_benchmark_tests_match_independent_oracles(self) -> None:
        for task in ck.TASKS:
            oracle = ORACLES[task.id]
            for (inp,), expected in task.all_tests:
                with self.subTest(task=task.id, inp=inp):
                    self.assertEqual(
                        oracle(inp),
                        expected,
                        f"Expected value mismatch vs oracle for {task.id} on {inp!r}",
                    )

    def test_all_reference_solutions_pass_42_of_42_under_budget(self) -> None:
        report = ck.verify_all(max_steps=STEP_BUDGET, max_len=LEN_BUDGET)
        self.assertEqual(len(report), 6)
        for task in ck.TASKS:
            info = report[task.id]
            with self.subTest(task=task.id):
                self.assertTrue(info["passed"], f"{task.id} failed: {info['first_failure']}")
                self.assertEqual(info["num_passed"], 7)
                self.assertEqual(info["num_total"], 7)
                self.assertIsNone(info["error_type"])
                self.assertIsNone(info["first_failure"])
                self.assertLess(info["max_steps_used"], STEP_BUDGET)
                self.assertLess(info["max_len_seen"], LEN_BUDGET)

    def test_oracle_stress_k01_copy_language_ww(self) -> None:
        sol = ck.REFERENCE_SOLUTIONS["k01_copy_language_ww"]
        # Exhaustive over all strings over {a, b} of lengths 0..8 (511 strings)
        for length in range(9):
            for chars in itertools.product("ab", repeat=length):
                s = "".join(chars)
                out, stats = pm.run_markov_with_stats(sol, s, max_steps=STEP_BUDGET, max_len=LEN_BUDGET)
                self.assertEqual(out, oracle_k01_copy_language_ww(s), f"Failed on {s!r}")
                self.assertLess(stats["steps"], STEP_BUDGET)
                self.assertLess(stats["max_len_seen"], LEN_BUDGET)

        # Adversarial length-13 and length-14 edge cases
        edge_cases = [
            "a" * 14,
            "b" * 14,
            "a" * 13,
            "ab" * 7,
            "ababbab" * 2,
            "baababa" * 2,
            "ababbabababbba",  # same counts, differs near end
            "bbabbabababbab",  # differs at index 0
            "ababbabbbabbab",  # differs at midpoint
            "ababbabbabbaba",  # length-14 palindrome, NOT ww
            "aaaaaabaaaaaab",
            "aaaaaabaaaaaaa",
        ]
        for s in edge_cases:
            out, stats = pm.run_markov_with_stats(sol, s, max_steps=STEP_BUDGET, max_len=LEN_BUDGET)
            self.assertEqual(out, oracle_k01_copy_language_ww(s), f"Failed on {s!r}")
            self.assertLess(stats["steps"], STEP_BUDGET)
            self.assertLess(stats["max_len_seen"], LEN_BUDGET)

    def test_oracle_stress_k02_binary_mul(self) -> None:
        sol = ck.REFERENCE_SOLUTIONS["k02_binary_mul"]
        rng = random.Random(202601)
        pairs = [(x, y) for x in range(16) for y in range(16)]
        pairs += [
            (0, 63),
            (63, 0),
            (1, 63),
            (63, 1),
            (63, 63),
            (32, 32),
            (31, 31),
            (42, 21),
            (63, 32),
            (32, 63),
        ]
        pairs += [(rng.randint(0, 63), rng.randint(0, 63)) for _ in range(120)]
        for x, y in pairs:
            inp = f"{x:b}*{y:b}"
            out, stats = pm.run_markov_with_stats(sol, inp, max_steps=STEP_BUDGET, max_len=LEN_BUDGET)
            self.assertEqual(out, oracle_k02_binary_mul(inp), f"Failed on {inp!r}")
            self.assertLess(stats["steps"], STEP_BUDGET)
            self.assertLess(stats["max_len_seen"], LEN_BUDGET)

    def test_oracle_stress_k03_sort_binary_blocks(self) -> None:
        sol = ck.REFERENCE_SOLUTIONS["k03_sort_binary_blocks"]
        rng = random.Random(202602)
        cases: list[list[int]] = [[x, y] for x in range(16) for y in range(16)]
        cases += [
            [0],
            [1],
            [31],
            [0, 0, 0, 0, 0],
            [31, 30, 29, 28, 27],
            [31, 16, 15, 8, 0],
            [1, 0, 1, 0, 1],
            [21, 10, 21, 10, 21],
            [15, 16, 7, 8, 3],
        ]
        for _ in range(120):
            k = rng.randint(1, 5)
            cases.append([rng.randint(0, 31) for _ in range(k)])
        for nums in cases:
            inp = "|".join(f"{n:b}" for n in nums)
            out, stats = pm.run_markov_with_stats(sol, inp, max_steps=STEP_BUDGET, max_len=LEN_BUDGET)
            self.assertEqual(out, oracle_k03_sort_binary_blocks(inp), f"Failed on {inp!r}")
            self.assertLess(stats["steps"], STEP_BUDGET)
            self.assertLess(stats["max_len_seen"], LEN_BUDGET)

    def test_oracle_stress_k04_binary_divmod(self) -> None:
        sol = ck.REFERENCE_SOLUTIONS["k04_binary_divmod"]
        rng = random.Random(202603)
        pairs = [(x, y) for x in range(32) for y in range(1, 8)]
        pairs += [
            (0, 1),
            (0, 15),
            (1, 1),
            (1, 15),
            (15, 15),
            (14, 15),
            (16, 15),
            (32, 15),
            (63, 1),
            (63, 2),
            (63, 7),
            (63, 8),
            (63, 14),
            (63, 15),
            (62, 11),
            (45, 9),
        ]
        pairs += [(rng.randint(0, 63), rng.randint(1, 15)) for _ in range(120)]
        for x, y in pairs:
            inp = f"{x:b}/{y:b}"
            out, stats = pm.run_markov_with_stats(sol, inp, max_steps=STEP_BUDGET, max_len=LEN_BUDGET)
            self.assertEqual(out, oracle_k04_binary_divmod(inp), f"Failed on {inp!r}")
            self.assertLess(stats["steps"], STEP_BUDGET)
            self.assertLess(stats["max_len_seen"], LEN_BUDGET)

    def test_oracle_stress_k05_unary_expr_eval(self) -> None:
        sol = ck.REFERENCE_SOLUTIONS["k05_unary_expr_eval"]
        rng = random.Random(202604)
        fixed_exprs = [
            "1",
            "1111",
            "(1)",
            "(((11)))",
            "1+1",
            "1*1",
            "1+11*111",
            "11*111+1",
            "1+11*(1+1)",
            "(1+1)*11+1",
            "1*(1+1)+1",
            "1+11*(1+1*11)",
            "(11+1)*(1+11)+1",
            "((1+1)*(11+1))*11",
            "11*(1+11*(1+1))",
            "1+1+1+11*11*11",
            "(1+1)*(1+1)*(1+1)*(1+1+1)",
            "1+(11+(111+(11*(1+1+1))))*11",
            "11111*11111111",
        ]
        exprs = list(fixed_exprs)
        for _ in range(150):
            expr, _ = _gen_random_unary_expr(rng, 40)
            if len(oracle_k05_unary_expr_eval(expr)) <= 40:
                exprs.append(expr)

        for expr in exprs:
            expected = oracle_k05_unary_expr_eval(expr)
            out, stats = pm.run_markov_with_stats(sol, expr, max_steps=STEP_BUDGET, max_len=LEN_BUDGET)
            self.assertEqual(out, expected, f"Failed on {expr!r}")
            self.assertLess(stats["steps"], STEP_BUDGET)
            self.assertLess(stats["max_len_seen"], LEN_BUDGET)

    def test_oracle_stress_k06_binary_gcd(self) -> None:
        sol = ck.REFERENCE_SOLUTIONS["k06_binary_gcd"]
        rng = random.Random(202605)
        pairs = [(x, y) for x in range(1, 17) for y in range(1, 17)]
        pairs += [
            (1, 63),
            (63, 1),
            (63, 63),
            (63, 62),
            (62, 63),
            (55, 34),
            (34, 55),
            (48, 36),
            (36, 48),
            (60, 48),
            (42, 56),
            (27, 18),
            (18, 27),
            (32, 16),
            (16, 32),
            (45, 30),
        ]
        pairs += [(rng.randint(1, 63), rng.randint(1, 63)) for _ in range(150)]
        for x, y in pairs:
            inp = f"{x:b},{y:b}"
            out, stats = pm.run_markov_with_stats(sol, inp, max_steps=STEP_BUDGET, max_len=LEN_BUDGET)
            self.assertEqual(out, oracle_k06_binary_gcd(inp), f"Failed on {inp!r}")
            self.assertLess(stats["steps"], STEP_BUDGET)
            self.assertLess(stats["max_len_seen"], LEN_BUDGET)


if __name__ == "__main__":
    unittest.main()
