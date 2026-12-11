"""Comprehensive unit tests for Candidate T (PotetoMarkov-Boss)."""

from __future__ import annotations

import itertools
import math
import os
import random
import sys
import unittest
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from candidates import cand_h_markov as ch
from candidates import cand_t_markov_boss as ct
from languages import potetomarkov as pm

MARKOV_STEP_BUDGET = 80_000
MARKOV_LEN_BUDGET = 4_000


# ---------------------------------------------------------------------------
# Independent Python Oracles for Candidate T (PotetoMarkov-Boss)
# ---------------------------------------------------------------------------


def oracle_mb01_sort_dedup_words_freq(s: str) -> str:
    counts = Counter(s.split("|"))
    return "|".join(f"{word}:{counts[word]:b}" for word in sorted(counts))


def oracle_mb02_binary_prime_factors(s: str) -> str:
    n = int(s, 2)
    if n < 2:
        raise ValueError(f"Expected N >= 2, got {n}")
    factors: list[str] = []
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors.append(f"{d:b}")
            n //= d
        d += 1
    if n > 1:
        factors.append(f"{n:b}")
    return "*".join(factors)


def oracle_mb03_binary_infix_sub_mul(expr: str) -> str:
    """Independent recursive-descent parser for parenthesized binary infix (+, -, *)."""
    pos = 0
    n = len(expr)

    def parse_expr() -> int:
        nonlocal pos
        val = parse_term()
        while pos < n and expr[pos] in "+-":
            op = expr[pos]
            pos += 1
            rhs = parse_term()
            if op == "+":
                val += rhs
            else:
                if val < rhs:
                    raise ValueError(f"Negative subexpression in {expr!r}: {val} - {rhs}")
                val -= rhs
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
        while pos < n and expr[pos] in "01":
            pos += 1
        if pos == start:
            raise ValueError(f"Expected binary literal at index {pos} in {expr!r}")
        return int(expr[start:pos], 2)

    result = parse_expr()
    if pos != n:
        raise ValueError(f"Trailing characters at index {pos} in {expr!r}")
    return f"{result:b}"


def oracle_mb04_binary_lcm_list(s: str) -> str:
    nums = [int(tok, 2) for tok in s.split("|")]
    res = 1
    for num in nums:
        if num < 1:
            raise ValueError(f"Expected positive integer, got {num}")
        res = math.lcm(res, num)
    return f"{res:b}"


def oracle_mb05_binary_rpn_divmod_expr(s: str) -> str:
    stack: list[int] = []
    for tok in s.split("|"):
        if tok == "+":
            b, a = stack.pop(), stack.pop()
            stack.append(a + b)
        elif tok == "-":
            b, a = stack.pop(), stack.pop()
            if a < b:
                raise ValueError(f"Negative intermediate subtraction in {s!r}: {a} - {b}")
            stack.append(a - b)
        elif tok == "*":
            b, a = stack.pop(), stack.pop()
            stack.append(a * b)
        elif tok == "/":
            b, a = stack.pop(), stack.pop()
            if b < 1:
                raise ValueError(f"Division by zero in {s!r}")
            stack.append(a // b)
        elif tok == "%":
            b, a = stack.pop(), stack.pop()
            if b < 1:
                raise ValueError(f"Modulo by zero in {s!r}")
            stack.append(a % b)
        else:
            stack.append(int(tok, 2))
    if len(stack) != 1:
        raise ValueError(f"Invalid RPN final stack size {len(stack)} for {s!r}")
    return f"{stack[0]:b}"


def oracle_mb06_base3_expr_to_base2(expr: str) -> str:
    """Independent recursive-descent parser for parenthesized base-3 infix (+, *) -> base-2."""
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
        while pos < n and expr[pos] in "012":
            pos += 1
        if pos == start:
            raise ValueError(f"Expected base-3 literal at index {pos} in {expr!r}")
        return int(expr[start:pos], 3)

    result = parse_expr()
    if pos != n:
        raise ValueError(f"Trailing characters at index {pos} in {expr!r}")
    return f"{result:b}"


def _int_to_base3(x: int) -> str:
    if x == 0:
        return "0"
    digits: list[str] = []
    while x > 0:
        digits.append(str(x % 3))
        x //= 3
    return "".join(reversed(digits))


MARKOV_BOSS_ORACLES = {
    "mb01_sort_dedup_words_freq": oracle_mb01_sort_dedup_words_freq,
    "mb02_binary_prime_factors": oracle_mb02_binary_prime_factors,
    "mb03_binary_infix_sub_mul": oracle_mb03_binary_infix_sub_mul,
    "mb04_binary_lcm_list": oracle_mb04_binary_lcm_list,
    "mb05_binary_rpn_divmod_expr": oracle_mb05_binary_rpn_divmod_expr,
    "mb06_base3_expr_to_base2": oracle_mb06_base3_expr_to_base2,
}


def _gen_random_mb03(rng: random.Random, depth: int = 0) -> tuple[str, int]:
    if depth >= 3 or rng.random() < 0.35:
        v = rng.randint(0, 12)
        return f"{v:b}", v
    kind = rng.choice(["+", "-", "*", "()"])
    if kind == "()":
        expr, val = _gen_random_mb03(rng, depth + 1)
        return f"({expr})", val
    e1, v1 = _gen_random_mb03(rng, depth + 1)
    e2, v2 = _gen_random_mb03(rng, depth + 1)
    if kind == "+" and v1 + v2 <= 63:
        return f"{e1}+{e2}", v1 + v2
    if kind == "-" and v1 >= v2:
        e2p = f"({e2})" if ("+" in e2 or "-" in e2) else e2
        return f"{e1}-{e2p}", v1 - v2
    if kind == "*" and v1 * v2 <= 63:
        e1p = f"({e1})" if ("+" in e1 or "-" in e1) else e1
        e2p = f"({e2})" if ("+" in e2 or "-" in e2) else e2
        return f"{e1p}*{e2p}", v1 * v2
    return f"{v1:b}", v1


def _gen_random_mb06(rng: random.Random, depth: int = 0) -> tuple[str, int]:
    if depth >= 3 or rng.random() < 0.35:
        v = rng.randint(0, 12)
        return _int_to_base3(v), v
    kind = rng.choice(["+", "*", "()"])
    if kind == "()":
        expr, val = _gen_random_mb06(rng, depth + 1)
        return f"({expr})", val
    e1, v1 = _gen_random_mb06(rng, depth + 1)
    e2, v2 = _gen_random_mb06(rng, depth + 1)
    if kind == "+" and v1 + v2 <= 63:
        return f"{e1}+{e2}", v1 + v2
    if kind == "*" and v1 * v2 <= 63:
        e1p = f"({e1})" if "+" in e1 else e1
        e2p = f"({e2})" if "+" in e2 else e2
        return f"{e1p}*{e2p}", v1 * v2
    return _int_to_base3(v1), v1


# ---------------------------------------------------------------------------
# Candidate T Tests (PotetoMarkov-Boss)
# ---------------------------------------------------------------------------


class TestCandidateTMarkovBoss(unittest.TestCase):
    """Verify all 6 Candidate T (PotetoMarkov-Boss) tasks, 42 tests, budgets, and oracles."""

    def test_suite_structure_exports_and_schema(self) -> None:
        self.assertEqual(ct.CANDIDATE_ID, "cand_t_markov_boss")
        self.assertEqual(ct.LANGUAGE_NAME, "PotetoMarkov")
        self.assertIs(ct.POTETOMARKOV_SPEC, ch.POTETOMARKOV_SPEC)
        self.assertIs(ct.LANGUAGE_SPEC, ch.POTETOMARKOV_SPEC)
        self.assertIs(ct.Task, ch.Task)
        self.assertEqual(len(ct.TASKS), 6)

        expected_ids = [
            "mb01_sort_dedup_words_freq",
            "mb02_binary_prime_factors",
            "mb03_binary_infix_sub_mul",
            "mb04_binary_lcm_list",
            "mb05_binary_rpn_divmod_expr",
            "mb06_base3_expr_to_base2",
        ]
        self.assertEqual([t.id for t in ct.TASKS], expected_ids)

        total_tests = 0
        for task in ct.TASKS:
            with self.subTest(task=task.id):
                self.assertEqual(task.params, ("s",))
                self.assertGreater(len(task.title.strip()), 5)
                self.assertGreater(len(task.description.strip()), 40)
                self.assertEqual(len(task.public_tests), 2, f"{task.id} must have 2 public tests")
                self.assertEqual(len(task.hidden_tests), 5, f"{task.id} must have 5 hidden tests")
                self.assertEqual(len(task.all_tests), 7)
                self.assertIs(ct.get_task(task.id), task)
                self.assertIn(task.id, ct.REFERENCE_SOLUTIONS)
                self.assertEqual(ct.REFERENCE_SOLUTIONS[task.id], task.reference_solution)

                seen_inputs: set[str] = set()
                for args, expected in task.all_tests:
                    self.assertIsInstance(args, tuple)
                    self.assertEqual(len(args), 1)
                    self.assertIsInstance(args[0], str)
                    self.assertIsInstance(expected, str)
                    self.assertNotIn(args[0], seen_inputs, f"Duplicate input in {task.id}: {args[0]!r}")
                    seen_inputs.add(args[0])

                prog = pm.parse(task.reference_solution)
                self.assertGreater(len(prog.rules), 0)
                total_tests += len(task.all_tests)

        self.assertEqual(total_tests, 42)
        with self.assertRaises(KeyError):
            ct.get_task("nonexistent_boss_task")

    def test_all_42_benchmark_tests_match_independent_oracles(self) -> None:
        for task in ct.TASKS:
            oracle = MARKOV_BOSS_ORACLES[task.id]
            for (inp,), expected in task.all_tests:
                with self.subTest(task=task.id, inp=inp):
                    self.assertEqual(
                        oracle(inp),
                        expected,
                        f"Oracle mismatch for {task.id} on {inp!r}",
                    )

    def test_all_reference_solutions_pass_42_of_42_under_budget(self) -> None:
        report = ct.verify_all(max_steps=MARKOV_STEP_BUDGET, max_len=MARKOV_LEN_BUDGET)
        self.assertEqual(len(report), 6)
        for task in ct.TASKS:
            info = report[task.id]
            with self.subTest(task=task.id):
                self.assertTrue(info["passed"], f"{task.id} failed: {info['first_failure']}")
                self.assertEqual(info["num_passed"], 7)
                self.assertEqual(info["num_total"], 7)
                self.assertIsNone(info["error_type"])
                self.assertIsNone(info["first_failure"])
                self.assertLess(info["max_steps_used"], MARKOV_STEP_BUDGET)
                self.assertLess(info["max_len_seen"], MARKOV_LEN_BUDGET)

    def test_oracle_stress_mb01_sort_dedup_words_freq(self) -> None:
        sol = ct.REFERENCE_SOLUTIONS["mb01_sort_dedup_words_freq"]
        rng = random.Random(202621)
        cases = [
            "a",
            "c",
            "cbac",
            "a|a|a|a|a|a",
            "ba|ba|ba|ba",
            "cccc|ccc|cc|c|b|a",
            "ab|a|aba|ab|a|ab",
            "ba|a|ba|ab|a",
            "c|c|c",
            "aaaa|aaa|aa|a|aaaa|a",
        ]
        # Exhaustive pairs of length 1..2 over {a,b,c} (12*12 = 144 pairs)
        short_words = ["".join(p) for ln in (1, 2) for p in itertools.product("abc", repeat=ln)]
        for w1 in short_words:
            for w2 in short_words:
                cases.append(f"{w1}|{w2}")
        for _ in range(120):
            k = rng.randint(1, 6)
            words = ["".join(rng.choice("abc") for _ in range(rng.randint(1, 4))) for _ in range(k)]
            cases.append("|".join(words))

        for inp in cases:
            out, stats = pm.run_markov_with_stats(
                sol, inp, max_steps=MARKOV_STEP_BUDGET, max_len=MARKOV_LEN_BUDGET
            )
            self.assertEqual(out, oracle_mb01_sort_dedup_words_freq(inp), f"Failed on {inp!r}")
            self.assertLess(stats["steps"], MARKOV_STEP_BUDGET)
            self.assertLess(stats["max_len_seen"], MARKOV_LEN_BUDGET)

    def test_oracle_stress_mb02_binary_prime_factors_exhaustive(self) -> None:
        sol = ct.REFERENCE_SOLUTIONS["mb02_binary_prime_factors"]
        # Exhaustive over ALL N = 2..63 plus larger stress values up to 127
        targets = list(range(2, 64)) + [64, 72, 77, 81, 91, 97, 100, 120, 127]
        for n in targets:
            inp = f"{n:b}"
            out, stats = pm.run_markov_with_stats(
                sol, inp, max_steps=MARKOV_STEP_BUDGET, max_len=MARKOV_LEN_BUDGET
            )
            self.assertEqual(
                out,
                oracle_mb02_binary_prime_factors(inp),
                f"Failed on N={n} ({inp!r})",
            )
            self.assertLess(stats["steps"], MARKOV_STEP_BUDGET)
            self.assertLess(stats["max_len_seen"], MARKOV_LEN_BUDGET)

    def test_oracle_stress_mb03_binary_infix_sub_mul(self) -> None:
        sol = ct.REFERENCE_SOLUTIONS["mb03_binary_infix_sub_mul"]
        rng = random.Random(202623)
        cases = [
            "0",
            "0-0",
            "111111-111111",
            "111111-111110",
            "100000-1",
            "(1010-11)*10-101",
            "1100-101-11",
            "1010-10*11+1",
            "1010-101-101+11-11",
            "((110-10)*(101-11))-(10*10-1)",
            "(((1000-1)-(11-10)))",
            "111*111-101*101+1111",
        ]
        for _ in range(120):
            expr, val = _gen_random_mb03(rng)
            if 0 <= val <= 63:
                cases.append(expr)

        for inp in cases:
            out, stats = pm.run_markov_with_stats(
                sol, inp, max_steps=MARKOV_STEP_BUDGET, max_len=MARKOV_LEN_BUDGET
            )
            self.assertEqual(out, oracle_mb03_binary_infix_sub_mul(inp), f"Failed on {inp!r}")
            self.assertLess(stats["steps"], MARKOV_STEP_BUDGET)
            self.assertLess(stats["max_len_seen"], MARKOV_LEN_BUDGET)

    def test_oracle_stress_mb04_binary_lcm_list(self) -> None:
        sol = ct.REFERENCE_SOLUTIONS["mb04_binary_lcm_list"]
        rng = random.Random(202624)
        cases = [
            "1",
            "1011",
            "1|1|1|1",
            "100|110|101",
            "110|100",
            "101|101",
            "1001|111",
            "1001|111|1|1",
            "1100|101|1|1111",
            "1100|1000|110|100",
            "1111|101|11|1",
        ]
        # Exhaustive pairs (a, b) with 1 <= a, b <= 15 and lcm(a, b) <= 63
        for a in range(1, 16):
            for b in range(1, 16):
                if math.lcm(a, b) <= 63:
                    cases.append(f"{a:b}|{b:b}")
        added = 0
        while added < 80:
            k = rng.randint(1, 4)
            xs = [rng.randint(1, 15) for _ in range(k)]
            lcm_val = 1
            for x in xs:
                lcm_val = math.lcm(lcm_val, x)
            if lcm_val <= 63:
                cases.append("|".join(f"{x:b}" for x in xs))
                added += 1

        for inp in cases:
            out, stats = pm.run_markov_with_stats(
                sol, inp, max_steps=MARKOV_STEP_BUDGET, max_len=MARKOV_LEN_BUDGET
            )
            self.assertEqual(out, oracle_mb04_binary_lcm_list(inp), f"Failed on {inp!r}")
            self.assertLess(stats["steps"], MARKOV_STEP_BUDGET)
            self.assertLess(stats["max_len_seen"], MARKOV_LEN_BUDGET)

    def test_oracle_stress_mb05_binary_rpn_divmod_expr(self) -> None:
        sol = ct.REFERENCE_SOLUTIONS["mb05_binary_rpn_divmod_expr"]
        rng = random.Random(202625)
        cases = [
            "0",
            "1011",
            "1101|11|/|10|*|1101|11|%|+",
            "1010|11|/|101|*",
            "0|101|/",
            "0|101|%",
            "111111|1|/",
            "111111|1|%",
            "10|101|/",
            "10|101|%",
            "1101|1101|/",
            "1101|1101|%",
            "11110|101|/|1011|11|%|+|10|*|101|-",
            "11111|101|/|11111|101|%|*|11|+",
        ]
        # Exhaustive small div/mod checks
        for a in range(0, 16):
            for b in range(1, 8):
                cases.append(f"{a:b}|{b:b}|/")
                cases.append(f"{a:b}|{b:b}|%")

        # Randomized multi-operator RPN expressions
        for _ in range(120):
            toks: list[str] = []
            st: list[int] = []
            n_ops = rng.randint(1, 5)
            ops_done = 0
            while ops_done < n_ops or len(st) > 1:
                can_op = len(st) >= 2
                must_op = ops_done == n_ops
                if can_op and (must_op or len(st) >= 3 or rng.random() < 0.5):
                    a, b = st[-2], st[-1]
                    cands = ["+"]
                    if a >= b:
                        cands.append("-")
                    if a * b <= 63:
                        cands.append("*")
                    if b >= 1:
                        cands.extend(["/", "%"])
                    op = rng.choice(cands)
                    st.pop()
                    st.pop()
                    if op == "+":
                        st.append(a + b)
                    elif op == "-":
                        st.append(a - b)
                    elif op == "*":
                        st.append(a * b)
                    elif op == "/":
                        st.append(a // b)
                    else:
                        st.append(a % b)
                    toks.append(op)
                    ops_done += 1
                else:
                    v = rng.randint(0, 15)
                    st.append(v)
                    toks.append(f"{v:b}")
            if 0 <= st[0] <= 127:
                cases.append("|".join(toks))

        for inp in cases:
            out, stats = pm.run_markov_with_stats(
                sol, inp, max_steps=MARKOV_STEP_BUDGET, max_len=MARKOV_LEN_BUDGET
            )
            self.assertEqual(out, oracle_mb05_binary_rpn_divmod_expr(inp), f"Failed on {inp!r}")
            self.assertLess(stats["steps"], MARKOV_STEP_BUDGET)
            self.assertLess(stats["max_len_seen"], MARKOV_LEN_BUDGET)

    def test_oracle_stress_mb06_base3_expr_to_base2(self) -> None:
        sol = ct.REFERENCE_SOLUTIONS["mb06_base3_expr_to_base2"]
        rng = random.Random(202626)
        cases = [
            "21+12*2",
            "(2+11)*21",
            "102*11+2",
            "0*222+(21+12)*0+0",
            "(((201)))",
            "2*2*2*2*2+102*2+1",
            "((1+2*10)+(11+2)*(1+10))*2+1",
        ]
        # Exhaustive base-3 literals 0..63
        for x in range(64):
            cases.append(_int_to_base3(x))
        for _ in range(120):
            expr, val = _gen_random_mb06(rng)
            if 0 <= val <= 63:
                cases.append(expr)

        for inp in cases:
            out, stats = pm.run_markov_with_stats(
                sol, inp, max_steps=MARKOV_STEP_BUDGET, max_len=MARKOV_LEN_BUDGET
            )
            self.assertEqual(out, oracle_mb06_base3_expr_to_base2(inp), f"Failed on {inp!r}")
            self.assertLess(stats["steps"], MARKOV_STEP_BUDGET)
            self.assertLess(stats["max_len_seen"], MARKOV_LEN_BUDGET)


if __name__ == "__main__":
    unittest.main()
