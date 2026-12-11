"""Comprehensive unit tests for Candidate O (PotetoMarkov-Ultra) and Candidate Q (PotetoThon-Deep-XXL)."""

from __future__ import annotations

import copy
import itertools
import json
import os
import random
import sys
import unittest
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from candidates import cand_b1_deep_trace as b1
from candidates import cand_h_markov as ch
from candidates import cand_o_markov_ultra as co
from candidates import cand_q_deep_trace_xxl as cq
from languages import potetomarkov as pm
from languages import potetothon_deep as ptd

MARKOV_STEP_BUDGET = 80_000
MARKOV_LEN_BUDGET = 4_000


# ---------------------------------------------------------------------------
# Independent Python Oracles for Candidate O (PotetoMarkov-Ultra)
# ---------------------------------------------------------------------------


def oracle_u01_sort_words_lex(s: str) -> str:
    return "|".join(sorted(s.split("|")))


def oracle_u02_rle_binary_encode(s: str) -> str:
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j < n and s[j] == s[i]:
            j += 1
        out.append(f"{s[i]}{j - i:b}")
        i = j
    return "".join(out)


def oracle_u03_binary_rpn_eval(s: str) -> str:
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
        else:
            stack.append(int(tok, 2))
    if len(stack) != 1:
        raise ValueError(f"Invalid RPN stack final size {len(stack)} for {s!r}")
    return f"{stack[0]:b}"


def oracle_u04_binary_infix_eval(expr: str) -> str:
    """Independent recursive-descent parser for parenthesized binary infix arithmetic."""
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
        while pos < n and expr[pos] in "01":
            pos += 1
        if pos == start:
            raise ValueError(f"Expected binary literal at index {pos} in {expr!r}")
        return int(expr[start:pos], 2)

    result = parse_expr()
    if pos != n:
        raise ValueError(f"Trailing characters at index {pos} in {expr!r}")
    return f"{result:b}"


def oracle_u05_dedup_sort_binary_count(s: str) -> str:
    uniq = sorted({int(tok, 2) for tok in s.split("|")})
    return f"{len(uniq):b}#" + "|".join(f"{num:b}" for num in uniq)


def oracle_u06_roman_to_binary(s: str) -> str:
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
    total = 0
    for idx, ch_sym in enumerate(s):
        v = values[ch_sym]
        if idx + 1 < len(s) and v < values[s[idx + 1]]:
            total -= v
        else:
            total += v
    return f"{total:b}"


def _int_to_roman(n: int) -> str:
    table = [
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ]
    parts: list[str] = []
    rem = n
    for val, sym in table:
        while rem >= val:
            parts.append(sym)
            rem -= val
    return "".join(parts)


MARKOV_ORACLES = {
    "u01_sort_words_lex": oracle_u01_sort_words_lex,
    "u02_rle_binary_encode": oracle_u02_rle_binary_encode,
    "u03_binary_rpn_eval": oracle_u03_binary_rpn_eval,
    "u04_binary_infix_eval": oracle_u04_binary_infix_eval,
    "u05_dedup_sort_binary_count": oracle_u05_dedup_sort_binary_count,
    "u06_roman_to_binary": oracle_u06_roman_to_binary,
}


def _gen_random_binary_infix(rng: random.Random, depth: int = 0) -> str:
    if depth >= 3 or rng.random() < 0.35:
        return f"{rng.randint(0, 7):b}"
    kind = rng.choice(["add", "mul", "paren"])
    if kind == "paren":
        return f"({_gen_random_binary_infix(rng, depth + 1)})"
    left = _gen_random_binary_infix(rng, depth + 1)
    right = _gen_random_binary_infix(rng, depth + 1)
    op = "+" if kind == "add" else "*"
    return f"{left}{op}{right}"


# ---------------------------------------------------------------------------
# Branch & Statement Coverage Checker for Candidate Q (PotetoThon-Deep-XXL)
# ---------------------------------------------------------------------------


class _CoverageEvaluator(ptd.Evaluator):
    """Subclass of PotetoThon-Deep Evaluator tracking executed branches and statements."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.hit_stmts: set[int] = set()
        self.hit_branches: set[tuple[int, int]] = set()

    def _exec_stmt(self, stmt: ptd.ASTNode, frame: Any) -> None:
        self.hit_stmts.add(stmt.line)
        if isinstance(stmt, ptd.IfStmt):
            self._tick()
            for idx, (cond_expr, body) in enumerate(stmt.branches):
                cond_val = self._eval(cond_expr, frame)
                if not bool(cond_val):
                    self.hit_branches.add((stmt.line, idx))
                    self._exec_block(body, frame)
                    return
            if stmt.else_body is not None:
                self.hit_branches.add((stmt.line, -1))
                self._exec_block(stmt.else_body, frame)
            return
        super()._exec_stmt(stmt, frame)


def _collect_ast_coverage_targets(
    stmts: list[ptd.ASTNode],
    branches: set[tuple[int, int]],
    stmt_lines: set[int],
) -> None:
    for stmt in stmts:
        stmt_lines.add(stmt.line)
        if isinstance(stmt, ptd.FuncDef):
            _collect_ast_coverage_targets(stmt.body, branches, stmt_lines)
        elif isinstance(stmt, ptd.IfStmt):
            for idx, (_cond, body) in enumerate(stmt.branches):
                branches.add((stmt.line, idx))
                _collect_ast_coverage_targets(body, branches, stmt_lines)
            if stmt.else_body is not None:
                branches.add((stmt.line, -1))
                _collect_ast_coverage_targets(stmt.else_body, branches, stmt_lines)
        elif isinstance(stmt, (ptd.WhileStmt, ptd.ForStmt)):
            _collect_ast_coverage_targets(stmt.body, branches, stmt_lines)


# ---------------------------------------------------------------------------
# Candidate O Tests (PotetoMarkov-Ultra)
# ---------------------------------------------------------------------------


class TestCandidateOMarkovUltra(unittest.TestCase):
    """Verify all 6 Candidate O (PotetoMarkov-Ultra) tasks, 42 tests, budgets, and oracles."""

    def test_suite_structure_exports_and_schema(self) -> None:
        self.assertEqual(co.CANDIDATE_ID, "cand_o_markov_ultra")
        self.assertEqual(co.LANGUAGE_NAME, "PotetoMarkov")
        self.assertIs(co.POTETOMARKOV_SPEC, ch.POTETOMARKOV_SPEC)
        self.assertIs(co.LANGUAGE_SPEC, ch.POTETOMARKOV_SPEC)
        self.assertIs(co.Task, ch.Task)
        self.assertEqual(len(co.TASKS), 6)

        expected_ids = [
            "u01_sort_words_lex",
            "u02_rle_binary_encode",
            "u03_binary_rpn_eval",
            "u04_binary_infix_eval",
            "u05_dedup_sort_binary_count",
            "u06_roman_to_binary",
        ]
        self.assertEqual([t.id for t in co.TASKS], expected_ids)

        total_tests = 0
        for task in co.TASKS:
            with self.subTest(task=task.id):
                self.assertEqual(task.params, ("s",))
                self.assertGreater(len(task.title.strip()), 5)
                self.assertGreater(len(task.description.strip()), 40)
                self.assertEqual(len(task.public_tests), 2, f"{task.id} must have 2 public tests")
                self.assertEqual(len(task.hidden_tests), 5, f"{task.id} must have 5 hidden tests")
                self.assertEqual(len(task.all_tests), 7)
                self.assertIs(co.get_task(task.id), task)
                self.assertIn(task.id, co.REFERENCE_SOLUTIONS)
                self.assertEqual(co.REFERENCE_SOLUTIONS[task.id], task.reference_solution)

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
            co.get_task("nonexistent_ultra_task")

    def test_all_42_benchmark_tests_match_independent_oracles(self) -> None:
        for task in co.TASKS:
            oracle = MARKOV_ORACLES[task.id]
            for (inp,), expected in task.all_tests:
                with self.subTest(task=task.id, inp=inp):
                    self.assertEqual(
                        oracle(inp),
                        expected,
                        f"Oracle mismatch for {task.id} on {inp!r}",
                    )

    def test_all_reference_solutions_pass_42_of_42_under_budget(self) -> None:
        report = co.verify_all(max_steps=MARKOV_STEP_BUDGET, max_len=MARKOV_LEN_BUDGET)
        self.assertEqual(len(report), 6)
        for task in co.TASKS:
            info = report[task.id]
            with self.subTest(task=task.id):
                self.assertTrue(info["passed"], f"{task.id} failed: {info['first_failure']}")
                self.assertEqual(info["num_passed"], 7)
                self.assertEqual(info["num_total"], 7)
                self.assertIsNone(info["error_type"])
                self.assertIsNone(info["first_failure"])
                self.assertLess(info["max_steps_used"], MARKOV_STEP_BUDGET)
                self.assertLess(info["max_len_seen"], MARKOV_LEN_BUDGET)

    def test_oracle_stress_u01_sort_words_lex(self) -> None:
        sol = co.REFERENCE_SOLUTIONS["u01_sort_words_lex"]
        rng = random.Random(202611)
        cases = [
            "a",
            "c",
            "cabba",
            "a|a|a|a|a",
            "ba|ba|ba",
            "aaaaa|aaaa|aaa|aa|a",
            "ababa|abab|aba|ab|a",
            "ccccc|ccccb|cccca|cccc|ccc",
            "cba|cb|c|ba|b",
            "c|b|a|c|b",
            "cab|ab|ca|a|ba",
        ]
        # Exhaustive pairs of length 1..2 over {a,b,c} (12*12 = 144 pairs)
        short_words = ["".join(p) for ln in (1, 2) for p in itertools.product("abc", repeat=ln)]
        for w1 in short_words:
            for w2 in short_words:
                cases.append(f"{w1}|{w2}")
        for _ in range(150):
            k = rng.randint(1, 5)
            words = ["".join(rng.choice("abc") for _ in range(rng.randint(1, 5))) for _ in range(k)]
            cases.append("|".join(words))

        for inp in cases:
            out, stats = pm.run_markov_with_stats(
                sol, inp, max_steps=MARKOV_STEP_BUDGET, max_len=MARKOV_LEN_BUDGET
            )
            self.assertEqual(out, oracle_u01_sort_words_lex(inp), f"Failed on {inp!r}")
            self.assertLess(stats["steps"], MARKOV_STEP_BUDGET)
            self.assertLess(stats["max_len_seen"], MARKOV_LEN_BUDGET)

    def test_oracle_stress_u02_rle_binary_encode(self) -> None:
        sol = co.REFERENCE_SOLUTIONS["u02_rle_binary_encode"]
        # Exhaustive over all strings over {a, b} of lengths 1..9 (1,022 strings)
        for length in range(1, 10):
            for chars in itertools.product("ab", repeat=length):
                s = "".join(chars)
                out, stats = pm.run_markov_with_stats(
                    sol, s, max_steps=MARKOV_STEP_BUDGET, max_len=MARKOV_LEN_BUDGET
                )
                self.assertEqual(out, oracle_u02_rle_binary_encode(s), f"Failed on {s!r}")
                self.assertLess(stats["steps"], MARKOV_STEP_BUDGET)
                self.assertLess(stats["max_len_seen"], MARKOV_LEN_BUDGET)

        # Length-10..14 edge cases
        edge_cases = [
            "a" * 14,
            "b" * 14,
            "ab" * 7,
            "ba" * 7,
            "a" * 8 + "b" * 6,
            "a" * 7 + "b" * 7,
            "a" * 4 + "b" * 2 + "a" * 8,
            "aabbbbaaaabbbb",
            "abbbaaaabbbbaa",
        ]
        for s in edge_cases:
            out, stats = pm.run_markov_with_stats(
                sol, s, max_steps=MARKOV_STEP_BUDGET, max_len=MARKOV_LEN_BUDGET
            )
            self.assertEqual(out, oracle_u02_rle_binary_encode(s), f"Failed on {s!r}")
            self.assertLess(stats["steps"], MARKOV_STEP_BUDGET)
            self.assertLess(stats["max_len_seen"], MARKOV_LEN_BUDGET)

    def test_oracle_stress_u03_binary_rpn_eval(self) -> None:
        sol = co.REFERENCE_SOLUTIONS["u03_binary_rpn_eval"]
        rng = random.Random(202613)
        cases = [
            "0",
            "1",
            "1111",
            "0|0|+",
            "0|0|-",
            "0|0|*",
            "101|0|+",
            "0|101|+",
            "101|0|-",
            "101|101|-",
            "1000|1|-",
            "1000|111|-",
            "1111|0|*",
            "0|1111|*",
            "1111|1111|*",
            "101|11|+|10|*",
            "1010|11|-|10|*",
            "11|10|101|*|+",
            "111|101|11|10|*|+|*|1101|-",
            "1010|101|11|10|*|+|111|-|-",
        ]
        for _ in range(150):
            n_ops = rng.randint(1, 4)
            tokens: list[str] = []
            stack: list[int] = []
            for _i in range(2):
                v = rng.randint(0, 15)
                tokens.append(f"{v:b}")
                stack.append(v)
            ops_done = 0
            while ops_done < n_ops:
                if len(stack) >= 2 and (len(stack) >= 4 or rng.random() < 0.6):
                    op = rng.choice(["+", "-", "*"])
                    b, a = stack[-1], stack[-2]
                    if op == "-" and a < b:
                        op = "+"
                    if op == "*" and a * b > 255:
                        op = "+"
                    stack.pop()
                    stack.pop()
                    if op == "+":
                        stack.append(a + b)
                    elif op == "-":
                        stack.append(a - b)
                    else:
                        stack.append(a * b)
                    tokens.append(op)
                    ops_done += 1
                else:
                    v = rng.randint(0, 15)
                    tokens.append(f"{v:b}")
                    stack.append(v)
            while len(stack) > 1:
                b, a = stack.pop(), stack.pop()
                if a >= b and rng.random() < 0.4:
                    stack.append(a - b)
                    tokens.append("-")
                elif a * b <= 255 and rng.random() < 0.4:
                    stack.append(a * b)
                    tokens.append("*")
                else:
                    stack.append(a + b)
                    tokens.append("+")
            cases.append("|".join(tokens))

        for inp in cases:
            out, stats = pm.run_markov_with_stats(
                sol, inp, max_steps=MARKOV_STEP_BUDGET, max_len=MARKOV_LEN_BUDGET
            )
            self.assertEqual(out, oracle_u03_binary_rpn_eval(inp), f"Failed on {inp!r}")
            self.assertLess(stats["steps"], MARKOV_STEP_BUDGET)
            self.assertLess(stats["max_len_seen"], MARKOV_LEN_BUDGET)

    def test_oracle_stress_u04_binary_infix_eval(self) -> None:
        sol = co.REFERENCE_SOLUTIONS["u04_binary_infix_eval"]
        rng = random.Random(202614)
        cases = [
            "0",
            "1",
            "101",
            "(0)",
            "(((101)))",
            "0+0",
            "0*0",
            "0*111+101",
            "(101+11)*0",
            "(101+11)*10+1",
            "11+10*101",
            "((10+1)*(11+1))*10",
            "10*11*10+1*11+10*10*10",
            "((1+10*11)+(11+10)*(1+10))*11+10",
            "111*111+111*11+11*1+1",
            "(1+1)*(1+1)*(1+1)*(1+1)*(1+1)",
        ]
        while len(cases) < 220:
            expr = _gen_random_binary_infix(rng)
            val = int(oracle_u04_binary_infix_eval(expr), 2)
            if val <= 127:
                cases.append(expr)

        for expr in cases:
            out, stats = pm.run_markov_with_stats(
                sol, expr, max_steps=MARKOV_STEP_BUDGET, max_len=MARKOV_LEN_BUDGET
            )
            self.assertEqual(out, oracle_u04_binary_infix_eval(expr), f"Failed on {expr!r}")
            self.assertLess(stats["steps"], MARKOV_STEP_BUDGET)
            self.assertLess(stats["max_len_seen"], MARKOV_LEN_BUDGET)

    def test_oracle_stress_u05_dedup_sort_binary_count(self) -> None:
        sol = co.REFERENCE_SOLUTIONS["u05_dedup_sort_binary_count"]
        rng = random.Random(202615)
        cases: list[list[int]] = [[x, y] for x in range(12) for y in range(12)]
        cases += [
            [0],
            [31],
            [0, 0, 0, 0, 0, 0],
            [31, 31, 31, 31, 31, 31],
            [31, 30, 29, 28, 27, 26],
            [31, 16, 15, 8, 7, 0],
            [5, 3, 5, 0, 3],
            [1, 0, 1, 0, 1, 0],
            [15, 16, 15, 16, 8, 8],
        ]
        for _ in range(150):
            k = rng.randint(1, 6)
            cases.append([rng.randint(0, 31) for _ in range(k)])

        for nums in cases:
            inp = "|".join(f"{n:b}" for n in nums)
            out, stats = pm.run_markov_with_stats(
                sol, inp, max_steps=MARKOV_STEP_BUDGET, max_len=MARKOV_LEN_BUDGET
            )
            self.assertEqual(out, oracle_u05_dedup_sort_binary_count(inp), f"Failed on {inp!r}")
            self.assertLess(stats["steps"], MARKOV_STEP_BUDGET)
            self.assertLess(stats["max_len_seen"], MARKOV_LEN_BUDGET)

    def test_oracle_exhaustive_u06_roman_to_binary(self) -> None:
        sol = co.REFERENCE_SOLUTIONS["u06_roman_to_binary"]
        # Exhaustive over ALL integers 1..99
        for n in range(1, 100):
            roman = _int_to_roman(n)
            expected = f"{n:b}"
            self.assertEqual(oracle_u06_roman_to_binary(roman), expected)
            out, stats = pm.run_markov_with_stats(
                sol, roman, max_steps=MARKOV_STEP_BUDGET, max_len=MARKOV_LEN_BUDGET
            )
            self.assertEqual(out, expected, f"Failed on {roman!r} ({n})")
            self.assertLess(stats["steps"], MARKOV_STEP_BUDGET)
            self.assertLess(stats["max_len_seen"], MARKOV_LEN_BUDGET)


# ---------------------------------------------------------------------------
# Candidate Q Tests (PotetoThon-Deep-XXL)
# ---------------------------------------------------------------------------


class TestCandidateQDeepTraceXXL(unittest.TestCase):
    """Verify all 6 Candidate Q (PotetoThon-Deep-XXL) trace tasks, budgets, and coverage."""

    def test_suite_schema_exports_and_specs(self) -> None:
        self.assertEqual(cq.CANDIDATE_ID, "cand_q_deep_trace_xxl")
        self.assertEqual(cq.LANGUAGE_NAME, "PotetoThon-Deep")
        self.assertIs(cq.POTETOTHON_DEEP_SPEC, b1.POTETOTHON_DEEP_SPEC)
        self.assertIs(cq.TraceTask, b1.TraceTask)
        self.assertEqual(len(cq.TRACE_XXL_TASKS), 6)

        expected_ids = [
            "btxx01_triple_thunk_cascade",
            "btxx02_recursive_dynamic_ledger",
            "btxx03_matrix_jensen_sweeper",
            "btxx04_bytecode_vm_xxl",
            "btxx05_mutual_coroutine_sim",
            "btxx06_ultimate_gauntlet_xxl",
        ]
        self.assertEqual([t.id for t in cq.TRACE_XXL_TASKS], expected_ids)
        for task in cq.TRACE_XXL_TASKS:
            self.assertIs(cq.get_task(task.id), task)
        with self.assertRaises(KeyError):
            cq.get_task("nonexistent_xxl_task")

    def test_line_counts_function_counts_rules_and_json_roundtrip(self) -> None:
        for task in cq.TRACE_XXL_TASKS:
            with self.subTest(task=task.id):
                lines = task.code.splitlines()
                nonempty = [ln for ln in lines if ln.strip()]
                self.assertGreaterEqual(
                    len(nonempty), 85, f"{task.id} too short ({len(nonempty)} non-empty lines)"
                )
                self.assertLessEqual(
                    len(nonempty), 115, f"{task.id} too long ({len(nonempty)} non-empty lines)"
                )

                defs = [ln for ln in nonempty if ln.lstrip().startswith("def ")]
                self.assertGreaterEqual(len(defs), 5, f"{task.id} needs 5-6 functions, got {len(defs)}")
                self.assertLessEqual(len(defs), 6, f"{task.id} needs 5-6 functions, got {len(defs)}")

                self.assertEqual(
                    set(task.rules_exercised),
                    {"D1", "D2", "D3", "D4", "D5"},
                    f"{task.id} must exercise all 5 rules D1..D5",
                )

                # JSON round-trip must preserve exact value & bool/int types
                encoded = json.dumps(task.expected_output)
                decoded = json.loads(encoded)
                self.assertTrue(
                    ptd.strict_equal(decoded, task.expected_output),
                    f"{task.id} expected_output failed strict JSON round-trip",
                )

    def test_exact_outputs_and_step_budgets(self) -> None:
        for task in cq.TRACE_XXL_TASKS:
            with self.subTest(task=task.id):
                actual, steps = ptd.run_function_with_stats(
                    task.code,
                    task.func_name,
                    task.args,
                    max_steps=10_000,
                )
                self.assertTrue(
                    ptd.strict_equal(actual, task.expected_output),
                    f"{task.id}: expected {task.expected_output!r}, got {actual!r}",
                )
                self.assertGreaterEqual(steps, 2_200, f"{task.id} too few steps ({steps})")
                self.assertLessEqual(steps, 5_000, f"{task.id} too many steps ({steps})")
                self.assertGreaterEqual(steps, 2_400, f"{task.id} below 2,400 target ({steps})")
                self.assertLessEqual(steps, 4_800, f"{task.id} above 4,800 target ({steps})")

    def test_zero_unused_dead_branches_and_full_statement_coverage(self) -> None:
        for task in cq.TRACE_XXL_TASKS:
            with self.subTest(task=task.id):
                program = ptd.parse(task.code)
                ev = _CoverageEvaluator(max_steps=10_000, max_depth=200)
                global_frame = ev.exec_program(program)
                fn = global_frame.values[task.func_name]
                actual = ev.invoke_entrypoint(
                    fn,
                    [copy.deepcopy(a) for a in task.args],
                    global_frame,
                )
                self.assertTrue(ptd.strict_equal(actual, task.expected_output))

                all_branches: set[tuple[int, int]] = set()
                all_stmt_lines: set[int] = set()
                _collect_ast_coverage_targets(program.body, all_branches, all_stmt_lines)

                missed_branches = sorted(all_branches - ev.hit_branches)
                missed_stmts = sorted(all_stmt_lines - ev.hit_stmts)
                self.assertEqual(
                    missed_branches,
                    [],
                    f"{task.id} has unused dead branches: {missed_branches}",
                )
                self.assertEqual(
                    missed_stmts,
                    [],
                    f"{task.id} has unexecuted statements on lines: {missed_stmts}",
                )

    def test_verify_all_helper(self) -> None:
        report = cq.verify_all(max_steps=10_000)
        self.assertEqual(len(report), 6)
        for task_id, info in report.items():
            with self.subTest(task=task_id):
                self.assertTrue(info["passed"], f"{task_id} failed verify_all: {info}")
                self.assertGreaterEqual(info["steps"], 2_200)
                self.assertLessEqual(info["steps"], 5_000)


if __name__ == "__main__":
    unittest.main()
