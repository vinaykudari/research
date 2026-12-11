"""Comprehensive unit, oracle, and exhaustive stress tests for PotetoFractran and Candidate S."""

from __future__ import annotations

import math
import os
import random
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from candidates import cand_s_fractran as cs
from languages import potetofractran as pf


# ---------------------------------------------------------------------------
# Independent Python Reference Oracles
# ---------------------------------------------------------------------------


def oracle_fr01_divmod(a: int, b: int) -> list[int]:
    assert a >= 0 and b >= 1
    return [a // b, a % b]


def oracle_fr02_gcd_lcm(a: int, b: int) -> list[int]:
    assert a >= 1 and b >= 1
    g = math.gcd(a, b)
    return [g, (a * b) // g]


def oracle_fr03_isqrt_floor(n: int) -> list[int]:
    assert n >= 0
    return [math.isqrt(n)]


def oracle_fr04_is_prime(n: int) -> list[int]:
    assert n >= 0
    if n < 2:
        return [0]
    d = 2
    while d * d <= n:
        if n % d == 0:
            return [0]
        d += 1
    return [1]


def oracle_fr05_collatz_steps(n: int) -> list[int]:
    assert n >= 1
    x = n
    steps = 0
    peak = n
    while x != 1:
        x = x // 2 if x % 2 == 0 else 3 * x + 1
        steps += 1
        if x > peak:
            peak = x
    return [steps, peak]


def oracle_fr06_fib_mod(n: int, m: int) -> list[int]:
    assert n >= 0 and m >= 2
    a, b = 0, 1
    for _ in range(n):
        a, b = b, (a + b) % m
    return [a % m]


ORACLES = {
    "fr01_divmod": oracle_fr01_divmod,
    "fr02_gcd_lcm": oracle_fr02_gcd_lcm,
    "fr03_isqrt_floor": oracle_fr03_isqrt_floor,
    "fr04_is_prime": oracle_fr04_is_prime,
    "fr05_collatz_steps": oracle_fr05_collatz_steps,
    "fr06_fib_mod": oracle_fr06_fib_mod,
}


# ---------------------------------------------------------------------------
# Part 1: PotetoFractran Parser & Syntax Limits
# ---------------------------------------------------------------------------


class TestPotetoFractranParser(unittest.TestCase):
    def test_empty_and_comments_only_program(self) -> None:
        src = """
        // Leading comment
            // Indented comment

        """
        prog = pf.parse_fractran(src)
        self.assertEqual(len(prog.rules), 0)
        self.assertEqual(len(prog.tokens), 0)
        out, stats = pf.run_fractran_with_stats(src, {"a": 4, "start": 1}, ("a", "b"))
        self.assertEqual(out, [4, 0])
        self.assertEqual(stats["steps"], 0)
        self.assertFalse(stats["halted_by_rule"])

    def test_exponents_star_separators_and_repeated_tokens(self) -> None:
        src = """
        // Space, *, ^k, and repeated tokens on same side
        s1 * a^2 b -> s2 * out^3
        s2 a a -> s3 * out out^2
        s3 ->. EMPTY
        """
        prog = pf.parse_fractran(src)
        self.assertEqual(len(prog.rules), 3)
        self.assertEqual(prog.rules[0].lhs_dict, {"s1": 1, "a": 2, "b": 1})
        self.assertEqual(prog.rules[0].rhs_dict, {"s2": 1, "out": 3})
        self.assertFalse(prog.rules[0].halting)

        self.assertEqual(prog.rules[1].lhs_dict, {"s2": 1, "a": 2})
        self.assertEqual(prog.rules[1].rhs_dict, {"s3": 1, "out": 3})

        self.assertEqual(prog.rules[2].lhs_dict, {"s3": 1})
        self.assertEqual(prog.rules[2].rhs_dict, {})
        self.assertTrue(prog.rules[2].halting)

        out, stats = pf.run_fractran_with_stats(
            src, {"s1": 1, "a": 4, "b": 1}, ("out", "a")
        )
        self.assertEqual(out, [6, 0])
        self.assertEqual(stats["steps"], 3)
        self.assertTrue(stats["halted_by_rule"])

    def test_empty_lhs_catch_all_and_halting(self) -> None:
        src_fallthrough = """
        flag ->. out^5
        EMPTY -> flag
        """
        out, stats = pf.run_fractran_with_stats(src_fallthrough, {}, ("out", "flag"))
        self.assertEqual(out, [5, 0])
        self.assertEqual(stats["steps"], 2)
        self.assertTrue(stats["halted_by_rule"])

        src_halt = "EMPTY ->. out^2"
        out2, stats2 = pf.run_fractran_with_stats(src_halt, {}, ("out",))
        self.assertEqual(out2, [2])
        self.assertEqual(stats2["steps"], 1)
        self.assertTrue(stats2["halted_by_rule"])

    def test_malformed_syntax_rejected(self) -> None:
        bad_programs = [
            "a b",                        # missing arrow
            "a => b",                     # wrong arrow
            "a --> b",                    # invalid arrow prefix
            "a ->.. b",                   # extra dot
            "a -> b -> c",                # multiple arrows
            "a ->",                       # missing RHS
            "-> b",                       # missing LHS
            "a ->. ",                     # missing RHS after halting arrow
            "a -> b // inline comment",   # inline comment forbidden
            "A -> b",                     # uppercase token invalid
            "1a -> b",                    # token starting with digit
            "_a -> b",                    # token starting with underscore
            "a-b -> c",                   # hyphen in token name
            "EMPTY a -> b",               # EMPTY mixed with token
            "a -> EMPTY b",               # EMPTY mixed with token on RHS
            "EMPTY^2 -> b",               # exponent on EMPTY
            "* a -> b",                   # leading star
            "a * -> b",                   # trailing star
            "a * * b -> c",               # consecutive stars
            "a**b -> c",                  # double star
            "a^0 -> b",                   # zero exponent
            "a^-1 -> b",                  # negative exponent
            "a^+2 -> b",                  # signed exponent
            "a^ -> b",                    # missing exponent
            "a^b -> c",                   # non-integer exponent
            "a^2^3 -> c",                 # chained exponent
            "a ^ 2 -> c",                 # spaces around ^
            "a^² -> c",                   # non-ASCII digit exponent
        ]
        for bad in bad_programs:
            with self.subTest(bad=bad):
                with self.assertRaises(pf.PotetoFractranParseError):
                    pf.parse_fractran(bad)

        with self.assertRaises(pf.PotetoFractranParseError):
            pf.parse_fractran(123)  # type: ignore[arg-type]

    def test_rule_limit_exact_boundary_300_vs_301(self) -> None:
        ok_src = "\n".join(f"r{i} -> r{i + 1}" for i in range(pf.MAX_RULES))
        prog = pf.parse_fractran(ok_src)
        self.assertEqual(len(prog.rules), pf.MAX_RULES)

        too_many = "\n".join(f"r{i} -> r{i + 1}" for i in range(pf.MAX_RULES + 1))
        with self.assertRaises(pf.PotetoFractranParseError):
            pf.parse_fractran(too_many)


# ---------------------------------------------------------------------------
# Part 2: Execution Semantics, Priority, Limits & Evaluator Schema
# ---------------------------------------------------------------------------


class TestPotetoFractranExecution(unittest.TestCase):
    def test_top_to_bottom_priority_order(self) -> None:
        # Rule 1 requires both a and b; Rule 2 requires a only; Rule 3 requires b only.
        src = """
        start a b ->. both
        start a ->. only_a
        start b ->. only_b
        start ->. neither
        """
        self.assertEqual(
            pf.run_fractran(src, {"start": 1, "a": 1, "b": 1}, ("both", "only_a", "only_b", "neither")),
            [1, 0, 0, 0],
        )
        self.assertEqual(
            pf.run_fractran(src, {"start": 1, "a": 2}, ("both", "only_a", "only_b", "neither")),
            [0, 1, 0, 0],
        )
        self.assertEqual(
            pf.run_fractran(src, {"start": 1, "b": 3}, ("both", "only_a", "only_b", "neither")),
            [0, 0, 1, 0],
        )
        self.assertEqual(
            pf.run_fractran(src, {"start": 1}, ("both", "only_a", "only_b", "neither")),
            [0, 0, 0, 1],
        )

    def test_halting_rule_stops_immediately_even_if_higher_rule_matches(self) -> None:
        src = """
        bad -> bad
        start ->. bad ok
        """
        out, stats = pf.run_fractran_with_stats(src, {"start": 1}, ("ok", "bad"))
        self.assertEqual(out, [1, 1])
        self.assertEqual(stats["steps"], 1)
        self.assertTrue(stats["halted_by_rule"])

    def test_natural_halt_when_no_rule_matches(self) -> None:
        src = "a -> b"
        out, stats = pf.run_fractran_with_stats(src, {"a": 4}, ("a", "b"))
        self.assertEqual(out, [0, 4])
        self.assertEqual(stats["steps"], 4)
        self.assertFalse(stats["halted_by_rule"])

    def test_step_limit_exact_boundary(self) -> None:
        src = "a -> b"
        out, stats = pf.run_fractran_with_stats(src, {"a": 5}, ("b",), max_steps=5)
        self.assertEqual(out, [5])
        self.assertEqual(stats["steps"], 5)

        with self.assertRaises(pf.PotetoFractranStepLimitError):
            pf.run_fractran(src, {"a": 5}, ("b",), max_steps=4)

        # Halting rule at exact max_steps boundary
        src_halt = """
        a -> b
        b ->. c
        """
        out2, stats2 = pf.run_fractran_with_stats(src_halt, {"a": 1}, ("c",), max_steps=2)
        self.assertEqual(out2, [1])
        self.assertEqual(stats2["steps"], 2)
        with self.assertRaises(pf.PotetoFractranStepLimitError):
            pf.run_fractran(src_halt, {"a": 1}, ("c",), max_steps=1)

    def test_overflow_limit_exact_boundary(self) -> None:
        # Exactly MAX_TOKENS initially and after rewrite succeeds
        src_same = "a -> b"
        out = pf.run_fractran(src_same, {"a": pf.MAX_TOKENS}, ("b",))
        self.assertEqual(out, [pf.MAX_TOKENS])

        # Initial bag > MAX_TOKENS fails immediately
        with self.assertRaises(pf.PotetoFractranOverflowError):
            pf.run_fractran(src_same, {"a": pf.MAX_TOKENS + 1}, ("b",))

        # Mid-execution growth crossing MAX_TOKENS fails
        src_grow = "start -> x^50001"
        with self.assertRaises(pf.PotetoFractranOverflowError):
            pf.run_fractran(src_grow, {"start": 1}, ("x",))

        # Exact MAX_TOKENS after growth succeeds
        src_exact = "start -> x^50000"
        out_exact, stats_exact = pf.run_fractran_with_stats(src_exact, {"start": 1}, ("x",))
        self.assertEqual(out_exact, [50_000])
        self.assertEqual(stats_exact["max_tokens_seen"], 50_000)

    def test_invalid_runtime_inputs_rejected(self) -> None:
        src = "a -> b"
        with self.assertRaises(pf.PotetoFractranInputError):
            pf.run_fractran(src, {"a": -1}, ("b",))
        with self.assertRaises(pf.PotetoFractranInputError):
            pf.run_fractran(src, {"a": True}, ("b",))  # type: ignore[dict-item]
        with self.assertRaises(pf.PotetoFractranInputError):
            pf.run_fractran(src, {"Bad": 1}, ("b",))
        with self.assertRaises(pf.PotetoFractranInputError):
            pf.run_fractran(src, {"a": 1}, ("Bad",))
        with self.assertRaises(pf.PotetoFractranInputError):
            pf.run_fractran(src, {"a": 1}, "b")  # type: ignore[arg-type]

    def test_evaluate_tests_schema_and_wrong_answer(self) -> None:
        # 1. Passing suite (verifies automatic start=1 injection)
        good = """
        start -> loop
        loop a b -> loop out
        loop -> done
        done ->. EMPTY
        """
        tests = [((3, 5), [3]), ((7, 2), [2]), ((0, 4), [0])]
        res = pf.evaluate_tests(good, tests, input_tokens=("a", "b"), output_tokens=("out",))
        self.assertTrue(res["passed"])
        self.assertEqual(res["num_passed"], 3)
        self.assertEqual(res["num_total"], 3)
        self.assertIsNone(res["error_type"])
        self.assertIsNone(res["error_message"])
        self.assertIsNone(res["first_failure"])

        # 2. WrongAnswer on mismatch (error_type must be 'WrongAnswer', NEVER None)
        wrong = "start ->. out^3"
        res_wa = pf.evaluate_tests(wrong, tests, input_tokens=("a", "b"), output_tokens=("out",))
        self.assertFalse(res_wa["passed"])
        self.assertEqual(res_wa["num_passed"], 1)
        self.assertEqual(res_wa["num_total"], 3)
        self.assertEqual(res_wa["error_type"], "WrongAnswer")
        self.assertIsNotNone(res_wa["error_message"])
        self.assertIsNotNone(res_wa["first_failure"])
        self.assertEqual(res_wa["first_failure"]["test_index"], 1)
        self.assertEqual(res_wa["first_failure"]["args"], [7, 2])
        self.assertEqual(res_wa["first_failure"]["expected"], [2])
        self.assertEqual(res_wa["first_failure"]["actual"], [3])
        self.assertEqual(res_wa["first_failure"]["error_type"], "WrongAnswer")

        # 3. Parse error schema
        res_pe = pf.evaluate_tests("bad => syntax", tests, input_tokens=("a", "b"), output_tokens=("out",))
        self.assertFalse(res_pe["passed"])
        self.assertEqual(res_pe["num_passed"], 0)
        self.assertEqual(res_pe["error_type"], "PotetoFractranParseError")
        self.assertIsNone(res_pe["first_failure"])

        # 4. Step limit error schema
        res_sl = pf.evaluate_tests(
            "start -> start", tests, input_tokens=("a", "b"), output_tokens=("out",), max_steps=10
        )
        self.assertFalse(res_sl["passed"])
        self.assertEqual(res_sl["error_type"], "PotetoFractranStepLimitError")
        self.assertEqual(res_sl["first_failure"]["error_type"], "PotetoFractranStepLimitError")

        # 5. Overflow error schema
        res_ov = pf.evaluate_tests(
            "start -> start out^100",
            tests,
            input_tokens=("a", "b"),
            output_tokens=("out",),
            max_tokens=500,
        )
        self.assertFalse(res_ov["passed"])
        self.assertEqual(res_ov["error_type"], "PotetoFractranOverflowError")
        self.assertEqual(res_ov["first_failure"]["error_type"], "PotetoFractranOverflowError")


# ---------------------------------------------------------------------------
# Part 3: Spec Example & Candidate S Benchmark Verification
# ---------------------------------------------------------------------------


class TestCandidateSBenchmark(unittest.TestCase):
    def test_spec_worked_example_min_ab(self) -> None:
        blocks = re.findall(
            r"```potetofractran\n(.*?)```",
            cs.POTETOFRACTRAN_SPEC,
            flags=re.DOTALL,
        )
        self.assertEqual(len(blocks), 1, "Spec must include exactly one potetofractran worked example")
        example_src = blocks[0]
        prog = pf.parse_fractran(example_src)
        self.assertEqual(len(prog.rules), 4, "Worked example in spec must have exactly 4 rules")

        for a in range(21):
            for b in range(21):
                init_bag = pf.build_init_bag(("a", "b"), (a, b))
                out, stats = pf.run_program_with_stats(prog, init_bag, ("out",))
                self.assertEqual(out, [min(a, b)], f"Failed min({a}, {b})")
                self.assertLess(stats["steps"], 100)

    def test_candidate_metadata_and_structure(self) -> None:
        self.assertEqual(cs.CANDIDATE_ID, "cand_s_fractran")
        self.assertEqual(cs.LANGUAGE_NAME, "PotetoFractran")
        self.assertEqual(cs.LANGUAGE_SPEC, cs.POTETOFRACTRAN_SPEC)
        self.assertEqual(len(cs.TASKS), 6)

        expected_ids = [
            "fr01_divmod",
            "fr02_gcd_lcm",
            "fr03_isqrt_floor",
            "fr04_is_prime",
            "fr05_collatz_steps",
            "fr06_fib_mod",
        ]
        self.assertEqual([t.id for t in cs.TASKS], expected_ids)
        self.assertEqual(set(cs.REFERENCE_SOLUTIONS.keys()), set(expected_ids))

        total_tests = 0
        for task in cs.TASKS:
            self.assertEqual(len(task.public_tests), 2, f"{task.id} must have 2 public tests")
            self.assertEqual(len(task.hidden_tests), 5, f"{task.id} must have 5 hidden tests")
            self.assertEqual(len(task.all_tests), 7)
            total_tests += len(task.all_tests)
            self.assertIs(cs.get_task(task.id), task)
            prompt = cs.build_task_prompt(task)
            self.assertIn(task.id, prompt)
            self.assertIn("PotetoFractran", prompt)

            # Verify every hardcoded expected output matches the independent Python oracle
            oracle = ORACLES[task.id]
            for args, expected in task.all_tests:
                self.assertEqual(
                    expected,
                    oracle(*args),
                    f"Hardcoded test mismatch for {task.id} on args={args}",
                )

        self.assertEqual(total_tests, 42)
        with self.assertRaises(KeyError):
            cs.get_task("nonexistent_task")

    def test_all_42_benchmark_tests_pass_under_100k_steps(self) -> None:
        report = cs.verify_all(max_steps=100_000)
        self.assertEqual(len(report), 6)
        total_passed = 0
        for task in cs.TASKS:
            entry = report[task.id]
            self.assertTrue(entry["passed"], f"{task.id} failed: {entry}")
            self.assertEqual(entry["num_passed"], 7)
            self.assertEqual(entry["num_total"], 7)
            self.assertIsNone(entry["error_type"])
            self.assertLess(entry["max_steps_used"], 100_000)
            self.assertLessEqual(entry["max_tokens_seen"], pf.MAX_TOKENS)
            self.assertLessEqual(entry["num_rules"], pf.MAX_RULES)
            total_passed += entry["num_passed"]
        self.assertEqual(total_passed, 42)

    def test_evaluate_task_public_and_hidden(self) -> None:
        for task in cs.TASKS:
            pub_res = cs.evaluate_task(task.id, task.reference_solution, include_hidden=False)
            self.assertTrue(pub_res["passed"])
            self.assertEqual(pub_res["num_total"], 2)

            all_res = cs.evaluate_task(task.id, task.reference_solution, include_hidden=True)
            self.assertTrue(all_res["passed"])
            self.assertEqual(all_res["num_total"], 7)

        # Bad solution must fail with WrongAnswer
        bad_res = cs.evaluate_task("fr01_divmod", "start ->. EMPTY", include_hidden=True)
        self.assertFalse(bad_res["passed"])
        self.assertEqual(bad_res["error_type"], "WrongAnswer")

    def test_fr06_unreduced_fibonacci_overflows_50k_tokens(self) -> None:
        # A naive Fibonacci solution that does NOT reduce mod m at every step
        # must hit PotetoFractranOverflowError on fr06_fib_mod (F(26) = 121,393 > 50,000).
        naive_unreduced = """
        start -> loop b
        loop n -> add_a
        loop -> done
        add_a a -> add_a s
        add_a -> add_b
        add_b b -> add_b a s
        add_b -> move_s
        move_s s -> move_s b
        move_s -> loop
        done a -> done ans
        done ->. EMPTY
        """
        res = cs.evaluate_task("fr06_fib_mod", naive_unreduced, include_hidden=True)
        self.assertFalse(res["passed"])
        # Fails on public (7,5) with WrongAnswer, and specifically overflows on hidden (26,23)
        with self.assertRaises(pf.PotetoFractranOverflowError):
            pf.run_fractran(
                naive_unreduced,
                pf.build_init_bag(("n", "m"), (26, 23)),
                ("ans",),
            )


# ---------------------------------------------------------------------------
# Part 4: Exhaustive & Randomized Oracle Stress Tests Across All 6 Tasks
# ---------------------------------------------------------------------------


class TestExhaustiveAndStressOracles(unittest.TestCase):
    def test_exhaustive_fr01_divmod(self) -> None:
        task = cs.get_task("fr01_divmod")
        prog = pf.parse_fractran(task.reference_solution)
        max_steps_seen = 0
        for a in range(0, 61):
            for b in range(1, 16):
                out, stats = pf.run_program_with_stats(
                    prog,
                    pf.build_init_bag(task.input_tokens, (a, b)),
                    task.output_tokens,
                    max_steps=100_000,
                )
                self.assertEqual(out, oracle_fr01_divmod(a, b), f"divmod({a}, {b})")
                max_steps_seen = max(max_steps_seen, stats["steps"])
        self.assertLess(max_steps_seen, 100_000)

    def test_exhaustive_fr02_gcd_lcm(self) -> None:
        task = cs.get_task("fr02_gcd_lcm")
        prog = pf.parse_fractran(task.reference_solution)
        max_steps_seen = 0
        for a in range(1, 26):
            for b in range(1, 26):
                out, stats = pf.run_program_with_stats(
                    prog,
                    pf.build_init_bag(task.input_tokens, (a, b)),
                    task.output_tokens,
                    max_steps=100_000,
                )
                self.assertEqual(out, oracle_fr02_gcd_lcm(a, b), f"gcd_lcm({a}, {b})")
                max_steps_seen = max(max_steps_seen, stats["steps"])
        self.assertLess(max_steps_seen, 100_000)

    def test_exhaustive_fr03_isqrt_floor(self) -> None:
        task = cs.get_task("fr03_isqrt_floor")
        prog = pf.parse_fractran(task.reference_solution)
        max_steps_seen = 0
        for n in range(0, 101):
            out, stats = pf.run_program_with_stats(
                prog,
                pf.build_init_bag(task.input_tokens, (n,)),
                task.output_tokens,
                max_steps=100_000,
            )
            self.assertEqual(out, oracle_fr03_isqrt_floor(n), f"isqrt({n})")
            max_steps_seen = max(max_steps_seen, stats["steps"])
        self.assertLess(max_steps_seen, 100_000)

    def test_exhaustive_fr04_is_prime(self) -> None:
        task = cs.get_task("fr04_is_prime")
        prog = pf.parse_fractran(task.reference_solution)
        max_steps_seen = 0
        for n in range(0, 54):
            out, stats = pf.run_program_with_stats(
                prog,
                pf.build_init_bag(task.input_tokens, (n,)),
                task.output_tokens,
                max_steps=100_000,
            )
            self.assertEqual(out, oracle_fr04_is_prime(n), f"is_prime({n})")
            max_steps_seen = max(max_steps_seen, stats["steps"])
        self.assertLess(max_steps_seen, 100_000)

    def test_exhaustive_fr05_collatz_steps(self) -> None:
        task = cs.get_task("fr05_collatz_steps")
        prog = pf.parse_fractran(task.reference_solution)
        max_steps_seen = 0
        # Full domain 1..20 plus extra stress inputs up to 26
        for n in range(1, 27):
            out, stats = pf.run_program_with_stats(
                prog,
                pf.build_init_bag(task.input_tokens, (n,)),
                task.output_tokens,
                max_steps=100_000,
            )
            self.assertEqual(out, oracle_fr05_collatz_steps(n), f"collatz({n})")
            max_steps_seen = max(max_steps_seen, stats["steps"])
        self.assertLess(max_steps_seen, 100_000)

    def test_exhaustive_and_randomized_fr06_fib_mod(self) -> None:
        task = cs.get_task("fr06_fib_mod")
        prog = pf.parse_fractran(task.reference_solution)
        max_steps_seen = 0
        max_tokens_seen = 0

        # Exhaustive over n in 0..30 for representative moduli spanning 2..30
        for m in (2, 3, 5, 7, 12, 19, 23, 29, 30):
            for n in range(0, 31):
                out, stats = pf.run_program_with_stats(
                    prog,
                    pf.build_init_bag(task.input_tokens, (n, m)),
                    task.output_tokens,
                    max_steps=100_000,
                )
                self.assertEqual(out, oracle_fr06_fib_mod(n, m), f"fib_mod({n}, {m})")
                max_steps_seen = max(max_steps_seen, stats["steps"])
                max_tokens_seen = max(max_tokens_seen, stats["max_tokens_seen"])

        # Deterministic randomized stress across full 0..30 x 2..30 grid
        rng = random.Random(20261210)
        for _ in range(200):
            n = rng.randint(0, 30)
            m = rng.randint(2, 30)
            out, stats = pf.run_program_with_stats(
                prog,
                pf.build_init_bag(task.input_tokens, (n, m)),
                task.output_tokens,
                max_steps=100_000,
            )
            self.assertEqual(out, oracle_fr06_fib_mod(n, m), f"fib_mod({n}, {m})")
            max_steps_seen = max(max_steps_seen, stats["steps"])
            max_tokens_seen = max(max_tokens_seen, stats["max_tokens_seen"])

        self.assertLess(max_steps_seen, 100_000)
        self.assertLess(max_tokens_seen, 500)


if __name__ == "__main__":
    unittest.main()
