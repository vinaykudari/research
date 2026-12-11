"""Comprehensive unit & exhaustive oracle tests for PotetoCA and Candidate N."""

from __future__ import annotations

import itertools
import os
import random
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from candidates import cand_n_ca1d as cn
from languages import potetoca as ca


# ---------------------------------------------------------------------------
# Independent Python Reference Oracles
# ---------------------------------------------------------------------------


def oracle_ca01_sort_01(s: str) -> str:
    return "0" * s.count("0") + "1" * s.count("1")


def oracle_ca02_parity_broadcast(s: str) -> str:
    ch = "O" if (s.count("1") % 2 == 1) else "E"
    return ch * len(s)


def oracle_ca03_exact_midpoint(s: str) -> str:
    n = len(s)
    assert n >= 1 and n % 2 == 1 and set(s) == {"."}
    half = (n - 1) // 2
    return "0" * half + "M" + "0" * half


def oracle_ca04_majority_vote(s: str) -> str:
    n = len(s)
    assert n >= 1 and n % 2 == 1
    ch = "1" if s.count("1") > s.count("0") else "0"
    return ch * n


def oracle_ca05_balanced_parens_ca(s: str) -> str:
    depth = 0
    balanced = True
    for ch in s:
        depth += 1 if ch == "(" else -1
        if depth < 0:
            balanced = False
            break
    if depth != 0:
        balanced = False
    return ("1" if balanced else "0") * len(s)


def oracle_ca06_palindrome_ca(s: str) -> str:
    return ("1" if s == s[::-1] else "0") * len(s)


ORACLES = {
    "ca01_sort_01": oracle_ca01_sort_01,
    "ca02_parity_broadcast": oracle_ca02_parity_broadcast,
    "ca03_exact_midpoint": oracle_ca03_exact_midpoint,
    "ca04_majority_vote": oracle_ca04_majority_vote,
    "ca05_balanced_parens_ca": oracle_ca05_balanced_parens_ca,
    "ca06_palindrome_ca": oracle_ca06_palindrome_ca,
}


# ---------------------------------------------------------------------------
# Part 1: PotetoCA Language Engine Tests
# ---------------------------------------------------------------------------


class TestPotetoCAParserAndLimits(unittest.TestCase):
    def test_empty_and_comments_only_program(self) -> None:
        src = """
        // Leading comment
            // Indented comment

        """
        prog = ca.parse_ca(src)
        self.assertEqual(len(prog.rules), 0)
        self.assertEqual(len(prog.states), 0)
        out, stats = ca.run_ca_with_stats(src, "0101")
        self.assertEqual(out, "0101")
        self.assertEqual(stats["steps"], 0)
        self.assertEqual(stats["ticks"], 1)

    def test_parse_errors_malformed_rules(self) -> None:
        bad_programs = [
            "1 0 -> 1",                   # missing token
            "1 0 * => 1",                 # wrong arrow
            "1 0 * -> 1 // inline",       # inline comment forbidden
            "10 0 * -> 1",                # multi-char L
            "1 00 * -> 1",                # multi-char C
            "1 0 11 -> 1",                # multi-char R
            "1 0 * -> 11",                # multi-char N
            "* # * -> 0",                 # '#' in C forbidden
            "* 0 * -> #",                 # '#' in N forbidden
            "* 0 * -> *",                 # '*' in N forbidden
            "= 0 * -> 1",                 # '=' in L forbidden
            "* = * -> 1",                 # '=' in C forbidden
            "* 0 = -> 1",                 # '=' in R forbidden
            "* é * -> 1",                 # non-ASCII state
        ]
        for bad in bad_programs:
            with self.subTest(bad=bad):
                with self.assertRaises(ca.PotetoCAParseError):
                    ca.parse_ca(bad)

        with self.assertRaises(ca.PotetoCAParseError):
            ca.parse_ca(123)  # type: ignore[arg-type]

    def test_state_limit_exact_boundary_48_vs_49(self) -> None:
        # Construct 49 distinct valid state chars (excluding '#', '*', '=')
        pool = [
            chr(c)
            for c in range(33, 127)
            if chr(c) not in ca.RESERVED_STATE_CHARS
        ]
        self.assertGreaterEqual(len(pool), 49)

        # Exactly 48 states (plus '#', '*', '=' which must NOT count toward states) -> OK
        lines_48 = [f"# {ch} * -> =" for ch in pool[:48]]
        prog_48 = ca.parse_ca("\n".join(lines_48))
        self.assertEqual(len(prog_48.states), 48)

        # 49 distinct states -> PotetoCAParseError
        lines_49 = [f"# {ch} * -> =" for ch in pool[:49]]
        with self.assertRaises(ca.PotetoCAParseError):
            ca.parse_ca("\n".join(lines_49))

    def test_rule_limit_exact_boundary_400_vs_401(self) -> None:
        src_400 = "\n".join(["* 0 * -> ="] * 400)
        prog_400 = ca.parse_ca(src_400)
        self.assertEqual(len(prog_400.rules), 400)

        src_401 = "\n".join(["* 0 * -> ="] * 401)
        with self.assertRaises(ca.PotetoCAParseError):
            ca.parse_ca(src_401)


class TestPotetoCASemantics(unittest.TestCase):
    def test_synchronous_no_left_to_right_leakage(self) -> None:
        # Rightward wave takes exactly 3 state-change steps (4 ticks) on "1000".
        # If updates leaked left-to-right within a single tick, it would finish in 1 step!
        src = "1 0 * -> 1\n"
        out, stats = ca.run_ca_with_stats(src, "1000", max_steps=10)
        self.assertEqual(out, "1111")
        self.assertEqual(stats["steps"], 3)
        self.assertEqual(stats["ticks"], 4)

        # With max_steps=3, it cannot yet confirm fixed point on tick 4.
        with self.assertRaises(ca.PotetoCAStepLimitError):
            ca.run_ca(src, "1000", max_steps=3)

        # Single-tick simultaneous neighborhood check:
        # On "1010", cell 1 sees (1,0,1)->A and cell 2 sees (0,1,0)->B simultaneously.
        # If cell 1's update to A leaked to cell 2 in the same tick, cell 2 would see (A,1,0)
        # and stay '1' instead of becoming 'B'!
        leak_probe = """
        1 0 * -> A
        0 1 * -> B
        """
        self.assertEqual(ca.run_ca(leak_probe, "1010"), "1ABA")

    def test_boundary_walls_and_wildcards(self) -> None:
        src = """
        # 0 # -> S
        # 0 * -> L
        * 0 # -> R
        """
        self.assertEqual(ca.run_ca(src, "0"), "S")
        self.assertEqual(ca.run_ca(src, "00"), "LR")
        self.assertEqual(ca.run_ca(src, "00000"), "L000R")

        # Wildcard '*' matches '#' as well as normal state characters
        wild_src = "* 0 * -> 1\n"
        self.assertEqual(ca.run_ca(wild_src, "0"), "1")
        self.assertEqual(ca.run_ca(wild_src, "000"), "111")

    def test_keep_self_equals_and_rule_priority(self) -> None:
        # Priority guard using '=' protects cell 0 at '#' from rule 2
        src = """
        # 0 * -> =
        * 0 * -> 1
        """
        self.assertEqual(ca.run_ca(src, "0000"), "0111")
        self.assertEqual(ca.run_ca(src, "0"), "0")

        # Universal keep-self rule preserves arbitrary tape characters
        self.assertEqual(ca.run_ca("* * * -> =\n", "ab01"), "ab01")

    def test_step_limit_oscillator(self) -> None:
        osc = """
        * 0 * -> 1
        * 1 * -> 0
        """
        with self.assertRaises(ca.PotetoCAStepLimitError):
            ca.run_ca(osc, "0", max_steps=10)
        with self.assertRaises(ca.PotetoCAStepLimitError):
            ca.run_ca(osc, "01", max_steps=50)

    def test_input_validation_errors(self) -> None:
        for bad_input in ("", "0#1", "0*1", "0=1", "0 1", "0\n1", "é"):
            with self.subTest(bad_input=bad_input):
                with self.assertRaises(ca.PotetoCAInputError):
                    ca.run_ca("", bad_input)
        with self.assertRaises(ca.PotetoCAInputError):
            ca.run_ca("", 42)  # type: ignore[arg-type]
        with self.assertRaises(ca.PotetoCAInputError):
            ca.run_ca("", "0", max_steps=-1)
        with self.assertRaises(ca.PotetoCAInputError):
            ca.run_ca("", "0", max_steps=True)  # type: ignore[arg-type]

    def test_spec_tiny_3_rule_example(self) -> None:
        blocks = re.findall(r"```potetoca\n(.*?)```", cn.POTETOCA_SPEC, flags=re.DOTALL)
        self.assertEqual(len(blocks), 1)
        example_src = blocks[0]
        prog = ca.parse_ca(example_src)
        self.assertEqual(len(prog.rules), 3)
        out, stats = ca.run_ca_with_stats(example_src, "1000")
        self.assertEqual(out, "1111")
        self.assertEqual(stats["steps"], 3)
        self.assertEqual(stats["ticks"], 4)
        self.assertEqual(ca.run_ca(example_src, "0010"), "0011")

    def test_evaluate_tests_schema_and_wrong_answer(self) -> None:
        # 1. All pass
        res_ok = ca.evaluate_tests("1 0 * -> 1\n", [(("1000",), "1111"), (("0000",), "0000")])
        self.assertTrue(res_ok["passed"])
        self.assertEqual(res_ok["num_passed"], 2)
        self.assertEqual(res_ok["num_total"], 2)
        self.assertIsNone(res_ok["error_type"])
        self.assertIsNone(res_ok["error_message"])
        self.assertIsNone(res_ok["first_failure"])

        # 2. WrongAnswer mismatch (must NOT be None!)
        res_wa = ca.evaluate_tests("1 0 * -> 1\n", [(("1000",), "1111"), (("0100",), "1111")])
        self.assertFalse(res_wa["passed"])
        self.assertEqual(res_wa["num_passed"], 1)
        self.assertEqual(res_wa["num_total"], 2)
        self.assertEqual(res_wa["error_type"], "WrongAnswer")
        self.assertIsInstance(res_wa["error_message"], str)
        ff = res_wa["first_failure"]
        self.assertIsNotNone(ff)
        assert ff is not None
        self.assertEqual(ff["test_index"], 1)
        self.assertEqual(ff["args"], ["0100"])
        self.assertEqual(ff["expected"], "1111")
        self.assertEqual(ff["actual"], "0111")
        self.assertEqual(ff["error_type"], "WrongAnswer")

        # 3. Parse error
        res_pe = ca.evaluate_tests("* # * -> 0\n", [(("0",), "0")])
        self.assertFalse(res_pe["passed"])
        self.assertEqual(res_pe["num_passed"], 0)
        self.assertEqual(res_pe["error_type"], "PotetoCAParseError")
        self.assertIsNone(res_pe["first_failure"])

        # 4. Step limit error
        res_sl = ca.evaluate_tests("* 0 * -> 1\n* 1 * -> 0\n", [(("0",), "0")], max_steps=15)
        self.assertFalse(res_sl["passed"])
        self.assertEqual(res_sl["num_passed"], 0)
        self.assertEqual(res_sl["error_type"], "PotetoCAStepLimitError")
        self.assertIsNotNone(res_sl["first_failure"])
        self.assertEqual(res_sl["first_failure"]["error_type"], "PotetoCAStepLimitError")
        self.assertIsNone(res_sl["first_failure"]["actual"])


# ---------------------------------------------------------------------------
# Part 2: Candidate N Benchmark Structure & 42/42 Reference Verification
# ---------------------------------------------------------------------------


class TestCandidateNCA1D(unittest.TestCase):
    def test_exports_and_task_structure(self) -> None:
        self.assertEqual(cn.CANDIDATE_ID, "cand_n_ca1d")
        self.assertEqual(cn.LANGUAGE_NAME, "PotetoCA")
        self.assertIsInstance(cn.POTETOCA_SPEC, str)
        self.assertGreater(len(cn.POTETOCA_SPEC), 200)
        self.assertEqual(len(cn.TASKS), 6)
        self.assertEqual(set(cn.REFERENCE_SOLUTIONS.keys()), set(ORACLES.keys()))

        total_tests = 0
        for task in cn.TASKS:
            self.assertIsInstance(task, cn.Task)
            self.assertEqual(len(task.public_tests), 2)
            self.assertEqual(len(task.hidden_tests), 5)
            self.assertEqual(len(task.all_tests), 7)
            self.assertEqual(cn.get_task(task.id), task)
            total_tests += len(task.all_tests)
            # Confirm every test expected output agrees with independent Python oracle
            oracle = ORACLES[task.id]
            for (inp,), expected in task.all_tests:
                self.assertEqual(
                    expected,
                    oracle(inp),
                    f"Oracle mismatch on {task.id} input={inp!r}",
                )
        self.assertEqual(total_tests, 42)

        with self.assertRaises(KeyError):
            cn.get_task("unknown_ca_task")

    def test_verify_all_42_of_42_within_limits(self) -> None:
        report = cn.verify_all(max_steps=ca.DEFAULT_MAX_STEPS)
        self.assertEqual(len(report), 6)
        total_passed = 0
        for task in cn.TASKS:
            entry = report[task.id]
            with self.subTest(task=task.id):
                self.assertTrue(entry["passed"], f"{task.id} failed: {entry}")
                self.assertEqual(entry["num_passed"], 7)
                self.assertEqual(entry["num_total"], 7)
                self.assertIsNone(entry["error_type"])
                self.assertLessEqual(entry["num_states"], ca.MAX_STATES)
                self.assertLessEqual(entry["num_rules"], ca.MAX_RULES)
                self.assertLess(entry["max_ticks_used"], 300)
                self.assertLess(entry["max_ticks_used"], 400)
                total_passed += entry["num_passed"]
        self.assertEqual(total_passed, 42)


# ---------------------------------------------------------------------------
# Part 3: Exhaustive & Adversarial Oracle Verification
# ---------------------------------------------------------------------------


class TestPotetoCAExhaustiveOracles(unittest.TestCase):
    def test_exhaustive_ca01_sort_01(self) -> None:
        prog = ca.parse_ca(cn.REFERENCE_SOLUTIONS["ca01_sort_01"])
        max_ticks = 0
        for n in range(1, 12):
            for bits in itertools.product("01", repeat=n):
                s = "".join(bits)
                out, st = ca.run_program_with_stats(prog, s)
                self.assertEqual(out, oracle_ca01_sort_01(s), f"ca01 failed on {s!r}")
                max_ticks = max(max_ticks, st["ticks"])
        # Stress tests at length 15
        rng = random.Random(101)
        for _ in range(100):
            s = "".join(rng.choice("01") for _ in range(15))
            out, st = ca.run_program_with_stats(prog, s)
            self.assertEqual(out, oracle_ca01_sort_01(s))
            max_ticks = max(max_ticks, st["ticks"])
        self.assertLess(max_ticks, 300)

    def test_exhaustive_ca02_parity_broadcast(self) -> None:
        prog = ca.parse_ca(cn.REFERENCE_SOLUTIONS["ca02_parity_broadcast"])
        max_ticks = 0
        for n in range(1, 12):
            for bits in itertools.product("01", repeat=n):
                s = "".join(bits)
                out, st = ca.run_program_with_stats(prog, s)
                self.assertEqual(out, oracle_ca02_parity_broadcast(s), f"ca02 failed on {s!r}")
                max_ticks = max(max_ticks, st["ticks"])
        # Stress tests at lengths 12..15
        rng = random.Random(102)
        for n in range(12, 16):
            for s in ("0" * n, "1" * n, "1" + "0" * (n - 1), "0" * (n - 1) + "1"):
                out, st = ca.run_program_with_stats(prog, s)
                self.assertEqual(out, oracle_ca02_parity_broadcast(s))
                max_ticks = max(max_ticks, st["ticks"])
            for _ in range(50):
                s = "".join(rng.choice("01") for _ in range(n))
                out, st = ca.run_program_with_stats(prog, s)
                self.assertEqual(out, oracle_ca02_parity_broadcast(s))
                max_ticks = max(max_ticks, st["ticks"])
        self.assertLess(max_ticks, 300)

    def test_exhaustive_ca03_exact_midpoint(self) -> None:
        prog = ca.parse_ca(cn.REFERENCE_SOLUTIONS["ca03_exact_midpoint"])
        max_ticks = 0
        for n in range(1, 32, 2):  # All odd lengths 1..19 (and beyond up to 31)
            s = "." * n
            out, st = ca.run_program_with_stats(prog, s)
            self.assertEqual(out, oracle_ca03_exact_midpoint(s), f"ca03 failed on len={n}")
            max_ticks = max(max_ticks, st["ticks"])
        self.assertLess(max_ticks, 300)

    def test_exhaustive_ca04_majority_vote(self) -> None:
        prog = ca.parse_ca(cn.REFERENCE_SOLUTIONS["ca04_majority_vote"])
        max_ticks = 0
        for n in range(1, 12, 2):  # All odd lengths 1, 3, 5, 7, 9, 11
            for bits in itertools.product("01", repeat=n):
                s = "".join(bits)
                out, st = ca.run_program_with_stats(prog, s)
                self.assertEqual(out, oracle_ca04_majority_vote(s), f"ca04 failed on {s!r}")
                max_ticks = max(max_ticks, st["ticks"])
        # Adversarial + random stress tests at odd lengths 13 and 15
        rng = random.Random(104)
        for n in (13, 15):
            half = n // 2
            adversarial = [
                "0" * n,
                "1" * n,
                "0" * (half + 1) + "1" * half,
                "1" * (half + 1) + "0" * half,
                "0" * half + "1" * (half + 1),
                "1" * half + "0" * (half + 1),
                "0" * (n - 1) + "1",
                "1" + "0" * (n - 1),
                "1" * (n - 1) + "0",
                "0" + "1" * (n - 1),
                ("01" * half) + "0",
                ("10" * half) + "1",
            ]
            for s in adversarial:
                out, st = ca.run_program_with_stats(prog, s)
                self.assertEqual(out, oracle_ca04_majority_vote(s), f"ca04 failed on {s!r}")
                max_ticks = max(max_ticks, st["ticks"])
            for _ in range(150):
                s = "".join(rng.choice("01") for _ in range(n))
                out, st = ca.run_program_with_stats(prog, s)
                self.assertEqual(out, oracle_ca04_majority_vote(s), f"ca04 failed on {s!r}")
                max_ticks = max(max_ticks, st["ticks"])
        self.assertLess(max_ticks, 300)

    def test_exhaustive_ca05_balanced_parens_ca(self) -> None:
        prog = ca.parse_ca(cn.REFERENCE_SOLUTIONS["ca05_balanced_parens_ca"])
        max_ticks = 0
        for n in range(1, 12):  # All strings of length 1..11 (odd and even)
            for bits in itertools.product("()", repeat=n):
                s = "".join(bits)
                out, st = ca.run_program_with_stats(prog, s)
                self.assertEqual(out, oracle_ca05_balanced_parens_ca(s), f"ca05 failed on {s!r}")
                max_ticks = max(max_ticks, st["ticks"])
        # Stress tests at lengths 12..16 (including all deeply nested and tricky unbalanced cases)
        adversarial = [
            "(" * 8 + ")" * 8,
            "()" * 8,
            "(" * 7 + ")" * 7 + ")(",
            ")(" + "(" * 7 + ")" * 7,
            "(((()))(()()))()",
            "(((((((())))))))",
            "(((())))(()(()))",
            "(()(()(()(()))))",
            "(()(()(()(())))",
            "(" * 16,
            ")" * 16,
        ]
        for s in adversarial:
            out, st = ca.run_program_with_stats(prog, s)
            self.assertEqual(out, oracle_ca05_balanced_parens_ca(s), f"ca05 failed on {s!r}")
            max_ticks = max(max_ticks, st["ticks"])
        rng = random.Random(105)
        for n in range(12, 17):
            for _ in range(100):
                s = "".join(rng.choice("()") for _ in range(n))
                out, st = ca.run_program_with_stats(prog, s)
                self.assertEqual(out, oracle_ca05_balanced_parens_ca(s))
                max_ticks = max(max_ticks, st["ticks"])
        self.assertLess(max_ticks, 300)

    def test_exhaustive_ca06_palindrome_ca(self) -> None:
        prog = ca.parse_ca(cn.REFERENCE_SOLUTIONS["ca06_palindrome_ca"])
        max_ticks = 0
        for n in range(1, 12):  # All strings of length 1..11 (odd and even)
            for bits in itertools.product("ab", repeat=n):
                s = "".join(bits)
                out, st = ca.run_program_with_stats(prog, s)
                self.assertEqual(out, oracle_ca06_palindrome_ca(s), f"ca06 failed on {s!r}")
                max_ticks = max(max_ticks, st["ticks"])
        # Stress tests at lengths 12..15 (both exact palindromes and 1-char-mutated near-palindromes)
        rng = random.Random(106)
        for n in range(12, 16):
            for _ in range(80):
                half = "".join(rng.choice("ab") for _ in range(n // 2))
                mid = rng.choice("ab") if n % 2 == 1 else ""
                pal = half + mid + half[::-1]
                out, st = ca.run_program_with_stats(prog, pal)
                self.assertEqual(out, "1" * n, f"ca06 failed on palindrome {pal!r}")
                max_ticks = max(max_ticks, st["ticks"])
                # Flip one non-center character to construct a near-palindrome
                pos = rng.randrange(0, n // 2)
                mut = list(pal)
                mut[pos] = "b" if mut[pos] == "a" else "a"
                nonpal = "".join(mut)
                out2, st2 = ca.run_program_with_stats(prog, nonpal)
                self.assertEqual(out2, "0" * n, f"ca06 failed on near-palindrome {nonpal!r}")
                max_ticks = max(max_ticks, st2["ticks"])
        self.assertLess(max_ticks, 300)


if __name__ == "__main__":
    unittest.main()
