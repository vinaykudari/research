"""Comprehensive unit, failure-mode, and exhaustive oracle tests for Candidate R (PotetoCA-Sync)."""

from __future__ import annotations

import itertools
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from candidates import cand_n_ca1d as cn
from candidates import cand_r_ca_sync as cr
from languages import potetoca as ca


# ---------------------------------------------------------------------------
# Independent Python Reference Oracles
# ---------------------------------------------------------------------------


def oracle_sync01_fssp(s: str) -> str:
    assert len(s) >= 2 and s[0] == "G" and set(s[1:]) == {"S"}
    return "F" * len(s)


def oracle_sync02_trisection(s: str) -> str:
    n = len(s)
    assert n >= 4 and (n - 1) % 3 == 0 and set(s) == {"."}
    k = (n - 1) // 3
    chars = ["0"] * n
    chars[k] = "T"
    chars[2 * k] = "T"
    return "".join(chars)


def oracle_sync03_power_of_two(s: str) -> str:
    n = len(s)
    assert n >= 1 and set(s) == {"."}
    is_pow2 = (n & (n - 1)) == 0
    return ("Y" if is_pow2 else "N") * n


def oracle_sync04_gen_fssp(s: str) -> str:
    assert len(s) >= 3 and s.count("G") == 1 and s.count("S") == len(s) - 1
    return "F" * len(s)


def oracle_sync05_prime_len(s: str) -> str:
    n = len(s)
    assert n >= 2 and set(s) == {"."}
    is_prime = all(n % d != 0 for d in range(2, int(n ** 0.5) + 1))
    return ("P" if is_prime else "C") * n


def oracle_sync06_anbncn(s: str) -> str:
    n = len(s)
    assert n >= 3 and set(s) <= {"a", "b", "c"}
    ok = (n % 3 == 0) and (s == "a" * (n // 3) + "b" * (n // 3) + "c" * (n // 3))
    return ("1" if ok else "0") * n


ORACLES = {
    "sync01_firing_squad_fssp": oracle_sync01_fssp,
    "sync02_exact_trisection": oracle_sync02_trisection,
    "sync03_power_of_two_len": oracle_sync03_power_of_two,
    "sync04_generalized_fssp": oracle_sync04_gen_fssp,
    "sync05_prime_length_ca": oracle_sync05_prime_len,
    "sync06_anbncn_realtime": oracle_sync06_anbncn,
}


# A genuinely correct O(N^2) sequential-cursor a^k b^k c^k CA (peels one (a, b, c)
# triple per left-to-right-to-left roundtrip ~2*N ticks/triple). Passes small tests
# and passes N=18 under max_steps=500, but MUST fail sync06's strict 3*N+4 deadline!
SLOW_O_N2_ANBNCN_CA = """\
// O(N^2) sequential peeling-cursor a^k b^k c^k recognizer (for deadline enforcement testing)
0 * * -> 0
* * 0 -> 0
1 * * -> 1
* * 1 -> 1

// Tick-1 format enforcement (a^+ b^+ c^+)
# b * -> 0
# c * -> 0
* a # -> 0
* b # -> 0
b a * -> 0
c a * -> 0
c b * -> 0
a c * -> 0
* b a -> 0
* c a -> 0
* c b -> 0
* a c -> 0

// Phase V: verify no leftover b or c after all a's peeled (v sweeps right over Y/Z)
* v # -> 1
v b * -> 0
v c * -> 0
* v * -> Y
v Y * -> v
v Z * -> v

// Phase R: return cursor w sweeps left over Z, b, Y, a, X back to '#' -> launches p
// w-over-Z = 4, w-over-b = 5, w-over-Y = 6, w-over-a = 7, w-over-X = 8
# 8 * -> p
* 4 * -> Z
* 5 * -> b
* 6 * -> Y
* 7 * -> a
* 8 * -> X
* Z 4 -> 4
* b 4 -> 5
* Y 4 -> 6
* b 5 -> 5
* Y 5 -> 6
* Y 6 -> 6
* a 6 -> 7
* X 6 -> 8
* a 7 -> 7
* X 7 -> 8
* X 8 -> 8

// Phase C: cursor looking for first 'c' (over b = r, over Z = R); consumes c -> 4 (returns left)
* r # -> 0
* R # -> 0
r c * -> 4
R c * -> 4
* r * -> b
* R * -> Z
r b * -> r
r Z * -> R
R Z * -> R

// Phase B: cursor looking for first 'b' (over a = q, over Y = Q); consumes b -> launches r/R
* q c -> 0
* Q c -> 0
* q # -> 0
* Q # -> 0
q b * -> B
Q b * -> B
* B * -> Y
B b * -> r
B Z * -> R
B c * -> 4
* B # -> 0
* q * -> a
* Q * -> Y
q a * -> q
q Y * -> Q
Q Y * -> Q

// Phase A: cursor p sweeps right over X looking for next 'a'
* p * -> X
p a * -> A
p Y * -> v
p b * -> 0
p c * -> 0
* p # -> 0
p X * -> p

// Consumed 'a' (state A) launches B-searcher q/Q or immediately consumes adjacent 'b'
* A * -> X
A a * -> q
A Y * -> Q
A b * -> B
A c * -> 0
* A # -> 0

// Tick 1: peel leftmost 'a' at '#'
# a * -> A
"""


# ---------------------------------------------------------------------------
# Part 1: Exports, Task Structure & 42/42 Official Tests
# ---------------------------------------------------------------------------


class TestCandidateRStructureAndOfficial(unittest.TestCase):
    def test_exports_and_schema(self) -> None:
        self.assertEqual(cr.CANDIDATE_ID, "cand_r_ca_sync")
        self.assertEqual(cr.LANGUAGE_NAME, "PotetoCA")
        self.assertEqual(cr.POTETOCA_SPEC, cn.POTETOCA_SPEC)
        self.assertEqual(cr.LANGUAGE_SPEC, cr.POTETOCA_SPEC)
        self.assertEqual(len(cr.TASKS), 6)
        self.assertEqual(set(cr.REFERENCE_SOLUTIONS.keys()), set(ORACLES.keys()))

        expected_modes = {
            "sync01_firing_squad_fssp": "sync_fire",
            "sync02_exact_trisection": "fixed_point",
            "sync03_power_of_two_len": "fixed_point",
            "sync04_generalized_fssp": "sync_fire",
            "sync05_prime_length_ca": "fixed_point",
            "sync06_anbncn_realtime": "fixed_point",
        }

        total_tests = 0
        for task in cr.TASKS:
            self.assertIsInstance(task, cr.SyncCATask)
            self.assertEqual(task.mode, expected_modes[task.id])
            self.assertEqual(len(task.public_tests), 2)
            self.assertEqual(len(task.hidden_tests), 5)
            self.assertEqual(len(task.all_tests), 7)
            self.assertEqual(cr.get_task(task.id), task)
            self.assertIsInstance(task.tick_budget_desc, str)
            self.assertTrue(callable(task.max_steps_fn))
            prompt = cr.build_task_prompt(task)
            self.assertIn(task.id, prompt)
            self.assertIn(task.tick_budget_desc, prompt)

            oracle = ORACLES[task.id]
            for (inp,), expected in task.all_tests:
                self.assertEqual(
                    expected,
                    oracle(inp),
                    f"Oracle mismatch on {task.id} input={inp!r}",
                )
            total_tests += len(task.all_tests)

        self.assertEqual(total_tests, 42)
        with self.assertRaises(KeyError):
            cr.get_task("unknown_sync_task")

    def test_all_6_reference_solutions_pass_42_of_42(self) -> None:
        report = cr.verify_all()
        self.assertEqual(set(report.keys()), set(ORACLES.keys()))
        total_passed = 0
        total_tests = 0
        for task in cr.TASKS:
            entry = report[task.id]
            self.assertTrue(
                entry["passed"],
                f"Reference failed on {task.id}: {entry}",
            )
            self.assertEqual(entry["num_passed"], 7)
            self.assertEqual(entry["num_total"], 7)
            self.assertIsNone(entry["error_type"])
            self.assertIsNone(entry["error_message"])
            self.assertIsNone(entry["first_failure"])
            self.assertLessEqual(entry["num_states"], ca.MAX_STATES)
            self.assertLessEqual(entry["num_rules"], ca.MAX_RULES)
            total_passed += entry["num_passed"]
            total_tests += entry["num_total"]

            # Also verify public-only evaluation mode
            pub_res = cr.evaluate_task(task.id, task.reference_solution, include_hidden=False)
            self.assertTrue(pub_res["passed"])
            self.assertEqual(pub_res["num_passed"], 2)
            self.assertEqual(pub_res["num_total"], 2)
            self.assertIsNone(pub_res["error_type"])
            self.assertIsNone(pub_res["error_message"])
            self.assertIsNone(pub_res["first_failure"])

        self.assertEqual(total_passed, 42)
        self.assertEqual(total_tests, 42)


# ---------------------------------------------------------------------------
# Part 2: Custom Evaluation Failure Modes & Strict Deadline Enforcement
# ---------------------------------------------------------------------------


class TestCustomEvaluationModes(unittest.TestCase):
    def test_sync_fire_rejects_desynchronized_partial_fire(self) -> None:
        # Naive wave that fires cell-by-cell instead of simultaneously
        naive_wave = """\
        * G * -> F
        F S * -> F
        * S F -> F
        """
        for tid in ("sync01_firing_squad_fssp", "sync04_generalized_fssp"):
            with self.subTest(task_id=tid):
                res = cr.evaluate_task(tid, naive_wave, include_hidden=True)
                self.assertFalse(res["passed"])
                self.assertEqual(res["num_passed"], 0)
                self.assertEqual(res["num_total"], 7)
                self.assertEqual(res["error_type"], "DesynchronizedFire")
                self.assertIsInstance(res["error_message"], str)
                self.assertGreater(len(res["error_message"]), 0)
                ff = res["first_failure"]
                self.assertIsNotNone(ff)
                assert ff is not None
                self.assertEqual(ff["error_type"], "DesynchronizedFire")
                self.assertIn("F", ff["actual"])
                self.assertLess(ff["actual"].count("F"), len(ff["actual"]))

    def test_sync_fire_rejects_off_by_one_desync(self) -> None:
        # Fires N-1 cells on tick 1 and last cell on tick 2 (still DesynchronizedFire!)
        off_by_one = """\
        # G * -> F
        * S S -> F
        * S # -> X
        * X * -> F
        """
        res = cr.evaluate_task("sync01_firing_squad_fssp", off_by_one, include_hidden=False)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "DesynchronizedFire")
        self.assertIsNotNone(res["first_failure"])

    def test_sync_fire_rejects_did_not_fire_fixed_point(self) -> None:
        # Reaches fixed point "GGGG" without ever entering 'F'
        no_fire = "G S * -> G\n"
        res = cr.evaluate_task("sync01_firing_squad_fssp", no_fire, include_hidden=True)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "DidNotFire")
        self.assertIsInstance(res["error_message"], str)
        self.assertIsNotNone(res["first_failure"])
        self.assertEqual(res["first_failure"]["error_type"], "DidNotFire")
        self.assertEqual(res["first_failure"]["actual"], "GGGG")

    def test_sync_fire_rejects_step_limit_oscillator(self) -> None:
        # Oscillates indefinitely without firing or reaching fixed point
        osc = """\
        * G * -> A
        * A * -> G
        """
        res = cr.evaluate_task("sync01_firing_squad_fssp", osc, include_hidden=False)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "PotetoCAStepLimitError")
        self.assertIsInstance(res["error_message"], str)
        self.assertIsNotNone(res["first_failure"])
        self.assertEqual(res["first_failure"]["error_type"], "PotetoCAStepLimitError")
        self.assertIsNone(res["first_failure"]["actual"])

    def test_sync_fire_accepts_transient_simultaneous_fire(self) -> None:
        # Enters 'F'*N simultaneously on tick 1 even if tick 2 would leave 'F'
        transient_fire = """\
        * G * -> F
        * S * -> F
        * F * -> S
        """
        sim = cr.run_sync_fire(transient_fire, "GSSS", max_steps=20)
        self.assertTrue(sim["ok"])
        self.assertEqual(sim["fire_tick"], 1)
        self.assertEqual(sim["actual"], "FFFF")

    def test_parse_error_and_wrong_answer_never_none_on_failure(self) -> None:
        # Parse error
        for tid in ("sync01_firing_squad_fssp", "sync02_exact_trisection", "sync06_anbncn_realtime"):
            res_pe = cr.evaluate_task(tid, "* # * -> 0\n")
            self.assertFalse(res_pe["passed"])
            self.assertEqual(res_pe["num_passed"], 0)
            self.assertEqual(res_pe["error_type"], "PotetoCAParseError")
            self.assertIsInstance(res_pe["error_message"], str)
            self.assertGreater(len(res_pe["error_message"]), 0)

        # WrongAnswer in fixed_point mode
        res_wa = cr.evaluate_task("sync02_exact_trisection", "* . * -> 0\n")
        self.assertFalse(res_wa["passed"])
        self.assertEqual(res_wa["num_passed"], 0)
        self.assertEqual(res_wa["error_type"], "WrongAnswer")
        self.assertIsInstance(res_wa["error_message"], str)
        self.assertIsNotNone(res_wa["first_failure"])
        self.assertEqual(res_wa["first_failure"]["error_type"], "WrongAnswer")
        self.assertEqual(res_wa["first_failure"]["actual"], "0000")

    def test_slow_o_n2_ca_fails_sync06_with_step_limit_error(self) -> None:
        # First prove our slow O(N^2) CA is functionally correct given a loose 500-tick budget
        task = cr.get_task("sync06_anbncn_realtime")
        prog_slow = ca.parse_ca(SLOW_O_N2_ANBNCN_CA)
        for (inp,), expected in task.all_tests:
            out, stats = ca.run_program_with_stats(prog_slow, inp, max_steps=500)
            self.assertEqual(
                out,
                expected,
                f"Slow O(N^2) CA should be functionally right with max_steps=500 on {inp!r}",
            )
            if inp == "aaaaaabbbbbbcccccc":
                self.assertGreater(
                    stats["ticks"],
                    3 * len(inp) + 4,
                    "Slow O(N^2) CA should exceed 3*N + 4 ticks on N=18",
                )

        # Now prove evaluate_task on sync06 REJECTS it with PotetoCAStepLimitError!
        res = cr.evaluate_task("sync06_anbncn_realtime", SLOW_O_N2_ANBNCN_CA, include_hidden=True)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "PotetoCAStepLimitError")
        self.assertIsInstance(res["error_message"], str)
        self.assertIsNotNone(res["first_failure"])
        self.assertEqual(res["first_failure"]["error_type"], "PotetoCAStepLimitError")
        self.assertEqual(res["first_failure"]["args"], ["aabbcc"])

        # And specifically confirm N=18 exceeds its 3*18 + 4 = 58 tick deadline
        with self.assertRaises(ca.PotetoCAStepLimitError):
            ca.run_program_with_stats(
                prog_slow, "aaaaaabbbbbbcccccc", max_steps=task.max_steps_fn(18)
            )


# ---------------------------------------------------------------------------
# Part 3: Exhaustive Sweeps Across All 6 Reference Solutions
# ---------------------------------------------------------------------------


class TestExhaustiveReferenceSweeps(unittest.TestCase):
    def test_sync01_exhaustive_n_2_to_25(self) -> None:
        task = cr.get_task("sync01_firing_squad_fssp")
        prog = ca.parse_ca(task.reference_solution)
        for n in range(2, 26):
            inp = "G" + "S" * (n - 1)
            limit = task.max_steps_fn(n)
            sim = cr.run_program_sync_fire(prog, inp, max_steps=limit)
            self.assertTrue(
                sim["ok"],
                f"sync01 failed at N={n}: {sim}",
            )
            self.assertEqual(sim["actual"], "F" * n)
            self.assertIsNotNone(sim["fire_tick"])
            self.assertLessEqual(sim["fire_tick"], limit)

    def test_sync02_exhaustive_trisection_n_4_to_28(self) -> None:
        task = cr.get_task("sync02_exact_trisection")
        prog = ca.parse_ca(task.reference_solution)
        for k in range(1, 10):
            n = 3 * k + 1
            inp = "." * n
            expected = oracle_sync02_trisection(inp)
            out, stats = ca.run_program_with_stats(prog, inp, max_steps=task.max_steps_fn(n))
            self.assertEqual(out, expected, f"sync02 mismatch at k={k}, N={n}")
            self.assertLessEqual(stats["ticks"], 500)

    def test_sync03_exhaustive_power_of_two_n_1_to_32(self) -> None:
        task = cr.get_task("sync03_power_of_two_len")
        prog = ca.parse_ca(task.reference_solution)
        for n in range(1, 33):
            inp = "." * n
            expected = oracle_sync03_power_of_two(inp)
            out, stats = ca.run_program_with_stats(prog, inp, max_steps=task.max_steps_fn(n))
            self.assertEqual(out, expected, f"sync03 mismatch at N={n}")
            self.assertLessEqual(stats["ticks"], 500)

    def test_sync04_exhaustive_all_n_3_to_15_all_positions(self) -> None:
        task = cr.get_task("sync04_generalized_fssp")
        prog = ca.parse_ca(task.reference_solution)
        checked = 0
        for n in range(3, 16):
            limit = task.max_steps_fn(n)
            for p in range(n):
                inp = "S" * p + "G" + "S" * (n - 1 - p)
                sim = cr.run_program_sync_fire(prog, inp, max_steps=limit)
                self.assertTrue(
                    sim["ok"],
                    f"sync04 failed at N={n}, p={p}: {sim}",
                )
                self.assertEqual(sim["actual"], "F" * n)
                self.assertLessEqual(sim["fire_tick"], limit)
                checked += 1
        self.assertEqual(checked, sum(range(3, 16)))

    def test_sync05_exhaustive_prime_length_n_2_to_25(self) -> None:
        task = cr.get_task("sync05_prime_length_ca")
        prog = ca.parse_ca(task.reference_solution)
        for n in range(2, 26):
            inp = "." * n
            expected = oracle_sync05_prime_len(inp)
            out, stats = ca.run_program_with_stats(prog, inp, max_steps=task.max_steps_fn(n))
            self.assertEqual(out, expected, f"sync05 mismatch at N={n}")
            self.assertLessEqual(stats["ticks"], 500)

    def test_sync06_exhaustive_len_3_to_9_and_stress_up_to_18(self) -> None:
        task = cr.get_task("sync06_anbncn_realtime")
        prog = ca.parse_ca(task.reference_solution)

        # Exhaustive sweep over all 3^3 + ... + 3^9 = 29,511 strings of length 3..9
        total_checked = 0
        for n in range(3, 10):
            limit = task.max_steps_fn(n)
            for tup in itertools.product("abc", repeat=n):
                s = "".join(tup)
                expected = oracle_sync06_anbncn(s)
                out, stats = ca.run_program_with_stats(prog, s, max_steps=limit)
                self.assertEqual(out, expected, f"sync06 mismatch on {s!r}")
                self.assertLessEqual(stats["ticks"], limit)
                total_checked += 1
        self.assertEqual(total_checked, sum(3 ** n for n in range(3, 10)))

        # Adversarial stress cases up to N = 18
        adversarial = [
            "aaabbbccc",
            "aaaabbbbcccc",
            "aaaaabbbbbccccc",
            "aaaaaabbbbbbcccccc",
            "aaaaabbbbbbcccccc",
            "aaaaaabbbbbcccccc",
            "aaaaaabbbbbbccccc",
            "aaaaaaabbbbbbccccc",
            "aaaaabbbbbbccccccc",
            "aaaaabbbbbbbcccccc",
            "aaaaaabbbbbccccccc",
            "abcabc",
            "abcabcabc",
            "abc" * 6,
            "aabbccaabbcc",
            "aaabbbcccaabbbccc",
            "aaaaabbbbbcccccabc",
            "a" * 18,
            "b" * 18,
            "c" * 18,
            "a" * 9 + "c" * 9,
            "a" * 9 + "b" * 9,
            "b" * 9 + "c" * 9,
            "a" * 6 + "b" * 6 + "c" * 5 + "a",
            "c" + "a" * 5 + "b" * 6 + "c" * 6,
        ]
        for s in adversarial:
            limit = task.max_steps_fn(len(s))
            expected = oracle_sync06_anbncn(s)
            out, stats = ca.run_program_with_stats(prog, s, max_steps=limit)
            self.assertEqual(out, expected, f"sync06 stress mismatch on {s!r}")
            self.assertLessEqual(stats["ticks"], limit)


if __name__ == "__main__":
    unittest.main()
