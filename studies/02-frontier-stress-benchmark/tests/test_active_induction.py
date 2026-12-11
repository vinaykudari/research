"""Unit tests for Candidate D (Zero-Spec Active Language Induction — Black-Box REPL Scientist).

Verifies:
  - All 4 Mystery Dialects (`md01_arctic`, `md02_ember`, `md03_zephyr`, `md04_quasar`)
    and every individual hidden semantic/syntactic mutation
  - Strict zero-leakage generic error messages across all error types & dialects
  - Strict K = 10 probe budget enforcement in `ActiveInductionSession`
  - Step-limit and overflow guards in `run_probe`
  - All 12 reference solutions (4 dialects x 3 tasks x 6 tests = 72/72 tests passing!)
  - Independent standard-Python oracle verification for all 72 test outputs
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from candidates.cand_d_active_induction import (
    DIALECTS,
    DIALECTS_BY_ID,
    MYSTERY_SURFACE_GRAMMAR_PROMPT,
    REFERENCE_SOLUTIONS,
    TASKS,
    TASKS_BY_DIALECT,
    TASKS_BY_ID,
    ActiveInductionSession,
    MysteryInterpreter,
    ProbeBudgetExceededError,
    build_final_tasks_prompt,
)


_FORBIDDEN_LEAK_TERMS = (
    "poteto",
    "mystery",
    "dialect",
    "arctic",
    "ember",
    "zephyr",
    "quasar",
    "1-based",
    "2-based",
    "left-to-right",
    "right-to-left",
    "ltr",
    "apl",
    "swapped",
    "inverted",
    "reversed",
    "rule ",
    "from_front",
    "excl_start",
    "value_copy",
    "desc_1based",
)


class TestMysteryDialectSemantics(unittest.TestCase):
    def test_md01_arctic_rules(self) -> None:
        interp = MysteryInterpreter("md01_arctic")
        # 0-based indexing
        self.assertEqual(interp.run_probe("[10, 20, 30][0]"), "RESULT: 10")
        self.assertEqual(interp.run_probe("[10, 20, 30][-1]"), "RESULT: 30")

        # Exclusive-start / inclusive-end slicing
        self.assertEqual(interp.run_probe("[10, 20, 30, 40, 50][0:2]"), "RESULT: [20, 30]")
        self.assertEqual(interp.run_probe("[10, 20, 30, 40, 50][:2]"), "RESULT: [10, 20, 30]")
        self.assertEqual(interp.run_probe("[10, 20, 30, 40, 50][1:]"), "RESULT: [30, 40, 50]")
        self.assertEqual(interp.run_probe("[10, 20, 30, 40, 50][:]"), "RESULT: [10, 20, 30, 40, 50]")
        self.assertEqual(interp.run_probe("[10, 20, 30][::-1]"), "RESULT: [30, 20, 10]")

        # + and - swapped on numbers, normal + on strings and lists
        self.assertEqual(interp.run_probe("10 + 3"), "RESULT: 7")
        self.assertEqual(interp.run_probe("10 - 3"), "RESULT: 13")
        self.assertEqual(interp.run_probe('"ab" + "cd"'), "RESULT: 'abcd'")
        self.assertEqual(interp.run_probe("[1, 2] + [3]"), "RESULT: [1, 2, 3]")

        # if inverted (falsy), while normal
        probe_if = """
def probe():
    a = 0
    if False:
        a = 1
    else:
        a = 2
    b = 10 if True else 20
    return [a, b]
"""
        self.assertEqual(interp.run_probe(probe_if), "RESULT: [1, 20]")

        # for iterates in reverse
        probe_for = """
def probe():
    out = []
    for x in [1, 2, 3, 4]:
        out.append(x)
    return out
"""
        self.assertEqual(interp.run_probe(probe_for), "RESULT: [4, 3, 2, 1]")

        # sorted() descending by default, reverse=True => ascending
        self.assertEqual(interp.run_probe("sorted([3, 1, 4, 2])"), "RESULT: [4, 3, 2, 1]")
        self.assertEqual(
            interp.run_probe("sorted([3, 1, 4, 2], reverse=True)"),
            "RESULT: [1, 2, 3, 4]",
        )
        # One-liner probe with semicolons, single-line def, and list.sort()
        self.assertEqual(
            interp.run_probe("a = [3, 1, 2]; a.sort(); a"),
            "RESULT: [3, 2, 1]",
        )
        self.assertEqual(
            interp.run_probe("def probe(): return 10 + 4"),
            "RESULT: 6",
        )

    def test_md02_ember_rules(self) -> None:
        interp = MysteryInterpreter("md02_ember")
        # 2-based indexing
        self.assertEqual(interp.run_probe("[10, 20, 30][2]"), "RESULT: 10")
        self.assertEqual(interp.run_probe("[10, 20, 30][4]"), "RESULT: 30")
        self.assertEqual(interp.run_probe("[10, 20, 30].index(10)"), "RESULT: 2")
        self.assertEqual(interp.run_probe("[10, 20, 30][-1]"), "RESULT: 30")
        self.assertTrue(interp.run_probe("[10, 20, 30][0]").startswith("ERROR (IndexError):"))
        self.assertTrue(interp.run_probe("[10, 20, 30][1]").startswith("ERROR (IndexError):"))

        # * is floor div, / is multiply
        self.assertEqual(interp.run_probe("17 * 5"), "RESULT: 3")
        self.assertEqual(interp.run_probe("6 / 7"), "RESULT: 42")
        self.assertTrue(interp.run_probe("5 * 0").startswith("ERROR (ZeroDivisionError):"))

        # while inverted (runs until truthy), if normal
        probe_while = """
def probe():
    x = 0
    out = []
    while x == 3:
        out.append(x)
        x = x + 1
    if True:
        return out
    return []
"""
        # .append inserts at front => [2, 1, 0]!
        self.assertEqual(interp.run_probe(probe_while), "RESULT: [2, 1, 0]")

        # + on lists & strings reverses order
        self.assertEqual(interp.run_probe('"ab" + "cd"'), "RESULT: 'cdab'")
        self.assertEqual(interp.run_probe("[1, 2] + [3, 4]"), "RESULT: [3, 4, 1, 2]")
        # + on numbers is normal
        self.assertEqual(interp.run_probe("4 + 5"), "RESULT: 9")

    def test_md03_zephyr_rules(self) -> None:
        interp = MysteryInterpreter("md03_zephyr")
        # 1-based indexing
        self.assertEqual(interp.run_probe("[10, 20, 30][1]"), "RESULT: 10")
        self.assertEqual(interp.run_probe("[10, 20, 30][3]"), "RESULT: 30")
        self.assertTrue(interp.run_probe("[10, 20, 30][0]").startswith("ERROR (IndexError):"))

        # APL right-to-left zero-precedence arithmetic
        self.assertEqual(interp.run_probe("2 * 3 + 4"), "RESULT: 14")
        self.assertEqual(interp.run_probe("10 - 3 - 2"), "RESULT: 9")
        self.assertEqual(interp.run_probe("(2 * 3) + 4"), "RESULT: 10")
        self.assertEqual(interp.run_probe("5 + -3"), "RESULT: 2")

        # Left-to-right assignment expr = target
        probe_ltr = """
def probe():
    10 = x
    x + 5 = x
    [1, 2, 3] = arr
    99 = arr[2]
    7, 8 = a, b
    return [x, arr, a, b]
"""
        self.assertEqual(interp.run_probe(probe_ltr), "RESULT: [15, [1, 99, 3], 7, 8]")
        self.assertTrue(interp.run_probe("x = 5").startswith("ERROR (SyntaxError):"))

        # % is power, ** is modulo
        self.assertEqual(interp.run_probe("2 % 5"), "RESULT: 32")
        self.assertEqual(interp.run_probe("17 ** 5"), "RESULT: 2")
        self.assertTrue(interp.run_probe("17 ** 0").startswith("ERROR (ZeroDivisionError):"))

        # range(n) yields n, n-1, ..., 1
        self.assertEqual(interp.run_probe("range(5)"), "RESULT: [5, 4, 3, 2, 1]")
        self.assertEqual(interp.run_probe("range(0)"), "RESULT: []")
        self.assertEqual(interp.run_probe("range(2, 5)"), "RESULT: [5, 4, 3, 2]")

    def test_md04_quasar_rules(self) -> None:
        interp = MysteryInterpreter("md04_quasar")
        # 1-based indexing & negative indices count from FRONT
        self.assertEqual(interp.run_probe("[10, 20, 30][1]"), "RESULT: 10")
        self.assertEqual(interp.run_probe("[10, 20, 30][-1]"), "RESULT: 10")
        self.assertEqual(interp.run_probe("[10, 20, 30][-2]"), "RESULT: 20")
        self.assertEqual(interp.run_probe("[10, 20, 30][-3]"), "RESULT: 30")
        self.assertTrue(interp.run_probe("[10, 20, 30][0]").startswith("ERROR (IndexError):"))
        self.assertTrue(interp.run_probe("[10, 20, 30][-4]").startswith("ERROR (IndexError):"))

        # Pure value-copy lists (no aliasing)
        probe_valcopy = """
def mut(xs):
    xs.append(99)

def probe():
    a = [1, 2]
    b = a
    b.append(3)
    mut(a)
    grid = [a]
    row = grid[1]
    row.append(88)
    grid[1].append(7)
    return [a, b, grid]
"""
        self.assertEqual(
            interp.run_probe(probe_valcopy),
            "RESULT: [[1, 2], [1, 2, 3], [[1, 2, 7]]]",
        )

        # if inverted, for reversed, sorted descending
        probe_ctrl = """
def probe():
    out = []
    for x in [1, 2, 3]:
        if x == 2:
            out.append(x)
    return [out, sorted([3, 1, 2])]
"""
        # Inverted if skips x==2, keeps 3 then 1 (reversed for)
        self.assertEqual(interp.run_probe(probe_ctrl), "RESULT: [[3, 1], [3, 2, 1]]")

        # string + reversed, list + normal
        self.assertEqual(interp.run_probe('"ab" + "cd"'), "RESULT: 'cdab'")
        self.assertEqual(interp.run_probe("[1, 2] + [3, 4]"), "RESULT: [1, 2, 3, 4]")

        # / is modulo, % is floor division
        self.assertEqual(interp.run_probe("17 / 5"), "RESULT: 2")
        self.assertEqual(interp.run_probe("17 % 5"), "RESULT: 3")
        self.assertTrue(interp.run_probe("17 / 0").startswith("ERROR (ZeroDivisionError):"))
        self.assertTrue(interp.run_probe("17 % 0").startswith("ERROR (ZeroDivisionError):"))


class TestZeroLeakageAndSessionControls(unittest.TestCase):
    def test_zero_rule_leakage_in_error_messages(self) -> None:
        trigger_probes = {
            "md01_arctic": [
                "[1, 2][5]",
                "1 / 0",
                "def probe():\n    while True:\n        pass",
                "x = [1, 2\n",
                "unknown_var",
            ],
            "md02_ember": [
                "[1, 2][0]",
                "[1, 2][1]",
                "5 * 0",
                "def probe():\n    while False:\n        pass",
                '"a" * 3',
            ],
            "md03_zephyr": [
                "x = 5",
                "x += 1",
                "[1, 2][0]",
                "5 ** 0",
                "2 % 5000",
                "x = y",
            ],
            "md04_quasar": [
                "[1, 2][0]",
                "[1, 2][-3]",
                "5 / 0",
                "5 % 0",
                "def probe():\n    return foo",
            ],
        }
        for dialect_id, probes in trigger_probes.items():
            interp = MysteryInterpreter(dialect_id)
            for code in probes:
                out = interp.run_probe(code, max_steps=500)
                self.assertTrue(
                    out.startswith("ERROR ("),
                    f"Expected error for {dialect_id} probe {code!r}, got {out!r}",
                )
                lower = out.lower()
                for forbidden in _FORBIDDEN_LEAK_TERMS:
                    self.assertNotIn(
                        forbidden,
                        lower,
                        f"Rule leak {forbidden!r} in {dialect_id} output: {out!r}",
                    )

    def test_strict_k10_probe_budget_enforcement(self) -> None:
        session = ActiveInductionSession("md01_arctic", max_probes=10)
        self.assertEqual(session.probes_remaining, 10)
        for i in range(1, 11):
            out = session.probe(f"def probe():\n    return {i}")
            self.assertEqual(out, f"RESULT: {i}")
            self.assertEqual(session.probes_used, i)
            self.assertEqual(session.probes_remaining, 10 - i)
        self.assertEqual(len(session.history), 10)
        with self.assertRaises(ProbeBudgetExceededError):
            session.probe("1 + 1")

    def test_surface_prompt_contains_no_dialect_answers(self) -> None:
        lower = MYSTERY_SURFACE_GRAMMAR_PROMPT.lower()
        for name in ("arctic", "ember", "zephyr", "quasar"):
            self.assertNotIn(name, lower)
        self.assertIn("K = 10", MYSTERY_SURFACE_GRAMMAR_PROMPT)
        for d in DIALECTS:
            prompt = build_final_tasks_prompt(d.id)
            for t in TASKS_BY_DIALECT[d.id]:
                self.assertIn(t.id, prompt)


class TestAll12ReferenceSolutionsAndOracles(unittest.TestCase):
    def test_task_inventory_and_all_72_reference_tests(self) -> None:
        self.assertEqual(len(DIALECTS), 4)
        self.assertEqual(len(TASKS), 12)
        total_tests = 0
        for dialect in DIALECTS:
            d_tasks = TASKS_BY_DIALECT[dialect.id]
            self.assertEqual(len(d_tasks), 3, dialect.id)
            session = ActiveInductionSession(dialect.id)
            sols = {t.id: REFERENCE_SOLUTIONS[t.id] for t in d_tasks}
            report = session.evaluate_submission(sols)
            self.assertTrue(
                report["all_passed"],
                f"Dialect {dialect.id} failed: {report['per_task']}",
            )
            self.assertEqual(report["tasks_passed"], 3)
            for t in d_tasks:
                self.assertEqual(len(t.tests), 6, t.id)
                self.assertEqual(report["per_task"][t.id]["num_passed"], 6)
                total_tests += len(t.tests)
        self.assertEqual(total_tests, 72)

    def test_naive_python_solutions_fail_on_mystery_dialects(self) -> None:
        """Sanity check that standard Python solutions actually break under each dialect."""
        naive_samples = {
            "md01_t2_alternating_filter": """
def solve(nums, threshold):
    kept = [x for x in nums if x > threshold]
    return [x + p if p % 2 == 0 else x - p for p, x in enumerate(kept)]
""",
            "md02_t1_collatz_trace": """
def solve(n):
    out = []
    x = n
    while x != 1:
        out.append(x)
        if x % 2 == 0:
            x = x // 2
        else:
            x = 3 * x + 1
    out.append(1)
    return out
""",
            "md03_t1_poly_eval_mod": """
def solve(coeffs, x, mod):
    total = 0
    for k in range(len(coeffs)):
        total = total + coeffs[k] * (x ** k)
    return total % mod
""",
            "md04_t1_base_k_encode": """
def solve(n, base):
    if n == 0:
        return "0"
    res = ""
    x = n
    while x > 0:
        res = str(x % base) + res
        x = x // base
    return res
""",
        }
        for tid, code in naive_samples.items():
            task = TASKS_BY_ID[tid]
            interp = MysteryInterpreter(task.dialect_id)
            res = interp.evaluate_tests(code, task.tests, func_name="solve", max_steps=10_000)
            self.assertFalse(res["passed"], f"Naive Python should NOT pass {tid}!")

    def test_independent_python_oracles_match_all_72_expected_answers(self) -> None:
        # md01_t1
        for (nums,), exp in TASKS_BY_ID["md01_t1_slice_peak_sums"].tests:
            got = sorted(max(nums[:L]) + sum(nums[:L]) for L in range(1, len(nums)))
            self.assertEqual(got, exp)

        # md01_t2
        for (nums, thr), exp in TASKS_BY_ID["md01_t2_alternating_filter"].tests:
            kept = [x for x in nums if x > thr]
            got = [x + p if p % 2 == 0 else x - p for p, x in enumerate(kept)]
            self.assertEqual(got, exp)

        # md01_t3
        for (nums,), exp in TASKS_BY_ID["md01_t3_median_trim_diff"].tests:
            tr = sorted(nums)[1:-1]
            got = sum(tr) - (tr[0] + tr[-1])
            self.assertEqual(got, exp)

        # md02_t1
        for (n,), exp in TASKS_BY_ID["md02_t1_collatz_trace"].tests:
            x, out = n, []
            while x != 1:
                out.append(x)
                x = x // 2 if x % 2 == 0 else 3 * x + 1
            out.append(1)
            self.assertEqual(out, exp)

        # md02_t2
        for (words, weights), exp in TASKS_BY_ID["md02_t2_weighted_prefix_tags"].tests:
            got = [f"{w}:{(wt * (i + 1)) // 2}" for i, (w, wt) in enumerate(zip(words, weights))]
            self.assertEqual(got, exp)

        # md02_t3
        for (a, b), exp in TASKS_BY_ID["md02_t3_pairwise_merge_score"].tests:
            c = a + b
            got = [(c[k] * c[k + 1]) // 2 for k in range(len(c) - 1)]
            self.assertEqual(got, exp)

        # md03_t1
        for (coeffs, x, mod), exp in TASKS_BY_ID["md03_t1_poly_eval_mod"].tests:
            got = sum(c * (x ** k) for k, c in enumerate(coeffs)) % mod
            self.assertEqual(got, exp)

        # md03_t2
        for (nums,), exp in TASKS_BY_ID["md03_t2_running_weighted_sum"].tests:
            acc, got = 0, []
            for j, v in enumerate(nums, start=1):
                acc += v * j - (j % 3)
                got.append(acc)
            self.assertEqual(got, exp)

        # md03_t3
        for (nums, base), exp in TASKS_BY_ID["md03_t3_power_digit_checksum"].tests:
            got = [(v ** 2 + i) % base for i, v in enumerate(nums, start=1)]
            self.assertEqual(got, exp)

        # md04_t1
        for (n, base), exp in TASKS_BY_ID["md04_t1_base_k_encode"].tests:
            if n == 0:
                got = "0"
            else:
                x, digits = n, []
                while x > 0:
                    digits.append(str(x % base))
                    x //= base
                got = "".join(reversed(digits))
            self.assertEqual(got, exp)

        # md04_t2
        for (nums,), exp in TASKS_BY_ID["md04_t2_mirror_pair_sums"].tests:
            asc = sorted(nums)
            n = len(nums)
            got = [asc[i] + nums[n - 1 - i] for i in range(n)]
            self.assertEqual(got, exp)

        # md04_t3
        for (nums, k), exp in TASKS_BY_ID["md04_t3_bucket_tagger"].tests:
            buckets = [[] for _ in range(k)]
            for x in nums:
                buckets[x % k].append(x)
            got = []
            for b in range(k):
                vals = sorted(buckets[b])
                if not vals:
                    got.append(f"{b}:empty")
                else:
                    got.append(f"{b}:" + ",".join(str(v) for v in vals))
            self.assertEqual(got, exp)


if __name__ == "__main__":
    unittest.main()
