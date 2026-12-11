"""Comprehensive unit test suite for PotetoThon-Deep (Rules D1–D5),
Candidate B1 (Forward Tracing), and Candidate B2 (Synthesis).
"""

from __future__ import annotations

import os
import sys
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from candidates import cand_b1_deep_trace as b1
from candidates import cand_b2_deep_synth as b2
from languages import potetothon_deep as ptd


class TestRuleD1ZeroPrecedenceRTL(unittest.TestCase):
    """Rule D1: Zero arithmetic precedence, strict right-to-left grouping."""

    def test_arithmetic_strict_rtl(self) -> None:
        src = """
def solve():
    return [
        2 * 3 + 4,
        10 - 3 - 2,
        10 - 3 + 2,
        20 / 2 * 5,
        10 % 3 + 4,
        1 + 2 * 3 + 4,
    ]
"""
        self.assertEqual(ptd.run_function(src, "solve", []), [14, 9, 5, 2, 3, 15])

    def test_parentheses_override_rtl(self) -> None:
        src = """
def solve():
    return [(2 * 3) + 4, (10 - 3) - 2, (20 / 2) * 5, (10 % 3) + 4]
"""
        self.assertEqual(ptd.run_function(src, "solve", []), [10, 5, 50, 5])

    def test_unary_minus_precedence(self) -> None:
        src = """
def solve():
    return [-3 + 5, -(3 + 5), 2 * -3 + 4, --7, 10 - -3 + 2]
"""
        self.assertEqual(ptd.run_function(src, "solve", []), [2, -8, 2, 7, 11])

    def test_floor_division_and_modulo(self) -> None:
        src = "def solve():\n    return [7 / 2, -7 / 2, 7 % 3, -7 % 3]\n"
        self.assertEqual(ptd.run_function(src, "solve", []), [3, -4, 1, 2])

    def test_zero_division_and_modulo_raise(self) -> None:
        with self.assertRaises(ptd.PTDZeroDivError):
            ptd.run_function("def solve():\n    return 5 / 0\n", "solve", [])
        with self.assertRaises(ptd.PTDZeroDivError):
            ptd.run_function("def solve():\n    return 5 % 0\n", "solve", [])

    def test_disallowed_double_slash_and_double_star(self) -> None:
        with self.assertRaises(ptd.PTDParseError):
            ptd.parse("def solve():\n    return 7 // 2\n")
        with self.assertRaises(ptd.PTDParseError):
            ptd.parse("def solve():\n    return 2 ** 3\n")

    def test_bool_ops_equal_precedence_rtl_and_short_circuit(self) -> None:
        src = """
def solve():
    return [
        False and False or True,
        True or False and False,
        False or True and False,
        False and (1 / 0) or True,
        True or (1 / 0),
        not 1 == 2,
    ]
"""
        self.assertEqual(
            ptd.run_function(src, "solve", []),
            [False, True, False, False, True, True],
        )

    def test_comparisons_rtl_non_chained_and_strict_bool(self) -> None:
        src = """
def solve():
    return [
        1 == 1 == 1,
        True == 1,
        False == 0,
        True != 1,
        True in [1, 2],
        1 in [True],
        2 in [1, 2, 3],
        4 not in [1, 2, 3],
        None is None,
        1 is not None,
    ]
"""
        self.assertEqual(
            ptd.run_function(src, "solve", []),
            [False, False, False, True, False, False, True, True, True, True],
        )
        with self.assertRaises(ptd.PTDTypeError):
            ptd.run_function("def solve():\n    return 1 < 2 < 3\n", "solve", [])
        with self.assertRaises(ptd.PTDTypeError):
            ptd.run_function("def solve():\n    return True + 1\n", "solve", [])

    def test_left_to_right_operand_eval_order_and_concat(self) -> None:
        src = """
def bump(n):
    log.append(n)
    return n

def solve():
    local log = []
    local v = bump(1) + bump(2) * bump(3)
    return [v, log, "ab" + "cd", [1, 2] + [3, 4]]
"""
        self.assertEqual(
            ptd.run_function(src, "solve", []),
            [7, [1, 2, 3], "abcd", [1, 2, 3, 4]],
        )


class TestRuleD2DynamicScoping(unittest.TestCase):
    """Rule D2: Dynamic scoping, in-place stack mutation, and `local` shadowing."""

    def test_dynamic_lookup_not_lexical(self) -> None:
        src = """
def reader():
    return x

def caller_a():
    local x = 10
    return reader()

def caller_b():
    local x = 99
    return reader()

def solve():
    local x = 1
    return [reader(), caller_a(), caller_b(), x]
"""
        self.assertEqual(ptd.run_function(src, "solve", []), [1, 10, 99, 1])

    def test_nested_def_still_dynamically_scoped(self) -> None:
        src = """
def outer():
    local v = 10
    def inner():
        return v
    return inner

def run_with_v(fn):
    local v = 777
    return fn()

def solve():
    local f = outer()
    return run_with_v(f)
"""
        self.assertEqual(ptd.run_function(src, "solve", []), 777)

    def test_assignment_mutates_existing_dynamic_binding(self) -> None:
        src = """
def mutator():
    x = x + 5
    fresh = 42
    return fresh

def solve():
    local x = 10
    local r = mutator()
    return [x, r]
"""
        self.assertEqual(ptd.run_function(src, "solve", []), [15, 42])

    def test_fresh_var_does_not_leak_upward(self) -> None:
        src = """
def maker():
    secret = 123
    return secret

def solve():
    maker()
    return secret
"""
        with self.assertRaises(ptd.PTDNameError):
            ptd.run_function(src, "solve", [])

    def test_local_evaluates_rhs_before_shadowing(self) -> None:
        src = """
def child():
    local x = x + 100
    return x

def solve():
    local x = 7
    local c = child()
    return [x, c]
"""
        self.assertEqual(ptd.run_function(src, "solve", []), [7, 107])

    def test_parameters_shadow_caller_variables(self) -> None:
        src = """
def f(x):
    x = 999
    return x

def solve():
    local x = 5
    local r = f(10)
    return [x, r]
"""
        self.assertEqual(ptd.run_function(src, "solve", []), [5, 999])

    def test_for_loop_dynamic_vs_local_variable(self) -> None:
        src = """
def dyn_loop():
    for i in range(1, 3):
        pass

def loc_loop():
    for local i in range(1, 3):
        pass

def solve():
    local i = 99
    loc_loop()
    local after_loc = i
    dyn_loop()
    local after_dyn = i
    return [after_loc, after_dyn]
"""
        # Reverse for range(1, 3) visits 3, 2, 1 -> dynamic i ends at 1
        self.assertEqual(ptd.run_function(src, "solve", []), [99, 1])

    def test_local_parse_restrictions(self) -> None:
        with self.assertRaises(ptd.PTDParseError):
            ptd.parse("def solve():\n    local a[1] = 2\n")
        with self.assertRaises(ptd.PTDParseError):
            ptd.parse("def solve():\n    local a += 1\n")


class TestRuleD3CallByName(unittest.TestCase):
    """Rule D3: Call-by-Name lazy thunk re-evaluation of user function arguments."""

    def test_unused_dangerous_arg_not_evaluated(self) -> None:
        src = """
def pick_first(a, b):
    return a

def solve():
    return pick_first(42, 1 / 0)
"""
        self.assertEqual(ptd.run_function(src, "solve", []), 42)

    def test_thunk_reevaluated_across_dynamic_mutations(self) -> None:
        src = """
def f(p):
    local before = p
    x = 5
    local after = p
    return [before, after]

def solve():
    local x = 1
    return f(x + 10)
"""
        self.assertEqual(ptd.run_function(src, "solve", []), [11, 15])

    def test_side_effecting_thunk_runs_per_read(self) -> None:
        src = """
def inc():
    n = n + 1
    return n

def triple(v):
    return (v + v) + v

def solve():
    local n = 0
    local total = triple(inc())
    return [total, n]
"""
        # 1 + 2 + 3 = 6, n = 3
        self.assertEqual(ptd.run_function(src, "solve", []), [6, 3])

    def test_assigning_param_breaks_thunk_to_eager(self) -> None:
        src = """
def f(p):
    local a = p
    p = p + 1
    x = 100
    local b = p
    return [a, b]

def solve():
    local x = 10
    local r = f(x)
    return [r, x]
"""
        self.assertEqual(ptd.run_function(src, "solve", []), [[10, 11], 100])

    def test_forwarded_thunk_no_variable_capture(self) -> None:
        src = """
def g(q):
    return q

def f(p):
    local x = 999
    return g(p)

def solve():
    local x = 7
    return f(x + 1)
"""
        self.assertEqual(ptd.run_function(src, "solve", []), 8)

    def test_classic_jensens_device(self) -> None:
        src = """
def jensen_sum(lo, hi, term):
    local s = 0
    for i in range(lo, hi):
        s = s + term
    return s

def solve():
    local i = 0
    return jensen_sum(1, 5, i * i)
"""
        self.assertEqual(ptd.run_function(src, "solve", []), 55)


class TestRuleD4ValueCopyAndIndexing(unittest.TestCase):
    """Rule D4: Pure value-copy collections, 1-based indexing, inclusive slice & range."""

    def test_assignment_and_pass_are_deep_copied(self) -> None:
        src = """
def mutate_param(xs, d):
    xs.append(9)
    xs[1] = 99
    d["k"] = 999
    return [xs, d]

def solve():
    local a = [1, 2, 3]
    local b = a
    b.append(4)
    local d1 = {"k": 1}
    local d2 = d1
    d2["k"] = 2
    local m = mutate_param(a, d1)
    return [a, b, d1, d2, m]
"""
        self.assertEqual(
            ptd.run_function(src, "solve", []),
            [[1, 2, 3], [1, 2, 3, 4], {"k": 1}, {"k": 2}, [[99, 2, 3, 9], {"k": 999}]],
        )

    def test_nested_copy_and_self_append_safe(self) -> None:
        src = """
def solve():
    local mat = [[1, 2], [3, 4]]
    local row = mat[1]
    row.append(99)
    local dup = [[]] * 3
    dup[1].append(7)
    local self_list = [1]
    self_list.append(self_list)
    return [mat, row, dup, self_list]
"""
        self.assertEqual(
            ptd.run_function(src, "solve", []),
            [[[1, 2], [3, 4]], [1, 2, 99], [[7], [], []], [1, [1]]],
        )

    def test_dynamic_mutation_vs_local_shadow_on_collections(self) -> None:
        src = """
def dyn_edit():
    arr.append(10)
    arr[1] = 50

def loc_edit():
    local arr = arr
    arr.append(99)

def solve():
    local arr = [1, 2]
    loc_edit()
    local after_loc = arr
    dyn_edit()
    return [after_loc, arr]
"""
        self.assertEqual(ptd.run_function(src, "solve", []), [[1, 2], [50, 2, 10]])

    def test_1based_indexing_and_errors(self) -> None:
        src = """
def solve(xs, s):
    local v = xs.pop()
    xs.append(99)
    return [xs[1], xs[len(xs)], v, s[1], s[len(s)]]
"""
        self.assertEqual(
            ptd.run_function(src, "solve", [[10, 20, 30], "abcd"]),
            [10, 99, 30, "a", "d"],
        )
        for bad in ("xs[0]", "xs[-1]", "xs[4]"):
            with self.subTest(bad=bad):
                with self.assertRaises(ptd.PTDIndexError):
                    ptd.run_function(f"def solve(xs):\n    return {bad}\n", "solve", [[1, 2, 3]])
        with self.assertRaises(ptd.PTDTypeError):
            ptd.run_function("def solve(xs):\n    return xs[True]\n", "solve", [[1, 2]])

    def test_1based_inclusive_slicing_and_range(self) -> None:
        src = """
def solve():
    local s = "abcd"
    local a = [10, 20, 30, 40]
    return [
        s[1:2], s[:2], s[3:], s[3:2], s[::-1],
        a[2:3], a[1:4:2],
        range(4), range(2, 5), range(5, 2), range(5, 1, -2),
    ]
"""
        self.assertEqual(
            ptd.run_function(src, "solve", []),
            [
                "ab", "ab", "cd", "", "dcba",
                [20, 30], [10, 30],
                [1, 2, 3, 4], [2, 3, 4, 5], [], [5, 3, 1],
            ],
        )
        with self.assertRaises(ptd.PTDIndexError):
            ptd.run_function('def solve():\n    return "abcd"[0:2]\n', "solve", [])
        with self.assertRaises(ptd.PTDValueError):
            ptd.run_function('def solve():\n    return "abcd"[::0]\n', "solve", [])


class TestRuleD5InvertedControlFlow(unittest.TestCase):
    """Rule D5: Inverted if/elif/while and reverse for."""

    def test_inverted_if_elif_else(self) -> None:
        src = """
def classify(x):
    if x != 0:
        return "zero"
    elif x >= 0:
        return "neg"
    else:
        return "pos"

def solve():
    return [classify(0), classify(-5), classify(5)]
"""
        self.assertEqual(ptd.run_function(src, "solve", []), ["zero", "neg", "pos"])

    def test_inverted_while_with_break_and_continue(self) -> None:
        src = """
def solve():
    local i = 0
    local out = []
    while i >= 6:
        i = i + 1
        if i != 3:
            continue
        if i != 5:
            break
        out.append(i)
    return out
"""
        self.assertEqual(ptd.run_function(src, "solve", []), [1, 2, 4])

    def test_reverse_for_and_reversed(self) -> None:
        src = """
def solve():
    local a = []
    for x in [10, 20, 30]:
        a.append(x)
    local b = []
    for x in reversed([10, 20, 30]):
        b.append(x)
    local c = []
    for ch in "abc":
        c.append(ch)
    return [a, b, c]
"""
        self.assertEqual(
            ptd.run_function(src, "solve", []),
            [[30, 20, 10], [10, 20, 30], ["c", "b", "a"]],
        )


class TestBuiltinsLimitsAndAPI(unittest.TestCase):
    """Built-ins, step/recursion budgets, and evaluate_tests schema."""

    def test_core_builtins_and_dict_methods(self) -> None:
        src = """
def solve():
    local d = {"a": 1, "b": 2}
    return [
        len(d),
        sorted([3, 1, 2]),
        sorted([3, 1, 2], reverse=True),
        int("42"),
        str(99),
        abs(-7),
        min([4, 2, 9]),
        max(4, 9),
        sum([1, 2, 3, 4]),
        list("hi"),
        dict([("x", 5)]),
        d.get("a"),
        d.get("z", 0),
        d.keys(),
        isinstance(5, int),
        isinstance(True, int),
        isinstance([1], list),
    ]
"""
        self.assertEqual(
            ptd.run_function(src, "solve", []),
            [
                2, [1, 2, 3], [3, 2, 1], 42, "99", 7, 2, 9, 10,
                ["h", "i"], {"x": 5}, 1, 0, ["a", "b"], True, False, True,
            ],
        )

    def test_step_limit_and_recursion_limit(self) -> None:
        with self.assertRaises(ptd.PTDStepLimitError):
            ptd.run_function("def solve():\n    while False:\n        pass\n", "solve", [], max_steps=500)
        with self.assertRaises(ptd.PTDRecursionError):
            ptd.run_function("def f(n):\n    return f(n)\ndef solve():\n    return f(1)\n", "solve", [], max_depth=30)

    def test_evaluate_tests_schema(self) -> None:
        good = "def solve(x):\n    return x + 1\n"
        res_ok = ptd.evaluate_tests(good, [((1,), 2), ((5,), 6)])
        self.assertEqual(
            res_ok,
            {
                "passed": True,
                "num_passed": 2,
                "num_total": 2,
                "error_type": None,
                "error_message": None,
                "first_failure": None,
            },
        )

        res_wa = ptd.evaluate_tests(good, [((1,), 2), ((5,), 99)])
        self.assertFalse(res_wa["passed"])
        self.assertEqual(res_wa["num_passed"], 1)
        self.assertEqual(res_wa["num_total"], 2)
        self.assertEqual(res_wa["error_type"], "WrongAnswer")
        self.assertEqual(res_wa["first_failure"]["test_index"], 1)
        self.assertEqual(res_wa["first_failure"]["actual"], 6)
        self.assertEqual(res_wa["first_failure"]["expected"], 99)

        res_parse = ptd.evaluate_tests("def solve(:\n", [((1,), 2)])
        self.assertFalse(res_parse["passed"])
        self.assertEqual(res_parse["error_type"], "PTDParseError")

        res_rt = ptd.evaluate_tests("def solve(x):\n    return x / 0\n", [((1,), 0)])
        self.assertFalse(res_rt["passed"])
        self.assertEqual(res_rt["error_type"], "PTDZeroDivError")


class TestCandidateB1DeepTrace(unittest.TestCase):
    """Verify all 6 Candidate B1 forward-tracing programs."""

    def test_six_tasks_present_and_well_formed(self) -> None:
        self.assertEqual(len(b1.TRACE_TASKS), 6)
        self.assertIn("Rule D1", b1.POTETOTHON_DEEP_SPEC)
        self.assertIn("Rule D5", b1.POTETOTHON_DEEP_SPEC)
        expected_ids = [
            "bt01_rtl_and_branch",
            "bt02_dynamic_scope_chain",
            "bt03_cbn_side_effect",
            "bt04_value_copy_vs_dynamic",
            "bt05_jensens_device",
            "bt06_full_gauntlet",
        ]
        self.assertEqual([t.id for t in b1.TRACE_TASKS], expected_ids)
        for task in b1.TRACE_TASKS:
            with self.subTest(task=task.id):
                line_count = len([ln for ln in task.code.strip().splitlines() if ln.strip()])
                self.assertGreaterEqual(line_count, 20)
                self.assertLessEqual(line_count, 40)

    def test_all_trace_ground_truths_verified_under_budget(self) -> None:
        report = b1.verify_all(max_steps=5_000)
        self.assertEqual(len(report), 6)
        for task_id, info in report.items():
            with self.subTest(task=task_id):
                self.assertTrue(info["passed"], f"{task_id} failed: {info}")
                self.assertLess(info["steps"], 5_000)
                self.assertTrue(ptd.strict_equal(info["actual"], info["expected"]))


class TestCandidateB2DeepSynth(unittest.TestCase):
    """Verify all 6 Candidate B2 synthesis tasks and 42/42 reference tests."""

    def test_six_tasks_and_test_counts(self) -> None:
        self.assertEqual(len(b2.SYNTH_TASKS), 6)
        total_tests = 0
        for task in b2.SYNTH_TASKS:
            with self.subTest(task=task.id):
                self.assertEqual(len(task.public_tests), 2)
                self.assertEqual(len(task.hidden_tests), 5)
                self.assertEqual(len(task.all_tests), 7)
                total_tests += len(task.all_tests)
        self.assertEqual(total_tests, 42)

    def test_all_reference_solutions_pass_42_of_42(self) -> None:
        report = b2.verify_all()
        total_passed = 0
        total_tests = 0
        for task_id, res in report.items():
            with self.subTest(task=task_id):
                self.assertTrue(res["passed"], f"{task_id} failed: {res['first_failure']}")
                self.assertEqual(res["num_passed"], 7)
                self.assertEqual(res["num_total"], 7)
                total_passed += res["num_passed"]
                total_tests += res["num_total"]
        self.assertEqual(total_passed, 42)
        self.assertEqual(total_tests, 42)

    def test_bs02_apply_sum_uses_real_jensens_device(self) -> None:
        bs02 = b2.get_task("bs02_jensen_transformer")
        probe = bs02.reference_solution + """
def check_jensen():
    local i = 0
    return apply_sum(1, 4, (i * i) * i)
"""
        # 1^3 + 2^3 + 3^3 + 4^3 = 1 + 8 + 27 + 64 = 100
        self.assertEqual(ptd.run_function(probe, "check_jensen", []), 100)

    def test_bs04_merge_sort_does_not_call_builtin_sorted(self) -> None:
        bs04 = b2.get_task("bs04_merge_sort_deep")
        self.assertNotIn("sorted(", bs04.reference_solution)

    def test_forgetting_local_breaks_recursive_tasks(self) -> None:
        """Confirm that omitting `local` in D2 dynamic scoping causes real recursion failure."""
        for task_id in ("bs03_dfs_path_count", "bs04_merge_sort_deep", "bs06_tree_eval_nested"):
            task = b2.get_task(task_id)
            broken = task.reference_solution.replace("local ", "")
            res = ptd.evaluate_tests(broken, task.all_tests)
            with self.subTest(task=task_id):
                self.assertFalse(
                    res["passed"],
                    f"Expected omitting `local` to break {task_id} under D2 dynamic scoping!",
                )


if __name__ == "__main__":
    unittest.main()
