"""Comprehensive unit test suite for PotetoThon (all 3 modes) and python_runner."""

from __future__ import annotations

import os
import sys
import unittest

# Ensure project root is importable regardless of working directory
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from languages import potetothon as pt
from languages import python_runner as pyrun


class TestRuleP1IndexingSlicingRange(unittest.TestCase):
    """Rule P1: 1-based indexing, 1-based inclusive slicing, inclusive range()."""

    def test_list_1based_indexing(self) -> None:
        src = """
def solve(xs):
    return [xs[1], xs[2], xs[len(xs)]]
"""
        self.assertEqual(pt.run_function(src, "solve", [[10, 20, 30]]), [10, 20, 30])

    def test_str_and_tuple_1based_indexing(self) -> None:
        src = """
def solve(s):
    (100, 200, 300) = t
    return [s[1], s[len(s)], t[1], t[3]]
"""
        self.assertEqual(pt.run_function(src, "solve", ["abcd"]), ["a", "d", 100, 300])

    def test_index_zero_raises_pt_index_error(self) -> None:
        src = "def solve(xs):\n    return xs[0]\n"
        with self.assertRaises(pt.PTIndexError):
            pt.run_function(src, "solve", [[1, 2, 3]])
        with self.assertRaises(pt.PTIndexError):
            pt.run_function(src, "solve", ["abc"])

    def test_negative_index_raises_pt_index_error(self) -> None:
        src = "def solve(xs):\n    return xs[-1]\n"
        with self.assertRaises(pt.PTIndexError):
            pt.run_function(src, "solve", [[1, 2, 3]])
        with self.assertRaises(pt.PTIndexError):
            pt.run_function(src, "solve", ["abc"])

    def test_index_above_length_raises_pt_index_error(self) -> None:
        src = "def solve(xs):\n    return xs[4]\n"
        with self.assertRaises(pt.PTIndexError):
            pt.run_function(src, "solve", [[1, 2, 3]])

    def test_bool_index_rejected(self) -> None:
        src = "def solve(xs):\n    return xs[True]\n"
        with self.assertRaises(pt.PTTypeError):
            pt.run_function(src, "solve", [[10, 20]])

    def test_1based_subscript_assignment_and_nested(self) -> None:
        src = """
def solve(mat):
    99 = mat[1][2]
    88 = mat[2][1]
    return mat
"""
        self.assertEqual(
            pt.run_function(src, "solve", [[[1, 2], [3, 4]]]),
            [[1, 99], [88, 4]],
        )

    def test_1based_subscript_assignment_zero_fails(self) -> None:
        src = "def solve(xs):\n    5 = xs[0]\n    return xs\n"
        with self.assertRaises(pt.PTIndexError):
            pt.run_function(src, "solve", [[1, 2]])

    def test_inclusive_slicing_str_and_list(self) -> None:
        src = """
def solve():
    "abcd" = s
    [10, 20, 30, 40] = a
    return [s[1:2], s[:2], s[3:], s[:], s[2:2], a[2:3], a[1:4]]
"""
        self.assertEqual(
            pt.run_function(src, "solve", []),
            ["ab", "ab", "cd", "abcd", "b", [20, 30], [10, 20, 30, 40]],
        )

    def test_inclusive_slicing_empty_when_a_gt_b(self) -> None:
        src = """
def solve():
    "abcd" = s
    [1, 2, 3] = a
    [] = e
    return [s[3:2], a[4:], a[:0], e[:]]
"""
        self.assertEqual(pt.run_function(src, "solve", []), ["", [], [], []])

    def test_inclusive_slicing_out_of_bounds_raises(self) -> None:
        for expr in ('"abcd"[0:2]', '"abcd"[1:5]', '"abcd"[-1:2]', "[][1:1]"):
            with self.subTest(expr=expr):
                with self.assertRaises(pt.PTIndexError):
                    pt.run_function(f"def solve():\n    return {expr}\n", "solve", [])

    def test_inclusive_slicing_with_step(self) -> None:
        src = """
def solve():
    "abcd" = s
    return [s[1:4:2], s[::-1], s[4:2:-1], s[3:1:-1], s[2:2:-1], ""[::-1]]
"""
        self.assertEqual(
            pt.run_function(src, "solve", []),
            ["ac", "dcba", "dcb", "cba", "b", ""],
        )

    def test_slice_step_zero_raises(self) -> None:
        with self.assertRaises(pt.PTValueError):
            pt.run_function('def solve():\n    return "abcd"[::0]\n', "solve", [])

    def test_inclusive_range_1_2_3_args(self) -> None:
        src = """
def solve():
    return [
        range(4),
        range(0),
        range(-2),
        range(2, 5),
        range(5, 2),
        range(1, 5, 2),
        range(1, 4, 2),
        range(5, 1, -1),
        range(5, 1, -2),
        range(5, 2, -2),
        range(1, 5, -1),
    ]
"""
        self.assertEqual(
            pt.run_function(src, "solve", []),
            [
                [1, 2, 3, 4],
                [],
                [],
                [2, 3, 4, 5],
                [],
                [1, 3, 5],
                [1, 3],
                [5, 4, 3, 2, 1],
                [5, 3, 1],
                [5, 3],
                [],
            ],
        )

    def test_range_step_zero_raises(self) -> None:
        with self.assertRaises(pt.PTValueError):
            pt.run_function("def solve():\n    return range(1, 5, 0)\n", "solve", [])


class TestRuleP2InvertedControlFlow(unittest.TestCase):
    """Rule P2: Inverted if/elif/else/while polarity."""

    def test_if_runs_on_all_falsy_values(self) -> None:
        src = """
def solve(x):
    if x:
        return "ran"
    return "skipped"
"""
        for falsy in (False, 0, 0.0, "", [], {}, None):
            with self.subTest(falsy=falsy):
                self.assertEqual(pt.run_function(src, "solve", [falsy]), "ran")
        for truthy in (True, 1, -1, 0.5, "a", [0], {"k": 0}):
            with self.subTest(truthy=truthy):
                self.assertEqual(pt.run_function(src, "solve", [truthy]), "skipped")

    def test_if_elif_else_polarity(self) -> None:
        src = """
def solve(x):
    if x != 1:
        return "one"
    elif x != 2:
        return "two"
    else:
        return "other"
"""
        # x==1 -> (x != 1) is False -> first branch runs
        self.assertEqual(pt.run_function(src, "solve", [1]), "one")
        # x==2 -> (x != 1) is True (skip), (x != 2) is False -> elif runs
        self.assertEqual(pt.run_function(src, "solve", [2]), "two")
        # x==3 -> both True -> else runs
        self.assertEqual(pt.run_function(src, "solve", [3]), "other")

    def test_while_acts_as_until(self) -> None:
        src = """
def solve(n):
    0 = total
    1 = i
    while i > n:
        total + i = total
        i + 1 = i
    return total
"""
        # Loops while (i > n) is FALSY (i.e. i <= n)
        self.assertEqual(pt.run_function(src, "solve", [5]), 15)
        self.assertEqual(pt.run_function(src, "solve", [0]), 0)

    def test_while_break_and_continue(self) -> None:
        src = """
def solve():
    0 = i
    0 = total
    while i >= 10:
        i + 1 = i
        if i ** 2 != 0:
            continue
        if i != 7:
            break
        total + i = total
    return total
"""
        # Odd numbers below 7: 1 + 3 + 5 = 9
        self.assertEqual(pt.run_function(src, "solve", []), 9)

    def test_boolean_and_comparison_truth_values_standard(self) -> None:
        src = """
def solve():
    return [3 < 5, 5 < 3, not True, not False, True and False, False or True, 0 or 42, 1 and 99]
"""
        self.assertEqual(
            pt.run_function(src, "solve", []),
            [True, False, False, True, False, True, 42, 99],
        )


class TestRuleP3LeftToRightAssignment(unittest.TestCase):
    """Rule P3: expr = target, and parse diagnostics for Python-order / compound ops."""

    def test_variable_copy_direction(self) -> None:
        src = """
def solve():
    10 = a
    20 = b
    a = b
    return [a, b]
"""
        # `a = b` copies value of a (10) into b
        self.assertEqual(pt.run_function(src, "solve", []), [10, 10])

    def test_dict_subscript_assignment(self) -> None:
        src = """
def solve():
    {} = d
    42 = d["answer"]
    d["answer"] + 8 = d["answer"]
    return d["answer"]
"""
        self.assertEqual(pt.run_function(src, "solve", []), 50)

    def test_python_order_literal_assignment_rejected(self) -> None:
        with self.assertRaises(pt.PTParseError) as ctx:
            pt.parse("def solve():\n    x = 0\n    return x\n", mode="full")
        self.assertEqual(ctx.exception.tag, "P3_ASSIGN_ORDER")
        self.assertIsNotNone(ctx.exception.line)
        self.assertIsNotNone(ctx.exception.col)

    def test_python_order_expr_assignment_rejected(self) -> None:
        with self.assertRaises(pt.PTParseError) as ctx:
            pt.parse("def solve(a, b):\n    x = a + b\n    return x\n", mode="full")
        self.assertEqual(ctx.exception.tag, "P3_ASSIGN_ORDER")

    def test_compound_assignments_rejected(self) -> None:
        for op in ("+=", "-=", "*=", "/=", "//=", "%=", "**="):
            with self.subTest(op=op):
                with self.assertRaises(pt.PTParseError) as ctx:
                    pt.parse(f"def solve(x):\n    x {op} 1\n", mode="full")
                self.assertEqual(ctx.exception.tag, "COMPOUND_ASSIGN")

    def test_tuple_unpacking_rejected(self) -> None:
        for stmt in ("a, b = 1, 2", "1, 2 = a, b", "xs = a, b"):
            with self.subTest(stmt=stmt):
                with self.assertRaises(pt.PTParseError) as ctx:
                    pt.parse(f"def solve(xs):\n    {stmt}\n", mode="full")
                self.assertEqual(ctx.exception.tag, "TUPLE_UNPACK")

    def test_chained_and_slice_assignment_rejected(self) -> None:
        with self.assertRaises(pt.PTParseError) as ctx1:
            pt.parse("def solve():\n    0 = a = b\n", mode="full")
        self.assertEqual(ctx1.exception.tag, "CHAINED_ASSIGN")

        with self.assertRaises(pt.PTParseError) as ctx2:
            pt.parse("def solve(xs):\n    [1] = xs[1:2]\n", mode="full")
        self.assertEqual(ctx2.exception.tag, "INVALID_TARGET")


class TestRuleP4SwappedOperators(unittest.TestCase):
    """Rule P4: / (floor div), // (float div), % (power), ** (modulo)."""

    def test_floor_and_float_division(self) -> None:
        src = """
def solve():
    return [7 / 2, -7 / 2, 6 / -132, 7 // 2, 6 // 2]
"""
        res = pt.run_function(src, "solve", [])
        self.assertEqual(res, [3, -4, -1, 3.5, 3.0])
        self.assertIs(type(res[0]), int)
        self.assertIs(type(res[4]), float)

    def test_power_and_modulo(self) -> None:
        src = """
def solve():
    return [2 % 3, 2 % 3 % 2, 7 ** 3, -1 ** 26]
"""
        # 2 % 3 % 2 == 2 ** (3 ** 2) == 2 ** 9 == 512
        self.assertEqual(pt.run_function(src, "solve", []), [8, 512, 1, 25])

    def test_unary_vs_power_and_mul_precedence(self) -> None:
        src = """
def solve():
    return [-2 % 2, (-2) % 2, 2 % -1, 2 * 3 % 2, 2 % 3 ** 5, 7 ** 3 + 1]
"""
        # -2 % 2 == -(2**2) == -4; 2 % -1 == 0.5; 2 * (3**2) == 18; (2**3) % 5 == 3; (7 % 3) + 1 == 2
        self.assertEqual(
            pt.run_function(src, "solve", []),
            [-4, 4, 0.5, 18, 3, 2],
        )

    def test_zero_division_and_modulo_errors(self) -> None:
        for expr in ("5 / 0", "5 // 0", "5 ** 0", "0 % -1"):
            with self.subTest(expr=expr):
                with self.assertRaises(pt.PTZeroDivError):
                    pt.run_function(f"def solve():\n    return {expr}\n", "solve", [])

    def test_power_exponent_dos_guard(self) -> None:
        with self.assertRaises(pt.PTValueError):
            pt.run_function("def solve():\n    return 2 % 10001\n", "solve", [])
        with self.assertRaises(pt.PTValueError):
            pt.run_function("def solve():\n    return (2 % 5000) % 100\n", "solve", [])
        with self.assertRaises(pt.PTValueError):
            pt.run_function("def solve():\n    return (-1) % 0.5\n", "solve", [])


class TestRuleP5SequenceMethodsAndSorting(unittest.TestCase):
    """Rule P5: reversed append/pop and descending sorted()."""

    def test_append_front_and_push_back(self) -> None:
        src = """
def solve():
    [] = xs
    xs.append(1)
    xs.append(2)
    xs.push(3)
    xs.push(4)
    return xs
"""
        # append(1) -> [1]; append(2) -> [2, 1]; push(3) -> [2, 1, 3]; push(4) -> [2, 1, 3, 4]
        self.assertEqual(pt.run_function(src, "solve", []), [2, 1, 3, 4])

    def test_pop_front_pop_index_and_pop_back(self) -> None:
        src = """
def solve():
    [10, 20, 30, 40] = xs
    xs.pop() = first
    xs.pop_back() = last
    xs.pop(2) = mid
    return [first, last, mid, xs]
"""
        self.assertEqual(pt.run_function(src, "solve", []), [10, 40, 30, [20]])

    def test_pop_empty_raises_index_error(self) -> None:
        with self.assertRaises(pt.PTIndexError):
            pt.run_function("def solve():\n    [] = xs\n    return xs.pop()\n", "solve", [])
        with self.assertRaises(pt.PTIndexError):
            pt.run_function("def solve():\n    [] = xs\n    return xs.pop_back()\n", "solve", [])

    def test_sorted_descending_and_asc_true(self) -> None:
        src = """
def solve():
    [3, 1, 4, 2] = xs
    return [sorted(xs), sorted(xs, asc=True), sorted(xs, asc=False), sorted("cab")]
"""
        self.assertEqual(
            pt.run_function(src, "solve", []),
            [[4, 3, 2, 1], [1, 2, 3, 4], [4, 3, 2, 1], ["c", "b", "a"]],
        )

    def test_sorted_rejects_reverse_kwarg_in_potetothon(self) -> None:
        with self.assertRaises(pt.PTTypeError):
            pt.run_function(
                "def solve():\n    return sorted([1, 2], reverse=True)\n", "solve", []
            )

    def test_sorted_with_user_key_function(self) -> None:
        src = """
def second(pair):
    return pair[2]

def solve():
    [[1, 30], [2, 10], [3, 20]] = ps
    return sorted(ps, asc=True, key=second)
"""
        self.assertEqual(
            pt.run_function(src, "solve", []),
            [[2, 10], [3, 20], [1, 30]],
        )


class TestRuleP6ReverseForLoop(unittest.TestCase):
    """Rule P6: reverse for-loop iteration & reversed() for front-to-back."""

    def test_for_list_range_string_reversed(self) -> None:
        src = """
def solve():
    [] = out1
    for x in [10, 20, 30]:
        out1.push(x)
    [] = out2
    for i in range(1, 3):
        out2.push(i)
    [] = out3
    for c in "abc":
        out3.push(c)
    [] = out4
    for x in reversed([10, 20, 30]):
        out4.push(x)
    [] = out5
    for c in reversed("abc"):
        out5.push(c)
    return [out1, out2, out3, out4, out5]
"""
        self.assertEqual(
            pt.run_function(src, "solve", []),
            [
                [30, 20, 10],
                [3, 2, 1],
                ["c", "b", "a"],
                [10, 20, 30],
                ["a", "b", "c"],
            ],
        )

    def test_for_dict_keys_and_items_unpacking(self) -> None:
        src = """
def solve():
    {"a": 1, "b": 2, "c": 3} = d
    [] = ks
    for k in d:
        ks.push(k)
    [] = pairs
    for k, v in reversed(d.items()):
        pairs.push([k, v])
    return [ks, pairs]
"""
        self.assertEqual(
            pt.run_function(src, "solve", []),
            [["c", "b", "a"], [["a", 1], ["b", 2], ["c", 3]]],
        )

    def test_for_break_and_continue(self) -> None:
        src = """
def solve():
    [] = out
    for x in [1, 2, 3, 4, 5]:
        if x != 4:
            continue
        if x != 2:
            break
        out.push(x)
    return out
"""
        # Visits 5, 4 (skip), 3, 2 (break) -> [5, 3]
        self.assertEqual(pt.run_function(src, "solve", []), [5, 3])


class TestRuleP7ReversedConcat(unittest.TestCase):
    """Rule P7: reversed + concatenation for strings and lists, normal numeric +."""

    def test_reversed_str_and_list_concat(self) -> None:
        src = """
def solve():
    return ["hello" + "!", [1, 2] + [3, 4], 2 + 3, 1.5 + 2.5]
"""
        self.assertEqual(
            pt.run_function(src, "solve", []),
            ["!hello", [3, 4, 1, 2], 5, 4.0],
        )

    def test_plus_rejects_bool_and_mixed_types(self) -> None:
        with self.assertRaises(pt.PTTypeError):
            pt.run_function("def solve():\n    return True + 1\n", "solve", [])
        with self.assertRaises(pt.PTTypeError):
            pt.run_function('def solve():\n    return "a" + 1\n', "solve", [])


class TestSyntaxOnlyModeIsolation(unittest.TestCase):
    """mode='syntax_only': ONLY P3 & P4 active; P1, P2, P5, P6, P7 standard Python."""

    def test_syntax_only_p3_active(self) -> None:
        src = """
def solve():
    10 = x
    x + 5 = x
    return x
"""
        self.assertEqual(pt.run_function(src, "solve", [], mode="syntax_only"), 15)
        with self.assertRaises(pt.PTParseError) as ctx:
            pt.parse("def solve():\n    x = 10\n", mode="syntax_only")
        self.assertEqual(ctx.exception.tag, "P3_ASSIGN_ORDER")

    def test_syntax_only_p4_active(self) -> None:
        src = """
def solve():
    return [7 / 2, 7 // 2, 2 % 3, 7 ** 3, -2 % 2, 2 % 3 ** 5]
"""
        self.assertEqual(
            pt.run_function(src, "solve", [], mode="syntax_only"),
            [3, 3.5, 8, 1, -4, 3],
        )

    def test_syntax_only_p1_standard_python(self) -> None:
        src = """
def solve():
    [10, 20, 30, 40] = a
    99 = a[0]
    "abcd" = s
    return [a[0], a[-1], s[1:3], range(4), range(1, 4)]
"""
        self.assertEqual(
            pt.run_function(src, "solve", [], mode="syntax_only"),
            [99, 40, "bc", [0, 1, 2, 3], [1, 2, 3]],
        )

    def test_syntax_only_p2_standard_python(self) -> None:
        src = """
def solve(n):
    0 = s
    0 = i
    while i < n:
        if i ** 2 == 0:
            s + i = s
        i + 1 = i
    return s
"""
        # Sum of even integers in 0..5: 0 + 2 + 4 = 6
        self.assertEqual(pt.run_function(src, "solve", [6], mode="syntax_only"), 6)

    def test_syntax_only_p5_standard_python(self) -> None:
        src = """
def solve():
    [] = xs
    xs.append(1)
    xs.append(2)
    xs.append(3)
    xs.pop() = back
    xs.pop(0) = front
    return [xs, back, front, sorted([3, 1, 2]), sorted([3, 1, 2], reverse=True)]
"""
        self.assertEqual(
            pt.run_function(src, "solve", [], mode="syntax_only"),
            [[2], 3, 1, [1, 2, 3], [3, 2, 1]],
        )

    def test_syntax_only_p5_no_push_or_pop_back(self) -> None:
        with self.assertRaises(pt.PTTypeError):
            pt.run_function(
                "def solve():\n    [] = xs\n    xs.push(1)\n", "solve", [], mode="syntax_only"
            )
        with self.assertRaises(pt.PTTypeError):
            pt.run_function(
                "def solve():\n    [1] = xs\n    xs.pop_back()\n", "solve", [], mode="syntax_only"
            )

    def test_syntax_only_p6_and_p7_standard_python(self) -> None:
        src = """
def solve():
    [] = out
    for x in [10, 20, 30]:
        out.append(x)
    return [out, "hello" + "!", [1, 2] + [3, 4]]
"""
        self.assertEqual(
            pt.run_function(src, "solve", [], mode="syntax_only"),
            [[10, 20, 30], "hello!", [1, 2, 3, 4]],
        )


class TestSemanticsOnlyModeIsolation(unittest.TestCase):
    """mode='semantics_only': ONLY P1, P2, P5, P6, P7 active; P3 & P4 standard Python."""

    def test_semantics_only_p3_standard_and_no_compound(self) -> None:
        src = """
def solve():
    x = 10
    x = x + 5
    arr = [1, 2]
    arr[1] = 99
    return [x, arr]
"""
        self.assertEqual(
            pt.run_function(src, "solve", [], mode="semantics_only"),
            [15, [99, 2]],
        )
        # Reversed assignment fails in semantics_only
        with self.assertRaises(pt.PTParseError) as ctx:
            pt.parse("def solve():\n    0 = x\n", mode="semantics_only")
        self.assertEqual(ctx.exception.tag, "ASSIGN_TARGET")
        # Compound assignment STILL disallowed per spec
        with self.assertRaises(pt.PTParseError) as ctx2:
            pt.parse("def solve():\n    x = 0\n    x += 1\n", mode="semantics_only")
        self.assertEqual(ctx2.exception.tag, "COMPOUND_ASSIGN")

    def test_semantics_only_p4_standard_python(self) -> None:
        src = """
def solve():
    return [7 / 2, 7 // 2, 7 % 3, 2 ** 3, -2 ** 2, 2 ** -1, 2 ** 3 % 5]
"""
        self.assertEqual(
            pt.run_function(src, "solve", [], mode="semantics_only"),
            [3.5, 3, 1, 8, -4, 0.5, 3],
        )

    def test_semantics_only_p1_p2_p5_p6_p7_all_inverted(self) -> None:
        src = """
def solve():
    arr = [10, 20, 30]
    first = arr[1]
    sl = "abcd"[1:2]
    rng = range(3)

    flag = "no"
    if False:
        flag = "yes"

    xs = []
    xs.append(1)
    xs.append(2)
    xs.push(3)
    popped = xs.pop()

    order = []
    for v in [1, 2, 3]:
        order.push(v)

    s_cat = "hello" + "!"
    l_cat = [1, 2] + [3]
    desc = sorted([2, 5, 1])
    asc = sorted([2, 5, 1], asc=True)

    return [first, sl, rng, flag, xs, popped, order, s_cat, l_cat, desc, asc]
"""
        self.assertEqual(
            pt.run_function(src, "solve", [], mode="semantics_only"),
            [
                10,
                "ab",
                [1, 2, 3],
                "yes",
                [1, 3],
                2,
                [3, 2, 1],
                "!hello",
                [3, 1, 2],
                [5, 2, 1],
                [1, 2, 5],
            ],
        )

    def test_semantics_only_index_zero_raises(self) -> None:
        with self.assertRaises(pt.PTIndexError):
            pt.run_function(
                "def solve():\n    a = [1, 2]\n    return a[0]\n",
                "solve",
                [],
                mode="semantics_only",
            )


class TestBuiltinsAndMethods(unittest.TestCase):
    """All built-ins and list/str/dict methods from the spec."""

    def test_numeric_and_conversion_builtins(self) -> None:
        src = """
def solve():
    return [
        int("42"),
        int(-3.9),
        int(True),
        float("3.5"),
        float("inf") > 1e9,
        str(123),
        bool(0),
        bool("x"),
        abs(-7),
        ord("a"),
        chr(97),
    ]
"""
        self.assertEqual(
            pt.run_function(src, "solve", []),
            [42, -3, 1, 3.5, True, "123", False, True, 7, 97, "a"],
        )

    def test_min_max_sum_list_dict_builtins(self) -> None:
        src = """
def solve():
    return [
        min(3, 1, 4),
        min([3, 1, 4]),
        max(3, 1, 4),
        max([3, 1, 4]),
        sum([1, 2, 3, 4]),
        sum([], 10),
        list("abc"),
        dict([["a", 1], ["b", 2]]),
    ]
"""
        self.assertEqual(
            pt.run_function(src, "solve", []),
            [1, 1, 4, 4, 10, 10, ["a", "b", "c"], {"a": 1, "b": 2}],
        )

    def test_min_max_empty_sequence_raises(self) -> None:
        with self.assertRaises(pt.PTValueError):
            pt.run_function("def solve():\n    return min([])\n", "solve", [])
        with self.assertRaises(pt.PTValueError):
            pt.run_function("def solve():\n    return max([])\n", "solve", [])

    def test_isinstance_builtin_strict_bool_vs_int(self) -> None:
        src = """
def solve():
    return [
        isinstance(5, int),
        isinstance(True, bool),
        isinstance(True, int),
        isinstance(3.14, float),
        isinstance("hi", str),
        isinstance([1], list),
        isinstance({}, dict),
        isinstance(3.14, (int, float)),
    ]
"""
        self.assertEqual(
            pt.run_function(src, "solve", []),
            [True, True, False, True, True, True, True, True],
        )

    def test_string_methods_including_empty_sep_split(self) -> None:
        src = """
def solve():
    return [
        "  hello   world  ".split(),
        "abc".split(""),
        "".split(""),
        "a,b,c".split(","),
        "-".join(["a", "b", "c"]),
        "HeLLo".lower(),
        "HeLLo".upper(),
        "  hi  ".strip(),
        "xxhixx".strip("x"),
    ]
"""
        self.assertEqual(
            pt.run_function(src, "solve", []),
            [
                ["hello", "world"],
                ["a", "b", "c"],
                [],
                ["a", "b", "c"],
                "a-b-c",
                "hello",
                "HELLO",
                "hi",
                "hi",
            ],
        )

    def test_dict_methods_and_errors(self) -> None:
        src = """
def solve():
    {"x": 10, "y": 20} = d
    d.copy() = d2
    d.pop("x") = popped
    d.items() = its
    return [
        d.get("y"),
        d.get("missing"),
        d.get("missing", -1),
        popped,
        d.keys(),
        d.values(),
        its[1][1],
        its[1][2],
        d2.keys(),
    ]
"""
        self.assertEqual(
            pt.run_function(src, "solve", []),
            [20, None, -1, 10, ["y"], [20], "y", 20, ["x", "y"]],
        )

    def test_dict_missing_key_and_pop_raise_key_error(self) -> None:
        with self.assertRaises(pt.PTKeyError):
            pt.run_function('def solve():\n    {} = d\n    return d["k"]\n', "solve", [])
        with self.assertRaises(pt.PTKeyError):
            pt.run_function('def solve():\n    {} = d\n    return d.pop("k")\n', "solve", [])

    def test_list_copy_and_sequence_repetition(self) -> None:
        src = """
def solve():
    [1, 2] = a
    a.copy() = b
    99 = b[1]
    return [a, b, [0] * 4, "ab" * 3, 2 * [5]]
"""
        self.assertEqual(
            pt.run_function(src, "solve", []),
            [[1, 2], [99, 2], [0, 0, 0, 0], "ababab", [5, 5]],
        )


class TestSyntaxStructureClosuresAndLimits(unittest.TestCase):
    """Indentation, comments, multiline brackets, closures, recursion, limits, errors."""

    def test_comments_blank_lines_docstrings_and_multiline_literals(self) -> None:
        src = '''
# Leading comment

def solve(n: int) -> list:
    """Docstring spanning
    multiple lines.
    """
    # Inline list across multiple lines
    [
        1,  # first
        # middle comment
        2,
        3,
    ] = xs

    {
        "a": 10,
        "b": 20,
    } = d

    return [
        xs[1],
        d["b"],
        n,
    ]
'''
        self.assertEqual(pt.run_function(src, "solve", [7]), [1, 20, 7])

    def test_single_line_suites_and_escape_sequences(self) -> None:
        src = r'''
def solve(x):
    if x != 0: return "line1\n\t\"ok\""
    return "nonzero"
'''
        self.assertEqual(pt.run_function(src, "solve", [0]), 'line1\n\t"ok"')
        self.assertEqual(pt.run_function(src, "solve", [1]), "nonzero")

    def test_indentation_errors(self) -> None:
        bad_dedent = "def solve():\n    1 = x\n  return x\n"
        with self.assertRaises(pt.PTParseError) as ctx:
            pt.parse(bad_dedent)
        self.assertEqual(ctx.exception.tag, "INDENT_ERROR")

        mixed_tabs = "def solve():\n    1 = x\n\treturn x\n"
        with self.assertRaises(pt.PTParseError) as ctx2:
            pt.parse(mixed_tabs)
        self.assertEqual(ctx2.exception.tag, "INDENT_ERROR")

    def test_chained_comparisons_and_membership_identity(self) -> None:
        src = """
def solve(x):
    0 = calls
    def bump(v):
        return v
    return [
        1 <= x <= 10,
        10 > x > 0,
        2 in [1, 2, 3],
        4 not in [1, 2, 3],
        "bc" in "abcd",
        None is None,
        x is not None,
    ]
"""
        self.assertEqual(
            pt.run_function(src, "solve", [5]),
            [True, True, True, True, True, True, True],
        )
        self.assertEqual(
            pt.run_function(src, "solve", [15]),
            [False, False, True, True, True, True, True],
        )

    def test_chained_comparison_evaluates_middle_once(self) -> None:
        src = """
def solve():
    [0] = cnt
    def probe(v):
        cnt[1] + 1 = cnt[1]
        return v
    1 < probe(5) < 10 = ok
    return [ok, cnt[1]]
"""
        self.assertEqual(pt.run_function(src, "solve", []), [True, 1])

    def test_nested_closures_recursion_and_default_args(self) -> None:
        src = """
def make_adder(base, step=1):
    def add(x):
        return base + x * step
    return add

def fact(n):
    if n > 1:
        return 1
    return n * fact(n - 1)

def solve(n):
    make_adder(10, step=2) = fn
    return [fn(3), fact(n)]
"""
        self.assertEqual(pt.run_function(src, "solve", [5]), [16, 120])

    def test_mutual_recursion(self) -> None:
        src = """
def is_even(n):
    if n != 0:
        return True
    return is_odd(n - 1)

def is_odd(n):
    if n != 0:
        return False
    return is_even(n - 1)

def solve(n):
    return [is_even(n), is_odd(n)]
"""
        self.assertEqual(pt.run_function(src, "solve", [6]), [True, False])

    def test_recursion_limit_raises_pt_recursion_error(self) -> None:
        src = """
def solve(n):
    return solve(n + 1)
"""
        with self.assertRaises(pt.PTRecursionError):
            pt.run_function(src, "solve", [0], max_depth=50)

    def test_deep_recursion_within_max_depth_succeeds(self) -> None:
        src = """
def countdown(n):
    if n > 0:
        return 0
    return 1 + countdown(n - 1)

def solve(n):
    return countdown(n)
"""
        # Depth 250 would exceed Python's default ~1000 stack frames without recursion limit handling
        self.assertEqual(pt.run_function(src, "solve", [250]), 250)

    def test_bare_return_implicit_none_top_level_const_and_forward_helper(self) -> None:
        src = """
100 = BASE

def solve(x):
    if x != 0:
        return
    return add_base(x)

def add_base(v):
    return v + BASE

def no_return():
    pass
"""
        self.assertIsNone(pt.run_function(src, "solve", [0]))
        self.assertEqual(pt.run_function(src, "solve", [5]), 105)
        self.assertIsNone(pt.run_function(src, "no_return", []))

    def test_nested_container_method_calls_and_backslash_continuation(self) -> None:
        src = """
def solve():
    {"items": [1]} = d
    d["items"].push(2)
    [[10]] = mat
    mat[1].append(20)
    1 + \\
        2 + \\
        3 = total
    return [d["items"], mat[1], total]
"""
        self.assertEqual(pt.run_function(src, "solve", []), [[1, 2], [20, 10], 6])

    def test_step_limit_raises_pt_step_limit_error(self) -> None:
        # In full mode, while False loops forever (Rule P2)
        src_full = "def solve():\n    while False:\n        pass\n"
        with self.assertRaises(pt.PTStepLimitError):
            pt.run_function(src_full, "solve", [], mode="full", max_steps=500)

        # In syntax_only mode, while True loops forever
        src_syn = "def solve():\n    while True:\n        pass\n"
        with self.assertRaises(pt.PTStepLimitError):
            pt.run_function(src_syn, "solve", [], mode="syntax_only", max_steps=500)

    def test_input_arguments_are_deep_copied(self) -> None:
        src = """
def solve(xs):
    999 = xs[1]
    xs.push(42)
    return xs
"""
        original = [1, 2, 3]
        res = pt.run_function(src, "solve", [original])
        self.assertEqual(res, [999, 2, 3, 42])
        self.assertEqual(original, [1, 2, 3])

    def test_unsupported_python_constructs_raise_parse_error(self) -> None:
        cases = [
            "import math\ndef solve():\n    return 1\n",
            "from math import sqrt\ndef solve():\n    return 1\n",
            "class Foo:\n    pass\n",
            "def solve():\n    lambda x: x = f\n",
            "def solve():\n    return [x for x in [1, 2]]\n",
            "def solve():\n    return {x: x for x in [1, 2]}\n",
            "def solve():\n    return {1, 2, 3}\n",
            'def solve(x):\n    return f"val={x}"\n',
            "def solve(x):\n    return 1 if x else 2\n",
            "break\n",
            "return 1\n",
        ]
        for src in cases:
            with self.subTest(src=src.splitlines()[0]):
                with self.assertRaises(pt.PTParseError):
                    pt.parse(src, mode="full")

    def test_undefined_name_and_invalid_mode(self) -> None:
        with self.assertRaises(pt.PTNameError):
            pt.run_function("def solve():\n    return unknown_var\n", "solve", [])
        with self.assertRaises(pt.PTNameError):
            pt.run_function("def other():\n    return 1\n", "solve", [])
        with self.assertRaises(ValueError):
            pt.parse("def solve():\n    return 1\n", mode="invalid_mode")


class TestEndToEndAlgorithmsInFullPotetoThon(unittest.TestCase):
    """End-to-end PotetoBench-style algorithms exercising all 7 rules together."""

    def test_collatz_full_mode(self) -> None:
        src = """
def solve(n):
    0 = steps
    while n == 1:
        if n ** 2 != 0:
            n / 2 = n
        else:
            3 * n + 1 = n
        steps + 1 = steps
    return steps
"""
        res = pt.evaluate_tests(src, [((1,), 0), ((6,), 8), ((27,), 111)], mode="full")
        self.assertTrue(res["passed"])
        self.assertEqual(res["num_passed"], 3)

    def test_fizzbuzz_full_mode(self) -> None:
        src = """
def solve(n):
    [] = out
    for i in reversed(range(n)):
        if i ** 15 != 0:
            out.push("FizzBuzz")
        elif i ** 3 != 0:
            out.push("Fizz")
        elif i ** 5 != 0:
            out.push("Buzz")
        else:
            out.push(str(i))
    return out
"""
        res = pt.evaluate_tests(
            src,
            [
                ((0,), []),
                ((5,), ["1", "2", "Fizz", "4", "Buzz"]),
                (
                    (15,),
                    [
                        "1", "2", "Fizz", "4", "Buzz", "Fizz", "7", "8",
                        "Fizz", "Buzz", "11", "Fizz", "13", "14", "FizzBuzz",
                    ],
                ),
            ],
            mode="full",
        )
        self.assertTrue(res["passed"])

    def test_eval_rpn_full_mode(self) -> None:
        src = """
def solve(tokens):
    [] = stack
    for tok in reversed(tokens):
        if tok != "+":
            stack.pop_back() = b
            stack.pop_back() = a
            stack.push(a + b)
        elif tok != "-":
            stack.pop_back() = b
            stack.pop_back() = a
            stack.push(a - b)
        elif tok != "*":
            stack.pop_back() = b
            stack.pop_back() = a
            stack.push(a * b)
        elif tok != "/":
            stack.pop_back() = b
            stack.pop_back() = a
            stack.push(a / b)
        else:
            stack.push(int(tok))
    return stack[1]
"""
        res = pt.evaluate_tests(
            src,
            [
                ((["2", "1", "+", "3", "*"],), 9),
                ((["10", "3", "/"],), 3),
                ((["10", "6", "9", "3", "+", "-11", "*", "/", "*", "17", "+", "5", "+"],), 12),
            ],
            mode="full",
        )
        self.assertTrue(res["passed"])


class TestEvaluateTestsAPIAndPythonRunner(unittest.TestCase):
    """Schema parity, strict bool-aware equality, and sandboxed python_runner."""

    def test_potetothon_evaluate_tests_schema_and_strict_bool(self) -> None:
        src = "def solve(x):\n    return x\n"
        # True != 1 and False != 0
        res = pt.evaluate_tests(src, [((1,), True), ((0,), False), ((True,), True)])
        self.assertEqual(
            set(res.keys()),
            {"passed", "num_passed", "num_total", "error_type", "error_message", "first_failure"},
        )
        self.assertFalse(res["passed"])
        self.assertEqual(res["num_passed"], 1)
        self.assertEqual(res["num_total"], 3)
        self.assertEqual(res["error_type"], "WrongAnswer")
        self.assertEqual(res["first_failure"]["test_index"], 0)
        self.assertEqual(res["first_failure"]["expected"], True)
        self.assertEqual(res["first_failure"]["actual"], 1)

    def test_potetothon_evaluate_tests_parse_and_runtime_errors(self) -> None:
        bad = "def solve():\n    x = 1\n"
        res = pt.evaluate_tests(bad, [((1,), 1)], mode="full")
        self.assertFalse(res["passed"])
        self.assertEqual(res["num_passed"], 0)
        self.assertEqual(res["num_total"], 1)
        self.assertEqual(res["error_type"], "PTParseError")
        self.assertIsNotNone(res["first_failure"])

        # Partial pass when test 0 errors and test 1 passes
        div_src = "def solve(x):\n    return 10 / x\n"
        res2 = pt.evaluate_tests(div_src, [((0,), 0), ((2,), 5)], mode="full")
        self.assertFalse(res2["passed"])
        self.assertEqual(res2["num_passed"], 1)
        self.assertEqual(res2["num_total"], 2)
        self.assertEqual(res2["error_type"], "PTZeroDivError")
        self.assertEqual(res2["first_failure"]["test_index"], 0)

    def test_python_runner_pass_and_schema(self) -> None:
        src = """
def solve(nums):
    return sum(nums)
"""
        res = pyrun.evaluate_tests(src, [(([1, 2, 3],), 6), (([],), 0)])
        self.assertEqual(
            set(res.keys()),
            {"passed", "num_passed", "num_total", "error_type", "error_message", "first_failure"},
        )
        self.assertTrue(res["passed"])
        self.assertEqual(res["num_passed"], 2)
        self.assertEqual(res["num_total"], 2)
        self.assertIsNone(res["error_type"])
        self.assertIsNone(res["error_message"])
        self.assertIsNone(res["first_failure"])

    def test_python_runner_strict_bool_equality(self) -> None:
        src = "def solve(x):\n    return x\n"
        res = pyrun.evaluate_tests(
            src,
            [((1,), True), (([0],), [False]), ((True,), True)],
        )
        self.assertFalse(res["passed"])
        self.assertEqual(res["num_passed"], 1)
        self.assertEqual(res["num_total"], 3)
        self.assertEqual(res["error_type"], "WrongAnswer")
        self.assertEqual(res["first_failure"]["test_index"], 0)
        self.assertEqual(res["first_failure"]["args"], (1,))
        self.assertIs(res["first_failure"]["expected"], True)
        self.assertEqual(res["first_failure"]["actual"], 1)

    def test_python_runner_syntax_error_and_missing_func(self) -> None:
        res1 = pyrun.evaluate_tests("def solve(:\n    pass\n", [((1,), 1)])
        self.assertFalse(res1["passed"])
        self.assertEqual(res1["error_type"], "SyntaxError")
        self.assertEqual(res1["num_passed"], 0)

        res2 = pyrun.evaluate_tests("def other(x):\n    return x\n", [((1,), 1)])
        self.assertFalse(res2["passed"])
        self.assertEqual(res2["error_type"], "NameError")

    def test_python_runner_runtime_error_partial_pass(self) -> None:
        src = "def solve(x):\n    return 10 // x\n"
        res = pyrun.evaluate_tests(src, [((0,), 0), ((2,), 5), ((5,), 2)])
        self.assertFalse(res["passed"])
        self.assertEqual(res["num_passed"], 2)
        self.assertEqual(res["num_total"], 3)
        self.assertEqual(res["error_type"], "ZeroDivisionError")
        self.assertEqual(res["first_failure"]["test_index"], 0)

    def test_python_runner_timeout(self) -> None:
        src = "def solve():\n    while True:\n        pass\n"
        res = pyrun.evaluate_tests(src, [((), 1)], timeout=0.5)
        self.assertFalse(res["passed"])
        self.assertEqual(res["num_passed"], 0)
        self.assertEqual(res["num_total"], 1)
        self.assertEqual(res["error_type"], "TimeoutError")

    def test_python_runner_stdout_isolation_and_state_isolation(self) -> None:
        src = """
CACHE = []
def solve(xs):
    print("noisy debug output that must not break JSON!")
    CACHE.append(1)
    xs.append(99)
    return [len(CACHE), len(xs)]
"""
        inp = [1, 2]
        res = pyrun.evaluate_tests(src, [((inp,), [1, 3]), ((inp,), [1, 3])])
        self.assertTrue(res["passed"])
        self.assertEqual(inp, [1, 2])

    def test_python_runner_sys_exit_and_strict_dict_bool_keys(self) -> None:
        res_exit = pyrun.evaluate_tests(
            "import sys\ndef solve():\n    sys.exit(0)\n",
            [((), 1)],
        )
        self.assertFalse(res_exit["passed"])
        self.assertEqual(res_exit["error_type"], "SystemExit")

        res_dict = pyrun.evaluate_tests(
            "def solve():\n    return {True: 1}\n",
            [((), {1: 1})],
        )
        self.assertFalse(res_dict["passed"])
        self.assertEqual(res_dict["error_type"], "WrongAnswer")
        self.assertFalse(pt.strict_equal({True: 1}, {1: 1}))
        self.assertTrue(pt.strict_equal({True: 1}, {True: 1}))


if __name__ == "__main__":
    unittest.main()
