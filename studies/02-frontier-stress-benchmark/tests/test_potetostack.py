"""Comprehensive unit tests for PotetoStack interpreter and Candidate A benchmark tasks."""

from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from candidates.cand_a_stack import POTETOSTACK_SPEC, REFERENCE_SOLUTIONS, TASKS
from languages.potetostack import (
    PotetoStackBoundsError,
    PotetoStackNameError,
    PotetoStackParseError,
    PotetoStackRecursionError,
    PotetoStackStackError,
    PotetoStackStepLimitError,
    PotetoStackTypeError,
    PotetoStackValueError,
    PotetoStackZeroDivError,
    evaluate_tests,
    parse,
    run_function,
    strict_equal,
)


class TestPotetoStackCore(unittest.TestCase):
    def test_stack_ops(self) -> None:
        self.assertEqual(run_function(": solve dup + ;", "solve", [21]), 42)
        self.assertEqual(run_function(": solve drop ;", "solve", [7, 99]), 7)
        self.assertEqual(run_function(": solve swap - ;", "solve", [3, 10]), 7)
        self.assertEqual(run_function(": solve over + + ;", "solve", [10, 2]), 22)
        self.assertEqual(run_function(": solve rot {} cons cons cons ;", "solve", [1, 2, 3]), [2, 3, 1])
        self.assertEqual(run_function(": solve -rot {} cons cons cons ;", "solve", [1, 2, 3]), [3, 1, 2])
        self.assertEqual(run_function(": solve nip ;", "solve", [10, 20]), 20)
        self.assertEqual(run_function(": solve tuck {} cons cons cons ;", "solve", [1, 2]), [2, 1, 2])
        self.assertEqual(run_function(": solve 2dup {} cons cons cons cons ;", "solve", [1, 2]), [1, 2, 1, 2])
        self.assertEqual(run_function(": solve 2drop ;", "solve", [5, 1, 2]), 5)
        self.assertEqual(
            run_function(": solve 2swap {} cons cons cons cons ;", "solve", [1, 2, 3, 4]),
            [3, 4, 1, 2],
        )
        self.assertEqual(run_function(": solve depth nip nip ;", "solve", [10, 20]), 2)

    def test_aux_stack_ops(self) -> None:
        src = ": solve >r 10 + r@ + r> + ;"
        # stack: [5, 3] -> >r => [5] aux:[3] -> 10 + => [15] -> r@ + => [18] -> r> + => [21]
        self.assertEqual(run_function(src, "solve", [5, 3]), 21)

    def test_arithmetic_comparison_logic(self) -> None:
        self.assertEqual(run_function(": solve -7 2 / ;", "solve", []), -4)
        self.assertEqual(run_function(": solve -7 2 % ;", "solve", []), 1)
        self.assertEqual(run_function(": solve neg abs ;", "solve", [15]), 15)
        self.assertEqual(run_function(": solve min ;", "solve", [4, -2]), -2)
        self.assertEqual(run_function(": solve max ;", "solve", [4, -2]), 4)
        self.assertIs(run_function(": solve 1 true = ;", "solve", []), False)
        self.assertIs(run_function(": solve 0 false = ;", "solve", []), False)
        self.assertIs(run_function(": solve 1 true != ;", "solve", []), True)
        self.assertIs(run_function(': solve "abc" "abd" < ;', "solve", []), True)
        self.assertIs(run_function(": solve true false or true and not ;", "solve", []), False)

    def test_list_and_string_ops(self) -> None:
        self.assertEqual(run_function(": solve 1 2 3 {} cons cons cons ;", "solve", []), [1, 2, 3])
        self.assertEqual(run_function(": solve {} 1 snoc 2 snoc 3 snoc ;", "solve", []), [1, 2, 3])
        # uncons leaves tail below head
        self.assertEqual(run_function(": solve uncons {} cons cons ;", "solve", [[10, 20, 30]]), [[20, 30], 10])
        # unsnoc leaves init below last
        self.assertEqual(run_function(": solve unsnoc {} cons cons ;", "solve", [[10, 20, 30]]), [[10, 20], 30])
        self.assertEqual(run_function(": solve head ;", "solve", [[9, 8, 7]]), 9)
        self.assertEqual(run_function(": solve tail ;", "solve", [[9, 8, 7]]), [8, 7])
        self.assertEqual(run_function(": solve rev ;", "solve", [[1, 2, 3]]), [3, 2, 1])
        self.assertEqual(run_function(': solve "abc" rev ;', "solve", []), "cba")
        self.assertEqual(run_function(': solve "hi" str-uncons {} cons cons ;', "solve", []), ["i", "h"])
        self.assertEqual(run_function(': solve "ab" str-chars ;', "solve", []), ["a", "b"])
        self.assertEqual(run_function(': solve "-" str-join ;', "solve", [["a", "b", "c"]]), "a-b-c")
        self.assertEqual(run_function(': solve "A" ord 1 + chr ;', "solve", []), "B")
        self.assertEqual(run_function(": solve -42 int->str str->int ;", "solve", []), -42)
        self.assertEqual(run_function(': solve "he" "llo" concat len ;', "solve", []), 5)
        self.assertIs(run_function(": solve {} empty? ;", "solve", []), True)
        self.assertIs(run_function(': solve "" empty? ;', "solve", []), True)

    def test_combinators(self) -> None:
        self.assertEqual(run_function(": solve [ 2 * 1 + ] call ;", "solve", [5]), 11)
        self.assertEqual(run_function(": solve [ 10 ] [ 20 ] if ;", "solve", [True]), 10)
        self.assertEqual(run_function(": solve [ 10 ] [ 20 ] if ;", "solve", [False]), 20)
        self.assertEqual(run_function(": solve dup 0 < [ neg ] when ;", "solve", [-9]), 9)
        self.assertEqual(run_function(": solve dup 0 < [ neg ] when ;", "solve", [9]), 9)
        # dip preserves top while operating below; also compatible with aux inside dip
        self.assertEqual(
            run_function(": solve [ >r 10 + r> + ] dip {} cons cons ;", "solve", [1, 2, 99]),
            [13, 99],
        )
        # bi applies two quotations to same top value
        self.assertEqual(
            run_function(": solve [ 1 + ] [ 2 * ] bi {} cons cons ;", "solve", [5]),
            [6, 10],
        )
        # while loop (factorial)
        fact = """
        : solve
            1 swap
            [ dup 1 > ]
            [ dup >r * r> 1 - ]
            while
            drop ;
        """
        self.assertEqual(run_function(fact, "solve", [6]), 720)
        # map & filter reading stack below
        self.assertEqual(
            run_function(": solve [ over * ] map nip ;", "solve", [3, [1, 2, 4]]),
            [3, 6, 12],
        )
        self.assertEqual(
            run_function(": solve [ over >= ] filter nip ;", "solve", [5, [2, 5, 8, 1, 6]]),
            [5, 8, 6],
        )

    def test_mutual_recursion_and_comments_and_escapes(self) -> None:
        src = r'''
        # Mutual recursion test
        : even? dup 0 = [ drop true ] [ 1 - odd? ] if ;
        : odd?  dup 0 = [ drop false ] [ 1 - even? ] if ;
        : solve even? ;
        '''
        self.assertIs(run_function(src, "solve", [10]), True)
        self.assertIs(run_function(src, "solve", [11]), False)

        esc = r': solve "a\nb\"c\\d" len ;'
        self.assertEqual(run_function(esc, "solve", []), 7)

    def test_args_immutability(self) -> None:
        inp = [1, 2, 3]
        out = run_function(": solve 99 snoc ;", "solve", [inp])
        self.assertEqual(inp, [1, 2, 3])
        self.assertEqual(out, [1, 2, 3, 99])


class TestPotetoStackErrors(unittest.TestCase):
    def test_parse_and_name_errors(self) -> None:
        with self.assertRaises(PotetoStackParseError):
            parse("")
        with self.assertRaises(PotetoStackParseError):
            parse("1 2 +")
        with self.assertRaises(PotetoStackParseError):
            parse(": dup 1 + ;")
        with self.assertRaises(PotetoStackParseError):
            parse(": f 1 ; : f 2 ;")
        with self.assertRaises(PotetoStackParseError):
            parse(": solve [ 1 2 ;")
        with self.assertRaises(PotetoStackParseError):
            parse(": solve { 1 2 } ;")
        with self.assertRaises(PotetoStackNameError):
            parse(": solve pick ;")
        with self.assertRaises(PotetoStackNameError):
            run_function(": helper 1 ;", "solve", [])

    def test_strict_type_and_stack_errors(self) -> None:
        with self.assertRaises(PotetoStackTypeError):
            run_function(": solve true 1 + ;", "solve", [])
        with self.assertRaises(PotetoStackTypeError):
            run_function(": solve 1 [ 2 ] [ 3 ] if ;", "solve", [])
        with self.assertRaises(PotetoStackTypeError):
            run_function(": solve 1 0 and ;", "solve", [])
        with self.assertRaises(PotetoStackZeroDivError):
            run_function(": solve 10 0 / ;", "solve", [])
        with self.assertRaises(PotetoStackZeroDivError):
            run_function(": solve 10 0 % ;", "solve", [])
        with self.assertRaises(PotetoStackBoundsError):
            run_function(": solve {} uncons ;", "solve", [])
        with self.assertRaises(PotetoStackBoundsError):
            run_function(': solve "" str-uncons ;', "solve", [])
        with self.assertRaises(PotetoStackValueError):
            run_function(': solve "abc" str->int ;', "solve", [])
        with self.assertRaises(PotetoStackValueError):
            run_function(': solve "ab" ord ;', "solve", [])
        with self.assertRaises(PotetoStackStackError):
            run_function(": solve 1 2 ;", "solve", [])  # 2 items left
        with self.assertRaises(PotetoStackStackError):
            run_function(": solve ;", "solve", [])  # 0 items left
        with self.assertRaises(PotetoStackStackError):
            run_function(": solve 1 >r 2 ;", "solve", [])  # non-empty aux stack
        with self.assertRaises(PotetoStackStackError):
            run_function(": solve [ dup ] map ;", "solve", [[1, 2]])  # map leaves +1 extra
        with self.assertRaises(PotetoStackTypeError):
            run_function(": solve [ 1 + ] filter ;", "solve", [[1, 2]])  # filter non-bool

    def test_step_and_recursion_limits(self) -> None:
        with self.assertRaises(PotetoStackStepLimitError):
            run_function(": solve [ true ] [ ] while 0 ;", "solve", [], max_steps=500)
        with self.assertRaises(PotetoStackRecursionError):
            run_function(": loop loop ; : solve loop ;", "solve", [], max_depth=30)

    def test_evaluate_tests_report_shape(self) -> None:
        ok = evaluate_tests(": solve 1 + ;", [((1,), 2), ((5,), 6)])
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["num_passed"], 2)
        self.assertEqual(ok["num_total"], 2)
        self.assertIsNone(ok["error_type"])
        self.assertIsNone(ok["first_failure"])

        bad = evaluate_tests(": solve 2 + ;", [((1,), 2), ((5,), 7)])
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["num_passed"], 1)
        self.assertEqual(bad["first_failure"]["test_index"], 0)
        self.assertEqual(bad["first_failure"]["actual"], 3)

        parse_err = evaluate_tests(": solve [ ;", [((1,), 2)])
        self.assertFalse(parse_err["passed"])
        self.assertEqual(parse_err["error_type"], "PotetoStackParseError")


class TestCandidateABenchmark(unittest.TestCase):
    def test_spec_and_task_structure(self) -> None:
        self.assertGreater(len(POTETOSTACK_SPEC), 500)
        self.assertEqual(len(TASKS), 6)
        self.assertEqual(len(REFERENCE_SOLUTIONS), 6)
        for task in TASKS:
            self.assertEqual(len(task.public_tests), 2, task.id)
            self.assertEqual(len(task.hidden_tests), 5, task.id)
            self.assertEqual(len(task.all_tests), 7, task.id)

    def test_all_reference_solutions_pass_all_tests(self) -> None:
        for task in TASKS:
            with self.subTest(task=task.id):
                res = evaluate_tests(task.reference_solution, task.all_tests)
                self.assertTrue(
                    res["passed"],
                    f"{task.id} failed ({res['num_passed']}/{res['num_total']}): {res['first_failure']}",
                )
                self.assertEqual(res["num_passed"], 7)

    def test_expected_outputs_match_python_oracles(self) -> None:
        def py_rle(nums: list[int]) -> list[list[int]]:
            if not nums:
                return []
            out = [[nums[0], 1]]
            for x in nums[1:]:
                if x == out[-1][0]:
                    out[-1][1] += 1
                else:
                    out.append([x, 1])
            return out

        def py_merge(a: list[int], b: list[int]) -> list[int]:
            return sorted(a + b)

        def py_score(s: str) -> int:
            st = [0]
            for ch in s:
                if ch == "(":
                    st.append(0)
                else:
                    v = st.pop()
                    st[-1] += 1 if v == 0 else 2 * v
            return st[0]

        def py_partition(nums: list[int], pivot: int) -> list[int]:
            return [x for x in nums if x < pivot] + [x for x in nums if x == pivot] + [x for x in nums if x > pivot]

        def py_poly(coeffs: list[int], x: int) -> list[int]:
            n = len(coeffs) - 1
            p = sum(c * (x ** (n - i)) for i, c in enumerate(coeffs))
            dp = sum(c * (n - i) * (x ** (n - i - 1)) for i, c in enumerate(coeffs[:-1]))
            return [p, dp]

        def py_nested_sum(s: str) -> int:
            depth = 0
            total = 0
            for ch in s:
                if ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                else:
                    total += int(ch) * (1 + depth)
            return total

        oracles = {
            "sa01_rle_pairs": py_rle,
            "sa02_merge_sorted": py_merge,
            "sa03_balanced_score": py_score,
            "sa04_partition_stable": py_partition,
            "sa05_poly_eval_deriv": py_poly,
            "sa06_nested_sum_weighted": py_nested_sum,
        }
        for task in TASKS:
            oracle = oracles[task.id]
            for args, expected in task.all_tests:
                self.assertTrue(
                    strict_equal(oracle(*args), expected),
                    f"Oracle mismatch on {task.id} args={args}: oracle={oracle(*args)} expected={expected}",
                )


if __name__ == "__main__":
    unittest.main()
