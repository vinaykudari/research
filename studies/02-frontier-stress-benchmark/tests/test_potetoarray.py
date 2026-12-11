"""Comprehensive unit tests for PotetoArray interpreter and Candidate C benchmark tasks."""

from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from candidates.cand_c_array import POTETOARRAY_SPEC, REFERENCE_SOLUTIONS, TASKS
from languages.potetoarray import (
    PotetoArrayBoundsError,
    PotetoArrayLimitError,
    PotetoArrayNameError,
    PotetoArrayParseError,
    PotetoArrayRedeclareError,
    PotetoArrayShapeError,
    PotetoArrayTypeError,
    PotetoArrayZeroDivError,
    evaluate_tests,
    parse,
    run_function,
    strict_equal,
)


class TestPotetoArrayCore(unittest.TestCase):
    def test_generators_and_shape_ops(self) -> None:
        self.assertEqual(run_function("fn solve(n):\n    return iota(n)\n", "solve", [5]), [0, 1, 2, 3, 4])
        self.assertEqual(run_function("fn solve():\n    return zeros([2, 3])\n", "solve", []), [[0, 0, 0], [0, 0, 0]])
        self.assertEqual(run_function("fn solve():\n    return ones([3])\n", "solve", []), [1, 1, 1])
        self.assertEqual(run_function("fn solve():\n    return full([2, 2], -7)\n", "solve", []), [[-7, -7], [-7, -7]])
        self.assertEqual(run_function("fn solve(a):\n    return len(a)\n", "solve", [[[1, 2], [3, 4], [5, 6]]]), 3)
        self.assertEqual(run_function("fn solve(a):\n    return shape(a)\n", "solve", [[[1, 2, 3], [4, 5, 6]]]), [2, 3])
        self.assertEqual(
            run_function("fn solve(a):\n    return reshape(a, [2, -1])\n", "solve", [[1, 2, 3, 4, 5, 6]]),
            [[1, 2, 3], [4, 5, 6]],
        )
        self.assertEqual(
            run_function("fn solve(a):\n    return ravel(a)\n", "solve", [[[1, 2], [3, 4]]]),
            [1, 2, 3, 4],
        )
        self.assertEqual(
            run_function("fn solve(a):\n    return trans(a)\n", "solve", [[[1, 2, 3], [4, 5, 6]]]),
            [[1, 4], [2, 5], [3, 6]],
        )
        self.assertEqual(run_function("fn solve(a):\n    return rev(a)\n", "solve", [[1, 2, 3]]), [3, 2, 1])
        self.assertEqual(
            run_function("fn solve(a):\n    return rot(a, 1)\n", "solve", [[10, 20, 30, 40]]),
            [40, 10, 20, 30],
        )
        self.assertEqual(
            run_function("fn solve(a):\n    return rot(a, -1)\n", "solve", [[10, 20, 30, 40]]),
            [20, 30, 40, 10],
        )
        self.assertEqual(run_function("fn solve(a):\n    return take(a, 2)\n", "solve", [[10, 20, 30]]), [10, 20])
        self.assertEqual(run_function("fn solve(a):\n    return take(a, -2)\n", "solve", [[10, 20, 30]]), [20, 30])
        self.assertEqual(run_function("fn solve(a):\n    return take(a, 0)\n", "solve", [[10, 20, 30]]), [])
        self.assertEqual(run_function("fn solve(a):\n    return drop(a, 1)\n", "solve", [[10, 20, 30]]), [20, 30])
        self.assertEqual(run_function("fn solve(a):\n    return drop(a, -1)\n", "solve", [[10, 20, 30]]), [10, 20])
        self.assertEqual(
            run_function("fn solve(a):\n    return pad(a, 1, 2, 9)\n", "solve", [[1, 2]]),
            [9, 1, 2, 9, 9],
        )
        self.assertEqual(
            run_function("fn solve(a, b):\n    return concat(a, b)\n", "solve", [[1, 2], [3, 4]]),
            [1, 2, 3, 4],
        )
        self.assertEqual(
            run_function("fn solve(a, b):\n    return stack(a, b)\n", "solve", [[1, 2], [3, 4]]),
            [[1, 2], [3, 4]],
        )
        self.assertEqual(
            run_function("fn solve(a, b):\n    return hconcat(a, b)\n", "solve", [[[1], [2]], [[3, 4], [5, 6]]]),
            [[1, 3, 4], [2, 5, 6]],
        )

    def test_elementwise_and_broadcasting(self) -> None:
        src = """
        fn solve(a, b):
            s = add(a, b)
            d = sub(s, 1)
            m = mul(d, 2)
            q = div(m, 3)
            r = mod(neg(a), 3)
            return select(gt(a, 0), add(q, abs(r)), min(a, max(b, -5)))
        """
        out = run_function(src, "solve", [[2, -3, 5], 4])
        # a=2: s=6, d=5, m=10, q=3, r=(-2)%3=1 -> 4
        # a=-3: gt=0 -> min(-3, max(4, -5)) = -3
        # a=5: s=9, d=8, m=16, q=5, r=(-5)%3=1 -> 6
        self.assertEqual(out, [4, -3, 6])

        # Boolean 0/1 ops
        logic = """
        fn solve(a, b):
            c1 = and(lt(a, b), neq(a, 0))
            c2 = or(eq(a, b), ge(a, 10))
            return add(mul(c1, 10), not(c2))
        """
        self.assertEqual(run_function(logic, "solve", [[0, 2, 5, 10], [5, 5, 5, 5]]), [1, 11, 0, 0])

    def test_reductions_and_scans(self) -> None:
        self.assertEqual(run_function("fn solve(a):\n    return fold_add(a)\n", "solve", [[]]), 0)
        self.assertEqual(run_function("fn solve(a):\n    return fold_mul(a)\n", "solve", [[]]), 1)
        self.assertEqual(run_function("fn solve(a):\n    return fold_min(a)\n", "solve", [[5, -2, 8]]), -2)
        self.assertEqual(run_function("fn solve(a):\n    return fold_max(a)\n", "solve", [[5, -2, 8]]), 8)
        self.assertEqual(run_function("fn solve(a):\n    return scan_add(a)\n", "solve", [[1, 2, 3, 4]]), [1, 3, 6, 10])
        self.assertEqual(run_function("fn solve(a):\n    return scan_mul(a)\n", "solve", [[2, 3, 4]]), [2, 6, 24])
        self.assertEqual(run_function("fn solve(a):\n    return scan_min(a)\n", "solve", [[4, 2, 5, 1]]), [4, 2, 2, 1])
        self.assertEqual(run_function("fn solve(a):\n    return scan_max(a)\n", "solve", [[1, 4, 2, 5]]), [1, 4, 4, 5])

        # Segmented scans (including flags[0] == 0 and 2D)
        self.assertEqual(
            run_function("fn solve(f, a):\n    return seg_scan_add(f, a)\n", "solve", [[0, 0, 1, 0, 1], [1, 2, 10, 5, 7]]),
            [1, 3, 10, 15, 7],
        )
        self.assertEqual(
            run_function("fn solve(f, a):\n    return seg_scan_max(f, a)\n", "solve", [[1, 0, 0, 1, 0], [3, 1, 5, 2, 0]]),
            [3, 3, 5, 2, 2],
        )
        self.assertEqual(
            run_function("fn solve(f, a):\n    return seg_scan_min(f, a)\n", "solve", [[1, 0, 0, 1, 0], [3, 1, 5, 2, 4]]),
            [3, 1, 1, 2, 2],
        )
        self.assertEqual(
            run_function("fn solve(f, a):\n    return seg_scan_add(f, a)\n", "solve", [[], []]),
            [],
        )

    def test_outer_windows_indexing_and_stencil(self) -> None:
        self.assertEqual(
            run_function("fn solve(a, b):\n    return outer_add(a, b)\n", "solve", [[1, 2], [10, 20, 30]]),
            [[11, 21, 31], [12, 22, 32]],
        )
        self.assertEqual(
            run_function("fn solve(a, b):\n    return outer_eq(a, b)\n", "solve", [[1, 2], [2, 1]]),
            [[0, 1], [1, 0]],
        )
        self.assertEqual(
            run_function("fn solve(a, b):\n    return outer_mod(a, b)\n", "solve", [[5, 7], [2, 3]]),
            [[1, 2], [1, 1]],
        )
        self.assertEqual(
            run_function("fn solve(a):\n    return windows(a, 3)\n", "solve", [[10, 20, 30, 40, 50]]),
            [[10, 20, 30], [20, 30, 40], [30, 40, 50]],
        )
        self.assertEqual(
            run_function("fn solve(a):\n    return shape(windows(a, 4))\n", "solve", [[10, 20]]),
            [0, 4],
        )
        self.assertEqual(run_function("fn solve(m):\n    return where(m)\n", "solve", [[0, 1, 0, 5, 0]]), [1, 3])
        self.assertEqual(
            run_function("fn solve(m, a):\n    return compress(m, a)\n", "solve", [[1, 0, 1], [10, 20, 30]]),
            [10, 30],
        )
        self.assertEqual(
            run_function("fn solve(a, c):\n    return rep(a, c)\n", "solve", [[7, 8, 9], [2, 0, 3]]),
            [7, 7, 9, 9, 9],
        )
        self.assertEqual(
            run_function("fn solve(a, i):\n    return gather(a, i)\n", "solve", [[10, 20, 30, 40], [3, 0, 3]]),
            [40, 10, 40],
        )
        self.assertEqual(
            run_function("fn solve(a):\n    return grade_asc(a)\n", "solve", [[3, 1, 3, 1]]),
            [1, 3, 0, 2],
        )
        self.assertEqual(
            run_function("fn solve(a):\n    return grade_desc(a)\n", "solve", [[3, 1, 3, 1]]),
            [0, 2, 1, 3],
        )
        self.assertEqual(run_function("fn solve(a):\n    return diff(a)\n", "solve", [[3, 10, 4, 4]]), [7, -6, 0])
        self.assertEqual(run_function("fn solve(a):\n    return unique(a)\n", "solve", [[4, 1, 4, -2, 1]]), [-2, 1, 4])
        self.assertEqual(
            run_function("fn solve(i, v):\n    return scatter_add(4, i, v)\n", "solve", [[1, 3, 1, 0], [10, 20, 5, 1]]),
            [1, 15, 0, 20],
        )
        self.assertEqual(
            run_function("fn solve(m):\n    return row_col_shift(m, 1, -1, 9)\n", "solve", [[[1, 2], [3, 4]]]),
            [[9, 9], [2, 9]],
        )

    def test_multiline_expression_and_immutability(self) -> None:
        src = """
        # Multi-line expression with comments
        fn solve(a):
            y = add(
                scan_add(a),
                rev(a),
            )
            return y
        """
        inp = [1, 2, 3]
        self.assertEqual(run_function(src, "solve", [inp]), [4, 5, 7])
        self.assertEqual(inp, [1, 2, 3])


class TestPotetoArrayErrors(unittest.TestCase):
    def test_paradigm_violations_rejected(self) -> None:
        forbidden_programs = [
            "def solve(a):\n    return a\n",
            "fn solve(a):\n    for x in a:\n        return a\n",
            "fn solve(a):\n    while a:\n        return a\n",
            "fn solve(a):\n    if a:\n        return a\n",
            "fn solve(a):\n    return a[0]\n",
            "fn solve(a):\n    return a + 1\n",
            "fn solve(a):\n    return a - 1\n",
            "fn solve(a):\n    return -a\n",
            "fn solve(a):\n    return solve(a)\n",
            "fn helper(a):\n    return a\nfn solve(a):\n    return a\n",
            "fn solve(a):\n    return 1\n    x = 2\n",
        ]
        for bad in forbidden_programs:
            with self.subTest(bad=bad.splitlines()[0]):
                with self.assertRaises(PotetoArrayParseError):
                    parse(bad)

    def test_ssa_redeclaration_and_name_errors(self) -> None:
        with self.assertRaises(PotetoArrayRedeclareError):
            parse("fn solve(a):\n    x = add(a, 1)\n    x = add(x, 1)\n    return x\n")
        with self.assertRaises(PotetoArrayRedeclareError):
            parse("fn solve(a):\n    a = add(a, 1)\n    return a\n")
        with self.assertRaises(PotetoArrayNameError):
            parse("fn solve(a):\n    return nonexistent\n")
        with self.assertRaises(PotetoArrayNameError):
            parse("fn solve(a):\n    return foo(a)\n")
        with self.assertRaises(PotetoArrayTypeError):
            parse("fn solve(a):\n    return add(a)\n")

    def test_runtime_errors(self) -> None:
        with self.assertRaises(PotetoArrayZeroDivError):
            run_function("fn solve(a):\n    return div(a, 0)\n", "solve", [[1, 2]])
        with self.assertRaises(PotetoArrayZeroDivError):
            run_function("fn solve(a):\n    return mod(a, [1, 0])\n", "solve", [[5, 6]])
        with self.assertRaises(PotetoArrayBoundsError):
            run_function("fn solve(a):\n    return fold_min(a)\n", "solve", [[]])
        with self.assertRaises(PotetoArrayBoundsError):
            run_function("fn solve(a):\n    return gather(a, [-1])\n", "solve", [[10, 20]])
        with self.assertRaises(PotetoArrayBoundsError):
            run_function("fn solve(a):\n    return scatter_add(2, [0, 2], [1, 1])\n", "solve", [[]])
        with self.assertRaises(PotetoArrayShapeError):
            run_function("fn solve(a, b):\n    return add(a, b)\n", "solve", [[1, 2], [1, 2, 3]])
        with self.assertRaises(PotetoArrayLimitError):
            run_function("fn solve():\n    return iota(1000)\n", "solve", [], max_elements=100)


class TestCandidateCBenchmark(unittest.TestCase):
    def test_spec_and_task_structure(self) -> None:
        self.assertGreater(len(POTETOARRAY_SPEC), 500)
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
        def py_rainwater(h: list[int]) -> int:
            n = len(h)
            total = 0
            for i in range(n):
                lmax = max(h[: i + 1])
                rmax = max(h[i:])
                total += min(lmax, rmax) - h[i]
            return total

        def py_kadane(nums: list[int]) -> int:
            best = nums[0]
            cur = nums[0]
            for x in nums[1:]:
                cur = max(x, cur + x)
                best = max(best, cur)
            return best

        def py_longest_consec(nums: list[int]) -> int:
            s = set(nums)
            best = 0
            for x in s:
                if x - 1 not in s:
                    cur = 1
                    while x + cur in s:
                        cur += 1
                    best = max(best, cur)
            return best

        def py_nge(nums: list[int]) -> list[int]:
            out = []
            for i, x in enumerate(nums):
                val = -1
                for j in range(i + 1, len(nums)):
                    if nums[j] > x:
                        val = nums[j]
                        break
                out.append(val)
            return out

        def py_hist(heights: list[int]) -> int:
            n = len(heights)
            best = 0
            for i in range(n):
                mn = heights[i]
                for j in range(i, n):
                    mn = min(mn, heights[j])
                    best = max(best, mn * (j - i + 1))
            return best

        def py_life(grid: list[list[int]]) -> list[list[int]]:
            R, C = len(grid), len(grid[0])
            out = [[0] * C for _ in range(R)]
            for r in range(R):
                for c in range(C):
                    nbrs = 0
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < R and 0 <= nc < C:
                                nbrs += grid[nr][nc]
                    if grid[r][c] == 1:
                        out[r][c] = 1 if nbrs in (2, 3) else 0
                    else:
                        out[r][c] = 1 if nbrs == 3 else 0
            return out

        oracles = {
            "ca01_rainwater_trapped": py_rainwater,
            "ca02_max_subarray_kadane": py_kadane,
            "ca03_longest_consecutive_run": py_longest_consec,
            "ca04_next_greater_element": py_nge,
            "ca05_largest_rectangle_hist": py_hist,
            "ca06_life_step_2d": py_life,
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
