"""Comprehensive unit tests for PotetoGrid2D interpreter and Candidate F benchmark."""

from __future__ import annotations

import math
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from candidates.cand_f_grid2d import (
    POTETOGRID_SPEC,
    REFERENCE_SOLUTIONS,
    SYNTH_TASKS,
    TRACE_TASKS,
    GridSynthTask,
    GridTraceTask,
    get_synth_task,
    get_trace_task,
    verify_all,
)
from languages.potetogrid import (
    MAX_HEIGHT,
    MAX_WIDTH,
    PotetoGridInputError,
    PotetoGridParseError,
    PotetoGridRuntimeError,
    PotetoGridStackError,
    PotetoGridStepLimitError,
    evaluate_tests,
    parse_grid,
    run_grid,
    run_grid_with_stats,
    strict_equal,
)


class TestPotetoGridParserAndLimits(unittest.TestCase):
    def test_comments_blank_lines_and_padding(self) -> None:
        src = "\n".join(
            [
                "",
                "// Leading comment line",
                "  ",
                "12+",
                "// Mid-grid comment ignored",
                "v",
                "",
                "// Trailing comment",
            ]
        )
        prog = parse_grid(src)
        self.assertEqual(prog.height, 2)
        self.assertEqual(prog.width, 3)
        self.assertEqual(prog.rows, ("12+", "v.."))

    def test_spaces_treated_as_nop(self) -> None:
        self.assertEqual(run_grid("1 2 + O @", []), [3])

    def test_dimension_bounds(self) -> None:
        # Exact maximum 25x60 is accepted
        max_grid = "\n".join(["@" + "." * (MAX_WIDTH - 1)] + ["." * MAX_WIDTH] * (MAX_HEIGHT - 1))
        prog = parse_grid(max_grid)
        self.assertEqual((prog.height, prog.width), (MAX_HEIGHT, MAX_WIDTH))
        self.assertEqual(run_grid(max_grid, []), [])

        # Empty or comment-only grid rejected
        with self.assertRaises(PotetoGridParseError):
            parse_grid("")
        with self.assertRaises(PotetoGridParseError):
            parse_grid("   \n// only comment\n\n")

        # Height > 25 rejected
        too_tall = "\n".join(["@"] + ["."] * MAX_HEIGHT)
        with self.assertRaises(PotetoGridParseError):
            parse_grid(too_tall)

        # Width > 60 rejected
        too_wide = "@" + "." * MAX_WIDTH
        with self.assertRaises(PotetoGridParseError):
            parse_grid(too_wide)

    def test_unknown_instruction_rejected(self) -> None:
        for bad in ("12&@", "12X@", "12q@", "12;@", "1\t@"):
            with self.subTest(bad=bad):
                with self.assertRaises(PotetoGridParseError):
                    parse_grid(bad)


class TestPotetoGridInstructions(unittest.TestCase):
    def test_digits_stack_ops_and_halt(self) -> None:
        # Digits 0..9
        self.assertEqual(
            run_grid("0O1O2O3O4O5O6O7O8O9O@", []),
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        )
        # : dup
        self.assertEqual(run_grid("7:+O@", []), [14])
        # $ drop
        self.assertEqual(run_grid("49$O@", []), [4])
        # ~ swap
        self.assertEqual(run_grid("38~-O@", []), [5])
        # o over: ( 2 5 -- 2 5 2 )
        self.assertEqual(run_grid("25oOOO@", []), [2, 5, 2])
        # r rot: ( 1 2 3 -- 2 3 1 ) -> pops 1, 3, 2
        self.assertEqual(run_grid("123rOOO@", []), [1, 3, 2])

    def test_arithmetic_comparison_logic(self) -> None:
        self.assertEqual(run_grid("73+O73-O73*O@", []), [10, 4, 21])
        # Python floor division and modulo (including negative dividends)
        self.assertEqual(run_grid("72dO7n2dO7n2%O6n7%O@", []), [3, -4, 1, 1])
        # Comparisons: =, l (<), g (>)
        self.assertEqual(run_grid("44=O45=O45lO54lO54gO45gO@", []), [1, 0, 1, 0, 1, 0])
        # Logical not ! and negate n
        self.assertEqual(run_grid("0!O5!O3n!O9nO0nO@", []), [1, 0, 0, -9, 0])

    def test_registers_and_tape(self) -> None:
        # Default 0 initialization for A, B, C
        self.assertEqual(run_grid("aObOcO@", []), [0, 0, 0])
        # Store and load A, B, C
        self.assertEqual(run_grid("3A5B9CaObOcO@", []), [3, 5, 9])
        # Tape M ( addr val -- ), m ( addr -- val ), default 0, negative & large addresses
        src = "\n".join(
            [
                "9mO.05M0mO.3n8M3nmO.99*7M99*mO.02M0mO@",
            ]
        )
        self.assertEqual(run_grid(src, []), [0, 5, 8, 7, 2])

    def test_io_and_input_immutability(self) -> None:
        inp = [10, -20, 30]
        out = run_grid("NOIO.NOIO.NOIO.NO@", inp)
        self.assertEqual(out, [3, 10, 2, -20, 1, 30, 0])
        self.assertEqual(inp, [10, -20, 30])

    def test_cardinal_directions_and_toroidal_wrap(self) -> None:
        # 1) East wrap: (0,0). -> (0,1)2 -> (0,2)v -> (1,2)> -> (1,3)3 -> wraps to (1,0)O -> (1,1)@
        self.assertEqual(run_grid(".2v.\nO@>3", []), [3])

        # 2) West wrap: (0,1)v -> (1,1)< -> (1,0)4 -> wraps to (1,3)O -> (1,2)@
        self.assertEqual(run_grid(".v..\n4<@O", []), [4])

        # 3) South wrap: (0,0)7 -> (0,1)v -> (2,1)> -> (2,3)v -> wraps to (0,3)O -> (1,3)@
        south_wrap = "\n".join(
            [
                "7v.O",
                "...@",
                ".>>v",
            ]
        )
        self.assertEqual(run_grid(south_wrap, []), [7])

        # 4) North wrap: (0,0)8 -> (0,1)^ -> wraps to (2,1)O -> (1,1)@
        north_wrap = "\n".join(
            [
                "8^",
                ".@",
                ".O",
            ]
        )
        self.assertEqual(run_grid(north_wrap, []), [8])

    def test_mirrors_all_four_directions(self) -> None:
        # `/` mirror: `>` -> `^` (wraps to row 2), then `^` -> `>`
        slash_e_n = "\n".join(
            [
                "1./...",
                "../+O@",
                "..2...",
            ]
        )
        self.assertEqual(run_grid(slash_e_n, []), [3])

        # `/` mirror: `v` -> `<`, then `<` -> `v`
        slash_s_w = "\n".join(
            [
                "2..v",
                "/3./",
                "+...",
                ">O@.",
            ]
        )
        self.assertEqual(run_grid(slash_s_w, []), [5])

        # `\` mirror: `>` -> `v`, then `v` -> `>`
        bslash_e_s = "\n".join(
            [
                "4\\...",
                ".5...",
                ".\\+O@",
            ]
        )
        self.assertEqual(run_grid(bslash_e_s, []), [9])

        # `\` mirror: `<` -> `^`, then `^` -> `<`
        bslash_w_n = "\n".join(
            [
                "3...\\",
                "@O+\\.",
                "...4.",
                "...\\<",
            ]
        )
        self.assertEqual(run_grid(bslash_w_n, []), [7])

    def test_trampoline_hash(self) -> None:
        # Horizontal trampoline skips `9` and `n`
        self.assertEqual(run_grid("4#9#nO@", []), [4])

        # Vertical trampoline skips `9` going South
        v_hash = "\n".join(
            [
                "5v",
                ".#",
                ".9",
                ".O",
                ".@",
            ]
        )
        self.assertEqual(run_grid(v_hash, []), [5])

        # Toroidal wrap trampoline: `#` at right edge skips col 0 (`9`), lands at col 1 (`O`)
        wrap_hash = "\n".join(
            [
                "6..v.",
                "9O@>#",
            ]
        )
        self.assertEqual(run_grid(wrap_hash, []), [6])

    def test_branches_horizontal_and_vertical(self) -> None:
        # `_`: 0 -> East, non-zero (positive or negative) -> West
        h_branch = "\n".join(
            [
                "I..v...",
                "@O2_1O@",
            ]
        )
        self.assertEqual(run_grid(h_branch, [0]), [1])
        self.assertEqual(run_grid(h_branch, [5]), [2])
        self.assertEqual(run_grid(h_branch, [-3]), [2])

        # `|`: 0 -> South, non-zero (positive or negative) -> North
        v_branch = "\n".join(
            [
                "Iv../2O@",
                ".>..|...",
                "....\\1O@",
            ]
        )
        self.assertEqual(run_grid(v_branch, [0]), [1])
        self.assertEqual(run_grid(v_branch, [7]), [2])
        self.assertEqual(run_grid(v_branch, [-4]), [2])


class TestPotetoGridErrorsAndEvaluateTests(unittest.TestCase):
    def test_stack_underflow_and_overflow(self) -> None:
        for prog in (":@", "$@", "~@", "o@", "r@", "A@", "O@", "+@", "-@", "*@", "d@", "%@", "=@", "l@", "g@", "!@", "n@", "_@", "|@", "M@", "m@"):
            with self.subTest(prog=prog):
                with self.assertRaises(PotetoGridStackError):
                    run_grid(prog, [])
        # `~` / `o` / `M` / `+` with only 1 item
        for prog in ("1~@", "1o@", "1M@", "1+@", "12r@"):
            with self.subTest(prog=prog):
                with self.assertRaises(PotetoGridStackError):
                    run_grid(prog, [])
        # Stack overflow
        with self.assertRaises(PotetoGridStackError):
            run_grid("1", [], max_steps=100, max_stack=10)

    def test_input_errors(self) -> None:
        with self.assertRaises(PotetoGridInputError):
            run_grid("I@", [])
        with self.assertRaises(PotetoGridInputError):
            run_grid("@", [True])  # strict int, no bool
        with self.assertRaises(PotetoGridInputError):
            run_grid("@", ["5"])  # type: ignore[list-item]

    def test_div_mod_zero_overflow_and_step_limit(self) -> None:
        with self.assertRaises(PotetoGridRuntimeError):
            run_grid("50d@", [])
        with self.assertRaises(PotetoGridRuntimeError):
            run_grid("50%@", [])
        # Integer overflow beyond max_abs_int
        with self.assertRaises(PotetoGridRuntimeError):
            run_grid("99*9*@", [], max_abs_int=100)
        # Step limit exceeded
        with self.assertRaises(PotetoGridStepLimitError):
            run_grid(">.<", [], max_steps=50)

    def test_evaluate_tests_schema(self) -> None:
        ok = evaluate_tests("I1+O@", [(([4],), [5]), (([-1],), [0])])
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["num_passed"], 2)
        self.assertEqual(ok["num_total"], 2)
        self.assertIsNone(ok["error_type"])
        self.assertIsNone(ok["error_message"])
        self.assertIsNone(ok["first_failure"])

        wrong = evaluate_tests("I2+O@", [(([4],), [5]), (([3],), [5])])
        self.assertFalse(wrong["passed"])
        self.assertEqual(wrong["num_passed"], 1)
        self.assertEqual(wrong["num_total"], 2)
        self.assertIsNone(wrong["error_type"])
        self.assertEqual(wrong["first_failure"]["test_index"], 0)
        self.assertEqual(wrong["first_failure"]["actual"], [6])

        rt_err = evaluate_tests("I0dO@", [(([4],), [0])])
        self.assertFalse(rt_err["passed"])
        self.assertEqual(rt_err["error_type"], "PotetoGridRuntimeError")
        self.assertIsNotNone(rt_err["first_failure"])

        parse_err = evaluate_tests("???", [(([4],), [0])])
        self.assertFalse(parse_err["passed"])
        self.assertEqual(parse_err["error_type"], "PotetoGridParseError")
        self.assertIsNone(parse_err["first_failure"])

        self.assertFalse(strict_equal([True], [1]))
        self.assertTrue(strict_equal([1, 2], [1, 2]))


class TestCandidateFBenchmark(unittest.TestCase):
    def test_spec_and_worked_example(self) -> None:
        self.assertGreater(len(POTETOGRID_SPEC), 1000)
        blocks = re.findall(r"```potetogrid\n(.*?)```", POTETOGRID_SPEC, flags=re.DOTALL)
        self.assertEqual(len(blocks), 1)
        example = blocks[0].strip()
        prog = parse_grid(example)
        self.assertEqual(prog.height, 3)
        for ch in (".", ">", "v", "_", "@"):
            self.assertIn(ch, example)
        self.assertEqual(run_grid(example, [3, 4]), [7])
        self.assertEqual(run_grid(example, []), [0])
        self.assertEqual(run_grid(example, [10, -4, 6]), [12])

    def test_synth_task_structure_and_all_42_tests(self) -> None:
        self.assertEqual(len(SYNTH_TASKS), 6)
        self.assertEqual(len(REFERENCE_SOLUTIONS), 6)
        total_passed = 0
        for task in SYNTH_TASKS:
            self.assertIsInstance(task, GridSynthTask)
            self.assertEqual(len(task.public_tests), 2, task.id)
            self.assertEqual(len(task.hidden_tests), 5, task.id)
            self.assertEqual(len(task.all_tests), 7, task.id)
            self.assertEqual(REFERENCE_SOLUTIONS[task.id], task.reference_solution)
            self.assertEqual(get_synth_task(task.id), task)

            prog = parse_grid(task.reference_solution)
            self.assertGreaterEqual(prog.height, 1)
            self.assertLessEqual(prog.height, MAX_HEIGHT)
            self.assertGreaterEqual(prog.width, 1)
            self.assertLessEqual(prog.width, MAX_WIDTH)

            with self.subTest(task=task.id):
                res = evaluate_tests(task.reference_solution, task.all_tests)
                self.assertTrue(
                    res["passed"],
                    f"{task.id} failed ({res['num_passed']}/{res['num_total']}): {res['first_failure']}",
                )
                self.assertEqual(res["num_passed"], 7)
                total_passed += res["num_passed"]
        self.assertEqual(total_passed, 42)

    def test_synth_tasks_against_independent_python_oracles(self) -> None:
        def py_gcd(xs: list[int]) -> list[int]:
            return [math.gcd(xs[0], xs[1])]

        def py_collatz(xs: list[int]) -> list[int]:
            n = xs[0]
            steps = 0
            mx = n
            while n != 1:
                n = n // 2 if n % 2 == 0 else 3 * n + 1
                steps += 1
                if n > mx:
                    mx = n
            return [steps, mx]

        def py_rle(xs: list[int]) -> list[int]:
            out: list[int] = []
            cur, cnt = xs[0], 1
            for x in xs[1:]:
                if x == cur:
                    cnt += 1
                else:
                    out.extend([cur, cnt])
                    cur, cnt = x, 1
            out.extend([cur, cnt])
            return out

        def py_sort(xs: list[int]) -> list[int]:
            return sorted(xs)

        def py_prime_factors(xs: list[int]) -> list[int]:
            n = xs[0]
            out: list[int] = []
            d = 2
            while d * d <= n:
                while n % d == 0:
                    out.append(d)
                    n //= d
                d += 1
            if n > 1:
                out.append(n)
            return out

        def py_balanced(xs: list[int]) -> list[int]:
            depth = 0
            mx = 0
            for t in xs:
                depth += t
                if depth < 0:
                    return [-1]
                if depth > mx:
                    mx = depth
            return [mx] if depth == 0 else [-1]

        oracles = {
            "fg01_gcd_stream": py_gcd,
            "fg02_collatz_stats": py_collatz,
            "fg03_rle_encode": py_rle,
            "fg04_insertion_sort": py_sort,
            "fg05_prime_factors": py_prime_factors,
            "fg06_balanced_depth": py_balanced,
        }

        extra_cases = {
            "fg01_gcd_stream": [[12, 12], [99, 100], [81, 54], [252, 105]],
            "fg02_collatz_stats": [[4], [5], [9], [15]],
            "fg03_rle_encode": [[42, 42], [-5, 5, -5, 5], [0, 1, 1, 0, 0, 0]],
            "fg04_insertion_sort": [[0, 0, 0], [2, 1], [-10, 10, -10, 0, 5, -3]],
            "fg05_prime_factors": [[3], [4], [12], [100], [997], [1024]],
            "fg06_balanced_depth": [
                [1, 1, 1, -1, -1, -1],
                [-1],
                [1],
                [1, -1, 1, -1, 1, 1, -1, -1],
            ],
        }

        for task in SYNTH_TASKS:
            oracle = oracles[task.id]
            # Verify every benchmark test case matches the oracle
            for (inp,), expected in task.all_tests:
                self.assertTrue(
                    strict_equal(oracle(inp), expected),
                    f"Oracle mismatch on {task.id} inp={inp}: oracle={oracle(inp)} expected={expected}",
                )
            # Verify reference solution matches oracle on additional edge cases
            for inp in extra_cases[task.id]:
                with self.subTest(task=task.id, extra_inp=inp):
                    actual = run_grid(task.reference_solution, inp)
                    self.assertTrue(
                        strict_equal(actual, oracle(inp)),
                        f"Extra oracle mismatch on {task.id} inp={inp}: actual={actual} oracle={oracle(inp)}",
                    )

    def test_trace_tasks_exact_output_steps_and_geometry(self) -> None:
        self.assertEqual(len(TRACE_TASKS), 6)
        prev_steps = 0
        for task in TRACE_TASKS:
            self.assertIsInstance(task, GridTraceTask)
            self.assertEqual(get_trace_task(task.id), task)
            raw_lines = [ln for ln in task.grid.splitlines() if ln.strip() and not ln.startswith("//")]
            self.assertEqual(len(set(len(ln) for ln in raw_lines)), 1, f"{task.id} has ragged rows")

            prog = parse_grid(task.grid)
            self.assertGreaterEqual(prog.height, 10, task.id)
            self.assertLessEqual(prog.height, 16, task.id)
            self.assertGreaterEqual(prog.width, 20, task.id)
            self.assertLessEqual(prog.width, 32, task.id)

            with self.subTest(trace_task=task.id):
                actual, stats = run_grid_with_stats(task.grid, task.inputs)
                self.assertTrue(
                    strict_equal(actual, task.expected_output),
                    f"{task.id}: expected {task.expected_output}, got {actual}",
                )
                self.assertEqual(
                    stats["steps"],
                    task.steps,
                    f"{task.id}: expected {task.steps} steps, got {stats['steps']}",
                )
                self.assertGreaterEqual(stats["steps"], 50, task.id)
                self.assertLessEqual(stats["steps"], 350, task.id)
                self.assertGreater(stats["steps"], prev_steps, f"{task.id} steps did not escalate")
                self.assertEqual(stats["final_stack"], [], f"{task.id} left garbage on stack")
                self.assertEqual(stats["unread_inputs"], 0, f"{task.id} left unread inputs")
                prev_steps = stats["steps"]

    def test_verify_all_helper(self) -> None:
        report = verify_all()
        self.assertEqual(len(report), 12)
        for task_id, entry in report.items():
            self.assertTrue(entry["passed"], f"verify_all failed on {task_id}: {entry}")


if __name__ == "__main__":
    unittest.main()
