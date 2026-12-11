"""Comprehensive unit tests for PotetoReversible interpreter and Candidate G benchmarks."""

from __future__ import annotations

import math
import os
import random
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from candidates.cand_g_reversible import (
    CANDIDATE_ID,
    LANGUAGE_NAME,
    POTETOREVERSIBLE_SPEC,
    REFERENCE_SOLUTIONS,
    TASKS,
    build_task_prompt,
)
from languages.potetoreversible import (
    PotetoReversibleBoundsError,
    PotetoReversibleError,
    PotetoReversibleNameError,
    PotetoReversibleParseError,
    PotetoReversibleRecursionError,
    PotetoReversibleStepLimitError,
    PotetoReversibleTypeError,
    PotetoReversibleValueError,
    PotetoReversibleZeroDivError,
    ReversibilityError,
    ReversibilityRoundTripError,
    evaluate_tests,
    invert_block,
    invert_stmt,
    parse,
    run_proc,
    run_roundtrip,
    strict_equal,
)


class TestPotetoReversibleCore(unittest.TestCase):
    """Test every PotetoReversible construct forward, backward, and syntactically inverted."""

    def test_updates_and_swap_roundtrip(self) -> None:
        src = """
        proc solve(a, b, arr)
            a += b * 3 + 1
            b -= 7
            a ^= b
            arr[0] += arr[1]
            arr[len(arr) - 1] -= a
            swap(a, b)
            swap(arr[0], arr[2])
            swap(a, arr[1])
            swap(a, a)
            swap(arr[1], arr[1])
            skip
        end
        """
        init = (10, -4, [5, 12, -3])
        final, restored = run_roundtrip(src, "solve", init)
        self.assertEqual(restored, init)
        self.assertNotEqual(final, init)
        # Double-check calling backward directly from final restores init
        self.assertEqual(run_proc(src, "solve", final, reverse=True), init)

    def test_if_then_else_and_omitted_else_roundtrip(self) -> None:
        src = """
        proc solve(x, y, flag)
            if x > 0 then
                y += x * 2
                flag += 1
            else
                y -= x
            fi flag == 1

            if y >= 10 then
                x += 5
            fi y >= 10
        end
        """
        for init in [(6, 1, 0), (-3, 2, 0), (0, 12, 0)]:
            final, restored = run_roundtrip(src, "solve", init)
            self.assertEqual(restored, init)
            # Verify expected forward logic
            x, y, _ = init
            if x > 0:
                y2 = y + 2 * x
                flag2 = 1
            else:
                y2 = y - x
                flag2 = 0
            x2 = x + 5 if y2 >= 10 else x
            self.assertEqual(final, (x2, y2, flag2))

    def test_loops_all_forms_roundtrip(self) -> None:
        # 1. Omitted `do` (0-or-more iterations, including n=0)
        src_zero_or_more = """
        proc solve(n, total)
            local i = 0
            from i == 0
            loop
                i += 1
                total += i
            until i == n
            delocal i = n
        end
        """
        for n in (0, 1, 5, 12):
            final, restored = run_roundtrip(src_zero_or_more, "solve", (n, 0))
            self.assertEqual(final, (n, n * (n + 1) // 2))
            self.assertEqual(restored, (n, 0))

        # 2. Both `do` and `loop` non-empty
        src_both = """
        proc solve(n, acc, count)
            local i = 1
            from i == 1 do
                acc += i * i
                count += 1
            loop
                i += 1
            until i == n
            delocal i = n
        end
        """
        for n in (1, 2, 6):
            final, restored = run_roundtrip(src_both, "solve", (n, 0, 0))
            expected_sum = sum(k * k for k in range(1, n + 1))
            self.assertEqual(final, (n, expected_sum, n))
            self.assertEqual(restored, (n, 0, 0))

        # 3. Omitted `loop` (only `do` runs once if exit_cond immediately true, or mutates to exit)
        src_do_only = """
        proc solve(n, x)
            from x == 0 do
                x += 1
            until x == n
        end
        """
        for n in (1, 7):
            final, restored = run_roundtrip(src_do_only, "solve", (n, 0))
            self.assertEqual(final, (n, n))
            self.assertEqual(restored, (n, 0))

    def test_local_scalar_and_local_array_roundtrip(self) -> None:
        src = """
        proc solve(arr, out_sum)
            local n = len(arr)
            local buf[n]
                local i = 0
                from i == 0
                loop
                    buf[i] += arr[i] * 2
                    i += 1
                until i == n
                delocal i = n

                local i = 0
                from i == 0
                loop
                    out_sum += buf[i]
                    i += 1
                until i == n
                delocal i = n

                local i = 0
                from i == 0
                loop
                    buf[i] -= arr[i] * 2
                    i += 1
                until i == n
                delocal i = n
            delocal buf[n]
            delocal n = len(arr)
        end
        """
        for arr in ([], [4], [3, -5, 10, 7]):
            final, restored = run_roundtrip(src, "solve", (arr, 0))
            self.assertEqual(final, (arr, 2 * sum(arr)))
            self.assertEqual(restored, (arr, 0))

    def test_call_uncall_double_inversion_and_recursion(self) -> None:
        src = """
        # Recursive reversible Fibonacci pair (Janus classic)
        proc fib_rec(n, a, b)
            if n == 0 then
                a += 1
                b += 1
            else
                n -= 1
                call fib_rec(n, a, b)
                a += b
                swap(a, b)
                n += 1
            fi a == b and a == 1
        end

        proc solve(n, a, b)
            call fib_rec(n, a, b)
        end
        """
        # fib_rec(0) -> (1, 1); fib_rec(1) -> (1, 2); fib_rec(2) -> (2, 3); fib_rec(5) -> (8, 13)
        for n, exp_a, exp_b in [(0, 1, 1), (1, 1, 2), (2, 2, 3), (5, 8, 13), (8, 34, 55)]:
            final, restored = run_roundtrip(src, "solve", (n, 0, 0))
            self.assertEqual(final, (n, exp_a, exp_b))
            self.assertEqual(restored, (n, 0, 0))

        # Test explicit `uncall` inside a procedure (and `uncall` of `uncall` == `call`)
        src_inv = """
        proc step(x, y)
            x += y + 3
            swap(x, y)
        end

        proc solve(x, y)
            call step(x, y)
            call step(x, y)
            uncall step(x, y)
        end
        """
        final, restored = run_roundtrip(src_inv, "solve", (10, 20))
        self.assertEqual(final, run_proc(src_inv, "step", (10, 20)))
        self.assertEqual(restored, (10, 20))

    def test_invert_stmt_is_exact_involution(self) -> None:
        # Verify invert_stmt(invert_stmt(s)) == s for all 6 reference solutions!
        for task in TASKS:
            prog = parse(task.reference_solution)
            for proc in prog.procs.values():
                self.assertEqual(invert_block(proc.inv_body), proc.body)
                for stmt in proc.body:
                    self.assertEqual(invert_stmt(invert_stmt(stmt)), stmt)

    def test_expressions_precedence_short_circuit_and_bigint(self) -> None:
        src = """
        proc solve(a, b, arr, out)
            # Floor div & Python mod on negatives: -7 / 2 == -4, -7 % 2 == 1
            out += (-7 / 2) * 100 + (-7 % 2) * 10 + abs(-9)
            # Bitwise precedence below arithmetic, above comparison: (a & 1 == 0)
            if a & 1 == 0 and not (b | 2 == 0) then
                out += (1 << 100) >> 95
            fi a & 1 == 0 and not (b | 2 == 0)
            # Short-circuit prevents out-of-bounds read of arr[10]
            if len(arr) > 10 and arr[10] == 999 then
                out += 1
            fi len(arr) > 10 and arr[10] == 999
            # Semicolon separated & bitwise ~ and ^
            out ^= (~0) & 15; out ^= (~0) & 15
        end
        """
        final, restored = run_roundtrip(src, "solve", (4, 1, [1, 2], 0))
        expected_out = (-4) * 100 + 1 * 10 + 9 + (1 << 5)
        self.assertEqual(final, (4, 1, [1, 2], expected_out))
        self.assertEqual(restored, (4, 1, [1, 2], 0))


class TestPotetoReversibleErrors(unittest.TestCase):
    """Test ReversibilityError and all static/runtime safety checks."""

    def test_broken_fi_assertion(self) -> None:
        src_then_fail = """
        proc solve(x, y)
            if x == 0 then
                y += 1
            fi x == 1
        end
        """
        with self.assertRaises(ReversibilityError):
            run_proc(src_then_fail, "solve", (0, 0))

        src_else_fail = """
        proc solve(x, y)
            if x == 0 then
                y += 1
            else
                y += 2
            fi y == 2
        end
        """
        with self.assertRaises(ReversibilityError):
            run_proc(src_else_fail, "solve", (1, 0))

    def test_broken_from_until_assertions(self) -> None:
        # Entry condition False on initial entry
        src_bad_entry = """
        proc solve(i)
            from i == 0
            loop
                i += 1
            until i == 5
        end
        """
        with self.assertRaises(ReversibilityError):
            run_proc(src_bad_entry, "solve", (1,))

        # Entry condition becomes True again after loop body
        src_bad_reentry = """
        proc solve(i, n)
            from i == 0
            loop
                skip
            until n == 1
        end
        """
        with self.assertRaises(ReversibilityError):
            run_proc(src_bad_reentry, "solve", (0, 0))

    def test_broken_delocal_scalar_and_array(self) -> None:
        src_scalar = """
        proc solve(x)
            local t = 0
                t += x + 1
            delocal t = x
        end
        """
        with self.assertRaises(ReversibilityError):
            run_proc(src_scalar, "solve", (5,))

        src_array_nonzero = """
        proc solve(x)
            local buf[3]
                buf[1] += x
            delocal buf[3]
        end
        """
        with self.assertRaises(ReversibilityError):
            run_proc(src_array_nonzero, "solve", (7,))

        src_array_size_mismatch = """
        proc solve(n)
            local buf[n]
                n += 1
            delocal buf[n]
        end
        """
        with self.assertRaises(ReversibilityError):
            run_proc(src_array_size_mismatch, "solve", (2,))

    def test_self_referencing_updates_and_swaps(self) -> None:
        # Scalar self-reference (caught statically even in dead branch)
        for bad in [
            "proc solve(x) x += x end",
            "proc solve(x) x -= x * 2 end",
            "proc solve(x) x ^= x end",
            "proc solve(x, arr) x += arr[x] end",
            "proc solve(x) if false then x += x fi false end",
        ]:
            with self.assertRaises(ReversibilityError, msg=bad):
                parse(bad)

        # Array element indexed in its own target index
        with self.assertRaises(ReversibilityError):
            parse("proc solve(arr) arr[arr[0]] += 1 end")

        # Self-referencing swap index expressions
        with self.assertRaises(ReversibilityError):
            parse("proc solve(x, arr) swap(x, arr[x]) end")
        with self.assertRaises(ReversibilityError):
            parse("proc solve(arr) swap(arr[0], arr[arr[0]]) end")

        # Local referencing itself in init/delocal
        with self.assertRaises(ReversibilityError):
            parse("proc solve(a) local x = x skip delocal x = 0 end")
        with self.assertRaises(ReversibilityError):
            parse("proc solve(a) local x = 0 skip delocal x = x end")
        with self.assertRaises(ReversibilityError):
            parse("proc solve(n) local buf[n] skip delocal buf[len(buf)] end")

        # Dynamic array self-reference: arr[i] += arr[j] OK when i != j, error when i == j
        src_arr_dyn = """
        proc solve(arr, i, j)
            arr[i] += arr[j]
        end
        """
        final, restored = run_roundtrip(src_arr_dyn, "solve", ([10, 20, 30], 0, 2))
        self.assertEqual(final, ([40, 20, 30], 0, 2))
        self.assertEqual(restored, ([10, 20, 30], 0, 2))
        with self.assertRaises(ReversibilityError):
            run_proc(src_arr_dyn, "solve", ([10, 20, 30], 1, 1))

        # Nested dynamic self-reference: arr[i] += other[arr[j]] when i == j
        src_nested_dyn = """
        proc solve(arr, other, i, j)
            arr[i] += other[arr[j]]
        end
        """
        with self.assertRaises(ReversibilityError):
            run_proc(src_nested_dyn, "solve", ([1, 0], [5, 6], 1, 1))

    def test_aliasing_rejected(self) -> None:
        with self.assertRaises(ReversibilityError):
            parse("""
            proc add(a, b) a += b end
            proc solve(x) call add(x, x) end
            """)
        with self.assertRaises(ReversibilityError):
            parse("""
            proc add(a, b) a += b end
            proc solve(x) uncall add(x, x) end
            """)

    def test_parse_type_name_bounds_zerodiv_limits(self) -> None:
        # Destructive '=' forbidden
        with self.assertRaises(PotetoReversibleParseError):
            parse("proc solve(x) x = 5 end")
        # Chained comparison forbidden
        with self.assertRaises(PotetoReversibleParseError):
            parse("proc solve(x) if 0 < x < 10 then skip fi 0 < x < 10 end")
        # Mismatched local/delocal name or kind
        with self.assertRaises(PotetoReversibleParseError):
            parse("proc solve(x) local a = 0 skip delocal b = 0 end")
        with self.assertRaises(PotetoReversibleParseError):
            parse("proc solve(x) local a[3] skip delocal a = 0 end")
        # Duplicate proc / duplicate param
        with self.assertRaises(PotetoReversibleParseError):
            parse("proc solve(x) skip end proc solve(y) skip end")
        with self.assertRaises(PotetoReversibleParseError):
            parse("proc solve(x, x) skip end")
        # Shadowing existing variable in scope
        with self.assertRaises(PotetoReversibleNameError):
            run_proc("proc solve(x) local x = 0 skip delocal x = 0 end", "solve", (1,))
        # Unknown proc / unknown var
        with self.assertRaises(PotetoReversibleNameError):
            run_proc("proc solve(x) call nope(x) end", "solve", (1,))
        with self.assertRaises(PotetoReversibleNameError):
            run_proc("proc solve(x) x += unknown_var end", "solve", (1,))
        # Strict bool/int/array types
        with self.assertRaises(PotetoReversibleTypeError):
            run_proc("proc solve(x) if x then skip fi x end", "solve", (1,))
        with self.assertRaises(PotetoReversibleTypeError):
            run_proc("proc solve(x) x += (1 == 1) end", "solve", (0,))
        with self.assertRaises(PotetoReversibleTypeError):
            run_proc("proc solve(x, y) y += len(x) end", "solve", (5, 0))
        with self.assertRaises(PotetoReversibleTypeError):
            run_proc("proc solve(a, b) swap(a, b) end", "solve", ([1], [2]))
        with self.assertRaises(PotetoReversibleTypeError):
            run_proc("proc solve(x) skip end", "solve", (True,))
        with self.assertRaises(PotetoReversibleTypeError):
            run_proc("proc solve(x, y) skip end", "solve", (1,))
        # Bounds errors
        with self.assertRaises(PotetoReversibleBoundsError):
            run_proc("proc solve(arr) arr[-1] += 1 end", "solve", ([1, 2],))
        with self.assertRaises(PotetoReversibleBoundsError):
            run_proc("proc solve(arr) arr[2] += 1 end", "solve", ([1, 2],))
        with self.assertRaises(PotetoReversibleBoundsError):
            run_proc("proc solve(n) local b[n] skip delocal b[n] end", "solve", (-1,))
        # Zero division & invalid shift
        with self.assertRaises(PotetoReversibleZeroDivError):
            run_proc("proc solve(x, y) x += 10 / y end", "solve", (0, 0))
        with self.assertRaises(PotetoReversibleZeroDivError):
            run_proc("proc solve(x, y) x += 10 % y end", "solve", (0, 0))
        with self.assertRaises(PotetoReversibleValueError):
            run_proc("proc solve(x) x += 1 << -1 end", "solve", (0,))
        with self.assertRaises(PotetoReversibleValueError):
            run_proc("proc solve(x) x += 1 << 999999 end", "solve", (0,))
        # Step limit
        inf_loop = """
        proc solve(x)
            from x == 0 do
                x += 1
            loop
                skip
            until false
        end
        """
        with self.assertRaises(PotetoReversibleStepLimitError):
            run_proc(inf_loop, "solve", (0,), max_steps=500)
        # Recursion depth limit
        inf_rec = """
        proc solve(x)
            x += 1
            call solve(x)
        end
        """
        with self.assertRaises(PotetoReversibleRecursionError):
            run_proc(inf_rec, "solve", (0,), max_depth=15)

    def test_evaluate_tests_schema_and_roundtrip_error(self) -> None:
        # 1. Passing evaluation
        src_ok = "proc solve(x, y) y += x + 1 end"
        res = evaluate_tests(src_ok, [((4, 0), (4, 5)), ((-3, 1), (-3, -1))])
        self.assertTrue(res["passed"])
        self.assertEqual(res["num_passed"], 2)
        self.assertEqual(res["num_total"], 2)
        self.assertIsNone(res["error_type"])
        self.assertIsNone(res["error_message"])
        self.assertIsNone(res["first_failure"])

        # 2. Parse error schema
        res_parse = evaluate_tests("proc solve(x) x = 1 end", [((0,), (1,))])
        self.assertFalse(res_parse["passed"])
        self.assertEqual(res_parse["num_passed"], 0)
        self.assertEqual(res_parse["error_type"], "PotetoReversibleParseError")
        self.assertIsNone(res_parse["first_failure"])

        # 3. Wrong output schema
        res_wrong = evaluate_tests(src_ok, [((4, 0), (4, 99))])
        self.assertFalse(res_wrong["passed"])
        self.assertEqual(res_wrong["num_passed"], 0)
        self.assertIsNone(res_wrong["error_type"])
        self.assertEqual(res_wrong["first_failure"]["actual"], (4, 5))

        # 4. Naive bubble sort collision caught by ReversibilityError!
        naive_bubble = """
        proc solve(arr, swaps, nswaps)
            if len(arr) >= 2 then
                local i = 0
                from i == 0
                loop
                    local j = 0
                    from j == 0
                    loop
                        if arr[j] > arr[j + 1] then
                            swap(arr[j], arr[j + 1])
                            swaps[nswaps] += j
                            nswaps += 1
                        fi nswaps > 0 and swaps[nswaps - 1] == j
                        j += 1
                    until j == len(arr) - 1 - i
                    delocal j = len(arr) - 1 - i
                    i += 1
                until i == len(arr) - 1
                delocal i = len(arr) - 1
            fi len(arr) >= 2
        end
        """
        res_naive = evaluate_tests(
            naive_bubble,
            [(([2, 1, 3], [0] * 9, 0), ([1, 2, 3], [0] * 9, 1))],
        )
        self.assertFalse(res_naive["passed"])
        self.assertEqual(res_naive["error_type"], "ReversibilityError")

        # 5. Round-trip verification catches backward failure & backward state mismatch
        with mock.patch(
            "languages.potetoreversible._run_program",
            side_effect=[(4, 5), ReversibilityError("synthetic backward failure")],
        ):
            res_rt_err = evaluate_tests(src_ok, [((4, 0), (4, 5))])
            self.assertFalse(res_rt_err["passed"])
            self.assertEqual(res_rt_err["error_type"], "ReversibilityRoundTripError")
            self.assertIn("Backward execution", res_rt_err["error_message"])

        with mock.patch(
            "languages.potetoreversible._run_program",
            side_effect=[(4, 5), (4, 999)],
        ):
            res_rt_mismatch = evaluate_tests(src_ok, [((4, 0), (4, 5))])
            self.assertFalse(res_rt_mismatch["passed"])
            self.assertEqual(res_rt_mismatch["error_type"], "ReversibilityRoundTripError")
            self.assertEqual(res_rt_mismatch["first_failure"]["actual"], (4, 999))

        with mock.patch(
            "languages.potetoreversible._run_program",
            side_effect=[(4, 5), (4, 999)],
        ):
            with self.assertRaises(ReversibilityRoundTripError):
                run_roundtrip(src_ok, "solve", (4, 0))

        # 6. Strict equal rejects bool/int confusion
        self.assertFalse(strict_equal((True,), (1,)))
        self.assertTrue(strict_equal(([1, 2], 3), ([1, 2], 3)))


class TestCandidateGBenchmarks(unittest.TestCase):
    """Verify all 6 Candidate G tasks (42/42 forward + backward) & independent Python oracles."""

    def test_metadata_and_task_counts(self) -> None:
        self.assertEqual(CANDIDATE_ID, "cand_g_reversible")
        self.assertEqual(LANGUAGE_NAME, "PotetoReversible")
        self.assertIn("ReversibilityError", POTETOREVERSIBLE_SPEC)
        self.assertEqual(len(TASKS), 6)
        self.assertEqual(
            [t.id for t in TASKS],
            [
                "rv01_fib_pair",
                "rv02_isqrt_rem",
                "rv03_prefix_sum_and_xor",
                "rv04_count_primes_bennett",
                "rv05_reversible_bubble_sort",
                "rv06_bennett_collatz_steps",
            ],
        )
        total_tests = 0
        for task in TASKS:
            self.assertEqual(len(task.public_tests), 2, task.id)
            self.assertEqual(len(task.hidden_tests), 5, task.id)
            self.assertEqual(len(task.all_tests), 7, task.id)
            self.assertIn(task.id, REFERENCE_SOLUTIONS)
            prompt = build_task_prompt(task)
            self.assertIn(task.id, prompt)
            self.assertIn(f"proc solve({', '.join(task.params)})", prompt)
            total_tests += len(task.all_tests)
        self.assertEqual(total_tests, 42)

    def test_all_reference_solutions_pass_42_of_42_forward_and_backward(self) -> None:
        total_passed = 0
        total_cases = 0
        for task in TASKS:
            result = evaluate_tests(task.reference_solution, task.all_tests, func_name="solve")
            self.assertTrue(
                result["passed"],
                f"Task {task.id} failed: {result}",
            )
            self.assertEqual(result["num_passed"], 7, task.id)
            self.assertEqual(result["num_total"], 7, task.id)
            total_passed += result["num_passed"]
            total_cases += result["num_total"]
        self.assertEqual(total_passed, 42)
        self.assertEqual(total_cases, 42)

    def test_independent_python_oracles_and_random_stress(self) -> None:
        rng = random.Random(20261210)
        by_id = {t.id: t for t in TASKS}

        # rv01: Fibonacci pair
        def oracle_fib(n: int) -> tuple[int, int, int]:
            a, b = 0, 1
            for _ in range(n):
                a, b = b, a + b
            return (n, a, b)

        for init, exp in by_id["rv01_fib_pair"].all_tests:
            self.assertEqual(exp, oracle_fib(init[0]))
        for n in (0, 3, 7, 15, 40):
            final, restored = run_roundtrip(REFERENCE_SOLUTIONS["rv01_fib_pair"], "solve", (n, 0, 0))
            self.assertEqual(final, oracle_fib(n))
            self.assertEqual(restored, (n, 0, 0))

        # rv02: Integer square root & remainder
        def oracle_isqrt(n: int) -> tuple[int, int, int]:
            r = math.isqrt(n)
            return (n, r, n - r * r)

        for init, exp in by_id["rv02_isqrt_rem"].all_tests:
            self.assertEqual(exp, oracle_isqrt(init[0]))
        for n in (0, 3, 4, 8, 9, 63, 64, 65, 50000):
            final, restored = run_roundtrip(REFERENCE_SOLUTIONS["rv02_isqrt_rem"], "solve", (n, 0, 0))
            self.assertEqual(final, oracle_isqrt(n))
            self.assertEqual(restored, (n, 0, 0))

        # rv03: Prefix sum & XOR
        def oracle_prefix_xor(arr: list[int]) -> tuple[list[int], int]:
            pref: list[int] = []
            s = 0
            x = 0
            for v in arr:
                s += v
                pref.append(s)
                x ^= s
            return (pref, x)

        for init, exp in by_id["rv03_prefix_sum_and_xor"].all_tests:
            self.assertEqual(exp, oracle_prefix_xor(init[0]))
        for _ in range(10):
            arr = [rng.randint(-50, 50) for _ in range(rng.randint(0, 12))]
            final, restored = run_roundtrip(
                REFERENCE_SOLUTIONS["rv03_prefix_sum_and_xor"], "solve", (arr, 0)
            )
            self.assertEqual(final, oracle_prefix_xor(arr))
            self.assertEqual(restored, (arr, 0))

        # rv04: Count primes <= n
        def oracle_primes(n: int) -> tuple[int, int]:
            cnt = 0
            for k in range(2, n + 1):
                if all(k % d != 0 for d in range(2, math.isqrt(k) + 1)):
                    cnt += 1
            return (n, cnt)

        for init, exp in by_id["rv04_count_primes_bennett"].all_tests:
            self.assertEqual(exp, oracle_primes(init[0]))
        for n in (3, 11, 17, 30, 73):
            final, restored = run_roundtrip(
                REFERENCE_SOLUTIONS["rv04_count_primes_bennett"], "solve", (n, 0)
            )
            self.assertEqual(final, oracle_primes(n))
            self.assertEqual(restored, (n, 0))

        # rv05: Reversible canonical bubble sort
        def oracle_bubble(arr: list[int]) -> tuple[list[int], list[int], int]:
            a = list(arr)
            m = len(a)
            sw = [0] * (m * m)
            nsw = 0
            for i in range(m - 1):
                for j in range(m - 1 - i):
                    if a[j] > a[j + 1]:
                        a[j], a[j + 1] = a[j + 1], a[j]
                        sw[nsw] = j
                        nsw += 1
            return (a, sw, nsw)

        for init, exp in by_id["rv05_reversible_bubble_sort"].all_tests:
            self.assertEqual(exp, oracle_bubble(init[0]))
        for m in range(0, 8):
            arr = rng.sample(range(-30, 31), m)
            init_state = (arr, [0] * (m * m), 0)
            final, restored = run_roundtrip(
                REFERENCE_SOLUTIONS["rv05_reversible_bubble_sort"], "solve", init_state
            )
            self.assertEqual(final, oracle_bubble(arr))
            self.assertEqual(restored, init_state)

        # rv06: Reversible Collatz stopping time & peak
        def oracle_collatz(n: int) -> tuple[int, int, int]:
            x = n
            steps = 0
            peak = n
            while x != 1:
                x = x // 2 if x % 2 == 0 else 3 * x + 1
                steps += 1
                if x > peak:
                    peak = x
            return (n, steps, peak)

        for init, exp in by_id["rv06_bennett_collatz_steps"].all_tests:
            self.assertEqual(exp, oracle_collatz(init[0]))
        for n in (3, 9, 15, 31, 97, 703):
            final, restored = run_roundtrip(
                REFERENCE_SOLUTIONS["rv06_bennett_collatz_steps"], "solve", (n, 0, 0)
            )
            self.assertEqual(final, oracle_collatz(n))
            self.assertEqual(restored, (n, 0, 0))


if __name__ == "__main__":
    unittest.main()
