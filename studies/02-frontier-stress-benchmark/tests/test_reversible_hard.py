"""Comprehensive unit tests for Candidate L (`PotetoReversible-Hard`).

Verifies:
- Metadata, exports, and exact 2 public + 5 hidden = 7 tests per task (42 total).
- All 6 reference solutions pass 42/42 forward AND backward round-trip `uncall` tests
  well under `max_steps=200_000`, `max_depth=100` (reporting max step count per task).
- Exact syntactic involution `invert_stmt(invert_stmt(s)) == s` on every reference solution.
- Independent Python oracles match every expected output + randomized round-trip stress tests.
- Naive O(exp) modular exponentiation fails the step budget on large `exp` (enforcing O(log exp)).
"""

from __future__ import annotations

from collections import deque
import copy
import math
import os
import random
import sys
import unittest
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from candidates.cand_l_reversible_hard import (
    CANDIDATE_ID,
    LANGUAGE_NAME,
    POTETOREVERSIBLE_SPEC,
    REFERENCE_SOLUTIONS,
    TASKS,
    build_task_prompt,
    get_task,
    verify_all,
)
from languages.potetoreversible import (
    _VM,
    _from_cell,
    _to_cell,
    evaluate_tests,
    invert_block,
    invert_stmt,
    parse,
    run_roundtrip,
    strict_equal,
)


def _measure_roundtrip_steps(
    source: str,
    init_args: tuple[Any, ...],
    *,
    max_steps: int = 200_000,
    max_depth: int = 100,
) -> tuple[tuple[Any, ...], tuple[Any, ...], int, int]:
    """Run forward + backward via `_VM` and return `(final, restored, fwd_steps, rev_steps)`."""
    program = parse(source)

    fwd_cells = [_to_cell(copy.deepcopy(a)) for a in init_args]
    vm_fwd = _VM(program=program, max_steps=max_steps, max_depth=max_depth)
    vm_fwd.call_proc("solve", fwd_cells, reverse=False)
    final_state = tuple(_from_cell(c) for c in fwd_cells)

    rev_cells = [_to_cell(copy.deepcopy(a)) for a in final_state]
    vm_rev = _VM(program=program, max_steps=max_steps, max_depth=max_depth)
    vm_rev.call_proc("solve", rev_cells, reverse=True)
    restored_state = tuple(_from_cell(c) for c in rev_cells)

    return final_state, restored_state, vm_fwd.steps, vm_rev.steps


# ---------------------------------------------------------------------------
# Independent Python Oracles
# ---------------------------------------------------------------------------


def oracle_ext_gcd(a: int, b: int) -> tuple[int, int, int, int, int]:
    r0, r1 = a, b
    s0, s1 = 1, 0
    t0, t1 = 0, 1
    while r1 != 0:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        s0, s1 = s1, s0 - q * s1
        t0, t1 = t1, t0 - q * t1
    assert r0 == math.gcd(a, b)
    assert s0 * a + t0 * b == r0
    return (a, b, r0, s0, t0)


def oracle_lehmer_insertion_sort(arr: list[int]) -> tuple[list[int], list[int]]:
    a = list(arr)
    m = len(a)
    shifts = [0] * m
    for i in range(1, m):
        j = i
        while j > 0 and a[j - 1] > a[j]:
            a[j - 1], a[j] = a[j], a[j - 1]
            j -= 1
            shifts[i] += 1
    assert a == sorted(arr)
    assert all(0 <= shifts[i] <= i for i in range(m))
    return (a, shifts)


def oracle_01_knapsack_bruteforce(
    weights: list[int], values: list[int], cap: int
) -> tuple[list[int], list[int], int, int]:
    n = len(weights)
    best = 0
    for mask in range(1 << n):
        tw = 0
        tv = 0
        for i in range(n):
            if (mask >> i) & 1:
                tw += weights[i]
                tv += values[i]
        if tw <= cap and tv > best:
            best = tv
    return (list(weights), list(values), cap, best)


def oracle_lis_bruteforce(arr: list[int]) -> tuple[list[int], int]:
    n = len(arr)
    best = 0
    for mask in range(1 << n):
        sub = [arr[i] for i in range(n) if (mask >> i) & 1]
        if all(sub[k] < sub[k + 1] for k in range(len(sub) - 1)):
            if len(sub) > best:
                best = len(sub)
    return (list(arr), best)


def oracle_modexp(base: int, exp: int, mod: int) -> tuple[int, int, int, int]:
    return (base, exp, mod, pow(base, exp, mod))


def oracle_bfs_dist(
    edges_u: list[int], edges_v: list[int], n: int, src: int, dst: int
) -> tuple[list[int], list[int], int, int, int, int]:
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in zip(edges_u, edges_v):
        adj[u].append(v)
        adj[v].append(u)
    dist = [-1] * n
    dist[src] = 0
    q: deque[int] = deque([src])
    while q:
        u = q.popleft()
        for w in adj[u]:
            if dist[w] == -1:
                dist[w] = dist[u] + 1
                q.append(w)
    return (list(edges_u), list(edges_v), n, src, dst, dist[dst])


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------


class TestCandidateLReversibleHard(unittest.TestCase):
    """Verify Candidate L (`PotetoReversible-Hard`) schema, 42/42 round-trips, and oracles."""

    def test_metadata_task_counts_and_involution(self) -> None:
        self.assertEqual(CANDIDATE_ID, "cand_l_reversible_hard")
        self.assertEqual(LANGUAGE_NAME, "PotetoReversible")
        self.assertIn("ReversibilityError", POTETOREVERSIBLE_SPEC)
        self.assertEqual(len(TASKS), 6)

        expected_ids = [
            "l01_ext_gcd_bezout",
            "l02_lehmer_insertion_sort",
            "l03_bennett_01_knapsack",
            "l04_bennett_lis",
            "l05_reversible_modexp",
            "l06_bennett_bfs_dist",
        ]
        self.assertEqual([t.id for t in TASKS], expected_ids)

        expected_params = {
            "l01_ext_gcd_bezout": ("a", "b", "g", "x", "y"),
            "l02_lehmer_insertion_sort": ("arr", "shifts"),
            "l03_bennett_01_knapsack": ("weights", "values", "cap", "ans"),
            "l04_bennett_lis": ("arr", "ans"),
            "l05_reversible_modexp": ("base", "exp", "mod", "ans"),
            "l06_bennett_bfs_dist": ("edges_u", "edges_v", "n", "src", "dst", "dist"),
        }

        total_tests = 0
        for task in TASKS:
            self.assertEqual(task.params, expected_params[task.id], task.id)
            self.assertEqual(len(task.public_tests), 2, task.id)
            self.assertEqual(len(task.hidden_tests), 5, task.id)
            self.assertEqual(len(task.all_tests), 7, task.id)
            self.assertIn(task.id, REFERENCE_SOLUTIONS)
            self.assertIs(get_task(task.id), task)

            prompt = build_task_prompt(task)
            self.assertIn(task.id, prompt)
            self.assertIn(f"proc solve({', '.join(task.params)})", prompt)
            total_tests += len(task.all_tests)

            # Verify exact syntactic involution on all procedures in reference solution
            prog = parse(task.reference_solution)
            self.assertIn("solve", prog.procs)
            for proc in prog.procs.values():
                self.assertEqual(invert_block(proc.inv_body), proc.body)
                for stmt in proc.body:
                    self.assertEqual(invert_stmt(invert_stmt(stmt)), stmt)

        self.assertEqual(total_tests, 42)
        with self.assertRaises(KeyError):
            get_task("nonexistent_task")

    def test_all_reference_solutions_pass_42_of_42_and_report_steps(self) -> None:
        report = verify_all(max_steps=200_000, max_depth=100)
        self.assertEqual(len(report), 6)

        total_passed = 0
        total_cases = 0
        print("\n[Candidate L — Max Step Counts per Task (budget: 200,000)]")
        for task in TASKS:
            res = report[task.id]
            self.assertTrue(res["passed"], f"Task {task.id} failed verify_all: {res}")
            self.assertEqual(res["num_passed"], 7, task.id)
            self.assertEqual(res["num_total"], 7, task.id)
            total_passed += res["num_passed"]
            total_cases += res["num_total"]

            max_fwd = 0
            max_rev = 0
            for init_args, expected_final in task.all_tests:
                final_state, restored_state, fwd_steps, rev_steps = _measure_roundtrip_steps(
                    task.reference_solution,
                    init_args,
                    max_steps=200_000,
                    max_depth=100,
                )
                self.assertTrue(
                    strict_equal(final_state, expected_final),
                    f"{task.id}: expected {expected_final!r}, got {final_state!r}",
                )
                self.assertTrue(
                    strict_equal(restored_state, init_args),
                    f"{task.id}: uncall restored {restored_state!r}, expected {init_args!r}",
                )
                max_fwd = max(max_fwd, fwd_steps)
                max_rev = max(max_rev, rev_steps)

            # Confirm comfortably under 200,000 step budget (well under 50,000!)
            self.assertLess(max_fwd, 50_000, f"{task.id} forward steps too high: {max_fwd}")
            self.assertLess(max_rev, 50_000, f"{task.id} backward steps too high: {max_rev}")
            print(
                f"  {task.id:28s} | 7/7 OK | max_fwd={max_fwd:6d} steps | max_rev={max_rev:6d} steps"
            )

        self.assertEqual(total_passed, 42)
        self.assertEqual(total_cases, 42)

    def test_independent_oracles_match_all_42_test_cases(self) -> None:
        # l01
        for init, exp in get_task("l01_ext_gcd_bezout").all_tests:
            a, b, g, x, y = init
            self.assertTrue(1 <= a <= 1_000_000 and 1 <= b <= 1_000_000)
            self.assertEqual((g, x, y), (0, 0, 0))
            self.assertEqual(exp, oracle_ext_gcd(a, b))

        # l02
        for init, exp in get_task("l02_lehmer_insertion_sort").all_tests:
            arr, shifts = init
            self.assertEqual(len(shifts), len(arr))
            self.assertEqual(shifts, [0] * len(arr))
            self.assertEqual(len(set(arr)), len(arr))
            self.assertEqual(exp, oracle_lehmer_insertion_sort(arr))

        # l03
        for init, exp in get_task("l03_bennett_01_knapsack").all_tests:
            w, v, cap, ans = init
            self.assertEqual(ans, 0)
            self.assertEqual(len(w), len(v))
            self.assertTrue(1 <= len(w) <= 7)
            self.assertTrue(0 <= cap <= 20)
            self.assertEqual(exp, oracle_01_knapsack_bruteforce(w, v, cap))

        # l04
        for init, exp in get_task("l04_bennett_lis").all_tests:
            arr, ans = init
            self.assertEqual(ans, 0)
            self.assertTrue(0 <= len(arr) <= 10)
            self.assertEqual(exp, oracle_lis_bruteforce(arr))

        # l05
        for init, exp in get_task("l05_reversible_modexp").all_tests:
            base, exp_n, mod, ans = init
            self.assertEqual(ans, 0)
            self.assertTrue(0 <= base <= 1_000_000_000)
            self.assertTrue(0 <= exp_n <= 1_000_000_000)
            self.assertTrue(2 <= mod <= 10_000)
            self.assertEqual(exp, oracle_modexp(base, exp_n, mod))

        # l06
        for init, exp in get_task("l06_bennett_bfs_dist").all_tests:
            eu, ev, n, src, dst, dist = init
            self.assertEqual(dist, 0)
            self.assertEqual(len(eu), len(ev))
            self.assertTrue(1 <= n <= 10)
            self.assertTrue(0 <= src < n and 0 <= dst < n)
            self.assertEqual(exp, oracle_bfs_dist(eu, ev, n, src, dst))

    def test_randomized_roundtrip_stress_all_6_tasks(self) -> None:
        rng = random.Random(20261210)

        # l01: 30 random pairs including edge cases & Fibonacci pairs
        l01_src = REFERENCE_SOLUTIONS["l01_ext_gcd_bezout"]
        l01_pairs = [(1, 2), (2, 1), (17, 17), (144, 89), (121393, 75025)]
        for _ in range(25):
            l01_pairs.append((rng.randint(1, 50_000), rng.randint(1, 50_000)))
        for a, b in l01_pairs:
            init = (a, b, 0, 0, 0)
            final, restored = run_roundtrip(l01_src, "solve", init)
            self.assertEqual(final, oracle_ext_gcd(a, b))
            self.assertEqual(restored, init)

        # l02: 30 random distinct arrays of lengths 1..8
        l02_src = REFERENCE_SOLUTIONS["l02_lehmer_insertion_sort"]
        for _ in range(30):
            m = rng.randint(1, 8)
            arr = rng.sample(range(-100, 101), m)
            init = (arr, [0] * m)
            final, restored = run_roundtrip(l02_src, "solve", init)
            self.assertEqual(final, oracle_lehmer_insertion_sort(arr))
            self.assertEqual(restored, init)

        # l03: 25 random 0/1 Knapsack instances (1 <= n <= 7, 0 <= cap <= 20)
        l03_src = REFERENCE_SOLUTIONS["l03_bennett_01_knapsack"]
        for _ in range(25):
            n = rng.randint(1, 7)
            w = [rng.randint(1, 12) for _ in range(n)]
            v = [rng.randint(1, 50) for _ in range(n)]
            cap = rng.randint(0, 20)
            init = (w, v, cap, 0)
            final, restored = run_roundtrip(l03_src, "solve", init)
            self.assertEqual(final, oracle_01_knapsack_bruteforce(w, v, cap))
            self.assertEqual(restored, init)

        # l04: 25 random arrays (0 <= len <= 10, signed ints with duplicates)
        l04_src = REFERENCE_SOLUTIONS["l04_bennett_lis"]
        for _ in range(25):
            n = rng.randint(0, 10)
            arr = [rng.randint(-6, 6) for _ in range(n)]
            init = (arr, 0)
            final, restored = run_roundtrip(l04_src, "solve", init)
            self.assertEqual(final, oracle_lis_bruteforce(arr))
            self.assertEqual(restored, init)

        # l05: 30 random modular exponentiation cases up to exp <= 10^9, mod <= 10000
        l05_src = REFERENCE_SOLUTIONS["l05_reversible_modexp"]
        l05_cases = [
            (0, 0, 2),
            (1, 0, 2),
            (5, 1, 2),
            (999999, 1000000000, 10000),
            (13, 536870912, 9973),  # power of two exp = 2^29
            (13, 536870911, 9973),  # all-ones exp = 2^29 - 1
        ]
        for _ in range(24):
            l05_cases.append(
                (rng.randint(0, 100_000), rng.randint(0, 1_000_000_000), rng.randint(2, 10_000))
            )
        for base, exp_n, mod in l05_cases:
            init = (base, exp_n, mod, 0)
            final, restored = run_roundtrip(l05_src, "solve", init)
            self.assertEqual(final, oracle_modexp(base, exp_n, mod))
            self.assertEqual(restored, init)

        # l06: 30 random undirected graphs (1 <= n <= 10, including disconnected, self-loops, parallel edges)
        l06_src = REFERENCE_SOLUTIONS["l06_bennett_bfs_dist"]
        for _ in range(30):
            n = rng.randint(1, 10)
            num_edges = rng.randint(0, n * 2)
            eu = [rng.randint(0, n - 1) for _ in range(num_edges)]
            ev = [rng.randint(0, n - 1) for _ in range(num_edges)]
            src = rng.randint(0, n - 1)
            dst = rng.randint(0, n - 1)
            init = (eu, ev, n, src, dst, 0)
            final, restored = run_roundtrip(l06_src, "solve", init)
            self.assertEqual(final, oracle_bfs_dist(eu, ev, n, src, dst))
            self.assertEqual(restored, init)

    def test_l05_enforces_log_exp_against_naive_linear_loop(self) -> None:
        """Verify that a naive O(exp) solution fails the 200k-step budget on l05 hidden tests."""
        naive_linear_modexp = """
proc mul_step(base, exp, mod, hist, i)
    hist[0] += 1
    from i == 0
    loop
        hist[i + 1] += (hist[i] * (base % mod)) % mod
        i += 1
    until i == exp
end

proc solve(base, exp, mod, ans)
    local hist[exp + 1]
    local i = 0
        call mul_step(base, exp, mod, hist, i)
        ans += hist[exp]
        uncall mul_step(base, exp, mod, hist, i)
    delocal i = 0
    delocal hist[exp + 1]
end
"""
        task = get_task("l05_reversible_modexp")
        res = evaluate_tests(naive_linear_modexp, task.all_tests, func_name="solve")
        self.assertFalse(res["passed"])
        self.assertIn(
            res["error_type"],
            ("PotetoReversibleStepLimitError", "PotetoReversibleBoundsError"),
        )


if __name__ == "__main__":
    unittest.main()
