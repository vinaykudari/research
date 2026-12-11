"""Candidate L (`PotetoReversible-Hard`): Hard Bijective & Bennett-Uncomputation Benchmark.

6 escalating hard tasks (`l01`..`l06`) in `PotetoReversible` reusing the verified
interpreter in `languages/potetoreversible.py`. Every reference solution is a
strictly bijective / zero-garbage Bennett-uncomputed algorithm that must pass BOTH
forward execution (`call solve(...)`) AND automatic backward round-trip inversion
(`uncall solve(...)`) well within the `max_steps=200_000`, `max_depth=100` budget.
"""

from __future__ import annotations

from typing import Any

from candidates.cand_g_reversible import (
    LANGUAGE_NAME,
    LANGUAGE_SPEC,
    POTETOREVERSIBLE_SPEC,
    Task,
    build_task_prompt,
    format_public_tests,
)
from languages import potetoreversible as pr

CANDIDATE_ID = "cand_l_reversible_hard"

TASKS: list[Task] = [
    Task(
        id="l01_ext_gcd_bezout",
        title="Reversible Extended Euclidean Algorithm (Canonical Bézout)",
        params=("a", "b", "g", "x", "y"),
        description=(
            "Write `proc solve(a, b, g, x, y)`. Given positive integers `1 <= a, b <= 10^6` "
            "(at most 30 Euclidean division steps) and zeros `g = 0, x = 0, y = 0`, leave "
            "`a` and `b` unchanged and set `g = gcd(a, b)` "
            "and `(x, y)` to the exact **canonical Extended Euclidean Algorithm Bézout coefficients** "
            "defined by standard Euclidean division:\n"
            "```python\n"
            "r0, r1 = a, b\n"
            "s0, s1 = 1, 0\n"
            "t0, t1 = 0, 1\n"
            "while r1 != 0:\n"
            "    q = r0 // r1\n"
            "    r0, r1 = r1, r0 - q * r1\n"
            "    s0, s1 = s1, s0 - q * s1\n"
            "    t0, t1 = t1, t0 - q * t1\n"
            "return (r0, s0, t0)  # (g, x, y), satisfying x * a + y * b == g\n"
            "```\n"
            "Leave ZERO garbage: every local must uncompute cleanly and `uncall solve` must "
            "restore `(a, b, 0, 0, 0)`."
        ),
        public_tests=(
            ((30, 18, 0, 0, 0), (30, 18, 6, -1, 2)),
            ((7, 19, 0, 0, 0), (7, 19, 1, -8, 3)),
        ),
        hidden_tests=(
            ((1, 1, 0, 0, 0), (1, 1, 1, 0, 1)),
            ((1, 100, 0, 0, 0), (1, 100, 1, 1, 0)),
            ((42, 42, 0, 0, 0), (42, 42, 42, 0, 1)),
            ((1071, 462, 0, 0, 0), (1071, 462, 21, -3, 7)),
            ((832040, 514229, 0, 0, 0), (832040, 514229, 1, 196418, -317811)),
        ),
        reference_solution="""
proc solve(a, b, g, x, y)
    if b == 0 then
        g += a
        x += 1
    else
        local q = a / b
            a -= q * b
            swap(a, b)
            call solve(a, b, g, x, y)
            x -= q * y
            swap(x, y)
            swap(a, b)
            a += q * b
        delocal q = a / b
    fi b == 0
end
""".strip(),
    ),
    Task(
        id="l02_lehmer_insertion_sort",
        title="Reversible Insertion Sort with O(m) Lehmer Shift Code",
        params=("arr", "shifts"),
        description=(
            "Write `proc solve(arr, shifts)`. Given an integer array `arr` of length `m` "
            "(`1 <= m <= 8`) containing **distinct** integers and a zero-initialized witness "
            "array `shifts` of length `m` (note: `O(m)` Lehmer code space ONLY), sort `arr` "
            "in place in ascending order using standard insertion sort:\n"
            "- For each index `i` from `0` to `m - 1` (`shifts[0] = 0`), start with `j = i`.\n"
            "- While `j > 0` and `arr[j - 1] > arr[j]`, swap `arr[j - 1]` and `arr[j]`, "
            "decrement `j` by `1`, and increment `shifts[i]` by `1`.\n"
            "Thus `shifts[i]` (`0 <= shifts[i] <= i`) records the exact number of positions "
            "element `i` shifted left. Executing `uncall solve` must reconstruct the exact "
            "original unsorted `arr` and reset `shifts` to all zeros."
        ),
        public_tests=(
            (([4, 2, 5, 1], [0, 0, 0, 0]), ([1, 2, 4, 5], [0, 1, 0, 3])),
            (([3, 1, 2], [0, 0, 0]), ([1, 2, 3], [0, 1, 1])),
        ),
        hidden_tests=(
            (([42], [0]), ([42], [0])),
            (([1, 2, 3, 4, 5], [0, 0, 0, 0, 0]), ([1, 2, 3, 4, 5], [0, 0, 0, 0, 0])),
            (
                ([6, 5, 4, 3, 2, 1], [0, 0, 0, 0, 0, 0]),
                ([1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5]),
            ),
            (
                ([-5, 10, -12, 0, 7, -1, 3], [0, 0, 0, 0, 0, 0, 0]),
                ([-12, -5, -1, 0, 3, 7, 10], [0, 0, 2, 1, 1, 3, 2]),
            ),
            (
                ([80, -30, 50, 20, -90, 100, 10, -10], [0, 0, 0, 0, 0, 0, 0, 0]),
                ([-90, -30, -10, 10, 20, 50, 80, 100], [0, 1, 1, 2, 4, 0, 4, 5]),
            ),
        ),
        reference_solution="""
proc solve(arr, shifts)
    if len(arr) > 1 then
        local i = 1
        from i == 1
        loop
            local j = i
            from j == i
            loop
                swap(arr[j - 1], arr[j])
                j -= 1
                shifts[i] += 1
            until j == 0 or arr[j - 1] < arr[j]
            delocal j = i - shifts[i]
            i += 1
        until i == len(arr)
        delocal i = len(arr)
    fi len(arr) > 1
end
""".strip(),
    ),
    Task(
        id="l03_bennett_01_knapsack",
        title="Zero-Garbage Reversible 0/1 Knapsack DP (Bennett Uncomputation)",
        params=("weights", "values", "cap", "ans"),
        description=(
            "Write `proc solve(weights, values, cap, ans)`. Given equal-length arrays "
            "`weights` and `values` (`1 <= len(weights) <= 7`, all elements strictly positive "
            "integers), integer capacity `cap` (`0 <= cap <= 20`), and `ans = 0`, leave "
            "`weights`, `values`, and `cap` unchanged and add the optimal 0/1 Knapsack value "
            "(maximum sum of chosen `values[i]` with sum of chosen `weights[i] <= cap`, each "
            "item chosen at most once) into `ans`.\n"
            "Implement this via strictly reversible dynamic programming with full Bennett "
            "uncomputation so ALL temporary DP tables/locals are uncomputed to zero garbage "
            "and `uncall solve` restores the exact initial state."
        ),
        public_tests=(
            (([2, 3, 4], [3, 4, 5], 5, 0), ([2, 3, 4], [3, 4, 5], 5, 7)),
            (([4, 5, 1], [1, 2, 3], 4, 0), ([4, 5, 1], [1, 2, 3], 4, 3)),
        ),
        hidden_tests=(
            (([5, 3], [10, 20], 0, 0), ([5, 3], [10, 20], 0, 0)),
            (([6, 7, 8], [100, 200, 300], 5, 0), ([6, 7, 8], [100, 200, 300], 5, 0)),
            (([3], [17], 3, 0), ([3], [17], 3, 17)),
            (
                ([6, 5, 5, 7, 4], [13, 10, 10, 12, 6], 10, 0),
                ([6, 5, 5, 7, 4], [13, 10, 10, 12, 6], 10, 20),
            ),
            (
                ([3, 4, 2, 6, 5, 7, 4], [8, 11, 5, 17, 13, 20, 10], 20, 0),
                ([3, 4, 2, 6, 5, 7, 4], [8, 11, 5, 17, 13, 20, 10], 20, 56),
            ),
        ),
        reference_solution="""
proc fill_knapsack(weights, values, cap, dp)
    local n = len(weights)
    local stride = cap + 1
    local i = 1
    from i == 1
    loop
        local w = weights[i - 1]
        local v = values[i - 1]
        local c = 0
        from c == 0
        loop
            local skip_v = dp[(i - 1) * stride + c]
            if c >= w then
                local take_v = dp[(i - 1) * stride + c - w] + v
                if take_v > skip_v then
                    dp[i * stride + c] += take_v
                else
                    dp[i * stride + c] += skip_v
                fi take_v > skip_v
                delocal take_v = dp[(i - 1) * stride + c - w] + v
            else
                dp[i * stride + c] += skip_v
            fi c >= w
            delocal skip_v = dp[(i - 1) * stride + c]
            c += 1
        until c == stride
        delocal c = stride
        delocal v = values[i - 1]
        delocal w = weights[i - 1]
        i += 1
    until i == n + 1
    delocal i = n + 1
    delocal stride = cap + 1
    delocal n = len(weights)
end

proc solve(weights, values, cap, ans)
    local sz = (len(weights) + 1) * (cap + 1)
    local dp[sz]
        call fill_knapsack(weights, values, cap, dp)
        ans += dp[sz - 1]
        uncall fill_knapsack(weights, values, cap, dp)
    delocal dp[sz]
    delocal sz = (len(weights) + 1) * (cap + 1)
end
""".strip(),
    ),
    Task(
        id="l04_bennett_lis",
        title="Zero-Garbage Reversible Longest Increasing Subsequence (Bennett DP)",
        params=("arr", "ans"),
        description=(
            "Write `proc solve(arr, ans)`. Given an integer array `arr` (`0 <= len(arr) <= 10`, "
            "arbitrary signed integers, duplicates allowed) and `ans = 0`, leave `arr` unchanged "
            "and add the length of the Longest **Strictly** Increasing Subsequence of `arr` "
            "(`0` if `arr` is empty) into `ans`.\n"
            "Implement this via strictly reversible `O(N^2)` dynamic programming with full "
            "Bennett uncomputation so all scratch arrays and locals return to zero before "
            "`delocal` and `uncall solve` restores `(arr, 0)`."
        ),
        public_tests=(
            (([10, 9, 2, 5, 3, 7, 101, 18], 0), ([10, 9, 2, 5, 3, 7, 101, 18], 4)),
            (([3, 1, 2, 2, 4], 0), ([3, 1, 2, 2, 4], 3)),
        ),
        hidden_tests=(
            (([], 0), ([], 0)),
            (([-42], 0), ([-42], 1)),
            (([5, 5, 5, 5, 5], 0), ([5, 5, 5, 5, 5], 1)),
            (([9, 7, 4, 1, -2, -8], 0), ([9, 7, 4, 1, -2, -8], 1)),
            (
                ([-10, 4, -5, -1, 0, -2, 3, 2, 8, 7], 0),
                ([-10, 4, -5, -1, 0, -2, 3, 2, 8, 7], 6),
            ),
        ),
        reference_solution="""
proc compute_lis(arr, dp, diff, best, best_diff)
    local n = len(arr)
    local i = 0
    from i == 0
    loop
        dp[i] += 1
        local j = 0
        from j == 0
        loop
            if arr[j] < arr[i] and dp[j] + 1 > dp[i] then
                diff[i * n + j] += dp[j] + 1 - dp[i]
                dp[i] += diff[i * n + j]
            fi diff[i * n + j] > 0
            j += 1
        until j == i
        delocal j = i

        if dp[i] > best then
            best_diff[i] += dp[i] - best
            best += best_diff[i]
        fi best_diff[i] > 0

        i += 1
    until i == n
    delocal i = n
    delocal n = len(arr)
end

proc solve(arr, ans)
    local n = len(arr)
    local dp[n]
    local diff[n * n]
    local best = 0
    local best_diff[n]
        call compute_lis(arr, dp, diff, best, best_diff)
        ans += best
        uncall compute_lis(arr, dp, diff, best, best_diff)
    delocal best_diff[n]
    delocal best = 0
    delocal diff[n * n]
    delocal dp[n]
    delocal n = len(arr)
end
""".strip(),
    ),
    Task(
        id="l05_reversible_modexp",
        title="Reversible O(log exp) Binary Modular Exponentiation (Bennett)",
        params=("base", "exp", "mod", "ans"),
        description=(
            "Write `proc solve(base, exp, mod, ans)`. Given integers `0 <= base <= 10^9`, "
            "`0 <= exp <= 10^9` (at most 30 binary bits), `2 <= mod <= 10000`, and `ans = 0`, "
            "leave `(base, exp, mod)` unchanged and add `(base ** exp) % mod` into `ans` "
            "(with standard `0 ** 0 == 1`, so `exp == 0` always adds `1 % mod == 1`, matching "
            "Python's `pow(base, exp, mod)`).\n"
            "You MUST use strictly reversible **`O(log exp)` binary exponentiation** "
            "(repeated squaring and multiplying modulo `mod`) with full Bennett uncomputation "
            "(ZERO garbage) — an `O(exp)` loop will exceed the 200,000-step execution budget "
            "on large `exp`! `uncall solve` must restore `(base, exp, mod, 0)`."
        ),
        public_tests=(
            ((2, 10, 1000, 0), (2, 10, 1000, 24)),
            ((7, 0, 13, 0), (7, 0, 13, 1)),
        ),
        hidden_tests=(
            ((0, 0, 5, 0), (0, 0, 5, 1)),
            ((0, 17, 11, 0), (0, 17, 11, 0)),
            ((3, 13, 17, 0), (3, 13, 17, 12)),
            ((12345, 1000, 9973, 0), (12345, 1000, 9973, 650)),
            ((7, 987654321, 9973, 0), (7, 987654321, 9973, 5592)),
        ),
        reference_solution="""
proc run_modexp(base, exp, mod, k, cur_arr, res_arr)
    cur_arr[0] += base % mod
    res_arr[0] += 1
    from k == 0
    loop
        if (exp >> k) & 1 == 1 then
            res_arr[k + 1] += (res_arr[k] * cur_arr[k]) % mod
        else
            res_arr[k + 1] += res_arr[k]
        fi (exp >> k) & 1 == 1
        cur_arr[k + 1] += (cur_arr[k] * cur_arr[k]) % mod
        k += 1
    until (exp >> k) == 0
end

proc solve(base, exp, mod, ans)
    local k = 0
    local cur_arr[64]
    local res_arr[64]
        call run_modexp(base, exp, mod, k, cur_arr, res_arr)
        ans += res_arr[k]
        uncall run_modexp(base, exp, mod, k, cur_arr, res_arr)
    delocal res_arr[64]
    delocal cur_arr[64]
    delocal k = 0
end
""".strip(),
    ),
    Task(
        id="l06_bennett_bfs_dist",
        title="Zero-Garbage Reversible Undirected BFS Shortest Distance (Bennett)",
        params=("edges_u", "edges_v", "n", "src", "dst", "dist"),
        description=(
            "Write `proc solve(edges_u, edges_v, n, src, dst, dist)`. Given an undirected "
            "graph on `n` vertices labeled `0 .. n - 1` (`1 <= n <= 10`), equal-length edge "
            "endpoint arrays `edges_u` and `edges_v` (length `E >= 0`, each `e` denoting an "
            "undirected edge between `edges_u[e]` and `edges_v[e]`), start vertex `src`, "
            "target vertex `dst` (`0 <= src, dst < n`), and `dist = 0`, leave "
            "`(edges_u, edges_v, n, src, dst)` unchanged and set `dist` to the shortest-path "
            "edge distance from `src` to `dst` (`0` if `src == dst`, `-1` if `dst` is "
            "unreachable from `src`).\n"
            "Implement strictly reversible BFS with full Bennett uncomputation so every local "
            "queue/visited/distance/witness array returns to all zeros before `delocal` and "
            "`uncall solve` restores the exact initial state."
        ),
        public_tests=(
            (
                ([0, 1, 2, 0, 3], [1, 2, 4, 3, 4], 5, 0, 4, 0),
                ([0, 1, 2, 0, 3], [1, 2, 4, 3, 4], 5, 0, 4, 2),
            ),
            (
                ([0, 2], [1, 3], 4, 0, 3, 0),
                ([0, 2], [1, 3], 4, 0, 3, -1),
            ),
        ),
        hidden_tests=(
            (([], [], 1, 0, 0, 0), ([], [], 1, 0, 0, 0)),
            (([0, 1, 2], [1, 2, 3], 5, 2, 2, 0), ([0, 1, 2], [1, 2, 3], 5, 2, 2, 0)),
            (([], [], 6, 1, 4, 0), ([], [], 6, 1, 4, -1)),
            (
                (
                    [7, 6, 5, 0, 1, 2, 3, 4, 5, 2],
                    [6, 5, 0, 1, 2, 3, 4, 7, 3, 6],
                    8,
                    0,
                    4,
                    0,
                ),
                (
                    [7, 6, 5, 0, 1, 2, 3, 4, 5, 2],
                    [6, 5, 0, 1, 2, 3, 4, 7, 3, 6],
                    8,
                    0,
                    4,
                    3,
                ),
            ),
            (
                (
                    [2, 0, 3, 5, 5, 1, 6, 7, 7, 4, 8, 9],
                    [0, 3, 2, 2, 6, 5, 1, 1, 8, 7, 4, 4],
                    10,
                    0,
                    9,
                    0,
                ),
                (
                    [2, 0, 3, 5, 5, 1, 6, 7, 7, 4, 8, 9],
                    [0, 3, 2, 2, 6, 5, 1, 1, 8, 7, 4, 4],
                    10,
                    0,
                    9,
                    6,
                ),
            ),
        ),
        reference_solution="""
proc bfs_forward(edges_u, edges_v, n, src, visited, d, q, enq_u, enq_v, head, tail)
    local m = len(edges_u)
    visited[src] += 1
    q[0] += src
    tail += 1

    from head == 0
    loop
        local u = q[head]
        local e = 0
        from e == 0
        loop
            if edges_u[e] == u then
                local w = edges_v[e]
                if visited[w] == 0 then
                    visited[w] += 1
                    d[w] += d[u] + 1
                    q[tail] += w
                    tail += 1
                    enq_u[head * m + e] += 1
                fi enq_u[head * m + e] == 1
                delocal w = edges_v[e]
            fi edges_u[e] == u

            if edges_v[e] == u then
                local w = edges_u[e]
                if visited[w] == 0 then
                    visited[w] += 1
                    d[w] += d[u] + 1
                    q[tail] += w
                    tail += 1
                    enq_v[head * m + e] += 1
                fi enq_v[head * m + e] == 1
                delocal w = edges_u[e]
            fi edges_v[e] == u

            e += 1
        until e == m
        delocal e = m
        delocal u = q[head]
        head += 1
    until head == tail
    delocal m = len(edges_u)
end

proc solve(edges_u, edges_v, n, src, dst, dist)
    local visited[n]
    local d[n]
    local q[n]
    local enq_u[n * len(edges_u)]
    local enq_v[n * len(edges_u)]
    local head = 0
    local tail = 0
        call bfs_forward(edges_u, edges_v, n, src, visited, d, q, enq_u, enq_v, head, tail)
        if visited[dst] == 1 then
            dist += d[dst]
        else
            dist -= 1
        fi visited[dst] == 1
        uncall bfs_forward(edges_u, edges_v, n, src, visited, d, q, enq_u, enq_v, head, tail)
    delocal tail = 0
    delocal head = 0
    delocal enq_v[n * len(edges_u)]
    delocal enq_u[n * len(edges_u)]
    delocal q[n]
    delocal d[n]
    delocal visited[n]
end
""".strip(),
    ),
]

REFERENCE_SOLUTIONS: dict[str, str] = {t.id: t.reference_solution for t in TASKS}


def get_task(task_id: str) -> Task:
    """Return a Task by its unique ID."""
    for task in TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown task id: {task_id!r}")


def verify_all(
    max_steps: int = 200_000,
    max_depth: int = 100,
) -> dict[str, dict[str, Any]]:
    """Evaluate every Candidate L reference solution against all 7 forward + backward tests."""
    report: dict[str, dict[str, Any]] = {}
    for task in TASKS:
        report[task.id] = pr.evaluate_tests(
            task.reference_solution,
            task.all_tests,
            func_name="solve",
            max_steps=max_steps,
            max_depth=max_depth,
        )
    return report


__all__ = [
    "CANDIDATE_ID",
    "LANGUAGE_NAME",
    "POTETOREVERSIBLE_SPEC",
    "LANGUAGE_SPEC",
    "Task",
    "TASKS",
    "REFERENCE_SOLUTIONS",
    "format_public_tests",
    "build_task_prompt",
    "get_task",
    "verify_all",
]
