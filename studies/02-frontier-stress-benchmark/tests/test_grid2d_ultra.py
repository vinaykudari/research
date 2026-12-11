"""Comprehensive unit tests for Candidate P (PotetoGrid2D-Ultra)."""

from __future__ import annotations

import heapq
import os
import random
import sys
import unittest
from collections import deque
from functools import lru_cache

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from candidates import cand_p_grid2d_ultra as cp
from candidates.cand_f_grid2d import POTETOGRID_SPEC as F_SPEC, GridSynthTask
from languages import potetogrid as pg

ULTRA_STEP_CAP = 150_000


# ---------------------------------------------------------------------------
# Independent Python Reference Oracles
# ---------------------------------------------------------------------------


def oracle_gu01_dijkstra_weighted(inp: list[int]) -> list[int]:
    """Independent Dijkstra (min-heap) oracle for directed weighted shortest path."""
    V, src, dst, E = inp[0], inp[1], inp[2], inp[3]
    assert len(inp) == 4 + 3 * E
    adj: list[list[tuple[int, int]]] = [[] for _ in range(V)]
    for i in range(E):
        u, v, w = inp[4 + 3 * i], inp[5 + 3 * i], inp[6 + 3 * i]
        adj[u].append((v, w))
    dist: list[int | None] = [None] * V
    dist[src] = 0
    pq: list[tuple[int, int]] = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if dist[u] is not None and d > dist[u]:
            continue
        for nb, w in adj[u]:
            nd = d + w
            if dist[nb] is None or nd < dist[nb]:
                dist[nb] = nd
                heapq.heappush(pq, (nd, nb))
    ans = dist[dst]
    return [-1 if ans is None else ans]


def oracle_gu02_toposort_lex_min(inp: list[int]) -> list[int]:
    """Independent min-heap Kahn oracle for lexicographically smallest toposort."""
    V, E = inp[0], inp[1]
    assert len(inp) == 2 + 2 * E
    adj: list[list[int]] = [[] for _ in range(V)]
    indeg = [0] * V
    for i in range(E):
        u, v = inp[2 + 2 * i], inp[3 + 2 * i]
        adj[u].append(v)
        indeg[v] += 1
    pq = [v for v in range(V) if indeg[v] == 0]
    heapq.heapify(pq)
    order: list[int] = []
    while pq:
        u = heapq.heappop(pq)
        order.append(u)
        for nb in adj[u]:
            indeg[nb] -= 1
            if indeg[nb] == 0:
                heapq.heappush(pq, nb)
    return order if len(order) == V else [-1]


def oracle_gu03_infix_expr_eval(tokens: list[int]) -> list[int]:
    """Independent recursive-descent parser oracle for tokenized infix expressions."""
    pos = 0

    def parse_expr() -> int:
        nonlocal pos
        val = parse_term()
        while pos < len(tokens) and tokens[pos] in (1, 2):
            op = tokens[pos]
            pos += 1
            rhs = parse_term()
            val = val + rhs if op == 1 else val - rhs
        return val

    def parse_term() -> int:
        nonlocal pos
        val = parse_factor()
        while pos < len(tokens) and tokens[pos] == 3:
            pos += 1
            rhs = parse_factor()
            val = val * rhs
        return val

    def parse_factor() -> int:
        nonlocal pos
        tok = tokens[pos]
        if tok == 0:
            pos += 2
            return tokens[pos - 1]
        if tok == 4:
            pos += 1
            val = parse_expr()
            assert tokens[pos] == 5, f"Expected ')' at index {pos}"
            pos += 1
            return val
        raise ValueError(f"Unexpected token {tok} at index {pos}")

    res = parse_expr()
    assert pos == len(tokens), f"Unconsumed tokens at index {pos}"
    return [res]


def oracle_gu04_edit_distance_dp(inp: list[int]) -> list[int]:
    """Independent top-down memoized Levenshtein edit distance oracle."""
    n = inp[0]
    a = tuple(inp[1 : 1 + n])
    m = inp[1 + n]
    b = tuple(inp[2 + n : 2 + n + m])
    assert len(inp) == 2 + n + m

    @lru_cache(maxsize=None)
    def solve(i: int, j: int) -> int:
        if i == 0:
            return j
        if j == 0:
            return i
        sub = 0 if a[i - 1] == b[j - 1] else 1
        return min(
            solve(i - 1, j) + 1,
            solve(i, j - 1) + 1,
            solve(i - 1, j - 1) + sub,
        )

    return [solve(n, m)]


def oracle_gu05_comp_sizes_sorted(inp: list[int]) -> list[int]:
    """Independent multi-source BFS oracle for sorted connected component sizes."""
    V, E = inp[0], inp[1]
    assert len(inp) == 2 + 2 * E
    adj: list[list[int]] = [[] for _ in range(V)]
    for i in range(E):
        u, v = inp[2 + 2 * i], inp[3 + 2 * i]
        adj[u].append(v)
        adj[v].append(u)
    visited = [False] * V
    sizes: list[int] = []
    for start in range(V):
        if visited[start]:
            continue
        visited[start] = True
        q: deque[int] = deque([start])
        sz = 0
        while q:
            u = q.popleft()
            sz += 1
            for nb in adj[u]:
                if not visited[nb]:
                    visited[nb] = True
                    q.append(nb)
        sizes.append(sz)
    sizes.sort()
    return sizes


def oracle_gu06_n_queens_blocked(inp: list[int]) -> list[int]:
    """Independent recursive backtracking oracle for blocked N-Queens count."""
    n, k = inp[0], inp[1]
    assert len(inp) == 2 + 2 * k
    blocked = {(inp[2 + 2 * i], inp[3 + 2 * i]) for i in range(k)}
    used_cols: set[int] = set()
    used_d1: set[int] = set()
    used_d2: set[int] = set()

    def backtrack(row: int) -> int:
        if row == n:
            return 1
        count = 0
        for col in range(n):
            if (
                (row, col) in blocked
                or col in used_cols
                or (row + col) in used_d1
                or (row - col) in used_d2
            ):
                continue
            used_cols.add(col)
            used_d1.add(row + col)
            used_d2.add(row - col)
            count += backtrack(row + 1)
            used_cols.remove(col)
            used_d1.remove(row + col)
            used_d2.remove(row - col)
        return count

    return [backtrack(0)]


P_ORACLES = {
    "gu01_dijkstra_weighted": oracle_gu01_dijkstra_weighted,
    "gu02_toposort_lex_min": oracle_gu02_toposort_lex_min,
    "gu03_infix_expr_eval": oracle_gu03_infix_expr_eval,
    "gu04_edit_distance_dp": oracle_gu04_edit_distance_dp,
    "gu05_comp_sizes_sorted": oracle_gu05_comp_sizes_sorted,
    "gu06_n_queens_blocked": oracle_gu06_n_queens_blocked,
}


# ---------------------------------------------------------------------------
# Unit Test Suite: Candidate P (PotetoGrid2D-Ultra)
# ---------------------------------------------------------------------------


class TestCandidatePGrid2DUltra(unittest.TestCase):
    def test_exports_and_structure(self) -> None:
        self.assertEqual(cp.CANDIDATE_ID, "cand_p_grid2d_ultra")
        self.assertIs(cp.POTETOGRID_SPEC, F_SPEC)
        self.assertIs(cp.LANGUAGE_SPEC, F_SPEC)
        self.assertEqual(len(cp.TASKS), 6)
        expected_ids = [
            "gu01_dijkstra_weighted",
            "gu02_toposort_lex_min",
            "gu03_infix_expr_eval",
            "gu04_edit_distance_dp",
            "gu05_comp_sizes_sorted",
            "gu06_n_queens_blocked",
        ]
        self.assertEqual([t.id for t in cp.TASKS], expected_ids)
        self.assertEqual(set(cp.REFERENCE_SOLUTIONS.keys()), set(expected_ids))

        total_tests = 0
        for task in cp.TASKS:
            self.assertIsInstance(task, GridSynthTask)
            self.assertEqual(len(task.public_tests), 2)
            self.assertEqual(len(task.hidden_tests), 5)
            self.assertEqual(len(task.all_tests), 7)
            self.assertEqual(cp.get_task(task.id), task)
            total_tests += len(task.all_tests)
        self.assertEqual(total_tests, 42)
        with self.assertRaises(KeyError):
            cp.get_task("nonexistent_ultra_task")

    def test_grid_dimensions_and_step_limits_strict(self) -> None:
        summary_lines: list[str] = ["\n[Candidate P PotetoGrid2D-Ultra Metrics]"]
        for task in cp.TASKS:
            with self.subTest(task=task.id):
                prog = pg.parse_grid(task.reference_solution)
                self.assertGreaterEqual(prog.height, 1)
                self.assertLessEqual(prog.height, pg.MAX_HEIGHT)
                self.assertGreaterEqual(prog.width, 1)
                self.assertLessEqual(prog.width, pg.MAX_WIDTH)
                max_steps = 0
                for (inp,), expected in task.all_tests:
                    actual, stats = pg.run_grid_with_stats(
                        task.reference_solution,
                        inp,
                        max_steps=pg.DEFAULT_MAX_STEPS,
                    )
                    self.assertTrue(
                        pg.strict_equal(actual, expected),
                        f"{task.id} input={inp}: got {actual}, expected {expected}",
                    )
                    self.assertLess(
                        stats["steps"],
                        ULTRA_STEP_CAP,
                        f"{task.id} exceeded {ULTRA_STEP_CAP} steps on {inp}: {stats['steps']}",
                    )
                    max_steps = max(max_steps, stats["steps"])
                summary_lines.append(
                    f"  {task.id}: {prog.height} x {prog.width}, max_steps = {max_steps}"
                )
        print("\n".join(summary_lines))

    def test_verify_all_passes_42_of_42(self) -> None:
        report = cp.verify_all(max_steps=ULTRA_STEP_CAP)
        self.assertEqual(set(report.keys()), {t.id for t in cp.TASKS})
        total_passed = 0
        for tid, res in report.items():
            self.assertTrue(res["passed"], f"{tid} failed: {res}")
            self.assertEqual(res["num_passed"], 7)
            self.assertEqual(res["num_total"], 7)
            self.assertIsNone(res["first_failure"])
            total_passed += res["num_passed"]
        self.assertEqual(total_passed, 42)

    def test_independent_python_oracles_on_all_official_tests(self) -> None:
        for task in cp.TASKS:
            oracle = P_ORACLES[task.id]
            for (inp,), expected in task.all_tests:
                with self.subTest(task=task.id, inp=inp):
                    self.assertEqual(oracle(list(inp)), expected)

    def test_randomized_oracle_cross_checks(self) -> None:
        rng = random.Random(202612)

        # gu01: Weighted directed shortest path (including V=1, E=0 edge case)
        for inp in ([1, 0, 0, 0], [8, 0, 7, 7, 0, 1, 50, 1, 2, 50, 2, 3, 50, 3, 4, 50, 4, 5, 50, 5, 6, 50, 6, 7, 50]):
            out, st = pg.run_grid_with_stats(cp.REFERENCE_SOLUTIONS["gu01_dijkstra_weighted"], inp)
            self.assertEqual(out, oracle_gu01_dijkstra_weighted(inp))
            self.assertLess(st["steps"], ULTRA_STEP_CAP)
        for _ in range(30):
            V = rng.randint(1, 8)
            E = rng.randint(0, 14)
            src = rng.randint(0, V - 1)
            dst = rng.randint(0, V - 1)
            inp = [V, src, dst, E]
            for _ in range(E):
                inp.extend([rng.randint(0, V - 1), rng.randint(0, V - 1), rng.randint(1, 50)])
            out, st = pg.run_grid_with_stats(cp.REFERENCE_SOLUTIONS["gu01_dijkstra_weighted"], inp)
            self.assertEqual(out, oracle_gu01_dijkstra_weighted(inp))
            self.assertLess(st["steps"], ULTRA_STEP_CAP)

        # gu02: Lex-min toposort (mix of random DAGs and random graphs with cycles)
        for _ in range(30):
            V = rng.randint(1, 8)
            if rng.random() < 0.6:
                perm = list(range(V))
                rng.shuffle(perm)
                dag_edges = [(perm[i], perm[j]) for i in range(V) for j in range(i + 1, V)]
                E = rng.randint(0, min(14, len(dag_edges)))
                edges = rng.sample(dag_edges, E)
            else:
                all_edges = [(u, v) for u in range(V) for v in range(V)]
                E = rng.randint(0, min(14, len(all_edges)))
                edges = rng.sample(all_edges, E)
            inp = [V, E]
            for u, v in edges:
                inp.extend([u, v])
            out, st = pg.run_grid_with_stats(cp.REFERENCE_SOLUTIONS["gu02_toposort_lex_min"], inp)
            self.assertEqual(out, oracle_gu02_toposort_lex_min(inp))
            self.assertLess(st["steps"], ULTRA_STEP_CAP)

        # gu03: Infix expression evaluator
        def gen_expr(depth: int = 0) -> tuple[list[int], str]:
            if depth >= 3 or (depth >= 1 and rng.random() < 0.5):
                val = rng.randint(-12, 12)
                return [0, val], f"({val})"
            if rng.random() < 0.25:
                toks, text = gen_expr(depth + 1)
                return [4] + toks + [5], f"({text})"
            n_terms = rng.randint(2, 3)
            toks, text = gen_expr(depth + 1)
            for _ in range(n_terms - 1):
                op = rng.choice([1, 2, 3])
                sym = {1: "+", 2: "-", 3: "*"}[op]
                t2, s2 = gen_expr(depth + 1)
                toks = toks + [op] + t2
                text = f"{text} {sym} {s2}"
            return toks, text

        for _ in range(30):
            toks, expr_str = gen_expr(0)
            out, st = pg.run_grid_with_stats(cp.REFERENCE_SOLUTIONS["gu03_infix_expr_eval"], toks)
            expected = oracle_gu03_infix_expr_eval(toks)
            self.assertEqual(expected, [eval(expr_str)])
            self.assertEqual(out, expected)
            self.assertLess(st["steps"], ULTRA_STEP_CAP)

        # gu04: Levenshtein edit distance 2D DP
        for _ in range(30):
            n = rng.randint(0, 8)
            m = rng.randint(0, 8)
            inp = (
                [n]
                + [rng.randint(-4, 4) for _ in range(n)]
                + [m]
                + [rng.randint(-4, 4) for _ in range(m)]
            )
            out, st = pg.run_grid_with_stats(cp.REFERENCE_SOLUTIONS["gu04_edit_distance_dp"], inp)
            self.assertEqual(out, oracle_gu04_edit_distance_dp(inp))
            self.assertLess(st["steps"], ULTRA_STEP_CAP)

        # gu05: Connected component sizes sorted ascending
        for _ in range(30):
            V = rng.randint(1, 10)
            E = rng.randint(0, 15)
            inp = [V, E]
            for _ in range(E):
                inp.extend([rng.randint(0, V - 1), rng.randint(0, V - 1)])
            out, st = pg.run_grid_with_stats(cp.REFERENCE_SOLUTIONS["gu05_comp_sizes_sorted"], inp)
            self.assertEqual(out, oracle_gu05_comp_sizes_sorted(inp))
            self.assertLess(st["steps"], ULTRA_STEP_CAP)

        # gu06: Blocked N-Queens counter (includes n=1..6 and duplicate blocked cells)
        for inp in ([1, 0], [2, 0], [3, 0], [6, 0]):
            out, st = pg.run_grid_with_stats(cp.REFERENCE_SOLUTIONS["gu06_n_queens_blocked"], inp)
            self.assertEqual(out, oracle_gu06_n_queens_blocked(inp))
            self.assertLess(st["steps"], ULTRA_STEP_CAP)
        for _ in range(25):
            n = rng.randint(1, 6)
            k = rng.randint(0, 6)
            inp = [n, k]
            for _ in range(k):
                inp.extend([rng.randint(0, n - 1), rng.randint(0, n - 1)])
            out, st = pg.run_grid_with_stats(cp.REFERENCE_SOLUTIONS["gu06_n_queens_blocked"], inp)
            self.assertEqual(out, oracle_gu06_n_queens_blocked(inp))
            self.assertLess(st["steps"], ULTRA_STEP_CAP)


if __name__ == "__main__":
    unittest.main()
