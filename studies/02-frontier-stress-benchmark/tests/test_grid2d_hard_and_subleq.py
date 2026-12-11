"""Comprehensive unit tests for Candidate J (PotetoGrid2D-Hard) and Candidate M (PotetoSubleq)."""

from __future__ import annotations

import math
import os
import random
import re
import sys
import unittest
from collections import deque

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from candidates import cand_j_grid2d_hard as cj
from candidates import cand_m_subleq as cm
from candidates.cand_f_grid2d import POTETOGRID_SPEC as F_SPEC, GridSynthTask
from languages import potetogrid as pg
from languages import potetosubleq as sq


# ---------------------------------------------------------------------------
# Independent Python Reference Oracles
# ---------------------------------------------------------------------------


def oracle_j01_lis_length(arr: list[int]) -> list[int]:
    if not arr:
        return [0]
    dp = [1] * len(arr)
    for i in range(len(arr)):
        for j in range(i):
            if arr[j] < arr[i] and dp[j] + 1 > dp[i]:
                dp[i] = dp[j] + 1
    return [max(dp)]


def oracle_j02_knapsack_01(inp: list[int]) -> list[int]:
    W, n = inp[0], inp[1]
    dp = [0] * (W + 1)
    for i in range(n):
        w, v = inp[2 + 2 * i], inp[3 + 2 * i]
        for cap in range(W, w - 1, -1):
            if dp[cap - w] + v > dp[cap]:
                dp[cap] = dp[cap - w] + v
    return [dp[W]]


def oracle_j03_bfs_shortest_path(inp: list[int]) -> list[int]:
    V, src, dst, E = inp[0], inp[1], inp[2], inp[3]
    adj: list[list[int]] = [[] for _ in range(V)]
    for i in range(E):
        u, v = inp[4 + 2 * i], inp[5 + 2 * i]
        adj[u].append(v)
        adj[v].append(u)
    dist = [-1] * V
    dist[src] = 0
    q: deque[int] = deque([src])
    while q:
        u = q.popleft()
        for nb in adj[u]:
            if dist[nb] == -1:
                dist[nb] = dist[u] + 1
                q.append(nb)
    return [dist[dst]]


def oracle_j04_life_step_2d(inp: list[int]) -> list[int]:
    R, C = inp[0], inp[1]
    grid = [[inp[2 + r * C + c] for c in range(C)] for r in range(R)]
    out: list[int] = []
    for r in range(R):
        for c in range(C):
            live_nb = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < R and 0 <= nc < C:
                        live_nb += grid[nr][nc]
            if live_nb == 3 or (grid[r][c] == 1 and live_nb == 2):
                out.append(1)
            else:
                out.append(0)
    return out


def oracle_j05_merge_intervals(inp: list[int]) -> list[int]:
    n = inp[0]
    if n == 0:
        return []
    ivs = sorted((inp[1 + 2 * i], inp[2 + 2 * i]) for i in range(n))
    merged = [list(ivs[0])]
    for s, e in ivs[1:]:
        if s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    return [x for pair in merged for x in pair]


def oracle_j06_min_vm_exec(inp: list[int]) -> list[int]:
    L = inp[0]
    prog = inp[1 : 1 + L]
    init_x = inp[1 + L]
    pc = 0
    stack: list[int] = []
    steps = 0
    while True:
        steps += 1
        assert steps <= 10_000, "VM oracle exceeded safety step cap"
        op = prog[pc]
        if op == 0:
            return [stack[-1]]
        elif op == 1:
            stack.append(prog[pc + 1])
            pc += 2
        elif op == 2:
            b = stack.pop()
            a = stack.pop()
            stack.append(a + b)
            pc += 1
        elif op == 3:
            b = stack.pop()
            a = stack.pop()
            stack.append(a - b)
            pc += 1
        elif op == 4:
            b = stack.pop()
            a = stack.pop()
            stack.append(a * b)
            pc += 1
        elif op == 5:
            stack.append(stack[-1])
            pc += 1
        elif op == 6:
            v = stack.pop()
            if v != 0:
                pc = prog[pc + 1]
            else:
                pc += 2
        elif op == 7:
            stack.append(init_x)
            pc += 1
        else:
            raise ValueError(f"Unknown VM opcode: {op}")


J_ORACLES = {
    "j01_lis_length": oracle_j01_lis_length,
    "j02_knapsack_01": oracle_j02_knapsack_01,
    "j03_bfs_shortest_path": oracle_j03_bfs_shortest_path,
    "j04_life_step_2d": oracle_j04_life_step_2d,
    "j05_merge_intervals": oracle_j05_merge_intervals,
    "j06_min_vm_exec": oracle_j06_min_vm_exec,
}


def oracle_sq01_max_of_three(inp: list[int]) -> list[int]:
    assert len(inp) == 3
    return [max(inp)]


def oracle_sq02_mul_and_divmod(inp: list[int]) -> list[int]:
    a, b = inp
    return [a * b, a // b, a % b]


def oracle_sq03_gcd_euclid(inp: list[int]) -> list[int]:
    a, b = inp
    return [math.gcd(a, b)]


def oracle_sq04_reverse_array(inp: list[int]) -> list[int]:
    n = inp[0]
    assert len(inp) == n + 1
    return list(reversed(inp[1:]))


def oracle_sq05_insertion_sort(inp: list[int]) -> list[int]:
    n = inp[0]
    assert len(inp) == n + 1
    return sorted(inp[1:])


def oracle_sq06_prefix_and_pairs(inp: list[int]) -> list[int]:
    n = inp[0]
    xs = inp[1:]
    assert len(xs) == n
    return [sum(1 for i in range(n) for j in range(i + 1, n) if xs[i] > xs[j])]


M_ORACLES = {
    "sq01_max_of_three": oracle_sq01_max_of_three,
    "sq02_mul_and_divmod": oracle_sq02_mul_and_divmod,
    "sq03_gcd_euclid": oracle_sq03_gcd_euclid,
    "sq04_reverse_array": oracle_sq04_reverse_array,
    "sq05_insertion_sort": oracle_sq05_insertion_sort,
    "sq06_prefix_and_pairs": oracle_sq06_prefix_and_pairs,
}


# ---------------------------------------------------------------------------
# Part 1 Tests: Candidate J (PotetoGrid2D-Hard)
# ---------------------------------------------------------------------------


class TestCandidateJGrid2DHard(unittest.TestCase):
    def test_exports_and_structure(self) -> None:
        self.assertIs(cj.POTETOGRID_SPEC, F_SPEC)
        self.assertEqual(len(cj.TASKS), 6)
        self.assertEqual(set(cj.REFERENCE_SOLUTIONS.keys()), set(J_ORACLES.keys()))
        total_tests = 0
        for task in cj.TASKS:
            self.assertIsInstance(task, GridSynthTask)
            self.assertEqual(len(task.public_tests), 2)
            self.assertEqual(len(task.hidden_tests), 5)
            self.assertEqual(len(task.all_tests), 7)
            self.assertEqual(cj.get_task(task.id), task)
            total_tests += len(task.all_tests)
        self.assertEqual(total_tests, 42)
        with self.assertRaises(KeyError):
            cj.get_task("nonexistent_task")

    def test_grid_dimensions_and_step_limits_strict(self) -> None:
        for task in cj.TASKS:
            with self.subTest(task=task.id):
                prog = pg.parse_grid(task.reference_solution)
                self.assertGreaterEqual(prog.height, 1)
                self.assertLessEqual(prog.height, pg.MAX_HEIGHT)
                self.assertGreaterEqual(prog.width, 1)
                self.assertLessEqual(prog.width, pg.MAX_WIDTH)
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
                    self.assertLessEqual(stats["steps"], pg.DEFAULT_MAX_STEPS)

    def test_verify_all_passes_42_of_42(self) -> None:
        report = cj.verify_all()
        self.assertEqual(set(report.keys()), {t.id for t in cj.TASKS})
        total_passed = 0
        for tid, res in report.items():
            self.assertTrue(res["passed"], f"{tid} failed: {res}")
            self.assertEqual(res["num_passed"], 7)
            self.assertEqual(res["num_total"], 7)
            self.assertIsNone(res["first_failure"])
            total_passed += res["num_passed"]
        self.assertEqual(total_passed, 42)

    def test_independent_python_oracles_on_all_official_tests(self) -> None:
        for task in cj.TASKS:
            oracle = J_ORACLES[task.id]
            for (inp,), expected in task.all_tests:
                with self.subTest(task=task.id, inp=inp):
                    self.assertEqual(oracle(list(inp)), expected)

    def test_randomized_oracle_cross_checks(self) -> None:
        rng = random.Random(2026)

        # j01: LIS length
        for _ in range(15):
            arr = [rng.randint(-15, 15) for _ in range(rng.randint(0, 12))]
            self.assertEqual(
                pg.run_grid(cj.REFERENCE_SOLUTIONS["j01_lis_length"], arr),
                oracle_j01_lis_length(arr),
            )

        # j02: 0/1 Knapsack
        for _ in range(15):
            W = rng.randint(0, 25)
            n = rng.randint(0, 8)
            inp = [W, n]
            for _ in range(n):
                inp.extend([rng.randint(1, 12), rng.randint(1, 40)])
            self.assertEqual(
                pg.run_grid(cj.REFERENCE_SOLUTIONS["j02_knapsack_01"], inp),
                oracle_j02_knapsack_01(inp),
            )

        # j03: BFS shortest path
        for _ in range(15):
            V = rng.randint(1, 10)
            E = rng.randint(0, 15)
            s = rng.randint(0, V - 1)
            t = rng.randint(0, V - 1)
            inp = [V, s, t, E]
            for _ in range(E):
                inp.extend([rng.randint(0, V - 1), rng.randint(0, V - 1)])
            self.assertEqual(
                pg.run_grid(cj.REFERENCE_SOLUTIONS["j03_bfs_shortest_path"], inp),
                oracle_j03_bfs_shortest_path(inp),
            )

        # j04: Conway's Game of Life
        for _ in range(15):
            R, C = rng.randint(1, 5), rng.randint(1, 5)
            inp = [R, C] + [rng.randint(0, 1) for _ in range(R * C)]
            self.assertEqual(
                pg.run_grid(cj.REFERENCE_SOLUTIONS["j04_life_step_2d"], inp),
                oracle_j04_life_step_2d(inp),
            )

        # j05: Merge intervals
        for _ in range(15):
            n = rng.randint(0, 8)
            inp = [n]
            for _ in range(n):
                s = rng.randint(-12, 12)
                e = s + rng.randint(0, 6)
                inp.extend([s, e])
            self.assertEqual(
                pg.run_grid(cj.REFERENCE_SOLUTIONS["j05_merge_intervals"], inp),
                oracle_j05_merge_intervals(inp),
            )

        # j06: Min VM exec across varying init_x values on loop & branch bytecodes
        for x in (0, 1, 2, 7, 13, 18):
            inp = [len(cj._VM_P3), *cj._VM_P3, x]
            self.assertEqual(
                pg.run_grid(cj.REFERENCE_SOLUTIONS["j06_min_vm_exec"], inp),
                oracle_j06_min_vm_exec(inp),
            )


# ---------------------------------------------------------------------------
# Part 2 Tests: PotetoSubleq Language Engine
# ---------------------------------------------------------------------------


class TestPotetoSubleqEngine(unittest.TestCase):
    def test_assembler_labels_offsets_data_zero_and_comments(self) -> None:
        src = """
        # Leading comment
        start:
            val OUT          # inline comment
            Z Z HALT
        # Multiple labels on one line + directives
        alias1: alias2: .data 10 -5 start+1 start+2 arr arr-1 HALT IN OUT INLEN
        val: .data 42
        Z:   .data 0
        arr: .zero 4
        """
        prog = sq.assemble(src)
        self.assertEqual(prog.labels["start"], 0)
        self.assertEqual(prog.labels["alias1"], 6)
        self.assertEqual(prog.labels["alias2"], 6)
        self.assertEqual(prog.labels["val"], 16)
        self.assertEqual(prog.labels["Z"], 17)
        self.assertEqual(prog.labels["arr"], 18)
        self.assertEqual(prog.size, 22)
        # First instruction: `val OUT` -> [16, -3, 3]
        self.assertEqual(prog.words[0:3], (16, sq.OUT, 3))
        # Second instruction: `Z Z HALT` -> [17, 17, -1]
        self.assertEqual(prog.words[3:6], (17, 17, sq.HALT))
        # Data words with offsets & constants
        self.assertEqual(
            prog.words[6:16],
            (10, -5, 1, 2, 18, 17, sq.HALT, sq.IN, sq.OUT, sq.INLEN),
        )
        # .zero 4
        self.assertEqual(prog.words[18:22], (0, 0, 0, 0))
        self.assertEqual(sq.run_subleq(src, []), [42])

    def test_in_inlen_out_halt_semantics(self) -> None:
        src = """
        # Output remaining input length, pop one input, output remaining length, output popped value
            INLEN neg_len1
            neg_len1 len1
            len1 OUT

            IN neg_x
            neg_x x

            INLEN neg_len2
            neg_len2 len2
            len2 OUT

            x OUT
            Z Z HALT

        neg_len1: .data 0
        len1:     .data 0
        neg_x:    .data 0
        x:        .data 0
        neg_len2: .data 0
        len2:     .data 0
        Z:        .data 0
        """
        out, stats = sq.run_subleq_with_stats(src, [77, 88, 99])
        self.assertEqual(out, [3, 2, 77])
        self.assertEqual(stats["unread_inputs"], 2)
        self.assertEqual(stats["final_pc"], sq.HALT)
        self.assertEqual(stats["output_count"], 3)

    def test_out_unconditionally_advances_pc_and_preserves_source(self) -> None:
        # Even if source mem[v] <= 0 and explicit C = HALT is given, B == OUT must
        # output mem[v], NOT modify mem[v], and advance to pc + 3.
        src = """
            v OUT HALT
            v OUT
            Z Z HALT
        v: .data -9
        Z: .data 0
        """
        self.assertEqual(sq.run_subleq(src, []), [-9, -9])

    def test_self_modifying_indirect_load_and_store(self) -> None:
        # Dynamically patches store_ins+1 to write 123 into table[2], then patches
        # load_ins+0 to read table[2] and emit it.
        src = """
            # store_ins+1 = addr_target (= table+2)
            T T
            addr_target T
            T store_ins+1
            T T
            val T
        store_ins:
            T 0

            # load_ins+0 = addr_target (= table+2)
            T T
            addr_target T
            T load_ins+0
        load_ins:
            0 OUT
            Z Z HALT

        addr_target: .data table+2
        val:         .data 123
        T:           .data 0
        Z:           .data 0
        table:       .zero 5
        """
        self.assertEqual(sq.run_subleq(src, []), [123])

    def test_parse_errors(self) -> None:
        bad_programs = [
            "",
            "# only comments\n\n   # blank",
            "unknown_label Z HALT",
            "dup: .data 1\ndup: .data 2",
            "HALT: .data 0",
            "IN: .data 0",
            "OUT: .data 0",
            "INLEN: .data 0",
            "NEXT: .data 0",
            "123bad: .data 0",
            ".data",
            ".data NEXT",
            ".zero 0",
            ".zero 257",
            ".zero abc",
            ".bogus 1",
            "only_one_operand",
            "a b c d",
            "foo:bar Z HALT",
            "HALT+1 Z HALT",
            "missing+2 Z HALT",
            "Z Z HALT\nZ: .data 999999999999999999999",
        ]
        for bad in bad_programs:
            with self.subTest(bad=bad):
                with self.assertRaises(sq.PotetoSubleqParseError):
                    sq.assemble(bad)

        with self.assertRaises(sq.PotetoSubleqParseError):
            sq.assemble(123)  # type: ignore[arg-type]

        # Exceeding max_words
        huge = "\n".join([".zero 256"] * 9)  # 2304 > 2048
        with self.assertRaises(sq.PotetoSubleqParseError):
            sq.assemble(huge)

    def test_runtime_memory_input_overflow_and_step_errors(self) -> None:
        # Input queue exhausted
        with self.assertRaises(sq.PotetoSubleqInputError):
            sq.run_subleq("IN x\nZ Z HALT\nx: .data 0\nZ: .data 0", [])

        # Non-int / bool input rejected
        with self.assertRaises(sq.PotetoSubleqInputError):
            sq.run_subleq("Z Z HALT\nZ: .data 0", [True])  # type: ignore[list-item]

        # Step limit exceeded (infinite loop)
        with self.assertRaises(sq.PotetoSubleqStepLimitError):
            sq.run_subleq("loop: Z Z loop\nZ: .data 0", [], max_steps=100)

        # Out-of-bounds source address A
        with self.assertRaises(sq.PotetoSubleqMemoryError):
            sq.run_subleq("999 Z HALT\nZ: .data 0", [])

        # Out-of-bounds destination address B
        with self.assertRaises(sq.PotetoSubleqMemoryError):
            sq.run_subleq("Z 999 HALT\nZ: .data 0", [])

        # Writing to IN (-2) or HALT (-1) is illegal
        with self.assertRaises(sq.PotetoSubleqMemoryError):
            sq.run_subleq("Z IN HALT\nZ: .data 0", [])
        with self.assertRaises(sq.PotetoSubleqMemoryError):
            sq.run_subleq("Z HALT HALT\nZ: .data 0", [])

        # PC falling off end of memory without halting
        with self.assertRaises(sq.PotetoSubleqMemoryError):
            sq.run_subleq("Z Z\nZ: .data 0", [])

        # Integer overflow
        overflow_src = """
            big x
            Z Z HALT
        big: .data -900000000000000000
        x:   .data 900000000000000000
        Z:   .data 0
        """
        with self.assertRaises(sq.PotetoSubleqRuntimeError):
            sq.run_subleq(overflow_src, [])

    def test_evaluate_tests_schema_and_strict_equality(self) -> None:
        self.assertFalse(sq.strict_equal([1], [True]))
        self.assertTrue(sq.strict_equal([1, 2], [1, 2]))

        # Parse error schema
        parse_res = sq.evaluate_tests("bad syntax only_one", [(([1],), [1])])
        self.assertFalse(parse_res["passed"])
        self.assertEqual(parse_res["num_passed"], 0)
        self.assertEqual(parse_res["num_total"], 1)
        self.assertEqual(parse_res["error_type"], "PotetoSubleqParseError")
        self.assertIsNone(parse_res["first_failure"])

        # Passing schema
        add_src = """
            IN neg
            IN neg
            neg s
            s OUT
            Z Z HALT
        neg: .data 0
        s:   .data 0
        Z:   .data 0
        """
        ok_res = sq.evaluate_tests(
            add_src,
            [(([3, 4],), [7]), (([-2, 5],), [3])],
        )
        self.assertTrue(ok_res["passed"])
        self.assertEqual(ok_res["num_passed"], 2)
        self.assertEqual(ok_res["num_total"], 2)
        self.assertIsNone(ok_res["error_type"])
        self.assertIsNone(ok_res["first_failure"])

        # Wrong output schema
        wrong_res = sq.evaluate_tests(
            add_src,
            [(([3, 4],), [7]), (([1, 2],), [99])],
        )
        self.assertFalse(wrong_res["passed"])
        self.assertEqual(wrong_res["num_passed"], 1)
        self.assertEqual(wrong_res["num_total"], 2)
        self.assertIsNone(wrong_res["error_type"])
        self.assertIsNotNone(wrong_res["first_failure"])
        self.assertEqual(wrong_res["first_failure"]["test_index"], 1)
        self.assertEqual(wrong_res["first_failure"]["actual"], [3])
        self.assertEqual(wrong_res["first_failure"]["expected"], [99])

        # Runtime error schema
        rt_res = sq.evaluate_tests(add_src, [(([1],), [1])])
        self.assertFalse(rt_res["passed"])
        self.assertEqual(rt_res["error_type"], "PotetoSubleqInputError")
        self.assertIsNotNone(rt_res["first_failure"])
        self.assertEqual(rt_res["first_failure"]["error_type"], "PotetoSubleqInputError")


# ---------------------------------------------------------------------------
# Part 3 Tests: Candidate M (PotetoSubleq Tasks)
# ---------------------------------------------------------------------------


class TestCandidateMSubleq(unittest.TestCase):
    def test_spec_worked_example_runs(self) -> None:
        blocks = re.findall(
            r"```potetosubleq\n(.*?)```",
            cm.POTETOSUBLEQ_SPEC,
            flags=re.DOTALL,
        )
        self.assertEqual(len(blocks), 1)
        example = blocks[0]
        self.assertEqual(sq.run_subleq(example, [3, 4]), [7])
        self.assertEqual(sq.run_subleq(example, [-10, 25]), [15])
        self.assertEqual(sq.run_subleq(example, [0, 0]), [0])

    def test_exports_and_structure(self) -> None:
        self.assertEqual(len(cm.TASKS), 6)
        self.assertEqual(set(cm.REFERENCE_SOLUTIONS.keys()), set(M_ORACLES.keys()))
        total_tests = 0
        for task in cm.TASKS:
            self.assertEqual(len(task.public_tests), 2)
            self.assertEqual(len(task.hidden_tests), 5)
            self.assertEqual(len(task.all_tests), 7)
            self.assertEqual(cm.get_task(task.id), task)
            total_tests += len(task.all_tests)
        self.assertEqual(total_tests, 42)
        with self.assertRaises(KeyError):
            cm.get_task("nonexistent_subleq_task")

    def test_verify_all_passes_42_of_42(self) -> None:
        report = cm.verify_all()
        self.assertEqual(set(report.keys()), {t.id for t in cm.TASKS})
        total_passed = 0
        for tid, res in report.items():
            self.assertTrue(res["passed"], f"{tid} failed: {res}")
            self.assertEqual(res["num_passed"], 7)
            self.assertEqual(res["num_total"], 7)
            self.assertIsNone(res["first_failure"])
            total_passed += res["num_passed"]
        self.assertEqual(total_passed, 42)

    def test_independent_python_oracles_on_all_official_tests(self) -> None:
        for task in cm.TASKS:
            oracle = M_ORACLES[task.id]
            for (inp,), expected in task.all_tests:
                with self.subTest(task=task.id, inp=inp):
                    self.assertEqual(oracle(list(inp)), expected)

    def test_randomized_oracle_cross_checks(self) -> None:
        rng = random.Random(2026)

        for _ in range(15):
            xs3 = [rng.randint(-80, 80) for _ in range(3)]
            self.assertEqual(
                sq.run_subleq(cm.REFERENCE_SOLUTIONS["sq01_max_of_three"], xs3),
                oracle_sq01_max_of_three(xs3),
            )

            a, b = rng.randint(0, 300), rng.randint(1, 300)
            self.assertEqual(
                sq.run_subleq(cm.REFERENCE_SOLUTIONS["sq02_mul_and_divmod"], [a, b]),
                oracle_sq02_mul_and_divmod([a, b]),
            )

            a, b = rng.randint(1, 600), rng.randint(1, 600)
            self.assertEqual(
                sq.run_subleq(cm.REFERENCE_SOLUTIONS["sq03_gcd_euclid"], [a, b]),
                oracle_sq03_gcd_euclid([a, b]),
            )

            n = rng.randint(0, 12)
            arr = [rng.randint(-50, 50) for _ in range(n)]
            self.assertEqual(
                sq.run_subleq(cm.REFERENCE_SOLUTIONS["sq04_reverse_array"], [n, *arr]),
                oracle_sq04_reverse_array([n, *arr]),
            )

            n = rng.randint(0, 10)
            arr = [rng.randint(-50, 50) for _ in range(n)]
            self.assertEqual(
                sq.run_subleq(cm.REFERENCE_SOLUTIONS["sq05_insertion_sort"], [n, *arr]),
                oracle_sq05_insertion_sort([n, *arr]),
            )

            n = rng.randint(1, 10)
            arr = [rng.randint(-50, 50) for _ in range(n)]
            self.assertEqual(
                sq.run_subleq(cm.REFERENCE_SOLUTIONS["sq06_prefix_and_pairs"], [n, *arr]),
                oracle_sq06_prefix_and_pairs([n, *arr]),
            )


if __name__ == "__main__":
    unittest.main()
