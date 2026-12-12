"""Comprehensive unit test suite for Study 03 Real Language #8 (`PotetoSystolic`).

Verifies:
  1. Lexer, parser, static checks, forbidden coordinate rejection, register budget & emit rules.
  2. Exact 1-cycle N/S/E/W direction pairing, counter-propagating packet safety, sequential
     within-tick semantics, tile isolation, send-conflict detection, and zero-div checks.
  3. `evaluate_tests` Study 01/02/03 schema invariant (`error_type == "WrongAnswer"`, never None).
  4. Both worked mini-examples in `POTETOSYSTOLIC_SPEC`.
  5. All 6 synthesis reference solutions across all 42 multi-grid tests vs independent oracles,
     plus adversarial trap tests (e.g., naive 1-tick FIR fails `sy01`, naive non-NW LCS fails
     `sy05`, `B`-leak or `emit` fails `sy04`, unvisited re-emit fails `sy06`).
  6. All 6 devilish 2D mesh wavefront tracing tasks (`syt01`..`syt06`) and `verify_all()`.
"""

from __future__ import annotations

import json
import sys
import unittest
from collections import deque
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks import lang8_systolic as l8
from languages import potetosystolic as ps


# ---------------------------------------------------------------------------
# Independent Pure-Python Oracles (Separate from Benchmark Module)
# ---------------------------------------------------------------------------


def _ref_fir(weights: list[int], xs: list[int]) -> list[int]:
    return [
        sum(weights[k] * xs[t - k] for k in range(len(weights)) if t - k >= 0)
        for t in range(len(xs))
    ]


def _ref_matmul_south_cols(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    n = len(a)
    c = [[sum(a[r][k] * b[k][j] for k in range(n)) for j in range(n)] for r in range(n)]
    return [[c[r][j] for r in range(n - 1, -1, -1)] for j in range(n)]


def _ref_lcs_from_match_grid(grid: tuple[tuple[int, ...], ...]) -> int:
    m, n = len(grid), len(grid[0])
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for r in range(m):
        for c in range(n):
            if grid[r][c] == 1:
                dp[r + 1][c + 1] = dp[r][c] + 1
            else:
                dp[r + 1][c + 1] = max(dp[r][c + 1], dp[r + 1][c])
    return dp[m][n]


def _ref_maze_bfs(grid: tuple[tuple[int, ...], ...]) -> list[int]:
    rows, cols = len(grid), len(grid[0])
    start = next((r, c) for r in range(rows) for c in range(cols) if grid[r][c] == 2)
    goal = next((r, c) for r in range(rows) for c in range(cols) if grid[r][c] == 3)
    q: deque[tuple[int, int, int]] = deque([(start[0], start[1], 0)])
    seen = {start}
    while q:
        r, c, d = q.popleft()
        if (r, c) == goal:
            return [d]
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in seen and grid[nr][nc] != 1:
                seen.add((nr, nc))
                q.append((nr, nc, d + 1))
    return []


# ---------------------------------------------------------------------------
# 1. Parser & Static Validation Tests
# ---------------------------------------------------------------------------


class TestParserAndStaticChecks(unittest.TestCase):
    def test_comments_signed_regs_and_operators(self) -> None:
        src = """
        // Leading comment
        tile solve {
            reg a = -7;   // negative initializer
            reg b = +3;   // unary plus initializer
            reg c = 0;
            tick {
                let q = a / 2;           // Python floor div: -7 // 2 == -4
                let m = a % 3;           // Python mod: -7 % 3 == 2
                let sc = (b == 3) || (1 / 0 == 0);   // short-circuit avoids div-by-0
                let sc2 = (b == 0) && (1 / 0 == 0);  // short-circuit avoids div-by-0
                c = min(q, m) + max(abs(a), b) + sc - sc2;
            }
        }
        """
        res = ps.simulate_mesh(src, ps.MeshSpec(rows=1, cols=1, ticks=1))
        # q=-4, m=2, min(-4,2)=-4, max(7,3)=7, sc=1, sc2=0 -> c = -4 + 7 + 1 - 0 = 4
        self.assertEqual(res.final_regs["c"], [[4]])

    def test_forbidden_coordinates_rejected(self) -> None:
        for bad_var in ("row", "col", "R", "C", "tick_num"):
            src = f"""
            tile solve {{
                reg x = 0;
                tick {{ x = {bad_var}; }}
            }}
            """
            with self.assertRaises(ps.PotetoSystolicNameError, msg=f"Should reject {bad_var}"):
                ps.compile_program(src)

    def test_readonly_signals_cannot_be_assigned(self) -> None:
        for sig in ("is_n", "is_s", "is_w", "is_e", "init_val", "in_n", "vn", "vw"):
            src = f"""
            tile solve {{
                tick {{ {sig} = 1; }}
            }}
            """
            with self.assertRaises(ps.PotetoSystolicNameError):
                ps.compile_program(src)

    def test_let_block_scoping_and_no_persistence(self) -> None:
        src = """
        tile solve {
            reg out = 0;
            tick {
                let x = 10;
                if (is_n) {
                    let y = 5;
                    x = x + y;
                } else {
                    let y = 20;
                    x = x + y;
                }
                out = out + x;
            }
        }
        """
        res = ps.simulate_mesh(src, ps.MeshSpec(rows=2, cols=1, ticks=2))
        self.assertEqual(res.final_regs["out"], [[30], [60]])

        # `y` is out of scope outside the `if` block
        bad_scope = """
        tile solve {
            reg out = 0;
            tick {
                if (is_n) { let y = 5; }
                out = y;
            }
        }
        """
        with self.assertRaises(ps.PotetoSystolicNameError):
            ps.compile_program(bad_scope)

    def test_shadowing_and_duplicate_decls_rejected(self) -> None:
        with self.assertRaises(ps.PotetoSystolicNameError):
            ps.compile_program("tile solve { reg a = 0; reg a = 1; tick {} }")
        with self.assertRaises(ps.PotetoSystolicNameError):
            ps.compile_program("tile solve { reg is_n = 0; tick {} }")
        with self.assertRaises(ps.PotetoSystolicNameError):
            ps.compile_program("tile solve { reg a = 0; tick { let a = 1; } }")
        with self.assertRaises(ps.PotetoSystolicNameError):
            ps.compile_program("tile solve { tick { let x = x; } }")

    def test_parse_errors_and_arity_errors(self) -> None:
        with self.assertRaises(ps.PotetoSystolicParseError):
            ps.compile_program("tile solve { tick {} reg a = 0; }")
        with self.assertRaises(ps.PotetoSystolicParseError):
            ps.compile_program("tile solve { reg a = 0; }")
        with self.assertRaises(ps.PotetoSystolicParseError):
            ps.compile_program("tile solve { tick { if (1 & 2) {} } }")
        with self.assertRaises(ps.PotetoSystolicStaticError):
            ps.compile_program("tile solve { reg x = 0; tick { x = min(1); } }")
        with self.assertRaises(ps.PotetoSystolicStaticError):
            ps.compile_program("tile solve { reg x = 0; tick { x = abs(1, 2); } }")

    def test_register_budget_and_emit_policy(self) -> None:
        src = """
        tile solve {
            reg a = 0;
            reg b = 0;
            reg c = 0;
            tick { emit(a + b + c); }
        }
        """
        stats = ps.check_program(src, max_regs=3, allow_emit=True)
        self.assertEqual(stats.num_regs, 3)
        self.assertTrue(stats.uses_emit)

        with self.assertRaises(ps.PotetoSystolicBudgetError):
            ps.compile_program(src, tile_name="solve", max_regs=2)
        with self.assertRaises(ps.PotetoSystolicBudgetError):
            ps.compile_program(src, tile_name="solve", max_regs=3, allow_emit=False)


# ---------------------------------------------------------------------------
# 2. Cycle-Accurate Hardware Semantics Tests
# ---------------------------------------------------------------------------


class TestHardwareSimulatorSemantics(unittest.TestCase):
    def test_all_four_direction_pairings_and_1_cycle_latency(self) -> None:
        # Center tile (1, 1) of a 3x3 mesh broadcasts distinct values N/S/W/E on tick 0;
        # each neighbor records which port received it and on which tick!
        src = """
        tile solve {
            reg t = 0;
            reg got_n = 0;
            reg got_s = 0;
            reg got_w = 0;
            reg got_e = 0;
            tick {
                if (t == 0 && !is_n && !is_s && !is_w && !is_e) {
                    send_n(11);
                    send_s(22);
                    send_w(33);
                    send_e(44);
                }
                if (vn) { got_n = in_n * 10 + t; }
                if (vs) { got_s = in_s * 10 + t; }
                if (vw) { got_w = in_w * 10 + t; }
                if (ve) { got_e = in_e * 10 + t; }
                t = t + 1;
            }
        }
        """
        res = ps.simulate_mesh(src, ps.MeshSpec(rows=3, cols=3, ticks=3))
        # (1,1) send_n(11) at t=0 -> arrives at (0,1) as in_s=11, vs=1 on t=1 -> 111
        self.assertEqual(res.final_regs["got_s"][0][1], 111)
        # (1,1) send_s(22) at t=0 -> arrives at (2,1) as in_n=22, vn=1 on t=1 -> 221
        self.assertEqual(res.final_regs["got_n"][2][1], 221)
        # (1,1) send_w(33) at t=0 -> arrives at (1,0) as in_e=33, ve=1 on t=1 -> 331
        self.assertEqual(res.final_regs["got_e"][1][0], 331)
        # (1,1) send_e(44) at t=0 -> arrives at (1,2) as in_w=44, vw=1 on t=1 -> 441
        self.assertEqual(res.final_regs["got_w"][1][2], 441)
        # No unintended deliveries
        self.assertEqual(res.final_regs["got_n"][0][1], 0)
        self.assertEqual(res.final_regs["got_s"][2][1], 0)

    def test_simultaneous_counter_propagating_packets_never_clobber(self) -> None:
        # 2x2 mesh: every tile simultaneously sends its init_val E, W, N, S on tick 0;
        # all 4 neighbors exchange values cleanly on tick 1 and boundaries record out_* on tick 0.
        src = """
        tile solve {
            reg t = 0;
            reg recv_sum = 0;
            tick {
                if (t == 0) {
                    send_n(init_val + 100);
                    send_s(init_val + 200);
                    send_w(init_val + 300);
                    send_e(init_val + 400);
                }
                if (t == 1) {
                    recv_sum = in_n + in_s + in_w + in_e;
                }
                t = t + 1;
            }
        }
        """
        mesh = ps.MeshSpec(rows=2, cols=2, ticks=2, init_vals=((1, 2), (3, 4)))
        res = ps.simulate_mesh(src, mesh)
        # (0,0) gets in_s from (1,0) send_n (3+100=103) and in_e from (0,1) send_w (2+300=302) -> 405
        # (0,1) gets in_s from (1,1) send_n (4+100=104) and in_w from (0,0) send_e (1+400=401) -> 505
        # (1,0) gets in_n from (0,0) send_s (1+200=201) and in_e from (1,1) send_w (4+300=304) -> 505
        # (1,1) gets in_n from (0,1) send_s (2+200=202) and in_w from (1,0) send_e (3+400=403) -> 605
        self.assertEqual(res.final_regs["recv_sum"], [[405, 505], [505, 605]])
        # Boundary outputs at t=0
        self.assertEqual(res.out_n, [(0, 0, 101), (0, 1, 102)])
        self.assertEqual(res.out_s, [(0, 0, 203), (0, 1, 204)])
        self.assertEqual(res.out_w, [(0, 0, 301), (0, 1, 303)])
        self.assertEqual(res.out_e, [(0, 0, 402), (0, 1, 404)])

    def test_sequential_within_tick_updates(self) -> None:
        src = """
        tile solve {
            reg x = 2;
            reg y = 0;
            tick {
                x = x + 3;     // x becomes 5 immediately within tick
                y = x * 2;     // reads updated x == 5 -> y = 10
            }
        }
        """
        res = ps.simulate_mesh(src, ps.MeshSpec(rows=1, cols=1, ticks=1))
        self.assertEqual(res.final_regs["x"], [[5]])
        self.assertEqual(res.final_regs["y"], [[10]])

    def test_send_conflict_raises_conflict_error(self) -> None:
        for direction in ("n", "s", "w", "e"):
            src = f"""
            tile solve {{
                tick {{
                    send_{direction}(1);
                    send_{direction}(2);
                }}
            }}
            """
            with self.assertRaises(ps.PotetoSystolicConflictError):
                ps.simulate_mesh(src, ps.MeshSpec(rows=1, cols=1, ticks=1))

    def test_zero_division_raises_zero_div_error(self) -> None:
        src = "tile solve { reg x = 0; tick { x = 5 / 0; } }"
        with self.assertRaises(ps.PotetoSystolicZeroDivError):
            ps.simulate_mesh(src, ps.MeshSpec(rows=1, cols=1, ticks=1))

        src_mod = "tile solve { reg x = 0; tick { x = 5 % 0; } }"
        with self.assertRaises(ps.PotetoSystolicZeroDivError):
            ps.simulate_mesh(src_mod, ps.MeshSpec(rows=1, cols=1, ticks=1))

    def test_evaluate_tests_wrong_answer_schema_invariant(self) -> None:
        src = "tile solve { tick { if (vw) { send_e(in_w + 99); } } }"
        m = ps.MeshSpec(rows=1, cols=2, ticks=4, in_w=((0, 0, 1),))
        res = ps.evaluate_tests(src, [(m, [2])], extractor="out_e_values")
        self.assertFalse(res["passed"])
        self.assertEqual(res["num_passed"], 0)
        self.assertEqual(res["num_total"], 1)
        self.assertEqual(res["error_type"], "WrongAnswer")
        self.assertIsNotNone(res["error_message"])
        self.assertIsNotNone(res["first_failure"])
        self.assertEqual(res["first_failure"]["error_type"], "WrongAnswer")

        # Conflict error reports exact exception class name
        conflict_src = "tile solve { tick { send_e(1); send_e(2); } }"
        res_c = ps.evaluate_tests(conflict_src, [(m, [2])], extractor="out_e_values")
        self.assertFalse(res_c["passed"])
        self.assertEqual(res_c["error_type"], "PotetoSystolicConflictError")

        # Budget error reports exact exception class name
        budget_src = "tile solve { reg a = 0; reg b = 0; tick {} }"
        res_b = ps.evaluate_tests(budget_src, [(m, [2])], max_regs=1)
        self.assertFalse(res_b["passed"])
        self.assertEqual(res_b["error_type"], "PotetoSystolicBudgetError")


# ---------------------------------------------------------------------------
# 3. Spec Worked Mini-Examples Verification
# ---------------------------------------------------------------------------


class TestSpecWorkedExamples(unittest.TestCase):
    def test_spec_example_1_shift_delay_pipeline(self) -> None:
        src = """
        tile solve {
            tick {
                if (vw) { send_e(in_w + 1); }
            }
        }
        """
        mesh = ps.MeshSpec(rows=1, cols=3, ticks=5, in_w=((0, 0, 10), (1, 0, 20)))
        res = ps.simulate_mesh(src, mesh)
        self.assertEqual(res.out_e, [(2, 0, 13), (3, 0, 23)])

    def test_spec_example_2_homogeneous_row_sum(self) -> None:
        src = """
        tile solve {
            reg started = 0;
            tick {
                if (!started) {
                    started = 1;
                    if (is_w) {
                        if (is_e) { emit(init_val); } else { send_e(init_val); }
                    }
                }
                if (vw) {
                    let s = in_w + init_val;
                    if (is_e) { emit(s); } else { send_e(s); }
                }
            }
        }
        """
        mesh = ps.MeshSpec(rows=1, cols=4, ticks=6, init_vals=((3, 5, 2, 7),))
        res = ps.simulate_mesh(src, mesh)
        self.assertEqual(res.emits, [(3, 0, 3, 17)])


# ---------------------------------------------------------------------------
# 4. Synthesis Benchmark Suite (6 Tasks, 42 Multi-Size Tests + Trap Tests)
# ---------------------------------------------------------------------------


class TestSynthesisBenchmarks(unittest.TestCase):
    def test_task_counts_and_multigrid_diversity(self) -> None:
        self.assertEqual(len(l8.SYNTH_TASKS), 6)
        total_tests = 0
        for task in l8.SYNTH_TASKS:
            self.assertEqual(len(task.public_tests), 2, msg=task.id)
            self.assertEqual(len(task.hidden_tests), 5, msg=task.id)
            self.assertEqual(len(task.all_tests), 7, msg=task.id)
            total_tests += len(task.all_tests)
            shapes = {(m.rows, m.cols) for m, _ in task.all_tests}
            self.assertGreaterEqual(
                len(shapes), 3, msg=f"{task.id} must span >= 3 distinct grid shapes, got {shapes}"
            )
        self.assertEqual(total_tests, 42)

    def test_all_reference_solutions_pass_42_of_42(self) -> None:
        for task in l8.SYNTH_TASKS:
            src = l8.REFERENCE_SOLUTIONS[task.id]
            res = l8.evaluate_synth(task.id, src, include_hidden=True)
            self.assertTrue(res["passed"], msg=f"{task.id} failed: {res}")
            self.assertEqual(res["num_passed"], 7)
            self.assertEqual(res["num_total"], 7)
            self.assertIsNone(res["error_type"])

    def test_independent_oracles_agree_with_all_42_tests(self) -> None:
        # sy01 FIR
        for mesh, exp in l8.get_synth_task("sy01_1d_systolic_fir").all_tests:
            assert mesh.init_vals is not None
            weights = list(mesh.init_vals[1])
            xs = [v for _, _, v in sorted(mesh.in_w)]
            self.assertEqual(exp, _ref_fir(weights, xs))

        # sy02 Insertion sort
        for mesh, exp in l8.get_synth_task("sy02_1d_systolic_insertion_sort").all_tests:
            xs = [v for _, _, v in sorted(mesh.in_w)]
            self.assertEqual(exp, sorted(xs))

        # sy03 All-reduce
        for mesh, exp in l8.get_synth_task("sy03_2d_homogeneous_allreduce").all_tests:
            assert mesh.init_vals is not None
            total = sum(sum(r) for r in mesh.init_vals)
            self.assertEqual(exp, [[total] * mesh.cols for _ in range(mesh.rows)])

        # sy04 Matmul South-edge drain
        for mesh, exp in l8.get_synth_task("sy04_2d_systolic_matmul_drain").all_tests:
            n = mesh.rows
            a = [[0] * n for _ in range(n)]
            b = [[0] * n for _ in range(n)]
            for t, r, v in mesh.in_w:
                a[r][t - r] = v
            for t, c, v in mesh.in_n:
                b[t - c][c] = v
            self.assertEqual(exp, _ref_matmul_south_cols(a, b))

        # sy05 LCS
        for mesh, exp in l8.get_synth_task("sy05_2d_systolic_lcs_cardinal").all_tests:
            assert mesh.init_vals is not None
            self.assertEqual(exp, _ref_lcs_from_match_grid(mesh.init_vals))

        # sy06 Maze BFS
        has_unreachable = False
        for mesh, exp in l8.get_synth_task("sy06_2d_maze_bfs_wavefront").all_tests:
            assert mesh.init_vals is not None
            ref = _ref_maze_bfs(mesh.init_vals)
            self.assertEqual(exp, ref)
            if ref == []:
                has_unreachable = True
        self.assertTrue(has_unreachable, "sy06 must include an unreachable maze test")

    def test_trap_naive_1tick_fir_fails_sy01(self) -> None:
        # Classic Kung-Leiserson W2 trap: forwarding x on row 0 with 1 tick/PE (no delay reg)
        # makes x and y travel at the same speed, computing (sum w_k) * x[t] instead of FIR!
        naive_1tick_fir = """
        tile solve {
            tick {
                if (is_n) {
                    if (vw) {
                        send_s(in_w);
                        if (!is_e) { send_e(in_w); }
                    }
                } else {
                    let prod = 0;
                    if (vn) { prod = init_val * in_n; }
                    if (is_w) {
                        if (vn) { send_e(prod); }
                    } else {
                        if (vw) { send_e(in_w + prod); }
                    }
                }
            }
        }
        """
        res = l8.evaluate_synth("sy01_1d_systolic_fir", naive_1tick_fir)
        self.assertFalse(res["passed"])
        self.assertEqual(res["num_passed"], 0)
        self.assertEqual(res["error_type"], "WrongAnswer")

    def test_trap_descending_sort_fails_sy02(self) -> None:
        # Keeping min and passing max East drains in DESCENDING order instead of ascending.
        descending_sort = """
        tile solve {
            reg val = 0;
            tick {
                if (vw) {
                    if (val == 0) { val = in_w; }
                    else if (in_w < val) { send_e(val); val = in_w; }
                    else { send_e(in_w); }
                } else if (val != 0) {
                    send_e(val);
                    val = 0;
                }
            }
        }
        """
        res = l8.evaluate_synth("sy02_1d_systolic_insertion_sort", descending_sort)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "WrongAnswer")

    def test_trap_matmul_emit_and_b_leak_fail_sy04(self) -> None:
        # Using emit is statically rejected with PotetoSystolicBudgetError
        with_emit = """
        tile solve {
            reg acc = 0;
            tick {
                if (vn && vw) {
                    acc = acc + in_n * in_w;
                    emit(acc);
                }
            }
        }
        """
        res_emit = l8.evaluate_synth("sy04_2d_systolic_matmul_drain", with_emit)
        self.assertFalse(res_emit["passed"])
        self.assertEqual(res_emit["error_type"], "PotetoSystolicBudgetError")

        # Forgetting `if (!is_s)` when forwarding B leaks B values into out_s!
        leaky_b = l8.REFERENCE_SOLUTIONS["sy04_2d_systolic_matmul_drain"].replace(
            "if (!is_s) { send_s(in_n); }", "send_s(in_n);"
        )
        res_leak = l8.evaluate_synth("sy04_2d_systolic_matmul_drain", leaky_b)
        self.assertFalse(res_leak["passed"])
        self.assertEqual(res_leak["error_type"], "WrongAnswer")

    def test_trap_naive_lcs_without_nw_diagonal_fails_sy05(self) -> None:
        # Using max(N, W) + 1 on match instead of true NW + 1 overcounts on repeated characters!
        naive_lcs = """
        tile solve {
            reg done = 0;
            tick {
                if (!done) {
                    if (is_n && is_w) {
                        let dp = init_val;
                        if (!is_e) { send_e(dp); }
                        if (!is_s) { send_s(dp); }
                        if (is_s && is_e) { emit(dp); }
                        done = 1;
                    } else if ((is_n && vw) || (is_w && vn) || (vn && vw)) {
                        let dp = max(in_n, in_w) + init_val;
                        if (!is_e) { send_e(dp); }
                        if (!is_s) { send_s(dp); }
                        if (is_s && is_e) { emit(dp); }
                        done = 1;
                    }
                }
            }
        }
        """
        res = l8.evaluate_synth("sy05_2d_systolic_lcs_cardinal", naive_lcs)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "WrongAnswer")

    def test_trap_unvisited_bfs_reemit_fails_sy06(self) -> None:
        # Goal tile without `visited` check emits multiple times when multiple paths arrive!
        buggy_bfs = l8.REFERENCE_SOLUTIONS["sy06_2d_maze_bfs_wavefront"].replace(
            "if (init_val != 1 && visited == 0)", "if (init_val != 1 && (visited == 0 || init_val == 3))"
        )
        res = l8.evaluate_synth("sy06_2d_maze_bfs_wavefront", buggy_bfs)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "WrongAnswer")


# ---------------------------------------------------------------------------
# 5. Tracing Suite (`syt01`..`syt06`), Prompts & `verify_all()`
# ---------------------------------------------------------------------------


class TestTraceTasksAndVerifyAll(unittest.TestCase):
    def test_all_six_trace_tasks(self) -> None:
        self.assertEqual(len(l8.TRACE_TASKS), 6)
        allowed_shapes = {(2, 3), (3, 3), (3, 4)}
        for task in l8.TRACE_TASKS:
            lines = len(task.code.strip().splitlines())
            self.assertGreaterEqual(lines, 15, msg=f"{task.id} too short: {lines}")
            self.assertLessEqual(lines, 28, msg=f"{task.id} too long: {lines}")
            self.assertGreaterEqual(task.mesh.ticks, 6, msg=task.id)
            self.assertLessEqual(task.mesh.ticks, 9, msg=task.id)
            self.assertIn((task.mesh.rows, task.mesh.cols), allowed_shapes, msg=task.id)

            sim_res = ps.simulate_mesh(task.code, task.mesh)
            actual = ps.extract_result(sim_res, task.extractor, task.mesh)
            self.assertTrue(
                ps.strict_equal(actual, task.expected_output),
                msg=f"{task.id}: expected {task.expected_output!r}, got {actual!r}",
            )
            # Ensure expected output is strictly JSON-serializable
            roundtrip = json.loads(json.dumps(task.expected_output))
            self.assertTrue(ps.strict_equal(roundtrip, task.expected_output))

    def test_syt05_sandpile_energy_conservation(self) -> None:
        # In syt05 (all sends are guarded by !is_n/!is_s/!is_w/!is_e), no energy ever leaks off
        # the boundary; for sub-critical total energy (<= 3 * R * C = 36), the mesh reaches
        # quiescence with exact energy conservation (final_total == init_total).
        t5 = l8.get_trace_task("syt05_cellular_diffusion_mesh")
        res_actual = ps.simulate_mesh(t5.code, t5.mesh)
        self.assertEqual(res_actual.out_n + res_actual.out_s + res_actual.out_w + res_actual.out_e, [])

        subcritical_init = (
            (8, 0, 0, 4),
            (0, 4, 0, 0),
            (4, 0, 0, 0),
        )
        init_total = sum(sum(r) for r in subcritical_init)
        quiescent_mesh = ps.MeshSpec(
            rows=3,
            cols=4,
            ticks=20,
            init_vals=subcritical_init,
        )
        res = ps.simulate_mesh(t5.code, quiescent_mesh)
        final_total = sum(sum(r) for r in res.final_regs["energy"])
        self.assertEqual(final_total, init_total)
        self.assertEqual(res.out_n + res.out_s + res.out_w + res.out_e, [])

    def test_prompts_and_lookups(self) -> None:
        for task in l8.SYNTH_TASKS:
            self.assertIs(l8.get_synth_task(task.id), task)
            prompt = l8.build_synth_prompt(task)
            self.assertIn("PotetoSystolic Language Specification", prompt)
            self.assertIn(task.id, prompt)
            self.assertIn(f"max_regs = {task.max_regs}", prompt)
        for task in l8.TRACE_TASKS:
            self.assertIs(l8.get_trace_task(task.id), task)
            prompt = l8.build_trace_prompt(task)
            self.assertIn("PotetoSystolic Language Specification", prompt)
            self.assertIn(task.id, prompt)
            self.assertIn(task.code, prompt)
        with self.assertRaises(KeyError):
            l8.get_synth_task("nonexistent")
        with self.assertRaises(KeyError):
            l8.get_trace_task("nonexistent")

    def test_verify_all_100_percent(self) -> None:
        report = l8.verify_all()
        self.assertEqual(len(report), 12)
        for tid, entry in report.items():
            self.assertTrue(entry["passed"], msg=f"verify_all failed on {tid}: {entry}")


if __name__ == "__main__":
    unittest.main()
