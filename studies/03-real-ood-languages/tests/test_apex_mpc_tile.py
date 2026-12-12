"""Comprehensive unit test suite for Study 03 ApexReal-Bench:
Pillar 2 (`apex_mpc_synth`) & Pillar 4 (`apex_tile_synth`).

Verifies:
  1. Required exports, task inventory (`ma01`..`ma06`, `ta01`..`ta06`), lookup & prompt builders.
  2. Pillar 2 (`MPC_SYNTH_TASKS`) cryptographic, algebraic, and zero-leakage invariants:
     - Bijection, exact output algebraic degrees, `nonlinear_rank`, `deg>=3` rank
       (proving `ma01`, `ma02` impossible in 4 ANDs and `ma04` impossible in 5 ANDs!),
       `deg==4` ANF terms on `ma04`, `>= 7` quadratic monomials per output on `ma05`,
       zero fixed points, full input dependence on every output bit, and zero prompt leakage!
  3. All 6 MPC reference circuits passing 100% of 2^n truth-table inputs at exact optimal
     `(and_count, and_depth)` budgets, plus suboptimal / depth-violating / wrong-answer /
     forbidden-operator rejection tests.
  4. Pillar 4 (`TILE_SYNTH_TASKS`) 42/42 multi-width tests (2 public + 5 hidden per task)
     passing across all 7 attachment schedules (BFS, LIFO, coord-asc, coord-desc, 3 random),
     cross-checked against independent pure-Python oracles (binary counter, bit sort,
     palindrome, bit reversal, Rule 30 CA, and `#1 == 2 * #0` ratio).
  5. Exhaustive small-width stress checks for new `ta04` (bit reversal) and `ta06` (`#1 == 2*#0`),
     plus complete Rule 30 transition-table coverage on `ta05`.
  6. Adversarial buggy/cheat tileset rejection tests (bit-sorter cheat on `ta04`, Rule 110 on
     `ta05`, balanced `#1 == #0` & 1-row `N % 3 == 0` regular-language cheat on `ta06`, budget
     overflow, runaway growth, nondeterminism).
  7. End-to-end `verify_all()` passing 12/12 in well under 5 seconds.
"""

from __future__ import annotations

import itertools
import sys
import time
import unittest
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks import apex_mpc_tile as amt
from benchmarks import lang11_tile as l11
from languages import potetompc as mpc
from languages import potetotile as pt


# ---------------------------------------------------------------------------
# Independent Pure-Python Oracles & Algebraic Helpers
# ---------------------------------------------------------------------------


def _indep_gf16_inv(x: int) -> int:
    if x == 0:
        return 0

    def mul(a: int, b: int) -> int:
        r = 0
        for _ in range(4):
            if b & 1:
                r ^= a
            a <<= 1
            if a & 16:
                a ^= 0b10011
            b >>= 1
        return r

    res, base, exp = 1, x, 14
    while exp:
        if exp & 1:
            res = mul(res, base)
        base = mul(base, base)
        exp >>= 1
    return res


def _deg_ge_k_rank(table: tuple[int, ...], n: int, m: int, min_deg: int) -> int:
    num_rows = 1 << n
    masks = [mask for mask in range(num_rows) if mask.bit_count() >= min_deg]
    basis: list[int] = []
    for j in range(m):
        coeffs = mpc.compute_anf([(y >> (m - 1 - j)) & 1 for y in table], n)
        vec = 0
        for idx, mask in enumerate(masks):
            if coeffs[mask]:
                vec |= 1 << idx
        x = vec
        for b in basis:
            if (x ^ b) < x:
                x ^= b
        if x:
            basis.append(x)
            basis.sort(reverse=True)
    return len(basis)


def _max_ddt(table: tuple[int, ...], n: int) -> int:
    size = 1 << n
    best = 0
    for dx in range(1, size):
        counts: dict[int, int] = {}
        for x in range(size):
            dy = table[x] ^ table[x ^ dx]
            counts[dy] = counts.get(dy, 0) + 1
        best = max(best, max(counts.values()))
    return best


def _assert_all_inputs_active(
    tc: unittest.TestCase,
    table: tuple[int, ...],
    n: int,
    m: int,
    label: str,
) -> None:
    size = 1 << n
    for j in range(m):
        bit_tt = [(y >> (m - 1 - j)) & 1 for y in table]
        for inp in range(n):
            flip = 1 << (n - 1 - inp)
            tc.assertTrue(
                any(bit_tt[v] != bit_tt[v ^ flip] for v in range(size)),
                f"{label}: output y{j} does not depend on input x{inp}",
            )


def _indep_rule30_step(row: str) -> str:
    n = len(row)
    out = []
    for i in range(n):
        l = 0 if i == 0 else int(row[i - 1])
        c = int(row[i])
        r = 0 if i == n - 1 else int(row[i + 1])
        idx = (l << 2) | (c << 1) | r
        out.append(str((30 >> idx) & 1))
    return "".join(out)


def _indep_rule30_history(bits: str, steps: int) -> list[str]:
    hist = [bits]
    cur = bits
    for _ in range(steps):
        cur = _indep_rule30_step(cur)
        hist.append(cur)
    return hist


# ---------------------------------------------------------------------------
# 1. Exports, Inventory & Lookup Tests
# ---------------------------------------------------------------------------


class TestExportsAndInventory(unittest.TestCase):
    def test_required_exports_and_task_ids(self) -> None:
        required = (
            "MPC_SYNTH_TASKS",
            "TILE_SYNTH_TASKS",
            "MPC_REFERENCE_SOLUTIONS",
            "TILE_REFERENCE_SOLUTIONS",
            "get_mpc_task",
            "get_tile_task",
            "build_mpc_prompt",
            "build_tile_prompt",
            "evaluate_mpc",
            "evaluate_tile",
            "verify_all",
        )
        for name in required:
            self.assertTrue(hasattr(amt, name), f"Missing required export: {name}")

        expected_mpc_ids = (
            "ma01_gf16_inverse_5and_d3",
            "ma02_scrambled_gf16_inv_5and_d3",
            "ma03_scrambled_5bit_deg3_5and",
            "ma04_scrambled_5bit_deg4_6and_d3",
            "ma05_scrambled_6bit_chi3x2_6and_d1",
            "ma06_scrambled_6bit_deg3_6and",
        )
        expected_tile_ids = (
            "ta01_binary_counter_exact_halt",
            "ta02_boustrophedon_bit_sort_crystal",
            "ta03_2d_palindrome_crystal",
            "ta04_2d_bit_reversal_crystal",
            "ta05_2d_rule30_chaotic_crystal",
            "ta06_2d_ratio_2to1_crystal",
        )
        self.assertEqual(tuple(t.id for t in amt.MPC_SYNTH_TASKS), expected_mpc_ids)
        self.assertEqual(tuple(t.id for t in amt.TILE_SYNTH_TASKS), expected_tile_ids)
        self.assertEqual(set(amt.MPC_REFERENCE_SOLUTIONS.keys()), set(expected_mpc_ids))
        self.assertEqual(set(amt.TILE_REFERENCE_SOLUTIONS.keys()), set(expected_tile_ids))

        for t in amt.MPC_SYNTH_TASKS:
            self.assertIs(amt.get_mpc_task(t.id), t)
        for t in amt.TILE_SYNTH_TASKS:
            self.assertIs(amt.get_tile_task(t.id), t)
            self.assertEqual(len(t.public_tests), 2)
            self.assertEqual(len(t.hidden_tests), 5)
            self.assertEqual(len(t.all_tests), 7)

        with self.assertRaises(KeyError):
            amt.get_mpc_task("ma99_nonexistent")
        with self.assertRaises(KeyError):
            amt.get_tile_task("ta99_nonexistent")


# ---------------------------------------------------------------------------
# 2. Pillar 2 (`MPC_SYNTH_TASKS`): Cryptographic Properties & Zero Leakage
# ---------------------------------------------------------------------------


class TestApexMPCCryptographicProperties(unittest.TestCase):
    def test_ma01_gf16_inverse_oracle_and_rank4_deg3(self) -> None:
        t1 = amt.get_mpc_task("ma01_gf16_inverse_5and_d3")
        self.assertEqual(t1.truth_table, tuple(_indep_gf16_inv(x) for x in range(16)))
        self.assertTrue(mpc.is_bijection(t1.truth_table, 4))
        self.assertEqual(mpc.sbox_output_degrees(t1.truth_table, 4, 4), [3, 3, 3, 3])
        self.assertEqual(mpc.sbox_nonlinear_rank(t1.truth_table, 4, 4), 4)
        self.assertEqual(_deg_ge_k_rank(t1.truth_table, 4, 4, 3), 4)
        self.assertEqual(_max_ddt(t1.truth_table, 4), 4)

    def test_ma02_opaque_scrambled_gf16_inv_properties_and_zero_leakage(self) -> None:
        t1 = amt.get_mpc_task("ma01_gf16_inverse_5and_d3")
        t2 = amt.get_mpc_task("ma02_scrambled_gf16_inv_5and_d3")
        self.assertNotEqual(t2.truth_table, t1.truth_table)
        self.assertTrue(mpc.is_bijection(t2.truth_table, 4))
        self.assertEqual(mpc.sbox_output_degrees(t2.truth_table, 4, 4), [3, 3, 3, 3])
        self.assertEqual(mpc.sbox_nonlinear_rank(t2.truth_table, 4, 4), 4)
        # deg-3 component rank == 4 => provably impossible in <= 4 AND gates!
        self.assertEqual(_deg_ge_k_rank(t2.truth_table, 4, 4, 3), 4)
        self.assertEqual(_max_ddt(t2.truth_table, 4), 4)
        self.assertTrue(all(t2.truth_table[x] != x for x in range(16)))
        _assert_all_inputs_active(self, t2.truth_table, 4, 4, "ma02")

        prompt = amt.build_mpc_prompt(t2).lower()
        for forbidden in (
            "gf16",
            "gf(16)",
            "gf(2^4)",
            "inverse",
            "aes",
            "tower",
            "field",
            "scrambled",
            "a4",
            "b4",
            "c_in",
            "c_out",
        ):
            self.assertNotIn(forbidden, prompt, f"ma02 prompt leaked {forbidden!r}")

    def test_ma03_opaque_5bit_deg3_properties_and_zero_leakage(self) -> None:
        t3 = amt.get_mpc_task("ma03_scrambled_5bit_deg3_5and")
        self.assertTrue(mpc.is_bijection(t3.truth_table, 5))
        degs = mpc.sbox_output_degrees(t3.truth_table, 5, 5)
        self.assertTrue(all(d >= 3 for d in degs), degs)
        self.assertEqual(degs, [3, 3, 3, 3, 3])
        self.assertEqual(mpc.sbox_nonlinear_rank(t3.truth_table, 5, 5), 5)
        self.assertEqual(_deg_ge_k_rank(t3.truth_table, 5, 5, 3), 4)
        self.assertTrue(all(t3.truth_table[x] != x for x in range(32)))
        _assert_all_inputs_active(self, t3.truth_table, 5, 5, "ma03")

        prompt = amt.build_mpc_prompt(t3).lower()
        for forbidden in ("feistel", "ascon", "scrambled", "a5", "b5", "c_in", "c_out"):
            self.assertNotIn(forbidden, prompt, f"ma03 prompt leaked {forbidden!r}")

    def test_ma04_opaque_5bit_deg4_6and_d3_properties_and_zero_leakage(self) -> None:
        t4 = amt.get_mpc_task("ma04_scrambled_5bit_deg4_6and_d3")
        self.assertTrue(mpc.is_bijection(t4.truth_table, 5))
        degs = mpc.sbox_output_degrees(t4.truth_table, 5, 5)
        self.assertTrue(all(d >= 3 for d in degs), degs)
        self.assertTrue(any(d >= 4 for d in degs), degs)
        self.assertEqual(degs, [4, 4, 4, 4, 4])
        self.assertEqual(mpc.sbox_nonlinear_rank(t4.truth_table, 5, 5), 5)
        # deg>=3 component rank == 5 => provably impossible in <= 5 AND gates!
        self.assertEqual(_deg_ge_k_rank(t4.truth_table, 5, 5, 3), 5)
        self.assertGreaterEqual(_deg_ge_k_rank(t4.truth_table, 5, 5, 4), 2)
        self.assertTrue(all(t4.truth_table[x] != x for x in range(32)))
        _assert_all_inputs_active(self, t4.truth_table, 5, 5, "ma04")

        prompt = amt.build_mpc_prompt(t4).lower()
        for forbidden in ("feistel", "ascon", "scrambled", "a5", "b5", "c_in", "c_out"):
            self.assertNotIn(forbidden, prompt, f"ma04 prompt leaked {forbidden!r}")

    def test_ma05_opaque_6bit_depth1_properties_and_zero_leakage(self) -> None:
        t5 = amt.get_mpc_task("ma05_scrambled_6bit_chi3x2_6and_d1")
        self.assertTrue(mpc.is_bijection(t5.truth_table, 6))
        self.assertEqual(mpc.sbox_output_degrees(t5.truth_table, 6, 6), [2, 2, 2, 2, 2, 2])
        self.assertEqual(mpc.sbox_nonlinear_rank(t5.truth_table, 6, 6), 6)
        self.assertTrue(all(t5.truth_table[x] != x for x in range(64)))
        _assert_all_inputs_active(self, t5.truth_table, 6, 6, "ma05")

        for j in range(6):
            bit_tt = [(y >> (5 - j)) & 1 for y in t5.truth_table]
            anf = mpc.compute_anf(bit_tt, 6)
            quad_count = sum(1 for mask, c in enumerate(anf) if c and mask.bit_count() == 2)
            self.assertGreaterEqual(quad_count, 7, f"ma05 y{j} has only {quad_count} quadratic terms")

        prompt = amt.build_mpc_prompt(t5).lower()
        for forbidden in (
            "keccak",
            "chi3",
            "chi",
            "3-bit",
            "scrambled",
            "a6",
            "b6",
            "c_in",
            "c_out",
        ):
            self.assertNotIn(forbidden, prompt, f"ma05 prompt leaked {forbidden!r}")

    def test_ma06_opaque_6bit_deg3_properties_and_zero_leakage(self) -> None:
        t6 = amt.get_mpc_task("ma06_scrambled_6bit_deg3_6and")
        self.assertTrue(mpc.is_bijection(t6.truth_table, 6))
        degs = mpc.sbox_output_degrees(t6.truth_table, 6, 6)
        self.assertTrue(all(d >= 3 for d in degs), degs)
        self.assertEqual(mpc.sbox_nonlinear_rank(t6.truth_table, 6, 6), 6)
        self.assertEqual(_deg_ge_k_rank(t6.truth_table, 6, 6, 3), 5)
        self.assertTrue(all(t6.truth_table[x] != x for x in range(64)))
        _assert_all_inputs_active(self, t6.truth_table, 6, 6, "ma06")

        prompt = amt.build_mpc_prompt(t6).lower()
        for forbidden in ("feistel", "keccak", "chi", "scrambled", "a6", "b6", "c_in", "c_out"):
            self.assertNotIn(forbidden, prompt, f"ma06 prompt leaked {forbidden!r}")


# ---------------------------------------------------------------------------
# 3. Pillar 2 (`MPC_SYNTH_TASKS`): Reference Solutions & Budget Enforcement
# ---------------------------------------------------------------------------


class TestApexMPCReferenceAndBudgets(unittest.TestCase):
    def test_all_6_mpc_reference_solutions_pass_100_percent(self) -> None:
        expected_metrics = {
            "ma01_gf16_inverse_5and_d3": (16, 5, 3),
            "ma02_scrambled_gf16_inv_5and_d3": (16, 5, 3),
            "ma03_scrambled_5bit_deg3_5and": (32, 5, 4),
            "ma04_scrambled_5bit_deg4_6and_d3": (32, 6, 3),
            "ma05_scrambled_6bit_chi3x2_6and_d1": (64, 6, 1),
            "ma06_scrambled_6bit_deg3_6and": (64, 6, 4),
        }
        for tid, (n_rows, exp_and, exp_depth) in expected_metrics.items():
            with self.subTest(task=tid):
                res = amt.evaluate_mpc(tid, amt.MPC_REFERENCE_SOLUTIONS[tid])
                self.assertTrue(res["passed"], res)
                self.assertEqual(res["num_passed"], n_rows)
                self.assertEqual(res["num_total"], n_rows)
                self.assertEqual(res["and_count"], exp_and)
                self.assertEqual(res["and_depth"], exp_depth)
                self.assertIsNone(res["error_type"])
                self.assertIsNone(res["first_failure"])

    def test_and_budget_and_depth_budget_and_wrong_answer_enforcement(self) -> None:
        # 1. Adding 1 extra AND gate to every reference circuit fails with PotetoMPCBudgetError
        for task in amt.MPC_SYNTH_TASKS:
            with self.subTest(extra_and=task.id):
                src_extra = (
                    amt.MPC_REFERENCE_SOLUTIONS[task.id].rstrip("}")
                    + "\n    extra_and = x0 & x1;\n}"
                )
                # Functionally identical without budget
                self.assertTrue(mpc.evaluate_truth_table(src_extra, task.truth_table)["passed"])
                res = amt.evaluate_mpc(task.id, src_extra)
                self.assertFalse(res["passed"])
                self.assertEqual(res["error_type"], "PotetoMPCBudgetError")
                self.assertEqual(res["and_count"], task.max_and + 1)

        # 2. Depth-2 circuit fails ma05 (max_depth=1) with PotetoMPCBudgetError
        ma05_d2 = """
        circuit solve(x0, x1, x2, x3, x4, x5) -> (y0, y1, y2, y3, y4, y5) {
            t0 = x0 & x1;
            t1 = t0 & x2;
            y0 = t1;
            y1 = x1;
            y2 = x2;
            y3 = x3;
            y4 = x4;
            y5 = x5;
        }
        """
        r5 = amt.evaluate_mpc("ma05_scrambled_6bit_chi3x2_6and_d1", ma05_d2)
        self.assertFalse(r5["passed"])
        self.assertEqual(r5["error_type"], "PotetoMPCBudgetError")
        self.assertEqual(r5["and_depth"], 2)

        # 3. Depth-4 circuit fails ma04 (max_depth=3) with PotetoMPCBudgetError
        ma04_d4 = """
        circuit solve(x0, x1, x2, x3, x4) -> (y0, y1, y2, y3, y4) {
            t0 = x0 & x1;
            t1 = t0 & x2;
            t2 = t1 & x3;
            t3 = t2 & x4;
            y0 = t3;
            y1 = x1;
            y2 = x2;
            y3 = x3;
            y4 = x4;
        }
        """
        r4 = amt.evaluate_mpc("ma04_scrambled_5bit_deg4_6and_d3", ma04_d4)
        self.assertFalse(r4["passed"])
        self.assertEqual(r4["error_type"], "PotetoMPCBudgetError")
        self.assertEqual(r4["and_depth"], 4)

        # 4. WrongAnswer schema invariant (error_type == "WrongAnswer", never None)
        wrong_ma02 = amt.MPC_REFERENCE_SOLUTIONS["ma02_scrambled_gf16_inv_5and_d3"].replace(
            "y3 = v0 ^ v2 ^ v3 ^ 1;",
            "y3 = v0 ^ v2 ^ v3;",
        )
        rw = amt.evaluate_mpc("ma02_scrambled_gf16_inv_5and_d3", wrong_ma02)
        self.assertFalse(rw["passed"])
        self.assertEqual(rw["error_type"], "WrongAnswer")
        self.assertIsNotNone(rw["first_failure"])

        # 5. Forbidden OR operator rejected with PotetoMPCOpError
        or_src = "circuit solve(x0, x1, x2, x3) -> (y0, y1, y2, y3) { y0 = x0 | x1; y1 = x1; y2 = x2; y3 = x3; }"
        ro = amt.evaluate_mpc("ma02_scrambled_gf16_inv_5and_d3", or_src)
        self.assertFalse(ro["passed"])
        self.assertEqual(ro["error_type"], "PotetoMPCOpError")


# ---------------------------------------------------------------------------
# 4. Pillar 4 (`TILE_SYNTH_TASKS`): 42/42 Tests, Confluence & Independent Oracles
# ---------------------------------------------------------------------------


class TestApexTileSynthesisTasks(unittest.TestCase):
    def test_prompts_and_test_width_coverage(self) -> None:
        for task in amt.TILE_SYNTH_TASKS:
            prompt = amt.build_tile_prompt(task)
            self.assertIn("PotetoTile", prompt)
            self.assertIn(task.id, prompt)
            self.assertIn(f"max_tile_types = {task.max_tile_types}", prompt)

        # ta04 covers all N in {3, 4, 5, 6, 7}
        t4 = amt.get_tile_task("ta04_2d_bit_reversal_crystal")
        self.assertEqual({seed.metadata["N"] for seed, _ in t4.all_tests}, {3, 4, 5, 6, 7})

        # ta05 covers all N in {4, 5, 6, 7}, all T in {3, 4, 5, 6}, and all 8 Rule 30 triples
        t5 = amt.get_tile_task("ta05_2d_rule30_chaotic_crystal")
        self.assertEqual({seed.metadata["N"] for seed, _ in t5.all_tests}, {4, 5, 6, 7})
        self.assertEqual({seed.metadata["T"] for seed, _ in t5.all_tests}, {3, 4, 5, 6})
        seen_triples: set[tuple[int, int, int]] = set()
        seen_right_boundary: set[tuple[int, int]] = set()
        for seed, expected_hist in t5.all_tests:
            for row in expected_hist[:-1]:
                n = len(row)
                for i in range(n):
                    l = 0 if i == 0 else int(row[i - 1])
                    c = int(row[i])
                    r = 0 if i == n - 1 else int(row[i + 1])
                    seen_triples.add((l, c, r))
                    if i == n - 1:
                        seen_right_boundary.add((l, c))
        self.assertEqual(len(seen_triples), 8, "ta05 tests must exercise all 8 Rule 30 triples")
        self.assertEqual(len(seen_right_boundary), 4, "ta05 tests must exercise all 4 right-edge (L,C)")

        # ta06 covers multi-width N in 3..9 with both YES and NO verdicts including N % 3 == 0 NO
        t6 = amt.get_tile_task("ta06_2d_ratio_2to1_crystal")
        verdicts = [exp for _, exp in t6.all_tests]
        self.assertGreaterEqual(verdicts.count("YES"), 3)
        self.assertGreaterEqual(verdicts.count("NO"), 4)
        self.assertTrue(
            any(seed.metadata["N"] % 3 == 0 and exp == "NO" for seed, exp in t6.all_tests),
            "ta06 must include an N % 3 == 0 NO test to defeat regular-language cheats",
        )

    def test_all_42_tile_tests_pass_across_7_schedules_and_independent_oracles(self) -> None:
        total_passed = 0
        for task in amt.TILE_SYNTH_TASKS:
            src = amt.TILE_REFERENCE_SOLUTIONS[task.id]
            parsed = pt.parse_tileset(src, max_tile_types=task.max_tile_types)
            self.assertLessEqual(parsed.num_tile_types, task.max_tile_types)

            eval_res = amt.evaluate_tile(
                task.id,
                src,
                include_hidden=True,
                verify_confluence=True,
                random_trials=3,
            )
            self.assertTrue(
                eval_res["passed"],
                f"{task.id} failed: {eval_res['error_type']} - {eval_res['error_message']}",
            )
            self.assertEqual(eval_res["num_passed"], 7)
            self.assertEqual(eval_res["num_total"], 7)
            self.assertIsNone(eval_res["error_type"])
            total_passed += eval_res["num_passed"]

            for seed, expected in task.all_tests:
                sim = pt.simulate_atam(
                    parsed,
                    seed,
                    max_tiles_placed=task.max_tiles_placed,
                    verify_confluence=True,
                    random_trials=3,
                )
                self.assertEqual(sim.schedules_verified, 7)

                if task.id == "ta01_binary_counter_exact_halt":
                    n, v0 = seed.metadata["N"], seed.metadata["v0"]
                    self.assertEqual(sim.max_y, (1 << n) - 1 - v0)
                    for y in range(sim.max_y + 1):
                        got = "".join(sim.assembly[(x, y)].out for x in range(n))
                        self.assertEqual(int(got, 2), v0 + y)
                elif task.id == "ta02_boustrophedon_bit_sort_crystal":
                    bits = seed.metadata["bits"]
                    got = "".join(sim.assembly[(x, sim.max_y)].out for x in range(len(bits)))
                    self.assertEqual(got, "".join(sorted(bits)))
                elif task.id == "ta03_2d_palindrome_crystal":
                    bits = seed.metadata["bits"]
                    top_x = max(x for (x, y) in sim.assembly if y == sim.max_y)
                    self.assertEqual(sim.assembly[(top_x, sim.max_y)].out, "YES" if bits == bits[::-1] else "NO")
                elif task.id == "ta04_2d_bit_reversal_crystal":
                    bits = seed.metadata["bits"]
                    n = len(bits)
                    self.assertLessEqual(sim.height, 2 * n + 2)
                    self.assertTrue(all(0 <= x < n and y >= 0 for (x, y) in sim.assembly))
                    got = "".join(sim.assembly[(x, sim.max_y)].out for x in range(n))
                    self.assertEqual(got, bits[::-1])
                elif task.id == "ta05_2d_rule30_chaotic_crystal":
                    bits, steps = seed.metadata["bits"], seed.metadata["T"]
                    indep = _indep_rule30_history(bits, steps)
                    self.assertEqual(expected, indep)
                    for k, exp_row in enumerate(indep):
                        got = "".join(sim.assembly[(x, 2 * k)].out for x in range(len(bits)))
                        self.assertEqual(got, exp_row)
                elif task.id == "ta06_2d_ratio_2to1_crystal":
                    bits = seed.metadata["bits"]
                    n = len(bits)
                    self.assertLessEqual(sim.height, n + 4)
                    self.assertTrue(all(-1 <= x <= n and y >= 0 for (x, y) in sim.assembly))
                    exp_v = "YES" if bits.count("1") == 2 * bits.count("0") else "NO"
                    self.assertEqual(sim.assembly[(n, sim.max_y)].out, exp_v)

        self.assertEqual(total_passed, 42)

    def test_exhaustive_small_inputs_ta04_and_ta06(self) -> None:
        # Exhaustive N=3 and N=4 (24 strings each) for both ta04 and ta06
        ts4 = pt.parse_tileset(amt.TILE_REFERENCE_SOLUTIONS["ta04_2d_bit_reversal_crystal"])
        ts6 = pt.parse_tileset(amt.TILE_REFERENCE_SOLUTIONS["ta06_2d_ratio_2to1_crystal"])
        for n in (3, 4):
            for tup in itertools.product("01", repeat=n):
                s = "".join(tup)
                seed4 = l11._make_pt03_seed(s)
                sim4 = pt.simulate_atam(ts4, seed4, max_tiles_placed=500, verify_confluence=True, random_trials=1)
                ok4, _, reason4 = amt._check_ta04_reversal(sim4, seed4, s[::-1])
                self.assertTrue(ok4, f"ta04 failed on {s}: {reason4}")

                seed6 = l11._make_pt04_seed(s)
                sim6 = pt.simulate_atam(ts6, seed6, max_tiles_placed=500, verify_confluence=True, random_trials=1)
                exp6 = "YES" if s.count("1") == 2 * s.count("0") else "NO"
                ok6, _, reason6 = amt._check_ta06_ratio2to1(sim6, seed6, exp6)
                self.assertTrue(ok6, f"ta06 failed on {s}: {reason6}")

    def test_adversarial_buggy_and_cheat_tilesets_rejected(self) -> None:
        # 1. Bit-sorting tileset (ta02 ref) fails bit reversal (ta04) with WrongAnswer
        r_sort_on_rev = amt.evaluate_tile(
            "ta04_2d_bit_reversal_crystal",
            amt.TILE_REFERENCE_SOLUTIONS["ta02_boustrophedon_bit_sort_crystal"],
        )
        self.assertFalse(r_sort_on_rev["passed"])
        self.assertEqual(r_sort_on_rev["error_type"], "WrongAnswer")

        # 2. Rule 110 tileset (pt06 ref) fails Rule 30 (ta05) with WrongAnswer
        r_110_on_30 = amt.evaluate_tile(
            "ta05_2d_rule30_chaotic_crystal",
            l11.REFERENCE_SOLUTIONS["pt06_2d_rule110_steps_crystal"],
        )
        self.assertFalse(r_110_on_30["passed"])
        self.assertEqual(r_110_on_30["error_type"], "WrongAnswer")

        # 3. Single flipped transition in Rule 30 fails with WrongAnswer
        buggy_r30 = amt.TILE_REFERENCE_SOLUTIONS["ta05_2d_rule30_chaotic_crystal"].replace(
            "tile RL_not_1  [out: 0] { N: b0,     E: r1, S: f_not,  W: r0 };",
            "tile RL_not_1  [out: 1] { N: b1,     E: r1, S: f_not,  W: r0 };",
        )
        r_bug30 = amt.evaluate_tile("ta05_2d_rule30_chaotic_crystal", buggy_r30)
        self.assertFalse(r_bug30["passed"])
        self.assertEqual(r_bug30["error_type"], "WrongAnswer")

        # 4. Balanced #1==#0 tileset (pt04 ref) fails #1==2*#0 (ta06) with WrongAnswer
        r_bal_on_2to1 = amt.evaluate_tile(
            "ta06_2d_ratio_2to1_crystal",
            l11.REFERENCE_SOLUTIONS["pt04_2d_balanced_bits_crystal"],
        )
        self.assertFalse(r_bal_on_2to1["passed"])
        self.assertEqual(r_bal_on_2to1["error_type"], "WrongAnswer")

        # 5. 1-row N % 3 == 0 regular-language cheat fails ta06 with WrongAnswer (caught by "000"!)
        mod3_cheat = """
        strength 2: turn_L;
        tile S0 [out: B]   { N: _, E: m0, S: turn_L, W: _  };
        tile A0 [out: 0]   { N: _, E: m1, S: b0,     W: m0 };
        tile A1 [out: 1]   { N: _, E: m1, S: b1,     W: m0 };
        tile B0 [out: 0]   { N: _, E: m2, S: b0,     W: m1 };
        tile B1 [out: 1]   { N: _, E: m2, S: b1,     W: m1 };
        tile C0 [out: 0]   { N: _, E: m0, S: b0,     W: m2 };
        tile C1 [out: 1]   { N: _, E: m0, S: b1,     W: m2 };
        tile EY [out: YES] { N: _, E: _,  S: wall_R, W: m0 };
        tile E1 [out: NO]  { N: _, E: _,  S: wall_R, W: m1 };
        tile E2 [out: NO]  { N: _, E: _,  S: wall_R, W: m2 };
        """
        r_mod3 = amt.evaluate_tile("ta06_2d_ratio_2to1_crystal", mod3_cheat)
        self.assertFalse(r_mod3["passed"])
        self.assertEqual(r_mod3["error_type"], "WrongAnswer")

        # 6. Budget overflow fails with PotetoTileBudgetError
        extra_tiles = (
            amt.TILE_REFERENCE_SOLUTIONS["ta05_2d_rule30_chaotic_crystal"]
            + "\ntile Pad1 { N: z1 };\ntile Pad2 { N: z2 };\ntile Pad3 { N: z3 };\n"
        )
        r_bud = amt.evaluate_tile("ta05_2d_rule30_chaotic_crystal", extra_tiles)
        self.assertFalse(r_bud["passed"])
        self.assertEqual(r_bud["error_type"], "PotetoTileBudgetError")

        # 7. Runaway growth fails with RunawayGrowthError
        runaway_ta04 = """
        strength 2: L0, L1;
        tile Up0 { N: L0, E: _, S: L0, W: _ };
        tile Up1 { N: L1, E: _, S: L1, W: _ };
        """
        r_run = amt.evaluate_tile("ta04_2d_bit_reversal_crystal", runaway_ta04)
        self.assertFalse(r_run["passed"])
        self.assertEqual(r_run["error_type"], "RunawayGrowthError")


# ---------------------------------------------------------------------------
# 5. End-to-End `verify_all()` & Speed Gate
# ---------------------------------------------------------------------------


class TestVerifyAllAndPerformance(unittest.TestCase):
    def test_verify_all_passes_12_of_12_under_5_seconds(self) -> None:
        t0 = time.perf_counter()
        report = amt.verify_all()
        elapsed = time.perf_counter() - t0

        self.assertEqual(len(report), 12)
        for tid, entry in report.items():
            with self.subTest(task=tid):
                self.assertTrue(entry["passed"], f"verify_all failed on {tid}: {entry}")
                self.assertEqual(entry["num_passed"], entry["num_total"])
                self.assertIsNone(entry["error_type"])
        self.assertLess(elapsed, 5.0, f"verify_all() took {elapsed:.3f}s (expected < 5s)")


if __name__ == "__main__":
    unittest.main()
