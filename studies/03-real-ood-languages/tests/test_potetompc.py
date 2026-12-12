"""Comprehensive unit test suite for Study 03 Real Language #10 (`PotetoMPC`).

Verifies:
  1. Lexer, parser, comments, single- and multi-output syntax, operator precedence & associativity.
  2. Forbidden operator rejection (`|`, `||`, `&&`, `+`, `*`, comparisons -> `PotetoMPCOpError`).
  3. Strict SSA checks (re-assigning inputs/wires, undefined/cyclic wires, missing outputs, arity).
  4. Exact `AND`-count & `AND`-depth accounting and `PotetoMPCBudgetError` enforcement.
  5. Bit-parallel 2^n truth-table verifier correctness (big-endian), speed at n=12, and
     Study 01/02/03 `WrongAnswer` schema invariant (`error_type == "WrongAnswer"`, never None).
  6. Spec worked examples (1-AND MUX, 1-AND Full Adder).
  7. ANF algebraic degree, bijection, nonlinear rank, input-dependence, and prompt non-leakage
     properties for `mpc04`, `mpc05` (full deg 3 on all 4 outputs), and `mpc06` (deg 2 bijection).
  8. All 6 reference solutions (`mpc01`..`mpc06`) vs independent pure-Python oracles within exact
     `max_and` and `max_depth` budgets.
  9. Suboptimal / naive circuits (4-AND & 5-AND Majority-5, depth-4 E_2^6, 6-AND/9-AND GF(2^4)
     inverse, 5-AND S_fresh4, depth-2 / 6-AND S_fresh5) fail with `PotetoMPCBudgetError`.
 10. `verify_all()` passes 100%.
"""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks import lang10_mpc as l10
from languages import potetompc as mpc


# ---------------------------------------------------------------------------
# Independent Pure-Python Oracles
# ---------------------------------------------------------------------------


def _oracle_gf16_inv(x: int) -> int:
    if x == 0:
        return 0
    # Compute x^14 in GF(2)[z] / (z^4 + z + 1) by repeated squaring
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

    res = 1
    base = x
    exp = 14
    while exp:
        if exp & 1:
            res = mul(res, base)
        base = mul(base, base)
        exp >>= 1
    return res


def _f2_rank(rows: list[int]) -> int:
    basis: list[int] = []
    for r in rows:
        x = r
        for b in basis:
            if (x ^ b) < x:
                x ^= b
        if x:
            basis.append(x)
            basis.sort(reverse=True)
    return len(basis)


# ---------------------------------------------------------------------------
# 1. Lexer, Parser, Operator & Strict SSA Tests
# ---------------------------------------------------------------------------


class TestParserOpsAndSSA(unittest.TestCase):
    def test_comments_shorthand_and_precedence(self) -> None:
        src = """
        // Leading comment
        /* Block
           comment */
        circuit solve(x0, x1, x2) -> y0 {
            // Precedence: ! and ~ bind tighter than &, which binds tighter than ^
            t0 = !x0 & ~x1 ^ x2;
            t1 = !!x0 ^ 0 ^ 1;
            y0 = t0 ^ t1;
        }
        """
        stats = mpc.check_circuit(src, num_inputs=3, num_outputs=1)
        self.assertEqual(stats.and_count, 1)
        self.assertEqual(stats.and_depth, 1)
        self.assertEqual(stats.xor_count, 4)
        self.assertEqual(stats.not_count, 4)
        table, _ = mpc.simulate_truth_table(src)
        for v in range(8):
            x0, x1, x2 = (v >> 2) & 1, (v >> 1) & 1, v & 1
            expected = (((x0 ^ 1) & (x1 ^ 1)) ^ x2) ^ (x0 ^ 0 ^ 1)
            self.assertEqual(table[v], expected)

    def test_parenthesized_single_output_and_multi_output(self) -> None:
        src1 = "circuit solve(x0, x1) -> (y0) { y0 = x0 ^ x1; }"
        src2 = "circuit solve(x0, x1) -> y0 { y0 = x0 ^ x1; }"
        t1, s1 = mpc.simulate_truth_table(src1)
        t2, s2 = mpc.simulate_truth_table(src2)
        self.assertEqual(t1, t2)
        self.assertEqual(s1.num_outputs, 1)
        self.assertEqual(s2.num_outputs, 1)

    def test_forbidden_or_operator_rejected(self) -> None:
        for bad_op in ("|", "||", "&&", "+", "*", "==", "!=", "?"):
            src = f"circuit solve(x0, x1) -> y0 {{ y0 = x0 {bad_op} x1; }}"
            with self.subTest(op=bad_op):
                with self.assertRaises(mpc.PotetoMPCOpError) as ctx:
                    mpc.compile_circuit(src)
                if bad_op in ("|", "||"):
                    self.assertIn("a ^ b ^ (a & b)", str(ctx.exception))

    def test_invalid_constants_and_syntax_rejected(self) -> None:
        for bad_src in (
            "circuit solve(x0) -> y0 { y0 = x0 ^ 2; }",
            "circuit solve(x0) -> y0 { y0 = x0 ^ 0x1; }",
            "circuit solve(x0) -> y0 { let y0 = x0; }",
            "circuit solve(x0) -> y0 { return x0; }",
            "circuit solve(x0) -> y0 { y0 = x0 }",
            "circuit solve(x0) -> y0 { /* unterminated",
        ):
            with self.subTest(src=bad_src):
                with self.assertRaises(mpc.PotetoMPCParseError):
                    mpc.compile_circuit(bad_src)

    def test_ssa_reassignment_input_and_wire_rejected(self) -> None:
        reassign_input = """
        circuit solve(x0, x1) -> y0 {
            x0 = x0 ^ x1;
            y0 = x0;
        }
        """
        with self.assertRaises(mpc.PotetoMPCSsaError):
            mpc.compile_circuit(reassign_input)

        reassign_wire = """
        circuit solve(x0, x1) -> y0 {
            t0 = x0 ^ x1;
            t0 = t0 & x1;
            y0 = t0;
        }
        """
        with self.assertRaises(mpc.PotetoMPCSsaError):
            mpc.compile_circuit(reassign_wire)

    def test_ssa_undefined_cycle_and_missing_output_rejected(self) -> None:
        undef_src = "circuit solve(x0) -> y0 { y0 = x0 ^ z9; }"
        with self.assertRaises(mpc.PotetoMPCSsaError):
            mpc.compile_circuit(undef_src)

        forward_src = """
        circuit solve(x0, x1) -> y0 {
            y0 = t0 ^ x0;
            t0 = x0 & x1;
        }
        """
        with self.assertRaises(mpc.PotetoMPCSsaError):
            mpc.compile_circuit(forward_src)

        self_cycle_src = """
        circuit solve(x0) -> y0 {
            t0 = t0 ^ x0;
            y0 = t0;
        }
        """
        with self.assertRaises(mpc.PotetoMPCSsaError):
            mpc.compile_circuit(self_cycle_src)

        missing_out_src = """
        circuit solve(x0, x1) -> (y0, y1) {
            y0 = x0 ^ x1;
        }
        """
        with self.assertRaises(mpc.PotetoMPCSsaError):
            mpc.compile_circuit(missing_out_src)

        dup_in_src = "circuit solve(x0, x0) -> y0 { y0 = x0; }"
        with self.assertRaises(mpc.PotetoMPCSsaError):
            mpc.compile_circuit(dup_in_src)

        overlap_io_src = "circuit solve(x0, x1) -> (x0, y1) { y1 = x1; }"
        with self.assertRaises(mpc.PotetoMPCSsaError):
            mpc.compile_circuit(overlap_io_src)

        wrong_name_src = "circuit other(x0) -> y0 { y0 = x0; }"
        with self.assertRaises(mpc.PotetoMPCSsaError):
            mpc.compile_circuit(wrong_name_src, circuit_name="solve")

        wrong_arity_src = "circuit solve(x0, x1) -> y0 { y0 = x0 ^ x1; }"
        with self.assertRaises(mpc.PotetoMPCSsaError):
            mpc.compile_circuit(wrong_arity_src, num_inputs=3)


# ---------------------------------------------------------------------------
# 2. Exact AND-Count, AND-Depth & Budget Enforcement Tests
# ---------------------------------------------------------------------------


class TestCostAndDepthAccounting(unittest.TestCase):
    def test_associativity_depth_difference(self) -> None:
        # Left-associative `x0 & x1 & x2 & x3` = (((x0 & x1) & x2) & x3): 3 ANDs, depth 3
        linear_chain = "circuit solve(x0, x1, x2, x3) -> y0 { y0 = x0 & x1 & x2 & x3; }"
        st_lin = mpc.check_circuit(linear_chain)
        self.assertEqual(st_lin.and_count, 3)
        self.assertEqual(st_lin.and_depth, 3)

        # Balanced `(x0 & x1) & (x2 & x3)`: 3 ANDs, depth 2
        balanced = "circuit solve(x0, x1, x2, x3) -> y0 { y0 = (x0 & x1) & (x2 & x3); }"
        st_bal = mpc.check_circuit(balanced)
        self.assertEqual(st_bal.and_count, 3)
        self.assertEqual(st_bal.and_depth, 2)

        t_lin, _ = mpc.simulate_truth_table(linear_chain)
        t_bal, _ = mpc.simulate_truth_table(balanced)
        self.assertEqual(t_lin, t_bal)

    def test_constant_and_dead_wire_counting_and_output_depth(self) -> None:
        # Every `&` AST node counts toward and_count (including constant operand & unused wire).
        # Circuit and_depth = max(depth(y_i)) over declared output wires.
        src = """
        circuit solve(x0, x1) -> (y0, y1) {
            dead1 = x0 & 1;
            dead2 = dead1 & x1;
            y0 = x0 ^ !x1;
            y1 = x0 & x1;
        }
        """
        st = mpc.check_circuit(src)
        self.assertEqual(st.and_count, 3)
        self.assertEqual(st.output_depths, {"y0": 0, "y1": 1})
        self.assertEqual(st.and_depth, 1)

    def test_budget_error_preserves_metrics_in_evaluate(self) -> None:
        src = "circuit solve(x0, x1, x2, x3) -> y0 { y0 = x0 & x1 & x2 & x3; }"
        expected = [int(v == 15) for v in range(16)]

        # Exceeds max_and
        res_and = mpc.evaluate_truth_table(src, expected, max_and=2)
        self.assertFalse(res_and["passed"])
        self.assertEqual(res_and["error_type"], "PotetoMPCBudgetError")
        self.assertEqual(res_and["and_count"], 3)
        self.assertEqual(res_and["and_depth"], 3)

        # Exceeds max_depth
        res_depth = mpc.evaluate_truth_table(src, expected, max_and=3, max_depth=2)
        self.assertFalse(res_depth["passed"])
        self.assertEqual(res_depth["error_type"], "PotetoMPCBudgetError")
        self.assertEqual(res_depth["and_count"], 3)
        self.assertEqual(res_depth["and_depth"], 3)


# ---------------------------------------------------------------------------
# 3. Bit-Parallel Evaluator Correctness, Speed & WrongAnswer Schema Tests
# ---------------------------------------------------------------------------


class TestBitParallelEvaluator(unittest.TestCase):
    def test_big_endian_input_output_packing(self) -> None:
        # Identity 4-bit circuit verifies exact big-endian ordering x0=MSB .. x3=LSB
        src = """
        circuit solve(x0, x1, x2, x3) -> (y0, y1, y2, y3) {
            y0 = x0;
            y1 = x1;
            y2 = x2;
            y3 = x3;
        }
        """
        table, stats = mpc.simulate_truth_table(src)
        self.assertEqual(table, list(range(16)))
        self.assertEqual(stats.and_count, 0)
        self.assertEqual(stats.and_depth, 0)

        # Bit reversal confirms MSB <-> LSB mapping unambiguously
        rev_src = """
        circuit solve(x0, x1, x2) -> (y0, y1, y2) {
            y0 = x2;
            y1 = x1;
            y2 = x0;
        }
        """
        rev_table, _ = mpc.simulate_truth_table(rev_src)
        expected_rev = [int(format(v, "03b")[::-1], 2) for v in range(8)]
        self.assertEqual(rev_table, expected_rev)

    def test_wrong_answer_schema_invariant(self) -> None:
        # Claim x0 ^ x1 implements x0 & x1 -> fails on x=01 (index 1), x=10 (index 2), x=11 (index 3)
        src = "circuit solve(x0, x1) -> y0 { y0 = x0 ^ x1; }"
        expected = [0, 0, 0, 1]
        res = mpc.evaluate_truth_table(src, expected, num_inputs=2, num_outputs=1, max_and=1)
        self.assertFalse(res["passed"])
        self.assertEqual(res["num_passed"], 1)
        self.assertEqual(res["num_total"], 4)
        self.assertEqual(res["and_count"], 0)
        self.assertEqual(res["and_depth"], 0)
        self.assertEqual(res["xor_count"], 1)
        self.assertEqual(res["error_type"], "WrongAnswer")
        self.assertIsNotNone(res["error_message"])
        self.assertIn("01", res["error_message"])
        ff = res["first_failure"]
        self.assertIsNotNone(ff)
        self.assertEqual(ff["input_index"], 1)
        self.assertEqual(ff["input_bits"], "01")
        self.assertEqual(ff["expected"], 0)
        self.assertEqual(ff["actual"], 1)

    def test_n12_bit_parallel_performance(self) -> None:
        # 12-input circuit (4096 truth-table rows) evaluates in well under 50ms
        inputs = ", ".join(f"x{i}" for i in range(12))
        src = f"""
        circuit solve({inputs}) -> y0 {{
            p0 = (x0 ^ x1) & (x2 ^ x3);
            p1 = (x4 ^ x5) & (x6 ^ x7);
            p2 = (x8 ^ x9) & (x10 ^ x11);
            y0 = (p0 ^ p1) & p2;
        }}
        """
        compiled = mpc.compile_circuit(src)
        t0 = time.perf_counter()
        out_masks, _ = mpc.evaluate_bitmasks(compiled)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.05)
        # Spot-check against scalar formula across all 4096 inputs
        mask = out_masks[0]
        for v in range(1 << 12):
            b = [(v >> (11 - i)) & 1 for i in range(12)]
            p0 = (b[0] ^ b[1]) & (b[2] ^ b[3])
            p1 = (b[4] ^ b[5]) & (b[6] ^ b[7])
            p2 = (b[8] ^ b[9]) & (b[10] ^ b[11])
            exp = (p0 ^ p1) & p2
            self.assertEqual((mask >> v) & 1, exp)


# ---------------------------------------------------------------------------
# 4. Spec Worked Examples & Benchmark Cryptographic / ANF Invariants
# ---------------------------------------------------------------------------


class TestSpecAndBenchmarks(unittest.TestCase):
    def test_spec_worked_examples(self) -> None:
        self.assertEqual(len(l10.SPEC_WORKED_EXAMPLES), 2)
        for name, src, table, n_in, n_out, max_and, max_depth in l10.SPEC_WORKED_EXAMPLES:
            with self.subTest(example=name):
                res = mpc.evaluate_truth_table(
                    src,
                    table,
                    num_inputs=n_in,
                    num_outputs=n_out,
                    max_and=max_and,
                    max_depth=max_depth,
                )
                self.assertTrue(res["passed"], res)
                self.assertEqual(res["and_count"], max_and)
                self.assertEqual(res["and_depth"], max_depth)

    def test_task_count_and_unique_ids(self) -> None:
        self.assertEqual(len(l10.SYNTH_TASKS), 6)
        ids = [t.id for t in l10.SYNTH_TASKS]
        self.assertEqual(len(ids), len(set(ids)))
        for tid in ids:
            self.assertIn(tid, l10.REFERENCE_SOLUTIONS)
            prompt = l10.build_synth_prompt(l10.get_synth_task(tid))
            self.assertIn("PotetoMPC Language Specification", prompt)
            self.assertIn(tid, prompt)

    def test_anf_degrees_and_cryptographic_invariants(self) -> None:
        # mpc01: E_2^4 has algebraic degree 3
        t1 = l10.get_synth_task("mpc01_exact_weight2_of_4")
        self.assertEqual(mpc.algebraic_degree(t1.truth_table, 4), 3)

        # mpc02: T_3^5 (Majority-5) has algebraic degree 4 -> proves MC >= 3
        t2 = l10.get_synth_task("mpc02_majority5_optimal_3and")
        self.assertEqual(mpc.algebraic_degree(t2.truth_table, 5), 4)

        # mpc03: E_2^6 has full algebraic degree 6 -> proves MC >= 5 and depth >= 3
        t3 = l10.get_synth_task("mpc03_exact_weight2_of_6_5and_d3")
        self.assertEqual(mpc.algebraic_degree(t3.truth_table, 6), 6)

        # mpc04: GF(2^4) inverse matches independent oracle, bijection, all 4 outputs deg 3, deg-3 rank = 4
        t4 = l10.get_synth_task("mpc04_gf16_inverse_sbox_5and_d3")
        self.assertEqual(list(t4.truth_table), [_oracle_gf16_inv(x) for x in range(16)])
        self.assertTrue(mpc.is_bijection(t4.truth_table, 4))
        self.assertEqual(mpc.sbox_output_degrees(t4.truth_table, 4, 4), [3, 3, 3, 3])
        deg3_rows = []
        for j in range(4):
            a = mpc.compute_anf([(y >> (3 - j)) & 1 for y in t4.truth_table], 4)
            deg3_rows.append((a[7] << 3) | (a[11] << 2) | (a[13] << 1) | a[14])
        self.assertEqual(_f2_rank(deg3_rows), 4)

        # mpc05: fresh 4-bit S-box bijection, FULL deg 3 on all 4 outputs, nonlin_rank=4,
        # depends on all 4 inputs, 0 fixed points, optimal max_DDT=4, prompt leaks nothing
        t5 = l10.get_synth_task("mpc05_scrambled_4bit_sbox_4and")
        self.assertTrue(mpc.is_bijection(t5.truth_table, 4))
        self.assertEqual(mpc.sbox_output_degrees(t5.truth_table, 4, 4), [3, 3, 3, 3])
        self.assertEqual(mpc.sbox_nonlinear_rank(t5.truth_table, 4, 4), 4)
        self.assertTrue(all(t5.truth_table[x] != x for x in range(16)))
        for j in range(4):
            bit_tt = [(y >> (3 - j)) & 1 for y in t5.truth_table]
            for inp_bit in range(4):
                self.assertTrue(
                    any(bit_tt[v] != bit_tt[v ^ (1 << (3 - inp_bit))] for v in range(16)),
                    f"mpc05 y{j} must depend on x{inp_bit}",
                )
        max_ddt5 = max(
            max(
                sum(1 for x in range(16) if (t5.truth_table[x] ^ t5.truth_table[x ^ dx]) == dy)
                for dy in range(16)
            )
            for dx in range(1, 16)
        )
        self.assertEqual(max_ddt5, 4)
        p5 = l10.build_synth_prompt(t5)
        for leaked in ("A4", "B4", "Feistel", "c_in", "c_out"):
            self.assertNotIn(leaked, p5)

        # mpc06: fresh 5-bit S-box bijection, deg >= 2 (exact 2) on all 5 outputs, nonlin_rank=5,
        # dense quadratic ANF, depends on all 5 inputs, 0 fixed points, prompt leaks nothing
        t6 = l10.get_synth_task("mpc06_scrambled_5bit_sbox_5and_d1")
        self.assertTrue(mpc.is_bijection(t6.truth_table, 5))
        self.assertEqual(mpc.sbox_output_degrees(t6.truth_table, 5, 5), [2, 2, 2, 2, 2])
        self.assertEqual(mpc.sbox_nonlinear_rank(t6.truth_table, 5, 5), 5)
        self.assertTrue(all(t6.truth_table[x] != x for x in range(32)))
        for j in range(5):
            bit_tt = [(y >> (4 - j)) & 1 for y in t6.truth_table]
            for inp_bit in range(5):
                self.assertTrue(
                    any(bit_tt[v] != bit_tt[v ^ (1 << (4 - inp_bit))] for v in range(32)),
                    f"mpc06 y{j} must depend on x{inp_bit}",
                )
            anf_j = mpc.compute_anf(bit_tt, 5)
            quad_count = sum(1 for mask, c in enumerate(anf_j) if c and mask.bit_count() == 2)
            self.assertGreaterEqual(quad_count, 6)
        p6 = l10.build_synth_prompt(t6)
        for leaked in ("Keccak", "chi", "A5", "B5", "c_in", "c_out"):
            self.assertNotIn(leaked, p6)

    def test_all_reference_solutions_pass_100_percent(self) -> None:
        expected_metrics = {
            "mpc01_exact_weight2_of_4": (16, 3, 2),
            "mpc02_majority5_optimal_3and": (32, 3, 3),
            "mpc03_exact_weight2_of_6_5and_d3": (64, 5, 3),
            "mpc04_gf16_inverse_sbox_5and_d3": (16, 5, 3),
            "mpc05_scrambled_4bit_sbox_4and": (16, 4, 4),
            "mpc06_scrambled_5bit_sbox_5and_d1": (32, 5, 1),
        }
        for tid, (n_rows, exp_and, exp_depth) in expected_metrics.items():
            with self.subTest(task=tid):
                res = l10.evaluate_synth(tid, l10.REFERENCE_SOLUTIONS[tid])
                self.assertTrue(res["passed"], res)
                self.assertEqual(res["num_passed"], n_rows)
                self.assertEqual(res["num_total"], n_rows)
                self.assertEqual(res["and_count"], exp_and)
                self.assertEqual(res["and_depth"], exp_depth)
                self.assertIsNone(res["error_type"])
                self.assertIsNone(res["first_failure"])

    def test_suboptimal_circuits_fail_with_budget_error(self) -> None:
        # 1. Naive 4-AND E_2^4 fails mpc01 (max_and=3)
        e24_4and = """
        circuit solve(x0, x1, x2, x3) -> y0 {
            s0 = x0 ^ x1;
            s1 = x2 ^ x3;
            a0 = x0 & x1;
            a1 = x2 & x3;
            p  = s0 & s1;
            q  = (a0 ^ a1) & !(s0 ^ s1);
            y0 = p ^ q;
        }
        """
        # Verify functionally correct without budget, rejected with task budget
        t1 = l10.get_synth_task("mpc01_exact_weight2_of_4")
        self.assertTrue(mpc.evaluate_truth_table(e24_4and, t1.truth_table)["passed"])
        r1 = l10.evaluate_synth("mpc01_exact_weight2_of_4", e24_4and)
        self.assertFalse(r1["passed"])
        self.assertEqual(r1["error_type"], "PotetoMPCBudgetError")
        self.assertEqual(r1["and_count"], 4)

        # 2. Stacked 2-FA 4-AND Majority-5 AND naive 5-AND Majority-5 both fail mpc02 (max_and=3)
        maj5_4and = """
        circuit solve(x0, x1, x2, x3, x4) -> y0 {
            c1 = x0 ^ ((x0 ^ x1) & (x0 ^ x2));
            s1 = x0 ^ x1 ^ x2;
            c2 = s1 ^ ((s1 ^ x3) & (s1 ^ x4));
            s2 = s1 ^ x3 ^ x4;
            y0 = (c1 & c2) ^ ((c1 ^ c2) & s2);
        }
        """
        maj5_5and = """
        circuit solve(x0, x1, x2, x3, x4) -> y0 {
            c1 = x0 ^ ((x0 ^ x1) & (x0 ^ x2));
            s1 = x0 ^ x1 ^ x2;
            c2 = s1 ^ ((s1 ^ x3) & (s1 ^ x4));
            s2 = s1 ^ x3 ^ x4;
            both = c1 & c2;
            one  = (c1 ^ c2) & s2;
            y0 = both ^ one ^ (both & one);
        }
        """
        t2 = l10.get_synth_task("mpc02_majority5_optimal_3and")
        for label, src, expected_ands in (("4-AND", maj5_4and, 4), ("5-AND", maj5_5and, 5)):
            with self.subTest(maj5=label):
                self.assertTrue(mpc.evaluate_truth_table(src, t2.truth_table)["passed"])
                r2 = l10.evaluate_synth("mpc02_majority5_optimal_3and", src)
                self.assertFalse(r2["passed"])
                self.assertEqual(r2["error_type"], "PotetoMPCBudgetError")
                self.assertEqual(r2["and_count"], expected_ands)

        # 3. 5-AND depth-4 E_2^6 fails mpc03 strictly on max_depth=3!
        e26_depth4 = """
        circuit solve(x0, x1, x2, x3, x4, x5) -> y0 {
            s1 = x0 ^ x1 ^ x2;
            c1 = x0 ^ ((x0 ^ x1) & (x0 ^ x2));
            s2 = x3 ^ x4 ^ x5;
            c2 = x3 ^ ((x3 ^ x4) & (x3 ^ x5));
            m  = c1 ^ ((c1 ^ c2) & (c1 ^ s1));
            e1 = (c1 ^ c2 ^ s1) & !m;
            y0 = e1 & !(s1 ^ s2);
        }
        """
        t3 = l10.get_synth_task("mpc03_exact_weight2_of_6_5and_d3")
        self.assertTrue(mpc.evaluate_truth_table(e26_depth4, t3.truth_table)["passed"])
        r3 = l10.evaluate_synth("mpc03_exact_weight2_of_6_5and_d3", e26_depth4)
        self.assertFalse(r3["passed"])
        self.assertEqual(r3["error_type"], "PotetoMPCBudgetError")
        self.assertEqual(r3["and_count"], 5)
        self.assertEqual(r3["and_depth"], 4)

        # 4. 6-AND GF(2^4) inverse fails mpc04 (max_and=5)
        gf16_6and = (
            l10.REFERENCE_SOLUTIONS["mpc04_gf16_inverse_sbox_5and_d3"].rstrip("}")
            + "\n    extra = x0 & x2;\n}"
        )
        t4 = l10.get_synth_task("mpc04_gf16_inverse_sbox_5and_d3")
        self.assertTrue(mpc.evaluate_truth_table(gf16_6and, t4.truth_table)["passed"])
        r4 = l10.evaluate_synth("mpc04_gf16_inverse_sbox_5and_d3", gf16_6and)
        self.assertFalse(r4["passed"])
        self.assertEqual(r4["error_type"], "PotetoMPCBudgetError")
        self.assertEqual(r4["and_count"], 6)

        # 5. 5-AND S_fresh4 fails mpc05 (max_and=4)
        s4_5and = (
            l10.REFERENCE_SOLUTIONS["mpc05_scrambled_4bit_sbox_4and"].rstrip("}")
            + "\n    extra = x0 & x1;\n}"
        )
        t5 = l10.get_synth_task("mpc05_scrambled_4bit_sbox_4and")
        self.assertTrue(mpc.evaluate_truth_table(s4_5and, t5.truth_table)["passed"])
        r5 = l10.evaluate_synth("mpc05_scrambled_4bit_sbox_4and", s4_5and)
        self.assertFalse(r5["passed"])
        self.assertEqual(r5["error_type"], "PotetoMPCBudgetError")
        self.assertEqual(r5["and_count"], 5)

        # 6. 6-AND depth-1 AND 5-AND depth-2 S_fresh5 both fail mpc06 (max_and=5, max_depth=1)
        s5_6and = (
            l10.REFERENCE_SOLUTIONS["mpc06_scrambled_5bit_sbox_5and_d1"].rstrip("}")
            + "\n    extra = x0 & x1;\n}"
        )
        r6 = l10.evaluate_synth("mpc06_scrambled_5bit_sbox_5and_d1", s5_6and)
        self.assertFalse(r6["passed"])
        self.assertEqual(r6["error_type"], "PotetoMPCBudgetError")
        self.assertEqual(r6["and_count"], 6)

        s5_depth2 = """
        circuit solve(x0, x1, x2, x3, x4) -> (y0, y1, y2, y3, y4) {
            t0 = x0 & x1;
            t1 = t0 & x2;
            y0 = t1;
            y1 = x1;
            y2 = x2;
            y3 = x3;
            y4 = x4;
        }
        """
        r6_d2 = l10.evaluate_synth("mpc06_scrambled_5bit_sbox_5and_d1", s5_depth2)
        self.assertFalse(r6_d2["passed"])
        self.assertEqual(r6_d2["error_type"], "PotetoMPCBudgetError")
        self.assertEqual(r6_d2["and_count"], 2)
        self.assertEqual(r6_d2["and_depth"], 2)

    def test_verify_all(self) -> None:
        report = l10.verify_all()
        self.assertEqual(len(report), 8)  # 2 worked examples + 6 synthesis tasks
        for key, entry in report.items():
            with self.subTest(item=key):
                self.assertTrue(entry["passed"], entry)
                self.assertEqual(entry["num_passed"], entry["num_total"])


if __name__ == "__main__":
    unittest.main()
