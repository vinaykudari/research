"""Comprehensive unit, cryptographic-property, ancilla-safety, and 100% gate-sensitivity
tests for Study 03 Round-3 `PotetoQ-Hard` (`benchmarks/lang6_quantum_hard.py`).
"""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

import numpy as np

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks import lang6_quantum_hard as bench
from languages import potetoq as pq


def _anf4(bits_out: list[int]) -> list[int]:
    a = list(bits_out)
    for i in range(4):
        step = 1 << i
        for m in range(16):
            if m & step:
                a[m] ^= a[m ^ step]
    return a


def _perm_parity(perm: list[int]) -> int:
    vis = [False] * len(perm)
    swaps = 0
    for i in range(len(perm)):
        if not vis[i]:
            j = i
            clen = 0
            while not vis[j]:
                vis[j] = True
                j = perm[j]
                clen += 1
            swaps += clen - 1
    return swaps % 2


class TestPotetoQHardSuiteAndReferences(unittest.TestCase):
    """Verify exports, prompts, reference solutions, and fast full-basis verification."""

    def test_exports_and_task_registry(self) -> None:
        self.assertEqual(len(bench.SYNTH_TASKS), 6)
        self.assertEqual(len(bench.TRACE_TASKS), 6)

        expected_synth = [
            "pqh01_rev_sbox_deg3_9g",
            "pqh02_rev_sbox_coupled_12g",
            "pqh03_rev_5bit_mul3_add5",
            "pqh04_5q_phase_poly_coupled_ct",
            "pqh05_5q_uncomputed_popcount3_oracle",
            "pqh06_exact_2x2_reversible_multiplier",
        ]
        expected_trace = [
            "pqht01_5q_t_interferometer_toffoli",
            "pqht02_5q_clifford_t_cubic_cascade",
            "pqht03_5q_macro_uncompute_interference",
            "pqht04_6q_t_interferometer_router",
            "pqht05_6q_clifford_t_entangled_cascade",
            "pqht06_6q_within_apply_interference",
        ]
        self.assertEqual([t.id for t in bench.SYNTH_TASKS], expected_synth)
        self.assertEqual([t.id for t in bench.TRACE_TASKS], expected_trace)

        for tid in expected_synth:
            task = bench.get_synth_task(tid)
            self.assertIn(tid, bench.REFERENCE_SOLUTIONS)
            prompt = bench.build_synth_prompt(task)
            self.assertIn(bench.POTETOQ_SPEC[:60], prompt)
            self.assertIn(tid, prompt)
            self.assertIn(task.signature, prompt)

        for tid in expected_trace:
            task = bench.get_trace_task(tid)
            self.assertEqual(len(task.targets), 4)
            self.assertEqual(len(task.expected_output), 4)
            prompt = bench.build_trace_prompt(task)
            self.assertIn(bench.POTETOQ_SPEC[:60], prompt)
            self.assertIn(tid, prompt)
            for b in task.targets:
                self.assertIn(b, prompt)

        with self.assertRaises(KeyError):
            bench.get_synth_task("pqh99_unknown")
        with self.assertRaises(KeyError):
            bench.get_trace_task("pqht99_unknown")

    def test_verify_all_passes_fast(self) -> None:
        t0 = time.perf_counter()
        report = bench.verify_all()
        dt = time.perf_counter() - t0

        self.assertEqual(len(report), 12)
        self.assertLess(dt, 2.5, f"verify_all() too slow: {dt:.3f}s")
        for tid, res in report.items():
            with self.subTest(task_id=tid):
                self.assertTrue(res["passed"], f"{tid} failed: {res}")
                if res["kind"] == "synthesis":
                    self.assertEqual(res["num_passed"], res["num_total"])
                    self.assertLess(res["max_error"], 1e-12)
                    self.assertEqual(res["max_ancilla_leakage"], 0.0)


class TestPotetoQHardSynthesisPropertiesAndTraps(unittest.TestCase):
    """Verify cryptographic properties, parity traps, budgets, ancilla safety, and dirty-qubit borrowing."""

    def test_sboxes_have_optimal_cryptographic_properties(self) -> None:
        for tid in ("pqh01_rev_sbox_deg3_9g", "pqh02_rev_sbox_coupled_12g"):
            with self.subTest(task_id=tid):
                task = bench.get_synth_task(tid)
                u = task.target_unitary
                # Extract permutation from 16x16 permutation matrix
                perm = [int(np.argmax(np.abs(u[:, x]))) for x in range(16)]
                self.assertEqual(sorted(perm), list(range(16)))
                # Zero fixed points
                self.assertEqual(sum(1 for x in range(16) if perm[x] == x), 0)
                # Every output bit has algebraic degree 3 and depends on all 4 input bits
                for bit in range(4):
                    out_b = [(perm[x] >> (3 - bit)) & 1 for x in range(16)]
                    anf = _anf4(out_b)
                    deg = max((bin(m).count("1") for m in range(16) if anf[m]), default=0)
                    used = 0
                    for m in range(16):
                        if anf[m]:
                            used |= m
                    self.assertEqual(deg, 3, f"{tid} output bit {bit} degree != 3")
                    self.assertEqual(used, 15, f"{tid} output bit {bit} does not depend on all 4 inputs")
                # Optimal differential uniformity (4) and nonlinearity (4)
                max_du = 0
                for dx in range(1, 16):
                    cnt: dict[int, int] = {}
                    for x in range(16):
                        dy = perm[x] ^ perm[x ^ dx]
                        cnt[dy] = cnt.get(dy, 0) + 1
                    max_du = max(max_du, max(cnt.values()))
                self.assertEqual(max_du, 4)

    def test_pqh03_parity_and_exact_mod32_arithmetic(self) -> None:
        # Neither (*3 mod 32) nor (+5 mod 32) is even, so neither can be realized separately
        # on 5 qubits with 0 ancillas using {x, cx, ccx}; only their composition is even!
        self.assertEqual(_perm_parity([(3 * x) % 32 for x in range(32)]), 1)
        self.assertEqual(_perm_parity([(x + 5) % 32 for x in range(32)]), 1)
        self.assertEqual(_perm_parity([(3 * x + 5) % 32 for x in range(32)]), 0)

        # Budget enforcement (> 18 gates fails)
        padded = bench.REFERENCE_SOLUTIONS["pqh03_rev_5bit_mul3_add5"].replace(
            "x q[4];                // q4 = x4 ^ 1 = y4",
            "x q[4]; x q[0]; x q[0]; x q[0]; x q[0]; x q[0]; x q[0];",
        )
        res = bench.evaluate_synth("pqh03_rev_5bit_mul3_add5", padded)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "PotetoQBudgetError")

    def test_pqh04_rejects_disallowed_ccz_and_t_budget_overrun(self) -> None:
        disallowed = """
        circuit solve(q[5]) {
            ccz q[0], q[1], q[2];
            ccz q[1], q[2], q[3];
            ccz q[2], q[3], q[4];
            ccz q[0], q[2], q[4];
        }
        """
        r1 = bench.evaluate_synth("pqh04_5q_phase_poly_coupled_ct", disallowed)
        self.assertFalse(r1["passed"])
        self.assertEqual(r1["error_type"], "PotetoQGateError")

        # Naive T-bloat (adding redundant t/tdg pairs pushing T-count > 12) rejected
        bloated = bench.REFERENCE_SOLUTIONS["pqh04_5q_phase_poly_coupled_ct"].replace(
            "z q[0];", "z q[0]; t q[0]; tdg q[0]; t q[0]; tdg q[0];"
        )
        r2 = bench.evaluate_synth("pqh04_5q_phase_poly_coupled_ct", bloated)
        self.assertFalse(r2["passed"])
        self.assertEqual(r2["error_type"], "PotetoQBudgetError")

    def test_pqh05_catches_dirty_ancilla_entanglement(self) -> None:
        # Omitting `inv popcount5_mod4(...)` leaves anc[0..1] dirty on non-zero-mod-4 weights!
        dirty_oracle = """
        gate popcount5_mod4(a, b, c, d, e, lo, hi) {
            cx a, lo;
            ccx b, lo, hi;
            cx b, lo;
            ccx c, lo, hi;
            cx c, lo;
            ccx d, lo, hi;
            cx d, lo;
            ccx e, lo, hi;
            cx e, lo;
        }
        circuit solve(q[5], anc[2]) {
            popcount5_mod4(q[0], q[1], q[2], q[3], q[4], anc[0], anc[1]);
            cz anc[0], anc[1];
        }
        """
        res = bench.evaluate_synth("pqh05_5q_uncomputed_popcount3_oracle", dirty_oracle)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "AncillaEntanglementError")
        self.assertGreater(res["max_ancilla_leakage"], 0.9)

    def test_pqh06_rejects_clean_ancilla_assumption_on_arbitrary_p(self) -> None:
        # Naive circuit that assumes p == 0000 initially: computes p0 = a0&b0, p1 = a1&b1,
        # then ccx p0, p1, p3! Fails whenever input p != 0!
        assumes_zero_p = """
        circuit solve(q[8]) {
            ccx q[1], q[3], q[7];   // p0 ^= a0 & b0
            ccx q[0], q[2], q[5];   // p2 ^= a1 & b1
            ccx q[7], q[5], q[4];   // WRONG when input p0 or p2 is 1!
            ccx q[7], q[5], q[5];
        }
        """
        res = bench.evaluate_synth("pqh06_exact_2x2_reversible_multiplier", assumes_zero_p)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "PotetoQGateError")  # also duplicate wire q[5]

        assumes_zero_p_valid_wires = """
        circuit solve(q[8]) {
            ccx q[1], q[3], q[7];   // p0 ^= a0 & b0
            ccx q[0], q[2], q[5];   // p2 ^= a1 & b1
            ccx q[7], q[5], q[4];   // assumes p0==0 and p2==0 initially!
            cx q[4], q[5];
            ccx q[0], q[3], q[6];
            ccx q[1], q[2], q[6];
        }
        """
        res2 = bench.evaluate_synth("pqh06_exact_2x2_reversible_multiplier", assumes_zero_p_valid_wires)
        self.assertFalse(res2["passed"])
        self.assertEqual(res2["error_type"], "UnitaryMismatch")


class TestPotetoQHardTraceSensitivityAndEvaluator(unittest.TestCase):
    """Verify connectivity, exact 64th integrality, and 100% gate sensitivity of all 6 hard traces."""

    def test_all_trace_tasks_connected_and_100pct_gate_sensitive(self) -> None:
        for task in bench.TRACE_TASKS:
            with self.subTest(task_id=task.id):
                cc = pq.compile_circuit(task.code, circuit_name="solve")
                self.assertEqual(cc.total_qubits, task.n_qubits)
                self.assertIn(task.n_qubits, (5, 6))
                self.assertGreaterEqual(cc.gate_count, 22)
                self.assertLessEqual(cc.gate_count, 32)

                # 1. Entanglement graph is 100% connected across all n qubits
                adj: dict[int, set[int]] = {i: set() for i in range(task.n_qubits)}
                for op in cc.ops:
                    if len(op.wires) >= 2:
                        for a in op.wires:
                            for b in op.wires:
                                if a != b:
                                    adj[a].add(b)
                vis = {0}
                stack = [0]
                while stack:
                    u = stack.pop()
                    for v in adj[u]:
                        if v not in vis:
                            vis.add(v)
                            stack.append(v)
                self.assertEqual(len(vis), task.n_qubits, f"{task.id} entanglement graph disconnected")

                # 2. Exact integer 64*P across ALL 2^n states + >= 3 non-zero distinct target values
                actual = bench.simulate_target_probs_64ths(
                    task.code, task.targets, check_all_states=True
                )
                self.assertEqual(actual, task.expected_output)
                self.assertGreaterEqual(sum(v > 0 for v in actual), 3)
                self.assertEqual(len(set(actual)), 4)

                # 3. 100% gate sensitivity: removing ANY expanded primitive gate changes the 4-element answer!
                n = task.n_qubits
                dim = 1 << n
                target_ints = [int(b, 2) for b in task.targets]
                for i in range(len(cc.ops)):
                    sub_ops = cc.ops[:i] + cc.ops[i + 1 :]
                    vec = np.zeros(dim, dtype=np.complex128)
                    vec[0] = 1.0 + 0.0j
                    tensor = vec.reshape((2,) * n + (1,))
                    pq._apply_ops_to_tensor(sub_ops, n, tensor)
                    psi = tensor.reshape(dim)
                    probs = psi.real * psi.real + psi.imag * psi.imag
                    shifted = [64.0 * float(probs[idx]) for idx in target_ints]
                    diff = max(abs(shifted[k] - actual[k]) for k in range(4))
                    self.assertGreater(
                        diff,
                        1e-6,
                        f"{task.id}: gate #{i} ({cc.ops[i].gate} {cc.ops[i].wires}) had zero effect on 4-target output!",
                    )

    def test_evaluate_trace_validation(self) -> None:
        t1 = bench.TRACE_TASKS[0]
        ok = bench.evaluate_trace(t1.id, list(t1.expected_output))
        self.assertTrue(ok["passed"])
        self.assertIsNone(ok["error_type"])

        # Reject wrong value, wrong length, floats, bools, dicts
        for bad in (
            [0, 0, 0, 0],
            t1.expected_output[:3],
            [float(v) for v in t1.expected_output],
            [True, False, True, False],
            {"ans": t1.expected_output},
            "[2, 4, 5, 1]",
        ):
            with self.subTest(bad=bad):
                res = bench.evaluate_trace(t1.id, bad)
                self.assertFalse(res["passed"])
                self.assertEqual(res["error_type"], "WrongAnswer")


if __name__ == "__main__":
    unittest.main()
