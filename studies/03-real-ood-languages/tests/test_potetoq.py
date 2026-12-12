"""Comprehensive unit tests for Study 03 Real Language #6 (`PotetoQ`)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks import lang6_quantum as l6
from languages import potetoq as pq


class TestPotetoQParserAndStaticChecks(unittest.TestCase):
    """Test lexer, parser, macro expansion, adjoints, and static validation."""

    def test_comments_and_call_syntaxes(self) -> None:
        src = """
        // Line comment
        /* Block
           comment */
        gate bell(a, b) {
            h a;
            cx a, b;
        }
        circuit solve(q[2]) {
            bell(q[0], q[1]);
        }
        """
        probs_16 = pq.simulate_probs_16ths(src)
        self.assertEqual(probs_16, [8, 0, 0, 8])

        # Space-separated macro call and parenthesized primitive call also supported
        src_alt = """
        gate bell(a, b) {
            h(a);
            cx(a, b);
        }
        circuit solve(q[2], anc[0]) {
            bell q[0], q[1];
        }
        """
        self.assertEqual(pq.simulate_probs_16ths(src_alt), [8, 0, 0, 8])

    def test_parse_errors(self) -> None:
        bad_sources = [
            "",
            "   // only comment",
            "circuit solve(q[2]) { h q[0] }",  # missing semicolon
            "circuit solve(q[2]) { h q[0];",   # unclosed brace
            "/* unterminated comment",
            "gate f() { h q[0]; } circuit solve(q[1]) { h q[0]; }",  # 0-param gate
            "circuit solve(q[0]) { }",  # 0 qubits
            "circuit solve(q[-1]) { }",  # negative size
            "circuit solve(q[1]) { h q[0]; } circuit solve(q[1]) { x q[0]; }",  # dup circuit
            "gate g(a) { h a; } gate g(a) { x a; } circuit solve(q[1]) { g(q[0]); }",  # dup gate
            "circuit other(q[1]) { h q[0]; }",  # missing solve
        ]
        for bad in bad_sources:
            with self.assertRaises(pq.PotetoQParseError, msg=f"Should fail parse: {bad!r}"):
                pq.compile_circuit(bad, circuit_name="solve")

    def test_no_cloning_duplicate_qubit_errors(self) -> None:
        dup_cases = [
            "circuit solve(q[2]) { cx q[0], q[0]; }",
            "circuit solve(q[3]) { ccx q[0], q[1], q[0]; }",
            "circuit solve(q[2]) { swap q[1], q[1]; }",
            "circuit solve(q[3]) { ccz q[2], q[0], q[2]; }",
            """
            gate pair(a, b) { cx a, b; }
            circuit solve(q[2]) { pair(q[0], q[0]); }
            """,
            """
            gate bad_internal(a, b) { cx a, a; }
            circuit solve(q[2]) { bad_internal(q[0], q[1]); }
            """,
            """
            gate dup_param(a, a) { h a; }
            circuit solve(q[2]) { h q[0]; }
            """,
        ]
        for src in dup_cases:
            with self.assertRaises(pq.PotetoQGateError, msg=f"Should reject duplicate qubit: {src}"):
                pq.compile_circuit(src)

    def test_oob_and_unknown_register_or_gate(self) -> None:
        bad_cases = [
            "circuit solve(q[2]) { h q[2]; }",      # out of bounds
            "circuit solve(q[2]) { h q[-1]; }",     # negative index
            "circuit solve(q[2]) { h anc[0]; }",    # unknown register
            "circuit solve(q[2]) { h q; }",         # missing index
            "circuit solve(q[2]) { cnot q[0], q[1]; }",  # unknown gate name
            "circuit solve(q[2]) { CX q[0], q[1]; }",    # uppercase gate name
            "circuit solve(q[2]) { cx q[0]; }",          # wrong arity
            "gate cx(a, b) { cz a, b; } circuit solve(q[2]) { cx q[0], q[1]; }",  # redefine primitive
            "gate g(a) { h q[0]; } circuit solve(q[1]) { g(q[0]); }",  # indexed reg inside gate
        ]
        for src in bad_cases:
            with self.assertRaises(pq.PotetoQGateError, msg=f"Should fail gate check: {src}"):
                pq.compile_circuit(src)

    def test_recursive_gate_cycle_detection(self) -> None:
        direct_rec = """
        gate loop(a) {
            h a;
            loop(a);
        }
        circuit solve(q[1]) {
            loop(q[0]);
        }
        """
        with self.assertRaises(pq.PotetoQGateError):
            pq.compile_circuit(direct_rec)

        mutual_rec = """
        gate ping(a, b) {
            cx a, b;
            pong(b, a);
        }
        gate pong(a, b) {
            cz a, b;
            ping(a, b);
        }
        circuit solve(q[2]) {
            h q[0];
        }
        """
        # Detected statically even if never called in solve!
        with self.assertRaises(pq.PotetoQGateError):
            pq.compile_circuit(mutual_rec)

    def test_disallowed_gate_caught_after_expansion(self) -> None:
        # Sneaking `h` through a gate macro
        macro_sneak = """
        gate sneaky(a) {
            h a;
        }
        circuit solve(q[2]) {
            sneaky(q[0]);
        }
        """
        with self.assertRaises(pq.PotetoQGateError):
            pq.compile_circuit(macro_sneak, allowed_gates={"t", "tdg", "s", "sdg", "z", "cx"})

        # Sneaking `tdg` via `uncompute { t q[0]; }` when only `t` is allowed
        uncomp_sneak = """
        circuit solve(q[1]) {
            uncompute {
                t q[0];
            }
        }
        """
        with self.assertRaises(pq.PotetoQGateError):
            pq.compile_circuit(uncomp_sneak, allowed_gates={"t", "cx"})

    def test_budget_enforcement(self) -> None:
        src = """
        circuit solve(q[2]) {
            t q[0];
            cx q[0], q[1];
            uncompute {
                t q[0];
                cx q[0], q[1];
            }
        }
        """
        # Expanded: t, cx, cx, tdg -> 4 gates, 2 T-gates, 2 CX-gates
        cc = pq.compile_circuit(src, max_gates=4, max_t=2, max_cx=2)
        self.assertEqual((cc.gate_count, cc.t_count, cc.cx_count), (4, 2, 2))

        with self.assertRaises(pq.PotetoQBudgetError):
            pq.compile_circuit(src, max_gates=3)
        with self.assertRaises(pq.PotetoQBudgetError):
            pq.compile_circuit(src, max_t=1)
        with self.assertRaises(pq.PotetoQBudgetError):
            pq.compile_circuit(src, max_cx=1)


class TestPotetoQSimulatorAndAdjoints(unittest.TestCase):
    """Test exact primitive gates, big-endian convention, uncompute/inv/within adjoints."""

    def test_uncompute_and_inv_exact_hermitian_adjoint(self) -> None:
        # Exercise EVERY primitive gate (including non-Hermitian s/sdg, t/tdg, cs/csdg)
        src_uncompute = """
        circuit solve(q[3]) {
            h q[0];
            s q[0];
            t q[1];
            y q[2];
            cx q[0], q[1];
            cs q[1], q[2];
            ccx q[0], q[1], q[2];
            tdg q[2];
            sdg q[1];
            swap q[0], q[2];
            csdg q[0], q[1];
            ccz q[0], q[1], q[2];
            cz q[0], q[2];
            x q[1];
            z q[0];
            uncompute {
                h q[0];
                s q[0];
                t q[1];
                y q[2];
                cx q[0], q[1];
                cs q[1], q[2];
                ccx q[0], q[1], q[2];
                tdg q[2];
                sdg q[1];
                swap q[0], q[2];
                csdg q[0], q[1];
                ccz q[0], q[1], q[2];
                cz q[0], q[2];
                x q[1];
                z q[0];
            }
        }
        """
        u_prod = pq.simulate_full_unitary(src_uncompute)
        self.assertLess(float(np.max(np.abs(u_prod - np.eye(8)))), 1e-14)

        # Same check via `gate` macro + `inv`
        src_inv = """
        gate everything(a, b, c) {
            h a; s a; t b; y c;
            cx a, b; cs b, c; ccx a, b, c;
            tdg c; sdg b; swap a, c; csdg a, b;
            ccz a, b, c; cz a, c; x b; z a;
        }
        circuit solve(q[3]) {
            everything(q[0], q[1], q[2]);
            inv everything(q[0], q[1], q[2]);
        }
        """
        u_inv_prod = pq.simulate_full_unitary(src_inv)
        self.assertLess(float(np.max(np.abs(u_inv_prod - np.eye(8)))), 1e-14)

    def test_nested_uncompute_and_within_apply(self) -> None:
        # Nested uncompute: uncompute { A; uncompute { B } } == B; A^\dagger
        src_nested = """
        circuit solve(q[2]) {
            h q[0];
            t q[0];
            cx q[0], q[1];
            uncompute {
                cx q[0], q[1];
                uncompute {
                    sdg q[0];
                }
                t q[0];
                h q[0];
            }
        }
        """
        # Expands to: h0, t0, cx01, h0, tdg0, sdg0, cx01 -> wait: inner uncompute{sdg0} inside
        # outer uncompute becomes `sdg0`! Let's check exact matrix against manual expansion:
        src_expected = """
        circuit solve(q[2]) {
            h q[0]; t q[0]; cx q[0], q[1];
            h q[0]; tdg q[0]; sdg q[0]; cx q[0], q[1];
        }
        """
        u1 = pq.simulate_full_unitary(src_nested)
        u2 = pq.simulate_full_unitary(src_expected)
        self.assertLess(float(np.max(np.abs(u1 - u2))), 1e-14)

        # within { W } apply { A } followed by uncompute { within { W } apply { A } } == I
        src_within = """
        circuit solve(q[3]) {
            within {
                h q[0];
                t q[0];
                cx q[0], q[1];
            } apply {
                s q[1];
                ccx q[0], q[1], q[2];
            }
            uncompute {
                within {
                    h q[0];
                    t q[0];
                    cx q[0], q[1];
                } apply {
                    s q[1];
                    ccx q[0], q[1], q[2];
                }
            }
        }
        """
        u_w = pq.simulate_full_unitary(src_within)
        self.assertLess(float(np.max(np.abs(u_w - np.eye(8)))), 1e-14)

    def test_big_endian_qubit_ordering(self) -> None:
        # x q[0] maps |000> -> |100> = index 4
        psi = pq.simulate_statevector("circuit solve(q[3]) { x q[0]; }")
        self.assertAlmostEqual(abs(psi[4]), 1.0, places=15)
        # x q[2] maps |000> -> |001> = index 1
        psi2 = pq.simulate_statevector("circuit solve(q[3]) { x q[2]; }")
        self.assertAlmostEqual(abs(psi2[1]), 1.0, places=15)
        # cs q[0], q[1] multiplies |11> (index 3) by +i
        u_cs = pq.simulate_full_unitary("circuit solve(q[2]) { cs q[0], q[1]; }")
        self.assertTrue(np.allclose(u_cs, np.diag([1, 1, 1, 1j])))

    def test_global_phase_invariance_toggle(self) -> None:
        # Z X Z X = -I (exact identity up to global phase -1)
        src_neg_i = """
        circuit solve(q[1]) {
            x q[0];
            z q[0];
            x q[0];
            z q[0];
        }
        """
        res_allow = pq.verify_unitary(src_neg_i, np.eye(2), n_data=1, allow_global_phase=True)
        self.assertTrue(res_allow["passed"])
        self.assertAlmostEqual(res_allow["fidelity"], 1.0, places=12)

        res_strict = pq.verify_unitary(src_neg_i, np.eye(2), n_data=1, allow_global_phase=False)
        self.assertFalse(res_strict["passed"])
        self.assertEqual(res_strict["error_type"], "UnitaryMismatch")

    def test_verify_state_prep_clean_and_dirty(self) -> None:
        bell_clean = """
        circuit solve(q[2], anc[1]) {
            h q[0];
            cx q[0], q[1];
            cx q[0], anc[0];
            uncompute {
                cx q[0], anc[0];
            }
        }
        """
        target_state = np.array([1, 0, 0, 1], dtype=np.complex128) / math.sqrt(2.0)
        target_probs = np.array([0.5, 0.0, 0.0, 0.5], dtype=np.float64)

        r_state = pq.verify_state_prep(bell_clean, target_state, n_data=2, n_anc=1, mode="state")
        self.assertTrue(r_state["passed"])
        self.assertAlmostEqual(r_state["max_ancilla_leakage"], 0.0, places=14)

        r_probs = pq.verify_state_prep(bell_clean, target_probs, n_data=2, n_anc=1, mode="probs")
        self.assertTrue(r_probs["passed"])

        bell_dirty = """
        circuit solve(q[2], anc[1]) {
            h q[0];
            cx q[0], q[1];
            cx q[0], anc[0];
        }
        """
        with self.assertRaises(pq.AncillaEntanglementError) as ctx:
            pq.verify_state_prep(bell_dirty, target_probs, n_data=2, n_anc=1)
        self.assertAlmostEqual(ctx.exception.max_leakage, 0.5, places=12)


class TestPotetoQAncillaCleanliness(unittest.TestCase):
    """Test strict AncillaEntanglementError detection on dirty-ancilla oracles."""

    def test_dirty_pq02_majority_oracle_fails_with_ancilla_error(self) -> None:
        dirty_pq02 = """
        circuit solve(q[3], anc[1]) {
            // Computes MAJ into anc[0] and flips phase, but FORGETS to uncompute anc[0]!
            ccx q[0], q[1], anc[0];
            cx q[0], q[1];
            ccx q[1], q[2], anc[0];
            z anc[0];
            cx q[0], q[1];
        }
        """
        task = l6.get_synth_task("pq02_uncomputed_majority3_oracle")
        with self.assertRaises(pq.AncillaEntanglementError) as ctx:
            pq.verify_unitary(
                dirty_pq02,
                task.target_unitary,
                n_data=3,
                n_anc=1,
                allowed_gates=task.allowed_gates,
                max_gates=task.max_gates,
            )
        self.assertEqual(ctx.exception.dirty_inputs, 4)
        self.assertAlmostEqual(ctx.exception.max_leakage, 1.0, places=12)
        self.assertIn(ctx.exception.worst_input_bits, {"|011>", "|101>", "|110>", "|111>"})

        # And via evaluate_synth
        res = l6.evaluate_synth("pq02_uncomputed_majority3_oracle", dirty_pq02)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "AncillaEntanglementError")
        self.assertAlmostEqual(res["max_ancilla_leakage"], 1.0, places=12)

    def test_dirty_phase_kickback_ancilla_left_in_minus_fails(self) -> None:
        # Uses |-> phase kickback on anc[0] but forgets final `h anc[0]; x anc[0];`
        dirty_kickback = """
        circuit solve(q[3], anc[1]) {
            x anc[0];
            h anc[0];
            ccx q[0], q[1], anc[0];
            ccx q[0], q[2], anc[0];
            ccx q[1], q[2], anc[0];
        }
        """
        res = l6.evaluate_synth("pq02_uncomputed_majority3_oracle", dirty_kickback)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "AncillaEntanglementError")
        self.assertAlmostEqual(res["max_ancilla_leakage"], 0.5, places=12)

    def test_dirty_pq04_popcount2_oracle_fails_with_ancilla_error(self) -> None:
        dirty_pq04 = """
        gate popcount_mod4(a, b, c, d, lo, hi) {
            cx a, lo;
            ccx b, lo, hi;
            cx b, lo;
            ccx c, lo, hi;
            cx c, lo;
            ccx d, lo, hi;
            cx d, lo;
        }
        circuit solve(q[4], anc[2]) {
            // Forgets to uncompute popcount_mod4!
            popcount_mod4(q[0], q[1], q[2], q[3], anc[0], anc[1]);
            x anc[0];
            cz anc[0], anc[1];
            x anc[0];
        }
        """
        task = l6.get_synth_task("pq04_uncomputed_popcount2_4q_oracle")
        with self.assertRaises(pq.AncillaEntanglementError) as ctx:
            pq.verify_unitary(
                dirty_pq04,
                task.target_unitary,
                n_data=4,
                n_anc=2,
                allowed_gates=task.allowed_gates,
                max_gates=task.max_gates,
            )
        # All inputs except weight 0 and weight 4 (2 inputs) leave anc != 00 -> 14 dirty inputs
        self.assertEqual(ctx.exception.dirty_inputs, 14)

        res = l6.evaluate_synth("pq04_uncomputed_popcount2_4q_oracle", dirty_pq04)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "AncillaEntanglementError")


class TestPotetoQBenchmarkSuite(unittest.TestCase):
    """Test all 6 synthesis tasks, all 6 trace tasks, prompts, and verify_all()."""

    def test_all_target_unitaries_are_unitary(self) -> None:
        self.assertEqual(len(l6.SYNTH_TASKS), 6)
        for task in l6.SYNTH_TASKS:
            u = task.target_unitary
            dim = 1 << task.n_data
            self.assertEqual(u.shape, (dim, dim))
            prod = u.conj().T @ u
            self.assertLess(
                float(np.max(np.abs(prod - np.eye(dim)))),
                1e-14,
                f"Target unitary for {task.id} is not unitary!",
            )

    def test_all_6_synthesis_reference_solutions(self) -> None:
        for task in l6.SYNTH_TASKS:
            with self.subTest(task_id=task.id):
                src = l6.REFERENCE_SOLUTIONS[task.id]
                res = l6.evaluate_synth(task.id, src)
                self.assertTrue(res["passed"], f"{task.id} failed: {res}")
                self.assertEqual(res["num_passed"], 1 << task.n_data)
                self.assertGreaterEqual(res["fidelity"], 1.0 - 1e-12)
                self.assertLess(res["max_error"], 1e-12)
                self.assertAlmostEqual(res["max_ancilla_leakage"], 0.0, places=14)
                if task.max_gates is not None:
                    self.assertLessEqual(res["gate_count"], task.max_gates)
                if task.max_t is not None:
                    self.assertLessEqual(res["t_count"], task.max_t)
                if task.max_cx is not None:
                    self.assertLessEqual(res["cx_count"], task.max_cx)

    def test_pq03_wrong_carry_order_fails(self) -> None:
        wrong_order = """
        circuit solve(q[4]) {
            // BUG: overwrites q[3] before computing carry!
            cx q[1], q[3];
            ccx q[1], q[3], q[2];
            cx q[0], q[2];
        }
        """
        res = l6.evaluate_synth("pq03_inplace_2bit_modular_adder", wrong_order)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "UnitaryMismatch")

    def test_pq05_rejects_state_prep_shortcut_and_achieves_exact_grover_amplification(self) -> None:
        # State-prep shortcut prepares 1/2 (|0011> + |0110> + |1100> + |1001>) directly from |0000>
        # WITHOUT implementing the full 16x16 Grover iterate G = D * O_M!
        shortcut = """
        circuit solve(q[4], anc[2]) {
            h q[0];
            h q[1];
            x q[2];
            x q[3];
            cx q[0], q[2];
            cx q[1], q[3];
        }
        """
        # Confirm it DOES prepare the 4 marked states from |0000>
        expected_probs = np.array(
            [0.25 if x in {0b0011, 0b0110, 0b1100, 0b1001} else 0.0 for x in range(16)]
        )
        sp_res = pq.verify_state_prep(shortcut, expected_probs, n_data=4, n_anc=2, mode="probs")
        self.assertTrue(sp_res["passed"])

        # Yet it MUST FAIL full 16x16 unitary verification for pq05!
        u_res = l6.evaluate_synth("pq05_perfect_grover_cyclic_pairs", shortcut)
        self.assertFalse(u_res["passed"])
        self.assertEqual(u_res["error_type"], "UnitaryMismatch")

        # Conversely, reference pq05 applied to |s> = H^4 |0000> gives 100% probability on M!
        psi_s = np.zeros(64, dtype=np.complex128)
        for x in range(16):
            psi_s[x << 2] = 0.25
        psi_out = pq.simulate_statevector(
            l6.REFERENCE_SOLUTIONS["pq05_perfect_grover_cyclic_pairs"],
            initial_state=psi_s,
        ).reshape(16, 4)
        self.assertLess(float(np.sum(np.abs(psi_out[:, 1:]) ** 2)), 1e-15)
        probs = np.abs(psi_out[:, 0]) ** 2
        self.assertLess(float(np.max(np.abs(probs - expected_probs))), 1e-14)

    def test_all_6_trace_tasks_exact_16ths_and_phase_sensitivity(self) -> None:
        self.assertEqual(len(l6.TRACE_TASKS), 6)
        four_qubit_count = sum(1 for t in l6.TRACE_TASKS if t.n_qubits == 4)
        self.assertGreaterEqual(four_qubit_count, 4)

        for task in l6.TRACE_TASKS:
            with self.subTest(task_id=task.id):
                cc = pq.compile_circuit(task.code, circuit_name="solve")
                self.assertEqual(cc.total_qubits, task.n_qubits)
                self.assertGreaterEqual(cc.gate_count, 12)
                self.assertLessEqual(cc.gate_count, 22)

                vec16 = pq.simulate_probs_16ths(task.code, circuit_name="solve")
                self.assertEqual(len(vec16), 1 << task.n_qubits)
                self.assertEqual(sum(vec16), 16)
                self.assertEqual(vec16, task.expected_output)
                self.assertGreaterEqual(len(set(vec16)), 3)

                # Verify evaluate_trace strictness
                self.assertTrue(l6.evaluate_trace(task.id, list(task.expected_output))["passed"])
                bad_vec = list(task.expected_output)
                bad_vec[0] += 1
                self.assertFalse(l6.evaluate_trace(task.id, bad_vec)["passed"])
                # Strict bool != int check
                bool_vec = [bool(v) if v in (0, 1) else v for v in task.expected_output]
                if any(isinstance(v, bool) for v in bool_vec):
                    self.assertFalse(l6.evaluate_trace(task.id, bool_vec)["passed"])

                # Verify ZERO dead ops and 100% phase sensitivity across every expanded op!
                base_probs = pq.simulate_probs(task.code, circuit_name="solve")
                for i, op in enumerate(cc.ops):
                    ops_del = cc.ops[:i] + cc.ops[i + 1 :]
                    v = np.zeros(1 << cc.total_qubits, dtype=np.complex128)
                    v[0] = 1.0
                    t = v.reshape((2,) * cc.total_qubits + (1,))
                    pq._apply_ops_to_tensor(ops_del, cc.total_qubits, t)
                    p_del = np.abs(t.reshape(-1)) ** 2
                    self.assertGreater(
                        float(np.max(np.abs(p_del - base_probs))),
                        1e-6,
                        f"Dead op #{i} ({op.gate} {op.wires}) in {task.id}",
                    )
                    if op.gate in ("t", "tdg", "s", "sdg"):
                        flipped = pq.PRIMITIVE_ADJOINT[op.gate]
                        ops_flip = (
                            cc.ops[:i]
                            + (pq.PrimitiveOp(flipped, op.wires, op.line),)
                            + cc.ops[i + 1 :]
                        )
                        v2 = np.zeros(1 << cc.total_qubits, dtype=np.complex128)
                        v2[0] = 1.0
                        t2 = v2.reshape((2,) * cc.total_qubits + (1,))
                        pq._apply_ops_to_tensor(ops_flip, cc.total_qubits, t2)
                        p_flip = np.abs(t2.reshape(-1)) ** 2
                        self.assertGreater(
                            float(np.max(np.abs(p_flip - base_probs))),
                            1e-6,
                            f"Phase-insensitive op #{i} ({op.gate} {op.wires}) in {task.id}",
                        )

    def test_spec_worked_examples(self) -> None:
        # Example 1: Bell pair
        ex1 = """
        circuit solve(q[2]) {
            h q[0];
            cx q[0], q[1];
        }
        """
        self.assertEqual(pq.simulate_probs_16ths(ex1), [8, 0, 0, 8])

        # Example 2: 2-qubit ancilla-uncomputed phase flip
        ex2 = """
        circuit solve(q[2], anc[1]) {
            ccx q[0], q[1], anc[0];
            z anc[0];
            uncompute {
                ccx q[0], q[1], anc[0];
            }
        }
        """
        res = pq.verify_unitary(ex2, np.diag([1, 1, 1, -1]), n_data=2, n_anc=1)
        self.assertTrue(res["passed"])
        self.assertAlmostEqual(res["max_ancilla_leakage"], 0.0, places=14)

    def test_prompts_and_verify_all(self) -> None:
        for task in l6.SYNTH_TASKS:
            prompt = l6.build_synth_prompt(task)
            self.assertIn("PotetoQ Language Specification", prompt)
            self.assertIn(task.id, prompt)
            self.assertIn(task.signature, prompt)

        for task in l6.TRACE_TASKS:
            prompt = l6.build_trace_prompt(task)
            self.assertIn("PotetoQ Language Specification", prompt)
            self.assertIn(task.id, prompt)
            self.assertIn(task.code, prompt)

        report = l6.verify_all()
        self.assertEqual(len(report), 12)
        for tid, info in report.items():
            self.assertTrue(info["passed"], f"verify_all failed for {tid}: {info}")


if __name__ == "__main__":
    unittest.main()
