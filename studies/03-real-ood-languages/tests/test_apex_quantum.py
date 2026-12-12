"""Comprehensive unit, cryptographic, MITM-lower-bound, Clifford+T algebraic,
nested-Hadamard structure, and 100% gate-sensitivity tests for Study 03
`ApexReal-Bench` Pillars 1 & 3 (`benchmarks/apex_quantum.py`).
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

from benchmarks import apex_quantum as bench
from languages import potetoq as pq


# ---------------------------------------------------------------------------
# Helpers for Boolean ANF, Cryptographic Metrics, Local Irreducibility & MITM
# ---------------------------------------------------------------------------


def _anf(n: int, bits_out: list[int]) -> list[int]:
    a = list(bits_out)
    dim = 1 << n
    for i in range(n):
        step = 1 << i
        for m in range(dim):
            if m & step:
                a[m] ^= a[m ^ step]
    return a


def _sbox_du_and_nl(n: int, perm: list[int]) -> tuple[int, int]:
    dim = 1 << n
    max_du = 0
    for dx in range(1, dim):
        cnt: dict[int, int] = {}
        for x in range(dim):
            dy = perm[x] ^ perm[x ^ dx]
            cnt[dy] = cnt.get(dy, 0) + 1
        max_du = max(max_du, max(cnt.values()))

    max_lat = 0
    for b in range(1, dim):
        w = [1 if (bin(b & perm[x]).count("1") & 1) == 0 else -1 for x in range(dim)]
        h = 1
        while h < dim:
            for i in range(0, dim, h * 2):
                for j in range(i, i + h):
                    u, v = w[j], w[j + h]
                    w[j] = u + v
                    w[j + h] = u - v
            h *= 2
        max_lat = max(max_lat, max(abs(v) for v in w))
    nl = (dim // 2) - (max_lat // 2)
    return max_du, nl


def _nct_gate_tables(n: int) -> list[bytes]:
    dim = 1 << n
    tables: list[bytes] = []
    # x
    for t in range(n):
        tb = 1 << (n - 1 - t)
        arr = bytearray(range(256))
        for v in range(dim):
            arr[v] = v ^ tb
        tables.append(bytes(arr))
    # cx
    for c in range(n):
        cb = 1 << (n - 1 - c)
        for t in range(n):
            if c != t:
                tb = 1 << (n - 1 - t)
                arr = bytearray(range(256))
                for v in range(dim):
                    if v & cb:
                        arr[v] = v ^ tb
                tables.append(bytes(arr))
    # ccx
    for c1 in range(n):
        for c2 in range(c1 + 1, n):
            cm = (1 << (n - 1 - c1)) | (1 << (n - 1 - c2))
            for t in range(n):
                if t != c1 and t != c2:
                    tb = 1 << (n - 1 - t)
                    arr = bytearray(range(256))
                    for v in range(dim):
                        if (v & cm) == cm:
                            arr[v] = v ^ tb
                    tables.append(bytes(arr))
    return tables


def _nct_bfs_ball(n: int, tables: list[bytes], depth: int) -> dict[bytes, int]:
    id_b = bytes(range(1 << n))
    visited: dict[bytes, int] = {id_b: 0}
    frontier = [id_b]
    for d in range(1, depth + 1):
        nxt: list[bytes] = []
        for p in frontier:
            tr = p.translate
            for tbl in tables:
                np_ = tr(tbl)
                if np_ not in visited:
                    visited[np_] = d
                    nxt.append(np_)
        frontier = nxt
    return visited


def _mitm_has_circuit_within(
    perm_b: bytes,
    ball: dict[bytes, int],
    tables: list[bytes],
    back_depth: int,
) -> int | None:
    """Return min gate count if reachable within `ball_depth + back_depth`, else `None`."""
    if perm_b in ball:
        return ball[perm_b]
    seen = {perm_b}
    frontier = [perm_b]
    best: int | None = None
    for d in range(1, back_depth + 1):
        nxt: list[bytes] = []
        for p in frontier:
            tr = p.translate
            for tbl in tables:
                np_ = tr(tbl)
                if np_ in ball:
                    cand = d + ball[np_]
                    if best is None or cand < best:
                        best = cand
                if d < back_depth and np_ not in seen:
                    seen.add(np_)
                    nxt.append(np_)
        frontier = nxt
    return best


def _nct_ops_commute(a: pq.PrimitiveOp, b: pq.PrimitiveOp) -> bool:
    if a == b:
        return True
    if a.gate == "ccx" and b.gate == "ccx" and a.wires[-1] == b.wires[-1] and set(a.wires[:-1]) == set(b.wires[:-1]):
        return True
    t1, c1 = a.wires[-1], set(a.wires[:-1])
    t2, c2 = b.wires[-1], set(b.wires[:-1])
    return (t1 not in c2) and (t2 not in c1)


def _same_nct_op(a: pq.PrimitiveOp, b: pq.PrimitiveOp) -> bool:
    if a.gate != b.gate:
        return False
    if a.gate == "ccx":
        return a.wires[-1] == b.wires[-1] and set(a.wires[:-1]) == set(b.wires[:-1])
    return a.wires == b.wires


def _eval_nct_ops_perm(n: int, ops: tuple[pq.PrimitiveOp, ...]) -> list[int]:
    dim = 1 << n
    perm = list(range(dim))
    for op in ops:
        t_bit = 1 << (n - 1 - op.wires[-1])
        c_mask = 0
        for cw in op.wires[:-1]:
            c_mask |= 1 << (n - 1 - cw)
        if c_mask == 0:
            perm = [v ^ t_bit for v in perm]
        else:
            perm = [v ^ t_bit if (v & c_mask) == c_mask else v for v in perm]
    return perm


# ---------------------------------------------------------------------------
# Test Suite 1: Exports, Prompts & Fast 12/12 Verification
# ---------------------------------------------------------------------------


class TestApexQuantumRegistryAndVerifyAll(unittest.TestCase):
    """Verify all required exports, prompt contents, and `< 1s` 12/12 self-verification."""

    def test_required_exports_and_registry(self) -> None:
        required_exports = (
            "SYNTH_TASKS",
            "TRACE_TASKS",
            "REFERENCE_SOLUTIONS",
            "get_synth_task",
            "get_trace_task",
            "build_synth_prompt",
            "build_trace_prompt",
            "evaluate_synth",
            "evaluate_trace",
            "verify_all",
        )
        for name in required_exports:
            self.assertTrue(hasattr(bench, name), f"Missing export: {name}")

        self.assertEqual(len(bench.SYNTH_TASKS), 6)
        self.assertEqual(len(bench.TRACE_TASKS), 6)
        self.assertEqual(bench.TRACE_SCALE, 256)

        expected_synth = [
            "qa01_rev_sbox_4q_9g",
            "qa02_rev_sbox_4q_12g",
            "qa03_rev_sbox_4q_15g",
            "qa04_rev_sbox_5q_12g",
            "qa05_rev_sbox_5q_16g",
            "qa06_3q_nondiag_clifford_t_unitary",
        ]
        expected_trace = [
            "qta01_6q_nested_h_toffoli_web",
            "qta02_6q_full_mid_h_ccx_t",
            "qta03_6q_macro_nested_h_cascade",
            "qta04_7q_nested_h_dual_ccx",
            "qta05_7q_nested_h_5ccx_mesh",
            "qta06_7q_within_nested_h_web",
        ]
        self.assertEqual([t.id for t in bench.SYNTH_TASKS], expected_synth)
        self.assertEqual([t.id for t in bench.TRACE_TASKS], expected_trace)

        for tid in expected_synth:
            task = bench.get_synth_task(tid)
            self.assertEqual(task.n_anc, 0)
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
            self.assertIn("256 * P(", prompt)
            for b in task.targets:
                self.assertIn(b, prompt)

        with self.assertRaises(KeyError):
            bench.get_synth_task("qa99_missing")
        with self.assertRaises(KeyError):
            bench.get_trace_task("qta99_missing")

    def test_verify_all_passes_12_of_12_under_one_second(self) -> None:
        t0 = time.perf_counter()
        report = bench.verify_all()
        dt = time.perf_counter() - t0

        self.assertEqual(len(report), 12)
        self.assertLess(dt, 1.0, f"verify_all() exceeded 1.0s: {dt:.3f}s")
        for tid, res in report.items():
            with self.subTest(task_id=tid):
                self.assertTrue(res["passed"], f"{tid} failed: {res}")
                if res["kind"] == "synthesis":
                    self.assertEqual(res["num_passed"], res["num_total"])
                    self.assertGreaterEqual(res["fidelity"], 1.0 - 1e-9)
                    self.assertLess(res["max_error"], 1e-12)
                    self.assertEqual(res["max_ancilla_leakage"], 0.0)


# ---------------------------------------------------------------------------
# Test Suite 2: Synthesis Properties, Local Irreducibility, MITM & Clifford+T
# ---------------------------------------------------------------------------


class TestApexSynthesisPropertiesAndLowerBounds(unittest.TestCase):
    """Verify S-box cryptographic metrics, irreducibility, MITM lower bounds, budgets & qa06 algebra."""

    def test_4bit_sboxes_crypto_irreducibility_and_mitm_lower_bound(self) -> None:
        # Build exact 4-qubit NCT BFS ball of depth 4 (~0.3s) to prove >= 8 gates via MITM (4 + 3)
        tables4 = _nct_gate_tables(4)
        ball4 = _nct_bfs_ball(4, tables4, depth=4)

        expected_specs = [
            ("qa01_rev_sbox_4q_9g", 9, 10),
            ("qa02_rev_sbox_4q_12g", 12, 13),
            ("qa03_rev_sbox_4q_15g", 15, 16),
        ]
        for tid, ref_gates, max_gates in expected_specs:
            with self.subTest(task_id=tid):
                task = bench.get_synth_task(tid)
                self.assertEqual(task.max_gates, max_gates)
                cc = pq.compile_circuit(bench.REFERENCE_SOLUTIONS[tid])
                self.assertEqual(cc.gate_count, ref_gates)

                # Extract permutation from unitary
                u = task.target_unitary
                perm = [int(np.argmax(np.abs(u[:, x]))) for x in range(16)]
                self.assertEqual(sorted(perm), list(range(16)))
                self.assertEqual(sum(1 for x in range(16) if perm[x] == x), 0)

                # Every output bit has algebraic degree 3 and depends on all 4 inputs
                for bit in range(4):
                    out_b = [(perm[x] >> (3 - bit)) & 1 for x in range(16)]
                    a = _anf(4, out_b)
                    deg = max((bin(m).count("1") for m in range(16) if a[m]), default=0)
                    used = 0
                    for m in range(16):
                        if a[m]:
                            used |= m
                    self.assertEqual(deg, 3)
                    self.assertEqual(used, 15)

                # Optimal DU <= 4 and NL == 4
                du, nl = _sbox_du_and_nl(4, perm)
                self.assertLessEqual(du, 4)
                self.assertEqual(nl, 4)

                # Local irreducibility: no commuting cancellations and no single-gate deletion
                ops = cc.ops
                for i in range(len(ops)):
                    for j in range(i + 1, len(ops)):
                        if _same_nct_op(ops[i], ops[j]):
                            can_commute = all(
                                _nct_ops_commute(ops[i], ops[k]) for k in range(i + 1, j)
                            )
                            self.assertFalse(
                                can_commute,
                                f"{tid}: gates #{i} and #{j} commute-cancel!",
                            )
                    sub_perm = _eval_nct_ops_perm(4, ops[:i] + ops[i + 1 :])
                    self.assertNotEqual(sub_perm, perm, f"{tid}: gate #{i} is redundant!")

                # Meet-in-the-middle lower bound: depth 4 + depth 3 = checks all circuits <= 7 gates
                found_le7 = _mitm_has_circuit_within(bytes(perm), ball4, tables4, back_depth=3)
                self.assertIsNone(
                    found_le7,
                    f"{tid} unexpectedly realizable in {found_le7} <= 7 gates!",
                )

    def test_5bit_sboxes_crypto_irreducibility_and_mitm_check(self) -> None:
        tables5 = _nct_gate_tables(5)
        ball3 = _nct_bfs_ball(5, tables5, depth=3)

        expected_specs = [
            ("qa04_rev_sbox_5q_12g", 12, 13, 0),
            ("qa05_rev_sbox_5q_16g", 16, 17, 2),
        ]
        for tid, ref_gates, max_gates, min_deg4 in expected_specs:
            with self.subTest(task_id=tid):
                task = bench.get_synth_task(tid)
                self.assertEqual(task.n_data, 5)
                self.assertEqual(task.max_gates, max_gates)
                cc = pq.compile_circuit(bench.REFERENCE_SOLUTIONS[tid])
                self.assertEqual(cc.gate_count, ref_gates)

                u = task.target_unitary
                perm = [int(np.argmax(np.abs(u[:, x]))) for x in range(32)]
                self.assertEqual(sorted(perm), list(range(32)))
                self.assertEqual(sum(1 for x in range(32) if perm[x] == x), 0)

                degs = []
                for bit in range(5):
                    out_b = [(perm[x] >> (4 - bit)) & 1 for x in range(32)]
                    a = _anf(5, out_b)
                    deg = max((bin(m).count("1") for m in range(32) if a[m]), default=0)
                    used = 0
                    for m in range(32):
                        if a[m]:
                            used |= m
                    self.assertGreaterEqual(deg, 3)
                    self.assertEqual(used, 31)
                    degs.append(deg)
                self.assertGreaterEqual(sum(1 for d in degs if d >= 4), min_deg4)

                # Local irreducibility: no commuting cancellations, no single-gate deletion,
                # and every 2-gate and 3-gate contiguous window is strictly minimal
                ops = cc.ops
                for i in range(len(ops)):
                    for j in range(i + 1, len(ops)):
                        if _same_nct_op(ops[i], ops[j]):
                            can_commute = all(
                                _nct_ops_commute(ops[i], ops[k]) for k in range(i + 1, j)
                            )
                            self.assertFalse(can_commute)
                    self.assertNotEqual(_eval_nct_ops_perm(5, ops[:i] + ops[i + 1 :]), perm)
                for w in (2, 3):
                    for i in range(len(ops) - w + 1):
                        wp = bytes(_eval_nct_ops_perm(5, ops[i : i + w]))
                        self.assertFalse(wp in ball3 and ball3[wp] < w)

                # MITM depth 3 + 3 proves >= 7 gates
                self.assertIsNone(_mitm_has_circuit_within(bytes(perm), ball3, tables5, back_depth=3))

    def test_qa06_symbolic_parsing_nonclifford_entanglement_and_t_lower_bound(self) -> None:
        task = bench.get_synth_task("qa06_3q_nondiag_clifford_t_unitary")
        self.assertEqual(task.n_data, 3)
        self.assertEqual(task.n_anc, 0)
        self.assertEqual(task.allowed_gates, ("h", "s", "sdg", "t", "tdg", "cx"))
        self.assertEqual(task.max_t, 5)
        self.assertEqual(task.max_gates, 15)
        self.assertTrue(task.allow_global_phase)

        # 1. Exact symbolic matrix parses back within < 1e-15 and is unitary
        u_sym = bench.parse_symbolic_unitary(bench.QA06_SYMBOLIC_MATRIX)
        u_ref = pq.simulate_full_unitary(bench.REFERENCE_SOLUTIONS[task.id])
        self.assertLess(float(np.max(np.abs(u_sym.conj().T @ u_sym - np.eye(8)))), 1e-15)
        self.assertLess(float(np.max(np.abs(u_sym - u_ref))), 1e-15)
        self.assertLess(float(np.max(np.abs(u_sym - task.target_unitary))), 1e-15)

        # 2. Genuinely non-diagonal (every single one of the 64 entries is nonzero)
        self.assertEqual(int(np.sum(np.abs(u_sym) > 1e-9)), 64)

        # 3. Genuinely non-Clifford & provably T_min >= 4 via Pauli conjugation support > 2^3
        I2 = np.eye(2, dtype=np.complex128)
        X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
        Y2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
        Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
        paulis3 = [np.kron(np.kron(a, b), c) for a in (I2, X2, Y2, Z2) for b in (I2, X2, Y2, Z2) for c in (I2, X2, Y2, Z2)]
        gens = [
            np.kron(np.kron(X2, I2), I2), np.kron(np.kron(I2, X2), I2), np.kron(np.kron(I2, I2), X2),
            np.kron(np.kron(Z2, I2), I2), np.kron(np.kron(I2, Z2), I2), np.kron(np.kron(I2, I2), Z2),
        ]
        ud = u_sym.conj().T
        supports = [
            sum(1 for p in paulis3 if abs(np.trace((u_sym @ g @ ud).conj().T @ p)) / 8.0 > 1e-7)
            for g in gens
        ]
        self.assertTrue(all(s > 1 for s in supports), f"Not all Pauli gens non-Clifford: {supports}")
        # Each T gate can at most double Pauli support -> support > 8 proves T-count >= 4!
        self.assertGreater(max(supports), 8, f"Expected Pauli support > 8 (proving T_min >= 4), got {supports}")

        # 4. Maximally entangled across all 3 bipartitions (operator Schmidt rank == 4 on every cut)
        tensor = u_sym.reshape(2, 2, 2, 2, 2, 2)
        for cut_a, cut_b in [((0, 3), (1, 2, 4, 5)), ((1, 4), (0, 2, 3, 5)), ((2, 5), (0, 1, 3, 4))]:
            sv = np.linalg.svd(np.transpose(tensor, cut_a + cut_b).reshape(4, 16), compute_uv=False)
            self.assertEqual(int(np.sum(sv > 1e-7)), 4)

        # 5. Every single gate in reference circuit is non-redundant (even up to global phase)
        cc = pq.compile_circuit(bench.REFERENCE_SOLUTIONS[task.id])
        self.assertEqual(cc.gate_count, 13)
        self.assertEqual(cc.t_count, 5)
        for i in range(len(cc.ops)):
            sub_ops = cc.ops[:i] + cc.ops[i + 1 :]
            mat = np.eye(8, dtype=np.complex128).reshape((2, 2, 2, 8))
            pq._apply_ops_to_tensor(sub_ops, 3, mat)
            u_sub = mat.reshape(8, 8)
            fid = float(abs(np.trace(u_sym.conj().T @ u_sub)) / 8.0)
            self.assertLess(fid, 1.0 - 1e-5, f"qa06 gate #{i} ({cc.ops[i]}) is redundant!")

    def test_synthesis_budget_and_disallowed_gate_enforcement(self) -> None:
        # qa02 tightened max_gates = 13: 14-gate padded circuit MUST fail
        padded_qa02 = bench.REFERENCE_SOLUTIONS["qa02_rev_sbox_4q_12g"].replace(
            "x q[3];", "x q[3]; x q[0]; x q[0];"
        )
        r_qa02 = bench.evaluate_synth("qa02_rev_sbox_4q_12g", padded_qa02)
        self.assertFalse(r_qa02["passed"])
        self.assertEqual(r_qa02["error_type"], "PotetoQBudgetError")

        # qa06: disallowed gate (`ccx` or `x`) rejected
        bad_gate = """
        circuit solve(q[3]) {
            x q[0];
            ccx q[0], q[1], q[2];
        }
        """
        r_bad = bench.evaluate_synth("qa06_3q_nondiag_clifford_t_unitary", bad_gate)
        self.assertFalse(r_bad["passed"])
        self.assertEqual(r_bad["error_type"], "PotetoQGateError")

        # qa06: T-budget overrun (T > 5) rejected
        t_over = bench.REFERENCE_SOLUTIONS["qa06_3q_nondiag_clifford_t_unitary"].replace(
            "s q[2];", "s q[2]; t q[0]; tdg q[0];"
        )
        r_t = bench.evaluate_synth("qa06_3q_nondiag_clifford_t_unitary", t_over)
        self.assertFalse(r_t["passed"])
        self.assertEqual(r_t["error_type"], "PotetoQBudgetError")


# ---------------------------------------------------------------------------
# Test Suite 3: Nested-Hadamard Structure, Connectivity & 100% Gate Sensitivity
# ---------------------------------------------------------------------------


class TestApexTraceNestedHadamardAndSensitivity(unittest.TestCase):
    """Verify nested-Hadamard layers, connectivity, exact 256ths, and 100% gate/phase sensitivity."""

    def test_all_trace_tasks_nested_h_connected_and_100pct_sensitive(self) -> None:
        for task in bench.TRACE_TASKS:
            with self.subTest(task_id=task.id):
                cc = pq.compile_circuit(task.code, circuit_name="solve")
                n = task.n_qubits
                self.assertEqual(cc.total_qubits, n)
                self.assertIn(n, (6, 7))
                if n == 6:
                    self.assertGreaterEqual(cc.gate_count, 32)
                    self.assertLessEqual(cc.gate_count, 38)
                else:
                    self.assertGreaterEqual(cc.gate_count, 34)
                    self.assertLessEqual(cc.gate_count, 42)

                # 1. Verify TWO full intermediate Hadamard interference layers structure:
                #    H^{\otimes n} -> Layer 1 -> mid H (>= 4 distinct qubits) -> Layer 2 -> H^{\otimes n}
                ops = cc.ops
                self.assertEqual([op.gate for op in ops[:n]], ["h"] * n)
                self.assertEqual({op.wires[0] for op in ops[:n]}, set(range(n)))
                self.assertEqual([op.gate for op in ops[-n:]], ["h"] * n)
                self.assertEqual({op.wires[0] for op in ops[-n:]}, set(range(n)))

                interior = ops[n:-n]
                mid_h_indices = [i for i, op in enumerate(interior) if op.gate == "h"]
                self.assertGreaterEqual(len(mid_h_indices), 4, f"{task.id}: mid H layer < 4 qubits")
                # Must form a contiguous mid-circuit H block with non-empty Layer 1 before and Layer 2 after
                self.assertEqual(mid_h_indices, list(range(mid_h_indices[0], mid_h_indices[-1] + 1)))
                self.assertGreater(mid_h_indices[0], 0, f"{task.id}: empty Layer 1")
                self.assertLess(mid_h_indices[-1], len(interior) - 1, f"{task.id}: empty Layer 2")
                mid_h_wires = [interior[i].wires[0] for i in mid_h_indices]
                self.assertEqual(len(set(mid_h_wires)), len(mid_h_wires))

                # Must include ccx, cz, cx, s/sdg, and t/tdg across the interior layers
                gnames = {op.gate for op in interior}
                self.assertTrue({"ccx", "cz", "cx"}.issubset(gnames))
                self.assertTrue(bool(gnames & {"s", "sdg"}))
                self.assertTrue(bool(gnames & {"t", "tdg"}))

                # Verify intermediate state RIGHT AFTER mid-H layer has non-uniform interference
                mid_end = n + mid_h_indices[-1] + 1
                dim = 1 << n
                v_mid = np.zeros(dim, dtype=np.complex128)
                v_mid[0] = 1.0 + 0.0j
                t_mid = v_mid.reshape((2,) * n + (1,))
                pq._apply_ops_to_tensor(ops[:mid_end], n, t_mid)
                p_mid = (t_mid.reshape(dim).real ** 2 + t_mid.reshape(dim).imag ** 2)
                nz_mid = p_mid[p_mid > 1e-9]
                self.assertGreater(float(np.max(nz_mid) - np.min(nz_mid)), 1e-4)

                # 2. Single connected entangling component across all n qubits
                adj: dict[int, set[int]] = {i: set() for i in range(n)}
                for op in ops:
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
                self.assertEqual(len(vis), n, f"{task.id}: disconnected entanglement graph")

                # 3. Exact integer 256*P across ALL 2^n states, >= 3 nonzero, all 4 distinct
                actual = bench.simulate_target_probs_256ths(
                    task.code, task.targets, check_all_states=True
                )
                self.assertEqual(actual, task.expected_output)
                self.assertGreaterEqual(sum(v > 0 for v in actual), 3)
                self.assertEqual(len(set(actual)), 4)

                # 4. 100% single-gate removal sensitivity across ALL expanded gates
                target_ints = [int(b, 2) for b in task.targets]
                for i in range(len(ops)):
                    sub_ops = ops[:i] + ops[i + 1 :]
                    vec = np.zeros(dim, dtype=np.complex128)
                    vec[0] = 1.0 + 0.0j
                    tensor = vec.reshape((2,) * n + (1,))
                    pq._apply_ops_to_tensor(sub_ops, n, tensor)
                    psi = tensor.reshape(dim)
                    probs = psi.real * psi.real + psi.imag * psi.imag
                    shifted = [float(bench.TRACE_SCALE) * float(probs[idx]) for idx in target_ints]
                    diff = max(abs(shifted[k] - actual[k]) for k in range(4))
                    self.assertGreater(
                        diff,
                        1e-6,
                        f"{task.id}: gate #{i} ({ops[i].gate} {ops[i].wires}) had zero effect on targets!",
                    )

                # 5. 100% phase-adjoint flip sensitivity on every t/tdg/s/sdg gate
                adj_map = {"t": "tdg", "tdg": "t", "s": "sdg", "sdg": "s"}
                for i, op in enumerate(ops):
                    if op.gate in adj_map:
                        mod_ops = list(ops)
                        mod_ops[i] = pq.PrimitiveOp(adj_map[op.gate], op.wires)
                        vec = np.zeros(dim, dtype=np.complex128)
                        vec[0] = 1.0 + 0.0j
                        tensor = vec.reshape((2,) * n + (1,))
                        pq._apply_ops_to_tensor(mod_ops, n, tensor)
                        psi = tensor.reshape(dim)
                        probs = psi.real * psi.real + psi.imag * psi.imag
                        shifted = [float(bench.TRACE_SCALE) * float(probs[idx]) for idx in target_ints]
                        diff = max(abs(shifted[k] - actual[k]) for k in range(4))
                        self.assertGreater(
                            diff,
                            1e-6,
                            f"{task.id}: flipping gate #{i} ({op.gate} -> {adj_map[op.gate]}) had zero effect!",
                        )

    def test_potetoq_macro_and_within_apply_usage_in_traces(self) -> None:
        cc3 = pq.compile_circuit(bench.get_trace_task("qta03_6q_macro_nested_h_cascade").code)
        self.assertTrue(cc3.uses_gate_macros)
        self.assertTrue(cc3.uses_uncompute)
        cc6 = pq.compile_circuit(bench.get_trace_task("qta06_7q_within_nested_h_web").code)
        self.assertTrue(cc6.uses_uncompute)

    def test_evaluate_trace_validation(self) -> None:
        t1 = bench.TRACE_TASKS[0]
        ok = bench.evaluate_trace(t1.id, list(t1.expected_output))
        self.assertTrue(ok["passed"])
        self.assertIsNone(ok["error_type"])

        for bad in (
            [0, 0, 0, 0],
            t1.expected_output[:3],
            [float(v) for v in t1.expected_output],
            [True, False, True, False],
            {"ans": t1.expected_output},
            "[10, 2, 13, 5]",
        ):
            with self.subTest(bad=bad):
                res = bench.evaluate_trace(t1.id, bad)
                self.assertFalse(res["passed"])
                self.assertEqual(res["error_type"], "WrongAnswer")


if __name__ == "__main__":
    unittest.main()
