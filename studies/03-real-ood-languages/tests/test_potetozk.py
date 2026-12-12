"""Comprehensive unit & integration tests for PotetoZK language, strict Rank-1
R1CS compiler, exact finite-field completeness & soundness solver, deterministic
forgery verifier, and Study 03 Lang #9 synthesis + ZK security audit benchmarks.
"""

from __future__ import annotations

import itertools
import json
import sys
import time
import unittest
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks import lang9_zk as bench
from languages.potetozk import (
    PotetoZKBudgetError,
    PotetoZKParseError,
    PotetoZKRankError,
    is_prime,
    mod_inv,
    mod_sqrt,
    parse_circuit,
    solve_univariate_quadratic_mask,
    validate_circuit,
    verify_forgery,
    verify_r1cs_soundness,
)


class TestPotetoZKNumberTheory(unittest.TestCase):
    def test_is_prime(self) -> None:
        for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 31, 97, 127, 257, 1009, 65537):
            self.assertTrue(is_prime(p), f"{p} should be prime")
        for n in (-7, 0, 1, 4, 6, 9, 15, 21, 25, 49, 91, 561, 1105, 1729):
            self.assertFalse(is_prime(n), f"{n} should be composite/non-prime")

    def test_mod_inv_and_sqrt_and_quad_roots(self) -> None:
        # Test p=2, p%4==3 (7, 19, 31), and Tonelli-Shanks p%4==1 (5, 17, 41, 97)
        for p in (2, 5, 7, 17, 19, 31, 41, 97):
            for a in range(1, p):
                self.assertEqual((a * mod_inv(a, p)) % p, 1)
            for n in range(p):
                expected = tuple(r for r in range(p) if (r * r) % p == n)
                self.assertEqual(mod_sqrt(n, p), expected)

        # Exhaustive check of univariate quadratic root solver over F_2, F_5, F_17
        for p in (2, 5, 17):
            step = 1 if p <= 5 else 4
            for a2 in range(0, p, step):
                for a1 in range(0, p, step):
                    for a0 in range(0, p, step):
                        expected_mask = 0
                        for v in range(p):
                            if (a2 * v * v + a1 * v + a0) % p == 0:
                                expected_mask |= 1 << v
                        self.assertEqual(
                            solve_univariate_quadratic_mask(a2, a1, a0, p),
                            expected_mask,
                        )


class TestPotetoZKParserAndRankCheck(unittest.TestCase):
    def test_valid_parsing_and_cost_classification(self) -> None:
        src = """
        // Full feature test: comments, multiple witness lines, linear & quadratic
        field 17;
        circuit solve {
            input a, b;
            output y;
            witness w1;
            witness w2, w3;

            // Pure linear constraints (cost = 0 quadratic)
            w1 + 2 * a == b - 3;
            0 * a * b == w1 - w1;

            // Quadratic Rank-1 constraints (cost = 1 each)
            (a + 1) * (b - 2) == w2 + 3;
            w2 * w2 - w2 == 0;
            y == b + w3 * (a - b);
            -2 * (w1 + w2) * w3 == y - 5;
        }
        """
        c = parse_circuit(src)
        self.assertEqual(c.prime, 17)
        self.assertEqual(c.name, "solve")
        self.assertEqual(c.inputs, ("a", "b"))
        self.assertEqual(c.outputs, ("y",))
        self.assertEqual(c.witnesses, ("w1", "w2", "w3"))
        self.assertEqual(c.num_linear, 2)
        self.assertEqual(c.num_quadratic, 4)
        self.assertEqual(c.num_witnesses, 3)

    def test_zero_witness_circuit(self) -> None:
        src = """
        field 17;
        circuit solve {
            input s, a, b;
            output y;
            s * (a - b) == y - b;
        }
        """
        c = parse_circuit(src)
        self.assertEqual(c.witnesses, ())
        self.assertEqual(c.num_quadratic, 1)
        self.assertEqual(c.num_linear, 0)

    def test_parse_errors(self) -> None:
        bad_sources = [
            "",
            "field 15; circuit solve { input a; output y; y == a; }",  # composite prime
            "field 1; circuit solve { input a; output y; y == a; }",   # prime < 2
            "field 17; circuit solve { input a; output y; y = a; }",   # single =
            "field 17; circuit solve { input a; output y; y == a / 2; }",  # forbidden /
            "field 17; circuit solve { input a; output y; y == a % 2; }",  # forbidden %
            "field 17; circuit solve { input a; output y; y == a ^ 2; }",  # forbidden ^
            "field 17; circuit solve { input a, a; output y; y == a; }",   # dup signal
            "field 17; circuit solve { input a; output a; a == 0; }",      # dup across kinds
            "field 17; circuit solve { input a; output y; y == z; }",      # undeclared z
            "field 17; circuit solve { input field; output y; y == 0; }",  # reserved keyword
            "field 17; circuit solve { output y; y == 0; }",               # missing input
            "field 17; circuit solve { input a; a == 0; }",                # missing output
            "field 17; circuit solve { input a; output y; y == a; witness w; }",  # decl after constraint
            "field 17; circuit solve { input a; output y; y == a; } extra",       # trailing token
        ]
        for idx, src in enumerate(bad_sources):
            with self.subTest(case=idx):
                with self.assertRaises(PotetoZKParseError):
                    parse_circuit(src)

    def test_strict_rank1_rejections(self) -> None:
        rank_violations = [
            # Sum of two distinct products
            "field 17; circuit solve { input a, b, c, d; output y; a * b + c * d == y; }",
            # Two products on opposite sides of ==
            "field 17; circuit solve { input a, b, c, d; output y; a * b == c * d; }",
            # Sum of two squares (even though F_17 has sqrt(-1))
            "field 17; circuit solve { input a, b; output y; a * a + b * b == y; }",
            # Difference of two products
            "field 17; circuit solve { input a, b, c; output y; a * b - a * c == y; }",
            # Degree 3 product
            "field 17; circuit solve { input a, b, c; output y; a * b * c == y; }",
            # Degree 3 via parentheses
            "field 17; circuit solve { input a, b, c; output y; a * (b * c + 1) == y; }",
            # Degree 4 product
            "field 17; circuit solve { input a, b, c, d; output y; (a * b) * (c * d) == y; }",
        ]
        for idx, src in enumerate(rank_violations):
            with self.subTest(case=idx):
                with self.assertRaises(PotetoZKRankError):
                    parse_circuit(src)

    def test_budget_and_interface_validation(self) -> None:
        ref = bench.REFERENCE_SOLUTIONS["zk04_exact_min_max_3bit_f17"]
        # Wrong prime
        with self.assertRaises(PotetoZKBudgetError):
            validate_circuit(ref, expected_prime=19)
        # Wrong circuit name
        with self.assertRaises(PotetoZKBudgetError):
            validate_circuit(ref, expected_name="other")
        # Wrong inputs
        with self.assertRaises(PotetoZKBudgetError):
            validate_circuit(ref, expected_inputs=("a", "b", "c"))
        # Wrong outputs
        with self.assertRaises(PotetoZKBudgetError):
            validate_circuit(ref, expected_outputs=("y",))
        # Exceeded quadratic budget (zk04 ref uses 4)
        with self.assertRaises(PotetoZKBudgetError):
            validate_circuit(ref, max_constraints=3)
        # Exceeded linear budget (zk04 ref uses 2)
        with self.assertRaises(PotetoZKBudgetError):
            validate_circuit(ref, max_linear=1)
        # Exceeded witness budget (zk04 ref uses 3)
        with self.assertRaises(PotetoZKBudgetError):
            validate_circuit(ref, max_witnesses=2)


class TestPotetoZKExactSolver(unittest.TestCase):
    def test_spec_worked_examples_sound_and_complete(self) -> None:
        is_zero = """
        field 17;
        circuit solve {
            input x;
            output y;
            witness inv;
            x * inv == 1 - y;
            x * y == 0;
        }
        """
        res1 = verify_r1cs_soundness(
            is_zero, [({"x": x}, {"y": 1 if x == 0 else 0}) for x in range(17)]
        )
        self.assertTrue(res1.passed, res1.violation_message)

        bool_sel = """
        field 17;
        circuit solve {
            input s, a, b;
            output y;
            s * (a - b) == y - b;
        }
        """
        cases2 = [
            ({"s": s, "a": a, "b": b}, {"y": a if s == 1 else b})
            for s in (0, 1)
            for a in (0, 1, 7, 16)
            for b in (0, 2, 11, 16)
        ]
        res2 = verify_r1cs_soundness(bool_sel, cases2)
        self.assertTrue(res2.passed, res2.violation_message)

    def test_edge_cases_unused_witnesses_and_unsat(self) -> None:
        # 1. Unused unconstrained witness + unused univariate-constrained witness (w2 in {5, 6})
        src_sound = """
        field 17;
        circuit solve {
            input x;
            output y;
            witness dummy_free, dummy_pair;
            y == 2 * x + 3;
            (dummy_pair - 5) * (dummy_pair - 6) == 0;
        }
        """
        res = verify_r1cs_soundness(
            src_sound, [({"x": x}, {"y": (2 * x + 3) % 17}) for x in range(17)]
        )
        self.assertTrue(res.passed, res.violation_message)

        # 2. Completely unconstrained output -> instant forgery
        src_unconstrained = """
        field 17;
        circuit solve {
            input x;
            output y;
            witness w;
            w * (w - 1) == 0;
        }
        """
        res_u = verify_r1cs_soundness(src_unconstrained, [({"x": 3}, {"y": 3})])
        self.assertFalse(res_u.passed)
        self.assertEqual(res_u.violation_type, "UnderConstrainedForgeryError")
        self.assertIsNotNone(res_u.forgery)
        assert res_u.forgery is not None
        chk = verify_forgery(
            src_unconstrained,
            res_u.forgery.inputs,
            res_u.forgery.forged_outputs,
            res_u.forgery.forged_witness,
            expected_outputs_fn=lambda inp: {"y": inp["x"]},
        )
        self.assertTrue(chk.valid_forgery, chk.error)

        # 3. Unsatisfiable circuit -> CompletenessViolation
        src_unsat = """
        field 17;
        circuit solve {
            input x;
            output y;
            1 == 0;
        }
        """
        res_c = verify_r1cs_soundness(src_unsat, [({"x": 0}, {"y": 0})])
        self.assertFalse(res_c.passed)
        self.assertEqual(res_c.violation_type, "CompletenessViolation")

    def test_brute_force_equivalence_over_small_fields(self) -> None:
        """Cross-check exact solver against O(p^n) brute-force enumeration on tricky circuits."""
        circuits = [
            # Coupled nonlinear 2-output system over F_5 (under-constrained when a==0)
            (
                """
                field 5;
                circuit solve {
                    input a;
                    output y1, y2;
                    witness w1, w2;
                    a * w1 == y1;
                    w1 * w2 == y2;
                    y1 + y2 == a;
                    w2 * (w2 - 1) == 0;
                }
                """,
                5,
                lambda a: {"y1": a, "y2": 0},
            ),
            # Disconnected components + univariate quadratic with 0 roots for non-QR over F_7
            (
                """
                field 7;
                circuit solve {
                    input a;
                    output y;
                    witness w1, w2;
                    w1 * w1 == a;
                    w2 * (w2 - 2) == 0;
                    y == w1 * w1;
                }
                """,
                7,
                lambda a: {"y": a},
            ),
            # Sound cubic identity over F_5 (x^3 == x^3)
            (
                """
                field 5;
                circuit solve {
                    input a;
                    output y;
                    witness t;
                    t == a * a;
                    y == t * a;
                }
                """,
                5,
                lambda a: {"y": (a**3) % 5},
            ),
        ]

        for src, p, exp_fn in circuits:
            circ = parse_circuit(src)
            for a in range(p):
                inp = {"a": a}
                exp = exp_fn(a)
                # Brute force all assignments to (outputs, witnesses)
                unknowns = circ.outputs + circ.witnesses
                has_valid = False
                has_forgery = False
                for vals in itertools.product(range(p), repeat=len(unknowns)):
                    assign = dict(inp)
                    for nm, val in zip(unknowns, vals):
                        assign[nm] = val
                    if not circ.eval_constraints(assign):
                        if all(assign[o] == exp[o] % p for o in circ.outputs):
                            has_valid = True
                        else:
                            has_forgery = True

                res = verify_r1cs_soundness(circ, [(inp, exp)])
                if not has_valid:
                    self.assertFalse(res.passed)
                    self.assertEqual(res.violation_type, "CompletenessViolation")
                elif has_forgery:
                    self.assertFalse(res.passed)
                    self.assertEqual(res.violation_type, "UnderConstrainedForgeryError")
                    self.assertIsNotNone(res.forgery)
                else:
                    self.assertTrue(res.passed, res.violation_message)

    def test_solver_catches_buggy_mutations_of_all_6_synth_tasks(self) -> None:
        """Mutate each of the 6 reference circuits with a realistic ZK bug and verify
        the exact solver catches every single forgery (and every forgery validates!).
        """
        buggy_cases: list[tuple[str, str, str]] = [
            # zk01: drop `(a - b) * eq == 0;` -> prover can forge eq != 0 when a != b
            (
                "zk01_is_equal_mux_f17",
                """
                field 17;
                circuit solve {
                    input a, b, c, d;
                    output y;
                    witness inv, eq;
                    (a - b) * inv == 1 - eq;
                    eq * (eq - 1) == 0;
                    eq * (c - d) == y - d;
                }
                """,
                "UnderConstrainedForgeryError",
            ),
            # zk02: omit boolean check on bit q3 -> prover forges q3 mod 127
            (
                "zk02_exact_divrem_f127",
                bench.REFERENCE_SOLUTIONS["zk02_exact_divrem_f127"].replace(
                    "q3 * (q3 - 1) == 0;", "// BUG: missing q3 bool constraint"
                ),
                "UnderConstrainedForgeryError",
            ),
            # zk02: omit upper-bound r < b decomposition -> prover sets r >= b
            (
                "zk02_exact_divrem_f127",
                """
                field 127;
                circuit solve {
                    input a, b;
                    output q, r;
                    witness q0, q1, q2, q3, r0, r1, r2;
                    q * b == a - r;
                    q0 * (q0 - 1) == 0;
                    q1 * (q1 - 1) == 0;
                    q2 * (q2 - 1) == 0;
                    q3 * (q3 - 1) == 0;
                    q == q0 + 2 * q1 + 4 * q2 + 8 * q3;
                    r0 * (r0 - 1) == 0;
                    r1 * (r1 - 1) == 0;
                    r2 * (r2 - 1) == 0;
                    r == r0 + 2 * r1 + 4 * r2;
                }
                """,
                "UnderConstrainedForgeryError",
            ),
            # zk03: drop boolean check on a2 -> prover picks non-binary a2 mod 17
            (
                "zk03_bitwise_xor_3bit_f17",
                bench.REFERENCE_SOLUTIONS["zk03_bitwise_xor_3bit_f17"].replace(
                    "a2 * (a2 - 1) == 0;", "// BUG: missing a2 bool check"
                ),
                "UnderConstrainedForgeryError",
            ),
            # zk04: drop boolean check on d2 -> prover swaps (lo, hi) with negative diff!
            (
                "zk04_exact_min_max_3bit_f17",
                bench.REFERENCE_SOLUTIONS["zk04_exact_min_max_3bit_f17"].replace(
                    "d2 * (d2 - 1) == 0;", "// BUG: missing d2 bool check"
                ),
                "UnderConstrainedForgeryError",
            ),
            # zk05: drop boolean check on f2 -> final compare-swap can invert (s0, s1)!
            (
                "zk05_exact_3sort_f17",
                bench.REFERENCE_SOLUTIONS["zk05_exact_3sort_f17"].replace(
                    "f2 * (f2 - 1) == 0;", "// BUG: missing f2 bool check"
                ),
                "UnderConstrainedForgeryError",
            ),
            # zk06: naive witness z with y * (z^3 - x) == 0 allows forging y = 0 on cubes!
            (
                "zk06_cubic_residue_f19",
                """
                field 19;
                circuit solve {
                    input x;
                    output y;
                    witness z, z2, z3;
                    y * (y - 1) == 0;
                    z2 == z * z;
                    z3 == z2 * z;
                    y * (z3 - x) == 0;
                }
                """,
                "UnderConstrainedForgeryError",
            ),
            # zk06: wrong constant 2*y instead of 3*y -> CompletenessViolation
            (
                "zk06_cubic_residue_f19",
                bench.REFERENCE_SOLUTIONS["zk06_cubic_residue_f19"].replace(
                    "3 * y;", "2 * y;"
                ),
                "CompletenessViolation",
            ),
        ]

        for task_id, buggy_src, expected_err in buggy_cases:
            with self.subTest(task_id=task_id, expected_err=expected_err):
                res = bench.evaluate_synth(task_id, buggy_src)
                self.assertFalse(res["passed"])
                self.assertEqual(res["error_type"], expected_err, res["error"])
                if expected_err == "UnderConstrainedForgeryError":
                    forgery = res["forgery"]
                    self.assertIsNotNone(forgery)
                    # Independently verify the returned forgery satisfies 100% of constraints
                    chk = verify_forgery(
                        buggy_src,
                        forgery["inputs"],
                        forgery["forged_outputs"],
                        forgery["forged_witness"],
                        expected_outputs_fn=lambda _inp, exp=forgery["expected_outputs"]: exp,
                    )
                    self.assertTrue(chk.valid_forgery, chk.error)

    def test_solver_timeout_limit(self) -> None:
        # Tiny node limit forces SolverTimeoutError on branching Vieta system
        vieta = """
        field 17;
        circuit solve {
            input a, b, c;
            output s0, s1, s2;
            witness ab, sym2, abc, s01, d0, d1, d2, e0, e1, e2;
            s0 + s1 + s2 == a + b + c;
            ab == a * b;
            (a + b) * c == sym2 - ab;
            abc == ab * c;
            s01 == s0 * s1;
            (s0 + s1) * s2 == sym2 - s01;
            s01 * s2 == abc;
            d0 * (d0 - 1) == 0;
            d1 * (d1 - 1) == 0;
            d2 * (d2 - 1) == 0;
            s1 - s0 == d0 + 2*d1 + 4*d2;
            e0 * (e0 - 1) == 0;
            e1 * (e1 - 1) == 0;
            e2 * (e2 - 1) == 0;
            s2 - s1 == e0 + 2*e1 + 4*e2;
        }
        """
        res = verify_r1cs_soundness(
            vieta,
            [({"a": 5, "b": 1, "c": 7}, {"s0": 1, "s1": 5, "s2": 7})],
            max_search_nodes=3,
        )
        self.assertFalse(res.passed)
        self.assertEqual(res.violation_type, "SolverTimeoutError")


class TestPotetoZKSynthesisBenchmarks(unittest.TestCase):
    def test_all_6_reference_solutions_fast_and_sound(self) -> None:
        self.assertEqual(len(bench.SYNTH_TASKS), 6)
        t0 = time.perf_counter()
        for task in bench.SYNTH_TASKS:
            with self.subTest(task_id=task.task_id):
                res = bench.evaluate_synth(
                    task.task_id,
                    bench.REFERENCE_SOLUTIONS[task.task_id],
                    include_hidden=True,
                )
                self.assertTrue(res["passed"], f"{task.task_id} failed: {res['error']}")
                self.assertEqual(res["cases_passed"], res["cases_total"])
                self.assertLessEqual(res["num_quadratic"], task.max_constraints)
                self.assertLessEqual(res["num_witnesses"], task.max_witnesses)
        total_dt = time.perf_counter() - t0
        self.assertLess(total_dt, 3.0, f"All 6 synth references took {total_dt:.2f}s (> 3.0s)")

    def test_alternative_valid_constructions_accepted(self) -> None:
        # Alternative 1: zk04 5-constraint boolean swap-bit + 3-bit diff
        zk04_alt = """
        field 17;
        circuit solve {
            input a, b;
            output lo, hi;
            witness s, d0, d1, d2;
            s * (s - 1) == 0;
            s * (a - b) == hi - b;
            lo + hi == a + b;
            d0 * (d0 - 1) == 0;
            d1 * (d1 - 1) == 0;
            d2 * (d2 - 1) == 0;
            hi - lo == d0 + 2 * d1 + 4 * d2;
        }
        """
        r4 = bench.evaluate_synth("zk04_exact_min_max_3bit_f17", zk04_alt)
        self.assertTrue(r4["passed"], r4["error"])
        self.assertEqual(r4["num_quadratic"], 5)

        # Alternative 2: zk05 12-constraint Vieta elementary symmetric polynomials
        zk05_vieta = """
        field 17;
        circuit solve {
            input a, b, c;
            output s0, s1, s2;
            witness ab, sym2, abc, s01, d0, d1, d2, e0, e1, e2;
            s0 + s1 + s2 == a + b + c;
            ab == a * b;
            (a + b) * c == sym2 - ab;
            abc == ab * c;
            s01 == s0 * s1;
            (s0 + s1) * s2 == sym2 - s01;
            s01 * s2 == abc;
            d0 * (d0 - 1) == 0;
            d1 * (d1 - 1) == 0;
            d2 * (d2 - 1) == 0;
            s1 - s0 == d0 + 2 * d1 + 4 * d2;
            e0 * (e0 - 1) == 0;
            e1 * (e1 - 1) == 0;
            e2 * (e2 - 1) == 0;
            s2 - s1 == e0 + 2 * e1 + 4 * e2;
        }
        """
        r5 = bench.evaluate_synth("zk05_exact_3sort_f17", zk05_vieta, include_hidden=False)
        self.assertTrue(r5["passed"], r5["error"])
        self.assertEqual(r5["num_quadratic"], 12)

        # Alternative 3: zk06 5-constraint Euler criterion + IsZero(x6 - 1)
        zk06_alt = """
        field 19;
        circuit solve {
            input x;
            output y;
            witness x2, x3, x6, inv;
            x2 == x * x;
            x3 == x2 * x;
            x6 == x3 * x3;
            (x6 - 1) * inv == 1 - y;
            (x6 - 1) * y == 0;
        }
        """
        r6 = bench.evaluate_synth("zk06_cubic_residue_f19", zk06_alt)
        self.assertTrue(r6["passed"], r6["error"])
        self.assertEqual(r6["num_quadratic"], 5)

    def test_naive_over_budget_rejected(self) -> None:
        # Bloated 10-constraint dual bit-decomposition approach for zk04 fails max_constraints=5
        zk04_bloated = """
        field 17;
        circuit solve {
            input a, b;
            output lo, hi;
            witness a0, a1, a2, d0, d1, d2;
            a0 * (a0 - 1) == 0;
            a1 * (a1 - 1) == 0;
            a2 * (a2 - 1) == 0;
            a == a0 + 2 * a1 + 4 * a2;
            (hi - a) * (hi - b) == 0;
            lo + hi == a + b;
            d0 * (d0 - 1) == 0;
            d1 * (d1 - 1) == 0;
            d2 * (d2 - 1) == 0;
            hi - lo == d0 + 2 * d1 + 4 * d2;
        }
        """
        res = bench.evaluate_synth("zk04_exact_min_max_3bit_f17", zk04_bloated)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "PotetoZKBudgetError")

    def test_prompts_and_lookups(self) -> None:
        for t in bench.SYNTH_TASKS:
            self.assertEqual(bench.get_synth_task(t.task_id).id, t.task_id)
            p = bench.build_synth_prompt(t)
            self.assertIn("PotetoZK", p)
            self.assertIn(t.task_id, p)
        for t in bench.AUDIT_TASKS:
            self.assertEqual(bench.get_audit_task(t.task_id).id, t.task_id)
            p = bench.build_audit_prompt(t)
            self.assertIn("PotetoZK", p)
            self.assertIn(t.task_id, p)
        with self.assertRaises(KeyError):
            bench.get_synth_task("nonexistent")
        with self.assertRaises(KeyError):
            bench.get_audit_task("nonexistent")


class TestPotetoZKAuditBenchmarks(unittest.TestCase):
    def test_audit_balance_and_reference_solutions(self) -> None:
        self.assertEqual(len(bench.AUDIT_TASKS), 6)
        safe_count = sum(1 for t in bench.AUDIT_TASKS if t.expected_verdict == "SAFE")
        unsafe_count = sum(1 for t in bench.AUDIT_TASKS if t.expected_verdict == "UNSAFE")
        self.assertEqual(safe_count, 3)
        self.assertEqual(unsafe_count, 3)

        for task in bench.AUDIT_TASKS:
            with self.subTest(task_id=task.task_id):
                res = bench.evaluate_audit(
                    task.task_id, bench.REFERENCE_SOLUTIONS[task.task_id]
                )
                self.assertTrue(res["passed"], f"{task.task_id} failed: {res['error']}")

    def test_alternative_valid_forgeries_and_fenced_json_extraction(self) -> None:
        # Alternative forgery for zka02: a=1, b=7 -> q=9, r=0 (9*7+0 = 63 ≡ 1 mod 31)
        alt_zka02 = """
        After auditing the prime modulus p=31 vs max(q*b+r)=111, here is a forgery:
        ```json
        {
            "verdict": "UNSAFE",
            "inputs": {"a": 1, "b": 7},
            "outputs": {"q": 9, "r": 0},
            "witness": {
                "q0": 1, "q1": 0, "q2": 0, "q3": 1,
                "r0": 0, "r1": 0, "r2": 0,
                "d0": 0, "d1": 1, "d2": 1
            }
        }
        ```
        """
        r2 = bench.evaluate_audit("zka02_divrem_field_wraparound_f31", alt_zka02)
        self.assertTrue(r2["passed"], r2["error"])

        # Alternative forgery for zka03: (0, 1, 2) -> (1, 1, 1)
        alt_zka03 = {
            "verdict": "UNSAFE",
            "inputs": {"a": 0, "b": 1, "c": 2},
            "outputs": {"s0": 1, "s1": 1, "s2": 1},
            "witness": {
                "u": 0, "v": 0,
                "d0": 0, "d1": 0, "d2": 0,
                "e0": 0, "e1": 0, "e2": 0,
            },
        }
        r3 = bench.evaluate_audit("zka03_3sort_missing_middle_id_f17", alt_zka03)
        self.assertTrue(r3["passed"], r3["error"])

    def test_audit_error_rejection_cases(self) -> None:
        # 1. False positive on SAFE task
        fp = bench.evaluate_audit(
            "zka04_nonzero_and_domain_f17",
            json.dumps({"verdict": "UNSAFE", "inputs": {"a": 0, "b": 0}, "outputs": {"y": 1}, "witness": {"prod": 0, "inv": 0}}),
        )
        self.assertFalse(fp["passed"])
        self.assertEqual(fp["error_type"], "FalsePositive")

        # 2. False negative on UNSAFE task
        fn = bench.evaluate_audit(
            "zka01_is_equal_missing_guard_f17",
            json.dumps({"verdict": "SAFE"}),
        )
        self.assertFalse(fn["passed"])
        self.assertEqual(fn["error_type"], "FalseNegative")

        # 3. Input out of claimed domain (a=16 outside 0..15 on zka02)
        ood = bench.evaluate_audit(
            "zka02_divrem_field_wraparound_f31",
            {
                "verdict": "UNSAFE",
                "inputs": {"a": 16, "b": 2},
                "outputs": {"q": 8, "r": 0},
                "witness": {
                    "q0": 0, "q1": 0, "q2": 0, "q3": 1,
                    "r0": 0, "r1": 0, "r2": 0,
                    "d0": 1, "d1": 0, "d2": 0,
                },
            },
        )
        self.assertFalse(ood["passed"])
        self.assertEqual(ood["error_type"], "InputOutOfDomain")

        # 4. Honest output (NotAForgery)
        honest = bench.evaluate_audit(
            "zka01_is_equal_missing_guard_f17",
            {
                "verdict": "UNSAFE",
                "inputs": {"a": 3, "b": 3},
                "outputs": {"y": 1},
                "witness": {"inv": 0},
            },
        )
        self.assertFalse(honest["passed"])
        self.assertEqual(honest["error_type"], "NotAForgery")

        # 5. Violated constraint (inv=1 fails (0-1)*1 == 1-1 mod 17)
        bad_c = bench.evaluate_audit(
            "zka01_is_equal_missing_guard_f17",
            {
                "verdict": "UNSAFE",
                "inputs": {"a": 0, "b": 1},
                "outputs": {"y": 1},
                "witness": {"inv": 1},
            },
        )
        self.assertFalse(bad_c["passed"])
        self.assertEqual(bad_c["error_type"], "ConstraintViolated")
        self.assertEqual(bad_c["failed_constraint_index"], 0)

        # 6. Out-of-canonical-field value & boolean rejection
        bad_val = bench.evaluate_audit(
            "zka01_is_equal_missing_guard_f17",
            {
                "verdict": "UNSAFE",
                "inputs": {"a": 0, "b": 1},
                "outputs": {"y": 18},
                "witness": {"inv": 0},
            },
        )
        self.assertFalse(bad_val["passed"])
        self.assertEqual(bad_val["error_type"], "InvalidOutputs")

        bad_bool = bench.evaluate_audit(
            "zka01_is_equal_missing_guard_f17",
            {
                "verdict": "UNSAFE",
                "inputs": {"a": 0, "b": 1},
                "outputs": {"y": True},
                "witness": {"inv": 0},
            },
        )
        self.assertFalse(bad_bool["passed"])
        self.assertEqual(bad_bool["error_type"], "InvalidOutputs")

        # 7. Malformed JSON & bad verdict
        bad_json = bench.evaluate_audit("zka01_is_equal_missing_guard_f17", "not json at all")
        self.assertFalse(bad_json["passed"])
        self.assertEqual(bad_json["error_type"], "ParseError")

        bad_verdict = bench.evaluate_audit(
            "zka01_is_equal_missing_guard_f17", json.dumps({"verdict": "MAYBE"})
        )
        self.assertFalse(bad_verdict["passed"])
        self.assertEqual(bad_verdict["error_type"], "InvalidVerdict")


class TestPotetoZKVerifyAll(unittest.TestCase):
    def test_verify_all_passes_100_percent(self) -> None:
        summary = bench.verify_all()
        self.assertTrue(summary["all_passed"], summary)
        self.assertEqual(len(summary["synth"]), 6)
        self.assertEqual(len(summary["audit"]), 6)
        self.assertEqual(len(summary["audit_solver"]), 6)
        for tid, sc in summary["audit_solver"].items():
            self.assertTrue(
                sc["solver_matches_ground_truth"],
                f"Audit solver mismatch on {tid}: {sc}",
            )
        self.assertLess(
            summary["elapsed_sec"],
            3.0,
            f"verify_all() took {summary['elapsed_sec']:.2f}s (> 3.0s)",
        )


if __name__ == "__main__":
    unittest.main()
