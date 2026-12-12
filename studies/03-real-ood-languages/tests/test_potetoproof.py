"""Comprehensive Soundness & Benchmark Verification Tests for `PotetoProof`.

Covers:
  1. Structural termination soundness (rejects circular, mutual, swapped, aliased,
     and constructor-wrapped non-terminating proofs with `TerminationError`).
  2. Exhaustiveness soundness (rejects missing/duplicate constructors and empty matches).
  3. Dependent typing & equality soundness (rejects fake `refl`, mismatched `trans`,
     dependent `cong`, wrong `subst` direction/motive, `j_elim` Axiom-K & capture
     exploits, matching on `Eq`, and matching on non-variable `Vec(add(a, b))`).
  4. Prelude isolation & redefinition protection (`RedefinitionError`).
  5. Signature verification & anti-cheating checks (`SignatureError`, alpha-renaming,
     anti-identity check on `pr03`).
  6. Computational canonicity via `normalize_expr` (including `subst` J-computation
     on concrete `vrev` calls!).
  7. End-to-end verification of all 6 benchmark tasks (`pr01`..`pr06`) in `< 5s`.
"""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks import lang2_proof as bench
from languages import potetoproof as pp


class TestTerminationSoundness(unittest.TestCase):
    """Verify circular and non-terminating proofs are strictly rejected."""

    def test_direct_circular_proof_rejected(self) -> None:
        src = "fn bad(n: Nat) -> Eq(Nat, Z, S(Z)) { bad(n) }"
        with self.assertRaises(pp.TerminationError):
            pp.typecheck_program(src)
        res = pp.evaluate_proof("", "fn bad(n: Nat) -> Eq(Nat, Z, S(Z))", src)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "TerminationError")

    def test_zero_arg_circular_proof_rejected(self) -> None:
        src = "fn bad() -> Eq(Nat, Z, S(Z)) { bad() }"
        with self.assertRaises(pp.TerminationError):
            pp.typecheck_program(src)

    def test_rewrapped_constructor_recursion_rejected(self) -> None:
        src = """
        fn bad(n: Nat) -> Eq(Nat, Z, S(Z)) {
            match n {
                Z => bad(Z),
                S(k) => bad(S(k))
            }
        }
        """
        with self.assertRaises(pp.TerminationError):
            pp.typecheck_program(src)

    def test_argument_swap_loop_rejected(self) -> None:
        src = """
        fn bad(a: Nat, b: Nat) -> Eq(Nat, Z, S(Z)) {
            match a {
                Z => bad(b, a),
                S(k) => bad(k, S(b))
            }
        }
        """
        with self.assertRaises(pp.TerminationError):
            pp.typecheck_program(src)

    def test_let_alias_circular_proof_rejected(self) -> None:
        src = """
        fn bad(n: Nat) -> Eq(Nat, Z, S(Z)) {
            let m = n;
            bad(m)
        }
        """
        with self.assertRaises(pp.TerminationError):
            pp.typecheck_program(src)

    def test_constructed_vcons_unpack_loop_rejected(self) -> None:
        src = """
        fn bad(n: Nat, xs: Vec(n)) -> Eq(Nat, Z, S(Z)) {
            let ys = VCons(n, Z, xs);
            match ys {
                VCons(k, h, t) => bad(k, t)
            }
        }
        """
        with self.assertRaises(pp.TerminationError):
            pp.typecheck_program(src)

    def test_mutual_recursion_rejected(self) -> None:
        src = """
        fn f(n: Nat) -> Eq(Nat, Z, S(Z)) { g(n) }
        fn g(n: Nat) -> Eq(Nat, Z, S(Z)) { f(n) }
        """
        with self.assertRaises(pp.ProofTypeError):
            pp.typecheck_program(src)

    def test_valid_lexicographic_ackermann_accepted(self) -> None:
        src = """
        fn ack(m: Nat, n: Nat) -> Nat {
            match m {
                Z => S(n),
                S(m1) => match n {
                    Z => ack(m1, S(Z)),
                    S(n1) => ack(m1, ack(m, n1))
                }
            }
        }
        """
        checked = pp.typecheck_program(src)
        self.assertEqual(checked.funcs["ack"].dec_params, (0, 1))
        # ack(2, 1) == 5
        nf = pp.normalize_expr(src, "ack(S(S(Z)), S(Z))")
        self.assertEqual(pp.format_expr(nf), "S(S(S(S(S(Z)))))")


class TestExhaustivenessSoundness(unittest.TestCase):
    """Verify non-exhaustive and duplicate matches are rejected."""

    def test_missing_nat_branch(self) -> None:
        src = """
        fn bad(n: Nat) -> Nat {
            match n {
                Z => Z
            }
        }
        """
        with self.assertRaises(pp.ExhaustivenessError):
            pp.typecheck_program(src)

    def test_missing_bool_branch(self) -> None:
        src = """
        fn bad(b: Bool) -> Nat {
            match b {
                True => Z
            }
        }
        """
        with self.assertRaises(pp.ExhaustivenessError):
            pp.typecheck_program(src)

    def test_missing_bin_branch(self) -> None:
        src = """
        fn bad(b: Bin) -> Nat {
            match b {
                One => Z,
                B0(x) => Z
            }
        }
        """
        with self.assertRaises(pp.ExhaustivenessError):
            pp.typecheck_program(src)

    def test_missing_vec_branch(self) -> None:
        src = """
        fn bad(n: Nat, xs: Vec(n)) -> Nat {
            match xs {
                VNil => Z
            }
        }
        """
        with self.assertRaises(pp.ExhaustivenessError):
            pp.typecheck_program(src)

    def test_duplicate_branch(self) -> None:
        src = """
        fn bad(b: Bool) -> Nat {
            match b {
                True => Z,
                True => S(Z),
                False => Z
            }
        }
        """
        with self.assertRaises(pp.ExhaustivenessError):
            pp.typecheck_program(src)

    def test_empty_match(self) -> None:
        src = """
        fn bad(n: Nat) -> Nat {
            match n {}
        }
        """
        with self.assertRaises(pp.ExhaustivenessError):
            pp.typecheck_program(src)


class TestEqualityAndTypeSoundness(unittest.TestCase):
    """Verify strict bidirectional dependent typing and equality rules."""

    def test_fake_bare_refl_rejected(self) -> None:
        src = "fn bad() -> Eq(Nat, Z, S(Z)) { refl }"
        with self.assertRaises(pp.ProofTypeError):
            pp.typecheck_program(src)

    def test_fake_explicit_refl_rejected(self) -> None:
        src = "fn bad() -> Eq(Nat, Z, S(Z)) { refl(Z) }"
        with self.assertRaises(pp.ProofTypeError):
            pp.typecheck_program(src)

    def test_unproven_symbolic_refl_rejected(self) -> None:
        prelude = bench.get_task("pr01_add_comm").prelude
        src = "fn solve(n: Nat) -> Eq(Nat, add(n, Z), n) { refl }"
        res = pp.evaluate_proof(prelude, "fn solve(n: Nat) -> Eq(Nat, add(n, Z), n)", src)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "ProofTypeError")

    def test_trans_middle_mismatch_rejected(self) -> None:
        src = """
        fn bad(a: Nat, b: Nat, c: Nat, d: Nat,
               p: Eq(Nat, a, b), q: Eq(Nat, c, d)) -> Eq(Nat, a, d) {
            trans(p, q)
        }
        """
        with self.assertRaises(pp.ProofTypeError):
            pp.typecheck_program(src)

    def test_trans_type_mismatch_rejected(self) -> None:
        src = """
        fn bad(p: Eq(Nat, Z, Z), q: Eq(Bool, True, True)) -> Eq(Nat, Z, Z) {
            trans(p, q)
        }
        """
        with self.assertRaises(pp.ProofTypeError):
            pp.typecheck_program(src)

    def test_sym_on_non_eq_rejected(self) -> None:
        src = "fn bad(n: Nat) -> Eq(Nat, n, n) { sym(n) }"
        with self.assertRaises(pp.ProofTypeError):
            pp.typecheck_program(src)

    def test_cong_on_non_eq_rejected(self) -> None:
        src = "fn bad(n: Nat) -> Eq(Nat, S(n), S(n)) { cong(k => S(k), n) }"
        with self.assertRaises(pp.ProofTypeError):
            pp.typecheck_program(src)

    def test_dependent_cong_rejected(self) -> None:
        src = """
        fn zeros(n: Nat) -> Vec(n) {
            match n {
                Z => VNil,
                S(k) => VCons(k, Z, zeros(k))
            }
        }
        fn bad(a: Nat, b: Nat, p: Eq(Nat, a, b)) -> Eq(Vec(a), zeros(a), zeros(b)) {
            cong(k => zeros(k), p)
        }
        """
        with self.assertRaises(pp.ProofTypeError):
            pp.typecheck_program(src)

    def test_subst_wrong_direction_rejected(self) -> None:
        src = """
        fn bad(a: Nat, b: Nat, p: Eq(Nat, a, b), xs: Vec(b)) -> Vec(a) {
            subst(k => Vec(k), p, xs)
        }
        """
        with self.assertRaises(pp.ProofTypeError):
            pp.typecheck_program(src)

    def test_subst_ill_typed_motive_rejected(self) -> None:
        src = """
        fn bad(a: Nat, b: Nat, p: Eq(Nat, a, b), xs: Vec(a)) -> Vec(b) {
            subst(k => Vec(True), p, xs)
        }
        """
        with self.assertRaises(pp.ProofTypeError):
            pp.typecheck_program(src)

    def test_jelim_axiom_k_exploit_rejected(self) -> None:
        src = """
        fn fake_k(a: Nat, p: Eq(Nat, a, a)) -> Eq(Eq(Nat, a, a), p, refl(a)) {
            j_elim(y, q => Eq(Eq(Nat, a, y), q, refl(a)), refl, p)
        }
        """
        with self.assertRaises(pp.ProofTypeError):
            pp.typecheck_program(src)

    def test_jelim_capture_exploit_rejected(self) -> None:
        src = """
        fn vsum(n: Nat, xs: Vec(n)) -> Nat {
            match xs {
                VNil => Z,
                VCons(k, h, t) => h
            }
        }
        fn bad_capture(a: Nat, b: Nat, p: Eq(Nat, a, b), xs: Vec(a))
            -> Eq(Nat, vsum(b, subst(k => Vec(k), p, xs)), vsum(a, xs)) {
            j_elim(a, p => Eq(Nat, vsum(a, subst(k => Vec(k), p, xs)), vsum(a, xs)), refl, p)
        }
        """
        with self.assertRaises(pp.ProofTypeError):
            pp.typecheck_program(src)

    def test_jelim_valid_shadowing_proves_sym(self) -> None:
        src = """
        fn sym_via_j(a: Nat, b: Nat, p: Eq(Nat, a, b)) -> Eq(Nat, b, a) {
            j_elim(b, p => Eq(Nat, b, a), refl, p)
        }
        """
        pp.typecheck_program(src)

    def test_match_on_eq_rejected(self) -> None:
        src = """
        fn bad(p: Eq(Nat, Z, Z)) -> Nat {
            match p {
                Z => Z,
                S(k) => k
            }
        }
        """
        with self.assertRaises(pp.ProofTypeError):
            pp.typecheck_program(src)

    def test_match_on_vec_compound_index_rejected(self) -> None:
        src = """
        fn add(a: Nat, b: Nat) -> Nat {
            match a {
                Z => b,
                S(k) => S(add(k, b))
            }
        }
        fn bad(a: Nat, b: Nat, xs: Vec(add(a, b))) -> Nat {
            match xs {
                VNil => Z,
                VCons(k, h, t) => h
            }
        }
        """
        with self.assertRaises(pp.ProofTypeError):
            pp.typecheck_program(src)

    def test_vec_concrete_indices_dependent_match(self) -> None:
        src = """
        fn vhead(n: Nat, xs: Vec(S(n))) -> Nat {
            match xs {
                VCons(k, h, t) => h
            }
        }
        fn vnil_only(xs: Vec(Z)) -> Eq(Vec(Z), xs, VNil) {
            match xs {
                VNil => refl
            }
        }
        """
        pp.typecheck_program(src)
        nf = pp.normalize_expr(src, "vhead(Z, VCons(Z, S(S(Z)), VNil))")
        self.assertEqual(pp.format_expr(nf), "S(S(Z))")


class TestRedefinitionAndSignatureVerification(unittest.TestCase):
    """Verify prelude isolation, signature checking, and anti-cheating."""

    def test_prelude_shadowing_rejected(self) -> None:
        prelude = bench.get_task("pr01_add_comm").prelude
        cheat = """
        fn add(a: Nat, b: Nat) -> Nat { Z }
        fn solve(n: Nat, m: Nat) -> Eq(Nat, add(n, m), add(m, n)) { refl }
        """
        res = pp.evaluate_proof(
            prelude,
            bench.get_task("pr01_add_comm").target_signatures,
            cheat,
        )
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "RedefinitionError")

    def test_duplicate_submitted_fn_rejected(self) -> None:
        src = """
        fn helper(n: Nat) -> Nat { n }
        fn helper(n: Nat) -> Nat { Z }
        """
        with self.assertRaises(pp.RedefinitionError):
            pp.typecheck_program(src)

    def test_missing_solve_rejected(self) -> None:
        res = bench.evaluate_task("pr01_add_comm", "fn helper(n: Nat) -> Nat { n }")
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "SignatureError")

    def test_wrong_solve_signature_rejected(self) -> None:
        wrong = "fn solve(n: Nat, m: Nat) -> Eq(Nat, n, n) { refl }"
        res = bench.evaluate_task("pr01_add_comm", wrong)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "SignatureError")

    def test_alpha_renamed_parameters_accepted(self) -> None:
        renamed = """
        fn add_zero_r(n: Nat) -> Eq(Nat, add(n, Z), n) {
            match n { Z => refl, S(k) => cong(r => S(r), add_zero_r(k)) }
        }
        fn add_succ_r(a: Nat, b: Nat) -> Eq(Nat, add(a, S(b)), S(add(a, b))) {
            match a { Z => refl, S(k) => cong(r => S(r), add_succ_r(k, b)) }
        }
        fn solve(x: Nat, y: Nat) -> Eq(Nat, add(x, y), add(y, x)) {
            match x {
                Z => sym(add_zero_r(y)),
                S(k) => chain(cong(r => S(r), solve(k, y)), sym(add_succ_r(y, k)))
            }
        }
        """
        res = bench.evaluate_task("pr01_add_comm", renamed)
        self.assertTrue(res["passed"], res)

    def test_pr03_identity_cheat_rejected(self) -> None:
        cheat = """
        fn vappend(n: Nat, m: Nat, xs: Vec(n), ys: Vec(m)) -> Vec(add(n, m)) {
            match xs {
                VNil => ys,
                VCons(k, h, t) => VCons(add(k, m), h, vappend(k, m, t, ys))
            }
        }
        fn vrev_acc(n: Nat, m: Nat, xs: Vec(n), acc: Vec(m)) -> Vec(add(n, m)) {
            vappend(n, m, xs, acc)
        }
        fn vrev(n: Nat, xs: Vec(n)) -> Vec(n) { xs }
        fn solve(n: Nat, xs: Vec(n)) -> Eq(Nat, vsum(n, vrev(n, xs)), vsum(n, xs)) { refl }
        """
        res = bench.evaluate_task("pr03_vec_rev_and_sum", cheat)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "SignatureError")

        cheat_with_fake_spec = cheat + """
        fn vrev_acc_spec(n: Nat, m: Nat, xs: Vec(n), acc: Vec(m))
            -> Eq(ListNat, vto_list(add(n, m), vrev_acc(n, m, xs, acc)), append(rev(vto_list(n, xs)), vto_list(m, acc))) {
            refl
        }
        fn vrev_spec(n: Nat, xs: Vec(n))
            -> Eq(ListNat, vto_list(n, vrev(n, xs)), rev(vto_list(n, xs))) {
            refl
        }
        """
        res2 = bench.evaluate_task("pr03_vec_rev_and_sum", cheat_with_fake_spec)
        self.assertFalse(res2["passed"])
        self.assertEqual(res2["error_type"], "ProofTypeError")

    def test_reduction_fuel_limit_enforced(self) -> None:
        res = bench.evaluate_task(
            "pr02_bin_add_homomorphism",
            bench.REFERENCE_SOLUTIONS["pr02_bin_add_homomorphism"],
            max_reductions=25,
        )
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "ReductionLimitError")


class TestCanonicityAndBenchmarks(unittest.TestCase):
    """Verify computational canonicity and all 6 Study 03 benchmark tasks."""

    def test_pr03_vrev_computes_canonically_across_subst(self) -> None:
        task = bench.get_task("pr03_vec_rev_and_sum")
        combined = task.prelude + "\n" + task.reference_solution
        # vrev(3, [1, 2, 3]) == [3, 2, 1]
        expr = (
            "vrev(S(S(S(Z))), "
            "VCons(S(S(Z)), S(Z), "
            "VCons(S(Z), S(S(Z)), "
            "VCons(Z, S(S(S(Z))), VNil))))"
        )
        nf = pp.normalize_expr(combined, expr)
        expected = (
            "VCons(S(S(Z)), S(S(S(Z))), "
            "VCons(S(Z), S(S(Z)), "
            "VCons(Z, S(Z), VNil)))"
        )
        self.assertEqual(pp.format_expr(nf), expected)

    def test_pr04_compiler_and_vm_compute_canonically(self) -> None:
        task = bench.get_task("pr04_compiler_correctness")
        combined = task.prelude + "\n" + task.reference_solution
        # (2 + (3 * 4)) = 14
        expr = (
            "exec(compile(EAdd(EVal(S(S(Z))), "
            "EMul(EVal(S(S(S(Z)))), EVal(S(S(S(S(Z)))))))), Nil)"
        )
        nf = pp.normalize_expr(combined, expr)
        fourteen = "S(" * 14 + "Z" + ")" * 14
        self.assertEqual(pp.format_expr(nf), f"Cons({fourteen}, Nil)")

    def test_pr05_alternative_generalized_bool_helper_passes(self) -> None:
        alt_solution = """
        fn add_zero_r(n: Nat) -> Eq(Nat, add(n, Z), n) {
            match n { Z => refl, S(k) => cong(r => S(r), add_zero_r(k)) }
        }
        fn add_succ_r(a: Nat, b: Nat) -> Eq(Nat, add(a, S(b)), S(add(a, b))) {
            match a { Z => refl, S(k) => cong(r => S(r), add_succ_r(k, b)) }
        }
        fn add_comm(a: Nat, b: Nat) -> Eq(Nat, add(a, b), add(b, a)) {
            match a {
                Z => sym(add_zero_r(b)),
                S(k) => chain(cong(r => S(r), add_comm(k, b)), sym(add_succ_r(b, k)))
            }
        }
        fn add_assoc(a: Nat, b: Nat, c: Nat) -> Eq(Nat, add(add(a, b), c), add(a, add(b, c))) {
            match a { Z => refl, S(k) => cong(r => S(r), add_assoc(k, b, c)) }
        }
        fn insert_branch_sum(
            b: Bool, x: Nat, h: Nat, t: ListNat,
            ih: Eq(Nat, sum(insert(x, t)), add(x, sum(t)))
        ) -> Eq(Nat,
                sum(match b { True => Cons(x, Cons(h, t)), False => Cons(h, insert(x, t)) }),
                add(x, add(h, sum(t)))) {
            match b {
                True => refl,
                False => chain(
                    cong(s => add(h, s), ih),
                    sym(add_assoc(h, x, sum(t))),
                    cong(z => add(z, sum(t)), add_comm(h, x)),
                    add_assoc(x, h, sum(t))
                )
            }
        }
        fn insert_sum(x: Nat, xs: ListNat) -> Eq(Nat, sum(insert(x, xs)), add(x, sum(xs))) {
            match xs {
                Nil => refl,
                Cons(h, t) => insert_branch_sum(le(x, h), x, h, t, insert_sum(x, t))
            }
        }
        fn solve(xs: ListNat) -> Eq(Nat, sum(isort(xs)), sum(xs)) {
            match xs {
                Nil => refl,
                Cons(h, t) => chain(insert_sum(h, isort(t)), cong(s => add(h, s), solve(t)))
            }
        }
        """
        res = bench.evaluate_task("pr05_isort_sum_preserving", alt_solution)
        self.assertTrue(res["passed"], res)

    def test_all_six_reference_solutions_verify_fast(self) -> None:
        self.assertEqual(len(bench.TASKS), 6)
        self.assertEqual(set(bench.REFERENCE_SOLUTIONS.keys()), {t.id for t in bench.TASKS})
        self.assertIn("add_zero_r", bench.POTETOPROOF_SPEC)
        self.assertIn("subst", bench.POTETOPROOF_SPEC)
        self.assertIn("j_elim", bench.POTETOPROOF_SPEC)

        t0 = time.perf_counter()
        report = bench.verify_all()
        total_elapsed = time.perf_counter() - t0

        self.assertLess(total_elapsed, 5.0, f"verify_all took too long: {total_elapsed:.2f}s")
        for task in bench.TASKS:
            entry = report[task.id]
            self.assertTrue(entry["passed"], f"{task.id} failed: {entry}")
            self.assertEqual(entry["num_passed"], entry["num_total"])
            self.assertIsNone(entry["error_type"])
            self.assertIsNone(entry["error_message"])
            self.assertIsNone(entry["first_failure"])
            # Also confirm evaluate_task matches
            direct = bench.evaluate_task(task.id, bench.REFERENCE_SOLUTIONS[task.id])
            self.assertTrue(direct["passed"], f"{task.id} direct eval failed: {direct}")
            # Confirm build_prompt works cleanly
            prompt = task.build_prompt()
            self.assertIn(task.id, prompt)
            self.assertIn("solve", prompt)


if __name__ == "__main__":
    unittest.main()
