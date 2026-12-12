"""Comprehensive unit & adversarial tests for Study 03 Round-3 `PotetoChem-Hard`
(`benchmarks/lang7_chem_hard.py`).
"""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks import lang7_chem_hard as bench
from languages.potetochem import (
    ConfluenceViolation,
    DivergenceError,
    LivelockError,
)


class TestPotetoChemHardSuiteAndReferences(unittest.TestCase):
    """Verify suite exports, prompts, reference solutions, and runtime budget."""

    def test_exports_and_task_registry(self) -> None:
        self.assertEqual(len(bench.SYNTH_TASKS), 6)
        expected_ids = [
            "pch01_pop_exact_equality_5sp",
            "pch02_pop_exact_2a_eq_3b",
            "pch03_pop_3var_sum_gt_2c",
            "pch04_pop_mod5_eq_2",
            "pch05_pop_3color_strict_plurality",
            "pch06_crn_3way_sort_simultaneous",
        ]
        self.assertEqual([t.id for t in bench.SYNTH_TASKS], expected_ids)
        for tid in expected_ids:
            task = bench.get_synth_task(tid)
            self.assertEqual(task.id, tid)
            self.assertIn(tid, bench.REFERENCE_SOLUTIONS)
            prompt = bench.build_synth_prompt(task)
            self.assertIn(bench.POTETOCHEM_SPEC[:60], prompt)
            self.assertIn(tid, prompt)
            self.assertGreater(len(task.grid_cases), 10)
            self.assertGreater(len(task.held_out_cases), 0)

        with self.assertRaises(KeyError):
            bench.get_synth_task("pch99_does_not_exist")

    def test_verify_all_passes_fast(self) -> None:
        t0 = time.perf_counter()
        report = bench.verify_all()
        dt = time.perf_counter() - t0

        self.assertTrue(report["all_passed"], f"verify_all() failed: {report}")
        self.assertLess(dt, 4.0, f"verify_all() too slow: {dt:.3f}s >= 4.0s")
        self.assertEqual(len(report["synth"]), 6)
        for tid, res in report["synth"].items():
            with self.subTest(task_id=tid):
                self.assertTrue(res["passed"], f"{tid} failed: {res}")
                self.assertEqual(res["cases_passed"], res["cases_total"])
                self.assertIsNone(res["error_type"])
                self.assertIsNone(res["error"])


class TestPotetoChemHardAdversarialTraps(unittest.TestCase):
    """Verify every hard task catches subtle schedule, tie-break, race, and budget bugs."""

    def test_pch01_catches_premature_no_absorption_and_species_budget(self) -> None:
        # Bug 1: Passive NO beats YES -> on (2, 2), A+B->Y+Y, A+Y->A+N, A+B->Y+Y leaves Y+N -> N+N!
        bad_tiebreak = """
        species A, B, Y, N;
        output YES: Y;
        output NO: A, B, N;
        reactions {
            A + B -> Y + Y;
            A + Y -> A + N;
            B + Y -> B + N;
            Y + N -> N + N;
        }
        """
        r1 = bench.evaluate_synth("pch01_pop_exact_equality_5sp", bad_tiebreak)
        self.assertFalse(r1["passed"])
        self.assertEqual(r1["error_type"], "StableConsensusViolation")
        self.assertIsNotNone(r1["counterexample_trace"])

        # Bug 2: Exceeds max_species = 5
        too_many_sp = """
        species A, B, Y, N, T1, T2;
        output YES: Y;
        output NO: A, B, N, T1, T2;
        reactions {
            A + B -> Y + Y;
        }
        """
        r2 = bench.evaluate_synth("pch01_pop_exact_equality_5sp", too_many_sp)
        self.assertFalse(r2["passed"])
        self.assertEqual(r2["error_type"], "PotetoChemBudgetError")

        # Bug 3: Non-mass-conserving reaction (fan-out / annihilation) forbidden in population mode
        bad_stoich = """
        species A, B, Y, N;
        output YES: Y;
        output NO: A, B, N;
        reactions {
            A + B -> Y;
        }
        """
        r3 = bench.evaluate_synth("pch01_pop_exact_equality_5sp", bad_stoich)
        self.assertFalse(r3["passed"])
        self.assertEqual(r3["error_type"], "PotetoChemBudgetError")

    def test_pch02_catches_bad_exact_cancellation_on_3_2(self) -> None:
        # Bug: P1 + M1 -> ZN + ZN instead of ZY + ZY breaks exact equality (3, 2) under a schedule!
        bad_2a_3b = """
        species A, B, P1, M1, M2, ZY, ZN;
        output YES: ZY;
        output NO: A, B, P1, M1, M2, ZN;
        reactions {
            A + B -> M1 + ZN;
            A + M2 -> ZY + ZY;
            A + M1 -> P1 + ZN;
            P1 + B -> M2 + ZN;
            P1 + M2 -> M1 + ZN;
            P1 + M1 -> ZN + ZN;
            A + ZY -> A + ZN;
            P1 + ZY -> P1 + ZN;
            B + ZY -> B + ZN;
            M2 + ZY -> M2 + ZN;
            M1 + ZY -> M1 + ZN;
            ZY + ZN -> ZY + ZY;
        }
        """
        res = bench.evaluate_synth("pch02_pop_exact_2a_eq_3b", bad_2a_3b)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "StableConsensusViolation")
        self.assertEqual(res["failed_case"]["init"], {"A": 3, "B": 2})

    def test_pch03_catches_nonstrict_tie_ge_instead_of_gt(self) -> None:
        # Bug: emits PY on exact cancellation and lets PY beat PN -> accepts tie a + b == 2*c!
        nonstrict = """
        species A, B, C, M1, PY, PN;
        output YES: A, B, PY;
        output NO: C, M1, PN;
        reactions {
            A + C -> M1 + PN;
            B + C -> M1 + PN;
            A + M1 -> PY + PY;
            B + M1 -> PY + PY;
            A + PN -> A + PY;
            B + PN -> B + PY;
            C + PY -> C + PN;
            M1 + PY -> M1 + PN;
            PY + PN -> PY + PY;
        }
        """
        res = bench.evaluate_synth("pch03_pop_3var_sum_gt_2c", nonstrict)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "StableConsensusViolation")

    def test_pch04_catches_missing_mod5_merge_and_budget(self) -> None:
        # Bug: L3 + L4 -> L2 + PN omits PY and L2 + PN -> L2 + PY is missing -> fails n=7 (3+4=7)!
        broken_mod5 = bench.REFERENCE_SOLUTIONS["pch04_pop_mod5_eq_2"].replace(
            "L2 + PN -> L2 + PY;", "// missing broadcast"
        )
        res = bench.evaluate_synth("pch04_pop_mod5_eq_2", broken_mod5)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "StableConsensusViolation")

        # Exceeds max_species = 7
        too_big = "species I, L2, L3, L4, L0, PY, PN, X; output YES: L2; output NO: I, L3, L4, L0, PY, PN, X; reactions { I + I -> L2 + PY; }"
        res_b = bench.evaluate_synth("pch04_pop_mod5_eq_2", too_big)
        self.assertFalse(res_b["passed"])
        self.assertEqual(res_b["error_type"], "PotetoChemBudgetError")

    def test_pch05_catches_naive_destructive_cancellation_and_missing_recombination(self) -> None:
        # Bug 1: Naive A+B->ZN+ZN and A+C->ZN+ZN destroys A twice -> fails on (2, 1, 1)!
        naive_plurality = """
        species A, B, C, ZY, ZN;
        output YES: A, ZY;
        output NO: B, C, ZN;
        reactions {
            A + B -> ZN + ZN;
            A + C -> ZN + ZN;
            A + ZN -> A + ZY;
            B + ZY -> B + ZN;
            C + ZY -> C + ZN;
            ZY + ZN -> ZN + ZN;
        }
        """
        r1 = bench.evaluate_synth("pch05_pop_3color_strict_plurality", naive_plurality)
        self.assertFalse(r1["passed"])
        self.assertEqual(r1["error_type"], "StableConsensusViolation")
        self.assertEqual(r1["failed_case"]["init"], {"A": 2, "B": 1, "C": 1})

        # Bug 2: Missing AB + AC -> A + ZY recombination fails on (2, 1, 1)!
        no_recombine = "\n".join(
            ln
            for ln in bench.REFERENCE_SOLUTIONS["pch05_pop_3color_strict_plurality"].splitlines()
            if not (ln.strip().startswith("AB_") and "-> A + ZY;" in ln)
        )
        r2 = bench.evaluate_synth("pch05_pop_3color_strict_plurality", no_recombine)
        self.assertFalse(r2["passed"])
        self.assertEqual(r2["error_type"], "StableConsensusViolation")
        self.assertEqual(r2["failed_case"]["init"], {"A": 2, "B": 1, "C": 1})

    def test_pch06_multi_output_crn_catches_missing_pair_merge_livelock_and_divergence(self) -> None:
        # Bug 1: Omit the 3 pair-merge reactions (`Pab + Pbc + MID -> LO + B1`, etc.)
        # Fails confluently on (1, 2, 1) when Pab and Pbc both form!
        missing_merge = "\n".join(
            ln
            for ln in bench.REFERENCE_SOLUTIONS["pch06_crn_3way_sort_simultaneous"].splitlines()
            if "+ MID -> LO +" not in ln
        )
        r1 = bench.evaluate_synth("pch06_crn_3way_sort_simultaneous", missing_merge)
        self.assertFalse(r1["passed"])
        self.assertEqual(r1["error_type"], "ConfluenceViolation")
        self.assertIsNotNone(r1["counterexample_trace"])

        # Bug 2: Direct multi-output CRN checker catches LivelockError, DivergenceError, ConfluenceViolation
        livelock_src = """
        species A, B, C, LO, MID, HI;
        reactions {
            A -> B;
            B -> A;
        }
        """
        rl = bench.model_check_crn_multi(
            livelock_src, {"A": 1, "B": 0, "C": 0}, {"LO": 0, "MID": 0, "HI": 1}
        )
        self.assertFalse(rl.passed)
        self.assertEqual(rl.violation_type, "LivelockError")
        with self.assertRaises(LivelockError):
            bench.model_check_crn_multi(
                livelock_src,
                {"A": 1, "B": 0, "C": 0},
                {"LO": 0, "MID": 0, "HI": 1},
                raise_on_error=True,
            )

        div_src = """
        species A, B, C, LO, MID, HI;
        reactions {
            A -> 2 A;
        }
        """
        rd = bench.model_check_crn_multi(
            div_src,
            {"A": 1, "B": 0, "C": 0},
            {"LO": 0, "MID": 0, "HI": 1},
            max_molecules=20,
        )
        self.assertFalse(rd.passed)
        self.assertEqual(rd.violation_type, "DivergenceError")
        with self.assertRaises(DivergenceError):
            bench.model_check_crn_multi(
                div_src,
                {"A": 1, "B": 0, "C": 0},
                {"LO": 0, "MID": 0, "HI": 1},
                max_molecules=20,
                raise_on_error=True,
            )

        # Wrong MID only (LO and HI happen to match on (0, 1, 2))
        wrong_mid = """
        species A, B, C, LO, MID, HI;
        reactions {
            C -> HI;
        }
        """
        rc = bench.model_check_crn_multi(
            wrong_mid, {"A": 0, "B": 1, "C": 2}, {"LO": 0, "MID": 1, "HI": 2}
        )
        self.assertFalse(rc.passed)
        self.assertEqual(rc.violation_type, "ConfluenceViolation")
        with self.assertRaises(ConfluenceViolation):
            bench.model_check_crn_multi(
                wrong_mid,
                {"A": 0, "B": 1, "C": 2},
                {"LO": 0, "MID": 1, "HI": 2},
                raise_on_error=True,
            )

        # Missing required output species MID -> PotetoChemBudgetError
        missing_sp = "species A, B, C, LO, HI; reactions { A -> HI; }"
        r_miss = bench.evaluate_synth("pch06_crn_3way_sort_simultaneous", missing_sp)
        self.assertFalse(r_miss["passed"])
        self.assertEqual(r_miss["error_type"], "PotetoChemBudgetError")

        # Parse error handled cleanly
        r_parse = bench.evaluate_synth("pch06_crn_3way_sort_simultaneous", "not valid code")
        self.assertFalse(r_parse["passed"])
        self.assertEqual(r_parse["error_type"], "PotetoChemParseError")


if __name__ == "__main__":
    unittest.main()
