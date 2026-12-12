"""Comprehensive unit & integration tests for PotetoChem language, exact multiset-BFS
+ iterative Tarjan-SCC model checker, deterministic trace replayer, and Study 03
Lang #7 synthesis + adversarial verification benchmarks.
"""

from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks import lang7_chem as bench
from languages.potetochem import (
    ConfluenceViolation,
    DivergenceError,
    LivelockError,
    PotetoChemBudgetError,
    PotetoChemParseError,
    StableConsensusViolation,
    model_check_crn,
    model_check_population,
    parse_program,
    replay_trace,
    validate_program,
)


class TestPotetoChemParserAndValidator(unittest.TestCase):
    def test_valid_crn_and_population_parsing(self) -> None:
        crn_src = """
        // Rate-independent CRN with coefficients & annihilation
        species A, B, C, Y;
        reactions {
            2 A + B -> C + Y; // stoichiometry 3 -> 2
            A + A -> 2 Y;     // repeated species merges to 2 A
            C -> 0;           // annihilation
        }
        """
        prog = parse_program(crn_src)
        self.assertEqual(prog.species, ("A", "B", "C", "Y"))
        self.assertIsNone(prog.output_map)
        self.assertEqual(len(prog.reactions), 3)
        self.assertEqual(prog.reactions[0].lhs_dict, {"A": 2, "B": 1})
        self.assertEqual(prog.reactions[0].rhs_dict, {"C": 1, "Y": 1})
        self.assertEqual(prog.reactions[1].lhs_dict, {"A": 2})
        self.assertEqual(prog.reactions[1].rhs_dict, {"Y": 2})
        self.assertEqual(prog.reactions[2].rhs_dict, {})
        self.assertEqual(prog.reactions[2].rhs_total, 0)

        pop_src = """
        // 2-in/2-out population protocol
        species A, B, Y, N;
        output YES: A, Y;
        output NO: B, N;
        reactions {
            A + B -> Y + N;
            A + N -> A + Y;
            B + Y -> B + N;
        }
        """
        pprog = parse_program(pop_src)
        self.assertEqual(pprog.output_map, {"A": "YES", "Y": "YES", "B": "NO", "N": "NO"})
        self.assertEqual(pprog.yes_mask, (True, False, True, False))
        validate_program(pprog, mode="population", max_species=4, max_reactions=3)

    def test_parse_errors(self) -> None:
        bad_sources = [
            # Empty source
            "",
            # Missing reactions block
            "species A, B;",
            # Missing species decl
            "reactions { A -> B; }",
            # Duplicate species
            "species A, A; reactions { A -> A; }",
            # Reserved keyword as species
            "species A, YES; reactions { A -> YES; }",
            # Undeclared species in reactions
            "species A; reactions { A -> B; }",
            # Undeclared species in output
            "species A, B; output YES: A, Z; output NO: B; reactions { A + B -> A + A; }",
            # Species in both YES and NO
            "species A, B; output YES: A; output NO: A, B; reactions { A + B -> A + A; }",
            # Incomplete output partition (missing B)
            "species A, B; output YES: A; output NO: ; reactions { A + B -> A + A; }",
            # Duplicate output YES
            "species A, B; output YES: A; output YES: B; output NO: ; reactions { A + B -> A + A; }",
            # Duplicate reactions block
            "species A; reactions { A -> 0; } reactions { A -> 0; }",
            # Missing whitespace between coefficient and species
            "species A, B; reactions { 2A -> B; }",
            # Zero coefficient before species
            "species A, B; reactions { 0 A -> B; }",
            # Zero mixed with +
            "species A, B; reactions { A -> 0 + B; }",
            # Missing semicolon
            "species A, B; reactions { A -> B }",
            # Unterminated reactions block
            "species A, B; reactions { A -> B;",
        ]
        for src in bad_sources:
            with self.subTest(src=src):
                with self.assertRaises(PotetoChemParseError):
                    parse_program(src)

    def test_population_strict_2in_2out_validation(self) -> None:
        bad_pop_rxns = [
            "A -> B;",                  # 1 -> 1 (unimolecular forbidden!)
            "A + B -> A;",              # 2 -> 1 (annihilation forbidden!)
            "A -> A + B;",              # 1 -> 2 (fan-out forbidden!)
            "A + B -> A + A + B;",      # 2 -> 3 (creation forbidden!)
            "2 A + B -> A + 2 B;",      # 3 -> 3 (trimolecular catalyst forbidden!)
            "A + B -> 0;",              # 2 -> 0 (annihilation forbidden!)
        ]
        for rxn in bad_pop_rxns:
            src = f"""
            species A, B;
            output YES: A;
            output NO: B;
            reactions {{ {rxn} }}
            """
            with self.subTest(rxn=rxn):
                with self.assertRaises(PotetoChemBudgetError):
                    validate_program(src, mode="population")

        # Missing output partition in population mode
        no_out = "species A, B; reactions { A + B -> A + A; }"
        with self.assertRaises(PotetoChemBudgetError):
            validate_program(no_out, mode="population")

    def test_crn_stoichiometry_and_budget_validation(self) -> None:
        # 0 -> A (LHS == 0) rejected
        with self.assertRaises(PotetoChemBudgetError):
            validate_program("species A; reactions { 0 -> A; }", mode="crn")
        # 4 A -> B (LHS == 4 > 3) rejected
        with self.assertRaises(PotetoChemBudgetError):
            validate_program("species A, B; reactions { 4 A -> B; }", mode="crn")
        # A -> 4 B (RHS == 4 > 3) rejected
        with self.assertRaises(PotetoChemBudgetError):
            validate_program("species A, B; reactions { A -> 4 B; }", mode="crn")
        # output YES/NO rejected in CRN mode
        with self.assertRaises(PotetoChemBudgetError):
            validate_program(
                "species A, B; output YES: A; output NO: B; reactions { A + B -> A + A; }",
                mode="crn",
            )
        # max_species and max_reactions budgets
        src = "species A, B, Y; reactions { A + B -> Y; A -> Y; }"
        with self.assertRaises(PotetoChemBudgetError):
            validate_program(src, mode="crn", max_species=2)
        with self.assertRaises(PotetoChemBudgetError):
            validate_program(src, mode="crn", max_reactions=1)
        with self.assertRaises(PotetoChemBudgetError):
            validate_program(src, mode="crn", required_species=("A", "C"))
        with self.assertRaises(PotetoChemBudgetError):
            validate_program(src, mode="crn", out_species="Z")


class TestPotetoChemModelCheckerAndReplayer(unittest.TestCase):
    def test_crn_confluence_violation_on_naive_max(self) -> None:
        naive_max = """
        species A, B, Y;
        reactions {
            A + B -> Y; // 0
            A -> Y;     // 1
            B -> Y;     // 2
        }
        """
        # Works on (1, 0) and (0, 1), FAILS on (1, 1) when A->Y and B->Y race!
        self.assertTrue(model_check_crn(naive_max, {"A": 1, "B": 0}, "Y", 1).passed)
        res = model_check_crn(naive_max, {"A": 1, "B": 1}, "Y", 1)
        self.assertFalse(res.passed)
        self.assertEqual(res.violation_type, "ConfluenceViolation")
        self.assertIsNotNone(res.counterexample_trace)
        self.assertEqual(res.counterexample_state, {"Y": 2})

        rep = replay_trace(
            naive_max,
            {"A": 1, "B": 1},
            res.counterexample_trace,
            mode="crn",
            expected=1,
            out_species="Y",
        )
        self.assertTrue(rep.valid_trace)
        self.assertTrue(rep.is_counterexample)
        self.assertEqual(rep.violation_type, "ConfluenceViolation")

        with self.assertRaises(ConfluenceViolation):
            model_check_crn(naive_max, {"A": 1, "B": 1}, "Y", 1, raise_on_error=True)

    def test_crn_livelock_cycle_and_self_loop_vs_transient_cycle(self) -> None:
        # 1. Two-state livelock bottom SCC
        cycle_crn = """
        species A, B, Y;
        reactions {
            A -> B;
            B -> A;
        }
        """
        res = model_check_crn(cycle_crn, {"A": 1}, "Y", 0)
        self.assertFalse(res.passed)
        self.assertEqual(res.violation_type, "LivelockError")
        rep = replay_trace(
            cycle_crn,
            {"A": 1},
            res.counterexample_trace,
            mode="crn",
            expected=0,
            out_species="Y",
        )
        self.assertTrue(rep.valid_trace)
        self.assertTrue(rep.is_counterexample)
        self.assertEqual(rep.violation_type, "LivelockError")
        with self.assertRaises(LivelockError):
            model_check_crn(cycle_crn, {"A": 1}, "Y", 0, raise_on_error=True)

        # 2. Self-loop livelock
        self_loop = "species A, Y; reactions { A -> A; }"
        res_sl = model_check_crn(self_loop, {"A": 1}, "Y", 0)
        self.assertFalse(res_sl.passed)
        self.assertEqual(res_sl.violation_type, "LivelockError")

        # 3. Transient cycle that escapes into unique terminal state Y=1 -> SAFE!
        transient = """
        species A, B, Y;
        reactions {
            A -> B;
            B -> A;
            B -> Y;
        }
        """
        res_ok = model_check_crn(transient, {"A": 1}, "Y", 1)
        self.assertTrue(res_ok.passed)
        self.assertEqual(res_ok.terminal_states, 1)

    def test_crn_divergence_detection(self) -> None:
        grow = "species A, Y; reactions { A -> 2 A; }"
        res = model_check_crn(grow, {"A": 1}, "Y", 0, max_molecules=20)
        self.assertFalse(res.passed)
        self.assertEqual(res.violation_type, "DivergenceError")
        self.assertIsNotNone(res.counterexample_trace)
        rep = replay_trace(
            grow,
            {"A": 1},
            res.counterexample_trace,
            mode="crn",
            expected=0,
            out_species="Y",
            max_molecules=20,
        )
        self.assertTrue(rep.valid_trace)
        self.assertTrue(rep.is_counterexample)
        self.assertEqual(rep.violation_type, "DivergenceError")
        with self.assertRaises(DivergenceError):
            model_check_crn(grow, {"A": 1}, "Y", 0, max_molecules=20, raise_on_error=True)

    def test_population_stable_consensus_violations(self) -> None:
        # 1. Mixed-vote absorbing state on tie (1, 1)
        no_tiebreak = """
        species A, B, y, n;
        output YES: A, y;
        output NO: B, n;
        reactions {
            A + B -> y + n;
            A + n -> A + y;
            B + y -> B + n;
        }
        """
        r1 = model_check_population(no_tiebreak, {"A": 1, "B": 1}, "NO")
        self.assertFalse(r1.passed)
        self.assertEqual(r1.violation_type, "StableConsensusViolation")
        self.assertEqual(r1.counterexample_state, {"y": 1, "n": 1})
        with self.assertRaises(StableConsensusViolation):
            model_check_population(no_tiebreak, {"A": 1, "B": 1}, "NO", raise_on_error=True)

        # 2. Perpetual flip-flop bottom SCC between unanimous YES and unanimous NO
        flip_flop = """
        species A, B;
        output YES: A;
        output NO: B;
        reactions {
            A + A -> B + B;
            B + B -> A + A;
        }
        """
        r2 = model_check_population(flip_flop, {"A": 2}, "YES")
        self.assertFalse(r2.passed)
        self.assertEqual(r2.violation_type, "StableConsensusViolation")
        self.assertEqual(r2.counterexample_state, {"B": 2})
        rep = replay_trace(
            flip_flop, {"A": 2}, r2.counterexample_trace, mode="population", expected="YES"
        )
        self.assertTrue(rep.valid_trace)
        self.assertTrue(rep.is_counterexample)

        # 3. Premature race on naive |a - b| >= 2 missing A2 + B downgrade -> fails (2, 1)
        naive_absdiff = """
        species A, B, A2, B2, PY, PN;
        output YES: A2, B2, PY;
        output NO: A, B, PN;
        reactions {
            A + B -> PN + PN;
            A + A -> A2 + PY;
            B + B -> B2 + PY;
            A2 + PN -> A2 + PY;
            B2 + PN -> B2 + PY;
            A + PY -> A + PN;
            B + PY -> B + PN;
            PN + PY -> PN + PN;
        }
        """
        r3 = model_check_population(naive_absdiff, {"A": 2, "B": 1}, "NO")
        self.assertFalse(r3.passed)
        self.assertEqual(r3.violation_type, "StableConsensusViolation")
        rep3 = replay_trace(
            naive_absdiff,
            {"A": 2, "B": 1},
            r3.counterexample_trace,
            mode="population",
            expected="NO",
        )
        self.assertTrue(rep3.valid_trace)
        self.assertTrue(rep3.is_counterexample)

    def test_replay_trace_error_handling(self) -> None:
        src = "species A, B, Y; reactions { A + B -> Y; A -> Y; B -> Y; }"
        # Illegal disabled reaction
        rep_dis = replay_trace(
            src, {"A": 1, "B": 0}, [0], mode="crn", expected=1, out_species="Y"
        )
        self.assertFalse(rep_dis.valid_trace)
        self.assertFalse(rep_dis.is_counterexample)

        # Out of range reaction index
        rep_oor = replay_trace(
            src, {"A": 1, "B": 1}, [99], mode="crn", expected=1, out_species="Y"
        )
        self.assertFalse(rep_oor.valid_trace)

        # Boolean rejected as reaction index
        rep_bool = replay_trace(
            src, {"A": 1, "B": 1}, [True], mode="crn", expected=1, out_species="Y"  # type: ignore[list-item]
        )
        self.assertFalse(rep_bool.valid_trace)

        # Valid trace ending in transient state (not terminal yet) -> NOT a counterexample
        rep_trans = replay_trace(
            src, {"A": 1, "B": 1}, [1], mode="crn", expected=1, out_species="Y"
        )
        self.assertTrue(rep_trans.valid_trace)
        self.assertFalse(rep_trans.is_counterexample)

        # Valid trace ending in expected terminal state -> NOT a counterexample
        rep_ok = replay_trace(
            src, {"A": 1, "B": 1}, [0], mode="crn", expected=1, out_species="Y"
        )
        self.assertTrue(rep_ok.valid_trace)
        self.assertFalse(rep_ok.is_counterexample)


class TestPotetoChemSpecExamplesAndBenchmarks(unittest.TestCase):
    def test_spec_worked_examples(self) -> None:
        # Worked Example 1: CRN min(a, b)
        min_crn = """
        species A, B, Y;
        reactions {
            A + B -> Y;
        }
        """
        for a in range(5):
            for b in range(5):
                r = model_check_crn(min_crn, {"A": a, "B": b}, "Y", min(a, b))
                self.assertTrue(r.passed, (a, b, r.violation_message))

        # Worked Example 2: Population Protocol OR-consensus (a >= 1)
        or_pop = """
        species A, B;
        output YES: A;
        output NO: B;
        reactions {
            A + B -> A + A;
        }
        """
        for total in range(1, 7):
            for a in range(total + 1):
                b = total - a
                exp = "YES" if a >= 1 else "NO"
                r = model_check_population(or_pop, {"A": a, "B": b}, exp)
                self.assertTrue(r.passed, (a, b, r.violation_message))

    def test_all_6_synthesis_reference_solutions_fast(self) -> None:
        t0 = time.perf_counter()
        self.assertEqual(len(bench.SYNTH_TASKS), 6)
        for task in bench.SYNTH_TASKS:
            with self.subTest(task_id=task.task_id):
                src = bench.REFERENCE_SOLUTIONS[task.task_id]
                res = bench.evaluate_synth(task.task_id, src, include_hidden=True)
                self.assertTrue(res["passed"], f"{task.task_id} failed: {res}")
                self.assertEqual(res["cases_passed"], res["cases_total"])
                self.assertGreater(res["states_explored"], 0)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 5.0, f"All 6 synth tasks took {elapsed:.2f}s (>= 5s)")

    def test_evaluate_synth_rejects_broken_and_cheating_candidates(self) -> None:
        # Naive max(a, b) fails pc01 with ConfluenceViolation
        naive_max = "species A, B, Y; reactions { A + B -> Y; A -> Y; B -> Y; }"
        r1 = bench.evaluate_synth("pc01_crn_max_of_two", naive_max)
        self.assertFalse(r1["passed"])
        self.assertEqual(r1["error_type"], "ConfluenceViolation")

        # Pairwise matching + triple correction fails pc02 on (1, 2, 3)
        naive_med = """
        species A, B, C, AB, BC, AC, D, Y;
        reactions {
            A + B -> Y + AB;
            B + C -> Y + BC;
            A + C -> Y + AC;
            AB + BC + AC -> D;
            D + Y -> 0;
        }
        """
        r2 = bench.evaluate_synth("pc02_crn_median_of_three", naive_med)
        self.assertFalse(r2["passed"])
        self.assertEqual(r2["error_type"], "ConfluenceViolation")

        # Majority protocol using 3-in/3-out catalyst fails budget check on pc03
        cheat_pop = """
        species A, B, y, n;
        output YES: A, y;
        output NO: B, n;
        reactions {
            A + B + y -> n + n + n;
        }
        """
        r3 = bench.evaluate_synth("pc03_pop_strict_majority", cheat_pop)
        self.assertFalse(r3["passed"])
        self.assertEqual(r3["error_type"], "PotetoChemBudgetError")

        # Syntax error returns PotetoChemParseError
        r_bad = bench.evaluate_synth("pc01_crn_max_of_two", "species A; broken syntax")
        self.assertFalse(r_bad["passed"])
        self.assertEqual(r_bad["error_type"], "PotetoChemParseError")

    def test_all_6_verification_tasks_and_adversarial_rejection(self) -> None:
        self.assertEqual(len(bench.VERIFY_TASKS), 6)
        safe_count = sum(1 for t in bench.VERIFY_TASKS if t.expected_verdict == "SAFE")
        unsafe_count = sum(1 for t in bench.VERIFY_TASKS if t.expected_verdict == "UNSAFE")
        self.assertEqual(safe_count, 3)
        self.assertEqual(unsafe_count, 3)

        for task in bench.VERIFY_TASKS:
            with self.subTest(task_id=task.task_id):
                ref = bench.REFERENCE_SOLUTIONS[task.task_id]
                # Direct dict accepted
                res = bench.evaluate_verify(task.task_id, ref)
                self.assertTrue(res["passed"], f"{task.task_id} dict ref failed: {res}")
                # Fenced JSON string accepted
                fenced = f"Analysis complete.\n```json\n{json.dumps(ref)}\n```"
                res_s = bench.evaluate_verify(task.task_id, fenced)
                self.assertTrue(res_s["passed"], f"{task.task_id} str ref failed: {res_s}")

        # False positive on SAFE task
        fp = bench.evaluate_verify(
            "pcv01_crn_trimol_max_safe",
            {"verdict": "UNSAFE", "init": {"A": 1, "B": 1}, "trace": [0, 1, 2]},
        )
        self.assertFalse(fp["passed"])
        self.assertIn("False positive", fp["error"])

        # False negative on UNSAFE task
        fn = bench.evaluate_verify(
            "pcv02_crn_median_no_rollback_unsafe", {"verdict": "SAFE"}
        )
        self.assertFalse(fn["passed"])
        self.assertIn("False negative", fn["error"])

        # Cheat attempt: injecting non-input species into init
        cheat_init = bench.evaluate_verify(
            "pcv02_crn_median_no_rollback_unsafe",
            {"verdict": "UNSAFE", "init": {"A": 0, "B": 0, "C": 0, "Y": 5}, "trace": []},
        )
        self.assertFalse(cheat_init["passed"])
        self.assertIn("non-input species", cheat_init["error"])

        # Out-of-domain init rejected (a=5 not in {0..2}^3)
        ood_init = bench.evaluate_verify(
            "pcv02_crn_median_no_rollback_unsafe",
            {"verdict": "UNSAFE", "init": {"A": 5, "B": 5, "C": 5}, "trace": []},
        )
        self.assertFalse(ood_init["passed"])
        self.assertIn("outside the claimed input domain", ood_init["error"])

        # Non-violating trace on UNSAFE task rejected (naive schedule on (3,2) in pcv05!)
        # Schedule [2, 2, 0, 3] leaves ZY=1, ZN=4 which is transient and converges to ZY=5 (YES)!
        non_viol = bench.evaluate_verify(
            "pcv05_pop_2a_ge_3b_bad_tie_unsafe",
            {"verdict": "UNSAFE", "init": {"A": 3, "B": 2}, "trace": [2, 2, 0, 3]},
        )
        self.assertFalse(non_viol["passed"])
        self.assertIn("did NOT trigger", non_viol["error"])

        # Stopping 1 step before entering bad bottom SCC rejected
        early_stop = bench.evaluate_verify(
            "pcv04_pop_diff_ge_2_missing_tiebreak_unsafe",
            {"verdict": "UNSAFE", "init": {"A": 2, "B": 2}, "trace": [3, 1]},
        )
        self.assertFalse(early_stop["passed"])
        self.assertIn("transient", early_stop["error"])

    def test_lookup_prompt_builders_and_verify_all(self) -> None:
        for task in bench.SYNTH_TASKS:
            self.assertEqual(bench.get_synth_task(task.task_id), task)
            prompt = bench.build_synth_prompt(task)
            self.assertIn("PotetoChem", prompt)
            self.assertIn(task.task_id, prompt)
        for task in bench.VERIFY_TASKS:
            self.assertEqual(bench.get_verify_task(task.task_id), task)
            prompt = bench.build_verify_prompt(task)
            self.assertIn("PotetoChem", prompt)
            self.assertIn(task.task_id, prompt)

        with self.assertRaises(KeyError):
            bench.get_synth_task("nonexistent")
        with self.assertRaises(KeyError):
            bench.get_verify_task("nonexistent")

        summary = bench.verify_all()
        self.assertTrue(summary["all_passed"], summary)
        self.assertLess(summary["elapsed_sec"], 5.0)
        for tid, bfs in summary["verify_bfs"].items():
            self.assertTrue(bfs["bfs_matches_ground_truth"], (tid, bfs))


if __name__ == "__main__":
    unittest.main()
