"""Comprehensive unit & integration tests for Study 03 Language #5 (`PotetoNet`).

Covers:
  - Lexer, parser, comments (`//`, `/* ... */`), optional `agent Name/k;`, 0-arity `Z` vs `Z()`,
    nested constructor terms, unoriented `~` symmetry, empty annihilation bodies
  - Strict linearity validation (`PotetoNetLinearityError`): missing LHS wire, duplicated LHS wire,
    duplicate LHS names, singleton/triple RHS local wires, direct self-loops `w ~ w`, isolated
    local wire cycles, and net interface linearity
  - Strong Confluence & rule validation (`PotetoNetRuleError`): duplicate unordered `{A, B}` pairs,
    inconsistent arities, asymmetric `A >< A` rejection, symmetric `A >< A` acceptance
  - Exact reducer edge cases: aux-to-aux active-pair connections, runtime free wire loops
    (vicious circles), `PotetoNetMissingRuleError`, `PotetoNetStepLimitError`,
    `PotetoNetGarbageError`, and `PotetoNetDecodeError` (including non-canonical `B0(BE())`)
  - Strong Confluence invariance theorem: FIFO vs LIFO vs random reduction orders produce
    IDENTICAL normal form AND IDENTICAL interaction step counts across ALL 6 trace tasks
    and ALL 42 synthesis tests
  - Spec worked mini-examples (`Add`, `Dup`/`Era`)
  - All 42/42 synthesis tests + independent pure-Python oracles + randomized equivalence checks
    + anti-bypass step budget checks (quadratic reverse, naive Fibonacci)
  - All 6 trace tasks (`int01`..`int06`), `evaluate_tests`, `evaluate_trace`, and `verify_all()`
"""

from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path
from typing import Any

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks import lang5_net as l5
from languages import potetonet as pn


# ---------------------------------------------------------------------------
# Independent Pure-Python Oracles for in01..in06
# ---------------------------------------------------------------------------


def _oracle_in01(a: int, b: int) -> int:
    return a * b


def _oracle_in02(xs: list[int]) -> list[int]:
    return list(reversed(xs))


def _oracle_in03(a: int, b: int) -> int:
    return a + b


def _oracle_in04(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def _oracle_in05(tree: Any) -> int:
    if tree is None:
        return 0
    val, left, right = tree
    return val + max(_oracle_in05(left), _oracle_in05(right))


def _oracle_in06(xs: list[int]) -> list[int]:
    return sorted(xs)


# ---------------------------------------------------------------------------
# 1. Parser & Static Validation Tests
# ---------------------------------------------------------------------------


class TestPotetoNetParserAndStatic(unittest.TestCase):
    def test_comments_optional_agent_decls_and_zero_arity_sugar(self) -> None:
        src = """\
        // Line comment
        /* Block
           comment */
        agent Z/0;
        agent S/1;
        rule Add(y, out) >< Z => { out ~ y; }
        rule Add(y, out) >< S(x) => {
            x ~ Add(y, r);
            out ~ S(r);
        }
        net main(out) {
            Add(S(S(Z)), out) ~ S(Z());
        }
        """
        val, steps = pn.run_net(src, output_type="Nat")
        self.assertEqual(val, 3)
        self.assertEqual(steps, 2)

    def test_unterminated_block_comment_raises_parse_error(self) -> None:
        with self.assertRaises(pn.PotetoNetParseError):
            pn.parse_program("/* never closed\nagent Z/0;")

    def test_unexpected_character_and_bad_syntax_raise_parse_error(self) -> None:
        with self.assertRaises(pn.PotetoNetParseError):
            pn.parse_program("rule Add(y, out) >< Z() => { out = y; }")
        with self.assertRaises(pn.PotetoNetParseError):
            pn.parse_program("foo bar;")
        with self.assertRaises(pn.PotetoNetParseError):
            pn.parse_program("rule Add(y, out) >< Z() => { out ~ y }")  # missing ';'

    def test_linearity_missing_lhs_wire_rejected(self) -> None:
        src = """\
        rule Bad(b, out) >< Z() => {
            Z() ~ out;
        }
        """
        with self.assertRaises(pn.PotetoNetLinearityError):
            pn.parse_program(src)

    def test_linearity_duplicated_lhs_wire_in_rhs_rejected(self) -> None:
        src = """\
        rule Bad(x, out) >< Z() => {
            Add(x, out) ~ x;
        }
        """
        with self.assertRaises(pn.PotetoNetLinearityError):
            pn.parse_program(src)

    def test_linearity_duplicate_lhs_names_rejected(self) -> None:
        src1 = "rule Bad(x, x) >< Z() => { x ~ x; }"
        src2 = "rule Bad(x) >< Other(x) => { Era() ~ x; }"
        with self.assertRaises(pn.PotetoNetLinearityError):
            pn.parse_program(src1)
        with self.assertRaises(pn.PotetoNetLinearityError):
            pn.parse_program(src2)

    def test_linearity_singleton_and_triple_fresh_rhs_wire_rejected(self) -> None:
        singleton = """\
        rule Bad(out) >< Z() => {
            S(r) ~ out;
        }
        """
        triple = """\
        rule Bad(out) >< Z() => {
            Pair(r, r) ~ r;
            Z() ~ out;
        }
        """
        with self.assertRaises(pn.PotetoNetLinearityError):
            pn.parse_program(singleton)
        with self.assertRaises(pn.PotetoNetLinearityError):
            pn.parse_program(triple)

    def test_linearity_self_loop_and_isolated_wire_cycle_rejected(self) -> None:
        self_loop = """\
        rule Bad(out) >< Z() => {
            w ~ w;
            Z() ~ out;
        }
        """
        wire_cycle = """\
        rule Bad(out) >< Z() => {
            r ~ s;
            s ~ r;
            Z() ~ out;
        }
        """
        net_loop = """\
        net main(out) {
            w ~ w;
            Z() ~ out;
        }
        """
        for src in (self_loop, wire_cycle, net_loop):
            with self.assertRaises(pn.PotetoNetLinearityError):
                pn.parse_program(src)

    def test_net_interface_linearity_checked(self) -> None:
        missing_out = "net main(out) { Era() ~ Z(); }"
        dup_out = "net main(out) { Pair(out, out) ~ Z(); }"
        with self.assertRaises(pn.PotetoNetLinearityError):
            pn.parse_program(missing_out)
        with self.assertRaises(pn.PotetoNetLinearityError):
            pn.parse_program(dup_out)

    def test_strong_confluence_duplicate_unordered_pair_rejected(self) -> None:
        same_order = """\
        rule Add(y, out) >< Z() => { out ~ y; }
        rule Add(y, out) >< Z() => { y ~ out; }
        """
        swapped_order = """\
        rule Add(y, out) >< Z() => { out ~ y; }
        rule Z() >< Add(y, out) => { out ~ y; }
        """
        with self.assertRaises(pn.PotetoNetRuleError):
            pn.parse_program(same_order)
        with self.assertRaises(pn.PotetoNetRuleError):
            pn.parse_program(swapped_order)

    def test_inconsistent_agent_arity_rejected(self) -> None:
        conflicting_decl = """\
        agent Foo/1;
        agent Foo/2;
        """
        decl_vs_rule = """\
        agent Add/2;
        rule Add(x) >< Z() => { Z() ~ x; }
        """
        lhs_vs_rhs = """\
        rule Add(y, out) >< S(x) => {
            Add(r) ~ x;
            S(r) ~ out;
            Era() ~ y;
        }
        """
        with self.assertRaises(pn.PotetoNetRuleError):
            pn.parse_program(conflicting_decl)
        with self.assertRaises(pn.PotetoNetRuleError):
            pn.parse_program(decl_vs_rule)
        with self.assertRaises(pn.PotetoNetRuleError):
            pn.parse_program(lhs_vs_rhs)

    def test_self_interaction_symmetry_enforced(self) -> None:
        # Valid symmetric self-interaction rules
        valid = """\
        rule Era() >< Era() => {}
        rule Dup(a, b) >< Dup(c, d) => { a ~ c; b ~ d; }
        rule Twist(a, b) >< Twist(c, d) => { a ~ d; b ~ c; }
        rule Mirror(a) >< Mirror(b) => { S(x) ~ a; S(x) ~ b; }
        """
        prog = pn.parse_program(valid)
        self.assertEqual(len(prog.rules), 4)

        # Invalid asymmetric self-interaction rule
        asymmetric = """\
        rule Bad(a, b) >< Bad(c, d) => {
            S(a) ~ c;
            b ~ d;
        }
        """
        with self.assertRaises(pn.PotetoNetRuleError):
            pn.parse_program(asymmetric)


# ---------------------------------------------------------------------------
# 2. Graph Reducer, Garbage Detection, Runtime Edge Cases & Codecs
# ---------------------------------------------------------------------------


class TestPotetoNetReducerAndCodecs(unittest.TestCase):
    def test_codec_roundtrips_and_non_canonical_bin_rejection(self) -> None:
        # Nat
        for n in (0, 1, 5, 19):
            g, _ = pn.build_initial_graph(
                pn.parse_program(""),
                [pn.WireStmt(pn.encode_nat(n), pn.VarTerm("out"))],
            )
            self.assertEqual(pn.decode_nat(g), n)

        # ListNat
        for xs in ([], [0], [3, 0, 2, 5]):
            g, _ = pn.build_initial_graph(
                pn.parse_program(""),
                [pn.WireStmt(pn.encode_list_nat(xs), pn.VarTerm("out"))],
            )
            self.assertEqual(pn.decode_list_nat(g), xs)

        # Bin
        for n in (0, 1, 2, 3, 4, 5, 15, 16, 1023, 16384):
            g, _ = pn.build_initial_graph(
                pn.parse_program(""),
                [pn.WireStmt(pn.encode_bin(n), pn.VarTerm("out"))],
            )
            self.assertEqual(pn.decode_bin(g), n)

        # Tree
        trees = [None, [0, None, None], [3, [1, None, [2, None, None]], [4, None, None]]]
        for t in trees:
            g, _ = pn.build_initial_graph(
                pn.parse_program(""),
                [pn.WireStmt(pn.encode_tree(t), pn.VarTerm("out"))],
            )
            self.assertEqual(pn.decode_tree(g), t)

        # Non-canonical Bin: B0(BE()) and B0(B0(BE())) MUST raise PotetoNetDecodeError
        for bad_bin in ("net main(out) { B0(BE()) ~ out; }", "net main(out) { B0(B0(BE())) ~ out; }"):
            with self.assertRaises(pn.PotetoNetDecodeError):
                pn.run_net(bad_bin, output_type="Bin")

    def test_missing_rule_raises_error(self) -> None:
        src = """\
        rule Add(y, out) >< Z() => { out ~ y; }
        net main(out) { Add(Z(), out) ~ S(Z()); }
        """
        with self.assertRaises(pn.PotetoNetMissingRuleError):
            pn.run_net(src, output_type="Nat")

    def test_garbage_nodes_detected_by_reduce_net_and_run_net(self) -> None:
        # Detached floating S(Z()) wired to a dummy passive agent pair (aux-to-aux) -> unreachable garbage!
        src = """\
        rule Leak(b, out) >< Z() => {
            Sink(b) ~ Sink(Z());
            Z() ~ out;
        }
        rule Sink(x) >< Sink(y) => {
            Dead(x, y) ~ Dead(x2, y2);
            Z() ~ x2;
            Z() ~ y2;
        }
        """
        # Simpler guaranteed-normal-form garbage: two S nodes connected aux-to-aux with no active pair?
        # Even simpler: `Pair(x, y)` wired aux-to-aux to `Z()`? No, `Pair`'s principal port must wire somewhere.
        # Wire `Dead(r)` where `Dead` has aux1 wired to `S(Z())` and principal wired to `Dead`'s aux2!
        src_garbage = """\
        rule Hold(a, b) >< Z() => {
            Hold2(a, b) ~ Z();
        }
        net main(out) {
            // Detached passive subgraph: Box(p, p) has principal connected to S(Z()) -> no rule for Box >< S?
            // Better: passive cycle with ZERO active pairs!
            // LoopA(x, y): principal -> aux1 of LoopB, LoopB principal -> aux1 of LoopA!
            LoopA(b_in, Z()) ~ a_in;
            LoopB(a_in, Z()) ~ b_in;
            S(Z()) ~ out;
        }
        """
        prog = pn.parse_program(src_garbage)
        graph, steps, garbage = pn.reduce_net(prog, "main", check_garbage=False)
        self.assertEqual(steps, 0)
        self.assertEqual(len(garbage), 4)  # LoopA, LoopB, Z, Z
        with self.assertRaises(pn.PotetoNetGarbageError):
            pn.reduce_net(prog, "main", check_garbage=True)
        with self.assertRaises(pn.PotetoNetGarbageError):
            pn.run_net(prog, output_type="Nat")

    def test_aux_to_aux_active_pair_rewriting_and_runtime_vicious_circle(self) -> None:
        # Case 1: Active pair (A, B) has its own aux ports wired directly to each other,
        # and the rule rewires them into a fresh agent C -> must NOT leave dangling pointers!
        src_ok = """\
        rule A(x) >< B(y) => {
            Wrap(x, y) ~ Unwrap();
        }
        rule Wrap(p, q) >< Unwrap() => {
            // Now p and q are connected to each other! Wait: if we route them to a visible output:
            p ~ q;
        }
        """
        # Better Case 1 (zero garbage, valid output): A(x, out) >< B(y) where x ~ y initially,
        # rule puts Lam(x, S(y)) ~ App(Z(), out) -> evaluates (lam x. S(x))(Z()) = 1!
        src_aux_wire = """\
        rule A(x, out) >< B(y) => {
            App(Z(), out) ~ Lam(x, S(y));
        }
        rule App(arg, ret) >< Lam(v, b) => {
            arg ~ v;
            ret ~ b;
        }
        net main(out) {
            A(w, out) ~ B(w);
        }
        """
        val, steps = pn.run_net(src_aux_wire, output_type="Nat")
        self.assertEqual(val, 1)
        self.assertEqual(steps, 2)

        # Case 2: Runtime vicious circle (A(w) ~ B(w) reducing to w ~ w -> wire_loops == 1!)
        src_loop = """\
        rule A(x) >< B(y) => { x ~ y; }
        net main(out) {
            A(w) ~ B(w);
            S(Z()) ~ out;
        }
        """
        prog = pn.parse_program(src_loop)
        graph, steps, _ = pn.reduce_net(prog, "main", check_garbage=False)
        self.assertEqual(steps, 1)
        self.assertEqual(graph.wire_loops, 1)
        with self.assertRaises(pn.PotetoNetGarbageError):
            pn.reduce_net(prog, "main", check_garbage=True)

    def test_decode_errors_for_non_principal_and_non_data_agents(self) -> None:
        # Non-data agent left connected to out
        src_non_data = "net main(out) { Foo() ~ out; }"
        with self.assertRaises(pn.PotetoNetDecodeError):
            pn.run_net(src_non_data, output_type="Nat")

        # Auxiliary-to-auxiliary self-wire inside Cons: Cons(r, r) ~ out
        src_aux_self = "net main(out) { Cons(r, r) ~ out; }"
        with self.assertRaises(pn.PotetoNetDecodeError):
            pn.run_net(src_aux_self, output_type="ListNat")

    def test_evaluate_tests_schema_and_wrong_answer_error_type(self) -> None:
        # Wrong answer solution (computes a + b instead of a * b)
        wrong_mul = """\
        rule Solve(b, out) >< Z() => { out ~ b; }
        rule Solve(b, out) >< S(a) => { Solve(b, r) ~ a; S(r) ~ out; }
        """
        res = l5.evaluate_synth("in01_peano_mul_linear", wrong_mul)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "WrongAnswer")
        self.assertIsNotNone(res["first_failure"])
        self.assertEqual(res["first_failure"]["error_type"], "WrongAnswer")

        # Parse error returns PotetoNetParseError
        res_parse = l5.evaluate_synth("in01_peano_mul_linear", "rule ???")
        self.assertFalse(res_parse["passed"])
        self.assertEqual(res_parse["error_type"], "PotetoNetParseError")

        # Wrong entry arity returns PotetoNetRuleError
        wrong_arity = "rule Solve(out) >< Z() => { Z() ~ out; }"
        res_arity = l5.evaluate_synth("in01_peano_mul_linear", wrong_arity)
        self.assertFalse(res_arity["passed"])
        self.assertEqual(res_arity["error_type"], "PotetoNetRuleError")


# ---------------------------------------------------------------------------
# 3. Spec Worked Mini-Examples Verification
# ---------------------------------------------------------------------------


class TestPotetoNetSpecExamples(unittest.TestCase):
    def test_spec_worked_examples_execute_with_zero_garbage(self) -> None:
        # Extract the worked examples code block directly from POTETONET_SPEC
        worked_code = """\
        agent Z/0;
        agent S/1;
        agent Add/2;
        agent Dup/2;
        agent Era/0;

        rule Add(y, out) >< Z() => { out ~ y; }
        rule Add(y, out) >< S(x) => { Add(y, r) ~ x; S(r) ~ out; }

        rule Era() >< Z() => {}
        rule Era() >< S(x) => { Era() ~ x; }

        rule Dup(a, b) >< Z() => { Z() ~ a; Z() ~ b; }
        rule Dup(a, b) >< S(x) => { Dup(x1, x2) ~ x; S(x1) ~ a; S(x2) ~ b; }
        """
        prog = pn.parse_program(worked_code)
        # Test Add: 3 + 4 = 7
        g, steps, garbage = pn.reduce_net(
            prog, "Add(S(S(S(S(Z())))), out) ~ S(S(S(Z())));", check_garbage=True
        )
        self.assertEqual(garbage, set())
        self.assertEqual(pn.decode_nat(g), 7)
        self.assertEqual(steps, 4)

        # Test Dup + Era + Add: duplicate 4 into (a, b), add a + b = 8, erase separate 3
        g2, _, garbage2 = pn.reduce_net(
            prog,
            "Dup(a, b) ~ S(S(S(S(Z())))); Add(b, out) ~ a; Era() ~ S(S(S(Z())));",
            check_garbage=True,
        )
        self.assertEqual(garbage2, set())
        self.assertEqual(pn.decode_nat(g2), 8)


# ---------------------------------------------------------------------------
# 4. Strong Confluence Invariance (FIFO vs LIFO vs Random Seeds)
# ---------------------------------------------------------------------------


class TestStrongConfluenceInvariance(unittest.TestCase):
    def test_all_trace_tasks_invariant_under_fifo_lifo_and_random_orders(self) -> None:
        for task in l5.TRACE_TASKS:
            with self.subTest(trace_id=task.id):
                val_fifo, steps_fifo = pn.run_net(
                    task.code, output_type=task.output_type, strategy="fifo"
                )
                val_lifo, steps_lifo = pn.run_net(
                    task.code, output_type=task.output_type, strategy="lifo"
                )
                self.assertTrue(pn.strict_equal(val_fifo, val_lifo))
                self.assertEqual(steps_fifo, steps_lifo)
                for seed in (0, 1, 7, 42, 999):
                    val_r, steps_r = pn.run_net(
                        task.code,
                        output_type=task.output_type,
                        strategy="random",
                        seed=seed,
                    )
                    self.assertTrue(pn.strict_equal(val_r, val_fifo))
                    self.assertEqual(steps_r, steps_fifo)

    def test_all_synth_reference_solutions_invariant_under_fifo_lifo_and_random(self) -> None:
        for task in l5.SYNTH_TASKS:
            prog = pn.parse_program(l5.REFERENCE_SOLUTIONS[task.id])
            for idx, (inp_tuple, expected) in enumerate(task.all_tests):
                with self.subTest(task_id=task.id, test_idx=idx):
                    vf, sf = pn.run_entry(
                        prog,
                        inp_tuple,
                        task.input_types,
                        task.output_type,
                        entry_agent=task.entry_agent,
                        strategy="fifo",
                    )
                    vl, sl = pn.run_entry(
                        prog,
                        inp_tuple,
                        task.input_types,
                        task.output_type,
                        entry_agent=task.entry_agent,
                        strategy="lifo",
                    )
                    vr, sr = pn.run_entry(
                        prog,
                        inp_tuple,
                        task.input_types,
                        task.output_type,
                        entry_agent=task.entry_agent,
                        strategy="random",
                        seed=idx + 17,
                    )
                    self.assertTrue(pn.strict_equal(vf, expected))
                    self.assertTrue(pn.strict_equal(vl, expected))
                    self.assertTrue(pn.strict_equal(vr, expected))
                    self.assertEqual(sf, sl)
                    self.assertEqual(sf, sr)


# ---------------------------------------------------------------------------
# 5. Synthesis Tasks, Oracles, Randomized Equivalence & Budget Enforcement
# ---------------------------------------------------------------------------


class TestPotetoNetBenchmarks(unittest.TestCase):
    def test_benchmark_structure_42_synth_tests_and_6_traces(self) -> None:
        self.assertEqual(len(l5.SYNTH_TASKS), 6)
        self.assertEqual(len(l5.TRACE_TASKS), 6)
        total_tests = 0
        for task in l5.SYNTH_TASKS:
            self.assertEqual(len(task.public_tests), 2, task.id)
            self.assertEqual(len(task.hidden_tests), 5, task.id)
            self.assertIn(task.id, l5.REFERENCE_SOLUTIONS)
            total_tests += len(task.all_tests)
        self.assertEqual(total_tests, 42)

        for task in l5.TRACE_TASKS:
            lines = len(task.code.strip().splitlines())
            self.assertGreaterEqual(lines, 12, task.id)
            self.assertLessEqual(lines, 28, task.id)

    def test_all_reference_solutions_match_independent_python_oracles(self) -> None:
        oracles = {
            "in01_peano_mul_linear": lambda args: _oracle_in01(*args),
            "in02_list_reverse_linear": lambda args: _oracle_in02(*args),
            "in03_binary_add_canonical": lambda args: _oracle_in03(*args),
            "in04_fib_shared_dup": lambda args: _oracle_in04(*args),
            "in05_tree_max_path_sum": lambda args: _oracle_in05(*args),
            "in06_peano_insertion_sort": lambda args: _oracle_in06(*args),
        }
        for task in l5.SYNTH_TASKS:
            oracle = oracles[task.id]
            for inp, expected in task.all_tests:
                self.assertTrue(
                    pn.strict_equal(oracle(inp), expected),
                    f"Oracle mismatch on {task.id} for {inp!r}",
                )
            res = l5.evaluate_synth(task.id, l5.REFERENCE_SOLUTIONS[task.id], include_hidden=True)
            self.assertTrue(res["passed"], f"{task.id} failed: {res}")
            self.assertEqual(res["num_passed"], 7)
            self.assertEqual(res["num_total"], 7)
            self.assertIsNone(res["error_type"])

    def test_randomized_equivalence_against_python_oracles(self) -> None:
        rng = random.Random(20261211)

        # in01: Peano Mul
        p1 = pn.parse_program(l5.REFERENCE_SOLUTIONS["in01_peano_mul_linear"])
        for _ in range(15):
            a, b = rng.randint(0, 9), rng.randint(0, 9)
            val, _ = pn.run_entry(p1, (a, b), ("Nat", "Nat"), "Nat")
            self.assertEqual(val, _oracle_in01(a, b))

        # in02: List Reverse
        p2 = pn.parse_program(l5.REFERENCE_SOLUTIONS["in02_list_reverse_linear"])
        for _ in range(15):
            xs = [rng.randint(0, 5) for _ in range(rng.randint(0, 15))]
            val, steps = pn.run_entry(p2, (xs,), ("ListNat",), "ListNat")
            self.assertEqual(val, _oracle_in02(xs))
            self.assertLessEqual(steps, 4 * len(xs) + 10)

        # in03: Canonical Binary Addition
        p3 = pn.parse_program(l5.REFERENCE_SOLUTIONS["in03_binary_add_canonical"])
        for _ in range(25):
            a, b = rng.randint(0, 50_000), rng.randint(0, 50_000)
            val, steps = pn.run_entry(p3, (a, b), ("Bin", "Bin"), "Bin")
            self.assertEqual(val, _oracle_in03(a, b))
            self.assertLessEqual(steps, 500)

        # in04: Fibonacci
        p4 = pn.parse_program(l5.REFERENCE_SOLUTIONS["in04_fib_shared_dup"])
        for n in range(0, 14):
            val, steps = pn.run_entry(p4, (n,), ("Nat",), "Nat")
            self.assertEqual(val, _oracle_in04(n))
            self.assertLessEqual(steps, 2500)

        # in05: Tree Max Path Sum
        p5 = pn.parse_program(l5.REFERENCE_SOLUTIONS["in05_tree_max_path_sum"])

        def gen_tree(depth: int) -> Any:
            if depth == 0 or rng.random() < 0.35:
                return None
            return [rng.randint(0, 5), gen_tree(depth - 1), gen_tree(depth - 1)]

        for _ in range(15):
            t = gen_tree(4)
            val, _ = pn.run_entry(p5, (t,), ("Tree",), "Nat")
            self.assertEqual(val, _oracle_in05(t))

        # in06: Insertion Sort
        p6 = pn.parse_program(l5.REFERENCE_SOLUTIONS["in06_peano_insertion_sort"])
        for _ in range(15):
            xs = [rng.randint(0, 7) for _ in range(rng.randint(0, 8))]
            val, _ = pn.run_entry(p6, (xs,), ("ListNat",), "ListNat")
            self.assertEqual(val, _oracle_in06(xs))

    def test_alternative_dup_le_branch_insertion_sort_also_passes_in06(self) -> None:
        # Verify an alternative Idiom B solution (Dup + Le + Branch + Era) passes 7/7 with zero garbage!
        alt_isort = """\
        rule Era() >< Z() => {}
        rule Era() >< S(x) => { Era() ~ x; }
        rule Dup(a, b) >< Z() => { Z() ~ a; Z() ~ b; }
        rule Dup(a, b) >< S(x) => { Dup(x1, x2) ~ x; S(x1) ~ a; S(x2) ~ b; }

        // Le(b, out) ~ a  outputs True() iff a <= b, else False()
        rule Le(b, out) >< Z() => { Era() ~ b; True() ~ out; }
        rule Le(b, out) >< S(a) => { LeS(a, out) ~ b; }
        rule LeS(a, out) >< Z() => { Era() ~ a; False() ~ out; }
        rule LeS(a, out) >< S(b) => { Le(b, out) ~ a; }

        rule Branch(x, h, t, out) >< True() => {
            Cons(x, Cons(h, t)) ~ out;
        }
        rule Branch(x, h, t, out) >< False() => {
            Insert(x, rest) ~ t;
            Cons(h, rest) ~ out;
        }

        rule Insert(x, out) >< Nil() => { Cons(x, Nil()) ~ out; }
        rule Insert(x, out) >< Cons(h, t) => {
            Dup(x1, x2) ~ x;
            Dup(h1, h2) ~ h;
            Le(h1, cmp) ~ x1;
            Branch(x2, h2, t, out) ~ cmp;
        }

        rule Solve(out) >< Nil() => { Nil() ~ out; }
        rule Solve(out) >< Cons(h, t) => {
            Solve(st) ~ t;
            Insert(h, out) ~ st;
        }
        """
        res = l5.evaluate_synth("in06_peano_insertion_sort", alt_isort, include_hidden=True)
        self.assertTrue(res["passed"], f"Alt insertion sort failed: {res}")

    def test_step_budgets_reject_quadratic_reverse_and_naive_fib(self) -> None:
        # Quadratic reverse via Append must fail in02's <= 4*n + 10 step budget
        quad_rev = """\
        rule Append(ys, out) >< Nil() => { out ~ ys; }
        rule Append(ys, out) >< Cons(h, t) => { Append(ys, r) ~ t; Cons(h, r) ~ out; }
        rule Solve(out) >< Nil() => { Nil() ~ out; }
        rule Solve(out) >< Cons(h, t) => {
            Solve(rt) ~ t;
            Append(Cons(h, Nil()), out) ~ rt;
        }
        """
        res_rev = l5.evaluate_synth("in02_list_reverse_linear", quad_rev, include_hidden=True)
        self.assertFalse(res_rev["passed"])
        self.assertEqual(res_rev["error_type"], "PotetoNetStepLimitError")

        # Naive double-recursive Fibonacci must fail in04's <= 2500 step budget on n=13
        naive_fib = """\
        rule Dup(a, b) >< Z() => { Z() ~ a; Z() ~ b; }
        rule Dup(a, b) >< S(x) => { Dup(x1, x2) ~ x; S(x1) ~ a; S(x2) ~ b; }
        rule Add(y, out) >< Z() => { out ~ y; }
        rule Add(y, out) >< S(x) => { Add(y, r) ~ x; S(r) ~ out; }
        rule Solve(out) >< Z() => { Z() ~ out; }
        rule Solve(out) >< S(n) => { Fib1(out) ~ n; }
        rule Fib1(out) >< Z() => { S(Z()) ~ out; }
        rule Fib1(out) >< S(k) => {
            Dup(k1, k2) ~ k;
            Solve(f1) ~ S(k1);
            Solve(f2) ~ k2;
            Add(f1, out) ~ f2;
        }
        """
        res_fib = l5.evaluate_synth("in04_fib_shared_dup", naive_fib, include_hidden=True)
        self.assertFalse(res_fib["passed"])
        self.assertEqual(res_fib["error_type"], "PotetoNetStepLimitError")

    def test_all_trace_tasks_and_evaluate_trace(self) -> None:
        for task in l5.TRACE_TASKS:
            with self.subTest(trace_id=task.id):
                val, steps = pn.run_net(task.code, output_type=task.output_type)
                self.assertTrue(pn.strict_equal([val, steps], task.expected_output))

                # evaluate_trace accepts fenced JSON
                ok_res = l5.evaluate_trace(
                    task.id, f"```json\n{json.dumps(task.expected_output)}\n```"
                )
                self.assertTrue(ok_res["passed"])
                self.assertIsNone(ok_res["error_type"])

                # evaluate_trace rejects wrong step count as WrongAnswer
                wrong = [task.expected_output[0], task.expected_output[1] + 1]
                bad_res = l5.evaluate_trace(task.id, json.dumps(wrong))
                self.assertFalse(bad_res["passed"])
                self.assertEqual(bad_res["error_type"], "WrongAnswer")

                # evaluate_trace rejects invalid JSON as ParseError
                parse_res = l5.evaluate_trace(task.id, "not valid json at all")
                self.assertFalse(parse_res["passed"])
                self.assertEqual(parse_res["error_type"], "ParseError")

    def test_prompt_builders_and_verify_all(self) -> None:
        for task in l5.SYNTH_TASKS:
            prompt = l5.build_synth_prompt(task)
            self.assertIn("PotetoNet Language Specification", prompt)
            self.assertIn(task.id, prompt)
            self.assertIn(task.entry_wiring, prompt)

        for task in l5.TRACE_TASKS:
            prompt = l5.build_trace_prompt(task)
            self.assertIn("Strong Confluence", prompt)
            self.assertIn(task.id, prompt)
            self.assertIn("net main(out)", prompt)

        report = l5.verify_all()
        self.assertEqual(len(report), 12)
        for tid, info in report.items():
            self.assertTrue(info["passed"], f"verify_all failed on {tid}: {info}")
            self.assertTrue(info["confluent_fifo_lifo"], f"confluence failed on {tid}")


if __name__ == "__main__":
    unittest.main()
