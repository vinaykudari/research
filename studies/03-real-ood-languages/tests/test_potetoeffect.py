"""Comprehensive unit tests for PotetoEffect language & Study 03 Lang #3 benchmarks."""

from __future__ import annotations

import json
import sys
import unittest
from collections import deque
from fractions import Fraction
from pathlib import Path
from typing import Any

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks import lang3_effect as l3
from languages import potetoeffect as pe


# =============================================================================
# Independent Pure-Python Oracles for All 6 Synthesis Tasks (42 Tests)
# =============================================================================


def _oracle_ef01(nums: list[int], target: int) -> list[list[int]]:
    res: list[list[int]] = []

    def dfs(idx: int, cur: list[int]) -> None:
        if idx == len(nums):
            if sum(cur) == target:
                res.append(list(cur))
            return
        dfs(idx + 1, cur + [nums[idx]])
        dfs(idx + 1, cur)

    dfs(0, [])
    return res


def _oracle_ef02(nums: list[int], target: int) -> list[int]:
    ticks = 0

    def dfs(idx: int, acc: int) -> int:
        nonlocal ticks
        ticks += 1
        if acc > target:
            return 0
        if idx == len(nums):
            return 1 if acc == target else 0
        return dfs(idx + 1, acc + nums[idx]) + dfs(idx + 1, acc)

    return [dfs(0, 0), ticks]


def _oracle_ef03(tasks: list[list[int]]) -> list[int]:
    q: deque[list[int]] = deque(list(t) for t in tasks)
    out: list[int] = []
    while q:
        cmds = q.popleft()
        while cmds:
            c = cmds.pop(0)
            if c > 0:
                out.append(c)
                q.append(cmds)
                break
            if c == 0:
                q.append(cmds)
                break
            out.append(-c)
    return out


def _oracle_ef04(coins: list[list[int]], k_target: int) -> list[int]:
    total = Fraction(0, 1)
    n = len(coins)
    for mask in range(1 << n):
        bits = [(mask >> (n - 1 - i)) & 1 for i in range(n)]
        if sum(bits) != k_target:
            continue
        if any(bits[i] == 1 and bits[i + 1] == 1 for i in range(n - 1)):
            continue
        prob = Fraction(1, 1)
        for bit, (p, q) in zip(bits, coins):
            prob *= Fraction(p, q) if bit else Fraction(q - p, q)
        total += prob
    return [total.numerator, total.denominator]


def _oracle_ef05(tokens: list[int]) -> list[int]:
    if not tokens:
        return []
    out: list[int] = []

    def apply_op(op: int, a: int, b: int) -> int:
        if op == 1:
            return a + b
        if op == 2:
            return a - b
        if op == 3:
            return a * b
        raise ValueError(op)

    def step(stk: list[int], pos: int) -> None:
        if len(stk) == 1:
            if pos == len(tokens):
                out.append(stk[0])
        elif len(stk) >= 3:
            b, op, a = stk[0], stk[1], stk[2]
            if op in (1, 2, 3):
                step([apply_op(op, a, b)] + stk[3:], pos)
        if pos < len(tokens):
            op = tokens[pos]
            if op in (1, 2, 3) and pos + 1 < len(tokens):
                step([tokens[pos + 1], op] + stk, pos + 2)

    step([tokens[0]], 1)
    return out


def _oracle_ef06(t1: Any, t2: Any) -> list[Any]:
    def leaves(tree: Any):
        if isinstance(tree, list):
            yield from leaves(tree[0])
            yield from leaves(tree[1])
        else:
            yield tree

    g1, g2 = leaves(t1), leaves(t2)
    pulls1 = 0
    while True:
        try:
            v1 = next(g1)
            h1 = True
            pulls1 += 1
        except StopIteration:
            v1 = None
            h1 = False
        try:
            v2 = next(g2)
            h2 = True
        except StopIteration:
            v2 = None
            h2 = False
        if not h1 and not h2:
            return [True, pulls1]
        if h1 != h2 or v1 != v2:
            return [False, pulls1]


# =============================================================================
# 1. Core Language, Parser, Builtins & Type Safety Tests
# =============================================================================


class TestPotetoEffectCore(unittest.TestCase):
    def test_comments_literals_operators_and_precedence(self) -> None:
        src = """
        -- Top comment
        def solve() =
            let a = 2 + 3 * 4 in          -- 14
            let b = -7 / 2 in             -- -4 (floor div)
            let c = 17 % 5 in             -- 2
            let xs = 1 + 1 :: 2 + 2 :: [] ++ [6] in
            let s = "hi\\n" ++ "!" in
            let b1 = true != 1 and false != 0 in
            let b2 = not (3 == 4) and (2 < 3) and (3 <= 3) and (5 > 4) and (5 >= 5) in
            [a, b, c, xs, s, b1, b2];
        """
        out = pe.run_function(src, "solve", ())
        self.assertTrue(
            pe.strict_equal(out, [14, -4, 2, [2, 4, 6], "hi\n!", True, True])
        )

    def test_short_circuit_and_or(self) -> None:
        src = """
        def solve() =
            let a = false and (1 / 0 == 0) in
            let b = true or (1 / 0 == 0) in
            [a, b];
        """
        self.assertTrue(pe.strict_equal(pe.run_function(src, "solve", ()), [False, True]))

    def test_strict_bool_enforced(self) -> None:
        for bad_expr in [
            "if 1 then 1 else 2",
            "true + 1",
            "true and 1",
            "false or 0",
            "not 0",
            "-true",
        ]:
            src = f"def solve() = {bad_expr};"
            with self.assertRaises(pe.PotetoEffectTypeError, msg=bad_expr):
                pe.run_function(src, "solve", ())

    def test_mutual_recursion_and_closures(self) -> None:
        src = """
        def is_even(n) = if n == 0 then true else is_odd(n - 1);
        def is_odd(n) = if n == 0 then false else is_even(n - 1);
        def make_adder(k) = fn(x) => x + k;
        def solve(n) =
            let add5 = make_adder(5) in
            [is_even(n), is_odd(n), add5(n), make_adder(10)(n)];
        """
        self.assertTrue(
            pe.strict_equal(pe.run_function(src, "solve", (6,)), [True, False, 11, 16])
        )

    def test_tuple_destructuring_match_and_builtins(self) -> None:
        src = """
        def sum_list(xs) =
            match xs {
                [] => 0
                | h :: t => h + sum_list(t)
            };
        def solve(xs) =
            let p = (10, 20) in
            let (a, b) = p in
            [
                len(xs),
                head(xs),
                tail(xs),
                rev(xs),
                fst(p),
                snd(p),
                a + b,
                abs(-9),
                min(4, 2),
                max(4, 2),
                is_list(xs),
                is_list(42),
                is_list(p),
                sum_list(xs)
            ];
        """
        out = pe.run_function(src, "solve", ([3, 1, 4],))
        self.assertTrue(
            pe.strict_equal(
                out,
                [3, 3, [1, 4], [4, 1, 3], 10, 20, 30, 9, 2, 4, True, False, False, 8],
            )
        )

    def test_syntax_and_runtime_errors(self) -> None:
        with self.assertRaises(pe.PotetoEffectSyntaxError):
            pe.parse("def f(x) = x")  # missing semicolon
        with self.assertRaises(pe.PotetoEffectSyntaxError):
            pe.parse("def f(x, x) = x;")  # duplicate parameter
        with self.assertRaises(pe.PotetoEffectSyntaxError):
            pe.parse("def f(x) = x; def f(y) = y;")  # duplicate def
        with self.assertRaises(pe.PotetoEffectSyntaxError):
            pe.parse(
                "def f() = handle 1 with { E(x, k) => x | E(y, k) => y };"
            )  # duplicate effect clause
        with self.assertRaises(pe.PotetoEffectSyntaxError):
            pe.parse(
                "def f() = handle 1 with { return x => x | return y => y };"
            )  # duplicate return clause
        with self.assertRaises(pe.PotetoEffectEvalError):
            pe.run_function("def solve() = 5 / 0;", "solve", ())
        with self.assertRaises(pe.PotetoEffectEvalError):
            pe.run_function("def solve() = head([]);", "solve", ())
        with self.assertRaises(pe.PotetoEffectMatchError):
            pe.run_function("def solve() = match [1] { [] => 0 };", "solve", ())
        with self.assertRaises(pe.PotetoEffectUnhandledEffectError):
            pe.run_function("def solve() = perform Boom(1);", "solve", ())
        with self.assertRaises(pe.PotetoEffectTypeError):
            # Calling continuation directly instead of resume(k, v)
            pe.run_function(
                "def solve() = handle perform E(1) with { E(v, k) => k(v) };",
                "solve",
                (),
            )


# =============================================================================
# 2. Algebraic Effects Semantics: Deep vs Shallow, Multi-Shot, Nesting, Limits
# =============================================================================


class TestAlgebraicEffectSemantics(unittest.TestCase):
    def test_zero_shot_abort_skips_return_clause(self) -> None:
        src = """
        def solve(flag) =
            handle (
                let x = if flag then perform Abort(99) else 5 in
                x + 100
            ) with {
                return v => v * 10
                | Abort(code, _) => code
            };
        """
        self.assertEqual(pe.run_function(src, "solve", (True,)), 99)
        self.assertEqual(pe.run_function(src, "solve", (False,)), 1050)

    def test_one_shot_default_return_clause(self) -> None:
        src = """
        def solve() =
            handle (perform Ask(()) + perform Ask(()) * 2) with {
                Ask(_, k) => resume(k, 7)
            };
        """
        self.assertEqual(pe.run_function(src, "solve", ()), 21)

    def test_deep_vs_shallow_handler_difference(self) -> None:
        src = """
        def deep_direct() =
            handle (perform E(1)) with {
                return x => x + 10
                | E(v, k) => resume(k, v)
            };

        def shallow_direct() =
            shallow_handle (perform E(1)) with {
                return x => x + 10
                | E(v, k) => resume(k, v)
            };

        def two_effects() =
            let a = perform E(2) in
            let b = perform E(a) in
            a * 100 + b;

        def deep_two() =
            handle (
                handle two_effects() with {
                    return x => x + 1
                    | E(v, k) => resume(k, v * 2)
                }
            ) with {
                E(v, k) => resume(k, v + 50)
            };

        def shallow_two() =
            handle (
                shallow_handle two_effects() with {
                    return x => x + 1
                    | E(v, k) => resume(k, v * 2)
                }
            ) with {
                E(v, k) => resume(k, v + 50)
            };

        def solve() = [deep_direct(), shallow_direct(), deep_two(), shallow_two()];
        """
        # deep_direct: 1 + 10 = 11
        # shallow_direct: 1 (return clause dropped!)
        # deep_two: a=4, b=8 -> 408 + 1 = 409 (outer E never reached)
        # shallow_two: a=4 (shallow), b=4+50=54 (escapes to outer!), no +1 -> 454
        self.assertEqual(pe.run_function(src, "solve", ()), [11, 1, 409, 454])

    def test_multi_shot_cloning_branch_isolation(self) -> None:
        src = """
        def comp() =
            let x = perform Choose([1, 2, 3]) in
            let y = perform Choose([10, 20]) in
            [x, y, x + y];

        def handle_list(xs, k) =
            match xs {
                [] => []
                | h :: t => resume(k, h) ++ handle_list(t, k)
            };

        def solve() =
            handle comp() with {
                return r => [r]
                | Choose(opts, k) => handle_list(opts, k)
            };
        """
        expected = [
            [1, 10, 11],
            [1, 20, 21],
            [2, 10, 12],
            [2, 20, 22],
            [3, 10, 13],
            [3, 20, 23],
        ]
        self.assertEqual(pe.run_function(src, "solve", ()), expected)

    def test_nested_double_resumption_pure_isolation(self) -> None:
        src = """
        def solve() =
            handle (
                let x = perform Double(1) in
                x * 2 + 1
            ) with {
                return r => r + 10
                | Double(v, k) => resume(k, resume(k, v))
            };
        """
        # 1st resume(k, 1): (1*2+1) + 10 = 13
        # 2nd resume(k, 13): (13*2+1) + 10 = 37
        self.assertEqual(pe.run_function(src, "solve", ()), 37)

    def test_handler_nesting_order_state_nondet_duality(self) -> None:
        src = """
        def work() =
            let b = perform Flip(()) in
            let cur = perform Get(()) in
            let nxt = if b then cur + 10 else cur + 1 in
            let _ = perform Put(nxt) in
            [b, cur, nxt];

        def with_state(init, thunk) =
            (handle thunk() with {
                return r => fn(s) => [r, s]
                | Get(_, k) => fn(s) => resume(k, s)(s)
                | Put(ns, k) => fn(_) => resume(k, ())(ns)
            })(init);

        def with_flip(thunk) =
            handle thunk() with {
                return r => [r]
                | Flip(_, k) => resume(k, true) ++ resume(k, false)
            };

        def solve() =
            let local_st = with_flip(fn() => with_state(0, fn() => work())) in
            let global_st = with_state(0, fn() => with_flip(fn() => work())) in
            [local_st, global_st];
        """
        # State inside Nondet (local): both branches see cur=0
        # Nondet inside State (global): true branch sets s=10, false branch sees cur=10 -> s=11!
        expected = [
            [[[True, 0, 10], 10], [[False, 0, 1], 1]],
            [[[True, 0, 10], [False, 10, 11]], 11],
        ]
        self.assertTrue(pe.strict_equal(pe.run_function(src, "solve", ()), expected))

    def test_trampoline_tail_recursion_and_shallow_state_constant_stack(self) -> None:
        # 600 sequential Get/Put under shallow_handle with max_depth=60 proves O(1) stack!
        src = """
        def count_down(n) =
            if n == 0 then perform Get(())
            else
                let s = perform Get(()) in
                let _ = perform Put(s + 1) in
                count_down(n - 1);

        def run_shallow_state(s, thunk) =
            shallow_handle thunk() with {
                return x => [x, s]
                | Get(_, k) => run_shallow_state(s, fn() => resume(k, s))
                | Put(ns, k) => run_shallow_state(ns, fn() => resume(k, ()))
            };

        def solve(n) = run_shallow_state(0, fn() => count_down(n));
        """
        res = pe.run_function(src, "solve", (300,), max_steps=150_000, max_depth=60)
        self.assertEqual(res, [300, 300])

    def test_step_limit_and_depth_limit(self) -> None:
        # Infinite tail loop triggers step limit (not depth limit)
        inf_tail = "def spin(n) = spin(n + 1); def solve() = spin(0);"
        with self.assertRaises(pe.PotetoEffectStepLimitError):
            pe.run_function(inf_tail, "solve", (), max_steps=1_000, max_depth=500)

        # Non-tail recursion triggers depth limit
        inf_nontail = "def deep(n) = 1 + deep(n + 1); def solve() = deep(0);"
        with self.assertRaises(pe.PotetoEffectDepthError):
            pe.run_function(inf_nontail, "solve", (), max_steps=100_000, max_depth=50)

        # Splice depth explosion via non-tail deep handler triggers depth limit
        deep_splice = """
        def loop() =
            let _ = perform Ping(()) in
            1 + loop();
        def solve() =
            handle loop() with {
                Ping(_, k) => 1 + resume(k, ())
            };
        """
        with self.assertRaises(pe.PotetoEffectDepthError):
            pe.run_function(deep_splice, "solve", (), max_steps=100_000, max_depth=40)

    def test_spec_worked_examples(self) -> None:
        src = """
        def flip_pair() =
            handle (let a = perform Flip(()) in let b = perform Flip(()) in [a, b]) with {
                return x => [x]
                | Flip(_, k) => resume(k, true) ++ resume(k, false)
            };

        def with_state(init, thunk) =
            (handle thunk() with {
                return x => fn(s) => (x, s)
                | Get(_, k) => fn(s) => resume(k, s)(s)
                | Put(ns, k) => fn(_) => resume(k, ())(ns)
            })(init);

        def test_state() =
            with_state(10, fn() => let v = perform Get(()) in let _ = perform Put(v + 5) in v * 2);
        """
        self.assertTrue(
            pe.strict_equal(
                pe.run_function(src, "flip_pair", ()),
                [[True, True], [True, False], [False, True], [False, False]],
            )
        )
        self.assertTrue(pe.strict_equal(pe.run_function(src, "test_state", ()), (20, 15)))


# =============================================================================
# 3. `evaluate_tests` Study-01/02 Schema Verification
# =============================================================================


class TestEvaluateTestsSchema(unittest.TestCase):
    def test_wrong_answer_never_none_and_strict_bool(self) -> None:
        src = "def solve(x) = [1];"
        res = pe.evaluate_tests(src, [((0,), [True])], func_name="solve")
        self.assertFalse(res["passed"])
        self.assertEqual(res["num_passed"], 0)
        self.assertEqual(res["num_total"], 1)
        self.assertEqual(res["error_type"], "WrongAnswer")
        self.assertIsNotNone(res["first_failure"])
        self.assertEqual(res["first_failure"]["error_type"], "WrongAnswer")

    def test_syntax_error_schema(self) -> None:
        res = pe.evaluate_tests("def solve(x) = ???;", [((1,), 1)])
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "PotetoEffectSyntaxError")
        self.assertEqual(res["first_failure"]["error_type"], "PotetoEffectSyntaxError")

    def test_missing_func_schema(self) -> None:
        res = pe.evaluate_tests("def helper(x) = x;", [((1,), 1)], func_name="solve")
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "PotetoEffectNameError")

        res_empty = pe.evaluate_tests("def helper(x) = x;", [], func_name="solve")
        self.assertFalse(res_empty["passed"])
        self.assertEqual(res_empty["error_type"], "PotetoEffectNameError")


# =============================================================================
# 4. Benchmark Suite Tests: 42/42 Synthesis + Oracles + Anti-Cheat + 6/6 Trace
# =============================================================================


class TestLang3Benchmarks(unittest.TestCase):
    def test_suite_counts_and_spec(self) -> None:
        self.assertEqual(len(l3.SYNTH_TASKS), 6)
        self.assertEqual(len(l3.TRACE_TASKS), 6)
        total_tests = 0
        for task in l3.SYNTH_TASKS:
            self.assertEqual(len(task.public_tests), 2, task.id)
            self.assertEqual(len(task.hidden_tests), 5, task.id)
            self.assertEqual(len(task.all_tests), 7, task.id)
            total_tests += len(task.all_tests)
            self.assertIn(task.id, l3.REFERENCE_SOLUTIONS)
        self.assertEqual(total_tests, 42)
        self.assertIn("shallow_handle", l3.POTETOEFFECT_SPEC)
        self.assertIn("resume", l3.POTETOEFFECT_SPEC)
        self.assertIn("Flip", l3.POTETOEFFECT_SPEC)
        self.assertIn("with_state", l3.POTETOEFFECT_SPEC)

    def test_independent_python_oracles_match_all_42_tests(self) -> None:
        oracles = {
            "ef01_nondet_subset_sum": _oracle_ef01,
            "ef02_local_vs_global_state_search": _oracle_ef02,
            "ef03_round_robin_scheduler": _oracle_ef03,
            "ef04_exact_prob_inference": _oracle_ef04,
            "ef05_backtracking_grammar": _oracle_ef05,
            "ef06_lazy_same_fringe_shallow": _oracle_ef06,
        }
        for task in l3.SYNTH_TASKS:
            oracle = oracles[task.id]
            for idx, (args, expected) in enumerate(task.all_tests):
                actual = oracle(*args)
                self.assertTrue(
                    pe.strict_equal(actual, expected),
                    f"Oracle mismatch on {task.id} test #{idx}: {args!r} -> oracle={actual!r} != {expected!r}",
                )

    def test_all_6_reference_solutions_pass_and_genuinely_use_effects(self) -> None:
        for task in l3.SYNTH_TASKS:
            src = l3.REFERENCE_SOLUTIONS[task.id]
            res = l3.evaluate_synth(task.id, src)
            self.assertTrue(
                res["passed"],
                f"Reference solution failed {task.id}: {res}",
            )
            self.assertEqual(res["num_passed"], 7)
            self.assertEqual(res["num_total"], 7)
            self.assertIsNone(res["error_type"])

            feats = pe.extract_effect_features(src)
            self.assertGreater(feats["perform_count"], 0, task.id)
            self.assertGreater(feats["resume_count"], 0, task.id)
            self.assertGreater(
                feats["handle_count"] + feats["shallow_handle_count"], 0, task.id
            )
            if task.requires_shallow:
                self.assertGreater(feats["shallow_handle_count"], 0, task.id)
            for req_eff in task.required_effects:
                self.assertIn(req_eff, feats["performed_effects"], task.id)
                handled = set(feats["handled_deep_effects"]) | set(
                    feats["handled_shallow_effects"]
                )
                self.assertIn(req_eff, handled, task.id)

    def test_ef06_anticheat_eager_flatten_fails(self) -> None:
        """Verify an eager-flatten solution fails ef06 because pulls_t1 is wrong."""
        eager_cheat = """
        def flatten(t) =
            if is_list(t) then flatten(head(t)) ++ flatten(head(tail(t)))
            else [t];

        def solve(t1, t2) =
            let f1 = flatten(t1) in
            let f2 = flatten(t2) in
            [f1 == f2, len(f1)];
        """
        res = l3.evaluate_synth("ef06_lazy_same_fringe_shallow", eager_cheat)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "WrongAnswer")
        # It passes only tests where all leaves of t1 happen to be pulled,
        # and fails on early-mismatch hidden/public tests!
        self.assertLess(res["num_passed"], 7)

    def test_ef02_wrong_handler_nesting_order_fails(self) -> None:
        """Swapping State/Nondet/Tick handler nesting order must fail ef02."""
        base = l3.REFERENCE_SOLUTIONS["ef02_local_vs_global_state_search"]
        # Swap local_acc outside nondet (so accumulator leaks globally instead of rolling back!)
        swapped_acc = base.replace(
            """    run_global_tick(fn() =>
        run_nondet(fn() =>
            run_local_acc(fn() => search(nums, target))
        )
    );""",
            """    run_global_tick(fn() =>
        run_local_acc(fn() =>
            run_nondet(fn() => search(nums, target))
        )
    );""",
        )
        res = l3.evaluate_synth("ef02_local_vs_global_state_search", swapped_acc)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "WrongAnswer")

    def test_all_6_trace_tasks_exact_output_lines_budget_and_json(self) -> None:
        for task in l3.TRACE_TASKS:
            line_count = len(task.code.strip().splitlines())
            self.assertGreaterEqual(line_count, 22, f"{task.id} too short: {line_count}")
            self.assertLessEqual(line_count, 45, f"{task.id} too long: {line_count}")

            actual, steps = pe.run_function_with_stats(
                source=task.code,
                func_name=task.func_name,
                args=task.args,
                max_steps=5_000,
            )
            self.assertLess(steps, 5_000, f"{task.id} exceeded 5000 steps: {steps}")
            self.assertTrue(
                pe.strict_equal(actual, task.expected_output),
                f"{task.id}: expected {task.expected_output!r}, got {actual!r}",
            )
            # Clean JSON round-trip
            dumped = json.dumps(actual)
            self.assertTrue(pe.strict_equal(json.loads(dumped), actual), task.id)

            # Verify every trace task genuinely uses algebraic effects
            feats = pe.extract_effect_features(task.code)
            self.assertGreater(feats["perform_count"], 0, task.id)
            self.assertGreater(feats["resume_count"], 0, task.id)

    def test_verify_all_and_prompt_builders(self) -> None:
        report = l3.verify_all()
        self.assertEqual(len(report), 12)
        for tid, entry in report.items():
            self.assertTrue(entry["passed"], f"verify_all failed for {tid}: {entry}")

        for task in l3.SYNTH_TASKS:
            p = l3.build_synth_prompt(task)
            self.assertIn(task.id, p)
            self.assertIn("def solve(", p)
        for task in l3.TRACE_TASKS:
            p = l3.build_trace_prompt(task)
            self.assertIn(task.id, p)
            self.assertIn(task.call_str, p)


if __name__ == "__main__":
    unittest.main()
