"""Unit tests for PotetoLogic engine and Candidate E (6 logic tasks, 42 tests)."""

from __future__ import annotations

import itertools
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from languages.potetologic import (
    PotetoLogicDepthError,
    PotetoLogicEvalError,
    PotetoLogicNoSolutionError,
    PotetoLogicPredicateError,
    PotetoLogicStepLimitError,
    PotetoLogicSyntaxError,
    evaluate_tests,
    parse,
    run_query_all,
    run_query_first,
    run_query_first_with_stats,
    tokenize,
)
from candidates.cand_e_logic import (
    POTETOLOGIC_SPEC,
    REFERENCE_SOLUTIONS,
    TASKS,
    TASKS_BY_ID,
    build_task_prompt,
    evaluate_task,
)


class TestPotetoLogicEngine(unittest.TestCase):
    def test_lexer_parser_basics_and_comments(self) -> None:
        src = r"""
        -- Leading comment
        fact edge[a | b]. -- trailing comment
        fact edge[b | c].
        fact msg["hello\n\"world\""].
        fact negs[{-7 | 0 | 42}].
        rule path[?X | ?Y] <= edge[?X | ?Y].
        rule path[?X | ?Z] <= edge[?X | ?Y] & path[?Y | ?Z].
        """
        toks = tokenize(src)
        self.assertTrue(len(toks) > 10)
        prog = parse(src)
        self.assertIn(("edge", 2), prog.by_pred)
        self.assertIn(("path", 2), prog.by_pred)
        self.assertEqual(run_query_all(src, "path", ["a"]), ["b", "c"])
        self.assertEqual(run_query_first(src, "msg", []), 'hello\n"world"')
        self.assertEqual(run_query_first(src, "negs", []), [-7, 0, 42])

    def test_syntax_errors(self) -> None:
        bad_sources = [
            "foo bar[a].",           # not fact/rule
            "fact a[?].",            # empty var name
            'fact a["unterminated].',
            "fact a[Foo].",          # uppercase atom without ?
            "rule p[?X] <= q[?X]",   # missing period
            "fact a[{1 | 2].",       # mismatched brace
        ]
        for bad in bad_sources:
            with self.assertRaises(PotetoLogicSyntaxError, msg=bad):
                parse(bad)

    def test_wildcard_fresh_each_occurrence(self) -> None:
        src = """
        fact pair[1 | 2].
        rule ok[?Ans] <= pair[?_ | ?_] & eq[?Ans | yes].
        """
        self.assertEqual(run_query_first(src, "ok", []), "yes")

    def test_lists_and_multi_cons_patterns(self) -> None:
        src = """
        rule head2[{?A | ?B :: ?Rest} | {?B | ?A | ?Rest}] <= cut.
        fact head2[?_ | none].
        """
        self.assertEqual(run_query_first(src, "head2", [[10, 20, 30, 40]]), [20, 10, [30, 40]])
        self.assertEqual(run_query_first(src, "head2", [[10]]), "none")

    def test_occurs_check(self) -> None:
        src = """
        rule solve[?Ans] <= eq[?X | box[?X]] & eq[?Ans | bad] & cut.
        fact solve[ok].
        """
        self.assertEqual(run_query_first(src, "solve", []), "ok")

    def test_neq_grounded_and_ungrounded(self) -> None:
        src = """
        rule diff[?A | ?B | yes] <= neq[?A | ?B] & cut.
        fact diff[?_ | ?_ | no].
        rule ungrounded[?Ans] <= neq[?X | 1] & eq[?Ans | yes] & cut.
        fact ungrounded[no].
        """
        self.assertEqual(run_query_first(src, "diff", [1, 2]), "yes")
        self.assertEqual(run_query_first(src, "diff", [2, 2]), "no")
        self.assertEqual(run_query_first(src, "diff", [[1, 2], [1, 3]]), "yes")
        self.assertEqual(run_query_first(src, "diff", [[1, 2], [1, 2]]), "no")
        # Ungrounded neq must fail (not raise)
        self.assertEqual(run_query_first(src, "ungrounded", []), "no")

    def test_calc_all_operators_and_comparisons(self) -> None:
        src = """
        rule solve[?A | ?B | {?S | ?D | ?P | ?Q | ?R | ?AB | ?NG | ?MN | ?MX}] <=
            calc[?S | add[?A | ?B]] &
            calc[?D | sub[?A | ?B]] &
            calc[?P | mul[?A | ?B]] &
            calc[?Q | div[?A | ?B]] &
            calc[?R | rem[?A | ?B]] &
            calc[?AB | abs[sub[?B | ?A]]] &
            calc[?NG | neg[?A]] &
            calc[?MN | min[?A | ?B]] &
            calc[?MX | max[?A | ?B]].
        """
        self.assertEqual(
            run_query_first(src, "solve", [17, 5]),
            [22, 12, 85, 3, 2, 12, -17, 5, 17],
        )

        # Comparisons with nested arithmetic expressions
        cmp_src = """
        rule check[?X | ok] <=
            lt[add[?X | 1] | mul[?X | 2]] &
            le[?X | 10] &
            gt[?X | 1] &
            ge[?X | 2] &
            cut.
        fact check[?_ | fail].
        """
        self.assertEqual(run_query_first(cmp_src, "check", [2]), "ok")
        self.assertEqual(run_query_first(cmp_src, "check", [1]), "fail")
        self.assertEqual(run_query_first(cmp_src, "check", [11]), "fail")

    def test_calc_errors(self) -> None:
        div0 = "rule solve[?Ans] <= calc[?Ans | div[5 | 0]]."
        with self.assertRaises(PotetoLogicEvalError):
            run_query_first(div0, "solve", [])

        rem0 = "rule solve[?Ans] <= calc[?Ans | rem[5 | 0]]."
        with self.assertRaises(PotetoLogicEvalError):
            run_query_first(rem0, "solve", [])

        ungrounded = "rule solve[?Ans] <= calc[?Ans | add[?X | 1]]."
        with self.assertRaises(PotetoLogicEvalError):
            run_query_first(ungrounded, "solve", [])

    def test_cut_semantics_left_right_and_clauses(self) -> None:
        # Cut prunes choices to its LEFT and remaining clauses,
        # while STILL yielding all choices to its RIGHT!
        src = """
        fact a[1].
        fact a[2].
        fact b[10].
        fact b[20].

        rule p[?Pair] <= a[?X] & cut & b[?Y] & eq[?Pair | {?X | ?Y}].
        fact p[fallback].
        """
        # Must bind ?X=1 (pruning ?X=2 and fallback), then yield BOTH ?Y=10 and ?Y=20!
        self.assertEqual(run_query_all(src, "p", []), [[1, 10], [1, 20]])

        # Double cut: second cut prunes b[20] as well
        src2 = """
        fact a[1].
        fact a[2].
        fact b[10].
        fact b[20].
        fact c[100].
        fact c[200].

        rule p[?T] <= a[?X] & cut & b[?Y] & cut & c[?Z] & eq[?T | {?X | ?Y | ?Z}].
        fact p[fallback].
        """
        self.assertEqual(run_query_all(src2, "p", []), [[1, 10, 100], [1, 10, 200]])

        # Goal before cut fails => cut is NOT executed, fallback clause runs!
        src3 = """
        rule p[?X | small] <= lt[?X | 0] & cut.
        fact p[?_ | nonneg].
        """
        self.assertEqual(run_query_first(src3, "p", [-3]), "small")
        self.assertEqual(run_query_first(src3, "p", [5]), "nonneg")

    def test_not_conjunction_and_cut_isolation(self) -> None:
        src = """
        fact p[1].
        fact p[2].
        fact q[2].

        rule only_p[?X] <= p[?X] & not[q[?X]].
        -- Cut inside not must not cut outer choices of p[?X]
        rule with_inner_cut[?X] <= p[?X] & not[q[?X] & cut].
        -- Conjunction inside not
        rule no_both[?Ans] <= not[p[?X] & q[?X]] & eq[?Ans | none] & cut.
        fact no_both[found].
        """
        self.assertEqual(run_query_all(src, "only_p", []), [1])
        self.assertEqual(run_query_all(src, "with_inner_cut", []), [1])
        self.assertEqual(run_query_first(src, "no_both", []), "found")

    def test_in_list_range_gen_collect_len_list(self) -> None:
        src = """
        rule evens[?N | ?Out] <=
            collect[?X | range_gen[?X | 1 | ?N] & calc[0 | rem[?X | 2]] | ?Out].

        rule count_evens[?N | ?Cnt] <=
            evens[?N | ?L] &
            len_list[?L | ?Cnt].

        rule member_check[?L | ?Out] <=
            collect[?E | in_list[?E | ?L] & gt[?E | 2] | ?Out].

        rule collect_with_not[?L | ?Bad | ?Out] <=
            collect[?E | in_list[?E | ?L] & not[in_list[?E | ?Bad]] | ?Out].
        """
        self.assertEqual(run_query_first(src, "evens", [7]), [2, 4, 6])
        self.assertEqual(run_query_first(src, "count_evens", [7]), 3)
        self.assertEqual(run_query_first(src, "evens", [1]), [])
        self.assertEqual(run_query_first(src, "member_check", [[1, 3, 2, 5, 4]]), [3, 5, 4])
        self.assertEqual(
            run_query_first(src, "collect_with_not", [[1, 2, 3, 4, 5], [2, 4]]),
            [1, 3, 5],
        )

    def test_step_limit_and_depth_limit(self) -> None:
        inf = "rule loop[?X] <= loop[?X]."
        with self.assertRaises(PotetoLogicStepLimitError):
            run_query_first(inf, "loop", [], max_steps=200, max_depth=5000)

        with self.assertRaises(PotetoLogicDepthError):
            run_query_first(inf, "loop", [], max_steps=100_000, max_depth=40)

    def test_no_solution_and_missing_predicate(self) -> None:
        src = "fact ok[1]."
        with self.assertRaises(PotetoLogicPredicateError):
            run_query_first(src, "solve", [1])
        src2 = "rule solve[?X | ?Y] <= lt[?X | 0] & eq[?Y | ?X]."
        with self.assertRaises(PotetoLogicNoSolutionError):
            run_query_first(src2, "solve", [5])

    def test_evaluate_tests_schema(self) -> None:
        src = "rule solve[?X | ?Y] <= calc[?Y | add[?X | 1]]."
        res = evaluate_tests(src, [((1,), 2), ((5,), 6)])
        self.assertEqual(
            set(res.keys()),
            {"passed", "num_passed", "num_total", "error_type", "error_message", "first_failure"},
        )
        self.assertTrue(res["passed"])
        self.assertEqual(res["num_passed"], 2)
        self.assertEqual(res["num_total"], 2)
        self.assertIsNone(res["error_type"])
        self.assertIsNone(res["first_failure"])

        bad_res = evaluate_tests(src, [((1,), 2), ((5,), 99)])
        self.assertFalse(bad_res["passed"])
        self.assertEqual(bad_res["num_passed"], 1)
        self.assertEqual(bad_res["error_type"], "WrongAnswer")
        self.assertEqual(bad_res["first_failure"]["test_index"], 1)

        parse_err = evaluate_tests("not valid syntax", [((1,), 2)])
        self.assertFalse(parse_err["passed"])
        self.assertEqual(parse_err["error_type"], "PotetoLogicSyntaxError")


class TestCandidateETasksAndSolutions(unittest.TestCase):
    def test_task_count_and_structure(self) -> None:
        self.assertEqual(len(TASKS), 6)
        self.assertIn("PotetoLogic", POTETOLOGIC_SPEC)
        for task in TASKS:
            self.assertEqual(len(task.public_tests), 2, task.id)
            self.assertEqual(len(task.hidden_tests), 5, task.id)
            self.assertEqual(len(task.all_tests), 7, task.id)
            self.assertIn(task.id, REFERENCE_SOLUTIONS)
            prompt = build_task_prompt(task)
            self.assertIn(task.id, prompt)

    def test_all_reference_solutions_pass_under_50k_steps(self) -> None:
        total_tests = 0
        for task in TASKS:
            src = REFERENCE_SOLUTIONS[task.id]
            res = evaluate_task(task.id, src, include_hidden=True, max_steps=50_000)
            self.assertTrue(
                res["passed"],
                f"{task.id} failed: {res['first_failure']}",
            )
            self.assertEqual(res["num_passed"], 7)

            # Verify exact step count on every single test case is < 50,000
            for idx, (args, expected) in enumerate(task.all_tests):
                ans, steps = run_query_first_with_stats(
                    src, pred_name="solve", input_args=args, max_steps=50_000
                )
                self.assertEqual(ans, expected, f"{task.id}[{idx}] mismatch")
                self.assertLess(
                    steps,
                    50_000,
                    f"{task.id}[{idx}] took {steps} steps (>= 50,000)",
                )
                total_tests += 1
        self.assertEqual(total_tests, 42)

    def test_independent_python_oracles_match_all_expected_answers(self) -> None:
        # 1. le01_subset_sum_lex
        def oracle_ssum(nums: list[int], target: int):
            best = None
            def dfs(i: int, rem: int, cur: list[int]):
                nonlocal best
                if best is not None:
                    return
                if rem == 0:
                    best = list(cur)
                    return
                if i == len(nums) or rem < 0:
                    return
                cur.append(nums[i])
                dfs(i + 1, rem - nums[i], cur)
                cur.pop()
                dfs(i + 1, rem, cur)
            dfs(0, target, [])
            return best if best is not None else "none"

        for args, expected in TASKS_BY_ID["le01_subset_sum_lex"].all_tests:
            self.assertEqual(oracle_ssum(*args), expected, f"le01 {args}")

        # 2. le02_graph_3color
        def oracle_3color(nodes: list[str], edges: list[list[str]]):
            adj = {u: set() for u in nodes}
            for u, v in edges:
                adj.setdefault(u, set()).add(v)
                adj.setdefault(v, set()).add(u)
            for u in nodes:
                if u in adj[u]:
                    return "none"
            assign: dict[str, int] = {}
            def dfs(idx: int):
                if idx == len(nodes):
                    return [[u, assign[u]] for u in nodes]
                u = nodes[idx]
                for c in (1, 2, 3):
                    if all(assign.get(nb) != c for nb in adj[u]):
                        assign[u] = c
                        got = dfs(idx + 1)
                        if got is not None:
                            return got
                        del assign[u]
                return None
            got = dfs(0)
            return got if got is not None else "none"

        for args, expected in TASKS_BY_ID["le02_graph_3color"].all_tests:
            self.assertEqual(oracle_3color(*args), expected, f"le02 {args}")

        # 3. le03_n_queens_first
        def oracle_nqueens(n: int):
            placed: list[int] = []
            def dfs(row: int):
                if row == n:
                    return list(placed)
                for col in range(1, n + 1):
                    if all(
                        col != pc and abs(col - pc) != (row - pr)
                        for pr, pc in enumerate(placed)
                    ):
                        placed.append(col)
                        got = dfs(row + 1)
                        if got is not None:
                            return got
                        placed.pop()
                return None
            got = dfs(0)
            return got if got is not None else "none"

        for args, expected in TASKS_BY_ID["le03_n_queens_first"].all_tests:
            self.assertEqual(oracle_nqueens(*args), expected, f"le03 {args}")

        # 4. le04_hamiltonian_path
        def oracle_ham(nodes: list[str], edges: list[list[str]], start: str):
            node_set = set(nodes)
            if start not in node_set:
                return "none"
            def dfs(curr: str, visited: list[str]):
                if len(visited) == len(nodes):
                    return list(visited)
                for u, v in edges:
                    if u == curr and v in node_set and v not in visited:
                        got = dfs(v, visited + [v])
                        if got is not None:
                            return got
                return None
            got = dfs(start, [start])
            return got if got is not None else "none"

        for args, expected in TASKS_BY_ID["le04_hamiltonian_path"].all_tests:
            self.assertEqual(oracle_ham(*args), expected, f"le04 {args}")

        # 5. le05_cryptarithm_assign
        def oracle_crypt(pool: list[int], target: int):
            for a, b, c, d in itertools.permutations(pool, 4):
                if a > 0 and c > 0 and 10 * a + b + 10 * c + d == target:
                    return [a, b, c, d]
            return "none"

        for args, expected in TASKS_BY_ID["le05_cryptarithm_assign"].all_tests:
            self.assertEqual(oracle_crypt(*args), expected, f"le05 {args}")

        # 6. le06_forbidden_shortest_walk
        def oracle_walk(edges, forbidden, start, goal, max_len):
            forb_set = {tuple(t) for t in forbidden}
            def dfs(prev, curr, rem):
                if rem == 0:
                    return [curr] if curr == goal else None
                for u, v in edges:
                    if u == curr:
                        if prev is not None and (prev, curr, v) in forb_set:
                            continue
                        tail = dfs(curr, v, rem - 1)
                        if tail is not None:
                            return [curr] + tail
                return None
            for length in range(max_len + 1):
                got = dfs(None, start, length)
                if got is not None:
                    return got
            return "none"

        for args, expected in TASKS_BY_ID["le06_forbidden_shortest_walk"].all_tests:
            self.assertEqual(oracle_walk(*args), expected, f"le06 {args}")


if __name__ == "__main__":
    unittest.main()
