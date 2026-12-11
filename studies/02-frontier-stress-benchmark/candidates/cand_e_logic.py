"""Candidate E (`PotetoLogic`): Pure Relational Unification & Backtracking Benchmark.

6 combinatorial / relational tasks requiring pure Horn-clause SLD-resolution
(zero loops, zero mutable variables, zero imperative statements), each with
2 public + 5 hidden = 7 tests and a 100% verified PotetoLogic reference solution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from languages.potetologic import (
    evaluate_tests,
    run_query_first,
    run_query_first_with_stats,
)


POTETOLOGIC_SPEC = r"""# PotetoLogic Language Specification

PotetoLogic is a pure relational logic programming language evaluated via
SLD-resolution, unification (with occurs check), and depth-first backtracking
search. There are **no loops**, **no mutable variables**, and **no imperative
statements**.

## 1. Comments & Lexical Elements
- Line comments start with `--` and run to the end of the line.
- **Logic variables** start with `?` followed by letters, digits, or `_`:
  `?X`, `?Head`, `?Rest`, `?N1`.
  The wildcard `?_` creates a fresh anonymous variable at each occurrence.
- **Atoms** are lowercase identifiers `[a-z][a-zA-Z0-9_]*`: `none`, `red`, `a`, `ok`.
- **Integers**: `0`, `42`, `-7`.
- **Strings**: `"hello"`.
- **Lists**:
  - `{}` is the empty list.
  - `{1 | 2 | 3}` is a fixed list of elements separated by `|`.
  - `{?H :: ?T}` is a head-tail cons pattern (`?H` is head, `?T` is tail list).
  - `{?A | ?B :: ?Rest}` matches two leading elements plus tail `?Rest`.
- **Compound terms**: `functor[arg1 | arg2 | ...]` (arguments separated by `|`).
  Examples: `edge[a | b]`, `pair[?X | ?Y]`, `has_prev[?Curr]`.

## 2. Facts & Rules
Every clause ends with a period `.`:
- **Fact** (unconditionally true; use `fact` for all clauses with no body goals,
  including recursive base cases and fallback clauses):
  ```
  fact edge[a | b].
  fact rev[{} | ?Acc | ?Acc].
  ```
- **Rule** (always requires `<=` and one or more body goals separated by `&`,
  evaluated left-to-right):
  ```
  rule path[?X | ?Y] <= edge[?X | ?Y].
  rule path[?X | ?Z] <= edge[?X | ?Y] & path[?Y | ?Z].
  ```
Clauses for a predicate `(name, arity)` are tried in **top-to-bottom source order**.

## 3. Built-in Goals
- `eq[?A | ?B]`: Unifies `?A` and `?B` (with occurs check).
- `neq[?A | ?B]`: Succeeds iff both `?A` and `?B` are fully grounded and structurally
  not equal; fails if either term contains an unbound variable.
- `calc[?Var | expr]`: Evaluates a fully grounded integer arithmetic expression `expr`
  and unifies the integer result with `?Var`.
  Supported prefix operators inside `expr`:
  - `add[a | b]` (`a + b`), `sub[a | b]` (`a - b`), `mul[a | b]` (`a * b`)
  - `div[a | b]` (integer floor division `a // b`), `rem[a | b]` (`a % b`)
  - `abs[a]` (`|a|`), `neg[a]` (`-a`), `min[a | b]`, `max[a | b]`
  - Integer literals and grounded integer variables.
- `lt[a | b]`, `le[a | b]`, `gt[a | b]`, `ge[a | b]`: Evaluate grounded arithmetic
  expressions `a` and `b` and compare (`<`, `<=`, `>`, `>=`).
- `not[goal]`: Negation-as-failure. Succeeds once (without binding outer variables)
  iff `goal` (which may be a conjunction `g1 & g2`) has zero solutions.
- `cut`: Commits to the current clause of the enclosing predicate, pruning all
  remaining choice points from goals to the left of `cut` in the current clause as
  well as all subsequent clauses of the enclosing predicate.
- `in_list[?Elem | ?List]`: Non-deterministically unifies `?Elem` with each element
  of proper list `?List` from left to right on backtracking.
- `range_gen[?Var | lo | hi]`: Evaluates grounded expressions `lo` and `hi` and
  non-deterministically unifies `?Var` with each integer `lo, lo+1, ..., hi` in
  ascending order on backtracking (fails if `lo > hi`).
- `collect[?Template | goal | ?OutList]`: Collects all bindings of `?Template` across
  every solution of `goal` (in search order, without leaving outer variables bound)
  into a list unified with `?OutList` (`{}` if zero solutions).
- `len_list[?List | ?N]`: Unifies `?N` with the length of proper list `?List`.

## 4. Benchmark Entry Point Contract
Define predicate `solve` whose **last argument** is the output logic variable `?Answer`:
```
rule solve[?In1 | ... | ?Answer] <= ... .
```
The evaluator queries `solve[in1 | ... | ?ANS]` and returns the **first solution**
for `?ANS`. Atoms such as `none`, `a`, `b` map directly to Python strings (`"none"`,
`"a"`, `"b"`), integers map to Python `int`, and `{...}` lists map to Python `list`.
"""


@dataclass(frozen=True)
class LogicTask:
    id: str
    title: str
    params: tuple[str, ...]
    description: str
    public_tests: tuple[tuple[tuple[Any, ...], Any], ...]
    hidden_tests: tuple[tuple[tuple[Any, ...], Any], ...]

    @property
    def all_tests(self) -> tuple[tuple[tuple[Any, ...], Any], ...]:
        return self.public_tests + self.hidden_tests


TASKS: list[LogicTask] = [
    LogicTask(
        id="le01_subset_sum_lex",
        title="Lexicographically First Subset Sum",
        params=("nums", "target"),
        description=(
            "Define `solve[?Nums | ?Target | ?Ans]` where `?Nums` is a list of strictly "
            "increasing positive integers and `?Target` is a non-negative integer. Find the "
            "lexicographically first subset of `?Nums` (preserving original order, which "
            "also equals left-to-right include-before-skip search order) whose elements sum "
            "to `?Target`. If `?Target` is 0, return the empty list `{}`. If no subset "
            "sums to `?Target`, return the atom `none`."
        ),
        public_tests=(
            (([1, 2, 3, 4, 5], 5), [1, 4]),
            (([2, 4, 6], 5), "none"),
        ),
        hidden_tests=(
            (([3, 7, 11], 0), []),
            (([2, 3, 5, 7, 11], 12), [2, 3, 7]),
            (([1, 3, 4, 6, 8, 9], 15), [1, 6, 8]),
            (([2, 5, 7, 10, 12, 15, 20], 27), [2, 5, 20]),
            (([3, 6, 9, 12, 15, 18], 25), "none"),
        ),
    ),
    LogicTask(
        id="le02_graph_3color",
        title="Graph 3-Coloring (Canonical First Assignment)",
        params=("nodes", "edges"),
        description=(
            "Define `solve[?Nodes | ?Edges | ?Ans]` where `?Nodes` is a list of node atoms "
            "and `?Edges` is a list of undirected edges `{{?U | ?V} | ...}`. Find a valid "
            "3-coloring assigning each node a color in `{1, 2, 3}` such that no two adjacent "
            "nodes share a color (a self-loop `{u | u}` makes coloring impossible). Assign "
            "nodes in the exact order of `?Nodes`, always trying lowest color `1 < 2 < 3` "
            "first (producing the unique lexicographically first valid coloring), and return "
            "`{{node | color} | ...}` in the same order as `?Nodes`. Return the atom `none` "
            "if no valid 3-coloring exists."
        ),
        public_tests=(
            (
                (["a", "b", "c"], [["a", "b"], ["b", "c"], ["a", "c"]]),
                [["a", 1], ["b", 2], ["c", 3]],
            ),
            (
                (
                    ["a", "b", "c", "d"],
                    [["a", "b"], ["a", "c"], ["a", "d"], ["b", "c"], ["b", "d"], ["c", "d"]],
                ),
                "none",
            ),
        ),
        hidden_tests=(
            (
                (["x", "y", "z"], []),
                [["x", 1], ["y", 1], ["z", 1]],
            ),
            (
                (
                    ["a", "b", "c", "d", "e"],
                    [["a", "b"], ["b", "c"], ["c", "d"], ["d", "e"], ["e", "a"]],
                ),
                [["a", 1], ["b", 2], ["c", 1], ["d", 2], ["e", 3]],
            ),
            (
                # Greedy trap: a=1, b=1 forces K3 (c,d,e) to fail; must backtrack to b=2!
                (
                    ["a", "b", "c", "d", "e"],
                    [
                        ["a", "c"],
                        ["b", "d"],
                        ["a", "e"],
                        ["b", "e"],
                        ["c", "d"],
                        ["c", "e"],
                        ["d", "e"],
                    ],
                ),
                [["a", 1], ["b", 2], ["c", 2], ["d", 1], ["e", 3]],
            ),
            (
                # Wheel W5 (hub + 5-cycle): chromatic number 4 -> impossible
                (
                    ["h", "a", "b", "c", "d", "e"],
                    [
                        ["h", "a"],
                        ["h", "b"],
                        ["h", "c"],
                        ["h", "d"],
                        ["h", "e"],
                        ["a", "b"],
                        ["b", "c"],
                        ["c", "d"],
                        ["d", "e"],
                        ["e", "a"],
                    ],
                ),
                "none",
            ),
            (
                # Wheel W4 (hub + 4-cycle): 3-colorable
                (
                    ["h", "a", "b", "c", "d"],
                    [
                        ["h", "a"],
                        ["h", "b"],
                        ["h", "c"],
                        ["h", "d"],
                        ["a", "b"],
                        ["b", "c"],
                        ["c", "d"],
                        ["d", "a"],
                    ],
                ),
                [["h", 1], ["a", 2], ["b", 3], ["c", 2], ["d", 3]],
            ),
        ),
    ),
    LogicTask(
        id="le03_n_queens_first",
        title="N-Queens Lexicographically First Placement",
        params=("n",),
        description=(
            "Define `solve[?N | ?Ans]` where `?N` is a positive integer. Place `?N` queens "
            "on an `?N x ?N` chessboard (one queen per row `1..N`, no two queens sharing a "
            "column or diagonal). Return the lexicographically first valid placement as a "
            "list of `?N` 1-based column integers `{c1 | c2 | ... | cN}`, or return the atom "
            "`none` if no valid placement exists."
        ),
        public_tests=(
            ((4,), [2, 4, 1, 3]),
            ((3,), "none"),
        ),
        hidden_tests=(
            ((1,), [1]),
            ((2,), "none"),
            ((5,), [1, 3, 5, 2, 4]),
            ((6,), [2, 4, 6, 1, 3, 5]),
            ((7,), [1, 3, 5, 7, 2, 4, 6]),
        ),
    ),
    LogicTask(
        id="le04_hamiltonian_path",
        title="Directed Hamiltonian Path",
        params=("nodes", "edges", "start"),
        description=(
            "Define `solve[?Nodes | ?Edges | ?Start | ?Ans]` where `?Nodes` is a list of "
            "distinct node atoms, `?Edges` is a list of directed edges `{{?U | ?V} | ...}` "
            "(with outgoing edges ordered deterministically), and `?Start` is the starting "
            "node atom. Find the first Hamiltonian path starting at `?Start` that visits "
            "every node in `?Nodes` exactly once by following directed edges in `?Edges` "
            "(exploring outgoing edges in the order they appear in `?Edges`). Return the "
            "list of visited nodes in path order, or the atom `none` if no such path exists."
        ),
        public_tests=(
            (
                (
                    ["a", "b", "c", "d"],
                    [["a", "b"], ["a", "c"], ["b", "a"], ["c", "d"], ["d", "b"]],
                    "a",
                ),
                ["a", "c", "d", "b"],
            ),
            (
                (["a", "b", "c"], [["a", "b"], ["a", "c"]], "a"),
                "none",
            ),
        ),
        hidden_tests=(
            (
                (["x"], [], "x"),
                ["x"],
            ),
            (
                (
                    ["a", "b", "c", "d"],
                    [
                        ["a", "b"],
                        ["a", "c"],
                        ["b", "c"],
                        ["b", "d"],
                        ["c", "b"],
                        ["c", "d"],
                        ["d", "c"],
                    ],
                    "a",
                ),
                ["a", "b", "c", "d"],
            ),
            (
                (
                    ["a", "b", "c", "d", "e", "f"],
                    [
                        ["a", "b"],
                        ["a", "c"],
                        ["b", "d"],
                        ["b", "e"],
                        ["c", "b"],
                        ["c", "e"],
                        ["d", "a"],
                        ["d", "f"],
                        ["e", "d"],
                        ["e", "f"],
                        ["f", "c"],
                    ],
                    "a",
                ),
                ["a", "b", "d", "f", "c", "e"],
            ),
            (
                (
                    ["a", "b", "c", "d"],
                    [["b", "a"], ["c", "b"], ["d", "c"]],
                    "a",
                ),
                "none",
            ),
            (
                (
                    ["a", "b", "c", "d", "e"],
                    [
                        ["a", "b"],
                        ["b", "c"],
                        ["b", "e"],
                        ["c", "d"],
                        ["d", "b"],
                        ["e", "c"],
                        ["e", "d"],
                    ],
                    "a",
                ),
                ["a", "b", "e", "c", "d"],
            ),
        ),
    ),
    LogicTask(
        id="le05_cryptarithm_assign",
        title="Two-Digit Cryptarithm Assignment (AB + CD = T)",
        params=("digits_pool", "target_sum"),
        description=(
            "Define `solve[?Pool | ?Target | ?Ans]` where `?Pool` is a strictly ascending "
            "list of distinct decimal digits (0..9) and `?Target` is an integer. Find the "
            "lexicographically first 4-element list `{?A | ?B | ?C | ?D}` of four distinct "
            "digits chosen from `?Pool` such that `10 * A + B + 10 * C + D == Target`, "
            "`A > 0`, and `C > 0`. Return the atom `none` if no valid assignment exists."
        ),
        public_tests=(
            (([1, 2, 3, 4], 46), [1, 2, 3, 4]),
            (([0, 1, 2, 3], 99), "none"),
        ),
        hidden_tests=(
            (([0, 1, 2, 3], 33), [1, 0, 2, 3]),
            (([0, 1, 2], 12), "none"),
            (([0, 1, 2, 3, 4, 5], 55), [1, 0, 4, 5]),
            (([0, 1, 2, 3, 5, 7, 9], 126), [3, 1, 9, 5]),
            (([1, 2, 3, 4, 5, 6], 100), "none"),
        ),
    ),
    LogicTask(
        id="le06_forbidden_shortest_walk",
        title="Shortest Walk Avoiding Forbidden Consecutive Transitions",
        params=("edges", "forbidden_pairs", "start", "goal", "max_len"),
        description=(
            "Define `solve[?Edges | ?Forbidden | ?Start | ?Goal | ?MaxLen | ?Ans]` where "
            "`?Edges` is a list of directed edges `{{?U | ?V} | ...}`, `?Forbidden` is a "
            "list of forbidden 3-node consecutive transitions `{{?U | ?V | ?W} | ...}`, "
            "`?Start` and `?Goal` are node atoms, and `?MaxLen` is a non-negative integer. "
            "Find the shortest valid directed walk (measured in number of edges, trying "
            "lengths `0, 1, 2, ..., ?MaxLen` in ascending order; nodes MAY be revisited!) "
            "from `?Start` to `?Goal` such that no two consecutive edges `(u -> v)` and "
            "`(v -> w)` form a triple `{u | v | w}` in `?Forbidden`. Among walks of the "
            "minimum valid length, return the first walk found by exploring outgoing edges "
            "in the order they appear in `?Edges`. Return the atom `none` if no valid walk "
            "of length `<= ?MaxLen` exists."
        ),
        public_tests=(
            (
                (
                    [
                        ["a", "b"],
                        ["a", "c"],
                        ["b", "d"],
                        ["c", "d"],
                        ["c", "e"],
                        ["e", "d"],
                    ],
                    [["a", "b", "d"], ["a", "c", "d"]],
                    "a",
                    "d",
                    4,
                ),
                ["a", "c", "e", "d"],
            ),
            (
                (
                    [
                        ["a", "b"],
                        ["a", "c"],
                        ["b", "d"],
                        ["c", "d"],
                        ["c", "e"],
                        ["e", "d"],
                    ],
                    [["a", "b", "d"], ["a", "c", "d"]],
                    "a",
                    "d",
                    2,
                ),
                "none",
            ),
        ),
        hidden_tests=(
            (
                ([["a", "b"]], [], "a", "a", 3),
                ["a"],
            ),
            (
                ([["a", "b"], ["b", "c"]], [["a", "b", "c"]], "a", "b", 3),
                ["a", "b"],
            ),
            (
                # Must revisit `b` via `c` to bypass forbidden [a, b, d]!
                (
                    [["a", "b"], ["b", "c"], ["b", "d"], ["c", "b"]],
                    [["a", "b", "d"]],
                    "a",
                    "d",
                    5,
                ),
                ["a", "b", "c", "b", "d"],
            ),
            (
                (
                    [["a", "b"], ["a", "c"], ["b", "d"], ["c", "d"]],
                    [],
                    "a",
                    "d",
                    4,
                ),
                ["a", "b", "d"],
            ),
            (
                (
                    [
                        ["s", "a"],
                        ["s", "b"],
                        ["a", "b"],
                        ["a", "c"],
                        ["b", "c"],
                        ["b", "t"],
                        ["c", "d"],
                        ["c", "t"],
                        ["d", "t"],
                    ],
                    [
                        ["s", "b", "t"],
                        ["s", "a", "c"],
                        ["a", "b", "t"],
                        ["b", "c", "t"],
                    ],
                    "s",
                    "t",
                    5,
                ),
                ["s", "b", "c", "d", "t"],
            ),
        ),
    ),
]

TASKS_BY_ID: dict[str, LogicTask] = {t.id: t for t in TASKS}


# =============================================================================
# Verified Reference Solutions in Pure PotetoLogic
# =============================================================================


REFERENCE_SOLUTIONS: dict[str, str] = {
    "le01_subset_sum_lex": r"""
-- Pure relational include-before-skip subset sum
rule ssum[?_ | 0 | {}] <= cut.
rule ssum[{?H :: ?T} | ?Target | {?H :: ?Rest}] <=
    le[?H | ?Target] &
    calc[?Rem | sub[?Target | ?H]] &
    ssum[?T | ?Rem | ?Rest].
rule ssum[{?_ :: ?T} | ?Target | ?Rest] <=
    gt[?Target | 0] &
    ssum[?T | ?Target | ?Rest].

rule solve[?Nums | ?Target | ?Ans] <=
    ge[?Target | 0] &
    ssum[?Nums | ?Target | ?Ans] &
    cut.
fact solve[?_ | ?_ | none].
""",
    "le02_graph_3color": r"""
-- Undirected adjacency
rule adj[?U | ?V | ?Edges] <= in_list[{?U | ?V} | ?Edges].
rule adj[?U | ?V | ?Edges] <= in_list[{?V | ?U} | ?Edges].

-- Conflict if an already-assigned neighbor has the same color
rule conflict[?Node | ?Color | ?Edges | ?Assigned] <=
    in_list[{?Other | ?Color} | ?Assigned] &
    adj[?Node | ?Other | ?Edges].

-- Backtracking 3-coloring in node order, lowest color 1 < 2 < 3 first
fact color_nodes[{} | ?_ | ?Acc | ?Acc].
rule color_nodes[{?N :: ?Rest} | ?Edges | ?Acc | ?Out] <=
    not[adj[?N | ?N | ?Edges]] &
    range_gen[?C | 1 | 3] &
    not[conflict[?N | ?C | ?Edges | ?Acc]] &
    color_nodes[?Rest | ?Edges | {{?N | ?C} :: ?Acc} | ?Out].

fact rev[{} | ?Acc | ?Acc].
rule rev[{?H :: ?T} | ?Acc | ?Out] <= rev[?T | {?H :: ?Acc} | ?Out].

rule solve[?Nodes | ?Edges | ?Ans] <=
    color_nodes[?Nodes | ?Edges | {} | ?Rev] &
    rev[?Rev | {} | ?Ans] &
    cut.
fact solve[?_ | ?_ | none].
""",
    "le03_n_queens_first": r"""
-- Check column safety against previously placed queens (nearest row first)
fact safe[?_ | {} | ?_].
rule safe[?Col | {?PrevCol :: ?Rest} | ?Dist] <=
    neq[?Col | ?PrevCol] &
    calc[?Diff | abs[sub[?Col | ?PrevCol]]] &
    neq[?Diff | ?Dist] &
    calc[?NextDist | add[?Dist | 1]] &
    safe[?Col | ?Rest | ?NextDist].

rule place[?Row | ?N | ?Acc | ?Acc] <= gt[?Row | ?N] & cut.
rule place[?Row | ?N | ?Acc | ?Out] <=
    range_gen[?Col | 1 | ?N] &
    safe[?Col | ?Acc | 1] &
    calc[?NextRow | add[?Row | 1]] &
    place[?NextRow | ?N | {?Col :: ?Acc} | ?Out].

fact rev[{} | ?Acc | ?Acc].
rule rev[{?H :: ?T} | ?Acc | ?Out] <= rev[?T | {?H :: ?Acc} | ?Out].

rule solve[?N | ?Ans] <=
    ge[?N | 1] &
    place[1 | ?N | {} | ?Rev] &
    rev[?Rev | {} | ?Ans] &
    cut.
fact solve[?_ | none].
""",
    "le04_hamiltonian_path": r"""
-- Depth-first relational search visiting every node in ?Nodes exactly once
rule ham[?_ | ?_ | ?_ | ?Visited | 0 | ?Visited] <= cut.
rule ham[?Curr | ?Nodes | ?Edges | ?Visited | ?Left | ?Out] <=
    gt[?Left | 0] &
    in_list[{?Curr | ?Next} | ?Edges] &
    in_list[?Next | ?Nodes] &
    not[in_list[?Next | ?Visited]] &
    calc[?NextLeft | sub[?Left | 1]] &
    ham[?Next | ?Nodes | ?Edges | {?Next :: ?Visited} | ?NextLeft | ?Out].

fact rev[{} | ?Acc | ?Acc].
rule rev[{?H :: ?T} | ?Acc | ?Out] <= rev[?T | {?H :: ?Acc} | ?Out].

rule solve[?Nodes | ?Edges | ?Start | ?Ans] <=
    in_list[?Start | ?Nodes] &
    len_list[?Nodes | ?N] &
    calc[?Rem | sub[?N | 1]] &
    ham[?Start | ?Nodes | ?Edges | {?Start} | ?Rem | ?Rev] &
    rev[?Rev | {} | ?Ans] &
    cut.
fact solve[?_ | ?_ | ?_ | none].
""",
    "le05_cryptarithm_assign": r"""
-- Relational select/3 preserving pool order
fact pick[?X | {?X :: ?Rest} | ?Rest].
rule pick[?X | {?H :: ?T} | {?H :: ?Rest}] <= pick[?X | ?T | ?Rest].

rule solve[?Pool | ?Target | {?A | ?B | ?C | ?D}] <=
    pick[?A | ?Pool | ?P1] &
    gt[?A | 0] &
    le[mul[10 | ?A] | ?Target] &
    pick[?B | ?P1 | ?P2] &
    calc[?AB | add[mul[10 | ?A] | ?B]] &
    le[?AB | ?Target] &
    pick[?C | ?P2 | ?P3] &
    gt[?C | 0] &
    calc[?NeedD | sub[?Target | add[?AB | mul[10 | ?C]]]] &
    in_list[?NeedD | ?P3] &
    eq[?D | ?NeedD] &
    cut.
fact solve[?_ | ?_ | none].
""",
    "le06_forbidden_shortest_walk": r"""
-- Iterative deepening shortest walk avoiding forbidden consecutive triples
rule walk[?_ | ?Goal | ?Goal | 0 | ?_ | ?_ | {}] <= cut.
rule walk[no_prev | ?Curr | ?Goal | ?K | ?Edges | ?Forb | {?Next :: ?Rest}] <=
    gt[?K | 0] &
    in_list[{?Curr | ?Next} | ?Edges] &
    calc[?K1 | sub[?K | 1]] &
    walk[has_prev[?Curr] | ?Next | ?Goal | ?K1 | ?Edges | ?Forb | ?Rest].
rule walk[has_prev[?Prev] | ?Curr | ?Goal | ?K | ?Edges | ?Forb | {?Next :: ?Rest}] <=
    gt[?K | 0] &
    in_list[{?Curr | ?Next} | ?Edges] &
    not[in_list[{?Prev | ?Curr | ?Next} | ?Forb]] &
    calc[?K1 | sub[?K | 1]] &
    walk[has_prev[?Curr] | ?Next | ?Goal | ?K1 | ?Edges | ?Forb | ?Rest].

rule solve[?Edges | ?Forb | ?Start | ?Goal | ?MaxLen | {?Start :: ?Rest}] <=
    range_gen[?Len | 0 | ?MaxLen] &
    walk[no_prev | ?Start | ?Goal | ?Len | ?Edges | ?Forb | ?Rest] &
    cut.
fact solve[?_ | ?_ | ?_ | ?_ | ?_ | none].
""",
}


def build_task_prompt(task: LogicTask) -> str:
    """Format a complete self-contained prompt for a Candidate E task."""
    arg_sig = " | ".join(f"?{p.capitalize()}" for p in task.params) + " | ?Answer"
    pub_lines = []
    for args, expected in task.public_tests:
        pub_lines.append(f"  - Input: `{args!r}` -> Expected: `{expected!r}`")
    examples = "\n".join(pub_lines)
    return (
        f"{POTETOLOGIC_SPEC}\n\n"
        f"## Task: {task.title} (`{task.id}`)\n\n"
        f"Entry predicate: `solve[{arg_sig}]`\n\n"
        f"{task.description}\n\n"
        f"### Public Examples\n{examples}\n\n"
        f"Write ONLY valid PotetoLogic source code defining `solve` (and any helper facts/rules)."
    )


def evaluate_task(
    task_id: str,
    source: str,
    include_hidden: bool = True,
    max_steps: int = 200_000,
) -> dict[str, Any]:
    """Evaluate a PotetoLogic submission on a Candidate E task."""
    task = TASKS_BY_ID[task_id]
    tests = task.all_tests if include_hidden else task.public_tests
    return evaluate_tests(source, tests, func_name="solve", max_steps=max_steps)


__all__ = [
    "POTETOLOGIC_SPEC",
    "LogicTask",
    "TASKS",
    "TASKS_BY_ID",
    "REFERENCE_SOLUTIONS",
    "build_task_prompt",
    "evaluate_task",
    "run_query_first",
    "run_query_first_with_stats",
    "evaluate_tests",
]
