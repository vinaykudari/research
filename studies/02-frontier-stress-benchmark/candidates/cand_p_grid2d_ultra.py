"""Candidate P: PotetoGrid2D-Ultra — 6 deep multi-stage algorithmic synthesis tasks.

Reuses the verified `languages.potetogrid` interpreter (`<= 25 rows x <= 60 cols`,
`max_steps = 200_000`) and `POTETOGRID_SPEC` / `GridSynthTask` from
`candidates.cand_f_grid2d`, escalating beyond PotetoGrid2D-Hard to deeper
multi-stage algorithms: weighted directed shortest paths, lexicographically
smallest topological sort with cycle detection, full Shunting-Yard infix
expression evaluation, 2D Levenshtein edit distance DP, connected component
sizes sorted ascending, and blocked N-Queens backtracking.
"""

from __future__ import annotations

from typing import Any

from candidates.cand_f_grid2d import POTETOGRID_SPEC, GridSynthTask
from languages import potetogrid as pg

CANDIDATE_ID = "cand_p_grid2d_ultra"
LANGUAGE_NAME = "PotetoGrid2D"
LANGUAGE_SPEC = POTETOGRID_SPEC


# ---------------------------------------------------------------------------
# 6 Ultra-Hard Multi-Stage 2D Synthesis Tasks (gu01..gu06)
# ---------------------------------------------------------------------------

TASKS: list[GridSynthTask] = [
    GridSynthTask(
        id="gu01_dijkstra_weighted",
        title="Weighted Directed Graph Shortest Path",
        description=(
            "Read `[V, src, dst, E, u1, v1, w1, ..., uE, vE, wE]` describing a directed "
            "weighted graph with `V` vertices labelled `0..V-1` (`1 <= V <= 8`, "
            "`0 <= E <= 14`, `0 <= src, dst < V`, positive integer edge weights "
            "`1 <= w_i <= 50`). Edges are directed from `u_i` to `v_i` and may include "
            "cycles, parallel edges, or self-loops. Output `[min_distance]` giving the "
            "minimum total edge weight of a directed path from `src` to `dst`, or `[-1]` "
            "if `dst` is unreachable from `src` (`src == dst` outputs `[0]`)."
        ),
        public_tests=(
            (
                ([4, 0, 3, 5, 0, 1, 10, 0, 2, 3, 2, 1, 2, 1, 3, 1, 2, 3, 8],),
                [6],
            ),
            (
                ([4, 0, 3, 3, 3, 2, 1, 2, 1, 1, 1, 0, 1],),
                [-1],
            ),
        ),
        hidden_tests=(
            (
                ([5, 2, 2, 2, 0, 1, 5, 1, 2, 7],),
                [0],
            ),
            (
                ([6, 0, 5, 4, 0, 1, 3, 1, 2, 4, 3, 4, 2, 4, 5, 1],),
                [-1],
            ),
            (
                ([4, 0, 3, 5, 0, 1, 20, 0, 1, 4, 1, 1, 1, 1, 3, 9, 1, 3, 3],),
                [7],
            ),
            (
                ([5, 0, 4, 6, 0, 1, 2, 1, 2, 2, 2, 0, 1, 2, 3, 3, 3, 4, 4, 0, 4, 50],),
                [11],
            ),
            (
                (
                    [
                        8, 0, 7, 14,
                        0, 1, 4, 0, 2, 15, 1, 2, 5, 1, 3, 12,
                        2, 3, 3, 2, 4, 10, 3, 4, 2, 3, 5, 9,
                        4, 5, 1, 4, 6, 8, 5, 6, 2, 5, 7, 14,
                        6, 7, 3, 7, 0, 1,
                    ],
                ),
                [20],
            ),
        ),
        reference_solution="\n".join(
            [
                "1nIM2nIM3nIMI$5n99*:*M0Av........................",
                "v.......................<........................",
                ">>........a1nmlv.................................",
                "^.A+1aMmn5a...._2nm0M45*Av.......................",
                "v........................<.......................",
                ">>......Nv.......................................",
                "^A+1aMIa._4naM1nm1-Bv............................",
                "v...................<............................",
                ">>b0gv...........................................",
                "^...v_..............3nmm:5nm=v...................",
                "^...>45*Av..............@On1$_O@.................",
                "^.v......<.......................................",
                "^.>>a4nmlv.......................................",
                "^.^.....v_b1-B..................................v",
                "^.^.....>amma2+m+Cca1+mmlv......................v",
                "^.^.............vMcm+1a.._v.....................v",
                "^.^A+3a.........<.........<.....................v",
                "^...............................................<",
            ]
        ),
    ),
    GridSynthTask(
        id="gu02_toposort_lex_min",
        title="Lexicographically Smallest Topological Sort",
        description=(
            "Read `[V, E, u1, v1, ..., uE, vE]` describing a directed graph with `V` "
            "vertices labelled `0..V-1` (`1 <= V <= 8`, `0 <= E <= 14`, directed edges "
            "`u_i -> v_i`, no duplicate edges). Output the **lexicographically smallest** "
            "topological ordering `[v_0, ..., v_{V-1}]` (so whenever multiple vertices "
            "have no remaining unsatisfied prerequisites, choose the smallest vertex ID "
            "first), or output `[-1]` if the graph contains any directed cycle "
            "(including a self-loop). If a cycle exists, output ONLY `[-1]` with no "
            "partial prefix."
        ),
        public_tests=(
            (([4, 2, 3, 1, 2, 0],), [2, 0, 3, 1]),
            (([3, 3, 0, 1, 1, 2, 2, 0],), [-1]),
        ),
        hidden_tests=(
            (([1, 0],), [0]),
            (([5, 0],), [0, 1, 2, 3, 4]),
            (([4, 4, 0, 1, 1, 2, 2, 3, 3, 1],), [-1]),
            (([3, 2, 0, 1, 2, 2],), [-1]),
            (
                (
                    [
                        8, 11,
                        5, 2, 5, 0, 4, 0, 4, 1, 2, 3, 3, 1,
                        7, 6, 6, 2, 7, 4, 0, 3, 6, 5,
                    ],
                ),
                [7, 4, 6, 5, 0, 2, 3, 1],
            ),
        ),
        reference_solution="\n".join(
            [
                "1nIMI$58*Av...................................",
                "v.........<...................................",
                ">>..................Nv........................",
                "^A+2aM+1m:M~+1a:IMIa._2naMv...................",
                "v.........................<...................",
                ">>3nm1nmlv....................................",
                "^.......v_0A>>.......a1nmlv...................",
                "^.......>0Av^A+1aOm+*54a.._@..................",
                "^.v........<..................................",
                "^.>>a1nmlv....................................",
                "^.^.....v_1nO@................................",
                "^.^.....>a9+mam+v.............................",
                "^.^A+1a........._a9+1M3nm45*+aM3n3nm1+M58*Bv..",
                "^.v........................................<..",
                "^.>>b2nmlv....................................",
                "^.^.....v_...................................v",
                "^.^.....>...........bma=v....................v",
                "^.^...........vM-1m:m+1b_v...................v",
                "^.^B+2b.......<..........<...................v",
                "^............................................<",
            ]
        ),
    ),
    GridSynthTask(
        id="gu03_infix_expr_eval",
        title="Tokenized Infix Expression Evaluator",
        description=(
            "Read a flat integer stream `[t_1, ..., t_k]` encoding a valid non-empty "
            "infix integer expression with the following unambiguous token format:\n"
            "- `0, val` (2 words): integer literal `val` (may be negative, zero, or positive)\n"
            "- `1` (1 word): binary addition operator `+`\n"
            "- `2` (1 word): binary subtraction operator `-`\n"
            "- `3` (1 word): binary multiplication operator `*`\n"
            "- `4` (1 word): left parenthesis `(`\n"
            "- `5` (1 word): right parenthesis `)`\n"
            "For example, `[0, 2, 1, 0, 3, 3, 0, 4]` encodes `2 + 3 * 4 == 14`, and "
            "`[4, 0, 2, 1, 0, 3, 5, 3, 0, 4]` encodes `(2 + 3) * 4 == 20`. Evaluate "
            "using standard precedence (`*` binds tighter than `+` and `-`), "
            "left-to-right associativity for equal-precedence operators, and arbitrary "
            "nested parentheses. Output `[result]`."
        ),
        public_tests=(
            (([0, 2, 1, 0, 3, 3, 0, 4],), [14]),
            (([4, 0, 2, 1, 0, 3, 5, 3, 0, 4],), [20]),
        ),
        hidden_tests=(
            (([0, 10, 2, 0, 3, 2, 0, 2, 1, 0, 1],), [6]),
            (([0, -5, 3, 4, 0, -3, 1, 0, 7, 5, 2, 0, 4, 3, 0, 2],), [-28]),
            (([4, 4, 4, 0, 42, 5, 5, 5],), [42]),
            (
                (
                    [
                        4, 0, 1, 1, 0, 2, 3, 4, 0, 3, 1, 0, 4, 3, 4, 0, 5, 2, 0, 2,
                        5, 5, 5, 2, 4, 0, 6, 2, 0, 10, 5, 3, 4, 0, 2, 2, 0, 5, 5,
                    ],
                ),
                [19],
            ),
            (
                (
                    [
                        0, 2, 3, 0, 3, 3, 0, 4, 2, 0, 5, 3, 0, 6, 1, 0, 7, 3, 4, 0,
                        8, 2, 0, 3, 3, 0, 2, 5, 2, 4, 0, 1, 2, 0, 2, 2, 0, 3, 5,
                    ],
                ),
                [12],
            ),
        ),
        reference_solution="\n".join(
            [
                "04M0Bv...............................",
                "v....<...............................",
                ">>Nv.................................",
                "^.v_.......................6Av.......",
                "^.>.....IAa!v................v.......",
                "^....I......_a4=v............v.......",
                "^MabB+1b........_............v.......",
                "^.v..........................<.......",
                "^.>>bm4%1+2da3=gv....................",
                "^.^............v_...................v",
                "^.^............>bmCb1-Bc1=v.........v",
                "^.^............+.........._c2=v.....v",
                "^.^............-.............._*v...v",
                "^.^.............................<...v",
                "^.v.................................<",
                "^.>a6=!v.............................",
                "^.....v_O@...........................",
                "^.....>a5=v..........................",
                "^B-1b....._b1+BbaMv..................",
                "^.................<..................",
            ]
        ),
    ),
    GridSynthTask(
        id="gu04_edit_distance_dp",
        title="Levenshtein Edit Distance (2D DP)",
        description=(
            "Read `[n, a_1, ..., a_n, m, b_1, ..., b_m]` (`0 <= n, m <= 8`), where `a` "
            "and `b` are integer sequences (elements may be negative, zero, or positive). "
            "Compute the Levenshtein edit distance between `a` and `b`, where inserting "
            "an element, deleting an element, or substituting one element for another "
            "each has unit cost `1`. Output `[edit_distance]`."
        ),
        public_tests=(
            (([3, 1, 2, 3, 3, 1, 4, 3],), [1]),
            (([5, 1, 2, 3, 4, 5, 3, 2, 4, 6],), [3]),
        ),
        hidden_tests=(
            (([0, 0],), [0]),
            (([0, 4, 7, -1, 7, 2],), [4]),
            (([4, 9, 8, 7, 6, 0],), [4]),
            (([6, -2, 0, 5, -2, 3, 1, 6, -2, 0, 5, -2, 3, 1],), [0]),
            (([8, 1, 2, 3, 4, 5, 6, 7, 8, 8, 2, 3, 9, 5, 6, 8, 7, 1],), [4]),
        ),
        reference_solution="\n".join(
            [
                "1nIM1Av..................................................",
                "v.....<..................................................",
                ">>...............a1nmg!v.................................",
                "^A+1aMa*9aMIn+2a......._2nIM1Bv..........................",
                "v.............................<..........................",
                ">>..............b2nmg!v..................................",
                "^B+1bMbbMI+*99b......._1Av...............................",
                "v........................<...............................",
                ">>a1nmg!v................................................",
                "^......v_1nm9*2nm+mO@....................................",
                "^......>1Bv..............................................",
                "^.v.......<..............................................",
                "^.>>b2nmg!v..............................................",
                "^.^......v_a1+A.........................................v",
                "^.^......>a1-9*b+m1+Ca9*b1-+m1+:clv.....................v",
                "^.^.............................vC_$v...................v",
                "^.^......v......................<...<...................v",
                "^.^......>a1-9*b1-+ma2+nmb99*+m=!+:clv..................v",
                "^.^................................vC_$v................v",
                "^.^B+1bMc+b*9a.....................<...<................v",
                "^.......................................................<",
            ]
        ),
    ),
    GridSynthTask(
        id="gu05_comp_sizes_sorted",
        title="Connected Component Sizes Sorted Ascending",
        description=(
            "Read `[V, E, u1, v1, ..., uE, vE]` describing an undirected graph with `V` "
            "vertices labelled `0..V-1` (`1 <= V <= 10`, `0 <= E <= 15`; edges may "
            "include cycles, parallel edges, or self-loops). Find all connected "
            "components of the graph and output their vertex counts sorted in "
            "**ascending** order as `[sz_1, sz_2, ...]`."
        ),
        public_tests=(
            (([6, 4, 0, 1, 1, 2, 3, 4, 4, 3],), [1, 2, 3]),
            (([4, 0],), [1, 1, 1, 1]),
        ),
        hidden_tests=(
            (([1, 0],), [1]),
            (([5, 5, 0, 1, 1, 2, 2, 3, 3, 4, 4, 0],), [5]),
            (([7, 4, 0, 1, 1, 2, 2, 3, 4, 5],), [1, 2, 4]),
            (([8, 8, 0, 2, 2, 4, 4, 6, 6, 0, 1, 3, 5, 7, 1, 1, 3, 1],), [2, 2, 4]),
            (
                (
                    [
                        10, 11,
                        0, 5, 5, 9, 9, 2, 1, 4, 4, 8, 3, 7,
                        7, 3, 2, 0, 8, 1, 5, 2, 9, 0,
                    ],
                ),
                [1, 2, 3, 4],
            ),
        ),
        reference_solution="\n".join(
            [
                "1nIMI$2n1nm25*+M0Av...........................",
                "v.................<...........................",
                ">>.............a1nmlv.........................",
                "^A+1aM1+*52aMaa....._v........................",
                "v....................<........................",
                ">>Nv..........................................",
                "^.v_.....................................25*Av",
                "^.>IAIB>>...ama=!v...........................v",
                "^......^Ama......_>>...bmb=!v................v",
                "^.................^Bmb......_ab=!v...........v",
                "^......M0+*52aM+m+*52am:+*52bMba._v..........v",
                "^.................................<..........v",
                "v............................................<",
                ">>a2nmlv......................................",
                "^.....v_@.....................................",
                "^.....>a1+Bv..................................",
                "^.v........<..................................",
                "^.>>b2nmlv....................................",
                "^.^.....v_..........................amv.......",
                "^.^.....>...........bmamlv........vOma_v......",
                "^.^..........vMcbMmbaCma._v.......v....<......",
                "^.^B+1b......<............<.......v...........",
                "^A+1a.............................<...........",
            ]
        ),
    ),
    GridSynthTask(
        id="gu06_n_queens_blocked",
        title="Blocked N-Queens Placement Counter",
        description=(
            "Read `[n, k, r1, c1, ..., rk, ck]` where `1 <= n <= 6` is the board size "
            "and `0 <= k <= 6` is the number of blocked squares `(r_i, c_i)` "
            "(`0 <= r_i, c_i < n`; duplicate blocked coordinates simply block the same "
            "square). Count the number of valid ways to place `n` queens on the `n x n` "
            "board (no two queens sharing a row, column, or diagonal) such that **no "
            "queen is placed on a blocked square**. Blocked squares only forbid placing "
            "a queen on that cell; they do not shield queens from attacking across them. "
            "Output `[num_valid_placements]`."
        ),
        public_tests=(
            (([4, 0],), [2]),
            (([4, 1, 0, 1],), [1]),
        ),
        hidden_tests=(
            (([1, 1, 0, 0],), [0]),
            (([5, 0],), [10]),
            (([5, 3, 0, 0, 2, 2, 4, 4],), [4]),
            (([6, 0],), [4]),
            (([6, 4, 0, 1, 2, 0, 4, 5, 0, 1],), [1]),
        ),
        reference_solution="\n".join(
            [
                "1nIMI$v...........................................",
                "v.....<...........................................",
                ">>...........Nv...................................",
                "^M1n+3+I*6I..._0A0Bv..............................",
                "v..................<..............................",
                ">>b1nm=v..........................................",
                "^.....v_a6*b+3+nmb6+m+ab+26*+m+ab-56*+m+v.........",
                "^.....>................a1-Aa0l!v........v.........",
                "^B+1bM0+*65-baM0+*62+baM0+6bBma_2nmO@...v.........",
                "^B+1b..................................._a1+1nm=v.",
                "^B+1bM+1mn2n2..................................._v",
                "^B0A+1aM1+*65-baM1+*62+baM1+6bMba................<",
            ]
        ),
    ),
]

REFERENCE_SOLUTIONS: dict[str, str] = {t.id: t.reference_solution for t in TASKS}


def get_task(task_id: str) -> GridSynthTask:
    """Return a GridSynthTask by its unique ID."""
    for task in TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown PotetoGrid2D-Ultra task id: {task_id!r}")


def verify_all(max_steps: int = pg.DEFAULT_MAX_STEPS) -> dict[str, dict[str, Any]]:
    """Verify all 6 Candidate P reference solutions against their full test suites."""
    report: dict[str, dict[str, Any]] = {}
    for task in TASKS:
        report[task.id] = pg.evaluate_tests(
            task.reference_solution,
            task.all_tests,
            max_steps=max_steps,
        )
    return report


__all__ = [
    "CANDIDATE_ID",
    "LANGUAGE_NAME",
    "POTETOGRID_SPEC",
    "LANGUAGE_SPEC",
    "GridSynthTask",
    "TASKS",
    "REFERENCE_SOLUTIONS",
    "get_task",
    "verify_all",
]
