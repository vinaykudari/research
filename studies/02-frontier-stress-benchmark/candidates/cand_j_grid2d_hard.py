"""Candidate J: PotetoGrid2D-Hard — 6 multi-stage algorithmic synthesis tasks.

Reuses the verified `languages.potetogrid` interpreter (`<= 25 rows x <= 60 cols`,
`max_steps = 200_000`) and `POTETOGRID_SPEC` / `GridSynthTask` from
`candidates.cand_f_grid2d`, escalating from basic stream tasks to full
multi-stage algorithms (DP, graph BFS, 2D cellular automaton, interval sort+merge,
and a jump-capable stack bytecode VM).
"""

from __future__ import annotations

from typing import Any

from candidates.cand_f_grid2d import POTETOGRID_SPEC, GridSynthTask
from languages import potetogrid as pg

CANDIDATE_ID = "cand_j_grid2d_hard"
LANGUAGE_NAME = "PotetoGrid2D"
LANGUAGE_SPEC = POTETOGRID_SPEC


# ---------------------------------------------------------------------------
# Bytecode programs used in j06_min_vm_exec test cases
# ---------------------------------------------------------------------------

# p1: x^2 + 3*x - 5
_VM_P1 = [7, 5, 4, 7, 1, 3, 4, 2, 1, 5, 3, 0]

# p2: if x != 0 -> x * 10, else -> 99
_VM_P2 = [7, 6, 7, 1, 99, 0, 0, 7, 1, 10, 4, 0]

# p3: backward-jump loop computing (x % 3) * x + 5 for x >= 0
_VM_P3 = [
    7,                # 0: push init_x -> [v]
    5,                # 1: dup -> [v, v]
    6, 8,             # 2..3: if v != 0 goto 8
    1, 1,             # 4..5: push 1
    6, 24,            # 6..7: goto 24 (done)
    5,                # 8: dup
    1, 1, 3,          # 9..11: v - 1
    6, 18,            # 12..13: if v != 1 goto 18
    1, 1,             # 14..15: push 1
    6, 24,            # 16..17: goto 24 (done)
    5,                # 18: dup
    1, 2, 3,          # 19..21: v - 2
    6, 30,            # 22..23: if v != 2 goto 30 (sub3)
    7, 4, 1, 5, 2, 0, # 24..29: (v * init_x) + 5, halt
    1, 3, 3,          # 30..32: v = v - 3
    1, 1,             # 33..34: push 1
    6, 1,             # 35..36: goto 1 (loop)
]

# p4: 100 + ((-7 - x) * 4)  (tests negative literal + subtraction operand order)
_VM_P4 = [1, 100, 1, -7, 7, 3, 1, 4, 4, 2, 0]

# p5: if x == -2 -> push 777 (leaving x below on VM stack) and halt; else x*x - 10
_VM_P5 = [7, 5, 1, -2, 3, 6, 11, 1, 777, 0, 0, 5, 4, 1, 10, 3, 0]


# ---------------------------------------------------------------------------
# 6 Hard Multi-Stage 2D Synthesis Tasks (j01..j06)
# ---------------------------------------------------------------------------

TASKS: list[GridSynthTask] = [
    GridSynthTask(
        id="j01_lis_length",
        title="Longest Strictly Increasing Subsequence Length",
        description=(
            "Read an integer stream `[x1, ..., xn]` (`0 <= n <= 12`, may be empty, "
            "and may contain negative integers and duplicates). Output the single-element "
            "list `[length]` giving the length of the longest **strictly** increasing "
            "subsequence (output `[0]` when the input stream is empty)."
        ),
        public_tests=(
            (([10, 9, 2, 5, 3, 7, 101, 18],), [4]),
            (([5, 5, 5],), [1]),
        ),
        hidden_tests=(
            (([],), [0]),
            (([42],), [1]),
            (([9, 7, 5, 3, 1],), [1]),
            (([-5, -2, -3, 0, -1, 4, 2, 5],), [5]),
            (([3, 1, 2, 1, 4, 0, 5, 2, 6, 7, 3, 8],), [7]),
        ),
        reference_solution="\n".join(
            [
                "0Av....................................................",
                ".>>Nv..................................................",
                ".^.v_0B.........v......................................",
                ".^.>a2*IMa1+Av..v......................................",
                ".^...........<..v......................................",
                "v...............<......................................",
                ">>balv.................................................",
                "^...v_1nmO@............................................",
                "^...>b2*1+1M0Cv........................................",
                "^.>...........>cblv....................................",
                "^.^..............v_b2*1+m:1nmgv........................",
                "^.^..............v...........v_$b1+B..................v",
                "^.^..............v...........>1n~Mb1+B................v",
                "^.^..............>c2*mb2*mlv..........................v",
                "^.^.......................v_........................v.v",
                "^.^.......................>c2*1+m1+:b2*1+mgv........v.v",
                "^.^.......................................v_$.......v.v",
                "^.^.......................................>b2*1+~M..v.v",
                "^.^C+1c.............................................<.v",
                "^.....................................................<",
            ]
        ),
    ),
    GridSynthTask(
        id="j02_knapsack_01",
        title="0/1 Knapsack Maximum Value",
        description=(
            "Read `[W, n, w1, v1, ..., wn, vn]` where `0 <= W <= 25` is the knapsack "
            "capacity, `0 <= n <= 8` is the number of items, and each item `i` has positive "
            "integer weight `w_i >= 1` and positive integer value `v_i >= 1`. Each item may "
            "be taken at most once. Output `[max_total_value]` (output `[0]` if `W == 0`, "
            "`n == 0`, or no item fits)."
        ),
        public_tests=(
            (([7, 4, 1, 1, 3, 4, 4, 5, 5, 7],), [9]),
            (([10, 4, 6, 30, 3, 14, 4, 16, 2, 9],), [46]),
        ),
        hidden_tests=(
            (([0, 2, 1, 5, 2, 10],), [0]),
            (([15, 0],), [0]),
            (([5, 3, 6, 100, 7, 200, 8, 300],), [0]),
            (([15, 5, 12, 4, 1, 2, 4, 10, 1, 1, 2, 2],), [15]),
            (([25, 8, 7, 15, 5, 11, 9, 20, 4, 9, 6, 14, 8, 17, 3, 6, 2, 5],), [56]),
        ),
        reference_solution="\n".join(
            [
                "1nIM2nIMv..........................",
                ">.......>2nm0gv....................",
                "^............v_1nmmO@..............",
                "^............>2n2nm1-MIAIB1nmCv....",
                "^..v..........................<....",
                "^.>>cal!v..........................",
                "^.^....v_........................v.",
                "^.^....>ca-mb+:cmgv..............v.",
                "^.^..............v_$..........v..v.",
                "^.^..............>c~M.........v..v.",
                "^.^C-1c.......................<..v.",
                "^................................<.",
            ]
        ),
    ),
    GridSynthTask(
        id="j03_bfs_shortest_path",
        title="Unweighted Graph BFS Shortest Path",
        description=(
            "Read `[V, src, dst, E, u1, v1, ..., uE, vE]` describing an undirected "
            "unweighted graph with `V` vertices labelled `0..V-1` (`1 <= V <= 10`, "
            "`0 <= E <= 15`, `0 <= src, dst < V`, edges may include cycles, parallel edges, "
            "or self-loops). Output `[shortest_edge_distance]` from `src` to `dst`, or "
            "`[-1]` if `dst` is unreachable from `src` (`src == dst` outputs `[0]`)."
        ),
        public_tests=(
            (([5, 0, 4, 5, 0, 1, 1, 2, 2, 4, 0, 3, 3, 4],), [2]),
            (([4, 0, 3, 2, 0, 1, 1, 2],), [-1]),
        ),
        hidden_tests=(
            (([5, 2, 2, 1, 0, 1],), [0]),
            (([6, 0, 5, 5, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5],), [5]),
            (([6, 5, 0, 6, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 1, 4],), [3]),
            (([8, 0, 7, 8, 0, 1, 1, 2, 2, 0, 3, 4, 4, 5, 5, 6, 6, 7, 3, 7],), [-1]),
            (([10, 0, 9, 13, 0, 1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 2, 6, 6, 9, 1, 1],), [3]),
        ),
        reference_solution="\n".join(
            [
                "I$I::1M52*~M3nIMI$5n52*M6n52*1+M45*Av.............",
                "..v.................................<.............",
                ".>>Nv.............................................",
                ".^.v_4naM.........v...............................",
                ".^.>aIMa1+Av......v...............................",
                ".^.........<......v...............................",
                "v.................<...............................",
                ">>5nm6nmlv........................................",
                "^.......v_3nmm1-O@................................",
                "^.......>5nmmB5n5nm1+M45*Av.......................",
                "^..v......................<.......................",
                "^.>>a4nmlv........................................",
                "^.^.....v_.......................................v",
                "^.^.....>amb=v...................................v",
                "^.^.........v_.................................v.v",
                "^.^.........>a1+a2%2*-mCcm!v...................v.v",
                "^.^.......................v_...................v.v",
                "^.^.......................>cbm1+M6nmcM6n6nm1+M.v.v",
                "^.^A+1a........................................<.v",
                "^................................................<",
            ]
        ),
    ),
    GridSynthTask(
        id="j04_life_step_2d",
        title="Conway's Game of Life Single Step",
        description=(
            "Read `[R, C, c_0, ..., c_{R*C-1}]` (`1 <= R, C <= 5`, each `c_k` in `{0, 1}`) "
            "representing an `R x C` grid in row-major order. Simulate exactly 1 generation "
            "of Conway's Game of Life with zero boundary outside the grid (a live cell `1` "
            "survives iff it has 2 or 3 live Moore neighbors; a dead cell `0` becomes live "
            "iff it has exactly 3 live Moore neighbors). Output the `R * C` next-generation "
            "cell states `[next_c_0, ..., next_c_{R*C-1}]` in row-major order."
        ),
        public_tests=(
            (([3, 3, 0, 1, 0, 0, 1, 0, 0, 1, 0],), [0, 0, 0, 1, 1, 1, 0, 0, 0]),
            (([2, 2, 1, 1, 1, 1],), [1, 1, 1, 1]),
        ),
        hidden_tests=(
            (([1, 1, 1],), [0]),
            (([1, 5, 1, 1, 1, 1, 1],), [0, 1, 1, 1, 0]),
            (
                ([4, 4, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0],),
                [0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0],
            ),
            (
                ([3, 4, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0, 1],),
                [0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0],
            ),
            (
                ([5, 5, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0],),
                [0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0],
            ),
        ),
        reference_solution="\n".join(
            [
                "1nIM2nIM1Av..............................................",
                "v.........<..............................................",
                ">>a1nmg!v................................................",
                "^......v_1A...........................v..................",
                "^......>1Bv...........................v..................",
                "^.>.......>b2nmg!v....................v..................",
                "^.^.............v_a1+A..............v.v..................",
                "^.^.............>a7*b+IMb1+Bv.......v.v..................",
                "^.^.........................<.......v.v..................",
                "^...................................<.v..................",
                "v.....................................<..................",
                ">>a1nmg!v................................................",
                "^......v_@...............................................",
                "^......>1Bv..............................................",
                "^.>.......>b2nmg!v.......................................",
                "^.^.............v_a1+A.................................v.",
                "^.^.............>a7*b+Cc8-mc7-m+c6-m+c1-m+c1+m+c6+m+v..v.",
                "^.^B+1bO+*mc=2~=3:+m+8c+m+7c........................<..v.",
                "^......................................................<.",
            ]
        ),
    ),
    GridSynthTask(
        id="j05_merge_intervals",
        title="Sort and Merge Overlapping Intervals",
        description=(
            "Read `[n, s1, e1, ..., sn, en]` (`0 <= n <= 8`, `s_i <= e_i`, endpoints may "
            "be negative and intervals may be unsorted). Merge all overlapping or touching "
            "closed intervals (whenever `e_a >= s_b` after sorting) and output the resulting "
            "disjoint sorted intervals flattened as `[ms1, me1, ms2, me2, ...]` (output `[]` "
            "when `n == 0`)."
        ),
        public_tests=(
            (([4, 8, 10, 1, 3, 2, 6, 15, 18],), [1, 6, 8, 10, 15, 18]),
            (([3, 5, 8, 1, 3, 3, 5],), [1, 8]),
        ),
        hidden_tests=(
            (([0],), []),
            (([1, -4, -4],), [-4, -4]),
            (([4, 1, 10, 2, 5, 3, 8, 1, 4],), [1, 10]),
            (([5, -10, -7, -3, 0, -8, -5, 2, 4, 0, 2],), [-10, -5, -3, 4]),
            (([8, 20, 25, 1, 2, 10, 12, 3, 5, 12, 15, 2, 3, 18, 20, 14, 16],), [1, 5, 10, 16, 18, 25]),
        ),
        reference_solution="\n".join(
            [
                "1nIM0Av.../........1nmv...................................",
                "......>>N!|..........v_@..................................",
                "......^...>aIMa1+Av..>0Bv.................................",
                "......^...........<.....v.................................",
                "v.......................<.................................",
                ">>b1nmlv..................................................",
                "^.....v_0mA1mB1C.........................................v",
                "^.....>b1+Cv.............................................v",
                "^.>........>c1nmlv.......................................v",
                "^.^.............v_b1+B.................................v.v",
                "^.^.............>c2*mb2*mlv............................v.v",
                "^.^......................v_..........................v.v.v",
                "^.^......................>b2*mc2*mb2*~Mc2*~Mv........v.v.v",
                "^.^..............vM~+1*2cM~+1*2bm+1*2cm+1*2b<........v.v.v",
                "^.^C+1c..........<...................................<.v.v",
                "^......................................................<.v",
                "v........................................................<",
                ">>c1nmlv..................................................",
                "^.....v_aObO@.............................................",
                "^.....>c2*mbgv............................................",
                "^...........v_c2*1+mbgv...................................",
                "^...........v........v_................v..................",
                "^...........v........>c2*1+mB..........v..................",
                "^...........>aObOc2*mAc2*1+mB..........v..................",
                "^C+1c..................................<..................",
            ]
        ),
    ),
    GridSynthTask(
        id="j06_min_vm_exec",
        title="Jump-Capable Stack Bytecode VM Interpreter",
        description=(
            "Read `[prog_len, p_0, ..., p_{L-1}, init_x]` where `p` is a flat 0-indexed "
            "bytecode program (`pc` starts at `0`) executing on an initially empty VM stack "
            "with the following instruction set:\n"
            "- `1, k` (2 words): push literal `k` onto the VM stack, `pc += 2`\n"
            "- `2` (1 word): pop `b`, pop `a`, push `a + b`, `pc += 1`\n"
            "- `3` (1 word): pop `b`, pop `a`, push `a - b`, `pc += 1`\n"
            "- `4` (1 word): pop `b`, pop `a`, push `a * b`, `pc += 1`\n"
            "- `5` (1 word): duplicate top of VM stack, `pc += 1`\n"
            "- `6, addr` (2 words): pop `v`; if `v != 0`, set `pc = addr`, else `pc += 2`\n"
            "- `7` (1 word): push `init_x` onto the VM stack, `pc += 1`\n"
            "- `0` (1 word): halt and output `[top]` (top element of the VM stack)."
        ),
        public_tests=(
            (([len(_VM_P1), *_VM_P1, 4],), [23]),
            (([len(_VM_P2), *_VM_P2, 0],), [99]),
        ),
        hidden_tests=(
            (([len(_VM_P2), *_VM_P2, 6],), [60]),
            (([len(_VM_P4), *_VM_P4, 5],), [52]),
            (([len(_VM_P3), *_VM_P3, 11],), [27]),
            (([len(_VM_P3), *_VM_P3, 15],), [5]),
            (([len(_VM_P5), *_VM_P5, -2],), [777]),
        ),
        reference_solution="\n".join(
            [
                "IA0Bv....../.........IB0Av............",
                "....>>bal!.|.............v............",
                "....^......>bIMb1+Bv.....v............",
                "....^..............<.....v............",
                "v........................<............",
                ">>amCc!v..............................",
                "^..@O.._c1=v..........................",
                "^A+2am+1a.._c2=v......................",
                "^A+1a+........._c3=v..................",
                "^A+1a-............._c4=v..............",
                "^A+1a*................._c5=v..........",
                "^A+1a:....................._c6=v......",
                "^.............................v_ba1+Av",
                "^Am+1a........................_a2+A..v",
                "^....................................<",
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
    raise KeyError(f"Unknown PotetoGrid2D-Hard task id: {task_id!r}")


def verify_all(max_steps: int = pg.DEFAULT_MAX_STEPS) -> dict[str, dict[str, Any]]:
    """Verify all 6 Candidate J reference solutions against their full test suites."""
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
