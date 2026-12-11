"""Candidate F: PotetoGrid2D specification, 6 synthesis tasks, and 6 dense 2D trace tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from languages import potetogrid as pg

CANDIDATE_ID = "cand_f_grid2d"
LANGUAGE_NAME = "PotetoGrid2D"

POTETOGRID_SPEC: str = r"""# PotetoGrid2D Language Specification

PotetoGrid2D is a 2D spatial toroidal control-flow programming language.

## Program Format & Execution Model
- A program is a 2D ASCII grid of single-character instructions (`1 <= H <= 25`, `1 <= W <= 60`).
- Blank lines and lines starting with `//` (comment lines) are ignored. Shorter lines are right-padded with `.` to form an `H x W` rectangle. Any unknown character is a parse error.
- Execution starts at `(row=0, col=0)` moving **East** `(dr=0, dc=1)`.
- After each non-halting instruction, the instruction pointer (IP) advances one cell in its current direction with **toroidal wrap-around**: `r = (r + dr) % H`, `c = (c + dc) % W`.
- **State**:
  - `stack`: LIFO list of arbitrary-precision Python `int`s (popping empty stack is a runtime error).
  - `regs`: three scalar integer registers `A`, `B`, `C`, all initialized to `0`.
  - `tape`: infinite 1D integer-indexed memory (`dict[int, int]`, unset addresses default to `0`).
  - `in_queue`: FIFO copy of the input `list[int]`.
  - `out`: `list[int]` returned when `@` halts execution.
- **Limits**: `max_steps = 200_000`, `max_stack = 10_000`, `max_abs_int = 10**18`.

## Instruction Set (1 Character Each)
Stack effects `( before -- after )` show top-of-stack on the right.

### Movement, Mirrors & Control Flow
- `.` : NOP (explicit visible empty cell; prefer `.` over spaces for unambiguous column alignment; spaces `' '` also act as NOP).
- `>` `<` `^` `v` : set IP direction to East `(0,1)`, West `(0,-1)`, North `(-1,0)`, South `(1,0)`.
- `/` : 45-degree mirror reflecting `>` <-> `^` and `<` <-> `v`, i.e., `(dr, dc) = (-dc, -dr)`.
- `\` : 45-degree mirror reflecting `>` <-> `v` and `<` <-> `^`, i.e., `(dr, dc) = (dc, dr)`.
- `#` : trampoline — advance one extra cell in the current direction, skipping the immediately following cell.
- `_` : horizontal branch — pop `x`; if `x == 0` go East `>`, else go West `<`.
- `|` : vertical branch — pop `x`; if `x == 0` go South `v`, else go North `^`.
- `@` : halt immediately and return `out` (`list[int]`).

### Literals, Stack, Registers, Tape & I/O
- `0`..`9` : push integer `0`..`9`.
- `:` : dup `( a -- a a )`
- `$` : drop `( a -- )`
- `~` : swap `( a b -- b a )`
- `o` : over `( a b -- a b a )`
- `r` : rot `( a b c -- b c a )`
- `A` `B` `C` : pop top of stack into register A/B/C `( x -- )`.
- `a` `b` `c` : push current value of register A/B/C `( -- x )`.
- `M` : tape store — pop `val`, then pop `addr`, set `tape[addr] = val` `( addr val -- )`.
- `m` : tape load — pop `addr`, push `tape.get(addr, 0)` `( addr -- val )`.
- `I` : pop front integer from `in_queue` and push onto stack (error if `in_queue` is empty).
- `N` : push `len(in_queue)` (count of remaining unread inputs).
- `O` : pop top of stack and append to `out`.

### Arithmetic, Comparisons & Logic
- `+` `-` `*` : binary arithmetic `( a b -- a op b )`.
- `d` : Python floor integer division `( a b -- a // b )` (error if `b == 0`).
- `%` : Python modulo `( a b -- a % b )` (error if `b == 0`).
- `=` : push `1` if `a == b` else `0` `( a b -- 0|1 )`.
- `l` : push `1` if `a < b` else `0` `( a b -- 0|1 )`.
- `g` : push `1` if `a > b` else `0` `( a b -- 0|1 )`.
- `!` : logical not `( x -- 1 if x == 0 else 0 )`.
- `n` : negate `( x -- -x )`.

## Tiny Worked Example (3 Rows: Sum All Inputs)
```potetogrid
0v....
>>Nv..
^+I_O@
```
- Starts at `(0,0)`: pushes `0` (accumulator), hits `v` at `(0,1)` -> `(1,1)` `>` -> `(1,2)` `N` (remaining inputs) -> `(1,3)` `v` -> `(2,3)` `_`.
- While `N != 0`, `_` goes **West**: executes `I` at `(2,2)`, `+` at `(2,1)`, `^` at `(2,0)` -> `(1,0)` `>` -> loops back to `N`. (Notice West execution reads right-to-left: `+I` runs `I` then `+`.)
- When `N == 0`, `_` goes **East**: executes `O` at `(2,4)` and halts at `(2,5)` `@`.
- For input `[3, 4]`, outputs `[7]`. For input `[]`, outputs `[0]`.
"""

LANGUAGE_SPEC = POTETOGRID_SPEC


@dataclass(frozen=True)
class GridSynthTask:
    """Single 2D synthesis benchmark task for Candidate F."""

    id: str
    title: str
    description: str
    public_tests: tuple[tuple[tuple[Any, ...], Any], ...]
    hidden_tests: tuple[tuple[tuple[Any, ...], Any], ...]
    reference_solution: str

    @property
    def all_tests(self) -> tuple[tuple[tuple[Any, ...], Any], ...]:
        return self.public_tests + self.hidden_tests


@dataclass(frozen=True)
class GridTraceTask:
    """Single dense 2D forward-tracing benchmark task for Candidate F."""

    id: str
    title: str
    description: str
    grid: str
    inputs: list[int]
    expected_output: list[int]
    steps: int


# ---------------------------------------------------------------------------
# 6 Escalating 2D Synthesis Tasks (fg01..fg06)
# ---------------------------------------------------------------------------

SYNTH_TASKS: list[GridSynthTask] = [
    GridSynthTask(
        id="fg01_gcd_stream",
        title="Greatest Common Divisor",
        description=(
            "Read two positive integers `[a, b]` from the input stream (`a >= 1, b >= 1`) "
            "and output the single-element list `[gcd(a, b)]`."
        ),
        public_tests=(
            (([48, 18],), [6]),
            (([17, 13],), [1]),
        ),
        hidden_tests=(
            (([100, 25],), [25]),
            (([18, 48],), [6]),
            (([1, 999],), [1]),
            (([1071, 462],), [21]),
            (([270, 192],), [6]),
        ),
        reference_solution="\n".join(
            [
                "IIv.....",
                ">.>:v...",
                "^%o~_$O@",
            ]
        ),
    ),
    GridSynthTask(
        id="fg02_collatz_stats",
        title="Collatz Steps and Peak Value",
        description=(
            "Read a single positive integer `[n]` (`n >= 1`). Repeatedly transform `n` by "
            "`n -> n // 2` if `n` is even or `n -> 3 * n + 1` if `n` is odd until `n == 1`. "
            "Output `[steps, max_val]`, where `steps` is the number of transitions taken "
            "and `max_val` is the maximum value reached along the trajectory (including the "
            "initial `n`; for `[1]`, output `[0, 1]`)."
        ),
        public_tests=(
            (([6],), [8, 16]),
            (([1],), [0, 1]),
        ),
        hidden_tests=(
            (([2],), [1, 2]),
            (([3],), [7, 16]),
            (([7],), [16, 52]),
            (([19],), [20, 88]),
            (([27],), [111, 9232]),
        ),
        reference_solution="\n".join(
            [
                "I:AC0Bv.../bOcO@........",
                ".>....>a1=|.............",
                ".^........>b1+Ba2%v.....",
                ".^......../.A+1*3a_a2dAv",
                ".^........>acgv........v",
                ".^.......<Ca.._........v",
                ".^.....................<",
            ]
        ),
    ),
    GridSynthTask(
        id="fg03_rle_encode",
        title="Flat Run-Length Encoding",
        description=(
            "Read a non-empty stream of integers `[x1, ..., xn]` (`n >= 1`, may contain "
            "negatives and zeros) and output its flat run-length encoding "
            "`[val1, cnt1, val2, cnt2, ...]` for each maximal contiguous run of equal integers."
        ),
        public_tests=(
            (([2, 2, 2, 5, 5, 2],), [2, 3, 5, 2, 2, 1]),
            (([7],), [7, 1]),
        ),
        hidden_tests=(
            (([1, 2, 3, 4],), [1, 1, 2, 1, 3, 1, 4, 1]),
            (([0, 0, 0, 0, 0],), [0, 5]),
            (([-3, -3, 4, -3, -3, -3],), [-3, 2, 4, 1, -3, 3]),
            (([9, 9, 8, 8, 8, 7, 7, 9],), [9, 2, 8, 3, 7, 2, 9, 1]),
            (([-1, 0, 0, -1, -1, 5, 5, 5, 5],), [-1, 1, 0, 2, -1, 2, 5, 4]),
        ),
        reference_solution="\n".join(
            [
                "IA1Bv.../aObO@..........",
                ".>..>N!.|...............",
                ".^......>ICac=v.........",
                ".^......<B+1b._aObOcA1Bv",
                ".^.....................<",
            ]
        ),
    ),
    GridSynthTask(
        id="fg04_insertion_sort",
        title="Tape-Backed Insertion Sort",
        description=(
            "Read an integer stream `[x1, ..., xn]` (may be empty, and may contain negative "
            "numbers and duplicates) and output all elements sorted in ascending order "
            "`[y1, ..., yn]` (output `[]` if the input stream is empty)."
        ),
        public_tests=(
            (([3, 1, 4, 1, 5],), [1, 1, 3, 4, 5]),
            (([-2, 7, 0, -2, 3],), [-2, -2, 0, 3, 7]),
        ),
        hidden_tests=(
            (([],), []),
            (([42],), [42]),
            (([5, 4, 3, 2, 1],), [1, 2, 3, 4, 5]),
            (([1, 2, 3, 4, 5],), [1, 2, 3, 4, 5]),
            (([9, -5, 9, 1, 0, -5, 2, 8, -1, 6],), [-5, -5, -1, 0, 1, 2, 6, 8, 9, 9]),
        ),
        reference_solution="\n".join(
            [
                "0Av.........................",
                ".>>......Nv.................",
                ".^.A+1aMIa_1Bv..............",
                ".>...........>balv..........",
                ".^............/Cb_0B.......v",
                ".^.>..........>c0gv........v",
                ".^.^........../..._......v.v",
                ".^.^..........>c1-mcmgv..v.v",
                ".^.^.C-1cM~cMmc-1cm-1c_..v.v",
                ".^...................B+1b<.v",
                ".v.........................<",
                ".>.....balv.................",
                ".^.B+1bOmb_@................",
            ]
        ),
    ),
    GridSynthTask(
        id="fg05_prime_factors",
        title="Prime Factorization Stream",
        description=(
            "Read a single integer `[n]` (`n >= 2`) and output its prime factors with "
            "multiplicity in non-decreasing order `[p1, p2, ...]` such that "
            "`p1 * p2 * ... == n`."
        ),
        public_tests=(
            (([60],), [2, 2, 3, 5]),
            (([97],), [97]),
        ),
        hidden_tests=(
            (([2],), [2]),
            (([64],), [2, 2, 2, 2, 2, 2]),
            (([91],), [7, 13]),
            (([360],), [2, 2, 2, 3, 3, 5]),
            (([606],), [2, 3, 101]),
        ),
        reference_solution="\n".join(
            [
                "IA2Bv...../a1g....v...",
                ".>..>bb*ag|...@Oa._@..",
                ".^........>ab%v.......",
                ".^...B+1b....._bOabdAv",
                ".^...................<",
            ]
        ),
    ),
    GridSynthTask(
        id="fg06_balanced_depth",
        title="Balanced Parentheses Max Nesting Depth",
        description=(
            "Read a stream `[t1, ..., tn]` (possibly empty) where each token is `1` (representing "
            "`(`) or `-1` (representing `)`). If the sequence is balanced (running depth never "
            "drops below `0` and ends at `0`), output `[max_nesting_depth]`; otherwise output "
            "`[-1]`. An empty stream `[]` is balanced with output `[0]`."
        ),
        public_tests=(
            (([1, 1, -1, 1, -1, -1],), [2]),
            (([1, -1, -1, 1],), [-1]),
        ),
        hidden_tests=(
            (([],), [0]),
            (([1, -1],), [1]),
            (([-1, 1],), [-1]),
            (([1, 1, -1],), [-1]),
            (([1, 1, -1, 1, 1, 1, -1, -1, -1, -1],), [4]),
        ),
        reference_solution="\n".join(
            [
                "0A0Bv../a.....v........",
                ".>..>N!|..@On1_bO@.....",
                ".^.....>aI+Aa0lv.......",
                ".^.........@On1_abgv...",
                ".^...........Ba...._..v",
                ".^....................<",
            ]
        ),
    ),
]

REFERENCE_SOLUTIONS: dict[str, str] = {t.id: t.reference_solution for t in SYNTH_TASKS}


# ---------------------------------------------------------------------------
# 6 Dense 2D Forward Tracing Tasks (ft01..ft06)
# ---------------------------------------------------------------------------

TRACE_TASKS: list[GridTraceTask] = [
    GridTraceTask(
        id="ft01_mirror_pinball",
        title="Mirror Pinball and Trampoline Bridges",
        description=(
            "Trace a 10x20 mirror pinball circuit exercising `/` and `\\` reflections in all "
            "four orientations, intersecting horizontal/vertical tracks, stack operations "
            "(`:`, `~`, `o`), registers `A`/`B`, and `#` trampolines skipping both a negate "
            "trap (`n`) and live perpendicular vertical-track operators."
        ),
        grid="\n".join(
            [
                "I3+A.I2*B.a:b+\\.....",
                ".../.a%B.:.\\........",
                "...+..........2.....",
                "....../.2*#b.#*.O@..",
                "...o..-....*........",
                "......b....1........",
                "...........+........",
                "...\\~b.On#-..a/.....",
                "...........O........",
                "......\\.+a./........",
            ]
        ),
        inputs=[4, 5],
        expected_output=[27, 31, 28],
        steps=74,
    ),
    GridTraceTask(
        id="ft02_switch_torus",
        title="Toroidal Wrap-Around and 2D Branch Switches",
        description=(
            "Trace a 10x22 toroidal grid combining vertical (`|`) and horizontal (`_`) "
            "conditional switches, BOTH horizontal and vertical edge wrap-around, 3-item "
            "stack rotation (`r`), `#` trampoline vaults over crossing operators, and "
            "registers `A`, `B`, `C`."
        ),
        grid="\n".join(
            [
                "IAIBICab-2%|.......a..",
                "...../.c+.#a.ad.O@.b..",
                ".....*.....\\2*+B...c..",
                ".....b.........v...r..",
                "...........>c+O@...-..",
                ".....\\.-cO:n#+an.+./..",
                ".A.O.:.-.b.\\.../.g.b.c",
                "./d.b.aB.-.+#ca_bO@...",
                ".c.........a..........",
                ".\\+:.O.b*.#c.a.%.C.\\..",
            ]
        ),
        inputs=[7, 4, 9],
        expected_output=[12, 13, 18, 4],
        steps=101,
    ),
    GridTraceTask(
        id="ft03_mirror_loop_counter",
        title="Alternating-Branch 2D Mirror Loop",
        description=(
            "Trace an 11x24 looping 2D circuit that executes three iterations steered by `|` "
            "and `_`, alternating between a horizontal toroidal wrap-around even branch and "
            "a West-bound odd branch with dual `#` trampolines vaulting over live vertical "
            "track instructions before emitting final register aggregates."
        ),
        grid="\n".join(
            [
                "IAIB2C...\\..............",
                "............../.a2%.\\...",
                "../.>a1-A>.a..|.........",
                "+a.+.Bc1+C\\...../*2b_bc.",
                "..........b...b.c.......",
                "..........O...c.-.......",
                "....\\C+2cOc#B:+#/.......",
                "..........1...O.........",
                "..\\.....C+/...b.........",
                "..............c.........",
                "...........@O*/.........",
            ]
        ),
        inputs=[3, 5],
        expected_output=[8, 14, 22, 30, 176],
        steps=162,
    ),
    GridTraceTask(
        id="ft04_tape_crossroads",
        title="Two-Phase Tape Crossroads",
        description=(
            "Trace a 12x26 two-phase tape circuit: Phase 1 ingests the input stream through "
            "a parity switch (`_`) and stores transformed entries on tape (`M`) while `#` "
            "trampolines bridge Phase 2's initialization spine; Phase 2 loops across the "
            "tape reading symmetric pairs (`tape[B]` and `tape[A-1-B]`) and folding state "
            "into register `C`."
        ),
        grid="\n".join(
            [
                "0Av......./I:2%..\\........",
                "./>.....N.|...............",
                "............/-a*2_a+..\\...",
                "..\\A+1aM~a0#/.............",
                "..........B...............",
                ".\\........1#.A+1aM~a../...",
                "..........C....../bma1-b\\.",
                "......./..>.bal..|......-.",
                ".................c......m.",
                ".................\\O@....c.",
                "........................*.",
                ".......\\B+1b.C+1%3.O.:+./.",
            ]
        ),
        inputs=[5, 2],
        expected_output=[13, 23, 3],
        steps=203,
    ),
    GridTraceTask(
        id="ft05_bidirectional_corridor",
        title="Optical Bidirectional Corridor and Tape Fold",
        description=(
            "Trace a 14x28 2D circuit built around a shared bidirectional optical coupler "
            "`/\\#.2*3+.#/\\` on Row 6: each input traverses the exact same `2*3+` cells "
            "moving EAST (computing `2*x + 3`, storing to tape) and then traverses those "
            "same cells in REVERSE moving WEST (computing `3*(v + C)` and pushing `2` for "
            "floor division), with `#` trampolines acting as one-way bypass gates and "
            "vaulting over live epilogue instructions."
        ),
        grid="\n".join(
            [
                "0B1Cv.../........A.:.I.\\....",
                "./..>...............N..|....",
                "................./.....0#.\\.",
                ".B..........................",
                ".......................m....",
                ".+.....................1....",
                "......./\\#.2*3+.#/\\.........",
                ".1.....d..........:....m....",
                ".b.....:..........b....*....",
                ".......O..........~....c....",
                ".......a..........M.........",
                ".\\.C%5+/..........\\c..#+../.",
                ".......................b....",
                ".................@.O.+./....",
            ]
        ),
        inputs=[4, 5],
        expected_output=[18, 22, 147],
        steps=271,
    ),
    GridTraceTask(
        id="ft06_toroidal_gauntlet",
        title="Multi-Loop Intersecting Toroidal Tape Gauntlet",
        description=(
            "Trace a 16x32 multi-loop 2D gauntlet combining two intersecting loops, tape "
            "read/write (`M`, `m`), registers `A`/`B`/`C` (including negative Python modulo), "
            "dual `_` and `|` switches taking all four branch arms, five live `#` trampoline "
            "vaults over vertical spine operators, horizontal toroidal wrap-around inside "
            "Loop 2, and a final vertical toroidal wrap-around from Row 15 to Row 0."
        ),
        grid="\n".join(
            [
                "0A1B3Cv......./I:2%...\\.......b.",
                "../.>.>....N..|...............c.",
                "................/-b*2._c+...\\.+.",
                "....\\A+1aM~aB:0#/.............O.",
                "..\\...........C#A+1aM~aB:+b./.@.",
                "..............b.................",
                "..............7.................",
                "..............%.................",
                "..............B...../cm:bg..\\...",
                "......./......>.cal.|...........",
                "c+\\............/*2-b0#......_b.+",
                ".........../.+c/....m...........",
                "..\\........>:Oc~Mc1#1+C.\\.......",
                "....................m...........",
                ".......\\............+#../.......",
                "....................\\.b+O.....\\.",
            ]
        ),
        inputs=[8, 3],
        expected_output=[22, -4, 19, 3],
        steps=304,
    ),
]


def get_synth_task(task_id: str) -> GridSynthTask:
    """Return a GridSynthTask by its unique ID."""
    for task in SYNTH_TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown synthesis task id: {task_id!r}")


def get_trace_task(task_id: str) -> GridTraceTask:
    """Return a GridTraceTask by its unique ID."""
    for task in TRACE_TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown trace task id: {task_id!r}")


def verify_all(max_steps: int = pg.DEFAULT_MAX_STEPS) -> dict[str, dict[str, Any]]:
    """Verify all 6 synthesis reference solutions and all 6 trace tasks."""
    report: dict[str, dict[str, Any]] = {}
    for stask in SYNTH_TASKS:
        res = pg.evaluate_tests(
            stask.reference_solution,
            stask.all_tests,
            max_steps=max_steps,
        )
        report[stask.id] = res
    for ttask in TRACE_TASKS:
        actual, stats = pg.run_grid_with_stats(
            ttask.grid,
            list(ttask.inputs),
            max_steps=max_steps,
        )
        matched = pg.strict_equal(actual, list(ttask.expected_output))
        steps_matched = stats["steps"] == ttask.steps
        report[ttask.id] = {
            "passed": matched and steps_matched,
            "expected": list(ttask.expected_output),
            "actual": actual,
            "expected_steps": ttask.steps,
            "actual_steps": stats["steps"],
        }
    return report


__all__ = [
    "CANDIDATE_ID",
    "LANGUAGE_NAME",
    "POTETOGRID_SPEC",
    "LANGUAGE_SPEC",
    "GridSynthTask",
    "GridTraceTask",
    "SYNTH_TASKS",
    "REFERENCE_SOLUTIONS",
    "TRACE_TASKS",
    "get_synth_task",
    "get_trace_task",
    "verify_all",
]
