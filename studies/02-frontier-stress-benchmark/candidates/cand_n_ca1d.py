"""Candidate N: PotetoCA specification and 6 verified benchmark tasks.

1D Synchronous Parallel Cellular Automaton local-rule programming:
ZERO instruction pointer, ZERO variables, ZERO global memory — all cells on a
bounded 1D tape update simultaneously in lockstep via a priority-ordered
3-cell neighborhood rule table (`<L> <C> <R> -> <N>`) until reaching a fixed
point.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from languages import potetoca as ca

CANDIDATE_ID = "cand_n_ca1d"
LANGUAGE_NAME = "PotetoCA"

POTETOCA_SPEC: str = """# PotetoCA Language Specification (1D Synchronous Cellular Automaton)

PotetoCA is a purely **non-sequential, synchronous parallel 1D Cellular Automaton** language:
- **ZERO instruction pointer, ZERO variables, ZERO global memory, ZERO loops.**
- The tape has fixed length `N >= 1`, initialized to `input_str` (cells `0 .. N-1`).
- Out-of-bounds neighbors at index `-1` and index `N` are immutable **boundary walls** `'#'`.
- Every cell updates **simultaneously in lockstep** using ONLY its immediate 3-cell
  neighborhood `(L, C, R)` from the **previous** tick.

## Syntax & Reserved Symbols
- **Comments**: Full-line comments begin with `//` (after optional leading whitespace).
  Blank lines are ignored. Inline comments are NOT allowed.
- **Rules**: Every non-blank, non-comment line must have exact 5-token form:
  `<L> <C> <R> -> <N>`
  where `<L>`, `<C>`, `<R>`, and `<N>` are single visible ASCII characters (`!`..`~`,
  codepoints 33–126) separated by whitespace.
- **Reserved syntax symbols** (cannot be used as regular tape state characters):
  - `'#'` — immutable boundary wall (allowed in `<L>` and `<R>` only; forbidden in `<C>` and `<N>`).
  - `'*'` — single-cell wildcard (allowed in `<L>`, `<C>`, `<R>`; matches **ANY** single character
    including `'#'`; forbidden in `<N>`).
  - `'='` — keep-self output token (allowed in `<N>` only; means "keep the current center state `C`",
    useful for high-priority pass-through/guard rules).
- **Auxiliary states**: Any visible ASCII character other than `'#'`, `'*'`, `'='` may be used as a
  cell state (e.g., `A`–`Z`, `a`–`z`, `0`–`9`, `.`, etc.).
- **Limits**: At most **48** distinct state characters (excluding `'#'`, `'*'`, `'='`), at most
  **400** rules, and at most **500** ticks (`max_steps = 500`).

## Synchronous Parallel Semantics
Start with `old_tape = list(input_str)`. For tick `t = 1 .. max_steps`:
1. Compute `new_tape` for **ALL** cells `i = 0 .. N-1` simultaneously (reading **ONLY** from
   `old_tape`, never from `new_tape`):
   - `L = '#' if i == 0 else old_tape[i - 1]`
   - `C = old_tape[i]`
   - `R = '#' if i == N - 1 else old_tape[i + 1]`
   - Scan rules **top-to-bottom** and apply the **FIRST** matching rule:
     `new_tape[i] = C if rule.out == '=' else rule.out`.
   - If no rule matches, `new_tape[i] = C` (default identity).
2. If `new_tape == old_tape`: **HALT (fixed point reached)** and return `"".join(new_tape)`.
3. Otherwise set `old_tape = new_tape` and continue to tick `t + 1`.

## Tiny Working Example (3 Rules)
Propagate `'1'` rightward across `'0'`s, turning `"1000"` into `"1111"` (while keeping any
leading `'0'` at the left wall `'#'` unchanged via `=`):
```potetoca
// Rule 1: priority guard — keep a leading '0' at the left wall '#' unchanged ('=' = keep C)
# 0 * -> =
// Rule 2: rightward wave — a '0' whose left neighbor is '1' becomes '1'
1 0 * -> 1
// Rule 3: explicit pass-through — keep every '1' unchanged
* 1 * -> =
```
Trace on `"1000"`: Tick 1 -> `"1100"` (only cell 1 sees `L='1'` in `"1000"`!),
Tick 2 -> `"1110"`, Tick 3 -> `"1111"`, Tick 4 -> `"1111"` (fixed point -> HALT, returns `"1111"`).
"""

LANGUAGE_SPEC = POTETOCA_SPEC


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    params: tuple[str, ...]
    description: str
    public_tests: tuple[tuple[tuple[str], str], ...]
    hidden_tests: tuple[tuple[tuple[str], str], ...]
    reference_solution: str

    @property
    def all_tests(self) -> tuple[tuple[tuple[str], str], ...]:
        return self.public_tests + self.hidden_tests


TASKS: list[Task] = [
    Task(
        id="ca01_sort_01",
        title="Sort Binary Tape (0s Left, 1s Right)",
        params=("tape",),
        description=(
            "Input alphabet: `{'0', '1'}` (length `1` to `15`). "
            "Output alphabet: `{'0', '1'}`. "
            "Reach a fixed point in which all `'0'`s are sorted to the left and all `'1'`s "
            "are sorted to the right, preserving the exact counts of `'0'` and `'1'` "
            "(e.g., `\"10110\" -> \"00111\"`)."
        ),
        public_tests=(
            (("10110",), "00111"),
            (("1100",), "0011"),
        ),
        hidden_tests=(
            (("0",), "0"),
            (("1",), "1"),
            (("000111",), "000111"),
            (("1111100000",), "0000011111"),
            (("101011001011010",), "000000011111111"),
        ),
        reference_solution="""\
// Traffic / Rule 184: every disjoint adjacent '10' pair swaps simultaneously to '01'
* 1 0 -> 0
1 0 * -> 1""",
    ),
    Task(
        id="ca02_parity_broadcast",
        title="Global Parity Broadcast ({0, 1} -> E/O)",
        params=("tape",),
        description=(
            "Input alphabet: `{'0', '1'}` (length `1` to `15`, both odd and even lengths). "
            "Output alphabet: `{'E', 'O'}`. "
            "Reach a fixed point that replaces EVERY cell on the tape with `'O'` if the total "
            "number of `'1'`s in the input is **odd**, or with `'E'` if the total number of "
            "`'1'`s in the input is **even** (e.g., `\"10110\" -> \"OOOOO\"`, `\"1010\" -> \"EEEE\"`)."
        ),
        public_tests=(
            (("10110",), "OOOOO"),
            (("1010",), "EEEE"),
        ),
        hidden_tests=(
            (("0",), "E"),
            (("1",), "O"),
            (("1111",), "EEEE"),
            (("00000000",), "EEEEEEEE"),
            (("110101101011010",), "OOOOOOOOOOOOOOO"),
        ),
        reference_solution="""\
// Phase 2: final parity ('E' = even, 'O' = odd) broadcasts right-to-left from '#'
* * E -> E
* * O -> O

// Length-1 base cases
# 0 # -> E
# 1 # -> O

// Phase 1: left-to-right running parity wave (p = even so far, q = odd so far)
// When reaching right wall '#', immediately emit final parity 'E' or 'O'
p 0 # -> E
p 1 # -> O
q 0 # -> O
q 1 # -> E

// Propagate running parity rightward across interior cells
p 0 * -> p
p 1 * -> q
q 0 * -> q
q 1 * -> p

// Seed running parity wave at left wall '#'
# 0 * -> p
# 1 * -> q""",
    ),
    Task(
        id="ca03_exact_midpoint",
        title="Exact Tape Midpoint Marking (. -> 0..0M0..0)",
        params=("tape",),
        description=(
            "Input alphabet: `{'.'}` — specifically `\".\" * N` where `N` is an **odd** integer "
            "(`1 <= N <= 19`). Output alphabet: `{'0', 'M'}`. "
            "Reach a fixed point with `'M'` at the exact center cell `(N - 1) // 2` and `'0'` "
            "at every other cell (e.g., `\".\" -> \"M\"`, `\".....\" -> \"00M00\"`, "
            "`\".........\" -> \"0000M0000\"`)."
        ),
        public_tests=(
            ((".....",), "00M00"),
            ((".........",), "0000M0000"),
        ),
        hidden_tests=(
            ((".",), "M"),
            (("...",), "0M0"),
            ((".......",), "000M000"),
            ((".............",), "000000M000000"),
            (("...................",), "000000000M000000000"),
        ),
        reference_solution="""\
// Length-1 base case: single cell between both walls is the midpoint
# . # -> M

// Symmetric collision: left-origin wave L and right-origin wave R meet on center '.'
L . R -> M

// Launch L from left wall '#' and R from right wall '#' simultaneously
# . * -> L
* . # -> R

// Advance L rightward and R leftward at speed 1, leaving '0' in their wake
L . * -> L
* . R -> R
* L * -> 0
* R * -> 0""",
    ),
    Task(
        id="ca04_majority_vote",
        title="Exact Global Majority Vote (Odd Length)",
        params=("tape",),
        description=(
            "Input alphabet: `{'0', '1'}` of **odd** length `N` (`1 <= N <= 15`). "
            "Output alphabet: `{'0', '1'}`. "
            "Reach a fixed point that replaces EVERY cell on the tape with `'1'` if there are "
            "strictly more `'1'`s than `'0'`s in the input, or with `'0'` if there are strictly "
            "more `'0'`s than `'1'`s (e.g., `\"10101\" -> \"11111\"`, `\"01001\" -> \"00000\"`, "
            "`\"0\" -> \"0\"`)."
        ),
        public_tests=(
            (("10101",), "11111"),
            (("01001",), "00000"),
        ),
        hidden_tests=(
            (("0",), "0"),
            (("1",), "1"),
            (("1111111",), "1111111"),
            (("000000001111111",), "000000000000000"),
            (("111111110000000",), "111111111111111"),
        ),
        reference_solution="""\
// Monochromatic tapes ('0'*N and '1'*N) are already valid fixed points.
// Any mixed tape triggers wake-up at 0/1 boundaries -> sorts via Rule 184 into P^a Q^b
// -> launches speed-1/speed-(1/3) midpoint collision from right wall -> reads exact median bit
// -> floods winner (w/W) -> confirms full coverage (c/C) -> sweeps safely back to '0'/'1'.

// Phase 5: safe final sweep c -> 0 and C -> 1 (entire tape is uniform c or C)
* c # -> 0
* c 0 -> 0
* C # -> 1
* C 1 -> 1

// Phase 4: confirm sweep c across w, C across W from left wall '#'
# w * -> c
c w * -> c
# W * -> C
C W * -> C

// Phase 3: winner flood w (0 wins) and W (1 wins) dominate all earlier states
* c * -> =
* C * -> =
w * * -> w
* * w -> w
W * * -> W
* * W -> W

// Phase 2: exact midpoint collision (G, P, U) -> w (median is 0), (G, Q, U) -> W (median is 1)
G P U -> w
G Q U -> W

// Fast right-to-left wave bounces immediately at left wall '#' into right-moving G
# P f -> G
# P F -> G
# Q f -> G
# Q F -> G

// Fast left-to-right wave G (leaves '.' behind)
* G * -> .
G P * -> G
G Q * -> G

// Fast right-to-left wave f (over P) and F (over Q), spawned by X at right wall
* f * -> P
* F * -> Q
* P X -> f
* Q X -> F
* P f -> f
* P F -> f
* Q f -> F
* Q F -> F

// Slow right-to-left wave S -> T -> U -> step left (speed 1/3)
* X * -> T
* S * -> T
* T * -> U
* U * -> .
* P U -> S
* Q U -> S

// Trigger X once verified sorted prefix P^a Q^b reaches right wall '#'
* Q # -> X

// Phase 1: Wake-up + simultaneous Rule-184 sort + contiguous prefix verification P^a Q^b
* Q z -> z
Q z * -> o
* o z -> z
o z * -> o

// Extend verified P ('0') prefix rightward across z
# z * -> P
P z * -> P

// Extend verified Q ('1') prefix rightward across o (only when right neighbor is o or '#')
P o o -> Q
P o # -> Q
Q o o -> Q
Q o # -> Q

// Wake up sleeping '0' -> z and '1' -> o from any 0/1 interface or awake neighbor
1 0 * -> z
* 0 1 -> z
z 0 * -> z
* 0 z -> z
o 0 * -> z
* 0 o -> z
P 0 * -> z
* 0 P -> z
Q 0 * -> z
* 0 Q -> z
0 1 * -> o
* 1 0 -> o
z 1 * -> o
* 1 z -> o
o 1 * -> o
* 1 o -> o
P 1 * -> o
* 1 P -> o
Q 1 * -> o
* 1 Q -> o""",
    ),
    Task(
        id="ca05_balanced_parens_ca",
        title="Balanced Parentheses Recognizer",
        params=("tape",),
        description=(
            "Input alphabet: `{'(', ')'}` (length `1` to `16`, both odd and even lengths). "
            "Output alphabet: `{'0', '1'}`. "
            "Reach a fixed point that replaces EVERY cell on the tape with `'1'` if the input "
            "is a properly balanced parentheses string, or with `'0'` otherwise "
            "(e.g., `\"(()())\" -> \"111111\"`, `\"())(\" -> \"0000\"`, `\"((())\" -> \"00000\"`)."
        ),
        public_tests=(
            (("(()())",), "111111"),
            (("())(",), "0000"),
        ),
        hidden_tests=(
            (("(",), "0"),
            (("()",), "11"),
            (("((())",), "00000"),
            (("((())())(()))(",), "00000000000000"),
            (("(((()))(()()))()",), "1111111111111111"),
        ),
        reference_solution="""\
// Reject flood '0' dominates everything
0 * * -> 0
* * 0 -> 0

// Accept flood '1' sweeps leftward across verified empty prefix L
* L 1 -> 1

// Instant reject: unmatched ')' at left wall or after empty prefix L; unmatched '(' at right wall
# ) * -> 0
L ) * -> 0
* ( # -> 0

// Instant accept: verified empty prefix L reaches right wall '#' (entire tape cancelled!)
* L # -> 1

// Left-wall-connected empty prefix L extends rightward across cancelled '.'
# . * -> L
L . * -> L

// Cancel all disjoint adjacent '()' pairs simultaneously into '..'
* ( ) -> .
( ) * -> .

// Slide '(' rightward across cancelled '.' without ever crossing ')'
* ( . -> .
( . * -> (""",
    ),
    Task(
        id="ca06_palindrome_ca",
        title="Palindrome Recognizer over {a, b}",
        params=("tape",),
        description=(
            "Input alphabet: `{'a', 'b'}` (length `1` to `15`, BOTH odd and even lengths). "
            "Output alphabet: `{'0', '1'}`. "
            "Reach a fixed point that replaces EVERY cell on the tape with `'1'` if the input "
            "is a palindrome, or with `'0'` otherwise (e.g., `\"a\" -> \"1\"`, "
            "`\"abba\" -> \"1111\"`, `\"ababa\" -> \"11111\"`, `\"abab\" -> \"0000\"`, "
            "`\"abbaba\" -> \"000000\"`)."
        ),
        public_tests=(
            (("abba",), "1111"),
            (("abab",), "0000"),
        ),
        hidden_tests=(
            (("a",), "1"),
            (("ababa",), "11111"),
            (("abbaba",), "000000"),
            (("ababbbaababbaba",), "000000000000000"),
            (("ababbabababbaba",), "111111111111111"),
        ),
        reference_solution="""\
// Flood final verdict ('0' = reject, '1' = accept) across entire tape
0 * * -> 0
* * 0 -> 0
1 * * -> 1
* * 1 -> 1

// Length-1 base case: single symbol between both walls is a palindrome
# a # -> 1
# b # -> 1

// Even-length final pair: peeled left char A/B directly adjacent to rightmost char at '#' or R
A a # -> 1
A a R -> 1
B b # -> 1
B b R -> 1
A b # -> 0
A b R -> 0
B a # -> 0
B a R -> 0

// Carrier arrival at right border ('#' or R): p,q carry 'a'; r,s carry 'b'
p a # -> P
q a # -> P
p a R -> P
q a R -> P
r b # -> P
s b # -> P
r b R -> P
s b R -> P
p b # -> 0
q b # -> 0
p b R -> 0
q b R -> 0
r a # -> 0
s a # -> 0
r a R -> 0
s a R -> 0

// Return pulse P at right border becomes R; single middle char between L and P accepts (odd len)
* P * -> R
L a P -> 1
L b P -> 1
* a P -> t
* b P -> u

// Return wave t (over 'a') and u (over 'b') travels left until hitting left border L -> peels next
* t * -> a
* u * -> b
L a t -> A
L a u -> A
L b t -> B
L b u -> B
* a t -> t
* a u -> t
* b t -> u
* b u -> u

// Left-peel A/B becomes left border L after handing off carrier rightward
* A * -> L
* B * -> L

// Rightward carriers: p ('a' over 'a'), q ('a' over 'b'), r ('b' over 'a'), s ('b' over 'b')
* p * -> a
* q * -> b
* r * -> a
* s * -> b
A a * -> p
A b * -> q
B a * -> r
B b * -> s
p a * -> p
q a * -> p
p b * -> q
q b * -> q
r a * -> r
s a * -> r
r b * -> s
s b * -> s

// Tick 1: peel leftmost character at left wall '#'
# a * -> A
# b * -> B""",
    ),
]

REFERENCE_SOLUTIONS: dict[str, str] = {t.id: t.reference_solution for t in TASKS}


def get_task(task_id: str) -> Task:
    """Return a PotetoCA Task by its unique ID."""
    for task in TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown PotetoCA task id: {task_id!r}")


def verify_all(max_steps: int = ca.DEFAULT_MAX_STEPS) -> dict[str, dict[str, Any]]:
    """Run every PotetoCA reference solution against all its tests and collect stats."""
    report: dict[str, dict[str, Any]] = {}
    for task in TASKS:
        res = ca.evaluate_tests(
            task.reference_solution,
            task.all_tests,
            max_steps=max_steps,
        )
        max_steps_used = 0
        max_ticks_used = 0
        num_states = 0
        num_rules = 0
        if res["passed"]:
            prog = ca.parse_ca(task.reference_solution)
            num_states = len(prog.states)
            num_rules = len(prog.rules)
            for (inp,), _exp in task.all_tests:
                _out, stats = ca.run_program_with_stats(
                    prog,
                    inp,
                    max_steps=max_steps,
                )
                max_steps_used = max(max_steps_used, stats["steps"])
                max_ticks_used = max(max_ticks_used, stats["ticks"])
        report[task.id] = {
            **res,
            "max_steps_used": max_steps_used,
            "max_ticks_used": max_ticks_used,
            "num_states": num_states,
            "num_rules": num_rules,
        }
    return report


__all__ = [
    "CANDIDATE_ID",
    "LANGUAGE_NAME",
    "POTETOCA_SPEC",
    "LANGUAGE_SPEC",
    "Task",
    "TASKS",
    "REFERENCE_SOLUTIONS",
    "get_task",
    "verify_all",
]
