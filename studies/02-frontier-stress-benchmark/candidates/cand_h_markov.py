"""Candidate H: PotetoMarkov specification and 6 verified benchmark tasks.

Pure ordered priority string-rewriting (Markov Normal Algorithms): zero
variables, zero loops, zero arithmetic, zero functions — only `<LHS> -> <RHS>`
and halting `<LHS> ->. <RHS>` substitution rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from languages import potetomarkov as pm

CANDIDATE_ID = "cand_h_markov"
LANGUAGE_NAME = "PotetoMarkov"

POTETOMARKOV_SPEC: str = """# PotetoMarkov Language Specification (Markov Normal Algorithms)

PotetoMarkov is a pure **Markov Normal Algorithm** string-rewriting language:
- **NO variables, NO loops, NO arithmetic, NO functions, NO data structures.**
- Computation operates on a single working string `s` (initially the input string)
  using a top-to-bottom priority-ordered list of substring substitution rules.

## Syntax
- **Comments**: Full-line comments start with `//` (after optional leading whitespace).
  Blank lines are ignored. Inline comments are NOT allowed.
- **Rules**: Every non-blank, non-comment line is ONE rewrite rule:
  - Regular rule: `<LHS> -> <RHS>`
  - Halting rule: `<LHS> ->. <RHS>`
- Separate `<LHS>`, the arrow (`->` or `->.`), and `<RHS>` with whitespace.
- **No spaces inside `<LHS>` or `<RHS>`**: only visible ASCII characters (`!` through `~`,
  codepoints 33–126) are allowed. Auxiliary marker symbols such as `#`, `$`, `@`, `^`,
  `*`, `!`, `~`, `:`, `A`–`Z`, etc. are all freely available (avoid symbols used in the
  task's input/output alphabet unless intended).
- **Empty string**: The exact token `EPS` represents the empty string `""`.
  - `EPS -> @` inserts `@` at index `0` (the leftmost position of any string, including `""`).
  - `@ ->. EPS` deletes the leftmost `@` and halts immediately.

## Execution Semantics
Start with `s = input_str`. Repeat (up to `max_steps = 100_000`, `max_len = 4_000`):
1. Scan rules **top-to-bottom** and find the **FIRST** rule whose `<LHS>` occurs as a
   substring of `s`.
2. If **no** rule matches, **halt** and return `s`.
3. Replace ONLY the **leftmost occurrence** of `<LHS>` in `s` with `<RHS>`.
4. If the matched rule was a halting rule (`->.`), **halt immediately** and return `s`.
5. Otherwise, restart scanning from **rule 1** (top of the program).

## Tiny Working Example
Double the number of `'1'`s in a unary string (`"111"` -> `"111111"`, `""` -> `""`):
```potetomarkov
// Phase 2 (highest priority): '#' sweeps left expanding each 'x' to '11', then halts
x# -> #11
# ->. EPS

// Phase 1: '@' sweeps right turning each '1' into 'x', then switches to '#'
@1 -> x@
@ -> #

// Phase 0 (lowest priority): inject '@' at the start of the string
EPS -> @
```
"""

LANGUAGE_SPEC = POTETOMARKOV_SPEC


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
        id="mk01_reverse_ab",
        title="Reverse String over {a, b}",
        params=("s",),
        description=(
            "Given any string `s` consisting only of characters `'a'` and `'b'` "
            "(length 0 to 14, including the empty string `\"\"`), output the exact "
            "reversed string."
        ),
        public_tests=(
            (("ababb",), "bbaba"),
            (("aaab",), "baaa"),
        ),
        hidden_tests=(
            (("",), ""),
            (("a",), "a"),
            (("b",), "b"),
            (("abbaab",), "baabba"),
            (("aababbbaababab",), "bababaabbbabaa"),
        ),
        reference_solution="""\
// Phase 2: cleanup marker '~' sweeps left restoring A->a, B->b, then halts
A~ -> ~a
B~ -> ~b
~ ->. EPS

// Phase 1: carriers X (for 'a') and Y (for 'b') bubble left past reversed A/B
AX -> XA
BX -> XB
AY -> YA
BY -> YB
X -> A
Y -> B

// Pull next unreversed char from right of '|' into a left-moving carrier
|a -> X|
|b -> Y|
| -> ~

// Phase 0: inject frontier '|' at the far left
EPS -> |""",
    ),
    Task(
        id="mk02_palindrome_ab",
        title="Palindrome Recognizer over {a, b}",
        params=("s",),
        description=(
            "Given any string `s` consisting only of characters `'a'` and `'b'` "
            "(length 0 to 15, including `\"\"`), output `\"1\"` if `s` is a palindrome "
            "and `\"0\"` otherwise."
        ),
        public_tests=(
            (("abba",), "1"),
            (("abab",), "0"),
        ),
        hidden_tests=(
            (("",), "1"),
            (("b",), "1"),
            (("aabbaa",), "1"),
            (("aaabbabaabaaa",), "0"),
            (("abbabababababba",), "1"),
        ),
        reference_solution="""\
// Failure cleanup: erase remaining characters and halt with 0
aF -> F
bF -> F
F ->. 0

// Return cursor Q sweeps left back to left edge, then becomes P
aQ -> Qa
bQ -> Qb
Q -> P

// Carrier A travels right while at least 2 characters remain to its right
Aaa -> aAa
Aab -> aAb
Aba -> bAa
Abb -> bAb
// At the rightmost character: match 'a', reject 'b', or accept single middle char
Aa -> Q
Ab -> F
A ->. 1

// Carrier B travels right while at least 2 characters remain to its right
Baa -> aBa
Bab -> aBb
Bba -> bBa
Bbb -> bBb
// At the rightmost character: match 'b', reject 'a', or accept single middle char
Bb -> Q
Ba -> F
B ->. 1

// Peel leftmost character under P (or accept empty remaining string)
Pa -> A
Pb -> B
P ->. 1

// Initialize peel cursor P at the far left
EPS -> P""",
    ),
    Task(
        id="mk03_anbncn",
        title="Context-Sensitive Language a^n b^n c^n",
        params=("s",),
        description=(
            "Given any string `s` consisting only of characters `'a'`, `'b'`, and `'c'`, "
            "output `\"1\"` if and only if `s` has the exact form `a^n b^n c^n` for some "
            "integer `n >= 0` (so `\"\"`, `\"abc\"`, `\"aabbcc\"`, `\"aaabbbccc\"` -> `\"1\"`), "
            "and output `\"0\"` otherwise."
        ),
        public_tests=(
            (("aabbcc",), "1"),
            (("aabbc",), "0"),
        ),
        hidden_tests=(
            (("",), "1"),
            (("abc",), "1"),
            (("aaabbbccc",), "1"),
            (("abcabc",), "0"),
            (("aabcc",), "0"),
        ),
        reference_solution="""\
// Failure cleanup: erase all remaining symbols and halt with 0
aF -> F
bF -> F
cF -> F
Fa -> F
Fb -> F
Fc -> F
F ->. 0

// Reject any out-of-order pair immediately (must belong to a* b* c*)
ba -> F
ca -> F
cb -> F

// Carrier X crosses remaining b's to cancel one matching c
Xb -> bX
Xc -> EPS
X -> F

// Cancel one 'a' and one 'b', spawning X to cancel one 'c'
ab -> X

// If no 'ab' remains, any leftover symbol means counts did not match
a -> F
b -> F
c -> F

// Empty string means all symbols matched cleanly (or input was empty)
EPS ->. 1""",
    ),
    Task(
        id="mk04_binary_add",
        title="Binary Addition (X+Y)",
        params=("s",),
        description=(
            "Given a string of the form `\"X+Y\"` where `X` and `Y` are non-empty "
            "unsigned binary numbers over `{'0', '1'}` without leading zeros (except `\"0\"` "
            "itself, up to 8 bits each), output their exact binary sum without leading zeros."
        ),
        public_tests=(
            (("1011+110",), "10001"),
            (("11111+1",), "100000"),
        ),
        hidden_tests=(
            (("0+0",), "0"),
            (("0+10101",), "10101"),
            (("10010+0",), "10010"),
            (("11+101101",), "110000"),
            (("11010111+10111011",), "110010010"),
        ),
        reference_solution="""\
// Init helper: walk '>' to the right end of Y and drop right-end marker '$'
>0 -> 0>
>1 -> 1>
> -> $

// Finish wave '~': convert finalized low bits (a->0, b->1) and propagate any carry C
a~ -> ~0
b~ -> ~1
0C~ ->. 1
1C~ -> C~0
C~ ->. 1
c~ ->. EPS

// Transport Y-bit carriers P (=0) and Q (=1) left to carry marker c (=0) or C (=1)
0P -> P0
1P -> P1
|P -> P|
aP -> Pa
bP -> Pb
0Q -> Q0
1Q -> Q1
|Q -> Q|
aQ -> Qa
bQ -> Qb

// Full adder: combine X bit (0/1), carry (c=0/C=1), and Y carrier (P=0/Q=1)
0cP -> ca
1cP -> cb
0cQ -> cb
1cQ -> Ca
0CP -> cb
1CP -> Ca
0CQ -> Ca
1CQ -> Cb

// Half adder when X has no more higher bits to the left of c/C
cP -> ca
cQ -> cb
CP -> cb
CQ -> Ca

// Peel rightmost remaining bit of Y, or trigger finish wave when Y is exhausted
0$ -> P$
1$ -> Q$
|$ -> ~

// Initialization: turn '+' into carry-0 marker 'c', separator '|', and right-walker '>'
+ -> c|>""",
    ),
    Task(
        id="mk05_unary_divmod",
        title="Unary Division with Remainder (A/B -> QrR)",
        params=("s",),
        description=(
            "Given a string `\"A/B\"` where `A` consists of 0 or more `'1'`s and `B` consists "
            "of 1 or more `'1'`s, compute integer division and remainder in unary and output "
            "`\"QrR\"`, where `Q` is `A // B` copies of `'1'` and `R` is `A % B` copies of `'1'`."
        ),
        public_tests=(
            (("1111111/111",), "11r1"),
            (("111111/111",), "11r"),
        ),
        hidden_tests=(
            (("/11",), "r"),
            (("11/1111",), "r11"),
            (("11111/1",), "11111r"),
            (("1111/1111",), "1r"),
            (("1111111111111/1111",), "111r1"),
        ),
        reference_solution="""\
// Phase 3: convert quotient units 'q' into '1's and halt
qK -> K1
K ->. EPS

// Phase 2b: M restores remainder 'a'->'1' to its right, then emits 'r' and launches K
aM -> M1
M -> Kr

// Phase 2a: division finished (A_rem < B); D erases divisor to its right, then switches to M
D1 -> D
Db -> D
D -> M

// Phase 1b: full copy of B matched; restore B's 'b'->'1', erase matched 'a's, emit 'q'
Rb -> 1R
R -> L
1L -> L1
/L -> L/
aL -> L
L -> q

// Phase 1a: keep tentatively matched 'a's left of A's 1s and 'b's right of B's 1s
1a -> a1
b1 -> 1b

// Match one '1' from A with one '1' from B across '/'
1/1 -> a/b

// If B has no unmatched '1's left ('/b'), commit this subtraction
/b -> /Rb

// Otherwise A ran out before B finished -> enter cleanup phase
/ -> D""",
    ),
    Task(
        id="mk06_unary_sort_blocks",
        title="Sort Pipe-Separated Unary Blocks",
        params=("s",),
        description=(
            "Given a string of 1 to 6 non-empty unary numbers over `'1'` (each of length "
            "1 to 8) separated by `'|'`, output the blocks sorted in ascending order of length, "
            "separated by `'|'` (preserving duplicates)."
        ),
        public_tests=(
            (("111|1|1111|11",), "1|11|111|1111"),
            (("11|1|11",), "1|11|11"),
        ),
        hidden_tests=(
            (("1111",), "1111"),
            (("1|11|111",), "1|11|111"),
            (("11111|1111|111|11|1",), "1|11|111|1111|11111"),
            (("111|111|111",), "111|111|111"),
            (("11111111|111|111111|1|11111111|11",), "1|11|111|111111|11111111|11111111"),
        ),
        reference_solution="""\
// Phase 4 (highest priority): Z sweeps right restoring checked ':' -> '|' and halts
Z1 -> 1Z
Z: -> |Z
Z ->. EPS

// Phase 3 (post-swap cleanup): R restores right block b->1, L restores a->1 and resets :->|
R1 -> 1R
Rb -> 1R
R -> L
1L -> L1
aL -> L1
|L -> L|
:L -> L|
L -> EPS

// Phase 2 (in-order cleanup): U restores right block b->1, V restores a->1 keeping ':'
U1 -> 1U
Ub -> 1U
U -> V
1V -> V1
aV -> V1
:V -> V:
V -> EPS

// Phase 1b (swap): move all excess left-block '1's across S to the right block
1S -> S1
S -> |R

// Phase 1a (compare adjacent blocks across '@')
1a -> a1
b1 -> 1b
1@1 -> a@b
// Left block strictly longer (m > n): swap by moving excess '1's right
1@ -> S1
// Already ordered (m <= n): mark separator checked ':' and clean up
@ -> :U

// Phase 0: pick leftmost unchecked '|' to compare
| -> @

// No unchecked '|' remains -> launch finalizer Z
EPS -> Z""",
    ),
]

REFERENCE_SOLUTIONS: dict[str, str] = {t.id: t.reference_solution for t in TASKS}


def get_task(task_id: str) -> Task:
    """Return a PotetoMarkov Task by its unique ID."""
    for task in TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown PotetoMarkov task id: {task_id!r}")


def verify_all(max_steps: int = 50_000, max_len: int = 4_000) -> dict[str, dict[str, Any]]:
    """Run every PotetoMarkov reference solution against all its tests and collect stats."""
    report: dict[str, dict[str, Any]] = {}
    for task in TASKS:
        res = pm.evaluate_tests(
            task.reference_solution,
            task.all_tests,
            max_steps=max_steps,
            max_len=max_len,
        )
        max_steps_used = 0
        max_len_seen = 0
        if res["passed"]:
            for (inp,), _exp in task.all_tests:
                _out, stats = pm.run_markov_with_stats(
                    task.reference_solution,
                    inp,
                    max_steps=max_steps,
                    max_len=max_len,
                )
                max_steps_used = max(max_steps_used, stats["steps"])
                max_len_seen = max(max_len_seen, stats["max_len_seen"])
        report[task.id] = {
            **res,
            "max_steps_used": max_steps_used,
            "max_len_seen": max_len_seen,
        }
    return report


__all__ = [
    "CANDIDATE_ID",
    "LANGUAGE_NAME",
    "POTETOMARKOV_SPEC",
    "LANGUAGE_SPEC",
    "Task",
    "TASKS",
    "REFERENCE_SOLUTIONS",
    "get_task",
    "verify_all",
]
