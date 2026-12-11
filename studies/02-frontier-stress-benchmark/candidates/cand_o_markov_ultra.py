"""Candidate O: PotetoMarkov-Ultra specification and 6 ultra-hard benchmark tasks.

Reuses the exact verified PotetoMarkov language engine (`languages/potetomarkov.py`),
specification (`POTETOMARKOV_SPEC`), and `Task` dataclass from Candidate H, escalating
to 6 multi-phase Markov Normal Algorithm tasks designed to push frontier models past
their reasoning wall: lexicographical sorting of words over {a,b,c}, binary run-length
encoding, arbitrary-stack binary RPN evaluation (+, -, *), parenthesized binary infix
evaluation with operator precedence (* > +), numerical sorting + deduplication + binary
unique-count prefixing, and subtractive Roman numeral (1..99) to binary conversion.
"""

from __future__ import annotations

from typing import Any

from candidates.cand_h_markov import LANGUAGE_SPEC, POTETOMARKOV_SPEC, Task
from languages import potetomarkov as pm

CANDIDATE_ID = "cand_o_markov_ultra"
LANGUAGE_NAME = "PotetoMarkov"

TASKS: list[Task] = [
    Task(
        id="u01_sort_words_lex",
        title="Lexicographical Sort of Pipe-Separated Words over {a, b, c}",
        params=("s",),
        description=(
            "Given a string of 1 to 5 non-empty lowercase words over `{'a', 'b', 'c'}` "
            "(each of length 1 to 5) separated by `'|'` (for example `\"cab|ab|ca|a|ba\"`), "
            "output the words sorted in standard lexicographical (dictionary) order "
            "(`\"a\" < \"ab\" < \"aba\" < \"b\" < \"ba\" < \"ca\" < \"cab\"`), separated "
            "by `'|'` and preserving duplicates (for example `\"ba|a|ba\"` -> `\"a|ba|ba\"`)."
        ),
        public_tests=(
            (("cab|ab|ca|a|ba",), "a|ab|ba|ca|cab"),
            (("ba|a|ba",), "a|ba|ba"),
        ),
        hidden_tests=(
            (("cba",), "cba"),
            (("aba|ab|a|aa|aaa",), "a|aa|aaa|ab|aba"),
            (("ccccc|ccccb|cccca|cccc|ccc",), "ccc|cccc|cccca|ccccb|ccccc"),
            (("bc|bb|b|bc|ba",), "b|ba|bb|bc|bc"),
            (("cbabc|acbac|cabca|ababa|baabc",), "ababa|acbac|baabc|cabca|cbabc"),
        ),
        reference_solution="""\
// Phase 4 (highest priority): Z sweeps right restoring checked ':' -> '|' and halts
Za -> aZ
Zb -> bZ
Zc -> cZ
Z: -> |Z
Z ->. EPS

// Phase 3c (post-swap cleanup): K restores right block u,v,w->a,b,c; O restores x,y,z->a,b,c and resets :->|
Ku -> aK
Kv -> bK
Kw -> cK
K -> O
aO -> Oa
bO -> Ob
cO -> Oc
|O -> O|
:O -> O|
xO -> Oa
yO -> Ob
zO -> Oc
O -> EPS

// Phase 3a (prepare swap): S encodes remaining W2 to x,y,z; H deletes '@'; J encodes remaining W1 to u,v,w
Sa -> xS
Sb -> yS
Sc -> zS
S -> H
xH -> Hx
yH -> Hy
zH -> Hz
@H -> J
aJ -> Ju
bJ -> Jv
cJ -> Jw
J -> EPS

// Phase 3b (bubble swap): bubble W2 {x,y,z} left past W1 {u,v,w}, then insert '|'
ux -> xu
uy -> yu
uz -> zu
vx -> xv
vy -> yv
vz -> zv
wx -> xw
wy -> yw
wz -> zw
xu -> x|Ku
xv -> x|Kv
xw -> x|Kw
yu -> y|Ku
yv -> y|Kv
yw -> y|Kw
zu -> z|Ku
zv -> z|Kv
zw -> z|Kw

// Phase 2 (in-order cleanup): L crosses x,y,z; N restores W2 & marks ':'; V restores W1 u,v,w->a,b,c
aV -> Va
bV -> Vb
cV -> Vc
uV -> Va
vV -> Vb
wV -> Vc
V -> EPS
xN -> Na
yN -> Nb
zN -> Nc
@N -> V:
Lx -> xL
Ly -> yL
Lz -> zL
L -> N

// Phase 1 (lexicographical character-by-character comparison across '@')
xQ -> Qx
yQ -> Qy
zQ -> Qz
@Q -> Q@
aQ -> Qa
bQ -> Qb
cQ -> Qc
Q -> P

Ex -> xE
Ey -> yE
Ez -> zE
Ea -> xQ
Eb -> yN
Ec -> zN
E -> S

Fx -> xF
Fy -> yF
Fz -> zF
Fa -> xS
Fb -> yQ
Fc -> zN
F -> S

Gx -> xG
Gy -> yG
Gz -> zG
Ga -> xS
Gb -> yS
Gc -> zQ
G -> S

Aa -> aA
Ab -> bA
Ac -> cA
A@ -> @E

Ba -> aB
Bb -> bB
Bc -> cB
B@ -> @F

Ca -> aC
Cb -> bC
Cc -> cC
C@ -> @G

aP -> Pa
bP -> Pb
cP -> Pc
Pa -> uA
Pb -> vB
Pc -> wC
P@ -> @L

// Phase 0: pick leftmost unchecked '|' to compare
| -> P@

// All separators checked -> launch finalizer Z
EPS -> Z""",
    ),
    Task(
        id="u02_rle_binary_encode",
        title="Run-Length Encoding with Binary Counts",
        params=("s",),
        description=(
            "Given a non-empty string `s` over `{'a', 'b'}` of length 1 to 14 (for example "
            "`\"aaabbbba\"`), output its run-length encoding where each maximal contiguous "
            "run of character `c` of length `k` is formatted as `<c><binary(k)>` using "
            "canonical unsigned binary without leading zeros (for example `\"aaabbbba\"` -> "
            "`\"a11b100a1\"`, `\"aaaaaaa\"` -> `\"a111\"`, `\"ab\"` -> `\"a1b1\"`)."
        ),
        public_tests=(
            (("aaabbbba",), "a11b100a1"),
            (("aaaaaaa",), "a111"),
        ),
        hidden_tests=(
            (("ab",), "a1b1"),
            (("b",), "b1"),
            (("bbbbbbbbbbbbbb",), "b1110"),
            (("aabbbaaaabbbbb",), "a10b11a100b101"),
            (("abababaaabbbba",), "a1b1a1b1a1b1a11b100a1"),
        ),
        reference_solution="""\
// Phase 3 (highest priority): Z sweeps left restoring A->a, B->b and halts
0Z -> Z0
1Z -> Z1
AZ -> Za
BZ -> Zb
Z ->. EPS

// Phase 2: in-place binary incrementer '+' on the active run's count
0+ -> 1
1+ -> +0
A+ -> A1
B+ -> B1

// Phase 1: consume active run of 'a' (@) or 'b' (#)
@a -> +@
@ -> S
#b -> +#
# -> S

// Phase 0: start next run with count 1 or trigger finalizer Z
Sa -> A1@
Sb -> B1#
S -> Z

// Initialize scanner S at index 0
EPS -> S""",
    ),
    Task(
        id="u03_binary_rpn_eval",
        title="Binary Reverse Polish Notation (RPN) Evaluator",
        params=("s",),
        description=(
            "Given a `'|'`-separated Reverse Polish Notation (RPN) arithmetic expression "
            "consisting of canonical unsigned binary integers over `{'0', '1'}` (up to 4 "
            "bits per input literal) and binary operators `'+'`, `'-'` (guaranteed "
            "non-negative intermediate results `a >= b`), and `'*'` (for example "
            "`\"101|11|+|10|*\"` -> `\"10000\"`, `\"1010|11|-|10|*\"` -> `\"1110\"`, "
            "`\"11|10|101|*|+\"` -> `\"1101\"`), output the final result as a canonical "
            "unsigned binary integer with no leading zeros (except `\"0\"`)."
        ),
        public_tests=(
            (("101|11|+|10|*",), "10000"),
            (("1010|11|-|10|*",), "1110"),
        ),
        hidden_tests=(
            (("11|10|101|*|+",), "1101"),
            (("1011",), "1011"),
            (("1101|1101|-|1010|*",), "0"),
            (("1000|111|-|1111|101|-|*",), "1010"),
            (("111|101|11|10|*|+|*|1101|-",), "1000000"),
        ),
        reference_solution="""\
// Phase 5 (highest): strip leading zeros and unwrap [result] -> result S
!00 -> !0
!01 -> !1
! -> >
>0 -> 0>
>1 -> 1>
>] -> S
0} -> }0
1} -> }1
[} -> !

// Phase 4: MUL finalizer Z erases shifted A, then launches '}'
0Z -> Z
1Z -> Z
|Z -> }

// Phase 3c: MUL add-finish ':' restores ACC low bits (d->0, e->1) and propagates carry C
d: -> :0
e: -> :1
0C: -> 1
1C: -> C:0
[C: -> [1
[c: -> [
c: -> EPS

// Phase 3b: MUL rewind 'w' and A-restorer/doubler 'T'
0w -> w0
1w -> w1
|w -> :|
Tu -> 0T
Tv -> 1T
T# -> w0*

// Phase 3a: ADD finish '~' and SUB finish '@'
d~ -> ~0
e~ -> ~1
0C~ -> }1
1C~ -> C~0
[C~ -> !1
[c~ -> !
c~ -> }

d@ -> @0
e@ -> @1
1B@ -> }0
0B@ -> B@1
b@ -> }

// Phase 2a: ADD/MUL bit transport (P=0, Q=1) and full/half adder (c=0, C=1)
0P -> P0
1P -> P1
|P -> P|
dP -> Pd
eP -> Pe
0Q -> Q0
1Q -> Q1
|Q -> Q|
dQ -> Qd
eQ -> Qe
0cP -> cd
1cP -> ce
0cQ -> ce
1cQ -> Cd
0CP -> ce
1CP -> Cd
0CQ -> Cd
1CQ -> Ce
[cP -> [cd
[cQ -> [ce
[CP -> [ce
[CQ -> [Cd

// Phase 2b: SUB bit transport (p=0, q=1) and full subtractor (b=0, B=1)
0p -> p0
1p -> p1
|p -> p|
dp -> pd
ep -> pe
0q -> q0
1q -> q1
|q -> q|
dq -> qd
eq -> qe
0bp -> bd
1bp -> be
0bq -> Be
1bq -> bd
0Bp -> Be
1Bp -> bd
0Bq -> Bd
1Bq -> Be

// Phase 1c: MUL peel A bits (E) and add-step setup (L, R)
0E -> PEu
1E -> QEv
|E -> |T
0L -> L0
1L -> L1
|L -> c|R
R0 -> 0R
R1 -> 1R
R# -> E#

// Phase 1b: MUL shift/add commands (U, W) and B-peeler (&)
0U -> U0
1U -> U1
*U -> L#
0W -> W0
1W -> W1
*W -> 0*
0& -> W&
1& -> U&
*& -> Z

// Phase 1a: ADD B-peeler ($) and SUB B-peeler (%)
0$ -> P$
1$ -> Q$
|$ -> ~
0% -> p%
1% -> q%
|% -> @

// Op setup walkers: isolate the two operands immediately left of S|op inside [ ... ]
0{ -> {0
1{ -> {1
{ -> [
0a -> a0
1a -> a1
|a -> {c|
0s -> s0
1s -> s1
|s -> {b|
0M -> M0
1M -> M1
M -> [0|
0m -> m0
1m -> m1
|m -> M*

// Phase 0: left-to-right RPN scanner S stops at the leftmost operator
S0 -> 0S
S1 -> 1S
S|0 -> |0S
S|1 -> |1S
S|+ -> a$]
S|- -> s%]
S|* -> m&]
S ->. EPS

// Initialize scanner S at index 0
EPS -> S""",
    ),
    Task(
        id="u04_binary_infix_eval",
        title="Parenthesized Binary Infix Arithmetic Evaluator",
        params=("s",),
        description=(
            "Given a valid parenthesized binary arithmetic expression over canonical "
            "unsigned binary integers (`'0'`/`'1'`), `'+'`, `'*'`, `'('`, and `')'`, where "
            "`'*'` has higher precedence than `'+'`, parentheses may nest arbitrarily, and "
            "the final output is at most 7 bits (for example `\"(101+11)*10+1\"` -> "
            "`\"10001\"`, `\"11+10*101\"` -> `\"1101\"`, `\"((10+1)*(11+1))*10\"` -> "
            "`\"11000\"`), output the exact result in canonical unsigned binary."
        ),
        public_tests=(
            (("(101+11)*10+1",), "10001"),
            (("11+10*101",), "1101"),
        ),
        hidden_tests=(
            (("((10+1)*(11+1))*10",), "11000"),
            (("(((101)))",), "101"),
            (("0*1101+(101+11)*0+0",), "0"),
            (("10*11*10+1*11+10*10*10",), "10111"),
            (("((1+10*11)+(11+10)*(1+10))*11+10",), "1000100"),
        ),
        reference_solution="""\
// Init right-walker I: wrap full expression as ^(expr)
I0 -> 0I
I1 -> 1I
I+ -> +I
I* -> *I
I( -> (I
I) -> )I
I -> )

// Phase 5: strip leading zeros and unwrap [result] -> M (for MUL ']') or A (for ADD ';')
!00 -> !0
!01 -> !1
! -> >
>0 -> 0>
>1 -> 1>
>] -> M
>; -> A
0_ -> _0
1_ -> _1
[_ -> !

// Phase 4: MUL finalizer Z erases shifted A, then launches '_'
0Z -> Z
1Z -> Z
|Z -> _

// Phase 3c: MUL add-finish ':' restores ACC low bits and propagates carry C
d: -> :0
e: -> :1
0C: -> 1
1C: -> C:0
[C: -> [1
[c: -> [
c: -> EPS

// Phase 3b: MUL rewind 'w' and A-restorer/doubler 'T'
0w -> w0
1w -> w1
|w -> :|
Tu -> 0T
Tv -> 1T
T# -> w0*

// Phase 3a: ADD finish '~'
d~ -> ~0
e~ -> ~1
0C~ -> _1
1C~ -> C~0
[C~ -> !1
[c~ -> !
c~ -> _

// Phase 2: ADD/MUL bit transport (P=0, Q=1) and full/half adder (c=0, C=1)
0P -> P0
1P -> P1
|P -> P|
dP -> Pd
eP -> Pe
0Q -> Q0
1Q -> Q1
|Q -> Q|
dQ -> Qd
eQ -> Qe
0cP -> cd
1cP -> ce
0cQ -> ce
1cQ -> Cd
0CP -> ce
1CP -> Cd
0CQ -> Cd
1CQ -> Ce
[cP -> [cd
[cQ -> [ce
[CP -> [ce
[CQ -> [Cd

// Phase 1c: MUL peel A bits (E) and add-step setup (L, R)
0E -> PEu
1E -> QEv
|E -> |T
0L -> L0
1L -> L1
|L -> c|R
R0 -> 0R
R1 -> 1R
R# -> E#

// Phase 1b: MUL shift/add commands (U, W) and B-peeler (&)
0U -> U0
1U -> U1
*U -> L#
0W -> W0
1W -> W1
*W -> 0*
0& -> W&
1& -> U&
*& -> Z

// Phase 1a: ADD B-peeler ($)
0$ -> P$
1$ -> Q$
|$ -> ~

// Op isolators inside active innermost paren frame { ... }
// MUL isolator: A Xr B -> [0|A*B&]
r0 -> 0r
r1 -> 1r
r -> j&]
0j -> j0
1j -> j1
Xj -> l*
0l -> l0
1l -> l1
l -> [0|

// ADD isolator: A Yf B -> [Ac|B$;
f0 -> 0f
f1 -> 1f
f -> g$;
0g -> g0
1g -> g1
Yg -> hc|
0h -> h0
1h -> h1
h -> [

// Unwrap {result} once Pass 2 (A) hits '}'
0k -> k0
1k -> k1
{k -> EPS

// Pass 2: Addition scanner A inside { ... }
A0 -> 0A
A1 -> 1A
A+ -> Yf
A} -> k

// Rewind 'y' from '}' back to '{' to start Pass 2 (A)
0y -> y0
1y -> y1
+y -> y+
{y -> {A

// Pass 1: Multiplication scanner M inside { ... }
M0 -> 0M
M1 -> 1M
M+ -> +M
M* -> Xr
M} -> y}

// Match leftmost ')' with its inner '(' -> activate {M ... }
0< -> <0
1< -> <1
+< -> <+
*< -> <*
(< -> {M
) -> <}

// No ')' remains -> remove start sentinel '^' and halt
^ ->. EPS

// Initialize wrapping sentinel ^(I
EPS -> ^(I""",
    ),
    Task(
        id="u05_dedup_sort_binary_count",
        title="Sort, Deduplicate, and Binary-Count Pipe-Separated Binary Numbers",
        params=("s",),
        description=(
            "Given a string of 1 to 6 non-empty canonical unsigned binary numbers over "
            "`{'0', '1'}` (up to 5 bits each) separated by `'|'` (for example "
            "`\"101|11|101|0|11\"`), sort them in ascending numerical order, remove all "
            "duplicate values, and prepend `<binary_count>#` where `<binary_count>` is "
            "the canonical binary count of unique elements (for example "
            "`\"101|11|101|0|11\"` -> `\"11#0|11|101\"`, `\"10|10\"` -> `\"1#10\"`)."
        ),
        public_tests=(
            (("101|11|101|0|11",), "11#0|11|101"),
            (("10|10",), "1#10"),
        ),
        hidden_tests=(
            (("10101",), "1#10101"),
            (("0|0|0|0|0|0",), "1#0"),
            (("11111|10000|1111|1000|111|0",), "110#0|111|1000|1111|10000|11111"),
            (("11001|10110|11001|10111|10110|111",), "100#111|10110|10111|11001"),
            (("1|10|1|10|1|10",), "10#1|10"),
        ),
        reference_solution="""\
// Phase 5 (highest): binary counter increment (@ / +) and finalizer Z restoring ':' -> '|'
0@ -> 1
1@ -> @0
@ -> 1
0+ -> +0
1+ -> +1
|+ -> +|
#+ -> @#
Z0 -> 0Z
Z1 -> 1Z
Z: -> +|Z
Z ->. EPS

// Phase 3a (prepare swap): W returns to sep, H converts remaining 0/1 of left block to u/v
0H -> Hu
1H -> Hv
H -> EPS
xW -> Wx
yW -> Wy
=W -> H
<W -> H
>W -> H

// Phase 3c (post-swap cleanup): K restores right block u/v->0/1; O restores x/y->0/1 and resets :->|
Ku -> 0K
Kv -> 1K
K -> O
0O -> O0
1O -> O1
|O -> O|
:O -> O|
xO -> O0
yO -> O1
O -> EPS

// Phase 3b (bubble swap): bubble right block {x,y} left past left block {u,v}, then insert '|'
ux -> xu
uy -> yu
vx -> xv
vy -> yv
xu -> x|Ku
xv -> x|Kv
yu -> y|Ku
yv -> y|Kv

// Phase 2b (dedup): erase duplicate right block {x,y} and '=', then restore left block via V
xI -> I
yI -> I
=I -> V

// Phase 2a (in-order cleanup): restore right block x/y->0/1, mark checked ':', restore left block u/v->0/1
uV -> V0
vV -> V1
V -> EPS
xN -> N0
yN -> N1
=N -> V:
<N -> V:
>N -> V:
Rx -> xR
Ry -> yR
R -> N

// Phase 1c (left block exhausted on '='): J checks if right block has extra bits (A < B) or exact match (A == B)
Jx -> xJ
Jy -> yJ
J0 -> N0
J1 -> N1
J -> I

// Phase 1b (left block exhausted on '>'): T checks whether right block still has unmatched bits
Tx -> xT
Ty -> yT
T0 -> N0
T1 -> N1
T -> W

// Phase 1a (shortlex comparison of canonical binary blocks across '=', '<', '>')
xL -> Lx
yL -> Ly
=L -> <Q
xG -> Gx
yG -> Gy
=G -> >Q
xQ -> Qx
yQ -> Qy
=Q -> Q=
<Q -> Q<
>Q -> Q>
0Q -> Q0
1Q -> Q1
Q -> P

Mx -> xM
My -> yM
M0 -> xQ
M1 -> yQ
M -> W

Ex -> xE
Ey -> yE
E0 -> xQ
E1 -> yL
E -> W

Fx -> xF
Fy -> yF
F0 -> xG
F1 -> yQ
F -> W

C0 -> 0C
C1 -> 1C
C< -> <M
C> -> >M
C= -> =E

D0 -> 0D
D1 -> 1D
D< -> <M
D> -> >M
D= -> =F

0P -> P0
1P -> P1
P0 -> uC
P1 -> vD
P= -> =J
P< -> <R
P> -> >T

// Phase 0: pick leftmost unchecked '|' to compare
| -> P=

// All blocks sorted and deduplicated -> prepend count=1 '#' and sweep Z
EPS -> 1#Z""",
    ),
    Task(
        id="u06_roman_to_binary",
        title="Subtractive Roman Numeral (1..99) to Binary",
        params=("s",),
        description=(
            "Given a valid standard Roman numeral representing an integer `1 <= N <= 99` "
            "using symbols `'I'`, `'V'`, `'X'`, `'L'`, `'C'` including all standard "
            "subtractive pairs (`IV=4`, `IX=9`, `XL=40`, `XC=90`; for example `\"XIV\"` -> "
            "`\"1110\"`, `\"XLII\"` -> `\"101010\"`, `\"XCIX\"` -> `\"1100011\"`, `\"I\"` -> "
            "`\"1\"`, `\"LXXXVIII\"` -> `\"1011000\"`), output its exact canonical unsigned "
            "binary representation."
        ),
        public_tests=(
            (("XIV",), "1110"),
            (("XLII",), "101010"),
        ),
        hidden_tests=(
            (("I",), "1"),
            (("XCIX",), "1100011"),
            (("LXXXVIII",), "1011000"),
            (("XLIX",), "110001"),
            (("XCIV",), "1011110"),
        ),
        reference_solution="""\
// Phase 1: parse subtractive pairs first and map all Roman symbols to lowercase additive units
XC -> lxxxx
XL -> xxxx
IX -> viiii
IV -> iiii
L -> l
X -> x
V -> v
I -> i

// Phase 2: expand lowercase additive units to unary 'i's
l -> xxxxx
x -> vv
v -> iiiii

// Phase 3: increment binary counter in place for each leftmost 'i'
0+ -> 1
1+ -> +0
+ -> 1
i -> +""",
    ),
]

REFERENCE_SOLUTIONS: dict[str, str] = {t.id: t.reference_solution for t in TASKS}


def get_task(task_id: str) -> Task:
    """Return a PotetoMarkov-Ultra Task by its unique ID."""
    for task in TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown PotetoMarkov-Ultra task id: {task_id!r}")


def verify_all(max_steps: int = 100_000, max_len: int = 4_000) -> dict[str, dict[str, Any]]:
    """Run every PotetoMarkov-Ultra reference solution against all its tests and collect stats."""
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
