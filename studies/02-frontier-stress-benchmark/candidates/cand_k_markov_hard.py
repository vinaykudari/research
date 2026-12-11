"""Candidate K: PotetoMarkov-Hard specification and 6 escalating benchmark tasks.

Reuses the exact verified PotetoMarkov language engine (`languages/potetomarkov.py`),
specification (`POTETOMARKOV_SPEC`), and `Task` dataclass from Candidate H, escalating
to 6 multi-phase Markov Normal Algorithm tasks (copy-language recognition `ww`, binary
multiplication, numerical sorting of binary blocks, binary divmod, arbitrary-depth
parenthesized unary expression evaluation with operator precedence, and binary GCD).
"""

from __future__ import annotations

from typing import Any

from candidates.cand_h_markov import LANGUAGE_SPEC, POTETOMARKOV_SPEC, Task
from languages import potetomarkov as pm

CANDIDATE_ID = "cand_k_markov_hard"
LANGUAGE_NAME = "PotetoMarkov"

TASKS: list[Task] = [
    Task(
        id="k01_copy_language_ww",
        title="Copy Language Recognizer (ww over {a, b})",
        params=("s",),
        description=(
            "Given any string `s` consisting only of characters `'a'` and `'b'` "
            "(length 0 to 14, including `\"\"`), output `\"1\"` if and only if `s` has "
            "the exact form `w + w` for some string `w` over `{'a', 'b'}` (for example "
            "`\"\"`, `\"aa\"`, `\"abab\"`, `\"abbabb\"` -> `\"1\"`; `\"a\"`, `\"ab\"`, "
            "`\"abba\"`, `\"abaab\"` -> `\"0\"`), and output `\"0\"` otherwise."
        ),
        public_tests=(
            (("abbabb",), "1"),
            (("abba",), "0"),
        ),
        hidden_tests=(
            (("",), "1"),
            (("a",), "0"),
            (("abaab",), "0"),
            (("ababbabababbab",), "1"),
            (("ababbabababbba",), "0"),
        ),
        reference_solution="""\
// Failure cleanup: erase all remaining symbols and halt with 0
aF -> F
bF -> F
AF -> F
BF -> F
xF -> F
yF -> F
MF -> F
Fa -> F
Fb -> F
FA -> F
FB -> F
Fx -> F
Fy -> F
FM -> F
F ->. 0

// Phase 2: compare left half {A,B}^k with right half {x,y}^k in order across midpoint M
CA -> AC
CB -> BC
DA -> AD
DB -> BD
CMx -> PM
CMy -> F
CM -> F
DMy -> PM
DMx -> F
DM -> F
AP -> PA
BP -> PB
PA -> C
PB -> D
PM ->. 1

// Phase 1: split into equal halves {A,B}^k and {x,y}^k via bouncing cursor (odd length -> F)
>a -> a>
>b -> b>
a> -> <x
b> -> <y
> -> F
a< -> <a
b< -> <b
< -> L
La -> A>
Lb -> B>
L -> PM

// Phase 0: inject left cursor L at start of string
EPS -> L""",
    ),
    Task(
        id="k02_binary_mul",
        title="Binary Multiplication (X*Y)",
        params=("s",),
        description=(
            "Given a string `\"X*Y\"` where `X` and `Y` are non-empty canonical unsigned "
            "binary numbers over `{'0', '1'}` without leading zeros (except `\"0\"` itself, "
            "up to 6 bits each), output their exact binary product `X * Y` in canonical "
            "binary with no leading zeros (except `\"0\"`)."
        ),
        public_tests=(
            (("1011*110",), "1000010"),
            (("1111*1111",), "11100001"),
        ),
        hidden_tests=(
            (("0*1101",), "0"),
            (("101101*0",), "0"),
            (("1*10101",), "10101"),
            (("100000*10000",), "1000000000"),
            (("111111*111111",), "111110000001"),
        ),
        reference_solution="""\
// Init right-walker I: walk to right end of Y and drop '$'
I0 -> 0I
I1 -> 1I
I* -> *I
I -> $

// Final cleanup: erase X and '|', strip leading zeros of ACC (keeping single '0'), and halt
0Z -> Z
1Z -> Z
|Z -> ^
0^ -> ^0
1^ -> ^1
^00 -> ^0
^01 -> ^1
^ ->. EPS

// Add finish: restore finalized ACC low bits (a->0, b->1) and propagate carry C
a~ -> ~0
b~ -> ~1
0C~ -> 1
1C~ -> C~0
C~ -> 1
c~ -> EPS

// Walk W left across X to '|', then launch '~'
0W -> W0
1W -> W1
|W -> ~|

// Restore X (u->0, v->1), double X (append '0*'), and launch W
Ru -> 0R
Rv -> 1R
R# -> W0*

// Transport X-bit carriers P (=0) and Q (=1) left to carry marker c (=0) / C (=1)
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

// Full and half adder on ACC + X-bit + carry
0cP -> ca
1cP -> cb
0cQ -> cb
1cQ -> Ca
0CP -> cb
1CP -> Ca
0CQ -> Ca
1CQ -> Cb
cP -> ca
cQ -> cb
CP -> cb
CQ -> Ca

// Peel rightmost unprocessed bit of X into carrier P/Q and remember as u/v
0E -> PEu
1E -> QEv
|E -> |R

// Add setup: place carry-0 'c' at '|' and X-peeler 'E' at '#'
0< -> <0
1< -> <1
|< -> c|>
>0 -> 0>
>1 -> 1>
>K -> E#

// Carry add ('A') or shift-only ('S') command left across remaining Y to '*'
0A -> A0
1A -> A1
*A -> <K
0S -> S0
1S -> S1
*S -> 0*

// Peel LSB of Y at '$', or trigger final cleanup when Y is exhausted
0$ -> S$
1$ -> A$
*$ -> Z

// Initialize ACC=0, separator '|', and right-walker I
EPS -> 0|I""",
    ),
    Task(
        id="k03_sort_binary_blocks",
        title="Sort Pipe-Separated Binary Numbers",
        params=("s",),
        description=(
            "Given a string of 1 to 5 non-empty canonical unsigned binary numbers over "
            "`{'0', '1'}` (no leading zeros except `\"0\"`, up to 5 bits each) separated "
            "by `'|'`, output the blocks sorted in ascending numerical order, separated "
            "by `'|'` (preserving duplicates)."
        ),
        public_tests=(
            (("101|11|1010|0|11",), "0|11|11|101|1010"),
            (("111|100|110|101",), "100|101|110|111"),
        ),
        hidden_tests=(
            (("10101",), "10101"),
            (("1|0|10|0",), "0|0|1|10"),
            (("11111|10000|1111|1000|111",), "111|1000|1111|10000|11111"),
            (("1010|1010|1010",), "1010|1010|1010"),
            (("11001|10110|11000|10111|111",), "111|10110|10111|11000|11001"),
        ),
        reference_solution="""\
// Phase 4 (highest priority): Z sweeps right restoring checked ':' -> '|' and halts
Z0 -> 0Z
Z1 -> 1Z
Z: -> |Z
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

// Phase 3c (post-swap cleanup): K restores right block u/v->0/1, O restores left x/y->0/1 and resets :->|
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

// Phase 2 (in-order cleanup): restore right block x/y->0/1, mark checked ':', restore left block u/v->0/1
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
P= -> =R
P< -> <R
P> -> >T

// Phase 0: pick leftmost unchecked '|' to compare
| -> P=

// All separators checked -> launch finalizer Z
EPS -> Z""",
    ),
    Task(
        id="k04_binary_divmod",
        title="Binary Division with Remainder (X/Y -> QrR)",
        params=("s",),
        description=(
            "Given a string `\"X/Y\"` where `X >= 0` (up to 6 bits) and `Y >= 1` (up to "
            "4 bits) are canonical unsigned binary numbers over `{'0', '1'}` without "
            "leading zeros (except `\"0\"`), compute integer division and remainder and "
            "output `\"QrR\"`, where `Q = X // Y` and `R = X % Y` are both formatted in "
            "canonical binary."
        ),
        public_tests=(
            (("1101/11",), "100r1"),
            (("11110/101",), "110r0"),
        ),
        hidden_tests=(
            (("0/101",), "0r0"),
            (("10/101",), "0r10"),
            (("111111/1",), "111111r0"),
            (("1010/1010",), "1r0"),
            (("111110/1011",), "101r111"),
        ),
        reference_solution="""\
// Init: encode dividend X as {i,j} leaving divisor Y in {0,1}
I0 -> iI
I1 -> jI
I/ -> /

// Finalize: erase divisor Y, walk ']' left to '^', erase '^', and halt
F0 -> F
F1 -> F
F -> ]
0] -> ]0
1] -> ]1
r] -> ]r
^] ->. EPS

// Subtractor cleanup: strip leading zeros of R (keeping single '0' if R == 0)
_00 -> _0
_01 -> _1
_ -> EPS
0! -> !0
1! -> !1
r! -> r_

// Subtractor finish: restore finalized R low bits (a->0, d->1) and propagate borrow C
a~ -> ~0
d~ -> ~1
c~ -> !
1C~ -> 0!
0C~ -> C~1

// Walk w left across Y, '/', X_rem, '|' to launch '~'
0w -> w0
1w -> w1
/w -> w/
iw -> wi
jw -> wj
|w -> ~|

// Restore Y (x->0, y->1) after subtraction, then launch w
@x -> 0@
@y -> 1@
@ -> w

// Subtractor bit transport (p=0, q=1) and full subtractor at c (borrow 0) / C (borrow 1)
0p -> p0
1p -> p1
/p -> p/
ip -> pi
jp -> pj
|p -> p|
ap -> pa
dp -> pd
0q -> q0
1q -> q1
/q -> q/
iq -> qi
jq -> qj
|q -> q|
aq -> qa
dq -> qd
0cp -> ca
1cp -> cd
0cq -> Cd
1cq -> ca
0Cp -> Cd
1Cp -> ca
0Cq -> Ca
1Cq -> Cd

// Peel LSB of Y at '$' (remember as x/y), or finish subtraction at '/$'
0$ -> p$x
1$ -> q$y
/$ -> /@

// Subtract setup: Z restores Y (x,y->0,1), restores '/', places c|, restores R, appends 1 to Q
xZ -> Z0
yZ -> Z1
=Z -> Z/
<Z -> Z/
>Z -> Z/
iZ -> Zi
jZ -> Zj
|Z -> Zc|
0Z -> Z0
1Z -> Z1
uZ -> Z0
vZ -> Z1
^0rZ -> ^1r
rZ -> 1r
S -> Z$

// No-subtract cleanup (R < Y): restore Y, '/', R, and append 0 to Q
iV -> Vi
jV -> Vj
|V -> V|
0V -> V0
1V -> V1
uV -> V0
vV -> V1
^0rV -> ^0r
rV -> 0r
xN -> N0
yN -> N1
=N -> V/
<N -> V/
>N -> V/
Wx -> xW
Wy -> yW
W -> N

// Compare R vs Y when R exhausted
Tx -> xT
Ty -> yT
T0 -> N0
T1 -> N1
T -> S
Di -> iD
Dj -> jD
D< -> <W
D= -> =T
D> -> >T

// Shortlex compare R vs Y
xL -> Lx
yL -> Ly
=L -> <K
xH -> Hx
yH -> Hy
=H -> >K
xK -> Kx
yK -> Ky
=K -> K=
<K -> K<
>K -> K>
iK -> Ki
jK -> Kj
|K -> K|
0K -> K0
1K -> K1
K -> P

Mx -> xM
My -> yM
M0 -> xK
M1 -> yK
M -> S

Ex -> xE
Ey -> yE
E0 -> xK
E1 -> yL
E -> S

Gx -> xG
Gy -> yG
G0 -> xH
G1 -> yK
G -> S

A0 -> 0A
A1 -> 1A
A| -> |A
Ai -> iA
Aj -> jA
A< -> <M
A> -> >M
A= -> =E

B0 -> 0B
B1 -> 1B
B| -> |B
Bi -> iB
Bj -> jB
B< -> <M
B> -> >M
B= -> =G

iP -> Pi
jP -> Pj
|P -> P|
0P -> P0
1P -> P1
P0 -> uA
P1 -> vB
P| -> |D

ki -> ik
kj -> jk
k/ -> P=

// Main binary long-division loop: shift next MSB of X_rem into R, or finish at '|/'
r0|i -> r0|k
r0|j -> r1|k
|i -> 0|k
|j -> 1|k
|/ -> F

// Initialize ^ Q r R | X_rem / Y
EPS -> ^0r0|I""",
    ),
    Task(
        id="k05_unary_expr_eval",
        title="Parenthesized Unary Arithmetic Evaluator",
        params=("s",),
        description=(
            "Given a valid parenthesized unary arithmetic expression over `'1'`, `'+'`, "
            "`'*'`, `'('`, and `')'`, where every operand is a non-empty unary positive "
            "integer (`1`, `11`, `111`, ...), `'*'` has higher precedence than `'+'`, "
            "parentheses may nest arbitrarily, and the final value is at most 40, output "
            "the exact result in unary (a string of `'1'`s of length equal to the "
            "expression's value)."
        ),
        public_tests=(
            (("(11+1)*(1+11)+1",), "1111111111"),
            (("1+11*111",), "1111111"),
        ),
        hidden_tests=(
            (("(((111)))",), "111"),
            (("1+11*(1+1*11)",), "1111111"),
            (("((1+1)*(11+1))*11",), "111111111111"),
            (("11*11*11+11*11+11+1",), "111111111111111"),
            (("((1+11*11)+(11+1)*(1+11))*11+1",), "11111111111111111111111111111"),
        ),
        reference_solution="""\
// In-place unary multiplication: float product 'p' left, copy right operand via '@' & restore via 'K'
bp -> pb
Xp -> pX
1p -> p1
@1 -> pb@
@ -> K
bK -> K1
XK -> X

// Finish unary multiplication: convert p->1 via W, then resume M scanner
pW -> W1
W -> M
1X -> X@
X1 -> X
X -> W

// Inside innermost paren-free subexpression [ ... ]: sum by deleting '+', then unwrap '['
1A -> A1
+A -> A
[A -> EPS

// Scan right inside [ ... ] (or top-level) evaluating '*' before '+'
M1 -> 1M
M+ -> +M
M* -> X
M] -> A
M -> EPS

// Walk '<' left from leftmost ')' to matching '(' and start M scanner
1< -> <1
+< -> <+
*< -> <*
(< -> [M

// Pick leftmost ')' (guaranteed to close an innermost parenthesized subexpression)
) -> <]

// Top-level (no parentheses remain): evaluate all '*' first, then delete all '+'
* -> X
+ -> EPS""",
    ),
    Task(
        id="k06_binary_gcd",
        title="Binary Greatest Common Divisor (gcd(X, Y))",
        params=("s",),
        description=(
            "Given a string `\"X,Y\"` where `X >= 1` and `Y >= 1` are canonical unsigned "
            "binary numbers over `{'0', '1'}` without leading zeros (up to 6 bits each), "
            "output `gcd(X, Y)` in canonical binary."
        ),
        public_tests=(
            (("1100,1000",), "100"),
            (("11011,10010",), "1001"),
        ),
        hidden_tests=(
            (("1010,1010",), "1010"),
            (("1011,111",), "1"),
            (("1,111111",), "1"),
            (("110000,100100",), "1100"),
            (("110111,100010",), "1"),
        ),
        reference_solution="""\
// Init: walk I to right end of Y and drop '$'
I0 -> 0I
I1 -> 1I
I -> $

// Done (X == Y): erase Y and '=', restore X (u,v->0,1), expand saved common factors z->0, and halt
Z0 -> 0Z
Z1 -> 1Z
Zz -> 0Z
Z ->. EPS
xF -> F
yF -> F
=F -> F
uF -> F0
vF -> F1
F -> Z

// Subtract setup (runs before '%' peels): N restores Y, turns sep into c:, restores X
xN -> N0
yN -> N1
=N -> Nc:
<N -> Nc:
>N -> Nc:
0N -> N0
1N -> N1
uN -> N0
vN -> N1
N -> EPS

// Subtractor cleanup: strip leading zeros of X (X - Y >= 1 guaranteed)
0! -> !0
1! -> !1
!0 -> !
! -> EPS

// Subtractor finish: restore finalized X low bits (a->0, d->1) and propagate borrow C
a~ -> ~0
d~ -> ~1
c~ -> !
1C~ -> 0!
0C~ -> C~1

// Walk w left across Y to ':', then launch '~'
0w -> w0
1w -> w1
:w -> ~:

// Restore Y (x,y->0,1), drop '$' before z*, and launch w
Vx -> 0V
Vy -> 1V
V -> w$

// Subtractor bit transport (p=0, q=1) and full subtractor at c (borrow 0) / C (borrow 1)
0p -> p0
1p -> p1
:p -> p:
ap -> pa
dp -> pd
0q -> q0
1q -> q1
:q -> q:
aq -> qa
dq -> qd
0cp -> ca
1cp -> cd
0cq -> Cd
1cq -> ca
0Cp -> Cd
1Cp -> ca
0Cq -> Ca
1Cq -> Cd

// Peel LSB of Y at '%' (remember as x/y), or finish subtraction at ':%'
0% -> p%x
1% -> q%y
:% -> :V

// Launch subtraction from compare result S$
S$ -> N%

// Swap cleanup: J restores new Y (u,v->0,1), O restores new X (x,y->0,1)
Ju -> 0J
Jv -> 1J
J$ -> O$
0O -> O0
1O -> O1
:O -> O:
xO -> O0
yO -> O1
O -> EPS

// Prepare swap (runs before bubble swap): U walks left across {x,y} and deletes sep
xU -> Ux
yU -> Uy
=U -> EPS
<U -> EPS
>U -> EPS

// Bubble swap {x,y} left past {u,v}, then insert ':'
ux -> xu
uy -> yu
vx -> xv
vy -> yv
xu -> x:Ju
xv -> x:Jv
yu -> y:Ju
yv -> y:Jv

// W converts remaining 0/1 of Y to x/y, then spawns U at '$'
Wx -> xW
Wy -> yW
W0 -> xW
W1 -> yW
W$ -> U$

// Compare X vs Y when X exhausted
Tx -> xT
Ty -> yT
T0 -> xW
T1 -> yW
T$ -> F
Qx -> xQ
Qy -> yQ
Q0 -> xW
Q1 -> yW
Q$ -> S$

// Shortlex compare odd X vs odd Y
xL -> Lx
yL -> Ly
=L -> <K
xH -> Hx
yH -> Hy
=H -> >K
xK -> Kx
yK -> Ky
=K -> K=
<K -> K<
>K -> K>
0K -> K0
1K -> K1
K -> P

Mx -> xM
My -> yM
M0 -> xK
M1 -> yK
M$ -> S$

Ex -> xE
Ey -> yE
E0 -> xK
E1 -> yL
E$ -> S$

Gx -> xG
Gy -> yG
G0 -> xH
G1 -> yK
G$ -> S$

A0 -> 0A
A1 -> 1A
A< -> <M
A> -> >M
A= -> =E

B0 -> 0B
B1 -> 1B
B< -> <M
B> -> >M
B= -> =G

0P -> P0
1P -> P1
P0 -> uA
P1 -> vB
P< -> <W
P= -> =T
P> -> >Q

// Stein halving: record common factor of 2 as 'z' right of '$'
r0 -> 0r
r1 -> 1r
r$ -> $z
0e -> e0
1e -> e1
0:e -> :r
1:e -> 1:

// Main Stein loop: strip trailing zeros from Y (and X), else from X, else compare odd X vs odd Y
0$ -> e$
0: -> :
: -> P=

// Initialization: replace input ',' with working separator ':' and right-walker I
, -> :I""",
    ),
]

REFERENCE_SOLUTIONS: dict[str, str] = {t.id: t.reference_solution for t in TASKS}


def get_task(task_id: str) -> Task:
    """Return a PotetoMarkov-Hard Task by its unique ID."""
    for task in TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown PotetoMarkov-Hard task id: {task_id!r}")


def verify_all(max_steps: int = 100_000, max_len: int = 4_000) -> dict[str, dict[str, Any]]:
    """Run every PotetoMarkov-Hard reference solution against all its tests and collect stats."""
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
