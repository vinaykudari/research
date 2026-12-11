"""Candidate T: PotetoMarkov-Boss specification and 6 boss-level benchmark tasks.

Reuses the exact verified PotetoMarkov language engine (`languages/potetomarkov.py`),
specification (`POTETOMARKOV_SPEC`), and `Task` dataclass from Candidate H, escalating
to 6 multi-phase boss-level Markov Normal Algorithm tasks: lexicographical word sorting
with deduplication and binary frequency counting, binary prime factorization, parenthesized
binary infix evaluation with subtraction/multiplication precedence and left-associativity,
list LCM in binary, full 5-operator binary RPN evaluation (+, -, *, /, %), and
parenthesized base-3 arithmetic expression evaluation to canonical base-2.
"""

from __future__ import annotations

from typing import Any

from candidates.cand_h_markov import LANGUAGE_SPEC, POTETOMARKOV_SPEC, Task
from languages import potetomarkov as pm

CANDIDATE_ID = "cand_t_markov_boss"
LANGUAGE_NAME = "PotetoMarkov"

TASKS: list[Task] = [
    Task(
        id="mb01_sort_dedup_words_freq",
        title="Lexicographical Sort, Deduplicate, and Binary Frequency Count",
        params=("s",),
        description=(
            "Given a string of 1 to 6 non-empty lowercase words over `{'a', 'b', 'c'}` "
            "(each of length 1 to 4) separated by `'|'` (for example `\"ba|a|ba|ab|a\"`), "
            "sort the words in standard lexicographical (dictionary) order, deduplicate "
            "them, and output each unique word with its canonical unsigned binary "
            "frequency count formatted as `word:bin_count`, joined by `'|'` (for example "
            "`\"ba|a|ba|ab|a\"` -> `\"a:10|ab:1|ba:10\"`, `\"c|c|c\"` -> `\"c:11\"`)."
        ),
        public_tests=(
            (("ba|a|ba|ab|a",), "a:10|ab:1|ba:10"),
            (("c|c|c",), "c:11"),
        ),
        hidden_tests=(
            (("cbac",), "cbac:1"),
            (("a|a|a|a|a|a",), "a:110"),
            (("ab|a|aba|ab|a|ab",), "a:10|ab:11|aba:1"),
            (("cccc|ccc|cc|c|b|a",), "a:1|b:1|c:1|cc:1|ccc:1|cccc:1"),
            (("cbca|abac|cbca|aaaa|abac|cbca",), "aaaa:1|abac:10|cbca:11"),
        ),
        reference_solution="""\
// Phase B4 (highest priority): Z sweeps left restoring 2,3,4->a,b,c, =->:, ,->|, erasing [, and halts
0Z -> Z0
1Z -> Z1
=Z -> Z:
aZ -> Za
bZ -> Zb
cZ -> Zc
2Z -> Za
3Z -> Zb
4Z -> Zc
,Z -> Z|
:Z -> Z:
[Z -> Z
Z ->. EPS

// Phase B3b: final incrementer '&' and final match eraser 'h' (when the last word matches)
0& -> 1Z
1& -> &0
=& -> =1Z
5h -> h
6h -> h
7h -> h
]h -> &

// Phase B3a: regular incrementer '+', left-word restorer 'r', and regular match eraser 'd'
0+ -> 1r
1+ -> +0
=+ -> =1r
0r -> r0
1r -> r1
=r -> r=
ar -> ra
br -> rb
cr -> rc
2r -> ra
3r -> rb
4r -> rc
[r -> [p
5d -> d
6d -> d
7d -> d
]d -> +

// Phase B2b: mismatch cleanup ('n' restores left word before '>' moves; 'm' restores right word)
0n -> n0
1n -> n1
=n -> n:
an -> na
bn -> nb
cn -> nc
2n -> na
3n -> nb
4n -> nc
[n -> EPS
5m -> ma
6m -> mb
7m -> mc
]m -> n,[>

// Phase B2a: scan newly started unique word right to ';' or '$'
>a -> a>
>b -> b>
>c -> c>
>; -> =1r]
>$ -> =1Z

// Phase B1: equality comparator between cur_word and next_word across '=count]'
5q -> q5
6q -> q6
7q -> q7
]q -> q]
0q -> q0
1q -> q1
=q -> q=
aq -> qa
bq -> qb
cq -> qc
q -> p

D0 -> 0D
D1 -> 1D
D] -> ]D
D5 -> 5D
D6 -> 6D
D7 -> 7D
Da -> ma
Db -> mb
Dc -> mc
D; -> d]
D$ -> h

T0 -> 0T
T1 -> 1T
T] -> ]T
T5 -> 5T
T6 -> 6T
T7 -> 7T
Ta -> 5q
Tb -> mb
Tc -> mc
T -> m

U0 -> 0U
U1 -> 1U
U] -> ]U
U5 -> 5U
U6 -> 6U
U7 -> 7U
Ua -> ma
Ub -> 6q
Uc -> mc
U -> m

W0 -> 0W
W1 -> 1W
W] -> ]W
W5 -> 5W
W6 -> 6W
W7 -> 7W
Wa -> ma
Wb -> mb
Wc -> 7q
W -> m

Ia -> aI
Ib -> bI
Ic -> cI
I= -> =T

Ma -> aM
Mb -> bM
Mc -> cM
M= -> =U

Ra -> aR
Rb -> bR
Rc -> cR
R= -> =W

pa -> 2I
pb -> 3M
pc -> 4R
p= -> =D

// Phase B0: append '$' sentinel at end of sorted list and launch '>'
a< -> <a
b< -> <b
c< -> <c
;< -> <;
[< -> [>
~a -> a~
~b -> b~
~c -> c~
~; -> ;~
~ -> <$

// Phase A (lexicographical bubble sort using ';' as checked separator)
Ku -> aK
Kv -> bK
Kw -> cK
K -> O
aO -> Oa
bO -> Ob
cO -> Oc
|O -> O|
;O -> O|
xO -> Oa
yO -> Ob
zO -> Oc
O -> EPS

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
@N -> V;
Lx -> xL
Ly -> yL
Lz -> zL
L -> N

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

// Pick leftmost unchecked '|' to sort
| -> P@

// All words sorted (no '|' left) -> launch Phase B
EPS -> [~""",
    ),
    Task(
        id="mb02_binary_prime_factors",
        title="Binary Prime Factorization",
        params=("s",),
        description=(
            "Given a canonical unsigned binary integer `N` over `{'0', '1'}` without "
            "leading zeros with `2 <= N <= 63` (for example `\"1100\"` = 12), output its "
            "prime factorization in non-decreasing order with each prime factor written "
            "in canonical binary and separated by `'*'` (for example `\"1100\"` -> "
            "`\"10*10*11\"`, `\"10110\"` -> `\"10*1011\"`, `\"111\"` -> `\"111\"`, "
            "`\"101101\"` -> `\"11*11*101\"`, `\"111111\"` -> `\"11*11*111\"`)."
        ),
        public_tests=(
            (("1100",), "10*10*11"),
            (("10110",), "10*1011"),
        ),
        hidden_tests=(
            (("111",), "111"),
            (("101101",), "11*11*101"),
            (("111111",), "11*11*111"),
            (("100000",), "10*10*10*10*10"),
            (("111101",), "111101"),
        ),
        reference_solution="""\
// Prime halt (Q < D): F erases rest of D, l erases ^..D, z walks left over N_saved, [z halts
0z -> z0
1z -> z1
[z ->. EPS
ml -> l
nl -> l
{l -> l
(l -> l
)l -> l
0l -> l
1l -> l
^l -> z
Fm -> F
Fn -> F
F0 -> F
F1 -> F
F] -> l

// Last-factor halt (R == 0 and Q == 1): erase N_saved, walk 7 across D, erase ] and halt
70 -> 07
71 -> 17
7] ->. EPS
06 -> 6
16 -> 6
[6 -> 7

// INC_D (Q >= D): increment D (in m/n) at ], restore m/n->0/1, erase remaining Q, restart loop
0' -> '
1' -> '
^' -> 3^0r0|
0: -> :0
1: -> :1
m: -> :0
n: -> :1
{: -> '/
(: -> '/
): -> '/
m+ -> 1:
n+ -> +0
{+ -> {1:
(+ -> (1:
)+ -> )1:

// Q vs D destructive shortlex comparator (checks Q < D for early prime termination)
m& -> &m
n& -> &n
{& -> (Y
m% -> %m
n% -> %n
{% -> )Y
mY -> Ym
nY -> Yn
{Y -> Y{
(Y -> Y(
)Y -> Y)
0Y -> Y0
1Y -> Y1
^Y -> ^Q

Jm -> mJ
Jn -> nJ
J0 -> F
J1 -> F
J] -> +]

Im -> mI
In -> nI
I0 -> F
I1 -> F
I] -> +]

Om -> mO
On -> nO
O0 -> mY
O1 -> nY
O] -> +]

Xm -> mX
Xn -> nX
X0 -> mY
X1 -> n&
X] -> +]

Rm -> mR
Rn -> nR
R0 -> m%
R1 -> nY
R] -> +]

b0 -> 0b
b1 -> 1b
b{ -> {X
b( -> (O
b) -> )O

e0 -> 0e
e1 -> 1e
e{ -> {R
e( -> (O
e) -> )O

Q0 -> b
Q1 -> e
Q{ -> {J
Q( -> F
Q) -> )I

// Case B setup (R != 0): erase R and r, launch Q vs D comparator
0f -> f
1f -> f
rf -> ?
?/ -> Y{

// Case A setup (R == 0, Q > 1): emit D*, replace N with Q, restart loop
0g -> g0
1g -> g1
/g -> g/
[g -> g[
*g -> 0*
0h -> h0
1h -> h1
/h -> h/
[h -> h[
*h -> 1*
0o -> o0
1o -> o1
/o -> 3^0r0|/
t0 -> 0gt
t1 -> 1ht
t] -> o]
s0 -> 0s
s1 -> 1s
s/ -> /t
09 -> 9
19 -> 9
[9 -> *[s
08 -> 80
18 -> 81
^8 -> 9

// Phase 1 copier: copy N (between [ and ^) into i/j right before /
4U -> U4
40 -> 04
41 -> 14
4^ -> ^4
4r -> r4
4| -> |4
4i -> i4
4j -> j4
4/ -> i/
5U -> U5
50 -> 05
51 -> 15
5^ -> ^5
5r -> r5
5| -> |5
5i -> i5
5j -> j5
5/ -> j/
U0 -> 04U
U1 -> 15U
U^ -> ^

// Rewind 3 across N_saved to launch Phase 1 copier U
03 -> 30
13 -> 31
[3 -> [U

// Phase 0 init right-walker 2: build [ N ^ 0 r 0 | / 10 ]
20 -> 02
21 -> 12
2 -> 3^0r0|/10]

// Phase 2: Binary long division (divmod(N, D) inside [ N_saved ^ Q r R | N_rem / D ])
_00 -> _0
_01 -> _1
_ -> EPS
0! -> !0
1! -> !1
r! -> r_

a~ -> ~0
d~ -> ~1
c~ -> !
1C~ -> 0!
0C~ -> C~1

0w -> w0
1w -> w1
/w -> w/
iw -> wi
jw -> wj
|w -> ~|

@x -> 0@
@y -> 1@
@ -> w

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

0$ -> p$x
1$ -> q$y
/$ -> /@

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

// Main binary long-division loop: shift next MSB of N_rem into R, or dispatch on '|/'
r0|i -> r0|k
r0|j -> r1|k
|i -> 0|k
|j -> 1|k
^1r0|/ -> 6
r0|/ -> 8/
|/ -> f/

// Initialize [ N / 10 ]
EPS -> [2""",
    ),
    Task(
        id="mb03_binary_infix_sub_mul",
        title="Parenthesized Binary Infix Evaluator (+, -, *)",
        params=("s",),
        description=(
            "Given a valid parenthesized binary arithmetic expression over canonical "
            "unsigned binary integers (`'0'`/`'1'`), `'+'`, `'-'`, `'*'`, `'('`, and "
            "`')'`, where `'*'` binds tighter than `'+'` and `'-'`, `'+'` and `'-'` are "
            "left-associative, and all intermediate subexpressions and the final result "
            "are guaranteed to be integers in `0..63` (for example "
            "`\"(1010-11)*10-101\"` -> `\"1001\"`, `\"1100-101-11\"` -> `\"100\"`, "
            "`\"1010-10*11+1\"` -> `\"101\"`), output the exact result in canonical "
            "unsigned binary."
        ),
        public_tests=(
            (("(1010-11)*10-101",), "1001"),
            (("1100-101-11",), "100"),
        ),
        hidden_tests=(
            (("1010-10*11+1",), "101"),
            (("1010-101-101",), "0"),
            (("((110-10)*(101-11))-(10*10-1)",), "101"),
            (("(((1000-1)-(11-10)))",), "110"),
            (("111*111-101*101+1111",), "100111"),
        ),
        reference_solution="""\
// Init right-walker I: wrap full expression as ^(expr)
I0 -> 0I
I1 -> 1I
I+ -> +I
I- -> -I
I* -> *I
I( -> (I
I) -> )I
I -> )

// Phase 5: strip leading zeros and unwrap [result] -> M (for MUL ']') or A (for ADD/SUB ';')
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

// Phase 3a: ADD finish '~' and SUB finish '@'
d~ -> ~0
e~ -> ~1
0C~ -> _1
1C~ -> C~0
[C~ -> !1
[c~ -> !
c~ -> _

d@ -> @0
e@ -> @1
1B@ -> _0
0B@ -> B@1
b@ -> _

// Op isolators inside active innermost paren frame { ... } (higher priority than peelers)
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

// SUB isolator: A St B -> [Ab|B%;
t0 -> 0t
t1 -> 1t
t -> D%;
0D -> D0
1D -> D1
SD -> sb|
0s -> s0
1s -> s1
s -> [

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

// Unwrap {result} once Pass 2 (A) hits '}'
0k -> k0
1k -> k1
{k -> EPS

// Pass 2: Left-associative Addition / Subtraction scanner A inside { ... }
A0 -> 0A
A1 -> 1A
A+ -> Yf
A- -> St
A} -> k

// Rewind 'y' from '}' back to '{' to start Pass 2 (A)
0y -> y0
1y -> y1
+y -> y+
-y -> y-
{y -> {A

// Pass 1: Multiplication scanner M inside { ... }
M0 -> 0M
M1 -> 1M
M+ -> +M
M- -> -M
M* -> Xr
M} -> y}

// Match leftmost ')' with its inner '(' -> activate {M ... }
0< -> <0
1< -> <1
+< -> <+
-< -> <-
*< -> <*
(< -> {M
) -> <}

// No ')' remains -> remove start sentinel '^' and halt
^ ->. EPS

// Initialize wrapping sentinel ^(I
EPS -> ^(I""",
    ),
    Task(
        id="mb04_binary_lcm_list",
        title="Least Common Multiple (LCM) of Binary Integer List",
        params=("s",),
        description=(
            "Given a string of 1 to 4 positive canonical unsigned binary integers over "
            "`{'0', '1'}` (each `1 <= x <= 15`, with final least common multiple "
            "`<= 63`) separated by `'|'` (for example `\"100|110|101\"` representing "
            "`4, 6, 5`), output their exact least common multiple in canonical unsigned "
            "binary (for example `\"100|110|101\"` -> `\"111100\"`, `\"110|100\"` -> "
            "`\"1100\"`, `\"101|101\"` -> `\"101\"`)."
        ),
        public_tests=(
            (("100|110|101",), "111100"),
            (("110|100",), "1100"),
        ),
        hidden_tests=(
            (("101|101",), "101"),
            (("1101",), "1101"),
            (("1001|111",), "111111"),
            (("1100|1000|110|100",), "11000"),
            (("1111|101|11|1",), "1111"),
        ),
        reference_solution="""\
// Phase 3 (highest): Shared binary adder ($ -> o% adds i/j addend into left 0/1 accumulator across ';')
// Carry finish '~': restore low bits (6->0, 7->1), propagate carry 5, launch W to restart compare
6~ -> ~0
7~ -> ~1
05~ -> W1
15~ -> 5~0
[5~ -> [W1
=5~ -> =W1
[4~ -> [W
=4~ -> =W
4~ -> W

// Rewind Z across addend i/j to ';' and launch '~'
iZ -> Zi
jZ -> Zj
;Z -> ~;

// Restore addend m/n -> i/j after peeling, then launch Z
Rm -> iR
Rn -> jR
R= -> Z=
R] -> Z]

// Bit transport (2=0, 3=1) and full/half adder (4=carry 0, 5=carry 1; 6=out 0, 7=out 1)
i2 -> 2i
j2 -> 2j
;2 -> 2;
62 -> 26
72 -> 27
i3 -> 3i
j3 -> 3j
;3 -> 3;
63 -> 36
73 -> 37
042 -> 46
142 -> 47
043 -> 47
143 -> 56
052 -> 47
152 -> 56
053 -> 56
153 -> 57
[42 -> [46
[43 -> [47
[52 -> [47
[53 -> [56
=42 -> =46
=43 -> =47
=52 -> =47
=53 -> =56

// Setup o places carry-0 '4' before ';'; then peeler '%' peels addend bits LSB-to-MSB
io -> oi
jo -> oj
;o -> 4;
i% -> 2%m
j% -> 3%n
;% -> ;R

// Phase 2b: Compare outcomes (V and h MUST finish before '$' launches adder!)
// Equal (accA == accB): erase B/accB/A_ij, restore accA, delete [
0g -> g0
1g -> g1
ug -> g0
vg -> g1
[g -> EPS
xf -> f
yf -> f
=f -> f
if -> f
jf -> f
;f -> g
F; -> F
Fi -> F
Fj -> F
F] -> f

// Restore wave V (used by both accA < accB and accA > accB) and right-walker h (for accA > accB)
xV -> V0
yV -> V1
=V -> V=
<V -> V=
>V -> V=
iV -> Vi
jV -> Vj
;V -> V;
0V -> V0
1V -> V1
uV -> V0
vV -> V1
[V -> [

hi -> ih
hj -> jh
h] -> $]

xN -> N0
yN -> N1
=N -> V$=
<N -> V$=
>N -> V$=

H; -> V;h

// Trigger shared adder once V and h are done
$ -> o%

// Phase 2a: Shortlex comparator of accA vs accB in [ accA ; A_ij = accB ; B_ij ]
xL -> Lx
yL -> Ly
=L -> <Q
xI -> Ix
yI -> Iy
=I -> >Q
xQ -> Qx
yQ -> Qy
=Q -> Q=
<Q -> Q<
>Q -> Q>
iQ -> Qi
jQ -> Qj
;Q -> Q;
0Q -> Q0
1Q -> Q1
Q -> P

Tx -> xT
Ty -> yT
T0 -> N0
T1 -> N1
T; -> F;

Sx -> xS
Sy -> yS
S -> N

Ux -> xU
Uy -> yU
U0 -> N0
U1 -> N1
U; -> H;

Di -> iD
Dj -> jD
D= -> =T
D< -> <S
D> -> >U

Mx -> xM
My -> yM
M0 -> xQ
M1 -> yQ
M; -> H;

Ex -> xE
Ey -> yE
E0 -> xQ
E1 -> yL
E; -> H;

Gx -> xG
Gy -> yG
G0 -> xI
G1 -> yQ
G; -> H;

A0 -> 0A
A1 -> 1A
A; -> ;A
Ai -> iA
Aj -> jA
A= -> =E
A< -> <M
A> -> >M

B0 -> 0B
B1 -> 1B
B; -> ;B
Bi -> iB
Bj -> jB
B= -> =G
B< -> <M
B> -> >M

P0 -> uA
P1 -> vB
P; -> ;D

// Rewind W to '[' and launch comparator P
0W -> W0
1W -> W1
iW -> Wi
jW -> Wj
;W -> W;
=W -> W=
[W -> [P

// Phase 1: Copier K copies A -> A_ij (before =) and B -> B_ij (before ])
aK -> Ka
a0 -> 0a
a1 -> 1a
a; -> ;a
ai -> ia
aj -> ja
a= -> i=
a] -> i]
bK -> Kb
b0 -> 0b
b1 -> 1b
b; -> ;b
bi -> ib
bj -> jb
b= -> j=
b] -> j]
K0 -> 0aK
K1 -> 1bK
K; -> ;?
?i -> i?
?j -> j?
?= -> =K
?] -> W]

// Phase 0: Isolate leftmost pair A|B into [KA;=B;]
0{ -> {0
1{ -> {1
{ -> [K
0, -> ,0
1, -> ,1
@, -> {;=
)0 -> 0)
)1 -> 1)
) -> ,;]
| -> @)""",
    ),
    Task(
        id="mb05_binary_rpn_divmod_expr",
        title="Full 5-Operator Binary RPN Evaluator (+, -, *, /, %)",
        params=("s",),
        description=(
            "Given a `'|'`-separated Reverse Polish Notation (RPN) expression of "
            "canonical unsigned binary non-negative integers (`'0'`/`'1'`) and binary "
            "operators `'+'`, `'-'` (guaranteed `a >= b`), `'*'`, `'/'` (integer floor "
            "division, guaranteed `b >= 1`), and `'%'` (modulo, guaranteed `b >= 1`), "
            "for example `\"1101|11|/|10|*|1101|11|%|+\"` -> `\"1001\"` "
            "(`(13//3)*2 + (13%3) = 9`) and `\"1010|11|/|101|*\"` -> `\"1111\"`, "
            "output the exact final value in canonical unsigned binary."
        ),
        public_tests=(
            (("1101|11|/|10|*|1101|11|%|+",), "1001"),
            (("1010|11|/|101|*",), "1111"),
        ),
        hidden_tests=(
            (("1011",), "1011"),
            (("0|101|/|10|101|%|+",), "10"),
            (("11111|101|/|11111|101|%|*|11|+",), "1001"),
            (("11110|101|/|1011|11|%|+|10|*|101|-",), "1011"),
            (("1111|1101|%|101|*|1101|1111|/|-",), "1010"),
        ),
        reference_solution="""\
// Phase 6 (highest): Common strip leading zeros and unwrap [result] -> result S
!00 -> !0
!01 -> !1
! -> >
>0 -> 0>
>1 -> 1>
>] -> S
0_ -> _0
1_ -> _1
[_ -> !

// Phase 5: DIV / MOD engine (isolated inside [^ Q r R | A_ij : B ) for / or ( for % )
// Finalize DIV (keep Q) and MOD (keep R) once '|:' hits F
0o -> o0
1o -> o1
[^o -> >
0K -> K
1K -> K
rK -> o
0O -> O
1O -> O
[^O -> >
0N -> N0
1N -> N1
rN -> O
F0 -> F
F1 -> F
F) -> K]
F( -> N]

// Divmod subtractor cleanup: strip leading zeros of R (keeping single '0' if R == 0)
@00 -> @0
@01 -> @1
@ -> EPS
0q -> q0
1q -> q1
rq -> r@

// Divmod subtractor finish 'p': restore R low bits (d->0, e->1) and propagate borrow 9
dp -> p0
ep -> p1
8p -> q
19p -> 0q
09p -> 9p1

// Walk '.' left across B, ':', A_ij, '|' to launch 'p'
0. -> .0
1. -> .1
:. -> .:
i. -> .i
j. -> .j
|. -> p|

// Restore B (x->0, y->1) after subtraction, then launch '.'
}x -> 0}
}y -> 1}
} -> .

// Divmod subtractor bit transport (t=0, f=1) and full subtractor at 8 (borrow 0) / 9 (borrow 1)
0t -> t0
1t -> t1
:t -> t:
it -> ti
jt -> tj
|t -> t|
dt -> td
et -> te
0f -> f0
1f -> f1
:f -> f:
if -> fi
jf -> fj
|f -> f|
df -> fd
ef -> fe
08t -> 8d
18t -> 8e
08f -> 9e
18f -> 8d
09t -> 9e
19t -> 8d
09f -> 9d
19f -> 9e

// Peel LSB of B at "'" (remember as x/y), or finish subtraction at ":'"
0' -> t'x
1' -> f'y
:' -> :}

// Subtract setup: z restores B (x,y->0,1), restores ':', places 8|, restores R, appends 1 to Q
xz -> z0
yz -> z1
=z -> z:
<z -> z:
`z -> z:
iz -> zi
jz -> zj
|z -> z8|
0z -> z0
1z -> z1
3z -> z0
4z -> z1
^0rz -> ^1r
rz -> 1r
7 -> z'

// No-subtract cleanup (R < B): restore B, ':', R, and append 0 to Q
iV -> Vi
jV -> Vj
|V -> V|
0V -> V0
1V -> V1
3V -> V0
4V -> V1
^0rV -> ^0r
rV -> 0r
xn -> n0
yn -> n1
=n -> V:
<n -> V:
`n -> V:
6x -> x6
6y -> y6
6 -> n

// Compare R vs B when R exhausted
5x -> x5
5y -> y5
50 -> n0
51 -> n1
5 -> 7
Di -> iD
Dj -> jD
D< -> <6
D= -> =5
D` -> `5

// Shortlex compare R vs B
xl -> lx
yl -> ly
=l -> <I
xH -> Hx
yH -> Hy
=H -> `I
xI -> Ix
yI -> Iy
=I -> I=
<I -> I<
`I -> I`
iI -> Ii
jI -> Ij
|I -> I|
0I -> I0
1I -> I1
I -> 2

Jx -> xJ
Jy -> yJ
J0 -> xI
J1 -> yI
J -> 7

Xx -> xX
Xy -> yX
X0 -> xI
X1 -> yl
X -> 7

Gx -> xG
Gy -> yG
G0 -> xH
G1 -> yI
G -> 7

A0 -> 0A
A1 -> 1A
A| -> |A
Ai -> iA
Aj -> jA
A< -> <J
A` -> `J
A= -> =X

Y0 -> 0Y
Y1 -> 1Y
Y| -> |Y
Yi -> iY
Yj -> jY
Y< -> <J
Y` -> `J
Y= -> =G

i2 -> 2i
j2 -> 2j
|2 -> 2|
02 -> 20
12 -> 21
20 -> 3A
21 -> 4Y
2| -> |D

ki -> ik
kj -> jk
k: -> 2=

// Divmod main loop: shift next MSB of A_ij into R, or dispatch '|:' -> F
r0|i -> r0|k
r0|j -> r1|k
|i -> 0|k
|j -> 1|k
|: -> F

// DIV/MOD setup walkers: isolate A|B into [^0r0|A_ij:B) or (
0h -> hi
1h -> hj
h -> [^0r0|
0g -> g0
1g -> g1
|g -> h:

// Phase 4: MUL finalizer Z erases shifted A, then launches '_'
0Z -> Z
1Z -> Z
|Z -> _

// Phase 3c: MUL add-finish ',' restores ACC low bits (d->0, e->1) and propagates carry C
d, -> ,0
e, -> ,1
0C, -> 1
1C, -> C,0
[C, -> [1
[c, -> [
c, -> EPS

// Phase 3b: MUL rewind 'w' and A-restorer/doubler 'T'
0w -> w0
1w -> w1
|w -> ,|
Tu -> 0T
Tv -> 1T
T# -> w0;

// Phase 3a: Shared ADD/SUB finish '~'
d~ -> ~0
e~ -> ~1
0C~ -> _1
1C~ -> C~0
[C~ -> !1
[c~ -> !
c~ -> _
1B~ -> _0
0B~ -> B~1
b~ -> _

// Op setup walkers for ADD/SUB/MUL (above peelers so frame finishes before peeling)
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
|m -> M;

// Phase 2: Shared bit transport (P=0, Q=1), full/half adder (c/C), full subtractor (b/B)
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
0bP -> bd
1bP -> be
0bQ -> Be
1bQ -> bd
0BP -> Be
1BP -> bd
0BQ -> Bd
1BQ -> Be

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
;U -> L#
0W -> W0
1W -> W1
;W -> 0;
0& -> W&
1& -> U&
;& -> Z

// Phase 1a: ADD B-peeler ($) and SUB B-peeler (?)
0$ -> P$
1$ -> Q$
|$ -> ~
0? -> P?
1? -> Q?
|? -> ~

// Phase 0: left-to-right RPN scanner S stops at the leftmost operator
S0 -> 0S
S1 -> 1S
S|0 -> |0S
S|1 -> |1S
S|+ -> a$]
S|- -> s?]
S|* -> m&]
S|/ -> g)
S|% -> g(
S ->. EPS

// Initialize scanner S at index 0
EPS -> S""",
    ),
    Task(
        id="mb06_base3_expr_to_base2",
        title="Parenthesized Base-3 Arithmetic Expression to Base-2",
        params=("s",),
        description=(
            "Given a valid parenthesized arithmetic expression over canonical unsigned "
            "base-3 non-negative integers (`'0'`, `'1'`, `'2'`) with `'+'`, `'*'`, `'('`, "
            "and `')'`, where `'*'` has higher precedence than `'+'`, parentheses may "
            "nest arbitrarily, and the final value is at most 63 (for example "
            "`\"21+12*2\"` -> `\"10001\"`, `\"(2+11)*21\"` -> `\"101010\"`, "
            "`\"102*11+2\"` -> `\"101110\"`), output the exact result as a canonical "
            "unsigned base-2 (binary) integer."
        ),
        public_tests=(
            (("21+12*2",), "10001"),
            (("(2+11)*21",), "101010"),
        ),
        hidden_tests=(
            (("102*11+2",), "101110"),
            (("0*222+(21+12)*0+0",), "0"),
            (("(((201)))",), "10011"),
            (("2*2*2*2*2+102*2+1",), "110111"),
            (("((1+2*10)+(11+2)*(1+10))*2+1",), "111111"),
        ),
        reference_solution="""\
// Phase 1 (highest): single-pass Horner base-3 -> base-2 converter inside init walker I
// Also rewrites '(' -> '`' and ')' -> "'" so Phase 2 never runs before conversion completes
0t -> t0
1t -> t1
@t -> EPS

// Carry-plus-prev-bit states for acc <- 3*acc + d (p=0, q=1, s=2)
0p -> p0
1p -> q1
@p -> @
0q -> p1
1q -> s0
@q -> @1
0s -> q0
1s -> s1
@s -> @10

H0 -> pH
H1 -> qH
H2 -> sH
@H -> 0I
H -> tI

I0 -> @H0
I1 -> @H1
I2 -> @H2
I+ -> +I
I* -> *I
I( -> `I
I) -> 'I
I -> '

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

// Op isolators inside active innermost paren frame { ... } (higher priority than peelers)
r0 -> 0r
r1 -> 1r
r -> j&]
0j -> j0
1j -> j1
Xj -> l*
0l -> l0
1l -> l1
l -> [0|

f0 -> 0f
f1 -> 1f
f -> g$;
0g -> g0
1g -> g1
Yg -> hc|
0h -> h0
1h -> h1
h -> [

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

// Match leftmost "'" with its inner '`' -> activate {M ... }
0< -> <0
1< -> <1
+< -> <+
*< -> <*
`< -> {M
' -> <}

// No "'" remains -> remove start sentinel '^' and halt
^ ->. EPS

// Initialize wrapping sentinel ^`I
EPS -> ^`I""",
    ),
]

REFERENCE_SOLUTIONS: dict[str, str] = {t.id: t.reference_solution for t in TASKS}


def get_task(task_id: str) -> Task:
    """Return a PotetoMarkov-Boss Task by its unique ID."""
    for task in TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown PotetoMarkov-Boss task id: {task_id!r}")


def verify_all(max_steps: int = 100_000, max_len: int = 4_000) -> dict[str, dict[str, Any]]:
    """Run every PotetoMarkov-Boss reference solution against all its tests and collect stats."""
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
