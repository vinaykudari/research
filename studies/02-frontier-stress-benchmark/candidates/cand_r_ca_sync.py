"""Candidate R: PotetoCA-Sync — Real-Time Parallel & Synchronization Cellular Automata.

Reuses the verified 1D synchronous parallel Cellular Automaton engine in
``languages.potetoca`` (`L C R -> N`, boundary wall `#`, wildcard `*`,
keep-self `=`, `MAX_STATES = 48`, `MAX_RULES = 400`) and ``POTETOCA_SPEC``
from ``candidates.cand_n_ca1d``.

Unlike Candidate N (where `O(N^2)` sequential Turing-machine cursors can fit
inside a flat 500-tick budget), Candidate R requires true synchronous parallel
space-time wave engineering across 6 tasks (`sync01`..`sync06`):
  1. ``sync01_firing_squad_fssp`` — Classic Firing Squad Synchronization Problem
     (FSSP, `mode="sync_fire"`, strict tick limit `<= 4*N + 4`).
  2. ``sync02_exact_trisection`` — Exact 1/3 and 2/3 tape trisection on
     `'.' * (3*k + 1)` (`mode="fixed_point"`, `max_steps = 500`).
  3. ``sync03_power_of_two_len`` — Exact power-of-two tape length recognizer
     (`mode="fixed_point"`, `max_steps = 500`).
  4. ``sync04_generalized_fssp`` — Generalized FSSP with arbitrary initial
     General position `0 <= p < N` (`mode="sync_fire"`, `<= 4*N + 4`).
  5. ``sync05_prime_length_ca`` — Exact prime tape length recognizer
     (`mode="fixed_point"`, `max_steps = 500`).
  6. ``sync06_anbncn_realtime`` — Real-time / linear-time `a^k b^k c^k`
     recognizer under strict linear deadline `<= 3*N + 4` ticks
     (`mode="fixed_point"`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

from candidates.cand_n_ca1d import POTETOCA_SPEC
from languages import potetoca as ca

CANDIDATE_ID = "cand_r_ca_sync"
LANGUAGE_NAME = "PotetoCA"
LANGUAGE_SPEC = POTETOCA_SPEC

EvalMode = Literal["fixed_point", "sync_fire"]


# ---------------------------------------------------------------------------
# Task Representation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyncCATask:
    """Descriptor for a Candidate R (PotetoCA-Sync) benchmark task."""

    id: str
    title: str
    description: str
    mode: EvalMode
    max_steps_fn: Callable[[int], int]
    tick_budget_desc: str
    public_tests: tuple[tuple[tuple[str], str], ...]
    hidden_tests: tuple[tuple[tuple[str], str], ...]
    reference_solution: str
    params: tuple[str, ...] = ("tape",)

    @property
    def all_tests(self) -> tuple[tuple[tuple[str], str], ...]:
        return self.public_tests + self.hidden_tests


def _budget_4n_plus_4(n: int) -> int:
    return 4 * n + 4


def _budget_500(_n: int) -> int:
    return ca.DEFAULT_MAX_STEPS


def _budget_3n_plus_4(n: int) -> int:
    return 3 * n + 4


# ---------------------------------------------------------------------------
# 6 Verified Real-Time Parallel & Synchronization Tasks (sync01..sync06)
# ---------------------------------------------------------------------------

TASKS: list[SyncCATask] = [
    SyncCATask(
        id="sync01_firing_squad_fssp",
        title="Classic Firing Squad Synchronization Problem (FSSP)",
        description=(
            "**Evaluation mode: `sync_fire`** (synchronized firing, NOT fixed-point output). "
            "Initial tape has length `N >= 2` of exact form `\"G\" + \"S\" * (N - 1)`: "
            "one General `'G'` at index `0` (left wall) and `N - 1` quiescent Soldiers `'S'` "
            "at indices `1 .. N-1` (tested up to `N = 19`). "
            "Design a PotetoCA rule table such that ALL `N` cells enter the firing state `'F'` "
            "**simultaneously on the exact same tick `T <= 4 * N + 4`**, with **zero** cells "
            "entering `'F'` at any earlier tick `t < T`. "
            "If `0 < count('F') < N` on any tick, evaluation fails immediately with "
            "`DesynchronizedFire`. Reaching a fixed point with no `'F'` fails with `DidNotFire`; "
            "exceeding `4 * N + 4` ticks fails with `PotetoCAStepLimitError`."
        ),
        mode="sync_fire",
        max_steps_fn=_budget_4n_plus_4,
        tick_budget_desc="<= 4*N + 4 ticks (sync_fire: all N cells enter 'F' simultaneously on tick T)",
        public_tests=(
            (("GSSS",), "FFFF"),
            (("GSSSSSS",), "FFFFFFF"),
        ),
        hidden_tests=(
            (("GS",), "FF"),
            (("GSSSS",), "FFFFF"),
            (("GSSSSSSS",), "FFFFFFFF"),
            (("G" + "S" * 12,), "F" * 13),
            (("G" + "S" * 18,), "F" * 19),
        ),
        reference_solution="""\
// Recursive-halving FSSP (fires in <= 3*N - 1 ticks for all N >= 2).
// Each active segment of n soldiers bounded by general G/H and divider D/#
// launches a speed-1 wave (f/u) that bounces at the far wall (b/v) and collides
// with a speed-1/3 wave (1->2->3 / 4->5->6) at the exact midpoint:
//   - odd n = 2k+1: single midpoint cell becomes H (two subsegments of size k)
//   - even n = 2k:  two center cells both become H (two subsegments of size k-1)
// All subsegments at the same recursion depth share identical size and start tick,
// so all remaining soldiers convert to H simultaneously; on the next tick every
// cell sees neighbors solely in {#, D, H} and transitions simultaneously to 'F'.

// Synchronized FIRE when both neighbors of D or H lie in {#, D, H}
# D D -> F
# D H -> F
D D # -> F
H D # -> F
D D D -> F
D D H -> F
H D D -> F
H D H -> F
# H D -> F
# H H -> F
D H # -> F
H H # -> F
D H D -> F
D H H -> F
H H D -> F
H H H -> F

// Base case n = 1: fast wave trapped between 1-tick delayed general g and D/#
g f # -> H
g f D -> H
# u g -> H
D u g -> H

// Even-n midpoint collision (n = 2k): slow phase 3 meets bounce -> both cells become H
* 3 b -> H
3 b * -> H
v 6 * -> H
* v 6 -> H

// Odd-n midpoint collision (n = 2k+1, k >= 1): slow phase 1 meets bounce -> single H
* 1 b -> H
1 b * -> S
v 4 * -> H
* v 4 -> S

// Rightward wave dynamics (f=fast right, b=bounce left, 1->2->3=slow right)
* f # -> b
* f D -> b
g f * -> 2
* f * -> S
f S * -> f
* b * -> S
* S b -> b
* 1 * -> 2
* 2 * -> 3
* 3 * -> S
3 S * -> 1

// Leftward wave dynamics (u=fast left, v=bounce right, 4->5->6=slow left)
# u * -> v
D u * -> v
* u g -> 5
* u * -> S
* S u -> u
* v * -> S
v S * -> v
* 4 * -> 5
* 5 * -> 6
* 6 * -> S
* S 6 -> 4

// Launch waves from G or H into adjacent S cells; G/H -> g -> D
G S * -> f
H S * -> f
* S H -> u
* G * -> g
* H * -> g
* g * -> D""",
    ),
    SyncCATask(
        id="sync02_exact_trisection",
        title="Exact Tape Trisection (.^(3k+1) -> T at k and 2k)",
        description=(
            "**Evaluation mode: `fixed_point`** (`max_steps = 500`). "
            "Initial tape is `\".\" * N` where `N = 3*k + 1` for integer `k >= 1` "
            "(i.e., `N in {4, 7, 10, 13, 16, 19, 22}`). "
            "Output alphabet: `{'0', 'T'}`. "
            "Reach a fixed point that places `'T'` at the exact 0-based indices `k` and `2*k` "
            "and `'0'` at every other index (e.g., `N = 4 -> \"0TT0\"`, "
            "`N = 7 -> \"00T0T00\"`, `N = 10 -> \"000T00T000\"`)."
        ),
        mode="fixed_point",
        max_steps_fn=_budget_500,
        tick_budget_desc="<= 500 ticks (fixed_point)",
        public_tests=(
            (("....",), "0TT0"),
            ((".......",), "00T0T00"),
        ),
        hidden_tests=(
            (("." * 10,), "000T00T000"),
            (("." * 13,), "0000T000T0000"),
            (("." * 16,), "00000T0000T00000"),
            (("." * 19,), "000000T00000T000000"),
            (("." * 22,), "0000000T000000T0000000"),
        ),
        reference_solution="""\
// Exact trisection on '.'*(3k+1) in linear time (~5k+2 ticks).
// Phase 1: speed-1/2 wave (A->B) from left wall collides with speed-1 wave (L) from
// right wall at exact index k, leaving 0^k T x^(2k).
// Phase 2: from T at index k, speed-1 wave (f, bouncing off '#' as b) collides with
// speed-1/3 wave (1->2->3) at exact index 2k, leaving '0' everywhere else.

// Phase 2 collision at exact index 2k
* 3 b -> T
3 b * -> 0

// Phase 2 fast bounce b moving leftward over y, leaving '0'
* b * -> 0
* y b -> b
* f # -> b

// Phase 2 slow wave 1->2->3 moving rightward over y, leaving '0'
T f * -> 2
* 1 * -> 2
* 2 * -> 3
* 3 * -> 0
3 y * -> 1

// Phase 2 fast wave f moving rightward over x, leaving y
* f * -> y
f x * -> f
T x * -> f

// Phase 1 trisection collision at exact index k
B . L -> T

// Phase 1 fast left wave L from right wall '#', leaving x
* L * -> x
* . L -> L
* . # -> L

// Phase 1 slow right wave A -> B (speed 1/2) from left wall '#', leaving '0'
* A * -> B
* B * -> 0
B . * -> A
# . * -> A""",
    ),
    SyncCATask(
        id="sync03_power_of_two_len",
        title="Power-of-Two Tape Length Recognizer (.^N -> Y/N)",
        description=(
            "**Evaluation mode: `fixed_point`** (`max_steps = 500`). "
            "Initial tape is `\".\" * N` where `1 <= N <= 20`. "
            "Output alphabet: `{'Y', 'N'}`. "
            "Reach a fixed point that replaces EVERY cell on the tape with `'Y'` if `N` is "
            "an exact power of two (`1, 2, 4, 8, 16`), or with `'N'` otherwise "
            "(e.g., `N = 4 -> \"YYYY\"`, `N = 6 -> \"NNNNNN\"`, "
            "`N = 15 -> \"N\" * 15`, `N = 16 -> \"Y\" * 16`)."
        ),
        mode="fixed_point",
        max_steps_fn=_budget_500,
        tick_budget_desc="<= 500 ticks (fixed_point)",
        public_tests=(
            (("....",), "YYYY"),
            (("......",), "NNNNNN"),
        ),
        hidden_tests=(
            ((".",), "Y"),
            (("." * 8,), "Y" * 8),
            (("." * 12,), "N" * 12),
            (("." * 15,), "N" * 15),
            (("." * 16,), "Y" * 16),
        ),
        reference_solution="""\
// Alternating left-to-right and right-to-left parity-halving sweeps (O(N log N) ticks).
// Each sweep counts alive cells: keeps every odd-numbered alive cell ('1') and kills
// every even-numbered alive cell ('0').
//   - If a sweep reaches the far wall having seen exactly 1 alive cell -> flood 'Y'.
//   - If a sweep reaches the far wall having seen odd >= 3 alive cells -> flood 'N'.
//   - If even >= 2 alive cells -> immediately bounce a reverse halving sweep.

// Verdict floods ('Y' = power of 2, 'N' = not power of 2)
Y * * -> Y
* * Y -> Y
N * * -> N
* * N -> N

// Length-1 base case (1 = 2^0)
# . # -> Y

// Rightward wave arriving at right wall '#'
* U # -> Y
* u # -> Y
* O # -> N
* o # -> N
* E # -> z

// Leftward wave arriving at left wall '#'
# V * -> Y
# v * -> Y
# P * -> N
# p * -> N
# W * -> a

// Rightward sweep states (U/u: count=1, O/o: odd>=3, E: even>=2, a: count=0)
* U * -> 1
* O * -> 1
* u * -> 0
* o * -> 0
* E * -> 0
* a * -> 0

a 1 * -> U
a 0 * -> a
U . * -> E
U 1 * -> E
U 0 * -> u
u 1 * -> E
u 0 * -> u
O . * -> E
O 1 * -> E
O 0 * -> o
o 1 * -> E
o 0 * -> o
E . * -> O
E 1 * -> O
E 0 * -> E

// Leftward sweep states (z: count=0, V/v: count=1, P/p: odd>=3, W: even>=2)
* V * -> 1
* P * -> 1
* v * -> 0
* p * -> 0
* W * -> 0
* z * -> 0

* 1 z -> V
* 0 z -> z
* 1 V -> W
* 0 V -> v
* 1 v -> W
* 0 v -> v
* 1 P -> W
* 0 P -> p
* 1 p -> W
* 0 p -> p
* 1 W -> P
* 0 W -> W

// Tick 1: seed rightward Pass 1 at left wall '#' over initial '.'
# . * -> U""",
    ),
    SyncCATask(
        id="sync04_generalized_fssp",
        title="Generalized Firing Squad Synchronization (Arbitrary General Position)",
        description=(
            "**Evaluation mode: `sync_fire`** (synchronized firing, NOT fixed-point output). "
            "Initial tape has length `N >= 3` containing **exactly one** General `'G'` at "
            "**ANY** 0-based position `p` (`0 <= p < N`) and quiescent Soldiers `'S'` at all "
            "other `N - 1` positions: `\"S\" * p + \"G\" + \"S\" * (N - 1 - p)` "
            "(tested up to `N = 15`). "
            "ALL `N` cells MUST enter the firing state `'F'` **simultaneously on the exact "
            "same tick `T <= 4 * N + 4`**, with **zero** cells in `'F'` at any earlier tick "
            "`t < T`. Any partial firing (`0 < count('F') < N`) fails immediately with "
            "`DesynchronizedFire`."
        ),
        mode="sync_fire",
        max_steps_fn=_budget_4n_plus_4,
        tick_budget_desc="<= 4*N + 4 ticks (sync_fire: all N cells enter 'F' simultaneously on tick T)",
        public_tests=(
            (("SSGSS",), "FFFFF"),
            (("SSSSGS",), "FFFFFF"),
        ),
        hidden_tests=(
            (("SGS",), "FFF"),
            (("SSSG",), "FFFF"),
            (("GSSSSSS",), "FFFFFFF"),
            (("SSSGSSSSSS",), "FFFFFFFFFF"),
            (("S" * 11 + "G" + "S" * 3,), "F" * 15),
        ),
        reference_solution="""\
// Generalized FSSP (arbitrary initial G at 0 <= p < N, fires in <= 4*N - 2 ticks).
// Phase 0: elect cell 0 as active general H by sending a speed-1 wake pulse W
// leftward from G (taking max(1, p) <= N-1 ticks while keeping all other cells 'S').
// Phase 1+: run the recursive-halving FSSP from H at cell 0 (<= 3*N - 1 ticks).

// Phase 0: elect cell 0 -> H
# G * -> H
# S G -> H
# S W -> H
* S G -> W
* S W -> W
* G * -> S
* W * -> S

// Synchronized FIRE when both neighbors of D or H lie in {#, D, H}
# D D -> F
# D H -> F
D D # -> F
H D # -> F
D D D -> F
D D H -> F
H D D -> F
H D H -> F
# H D -> F
# H H -> F
D H # -> F
H H # -> F
D H D -> F
D H H -> F
H H D -> F
H H H -> F

// Base case n = 1
g f # -> H
g f D -> H
# u g -> H
D u g -> H

// Even-n midpoint collision (n = 2k)
* 3 b -> H
3 b * -> H
v 6 * -> H
* v 6 -> H

// Odd-n midpoint collision (n = 2k+1, k >= 1)
* 1 b -> H
1 b * -> S
v 4 * -> H
* v 4 -> S

// Rightward wave dynamics
* f # -> b
* f D -> b
g f * -> 2
* f * -> S
f S * -> f
* b * -> S
* S b -> b
* 1 * -> 2
* 2 * -> 3
* 3 * -> S
3 S * -> 1

// Leftward wave dynamics
# u * -> v
D u * -> v
* u g -> 5
* u * -> S
* S u -> u
* v * -> S
v S * -> v
* 4 * -> 5
* 5 * -> 6
* 6 * -> S
* S 6 -> 4

// Launch waves from H; H -> g -> D
H S * -> f
* S H -> u
* H * -> g
* g * -> D""",
    ),
    SyncCATask(
        id="sync05_prime_length_ca",
        title="Prime Tape Length Recognizer (.^N -> P/C, General N)",
        description=(
            "**Evaluation mode: `fixed_point`** (`max_steps = 2500`). "
            "Initial tape is `\".\" * N` where `N >= 2` (tested up to `N = 53`, exceeding the 48-state cap so "
            "length-enumeration lookup tables are impossible!). "
            "Output alphabet: `{'P', 'C'}`. "
            "Reach a fixed point that replaces EVERY cell on the tape with `'P'` if `N` is "
            "a **prime number** (`2, 3, 5, 7, 11, 13, 17, 19, 23, 29, ..., 53`), or with `'C'` if `N` is "
            "**composite** (`4, 6, 8, 9, 10, 12, 14, 15, ..., 49, 51, 52`)."
        ),
        mode="fixed_point",
        max_steps_fn=lambda _n: 2500,
        tick_budget_desc="<= 2500 ticks (fixed_point)",
        public_tests=(
            ((".....",), "PPPPP"),
            (("......",), "CCCCCC"),
        ),
        hidden_tests=(
            (("..",), "PP"),
            (("." * 25,), "C" * 25),
            (("." * 29,), "P" * 29),
            (("." * 49,), "C" * 49),
            (("." * 53,), "P" * 53),
        ),
        reference_solution="""\
// General Clock-and-Probe Primality CA for arbitrary N >= 2.
// A mirror at cell d-1 partitions the tape into:
//   - Clock cavity [0..d-1] with exact oscillation period 2*d ticks
//   - Probe cavity [d..N-1] with exact speed-1 round-trip time 2*(N-d) ticks
// Probe q returns to mirror simultaneously with clock '>' iff 2*(N-d) == 2*k*d <=> d | N ('C').
// If q returns before the 1st clock cycle completes (2*(N-d) < 2*d <=> d > N/2) -> prime ('P').
// Otherwise clear the clock cavity and advance d through 2, 3, 5, 7, 9, ...

// Verdict floods ('P' = prime, 'C' = composite)
P * * -> P
* * P -> P
C * * -> C
* * C -> C

// Base case N = 2 (prime) and d = 2 launch at cell 1 for N >= 3
i . # -> P
i . . -> S

// Mirror decision when probe q returns to cell d (right of mirror M/m)
> M q -> C
> m q -> C
* M q -> P
* m q -> W
M q * -> .
m q * -> .

// Clear old clock signal from [0..d-2] and advance mirror: d=2 -> +1 (3), d>=3 -> +2
* W * -> K
# i W -> 1
# < W -> 1
# b W -> 1
# > W -> 1
* i W -> x
* < W -> x
* b W -> x
* > W -> x

# i x -> 2
# < x -> 2
# b x -> 2
# > x -> 2
* i x -> x
* < x -> x
* b x -> x
* > x -> x
* x * -> i

* 1 * -> i
* 2 * -> i
2 i * -> 2
1 K * -> v
2 K * -> w
* w * -> i
w . * -> v
* v * -> i
v . * -> S

// Active round: launch S -> s -> M; subsequent clock cycles recycle > M/m * -> r -> m
* S * -> s
* s * -> M
* r * -> m
> M * -> r
> m * -> r

// Probe p (right) / q (left) round-trip in [d..N-1] (exact return at tick 2*(N-d))
S . * -> p
* p # -> q
* p * -> .
p . * -> p
* q * -> .
* . q -> q

// Clock < (left), 1-tick bounce b at '#', > (right) in [0..d-2] (exact period 2*d)
* i s -> <
* i r -> <
# < * -> b
* b * -> >
* < * -> i
* i < -> <
* > * -> i
> i * -> >

// Tick 1 seed at left wall '#'
# . * -> i""",
    ),
    SyncCATask(
        id="sync06_anbncn_realtime",
        title="Real-Time / Linear-Time a^k b^k c^k Recognizer",
        description=(
            "**Evaluation mode: `fixed_point`** with a **STRICT LINEAR-TIME DEADLINE: "
            "`max_steps = 3 * N + 4` ticks** (where `N = len(input_str)`). "
            "`O(N^2)` sequential cursor algorithms will exceed the tick limit and fail with "
            "`PotetoCAStepLimitError`! "
            "Input alphabet: `{'a', 'b', 'c'}` of length `3 <= N <= 18`. "
            "Output alphabet: `{'0', '1'}`. "
            "Reach a fixed point within **`<= 3 * N + 4` ticks** that replaces EVERY cell "
            "with `'1'` if and only if the input has the exact form `a^k b^k c^k` for some "
            "`k >= 1`, or with `'0'` otherwise "
            "(e.g., `\"aabbcc\" -> \"111111\"`, `\"aabbbcc\" -> \"0000000\"`, "
            "`\"abcabc\" -> \"000000\"`)."
        ),
        mode="fixed_point",
        max_steps_fn=_budget_3n_plus_4,
        tick_budget_desc="<= 3*N + 4 ticks (strict linear-time fixed_point)",
        public_tests=(
            (("aabbcc",), "111111"),
            (("aabbbcc",), "0000000"),
        ),
        hidden_tests=(
            (("abc",), "111"),
            (("abcabc",), "000000"),
            (("aaaaaabbbbbbcccccc",), "1" * 18),
            (("aaaaabbbbbbcccccc",), "0" * 17),
            (("aaaaaabbbbbbccccc",), "0" * 17),
        ),
        reference_solution="""\
// Real-time / linear-time a^k b^k c^k recognizer (~1.0*N..1.9*N ticks, well under 3*N + 4).
// 1. Tick-1 local syntax checks reject any non-a^+b^+c^+ tape immediately.
// 2. Four simultaneous speed-1 waves measure |a|=p, |b|=q, |c|=r in parallel:
//      - L moves right from '#' across a^p (arrives at a|b at tick p)
//      - < moves left from b|c across b^q (arrives at a|b at tick q)
//      - > moves right from a|b across b^q (arrives at b|c at tick q; crosses < cleanly)
//      - R moves left from '#' across c^r (arrives at b|c at tick r)
//    L meets < at a|b iff p == q (emits u); > meets R at b|c iff q == r (emits v).
//    u and v meet inside b^q -> emit '1' and flood. Any mismatch emits '0' and floods.

// Reject flood '0' has highest priority
0 * * -> 0
* * 0 -> 0

// Accept flood '1'
1 * * -> 1
* * 1 -> 1

// Tick-1 syntax checks enforcing a^+ b^+ c^+
# b * -> 0
# c * -> 0
* a # -> 0
* b # -> 0
b a * -> 0
c a * -> 0
c b * -> 0
a c * -> 0
* b a -> 0
* c a -> 0
* c b -> 0
* a c -> 0

// Confirmation collision (k=1 via L X R, k>=2 via u and v meeting over B)
L X R -> 1
u B v -> 1
* u v -> 1
u v * -> 1

// Advance confirmation waves u (right) and v (left) across B
* u * -> U
* v * -> V
u B * -> u
* B v -> v

// Handle q = 1 mismatches (p > 1 or r > 1)
a X * -> 0
A X * -> 0
* X c -> 0
* X C -> 0

// Exact arrival matches at a|b (L meets <) and b|c (> meets R)
L < * -> u
* L < -> A
* > R -> v
> R * -> C

// Length mismatch detections at a|b (p != q) and b|c (q != r)
* L b -> 0
* L > -> 0
* L B -> 0
a < * -> 0
A < * -> 0
b R * -> 0
< R * -> 0
B R * -> 0
* > c -> 0
* > C -> 0

// Bidirectional crossing waves inside b^q (> right, < left, X = shared cell)
a b c -> X
* > < -> <
> < * -> >
> b < -> X
* X * -> B
* B X -> <
X B * -> >
* > * -> B
* < * -> B
> b * -> >
> B * -> >
* b < -> <
* B < -> <

// Advance L rightward across a^p and R leftward across c^r
* L * -> A
* R * -> C
L a * -> L
* c R -> R

// Tick-1 seeding at walls and a|b, b|c boundaries
# a * -> L
* c # -> R
a b * -> >
* b c -> <""",
    ),
]

TASKS_BY_ID: dict[str, SyncCATask] = {t.id: t for t in TASKS}
REFERENCE_SOLUTIONS: dict[str, str] = {t.id: t.reference_solution for t in TASKS}


# ---------------------------------------------------------------------------
# Helpers & Custom Synchronized-Fire Execution Engine
# ---------------------------------------------------------------------------


def get_task(task_id: str) -> SyncCATask:
    """Return a Candidate R SyncCATask by its unique ID."""
    if task_id not in TASKS_BY_ID:
        raise KeyError(f"Unknown PotetoCA-Sync task id: {task_id!r}")
    return TASKS_BY_ID[task_id]


def _validate_sync_fire_input(input_str: str, max_steps: int) -> None:
    if not isinstance(input_str, str):
        raise ca.PotetoCAInputError(
            f"input_str must be a str, got {type(input_str).__name__}"
        )
    if len(input_str) < 1:
        raise ca.PotetoCAInputError(
            "input_str must be non-empty (tape length N >= 1)"
        )
    for idx, ch in enumerate(input_str):
        code = ord(ch)
        if not (33 <= code <= 126):
            raise ca.PotetoCAInputError(
                f"input_str[{idx}]={ch!r} (U+{code:04X}) is not visible ASCII (0x21..0x7E)"
            )
        if ch in ca.RESERVED_STATE_CHARS:
            raise ca.PotetoCAInputError(
                f"input_str[{idx}]={ch!r} is a reserved PotetoCA symbol (`#`, `*`, `=`)"
            )
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 0:
        raise ca.PotetoCAInputError(
            f"max_steps must be a non-negative int, got {max_steps!r}"
        )


def run_program_sync_fire(
    program: ca.CAProgram,
    input_str: str,
    max_steps: int,
) -> dict[str, Any]:
    """Simulate a pre-parsed ``CAProgram`` in ``sync_fire`` mode.

    Returns a dict with keys:
      - ``ok``: bool
      - ``error_type``: None on success, else ``DesynchronizedFire``,
        ``DidNotFire``, or ``PotetoCAStepLimitError``
      - ``error_message``: None on success, else descriptive message
      - ``actual``: tape string on fire/desync/did-not-fire, else None on timeout
      - ``fire_tick``: int tick T when all N cells fired, else None
      - ``ticks``: number of ticks simulated
    """
    _validate_sync_fire_input(input_str, max_steps)

    tape = list(input_str)
    n = len(tape)
    cache = program._cache
    lookup = program.lookup

    for tick in range(1, max_steps + 1):
        new_tape = [""] * n
        changed = False
        f_count = 0
        for i in range(n):
            left = ca.WALL if i == 0 else tape[i - 1]
            center = tape[i]
            right = ca.WALL if i == n - 1 else tape[i + 1]
            key = (left, center, right)
            nxt = cache.get(key)
            if nxt is None:
                nxt = lookup(left, center, right)
            new_tape[i] = nxt
            if nxt != center:
                changed = True
            if nxt == "F":
                f_count += 1

        if 0 < f_count < n:
            snap = "".join(new_tape)
            return {
                "ok": False,
                "error_type": "DesynchronizedFire",
                "error_message": (
                    f"Partial firing on tick {tick}: {f_count}/{n} cells entered 'F' "
                    f"(tape={snap!r})"
                ),
                "actual": snap,
                "fire_tick": None,
                "ticks": tick,
            }

        if f_count == n:
            snap = "".join(new_tape)
            return {
                "ok": True,
                "error_type": None,
                "error_message": None,
                "actual": snap,
                "fire_tick": tick,
                "ticks": tick,
            }

        if not changed:
            snap = "".join(new_tape)
            return {
                "ok": False,
                "error_type": "DidNotFire",
                "error_message": (
                    f"Reached fixed point at tick {tick} with 0/{n} cells in 'F' "
                    f"(tape={snap!r})"
                ),
                "actual": snap,
                "fire_tick": None,
                "ticks": tick,
            }

        tape = new_tape

    return {
        "ok": False,
        "error_type": "PotetoCAStepLimitError",
        "error_message": (
            f"Did not synchronize and fire within max_steps={max_steps} ticks "
            f"(tape length {n})"
        ),
        "actual": None,
        "fire_tick": None,
        "ticks": max_steps,
    }


def run_sync_fire(
    source: str,
    input_str: str,
    max_steps: int,
) -> dict[str, Any]:
    """Parse ``source`` and execute it in ``sync_fire`` mode on ``input_str``."""
    program = ca.parse_ca(source)
    return run_program_sync_fire(program=program, input_str=input_str, max_steps=max_steps)


# ---------------------------------------------------------------------------
# Study-01 / Study-02 Task Evaluator
# ---------------------------------------------------------------------------


def evaluate_task(
    task_id: str,
    source: str,
    include_hidden: bool = True,
) -> dict[str, Any]:
    """Evaluate a PotetoCA submission against a Candidate R task.

    Returns the standard Study-01 / Study-02 result schema:
      ``passed``, ``num_passed``, ``num_total``, ``error_type``,
      ``error_message``, ``first_failure``.
    On any failure (``passed == False``), ``error_type`` and ``error_message``
    are guaranteed to be non-empty strings (never ``None``).
    """
    task = get_task(task_id)
    tests = task.all_tests if include_hidden else task.public_tests
    num_total = len(tests)

    try:
        program = ca.parse_ca(source)
    except ca.PotetoCAError as err:
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": num_total,
            "error_type": type(err).__name__,
            "error_message": str(err),
            "first_failure": None,
        }

    num_passed = 0
    first_failure: dict[str, Any] | None = None

    for idx, (raw_args, expected) in enumerate(tests):
        if isinstance(raw_args, (tuple, list)) and len(raw_args) == 1:
            input_str = raw_args[0]
            args_snapshot = [input_str]
        else:
            err = ca.PotetoCAInputError(
                f"Test #{idx} must provide a 1-tuple `(input_str,)`, got {raw_args!r}"
            )
            if first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "args": list(raw_args) if isinstance(raw_args, (tuple, list)) else [raw_args],
                    "expected": expected,
                    "actual": None,
                    "error_type": type(err).__name__,
                    "error_message": str(err),
                }
            continue

        if not isinstance(input_str, str) or len(input_str) < 1:
            err = ca.PotetoCAInputError(
                f"Test #{idx} input_str must be a non-empty str, got {input_str!r}"
            )
            if first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "args": args_snapshot,
                    "expected": expected,
                    "actual": None,
                    "error_type": type(err).__name__,
                    "error_message": str(err),
                }
            continue

        per_test_limit = task.max_steps_fn(len(input_str))

        if task.mode == "sync_fire":
            try:
                sim = run_program_sync_fire(
                    program=program,
                    input_str=input_str,
                    max_steps=per_test_limit,
                )
            except ca.PotetoCAError as err:
                if first_failure is None:
                    first_failure = {
                        "test_index": idx,
                        "args": args_snapshot,
                        "expected": expected,
                        "actual": None,
                        "error_type": type(err).__name__,
                        "error_message": str(err),
                    }
                continue

            if sim["ok"] and sim["actual"] == expected:
                num_passed += 1
            elif first_failure is None:
                err_type = sim["error_type"] or "WrongAnswer"
                err_msg = (
                    sim["error_message"]
                    or f"Expected {expected!r}, got {sim['actual']!r}"
                )
                first_failure = {
                    "test_index": idx,
                    "args": args_snapshot,
                    "expected": expected,
                    "actual": sim["actual"],
                    "error_type": err_type,
                    "error_message": err_msg,
                }
        elif task.mode == "fixed_point":
            try:
                actual, _stats = ca.run_program_with_stats(
                    program=program,
                    input_str=input_str,
                    max_steps=per_test_limit,
                )
            except ca.PotetoCAError as err:
                if first_failure is None:
                    first_failure = {
                        "test_index": idx,
                        "args": args_snapshot,
                        "expected": expected,
                        "actual": None,
                        "error_type": type(err).__name__,
                        "error_message": str(err),
                    }
                continue

            if type(actual) is str and type(expected) is str and actual == expected:
                num_passed += 1
            elif first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "args": args_snapshot,
                    "expected": expected,
                    "actual": actual,
                    "error_type": "WrongAnswer",
                    "error_message": f"Expected {expected!r}, got {actual!r}",
                }
        else:
            raise ValueError(f"Unsupported evaluation mode: {task.mode!r}")

    passed = num_passed == num_total
    return {
        "passed": passed,
        "num_passed": num_passed,
        "num_total": num_total,
        "error_type": None if first_failure is None else first_failure["error_type"],
        "error_message": None if first_failure is None else first_failure["error_message"],
        "first_failure": first_failure,
    }


def build_task_prompt(task: SyncCATask) -> str:
    """Format a complete self-contained prompt for a Candidate R task."""
    examples_header = (
        "## Public Examples (Initial Tape -> Synchronized Fire Tape)"
        if task.mode == "sync_fire"
        else "## Public Examples (Initial Tape -> Final Fixed-Point Tape)"
    )
    examples = "\n".join(
        f"  Example {i}: {args[0]!r} -> {exp!r}"
        for i, (args, exp) in enumerate(task.public_tests, 1)
    )
    return (
        f"{POTETOCA_SPEC}\n\n"
        f"## Task: {task.title} (`{task.id}`)\n"
        f"**Tick budget**: `{task.tick_budget_desc}`\n\n"
        f"{task.description}\n\n"
        f"{examples_header}\n{examples}\n"
    )


def verify_all() -> dict[str, dict[str, Any]]:
    """Run every Candidate R reference solution against all its tests and collect stats."""
    report: dict[str, dict[str, Any]] = {}
    for task in TASKS:
        res = evaluate_task(task.id, task.reference_solution, include_hidden=True)
        max_ticks_used = 0
        num_states = 0
        num_rules = 0
        if res["passed"]:
            prog = ca.parse_ca(task.reference_solution)
            num_states = len(prog.states)
            num_rules = len(prog.rules)
            for (inp,), _exp in task.all_tests:
                limit = task.max_steps_fn(len(inp))
                if task.mode == "sync_fire":
                    sim = run_program_sync_fire(prog, inp, max_steps=limit)
                    max_ticks_used = max(max_ticks_used, int(sim["ticks"]))
                else:
                    _out, stats = ca.run_program_with_stats(prog, inp, max_steps=limit)
                    max_ticks_used = max(max_ticks_used, int(stats["ticks"]))
        report[task.id] = {
            **res,
            "mode": task.mode,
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
    "EvalMode",
    "SyncCATask",
    "TASKS",
    "TASKS_BY_ID",
    "REFERENCE_SOLUTIONS",
    "get_task",
    "run_program_sync_fire",
    "run_sync_fire",
    "evaluate_task",
    "build_task_prompt",
    "verify_all",
]
