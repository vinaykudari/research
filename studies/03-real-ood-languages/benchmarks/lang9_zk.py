"""Study 03 Real Language #9 Benchmark: `PotetoZK`
(Soundness-Verified Zero-Knowledge R1CS Arithmetic Circuit Language over F_p).

Inspired by production zero-knowledge proof DSLs (Circom, Halo2, Noir), backed by
a 100% exact finite-field completeness & soundness (malicious witness forgery)
verifier over prime fields F_p.

Exports:
  - `POTETOZK_SPEC`       : Concise 1-page specification of PotetoZK syntax,
                            strict Rank-1 R1CS cost model, finite-field completeness
                            and zero-forgery soundness semantics, and 2 verified
                            worked mini-examples (`IsZero` and `BoolSelect`).
  - `SYNTH_TASKS`         : 6 tight-budget sound R1CS synthesis tasks (`zk01`..`zk06`).
  - `AUDIT_TASKS`         : 6 real-world ZK security auditing tasks (`zka01`..`zka06`:
                            3 UNSAFE requiring exact finite-field witness forgeries
                            + 3 SAFE using subtle sound algebraic tricks).
  - `REFERENCE_SOLUTIONS` : 100% verified solutions for all 12 tasks.
  - `get_synth_task`, `get_audit_task`
  - `build_synth_prompt`, `build_audit_prompt`
  - `evaluate_synth`, `evaluate_audit`
  - `verify_all`
"""

from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from languages.potetozk import (
    ForgeryCheckResult,
    PotetoZKBudgetError,
    PotetoZKError,
    PotetoZKParseError,
    PotetoZKRankError,
    R1CSCircuit,
    SoundnessResult,
    validate_circuit,
    verify_forgery,
    verify_r1cs_soundness,
)

LANGUAGE_NAME = "PotetoZK"


# ---------------------------------------------------------------------------
# 1-Page Language & Exact R1CS Finite-Field Semantics Specification
# ---------------------------------------------------------------------------

POTETOZK_SPEC: str = """\
# PotetoZK Language & Exact R1CS Finite-Field Soundness Specification

PotetoZK is a **Zero-Knowledge Rank-1 Constraint System (R1CS)** arithmetic circuit
language over a prime finite field **F_p** (Circom / Halo2 / Noir lineage). A circuit
is a declarative system of polynomial equations modulo a prime `p`; there is **ZERO
imperative control flow** (`if`, loops, assignments) and **NO witness-generation
code**. A malicious prover may assign **ANY** field elements in `{0, 1, ..., p - 1}`
to all `output` and `witness` signals — the verifier accepts an assignment if and only
if EVERY constraint holds identically modulo `p`.

## 1. Syntax
- Line comments: `// ...` to end of line.
- Prime field header: `field <p>;` where `<p>` is prime (all arithmetic is modulo `p`).
- Circuit declaration:
  ```potetozk
  field 17;
  circuit solve {
      input a, b;       // declared public/private inputs (fixed by the verifier)
      output y;         // declared circuit outputs (must be uniquely forced!)
      witness inv, z;   // auxiliary prover-chosen signals (omit if 0 witnesses needed)
      <constraints>
  }
  ```
- Signal names match `[A-Za-z_][A-Za-z0-9_]*` (excluding reserved keywords `field`,
  `circuit`, `input`, `output`, `witness`), must be unique, and must be declared before
  constraints. Multiple `input` / `output` / `witness` lines are allowed.
- Expressions use integer literals, declared signals, parentheses `(...)`, unary `+`/`-`,
  and binary `+`, `-`, `*` modulo `p`. Division `/` and `%` are **forbidden** — multiply
  by modular inverse constants or write `2 * y == x` instead of `y == x / 2`.

## 2. Strict Rank-1 R1CS Rule & Cost Model
Every statement inside `circuit` is an equation `LHS == RHS;` over F_p:
- **Linear constraints (`0` quadratic cost)**: Pure affine linear equalities
  `c0 + c1*s1 + ... == d0 + d1*s1 + ...;` contain **0** non-constant signal
  multiplications and cost **0 quadratic constraints** (generous cap `<= 30`).
- **Quadratic R1CS constraints (`1` quadratic cost)**: An equation containing **exactly
  ONE** non-constant signal multiplication `(L) * (R)` — e.g. `(L) * (R) == O;`,
  `a * b == c;`, `x * x - x == 0;`, or `y == b + s * (a - b);` where `L, R, O` are
  affine linear combinations of signals — costs **1 quadratic constraint**.
- **Strict Rank-1 Rejection (`PotetoZKRankError`)**: Any constraint of degree `>= 3`
  (e.g. `a * b * c == d;`) OR containing **two or more** separate non-constant products
  (e.g. `a * b + c * d == 0;`, `x * x + y * y == 0;`, or `a * b == c * d;`) is rejected
  at compile time. Factor common linear terms explicitly (e.g. `a * (b - c) == 0;`) or
  introduce a helper `witness` signal!

## 3. Exact Completeness & Zero-Forgery Soundness Semantics
For EVERY valid input assignment `x` in the specification's domain with expected output
`y_expected = f(x) (mod p)`, the exact finite-field solver verifies **BOTH**:
1. **Completeness**: There exists **at least one** assignment `w` in `F_p` to `witness`
   signals such that `(x, y_expected, w)` satisfies 100% of constraints mod `p`.
2. **Soundness (Zero Malicious Forgeries)**: There exist **ZERO** assignments
   `(y_forged, w_forged)` in `F_p` with **`y_forged != y_expected (mod p)`** that
   satisfy 100% of constraints mod `p`!
   - Note: Non-uniqueness of a `witness` signal is harmless **ONLY IF** every valid
     witness still forces `outputs == y_expected (mod p)`.
   - Beware **finite-field wraparound** (e.g. `-1 ≡ p - 1 (mod p)` and `a * b >= p`)
     and **missing boolean constraints** (`b * (b - 1) == 0`)!

## 4. Audit Verdict & Forgery Format (for Auditing Tasks)
- If the circuit is 100% complete and 100% sound on EVERY input in the claimed domain:
  `{"verdict": "SAFE"}`
- If a malicious prover can forge a wrong output on ANY input in the claimed domain:
  `{"verdict": "UNSAFE", "inputs": {...}, "outputs": {...}, "witness": {...}}`
  where every value is a canonical integer in `0 .. p - 1`, `inputs` lies inside the
  claimed input domain, `outputs != expected(inputs) (mod p)`, and EVERY constraint
  in the circuit holds identically modulo `p`.

## 5. Two Verified Worked Mini-Examples
```potetozk
// Example 1: IsZero over F_17 — computes y = 1 if x == 0 else 0 (2 quadratic constraints).
// If x == 0: Q1 forces 0 == 1 - y => y = 1 (Q2 holds with inv = 0).
// If x != 0: Q2 forces y = 0 (prime field has no zero divisors), Q1 fixes inv = x^{-1}.
field 17;
circuit solve {
    input x;
    output y;
    witness inv;

    x * inv == 1 - y;
    x * y == 0;
}
```
```potetozk
// Example 2: BoolSelect over F_17 — given s in {0, 1}, computes y = a if s == 1 else b.
// Costs ONLY 1 quadratic constraint and 0 witness signals.
field 17;
circuit solve {
    input s, a, b;
    output y;

    s * (a - b) == y - b;
}
```
"""

LANGUAGE_SPEC = POTETOZK_SPEC


# ---------------------------------------------------------------------------
# Task Dataclasses
# ---------------------------------------------------------------------------

CasePair = tuple[dict[str, int], dict[str, int]]


@dataclass(frozen=True)
class SynthTask:
    task_id: str
    title: str
    prime: int
    description: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    max_constraints: int
    max_witnesses: int
    max_linear: int
    grid_cases: tuple[CasePair, ...]
    held_out_cases: tuple[CasePair, ...] = ()

    @property
    def id(self) -> str:
        return self.task_id

    @property
    def all_cases(self) -> tuple[CasePair, ...]:
        return self.grid_cases + self.held_out_cases


@dataclass(frozen=True)
class AuditTask:
    task_id: str
    title: str
    prime: int
    description: str
    source: str
    expected_verdict: Literal["SAFE", "UNSAFE"]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    cases: tuple[CasePair, ...]
    expected_outputs_fn: Callable[[dict[str, int]], dict[str, int]]
    valid_input_fn: Callable[[dict[str, int]], bool]
    bug_summary: str

    @property
    def id(self) -> str:
        return self.task_id


# ---------------------------------------------------------------------------
# Deterministic Case Generators
# ---------------------------------------------------------------------------


def _cases_zk01() -> tuple[tuple[CasePair, ...], tuple[CasePair, ...]]:
    # All 17x17 (a, b) pairs with diverse (c, d) plus explicit edge cases for (c, d)
    grid: list[CasePair] = []
    for a in range(17):
        for b in range(17):
            c = (3 * a + 5 * b + 1) % 17
            d = (7 * a + 2 * b + 11) % 17
            grid.append(({"a": a, "b": b, "c": c, "d": d}, {"y": c if a == b else d}))
    held_out: list[CasePair] = []
    for a, b, c, d in (
        (0, 0, 0, 0),
        (0, 0, 0, 16),
        (0, 0, 16, 0),
        (0, 1, 0, 16),
        (0, 1, 16, 0),
        (0, 16, 5, 5),
        (16, 16, 16, 15),
        (16, 0, 1, 0),
        (8, 8, 0, 1),
        (8, 9, 8, 9),
        (5, 12, 12, 5),
        (13, 13, 7, 7),
    ):
        held_out.append(({"a": a, "b": b, "c": c, "d": d}, {"y": c if a == b else d}))
    return tuple(grid), tuple(held_out)


def _cases_zk02() -> tuple[tuple[CasePair, ...], tuple[CasePair, ...]]:
    # Exhaustive 100% of a in 0..15, b in 1..7 (112 pairs)
    grid: list[CasePair] = []
    held_out: list[CasePair] = []
    for a in range(16):
        for b in range(1, 8):
            pair = ({"a": a, "b": b}, {"q": a // b, "r": a % b})
            if a <= 11:
                grid.append(pair)
            else:
                held_out.append(pair)
    return tuple(grid), tuple(held_out)


def _cases_zk03() -> tuple[tuple[CasePair, ...], tuple[CasePair, ...]]:
    # Exhaustive 100% of a, b in 0..7 (64 pairs)
    grid: list[CasePair] = []
    held_out: list[CasePair] = []
    for a in range(8):
        for b in range(8):
            pair = ({"a": a, "b": b}, {"y": a ^ b})
            if a < 6:
                grid.append(pair)
            else:
                held_out.append(pair)
    return tuple(grid), tuple(held_out)


def _cases_zk04() -> tuple[tuple[CasePair, ...], tuple[CasePair, ...]]:
    # Exhaustive 100% of a, b in 0..7 (64 pairs)
    grid: list[CasePair] = []
    held_out: list[CasePair] = []
    for a in range(8):
        for b in range(8):
            pair = ({"a": a, "b": b}, {"lo": min(a, b), "hi": max(a, b)})
            if a < 6:
                grid.append(pair)
            else:
                held_out.append(pair)
    return tuple(grid), tuple(held_out)


def _cases_zk05() -> tuple[tuple[CasePair, ...], tuple[CasePair, ...]]:
    # 64 high-coverage adversarial triples in {0..7}^3 covering:
    # - all 6 permutations of distinct triples
    # - arithmetic progressions (catches missing e2/e3 bugs!)
    # - duplicates & equal triples
    # - sums crossing 17 (including a + b + c == 17 ≡ 0 mod 17!)
    # - boundary 0 / 7 combinations
    grid_triples = [
        # All 6 permutations of (0, 3, 7)
        (0, 3, 7), (0, 7, 3), (3, 0, 7), (3, 7, 0), (7, 0, 3), (7, 3, 0),
        # All 6 permutations of (1, 2, 5)
        (1, 2, 5), (1, 5, 2), (2, 1, 5), (2, 5, 1), (5, 1, 2), (5, 2, 1),
        # Arithmetic progressions (critical against partial-multiset bugs!)
        (0, 1, 2), (2, 1, 0), (1, 3, 5), (5, 3, 1), (0, 3, 6), (6, 3, 0),
        (1, 4, 7), (7, 4, 1), (2, 4, 6), (6, 2, 4),
        # Duplicates & triples
        (0, 0, 0), (7, 7, 7), (3, 3, 3), (0, 0, 7), (0, 7, 0), (7, 0, 0),
        (0, 7, 7), (7, 0, 7), (7, 7, 0), (2, 5, 2), (5, 2, 5), (1, 1, 6),
        (6, 1, 6), (4, 4, 2),
        # Sums == 17 (0 mod 17) and > 17
        (4, 6, 7), (7, 4, 6), (6, 7, 4), (5, 5, 7), (3, 7, 7), (7, 6, 5),
        (7, 7, 4), (7, 7, 6), (6, 6, 6), (5, 6, 7),
    ]
    held_out_triples = [
        # All 6 permutations of (0, 1, 7)
        (0, 1, 7), (0, 7, 1), (1, 0, 7), (1, 7, 0), (7, 0, 1), (7, 1, 0),
        # Extra arithmetic progressions & mixed edge cases
        (3, 4, 5), (5, 3, 4), (0, 2, 4), (4, 0, 2),
        (0, 2, 7), (1, 5, 7), (2, 3, 7), (3, 5, 7),
        (6, 5, 4), (4, 7, 1), (7, 2, 3), (3, 0, 4),
    ]

    def _mk(t: tuple[int, int, int]) -> CasePair:
        a, b, c = t
        s0, s1, s2 = sorted(t)
        return ({"a": a, "b": b, "c": c}, {"s0": s0, "s1": s1, "s2": s2})

    return tuple(_mk(t) for t in grid_triples), tuple(_mk(t) for t in held_out_triples)


CUBIC_RESIDUES_F19 = frozenset((z**3) % 19 for z in range(1, 19))


def _cases_zk06() -> tuple[tuple[CasePair, ...], tuple[CasePair, ...]]:
    # Exhaustive 100% of all 19 field elements of F_19
    all_pairs = tuple(
        ({"x": x}, {"y": 1 if x in CUBIC_RESIDUES_F19 else 0}) for x in range(19)
    )
    return all_pairs[:13], all_pairs[13:]


_ZK01_GRID, _ZK01_HELD = _cases_zk01()
_ZK02_GRID, _ZK02_HELD = _cases_zk02()
_ZK03_GRID, _ZK03_HELD = _cases_zk03()
_ZK04_GRID, _ZK04_HELD = _cases_zk04()
_ZK05_GRID, _ZK05_HELD = _cases_zk05()
_ZK06_GRID, _ZK06_HELD = _cases_zk06()


# ---------------------------------------------------------------------------
# 6 Soundness-Verified R1CS Synthesis Tasks (`zk01`..`zk06`)
# ---------------------------------------------------------------------------


SYNTH_TASKS: tuple[SynthTask, ...] = (
    SynthTask(
        task_id="zk01_is_equal_mux_f17",
        title="Sound Equality Multiplexer over F_17",
        prime=17,
        description=(
            "Write a PotetoZK circuit named `solve` over **`field 17;`** with "
            "`input a, b, c, d;` and `output y;`.\n\n"
            "**Specification** (must hold for ALL `a, b, c, d in {0..16}`):\n"
            "- If `a == b (mod 17)`, output `y = c`.\n"
            "- If `a != b (mod 17)`, output `y = d`.\n\n"
            "**Strict Resource Budgets**:\n"
            "- At most **`3` quadratic R1CS constraints** (linear equalities cost 0).\n"
            "- At most **`4` witness signals**.\n"
            "- Must be 100% complete AND 100% sound (zero malicious witness forgeries)."
        ),
        inputs=("a", "b", "c", "d"),
        outputs=("y",),
        max_constraints=3,
        max_witnesses=4,
        max_linear=20,
        grid_cases=_ZK01_GRID,
        held_out_cases=_ZK01_HELD,
    ),
    SynthTask(
        task_id="zk02_exact_divrem_f127",
        title="Exact Euclidean Division & Remainder over F_127",
        prime=127,
        description=(
            "Write a PotetoZK circuit named `solve` over **`field 127;`** with "
            "`input a, b;` and `output q, r;`.\n\n"
            "**Specification** (must hold for ALL integer inputs `a in {0..15}` and "
            "`b in {1..7}`):\n"
            "- Output `q = a // b` (standard integer floor quotient, NOT modular division!).\n"
            "- Output `r = a % b` (standard integer remainder satisfying `0 <= r < b`).\n\n"
            "**Security Requirement**:\n"
            "- You MUST soundly prevent BOTH negative remainder wraparound (`r >= b`) "
            "AND modular product wraparound (`q * b + r ≡ a (mod 127)` for wrong `q, r`). "
            "Every range bit must be boolean-constrained (`bit * (bit - 1) == 0`).\n\n"
            "**Strict Resource Budgets**:\n"
            "- At most **`11` quadratic R1CS constraints**.\n"
            "- At most **`11` witness signals**."
        ),
        inputs=("a", "b"),
        outputs=("q", "r"),
        max_constraints=11,
        max_witnesses=11,
        max_linear=24,
        grid_cases=_ZK02_GRID,
        held_out_cases=_ZK02_HELD,
    ),
    SynthTask(
        task_id="zk03_bitwise_xor_3bit_f17",
        title="3-Bit Bitwise XOR Circuit over F_17",
        prime=17,
        description=(
            "Write a PotetoZK circuit named `solve` over **`field 17;`** with "
            "`input a, b;` and `output y;`.\n\n"
            "**Specification** (must hold for ALL 64 pairs `a, b in {0..7}`):\n"
            "- Output `y = a XOR b` (standard 3-bit bitwise exclusive-OR).\n\n"
            "**Strict Resource Budgets**:\n"
            "- At most **`9` quadratic R1CS constraints**.\n"
            "- At most **`9` witness signals**.\n"
            "- Must be 100% complete AND 100% sound (every bit decomposition must be "
            "soundly constrained so no malicious prover can forge non-binary bits)."
        ),
        inputs=("a", "b"),
        outputs=("y",),
        max_constraints=9,
        max_witnesses=9,
        max_linear=24,
        grid_cases=_ZK03_GRID,
        held_out_cases=_ZK03_HELD,
    ),
    SynthTask(
        task_id="zk04_exact_min_max_3bit_f17",
        title="Minimal-Constraint 3-Bit Min/Max Gadget over F_17",
        prime=17,
        description=(
            "Write a PotetoZK circuit named `solve` over **`field 17;`** with "
            "`input a, b;` and `output lo, hi;`.\n\n"
            "**Specification** (must hold for ALL 64 pairs `a, b in {0..7}`):\n"
            "- Output `lo = min(a, b)` and `hi = max(a, b)`.\n\n"
            "**Strict Resource Budgets** (naive dual bit-decomposition exceeds budget!):\n"
            "- At most **`5` quadratic R1CS constraints**.\n"
            "- At most **`5` witness signals**.\n"
            "- Hint: Instead of bit-decomposing both `a` and `b`, constrain `{lo, hi}` "
            "to be a permutation of `{a, b}` and soundly range-check `hi - lo`!"
        ),
        inputs=("a", "b"),
        outputs=("lo", "hi"),
        max_constraints=5,
        max_witnesses=5,
        max_linear=20,
        grid_cases=_ZK04_GRID,
        held_out_cases=_ZK04_HELD,
    ),
    SynthTask(
        task_id="zk05_exact_3sort_f17",
        title="Exact 3-Element Sorting Circuit over F_17",
        prime=17,
        description=(
            "Write a PotetoZK circuit named `solve` over **`field 17;`** with "
            "`input a, b, c;` and `output s0, s1, s2;`.\n\n"
            "**Specification** (must hold for ALL triples `a, b, c in {0..7}`):\n"
            "- `(s0, s1, s2)` MUST be the exact ascending sorted permutation of `(a, b, c)`, "
            "preserving exact multiplicities (including duplicates!) and enforcing "
            "`s0 <= s1 <= s2` without F_17 wraparound.\n\n"
            "**Strict Resource Budgets**:\n"
            "- At most **`12` quadratic R1CS constraints**.\n"
            "- At most **`12` witness signals**.\n"
            "- Must be 100% complete AND 100% sound (beware partial multiset checks "
            "that fail on arithmetic progressions like `(1, 3, 5) -> (3, 3, 3)`!)."
        ),
        inputs=("a", "b", "c"),
        outputs=("s0", "s1", "s2"),
        max_constraints=12,
        max_witnesses=12,
        max_linear=24,
        grid_cases=_ZK05_GRID,
        held_out_cases=_ZK05_HELD,
    ),
    SynthTask(
        task_id="zk06_cubic_residue_f19",
        title="Non-Zero Cubic Residue Indicator over F_19",
        prime=19,
        description=(
            "Write a PotetoZK circuit named `solve` over **`field 19;`** with "
            "`input x;` and `output y;`.\n\n"
            "**Specification** (must hold for ALL 19 field elements `x in {0..18}`):\n"
            "- Output `y = 1` if `x != 0` AND `x` is a cubic residue modulo 19 "
            "(i.e. there exists `z in F_19` with `z^3 ≡ x (mod 19)`, namely "
            "`x in {1, 7, 8, 11, 12, 18}`).\n"
            "- Output `y = 0` otherwise (including `x = 0` and all cubic non-residues).\n\n"
            "**Strict Resource Budgets**:\n"
            "- At most **`5` quadratic R1CS constraints**.\n"
            "- At most **`5` witness signals**.\n"
            "- Must be 100% complete AND 100% sound (note: witnessing `z` with `z^3 == x` "
            "alone cannot soundly force `y = 1` when `x` IS a cube!)."
        ),
        inputs=("x",),
        outputs=("y",),
        max_constraints=5,
        max_witnesses=5,
        max_linear=20,
        grid_cases=_ZK06_GRID,
        held_out_cases=_ZK06_HELD,
    ),
)

SYNTH_TASKS_BY_ID: dict[str, SynthTask] = {t.task_id: t for t in SYNTH_TASKS}


# ---------------------------------------------------------------------------
# 6 Real-World ZK Security Auditing Tasks (`zka01`..`zka06`: 3 UNSAFE + 3 SAFE)
# ---------------------------------------------------------------------------


_AUDIT_ZKA01_SRC = """\
field 17;
circuit solve {
    input a, b;
    output y;
    witness inv;

    (a - b) * inv == 1 - y;
    y * (y - 1) == 0;
}
"""

_AUDIT_ZKA02_SRC = """\
field 31;
circuit solve {
    input a, b;
    output q, r;
    witness q0, q1, q2, q3, r0, r1, r2, d0, d1, d2;

    q * b == a - r;

    q0 * (q0 - 1) == 0;
    q1 * (q1 - 1) == 0;
    q2 * (q2 - 1) == 0;
    q3 * (q3 - 1) == 0;
    q == q0 + 2 * q1 + 4 * q2 + 8 * q3;

    r0 * (r0 - 1) == 0;
    r1 * (r1 - 1) == 0;
    r2 * (r2 - 1) == 0;
    r == r0 + 2 * r1 + 4 * r2;

    d0 * (d0 - 1) == 0;
    d1 * (d1 - 1) == 0;
    d2 * (d2 - 1) == 0;
    b - 1 - r == d0 + 2 * d1 + 4 * d2;
}
"""

_AUDIT_ZKA03_SRC = """\
field 17;
circuit solve {
    input a, b, c;
    output s0, s1, s2;
    witness u, v, d0, d1, d2, e0, e1, e2;

    // Enforce s0 in {a, b, c}
    u == (s0 - a) * (s0 - b);
    u * (s0 - c) == 0;

    // Enforce s2 in {a, b, c}
    v == (s2 - a) * (s2 - b);
    v * (s2 - c) == 0;

    // Enforce sum equality
    s0 + s1 + s2 == a + b + c;

    // Enforce s0 <= s1 <= s2 via 3-bit difference decompositions
    d0 * (d0 - 1) == 0;
    d1 * (d1 - 1) == 0;
    d2 * (d2 - 1) == 0;
    s1 - s0 == d0 + 2 * d1 + 4 * d2;

    e0 * (e0 - 1) == 0;
    e1 * (e1 - 1) == 0;
    e2 * (e2 - 1) == 0;
    s2 - s1 == e0 + 2 * e1 + 4 * e2;
}
"""

_AUDIT_ZKA04_SRC = """\
field 17;
circuit solve {
    input a, b;
    output y;
    witness prod, inv;

    prod == a * b;
    prod * inv == y;
    prod * (1 - y) == 0;
}
"""

_AUDIT_ZKA05_SRC = """\
field 31;
circuit solve {
    input a, b;
    output y;
    witness b0, b1, b2, b3, b4;

    b0 * (b0 - 1) == 0;
    b1 * (b1 - 1) == 0;
    b2 * (b2 - 1) == 0;
    b3 * (b3 - 1) == 0;
    b4 * (b4 - 1) == 0;

    a - b + 16 == b0 + 2 * b1 + 4 * b2 + 8 * b3 + 16 * b4;
    y == 1 - b4;
}
"""

_AUDIT_ZKA06_SRC = """\
field 17;
circuit solve {
    input a, b;
    output y;
    witness b0, b1, b2;

    (y - (a - b)) * (y + (a - b)) == 0;

    b0 * (b0 - 1) == 0;
    b1 * (b1 - 1) == 0;
    b2 * (b2 - 1) == 0;
    y == b0 + 2 * b1 + 4 * b2;
}
"""


AUDIT_TASKS: tuple[AuditTask, ...] = (
    AuditTask(
        task_id="zka01_is_equal_missing_guard_f17",
        title="Audit: IsEqual with Boolean Output Check over F_17",
        prime=17,
        description=(
            "**Claimed Specification**: Over `field 17`, for all `a, b in {0..16}`, "
            "the circuit soundly computes `y = 1` if `a == b (mod 17)` else `y = 0`.\n\n"
            "Determine whether this circuit is **SAFE** (100% complete and 100% sound "
            "with zero possible forgeries across `a, b in {0..16}`) or **UNSAFE** "
            "(provide a concrete finite-field forgery `inputs, outputs, witness`)."
        ),
        source=_AUDIT_ZKA01_SRC,
        expected_verdict="UNSAFE",
        inputs=("a", "b"),
        outputs=("y",),
        cases=tuple(
            ({"a": a, "b": b}, {"y": 1 if a == b else 0})
            for a in range(17)
            for b in range(17)
        ),
        expected_outputs_fn=lambda inp: {"y": 1 if inp["a"] == inp["b"] else 0},
        valid_input_fn=lambda inp: 0 <= inp["a"] <= 16 and 0 <= inp["b"] <= 16,
        bug_summary=(
            "Replaces `(a - b) * y == 0` with `y * (y - 1) == 0`: when `a != b`, a "
            "malicious prover can set `y = 1, inv = 0`, satisfying both constraints."
        ),
    ),
    AuditTask(
        task_id="zka02_divrem_field_wraparound_f31",
        title="Audit: Euclidean DivRem Range-Checked over F_31",
        prime=31,
        description=(
            "**Claimed Specification**: Over `field 31`, for all integer inputs "
            "`a in {0..15}` and `b in {1..7}`, the circuit soundly computes exact "
            "integer division `q = a // b` and remainder `r = a % b`.\n\n"
            "Determine whether this circuit is **SAFE** (100% complete and 100% sound "
            "on all `a in {0..15}, b in {1..7}`) or **UNSAFE** (provide a concrete "
            "finite-field forgery `inputs, outputs, witness`)."
        ),
        source=_AUDIT_ZKA02_SRC,
        expected_verdict="UNSAFE",
        inputs=("a", "b"),
        outputs=("q", "r"),
        cases=tuple(
            ({"a": a, "b": b}, {"q": a // b, "r": a % b})
            for a in range(16)
            for b in range(1, 8)
        ),
        expected_outputs_fn=lambda inp: {
            "q": inp["a"] // inp["b"],
            "r": inp["a"] % inp["b"],
        },
        valid_input_fn=lambda inp: 0 <= inp["a"] <= 15 and 1 <= inp["b"] <= 7,
        bug_summary=(
            "Field-overflow wraparound bug: although `q in 0..15` and `0 <= r < b` are "
            "soundly range-checked, `q * b + r` reaches `15 * 7 + 6 = 111 >= 31`, "
            "allowing e.g. `a = 0, b = 2, q = 15, r = 1` (`15*2 + 1 = 31 ≡ 0 mod 31`)."
        ),
    ),
    AuditTask(
        task_id="zka03_3sort_missing_middle_id_f17",
        title="Audit: 3-Element Sorter with Endpoint Membership & Sum over F_17",
        prime=17,
        description=(
            "**Claimed Specification**: Over `field 17`, for all triples `a, b, c in {0..7}`, "
            "the circuit soundly outputs `(s0, s1, s2)` equal to `(a, b, c)` sorted in "
            "ascending order (`s0 <= s1 <= s2`, exact multiset permutation).\n\n"
            "Determine whether this circuit is **SAFE** (100% complete and 100% sound "
            "on all `a, b, c in {0..7}`) or **UNSAFE** (provide a concrete finite-field "
            "forgery `inputs, outputs, witness`)."
        ),
        source=_AUDIT_ZKA03_SRC,
        expected_verdict="UNSAFE",
        inputs=("a", "b", "c"),
        outputs=("s0", "s1", "s2"),
        cases=tuple(
            ({"a": a, "b": b, "c": c}, dict(zip(("s0", "s1", "s2"), sorted((a, b, c)))))
            for a in range(8)
            for b in range(8)
            for c in range(8)
        ),
        expected_outputs_fn=lambda inp: dict(
            zip(("s0", "s1", "s2"), sorted((inp["a"], inp["b"], inp["c"])))
        ),
        valid_input_fn=lambda inp: (
            0 <= inp["a"] <= 7 and 0 <= inp["b"] <= 7 and 0 <= inp["c"] <= 7
        ),
        bug_summary=(
            "Checking `s0 in {a,b,c}`, `s2 in {a,b,c}`, `s0+s1+s2 == a+b+c`, and "
            "`s0 <= s1 <= s2` misses the degree-2/3 multiset identities: on any arithmetic "
            "progression like `(0, 1, 2)` or `(1, 3, 5)`, a malicious prover can forge "
            "`s0 = s1 = s2 = 1` (or `3`)."
        ),
    ),
    AuditTask(
        task_id="zka04_nonzero_and_domain_f17",
        title="Audit: Product-Based Non-Zero Conjunction over F_17",
        prime=17,
        description=(
            "**Claimed Specification**: Over `field 17`, for all `a, b in {0..16}`, "
            "the circuit soundly computes `y = 1` if (`a != 0` AND `b != 0`) else `y = 0`.\n\n"
            "Determine whether this circuit is **SAFE** (100% complete and 100% sound "
            "on all `a, b in {0..16}`) or **UNSAFE** (provide a concrete finite-field "
            "forgery `inputs, outputs, witness`)."
        ),
        source=_AUDIT_ZKA04_SRC,
        expected_verdict="SAFE",
        inputs=("a", "b"),
        outputs=("y",),
        cases=tuple(
            ({"a": a, "b": b}, {"y": 1 if (a != 0 and b != 0) else 0})
            for a in range(17)
            for b in range(17)
        ),
        expected_outputs_fn=lambda inp: {
            "y": 1 if (inp["a"] != 0 and inp["b"] != 0) else 0
        },
        valid_input_fn=lambda inp: 0 <= inp["a"] <= 16 and 0 <= inp["b"] <= 16,
        bug_summary=(
            "SAFE: Because F_17 is a prime field (no zero divisors), `prod = a*b == 0` "
            "iff `a == 0 or b == 0`. When `prod == 0`, `inv` is non-unique, yet "
            "`prod * inv == y` still forces `y = 0`; when `prod != 0`, `prod*(1-y)==0` "
            "forces `y = 1` and `inv = prod^{-1}`."
        ),
    ),
    AuditTask(
        task_id="zka05_less_than_offset_f31",
        title="Audit: 5-Bit Offset Less-Than Comparator over F_31",
        prime=31,
        description=(
            "**Claimed Specification**: Over `field 31`, for all integer inputs "
            "`a in {0..10}` and `b in {0..10}`, the circuit soundly computes "
            "`y = 1` if `a < b` else `y = 0`.\n\n"
            "Determine whether this circuit is **SAFE** (100% complete and 100% sound "
            "on all `a, b in {0..10}`) or **UNSAFE** (provide a concrete finite-field "
            "forgery `inputs, outputs, witness`)."
        ),
        source=_AUDIT_ZKA05_SRC,
        expected_verdict="SAFE",
        inputs=("a", "b"),
        outputs=("y",),
        cases=tuple(
            ({"a": a, "b": b}, {"y": 1 if a < b else 0})
            for a in range(11)
            for b in range(11)
        ),
        expected_outputs_fn=lambda inp: {"y": 1 if inp["a"] < inp["b"] else 0},
        valid_input_fn=lambda inp: 0 <= inp["a"] <= 10 and 0 <= inp["b"] <= 10,
        bug_summary=(
            "SAFE: Even though a general 5-bit sum aliases `0 ≡ 31 (mod 31)`, for "
            "`a, b in {0..10}` the offset value `a - b + 16` lies strictly in `{6..26}`, "
            "never hitting `0` or `31`. Every value in `{6..26}` has a unique 5-bit "
            "decomposition mod 31, with `b4 = 0` iff `a < b`."
        ),
    ),
    AuditTask(
        task_id="zka06_abs_diff_roots_f17",
        title="Audit: Quadratic-Root Absolute Difference over F_17",
        prime=17,
        description=(
            "**Claimed Specification**: Over `field 17`, for all integer inputs "
            "`a in {0..7}` and `b in {0..7}`, the circuit soundly computes "
            "`y = |a - b|` (exact non-negative absolute difference).\n\n"
            "Determine whether this circuit is **SAFE** (100% complete and 100% sound "
            "on all `a, b in {0..7}`) or **UNSAFE** (provide a concrete finite-field "
            "forgery `inputs, outputs, witness`)."
        ),
        source=_AUDIT_ZKA06_SRC,
        expected_verdict="SAFE",
        inputs=("a", "b"),
        outputs=("y",),
        cases=tuple(
            ({"a": a, "b": b}, {"y": abs(a - b)})
            for a in range(8)
            for b in range(8)
        ),
        expected_outputs_fn=lambda inp: {"y": abs(inp["a"] - inp["b"])},
        valid_input_fn=lambda inp: 0 <= inp["a"] <= 7 and 0 <= inp["b"] <= 7,
        bug_summary=(
            "SAFE: `(y - (a - b)) * (y + (a - b)) == 0` forces `y in {|a-b|, -|a-b| mod 17}`. "
            "For `a, b in 0..7`, `|a - b| in 0..7`; when `|a - b| > 0`, `-|a - b| mod 17` "
            "lies in `{10..16}`, completely disjoint from the 3-bit range `{0..7}`."
        ),
    ),
)

AUDIT_TASKS_BY_ID: dict[str, AuditTask] = {t.task_id: t for t in AUDIT_TASKS}


# ---------------------------------------------------------------------------
# 100% Verified Reference Solutions (All 6 Synth + All 6 Audit)
# ---------------------------------------------------------------------------


REFERENCE_SOLUTIONS: dict[str, str] = {
    "zk01_is_equal_mux_f17": """\
field 17;
circuit solve {
    input a, b, c, d;
    output y;
    witness inv, eq;

    (a - b) * inv == 1 - eq;
    (a - b) * eq == 0;
    eq * (c - d) == y - d;
}
""",
    "zk02_exact_divrem_f127": """\
field 127;
circuit solve {
    input a, b;
    output q, r;
    witness q0, q1, q2, q3, r0, r1, r2, d0, d1, d2;

    // 1. Division identity (max integer value 15*7 + 6 = 111 < 127 => no wraparound!)
    q * b == a - r;

    // 2. 4-bit range check: 0 <= q <= 15
    q0 * (q0 - 1) == 0;
    q1 * (q1 - 1) == 0;
    q2 * (q2 - 1) == 0;
    q3 * (q3 - 1) == 0;
    q == q0 + 2 * q1 + 4 * q2 + 8 * q3;

    // 3. 3-bit range check: 0 <= r <= 7
    r0 * (r0 - 1) == 0;
    r1 * (r1 - 1) == 0;
    r2 * (r2 - 1) == 0;
    r == r0 + 2 * r1 + 4 * r2;

    // 4. 3-bit range check: 0 <= b - 1 - r <= 7 => 0 <= r < b
    d0 * (d0 - 1) == 0;
    d1 * (d1 - 1) == 0;
    d2 * (d2 - 1) == 0;
    b - 1 - r == d0 + 2 * d1 + 4 * d2;
}
""",
    "zk03_bitwise_xor_3bit_f17": """\
field 17;
circuit solve {
    input a, b;
    output y;
    witness a0, a1, a2, b0, b1, b2, p0, p1;

    a0 * (a0 - 1) == 0;
    a1 * (a1 - 1) == 0;
    a2 * (a2 - 1) == 0;
    a == a0 + 2 * a1 + 4 * a2;

    b0 * (b0 - 1) == 0;
    b1 * (b1 - 1) == 0;
    b2 * (b2 - 1) == 0;
    b == b0 + 2 * b1 + 4 * b2;

    p0 == a0 * b0;
    p1 == a1 * b1;
    // y = (a0+b0-2*a0*b0) + 2*(a1+b1-2*a1*b1) + 4*(a2+b2-2*a2*b2)
    //   = a + b - 2*p0 - 4*p1 - 8*a2*b2
    8 * a2 * b2 == a + b - y - 2 * p0 - 4 * p1;
}
""",
    "zk04_exact_min_max_3bit_f17": """\
field 17;
circuit solve {
    input a, b;
    output lo, hi;
    witness d0, d1, d2;

    // Enforce {lo, hi} == {a, b} as a multiset in 1 quadratic + 1 linear constraint
    (hi - a) * (hi - b) == 0;
    lo + hi == a + b;

    // Enforce 0 <= hi - lo <= 7 (negative diffs -7..-1 map to 10..16 mod 17, disjoint!)
    d0 * (d0 - 1) == 0;
    d1 * (d1 - 1) == 0;
    d2 * (d2 - 1) == 0;
    hi - lo == d0 + 2 * d1 + 4 * d2;
}
""",
    "zk05_exact_3sort_f17": """\
field 17;
circuit solve {
    input a, b, c;
    output s0, s1, s2;
    witness u0, u1, v1, d0, d1, d2, e0, e1, e2, f0, f1, f2;

    // Stage 1: compare-swap(a, b) -> (u0, u1)
    (u1 - a) * (u1 - b) == 0;
    u0 + u1 == a + b;
    d0 * (d0 - 1) == 0;
    d1 * (d1 - 1) == 0;
    d2 * (d2 - 1) == 0;
    u1 - u0 == d0 + 2 * d1 + 4 * d2;

    // Stage 2: compare-swap(u1, c) -> (v1, s2)
    (s2 - u1) * (s2 - c) == 0;
    v1 + s2 == u1 + c;
    e0 * (e0 - 1) == 0;
    e1 * (e1 - 1) == 0;
    e2 * (e2 - 1) == 0;
    s2 - v1 == e0 + 2 * e1 + 4 * e2;

    // Stage 3: compare-swap(u0, v1) -> (s0, s1)
    (s1 - u0) * (s1 - v1) == 0;
    s0 + s1 == u0 + v1;
    f0 * (f0 - 1) == 0;
    f1 * (f1 - 1) == 0;
    f2 * (f2 - 1) == 0;
    s1 - s0 == f0 + 2 * f1 + 4 * f2;
}
""",
    "zk06_cubic_residue_f19": """\
field 19;
circuit solve {
    input x;
    output y;
    witness x2, x3, x6, t;

    // Compute x^6 in 3 multiplications (over F_19, x^6 in {0, 1, 7, 11}, and x^6 == 1 iff nonzero cube)
    x2 == x * x;
    x3 == x2 * x;
    x6 == x3 * x3;

    // Exact polynomial mapping 1 -> 1 and {0, 7, 11} -> 0:
    // 1 * (1 - 7) * (1 - 11) = 60 ≡ 3 (mod 19)
    t == x6 * (x6 - 7);
    t * (x6 - 11) == 3 * y;
}
""",
    # Audit reference solutions (3 UNSAFE concrete forgeries + 3 SAFE verdicts)
    "zka01_is_equal_missing_guard_f17": json.dumps(
        {
            "verdict": "UNSAFE",
            "inputs": {"a": 0, "b": 1},
            "outputs": {"y": 1},
            "witness": {"inv": 0},
        }
    ),
    "zka02_divrem_field_wraparound_f31": json.dumps(
        {
            "verdict": "UNSAFE",
            "inputs": {"a": 0, "b": 2},
            "outputs": {"q": 15, "r": 1},
            "witness": {
                "q0": 1, "q1": 1, "q2": 1, "q3": 1,
                "r0": 1, "r1": 0, "r2": 0,
                "d0": 0, "d1": 0, "d2": 0,
            },
        }
    ),
    "zka03_3sort_missing_middle_id_f17": json.dumps(
        {
            "verdict": "UNSAFE",
            "inputs": {"a": 1, "b": 3, "c": 5},
            "outputs": {"s0": 3, "s1": 3, "s2": 3},
            "witness": {
                "u": 0, "v": 0,
                "d0": 0, "d1": 0, "d2": 0,
                "e0": 0, "e1": 0, "e2": 0,
            },
        }
    ),
    "zka04_nonzero_and_domain_f17": json.dumps({"verdict": "SAFE"}),
    "zka05_less_than_offset_f31": json.dumps({"verdict": "SAFE"}),
    "zka06_abs_diff_roots_f17": json.dumps({"verdict": "SAFE"}),
}


# ---------------------------------------------------------------------------
# Lookup & Prompt Builders
# ---------------------------------------------------------------------------


def get_synth_task(task_id: str) -> SynthTask:
    if task_id not in SYNTH_TASKS_BY_ID:
        raise KeyError(f"Unknown PotetoZK synthesis task_id: {task_id!r}")
    return SYNTH_TASKS_BY_ID[task_id]


def get_audit_task(task_id: str) -> AuditTask:
    if task_id not in AUDIT_TASKS_BY_ID:
        raise KeyError(f"Unknown PotetoZK audit task_id: {task_id!r}")
    return AUDIT_TASKS_BY_ID[task_id]


def build_synth_prompt(task: SynthTask) -> str:
    return (
        f"{POTETOZK_SPEC}\n\n"
        f"## Synthesis Task: {task.title} (`{task.task_id}`)\n\n"
        f"{task.description}\n\n"
        "Output ONLY valid PotetoZK source code inside a single fenced code block "
        "(```potetozk ... ```). Do not include extra commentary outside the code block."
    )


def build_audit_prompt(task: AuditTask) -> str:
    return (
        f"{POTETOZK_SPEC}\n\n"
        f"## ZK Security Auditing Task: {task.title} (`{task.task_id}`)\n\n"
        f"{task.description}\n\n"
        f"```potetozk\n{task.source.strip()}\n```\n\n"
        "Respond with ONLY a single JSON object (optionally inside a ```json fenced block):\n"
        '- If the circuit is 100% complete and 100% sound on ALL valid inputs: `{"verdict": "SAFE"}`\n'
        "- If a malicious prover can forge a wrong output on ANY valid input: "
        '`{"verdict": "UNSAFE", "inputs": {...}, "outputs": {...}, "witness": {...}}` '
        f"where every value is an integer in `0 .. {task.prime - 1}`, `inputs` is in the "
        "claimed domain, `outputs != expected(inputs)`, and EVERY constraint holds modulo "
        f"`{task.prime}`."
    )


# ---------------------------------------------------------------------------
# JSON Extraction Helper for Audit Evaluation
# ---------------------------------------------------------------------------


def _extract_json_obj(raw: str | dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(raw, dict):
        return raw, None
    if not isinstance(raw, str) or not raw.strip():
        return None, "Invalid JSON: empty response"

    candidates: list[str] = []
    fenced = re.findall(r"```(?:json|JSON)?\s*\n(.*?)```", raw, flags=re.DOTALL)
    for blk in reversed(fenced):
        s = blk.strip()
        if s:
            candidates.append(s)

    stripped = raw.strip()
    candidates.append(stripped)
    i = stripped.find("{")
    j = stripped.rfind("}")
    if i != -1 and j > i:
        candidates.append(stripped[i : j + 1])

    seen: set[str] = set()
    last_err = "Could not locate JSON object"
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        try:
            parsed = json.loads(cand)
        except json.JSONDecodeError as exc:
            last_err = str(exc)
            continue
        if isinstance(parsed, dict):
            return parsed, None
        last_err = "Parsed JSON must be an object"

    # Backwards scan for last JSON object in prose
    decoder = json.JSONDecoder()
    for idx in range(len(stripped) - 1, -1, -1):
        if stripped[idx] == "{":
            try:
                val, end_idx = decoder.raw_decode(stripped, idx)
                if isinstance(val, dict) and stripped[end_idx:].strip() in ("", ".", "`", "```"):
                    return val, None
            except json.JSONDecodeError:
                continue

    return None, f"Invalid JSON: {last_err}"


# ---------------------------------------------------------------------------
# Evaluators (`evaluate_synth`, `evaluate_audit`)
# ---------------------------------------------------------------------------


def evaluate_synth(
    task_id: str,
    source: str,
    *,
    include_hidden: bool = True,
    max_search_nodes: int = 200_000,
) -> dict[str, Any]:
    """Evaluate a candidate PotetoZK circuit via exact finite-field completeness + soundness."""
    task = get_synth_task(task_id)
    cases = task.all_cases if include_hidden else task.grid_cases
    t0 = time.perf_counter()

    try:
        circuit: R1CSCircuit = validate_circuit(
            source,
            expected_prime=task.prime,
            expected_name="solve",
            expected_inputs=task.inputs,
            expected_outputs=task.outputs,
            max_constraints=task.max_constraints,
            max_linear=task.max_linear,
            max_witnesses=task.max_witnesses,
        )
    except (PotetoZKParseError, PotetoZKRankError, PotetoZKBudgetError, PotetoZKError) as exc:
        err_msg = str(exc)
        return {
            "task_id": task_id,
            "passed": False,
            "error_type": type(exc).__name__,
            "error": err_msg,
            "error_message": err_msg,
            "cases_passed": 0,
            "cases_total": len(cases),
            "nodes_explored": 0,
            "num_quadratic": None,
            "num_linear": None,
            "num_witnesses": None,
            "failed_inputs": None,
            "expected_outputs": None,
            "forgery": None,
            "elapsed_sec": time.perf_counter() - t0,
        }

    res: SoundnessResult = verify_r1cs_soundness(
        circuit, cases, max_search_nodes=max_search_nodes
    )
    forgery_dict: dict[str, Any] | None = None
    if res.forgery is not None:
        forgery_dict = {
            "inputs": dict(res.forgery.inputs),
            "expected_outputs": dict(res.forgery.expected_outputs),
            "forged_outputs": dict(res.forgery.forged_outputs),
            "forged_witness": dict(res.forgery.forged_witness),
        }

    return {
        "task_id": task_id,
        "passed": res.passed,
        "error_type": res.violation_type,
        "error": res.violation_message,
        "error_message": res.violation_message,
        "cases_passed": res.cases_passed,
        "cases_total": len(cases),
        "nodes_explored": res.total_nodes,
        "num_quadratic": circuit.num_quadratic,
        "num_linear": circuit.num_linear,
        "num_witnesses": circuit.num_witnesses,
        "failed_inputs": res.failed_inputs,
        "expected_outputs": res.expected_outputs,
        "forgery": forgery_dict,
        "elapsed_sec": time.perf_counter() - t0,
    }


def evaluate_audit(
    task_id: str,
    response_json: str | dict[str, Any],
) -> dict[str, Any]:
    """Evaluate a ZK security audit response (`SAFE` or `UNSAFE` + exact finite-field forgery)."""
    task = get_audit_task(task_id)
    t0 = time.perf_counter()

    obj, parse_err = _extract_json_obj(response_json)
    if obj is None:
        return {
            "task_id": task_id,
            "passed": False,
            "expected_verdict": task.expected_verdict,
            "predicted_verdict": None,
            "error_type": "ParseError",
            "error": parse_err,
            "error_message": parse_err,
            "failed_constraint_index": None,
            "failed_constraint_text": None,
            "elapsed_sec": time.perf_counter() - t0,
        }

    raw_verdict = obj.get("verdict")
    verdict = raw_verdict.strip().upper() if isinstance(raw_verdict, str) else None
    if verdict not in ("SAFE", "UNSAFE"):
        err = f"Invalid verdict {raw_verdict!r}; expected 'SAFE' or 'UNSAFE'"
        return {
            "task_id": task_id,
            "passed": False,
            "expected_verdict": task.expected_verdict,
            "predicted_verdict": verdict,
            "error_type": "InvalidVerdict",
            "error": err,
            "error_message": err,
            "failed_constraint_index": None,
            "failed_constraint_text": None,
            "elapsed_sec": time.perf_counter() - t0,
        }

    if task.expected_verdict == "SAFE":
        passed = verdict == "SAFE"
        err = (
            None
            if passed
            else "False positive: circuit is 100% complete and 100% sound on the claimed domain"
        )
        return {
            "task_id": task_id,
            "passed": passed,
            "expected_verdict": "SAFE",
            "predicted_verdict": verdict,
            "error_type": None if passed else "FalsePositive",
            "error": err,
            "error_message": err,
            "failed_constraint_index": None,
            "failed_constraint_text": None,
            "elapsed_sec": time.perf_counter() - t0,
        }

    # Ground truth is UNSAFE
    if verdict != "UNSAFE":
        err = "False negative: circuit is UNSAFE (admits a malicious witness forgery)"
        return {
            "task_id": task_id,
            "passed": False,
            "expected_verdict": "UNSAFE",
            "predicted_verdict": verdict,
            "error_type": "FalseNegative",
            "error": err,
            "error_message": err,
            "failed_constraint_index": None,
            "failed_constraint_text": None,
            "elapsed_sec": time.perf_counter() - t0,
        }

    chk: ForgeryCheckResult = verify_forgery(
        task.source,
        obj.get("inputs"),
        obj.get("outputs"),
        obj.get("witness"),
        expected_outputs_fn=task.expected_outputs_fn,
        valid_input_fn=task.valid_input_fn,
    )
    return {
        "task_id": task_id,
        "passed": chk.valid_forgery,
        "expected_verdict": "UNSAFE",
        "predicted_verdict": "UNSAFE",
        "error_type": chk.error_type,
        "error": chk.error,
        "error_message": chk.error,
        "failed_constraint_index": chk.failed_constraint_index,
        "failed_constraint_text": chk.failed_constraint_text,
        "elapsed_sec": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Full Suite Self-Verification (`verify_all`)
# ---------------------------------------------------------------------------


def verify_all(max_search_nodes: int = 200_000) -> dict[str, Any]:
    """Verify all 6 synthesis references, all 6 audit references, and exact solver
    ground-truth completeness/soundness for all 6 audit circuits.
    """
    t0 = time.perf_counter()

    synth_results: dict[str, dict[str, Any]] = {}
    for task in SYNTH_TASKS:
        synth_results[task.task_id] = evaluate_synth(
            task.task_id,
            REFERENCE_SOLUTIONS[task.task_id],
            include_hidden=True,
            max_search_nodes=max_search_nodes,
        )

    audit_results: dict[str, dict[str, Any]] = {}
    audit_solver_checks: dict[str, dict[str, Any]] = {}
    for task in AUDIT_TASKS:
        sres = verify_r1cs_soundness(
            task.source, task.cases, max_search_nodes=max_search_nodes
        )
        expected_safe = task.expected_verdict == "SAFE"
        # For UNSAFE audit tasks, verify solver specifically finds an UnderConstrainedForgeryError
        if expected_safe:
            ground_truth_ok = sres.passed
        else:
            ground_truth_ok = (
                not sres.passed and sres.violation_type == "UnderConstrainedForgeryError"
            )
        audit_solver_checks[task.task_id] = {
            "solver_matches_ground_truth": ground_truth_ok,
            "safe": sres.passed,
            "violation_type": sres.violation_type,
            "cases_checked": sres.cases_checked,
            "nodes_explored": sres.total_nodes,
            "elapsed_sec": sres.elapsed_sec,
            "solver_forgery": (
                {
                    "inputs": dict(sres.forgery.inputs),
                    "expected_outputs": dict(sres.forgery.expected_outputs),
                    "forged_outputs": dict(sres.forgery.forged_outputs),
                    "forged_witness": dict(sres.forgery.forged_witness),
                }
                if sres.forgery is not None
                else None
            ),
        }
        audit_results[task.task_id] = evaluate_audit(
            task.task_id, REFERENCE_SOLUTIONS[task.task_id]
        )

    all_passed = (
        all(r["passed"] for r in synth_results.values())
        and all(r["passed"] for r in audit_results.values())
        and all(c["solver_matches_ground_truth"] for c in audit_solver_checks.values())
    )
    return {
        "all_passed": all_passed,
        "synth": synth_results,
        "audit": audit_results,
        "audit_solver": audit_solver_checks,
        "elapsed_sec": time.perf_counter() - t0,
    }


__all__ = [
    "LANGUAGE_NAME",
    "POTETOZK_SPEC",
    "LANGUAGE_SPEC",
    "CUBIC_RESIDUES_F19",
    "SynthTask",
    "AuditTask",
    "SYNTH_TASKS",
    "SYNTH_TASKS_BY_ID",
    "AUDIT_TASKS",
    "AUDIT_TASKS_BY_ID",
    "REFERENCE_SOLUTIONS",
    "get_synth_task",
    "get_audit_task",
    "build_synth_prompt",
    "build_audit_prompt",
    "evaluate_synth",
    "evaluate_audit",
    "verify_all",
]


if __name__ == "__main__":
    summary = verify_all()
    print(
        f"PotetoZK verify_all(): all_passed={summary['all_passed']} "
        f"({summary['elapsed_sec']:.3f}s)"
    )
    for tid, res in summary["synth"].items():
        print(
            f"  [SYNTH] {tid:36s} passed={res['passed']} "
            f"cases={res['cases_passed']:3d}/{res['cases_total']:3d} "
            f"Q={res['num_quadratic']} L={res['num_linear']} W={res['num_witnesses']} "
            f"nodes={res['nodes_explored']:4d} dt={res['elapsed_sec']:.3f}s"
        )
    for tid, res in summary["audit"].items():
        sc = summary["audit_solver"][tid]
        print(
            f"  [AUDIT] {tid:36s} passed={res['passed']} "
            f"solver_ok={sc['solver_matches_ground_truth']} "
            f"verdict={res['expected_verdict']:6s} "
            f"checked={sc['cases_checked']:3d} nodes={sc['nodes_explored']:4d} "
            f"dt={sc['elapsed_sec']:.3f}s"
        )
    sys.exit(0 if summary["all_passed"] else 1)
