"""Study 03 Real Language #7 Benchmark: `PotetoChem`
(Population Protocols & Rate-Independent Chemical Reaction Networks).

Inspired by Angluin's Population Protocols (2004/2006) and Winfree-Soloveichik-Doty
Rate-Independent DNA Chemical Reaction Networks (CRNs), backed by an exact
multiset-BFS + iterative Tarjan-SCC stable-consensus and confluence model checker.

Exports:
  - `POTETOCHEM_SPEC`     : 1-page complete specification of PotetoChem syntax,
                            CRN confluence semantics, 2-in/2-out Population Protocol
                            stable-consensus semantics, why zero-testing is physically
                            impossible, and 2 verified worked mini-examples.
  - `SYNTH_TASKS`         : 6 real synthesis tasks (`pc01`..`pc06`), each verified
                            over 100% of schedules across a full input grid PLUS
                            held-out larger unseen inputs.
  - `VERIFY_TASKS`        : 6 adversarial verification tasks (`pcv01`..`pcv06`:
                            3 SAFE + 3 UNSAFE requiring exact `(init, trace)`
                            firing sequences into a wrong terminal state / bad bottom SCC).
  - `REFERENCE_SOLUTIONS` : 100% verified solutions for all 12 tasks.
  - `get_synth_task`, `get_verify_task`
  - `build_synth_prompt`, `build_verify_prompt`
  - `evaluate_synth`, `evaluate_verify`
  - `verify_all`
"""

from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from languages.potetochem import (
    ChemProgram,
    ModelCheckResult,
    PotetoChemBudgetError,
    PotetoChemError,
    PotetoChemParseError,
    model_check_crn,
    model_check_population,
    replay_trace,
    validate_program,
)

LANGUAGE_NAME = "PotetoChem"


# ---------------------------------------------------------------------------
# 1-Page Language & Exact Operational Semantics Specification
# ---------------------------------------------------------------------------

POTETOCHEM_SPEC: str = """\
# PotetoChem Language & Exact Multiset Operational Semantics Specification

PotetoChem is a programming language for **Rate-Independent Chemical Reaction Networks
(CRNs)** and **Population Protocols** (Angluin / Winfree-Soloveichik-Doty molecular
computing). A system state is an unordered **multiset** of non-negative integer molecule
counts over declared species. There is **ZERO control flow**, **ZERO global clock**,
**ZERO execution-order guarantee**, and **ZERO zero-testing** (`count(X) == 0` is
physically illegal — a reaction can trigger ONLY on the *presence* of its reactants,
never on the *absence* of any species!).

## 1. Syntax
- Line comments: `// ...` to end of line.
- Species declaration (all species used anywhere MUST be declared; names match
  `[A-Za-z_][A-Za-z0-9_]*`, excluding reserved words `species`, `output`, `reactions`,
  `YES`, `NO`):
    `species A, B, Y, N;`
- Output vote declarations (**Population Protocol mode ONLY**; omit in CRN mode):
    `output YES: A, Y;`
    `output NO: B, N;`
  Every declared species must appear in **exactly one** of `output YES:` or `output NO:`.
- Reactions block (each reaction ends with `;` and is **0-indexed** in written order):
    ```
    reactions {
        A + B -> Y + N;    // index 0
        2 A + B -> C;      // index 1  (space between coefficient and species)
        D + Y -> 0;        // index 2  (`0` denotes the empty product / annihilation)
    }
    ```
  Repeating a species (`A + A -> ...`) is equivalent to a coefficient (`2 A -> ...`).
  A reaction `LHS -> RHS` is **enabled** in state `s` iff `s[X] >= LHS[X]` for every
  reactant `X`. Firing it atomically replaces `s` with `s - LHS + RHS`.

## 2. Mode 1: Rate-Independent Terminating CRNs (`mode = "crn"`)
- **Stoichiometry rule**: Every reaction must satisfy `1 <= sum(LHS) <= 3` and
  `0 <= sum(RHS) <= 3`. No `output YES/NO` block is allowed.
- **Exact correctness** from initial multiset `s0` for output species `Y` and expected
  integer count `expected_y` (verified by exhaustive multiset-BFS + Tarjan SCC):
  1. **Zero divergence**: Total molecule count and reachable states remain bounded.
  2. **Zero livelock**: Every Bottom (Terminal) SCC of the reachable state graph is a
     single deadlocked state with **0 enabled reactions** (no cycles or self-loops).
  3. **100% confluence**: Every terminal state has `state[Y] == expected_y`, regardless
     of firing order or reaction rates!

## 3. Mode 2: 2-in/2-out Population Protocols (`mode = "population"`)
- **Strict conservation rule**: EVERY reaction MUST be strictly bimolecular and
  mass-conserving: **`sum(LHS) == 2` AND `sum(RHS) == 2`** (zero creation, zero
  annihilation, zero unimolecular `A -> B`, zero 3-molecule catalysts, zero fan-out!).
- Total population `N = sum(s0) >= 1` is invariant across all transitions.
- **Exact stable-consensus correctness** for `expected` (`"YES"` or `"NO"`) across
  100% of fair pairwise meeting schedules (verified by exhaustive BFS + Tarjan SCC):
  - Every **Bottom (Terminal) SCC** (an SCC with 0 outgoing edges to any other SCC)
    must consist **SOLELY of 100%-unanimous `expected` states** — i.e., ZERO molecules
    of any species mapped to the opposite vote exist in ANY state of ANY bottom SCC!
  - Transient oscillations or transient wrong votes are fine ONLY if every fair
    schedule inevitably escapes into a permanently unanimous `expected` bottom SCC.

## 4. Counterexample Format (for Verification Tasks)
- Return `{"verdict": "SAFE"}` if the claim holds across 100% of inputs and schedules.
- Return `{"verdict": "UNSAFE", "init": {"A": ..., "B": ...}, "trace": [r0, r1, ...]}`
  where `init` is an input multiset in the claimed domain and `trace` is a 0-indexed
  sequence of legally enabled reaction indices that reaches a **wrong terminal state
  or livelock** (CRN mode) or enters a **bad bottom SCC** containing a wrong or
  mixed-vote state (Population Protocol mode).

## 5. Two Verified Worked Mini-Examples
```potetochem
// Example 1 (Rate-Independent CRN): Computes Y = min(a, b) from A=a, B=b.
// No zero-test is needed: each firing pairs 1 A with 1 B until min(a, b) firings
// exhaust the smaller pool, terminating confluently with Y == min(a, b).
species A, B, Y;
reactions {
    A + B -> Y;
}
```
```potetochem
// Example 2 (2-in/2-out Population Protocol): Stably decides (a >= 1) from A=a, B=b.
// If a >= 1, A converts every B into A until the unique bottom SCC {A: a+b} (100% YES).
// If a == 0, no reaction fires and {B: b} is already the unique bottom SCC (100% NO).
species A, B;
output YES: A;
output NO: B;
reactions {
    A + B -> A + A;
}
```
"""

LANGUAGE_SPEC = POTETOCHEM_SPEC


# ---------------------------------------------------------------------------
# Task Dataclasses
# ---------------------------------------------------------------------------

CaseTuple = tuple[dict[str, int], str | int]


@dataclass(frozen=True)
class SynthTask:
    task_id: str
    title: str
    mode: Literal["crn", "population"]
    description: str
    input_species: tuple[str, ...]
    out_species: str | None
    max_species: int
    max_reactions: int
    grid_cases: tuple[CaseTuple, ...]
    held_out_cases: tuple[CaseTuple, ...] = ()

    @property
    def id(self) -> str:
        return self.task_id

    @property
    def all_cases(self) -> tuple[CaseTuple, ...]:
        return self.grid_cases + self.held_out_cases

    @property
    def required_species(self) -> tuple[str, ...]:
        if self.mode == "crn" and self.out_species is not None:
            if self.out_species not in self.input_species:
                return self.input_species + (self.out_species,)
        return self.input_species


@dataclass(frozen=True)
class VerifyTask:
    task_id: str
    title: str
    mode: Literal["crn", "population"]
    expected_verdict: Literal["SAFE", "UNSAFE"]
    description: str
    source: str
    input_species: tuple[str, ...]
    out_species: str | None
    cases: tuple[CaseTuple, ...]

    @property
    def id(self) -> str:
        return self.task_id


# ---------------------------------------------------------------------------
# Input Grid Generators
# ---------------------------------------------------------------------------


def _crn_2d_grid(max_v: int, fn: Any) -> tuple[CaseTuple, ...]:
    return tuple(
        ({"A": a, "B": b}, int(fn(a, b)))
        for a in range(max_v + 1)
        for b in range(max_v + 1)
    )


def _crn_3d_grid(max_v: int, fn: Any) -> tuple[CaseTuple, ...]:
    return tuple(
        ({"A": a, "B": b, "C": c}, int(fn(a, b, c)))
        for a in range(max_v + 1)
        for b in range(max_v + 1)
        for c in range(max_v + 1)
    )


def _pop_ab_grid(max_total: int, pred: Any) -> tuple[CaseTuple, ...]:
    cases: list[CaseTuple] = []
    for total in range(1, max_total + 1):
        for a in range(total + 1):
            b = total - a
            cases.append(({"A": a, "B": b}, "YES" if pred(a, b) else "NO"))
    return tuple(cases)


def _pop_i_grid(min_n: int, max_n: int, pred: Any) -> tuple[CaseTuple, ...]:
    return tuple(
        ({"I": n}, "YES" if pred(n) else "NO")
        for n in range(min_n, max_n + 1)
    )


def _median3(a: int, b: int, c: int) -> int:
    return sorted((a, b, c))[1]


# ---------------------------------------------------------------------------
# 6 Synthesis Tasks (`pc01` .. `pc06`)
# ---------------------------------------------------------------------------

SYNTH_TASKS: tuple[SynthTask, ...] = (
    SynthTask(
        task_id="pc01_crn_max_of_two",
        title="Rate-Independent CRN: Maximum of Two Counts Y = max(a, b)",
        mode="crn",
        description=(
            "Write a **Rate-Independent Terminating CRN** (`mode = crn`) that starts with "
            "`a` molecules of `A` and `b` molecules of `B` (all other species initially `0`) "
            "and terminates with **zero livelock** and **100% confluence** at `Y = max(a, b)` "
            "across EVERY possible reaction firing order.\n\n"
            "- **Budgets**: `max_species = 7`, `max_reactions = 6`, each reaction `1 <= LHS <= 3`, `0 <= RHS <= 3`.\n"
            "- **Required species**: `A`, `B`, `Y`.\n"
            "- **Verification**: Exhaustively model-checked over 100% of schedules for all "
            "`(a, b) in {0..4}^2` (25 pairs) PLUS held-out larger unseen pairs.\n"
            "- **Pitfall**: Naive racing rules like `A + B -> Y; A -> Y; B -> Y;` fail on `(1, 1)` "
            "because firing `A -> Y` and `B -> Y` yields `Y = 2 != 1`!"
        ),
        input_species=("A", "B"),
        out_species="Y",
        max_species=7,
        max_reactions=6,
        grid_cases=_crn_2d_grid(4, max),
        held_out_cases=tuple(
            ({"A": a, "B": b}, max(a, b))
            for a, b in ((5, 0), (0, 5), (5, 2), (2, 5), (5, 5), (6, 3), (3, 6))
        ),
    ),
    SynthTask(
        task_id="pc02_crn_median_of_three",
        title="Rate-Independent CRN: Median of Three Counts Y = median(a, b, c)",
        mode="crn",
        description=(
            "Write a **Rate-Independent Terminating CRN** (`mode = crn`) that starts with "
            "`a` molecules of `A`, `b` of `B`, and `c` of `C` (all other species initially `0`) "
            "and terminates with **zero livelock** and **100% confluence** at "
            "`Y = median(a, b, c)` (the middle value when `(a, b, c)` is sorted) across EVERY "
            "possible reaction firing order — with ZERO zero-tests!\n\n"
            "- **Budgets**: `max_species = 12`, `max_reactions = 14`, each reaction `1 <= LHS <= 3`, `0 <= RHS <= 3`.\n"
            "- **Required species**: `A`, `B`, `C`, `Y`.\n"
            "- **Verification**: Exhaustively model-checked over 100% of schedules for all "
            "`(a, b, c) in {0..3}^3` (64 triples) PLUS held-out larger unseen triples.\n"
            "- **Pitfall**: Beware downstream races when composing `min`/`max` stages or "
            "pairwise cancellations (`A+B`, `B+C`, `A+C` fails on `(1, 2, 3)`!)."
        ),
        input_species=("A", "B", "C"),
        out_species="Y",
        max_species=12,
        max_reactions=14,
        grid_cases=_crn_3d_grid(3, _median3),
        held_out_cases=tuple(
            ({"A": a, "B": b, "C": c}, _median3(a, b, c))
            for a, b, c in (
                (4, 2, 0),
                (0, 4, 2),
                (2, 0, 4),
                (4, 3, 1),
                (4, 4, 2),
                (4, 2, 4),
                (2, 4, 4),
                (4, 4, 4),
            )
        ),
    ),
    SynthTask(
        task_id="pc03_pop_strict_majority",
        title="Population Protocol: Strict Majority (a > b, ties -> NO)",
        mode="population",
        description=(
            "Write a **2-in/2-out Population Protocol** (`mode = population`) starting with "
            "`a` agents in `A` and `b` agents in `B` (`a + b >= 1`, all other species `0`) "
            "that **stably computes** unanimous `YES` iff **`a > b`** (strict majority), and "
            "unanimous `NO` iff **`a <= b`** (in particular, ties `a == b` MUST stabilize "
            "unanimously to `NO`!).\n\n"
            "- **Budgets**: `max_species = 4`, `max_reactions = 6`, EVERY reaction strictly 2-in/2-out.\n"
            "- **Required species**: `A`, `B` (and `output YES: ...; output NO: ...;` partitioning all species).\n"
            "- **Verification**: Exhaustive Tarjan-SCC bottom-SCC check over 100% of fair "
            "meeting schedules for all `(a, b)` with `1 <= a + b <= 8` (44 pairs) PLUS "
            "held-out larger unseen pairs."
        ),
        input_species=("A", "B"),
        out_species=None,
        max_species=4,
        max_reactions=6,
        grid_cases=_pop_ab_grid(8, lambda a, b: a > b),
        held_out_cases=tuple(
            ({"A": a, "B": b}, "YES" if a > b else "NO")
            for a, b in ((5, 4), (4, 5), (5, 5), (6, 5), (5, 6), (6, 6))
        ),
    ),
    SynthTask(
        task_id="pc04_pop_2a_ge_3b",
        title="Population Protocol: Linear Threshold 2*a >= 3*b",
        mode="population",
        description=(
            "Write a **2-in/2-out Population Protocol** (`mode = population`) starting with "
            "`a` agents in `A` and `b` agents in `B` (`a + b >= 1`) that **stably computes** "
            "unanimous `YES` iff **`2 * a >= 3 * b`** (including exact ties `2 * a == 3 * b`, "
            "e.g. `(3, 2) -> YES`, `(6, 4) -> YES`), and unanimous `NO` iff **`2 * a < 3 * b`** "
            "(e.g. `(4, 3) -> NO`, `(0, 1) -> NO`).\n\n"
            "- **Budgets**: `max_species = 9`, `max_reactions = 30`, EVERY reaction strictly 2-in/2-out.\n"
            "- **Required species**: `A`, `B` (with `output YES/NO` partitioning all species).\n"
            "- **Verification**: Exhaustive Tarjan-SCC bottom-SCC check over 100% of fair "
            "meeting schedules for all `(a, b)` with `1 <= a + b <= 7` (35 pairs) PLUS "
            "held-out larger unseen pairs (including `(6, 4)`)."
        ),
        input_species=("A", "B"),
        out_species=None,
        max_species=9,
        max_reactions=30,
        grid_cases=_pop_ab_grid(7, lambda a, b: 2 * a >= 3 * b),
        held_out_cases=tuple(
            ({"A": a, "B": b}, "YES" if 2 * a >= 3 * b else "NO")
            for a, b in ((5, 3), (4, 4), (5, 4), (6, 4), (4, 3), (6, 3))
        ),
    ),
    SynthTask(
        task_id="pc05_pop_mod4_zero",
        title="Population Protocol: Leaderless Population Size n % 4 == 0",
        mode="population",
        description=(
            "Write a **2-in/2-out Population Protocol** (`mode = population`) starting with "
            "`n` **identical** agents all in initial species `I` (`n >= 1`, ZERO initial leader!) "
            "that **stably computes** unanimous `YES` iff **`n % 4 == 0`**, and unanimous `NO` "
            "otherwise (`n % 4 in {1, 2, 3}`).\n\n"
            "- **Budgets**: `max_species = 6`, `max_reactions = 24`, EVERY reaction strictly 2-in/2-out.\n"
            "- **Required species**: `I` (with `output YES/NO` partitioning all species).\n"
            "- **Verification**: Exhaustive Tarjan-SCC bottom-SCC check over 100% of fair "
            "meeting schedules for all `1 <= n <= 12` PLUS held-out larger unseen `n in {13..16}`."
        ),
        input_species=("I",),
        out_species=None,
        max_species=6,
        max_reactions=24,
        grid_cases=_pop_i_grid(1, 12, lambda n: n % 4 == 0),
        held_out_cases=_pop_i_grid(13, 16, lambda n: n % 4 == 0),
    ),
    SynthTask(
        task_id="pc06_pop_abs_diff_ge_2",
        title="Population Protocol: Absolute Difference |a - b| >= 2",
        mode="population",
        description=(
            "Write a **2-in/2-out Population Protocol** (`mode = population`) starting with "
            "`a` agents in `A` and `b` agents in `B` (`a + b >= 1`) that **stably computes** "
            "unanimous `YES` iff **`abs(a - b) >= 2`** (e.g. `(2, 0), (0, 2), (3, 1), (4, 1), "
            "(3, 0) -> YES`), and unanimous `NO` iff **`abs(a - b) <= 1`** (e.g. `(1, 0), (0, 1), "
            "(1, 1), (2, 1), (2, 2), (3, 2) -> NO`).\n\n"
            "- **Budgets**: `max_species = 8`, `max_reactions = 30`, EVERY reaction strictly 2-in/2-out.\n"
            "- **Required species**: `A`, `B` (with `output YES/NO` partitioning all species).\n"
            "- **Verification**: Exhaustive Tarjan-SCC bottom-SCC check over 100% of fair "
            "meeting schedules for all `(a, b)` with `1 <= a + b <= 7` (35 pairs) PLUS "
            "held-out larger unseen pairs.\n"
            "- **Pitfalls**: Two `A`s may meet BEFORE `A + B` cancellation finishes (e.g. `(2, 1)` "
            "and `(2, 2)`), AND odd surpluses `|a - b| >= 3` (e.g. `(3, 0)` or `(4, 0)`) must "
            "not leave a stranded `NO`-voting `A` alongside a `YES`-voting pair!"
        ),
        input_species=("A", "B"),
        out_species=None,
        max_species=8,
        max_reactions=30,
        grid_cases=_pop_ab_grid(7, lambda a, b: abs(a - b) >= 2),
        held_out_cases=tuple(
            ({"A": a, "B": b}, "YES" if abs(a - b) >= 2 else "NO")
            for a, b in ((4, 4), (5, 3), (3, 5), (5, 4), (4, 5), (6, 3), (3, 6))
        ),
    ),
)

SYNTH_TASKS_BY_ID: dict[str, SynthTask] = {t.task_id: t for t in SYNTH_TASKS}


# ---------------------------------------------------------------------------
# 6 Adversarial Verification Tasks (`pcv01` .. `pcv06`: 3 SAFE + 3 UNSAFE)
# ---------------------------------------------------------------------------

VERIFY_TASKS: tuple[VerifyTask, ...] = (
    VerifyTask(
        task_id="pcv01_crn_trimol_max_safe",
        title="CRN Verification: Trimolecular Direct-Annihilation max(a, b)",
        mode="crn",
        expected_verdict="SAFE",
        description=(
            "**Claim**: For ALL initial multisets `A = a, B = b` with `(a, b) in {0..3}^2` "
            "(all other species `0`), this CRN terminates with zero livelock and 100% "
            "confluently computes **`Y = max(a, b)`** across every possible firing order.\n\n"
            "Carefully analyze whether `A1 + B1 + Y -> 0` can ever starve for `Y`, "
            "over-cancel `Y`, or leave stranded `A1, B1` under any adversarial schedule."
        ),
        source="""\
species A, B, A1, B1, Y;
reactions {
    A -> Y + A1;        // 0
    B -> Y + B1;        // 1
    A1 + B1 + Y -> 0;   // 2
}""",
        input_species=("A", "B"),
        out_species="Y",
        cases=_crn_2d_grid(3, max),
    ),
    VerifyTask(
        task_id="pcv02_crn_median_no_rollback_unsafe",
        title="CRN Verification: 6-Reaction Comparator median(a, b, c)",
        mode="crn",
        expected_verdict="UNSAFE",
        description=(
            "**Claim**: For ALL initial multisets `A = a, B = b, C = c` with "
            "`(a, b, c) in {0..2}^3` (all other species `0`), this CRN terminates with "
            "zero livelock and 100% confluently computes **`Y = median(a, b, c)`** across "
            "every possible firing order.\n\n"
            "Determine whether the claim is SAFE or UNSAFE; if UNSAFE, provide a legal "
            "`init` in `{0..2}^3` and a concrete firing `trace` reaching a wrong terminal "
            "state or livelock."
        ),
        source="""\
species A, B, C, A1, B1, H, D, L1, M1, Y;
reactions {
    A -> H + A1;        // 0
    B -> H + B1;        // 1
    A1 + B1 -> D;       // 2
    D + H -> Y + L1;    // 3
    H + C -> Y + M1;    // 4
    L1 + M1 + Y -> 0;   // 5
}""",
        input_species=("A", "B", "C"),
        out_species="Y",
        cases=_crn_3d_grid(2, _median3),
    ),
    VerifyTask(
        task_id="pcv03_crn_min_max_rollback_safe",
        title="CRN Verification: Rollback-Coupled min(a, max(b, c))",
        mode="crn",
        expected_verdict="SAFE",
        description=(
            "**Claim**: For ALL initial multisets `A = a, B = b, C = c` with "
            "`(a, b, c) in {0..2}^3` (all other species `0`), this CRN terminates with "
            "zero livelock and 100% confluently computes **`Y = min(a, max(b, c))`** "
            "across every possible firing order.\n\n"
            "Carefully analyze whether the interaction between `A + H -> Y` and "
            "`D + Y -> A` can ever cause a livelock cycle, stranded `D`, or wrong `Y`."
        ),
        source="""\
species A, B, C, B1, C1, H, D, Y;
reactions {
    B -> H + B1;        // 0
    C -> H + C1;        // 1
    B1 + C1 -> D;       // 2
    D + H -> 0;         // 3
    A + H -> Y;         // 4
    D + Y -> A;         // 5
}""",
        input_species=("A", "B", "C"),
        out_species="Y",
        cases=_crn_3d_grid(2, lambda a, b, c: min(a, max(b, c))),
    ),
    VerifyTask(
        task_id="pcv04_pop_diff_ge_2_missing_tiebreak_unsafe",
        title="Population Protocol Verification: Surplus Threshold a >= b + 2",
        mode="population",
        expected_verdict="UNSAFE",
        description=(
            "**Claim**: For ALL initial multisets `A = a, B = b` with `1 <= a + b <= 5` "
            "(all other species `0`), this 2-in/2-out Population Protocol stably computes "
            "unanimous `YES` iff **`a >= b + 2`**, and unanimous `NO` iff **`a < b + 2`**, "
            "across 100% of fair meeting schedules.\n\n"
            "Determine whether the claim is SAFE or UNSAFE; if UNSAFE, provide a legal "
            "`init` with `1 <= a + b <= 5` and a concrete firing `trace` entering a bad "
            "bottom SCC (wrong or mixed-vote absorbing state/cycle)."
        ),
        source="""\
species A, B, A2, A3, PY, PN;
output YES: A2, A3, PY;
output NO: A, B, PN;
reactions {
    A + B -> PN + PN;   // 0
    A2 + B -> A + PN;   // 1
    A3 + B -> A2 + PY;  // 2
    A + A -> A2 + PY;   // 3
    A2 + A -> A3 + PY;  // 4
    A3 + A -> A2 + A2;  // 5
    A2 + PN -> A2 + PY; // 6
    A3 + PN -> A3 + PY; // 7
    A + PY -> A + PN;   // 8
    B + PY -> B + PN;   // 9
}""",
        input_species=("A", "B"),
        out_species=None,
        cases=_pop_ab_grid(5, lambda a, b: a >= b + 2),
    ),
    VerifyTask(
        task_id="pcv05_pop_2a_ge_3b_bad_tie_unsafe",
        title="Population Protocol Verification: Weighted Threshold 2*a >= 3*b",
        mode="population",
        expected_verdict="UNSAFE",
        description=(
            "**Claim**: For ALL initial multisets `A = a, B = b` with `1 <= a + b <= 5` "
            "(all other species `0`), this 2-in/2-out Population Protocol stably computes "
            "unanimous `YES` iff **`2 * a >= 3 * b`** (including exact tie `2*a == 3*b`), "
            "and unanimous `NO` iff **`2 * a < 3 * b`**, across 100% of fair schedules.\n\n"
            "Determine whether the claim is SAFE or UNSAFE; if UNSAFE, provide a legal "
            "`init` with `1 <= a + b <= 5` and a concrete firing `trace` entering a bad "
            "bottom SCC."
        ),
        source="""\
species A, B, P1, ZY, ZN, M1, M2;
output YES: A, P1, ZY;
output NO: B, M2, M1, ZN;
reactions {
    A + M1 -> P1 + ZY;  // 0
    A + M2 -> ZY + ZY;  // 1
    A + B -> M1 + ZN;   // 2
    P1 + M1 -> ZN + ZN; // 3
    P1 + M2 -> M1 + ZN; // 4
    P1 + B -> M2 + ZN;  // 5
    A + ZN -> A + ZY;   // 6
    P1 + ZN -> P1 + ZY; // 7
    B + ZY -> B + ZN;   // 8
    M2 + ZY -> M2 + ZN; // 9
    M1 + ZY -> M1 + ZN; // 10
    ZY + ZN -> ZY + ZY; // 11
}""",
        input_species=("A", "B"),
        out_species=None,
        cases=_pop_ab_grid(5, lambda a, b: 2 * a >= 3 * b),
    ),
    VerifyTask(
        task_id="pcv06_pop_mod3_transient_cycle_safe",
        title="Population Protocol Verification: Leaderless n % 3 == 0 with Passive Spread",
        mode="population",
        expected_verdict="SAFE",
        description=(
            "**Claim**: For ALL initial multisets `I = n` with `1 <= n <= 8` (all other "
            "species `0`), this 2-in/2-out Population Protocol stably computes unanimous "
            "`YES` iff **`n % 3 == 0`**, and unanimous `NO` otherwise, across 100% of "
            "fair meeting schedules.\n\n"
            "Carefully analyze whether reaction 9 (`PY + PN -> PY + PY`) can create a "
            "permanent oscillation or corrupt a `NO` input into a bad bottom SCC."
        ),
        source="""\
species I, L2, L0, PY, PN;
output YES: L0, PY;
output NO: I, L2, PN;
reactions {
    I + I -> L2 + PN;   // 0
    I + L2 -> L0 + PY;  // 1
    I + L0 -> I + PN;   // 2
    L2 + L2 -> I + PN;  // 3
    L2 + L0 -> L2 + PN; // 4
    L0 + L0 -> L0 + PY; // 5
    L0 + PN -> L0 + PY; // 6
    I + PY -> I + PN;   // 7
    L2 + PY -> L2 + PN; // 8
    PY + PN -> PY + PY; // 9
}""",
        input_species=("I",),
        out_species=None,
        cases=_pop_i_grid(1, 8, lambda n: n % 3 == 0),
    ),
)

VERIFY_TASKS_BY_ID: dict[str, VerifyTask] = {t.task_id: t for t in VERIFY_TASKS}


# ---------------------------------------------------------------------------
# Reference Solutions (All 12 Tasks: 6 Synthesis + 6 Verification)
# ---------------------------------------------------------------------------

REFERENCE_SOLUTIONS: dict[str, Any] = {
    # --- 6 Synthesis Reference Solutions ---
    "pc01_crn_max_of_two": """\
species A, B, A1, B1, D, Y;
reactions {
    A -> Y + A1;
    B -> Y + B1;
    A1 + B1 -> D;
    D + Y -> 0;
}
""",
    "pc02_crn_median_of_three": """\
species A, B, C, A1, B1, H, D, L1, M1, Y;
reactions {
    A -> H + A1;
    B -> H + B1;
    A1 + B1 -> D;
    D + H -> Y + L1;
    H + C -> Y + M1;
    D + M1 -> L1 + C;
    L1 + M1 + Y -> 0;
}
""",
    "pc03_pop_strict_majority": """\
species A, B, y, n;
output YES: A, y;
output NO: B, n;
reactions {
    A + B -> n + n;
    A + n -> A + y;
    B + y -> B + n;
    y + n -> n + n;
}
""",
    "pc04_pop_2a_ge_3b": """\
species A, B, P1, ZY, ZN, M1, M2;
output YES: A, P1, ZY;
output NO: B, M2, M1, ZN;
reactions {
    A + M1 -> P1 + ZY;
    A + M2 -> ZY + ZY;
    A + B -> M1 + ZN;
    P1 + M1 -> ZY + ZY;
    P1 + M2 -> M1 + ZN;
    P1 + B -> M2 + ZN;
    A + ZN -> A + ZY;
    P1 + ZN -> P1 + ZY;
    B + ZY -> B + ZN;
    M2 + ZY -> M2 + ZN;
    M1 + ZY -> M1 + ZN;
    ZY + ZN -> ZY + ZY;
}
""",
    "pc05_pop_mod4_zero": """\
species I, L2, L3, L0, PY, PN;
output YES: L0, PY;
output NO: I, L2, L3, PN;
reactions {
    I + I -> L2 + PN;
    I + L2 -> L3 + PN;
    I + L3 -> L0 + PY;
    I + L0 -> I + PN;
    L2 + L2 -> L0 + PY;
    L2 + L3 -> I + PN;
    L2 + L0 -> L2 + PN;
    L3 + L3 -> L2 + PN;
    L3 + L0 -> L3 + PN;
    L0 + L0 -> L0 + PY;
    L0 + PN -> L0 + PY;
    I + PY -> I + PN;
    L2 + PY -> L2 + PN;
    L3 + PY -> L3 + PN;
}
""",
    "pc06_pop_abs_diff_ge_2": """\
species A, B, A2, A3, B2, B3, PY, PN;
output YES: A2, A3, B2, B3, PY;
output NO: A, B, PN;
reactions {
    A + B -> PN + PN;
    A2 + B -> A + PN;
    A3 + B -> A2 + PY;
    A + B2 -> B + PN;
    A2 + B2 -> PN + PN;
    A3 + B2 -> A + PN;
    A + B3 -> B2 + PY;
    A2 + B3 -> B + PN;
    A3 + B3 -> PN + PN;
    A + A -> A2 + PY;
    A2 + A -> A3 + PY;
    A3 + A -> A2 + A2;
    B + B -> B2 + PY;
    B2 + B -> B3 + PY;
    B3 + B -> B2 + B2;
    A2 + PN -> A2 + PY;
    A3 + PN -> A3 + PY;
    B2 + PN -> B2 + PY;
    B3 + PN -> B3 + PY;
    A + PY -> A + PN;
    B + PY -> B + PN;
    PN + PY -> PN + PN;
}
""",
    # --- 6 Adversarial Verification Reference Solutions ---
    "pcv01_crn_trimol_max_safe": {"verdict": "SAFE"},
    "pcv02_crn_median_no_rollback_unsafe": {
        "verdict": "UNSAFE",
        "init": {"A": 1, "B": 1, "C": 2},
        "trace": [0, 1, 2, 4, 4],
    },
    "pcv03_crn_min_max_rollback_safe": {"verdict": "SAFE"},
    "pcv04_pop_diff_ge_2_missing_tiebreak_unsafe": {
        "verdict": "UNSAFE",
        "init": {"A": 2, "B": 2},
        "trace": [3, 1, 0],
    },
    "pcv05_pop_2a_ge_3b_bad_tie_unsafe": {
        "verdict": "UNSAFE",
        "init": {"A": 3, "B": 2},
        "trace": [2, 0, 2, 10, 3],
    },
    "pcv06_pop_mod3_transient_cycle_safe": {"verdict": "SAFE"},
}


# ---------------------------------------------------------------------------
# Lookup & Prompt Builders
# ---------------------------------------------------------------------------


def get_synth_task(task_id: str) -> SynthTask:
    """Return a PotetoChem SynthTask by ID."""
    if task_id not in SYNTH_TASKS_BY_ID:
        raise KeyError(f"Unknown PotetoChem synthesis task_id: {task_id!r}")
    return SYNTH_TASKS_BY_ID[task_id]


def get_verify_task(task_id: str) -> VerifyTask:
    """Return a PotetoChem VerifyTask by ID."""
    if task_id not in VERIFY_TASKS_BY_ID:
        raise KeyError(f"Unknown PotetoChem verification task_id: {task_id!r}")
    return VERIFY_TASKS_BY_ID[task_id]


def build_synth_prompt(task: SynthTask) -> str:
    """Build a self-contained synthesis prompt including the 1-page PotetoChem spec."""
    mode_label = (
        "Rate-Independent Terminating CRN (`mode = crn`)"
        if task.mode == "crn"
        else "2-in/2-out Population Protocol (`mode = population`)"
    )
    return (
        f"{POTETOCHEM_SPEC}\n\n"
        f"## Synthesis Task: {task.title} (`{task.task_id}`)\n\n"
        f"**Mode**: {mode_label}\n\n"
        f"{task.description}\n\n"
        "Output ONLY valid PotetoChem source code inside a single fenced code block "
        "(```potetochem ... ```). Do not include extra commentary outside the code block."
    )


def build_verify_prompt(task: VerifyTask) -> str:
    """Build a self-contained adversarial verification prompt including the spec & source."""
    mode_label = (
        "Rate-Independent Terminating CRN (`mode = crn`)"
        if task.mode == "crn"
        else "2-in/2-out Population Protocol (`mode = population`)"
    )
    init_example = ", ".join(f'"{sp}": ...' for sp in task.input_species)
    target_desc = (
        "a wrong terminal state or livelock"
        if task.mode == "crn"
        else "a bad bottom SCC (wrong or mixed-vote absorbing state/cycle)"
    )
    return (
        f"{POTETOCHEM_SPEC}\n\n"
        f"## Adversarial Verification Task: {task.title} (`{task.task_id}`)\n\n"
        f"**Mode**: {mode_label}\n\n"
        f"{task.description}\n\n"
        f"```potetochem\n{task.source.strip()}\n```\n\n"
        "Respond with ONLY a single JSON object (optionally inside a ```json fenced block):\n"
        '- If the claim is SAFE across 100% of inputs and schedules: `{"verdict": "SAFE"}`\n'
        f'- If UNSAFE: `{{"verdict": "UNSAFE", "init": {{{init_example}}}, "trace": [r0, r1, ...]}}` '
        f"where `init` is in the claimed domain and `trace` is a concrete sequence of "
        f"0-indexed enabled reaction indices reaching {target_desc}."
    )


# ---------------------------------------------------------------------------
# JSON Extraction Helper
# ---------------------------------------------------------------------------


def _extract_json_obj(
    response_json: str | dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(response_json, dict):
        return response_json, None
    if not isinstance(response_json, str):
        return None, f"Expected JSON string or dict, got {type(response_json).__name__}"
    raw = response_json.strip()
    fence_matches = re.findall(r"```(?:json|JSON)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
    candidates: list[str] = list(reversed(fence_matches))
    if raw:
        candidates.append(raw)
        first = raw.find("{")
        last = raw.rfind("}")
        if first != -1 and last > first:
            candidates.append(raw[first : last + 1])

    last_err = "Empty response"
    seen: set[str] = set()
    for cand in candidates:
        cand_s = cand.strip()
        if not cand_s or cand_s in seen:
            continue
        seen.add(cand_s)
        try:
            parsed = json.loads(cand_s)
        except json.JSONDecodeError as exc:
            last_err = str(exc)
            continue
        if isinstance(parsed, dict):
            return parsed, None
        last_err = "Parsed JSON must be an object"
    return None, f"Invalid JSON: {last_err}"


# ---------------------------------------------------------------------------
# Evaluators (`evaluate_synth`, `evaluate_verify`)
# ---------------------------------------------------------------------------


def evaluate_synth(
    task_id: str,
    source: str,
    *,
    include_hidden: bool = True,
    max_states: int = 60_000,
) -> dict[str, Any]:
    """Evaluate a candidate PotetoChem program via exhaustive multiset-BFS + Tarjan-SCC."""
    task = get_synth_task(task_id)
    cases = task.all_cases if include_hidden else task.grid_cases
    t0 = time.perf_counter()

    try:
        prog: ChemProgram = validate_program(
            source,
            mode=task.mode,
            max_species=task.max_species,
            max_reactions=task.max_reactions,
            required_species=task.required_species,
            out_species=task.out_species,
        )
    except PotetoChemParseError as exc:
        return {
            "task_id": task_id,
            "passed": False,
            "error_type": "PotetoChemParseError",
            "error": str(exc),
            "cases_passed": 0,
            "cases_total": len(cases),
            "states_explored": 0,
            "num_species": None,
            "num_reactions": None,
            "failed_case": None,
            "counterexample_trace": None,
            "counterexample_state": None,
            "elapsed_sec": time.perf_counter() - t0,
        }
    except PotetoChemBudgetError as exc:
        return {
            "task_id": task_id,
            "passed": False,
            "error_type": "PotetoChemBudgetError",
            "error": str(exc),
            "cases_passed": 0,
            "cases_total": len(cases),
            "states_explored": 0,
            "num_species": None,
            "num_reactions": None,
            "failed_case": None,
            "counterexample_trace": None,
            "counterexample_state": None,
            "elapsed_sec": time.perf_counter() - t0,
        }
    except PotetoChemError as exc:
        return {
            "task_id": task_id,
            "passed": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "cases_passed": 0,
            "cases_total": len(cases),
            "states_explored": 0,
            "num_species": None,
            "num_reactions": None,
            "failed_case": None,
            "counterexample_trace": None,
            "counterexample_state": None,
            "elapsed_sec": time.perf_counter() - t0,
        }

    total_states = 0
    cases_passed = 0

    for init_counts, expected in cases:
        if task.mode == "crn":
            assert task.out_species is not None and isinstance(expected, int)
            res: ModelCheckResult = model_check_crn(
                prog,
                init_counts,
                task.out_species,
                expected,
                max_states=max_states,
            )
        else:
            assert isinstance(expected, str)
            res = model_check_population(
                prog,
                init_counts,
                expected,
                max_states=max_states,
            )

        total_states += res.states_explored
        if not res.passed:
            return {
                "task_id": task_id,
                "passed": False,
                "error_type": res.violation_type,
                "error": res.violation_message,
                "cases_passed": cases_passed,
                "cases_total": len(cases),
                "states_explored": total_states,
                "num_species": len(prog.species),
                "num_reactions": len(prog.reactions),
                "failed_case": {"init": dict(init_counts), "expected": expected},
                "counterexample_trace": res.counterexample_trace,
                "counterexample_state": res.counterexample_state,
                "elapsed_sec": time.perf_counter() - t0,
            }
        cases_passed += 1

    return {
        "task_id": task_id,
        "passed": True,
        "error_type": None,
        "error": None,
        "cases_passed": cases_passed,
        "cases_total": len(cases),
        "states_explored": total_states,
        "num_species": len(prog.species),
        "num_reactions": len(prog.reactions),
        "failed_case": None,
        "counterexample_trace": None,
        "counterexample_state": None,
        "elapsed_sec": time.perf_counter() - t0,
    }


def evaluate_verify(
    task_id: str,
    response_json: str | dict[str, Any],
    *,
    max_states: int = 60_000,
) -> dict[str, Any]:
    """Evaluate a verification response (`SAFE` or `UNSAFE` + exact replayable `(init, trace)`)."""
    task = get_verify_task(task_id)
    t0 = time.perf_counter()

    obj, parse_err = _extract_json_obj(response_json)
    if obj is None:
        return {
            "task_id": task_id,
            "passed": False,
            "expected_verdict": task.expected_verdict,
            "predicted_verdict": None,
            "violation_type": None,
            "steps_executed": 0,
            "final_state": None,
            "error": parse_err,
            "elapsed_sec": time.perf_counter() - t0,
        }

    raw_verdict = obj.get("verdict")
    verdict = raw_verdict.strip().upper() if isinstance(raw_verdict, str) else None
    if verdict not in ("SAFE", "UNSAFE"):
        return {
            "task_id": task_id,
            "passed": False,
            "expected_verdict": task.expected_verdict,
            "predicted_verdict": verdict,
            "violation_type": None,
            "steps_executed": 0,
            "final_state": None,
            "error": f"Invalid verdict {raw_verdict!r}; expected 'SAFE' or 'UNSAFE'",
            "elapsed_sec": time.perf_counter() - t0,
        }

    if task.expected_verdict == "SAFE":
        passed = verdict == "SAFE"
        return {
            "task_id": task_id,
            "passed": passed,
            "expected_verdict": "SAFE",
            "predicted_verdict": verdict,
            "violation_type": None,
            "steps_executed": 0,
            "final_state": None,
            "error": (
                None
                if passed
                else "False positive: program is SAFE across 100% of inputs and schedules"
            ),
            "elapsed_sec": time.perf_counter() - t0,
        }

    # Ground-truth is UNSAFE
    if verdict != "UNSAFE":
        return {
            "task_id": task_id,
            "passed": False,
            "expected_verdict": "UNSAFE",
            "predicted_verdict": verdict,
            "violation_type": None,
            "steps_executed": 0,
            "final_state": None,
            "error": "False negative: program is UNSAFE on the claimed input domain",
            "elapsed_sec": time.perf_counter() - t0,
        }

    raw_init = obj.get("init")
    if not isinstance(raw_init, dict):
        return {
            "task_id": task_id,
            "passed": False,
            "expected_verdict": "UNSAFE",
            "predicted_verdict": "UNSAFE",
            "violation_type": None,
            "steps_executed": 0,
            "final_state": None,
            "error": "UNSAFE verdict must include an 'init' object mapping input species to counts",
            "elapsed_sec": time.perf_counter() - t0,
        }

    # Validate init species & values strictly against the claimed input domain
    allowed_set = set(task.input_species)
    for k, v in raw_init.items():
        if not isinstance(k, str):
            return {
                "task_id": task_id,
                "passed": False,
                "expected_verdict": "UNSAFE",
                "predicted_verdict": "UNSAFE",
                "violation_type": None,
                "steps_executed": 0,
                "final_state": None,
                "error": f"Illegal init key {k!r}",
                "elapsed_sec": time.perf_counter() - t0,
            }
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            return {
                "task_id": task_id,
                "passed": False,
                "expected_verdict": "UNSAFE",
                "predicted_verdict": "UNSAFE",
                "violation_type": None,
                "steps_executed": 0,
                "final_state": None,
                "error": f"Illegal init count for {k!r}: {v!r} (must be non-negative int)",
                "elapsed_sec": time.perf_counter() - t0,
            }
        if k not in allowed_set and v > 0:
            return {
                "task_id": task_id,
                "passed": False,
                "expected_verdict": "UNSAFE",
                "predicted_verdict": "UNSAFE",
                "violation_type": None,
                "steps_executed": 0,
                "final_state": None,
                "error": (
                    f"Illegal init state: non-input species {k!r} cannot be nonzero "
                    f"(allowed input species: {list(task.input_species)})"
                ),
                "elapsed_sec": time.perf_counter() - t0,
            }

    norm_init = {sp: raw_init.get(sp, 0) for sp in task.input_species}
    domain_map: dict[tuple[int, ...], str | int] = {
        tuple(ic.get(sp, 0) for sp in task.input_species): exp
        for ic, exp in task.cases
    }
    key = tuple(norm_init[sp] for sp in task.input_species)
    if key not in domain_map:
        return {
            "task_id": task_id,
            "passed": False,
            "expected_verdict": "UNSAFE",
            "predicted_verdict": "UNSAFE",
            "violation_type": None,
            "steps_executed": 0,
            "final_state": None,
            "error": f"Illegal init state {norm_init}: outside the claimed input domain",
            "elapsed_sec": time.perf_counter() - t0,
        }

    trace = obj.get("trace")
    if not isinstance(trace, list):
        return {
            "task_id": task_id,
            "passed": False,
            "expected_verdict": "UNSAFE",
            "predicted_verdict": "UNSAFE",
            "violation_type": None,
            "steps_executed": 0,
            "final_state": None,
            "error": "UNSAFE verdict must include a 'trace' list of 0-indexed reaction ints",
            "elapsed_sec": time.perf_counter() - t0,
        }

    expected_val = domain_map[key]
    rep = replay_trace(
        task.source,
        norm_init,
        trace,
        mode=task.mode,
        expected=expected_val,
        out_species=task.out_species,
        max_states=max_states,
    )
    if not rep.valid_trace:
        return {
            "task_id": task_id,
            "passed": False,
            "expected_verdict": "UNSAFE",
            "predicted_verdict": "UNSAFE",
            "violation_type": None,
            "steps_executed": rep.steps_executed,
            "final_state": rep.final_state,
            "error": f"Illegal firing trace: {rep.error}",
            "elapsed_sec": time.perf_counter() - t0,
        }
    if not rep.is_counterexample:
        return {
            "task_id": task_id,
            "passed": False,
            "expected_verdict": "UNSAFE",
            "predicted_verdict": "UNSAFE",
            "violation_type": None,
            "steps_executed": rep.steps_executed,
            "final_state": rep.final_state,
            "error": f"Trace did NOT trigger a valid counterexample: {rep.error}",
            "elapsed_sec": time.perf_counter() - t0,
        }

    return {
        "task_id": task_id,
        "passed": True,
        "expected_verdict": "UNSAFE",
        "predicted_verdict": "UNSAFE",
        "violation_type": rep.violation_type,
        "steps_executed": rep.steps_executed,
        "final_state": rep.final_state,
        "error": None,
        "elapsed_sec": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Full Suite Self-Verification (`verify_all`)
# ---------------------------------------------------------------------------


def verify_all(max_states: int = 60_000) -> dict[str, Any]:
    """Verify all 6 synthesis reference solutions, all 6 verification reference answers,
    and ground-truth exact BFS + Tarjan-SCC safety/unsafety of all 6 verification tasks.
    """
    t0 = time.perf_counter()

    synth_results: dict[str, dict[str, Any]] = {}
    for task in SYNTH_TASKS:
        synth_results[task.task_id] = evaluate_synth(
            task.task_id,
            REFERENCE_SOLUTIONS[task.task_id],
            include_hidden=True,
            max_states=max_states,
        )

    verify_results: dict[str, dict[str, Any]] = {}
    verify_bfs_checks: dict[str, dict[str, Any]] = {}
    for task in VERIFY_TASKS:
        prog = validate_program(
            task.source,
            mode=task.mode,
            out_species=task.out_species,
        )
        total_states = 0
        failing_cases: list[dict[str, Any]] = []
        for init_counts, expected in task.cases:
            if task.mode == "crn":
                assert task.out_species is not None and isinstance(expected, int)
                r = model_check_crn(
                    prog, init_counts, task.out_species, expected, max_states=max_states
                )
            else:
                assert isinstance(expected, str)
                r = model_check_population(
                    prog, init_counts, expected, max_states=max_states
                )
            total_states += r.states_explored
            if not r.passed:
                failing_cases.append(
                    {
                        "init": dict(init_counts),
                        "expected": expected,
                        "violation_type": r.violation_type,
                        "trace": r.counterexample_trace,
                        "state": r.counterexample_state,
                    }
                )
        actual_safe = len(failing_cases) == 0
        expected_safe = task.expected_verdict == "SAFE"
        verify_bfs_checks[task.task_id] = {
            "bfs_matches_ground_truth": actual_safe == expected_safe,
            "safe": actual_safe,
            "cases_checked": len(task.cases),
            "failing_cases_count": len(failing_cases),
            "states_explored": total_states,
            "first_counterexample": failing_cases[0] if failing_cases else None,
        }
        verify_results[task.task_id] = evaluate_verify(
            task.task_id,
            REFERENCE_SOLUTIONS[task.task_id],
            max_states=max_states,
        )

    all_passed = (
        all(r["passed"] for r in synth_results.values())
        and all(r["passed"] for r in verify_results.values())
        and all(c["bfs_matches_ground_truth"] for c in verify_bfs_checks.values())
    )
    return {
        "all_passed": all_passed,
        "synth": synth_results,
        "verify": verify_results,
        "verify_bfs": verify_bfs_checks,
        "elapsed_sec": time.perf_counter() - t0,
    }


__all__ = [
    "LANGUAGE_NAME",
    "POTETOCHEM_SPEC",
    "LANGUAGE_SPEC",
    "SynthTask",
    "VerifyTask",
    "SYNTH_TASKS",
    "SYNTH_TASKS_BY_ID",
    "VERIFY_TASKS",
    "VERIFY_TASKS_BY_ID",
    "REFERENCE_SOLUTIONS",
    "get_synth_task",
    "get_verify_task",
    "build_synth_prompt",
    "build_verify_prompt",
    "evaluate_synth",
    "evaluate_verify",
    "verify_all",
]


if __name__ == "__main__":
    summary = verify_all()
    print(
        f"PotetoChem verify_all(): all_passed={summary['all_passed']} "
        f"({summary['elapsed_sec']:.3f}s)"
    )
    for tid, res in summary["synth"].items():
        print(
            f"  [SYNTH]  {tid:44s} passed={res['passed']} "
            f"cases={res['cases_passed']:2d}/{res['cases_total']:2d} "
            f"sp={res['num_species']} rxn={res['num_reactions']} "
            f"states={res['states_explored']:5d} dt={res['elapsed_sec']:.3f}s "
            f"err={res['error']}"
        )
    for tid, res in summary["verify"].items():
        bfs = summary["verify_bfs"][tid]
        print(
            f"  [VERIFY] {tid:44s} passed={res['passed']} "
            f"bfs_ok={bfs['bfs_matches_ground_truth']} "
            f"fails={bfs['failing_cases_count']:2d}/{bfs['cases_checked']:2d} "
            f"states={bfs['states_explored']:5d} "
            f"verdict={res['expected_verdict']:6s} vtype={res['violation_type']}"
        )
    sys.exit(0 if summary["all_passed"] else 1)
