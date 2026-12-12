"""Study 03 Real Language #5 (`PotetoNet`): Lafont Interaction Nets / Optimal Graph-Reduction
Benchmark Suite (the mathematical and runtime core of HigherOrderCO's HVM / Bend).

Exports:
  - `POTETONET_SPEC`      : Concise 1-page Lafont Interaction Nets specification with 2 verified
                            worked mini-examples (Peano `Add`, and linear `Dup`/`Era`).
  - `SYNTH_TASKS`         : 6 escalating Interaction Net synthesis tasks (`in01`..`in06`), each
                            with 2 public + 5 hidden = 7 tests (42 tests total), all checked
                            for strict zero-garbage canonical normal form (and step budgets
                            where algorithmic complexity matters).
  - `TRACE_TASKS`         : 6 devilish Interaction Net tracing tasks (`int01`..`int06`), each a
                            self-contained 12–28 line program exercising `Dup`/`Era` cascades,
                            wire-reversing accumulators, Lamping's labeled `Dup0`/`Dup1`
                            commutation, canonical binary nets, and optimal lambda-calculus
                            `Lam`/`App` higher-order sharing. Target answer:
                            `[decoded_value, exact_interaction_steps]`.
  - `REFERENCE_SOLUTIONS` : 100% verified PotetoNet reference solutions for `in01`..`in06`.
  - `get_synth_task`, `get_trace_task`, `build_synth_prompt`, `build_trace_prompt`,
    `evaluate_synth`, `evaluate_trace`, `verify_all`.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from languages import potetonet as pn

LANGUAGE_ID = "potetonet"
LANGUAGE_NAME = "PotetoNet"


# ---------------------------------------------------------------------------
# 1-Page Language Specification (for LLM evaluation prompts)
# ---------------------------------------------------------------------------

POTETONET_SPEC: str = r"""# PotetoNet Language Specification (v1.0 — Lafont Interaction Nets)

PotetoNet is a **Lafont Interaction Net** programming language (the mathematical and runtime
core of HigherOrderCO's **HVM / Bend**). There are NO ambient variables, NO implicit cloning,
and NO garbage collector: every computation is a **2D unoriented linear wire-graph** rewritten
solely by local principal-to-principal agent interactions.

## 1. Agents, Ports & Syntax
- Comments: `// line` or `/* block */`.
- **Agent names** start with an **UPPERCASE** letter (`Z`, `S`, `Add`, `Dup`, `Era`, `Solve`).
- **Wire variables** start with a **lowercase** letter or `_` (`x`, `y`, `out`, `r1`).
- Every agent `A/k` has **1 implicit principal port** (port 0) plus **`k >= 0` ordered auxiliary
  ports** (ports `1..k`). Optional declarations `agent Name/k;` check arities explicitly;
  undeclared agents have their arity inferred and checked for uniformity across the program.
- Zero-arity agents may be written `Z()` or `Z`.

## 2. Interaction Rules (`><`) & Unoriented Wires (`~`)
Two agents interact **ONLY** when their **principal ports** are wired directly together:
```
rule A(a1, ..., am) >< B(b1, ..., bn) => {
    term1 ~ term2;
    ...
}
```
- **Terms**: either a wire variable `w`, or an agent constructor `F(t1, ..., tk)` which creates
  a fresh node `F` whose auxiliary ports `1..k` connect to `t1..tk` and whose **principal port**
  is exposed by the expression `F(...)`.
- **Unoriented wiring**: `t1 ~ t2;` connects the principal port (or wire end) of `t1` directly
  to that of `t2`. Thus `S(r) ~ out;` and `out ~ S(r);` are identical!
- **Active pair creation**: `A(...) ~ B(...)` connects two principal ports directly, forming a
  new active pair! Data constructors (`Z`, `S`, `Nil`, `Cons`, `BE`, `B0`, `B1`, `Leaf`, `Node`)
  have their **root at their principal port** and their **children at their auxiliary ports**.
- **Empty body**: `rule Era() >< Z() => {}` annihilates both agents cleanly.

## 3. Static Laws & Strong Confluence
1. **Strict Linearity (`PotetoNetLinearityError`)**:
   - All LHS wire names `a1..am, b1..bn` must be distinct, and **each LHS wire MUST appear
     EXACTLY ONCE** in the RHS body (cannot be dropped or duplicated without `Era`/`Dup`!).
   - Every fresh local wire introduced in the RHS **MUST appear EXACTLY TWICE** in the RHS.
   - Direct self-loops (`w ~ w;`) and isolated local wire cycles are statically forbidden.
2. **Strong Confluence (`PotetoNetRuleError`)**:
   - At most **ONE** rule per unordered agent pair `{A, B}` (`A >< B` automatically matches
     `B >< A` symmetrically).
   - Self-interaction rules `A(a1..ak) >< A(b1..bk) => ...` MUST be symmetric under swapping
     `(a1..ak) <-> (b1..bk)` (e.g., `rule Dup(a, b) >< Dup(c, d) => { a ~ c; b ~ d; }`).
   - **Theorem**: Because every agent has exactly 1 principal port, distinct active pairs are
     node-disjoint. Therefore **BOTH the normal form AND the total number of interaction steps
     are 100% INVARIANT to reduction order!**
3. **Strict Zero-Garbage Normal Form**:
   - Reduction halts when no active pairs remain. Any active pair with no rule raises
     `PotetoNetMissingRuleError`.
   - Every surviving node in the entire graph MUST be reachable from `out` with zero detached
     `Era`/`Dup`/cycles and zero free wire loops (`PotetoNetGarbageError`), and must decode to
     a canonical value of the output type (`PotetoNetDecodeError`).

## 4. Canonical Data Encodings
- `Nat`     : `Z/0` (= 0), `S/1` (`S(n)` = n + 1).
- `ListNat` : `Nil/0` (= `[]`), `Cons/2` (`Cons(head, tail)`).
- `Bin`     : Little-endian canonical binary: `BE/0` (= 0), `B0/1` (`2x`), `B1/1` (`2x + 1`).
              **Canonical invariant**: NO trailing `B0(BE())` (0 MUST be `BE()`).
- `Tree`    : `Leaf/0` (= `null`), `Node/3` (`Node(val, left, right)` where `val : Nat`).

## 5. Worked Mini-Examples
```
// Worked Example 1: Peano Addition (`Add(y, out) ~ x` computes `out = x + y`)
agent Z/0;
agent S/1;
agent Add/2;

rule Add(y, out) >< Z() => {
    out ~ y;                  // base case: fuse wire `out` directly to `y`
}
rule Add(y, out) >< S(x) => {
    Add(y, r) ~ x;            // principal of Add meets principal of x
    S(r) ~ out;               // principal of S points out through `out`
}

// Worked Example 2: Linear Cloning (`Dup/2`) & Garbage Collection (`Era/0`) on Nat
agent Dup/2;
agent Era/0;

rule Era() >< Z() => {}
rule Era() >< S(x) => {
    Era() ~ x;                // propagate erasure down the spine
}
rule Dup(a, b) >< Z() => {
    Z() ~ a;
    Z() ~ b;
}
rule Dup(a, b) >< S(x) => {
    Dup(x1, x2) ~ x;          // clone tail x into fresh wires x1, x2 (each used twice!)
    S(x1) ~ a;
    S(x2) ~ b;
}
```
"""

LANGUAGE_SPEC = POTETONET_SPEC


# ---------------------------------------------------------------------------
# Task Data Classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SynthTask:
    """Single PotetoNet synthesis benchmark task (2 public + 5 hidden = 7 tests)."""

    id: str
    title: str
    entry_agent: str
    entry_wiring: str
    input_types: tuple[str, ...]
    output_type: str
    description: str
    public_tests: tuple[tuple[tuple[Any, ...], Any], ...]
    hidden_tests: tuple[tuple[tuple[Any, ...], Any], ...]
    step_budget_desc: str | None = None
    step_budget_fn: Callable[[tuple[Any, ...]], int] | None = None

    @property
    def all_tests(self) -> tuple[tuple[tuple[Any, ...], Any], ...]:
        return self.public_tests + self.hidden_tests


@dataclass(frozen=True)
class TraceTask:
    """Single PotetoNet forward-tracing task (`expected_output == [decoded_value, exact_steps]`)."""

    id: str
    title: str
    description: str
    code: str
    output_type: str
    expected_output: list[Any]  # [decoded_value, exact_interaction_steps]
    mechanisms: tuple[str, ...]
    traps: str


# ---------------------------------------------------------------------------
# Step Budget Functions
# ---------------------------------------------------------------------------


def _in02_budget(inputs: tuple[Any, ...]) -> int:
    (xs,) = inputs
    return 4 * len(xs) + 10


def _in03_budget(_inputs: tuple[Any, ...]) -> int:
    return 500


def _in04_budget(_inputs: tuple[Any, ...]) -> int:
    return 2500


# ---------------------------------------------------------------------------
# 6 Escalating Synthesis Tasks (in01..in06 — 42 tests total)
# ---------------------------------------------------------------------------


SYNTH_TASKS: list[SynthTask] = [
    SynthTask(
        id="in01_peano_mul_linear",
        title="Linear Peano Multiplication with Explicit Dup & Era",
        entry_agent="Solve",
        entry_wiring="Solve(b, out) ~ a;",
        input_types=("Nat", "Nat"),
        output_type="Nat",
        description=(
            "Implement Peano multiplication `a * b` on `Nat` (`Z/0`, `S/1`) with entry agent "
            "`Solve/2` wired as `Solve(b, out) ~ a;`.\n"
            "- Because PotetoNet is strictly linear, you MUST explicitly clone `b` with `Dup/2` "
            "on each `S(a)` step and explicitly erase `b` with `Era/0` when `a` reaches `Z()`.\n"
            "- Normal form MUST leave ZERO unreachable garbage nodes (even when `a = 0` or `b = 0`)."
        ),
        public_tests=(
            ((2, 3), 6),
            ((0, 4), 0),
        ),
        hidden_tests=(
            ((4, 0), 0),
            ((0, 0), 0),
            ((1, 7), 7),
            ((5, 6), 30),
            ((7, 8), 56),
        ),
    ),
    SynthTask(
        id="in02_list_reverse_linear",
        title="Linear-Time O(n) Wire-Reversing List Reversal",
        entry_agent="Solve",
        entry_wiring="Solve(out) ~ xs;",
        input_types=("ListNat",),
        output_type="ListNat",
        description=(
            "Implement list reversal on `ListNat` (`Nil/0`, `Cons/2`, elements `Z/0`, `S/1`) "
            "with entry agent `Solve/1` wired as `Solve(out) ~ xs;`.\n"
            "- Must run in **strictly linear** interactions: step budget `<= 4 * len(xs) + 10` "
            "(so quadratic `Append`-based reversal fails on longer lists!).\n"
            "- Hint: use an accumulator / wire-reversing helper agent `Rev(acc, out) ~ tail` that "
            "re-wires each `Cons(h, t)` without touching `h`.\n"
            "- Zero unreachable garbage nodes permitted."
        ),
        public_tests=(
            (([1, 2, 3],), [3, 2, 1]),
            (([],), []),
        ),
        hidden_tests=(
            (([5],), [5]),
            (([0, 4],), [4, 0]),
            (([3, 0, 2, 0, 1],), [1, 0, 2, 0, 3]),
            (([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],), [11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]),
            (
                ([5, 0, 3, 1, 4, 2, 0, 6, 1, 3, 2, 4, 0, 5, 1, 2, 3, 0, 4, 7],),
                [7, 4, 0, 3, 2, 1, 5, 0, 4, 2, 3, 1, 6, 0, 2, 4, 1, 3, 0, 5],
            ),
        ),
        step_budget_desc="<= 4 * len(xs) + 10 interactions",
        step_budget_fn=_in02_budget,
    ),
    SynthTask(
        id="in03_binary_add_canonical",
        title="Canonical Little-Endian Binary Addition with Carry Propagation",
        entry_agent="Solve",
        entry_wiring="Solve(b, out) ~ a;",
        input_types=("Bin", "Bin"),
        output_type="Bin",
        description=(
            "Implement exact binary addition `a + b` on canonical little-endian `Bin` "
            "(`BE/0` = 0, `B0/1` = 2x, `B1/1` = 2x + 1) with entry agent `Solve/2` wired as "
            "`Solve(b, out) ~ a;`.\n"
            "- Output MUST preserve the canonical invariant: zero is `BE()` and NO trailing "
            "`B0(BE())` may ever appear.\n"
            "- Must operate natively on bits (step budget `<= 500` interactions even on 14-bit "
            "inputs like `16383 + 1 = 16384`, so unary conversion to Peano fails!).\n"
            "- Because an interaction rule can inspect only ONE principal port at a time, flip "
            "port polarity across helper agents to dispatch on `a`, then `b`, for both carry=0 "
            "and carry=1 states (plus a binary increment `Inc` agent).\n"
            "- Zero unreachable garbage nodes permitted."
        ),
        public_tests=(
            ((5, 6), 11),
            ((0, 7), 7),
        ),
        hidden_tests=(
            ((0, 0), 0),
            ((13, 0), 13),
            ((15, 1), 16),
            ((16383, 1), 16384),
            ((12345, 6789), 19134),
        ),
        step_budget_desc="<= 500 interactions",
        step_budget_fn=_in03_budget,
    ),
    SynthTask(
        id="in04_fib_shared_dup",
        title="Linear-Iteration Fibonacci via Pair-Stepping, Dup & Era",
        entry_agent="Solve",
        entry_wiring="Solve(out) ~ n;",
        input_types=("Nat",),
        output_type="Nat",
        description=(
            "Implement Fibonacci `Fib(n)` (`Fib(0)=0, Fib(1)=1, Fib(2)=1, Fib(6)=8, Fib(9)=34, "
            "Fib(13)=233`) on Peano `Nat` (`Z/0`, `S/1`) with entry agent `Solve/1` wired as "
            "`Solve(out) ~ n;`.\n"
            "- Strict interaction budget: `<= 2500` interactions on every test (including `n = 13`)!\n"
            "- Naive double recursion `Fib(n-1) + Fib(n-2)` takes >3400 steps on `n = 13` and fails. "
            "Use pair-stepping `(f_k, f_{k+1}) -> (f_{k+1}, f_k + f_{k+1})` with `Dup/2` to clone "
            "`f_{k+1}` at each step and `Era/0` to garbage-collect the unused partner at `Z()`.\n"
            "- Zero unreachable garbage nodes permitted."
        ),
        public_tests=(
            ((0,), 0),
            ((6,), 8),
        ),
        hidden_tests=(
            ((1,), 1),
            ((2,), 1),
            ((7,), 13),
            ((9,), 34),
            ((13,), 233),
        ),
        step_budget_desc="<= 2500 interactions",
        step_budget_fn=_in04_budget,
    ),
    SynthTask(
        id="in05_tree_max_path_sum",
        title="Binary Tree Maximum Root-to-Leaf Path Sum",
        entry_agent="Solve",
        entry_wiring="Solve(out) ~ t;",
        input_types=("Tree",),
        output_type="Nat",
        description=(
            "Implement maximum root-to-leaf path sum on binary trees `Tree` (`Leaf/0`, "
            "`Node/3` = `Node(val, left, right)` where `val : Nat`) with entry agent `Solve/1` "
            "wired as `Solve(out) ~ t;`:\n"
            "- `max_path_sum(Leaf) = 0`\n"
            "- `max_path_sum(Node(val, l, r)) = val + max(max_path_sum(l), max_path_sum(r))`\n"
            "- Requires 2D tree fan-out (`Solve` on both subtrees in parallel), two-input Peano "
            "`Max` (either symmetric `S`-peeling polarity flip `Max`/`MaxS`, or `Dup`+`Era`), "
            "and `Add`, with ZERO unreachable garbage nodes."
        ),
        public_tests=(
            ((None,), 0),
            (([2, [3, None, None], [4, None, None]],), 6),
        ),
        hidden_tests=(
            (([5, None, None],), 5),
            (([1, [2, [3, None, None], None], [6, None, None]],), 7),
            (([0, [0, [4, None, None], [2, None, None]], [3, None, None]],), 4),
            (
                (
                    [
                        2,
                        [5, [1, None, None], [4, [3, None, None], None]],
                        [6, [2, None, None], [5, None, None]],
                    ],
                ),
                14,
            ),
            (
                (
                    [
                        3,
                        None,
                        [1, [0, None, [5, None, None]], [4, None, [2, None, None]]],
                    ],
                ),
                10,
            ),
        ),
    ),
    SynthTask(
        id="in06_peano_insertion_sort",
        title="Pure Interaction Net Ascending Insertion Sort on ListNat",
        entry_agent="Solve",
        entry_wiring="Solve(out) ~ xs;",
        input_types=("ListNat",),
        output_type="ListNat",
        description=(
            "Implement ascending sort on `ListNat` (`Nil/0`, `Cons/2`, elements `Z/0`, `S/1`) "
            "with entry agent `Solve/1` wired as `Solve(out) ~ xs;`.\n"
            "- Because inspecting a Peano number destroys its `S` constructors, you MUST compare "
            "elements non-destructively — either via a linear reconstructing comparator "
            "`MinMax(b, lo, hi) ~ a` routing `lo = min(a, b)` and `hi = max(a, b)`, OR by "
            "explicitly cloning both numbers with `Dup/2` before boolean comparison and erasing "
            "any unused wires with `Era/0`.\n"
            "- Must handle empty lists, singletons, zeros, duplicate values, already-sorted, and "
            "reverse-sorted lists with ZERO unreachable garbage nodes."
        ),
        public_tests=(
            (([3, 1, 2],), [1, 2, 3]),
            (([],), []),
        ),
        hidden_tests=(
            (([4],), [4]),
            (([5, 4, 3, 2, 1, 0],), [0, 1, 2, 3, 4, 5]),
            (([2, 0, 2, 1, 0, 2],), [0, 0, 1, 2, 2, 2]),
            (([1, 2, 3, 4, 5],), [1, 2, 3, 4, 5]),
            (([6, 1, 5, 0, 4, 2, 3, 1],), [0, 1, 1, 2, 3, 4, 5, 6]),
        ),
    ),
]


# ---------------------------------------------------------------------------
# 100% Verified Reference Solutions (in01..in06)
# ---------------------------------------------------------------------------


REFERENCE_SOLUTIONS: dict[str, str] = {
    "in01_peano_mul_linear": """\
agent Z/0;
agent S/1;
agent Solve/2;
agent Add/2;
agent Dup/2;
agent Era/0;

rule Era() >< Z() => {}
rule Era() >< S(x) => {
    Era() ~ x;
}

rule Dup(a, b) >< Z() => {
    Z() ~ a;
    Z() ~ b;
}
rule Dup(a, b) >< S(x) => {
    Dup(x1, x2) ~ x;
    S(x1) ~ a;
    S(x2) ~ b;
}

rule Add(y, out) >< Z() => {
    out ~ y;
}
rule Add(y, out) >< S(x) => {
    Add(y, r) ~ x;
    S(r) ~ out;
}

rule Solve(b, out) >< Z() => {
    Era() ~ b;
    Z() ~ out;
}
rule Solve(b, out) >< S(a) => {
    Dup(b1, b2) ~ b;
    Solve(b1, prod) ~ a;
    Add(prod, out) ~ b2;
}
""",
    "in02_list_reverse_linear": """\
agent Nil/0;
agent Cons/2;
agent Solve/1;
agent Rev/2;

rule Solve(out) >< Nil() => {
    Nil() ~ out;
}
rule Solve(out) >< Cons(h, t) => {
    Rev(Cons(h, Nil()), out) ~ t;
}

rule Rev(acc, out) >< Nil() => {
    out ~ acc;
}
rule Rev(acc, out) >< Cons(h, t) => {
    Rev(Cons(h, acc), out) ~ t;
}
""",
    "in03_binary_add_canonical": """\
agent BE/0;
agent B0/1;
agent B1/1;
agent Solve/2;
agent AddB0/2;
agent AddB1/2;
agent AddC/2;
agent AddCB0/2;
agent AddCB1/2;
agent Inc/1;

// Carry = 0 dispatch on a
rule Solve(b, out) >< BE() => {
    out ~ b;
}
rule Solve(b, out) >< B0(a) => {
    AddB0(a, out) ~ b;
}
rule Solve(b, out) >< B1(a) => {
    AddB1(a, out) ~ b;
}

// Carry = 0, a = B0(a') dispatch on b
rule AddB0(a, out) >< BE() => {
    B0(a) ~ out;
}
rule AddB0(a, out) >< B0(b) => {
    Solve(b, r) ~ a;
    B0(r) ~ out;
}
rule AddB0(a, out) >< B1(b) => {
    Solve(b, r) ~ a;
    B1(r) ~ out;
}

// Carry = 0, a = B1(a') dispatch on b
rule AddB1(a, out) >< BE() => {
    B1(a) ~ out;
}
rule AddB1(a, out) >< B0(b) => {
    Solve(b, r) ~ a;
    B1(r) ~ out;
}
rule AddB1(a, out) >< B1(b) => {
    AddC(b, r) ~ a;
    B0(r) ~ out;
}

// Carry = 1 dispatch on a
rule AddC(b, out) >< BE() => {
    Inc(out) ~ b;
}
rule AddC(b, out) >< B0(a) => {
    AddCB0(a, out) ~ b;
}
rule AddC(b, out) >< B1(a) => {
    AddCB1(a, out) ~ b;
}

// Carry = 1, a = B0(a') dispatch on b
rule AddCB0(a, out) >< BE() => {
    B1(a) ~ out;
}
rule AddCB0(a, out) >< B0(b) => {
    Solve(b, r) ~ a;
    B1(r) ~ out;
}
rule AddCB0(a, out) >< B1(b) => {
    AddC(b, r) ~ a;
    B0(r) ~ out;
}

// Carry = 1, a = B1(a') dispatch on b
rule AddCB1(a, out) >< BE() => {
    Inc(r) ~ a;
    B0(r) ~ out;
}
rule AddCB1(a, out) >< B0(b) => {
    AddC(b, r) ~ a;
    B0(r) ~ out;
}
rule AddCB1(a, out) >< B1(b) => {
    AddC(b, r) ~ a;
    B1(r) ~ out;
}

// Canonical binary increment (+1)
rule Inc(out) >< BE() => {
    B1(BE()) ~ out;
}
rule Inc(out) >< B0(x) => {
    B1(x) ~ out;
}
rule Inc(out) >< B1(x) => {
    Inc(r) ~ x;
    B0(r) ~ out;
}
""",
    "in04_fib_shared_dup": """\
agent Z/0;
agent S/1;
agent Solve/1;
agent FibLoop/3;
agent Add/2;
agent Dup/2;
agent Era/0;

rule Era() >< Z() => {}
rule Era() >< S(x) => {
    Era() ~ x;
}

rule Dup(a, b) >< Z() => {
    Z() ~ a;
    Z() ~ b;
}
rule Dup(a, b) >< S(x) => {
    Dup(x1, x2) ~ x;
    S(x1) ~ a;
    S(x2) ~ b;
}

rule Add(y, out) >< Z() => {
    out ~ y;
}
rule Add(y, out) >< S(x) => {
    Add(y, r) ~ x;
    S(r) ~ out;
}

rule Solve(out) >< Z() => {
    Z() ~ out;
}
rule Solve(out) >< S(n) => {
    FibLoop(S(Z()), S(Z()), out) ~ n;
}

rule FibLoop(a, b, out) >< Z() => {
    Era() ~ b;
    out ~ a;
}
rule FibLoop(a, b, out) >< S(k) => {
    Dup(b1, b2) ~ b;
    Add(b2, next_b) ~ a;
    FibLoop(b1, next_b, out) ~ k;
}
""",
    "in05_tree_max_path_sum": """\
agent Z/0;
agent S/1;
agent Leaf/0;
agent Node/3;
agent Solve/1;
agent Add/2;
agent Max/2;
agent MaxS/2;

rule Add(y, out) >< Z() => {
    out ~ y;
}
rule Add(y, out) >< S(x) => {
    Add(y, r) ~ x;
    S(r) ~ out;
}

rule Max(b, out) >< Z() => {
    out ~ b;
}
rule Max(b, out) >< S(a) => {
    MaxS(a, out) ~ b;
}
rule MaxS(a, out) >< Z() => {
    S(a) ~ out;
}
rule MaxS(a, out) >< S(b) => {
    Max(b, r) ~ a;
    S(r) ~ out;
}

rule Solve(out) >< Leaf() => {
    Z() ~ out;
}
rule Solve(out) >< Node(v, l, r) => {
    Solve(ml) ~ l;
    Solve(mr) ~ r;
    Max(mr, m) ~ ml;
    Add(m, out) ~ v;
}
""",
    "in06_peano_insertion_sort": """\
agent Z/0;
agent S/1;
agent Nil/0;
agent Cons/2;
agent Solve/1;
agent Insert/2;
agent MinMax/3;
agent MinMaxS/3;

// Non-destructive linear comparator: MinMax(b, lo, hi) ~ a routes lo = min(a,b), hi = max(a,b)
rule MinMax(b, lo, hi) >< Z() => {
    Z() ~ lo;
    b ~ hi;
}
rule MinMax(b, lo, hi) >< S(a) => {
    MinMaxS(a, lo, hi) ~ b;
}
rule MinMaxS(a, lo, hi) >< Z() => {
    Z() ~ lo;
    S(a) ~ hi;
}
rule MinMaxS(a, lo, hi) >< S(b) => {
    MinMax(b, lo_r, hi_r) ~ a;
    S(lo_r) ~ lo;
    S(hi_r) ~ hi;
}

// Insert x into sorted list ys
rule Insert(x, out) >< Nil() => {
    Cons(x, Nil()) ~ out;
}
rule Insert(x, out) >< Cons(h, t) => {
    MinMax(h, lo, hi) ~ x;
    Insert(hi, rest) ~ t;
    Cons(lo, rest) ~ out;
}

// Insertion sort entry
rule Solve(out) >< Nil() => {
    Nil() ~ out;
}
rule Solve(out) >< Cons(h, t) => {
    Solve(sorted_t) ~ t;
    Insert(h, out) ~ sorted_t;
}
""",
}


# ---------------------------------------------------------------------------
# 6 Devilish Interaction Net Tracing Tasks (int01..int06 — 12–28 lines each)
# ---------------------------------------------------------------------------


TRACE_TASKS: list[TraceTask] = [
    TraceTask(
        id="int01_dup_era_annihilate",
        title="Dup >< Dup Annihilation, Era >< Dup Cascade, and Peano Add",
        description=(
            "Reduce `net main(out)` to normal form and return `[decoded_nat, exact_interaction_steps]`. "
            "Watch carefully for the direct `Dup >< Dup` annihilation (1 step!) and the `Era >< Dup` "
            "garbage-collection cascade (which propagates `Era` through BOTH branches all the way to `Z()`)."
        ),
        code="""\
// Dup >< Dup annihilation, Era >< Dup erasure cascade, and Peano Add
rule Era() >< Z() => {}
rule Era() >< S(x) => { Era() ~ x; }
rule Era() >< Dup(a, b) => { Era() ~ a; Era() ~ b; }
rule Dup(a, b) >< Dup(c, d) => { a ~ c; b ~ d; }
rule Dup(a, b) >< Z() => { Z() ~ a; Z() ~ b; }
rule Dup(a, b) >< S(x) => { Dup(x1, x2) ~ x; S(x1) ~ a; S(x2) ~ b; }
rule Add(y, out) >< Z() => { out ~ y; }
rule Add(y, out) >< S(x) => { Add(y, r) ~ x; S(r) ~ out; }

net main(out) {
    Dup(x, y) ~ Dup(S(S(Z())), S(S(S(Z()))));
    Dup(a, b) ~ x;
    Era() ~ Dup(b, S(Z()));
    Add(a, s) ~ y;
    Add(S(Z()), out) ~ s;
}""",
        output_type="Nat",
        expected_output=[6, 20],
        mechanisms=("dup_dup_annihilation", "era_dup_propagation", "dup_nat", "add_nat"),
        traps=(
            "`Dup(x, y) ~ Dup(2, 3)` annihilates in 1 step into `x=2, y=3`; `Era() ~ Dup(b, 1)` "
            "costs 1 (`Era><Dup`) + 3 (`Era` on 2) + 2 (`Era` on 1) = 6 erasure steps; "
            "`Add(S(Z()), out) ~ s` recurses on `s = 5` (6 steps), NOT on `1`!"
        ),
    ),
    TraceTask(
        id="int02_alternating_wire_reverse",
        title="Two-State Alternating Wire-Reversing List Accumulator + SwapTop",
        description=(
            "Reduce `net main(out)` to normal form and return `[decoded_list_nat, exact_interaction_steps]`. "
            "Two-state agents `RevA`/`RevB` alternate on every `Cons` while reversing the spine; "
            "`DropHead` erases the new head (counting every `Era` step!), and `SwapTop`/`Swap1` "
            "flips port polarity to swap the next two elements."
        ),
        code="""\
// Alternating RevA/RevB wire-reversing list accumulator + DropHead + SwapTop
rule RevA(acc, out) >< Nil() => { out ~ acc; }
rule RevA(acc, out) >< Cons(h, t) => { RevB(Cons(S(h), acc), out) ~ t; }
rule RevB(acc, out) >< Nil() => { out ~ acc; }
rule RevB(acc, out) >< Cons(h, t) => { RevA(Cons(S(S(h)), acc), out) ~ t; }
rule DropHead(out) >< Cons(h, t) => { Era() ~ h; out ~ t; }
rule SwapTop(out) >< Cons(a, t) => { Swap1(a, out) ~ t; }
rule Swap1(a, out) >< Cons(b, t) => { Cons(b, Cons(a, t)) ~ out; }
rule Era() >< Z() => {}
rule Era() >< S(x) => { Era() ~ x; }

net main(out) {
    RevA(Nil(), rev) ~ Cons(S(S(Z())), Cons(Z(), Cons(S(Z()), Cons(S(S(S(Z()))), Cons(Z(), Nil())))));
    DropHead(trimmed) ~ rev;
    SwapTop(out) ~ trimmed;
}""",
        output_type="ListNat",
        expected_output=[[2, 5, 2, 3], 11],
        mechanisms=("wire_reversing_accumulator", "alternating_states", "era_nat", "polarity_flip_swap"),
        traps=(
            "Input `[2, 0, 1, 3, 0]` has 5 elements: `RevA(+1)` and `RevB(+2)` alternate to build "
            "`rev = [1, 5, 2, 2, 3]` in 6 steps (`5 Cons + 1 Nil` hitting `RevB`); `DropHead` takes 1 "
            "step + 2 `Era` steps (`S`, `Z`) on `1`; `SwapTop` + `Swap1` takes 2 steps swapping `5` and `2`."
        ),
    ),
    TraceTask(
        id="int03_lamping_dup0_dup1_commute",
        title="Lamping Labeled Duplicators: Double Dup0 >< Dup1 Commutation & Annihilation",
        description=(
            "Reduce `net main(out)` to normal form and return `[decoded_nat, exact_interaction_steps]`. "
            "Features Lamping's labeled duplicators: same-label `Dup0 >< Dup0` annihilates in 1 step, "
            "whereas different-label `Dup0 >< Dup1` **commutes** by spawning 4 agents (2 `Dup1`s and 2 `Dup0`s)!"
        ),
        code="""\
// Lamping labeled duplicators: Double Dup0 >< Dup1 commutation + Dup0 >< Dup0 annihilation + Era >< Dup0
rule Dup0(a, b) >< Dup0(c, d) => { a ~ c; b ~ d; }
rule Dup0(a, b) >< Dup1(c, d) => {
    Dup1(x1, x2) ~ a; Dup1(y1, y2) ~ b;
    Dup0(x1, y1) ~ c; Dup0(x2, y2) ~ d;
}
rule Dup1(a, b) >< Z() => { Z() ~ a; Z() ~ b; }
rule Dup1(a, b) >< S(x) => { Dup1(x1, x2) ~ x; S(x1) ~ a; S(x2) ~ b; }
rule Era() >< Dup0(a, b) => { Era() ~ a; Era() ~ b; }
rule Era() >< Z() => {}
rule Era() >< S(x) => { Era() ~ x; }
rule Add(y, out) >< Z() => { out ~ y; }
rule Add(y, out) >< S(x) => { Add(y, r) ~ x; S(r) ~ out; }

net main(out) {
    Dup0(S(Z()), S(S(Z()))) ~ Dup1(c, d);
    Dup0(p, q) ~ c;
    Dup1(u, v) ~ d;
    Dup0(r, s) ~ u;
    Era() ~ v;
    Add(q, t1) ~ p;
    Add(s, t2) ~ r;
    Add(t2, out) ~ t1;
}""",
        output_type="Nat",
        expected_output=[6, 28],
        mechanisms=("lamping_dup0_dup1_commutation", "dup0_dup0_annihilation", "era_dup0", "add_nat"),
        traps=(
            "First `Dup0 >< Dup1` clones `(1, 2)` via `Dup1` (2 + 3 = 5 steps) into two `Dup0`s (`c` and `d`); "
            "`d` meets a SECOND `Dup1(u, v)`, triggering a second commutation + 5 `Dup1` cloning steps! "
            "`v` is erased via `Era >< Dup0` (1 + 2 + 3 = 6 steps); `c` and `u` each annihilate in 1 step."
        ),
    ),
    TraceTask(
        id="int04_binary_ripple_and_dup",
        title="Canonical Little-Endian Bin Ripple-Carry, DblInc, Dup & Era",
        description=(
            "Reduce `net main(out)` to normal form and return `[decoded_bin_int, exact_interaction_steps]`. "
            "Recall little-endian `Bin`: `BE() = 0`, `B0(x) = 2x`, `B1(x) = 2x + 1` (LSB is outermost!)."
        ),
        code="""\
// Canonical little-endian Bin: Dup, Inc ripple-carry, DblInc (2x+1), and Era
rule Dup(a, b) >< BE() => { BE() ~ a; BE() ~ b; }
rule Dup(a, b) >< B0(x) => { Dup(x1, x2) ~ x; B0(x1) ~ a; B0(x2) ~ b; }
rule Dup(a, b) >< B1(x) => { Dup(x1, x2) ~ x; B1(x1) ~ a; B1(x2) ~ b; }
rule Era() >< BE() => {}
rule Era() >< B0(x) => { Era() ~ x; }
rule Era() >< B1(x) => { Era() ~ x; }
rule Inc(out) >< BE() => { B1(BE()) ~ out; }
rule Inc(out) >< B0(x) => { B1(x) ~ out; }
rule Inc(out) >< B1(x) => { Inc(r) ~ x; B0(r) ~ out; }
rule DblInc(out) >< B0(x) => { B1(B0(x)) ~ out; }
rule DblInc(out) >< B1(x) => { B1(B1(x)) ~ out; }

net main(out) {
    Dup(a, b) ~ B1(B0(B1(BE())));
    Inc(c) ~ a;
    Inc(d) ~ c;
    Inc(e) ~ d;
    DblInc(out) ~ e;
    Era() ~ b;
}""",
        output_type="Bin",
        expected_output=[17, 16],
        mechanisms=("canonical_bin", "ripple_carry_inc", "dup_bin", "era_bin"),
        traps=(
            "`B1(B0(B1(BE())))` is `1 + 2*(0 + 2*1) = 5` (4 nodes: `Dup` takes 4 steps, `Era` takes 4 steps). "
            "Three `Inc` passes take: `5->6` (2 steps: `B1, B0`), `6->7` (1 step: `B0`), `7->8` (4 steps: `B1, B1, B1, BE`), "
            "and `DblInc` on `8 = B0(...)` takes 1 step yielding `2*8 + 1 = 17` (total `4 + 4 + 2 + 1 + 4 + 1 = 16`)."
        ),
    ),
    TraceTask(
        id="int05_church_two_beta_era",
        title="Lambda-Calculus Interaction Net: Church Two + K-Combinator + Era >< Era",
        description=(
            "Reduce `net main(out)` to normal form and return `[decoded_nat, exact_interaction_steps]`. "
            "Encodes lambda-calculus `Lam(var, body)` and `App(arg, ret)` directly in Interaction Nets. "
            "Watch closely what happens when `Era()` erases the discarded closed function `Lam(z, S(z))`!"
        ),
        code="""\
// Lambda-calculus: Church Two + K-combinator erasing Lam(z, S(z)) (hits Era >< Era!)
rule App(arg, ret) >< Lam(var, body) => { arg ~ var; ret ~ body; }
rule Era() >< Lam(var, body) => { Era() ~ var; Era() ~ body; }
rule Era() >< S(x) => { Era() ~ x; }
rule Era() >< Era() => {}
rule Dup(f1, f2) >< Lam(var, body) => {
    Lam(v1, b1) ~ f1; Lam(v2, b2) ~ f2;
    Dup(v1, v2) ~ var; Dup(b1, b2) ~ body;
}
rule Dup(a, b) >< S(x) => { Dup(x1, x2) ~ x; S(x1) ~ a; S(x2) ~ b; }
rule Dup(a, b) >< Dup(c, d) => { a ~ c; b ~ d; }

net main(out) {
    Dup(f1, f2) ~ f;
    App(x, y) ~ f1; App(y, r) ~ f2;
    two ~ Lam(f, Lam(x, r));
    k_comb ~ Lam(ka, Lam(kb, ka));
    Era() ~ kb;
    App(Lam(n, S(S(n))), k1) ~ k_comb;
    App(Lam(z, S(z)), inc_fn) ~ k1;
    App(inc_fn, t1) ~ two;
    App(S(Z()), out) ~ t1;
}""",
        output_type="Nat",
        expected_output=[5, 13],
        mechanisms=("lambda_beta", "era_lam_and_era_era", "dup_lam_and_dup_dup", "church_numeral"),
        traps=(
            "Erasing `Lam(z, S(z))` takes THREE steps: `Era >< Lam`, `Era >< S`, AND `Era >< Era` "
            "when the two `Era`s collide along bound wire `z`! Likewise duplicating `Lam(n, S(S(n)))` "
            "takes FOUR steps: `Dup >< Lam`, `Dup >< S` (x2), AND `Dup >< Dup` annihilation along `n`!"
        ),
    ),
    TraceTask(
        id="int06_optimal_higher_order_sharing",
        title="Grand HVM/Lamping Gauntlet: Optimal Sharing of Non-Linear Lambda via Dup0 & Dup1",
        description=(
            "Reduce `net main(out)` to normal form and return `[decoded_nat, exact_interaction_steps]`. "
            "This is the canonical Lamping / HVM optimal sharing benchmark: Church numeral `Two` "
            "(using `Dup1` to duplicate its function argument `f`) is applied to the NON-LINEAR "
            "doubling lambda `dbl = lam x. x + x` (using `Dup0` internally) and `2` (`S(S(Z()))`)."
        ),
        code="""\
// Grand HVM/Lamping Optimal Sharing: Church Two (Dup1) applied to non-linear dbl = lam x. x+x (Dup0)
rule App(arg, ret) >< Lam(var, body) => { arg ~ var; ret ~ body; }
rule Dup1(a, b) >< Dup1(c, d) => { a ~ c; b ~ d; }
rule Dup0(a, b) >< Dup1(c, d) => {
    Dup1(x1, x2) ~ a; Dup1(y1, y2) ~ b;
    Dup0(x1, y1) ~ c; Dup0(x2, y2) ~ d;
}
rule Dup1(f1, f2) >< Lam(var, body) => {
    Lam(v1, b1) ~ f1; Lam(v2, b2) ~ f2;
    Dup1(v1, v2) ~ var; Dup1(b1, b2) ~ body;
}
rule Dup1(a, b) >< Add(y, r) => {
    Add(y1, r1) ~ a; Add(y2, r2) ~ b;
    Dup1(y1, y2) ~ y; Dup1(r1, r2) ~ r;
}
rule Dup0(a, b) >< Z() => { Z() ~ a; Z() ~ b; }
rule Dup0(a, b) >< S(x) => { Dup0(x1, x2) ~ x; S(x1) ~ a; S(x2) ~ b; }
rule Add(y, out) >< Z() => { out ~ y; }
rule Add(y, out) >< S(x) => { Add(y, r) ~ x; S(r) ~ out; }

net main(out) {
    Dup0(x1, x2) ~ dx; Add(x2, dr) ~ x1; dbl ~ Lam(dx, dr);
    Dup1(f1, f2) ~ tf; App(ta, ty) ~ f1; App(ty, tr) ~ f2;
    two ~ Lam(tf, Lam(ta, tr));
    App(dbl, step1) ~ two;
    App(S(S(Z())), out) ~ step1;
}""",
        output_type="Nat",
        expected_output=[8, 25],
        mechanisms=(
            "lambda_beta",
            "dup1_lam",
            "lamping_dup0_dup1_commutation",
            "dup1_add_commutation",
            "dup1_dup1_annihilation",
            "dup0_nat",
            "add_nat",
        ),
        traps=(
            "Cloning `dbl` takes 5 graph steps (`Dup1><Lam`, `Dup1><Dup0` commutation, `Dup1><Add` "
            "commutation, and TWO `Dup1><Dup1` annihilations!) before the two independent copies run "
            "`dbl(2)=4` (1 App + 3 Dup0 + 3 Add = 7 steps) and `dbl(4)=8` (1 App + 5 Dup0 + 5 Add = 11 steps), "
            "plus 2 initial `App><Lam` steps = 25 total interactions!"
        ),
    ),
]


# ---------------------------------------------------------------------------
# Lookup, Prompt Builders, Evaluators & Self-Verification
# ---------------------------------------------------------------------------


def get_synth_task(task_id: str) -> SynthTask:
    """Return a SynthTask by its unique ID."""
    for task in SYNTH_TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown PotetoNet synthesis task id: {task_id!r}")


def get_trace_task(task_id: str) -> TraceTask:
    """Return a TraceTask by its unique ID."""
    for task in TRACE_TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown PotetoNet trace task id: {task_id!r}")


def _format_value_example(kind: str, value: Any) -> str:
    if kind == "Tree":
        return json.dumps(value)
    return json.dumps(value)


def build_synth_prompt(task: SynthTask) -> str:
    """Build a self-contained synthesis prompt including the 1-page spec and public examples."""
    example_lines: list[str] = []
    for idx, (inp_tuple, expected) in enumerate(task.public_tests, start=1):
        args_desc = ", ".join(
            _format_value_example(kind, val)
            for kind, val in zip(task.input_types, inp_tuple)
        )
        out_desc = _format_value_example(task.output_type, expected)
        example_lines.append(f"- Example {idx}: input `({args_desc})` -> `{out_desc}`")
    examples = "\n".join(example_lines)
    budget_note = (
        f"\n- **Step Budget**: {task.step_budget_desc}\n"
        if task.step_budget_desc
        else "\n"
    )
    return (
        f"{POTETONET_SPEC}\n\n"
        f"## Synthesis Task: {task.title} (`{task.id}`)\n\n"
        f"- **Entry wiring**: `{task.entry_wiring}`\n"
        f"- **Input type(s)**: `{', '.join(task.input_types)}` -> **Output type**: `{task.output_type}`"
        f"{budget_note}\n"
        f"{task.description}\n\n"
        f"### Public Examples\n{examples}\n\n"
        "Output ONLY valid PotetoNet source code (agent declarations and interaction rules) "
        "inside a single fenced code block (```potetonet ... ```). Do NOT define `net main`."
    )


def build_trace_prompt(task: TraceTask) -> str:
    """Build a self-contained forward-tracing prompt including the spec and program."""
    return (
        f"{POTETONET_SPEC}\n\n"
        f"## Tracing Task: {task.title} (`{task.id}`)\n\n"
        f"{task.description}\n\n"
        f"**Strong Confluence Guarantee**: In Lafont Interaction Nets, EVERY valid active-pair "
        f"reduction order yields the **EXACT SAME normal form AND the EXACT SAME total number of "
        f"interaction steps**.\n\n"
        f"```potetonet\n{task.code}\n```\n\n"
        f"Output type of `out`: `{task.output_type}`.\n"
        "Mentally reduce `net main(out)` to normal form and output ONLY the exact JSON 2-element "
        "list `[decoded_value, exact_interaction_steps]` inside a ```json fenced block."
    )


def evaluate_synth(
    task_id: str,
    source: str,
    include_hidden: bool = True,
    max_steps: int = 50_000,
) -> dict[str, Any]:
    """Evaluate a candidate PotetoNet source string against a synthesis task."""
    task = get_synth_task(task_id)
    tests = task.all_tests if include_hidden else task.public_tests
    return pn.evaluate_tests(
        source=source,
        tests=tests,
        input_types=task.input_types,
        output_type=task.output_type,
        entry_agent=task.entry_agent,
        max_steps=max_steps,
        step_budget_fn=task.step_budget_fn,
    )


def _extract_json_value(text: str) -> tuple[bool, Any, str | None]:
    """Extract a JSON value from a raw LLM response string."""
    candidates: list[str] = []
    fenced = re.findall(r"```(?:json|JSON)?\s*\n(.*?)```", text, flags=re.DOTALL)
    for blk in reversed(fenced):
        s = blk.strip()
        if s:
            candidates.append(s)
    stripped = text.strip()
    if stripped:
        candidates.append(stripped)
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        if lines:
            candidates.append(lines[-1])
        i = stripped.find("[")
        j = stripped.rfind("]")
        if i != -1 and j > i:
            candidates.append(stripped[i : j + 1])

    seen: set[str] = set()
    last_err = "Empty response"
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        try:
            return True, json.loads(cand), None
        except json.JSONDecodeError as exc:
            last_err = str(exc)
    return False, None, f"Failed to parse JSON value: {last_err}"


def evaluate_trace(task_id: str, response: str) -> dict[str, Any]:
    """Evaluate a candidate JSON response against a PotetoNet tracing task."""
    task = get_trace_task(task_id)
    ok, parsed, err = _extract_json_value(response)
    if not ok:
        return {
            "passed": False,
            "error_type": "ParseError",
            "error_message": err,
            "expected": task.expected_output,
            "actual": None,
        }
    matched = pn.strict_equal(parsed, task.expected_output)
    return {
        "passed": bool(matched),
        "error_type": None if matched else "WrongAnswer",
        "error_message": None if matched else f"Expected {task.expected_output!r}, got {parsed!r}",
        "expected": task.expected_output,
        "actual": parsed,
    }


def verify_all(max_steps: int = 50_000) -> dict[str, dict[str, Any]]:
    """Verify all 6 synthesis reference solutions (42/42 tests) and all 6 trace tasks."""
    report: dict[str, dict[str, Any]] = {}

    for task in SYNTH_TASKS:
        source = REFERENCE_SOLUTIONS[task.id]
        eval_res = evaluate_synth(
            task.id,
            source,
            include_hidden=True,
            max_steps=max_steps,
        )
        # Also verify Strong Confluence (LIFO matches FIFO on every test!)
        eval_lifo = pn.evaluate_tests(
            source=source,
            tests=task.all_tests,
            input_types=task.input_types,
            output_type=task.output_type,
            entry_agent=task.entry_agent,
            max_steps=max_steps,
            step_budget_fn=task.step_budget_fn,
            strategy="lifo",
        )
        confluent = (
            bool(eval_lifo["passed"])
            and eval_res["step_counts"] == eval_lifo["step_counts"]
        )
        report[task.id] = {
            "kind": "synthesis",
            "passed": bool(eval_res["passed"] and confluent),
            "num_passed": eval_res["num_passed"],
            "num_total": eval_res["num_total"],
            "error_type": eval_res["error_type"],
            "error_message": eval_res["error_message"],
            "step_counts": eval_res["step_counts"],
            "confluent_fifo_lifo": confluent,
        }

    for task in TRACE_TASKS:
        val_fifo, steps_fifo = pn.run_net(
            task.code,
            net_name="main",
            output_type=task.output_type,
            max_steps=max_steps,
            strategy="fifo",
        )
        val_lifo, steps_lifo = pn.run_net(
            task.code,
            net_name="main",
            output_type=task.output_type,
            max_steps=max_steps,
            strategy="lifo",
        )
        actual = [val_fifo, steps_fifo]
        matched = pn.strict_equal(actual, task.expected_output)
        confluent = pn.strict_equal([val_lifo, steps_lifo], actual)
        line_count = len(task.code.strip().splitlines())
        report[task.id] = {
            "kind": "trace",
            "passed": bool(matched and confluent and 12 <= line_count <= 28),
            "expected": task.expected_output,
            "actual": actual,
            "lines": line_count,
            "confluent_fifo_lifo": confluent,
        }

    return report


__all__ = [
    "LANGUAGE_ID",
    "LANGUAGE_NAME",
    "POTETONET_SPEC",
    "LANGUAGE_SPEC",
    "SynthTask",
    "TraceTask",
    "SYNTH_TASKS",
    "TRACE_TASKS",
    "REFERENCE_SOLUTIONS",
    "get_synth_task",
    "get_trace_task",
    "build_synth_prompt",
    "build_trace_prompt",
    "evaluate_synth",
    "evaluate_trace",
    "verify_all",
]
