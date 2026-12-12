"""Study 03 Real Language #3 (`PotetoEffect`): First-Class Multi-Shot Algebraic
Effects & Delimited Continuations Benchmark Suite.

Exports:
  - `POTETOEFFECT_SPEC`: Concise 1-page specification covering pure functional
    syntax, deep (`handle`) vs. shallow (`shallow_handle`) handlers, multi-shot
    `resume(k, val)`, handler nesting order, and two tiny worked examples.
  - `SYNTH_TASKS`: 6 synthesis tasks (`ef01`..`ef06`), each with 2 public + 5
    hidden = 7 tests (42 tests total), all requiring genuine algebraic effect
    handlers (`perform` / `handle` or `shallow_handle` / `resume`).
  - `TRACE_TASKS`: 6 devilish multi-shot forward tracing tasks (`et01`..`et06`),
    each a self-contained 22–45 line program executing cleanly in < 5,000 steps.
  - `REFERENCE_SOLUTIONS`: 100% verified PotetoEffect reference solutions for
    every synthesis task.
  - `evaluate_synth(task_id, source, ...)`: Evaluate a candidate solution against
    a synthesis task's tests.
  - `verify_all()`: Verify all 6 reference solutions (42/42 tests) and all 6
    trace tasks (exact output & step budget < 5,000).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from languages import potetoeffect as pe


POTETOEFFECT_SPEC: str = r"""# PotetoEffect Language Specification (v1.0)

PotetoEffect is a pure functional programming language with **first-class multi-shot
algebraic effects and delimited continuations** (inspired by Koka, Eff, and OCaml 5).
There are **zero mutable variables**, **zero loops** (`while`/`for`), and **zero assignment
statements**—all iteration is recursion, and all stateful/nondeterministic/coroutine control
flow is expressed through algebraic effect handlers.

## 1. Values, Comments & Syntax
- Comments: `-- ...` to end of line.
- Pure immutable values: `int`, `bool` (`true`, `false`; strict `true != 1`), `str`,
  immutable lists `[e1, e2, ...]`, tuples `()` / `(e1, e2, ...)`, closures `fn(x, y) => expr`,
  and first-class delimited continuations `k`.
- Top-level functions (mutually and self-recursive, terminated with `;`):
  ```
  def name(p1, p2) = expr;
  ```
- Expressions (standard strict left-to-right call-by-value evaluation):
  - `let x = e1 in e2` and tuple destructuring `let (a, b) = e1 in e2` (use `_` to ignore)
  - `if cond then e1 else e2` (strict `bool` condition)
  - `match xs { [] => e1 | h :: t => e2 }` (also supports list literals `[a]`, nested cons
    `a :: b :: rest`, tuples `(a, b)`, literals, and `_` wildcard)
  - `fn(x, y) => expr` and calls `f(a, b)` (parenthesize closures before `::`, e.g. `(fn() => ...) :: xs`)
  - Operators (standard precedence): `or`, `and` (short-circuiting strict `bool`), `not`,
    comparisons `==`, `!=`, `<`, `<=`, `>`, `>=` (non-chained), list ops `::` (cons) and `++`
    (concat, right-associative), `+`, `-`, `*`, `/` (floor int div), `%`, unary `-`.
  - Builtins: `len(xs)`, `head(xs)`, `tail(xs)`, `rev(xs)`, `fst(p)`, `snd(p)`, `abs(x)`,
    `min(a, b)`, `max(a, b)`, `is_list(x)`.

## 2. Algebraic Effects: `perform`, Deep `handle`, Shallow `shallow_handle`, and `resume`
- **Perform an effect**: `perform EffName(arg_expr)` (use `perform EffName(())` for unit arg
  or `perform EffName((a, b))` for multiple args). Unwinds to the nearest dynamically enclosing
  handler with a clause for `EffName`, capturing the delimited continuation `k`.
- **Deep handler (`handle`)**:
  ```
  handle expr with {
      return x => ret_expr
      | Eff1(arg, k) => handler_expr1
      | Eff2(arg, k) => handler_expr2
  }
  ```
  - If `return x => ...` is omitted, it defaults to `return x => x`.
  - `k` **STAYS WRAPPED** in this same `handle` block (including its `return` clause!).
  - Calling `resume(k, val)` re-enters `expr` with `val` and returns the handled result:
    - **0 calls to `resume`**: aborts `expr` (skips `return` clause!).
    - **1 call to `resume`**: resumes normally.
    - **2+ calls to `resume`**: clones the immutable continuation and runs the rest of `expr`
      multiple times independently (`resume(k, v1)` then `resume(k, v2)` never leak state!).
  - Effects performed inside a handler clause or `return` clause propagate to **outer** handlers.
- **Shallow handler (`shallow_handle`)**:
  Same syntax as `handle`, **EXCEPT** `k` is **NOT** re-wrapped in this handler (and this
  handler's `return` clause is discarded once an effect clause triggers!). Subsequent effects
  inside `resume(k, val)` escape to whatever handler wraps the `resume` call—essential for
  step-by-step coroutines, queues, and lazy generators (e.g., `shallow_handle thunk() with {
  return _ => ... | Yield(v, k) => (true, v, fn() => resume(k, ())) }`).
- **Handler nesting order flips semantics**:
  - `State` **inside** `Nondet`: `Flip` captures the `State` handler inside `k`, so each
    cloned branch gets **local backtracking state** that rolls back automatically.
  - `Nondet` **inside** `State`: `State` sits outside `Flip`, so state updates from branch 1
    (even a branch that later aborts!) **persist globally** into branch 2.

## 3. Worked Examples
```
-- Example 1 (4-line multi-shot Flip): explores true-branch then false-branch
def flip_pair() =
    handle (let a = perform Flip(()) in let b = perform Flip(()) in [a, b]) with {
        return x => [x]
        | Flip(_, k) => resume(k, true) ++ resume(k, false)
    };
-- flip_pair() == [[true, true], [true, false], [false, true], [false, false]]

-- Example 2 (5-line State handler): returns a state-transformer closure applied to init
def with_state(init, thunk) =
    (handle thunk() with {
        return x => fn(s) => (x, s)
        | Get(_, k) => fn(s) => resume(k, s)(s)
        | Put(ns, k) => fn(_) => resume(k, ())(ns)
    })(init);
-- with_state(10, fn() => let v = perform Get(()) in let _ = perform Put(v + 5) in v * 2) == (20, 15)
```
"""


# =============================================================================
# Data Classes
# =============================================================================


@dataclass(frozen=True)
class SynthTask:
    """Single PotetoEffect synthesis benchmark task (2 public + 5 hidden tests)."""

    id: str
    title: str
    params: tuple[str, ...]
    required_effects: tuple[str, ...]
    requires_shallow: bool
    description: str
    public_tests: tuple[tuple[tuple[Any, ...], Any], ...]
    hidden_tests: tuple[tuple[tuple[Any, ...], Any], ...]

    @property
    def all_tests(self) -> tuple[tuple[tuple[Any, ...], Any], ...]:
        return self.public_tests + self.hidden_tests


@dataclass(frozen=True)
class TraceTask:
    """Single PotetoEffect forward mental execution / tracing benchmark task."""

    id: str
    title: str
    description: str
    code: str
    func_name: str
    args: tuple[Any, ...]
    call_str: str
    expected_output: Any
    mechanisms: tuple[str, ...]
    traps: str


# =============================================================================
# 6 Synthesis Tasks (ef01..ef06) — 42 Total Tests (7 Each)
# =============================================================================

SYNTH_TASKS: list[SynthTask] = [
    SynthTask(
        id="ef01_nondet_subset_sum",
        title="Multi-Shot Nondeterministic Subset Sum",
        params=("nums", "target"),
        required_effects=("Flip",),
        requires_shallow=False,
        description=(
            "Define `def solve(nums, target)` where `nums` is a list of positive integers "
            "and `target` is a non-negative integer. Using a multi-shot `Flip` algebraic "
            "effect handler (`perform Flip(())`, handled with deep `handle` resuming `k` "
            "with `true` then `false`), return ALL subsets of `nums` whose elements sum to "
            "`target`.\n"
            "- Preserve the original left-to-right element order within each subset.\n"
            "- Output subsets in strict **true-before-false** exploration order (at each "
            "position from left to right, include the element first, then exclude it).\n"
            "- Treat duplicate values at distinct indices independently; if `target == 0` "
            "and `nums == []`, return `[[]]`; if no subset matches, return `[]`."
        ),
        public_tests=(
            (([2, 3, 5, 6], 8), [[2, 6], [3, 5]]),
            (([1, 2, 3], 3), [[1, 2], [3]]),
        ),
        hidden_tests=(
            (([], 0), [[]]),
            (([2, 4, 6], 5), []),
            (([1, 1, 2, 2], 3), [[1, 2], [1, 2], [1, 2], [1, 2]]),
            (([3, 1, 4, 2, 5], 6), [[3, 1, 2], [1, 5], [4, 2]]),
            (([1, 2, 3, 4, 5, 6], 10), [[1, 2, 3, 4], [1, 3, 6], [1, 4, 5], [2, 3, 5], [4, 6]]),
        ),
    ),
    SynthTask(
        id="ef02_local_vs_global_state_search",
        title="Composed Local Backtracking State vs. Global Tick Counter",
        params=("nums", "target"),
        required_effects=("Tick", "Flip", "GetAcc", "AddAcc"),
        requires_shallow=False,
        description=(
            "Define `def solve(nums, target)` where `nums` is a list of positive integers "
            "and `target` is a non-negative integer. Implement a pruned subset-sum counter "
            "using **THREE composed algebraic effects** nested in the exact order so local "
            "accumulator state (`GetAcc`/`AddAcc`) rolls back across branches while the "
            "global counter (`Tick`) persists across ALL branches.\n\n"
            "Exact deterministic traversal protocol for `search(xs, target)`:\n"
            "1. Immediately perform `Tick(())` upon entering `search` (counts every visited "
            "node, including leaves and pruned nodes).\n"
            "2. Read the current local running sum `cur = perform GetAcc(())` (initialized to `0`).\n"
            "3. If `cur > target`, immediately prune and return `0` without expanding children.\n"
            "4. Otherwise match `xs`:\n"
            "   - `[]`: return `1` if `cur == target`, else `0`.\n"
            "   - `h :: t`: perform `take = perform Flip(())` (explore `true` before `false`).\n"
            "     If `take`, perform `AddAcc(h)` then recurse `search(t, target)`; "
            "otherwise recurse `search(t, target)` without calling `AddAcc`.\n\n"
            "Return the 2-element list `[valid_subsets_count, total_ticks]`."
        ),
        public_tests=(
            (([2, 3], 3), [1, 7]),
            (([4, 2, 3], 5), [1, 13]),
        ),
        hidden_tests=(
            (([], 0), [1, 1]),
            (([5, 6], 3), [0, 5]),
            (([2, 4, 3, 5, 1], 6), [3, 41]),
            (([1, 1, 1, 1], 2), [6, 29]),
            (([3, 2, 5, 1, 4], 7), [3, 49]),
        ),
    ),
    SynthTask(
        id="ef03_round_robin_scheduler",
        title="Cooperative Continuation-Queue Round-Robin Scheduler (Shallow Handler)",
        params=("tasks",),
        required_effects=("Emit", "Yield"),
        requires_shallow=True,
        description=(
            "Define `def solve(tasks)` where `tasks` is a list of cooperative fiber scripts "
            "(each script is a list of integers). Spawn each script as a cooperative fiber "
            "performing `Emit(v)` and `Yield(())` and returning `()`:\n"
            "- For each command `c` in a fiber's list (left-to-right):\n"
            "  - `c > 0`: perform `Emit(c)`, then perform `Yield(())`.\n"
            "  - `c == 0`: perform `Yield(())` only (give up timeslice without emitting).\n"
            "  - `c < 0`: perform `Emit(-c)` only (emit burst value and keep running without yielding).\n"
            "- When a fiber reaches `[]`, it returns `()`.\n\n"
            "Write a real FIFO continuation-queue round-robin scheduler using **`shallow_handle`** "
            "storing suspended continuations in a queue list:\n"
            "- Pop the front fiber and run it under `shallow_handle`:\n"
            "  - `return _`: fiber finished; drop it and schedule the remaining queue.\n"
            "  - `Emit(v, k)`: output `v` and **keep running the same fiber** at the front of the queue.\n"
            "  - `Yield(_, k)`: suspend the fiber and push its resumed continuation to the **back** of the queue.\n"
            "Return the list of all emitted integers in exact execution order."
        ),
        public_tests=(
            (([[1, 2, 3], [10, 20], [100]],), [1, 10, 100, 2, 20, 3]),
            (([[-1, 2], [0, 10], [100]],), [1, 2, 100, 10]),
        ),
        hidden_tests=(
            (([],), []),
            (([[], [5, 6], [], [7]],), [5, 7, 6]),
            (([[-1, -2, 3], [-4, 5]],), [1, 2, 3, 4, 5]),
            (([[0, 0, 1], [2, 0, 3], [4]],), [2, 4, 1, 3]),
            (([[-10, 0, 20], [1, -2, 3], [0, -9, -8, 7]],), [10, 1, 20, 2, 3, 9, 8, 7]),
        ),
    ),
    SynthTask(
        id="ef04_exact_prob_inference",
        title="Exact Rational Probabilistic Inference Handler",
        params=("coins", "k_target"),
        required_effects=("Flip", "Fail"),
        requires_shallow=False,
        description=(
            "Define `def solve(coins, k_target)` where `coins` is a list of biased coins "
            "`[[p1, q1], [p2, q2], ...]` (coin `i` lands Heads with exact rational probability "
            "`p_i / q_i`, where `0 <= p_i <= q_i` and `q_i > 0`) and `k_target` is a non-negative "
            "integer.\n"
            "Using an algebraic effect handler over `Flip((p, q))` (multi-shot weighted "
            "resumption) and `Fail(())` (0-shot abort returning `(0, 1)` for `observe(cond)`), "
            "compute the **exact reduced rational probability `[num, den]`** (reduced by GCD "
            "with `den > 0`, or `[0, 1]` when probability is zero) that flipping all coins "
            "independently in order produces:\n"
            "1. **EXACTLY `k_target` Heads**, AND\n"
            "2. **NO two consecutive Heads**."
        ),
        public_tests=(
            (([[1, 2], [1, 2], [1, 2]], 2), [1, 8]),
            (([[1, 3], [2, 5], [1, 2]], 1), [13, 30]),
        ),
        hidden_tests=(
            (([], 0), [1, 1]),
            (([[1, 2], [1, 2]], 2), [0, 1]),
            (([[1, 2], [1, 3], [1, 4], [1, 5]], 2), [17, 120]),
            (([[1, 1], [0, 1], [1, 1], [1, 2]], 2), [1, 2]),
            (([[2, 3], [1, 2], [3, 4], [1, 3], [1, 2]], 2), [3, 16]),
        ),
    ),
    SynthTask(
        id="ef05_backtracking_grammar",
        title="Backtracking Ambiguous Arithmetic Shift-Reduce Parser",
        params=("tokens",),
        required_effects=("NextToken", "Choose", "Fail"),
        requires_shallow=False,
        description=(
            "Define `def solve(tokens)` implementing a nondeterministic backtracking parser "
            "using **three algebraic effects**: `NextToken(())` (consumes next token or performs "
            "`Fail(())` at EOF), `Choose((1, 2))` (multi-shot branching, exploring `1` before "
            "`2`), and `Fail(())` (0-shot abort). Nest the `NextToken` stream handler INSIDE the "
            "`Choose`/`Fail` handler so remaining tokens automatically roll back on backtracking.\n\n"
            "Input `tokens` encodes an unparenthesized infix integer expression "
            "`[n0, op1, n1, op2, n2, ...]` where operands are integers and operator codes are "
            "`1` (`+`), `2` (`-`), `3` (`*`). Any empty input, even-length input, invalid "
            "operator code, or leftover unconsumed token fails that branch.\n\n"
            "Exact Catalan shift-reduce grammar (yields every parenthesization exactly once):\n"
            "- Read `v0 = perform NextToken(())` and run `step([v0])`.\n"
            "- In `step(stk)`, perform `c = perform Choose((1, 2))`:\n"
            "  - `c == 1` (Reduce / Accept): if `stk` is `[v]`, return `v` (valid only if token "
            "stream is now empty, else `Fail(())`); if `stk` is `b :: op :: a :: rest`, compute "
            "`res = apply_op(op, a, b)` and recurse `step(res :: rest)`.\n"
            "  - `c == 2` (Shift): read `op = perform NextToken(())` (must be `1`, `2`, or `3`, "
            "else `Fail(())`), read `v = perform NextToken(())`, and recurse `step(v :: op :: stk)`.\n"
            "Return the list of ALL valid parse results in Reduce-before-Shift order."
        ),
        public_tests=(
            (([1, 2, 2, 2, 3],), [-4, 2]),
            (([2, 2, 1, 3, 3, 1, 4],), [7, 7, 3, -5, -5]),
        ),
        hidden_tests=(
            (([],), []),
            (([42],), [42]),
            (([5, 2, 3],), [2]),
            (([1, 9, 2],), []),
            (([1, 2, 2, 3, 3, 2, 4, 1, 5],), [-2, -12, 6, -4, 6, -4, -14, 4, -6, 4, 8, -2, -7, 13]),
        ),
    ),
    SynthTask(
        id="ef06_lazy_same_fringe_shallow",
        title="Lazy Lockstep Same-Fringe Coroutines (Shallow Handler)",
        params=("t1", "t2"),
        required_effects=("Yield",),
        requires_shallow=True,
        description=(
            "Define `def solve(t1, t2)` where `t1` and `t2` are binary trees represented as "
            "either an `int` leaf (`not is_list(node)`) or a 2-element list `[left, right]` "
            "(`is_list(node)`).\n\n"
            "Suspend TWO lazy left-to-right leaf-yielding generators performing `Yield(leaf)` "
            "using **`shallow_handle`** and step them in strict lockstep, returning "
            "`[same_bool, pulls_t1]`:\n"
            "- `same_bool` is `true` iff `t1` and `t2` have the exact same left-to-right leaf fringe.\n"
            "- `pulls_t1` is the exact number of leaves pulled from `t1` before stopping:\n"
            "  At each lockstep step, pull 1 step from `t1` (incrementing `pulls_t1` by 1 if `t1` "
            "yielded a leaf, not if exhausted), then pull 1 step from `t2`:\n"
            "  - Both exhausted -> return `[true, pulls_t1]`.\n"
            "  - Exactly one exhausted -> stop immediately and return `[false, pulls_t1]`.\n"
            "  - Both yielded leaves `v1, v2`: if `v1 != v2`, stop IMMEDIATELY and return "
            "`[false, pulls_t1]`; otherwise continue.\n"
            "Eagerly flattening `t1` before comparing will produce the wrong `pulls_t1`!"
        ),
        public_tests=(
            (([[1, 2], [3, 4]], [1, [2, [3, 4]]]), [True, 4]),
            (([[1, 99], [3, [4, [5, 6]]]], [1, [2, [3, 4]]]), [False, 2]),
        ),
        hidden_tests=(
            ((7, 7), [True, 1]),
            ((7, 8), [False, 1]),
            (([1, 2], [[1, 2], 3]), [False, 2]),
            (([[1, 2], [3, [4, 5]]], [1, 2]), [False, 3]),
            (
                (
                    [[[10, 20], 30], [[40, 50], [60, [70, 80]]]],
                    [10, [20, [30, [40, [99, 60]]]]],
                ),
                [False, 5],
            ),
        ),
    ),
]


# =============================================================================
# Verified Reference Solutions for All 6 Synthesis Tasks
# =============================================================================

REFERENCE_SOLUTIONS: dict[str, str] = {
    "ef01_nondet_subset_sum": """\
def pick_subset(xs, rem, acc) =
    match xs {
        [] => if rem == 0 then rev(acc) else perform Fail(())
        | h :: t =>
            if perform Flip(()) then
                if h <= rem then pick_subset(t, rem - h, h :: acc)
                else perform Fail(())
            else
                pick_subset(t, rem, acc)
    };

def solve(nums, target) =
    handle pick_subset(nums, target, []) with {
        return subset => [subset]
        | Fail(_, _) => []
        | Flip(_, k) => resume(k, true) ++ resume(k, false)
    };
""",
    "ef02_local_vs_global_state_search": """\
def search(xs, target) =
    let _ = perform Tick(()) in
    let cur = perform GetAcc(()) in
    if cur > target then 0
    else
        match xs {
            [] => if cur == target then 1 else 0
            | h :: t =>
                if perform Flip(()) then
                    let _ = perform AddAcc(h) in
                    search(t, target)
                else
                    search(t, target)
        };

def run_local_acc(thunk) =
    (handle thunk() with {
        return cnt => fn(_) => cnt
        | GetAcc(_, k) => fn(acc) => resume(k, acc)(acc)
        | AddAcc(v, k) => fn(acc) => resume(k, ())(acc + v)
    })(0);

def run_nondet(thunk) =
    handle thunk() with {
        return cnt => cnt
        | Flip(_, k) => resume(k, true) + resume(k, false)
    };

def run_global_tick(thunk) =
    (handle thunk() with {
        return cnt => fn(ticks) => [cnt, ticks]
        | Tick(_, k) => fn(ticks) => resume(k, ())(ticks + 1)
    })(0);

def solve(nums, target) =
    run_global_tick(fn() =>
        run_nondet(fn() =>
            run_local_acc(fn() => search(nums, target))
        )
    );
""",
    "ef03_round_robin_scheduler": """\
def run_fiber(cmds) =
    match cmds {
        [] => ()
        | c :: rest =>
            if c > 0 then
                let _ = perform Emit(c) in
                let _ = perform Yield(()) in
                run_fiber(rest)
            else if c == 0 then
                let _ = perform Yield(()) in
                run_fiber(rest)
            else
                let _ = perform Emit(-c) in
                run_fiber(rest)
    };

def init_queue(tasks) =
    match tasks {
        [] => []
        | t :: rest => (fn() => run_fiber(t)) :: init_queue(rest)
    };

def schedule(queue) =
    match queue {
        [] => []
        | job :: rest =>
            shallow_handle job() with {
                return _ => schedule(rest)
                | Emit(v, k) => v :: schedule((fn() => resume(k, ())) :: rest)
                | Yield(_, k) => schedule(rest ++ [fn() => resume(k, ())])
            }
    };

def solve(tasks) = schedule(init_queue(tasks));
""",
    "ef04_exact_prob_inference": """\
def gcd(a, b) =
    if b == 0 then a else gcd(b, a % b);

def rat_norm(n, d) =
    if n == 0 then (0, 1)
    else
        let g = gcd(n, d) in
        (n / g, d / g);

def rat_mul(r1, r2) =
    let (n1, d1) = r1 in
    let (n2, d2) = r2 in
    rat_norm(n1 * n2, d1 * d2);

def rat_add(r1, r2) =
    let (n1, d1) = r1 in
    let (n2, d2) = r2 in
    rat_norm(n1 * d2 + n2 * d1, d1 * d2);

def observe(cond) =
    if cond then () else perform Fail(());

def flip_seq(coins, prev_head, rem_k) =
    match coins {
        [] => observe(rem_k == 0)
        | c :: rest =>
            let p = head(c) in
            let q = head(tail(c)) in
            let is_h = perform Flip((p, q)) in
            if is_h then
                let _ = observe(not prev_head) in
                let _ = observe(rem_k > 0) in
                flip_seq(rest, true, rem_k - 1)
            else
                flip_seq(rest, false, rem_k)
    };

def solve(coins, k_target) =
    let (num, den) = handle flip_seq(coins, false, k_target) with {
        return _ => (1, 1)
        | Fail(_, _) => (0, 1)
        | Flip((p, q), k) =>
            let r_true = resume(k, true) in
            let r_false = resume(k, false) in
            rat_add(rat_mul((p, q), r_true), rat_mul((q - p, q), r_false))
    } in
    [num, den];
""",
    "ef05_backtracking_grammar": """\
def apply_op(op, a, b) =
    if op == 1 then a + b
    else if op == 2 then a - b
    else if op == 3 then a * b
    else perform Fail(());

def step(stk) =
    let choice = perform Choose((1, 2)) in
    if choice == 1 then
        match stk {
            [v] => v
            | b :: op :: a :: rest => step(apply_op(op, a, b) :: rest)
            | _ => perform Fail(())
        }
    else
        let op = perform NextToken(()) in
        if op == 1 or op == 2 or op == 3 then
            let v = perform NextToken(()) in
            step(v :: op :: stk)
        else
            perform Fail(());

def parse_all() =
    let first = perform NextToken(()) in
    step([first]);

def solve(tokens) =
    handle (
        (handle parse_all() with {
            return val => fn(ts) =>
                match ts {
                    [] => val
                    | _ => perform Fail(())
                }
            | NextToken(_, k) => fn(ts) =>
                match ts {
                    [] => perform Fail(())
                    | h :: t => resume(k, h)(t)
                }
        })(tokens)
    ) with {
        return x => [x]
        | Fail(_, _) => []
        | Choose((a, b), k) => resume(k, a) ++ resume(k, b)
    };
""",
    "ef06_lazy_same_fringe_shallow": """\
def walk(tree) =
    if is_list(tree) then
        let _ = walk(head(tree)) in
        walk(head(tail(tree)))
    else
        perform Yield(tree);

def step_gen(thunk) =
    shallow_handle thunk() with {
        return _ => (false, 0, fn() => ())
        | Yield(leaf, k) => (true, leaf, fn() => resume(k, ()))
    };

def compare_gens(g1, g2, pulls1) =
    let (has1, v1, next1) = step_gen(g1) in
    let pulls1_next = if has1 then pulls1 + 1 else pulls1 in
    let (has2, v2, next2) = step_gen(g2) in
    if (not has1) and (not has2) then
        [true, pulls1_next]
    else if (not has1) or (not has2) then
        [false, pulls1_next]
    else if v1 != v2 then
        [false, pulls1_next]
    else
        compare_gens(next1, next2, pulls1_next);

def solve(t1, t2) =
    compare_gens(fn() => walk(t1), fn() => walk(t2), 0);
""",
}


# =============================================================================
# 6 Devilish Multi-Shot Forward Tracing Tasks (et01..et06)
# =============================================================================

TRACE_TASKS: list[TraceTask] = [
    TraceTask(
        id="et01_flip_return_abort",
        title="Multi-Shot Flip with Deep Return Transform & 0-Shot Abort",
        description=(
            "Trace multi-shot `Flip` branching wrapped around an inner `Shift` handler "
            "whose `return` clause transforms every surviving branch, while 0-shot `Abort` "
            "bypasses both `return` clauses."
        ),
        code="""\
-- Multi-shot Flip + 0-shot Abort + deep return transform across two seeds
def branch_calc(base) =
    let a = if perform Flip(()) then base + 3 else base - 1 in
    let b = perform Shift(a) in
    if b == 4 then
        perform Abort(0)
    else
        let c = if perform Flip(()) then b + 2 else b * 3 in
        if c == 15 then perform Abort(9) else c - 1;

def run_shift(thunk) =
    handle thunk() with {
        return x => x + 10
        | Shift(v, k) => resume(k, v + 1)
    };

def eval_one(seed) =
    handle run_shift(fn() => branch_calc(seed)) with {
        return r => [r * 2]
        | Abort(code, _) => [-code - 1]
        | Flip(_, k) => resume(k, true) ++ resume(k, false)
    };

def solve(s1, s2) =
    eval_one(s1) ++ eval_one(s2);""",
        func_name="solve",
        args=(4, 1),
        call_str="solve(4, 1)",
        expected_output=[38, 66, -1, 32, -10, 24, 24],
        mechanisms=("deep_handle", "multi_shot_resume", "zero_shot_abort", "return_transform"),
        traps=(
            "Every surviving `Flip` branch passes through BOTH `run_shift`'s `return x => x + 10` "
            "and `eval_one`'s `return r => [r * 2]`; `Abort` skips both `return` clauses completely."
        ),
    ),
    TraceTask(
        id="et02_deep_vs_shallow_drift",
        title="Deep vs. Shallow Handler Re-Wrapping & Outer Escape",
        description=(
            "Compare running the exact same three-`Step` computation under a deep handler, "
            "a single-shot shallow handler, and a multi-shot shallow handler nested inside "
            "an outer `Step` handler."
        ),
        code="""\
-- Deep vs shallow handler re-wrapping & escape to an outer handler
def triple_step(n) =
    let a = perform Step(n) in
    let b = perform Step(a + 1) in
    let c = perform Step(b) in
    a + b * 2 + c;

def outer_env(thunk) =
    handle thunk() with {
        return x => x + 5
        | Step(v, k) => resume(k, v + 10)
    };

def run_deep(n) =
    outer_env(fn() =>
        handle triple_step(n) with {
            return x => x * 3
            | Step(v, k) => resume(k, v * 2) + 1
        }
    );

def run_shallow_one(n) =
    outer_env(fn() =>
        shallow_handle triple_step(n) with {
            return x => x * 3
            | Step(v, k) => resume(k, v * 2) + 1
        }
    );

def run_shallow_fork(n) =
    outer_env(fn() =>
        shallow_handle triple_step(n) with {
            return x => x * 3
            | Step(v, k) => resume(k, v * 2) + resume(k, v + 1)
        }
    );

def solve(n) =
    [run_deep(n), run_shallow_one(n), run_shallow_fork(n)];""",
        func_name="solve",
        args=(2,),
        call_str="solve(2)",
        expected_output=[140, 65, 119],
        mechanisms=("deep_handle", "shallow_handle", "multi_shot_resume", "handler_escape"),
        traps=(
            "`run_deep` keeps the inner handler active for all 3 `Step`s (adding +1 three times "
            "and multiplying by 3 via `return`); `run_shallow_one` and `run_shallow_fork` drop "
            "the inner handler AND its `return x => x * 3` after the first `Step`, so subsequent "
            "`Step`s escape to `outer_env`, and `outer_env`'s `+ 5` runs once on the final sum."
        ),
    ),
    TraceTask(
        id="et03_state_nondet_duality",
        title="Handler Nesting Duality: Local Backtracking vs. Global Persistent State",
        description=(
            "Execute the exact same stateful nondeterministic computation under both handler "
            "nesting orders (`State` inside `Nondet` vs. `Nondet` inside `State`), including "
            "a branch that mutates state right before aborting with `Fail`."
        ),
        code="""\
-- Handler nesting duality: State-in-Nondet (local) vs Nondet-in-State (global)
def stateful_branch() =
    let b1 = perform Flip(()) in
    let s0 = perform Get(()) in
    let _ = if b1 then perform Put(s0 + 3) else perform Put(s0 * 3) in
    let b2 = perform Flip(()) in
    let s1 = perform Get(()) in
    let delta = if b2 then s1 - 6 else s1 + 2 in
    let _ = perform Put(delta) in
    if delta < 0 then perform Fail(())
    else s0 * 10 + delta;

def with_state(init, thunk) =
    (handle thunk() with {
        return x => fn(s) => [x, s]
        | Get(_, k) => fn(s) => resume(k, s)(s)
        | Put(ns, k) => fn(_) => resume(k, ())(ns)
    })(init);

def with_nondet(thunk) =
    handle thunk() with {
        return x => [x]
        | Fail(_, _) => []
        | Flip(_, k) => resume(k, true) ++ resume(k, false)
    };

def solve(init) =
    let local_res = with_nondet(fn() => with_state(init, fn() => stateful_branch())) in
    let global_res = with_state(init, fn() => with_nondet(fn() => stateful_branch())) in
    [local_res, global_res];""",
        func_name="solve",
        args=(2,),
        call_str="solve(2)",
        expected_output=[[[27, 7], [20, 0], [28, 8]], [[21], -1]],
        mechanisms=("deep_handle", "multi_shot_resume", "handler_nesting_duality", "zero_shot_abort"),
        traps=(
            "In `local_res`, `Put(-1)` before `Fail` rolls back completely; in `global_res`, "
            "`Put(-1)` persists globally across `Fail`, flipping branch 2 (`s1 = -1`) and "
            "subsequently causing both `b1 = false` sub-branches to fail."
        ),
    ),
    TraceTask(
        id="et04_double_resumption_cascade",
        title="Nested Double-Resumption Cascade (`resume(k, resume(k, ...))`)",
        description=(
            "Trace a deep handler whose `Twist` clause feeds the complete handled return "
            "value of the first resumption back into a second resumption of the SAME "
            "delimited continuation, interacting with a 0-shot `Cap` abort and outer `Audit` log."
        ),
        code="""\
-- Nested double-resumption resume(k, resume(k, ...)) + Cap abort + Audit
def twisted(n) =
    let a = perform Twist(n) in
    let b = perform Twist(a - 1) in
    if a + b >= 12 then perform Cap(a - b)
    else a * 2 + b;

def run_twist(n) =
    handle twisted(n) with {
        return r => r + 3
        | Cap(v, _) =>
            let _ = perform Audit(v) in
            v * 2
        | Twist(x, k) =>
            let _ = perform Audit(x) in
            let first = resume(k, x + 1) in
            resume(k, first / 2 - x)
    };

def with_audit(thunk) =
    (handle thunk() with {
        return res => fn(log) => [res, rev(log)]
        | Audit(v, k) => fn(log) => resume(k, ())(v :: log)
    })([]);

def solve(n1, n2) =
    with_audit(fn() => [run_twist(n1), run_twist(n2)]);""",
        func_name="solve",
        args=(2, 5),
        call_str="solve(2, 5)",
        expected_output=[[15, 5], [2, 2, 3, 5, 5, 0, -1]],
        mechanisms=("deep_handle", "nested_double_resume", "zero_shot_abort", "global_audit_state"),
        traps=(
            "For `n2 = 5`, `first` triggers `Cap(0)` (skipping `+ 3`!), returning `0`, which "
            "drives `0 / 2 - 5 = -5` into the inner second resumption, returning `10`, which "
            "drives `10 / 2 - 5 = 0` into the outer second resumption, triggering `Twist(-1)` "
            "and Python floor division `3 / 2 - (-1) == 2`."
        ),
    ),
    TraceTask(
        id="et05_coroutine_pingpong_shallow",
        title="Shallow-Handled Ping-Pong Coroutines with Outer Audit Handler",
        description=(
            "Trace two cooperative fibers (`worker_a` and `worker_b`) interleaved step-by-step "
            "via mutual `shallow_handle` drivers while `Audit` effects escape both shallow "
            "drivers to an outer deep state-passing handler."
        ),
        code="""\
-- Shallow-handled ping-pong coroutines with outer deep Audit handler
def worker_a(x) =
    let r1 = perform Send(x + 2) in
    let r2 = perform Send(r1 * 2) in
    r1 + r2;

def worker_b(y) =
    let m1 = perform Recv(()) in
    let _ = perform Audit(m1) in
    let m2 = perform Recv(()) in
    let _ = perform Audit(m2) in
    m1 * 3 - m2 + y;

def drive_a(ta, tb) =
    shallow_handle ta() with {
        return a_res =>
            shallow_handle tb() with {
                return b_res => [a_res, b_res]
                | Recv(_, kb) => drive_a(fn() => a_res, fn() => resume(kb, 0))
            }
        | Send(msg, ka) =>
            let boosted = msg + 1 in
            drive_b(fn() => resume(ka, boosted + 3), tb, boosted)
    };

def drive_b(ta, tb, msg) =
    shallow_handle tb() with {
        return b_res => [ta(), b_res]
        | Recv(_, kb) => drive_a(ta, fn() => resume(kb, msg))
    };

def solve(x, y) =
    (handle drive_a(fn() => worker_a(x), fn() => worker_b(y)) with {
        return pair => fn(acc) => [pair, rev(acc)]
        | Audit(v, k) => fn(acc) => resume(k, ())((v + 10) :: acc)
    })([]);""",
        func_name="solve",
        args=(3, 5),
        call_str="solve(3, 5)",
        expected_output=[[31, 4], [16, 29]],
        mechanisms=("shallow_handle", "coroutine_pingpong", "handler_escape", "deep_state"),
        traps=(
            "`drive_a` passes `boosted` to `worker_b` while resuming `worker_a` with "
            "`boosted + 3`; `worker_b`'s `Audit` effects escape `drive_b`'s `shallow_handle` "
            "directly to the outer deep `Audit` handler."
        ),
    ),
    TraceTask(
        id="et06_grand_effect_gauntlet",
        title="Grand Gauntlet: Double-Resume + Shallow Shield + Local/Global State + Abort",
        description=(
            "Trace all algebraic effect mechanisms simultaneously: global persistent `Tick` "
            "outside nested double-resumption `Echo(v, k) => resume(k, len(resume(k, v)))`, "
            "multi-shot `Fork`, local backtracking `Acc`, a `shallow_handle` first-hit `Bump` "
            "shield letting the second `Bump` escape to an outer `Bump` handler, and 0-shot `Abort`."
        ),
        code="""\
-- Grand Gauntlet: double-resume + deep vs shallow + local/global state + abort
def inner_work() =
    let x = perform Fork(2) in
    let _ = perform Tick(()) in
    let a = perform Bump(x) in
    let _ = perform AddAcc(a) in
    let b = perform Bump(1) in
    let s = perform GetAcc(()) in
    if s == 9 then let _ = perform Tick(()) in perform Abort(())
    else s + b;

def run_branch() =
    (handle
        handle
            shallow_handle inner_work() with {
                return v => v + 100
                | Bump(d, k) => resume(k, d * 3)
            }
        with {
            Bump(d, k) =>
                let _ = perform Tick(()) in
                let _ = perform AddAcc(d + 1) in
                resume(k, d + 2)
        }
    with {
        return v => fn(acc) => [v, acc]
        | GetAcc(_, k) => fn(acc) => resume(k, acc)(acc)
        | AddAcc(d, k) => fn(acc) => resume(k, ())(acc + d)
    })(1);

def solve(seed) =
    (handle
        handle
            let tag = perform Echo(seed) in
            handle run_branch() with {
                return r => [r]
                | Abort(_, _) => []
                | Fork(x, k) => resume(k, x + tag) ++ resume(k, x + tag + 1)
            }
        with { Echo(v, k) => resume(k, len(resume(k, v))) }
    with {
        return res => fn(t) => [res, t]
        | Tick(_, k) => fn(t) => resume(k, ())(t + 1)
    })(0);""",
        func_name="solve",
        args=(0,),
        call_str="solve(0)",
        expected_output=[[[15, 12], [18, 15]], 9],
        mechanisms=(
            "nested_double_resume",
            "multi_shot_resume",
            "shallow_handle",
            "deep_handle",
            "handler_nesting_duality",
            "zero_shot_abort",
        ),
        traps=(
            "1st `Echo` resumption (`tag=0`) runs `x=2` (aborts at `s==9` after 3 global ticks!) "
            "and `x=3` (local `Acc` rolls back to `1`, 2 more ticks -> `[[15, 12]]`, `len=1`); "
            "2nd `Echo` resumption (`tag=1`, global `Tick` persists at `5`!) runs `x=3` and `x=4` "
            "(+4 more ticks -> `9`). In every branch, `shallow_handle` intercepts only the 1st "
            "`Bump` and drops its `+ 100` return clause, while the 2nd `Bump` escapes to the "
            "outer `Bump` handler."
        ),
    ),
]


# =============================================================================
# Lookup, Prompt Builders, Evaluation & Verification
# =============================================================================

_SYNTH_BY_ID: dict[str, SynthTask] = {t.id: t for t in SYNTH_TASKS}
_TRACE_BY_ID: dict[str, TraceTask] = {t.id: t for t in TRACE_TASKS}


def get_synth_task(task_id: str) -> SynthTask:
    """Return a SynthTask by its unique ID."""
    if task_id not in _SYNTH_BY_ID:
        raise KeyError(f"Unknown synthesis task id: {task_id!r}")
    return _SYNTH_BY_ID[task_id]


def get_trace_task(task_id: str) -> TraceTask:
    """Return a TraceTask by its unique ID."""
    if task_id not in _TRACE_BY_ID:
        raise KeyError(f"Unknown trace task id: {task_id!r}")
    return _TRACE_BY_ID[task_id]


def build_synth_prompt(task: SynthTask) -> str:
    """Build a self-contained synthesis prompt including the 1-page spec and examples."""
    sig = f"def solve({', '.join(task.params)}) = ...;"
    examples = "\n".join(
        f"  - `solve({', '.join(repr(a) for a in args)})` -> `{expected!r}`"
        for args, expected in task.public_tests
    )
    return (
        f"{POTETOEFFECT_SPEC}\n\n"
        f"## Task: {task.title} (`{task.id}`)\n\n"
        f"Entry signature: `{sig}`\n\n"
        f"{task.description}\n\n"
        f"### Public Examples\n{examples}\n\n"
        "Output ONLY valid PotetoEffect source code defining `solve` (and any helper functions) "
        "inside a single fenced code block."
    )


def build_trace_prompt(task: TraceTask) -> str:
    """Build a self-contained forward-tracing prompt including the spec and program."""
    return (
        f"{POTETOEFFECT_SPEC}\n\n"
        f"## Tracing Task: {task.title} (`{task.id}`)\n\n"
        f"{task.description}\n\n"
        f"```potetoeffect\n{task.code}\n```\n\n"
        f"Mentally execute `{task.call_str}` and output ONLY the exact final JSON return value."
    )


def evaluate_synth(
    task_id: str,
    source: str,
    include_hidden: bool = True,
    max_steps: int = 150_000,
    max_depth: int = 500,
) -> dict[str, Any]:
    """Evaluate a candidate PotetoEffect source string against a synthesis task."""
    task = get_synth_task(task_id)
    tests = task.all_tests if include_hidden else task.public_tests
    return pe.evaluate_tests(
        source=source,
        tests=tests,
        func_name="solve",
        max_steps=max_steps,
        max_depth=max_depth,
    )


def verify_all(
    synth_max_steps: int = 150_000,
    trace_max_steps: int = 5_000,
) -> dict[str, dict[str, Any]]:
    """Verify all 6 synthesis reference solutions (42 tests) and all 6 trace tasks."""
    report: dict[str, dict[str, Any]] = {}

    for task in SYNTH_TASKS:
        source = REFERENCE_SOLUTIONS[task.id]
        eval_res = evaluate_synth(task.id, source, include_hidden=True, max_steps=synth_max_steps)
        features = pe.extract_effect_features(source)
        uses_effects = (
            features["perform_count"] > 0
            and features["resume_count"] > 0
            and (features["handle_count"] > 0 or features["shallow_handle_count"] > 0)
        )
        if task.requires_shallow:
            uses_effects = uses_effects and features["shallow_handle_count"] > 0
        report[task.id] = {
            "kind": "synthesis",
            "passed": bool(eval_res["passed"] and uses_effects),
            "num_passed": eval_res["num_passed"],
            "num_total": eval_res["num_total"],
            "error_type": eval_res["error_type"],
            "error_message": eval_res["error_message"],
            "effect_features": features,
        }

    for task in TRACE_TASKS:
        actual, steps = pe.run_function_with_stats(
            source=task.code,
            func_name=task.func_name,
            args=task.args,
            max_steps=trace_max_steps,
        )
        matched = pe.strict_equal(actual, task.expected_output)
        line_count = len(task.code.strip().splitlines())
        report[task.id] = {
            "kind": "trace",
            "passed": bool(matched and steps < trace_max_steps and 22 <= line_count <= 45),
            "expected": task.expected_output,
            "actual": actual,
            "steps": steps,
            "lines": line_count,
        }

    return report


__all__ = [
    "POTETOEFFECT_SPEC",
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
    "verify_all",
]
