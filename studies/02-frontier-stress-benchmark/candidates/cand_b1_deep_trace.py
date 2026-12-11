"""Candidate B1 — PotetoThon-Deep Forward Mental Execution / Tracing Suite (6 Tasks).

Each task presents a self-contained 20–35 line PotetoThon-Deep program (`bt01`..`bt06`)
and a concrete entrypoint call `solve(...)`. The model must mentally execute the program
under all 5 non-local PotetoThon-Deep rules (D1–D5) and predict the exact return value.

All ground-truth `expected_output` values are verified programmatically against
`languages.potetothon_deep.run_function_with_stats` (each executing in < 5,000 steps).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from languages import potetothon_deep as ptd

POTETOTHON_DEEP_SPEC: str = """# PotetoThon-Deep Formal Specification (v1.0)

PotetoThon-Deep uses Python-like indentation syntax (`def`, `if`/`elif`/`else`, `while`, `for`,
`return`, `break`, `continue`, `pass`, `True`, `False`, `None`, `#` comments, lists `[]`,
dicts `{}`, standard `target = expr` assignment plus `local x = expr`), **EXCEPT** it enforces
**5 strict, orthogonal, NON-LOCAL runtime rules** relative to Python. Read every rule carefully!

## Rule D1 — Zero Arithmetic Precedence & Strict Right-to-Left Grouping
Expression precedence levels (from lowest to highest):
1. `or`, `and`: **EQUAL precedence**, strictly **RIGHT-TO-LEFT**!
   - `a and b or c` parses as `a and (b or c)` (NOT `(a and b) or c`).
   - `False and False or True` evaluates to `False`.
   - Short-circuiting checks the left operand of each `L op R` node first.
2. `not`: unary prefix (`not a == b` parses as `not (a == b)`).
3. Comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`, `in`, `not in`, `is`, `is not`):
   strictly **RIGHT-TO-LEFT** and **non-chained** (use `a < b and b < c`, not `a < b < c`).
   Equality is strict bool-aware (`True != 1`, `False != 0`).
4. Arithmetic (`+`, `-`, `*`, `/`, `%`): **ALL EQUAL PRECEDENCE, STRICTLY RIGHT-TO-LEFT!**
   - `2 * 3 + 4`  -> `2 * (3 + 4) == 14`
   - `10 - 3 - 2` -> `10 - (3 - 2) == 9`
   - `10 - 3 + 2` -> `10 - (3 + 2) == 5`
   - `20 / 2 * 5` -> `20 / (2 * 5) == 2`
   - `10 % 3 + 4` -> `10 % (3 + 4) == 3`
   - `/` is Python-style integer floor division (`7 / 2 == 3`, `-7 / 2 == -4`).
   - `%` is modulo (`7 % 3 == 1`). (`//` and `**` are NOT supported.)
   - `+` on strings and lists is standard concatenation (`"a" + "b" == "ab"`, `[1] + [2] == [1, 2]`).
5. Unary `-` and `+` bind to the immediately following atom/postfix expression:
   - `-3 + 5` == `(-3) + 5 == 2`
   - `-(3 + 5)` == `-8`
   - `2 * -3 + 4` == `2 * ((-3) + 4) == 2`
- Parentheses `( ... )` override grouping normally.
- For any binary operation `L op R`, `L` is evaluated before `R`.

## Rule D2 — Dynamic Scoping (NO Lexical Closures!)
- Every variable lookup searches the **active dynamic call stack** from the current function's
  frame upward through its caller, caller's caller, ..., to the global frame.
- `x = expr`: Searches the dynamic stack upward from the current frame. If `x` **already exists**
  in the current frame OR any active caller frame, it **mutates that existing binding in place**!
  Only if `x` does NOT exist anywhere on the dynamic stack does `x = expr` create a new variable
  in the current frame.
- `local x = expr`: Evaluates `expr` first (in the current dynamic environment), then **ALWAYS**
  creates or updates `x` strictly in the **current frame**, shadowing any caller's `x` for this
  function and any functions it calls.
- Function parameters are always fresh bindings in the callee's frame (shadowing any caller
  variable of the same name).
- `for x in seq:` assigns each element to `x` using D2 dynamic assignment (mutating an existing
  caller `x` unless shadowed by `local x = ...` beforehand or written `for local x in seq:`).

## Rule D3 — Call-by-Name (Lazy Thunk Re-Evaluation of Arguments!)
- Arguments passed to user-defined `def` functions are **NOT evaluated before entering the callee**.
- Instead, each parameter is bound in the callee's frame to an **unevaluated thunk**
  `(expr_ast, caller_frame)` pointing directly to the caller's live dynamic call-stack chain.
- Every time the callee reads parameter `p`, the thunk's `expr_ast` is **re-evaluated immediately
  in the caller's live frame**!
  - If `p` is read multiple times, its expression (including any side effects or reads of caller
    variables mutated via D2!) executes **every single time**!
  - If `p` is never read, its argument expression (even `1 / 0` or a side-effecting call!) is
    **never evaluated**!
- Assigning `p = val` inside the callee replaces the callee's parameter binding with the eager
  value `val` (breaking the thunk link without modifying the caller's expression).
- Built-in functions and methods evaluate their arguments eagerly left-to-right.

## Rule D4 — Pure Value-Copy Collections & 1-Based Indexing
- Lists and dicts are **pure value types (deep-copied on every variable read, assignment,
  parameter materialization, and return)**:
  - `b = a` followed by `b.append(9)` leaves `a` COMPLETELY UNCHANGED.
  - Passing `a` as an argument to `f(xs)` and mutating `xs` inside `f` (`xs.append(9)` or
    `xs[1] = 99`) mutates ONLY `f`'s local materialized copy, leaving caller's `a` UNCHANGED.
  - By contrast, calling `g()` which accesses caller's `a` directly via **Dynamic Scope (D2)**
    (not a parameter and not shadowed by `local a`) and runs `a.append(9)` or `a[1] = 99`
    **DOES** mutate caller's `a` in place on `a`'s own binding!
  - `xs.append(v)` appends to the **BACK**; `xs.pop()` removes and returns the **BACK** element.
- Lists, tuples, and strings are **1-based indexed**: `s[1]` is first, `s[len(s)]` is last;
  `s[0]` and negative indices raise `PTDIndexError`.
- Slicing `s[a:b]` is **1-based and INCLUSIVE on both ends** (`"abcd"[1:2] == "ab"`; returns
  empty `[]`/`""` when `a > b`).
- `range(n)` yields `1..n` inclusive; `range(a, b)` yields `a..b` inclusive; `range(a, b, step)`
  is inclusive of `b`.

## Rule D5 — Inverted `if`/`elif`/`while` & Reverse `for`
- `if cond:` and `elif cond:` execute their body ONLY when `cond` is **FALSY**; `else:` executes
  when all `if`/`elif` conditions were **TRUTHY**.
- `while cond:` repeats **WHILE `cond` is FALSY** (stops as soon as `cond` becomes TRUTHY).
- `for x in seq:` iterates from **LAST element to FIRST element** (use `reversed(seq)` to
  iterate front-to-back).

## Supported Built-ins & Methods
- Built-ins: `len`, `range`, `reversed`, `sorted` (ascending; optional `reverse=True`),
  `int`, `float`, `str`, `bool`, `abs`, `min`, `max`, `sum`, `list`, `dict`, `isinstance`,
  `ord`, `chr`.
- List methods: `.append(v)`, `.pop()`, `.pop(i)`, `.copy()`.
- Dict methods: `.get(k, default=None)`, `.keys()`, `.values()`, `.items()`, `.pop(k)`, `.copy()`.
- String methods: `.split(sep)`, `.join(xs)`, `.lower()`, `.upper()`, `.strip()`.
"""


@dataclass(frozen=True)
class TraceTask:
    """Single forward-tracing benchmark problem for Candidate B1."""

    id: str
    title: str
    description: str
    code: str
    func_name: str
    args: tuple[Any, ...]
    call_str: str
    expected_output: Any
    rules_exercised: tuple[str, ...]
    traps: str


TRACE_TASKS: list[TraceTask] = [
    TraceTask(
        id="bt01_rtl_and_branch",
        title="RTL Arithmetic, Boolean Precedence, and Inverted Control Flow",
        description=(
            "Trace a single-function program combining D1 strict right-to-left zero-precedence "
            "arithmetic (`* + - / %`) and equal-precedence `and`/`or` with D4 1-based indexing "
            "and D5 inverted `if`/`elif`/`while` and reverse `for`."
        ),
        code="""\
def solve(nums, k):
    local acc = 2 * 3 + k
    local out = []
    local idx = 1
    while idx > len(nums):
        local v = nums[idx]
        if v % 2 + 1 == 0 and v > 5 or v == 4:
            acc = acc - v + 2
        elif v / 2 * 2 > 1:
            acc = acc + 2 * v - 1
        else:
            acc = acc * 2 - v
        out.append(acc)
        idx = idx + 1
    local bonus = 0
    for i in range(1, len(out)):
        bonus = bonus + out[i] * 2 - i
        if bonus % 3 != 0:
            out[i] = out[i] + bonus / 2 * 3
    local tail = out[len(out)] - out[1] - k
    return [acc, bonus, tail, out]
""",
        func_name="solve",
        args=([6, 9, 4, 3], 2),
        call_str="solve([6, 9, 4, 3], 2)",
        expected_output=[-151, 468, -247, [98, -140, -146, -151]],
        rules_exercised=("D1", "D4", "D5"),
        traps=(
            "`2 * 3 + k` = `2 * (3 + k)`; `v % 2 + 1` = `v % 3`; "
            "`A and B or C` = `A and (B or C)`; `v / 2 * 2` = `v / 4`; "
            "`out[i] * 2 - i` = `out[i] * (2 - i)`; `out[len] - out[1] - k` = `out[len] - (out[1] - k)`; "
            "inverted `while`/`if`/`elif`; reverse `for`."
        ),
    ),
    TraceTask(
        id="bt02_dynamic_scope_chain",
        title="Three-Level Dynamic Scope Chain with Partial Local Shadowing",
        description=(
            "Trace a 3-level call chain (`solve -> outer -> inner`) where `inner` reads and "
            "mutates dynamically scoped `score` and `scale`, while `outer` selectively shadows "
            "only one variable with `local` in each inverted branch."
        ),
        code="""\
def inner(step):
    score = score + scale * step + 1
    if step % 2 == 0:
        scale = scale + 1
    else:
        local scale = scale * 2
        score = score - scale
    return score

def outer(flag, delta):
    if flag != 0:
        local score = 10
        local r1 = inner(delta)
        local r2 = inner(delta + 1)
        return [r1, r2, score, scale]
    else:
        local scale = 3
        local r1 = inner(delta)
        score = score + scale
        local r2 = inner(delta - 1)
        return [r1, r2, score, scale]

def solve(n):
    local score = 5
    local scale = 2
    local a = outer(0, n)
    local b = outer(1, n)
    return [a, b, score, scale]
""",
        func_name="solve",
        args=(3,),
        call_str="solve(3)",
        expected_output=[[18, 27, 27, 3], [17, 25, 25, 4], 25, 3],
        rules_exercised=("D1", "D2", "D5"),
        traps=(
            "`outer(0, 3)` takes the `if flag != 0:` branch (D5!), shadows `score` locally while "
            "letting `inner` mutate `solve`'s `scale`; `outer(1, 3)` takes `else:`, shadows `scale` "
            "locally while letting `inner` mutate `solve`'s `score`; `scale * step + 1` = `scale * (step + 1)` (D1)."
        ),
    ),
    TraceTask(
        id="bt03_cbn_side_effect",
        title="Call-by-Name Thunks with Side Effects, Live Dynamic Mutation, and Lazy Guard",
        description=(
            "Trace Call-by-Name thunks (`tick()` with dynamic side effects on `calls` and `log`, "
            "`x + k` / `k * 2 + 1` reading dynamically mutated `k`, and an unevaluated `1 / 0` "
            "argument), plus breaking a thunk via parameter reassignment `val = val + 1`."
        ),
        code="""\
def tick():
    calls = calls + 1
    log.append(calls * 10 + k)
    return calls + k

def probe(tag, val, danger, mode):
    local a = val
    k = k + 2
    local b = tag + val
    val = val + 1
    k = k + 3
    local c = val
    if mode != 0:
        local d = tag
        return [a, b, c, d]
    else:
        return [a, b, c, danger]

def solve(start_k):
    local x = 4
    local k = start_k
    local calls = 0
    local log = []
    local r1 = probe(tick(), x + k, 1 / 0, 0)
    local r2 = probe(tick(), k * 2 + 1, x - k, 1)
    return [r1, r2, k, calls, log]
""",
        func_name="solve",
        args=(2,),
        call_str="solve(2)",
        expected_output=[[6, 13, 9, 9], [21, 39, 28, -8], 12, 3, [14, 34, 57]],
        rules_exercised=("D1", "D2", "D3", "D4", "D5"),
        traps=(
            "`tick()` executes lazily on each read of `tag` (twice in `r1`, once in `r2`); "
            "`1 / 0` in `r1` is never evaluated; `val` re-reads mutated `k` until `val = val + 1` "
            "replaces it with an eager value; `calls * 10 + k` = `calls * (10 + k)` and `k * 2 + 1` = `k * 3` (D1)."
        ),
    ),
    TraceTask(
        id="bt04_value_copy_vs_dynamic",
        title="Pure Value-Copy Collections vs. Dynamic Stack Mutation",
        description=(
            "Trace the contrast between D4 pure value-copy collections (deep copy on assignment, "
            "parameter pass, and 1-based inclusive slice) and D2 in-place dynamic mutation of "
            "caller's unshadowed `bag` binding."
        ),
        code="""\
def pass_and_mutate(xs):
    xs.append(99)
    xs[1] = xs[1] + 10
    return xs

def dynamic_push(v):
    bag.append(v)
    local copy_bag = bag
    copy_bag[1] = 777
    return len(copy_bag)

def shadowed_push(v):
    local bag = bag
    bag.append(v)
    bag[2] = bag[2] * 2 + 1
    return bag

def solve(seed):
    local bag = [seed, seed + 2, seed + 4]
    local alias = bag
    alias.append(88)
    local p = pass_and_mutate(bag)
    local n1 = dynamic_push(20)
    local s = shadowed_push(30)
    local sl = bag[2:4]
    sl[1] = -1
    return [bag, alias, p, s, sl, n1]
""",
        func_name="solve",
        args=(5,),
        call_str="solve(5)",
        expected_output=[
            [5, 7, 9, 20],
            [5, 7, 9, 88],
            [15, 7, 9, 99],
            [5, 21, 9, 20, 30],
            [-1, 9, 20],
            4,
        ],
        rules_exercised=("D1", "D2", "D3", "D4"),
        traps=(
            "`alias = bag` and `pass_and_mutate(bag)` do NOT mutate `bag` (D4); "
            "`dynamic_push(20)` DOES mutate `solve`'s `bag` via D2 (while `copy_bag` is a copy); "
            "`shadowed_push(30)` shadows `bag` with `local bag = bag` and computes `bag[2] * (2 + 1)` (D1); "
            "`bag[2:4]` is 1-based inclusive (3 elements) and value-copied."
        ),
    ),
    TraceTask(
        id="bt05_jensens_device",
        title="Jensen's Device Under Reverse Iteration, Dynamic Mutation, and Value-Copy Lists",
        description=(
            "Trace classic Jensen's Device (`jensen_fold`) combining D3 Call-by-Name thunks, "
            "D2 dynamic mutation of caller's loop index `i`, `weight`, and `trace`, D5 reverse "
            "`for` + inverted `if`, D4 value-copy assignment `trace = trace2`, and D1 RTL math."
        ),
        code="""\
def jensen_fold(lo, hi, term):
    local acc = 1
    for i in range(lo, hi):
        acc = acc * 2 + term
        if i % 2 == 0:
            weight = weight + 1
        trace.append(acc)
    return acc

def solve(arr):
    local i = 0
    local weight = 1
    local trace = []
    local total1 = jensen_fold(1, len(arr), arr[i] + i * weight)
    local mid_i = i
    local mid_w = weight
    local saved = trace
    local trace2 = []
    trace = trace2
    local total2 = jensen_fold(2, len(arr), arr[i] - i + weight)
    local gap = total1 - total2 - i
    return [total1, mid_i, mid_w, saved, total2, trace, trace2, gap]
""",
        func_name="solve",
        args=([4, 6, 5],),
        call_str="solve([4, 6, 5])",
        expected_output=[960, 1, 3, [10, 120, 960], 2, [1, 2], [], 960],
        rules_exercised=("D1", "D2", "D3", "D4", "D5"),
        traps=(
            "`for i in range(lo, hi):` runs in reverse (D5) and mutates `solve`'s `i` dynamically (D2) "
            "so `term` re-evaluates in `solve` (D3); `acc * 2 + term` = `acc * (2 + term)` and "
            "`arr[i] - i + weight` = `arr[i] - (i + weight)` and `total1 - total2 - i` = `total1 - (total2 - i)` (D1); "
            "`trace = trace2` deep-copies `[]` so `trace2` remains `[]` while `trace` becomes `[1, 2]` (D4)."
        ),
    ),
    TraceTask(
        id="bt06_full_gauntlet",
        title="Full 5-Rule Gauntlet: Nested Thunks, Dynamic State, Value-Copy Snapshots, and RTL",
        description=(
            "Trace a 3-function stateful simulation exercising ALL 5 PotetoThon-Deep rules "
            "simultaneously—including a nested Call-by-Name thunk (`cur + state * scale` where "
            "`scale` itself is a thunk of `state`), an unevaluated `1 / 0` guard, value-copied "
            "history snapshots, 1-based inclusive slicing, reverse loops, and RTL arithmetic."
        ),
        code="""\
def step_op(val_thunk, guard_thunk):
    local first = val_thunk
    state = state + 1
    if first % 2 + 1 == 0:
        hist.append(first)
        return first + val_thunk
    elif state < 10:
        local state = 0
        return first - guard_thunk
    else:
        hist.append(-first)
        return val_thunk * 2 - 1

def run_round(items, scale):
    local total = 0
    local shadow_copy = items
    shadow_copy.append(100)
    for idx in range(1, len(items)):
        local cur = items[idx]
        if cur == 0:
            total = total + step_op(cur + state * scale, 1 / 0)
        else:
            state = state + 2
    return total

def solve(nums):
    local state = 1
    local hist = []
    local a = run_round(nums, 2)
    local snap = hist
    local b = run_round(nums[1:2], state)
    local c = state
    local d = len(snap) * 10 + len(hist)
    return [a, b, c, d]
""",
        func_name="solve",
        args=([2, 0, 3],),
        call_str="solve([2, 0, 3])",
        expected_output=[34, 66, 8, 26],
        rules_exercised=("D1", "D2", "D3", "D4", "D5"),
        traps=(
            "Round 2 passes `state` as Call-by-Name `scale`, so `cur + state * scale` re-reads "
            "mutated `state` for BOTH `state` and `scale`! `first % 2 + 1` = `first % 3`; "
            "`elif state < 10:` is skipped (D5) avoiding `1 / 0` (D3); `val_thunk * 2 - 1` = `val_thunk * 1`; "
            "`snap = hist` is value-copied (D4); `len(snap) * 10 + len(hist)` = `2 * (10 + 3) = 26` (D1)."
        ),
    ),
]


def get_task(task_id: str) -> TraceTask:
    """Return a TraceTask by its unique ID."""
    for task in TRACE_TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown trace task id: {task_id!r}")


def verify_all(max_steps: int = 5_000) -> dict[str, dict[str, Any]]:
    """Run every trace task against PotetoThon-Deep and verify exact output and step budget."""
    report: dict[str, dict[str, Any]] = {}
    for task in TRACE_TASKS:
        actual, steps = ptd.run_function_with_stats(
            task.code,
            task.func_name,
            task.args,
            max_steps=max_steps,
        )
        matched = ptd.strict_equal(actual, task.expected_output)
        report[task.id] = {
            "passed": matched and steps < max_steps,
            "expected": task.expected_output,
            "actual": actual,
            "steps": steps,
        }
    return report


__all__ = [
    "POTETOTHON_DEEP_SPEC",
    "TraceTask",
    "TRACE_TASKS",
    "get_task",
    "verify_all",
]
