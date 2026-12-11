"""Candidate G (`PotetoReversible`): Strictly Bijective / Reversible Computing Benchmark.

6 tasks (`rv01`..`rv06`) in a Janus-inspired strictly reversible imperative
language where every statement has an exact automatic inverse and every
solution must pass both forward execution (`call solve(...)`) and automatic
backward round-trip bijection verification (`uncall solve(...)`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

CANDIDATE_ID = "cand_g_reversible"
LANGUAGE_NAME = "PotetoReversible"

POTETOREVERSIBLE_SPEC = """# PotetoReversible Language Specification

PotetoReversible is a **strictly bijective (reversible)** imperative language
inspired by Janus. Every statement has an exact automatic inverse, so any
procedure `proc foo(...)` can be executed both forward (`call foo(...)`) and
in exact reverse (`uncall foo(...)`).

- **NO destructive assignment (`=`)** is allowed. Information can never be
  silently overwritten or discarded.
- Every branch (`if`/`fi`), loop (`from`/`until`), and temporary variable
  (`local`/`delocal`) carries reversible entry/exit assertions. Violating any
  assertion or self-reference rule raises `ReversibilityError`.
- **Automatic Bijection Verification**: Each test runs `call solve(*init_args)`
  forward to verify `final_args`, and then runs `uncall solve(*final_args)`
  backward to verify that `init_args` is restored bit-for-bit!

## 1. Syntax, Comments & Types
- Comments: `#` to end of line.
- Blocks use **explicit keyword delimiters** (`end`, `fi`, `until`, `delocal`);
  whitespace/newlines are free-form (optional `;` allowed between statements).
- Types:
  - Arbitrary-precision signed integers (`int`).
  - Fixed-length 0-indexed integer arrays (`list[int]`).
  - Booleans exist **only** in condition expressions (`if`, `fi`, `from`, `until`);
    there are no boolean variables or implicit int-to-bool conversions.

## 2. Procedures & Pass-by-Reference
```
proc helper(x, arr)
    <stmts>
end

proc solve(p1, p2, ...)
    <stmts>
end
```
- All parameters (both scalars and arrays) are passed **by mutable reference**.
- There are no return values and no global variables: `solve` transforms its
  arguments in place from `init_args` to `final_args`.
- **Anti-aliasing rule**: In `call name(a1, a2, ...)` and `uncall name(a1, a2, ...)`,
  arguments must be plain variable names (not array elements or expressions) and
  must all be **distinct** variables (aliasing raises `ReversibilityError`).

## 3. Strictly Reversible Statements

### 3.1 Reversible Updates (`+=`, `-=`, `^=`)
```
lval += expr    # inverse: lval -= expr
lval -= expr    # inverse: lval += expr
lval ^= expr    # bitwise XOR; inverse: lval ^= expr
```
where `lval` is a scalar variable `x` or an array element `arr[idx_expr]`.
- **CRITICAL SELF-REFERENCE GUARD (`ReversibilityError`)**:
  - For a scalar update `x op= expr`: `x` MUST NOT appear anywhere inside `expr`.
  - For an array element update `arr[idx_expr] op= expr`:
    - `arr` MUST NOT be indexed inside `idx_expr` (reading immutable `len(arr)` IS allowed).
    - `arr[k]` MAY appear inside `expr` **if and only if** at runtime `k != idx_expr`
      (e.g., `arr[i] += arr[i - 1]` is valid and reversible; `arr[i] += arr[i]` or
      `arr[i] += arr[j]` when `i == j` raises `ReversibilityError`!).

### 3.2 Reversible Swap
```
swap(lval1, lval2)    # self-inverse
```
- Swaps two integer cells (scalar variables or array elements; not whole arrays).
- No-op if both operands denote the exact same cell.
- Target variables/arrays cannot be read inside either operand's index expression.

### 3.3 Reversible Conditional (`if ... then ... [else ...] fi ...`)
```
if entry_cond then
    <then_stmts>
else
    <else_stmts>
fi exit_cond
```
(`else` may be omitted when empty: `if entry_cond then <then_stmts> fi exit_cond`.)
- **Forward**: evaluate `entry_cond`.
  - If `True`: execute `<then_stmts>`, then **assert `exit_cond == True`** (else `ReversibilityError`).
  - If `False`: execute `<else_stmts>`, then **assert `exit_cond == False`** (else `ReversibilityError`).
- **Backward (`uncall`)**: exact dual — branch on `exit_cond`, run the reversed
  branch body, then assert `entry_cond` matches!

### 3.4 Reversible Loop (`from ... [do ...] [loop ...] until ...`)
```
from entry_cond do
    <do_stmts>
loop
    <loop_stmts>
until exit_cond
```
(Either `do <do_stmts>` or `loop <loop_stmts>` may be empty or omitted.)
- **Forward**:
  1. **Assert `entry_cond == True`** on initial entry (else `ReversibilityError`).
  2. Execute `<do_stmts>`.
  3. Evaluate `exit_cond`: if `True`, exit the loop!
  4. Execute `<loop_stmts>`.
  5. **Assert `entry_cond == False`** before repeating (else `ReversibilityError`).
  6. Go to step 2.
- **Backward (`uncall`)**: exact dual — `entry_cond` and `exit_cond` swap roles,
  and `<do_stmts>` and `<loop_stmts>` execute in reverse!
- **0-or-more iterations idiom** (works even when `n == 0`): leave `do` empty and
  put the loop body in `loop`:
  ```
  from i == 0
  loop
      ...
      i += 1
  until i == n
  ```

### 3.5 Local Reversible Allocation & Mandatory Uncomputation (`local ... delocal ...`)
- **Scalar local**:
  ```
  local x = expr1
      <body_stmts>
  delocal x = expr2
  ```
  - `x` must not shadow an existing variable in scope, and `x` must not appear in `expr1` or `expr2`.
  - **Forward**: bind fresh `x = expr1`, run `<body_stmts>`, **assert `x == expr2`**
    (else `ReversibilityError`), then destroy `x`.
  - **Backward**: bind `x = expr2`, run reversed `<body_stmts>`, assert `x == expr1`, destroy `x`.
- **Fixed-size zero-initialized local array**:
  ```
  local buf[size_expr1]
      <body_stmts>
  delocal buf[size_expr2]
  ```
  - `buf` must not shadow an existing variable in scope or appear in `size_expr1`/`size_expr2`.
  - **Forward**: allocate `buf` of `size_expr1` zeros, run `<body_stmts>`, **assert
    `len(buf) == size_expr2` AND every element `buf[k] == 0`** (else `ReversibilityError`),
    then destroy `buf`.
  - **Backward**: exact dual (allocates `size_expr2` zeros, runs reversed body, asserts
    `len(buf) == size_expr1` and all zeros).

### 3.6 Procedure Invocation & Bennett Uncomputation
- `call name(a1, a2, ...)` — execute `name` forward.
- `uncall name(a1, a2, ...)` — execute `name` in **exact reverse**.
- `skip` — no-op.
- **Bennett Uncomputation Pattern** (zero-garbage computation):
  ```
  local scratch = 0
  local buf[N]
      call compute(in_val, scratch, buf)
      out_val += scratch
      uncall compute(in_val, scratch, buf)
  delocal buf[N]
  delocal scratch = 0
  ```

## 4. Pure Expressions & Precedence
- Atoms: integer literals (`0`, `42`), variables (`x`), 0-based bounds-checked
  indexing (`arr[i]`), `len(arr)`, `abs(expr)`, `(expr)`, and condition-only
  literals `true`, `false`.
- Precedence (highest to lowest, Python-like so `x & 1 == 0` parses as `(x & 1) == 0`):
  1. Unary `-`, `~` (int)
  2. `*`, `/` (Python floor div `//`), `%` (Python mod `%`)
  3. `+`, `-`
  4. `<<`, `>>`
  5. `&`
  6. `^`
  7. `|`
  8. Comparisons `==`, `!=`, `<`, `<=`, `>`, `>=` (int -> bool, non-chained)
  9. `not` (bool)
  10. `and` (bool, short-circuit)
  11. `or` (bool, short-circuit)
"""

LANGUAGE_SPEC = POTETOREVERSIBLE_SPEC


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    params: tuple[str, ...]
    description: str
    public_tests: tuple[tuple[tuple[Any, ...], tuple[Any, ...]], ...]
    hidden_tests: tuple[tuple[tuple[Any, ...], tuple[Any, ...]], ...]
    reference_solution: str

    @property
    def all_tests(self) -> tuple[tuple[tuple[Any, ...], tuple[Any, ...]], ...]:
        return self.public_tests + self.hidden_tests


TASKS: list[Task] = [
    Task(
        id="rv01_fib_pair",
        title="Reversible Fibonacci Pair",
        params=("n", "a", "b"),
        description=(
            "Write `proc solve(n, a, b)`. Given initial arguments `(n, 0, 0)` with "
            "integer `n >= 0`, transform the state reversibly to `(n, F(n), F(n + 1))`, "
            "where `F(0) = 0`, `F(1) = 1`, and `F(k) = F(k - 1) + F(k - 2)`. "
            "`n` must remain unchanged on exit, and `uncall solve` must restore `(n, 0, 0)`."
        ),
        public_tests=(
            ((5, 0, 0), (5, 5, 8)),
            ((0, 0, 0), (0, 0, 1)),
        ),
        hidden_tests=(
            ((1, 0, 0), (1, 1, 1)),
            ((2, 0, 0), (2, 1, 2)),
            ((10, 0, 0), (10, 55, 89)),
            ((20, 0, 0), (20, 6765, 10946)),
            ((35, 0, 0), (35, 9227465, 14930352)),
        ),
        reference_solution="""
proc solve(n, a, b)
    b += 1
    local i = 0
    from i == 0
    loop
        a += b
        swap(a, b)
        i += 1
    until i == n
    delocal i = n
end
""".strip(),
    ),
    Task(
        id="rv02_isqrt_rem",
        title="Reversible Integer Square Root & Remainder",
        params=("n", "r", "rem"),
        description=(
            "Write `proc solve(n, r, rem)`. Given initial arguments `(n, 0, 0)` with "
            "integer `n >= 0`, leave `n` unchanged and compute `r = floor(sqrt(n))` "
            "and `rem = n - r * r`. Your procedure must execute cleanly in reverse via "
            "`uncall solve` to restore `(n, 0, 0)`."
        ),
        public_tests=(
            ((15, 0, 0), (15, 3, 6)),
            ((16, 0, 0), (16, 4, 0)),
        ),
        hidden_tests=(
            ((0, 0, 0), (0, 0, 0)),
            ((1, 0, 0), (1, 1, 0)),
            ((2, 0, 0), (2, 1, 1)),
            ((999, 0, 0), (999, 31, 38)),
            ((123456, 0, 0), (123456, 351, 255)),
        ),
        reference_solution="""
proc solve(n, r, rem)
    rem += n
    from r == 0
    loop
        rem -= 2 * r + 1
        r += 1
    until rem < 2 * r + 1
end
""".strip(),
    ),
    Task(
        id="rv03_prefix_sum_and_xor",
        title="In-Place Prefix Sum & Bitwise XOR",
        params=("arr", "total_xor"),
        description=(
            "Write `proc solve(arr, total_xor)`. Given a 0-indexed integer array `arr` "
            "(length >= 0, elements may be negative) and `total_xor = 0`, transform "
            "`arr` **in place** into its inclusive prefix sum `arr'[i] = sum(arr[0..i])` "
            "AND set `total_xor` to the bitwise XOR of all elements of the NEW `arr'` "
            "(`0` when `arr` is empty). `uncall solve` must restore the original `arr` "
            "and reset `total_xor` to `0`."
        ),
        public_tests=(
            (([2, 3, 5], 0), ([2, 5, 10], 13)),
            (([1, 2, 3, 4], 0), ([1, 3, 6, 10], 14)),
        ),
        hidden_tests=(
            (([], 0), ([], 0)),
            (([7], 0), ([7], 7)),
            (([5, -2, 4, -7, 3], 0), ([5, 3, 7, 0, 3], 2)),
            (([-4, -1, 2, -5], 0), ([-4, -5, -3, -8], 2)),
            (([10, 20, 30, 40, 50, 60], 0), ([10, 30, 60, 100, 150, 210], 8)),
        ),
        reference_solution="""
proc solve(arr, total_xor)
    if len(arr) > 1 then
        local i = 1
        from i == 1
        loop
            arr[i] += arr[i - 1]
            i += 1
        until i == len(arr)
        delocal i = len(arr)
    fi len(arr) > 1

    local i = 0
    from i == 0
    loop
        total_xor ^= arr[i]
        i += 1
    until i == len(arr)
    delocal i = len(arr)
end
""".strip(),
    ),
    Task(
        id="rv04_count_primes_bennett",
        title="Zero-Garbage Prime Counter (Bennett Uncomputation)",
        params=("n", "count"),
        description=(
            "Write `proc solve(n, count)`. Given initial arguments `(n, 0)` with "
            "integer `n >= 0`, leave `n` unchanged and add the number of prime "
            "integers `p` with `2 <= p <= n` into `count`, leaving ZERO garbage "
            "(all temporary locals/flags must be reversibly uncomputed before `delocal`)."
        ),
        public_tests=(
            ((10, 0), (10, 4)),
            ((1, 0), (1, 0)),
        ),
        hidden_tests=(
            ((0, 0), (0, 0)),
            ((2, 0), (2, 1)),
            ((25, 0), (25, 9)),
            ((50, 0), (50, 15)),
            ((100, 0), (100, 25)),
        ),
        reference_solution="""
proc scan_divs(x, d, divs)
    from d == 2
    loop
        if x % d == 0 then
            divs += 1
        fi x % d == 0
        d += 1
    until d * d > x
end

proc add_if_prime(x, count)
    local d = 2
    local divs = 0
        call scan_divs(x, d, divs)
        if divs == 0 then
            count += 1
        fi divs == 0
        uncall scan_divs(x, d, divs)
    delocal divs = 0
    delocal d = 2
end

proc solve(n, count)
    if n >= 2 then
        local x = 2
        from x == 2
        loop
            call add_if_prime(x, count)
            x += 1
        until x > n
        delocal x = n + 1
    fi n >= 2
end
""".strip(),
    ),
    Task(
        id="rv05_reversible_bubble_sort",
        title="Reversible Canonical Bubble Sort with Swap Witness",
        params=("arr", "swaps", "nswaps"),
        description=(
            "Write `proc solve(arr, swaps, nswaps)`. Given an integer array `arr` of "
            "length `m >= 0` containing **distinct** integers, a zero-initialized witness "
            "array `swaps` of length `m * m`, and `nswaps = 0`, sort `arr` in ascending "
            "order using exact **canonical bubble-sort order**:\n"
            "- Outer pass `i` from `0` to `m - 2`.\n"
            "- Inner index `j` from `0` to `m - 2 - i`.\n"
            "- Whenever `arr[j] > arr[j + 1]`, swap `arr[j]` and `arr[j + 1]`, store "
            "the swapped left index `j` into `swaps[nswaps]`, and increment `nswaps` by 1.\n"
            "All unused entries `swaps[nswaps .. m*m - 1]` must remain `0`. "
            "Executing `uncall solve` must perfectly restore the original unsorted `arr` "
            "and reset `swaps` to all zeros and `nswaps` to `0`."
        ),
        public_tests=(
            (
                ([4, 2, 5, 1], [0] * 16, 0),
                ([1, 2, 4, 5], [0, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 4),
            ),
            (
                ([2, 1, 3], [0] * 9, 0),
                ([1, 2, 3], [0, 0, 0, 0, 0, 0, 0, 0, 0], 1),
            ),
        ),
        hidden_tests=(
            (([], [], 0), ([], [], 0)),
            (([42], [0], 0), ([42], [0], 0)),
            (
                ([1, 2, 3, 4], [0] * 16, 0),
                ([1, 2, 3, 4], [0] * 16, 0),
            ),
            (
                ([5, 4, 3, 2, 1], [0] * 25, 0),
                (
                    [1, 2, 3, 4, 5],
                    [0, 1, 2, 3, 0, 1, 2, 0, 1, 0] + [0] * 15,
                    10,
                ),
            ),
            (
                ([-3, 10, -7, 4, 0, -1, 8], [0] * 49, 0),
                (
                    [-7, -3, -1, 0, 4, 8, 10],
                    [1, 2, 3, 4, 5, 0, 2, 3, 2] + [0] * 40,
                    9,
                ),
            ),
        ),
        reference_solution="""
proc bubble_with_trace(a, sw, nsw, trace)
    if len(a) >= 2 then
        local m = len(a)
        local i = 0
        from i == 0
        loop
            local j = 0
            from j == 0
            loop
                if a[j] > a[j + 1] then
                    swap(a[j], a[j + 1])
                    sw[nsw] += j
                    nsw += 1
                    trace[i * m + j] += 1
                fi trace[i * m + j] == 1
                j += 1
            until j == m - 1 - i
            delocal j = m - 1 - i
            i += 1
        until i == m - 1
        delocal i = m - 1
        delocal m = len(a)
    fi len(a) >= 2
end

proc replay_swaps(arr, swaps, nswaps)
    local k = 0
    from k == 0
    loop
        local j = swaps[k]
            swap(arr[j], arr[j + 1])
        delocal j = swaps[k]
        k += 1
    until k == nswaps
    delocal k = nswaps
end

proc solve(arr, swaps, nswaps)
    local copy_arr[len(arr)]
    local tmp_sw[len(swaps)]
    local tmp_n = 0
    local trace[len(swaps)]
        local k = 0
        from k == 0
        loop
            copy_arr[k] += arr[k]
            k += 1
        until k == len(arr)
        delocal k = len(arr)

        call bubble_with_trace(copy_arr, tmp_sw, tmp_n, trace)

        local k = 0
        from k == 0
        loop
            swaps[k] += tmp_sw[k]
            k += 1
        until k == len(swaps)
        delocal k = len(swaps)
        nswaps += tmp_n

        uncall bubble_with_trace(copy_arr, tmp_sw, tmp_n, trace)

        local k = 0
        from k == 0
        loop
            copy_arr[k] -= arr[k]
            k += 1
        until k == len(arr)
        delocal k = len(arr)
    delocal trace[len(swaps)]
    delocal tmp_n = 0
    delocal tmp_sw[len(swaps)]
    delocal copy_arr[len(arr)]

    call replay_swaps(arr, swaps, nswaps)
end
""".strip(),
    ),
    Task(
        id="rv06_bennett_collatz_steps",
        title="Reversible Collatz Stopping Time & Peak (Bennett Uncomputation)",
        params=("n", "steps", "peak"),
        description=(
            "Write `proc solve(n, steps, peak)`. Given initial arguments `(n, 0, 0)` "
            "with integer `1 <= n <= 1000` (every trajectory in this range reaches `1` "
            "in fewer than `200` steps), leave `n` unchanged and compute:\n"
            "- `steps`: the Collatz stopping time (number of transitions `x -> x / 2` "
            "if even, `x -> 3 * x + 1` if odd) required to reach `1` (`0` when `n == 1`).\n"
            "- `peak`: the maximum value reached along the trajectory starting from `n` "
            "(inclusive of `n` and `1`).\n"
            "You must record branch/peak history in local scratch storage, copy `steps` "
            "and `peak`, and **reversibly uncompute the entire Collatz trajectory back to "
            "zero garbage** so all `delocal` checks and `uncall solve` succeed."
        ),
        public_tests=(
            ((6, 0, 0), (6, 8, 16)),
            ((1, 0, 0), (1, 0, 1)),
        ),
        hidden_tests=(
            ((2, 0, 0), (2, 1, 2)),
            ((7, 0, 0), (7, 16, 52)),
            ((19, 0, 0), (19, 20, 88)),
            ((27, 0, 0), (27, 111, 9232)),
            ((871, 0, 0), (871, 178, 190996)),
        ),
        reference_solution="""
proc run_collatz(x, t, cur_peak, parity, peak_diff)
    from t == 0
    loop
        if x % 2 == 0 then
            local half = x / 2
                x -= half
            delocal half = x
        else
            parity[t] += 1
            local y = 3 * x + 1
                swap(x, y)
            delocal y = (x - 1) / 3
        fi parity[t] == 0

        if x > cur_peak then
            peak_diff[t] += x - cur_peak
            cur_peak += peak_diff[t]
        fi peak_diff[t] > 0

        t += 1
    until x == 1
end

proc solve(n, steps, peak)
    local x = n
    local t = 0
    local cur_peak = n
    local parity[512]
    local peak_diff[512]
        call run_collatz(x, t, cur_peak, parity, peak_diff)
        steps += t
        peak += cur_peak
        uncall run_collatz(x, t, cur_peak, parity, peak_diff)
    delocal peak_diff[512]
    delocal parity[512]
    delocal cur_peak = n
    delocal t = 0
    delocal x = n
end
""".strip(),
    ),
]

REFERENCE_SOLUTIONS: dict[str, str] = {t.id: t.reference_solution for t in TASKS}


def format_public_tests(
    tests: tuple[tuple[tuple[Any, ...], tuple[Any, ...]], ...],
    params: tuple[str, ...],
) -> str:
    """Render public examples showing `(init_state) -> (final_state)` transitions."""
    lines: list[str] = []
    param_sig = ", ".join(params)
    for i, (init_args, final_args) in enumerate(tests, 1):
        init_repr = ", ".join(repr(a) for a in init_args)
        final_repr = ", ".join(repr(a) for a in final_args)
        lines.append(
            f"  Example {i}: ({param_sig}) = ({init_repr})  ==>  call solve({param_sig})  ==>  ({final_repr})"
        )
    return "\n".join(lines)


def build_task_prompt(task: Task) -> str:
    """Build a complete self-contained prompt for evaluating an LLM on a PotetoReversible task."""
    sig = f"proc solve({', '.join(task.params)})"
    return (
        "You are an expert programmer. You MUST solve the task below strictly in **PotetoReversible**.\n"
        "Do NOT use any tools, do NOT execute code, and do NOT access files.\n\n"
        f"{POTETOREVERSIBLE_SPEC}\n\n"
        f"## Task: {task.title} (`{task.id}`)\n"
        f"Entry procedure signature: `{sig}`\n\n"
        f"{task.description}\n\n"
        f"## Public Examples\n{format_public_tests(task.public_tests, task.params)}\n\n"
        "## Output Format\n"
        "Output ONLY your complete PotetoReversible program (defining `proc solve(...)` and any helper "
        "procedures) inside a single fenced code block:\n"
        f"```potetoreversible\n{sig}\n    ...\nend\n```\n"
    )


__all__ = [
    "CANDIDATE_ID",
    "LANGUAGE_NAME",
    "POTETOREVERSIBLE_SPEC",
    "LANGUAGE_SPEC",
    "Task",
    "TASKS",
    "REFERENCE_SOLUTIONS",
    "format_public_tests",
    "build_task_prompt",
]
