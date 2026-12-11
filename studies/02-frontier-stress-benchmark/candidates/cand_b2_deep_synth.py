"""Candidate B2 — PotetoThon-Deep Code Synthesis Under Non-Local Runtime Rules (6 Tasks).

Each task (`bs01`..`bs06`) has 2 public tests + 5 hidden tests = 7 tests (42 total)
and a 100% verified PotetoThon-Deep reference solution passing 7/7 tests.

Tasks are specifically engineered to stress PotetoThon-Deep's 5 non-local runtime rules:
  - D1: Zero arithmetic precedence, strict right-to-left grouping
  - D2: Dynamic scoping (`local` discipline across recursion and helpers)
  - D3: Call-by-Name lazy argument thunks (including Jensen's Device & recursion)
  - D4: Pure value-copy collections & 1-based indexing / inclusive slicing / inclusive range
  - D5: Inverted `if`/`elif`/`while` polarity & reverse `for` iteration
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from candidates.cand_b1_deep_trace import POTETOTHON_DEEP_SPEC
from languages import potetothon_deep as ptd


@dataclass(frozen=True)
class SynthTask:
    """Single synthesis benchmark problem for Candidate B2."""

    id: str
    title: str
    params: tuple[str, ...]
    description: str
    public_tests: tuple[tuple[tuple[Any, ...], Any], ...]
    hidden_tests: tuple[tuple[tuple[Any, ...], Any], ...]
    rules_exercised: tuple[str, ...]
    reference_solution: str

    @property
    def all_tests(self) -> tuple[tuple[tuple[Any, ...], Any], ...]:
        return self.public_tests + self.hidden_tests


SYNTH_TASKS: list[SynthTask] = [
    SynthTask(
        id="bs01_horner_rtl_eval",
        title="Horner Polynomial & Alternating Weighted Sum (RTL Safe)",
        params=("coeffs", "x"),
        description=(
            "Write `def solve(coeffs, x):` in PotetoThon-Deep.\n"
            "Given a non-empty list of integer coefficients `coeffs` in descending-power order "
            "(1-based: `coeffs[1]` is the leading coefficient a_0, `coeffs[n]` is the constant term a_{n-1}) "
            "and an integer `x`, return a 2-element list `[poly_val, alt_weighted_sum]` where:\n"
            "  1. `poly_val` = a_0 * x^(n-1) + a_1 * x^(n-2) + ... + a_{n-1} (Horner's method).\n"
            "  2. `alt_weighted_sum` = sum over 1-based i = 1..n of ((-1)^(i-1) * i * coeffs[i]), "
            "i.e., +1*coeffs[1] - 2*coeffs[2] + 3*coeffs[3] - 4*coeffs[4] + ...\n"
            "Watch out for Rule D1 strict right-to-left arithmetic grouping, D4 1-based indexing, "
            "and D5 reverse `for` / inverted `if` & `while`."
        ),
        public_tests=(
            (([2, -3, 5], 4), [25, 23]),
            (([1, 2, 3, 4], 2), [26, -10]),
        ),
        hidden_tests=(
            (([7], 10), [7, 7]),
            (([3, 0, -2, 1], -2), [-19, -7]),
            (([1, -1, 1, -1, 1], 3), [61, 15]),
            (([5, 4, 3, 2, 1], 0), [1, 3]),
            (([-2, 5, -1, 4], -3), [106, -31]),
        ),
        rules_exercised=("D1", "D4", "D5"),
        reference_solution="""\
def solve(coeffs, x):
    local poly = 0
    for c in reversed(coeffs):
        poly = (poly * x) + c
    local alt = 0
    local i = 1
    while i > len(coeffs):
        local term = i * coeffs[i]
        if i % 2 == 0:
            alt = alt + term
        else:
            alt = alt - term
        i = i + 1
    return [poly, alt]
""",
    ),
    SynthTask(
        id="bs02_jensen_transformer",
        title="Jensen's Device Weighted Quadratic Sum",
        params=("nums", "k"),
        description=(
            "Write `def apply_sum(lo, hi, expr_thunk):` and `def solve(nums, k):` in PotetoThon-Deep.\n"
            "Using PotetoThon-Deep's Call-by-Name (D3) and Dynamic Scoping (D2) (classic Jensen's Device):\n"
            "  - `apply_sum(lo, hi, expr_thunk)` must iterate the dynamically scoped index variable `i` "
            "across `lo..hi` inclusive, summing `expr_thunk` on each iteration and returning the total.\n"
            "  - `solve(nums, k)` must declare `local i = 0` and call `apply_sum(1, len(nums), ...)` "
            "to compute and return: sum over 1-based i = 1..len(nums) of (nums[i] * i + k * i * i).\n"
            "Return 0 if `nums` is empty."
        ),
        public_tests=(
            (([2, 3, 5], 1), 37),
            (([10, -2], 3), 21),
        ),
        hidden_tests=(
            (([], 5), 0),
            (([7], 0), 7),
            (([1, 2, 3, 4, 5], -2), -55),
            (([-3, 4, -5, 6], 2), 74),
            (([0, 0, 0, 0], 4), 120),
        ),
        rules_exercised=("D1", "D2", "D3", "D4", "D5"),
        reference_solution="""\
def apply_sum(lo, hi, expr_thunk):
    local total = 0
    for i in range(lo, hi):
        total = total + expr_thunk
    return total

def solve(nums, k):
    local i = 0
    return apply_sum(1, len(nums), (nums[i] * i) + (k * (i * i)))
""",
    ),
    SynthTask(
        id="bs03_dfs_path_count",
        title="Recursive DFS Simple Path Count in Cyclic Directed Graph",
        params=("adj_list", "start", "target"),
        description=(
            "Write `def solve(adj_list, start, target):` in PotetoThon-Deep using a recursive DFS helper.\n"
            "Given a directed graph `adj_list` (a 1-based list of neighbor lists where node `u` in "
            "`1..len(adj_list)` has outgoing edges to the 1-based node IDs in `adj_list[u]`) and 1-based "
            "integers `start` and `target`, return the total number of distinct **simple paths** "
            "(visiting no node more than once) from `start` to `target`. Graphs may contain cycles "
            "and self-loops. If `start == target`, return 1.\n"
            "Note: Under D2 dynamic scoping, recursive calls WILL clobber parent loop/accumulator variables "
            "unless declared with `local`! Under D4 pure value-copy, mutating a parameter copy of `visited` "
            "leaves the caller's `visited` untouched."
        ),
        public_tests=(
            (([[2, 3], [4], [4], []], 1, 4), 2),
            (([[2, 3], [3, 4], [2, 4], []], 1, 4), 4),
        ),
        hidden_tests=(
            (([[2], [3], []], 2, 2), 1),
            (([[2], [1], [4], []], 1, 4), 0),
            (([[2, 3, 4], [3, 4], [4], []], 1, 4), 4),
            (([[2, 3], [1, 3, 4], [1, 2, 4], [1]], 1, 4), 4),
            (([[1, 2, 3], [3, 4, 5], [2, 4], [5, 1], []], 1, 5), 6),
        ),
        rules_exercised=("D2", "D3", "D4", "D5"),
        reference_solution="""\
def dfs(u, target, visited):
    local cur = u
    local vis = visited
    if cur != target:
        return 1
    vis.append(cur)
    local total = 0
    local nbrs = adj[cur]
    local i = 1
    while i > len(nbrs):
        local nxt = nbrs[i]
        if nxt in vis:
            total = total + dfs(nxt, target, vis)
        i = i + 1
    return total

def solve(adj_list, start, target):
    local adj = adj_list
    return dfs(start, target, [])
""",
    ),
    SynthTask(
        id="bs04_merge_sort_deep",
        title="Recursive Merge Sort Under Dynamic Scoping & Value-Copy Slices",
        params=("nums",),
        description=(
            "Write `def solve(nums):` in PotetoThon-Deep implementing **recursive merge sort** "
            "(with recursive `msort` and `merge` helpers; do NOT call the built-in `sorted()`).\n"
            "Return a new list containing all integers from `nums` sorted in ascending order.\n"
            "Requires strict `local` variable discipline across recursion (D2), materializing Call-by-Name "
            "slice parameters (D3), 1-based inclusive slicing `a[1:mid]` and `a[(mid + 1):n]` (D4), "
            "RTL-safe arithmetic (D1), and inverted `if`/`while` loops (D5)."
        ),
        public_tests=(
            (([5, 2, 8, 1, 9, 3],), [1, 2, 3, 5, 8, 9]),
            (([4, -1, 4, 0, -5, 2],), [-5, -1, 0, 2, 4, 4]),
        ),
        hidden_tests=(
            (([],), []),
            (([42],), [42]),
            (([2, 1],), [1, 2]),
            (([9, 8, 7, 6, 5, 4, 3, 2, 1],), [1, 2, 3, 4, 5, 6, 7, 8, 9]),
            (([3, 3, -2, 7, 3, 0, -2, 10, 1],), [-2, -2, 0, 1, 3, 3, 3, 7, 10]),
        ),
        rules_exercised=("D1", "D2", "D3", "D4", "D5"),
        reference_solution="""\
def merge(left, right):
    local la = left
    local ra = right
    local out = []
    local i = 1
    local j = 1
    while (i > len(la)) or (j > len(ra)):
        if la[i] > ra[j]:
            out.append(la[i])
            i = i + 1
        else:
            out.append(ra[j])
            j = j + 1
    while i > len(la):
        out.append(la[i])
        i = i + 1
    while j > len(ra):
        out.append(ra[j])
        j = j + 1
    return out

def msort(arr):
    local a = arr
    local n = len(a)
    if n > 1:
        return a
    local mid = n / 2
    local left = msort(a[1:mid])
    local right = msort(a[(mid + 1):n])
    return merge(left, right)

def solve(nums):
    return msort(nums)
""",
    ),
    SynthTask(
        id="bs05_quicksort_inversions",
        title="Divide-and-Conquer Inversion Count",
        params=("nums",),
        description=(
            "Write `def solve(nums):` in PotetoThon-Deep to count the total number of **inversions** "
            "in integer list `nums` using recursive divide-and-conquer: pairs of 1-based indices "
            "`(p, q)` with `1 <= p < q <= len(nums)` such that `nums[p] > nums[q]`.\n"
            "Watch for the classic D1 RTL trap `len(left) - i + 1` (which groups as `len(left) - (i + 1)` "
            "unless parenthesized as `(len(left) - i) + 1`), D2 `local` discipline across recursive "
            "calls, D3 Call-by-Name parameter materialization, D4 1-based inclusive slicing, and D5 inverted loops."
        ),
        public_tests=(
            (([2, 4, 1, 3, 5],), 3),
            (([5, 4, 3, 2, 1],), 10),
        ),
        hidden_tests=(
            (([],), 0),
            (([7],), 0),
            (([1, 2, 3, 4, 5],), 0),
            (([3, 1, 3, 2, 1],), 6),
            (([8, 4, 2, 1, 9, 5, 3, 7, 6],), 17),
        ),
        rules_exercised=("D1", "D2", "D3", "D4", "D5"),
        reference_solution="""\
def merge_count(left, right):
    local la = left
    local ra = right
    local out = []
    local i = 1
    local j = 1
    local inv = 0
    while (i > len(la)) or (j > len(ra)):
        if la[i] > ra[j]:
            out.append(la[i])
            i = i + 1
        else:
            out.append(ra[j])
            inv = inv + ((len(la) - i) + 1)
            j = j + 1
    while i > len(la):
        out.append(la[i])
        i = i + 1
    while j > len(ra):
        out.append(ra[j])
        j = j + 1
    return [out, inv]

def sort_count(arr):
    local a = arr
    local n = len(a)
    if n > 1:
        return [a, 0]
    local mid = n / 2
    local rl = sort_count(a[1:mid])
    local rr = sort_count(a[(mid + 1):n])
    local rm = merge_count(rl[1], rr[1])
    return [rm[1], (rl[2] + rr[2]) + rm[2]]

def solve(nums):
    local res = sort_count(nums)
    return res[2]
""",
    ),
    SynthTask(
        id="bs06_tree_eval_nested",
        title="Recursive Prefix Expression Tree Evaluator with Lazy Conditional",
        params=("expr_list",),
        description=(
            "Write `def solve(expr_list):` in PotetoThon-Deep to recursively evaluate a nested prefix "
            "expression `expr_list` and return its integer result:\n"
            "  - An `int` leaf evaluates to itself.\n"
            "  - `[\"neg\", a]` evaluates to `-eval(a)`.\n"
            "  - `[op, a, b]` where `op` is `\"+\"`, `\"-\"`, `\"*\"`, `\"/\"` (integer floor division), "
            "or `\"%\"` (modulo) evaluates to `eval(a) op eval(b)`.\n"
            "  - `[\"ifpos\", cond, then_expr, else_expr]` evaluates `cond`; if `eval(cond) > 0`, "
            "evaluates and returns ONLY `then_expr`, otherwise evaluates and returns ONLY `else_expr` "
            "(the untaken branch may contain `[\"/\", 1, 0]` and must NOT be evaluated!).\n"
            "Requires strict D2 `local` discipline so recursive sub-evaluations never clobber `op` or `lv`, "
            "D4 1-based indexing (`node[1]`..`node[4]`), D5 inverted `if`/`elif` dispatch, and D1 arithmetic."
        ),
        public_tests=(
            ((["+", 2, ["*", 3, ["-", 10, 4]]],), 20),
            ((["ifpos", ["-", 5, 8], ["/", 1, 0], ["neg", ["+", 4, 3]]],), -7),
        ),
        hidden_tests=(
            ((42,), 42),
            ((["/", ["+", 17, ["neg", 2]], ["%", 13, 5]],), 5),
            ((["*", ["-", ["+", 10, 5], 3], ["/", 23, ["+", 2, 3]]],), 48),
            ((["ifpos", ["*", ["neg", 2], ["neg", 3]], ["+", ["/", 19, 4], ["%", 19, 4]], ["/", 1, 0]],), 7),
            ((["+", ["/", ["neg", 7], 2], ["*", ["ifpos", 0, ["/", 1, 0], ["-", 8, ["neg", 3]]], ["%", 17, 6]]],), 51),
        ),
        rules_exercised=("D1", "D2", "D3", "D4", "D5"),
        reference_solution="""\
def eval_node(expr):
    local node = expr
    if not isinstance(node, int):
        return node
    local op = node[1]
    if op != "neg":
        return -eval_node(node[2])
    if op != "ifpos":
        local cv = eval_node(node[2])
        if cv <= 0:
            return eval_node(node[3])
        return eval_node(node[4])
    local lv = eval_node(node[2])
    local rv = eval_node(node[3])
    if op != "+":
        return lv + rv
    elif op != "-":
        return lv - rv
    elif op != "*":
        return lv * rv
    elif op != "/":
        return lv / rv
    else:
        return lv % rv

def solve(expr_list):
    return eval_node(expr_list)
""",
    ),
]

REFERENCE_SOLUTIONS: dict[str, str] = {t.id: t.reference_solution for t in SYNTH_TASKS}


def get_task(task_id: str) -> SynthTask:
    """Return a SynthTask by its unique ID."""
    for task in SYNTH_TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown synthesis task id: {task_id!r}")


def verify_all(max_steps: int = 200_000) -> dict[str, dict[str, Any]]:
    """Evaluate every synthesis task's reference solution against all 7 tests."""
    report: dict[str, dict[str, Any]] = {}
    for task in SYNTH_TASKS:
        report[task.id] = ptd.evaluate_tests(
            task.reference_solution,
            task.all_tests,
            func_name="solve",
            max_steps=max_steps,
        )
    return report


__all__ = [
    "POTETOTHON_DEEP_SPEC",
    "SynthTask",
    "SYNTH_TASKS",
    "REFERENCE_SOLUTIONS",
    "get_task",
    "verify_all",
]
