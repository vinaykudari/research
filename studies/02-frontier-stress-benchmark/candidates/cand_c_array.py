"""Candidate C: PotetoArray specification and 6 verified benchmark tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

CANDIDATE_ID = "cand_c_array"
LANGUAGE_NAME = "PotetoArray"

POTETOARRAY_SPEC = """# PotetoArray Language Specification

PotetoArray is a loop-free, index-free, pure tacit/functional integer array language (64-bit signed ints, NumPy-style broadcasting).
- **NO `for` loops**, **NO `while` loops**, **NO `if`/`else` branches**, **NO mutable variables (pure SSA)**, **NO scalar `arr[i]` subscripting**, **NO infix operators (`+`, `-`, `*`, `<`, `==`)**, and **NO helper functions or recursion**.
- All values are `int64` arrays: scalars (0-D), vectors (1-D), matrices (2-D), or higher-rank tensors.
- Comparisons and logical ops return **`1` for true and `0` for false** (usable directly in arithmetic, masks, `fold_add`, `rep`, `seg_scan_*`, `select`).

## Syntax
```
# Comments start with '#'
fn solve(a, k):
    x = scan_add(a)
    y = pad(x, 1, 0, 0)
    return fold_max(sub(x, drop(scan_min(y), -1)))
```
- Exactly one function `fn solve(p1, p2, ...):`.
- Body consists of immutable SSA bindings `name = expr` (each variable name may be bound only once; cannot shadow parameters or primitives) ending with `return expr`.
- Valid expressions ONLY:
  - Bound variable names: `x`
  - Integer literals (including negative): `0`, `42`, `-1` (use `neg(x)` to negate an expression!)
  - Rectangular list literals (elements may be expressions): `[]`, `[1, 2, 3]`, `[n, 1]`, `[[1, 0], [0, 1]]`
  - Prefix primitive combinator calls: `prim(arg1, arg2, ...)`

## Builtin Primitives

### Generators & Shape
- `iota(n)` — 1D `[0, 1, ..., n-1]`
- `zeros(shape)` / `ones(shape)` / `full(shape, val)` — filled array of given 1D shape list (e.g. `zeros([3, 4])` or `ones([n])`)
- `len(a)` — axis-0 length as scalar int
- `shape(a)` — 1D list of dimensions (`[]` for scalar)
- `reshape(a, shape)` — reshape `a` (supports one `-1` dim)
- `ravel(a)` — flatten to 1D
- `trans(a)` — transpose (rank >= 2; swaps rows/cols for 2D)
- `rev(a)` — reverse along last axis
- `rot(a, k)` — cyclic roll along last axis by `k` (positive shifts right)
- `take(a, k)` — first `k` along last axis (`k >= 0`), or last `|k|` (`k < 0`)
- `drop(a, k)` — drop first `k` along last axis (`k >= 0`), or drop last `|k|` (`k < 0`)
- `pad(a, left, right, val)` — pad along last axis with `left`/`right` copies of `val`
- `concat(a, b)` — concatenate along axis 0
- `stack(a, b)` — stack two identical-shape arrays along a new axis 0
- `hconcat(a, b)` — concatenate along last axis

### Elementwise (Full NumPy Broadcasting, 0/1 Booleans)
- `add(a, b)`, `sub(a, b)`, `mul(a, b)`, `div(a, b)` (floor int div), `mod(a, b)`
- `neg(a)`, `abs(a)`, `min(a, b)`, `max(a, b)`
- `eq(a, b)`, `neq(a, b)`, `lt(a, b)`, `le(a, b)`, `gt(a, b)`, `ge(a, b)` -> `1` or `0`
- `and(a, b)`, `or(a, b)`, `not(a)` (nonzero = true, `0` = false) -> `1` or `0`
- `select(cond, t, f)` — elementwise ternary (`t` where `cond != 0`, else `f`)

### Reductions & Prefix Scans (Along Last Axis)
- `fold_add(a)` (empty -> `0`), `fold_mul(a)` (empty -> `1`), `fold_min(a)`, `fold_max(a)`
- `scan_add(a)`, `scan_mul(a)`, `scan_min(a)`, `scan_max(a)` — inclusive prefix scans
- `seg_scan_add(flags, a)`, `seg_scan_max(flags, a)`, `seg_scan_min(flags, a)` — segmented inclusive prefix scan resetting to `a[i]` wherever `flags[i] != 0`

### Outer Products, Windows, Permutation, Indexing & 2D Stencil
- `outer_add(a, b)`, `outer_sub(a, b)`, `outer_mul(a, b)`, `outer_mod(a, b)`
- `outer_eq(a, b)`, `outer_neq(a, b)`, `outer_lt(a, b)`, `outer_le(a, b)`, `outer_gt(a, b)`, `outer_ge(a, b)`
  (for 1D `a` len `M` and 1D `b` len `N`, returns 2D `(M, N)` where `out[i, j] = op(a[i], b[j])`)
- `windows(a, k)` — 1D `a` len `N` -> 2D `(N-k+1, k)` sliding windows (or `(0, k)` if `N < k`)
- `where(mask)` — 1D indices where 1D `mask != 0`
- `compress(mask, a)` — keep elements/rows of `a` along axis 0 where 1D `mask != 0`
- `rep(a, counts)` — repeat each `a[i]` `counts[i]` times (1D `a`, 1D or scalar `counts`)
- `gather(a, idx)` — gather elements/rows `a[idx]` along axis 0 (strict bounds `0 <= idx < len(a)`)
- `grade_asc(a)` / `grade_desc(a)` — stable argsort indices (ascending / descending)
- `diff(a)` — adjacent differences `a[..., 1:] - a[..., :-1]` along last axis
- `unique(a)` — sorted unique values of 1D `a`
- `scatter_add(n, idx, vals)` — 1D length-`n` array where `out[j] = sum(vals[i] for i where idx[i] == j)`
- `row_col_shift(mat, dr, dc, fill)` — shift 2D matrix by `(dr, dc)` (`out[r, c] = mat[r - dr, c - dc]`, positive `dr` down, positive `dc` right), filling out-of-bounds borders with `fill`
"""

LANGUAGE_SPEC = POTETOARRAY_SPEC


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    params: tuple[str, ...]
    description: str
    public_tests: tuple[tuple[tuple[Any, ...], Any], ...]
    hidden_tests: tuple[tuple[tuple[Any, ...], Any], ...]
    reference_solution: str

    @property
    def all_tests(self) -> tuple[tuple[tuple[Any, ...], Any], ...]:
        return self.public_tests + self.hidden_tests


TASKS: list[Task] = [
    Task(
        id="ca01_rainwater_trapped",
        title="Trapping Rain Water",
        params=("heights",),
        description=(
            "Given a 1D list of non-negative integers `heights` representing elevation bars "
            "of width 1, return the total units of rainwater trapped between the bars "
            "(return `0` if `heights` is empty)."
        ),
        public_tests=(
            (([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1],), 6),
            (([4, 2, 0, 3, 2, 5],), 9),
        ),
        hidden_tests=(
            (([],), 0),
            (([5],), 0),
            (([1, 2, 3, 4, 5],), 0),
            (([5, 0, 2, 0, 5],), 13),
            (([3, 0, 1, 3, 0, 5, 2, 0, 4],), 14),
        ),
        reference_solution="""
fn solve(heights):
    left_max = scan_max(heights)
    right_max = rev(scan_max(rev(heights)))
    water = sub(min(left_max, right_max), heights)
    return fold_add(water)
""".strip(),
    ),
    Task(
        id="ca02_max_subarray_kadane",
        title="Maximum Contiguous Subarray Sum",
        params=("nums",),
        description=(
            "Given a non-empty 1D list of integers `nums` (which may contain negative values "
            "or be entirely negative), return the maximum sum of any contiguous non-empty subarray."
        ),
        public_tests=(
            (([-2, 1, -3, 4, -1, 2, 1, -5, 4],), 6),
            (([-5, -2, -8],), -2),
        ),
        hidden_tests=(
            (([7],), 7),
            (([-7],), -7),
            (([1, 2, 3, 4, 5],), 15),
            (([5, -4, 3, -2, 6, -10, 4, 5],), 9),
            (([8, -19, 5, -4, 20],), 21),
        ),
        reference_solution="""
fn solve(nums):
    prefix = scan_add(nums)
    prefix0 = pad(prefix, 1, 0, 0)
    prev_min = drop(scan_min(prefix0), -1)
    best_ending = sub(prefix, prev_min)
    return fold_max(best_ending)
""".strip(),
    ),
    Task(
        id="ca03_longest_consecutive_run",
        title="Longest Consecutive Integer Sequence",
        params=("nums",),
        description=(
            "Given a non-empty unsorted 1D list of integers `nums` (which may contain duplicates "
            "and negative numbers), return the length of the longest sequence of consecutive "
            "integers `x, x+1, ..., x+L-1` present in `nums`."
        ),
        public_tests=(
            (([100, 4, 200, 1, 3, 2],), 4),
            (([0, 3, 7, 2, 5, 8, 4, 6, 0, 1],), 9),
        ),
        hidden_tests=(
            (([42],), 1),
            (([5, 5, 5, 5],), 1),
            (([10, 20, 30, 40],), 1),
            (([-3, -2, -1, 0, 1, 10, 11, -2],), 5),
            (([9, 1, 4, 7, 3, -1, 0, 5, 8, -1, 6],), 7),
        ),
        reference_solution="""
fn solve(nums):
    u = unique(nums)
    breaks = neq(diff(u), 1)
    flags = pad(breaks, 1, 0, 1)
    runs = seg_scan_add(flags, ones([len(u)]))
    return fold_max(runs)
""".strip(),
    ),
    Task(
        id="ca04_next_greater_element",
        title="Next Greater Element to the Right",
        params=("nums",),
        description=(
            "Given a non-empty 1D list of integers `nums`, return a 1D list of the same length "
            "where position `i` contains the value of the first element `nums[j]` with `j > i` "
            "and `nums[j] > nums[i]`, or `-1` if no such element exists."
        ),
        public_tests=(
            (([2, 1, 2, 4, 3],), [4, 2, 4, -1, -1]),
            (([4, 5, 2, 10, 8],), [5, 10, 10, -1, -1]),
        ),
        hidden_tests=(
            (([7],), [-1]),
            (([5, 4, 3, 2, 1],), [-1, -1, -1, -1, -1]),
            (([1, 2, 3, 4, 5],), [2, 3, 4, 5, -1]),
            (([3, 3, 3, 4, 3],), [4, 4, 4, -1, -1]),
            (([-5, -2, -10, -1, -3, 0],), [-2, -1, -1, 0, 0, -1]),
        ),
        reference_solution="""
fn solve(nums):
    n = len(nums)
    idx = iota(n)
    right_mask = outer_lt(idx, idx)
    greater_mask = outer_lt(nums, nums)
    valid = and(right_mask, greater_mask)
    cols = reshape(idx, [1, n])
    cand_idx = select(valid, cols, n)
    first_idx = fold_min(cand_idx)
    found = lt(first_idx, n)
    safe_idx = select(found, first_idx, 0)
    vals = gather(nums, safe_idx)
    return select(found, vals, -1)
""".strip(),
    ),
    Task(
        id="ca05_largest_rectangle_hist",
        title="Largest Rectangle in Histogram",
        params=("heights",),
        description=(
            "Given a non-empty 1D list of non-negative integers `heights` representing "
            "histogram bar heights of width 1, return the area of the largest axis-aligned "
            "rectangle contained in the histogram."
        ),
        public_tests=(
            (([2, 1, 5, 6, 2, 3],), 10),
            (([2, 4],), 4),
        ),
        hidden_tests=(
            (([7],), 7),
            (([0, 0, 0],), 0),
            (([4, 4, 4, 4],), 16),
            (([1, 2, 3, 4, 5],), 9),
            (([6, 2, 5, 4, 5, 1, 6],), 12),
        ),
        reference_solution="""
fn solve(heights):
    n = len(heights)
    idx = iota(n)
    cols = reshape(idx, [1, n])
    smaller = outer_gt(heights, heights)
    is_left = outer_gt(idx, idx)
    is_right = outer_lt(idx, idx)
    left_cand = select(and(is_left, smaller), cols, -1)
    right_cand = select(and(is_right, smaller), cols, n)
    left_bound = fold_max(left_cand)
    right_bound = fold_min(right_cand)
    widths = sub(sub(right_bound, left_bound), 1)
    areas = mul(heights, widths)
    return fold_max(areas)
""".strip(),
    ),
    Task(
        id="ca06_life_step_2d",
        title="Conway's Game of Life (1 Step)",
        params=("grid",),
        description=(
            "Given a non-empty 2D binary matrix `grid` of `0`s (dead) and `1`s (alive) with "
            "zero-padded boundaries (cells outside the grid are dead), return the next "
            "generation matrix after one step of Conway's Game of Life: a live cell survives "
            "iff it has 2 or 3 live neighbors (out of 8 orthogonal/diagonal neighbors), and "
            "a dead cell becomes alive iff it has exactly 3 live neighbors."
        ),
        public_tests=(
            (
                (
                    [
                        [0, 1, 0],
                        [0, 1, 0],
                        [0, 1, 0],
                    ],
                ),
                [
                    [0, 0, 0],
                    [1, 1, 1],
                    [0, 0, 0],
                ],
            ),
            (
                (
                    [
                        [0, 0, 0, 0],
                        [0, 1, 1, 0],
                        [0, 1, 1, 0],
                        [0, 0, 0, 0],
                    ],
                ),
                [
                    [0, 0, 0, 0],
                    [0, 1, 1, 0],
                    [0, 1, 1, 0],
                    [0, 0, 0, 0],
                ],
            ),
        ),
        hidden_tests=(
            (([[1]],), [[0]]),
            (([[1, 1], [1, 1]],), [[1, 1], [1, 1]]),
            (
                (
                    [
                        [0, 1, 0, 0, 0],
                        [0, 0, 1, 0, 0],
                        [1, 1, 1, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                    ],
                ),
                [
                    [0, 0, 0, 0, 0],
                    [1, 0, 1, 0, 0],
                    [0, 1, 1, 0, 0],
                    [0, 1, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                ],
            ),
            (
                (
                    [
                        [1, 1, 1],
                        [1, 1, 1],
                        [1, 1, 1],
                    ],
                ),
                [
                    [1, 0, 1],
                    [0, 0, 0],
                    [1, 0, 1],
                ],
            ),
            (
                (
                    [
                        [0, 0, 0, 0],
                        [0, 1, 1, 1],
                        [1, 1, 1, 0],
                        [0, 0, 0, 0],
                    ],
                ),
                [
                    [0, 0, 1, 0],
                    [1, 0, 0, 1],
                    [1, 0, 0, 1],
                    [0, 1, 0, 0],
                ],
            ),
        ),
        reference_solution="""
fn solve(grid):
    n1 = row_col_shift(grid, -1, -1, 0)
    n2 = row_col_shift(grid, -1, 0, 0)
    n3 = row_col_shift(grid, -1, 1, 0)
    n4 = row_col_shift(grid, 0, -1, 0)
    n5 = row_col_shift(grid, 0, 1, 0)
    n6 = row_col_shift(grid, 1, -1, 0)
    n7 = row_col_shift(grid, 1, 0, 0)
    n8 = row_col_shift(grid, 1, 1, 0)
    top = add(add(n1, n2), n3)
    mid = add(n4, n5)
    bot = add(add(n6, n7), n8)
    nbrs = add(add(top, mid), bot)
    born = eq(nbrs, 3)
    survive = and(grid, eq(nbrs, 2))
    return or(born, survive)
""".strip(),
    ),
]

REFERENCE_SOLUTIONS: dict[str, str] = {t.id: t.reference_solution for t in TASKS}

__all__ = [
    "CANDIDATE_ID",
    "LANGUAGE_NAME",
    "POTETOARRAY_SPEC",
    "LANGUAGE_SPEC",
    "Task",
    "TASKS",
    "REFERENCE_SOLUTIONS",
]
