"""Study 03 Real Language #8 (`PotetoSystolic`): 2D Spatial Mesh / Systolic-Array HDL
Benchmark Suite (Cerebras CSL / AMD Xilinx AIE / Stanford Spatial / Google TPU lineage).

Exports:
  - `POTETOSYSTOLIC_SPEC`  : Concise 1-page hardware + 2D mesh semantics specification with
                             2 verified worked mini-examples (1D shift-register pipeline and
                             1D homogeneous row sum).
  - `SYNTH_TASKS`          : 6 parameterized spatial synthesis tasks (`sy01`..`sy06`), each
                             evaluated across 2 public + 5 hidden = 7 multi-size grids
                             (42 tests total) with strict `max_regs` (and `allow_emit` where
                             required).
  - `TRACE_TASKS`          : 6 devilish 2D mesh wavefront tracing tasks (`syt01`..`syt06`),
                             each a 15–28 line homogeneous tile program running for 6–9 ticks
                             on `2x3`, `3x3`, or `3x4` grids.
  - `REFERENCE_SOLUTIONS`  : 100% verified PotetoSystolic reference solutions for `sy01`..`sy06`.
  - `get_synth_task`, `get_trace_task`, `build_synth_prompt`, `build_trace_prompt`,
    `evaluate_synth`, `verify_all`.
"""

from __future__ import annotations

import json
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from languages import potetosystolic as ps

LANGUAGE_NAME = "PotetoSystolic"


# ---------------------------------------------------------------------------
# 1-Page Language & 2D Spatial Mesh Specification
# ---------------------------------------------------------------------------

POTETOSYSTOLIC_SPEC: str = r"""# PotetoSystolic Language Specification (v1.0)

PotetoSystolic is a **2D spatial mesh / systolic-array hardware description language**
inspired by **Cerebras CSL**, **AMD Xilinx AIE**, and **Kung-Leiserson / TPU systolic arrays**.
Every tile `(r, c)` in a parameterized `R x C` grid (`r` in `0..R-1` North->South,
`c` in `0..C-1` West->East) executes the **EXACT SAME HOMOGENEOUS PROGRAM** (`tile solve`)
synchronously on every clock tick `t = 0, 1, ..., T-1`. There is **NO global memory**,
**NO shared state**, **NO diagonal wiring**, and **NO global coordinates or dimensions**
(`row`, `col`, `R`, `C`, `tick_num` do not exist).

## 1. Program Structure, Registers & Scratch Locals
- Comments: `// ...` to end of line.
- Every program defines `tile solve { ... }` with persistent local integer registers (`reg`)
  declared before a single `tick { ... }` block:
  ```
  tile solve {
      reg acc = 0;        // persistent per-tile integer register (initialized at t=0)
      reg state = -1;     // signed integer literal initializers allowed; counts toward max_regs
      tick {
          let tmp = acc + 1;  // combinational scratch wire (current tick only; NOT in max_regs)
          ...
      }
  }
  ```
- Every tile has its own isolated copy of all `reg` variables. Static register count must not
  exceed the task's `max_regs` budget (`PotetoSystolicBudgetError`).
- `let x = <expr>;` declares a block-scoped combinational local (destroyed at end of tick;
  does not count toward `max_regs`). Statements execute **sequentially top-to-bottom within
  `tick`** (C/Verilator-style procedural block): a `reg` holds its previous tick's value on
  entry and updates immediately when assigned (`r = <expr>;`). No loops or recursion exist;
  every tick is strictly O(1) combinational hardware logic.

## 2. Read-Only Local Hardware Signals (13 Built-ins)
- **Boundary edge flags** (`1` if on that grid edge, else `0`):
  `is_n` (`r == 0`), `is_s` (`r == R - 1`), `is_w` (`c == 0`), `is_e` (`c == C - 1`).
- **Reset payload**: `init_val` (immutable integer loaded into tile `(r, c)` at reset; default `0`).
- **Incoming 1-cycle registered neighbor packets** arriving at the start of tick `t`:
  - Data: `in_n`, `in_s`, `in_w`, `in_e` (integers; guaranteed `0` when invalid).
  - Valid flags: `vn`, `vs`, `vw`, `ve` (`1` iff a packet arrived on that port on tick `t`, else `0`).
  - On grid boundaries (`r=0`, `r=R-1`, `c=0`, `c=C-1`), the outward port receives external
    host input streams (`in_n`/`vn`, `in_s`/`vs`, `in_w`/`vw`, `in_e`/`ve`).

## 3. Cardinal 1-Cycle Communication & Outputs
- `send_n(e);`, `send_s(e);`, `send_w(e);`, `send_e(e);`: latches integer `e` onto that
  cardinal output wire during tick `t`. Calling `send_<dir>` **more than once in the same
  direction on the same tile in the same tick** raises `PotetoSystolicConflictError`.
- **Exact Direction Pairing (1-Cycle Latency)**:
  - Tile `(r, c)` calls `send_e(v)` on tick `t` -> arrives at `(r, c + 1)` as `in_w = v, vw = 1`
    on tick `t + 1` (or if `is_e`, exits the chip's East boundary output `out_e` as `(t, r, v)`).
  - Tile `(r, c)` calls `send_w(v)` on tick `t` -> arrives at `(r, c - 1)` as `in_e = v, ve = 1`
    on tick `t + 1` (or if `is_w`, exits `out_w` as `(t, r, v)`).
  - Tile `(r, c)` calls `send_s(v)` on tick `t` -> arrives at `(r + 1, c)` as `in_n = v, vn = 1`
    on tick `t + 1` (or if `is_s`, exits `out_s` as `(t, c, v)`).
  - Tile `(r, c)` calls `send_n(v)` on tick `t` -> arrives at `(r - 1, c)` as `in_s = v, vs = 1`
    on tick `t + 1` (or if `is_n`, exits `out_n` as `(t, c, v)`).
  - Counter-propagating sends (e.g. `(r, c)` calls `send_e` while `(r, c + 1)` calls `send_w` on
    the same tick) travel on separate wires and cross cleanly without clobbering.
- `emit(e);`: records tile-level output event `(t, r, c, e)` (unless forbidden by task).

## 4. Statements & Expressions (All Values Are Unbounded Integers; `0` = False, Nonzero = True)
- Statements: `let x = e;`, `x = e;`, `if (e) { ... } [else if (e) { ... }] [else { ... }]`,
  `send_n/s/w/e(e);`, `emit(e);`.
- Operators (lowest -> highest precedence): `||`, `&&` (short-circuiting, returning `1`/`0`),
  `== !=`, `< <= > >=` (returning `1`/`0`), `+ -`, `* / %` (`/` Python floor div, `%` Python
  mod; zero divisor raises `PotetoSystolicZeroDivError`), unary `- + !`.
- Built-in pure functions: `min(a, b)`, `max(a, b)`, `abs(a)`.

## 5. Worked Mini-Examples
```
// Example 1: 1x3 shift-register delay pipeline adding +1 per hop (1 tick/hop).
// in_w = [(0, 0, 10), (1, 0, 20)] for 5 ticks -> out_e = [(2, 0, 13), (3, 0, 23)].
tile solve {
    tick {
        if (vw) { send_e(in_w + 1); }
    }
}

// Example 2: 1x4 homogeneous row sum (no external inputs; init_vals=[[3, 5, 2, 7]], 6 ticks).
// Tile (0,0) launches at t=0; partial sum flows East; (0,3) emits 17 at t=3 -> [(3, 0, 3, 17)].
tile solve {
    reg started = 0;
    tick {
        if (!started) {
            started = 1;
            if (is_w) {
                if (is_e) { emit(init_val); } else { send_e(init_val); }
            }
        }
        if (vw) {
            let s = in_w + init_val;
            if (is_e) { emit(s); } else { send_e(s); }
        }
    }
}
```
"""

LANGUAGE_SPEC = POTETOSYSTOLIC_SPEC


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SynthTask:
    """Single PotetoSystolic parameterized synthesis task (2 public + 5 hidden = 7 tests)."""

    id: str
    title: str
    max_regs: int
    allow_emit: bool
    extractor: str
    description: str
    public_tests: tuple[tuple[ps.MeshSpec, Any], ...]
    hidden_tests: tuple[tuple[ps.MeshSpec, Any], ...]
    public_summaries: tuple[str, ...]

    @property
    def all_tests(self) -> tuple[tuple[ps.MeshSpec, Any], ...]:
        return self.public_tests + self.hidden_tests


@dataclass(frozen=True)
class TraceTask:
    """Single PotetoSystolic 2D mesh wavefront forward-tracing task."""

    id: str
    title: str
    description: str
    code: str
    mesh: ps.MeshSpec
    extractor: str
    output_question: str
    expected_output: Any
    mechanisms: tuple[str, ...]
    traps: str


# ---------------------------------------------------------------------------
# Pure-Python Independent Oracles (Used to Construct & Verify All 42 Tests)
# ---------------------------------------------------------------------------


def _oracle_fir(weights: Sequence[int], xs: Sequence[int]) -> list[int]:
    k = len(weights)
    out: list[int] = []
    for t in range(len(xs)):
        s = 0
        for j in range(k):
            if t - j >= 0:
                s += weights[j] * xs[t - j]
        out.append(s)
    return out


def _make_fir_test(weights: list[int], xs: list[int]) -> tuple[ps.MeshSpec, list[int]]:
    k = len(weights)
    mesh = ps.MeshSpec(
        rows=2,
        cols=k,
        ticks=len(xs) + k + 2,
        init_vals=(tuple(0 for _ in range(k)), tuple(weights)),
        in_w=tuple((t, 0, x) for t, x in enumerate(xs)),
    )
    return mesh, _oracle_fir(weights, xs)


def _make_sort_test(xs: list[int]) -> tuple[ps.MeshSpec, list[int]]:
    n = len(xs)
    mesh = ps.MeshSpec(
        rows=1,
        cols=n,
        ticks=3 * n + 2,
        in_w=tuple((t, 0, x) for t, x in enumerate(xs)),
    )
    return mesh, sorted(xs)


def _make_allreduce_test(grid: list[list[int]]) -> tuple[ps.MeshSpec, list[list[int]]]:
    rows = len(grid)
    cols = len(grid[0])
    total = sum(sum(row) for row in grid)
    mesh = ps.MeshSpec(
        rows=rows,
        cols=cols,
        ticks=2 * (rows + cols) + 4,
        init_vals=tuple(tuple(row) for row in grid),
    )
    expected = [[total for _ in range(cols)] for _ in range(rows)]
    return mesh, expected


def _oracle_matmul_drain(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    n = len(a)
    c_mat = [
        [sum(a[r][k] * b[k][c] for k in range(n)) for c in range(n)]
        for r in range(n)
    ]
    return [[c_mat[r][c] for r in range(n - 1, -1, -1)] for c in range(n)]


def _make_matmul_test(a: list[list[int]], b: list[list[int]]) -> tuple[ps.MeshSpec, list[list[int]]]:
    n = len(a)
    in_w = tuple((r + k, r, a[r][k]) for r in range(n) for k in range(n))
    in_n = tuple((k + c, c, b[k][c]) for k in range(n) for c in range(n))
    mesh = ps.MeshSpec(
        rows=n,
        cols=n,
        ticks=4 * n + 2,
        in_w=in_w,
        in_n=in_n,
    )
    return mesh, _oracle_matmul_drain(a, b)


def _oracle_lcs(s: str, t: str) -> int:
    m, n = len(s), len(t)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for r in range(m):
        for c in range(n):
            if s[r] == t[c]:
                dp[r + 1][c + 1] = dp[r][c] + 1
            else:
                dp[r + 1][c + 1] = max(dp[r][c + 1], dp[r + 1][c])
    return dp[m][n]


def _make_lcs_test(s: str, t: str) -> tuple[ps.MeshSpec, int]:
    m, n = len(s), len(t)
    match_grid = tuple(
        tuple(1 if s[r] == t[c] else 0 for c in range(n))
        for r in range(m)
    )
    mesh = ps.MeshSpec(
        rows=m,
        cols=n,
        ticks=2 * (m + n) + 2,
        init_vals=match_grid,
    )
    return mesh, _oracle_lcs(s, t)


def _oracle_maze_bfs(grid: list[list[int]]) -> list[int]:
    rows, cols = len(grid), len(grid[0])
    start = None
    goal = None
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 2:
                start = (r, c)
            elif grid[r][c] == 3:
                goal = (r, c)
    assert start is not None and goal is not None
    q: deque[tuple[int, int, int]] = deque([(start[0], start[1], 0)])
    seen = {start}
    while q:
        r, c, d = q.popleft()
        if (r, c) == goal:
            return [d]
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in seen and grid[nr][nc] != 1:
                seen.add((nr, nc))
                q.append((nr, nc, d + 1))
    return []


def _make_maze_test(grid: list[list[int]]) -> tuple[ps.MeshSpec, list[int]]:
    rows, cols = len(grid), len(grid[0])
    mesh = ps.MeshSpec(
        rows=rows,
        cols=cols,
        ticks=rows * cols + 4,
        init_vals=tuple(tuple(row) for row in grid),
    )
    return mesh, _oracle_maze_bfs(grid)


# ---------------------------------------------------------------------------
# 6 Parameterized Spatial Synthesis Tasks (`sy01`..`sy06` — 42 Tests Total)
# ---------------------------------------------------------------------------


SYNTH_TASKS: list[SynthTask] = [
    SynthTask(
        id="sy01_1d_systolic_fir",
        title="Kung-Leiserson W2 Systolic FIR Convolution Pipeline",
        max_regs=2,
        allow_emit=True,
        extractor="out_e_row1_values",
        description=(
            "Implement a full-throughput **Kung-Leiserson W2 systolic FIR filter** on a "
            "parameterized `2 x K` mesh (`K` in `{2, 3, 4, 5}` — your homogeneous `tile solve` "
            "must work for ANY `K >= 2`) using at most **`max_regs = 2`** registers.\n"
            "- **Mesh layout**:\n"
            "  - Row `0` (`is_n == 1`) is the `x` input pipeline rail (`init_val = 0`). The host "
            "streams `L` signed integer samples `x[0], x[1], ..., x[L - 1]` into the West port "
            "of tile `(0, 0)` on consecutive ticks `t = 0, 1, ..., L - 1` (NO broadcast!).\n"
            "  - Row `1` (`is_s == 1`) is the MAC / partial-sum rail: tile `(1, k)` holds filter "
            "weight `init_val = w_k` (`k = 0 .. K - 1`).\n"
            "- **Required output**: Produce the EXACT length-`L` causal streaming FIR convolution\n"
            "  `y[t] = sum_{k=0}^{K-1} w_k * x[t - k]` (with `x[i] = 0` for `i < 0`, for "
            "`t = 0 .. L - 1`)\n"
            "  emerging in order from the **East boundary output (`send_e`) of row `1`** "
            "(tile `(1, K - 1)`) within `L + K + 2` ticks, with NO extra trailing outputs on "
            "row `1`'s East boundary.\n"
            "- **Hardware insight**: Partial sums `y` advance East along row `1` at 1 tile/tick. "
            "If `x` also advances East along row `0` at 1 tile/tick, `x` and `y` move at the same "
            "velocity and never slide past each other — `x` must be delayed by **2 ticks per column** "
            "along row `0` while feeding `x` South into row `1`!"
        ),
        public_tests=(
            _make_fir_test([2, 5], [1, 3, 2, 4]),
            _make_fir_test([2, 3, 5], [1, 4, 2, 0, -3]),
        ),
        hidden_tests=(
            _make_fir_test([-3, 4], [0, 5, -2, 1, 0, 3]),
            _make_fir_test([1, -2, 3], [4, 0, -1, 5, 2, -3, 1]),
            _make_fir_test([3, 1, -4, 2], [2, 5, -1, 3, 0, 4, -2]),
            _make_fir_test([1, 2, 3, 4, 5], [1, 0, 0, 0, 0, 2, -1]),
            _make_fir_test([-2, 0, 5, -1, 3], [3, -4, 2, 1, 0, -5, 6, 2]),
        ),
        public_summaries=(
            "2x2 mesh, weights `w=[2, 5]`, input `x=[1, 3, 2, 4]` on ticks `0..3` -> row-1 East output `[2, 11, 19, 18]`",
            "2x3 mesh, weights `w=[2, 3, 5]`, input `x=[1, 4, 2, 0, -3]` on ticks `0..4` -> row-1 East output `[2, 11, 21, 26, 4]`",
        ),
    ),
    SynthTask(
        id="sy02_1d_systolic_insertion_sort",
        title="1D Systolic Streaming Insertion Sort",
        max_regs=3,
        allow_emit=True,
        extractor="out_e_values",
        description=(
            "Implement a **1D systolic streaming insertion sorter** on a parameterized `1 x N` "
            "mesh (`N` in `{3, 4, 5, 6, 8}`) using at most **`max_regs = 3`** registers.\n"
            "- **Input**: `N` unsorted positive integers (`>= 1`, duplicates allowed) enter the "
            "West port of tile `(0, 0)` on consecutive ticks `t = 0, 1, ..., N - 1`. Afterwards "
            "no further external inputs arrive (`vw == 0`). All `init_val` are `0`.\n"
            "- **Required output**: Drain the **exact ascending sorted sequence** of length `N` "
            "(smallest to largest) out of the **East boundary (`send_e`) of tile `(0, N - 1)`** "
            "within `3 * N + 2` ticks, with NO extra outputs."
        ),
        public_tests=(
            _make_sort_test([30, 10, 20]),
            _make_sort_test([40, 15, 30, 25]),
        ),
        hidden_tests=(
            _make_sort_test([1, 2, 3, 4]),
            _make_sort_test([9, 7, 5, 3, 1]),
            _make_sort_test([5, 5, 5, 5, 5]),
            _make_sort_test([42, 7, 19, 7, 100, 19]),
            _make_sort_test([50, 12, 88, 3, 45, 99, 12, 1]),
        ),
        public_summaries=(
            "1x3 mesh, `x=[30, 10, 20]` (11 ticks) -> East output `[10, 20, 30]`",
            "1x4 mesh, `x=[40, 15, 30, 25]` (14 ticks) -> East output `[15, 25, 30, 40]`",
        ),
    ),
    SynthTask(
        id="sy03_2d_homogeneous_allreduce",
        title="2D Homogeneous Mesh All-Reduce Sum",
        max_regs=4,
        allow_emit=True,
        extractor="emit_grid_once",
        description=(
            "Implement a **2D homogeneous All-Reduce (global sum + broadcast)** on an arbitrary "
            "parameterized `R x C` mesh (`R, C >= 2`, tested across `(2,2), (2,3), (3,3), (3,4), "
            "(4,4), (4,2), (2,5)`) using at most **`max_regs = 4`** registers.\n"
            "- **Input**: No external boundary streams are injected. Every tile `(r, c)` begins "
            "with a signed integer payload `init_val` (may be positive, zero, or negative).\n"
            "- **Required output**: Within `2 * (R + C) + 4` ticks, **EVERY SINGLE TILE `(r, c)`** "
            "in the `R x C` mesh must call `emit(total_sum)` **EXACTLY ONCE**, where `total_sum` "
            "is the exact sum of all `R * C` tiles' `init_val` values. No tile may emit zero times "
            "or more than once."
        ),
        public_tests=(
            _make_allreduce_test([[1, 2], [3, 4]]),
            _make_allreduce_test([[5, -2, 4], [1, 0, -3]]),
        ),
        hidden_tests=(
            _make_allreduce_test([[1, -2, 3], [4, 5, -6], [7, 8, 9]]),
            _make_allreduce_test([[10, -5, 2, 3], [0, 8, -1, 4], [-7, 6, -3, 1]]),
            _make_allreduce_test(
                [[1, 2, 3, 4], [-4, -3, -2, -1], [5, 0, -5, 2], [3, -1, 4, -8]]
            ),
            _make_allreduce_test([[-10, 25], [13, -8], [0, -7], [4, 9]]),
            _make_allreduce_test([[7, -3, 11, 2, -9], [4, 8, -6, 1, 5]]),
        ),
        public_summaries=(
            "2x2 mesh `init_vals=[[1, 2], [3, 4]]` (12 ticks) -> every tile emits `10` exactly once",
            "2x3 mesh `init_vals=[[5, -2, 4], [1, 0, -3]]` (14 ticks) -> every tile emits `5` exactly once",
        ),
    ),
    SynthTask(
        id="sy04_2d_systolic_matmul_drain",
        title="Output-Stationary 2D Systolic Matmul with In-Band South-Edge Drain",
        max_regs=3,
        allow_emit=False,
        extractor="out_s_by_col",
        description=(
            "Implement an **output-stationary 2D systolic matrix multiplier with in-band "
            "South-edge result draining** (Google TPU v1 protocol) on a parameterized `N x N` mesh "
            "(`N` in `{2, 3, 4}`) using at most **`max_regs = 3`** registers and **ZERO `emit(...)` "
            "calls** (`emit` is statically forbidden!).\n"
            "- **Diagonally skewed inputs** for `N x N` integer matrices `A` and `B`:\n"
            "  - `A[r][k]` enters the West port of tile `(r, 0)` at tick `t = r + k` (`k = 0..N-1`).\n"
            "  - `B[k][c]` enters the North port of tile `(0, c)` at tick `t = k + c` (`k = 0..N-1`).\n"
            "  - Thus `A[r][k]` and `B[k][c]` arrive simultaneously at tile `(r, c)` on ticks "
            "`r + c + k` (`k = 0..N-1`) if forwarded East/South at 1 hop/tick.\n"
            "- **Required output**: All `N^2` results `C[r][c] = sum_{k=0}^{N-1} A[r][k] * B[k][c]` "
            "must be drained strictly through the **South boundary (`send_s` of row `N - 1`)** "
            "within `4 * N + 2` ticks! Specifically, for every column `c` in `0..N-1`, the South "
            "boundary stream collected from tile `(N - 1, c)` must equal the exact `N`-element "
            "bottom-to-top column list `[C[N - 1][c], C[N - 2][c], ..., C[0][c]]` — with **NO** "
            "`B` matrix entries leaking off the South edge and **NO** collisions between active "
            "`B` forwarding and `C` draining!"
        ),
        public_tests=(
            _make_matmul_test([[1, 2], [3, 4]], [[5, 6], [7, 8]]),
            _make_matmul_test(
                [[1, 2, 3], [4, -1, 2], [0, 5, -2]],
                [[2, -1, 0], [3, 4, 1], [-2, 1, 5]],
            ),
        ),
        hidden_tests=(
            _make_matmul_test([[0, -3], [5, 0]], [[0, 0], [0, 0]]),
            _make_matmul_test(
                [[2, 0, -1], [1, 3, 2], [-2, 1, 4]],
                [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            ),
            _make_matmul_test(
                [[-2, 4, -1], [3, -5, 2], [6, 1, -3]],
                [[3, -2, 5], [-1, 4, 0], [2, -3, 1]],
            ),
            _make_matmul_test(
                [[1, 2, -1, 0], [0, 3, 2, -1], [2, -1, 0, 4], [-1, 0, 3, 2]],
                [[2, 0, 1, -1], [1, 3, -2, 2], [0, -1, 4, 1], [3, 2, 0, -2]],
            ),
            _make_matmul_test(
                [[5, -2, 3, 1], [-4, 0, 2, -3], [1, 6, -1, 2], [0, -3, 4, 5]],
                [[-1, 2, 0, 3], [4, -3, 1, 0], [2, 1, -2, 4], [-3, 0, 5, -1]],
            ),
        ),
        public_summaries=(
            "2x2 mesh `A=[[1,2],[3,4]]`, `B=[[5,6],[7,8]]` (`C=[[19,22],[43,50]]`) -> South streams by col: `[[43, 19], [50, 22]]`",
            "3x3 mesh `A=[[1,2,3],[4,-1,2],[0,5,-2]]`, `B=[[2,-1,0],[3,4,1],[-2,1,5]]` -> South streams by col: `[[19, 1, 2], [18, -6, 10], [-5, 9, 17]]`",
        ),
    ),
    SynthTask(
        id="sy05_2d_systolic_lcs_cardinal",
        title="2D Cardinal-Only Systolic Longest Common Subsequence (LCS)",
        max_regs=4,
        allow_emit=True,
        extractor="corner_se_emit_once",
        description=(
            "Implement **2D Systolic Longest Common Subsequence (LCS)** on a parameterized "
            "`M x N` mesh (`(2,2), (3,3), (3,4), (4,4), (5,4)`) using **ONLY cardinal N/S/E/W "
            "links (NO diagonal NW wire exists!)** and at most **`max_regs = 4`** registers.\n"
            "- **Input**: No external boundary streams are injected. Tile `(r, c)` has "
            "`init_val = 1` if character `s[r] == t[c]`, else `0`.\n"
            "- **DP recurrence** (with out-of-grid `dp[-1][*] = dp[*][-1] = 0`):\n"
            "  - If `init_val == 1`: `dp[r][c] = dp[r - 1][c - 1] + 1`\n"
            "  - If `init_val == 0`: `dp[r][c] = max(dp[r - 1][c], dp[r][c - 1])`\n"
            "- **Required output**: Within `2 * (M + N) + 2` ticks, ONLY the South-East corner "
            "tile (`is_s && is_e`, i.e. `(M - 1, N - 1)`) must call `emit(dp[M - 1][N - 1])` "
            "**EXACTLY ONCE**, and NO other tile may call `emit`.\n"
            "- **Hardware insight**: Because there is NO direct diagonal wire from `(r - 1, c - 1)` "
            "to `(r, c)`, tiles must pipeline/relay `dp[r - 1][c - 1]` over cardinal links without "
            "send conflicts so every tile receives `{dp[r-1][c], dp[r][c-1], dp[r-1][c-1]}`!"
        ),
        public_tests=(
            _make_lcs_test("AA", "AB"),
            _make_lcs_test("ABA", "AAB"),
        ),
        hidden_tests=(
            _make_lcs_test("ABC", "DEFG"),
            _make_lcs_test("BAA", "AABA"),
            _make_lcs_test("ABCB", "BDCB"),
            _make_lcs_test("AAAA", "AAAA"),
            _make_lcs_test("ABCBX", "BDCB"),
        ),
        public_summaries=(
            '2x2 mesh (`s="AA"`, `t="AB"`, `init_vals=[[1, 0], [1, 0]]`) -> SE corner emits `1`',
            '3x3 mesh (`s="ABA"`, `t="AAB"`, `init_vals=[[1, 1, 0], [0, 0, 1], [1, 1, 0]]`) -> SE corner emits `2`',
        ),
    ),
    SynthTask(
        id="sy06_2d_maze_bfs_wavefront",
        title="2D Synchronous Spatial Maze BFS Wavefront",
        max_regs=3,
        allow_emit=True,
        extractor="goal_emit_once_or_empty",
        description=(
            "Implement a **synchronous 2D spatial BFS shortest-path wavefront** on an arbitrary "
            "parameterized `R x C` grid (`(3,3), (3,4), (4,4), (4,5), (5,5)`) using at most "
            "**`max_regs = 3`** registers.\n"
            "- **Input**: No external boundary streams are injected. Every tile `(r, c)` has "
            "`init_val` encoding its cell type:\n"
            "  - `0` = open cell (traversable)\n"
            "  - `1` = wall (impassable; must NEVER forward packets or emit)\n"
            "  - `2` = unique start cell (distance `0`)\n"
            "  - `3` = unique goal cell (traversable)\n"
            "- **Required output**: Within `R * C + 4` ticks:\n"
            "  - If the goal cell is reachable from start via 4-neighbor (N/S/E/W) open steps, "
            "ONLY the goal tile (`init_val == 3`) must call `emit(shortest_dist)` **EXACTLY ONCE** "
            "(even if multiple shortest or longer paths arrive on the same or later ticks).\n"
            "  - If the goal cell is unreachable (blocked by walls), **NO tile** may call `emit`."
        ),
        public_tests=(
            _make_maze_test(
                [
                    [2, 1, 3],
                    [0, 1, 0],
                    [0, 0, 0],
                ]
            ),
            _make_maze_test(
                [
                    [0, 0, 0, 0],
                    [0, 2, 1, 3],
                    [0, 0, 0, 0],
                ]
            ),
        ),
        hidden_tests=(
            _make_maze_test(
                [
                    [2, 1, 0],
                    [0, 1, 0],
                    [0, 1, 3],
                ]
            ),
            _make_maze_test(
                [
                    [2, 0, 1, 0],
                    [1, 0, 1, 0],
                    [0, 0, 0, 0],
                    [0, 1, 1, 3],
                ]
            ),
            _make_maze_test(
                [
                    [0, 0, 0, 0],
                    [0, 2, 3, 0],
                    [0, 0, 0, 0],
                    [0, 0, 0, 0],
                ]
            ),
            _make_maze_test(
                [
                    [2, 0, 0, 0, 0],
                    [1, 1, 1, 1, 0],
                    [0, 0, 0, 0, 0],
                    [3, 1, 1, 1, 1],
                ]
            ),
            _make_maze_test(
                [
                    [2, 0, 0, 0, 0],
                    [1, 1, 1, 1, 0],
                    [0, 0, 3, 1, 0],
                    [0, 1, 1, 1, 0],
                    [0, 0, 0, 0, 0],
                ]
            ),
        ),
        public_summaries=(
            "3x3 maze `[[2, 1, 3], [0, 1, 0], [0, 0, 0]]` (13 ticks) -> goal emits `[6]`",
            "3x4 maze `[[0, 0, 0, 0], [0, 2, 1, 3], [0, 0, 0, 0]]` (16 ticks) -> goal emits `[4]`",
        ),
    ),
]


# ---------------------------------------------------------------------------
# 100% Verified Reference Solutions (`sy01`..`sy06`)
# ---------------------------------------------------------------------------


REFERENCE_SOLUTIONS: dict[str, str] = {
    "sy01_1d_systolic_fir": """\
// Kung-Leiserson W2 2xK Systolic FIR (2 regs: 2-tick x delay rail vs 1-tick y MAC rail)
tile solve {
    reg d = 0;
    reg dv = 0;
    tick {
        if (is_n) {
            if (dv && !is_e) {
                send_e(d);
            }
            if (vw) {
                send_s(in_w);
                d = in_w;
                dv = 1;
            } else {
                dv = 0;
            }
        } else {
            let prod = 0;
            if (vn) {
                prod = init_val * in_n;
            }
            if (is_w) {
                if (vn) {
                    send_e(prod);
                }
            } else {
                if (vw) {
                    send_e(in_w + prod);
                }
            }
        }
    }
}
""",
    "sy02_1d_systolic_insertion_sort": """\
// 1D Systolic Streaming Insertion Sort (1 reg: keep max, pass min East, flush on !vw)
tile solve {
    reg val = 0;
    tick {
        if (vw) {
            if (val == 0) {
                val = in_w;
            } else if (in_w > val) {
                send_e(val);
                val = in_w;
            } else {
                send_e(in_w);
            }
        } else if (val != 0) {
            send_e(val);
            val = 0;
        }
    }
}
""",
    "sy03_2d_homogeneous_allreduce": """\
// 2D Homogeneous All-Reduce (2 regs): W->E row sum, N->S East-edge col sum, S->N + E->W broadcast
tile solve {
    reg started = 0;
    reg rsum = 0;
    tick {
        if (!started) {
            started = 1;
            if (is_w) {
                if (is_e) {
                    rsum = init_val;
                    if (is_n) {
                        if (is_s) { emit(rsum); } else { send_s(rsum); }
                    }
                } else {
                    send_e(init_val);
                }
            }
        }
        if (vw) {
            let s = in_w + init_val;
            if (is_e) {
                rsum = s;
                if (is_n) {
                    if (is_s) {
                        emit(s);
                        if (!is_w) { send_w(s); }
                    } else {
                        send_s(s);
                    }
                }
            } else {
                send_e(s);
            }
        }
        if (vn) {
            let cs = in_n + rsum;
            if (is_s) {
                emit(cs);
                if (!is_n) { send_n(cs); }
                if (!is_w) { send_w(cs); }
            } else {
                send_s(cs);
            }
        }
        if (vs) {
            emit(in_s);
            if (!is_n) { send_n(in_s); }
            if (!is_w) { send_w(in_s); }
        }
        if (ve) {
            emit(in_e);
            if (!is_w) { send_w(in_e); }
        }
    }
}
""",
    "sy04_2d_systolic_matmul_drain": """\
// Output-Stationary 2D Systolic Matmul + In-Band South-Edge FIFO Drain (2 regs, zero emit)
tile solve {
    reg acc = 0;
    reg state = 0;
    tick {
        if (state == 0) {
            if (vn && vw) {
                acc = in_n * in_w;
                state = 1;
                if (!is_e) { send_e(in_w); }
                if (!is_s) { send_s(in_n); }
            }
        } else if (state == 1) {
            if (vn && vw) {
                acc = acc + in_n * in_w;
                if (!is_e) { send_e(in_w); }
                if (!is_s) { send_s(in_n); }
            } else {
                send_s(acc);
                if (vn) {
                    acc = in_n;
                } else {
                    state = 2;
                }
            }
        }
    }
}
""",
    "sy05_2d_systolic_lcs_cardinal": """\
// 2D Cardinal-Only Systolic LCS (3 regs): 2-tick wavefront relaying dp[r-1][c-1] via South wire
tile solve {
    reg phase = 0;
    reg n_val = 0;
    reg w_val = 0;
    tick {
        if (phase == 0) {
            if (is_n && is_w) {
                let dp = init_val;
                if (!is_e) { send_e(dp); }
                if (!is_s) { send_s(dp); }
                if (is_s && is_e) { emit(dp); }
                phase = 2;
            } else if ((is_n && vw) || (is_w && vn) || (vn && vw)) {
                n_val = in_n;
                w_val = in_w;
                phase = 1;
            }
        } else if (phase == 1) {
            let dp = max(n_val, w_val);
            if (init_val == 1) {
                dp = in_n + 1;
            }
            if (!is_e) { send_e(dp); }
            if (!is_s) { send_s(dp); }
            if (is_s && is_e) { emit(dp); }
            phase = 2;
        } else if (phase == 2) {
            if (!is_s) { send_s(w_val); }
            phase = 3;
        }
    }
}
""",
    "sy06_2d_maze_bfs_wavefront": """\
// 2D Synchronous Spatial Maze BFS Wavefront (1 reg: first arrival = exact shortest distance)
tile solve {
    reg visited = 0;
    tick {
        if (init_val != 1 && visited == 0) {
            if (init_val == 2) {
                visited = 1;
                if (!is_n) { send_n(1); }
                if (!is_s) { send_s(1); }
                if (!is_w) { send_w(1); }
                if (!is_e) { send_e(1); }
            } else if (vn || vs || vw || ve) {
                let d = 0;
                if (vn) {
                    d = in_n;
                } else if (vs) {
                    d = in_s;
                } else if (vw) {
                    d = in_w;
                } else {
                    d = in_e;
                }
                visited = 1;
                if (init_val == 3) {
                    emit(d);
                } else {
                    if (!is_n) { send_n(d + 1); }
                    if (!is_s) { send_s(d + 1); }
                    if (!is_w) { send_w(d + 1); }
                    if (!is_e) { send_e(d + 1); }
                }
            }
        }
    }
}
""",
}


# ---------------------------------------------------------------------------
# 6 Devilish 2D Mesh Wavefront Tracing Tasks (`syt01`..`syt06`)
# ---------------------------------------------------------------------------


TRACE_TASKS: list[TraceTask] = [
    TraceTask(
        id="syt01_bouncing_cross_wavefront",
        title="Counter-Orbiting Boundary-Bouncing Wavefronts with Parity Flip",
        description=(
            "Simulate the homogeneous tile program on a `2 x 3` mesh for `7` ticks (`t = 0..6`). "
            "Two pulses enter opposite corners on tick `0` (`in_w=(0,0,5)` and `in_e=(0,1,3)`), "
            "turning clockwise at East/West boundaries while each tile alternates `+delta`/`-delta` "
            "via `reg flip`."
        ),
        code="""\
tile solve {
    reg acc = 0;
    reg flip = 0;
    tick {
        let sum = in_n + in_s + in_w + in_e;
        if (vn || vs || vw || ve) {
            let delta = sum + init_val;
            if (flip) {
                acc = acc - delta;
            } else {
                acc = acc + delta;
            }
            flip = 1 - flip;
            if (vw) {
                if (is_e) { send_s(in_w + 1); } else { send_e(in_w + 1); }
            }
            if (ve) {
                if (is_w) { send_n(in_e + 2); } else { send_w(in_e + 2); }
            }
            if (vn) { send_w(in_n + init_val); }
            if (vs) { send_e(in_s + init_val); }
        }
    }
}""",
        mesh=ps.MeshSpec(
            rows=2,
            cols=3,
            ticks=7,
            init_vals=((1, 2, 3), (4, 1, 2)),
            in_w=((0, 0, 5),),
            in_e=((0, 1, 3),),
        ),
        extractor="final_reg:acc",
        output_question=(
            "Return the exact final `2 x 3` grid of register `acc` after tick `6` "
            "(end of the 7-tick run) as a JSON 2D array `[[acc_00, acc_01, acc_02], [acc_10, acc_11, acc_12]]`."
        ),
        expected_output=[[11, -4, -4], [-5, -5, 9]],
        mechanisms=("boundary_reflection", "counter_propagating_pulses", "parity_flip_reg"),
        traps=(
            "Both pulses cross through every tile at staggered cycles; `flip` inverts `acc` sign "
            "starting on the 2nd visit to each tile; East/West edge hits turn orthogonal via `send_s`/`send_n`."
        ),
    ),
    TraceTask(
        id="syt02_counter_collision_router",
        title="Counter-Propagating Collision Exchange with Southbound Feedback Ripple",
        description=(
            "Simulate the homogeneous tile program on a `3 x 3` mesh for `7` ticks (`t = 0..6`). "
            "Opposing West and East streams collide in column `1`, exchanging modified values and "
            "spawning Southbound ripples (`send_s`) whenever `in_w > in_e`, which accumulate in "
            "lower rows' `acc` registers and bias subsequent Eastbound packets."
        ),
        code="""\
tile solve {
    reg acc = 0;
    tick {
        if (vn) { acc = acc + in_n; }
        if (vw && ve) {
            let e_out = in_w + in_e + acc;
            let w_out = in_w - in_e;
            send_e(e_out);
            send_w(w_out);
            if (in_w > in_e && !is_s) {
                send_s(in_w - in_e + init_val);
            }
            acc = acc + init_val;
        } else {
            if (vw) { send_e(in_w + acc + init_val); }
            if (ve) { send_w(in_e + init_val); }
        }
    }
}""",
        mesh=ps.MeshSpec(
            rows=3,
            cols=3,
            ticks=7,
            init_vals=((1, 2, 1), (0, 3, 2), (2, 1, 0)),
            in_w=((0, 0, 6), (1, 1, 4), (2, 0, 3), (2, 2, 5), (3, 1, 2)),
            in_e=((0, 0, 2), (1, 1, 7), (2, 2, 3), (3, 1, 1)),
        ),
        extractor="out_e_timed",
        output_question=(
            "Return the exact JSON list of all East boundary output events `[[tick, row, val], ...]` "
            "sent off the East edge (`c == 2`) during ticks `0..6`, ordered by `(tick, row)`."
        ),
        expected_output=[[2, 0, 11], [3, 1, 20], [4, 0, 12], [4, 2, 30], [5, 1, 28]],
        mechanisms=("simultaneous_ew_collision", "southbound_ripple_feedback", "sequential_acc_update"),
        traps=(
            "`if (vn) { acc = acc + in_n; }` runs BEFORE `vw && ve` on the same tick, so a "
            "Southbound ripple arriving simultaneously with a collision immediately shifts `e_out`!"
        ),
    ),
    TraceTask(
        id="syt03_clockwise_ring_core_pump",
        title="Clockwise Perimeter Orbit with Center-Core Broadcast Pump",
        description=(
            "Simulate the homogeneous tile program on a `3 x 3` mesh for `8` ticks (`t = 0..7`) "
            "with NO external inputs. Tile `(0, 0)` launches a clockwise perimeter token at `t = 0`; "
            "top-middle (`(0, 1)` on even `v`) and right-middle (`(1, 2)`) inject `v / 2` inward "
            "into the center tile `(1, 1)`, which bursts `v / 2` outward in all 4 cardinal directions."
        ),
        code="""\
tile solve {
    reg acc = 0;
    reg started = 0;
    tick {
        let tot = in_n + in_s + in_w + in_e;
        if (!started) {
            started = 1;
            if (is_n && is_w) {
                acc = init_val;
                send_e(init_val);
            }
        } else if (vn || vs || vw || ve) {
            let v = tot + init_val;
            acc = acc + v;
            if (!is_n && !is_s && !is_w && !is_e) {
                send_n(v / 2); send_s(v / 2);
                send_w(v / 2); send_e(v / 2);
            } else if (is_n && !is_e) {
                send_e(v);
                if (!is_w && (v % 2 == 0)) { send_s(v / 2); }
            } else if (is_e && !is_s) {
                send_s(v);
                if (!is_n) { send_w(v / 2); }
            } else if (is_s && !is_w) { send_w(v); }
            else if (is_w && !is_n) { send_n(v); }
        }
    }
}""",
        mesh=ps.MeshSpec(
            rows=3,
            cols=3,
            ticks=8,
            init_vals=((2, 3, 1), (4, 5, 2), (1, 3, 2)),
        ),
        extractor="final_reg:acc",
        output_question=(
            "Return the exact final `3 x 3` grid of register `acc` after tick `7` "
            "(end of the 8-tick run) as a JSON 2D array `[[...], [...], [...]]`."
        ),
        expected_output=[[12, 29, 14], [34, 17, 28], [18, 32, 18]],
        mechanisms=("perimeter_ring_routing", "center_core_4way_burst", "superposed_multi_port_sum"),
        traps=(
            "Center tile `(1, 1)` receives inward pulses from `(0, 1)` and `(1, 2)` and bursts "
            "back to all 4 cardinal mid-edge tiles, where ring packets and core bursts superpose in `tot`!"
        ),
    ),
    TraceTask(
        id="syt04_skewed_north_west_gate",
        title="Skewed North/West Dual-Port Gate with Sequential `prev` Memory",
        description=(
            "Simulate the homogeneous tile program on a `2 x 3` mesh for `7` ticks (`t = 0..6`). "
            "Skewed external inputs arrive on both North and West boundaries; each tile maintains "
            "`reg prev = 1;` and branches differently on `(vn && vw)`, `vn`-only, and `vw`-only, "
            "turning East-edge `vw`-only packets downward into `send_s`."
        ),
        code="""\
tile solve {
    reg prev = 1;
    tick {
        if (vn && vw) {
            let s_val = in_n + in_w - prev;
            let e_val = max(in_n, in_w) + init_val;
            prev = in_n;
            send_s(s_val);
            if (!is_e) { send_e(e_val); }
        } else if (vn) {
            let s_val = in_n + prev;
            prev = in_n / 2;
            send_s(s_val);
        } else if (vw) {
            let e_val = in_w - prev + init_val;
            prev = in_w;
            if (!is_e) {
                send_e(e_val);
            } else {
                send_s(e_val);
            }
        }
    }
}""",
        mesh=ps.MeshSpec(
            rows=2,
            cols=3,
            ticks=7,
            init_vals=((1, 2, 0), (3, 1, 2)),
            in_n=((0, 0, 4), (1, 1, 6), (2, 0, 5), (2, 2, 3)),
            in_w=((0, 0, 2), (1, 1, 3), (3, 0, 7)),
        ),
        extractor="out_s_timed",
        output_question=(
            "Return the exact JSON list of all South boundary output events `[[tick, col, val], ...]` "
            "sent off the South edge (`r == 1`) during ticks `0..6`, ordered by `(tick, col)`."
        ),
        expected_output=[[1, 0, 7], [2, 1, 17], [3, 0, 14], [3, 2, 20], [6, 2, 9]],
        mechanisms=("dual_port_synchronization", "stateful_prev_update", "east_edge_south_turn"),
        traps=(
            "`prev` starts at `1` (not `0`!), updates differently in each branch (`in_n`, `in_n / 2`, "
            "`in_w`), and on the East edge (`is_e`) a `vw`-only packet exits South (`send_s`)!"
        ),
    ),
    TraceTask(
        id="syt05_cellular_diffusion_mesh",
        title="2D Cellular Sandpile Diffusion Governed by Boundary Degree",
        description=(
            "Simulate the homogeneous tile program on a `3 x 4` mesh for `6` ticks (`t = 0..5`) "
            "with NO external inputs. At `t = 0` each tile loads `energy = init_val`; on every tick "
            "each tile absorbs incoming packets and, if `energy >= 4`, sheds `share = energy / 4` "
            "(floor division) to every existing cardinal neighbor, deducting `share` per neighbor."
        ),
        code="""\
tile solve {
    reg energy = 0;
    reg booted = 0;
    tick {
        if (!booted) {
            booted = 1;
            energy = init_val;
        }
        energy = energy + in_n + in_s + in_w + in_e;
        if (energy >= 4) {
            let share = energy / 4;
            if (!is_n) { send_n(share); energy = energy - share; }
            if (!is_s) { send_s(share); energy = energy - share; }
            if (!is_w) { send_w(share); energy = energy - share; }
            if (!is_e) { send_e(share); energy = energy - share; }
        }
    }
}""",
        mesh=ps.MeshSpec(
            rows=3,
            cols=4,
            ticks=6,
            init_vals=(
                (12, 0, 4, 8),
                (0, 16, 0, 4),
                (8, 0, 12, 0),
            ),
        ),
        extractor="final_reg:energy",
        output_question=(
            "Return the exact final `3 x 4` grid of register `energy` after tick `5` "
            "(end of the 6-tick run) as a JSON 2D array `[[...], [...], [...]]`."
        ),
        expected_output=[[4, 3, 1, 3], [4, 3, 3, 2], [4, 2, 3, 2]],
        mechanisms=("boundary_degree_retention", "synchronous_4way_diffusion", "floor_div_threshold"),
        traps=(
            "Corners have degree 2 (retain `energy - 2*share`!), edge tiles degree 3 (retain "
            "`energy - 3*share`), interior tiles degree 4 (retain `energy % 4`). Packets sent on "
            "tick `t` arrive on `t + 1`, conserving total mesh energy (in-flight + stored) = 64!"
        ),
    ),
    TraceTask(
        id="syt06_grand_bireflecting_interference",
        title="Grand 4-Way Interference Mesh with Collision Mode-Flip & Axis-Gated Reflection",
        description=(
            "Simulate the homogeneous tile program on a `3 x 3` mesh for `8` ticks (`t = 0..7`). "
            "Five external packets enter from all four edges on ticks `0` and `1`. Whenever 2 or "
            "more packets arrive simultaneously at a tile (`cnt >= 2`), `mode` flips (`0 <-> 1`), "
            "switching both `acc` update polarity (`+min(raw, 10) + init_val` vs `-max(raw / 2, 1)`) "
            "and which boundary axes reflect packets back into the mesh."
        ),
        code="""\
tile solve {
    reg acc = 0;
    reg mode = 0;
    tick {
        let cnt = vn + vs + vw + ve;
        if (cnt > 0) {
            let raw = in_n + in_s + in_w + in_e;
            if (cnt >= 2) { mode = 1 - mode; }
            if (mode == 0) {
                acc = acc + min(raw, 10) + init_val;
            } else {
                acc = acc - max(raw / 2, 1);
            }
            if (vw && !is_e) { send_e(in_w + 1); }
            else if (ve && is_w && mode == 0) { send_e(in_e); }
            if (ve && !is_w) { send_w(in_e + 1); }
            else if (vw && is_e && mode == 0) { send_w(in_w); }
            if (vn && !is_s) { send_s(in_n + 1); }
            else if (vs && is_n && mode == 1) { send_s(in_s); }
            if (vs && !is_n) { send_n(in_s + 1); }
            else if (vn && is_s && mode == 1) { send_n(in_n); }
        }
    }
}""",
        mesh=ps.MeshSpec(
            rows=3,
            cols=3,
            ticks=8,
            init_vals=((2, 1, 3), (1, 4, 1), (3, 2, 1)),
            in_w=((0, 0, 3), (0, 2, 2)),
            in_e=((0, 1, 4),),
            in_n=((0, 1, 2),),
            in_s=((1, 2, 3),),
        ),
        extractor="final_reg:acc",
        output_question=(
            "Return the exact final `3 x 3` grid of register `acc` after tick `7` "
            "(end of the 8-tick run) as a JSON 2D array `[[...], [...], [...]]`."
        ),
        expected_output=[[13, 29, 26], [16, -14, 18], [13, 32, 16]],
        mechanisms=("four_way_interference", "collision_mode_toggle", "axis_gated_reflection", "min_max_clamping"),
        traps=(
            "`mode` toggles BEFORE `acc` is updated and BEFORE reflection guards execute; "
            "`mode == 0` reflects East/West edges while `mode == 1` reflects North/South edges; "
            "center tile `(1, 1)` flips into `mode == 1` on a 3-way collision and goes deeply negative!"
        ),
    ),
]


# ---------------------------------------------------------------------------
# Lookup, Prompt Builders, Evaluator & Self-Verification
# ---------------------------------------------------------------------------


def get_synth_task(task_id: str) -> SynthTask:
    """Return a SynthTask by its unique ID."""
    for task in SYNTH_TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown PotetoSystolic synthesis task id: {task_id!r}")


def get_trace_task(task_id: str) -> TraceTask:
    """Return a TraceTask by its unique ID."""
    for task in TRACE_TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown PotetoSystolic trace task id: {task_id!r}")


def _format_mesh_setup(mesh: ps.MeshSpec) -> str:
    lines = [f"- Grid dimensions: `{mesh.rows} x {mesh.cols}` (`R = {mesh.rows}, C = {mesh.cols}`), ticks: `{mesh.ticks}` (`t = 0..{mesh.ticks - 1}`)"]
    if mesh.init_vals is not None:
        lines.append(f"- `init_vals`: `{json.dumps([list(r) for r in mesh.init_vals])}`")
    else:
        lines.append("- `init_vals`: all `0`")
    for label, edge in (
        ("`in_w` `(tick, row, val)`", mesh.in_w),
        ("`in_e` `(tick, row, val)`", mesh.in_e),
        ("`in_n` `(tick, col, val)`", mesh.in_n),
        ("`in_s` `(tick, col, val)`", mesh.in_s),
    ):
        if edge:
            lines.append(f"- External {label}: `{json.dumps([list(x) for x in edge])}`")
    if not (mesh.in_w or mesh.in_e or mesh.in_n or mesh.in_s):
        lines.append("- External boundary inputs: none")
    return "\n".join(lines)


def build_synth_prompt(task: SynthTask) -> str:
    """Build a self-contained synthesis prompt including the 1-page spec and public examples."""
    examples = "\n".join(
        f"- Example {idx}: {summary}"
        for idx, summary in enumerate(task.public_summaries, start=1)
    )
    emit_rule = "allowed" if task.allow_emit else "FORBIDDEN (must use zero `emit(...)` calls)"
    return (
        f"{POTETOSYSTOLIC_SPEC}\n\n"
        f"## Synthesis Task: {task.title} (`{task.id}`)\n\n"
        f"- Required tile name: `tile solve`\n"
        f"- Register budget: `max_regs = {task.max_regs}`\n"
        f"- `emit(...)` statements: {emit_rule}\n\n"
        f"{task.description}\n\n"
        f"### Public Examples\n{examples}\n\n"
        "Output ONLY valid PotetoSystolic source code defining `tile solve { ... }` "
        "inside a single fenced code block (```potetosystolic ... ```)."
    )


def build_trace_prompt(task: TraceTask) -> str:
    """Build a self-contained 2D mesh forward-tracing prompt including spec, setup, and program."""
    setup = _format_mesh_setup(task.mesh)
    return (
        f"{POTETOSYSTOLIC_SPEC}\n\n"
        f"## 2D Mesh Tracing Task: {task.title} (`{task.id}`)\n\n"
        f"{task.description}\n\n"
        f"### Simulation Setup\n{setup}\n\n"
        f"```potetosystolic\n{task.code}\n```\n\n"
        f"### Required Output\n{task.output_question}\n"
        "Output ONLY the exact final JSON array inside a single ```json fenced block."
    )


def evaluate_synth(
    task_id: str,
    source: str,
    include_hidden: bool = True,
    max_tile_ticks: int = 500_000,
) -> dict[str, Any]:
    """Evaluate a candidate PotetoSystolic source string against a synthesis task."""
    task = get_synth_task(task_id)
    tests = task.all_tests if include_hidden else task.public_tests
    return ps.evaluate_tests(
        source=source,
        tests=tests,
        extractor=task.extractor,
        tile_name="solve",
        max_regs=task.max_regs,
        allow_emit=task.allow_emit,
        max_tile_ticks=max_tile_ticks,
    )


def verify_all(max_tile_ticks: int = 500_000) -> dict[str, dict[str, Any]]:
    """Verify all 6 synthesis reference solutions (42 tests) and all 6 trace tasks."""
    report: dict[str, dict[str, Any]] = {}

    for task in SYNTH_TASKS:
        source = REFERENCE_SOLUTIONS[task.id]
        eval_res = evaluate_synth(
            task.id,
            source,
            include_hidden=True,
            max_tile_ticks=max_tile_ticks,
        )
        stats = ps.check_program(
            source,
            tile_name="solve",
            max_regs=task.max_regs,
            allow_emit=task.allow_emit,
        )
        report[task.id] = {
            "kind": "synthesis",
            "passed": bool(eval_res["passed"]),
            "num_passed": eval_res["num_passed"],
            "num_total": eval_res["num_total"],
            "num_regs": stats.num_regs,
            "max_regs": task.max_regs,
            "error_type": eval_res["error_type"],
            "error_message": eval_res["error_message"],
        }

    for task in TRACE_TASKS:
        sim_res = ps.simulate_mesh(
            task.code,
            task.mesh,
            tile_name="solve",
            max_tile_ticks=max_tile_ticks,
        )
        actual = ps.extract_result(sim_res, task.extractor, task.mesh)
        matched = ps.strict_equal(actual, task.expected_output)
        line_count = len(task.code.strip().splitlines())
        report[task.id] = {
            "kind": "trace",
            "passed": bool(
                matched
                and 15 <= line_count <= 28
                and 6 <= task.mesh.ticks <= 9
            ),
            "expected": task.expected_output,
            "actual": actual,
            "lines": line_count,
            "mesh": (task.mesh.rows, task.mesh.cols),
            "ticks": task.mesh.ticks,
        }

    return report


__all__ = [
    "LANGUAGE_NAME",
    "POTETOSYSTOLIC_SPEC",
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
    "verify_all",
]
