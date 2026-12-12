"""Study 03 Real Language #4 (`PotetoFlux`): Synchronous Multi-Clock Reactive Dataflow
Benchmark Suite (Lustre / SCADE / Signal inspired).

Exports:
  - `POTETOFLUX_SPEC`     : Concise 1-page language + static clock calculus specification
                            with 2 worked mini-examples (mutually-cyclic out-of-order counter
                            and dual-clock `when`/`merge`/`current` node).
  - `SYNTH_TASKS`         : 6 multi-clock reactive synthesis tasks (`fl01`..`fl06`), each with
                            2 public + 5 hidden = 7 tests (42 tests total), with static live
                            clock-depth enforcement (`require_clocks` / `require_nested_clocks`)
                            to prevent base-clock imperative `if`-bypass.
  - `TRACE_TASKS`         : 6 multi-clock forward tracing tasks (`flt01`..`flt06`), each a
                            self-contained 20–40 line program with out-of-order mutually cyclic
                            equations, nested sub-clocks, and clocked helper node calls over
                            8–10 ticks.
  - `REFERENCE_SOLUTIONS` : 100% verified PotetoFlux reference solutions for `fl01`..`fl06`.
  - `evaluate_synth(task_id, source, ...)`: Evaluate a candidate solution against a task.
  - `verify_all()`        : Verify all 6 reference solutions (42/42 tests) and all 6 traces.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from languages import potetoflux as pf

LANGUAGE_NAME = "PotetoFlux"


# ---------------------------------------------------------------------------
# 1-Page Language & Static Clock Calculus Specification
# ---------------------------------------------------------------------------

POTETOFLUX_SPEC: str = r"""# PotetoFlux Language Specification (v1.0)

PotetoFlux is a **synchronous multi-clock reactive dataflow language** inspired by Airbus
**Lustre / SCADE** and **Signal**. Every expression denotes an infinite synchronous stream
evaluated on a static **Clock Type**, and a node defines a system of **simultaneous,
arbitrarily ordered equations** checked statically BEFORE execution.

## 1. Syntax, Comments & Types
- Comments: `-- ...` to end of line.
- Strict base types: `int`, `bool` (`true`, `false`; strict: `true != 1`).
- Node definitions (helper nodes + entry node `solve`; no recursive node calls):
  ```
  node helper(a: int, b: bool) returns (out: int)
  var
      acc: int;          -- optional local type declarations; undeclared locals are inferred!
  let
      acc = (0 -> pre(acc)) + a;
      out = if b then acc else 0;
  tel
  ```
- Equations end with `;` and may appear in **ANY order** (topologically sorted by causality).
- Multi-output helper nodes are unpacked with tuple equations: `(q, r) = helper(x, y);`.
- Every stream variable has **at most one** defining equation; all `returns (...)` outputs
  must be defined and live on the node's master clock `base`.

## 2. Static Clock Calculus (`PotetoFluxClockError`)
Every stream carries a static clock:
- `base`: master clock ticking at every step `t = 0, 1, ..., T-1`.
- `ck on c`: sub-clock ticking ONLY when boolean stream variable `c` (on clock `ck`) is `true`.
- `ck on not c`: complementary sub-clock ticking ONLY when `c` (on `ck`) is `false`.
- Sub-clocks nest arbitrarily (e.g. `base on valid on high_v` and `base on valid on not high_v`).
- **Literals** (`0`, `-5`, `true`, `false`) are **clock-polymorphic** and adopt their context clock.
- **Strict same-clock rule**: Combining streams on different clocks in `+ - * / % == != < <= > >= and or`,
  `if cond then e1 else e2`, `e1 -> e2`, or helper node arguments raises `PotetoFluxClockError`!

## 3. Stream Expressions & Precedence (lowest -> highest)
1. `if cond then e1 else e2`: ALL THREE `cond`, `e1`, `e2` must share clock `ck` (parenthesize
   inside arithmetic, e.g., `x + (if c then 1 else 0)`).
2. `e1 -> e2` (`followed-by`, right-associative): outputs `e1` on the **first tick (`k = 0`) of
   clock `ck`**, and `e2` on all subsequent ticks (`k >= 1`) of clock `ck`. Both share `ck`.
3. `or`, then `and` (strict `bool`).
4. Comparisons `==`, `!=` (same base type), `<`, `<=`, `>`, `>=` (int -> bool); non-chained.
5. `+`, `-`, then `*`, `/` (floor int div: `-7 / 2 == -4`), `%` (Python modulo).
6. Unary `-`, `not`.
7. **Clock sampling** (postfix, left-associative):
   - `e when c` / `e when not c`: `e` and named `bool` stream variable `c` MUST share clock `ck`;
     produces a stream on **`ck on c`** / **`ck on not c`**. (Bind complex boolean conditions to
     a local variable first: `ok = x > 0; y = x when ok;`.)
8. Atoms & built-ins:
   - `pre(e)`: value of `e` on the **previous tick of `e`'s OWN clock `ck`** (NOT `t - 1` when
     `ck` is a sub-clock!). Undefined (`Nil`) on tick `k = 0` of `ck`; an unguarded `pre`
     raises **`PotetoFluxInitError`** statically. Guard it with `init -> ...` (e.g. `0 -> pre(x)`).
   - `merge(c, e_true, e_false)`: requires `c` on `ck`, `e_true` on **`ck on c`**, and `e_false`
     on **`ck on not c`**; produces a stream on **`ck`**.
   - `current(e, init_val)`: upsamples `e` on `ck on [not] c` back to parent clock `ck` by
     holding `e`'s last defined value, or `init_val` (on `ck`) before `e`'s first tick.
   - `helper(e1, ...)`: **clock-polymorphic**! All args must share clock `ck`. Instantiates an
     isolated stateful copy of `helper` ticking **strictly on clock `ck`**!
     (`helper(x) when c` ticks on `base` and samples; `helper(x when c)` ticks ONLY on `base on c`!)

## 4. Causality Checking (`PotetoFluxCausalityError`)
Instantaneous cycles (`a = b + 1; b = a + 1;`) are rejected statically. Mutually cyclic
equations broken by `pre(...)` (`a = 0 -> pre(b) + 1; b = a * 2;`) are valid in ANY line order!

## 5. Worked Mini-Examples
```
-- Example 1: Out-of-order mutually cyclic counter (inputs: step=[1, 2, 3, 4] -> out=[2, 6, 12, 20])
node solve(step: int) returns (out: int)
let
    out = x * 2;                -- uses x instantaneously (written BEFORE x!)
    x = step + (0 -> pre(x));   -- cycle broken by pre(x); t0:1, t1:3, t2:6, t3:10
tel

-- Example 2: Dual-clock when/merge + clocked helper + current
-- Inputs: x=[10, 5, 20, 7, 30], sel=[true, false, true, false, true] -> out=[10, 5, 30, 12, 60]
node accum(v: int) returns (s: int)
let
    s = (0 -> pre(s)) + v;      -- pre(s) advances ONLY on caller's activation clock!
tel

node solve(x: int, sel: bool) returns (out: int)
let
    a = accum(x when sel);      -- clock: base on sel      (ticks at t=0,2,4 -> 10, 30, 60)
    b = accum(x when not sel);  -- clock: base on not sel  (ticks at t=1,3   -> 5, 12)
    out = merge(sel, a, b);     -- clock: base             ([10, 5, 30, 12, 60])
tel
```
"""

LANGUAGE_SPEC = POTETOFLUX_SPEC


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SynthTask:
    """Single PotetoFlux synthesis benchmark task (2 public + 5 hidden = 7 tests)."""

    id: str
    title: str
    params: tuple[tuple[str, str], ...]
    returns: tuple[tuple[str, str], ...]
    require_clocks: bool
    require_nested_clocks: bool
    description: str
    public_tests: tuple[tuple[tuple[Any, ...], Any], ...]
    hidden_tests: tuple[tuple[tuple[Any, ...], Any], ...]

    @property
    def all_tests(self) -> tuple[tuple[tuple[Any, ...], Any], ...]:
        return self.public_tests + self.hidden_tests

    @property
    def signature(self) -> str:
        p_str = ", ".join(f"{n}: {t}" for n, t in self.params)
        r_str = ", ".join(f"{n}: {t}" for n, t in self.returns)
        return f"node solve({p_str}) returns ({r_str})"


@dataclass(frozen=True)
class TraceTask:
    """Single PotetoFlux forward mental execution / tracing benchmark task."""

    id: str
    title: str
    description: str
    code: str
    func_name: str
    input_streams: dict[str, tuple[Any, ...]]
    call_str: str
    expected_output: list[int]
    mechanisms: tuple[str, ...]
    traps: str


# ---------------------------------------------------------------------------
# 6 Multi-Clock Reactive Synthesis Tasks (fl01..fl06 — 42 tests total)
# ---------------------------------------------------------------------------


SYNTH_TASKS: list[SynthTask] = [
    SynthTask(
        id="fl01_rising_edge_watchdog",
        title="Resettable Rising-Edge Watchdog Counter",
        params=(("sig", "bool"), ("rst", "bool")),
        returns=(("cnt", "int"),),
        require_clocks=False,
        require_nested_clocks=False,
        description=(
            "Implement `node solve(sig: bool, rst: bool) returns (cnt: int)` counting rising edges "
            "of boolean stream `sig`, synchronously resettable by `rst`.\n"
            "- A rising edge occurs at tick `t = 0` iff `sig[0]` is `true`, and at tick `t > 0` "
            "iff `sig[t]` is `true` AND `sig[t - 1]` is `false` (regardless of whether `rst` was "
            "`true` at `t - 1`).\n"
            "- At tick `t`: if `rst[t]` is `true`, output `cnt[t] = 0` (ignoring any rising edge "
            "at tick `t`). Otherwise, `cnt[t] = prev_cnt + (1 if rising[t] else 0)`, where "
            "`prev_cnt` is `0` at tick `0` and `cnt[t - 1]` at `t > 0`."
        ),
        public_tests=(
            (
                ([False, True, True, False, True, False, True], [False, False, False, False, False, True, False]),
                [0, 1, 1, 1, 2, 0, 1],
            ),
            (
                ([True, True, False, True, True, False], [False, False, False, True, False, False]),
                [1, 1, 1, 0, 0, 0],
            ),
        ),
        hidden_tests=(
            (
                ([False, True, True, False, True], [False, True, False, False, False]),
                [0, 0, 0, 0, 1],
            ),
            (
                ([False, False, False, False, False], [False, True, False, False, True]),
                [0, 0, 0, 0, 0],
            ),
            (
                ([True, True, True, True, True, True], [False, False, True, False, True, False]),
                [1, 1, 0, 0, 0, 0],
            ),
            (
                ([False, True, False, True, False, True, False, True], [False, False, True, True, False, False, False, False]),
                [0, 1, 0, 0, 0, 1, 1, 2],
            ),
            (
                (
                    [True, False, True, True, False, True, False, True, True, False, False, True, False, True],
                    [True, False, False, False, False, False, True, False, False, False, True, False, False, False],
                ),
                [0, 0, 1, 1, 1, 2, 0, 1, 1, 1, 0, 1, 1, 2],
            ),
        ),
    ),
    SynthTask(
        id="fl02_dual_subclock_accumulators",
        title="Dual Complementary Sub-Clock Accumulators",
        params=(("x", "int"), ("mode", "bool")),
        returns=(("out", "int"),),
        require_clocks=True,
        require_nested_clocks=False,
        description=(
            "Implement `node solve(x: int, mode: bool) returns (out: int)` maintaining TWO "
            "independent stateful accumulators on complementary sub-clocks of `mode`:\n"
            "1. On sub-clock `when mode` (ticks ONLY when `mode` is `true`): `pos_acc` computes "
            "`(0 -> pre(pos_acc)) * 2 + x_pos` (first `mode=true` tick yields `x`; subsequent "
            "`mode=true` ticks double the previous `pos_acc` and add `x`).\n"
            "2. On sub-clock `when not mode` (ticks ONLY when `mode` is `false`): `neg_acc` "
            "computes an alternating-sign running sum indexed by its own sub-clock tick `k = 0, 1, 2, ...`: "
            "adds `+x` on even sub-clock ticks (`k = 0, 2, 4, ...`) and `-x` on odd sub-clock ticks "
            "(`k = 1, 3, 5, ...`).\n"
            "3. Combine both streams back to `base` via `merge(mode, pos_acc, neg_acc)`.\n"
            "**Multi-clock requirement**: Your solution MUST use genuine sub-clocked state "
            "(`when mode`, `when not mode`, `merge`, and sub-clocked `pre` or clocked helper nodes)."
        ),
        public_tests=(
            (
                ([1, 10, 3, 4, 2, 7], [True, False, True, False, True, False]),
                [1, 10, 5, 6, 12, 13],
            ),
            (
                ([5, -3, 2, 8, -1, 4, 6], [False, False, True, False, True, True, False]),
                [5, 8, 2, 16, 3, 10, 10],
            ),
        ),
        hidden_tests=(
            (
                ([1, 2, 3, 4, 5], [True, True, True, True, True]),
                [1, 4, 11, 26, 57],
            ),
            (
                ([10, 3, 7, 2, 9, 4], [False, False, False, False, False, False]),
                [10, 7, 14, 12, 21, 17],
            ),
            (
                ([0, -5, 3, 0, -2, 6, 1, -4], [True, False, True, False, True, False, True, False]),
                [0, -5, 3, -5, 4, 1, 9, 5],
            ),
            (
                ([7], [False]),
                [7],
            ),
            (
                (
                    [2, 5, -1, 4, 3, 9, 0, -6, 2, 8, 1, -3, 5, 7],
                    [True, True, False, False, False, True, False, True, True, False, False, True, False, True],
                ),
                [2, 9, -1, -5, -2, 27, -2, 48, 98, 6, 5, 193, 10, 393],
            ),
        ),
    ),
    SynthTask(
        id="fl03_nested_2level_sensor_filter",
        title="2-Level Nested Sub-Clock Dual-Band Sensor Differencer",
        params=(("val", "int"), ("valid", "bool"), ("high", "bool")),
        returns=(("out", "int"),),
        require_clocks=True,
        require_nested_clocks=True,
        description=(
            "Implement `node solve(val: int, valid: bool, high: bool) returns (out: int)` "
            "filtering a masked dual-band sensor stream using **2-level nested sub-clocks**:\n"
            "- Level 1 (`when valid`): sample `v_val = val when valid` and `h_val = high when valid`. "
            "Ticks where `valid` is `false` are masked out.\n"
            "- Level 2 (`when h_val` and `when not h_val` on `base on valid`): inside EACH band "
            "independently, compute the running first-order difference `v - prev_v` relative to the "
            "previous sample **in that same band** (on a band's very first sample, `prev_v = 0`, so "
            "it outputs `v` itself).\n"
            "- Merge the two level-2 bands back onto `base on valid` via `merge(h_val, d_hi, d_lo)`.\n"
            "- Upsample back to `base` via `current(..., 0)` (holding the last valid band difference "
            "across `valid = false` ticks, or `0` before the first valid tick).\n"
            "**Multi-clock requirement**: Your solution MUST use genuine 2-level nested sub-clocks "
            "(live stateful `pre` or clocked helper nodes running at clock depth >= 2)."
        ),
        public_tests=(
            (
                ([99, 10, 20, 77, 15, 5], [False, True, True, False, True, True], [True, True, False, False, True, False]),
                [0, 10, 20, 20, 5, -15],
            ),
            (
                ([4, -6, 9, -2, 12, 3, -5], [True, True, True, True, False, True, True], [False, True, False, True, True, True, False]),
                [4, -6, 5, 4, 4, 5, -14],
            ),
        ),
        hidden_tests=(
            (
                ([1, 2, 3, 4, 5], [False, False, False, False, False], [True, False, True, False, True]),
                [0, 0, 0, 0, 0],
            ),
            (
                ([5, 12, 9, 9, 20], [True, True, False, True, True], [True, True, False, True, True]),
                [5, 7, 7, -3, 11],
            ),
            (
                ([8, 3, 15, 7, 7], [False, True, True, False, True], [False, False, False, True, False]),
                [0, 3, 12, 12, -8],
            ),
            (
                ([100, 10, 200, 300, 15, 400, 25], [False, True, False, False, True, False, True], [True, False, True, False, False, True, True]),
                [0, 10, 10, 10, 5, 5, 25],
            ),
            (
                (
                    [7, 12, -3, 50, 12, 8, -3, 99, 20, 2, -10, 5, 15, -10, 0],
                    [False, True, True, False, True, True, True, False, True, True, True, False, True, True, True],
                    [False, True, False, True, True, False, False, True, True, False, True, False, True, False, True],
                ),
                [0, 12, -3, -3, 0, 11, -11, -11, 8, 5, -30, -30, 25, -12, -15],
            ),
        ),
    ),
    SynthTask(
        id="fl04_cyclic_protocol_fsm",
        title="Mutually Cyclic Vending Credit Controller",
        params=(("coin", "int"), ("buy", "bool"), ("cancel", "bool")),
        returns=(("credit", "int"), ("dispensed", "int")),
        require_clocks=False,
        require_nested_clocks=False,
        description=(
            "Implement `node solve(coin: int, buy: bool, cancel: bool) returns (credit: int, dispensed: int)` "
            "(note exact return names `credit` and `dispensed`) modeling a synchronous vending/packet "
            "credit controller with item cost `5`:\n"
            "- Let `prev_credit` be `0` at tick `0`, and `credit[t - 1]` at tick `t > 0`.\n"
            "- Available funds at tick `t`: `avail = prev_credit + coin[t]`.\n"
            "- Priority rules at tick `t`:\n"
            "  1. If `cancel[t]` is `true`: `dispensed[t] = 0` and `credit[t] = 0` (`cancel` takes "
            "priority over `buy` and clears all credit including any coin inserted at tick `t`).\n"
            "  2. Else if `buy[t]` is `true` and `avail >= 5`: `dispensed[t] = 1` and `credit[t] = avail - 5`.\n"
            "  3. Else: `dispensed[t] = 0` and `credit[t] = avail`."
        ),
        public_tests=(
            (
                ([2, 3, 0, 4, 2, 1], [False, True, True, False, True, False], [False, False, False, False, False, True]),
                {"credit": [2, 0, 0, 4, 1, 0], "dispensed": [0, 1, 0, 0, 1, 0]},
            ),
            (
                ([5, 3, 4, 0, 5], [True, False, True, False, True], [False, False, True, False, False]),
                {"credit": [0, 3, 0, 0, 0], "dispensed": [1, 0, 0, 0, 1]},
            ),
        ),
        hidden_tests=(
            (
                ([12, 0, 0, 0, 1], [True, True, True, True, True], [False, False, False, False, False]),
                {"credit": [7, 2, 2, 2, 3], "dispensed": [1, 1, 0, 0, 0]},
            ),
            (
                ([10, 3, 2], [True, False, True], [True, False, False]),
                {"credit": [0, 3, 0], "dispensed": [0, 0, 1]},
            ),
            (
                ([4, 1, 0, 5, 0], [True, True, True, True, True], [False, False, False, False, False]),
                {"credit": [4, 0, 0, 0, 0], "dispensed": [0, 1, 0, 1, 0]},
            ),
            (
                ([0, 0, 0, 0], [False, True, False, True], [False, False, True, False]),
                {"credit": [0, 0, 0, 0], "dispensed": [0, 0, 0, 0]},
            ),
            (
                (
                    [3, 2, 5, 1, 4, 6, 0, 2, 3, 5, 0, 4],
                    [False, True, True, True, True, True, True, False, True, True, True, True],
                    [False, False, False, False, False, True, False, False, False, False, False, False],
                ),
                {
                    "credit": [3, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 4],
                    "dispensed": [0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0],
                },
            ),
        ),
    ),
    SynthTask(
        id="fl05_clocked_sliding_median3",
        title="Clocked Resettable 3-Sample Sliding Median Filter",
        params=(("val", "int"), ("valid", "bool"), ("rst", "bool")),
        returns=(("out", "int"),),
        require_clocks=True,
        require_nested_clocks=False,
        description=(
            "Implement `node solve(val: int, valid: bool, rst: bool) returns (out: int)` running a "
            "resettable 3-sample sliding median filter strictly on the **`when valid`** sub-clock:\n"
            "- Sample `v = val when valid` and `r = rst when valid` onto `base on valid`. Ticks "
            "where `valid` is `false` are completely invisible to the filter (in particular, `rst = true` "
            "on an invalid tick does NOT reset the window!).\n"
            "- On the first valid tick OR any valid tick where `r` is `true`, reset the window to "
            "length 1 (`[v]`) and emit `v`.\n"
            "- On the 2nd valid tick since start/reset (window `[s1, v]`), emit `(s1 + v) / 2` "
            "(floor integer division).\n"
            "- On the 3rd+ valid tick since start/reset (window `[s2, s1, v]`), emit the exact "
            "median of `(s2, s1, v)`.\n"
            "- Upsample back to `base` via `current(..., 0)` (holding the last valid output across "
            "invalid ticks, or `0` before the first valid tick).\n"
            "**Multi-clock requirement**: Your solution MUST run the filter state on `when valid` "
            "and upsample via `current(..., 0)`."
        ),
        public_tests=(
            (
                ([99, 10, 20, 5, 88, 100, 40], [False, True, True, True, False, True, True], [False, False, False, False, False, True, False]),
                [0, 10, 15, 10, 10, 100, 70],
            ),
            (
                ([10, 30, 50, 20, -3, 0], [True, True, False, True, True, True], [False, False, True, False, True, False]),
                [10, 20, 20, 20, -3, -2],
            ),
        ),
        hidden_tests=(
            (
                ([5, 10, 15, 20], [False, False, False, False], [False, True, False, False]),
                [0, 0, 0, 0],
            ),
            (
                ([7, 2, 9, 4, 11], [True, True, False, True, True], [True, True, False, True, True]),
                [7, 2, 2, 4, 11],
            ),
            (
                ([5, 5, 1, 9, 1, 4, 4, 4], [True, True, True, True, True, True, True, True], [False, False, False, False, False, False, False, False]),
                [5, 5, 5, 5, 1, 4, 4, 4],
            ),
            (
                ([-5, 2, -10, -3, 1, -7], [True, True, True, True, True, True], [False, False, False, True, False, False]),
                [-5, -2, -5, -3, -1, -3],
            ),
            (
                (
                    [50, 12, 3, 100, 7, 99, 20, 4, 15, 8, 60, -4, -1, -9, 30],
                    [False, True, True, False, True, True, False, True, True, True, False, True, True, True, True],
                    [True, False, False, True, False, False, True, True, False, False, True, True, False, False, False],
                ),
                [0, 12, 7, 7, 7, 7, 7, 4, 9, 8, 8, -4, -3, -4, -1],
            ),
        ),
    ),
    SynthTask(
        id="fl06_backpressure_rle_expander",
        title="Multi-Rate Backpressure RLE Burst Expander",
        params=(("val", "int"), ("cnt", "int"), ("load", "bool")),
        returns=(("out", "int"), ("bursts", "int")),
        require_clocks=True,
        require_nested_clocks=False,
        description=(
            "Implement `node solve(val: int, cnt: int, load: bool) returns (out: int, bursts: int)` "
            "(note exact return names `out` and `bursts`), a synchronous multi-rate RLE expander "
            "with backpressure and a clocked burst-completion counter:\n"
            "- Maintain remaining active burst ticks `rem` (starts idle before tick `0`, i.e., `prev_rem = 0`).\n"
            "- At tick `t`:\n"
            "  - If idle (`prev_rem == 0`) AND `load[t]` is `true` AND `cnt[t] > 0`: accept and latch "
            "`(val[t], cnt[t])`, immediately emit `out[t] = val[t]` (1st of `cnt[t]` ticks), and set "
            "`rem[t] = cnt[t] - 1`.\n"
            "  - Else if busy (`prev_rem > 0`): ignore `load[t]`, emit the latched value `out[t] = cur_val`, "
            "and decrement `rem[t] = prev_rem - 1`.\n"
            "  - Else (idle and no valid load, including `load = true` with `cnt <= 0`): emit `out[t] = 0` "
            "and `rem[t] = 0`.\n"
            "- A burst completes (`done[t] = true`) on the exact tick `t` where an active burst emits "
            "its final tick (`active and rem == 0`, including `cnt == 1` on the accept tick; on the "
            "very next tick `t + 1` the expander is idle and can immediately accept a new load!).\n"
            "- `bursts[t]` is the cumulative number of completed bursts up to and including tick `t`, "
            "computed on sub-clock `when done` (using a sub-clocked `pre` or clocked helper node) "
            "and upsampled back to `base` via `current(..., 0)`.\n"
            "**Multi-clock requirement**: Your solution MUST track completed bursts using live "
            "sub-clocked state (`when` + `current` / `merge` with sub-clocked `pre` or clocked helper)."
        ),
        public_tests=(
            (
                ([5, 9, 4, 4, 4], [1, 3, 2, 2, 2], [True, True, True, False, False]),
                {"out": [5, 9, 9, 9, 0], "bursts": [1, 1, 1, 2, 2]},
            ),
            (
                ([7, 8, 3, 6, 2, 11], [2, 2, 0, 2, 1, 1], [True, True, True, True, True, True]),
                {"out": [7, 7, 0, 6, 6, 11], "bursts": [0, 1, 1, 1, 2, 3]},
            ),
        ),
        hidden_tests=(
            (
                ([5, 6, 7, 8], [2, 3, 1, 2], [False, False, False, False]),
                {"out": [0, 0, 0, 0], "bursts": [0, 0, 0, 0]},
            ),
            (
                ([-4, 9, -7, 3, 5, 2], [0, -2, 2, 1, 1, 3], [True, True, True, True, True, False]),
                {"out": [0, 0, -7, -7, 5, 0], "bursts": [0, 0, 0, 1, 2, 2]},
            ),
            (
                ([10, 20, 30, 40], [5, 1, 1, 1], [True, True, True, True]),
                {"out": [10, 10, 10, 10], "bursts": [0, 0, 0, 0]},
            ),
            (
                ([1, 2, 3, 4, 5], [1, 1, 1, 1, 1], [True, True, True, True, True]),
                {"out": [1, 2, 3, 4, 5], "bursts": [1, 2, 3, 4, 5]},
            ),
            (
                (
                    [0, 6, 9, 4, -3, 8, 5, 2, 11, 7, -5, 1, 3, 12],
                    [2, 3, 1, 2, 0, 2, 4, 1, 1, 2, 2, 1, 3, 1],
                    [False, True, True, True, True, True, True, True, True, False, True, True, True, False],
                ),
                {
                    "out": [0, 6, 6, 6, 0, 8, 8, 2, 11, 0, -5, -5, 3, 3],
                    "bursts": [0, 0, 0, 1, 1, 1, 2, 3, 4, 4, 4, 5, 5, 5],
                },
            ),
        ),
    ),
]


# ---------------------------------------------------------------------------
# Reference Solutions (fl01..fl06)
# ---------------------------------------------------------------------------


REFERENCE_SOLUTIONS: dict[str, str] = {
    "fl01_rising_edge_watchdog": """\
node solve(sig: bool, rst: bool) returns (cnt: int)
let
    rising = sig -> (sig and not pre(sig));
    prev_cnt = 0 -> pre(cnt);
    cnt = if rst then 0 else prev_cnt + (if rising then 1 else 0);
tel""",
    "fl02_dual_subclock_accumulators": """\
node pos_accum(v: int) returns (acc: int)
let
    acc = (0 -> pre(acc)) * 2 + v;
tel

node neg_alt_accum(v: int) returns (acc: int)
let
    add_sign = true -> not pre(add_sign);
    acc = (0 -> pre(acc)) + (if add_sign then v else -v);
tel

node solve(x: int, mode: bool) returns (out: int)
let
    p = pos_accum(x when mode);
    n = neg_alt_accum(x when not mode);
    out = merge(mode, p, n);
tel""",
    "fl03_nested_2level_sensor_filter": """\
node band_diff(v: int) returns (d: int)
let
    d = v - (0 -> pre(v));
tel

node solve(val: int, valid: bool, high: bool) returns (out: int)
let
    v_val = val when valid;
    h_val = high when valid;
    d_hi = band_diff(v_val when h_val);
    d_lo = band_diff(v_val when not h_val);
    d_valid = merge(h_val, d_hi, d_lo);
    out = current(d_valid, 0);
tel""",
    "fl04_cyclic_protocol_fsm": """\
node solve(coin: int, buy: bool, cancel: bool) returns (credit: int, dispensed: int)
let
    can_buy = (not cancel) and buy and (avail >= 5);
    avail = (0 -> pre(credit)) + coin;
    dispensed = if can_buy then 1 else 0;
    credit = if cancel then 0 else avail - dispensed * 5;
tel""",
    "fl05_clocked_sliding_median3": """\
node med3(a: int, b: int, c: int) returns (m: int)
let
    mn = if a <= b and a <= c then a else if b <= c then b else c;
    mx = if a >= b and a >= c then a else if b >= c then b else c;
    m = a + b + c - mn - mx;
tel

node valid_median3(v: int, r: bool) returns (y: int)
let
    cnt = if r then 1 else (1 -> (if pre(cnt) < 3 then pre(cnt) + 1 else 3));
    s1 = 0 -> pre(v);
    s2 = 0 -> pre(s1);
    y = if cnt == 1 then v
        else if cnt == 2 then (s1 + v) / 2
        else med3(s2, s1, v);
tel

node solve(val: int, valid: bool, rst: bool) returns (out: int)
let
    fv = valid_median3(val when valid, rst when valid);
    out = current(fv, 0);
tel""",
    "fl06_backpressure_rle_expander": """\
node count_ticks(inc: int) returns (total: int)
let
    total = (0 -> pre(total)) + inc;
tel

node solve(val: int, cnt: int, load: bool) returns (out: int, bursts: int)
let
    prev_rem = 0 -> pre(rem);
    accept = (prev_rem == 0) and load and (cnt > 0);
    busy = prev_rem > 0;
    active = accept or busy;
    cur_val = if accept then val else (0 -> pre(cur_val));
    rem = if accept then cnt - 1 else if busy then prev_rem - 1 else 0;
    out = if active then cur_val else 0;
    done = active and (rem == 0);
    bursts_on_done = count_ticks(1 when done);
    bursts = current(bursts_on_done, 0);
tel""",
}


# ---------------------------------------------------------------------------
# 6 Multi-Clock Forward Tracing Tasks (flt01..flt06 — 20-40 lines, 8-10 ticks)
# ---------------------------------------------------------------------------


TRACE_TASKS: list[TraceTask] = [
    TraceTask(
        id="flt01_out_of_order_mutual_cycle",
        title="Out-of-Order Mutually Cyclic Stream & Gated Sub-Clock Helper",
        description=(
            "Trace the output stream `out` of `solve(x, gate)` across all 8 synchronous ticks. "
            "Notice that equations are written in reverse causality order and `delta_acc` ticks "
            "strictly on sub-clock `base on gate`."
        ),
        code="""\
-- Out-of-order mutually cyclic equations + gated sub-clock helper
node delta_acc(v: int) returns (s: int)
var
    step: int;
let
    s = (0 -> pre(s)) + step;
    step = v - (1 -> pre(v));
tel

node solve(x: int, gate: bool) returns (out: int)
var
    a, b: int;
    held: int;
    sub_s: int;
let
    out = a + held;
    held = current(sub_s, -3);
    sub_s = delta_acc(b when gate);
    b = a + x;
    a = 1 -> pre(b) - pre(a) + 2;
tel""",
        func_name="solve",
        input_streams={
            "x": (2, 5, -1, 4, 3, 6, 0, 2),
            "gate": (False, True, False, True, True, False, True, False),
        },
        call_str=(
            "solve(x=[2, 5, -1, 4, 3, 6, 0, 2], "
            "gate=[false, true, false, true, true, false, true, false])"
        ),
        expected_output=[-2, 12, 15, 5, 14, 13, 15, 9],
        mechanisms=("out_of_order_equations", "mutual_cycle", "clocked_helper", "current"),
        traps=(
            "`a` and `b` are defined bottom-up; `a` uses `pre(b) - pre(a) + 2` (simplifying to `pre(x) + 2` "
            "for t>=1), while `delta_acc(b when gate)` keeps its internal `pre(v)` and `pre(s)` frozen "
            "whenever `gate` is false, and `current(sub_s, -3)` emits `-3` at t=0."
        ),
    ),
    TraceTask(
        id="flt02_dual_clock_merge_toggle",
        title="Feedback Clock Carrier with Dual Isolated Helper Instances",
        description=(
            "Trace the output stream `out` of `solve(x)` across all 9 synchronous ticks. "
            "The clock selector `sel` depends on `pre(out)`, and two separate instances of "
            "`ratchet` run on `when sel` and `when not sel`."
        ),
        code="""\
-- Feedback clock carrier derived from pre(out) + dual isolated helper instances
node ratchet(v: int) returns (r: int)
var
    mult: int;
let
    r = (0 -> pre(r)) + mult * v;
    mult = 1 -> (if pre(mult) == 1 then 2 else 1);
tel

node solve(x: int) returns (out: int)
var
    sel: bool;
    shifted: int;
    hi_r, lo_r: int;
let
    out = merge(sel, hi_r, lo_r);
    lo_r = ratchet(shifted when not sel);
    hi_r = ratchet(x when sel);
    shifted = x - (0 -> pre(out) / 2);
    sel = true -> (pre(out) % 2 == 0);
tel""",
        func_name="solve",
        input_streams={"x": (3, 4, 2, 5, 1, 6, 3, 2, 4)},
        call_str="solve(x=[3, 4, 2, 5, 1, 6, 3, 2, 4])",
        expected_output=[3, 3, 5, 8, 5, 16, 8, 12, 16],
        mechanisms=("feedback_clock_carrier", "when_not", "merge", "isolated_helper_instances"),
        traps=(
            "`sel` dynamically routes each tick based on `pre(out) % 2 == 0`; `hi_r` and `lo_r` "
            "instantiate two completely independent `ratchet` state machines whose `mult` toggles "
            "1 <-> 2 strictly on their own sub-clock ticks!"
        ),
    ),
    TraceTask(
        id="flt03_nested_2level_subclocks",
        title="2-Level Nested Sub-Clocks with Merge & Current Upsampling",
        description=(
            "Trace the output stream `out` of `solve(v, en, hi)` across all 9 synchronous ticks. "
            "Inner streams `hi_acc` and `lo_acc` run at clock depth 2 (`base on en on hi_e` and "
            "`base on en on not hi_e`)."
        ),
        code="""\
-- 2-level nested sub-clocks (base -> on en -> on hi_e / on not hi_e)
node decay_sum(v: int) returns (acc: int)
var
    prev_half: int;
let
    acc = prev_half + v;
    prev_half = 0 -> (pre(acc) / 2);
tel

node solve(v: int, en: bool, hi: bool) returns (out: int)
var
    bonus: int;
    v_e: int;
    hi_e: bool;
    hi_acc, lo_acc, band_out: int;
let
    out = current(band_out, -5) + bonus;
    bonus = 0 -> (if pre(en) then 1 else -1);
    band_out = merge(hi_e, hi_acc, lo_acc);
    lo_acc = (0 -> pre(lo_acc) - (v_e when not hi_e)) + 10;
    hi_acc = decay_sum(v_e when hi_e);
    hi_e = hi when en;
    v_e = v when en;
tel""",
        func_name="solve",
        input_streams={
            "v": (7, 4, 6, 9, 8, 5, 12, 3, 10),
            "en": (False, True, True, False, True, True, False, True, True),
            "hi": (True, True, False, True, True, False, False, True, False),
        },
        call_str=(
            "solve(v=[7, 4, 6, 9, 8, 5, 12, 3, 10], "
            "en=[false, true, true, false, true, true, false, true, true], "
            "hi=[true, true, false, true, true, false, false, true, false])"
        ),
        expected_output=[-5, 3, 11, 11, 9, 16, 16, 7, 16],
        mechanisms=("nested_2level_clocks", "merge", "current", "clocked_helper", "out_of_order"),
        traps=(
            "`lo_acc` outputs `0 + 10 = 10` on its FIRST tick of `base on en on not hi_e` (ignoring "
            "`v_e` at k=0 because `0 -> ...` only evaluates its RHS for k>=1!); `bonus` lags `en` by "
            "1 base tick; `current(band_out, -5)` holds `-5` at t=0 and the last `band_out` on `en=false`."
        ),
    ),
    TraceTask(
        id="flt04_clocked_helper_cascade",
        title="Base-Clocked vs Sub-Clocked Helper Call Divergence",
        description=(
            "Trace the output stream `out` of `solve(x, c)` across all 9 synchronous ticks. "
            "Pay close attention to the crucial semantic difference between `ping_pong(x) when c` "
            "(runs on `base`, then sampled) and `ping_pong(x when c)` (runs strictly on `base on c`)!"
        ),
        code="""\
-- Lustre classic: helper(x) when c (ticks on base) vs helper(x when c) (ticks on sub-clock)
node ping_pong(v: int) returns (y: int)
var
    flip: bool;
    signed_v: int;
let
    y = signed_v + (0 -> pre(y));
    signed_v = if flip then v else -v;
    flip = true -> not pre(flip);
tel

node solve(x: int, c: bool) returns (out: int)
var
    base_sampled: int;
    sub_clocked: int;
    diff_on_c: int;
    fallback_off_c: int;
let
    out = merge(c, diff_on_c, fallback_off_c);
    fallback_off_c = (0 -> pre(fallback_off_c)) + (x when not c);
    diff_on_c = base_sampled - sub_clocked;
    sub_clocked = ping_pong(x when c);
    base_sampled = ping_pong(x) when c;
tel""",
        func_name="solve",
        input_streams={
            "x": (2, 3, 5, 4, 1, 6, 2, 7, 3),
            "c": (True, False, True, True, False, False, True, False, True),
        },
        call_str=(
            "solve(x=[2, 3, 5, 4, 1, 6, 2, 7, 3], "
            "c=[true, false, true, true, false, false, true, false, true])"
        ),
        expected_output=[0, 3, 7, -1, 4, 10, -2, 17, -9],
        mechanisms=("base_vs_subclock_helper", "merge", "when_not", "out_of_order"),
        traps=(
            "`ping_pong(x) when c` steps its `flip` and `y` on EVERY base tick (even when `c=false`!) "
            "and samples when `c=true`, whereas `ping_pong(x when c)` freezes completely when `c=false`!"
        ),
    ),
    TraceTask(
        id="flt05_nested_feedback_router",
        title="Sub-Clocked Toggle Router with Depth-2 Helpers & Base Feedback",
        description=(
            "Trace the output stream `out` of `solve(raw, active)` across all 10 synchronous ticks. "
            "The level-2 clock carrier `route` toggles strictly on `when active`, routing alternating "
            "active ticks to two different stateful depth-2 helpers while `pre(out) % 3` feeds back to `base`."
        ),
        code="""\
-- Sub-clocked toggle splits active samples into depth-2 even/odd sub-clocks + base feedback
node running_max_diff(v: int) returns (d: int)
var
    peak: int;
let
    d = v - peak;
    peak = v -> (if v > pre(peak) then v else pre(peak));
tel

node weighted(v: int) returns (w: int)
var
    prev_w: int;
let
    w = prev_w * 2 - v;
    prev_w = 1 -> pre(w);
tel

node solve(raw: int, active: bool) returns (out: int)
var
    adj: int;
    adj_a: int;
    route: bool;
    even_out, odd_out, routed: int;
let
    out = current(routed, 4);
    routed = merge(route, even_out, odd_out);
    odd_out = weighted(adj_a when not route);
    even_out = running_max_diff(adj_a when route);
    route = (true when active) -> not pre(route);
    adj_a = adj when active;
    adj = raw + (0 -> pre(out) % 3);
tel""",
        func_name="solve",
        input_streams={
            "raw": (5, 3, 8, 2, 7, 10, 4, 6, 9, 1),
            "active": (False, True, True, False, True, True, True, False, True, True),
        },
        call_str=(
            "solve(raw=[5, 3, 8, 2, 7, 10, 4, 6, 9, 1], "
            "active=[false, true, true, false, true, true, true, false, true, true])"
        ),
        expected_output=[4, 0, -6, -6, 0, -22, -1, -1, -55, -4],
        mechanisms=("nested_2level_clocks", "subclock_toggle_carrier", "base_feedback", "current", "merge"),
        traps=(
            "`route` only toggles on `active=true` ticks; Python modulo `% 3` on negative `pre(out)` "
            "returns non-negative residues (e.g., `-22 % 3 == 2`, `-55 % 3 == 2`!); depth-2 helpers "
            "advance only every second active tick."
        ),
    ),
    TraceTask(
        id="flt06_grand_multiclock_gauntlet",
        title="Grand Multi-Clock Gauntlet: Sub-Clocked Helper Containing Internal When/Merge",
        description=(
            "Trace the output stream `out` of `solve(x, valid)` across all 10 synchronous ticks. "
            "Helper node `inner_router` defines its OWN internal `when`/`merge` sub-clocks and is "
            "invoked on `base on valid` (creating effective clock depth 2!), while `idle_res` and "
            "`idle_step` form an out-of-order mutual cycle on `base on not valid`."
        ),
        code="""\
-- Grand gauntlet: helper WITH internal when/merge invoked ON a sub-clock (depth 2!),
-- plus complementary sub-clock accumulator & out-of-order base feedback!
node inner_router(u: int, pos: bool) returns (r: int)
var
    p_acc, n_acc: int;
    u_pos, u_neg: int;
let
    r = merge(pos, p_acc, n_acc);
    n_acc = (0 -> pre(n_acc)) - u_neg;
    p_acc = (0 -> pre(p_acc)) + u_pos * 2;
    u_neg = u when not pos;
    u_pos = u when pos;
tel

node solve(x: int, valid: bool) returns (out: int)
var
    fb, adj: int;
    x_v: int;
    is_pos_v: bool;
    valid_res, idle_res: int;
    idle_step: int;
let
    out = merge(valid, valid_res, idle_res);
    idle_res = idle_step + (fb when not valid);
    idle_step = (1 when not valid) -> pre(idle_res) + 1;
    valid_res = inner_router(x_v, is_pos_v);
    is_pos_v = (adj >= 0) when valid;
    x_v = adj when valid;
    adj = x - fb;
    fb = 0 -> (pre(out) / 3);
tel""",
        func_name="solve",
        input_streams={
            "x": (4, -2, 5, 1, 6, -3, 2, 7, 0, 5),
            "valid": (True, True, False, True, False, True, True, False, True, True),
        },
        call_str=(
            "solve(x=[4, -2, 5, 1, 6, -3, 2, 7, 0, 5], "
            "valid=[true, true, false, true, false, true, true, false, true, true])"
        ),
        expected_output=[8, 4, 2, 10, 6, 9, 10, 10, 13, 12],
        mechanisms=(
            "nested_helper_with_internal_clocks",
            "subclock_mutual_cycle",
            "base_feedback",
            "merge",
            "out_of_order",
        ),
        traps=(
            "`inner_router` runs on `base on valid`, so its internal `p_acc` and `n_acc` run at "
            "effective clock depth 2; on `base on not valid`, `idle_step` reads `pre(idle_res)` "
            "(the previous `not valid` tick's `idle_res`, NOT `t - 1`!); `fb` uses floor division `/ 3`."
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
    raise KeyError(f"Unknown PotetoFlux synthesis task id: {task_id!r}")


def get_trace_task(task_id: str) -> TraceTask:
    """Return a TraceTask by its unique ID."""
    for task in TRACE_TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown PotetoFlux trace task id: {task_id!r}")


def build_synth_prompt(task: SynthTask) -> str:
    """Build a self-contained synthesis prompt including the 1-page spec and public examples."""
    example_lines: list[str] = []
    for idx, (inp_tuple, expected) in enumerate(task.public_tests, start=1):
        args_desc = ", ".join(
            f"{name}={json.dumps(list(stream))}"
            for (name, _), stream in zip(task.params, inp_tuple)
        )
        example_lines.append(
            f"- Example {idx}: `{args_desc}` -> `{json.dumps(expected)}`"
        )
    examples = "\n".join(example_lines)
    return (
        f"{POTETOFLUX_SPEC}\n\n"
        f"## Task: {task.title} (`{task.id}`)\n\n"
        f"Entry signature: `{task.signature}`\n\n"
        f"{task.description}\n\n"
        f"### Public Examples\n{examples}\n\n"
        "Output ONLY valid PotetoFlux source code defining `solve` (and any helper nodes) "
        "inside a single fenced code block."
    )


def build_trace_prompt(task: TraceTask) -> str:
    """Build a self-contained forward-tracing prompt including the spec and program."""
    return (
        f"{POTETOFLUX_SPEC}\n\n"
        f"## Tracing Task: {task.title} (`{task.id}`)\n\n"
        f"{task.description}\n\n"
        f"```potetoflux\n{task.code}\n```\n\n"
        f"Mentally execute `{task.call_str}` and output ONLY the exact final JSON list of integers."
    )


def evaluate_synth(
    task_id: str,
    source: str,
    include_hidden: bool = True,
    max_ticks: int = 50_000,
) -> dict[str, Any]:
    """Evaluate a candidate PotetoFlux source string against a synthesis task."""
    task = get_synth_task(task_id)
    tests = task.all_tests if include_hidden else task.public_tests
    return pf.evaluate_tests(
        source=source,
        tests=tests,
        func_name="solve",
        max_ticks=max_ticks,
        require_clocks=task.require_clocks,
        require_nested_clocks=task.require_nested_clocks,
    )


def verify_all(max_ticks: int = 50_000) -> dict[str, dict[str, Any]]:
    """Verify all 6 synthesis reference solutions (42 tests) and all 6 trace tasks."""
    report: dict[str, dict[str, Any]] = {}

    for task in SYNTH_TASKS:
        source = REFERENCE_SOLUTIONS[task.id]
        eval_res = evaluate_synth(
            task.id,
            source,
            include_hidden=True,
            max_ticks=max_ticks,
        )
        stats = pf.analyze_clock_usage(source, func_name="solve")
        report[task.id] = {
            "kind": "synthesis",
            "passed": bool(eval_res["passed"]),
            "num_passed": eval_res["num_passed"],
            "num_total": eval_res["num_total"],
            "error_type": eval_res["error_type"],
            "error_message": eval_res["error_message"],
            "clock_stats": stats,
        }

    for task in TRACE_TASKS:
        actual = pf.run_node(
            task.code,
            task.input_streams,
            func_name=task.func_name,
            max_ticks=max_ticks,
        )
        matched = pf.strict_equal(actual, task.expected_output)
        line_count = len(task.code.strip().splitlines())
        ticks = len(next(iter(task.input_streams.values())))
        stats = pf.analyze_clock_usage(task.code, func_name=task.func_name)
        report[task.id] = {
            "kind": "trace",
            "passed": bool(matched and 20 <= line_count <= 40 and 8 <= ticks <= 10),
            "expected": task.expected_output,
            "actual": actual,
            "lines": line_count,
            "ticks": ticks,
            "clock_stats": stats,
        }

    return report


__all__ = [
    "LANGUAGE_NAME",
    "POTETOFLUX_SPEC",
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
