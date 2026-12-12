"""Comprehensive unit & integration tests for Study 03 Language #4 (`PotetoFlux`).

Covers:
  - Lexer, parser, comments, optional `var`, multi-output tuple calls, precedence
  - Out-of-order topological sorting & valid mutually cyclic equations broken by `pre`
  - Static causality cycle rejection (`PotetoFluxCausalityError`), including clock-carrier cycles
    and recursive node instantiation cycles
  - Static dependent clock calculus rejection (`PotetoFluxClockError`) across binary ops, `if`,
    `->`, `when`, `merge`, `current`, helper calls, output clock checks, and cyclic clock equations
  - Static & runtime initialization checking (`PotetoFluxInitError`) on unguarded/nested `pre`
  - Strict typing (`true != 1`), floor division, modulo, `ZeroDivError`, and `if` div-by-zero guard
  - Nested 2-level sub-clocks, `current` latching, clocked sub-node state isolation, and
    `helper(x) when c` vs `helper(x when c)` divergence
  - `require_clocks` / `require_nested_clocks` anti-bypass enforcement (rejecting `base` `if`-bypass
    and dead-code `when` decoys)
  - `evaluate_tests` Study-01/02 schema (`WrongAnswer` on mismatch, never `None`)
  - All 42/42 synthesis tests + independent Python oracles + randomized equivalence checks
  - All 6 forward tracing tasks (`flt01`..`flt06`) + `verify_all()`
"""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks import lang4_flux as l4
from languages import potetoflux as pf


# ---------------------------------------------------------------------------
# Independent Pure-Python Oracles for fl01..fl06
# ---------------------------------------------------------------------------


def _oracle_fl01(sig: list[bool], rst: list[bool]) -> list[int]:
    out: list[int] = []
    prev_sig: bool | None = None
    prev_cnt = 0
    for t in range(len(sig)):
        rising = sig[t] if t == 0 else (sig[t] and not prev_sig)
        cnt = 0 if rst[t] else prev_cnt + (1 if rising else 0)
        out.append(cnt)
        prev_sig = sig[t]
        prev_cnt = cnt
    return out


def _oracle_fl02(x: list[int], mode: list[bool]) -> list[int]:
    out: list[int] = []
    pos_acc = 0
    neg_acc = 0
    neg_k = 0
    for xv, m in zip(x, mode):
        if m:
            pos_acc = pos_acc * 2 + xv
            out.append(pos_acc)
        else:
            neg_acc = neg_acc + (xv if (neg_k % 2 == 0) else -xv)
            neg_k += 1
            out.append(neg_acc)
    return out


def _oracle_fl03(val: list[int], valid: list[bool], high: list[bool]) -> list[int]:
    out: list[int] = []
    prev_hi = 0
    prev_lo = 0
    has_val = False
    held = 0
    for v, ok, h in zip(val, valid, high):
        if ok:
            if h:
                d = v - prev_hi
                prev_hi = v
            else:
                d = v - prev_lo
                prev_lo = v
            held = d
            has_val = True
            out.append(d)
        else:
            out.append(held if has_val else 0)
    return out


def _oracle_fl04(
    coin: list[int], buy: list[bool], cancel: list[bool]
) -> dict[str, list[int]]:
    credits: list[int] = []
    disps: list[int] = []
    prev_c = 0
    for c, b, x in zip(coin, buy, cancel):
        avail = prev_c + c
        if x:
            d, nc = 0, 0
        elif b and avail >= 5:
            d, nc = 1, avail - 5
        else:
            d, nc = 0, avail
        credits.append(nc)
        disps.append(d)
        prev_c = nc
    return {"credit": credits, "dispensed": disps}


def _oracle_fl05(val: list[int], valid: list[bool], rst: list[bool]) -> list[int]:
    out: list[int] = []
    win: list[int] = []
    has_val = False
    held = 0
    for v, ok, r in zip(val, valid, rst):
        if ok:
            if r or not win:
                win = [v]
            else:
                win = (win + [v])[-3:]
            if len(win) == 1:
                y = win[0]
            elif len(win) == 2:
                y = (win[0] + win[1]) // 2
            else:
                y = sorted(win)[1]
            held = y
            has_val = True
            out.append(y)
        else:
            out.append(held if has_val else 0)
    return out


def _oracle_fl06(
    val: list[int], cnt: list[int], load: list[bool]
) -> dict[str, list[int]]:
    outs: list[int] = []
    bursts: list[int] = []
    rem = 0
    cur_val = 0
    done_total = 0
    for v, c, ld in zip(val, cnt, load):
        if rem == 0 and ld and c > 0:
            cur_val = v
            out_v = v
            rem = c - 1
            active = True
        elif rem > 0:
            out_v = cur_val
            rem -= 1
            active = True
        else:
            out_v = 0
            rem = 0
            active = False
        if active and rem == 0:
            done_total += 1
        outs.append(out_v)
        bursts.append(done_total)
    return {"out": outs, "bursts": bursts}


ORACLES = {
    "fl01_rising_edge_watchdog": _oracle_fl01,
    "fl02_dual_subclock_accumulators": _oracle_fl02,
    "fl03_nested_2level_sensor_filter": _oracle_fl03,
    "fl04_cyclic_protocol_fsm": _oracle_fl04,
    "fl05_clocked_sliding_median3": _oracle_fl05,
    "fl06_backpressure_rle_expander": _oracle_fl06,
}


# ---------------------------------------------------------------------------
# 1. Parser, Precedence & Basic Semantics Tests
# ---------------------------------------------------------------------------


class TestParserAndSemantics(unittest.TestCase):
    def test_comments_var_separators_and_precedence(self) -> None:
        src = """
        -- Header comment
        node solve(a, b: int; flag: bool) returns (y: int)
        var
            t1, t2: int; -- grouped var declaration
        let
            -- Precedence: * / % before + -, unary -, -> right-assoc & lower than +
            t1 = -a + b * 2;
            t2 = 1 -> pre(2 -> pre(a));
            y = (if flag then t1 else t2) + (-7 / 2) + (-7 % 3);
        tel;
        """
        # -7 / 2 == -4, -7 % 3 == 2 => offset = -2
        out = pf.run_node(
            src,
            {"a": [10, 20, 30, 40], "b": [3, 4, 5, 6], "flag": [True, False, False, False]},
        )
        # t1 = [-4, -12, -20, -28]
        # t2 = [1, 2, 10, 20]
        # y  = [-4 - 2, 2 - 2, 10 - 2, 20 - 2] = [-6, 0, 8, 18]
        self.assertEqual(out, [-6, 0, 8, 18])

    def test_when_parenthesized_not_sugar(self) -> None:
        src = """
        node solve(x: int, c: bool) returns (y: int)
        let
            a = x when (c);
            b = x when (not c);
            y = merge(c, a + 1, b - 1);
        tel
        """
        out = pf.run_node(src, ([10, 20, 30], [True, False, True]))
        self.assertEqual(out, [11, 19, 31])

    def test_parse_errors(self) -> None:
        bad_sources = [
            "",
            "node solve(x: int) returns () let tel",
            "node solve(x: float) returns (y: int) let y = x; tel",
            "node solve(x: int) returns (y: int) let y = x tel",  # missing ;
            "node solve(x: int) returns (y: int) let y = @x; tel",
            "node solve(x: int) returns (y: int) var z: int; y = x; tel",  # missing let
        ]
        for src in bad_sources:
            with self.assertRaises(pf.PotetoFluxParseError, msg=src):
                pf.parse(src)

    def test_strict_types_and_zero_div(self) -> None:
        # Strict bool != int statically
        with self.assertRaises(pf.PotetoFluxTypeError):
            pf.compile_program("node solve(x: int) returns (b: bool) let b = (x == true); tel")
        with self.assertRaises(pf.PotetoFluxTypeError):
            pf.compile_program("node solve(b: bool) returns (y: int) let y = b + 1; tel")
        with self.assertRaises(pf.PotetoFluxTypeError):
            pf.compile_program("node solve(x: int) returns (y: int) let y = if x then 1 else 2; tel")
        with self.assertRaises(pf.PotetoFluxTypeError):
            pf.compile_program("node solve(x: int) returns (y: int) let y = current(x when x, 0); tel")

        # Strict bool != int on input streams at runtime
        src = "node solve(x: int, b: bool) returns (y: int) let y = if b then x else 0; tel"
        with self.assertRaises(pf.PotetoFluxTypeError):
            pf.run_node(src, ([True], [True]))  # bool passed for int!
        with self.assertRaises(pf.PotetoFluxTypeError):
            pf.run_node(src, ([1], [1]))  # int passed for bool!

        # Guarded division inside `if` does NOT crash when untaken, crashes when taken
        div_src = "node solve(x: int, d: int) returns (y: int) let y = if d == 0 then -1 else x / d; tel"
        self.assertEqual(pf.run_node(div_src, ([10, 10, -7], [0, 2, 2])), [-1, 5, -4])

        bad_div = "node solve(x: int, d: int) returns (y: int) let y = x / d; tel"
        with self.assertRaises(pf.PotetoFluxZeroDivError):
            pf.run_node(bad_div, ([10], [0]))

    def test_name_and_arity_errors(self) -> None:
        with self.assertRaises(pf.PotetoFluxNameError):
            pf.compile_program("node solve(x: int) returns (y: int) let y = z; tel")
        with self.assertRaises(pf.PotetoFluxNameError):
            pf.compile_program("node solve(x: int) returns (y: int) let x = 1; y = x; tel")
        with self.assertRaises(pf.PotetoFluxNameError):
            pf.compile_program("node solve(x: int) returns (y: int) let y = x; y = x + 1; tel")
        with self.assertRaises(pf.PotetoFluxNameError):
            pf.compile_program("node solve(x: int) returns (y: int) let a = x; tel")
        with self.assertRaises(pf.PotetoFluxNameError):
            pf.compile_program(
                "node f(x: int) returns (y: int) let y = x; tel "
                "node f(x: int) returns (y: int) let y = x; tel"
            )
        with self.assertRaises(pf.PotetoFluxTypeError):
            pf.compile_program(
                "node pair(x: int) returns (a: int, b: int) let a = x; b = x + 1; tel "
                "node solve(x: int) returns (y: int) let y = pair(x) + 1; tel"
            )


# ---------------------------------------------------------------------------
# 2. Out-of-Order Topological Sorting & Causality Cycle Detection
# ---------------------------------------------------------------------------


class TestCausalityAndOrdering(unittest.TestCase):
    def test_out_of_order_mutual_cycle_broken_by_pre(self) -> None:
        src = """
        node solve(u: int) returns (z: int)
        let
            z = y + 1;
            y = x * 2;
            x = 0 -> pre(y) + u;
        tel
        """
        # t0: x=0, y=0, z=1
        # t1: x=0+3=3, y=6, z=7
        # t2: x=6+5=11, y=22, z=23
        # t3: x=22+1=23, y=46, z=47
        self.assertEqual(pf.run_node(src, ([10, 3, 5, 1],)), [1, 7, 23, 47])

    def test_simultaneous_mutual_pre_exchange(self) -> None:
        src = """
        node solve(step: int) returns (out: int)
        let
            out = a * 10 + b;
            b = 2 -> pre(a) + step;
            a = 1 -> pre(b) + 1;
        tel
        """
        # t0: a=1, b=2 -> 12
        # t1: a=2+1=3, b=1+4=5 -> 35
        # t2: a=5+1=6, b=3+2=5 -> 65
        # t3: a=5+1=6, b=6+3=9 -> 69
        self.assertEqual(pf.run_node(src, ([0, 4, 2, 3],)), [12, 35, 65, 69])

    def test_instantaneous_self_cycle_rejected(self) -> None:
        src = "node solve(x: int) returns (y: int) let y = y + x; tel"
        with self.assertRaises(pf.PotetoFluxCausalityError):
            pf.compile_program(src)

    def test_instantaneous_mutual_cycle_rejected(self) -> None:
        src = """
        node solve(x: int) returns (y: int)
        let
            a = b + 1;
            b = c + x;
            c = a * 2;
            y = a;
        tel
        """
        with self.assertRaises(pf.PotetoFluxCausalityError):
            pf.compile_program(src)

    def test_instantaneous_clock_carrier_cycle_rejected(self) -> None:
        # Clock carrier `c` depends instantaneously on `out` which uses `current(s, 0)` on `base on c`!
        src = """
        node solve(x: int) returns (out: int)
        let
            c = out > 0;
            u = x when c;
            s = 0 -> pre(u);
            out = current(s, 0);
        tel
        """
        with self.assertRaises(pf.PotetoFluxCausalityError):
            pf.compile_program(src)

    def test_delayed_clock_carrier_feedback_allowed(self) -> None:
        # Same structure as above, EXCEPT `c` uses `pre(out)` — breaks instantaneous cycle!
        src = """
        node solve(x: int) returns (out: int)
        let
            out = current(s, 0);
            s = (0 -> pre(s)) + (x when c);
            c = true -> (pre(out) < 10);
        tel
        """
        # t0: c=T, s=4, out=4
        # t1: c=(4<10)=T, s=4+7=11, out=11
        # t2: c=(11<10)=F, held=11, out=11
        self.assertEqual(pf.run_node(src, ([4, 7, 5],)), [4, 11, 11])

    def test_recursive_node_call_rejected(self) -> None:
        direct = "node f(x: int) returns (y: int) let y = f(x); tel"
        mutual = """
        node f(x: int) returns (y: int) let y = g(x); tel
        node g(x: int) returns (y: int) let y = f(x); tel
        """
        with self.assertRaises(pf.PotetoFluxCausalityError):
            pf.compile_program(direct)
        with self.assertRaises(pf.PotetoFluxCausalityError):
            pf.compile_program(mutual)


# ---------------------------------------------------------------------------
# 3. Static Dependent Clock Calculus (`PotetoFluxClockError`)
# ---------------------------------------------------------------------------


class TestStaticClockCalculus(unittest.TestCase):
    def test_mismatched_base_and_subclock_addition(self) -> None:
        src = """
        node solve(x: int, c: bool) returns (y: int)
        let
            s = x when c;
            y = current(x + s, 0);
        tel
        """
        with self.assertRaises(pf.PotetoFluxClockError):
            pf.compile_program(src)

    def test_mismatched_complementary_subclocks(self) -> None:
        src = """
        node solve(x: int, c: bool) returns (y: int)
        let
            a = x when c;
            b = x when not c;
            y = current(a + b, 0);
        tel
        """
        with self.assertRaises(pf.PotetoFluxClockError):
            pf.compile_program(src)

    def test_distinct_clock_carriers_not_unified(self) -> None:
        # Syntactically distinct variables c1 and c2 define distinct static clocks!
        src = """
        node solve(x: int, c1: bool) returns (y: int)
        let
            c2 = c1;
            a = x when c1;
            b = x when not c2;
            y = merge(c1, a, b);
        tel
        """
        with self.assertRaises(pf.PotetoFluxClockError):
            pf.compile_program(src)

    def test_bad_merge_arguments(self) -> None:
        # Swapped true/false branches
        swapped = """
        node solve(x: int, c: bool) returns (y: int)
        let
            a = x when c;
            b = x when not c;
            y = merge(c, b, a);
        tel
        """
        # Base stream passed as false branch of merge
        base_branch = """
        node solve(x: int, c: bool) returns (y: int)
        let
            a = x when c;
            y = merge(c, a, x);
        tel
        """
        # Non-variable condition in merge
        expr_cond = """
        node solve(x: int, c: bool) returns (y: int)
        let
            a = x when c;
            b = x when not c;
            y = merge(not c, a, b);
        tel
        """
        for bad in (swapped, base_branch, expr_cond):
            with self.assertRaises(pf.PotetoFluxClockError, msg=bad):
                pf.compile_program(bad)

    def test_mismatched_if_branches(self) -> None:
        bad1 = """
        node solve(x: int, c: bool) returns (y: int)
        let
            y = if c then (x when c) else 0;
        tel
        """
        bad2 = """
        node solve(x: int, c: bool) returns (y: int)
        let
            s = x when c;
            y = if c then s else x;
        tel
        """
        for bad in (bad1, bad2):
            with self.assertRaises(pf.PotetoFluxClockError, msg=bad):
                pf.compile_program(bad)

    def test_mismatched_fby_and_helper_args(self) -> None:
        bad_fby = """
        node solve(x: int, c: bool) returns (y: int)
        let
            s = x -> (x when c);
            y = current(s, 0);
        tel
        """
        bad_call = """
        node add2(a: int, b: int) returns (s: int) let s = a + b; tel
        node solve(x: int, c: bool) returns (y: int)
        let
            y = add2(x, x when c);
        tel
        """
        for bad in (bad_fby, bad_call):
            with self.assertRaises(pf.PotetoFluxClockError, msg=bad):
                pf.compile_program(bad)

    def test_nested_when_clock_depth_mismatch(self) -> None:
        # `v` is on `base on valid`, `high` is on `base` -> cannot write `v when high`!
        src = """
        node solve(val: int, valid: bool, high: bool) returns (y: int)
        let
            v = val when valid;
            bad = v when high;
            y = current(current(bad, 0), 0);
        tel
        """
        with self.assertRaises(pf.PotetoFluxClockError):
            pf.compile_program(src)

    def test_current_on_base_or_missing_level_rejected(self) -> None:
        on_base = "node solve(x: int) returns (y: int) let y = current(x, 0); tel"
        missing_level = """
        node solve(val: int, valid: bool, high: bool) returns (y: int)
        let
            v = val when valid;
            h = high when valid;
            deep = v when h;
            y = current(deep, 0);
        tel
        """
        for bad in (on_base, missing_level):
            with self.assertRaises(pf.PotetoFluxClockError, msg=bad):
                pf.compile_program(bad)

    def test_non_base_output_clock_and_cyclic_clock_rejected(self) -> None:
        sub_out = "node solve(x: int, c: bool) returns (y: int) let y = x when c; tel"
        cyclic_ck = """
        node solve(x: int, c: bool) returns (y: int)
        let
            a = a when c;
            y = x;
        tel
        """
        expr_when = "node solve(x: int) returns (y: int) let y = current(x when (x > 0), 0); tel"
        for bad in (sub_out, cyclic_ck, expr_when):
            with self.assertRaises(pf.PotetoFluxClockError, msg=bad):
                pf.compile_program(bad)


# ---------------------------------------------------------------------------
# 4. Initialization Checking (`PotetoFluxInitError`)
# ---------------------------------------------------------------------------


class TestInitializationAnalysis(unittest.TestCase):
    def test_unguarded_pre_variants_rejected(self) -> None:
        bad_programs = [
            "node solve(x: int) returns (y: int) let y = pre(x); tel",
            "node solve(x: int) returns (y: int) let y = pre(x) + 1; tel",
            "node solve(x: int, rst: bool) returns (y: int) let y = if rst then 0 else pre(y) + 1; tel",
            "node solve(x: int) returns (y: int) let y = 0 -> pre(pre(x)); tel",
            "node solve(x: int) returns (y: int) let y = 0 -> (1 -> pre(pre(x))); tel",
            "node solve(x: int) returns (y: int) let y = pre(x) -> 0; tel",
            (
                "node idn(a: int) returns (b: int) let b = a; tel "
                "node solve(x: int) returns (y: int) let y = 0 -> idn(pre(x)); tel"
            ),
            (
                "node solve(x: int, c: bool) returns (y: int) "
                "let v = x when c; y = 0 -> current(pre(v), 0); tel"
            ),
            (
                "node solve(x: int, c: bool) returns (y: int) "
                "let v = x when c; y = 0 -> merge(c, pre(v), 0); tel"
            ),
        ]
        for bad in bad_programs:
            with self.assertRaises(pf.PotetoFluxInitError, msg=bad):
                pf.compile_program(bad)

    def test_valid_factored_pre_and_double_guarded_pre_allowed(self) -> None:
        factored = """
        node solve(x: int) returns (acc: int)
        let
            p = pre(acc);
            acc = 0 -> p + x;
        tel
        """
        self.assertEqual(pf.run_node(factored, ([10, 5, 3, 2],)), [0, 5, 8, 10])

        double_guarded = """
        node solve(x: int) returns (y: int)
        let
            y = 100 -> pre(200 -> pre(x));
        tel
        """
        self.assertEqual(pf.run_node(double_guarded, ([1, 2, 3, 4],)), [100, 200, 1, 2])


# ---------------------------------------------------------------------------
# 5. Nested Sub-Clocks, `current` Semantics & Clocked Sub-Node Isolation
# ---------------------------------------------------------------------------


class TestMultiClockExecution(unittest.TestCase):
    def test_current_captures_tick0_even_under_fby(self) -> None:
        # `0 -> current(v, -1)` must still latch v[0] if c[0] is true!
        src = """
        node solve(x: int, c: bool) returns (y: int)
        let
            v = x when c;
            y = 0 -> current(v, -1);
        tel
        """
        # t0: c=T => v=42 latched, but `0 -> ...` outputs 0
        # t1: c=F => current returns latched 42!
        # t2: c=T => v=99 latched, outputs 99
        self.assertEqual(pf.run_node(src, ([42, 7, 99], [True, False, True])), [0, 42, 99])

    def test_clocked_subnode_isolation_and_base_vs_subclock_sampling(self) -> None:
        src = """
        node tick_counter() returns (n: int)
        let
            n = 1 -> pre(n) + 1;
        tel

        node pair_acc(v: int) returns (s: int, cnt: int)
        let
            s = (0 -> pre(s)) + v;
            cnt = tick_counter();
        tel

        node solve(x: int, c: bool) returns (out_s: int, out_cnt: int)
        let
            (s_t, c_t) = pair_acc(x when c);
            (s_f, c_f) = pair_acc(x when not c);
            out_s = merge(c, s_t, s_f);
            out_cnt = merge(c, c_t, c_f);
        tel
        """
        res = pf.run_node(src, ([10, 5, 20, 7, 30], [True, False, True, False, True]))
        self.assertEqual(res, {"out_s": [10, 5, 30, 12, 60], "out_cnt": [1, 1, 2, 2, 3]})

    def test_helper_sampled_vs_clocked_helper_divergence(self) -> None:
        src = """
        node cnt_up(v: int) returns (y: int)
        let
            y = (0 -> pre(y)) + v;
        tel

        node solve(x: int, c: bool) returns (base_s: int, sub_s: int)
        let
            base_s = current(cnt_up(x) when c, 0);
            sub_s = current(cnt_up(x when c), 0);
        tel
        """
        # x=[1, 2, 3, 4], c=[F, T, F, T]
        # cnt_up(x) on base = [1, 3, 6, 10] -> sampled on c: [3, 10] -> current: [0, 3, 3, 10]
        # cnt_up(x when c) on c = [2, 6] -> current: [0, 2, 2, 6]
        res = pf.run_node(src, ([1, 2, 3, 4], [False, True, False, True]))
        self.assertEqual(res, {"base_s": [0, 3, 3, 10], "sub_s": [0, 2, 2, 6]})

    def test_nested_2level_upsampling_in_reverse_order(self) -> None:
        src = """
        node solve(val: int, valid: bool, high: bool) returns (out: int)
        let
            out = current(mid, -9);
            mid = current(deep, -1);
            deep = (0 -> pre(deep)) + v_hi;
            v_hi = v when h;
            h = high when valid;
            v = val when valid;
        tel
        """
        # t0: valid=F -> -9
        # t1: valid=T, high=F -> deep never ticked => mid=-1 => out=-1
        # t2: valid=T, high=T -> deep=5 => mid=5 => out=5
        # t3: valid=F -> held mid=5 => out=5
        # t4: valid=T, high=F -> held deep=5 => mid=5 => out=5
        # t5: valid=T, high=T -> deep=5+3=8 => mid=8 => out=8
        res = pf.run_node(
            src,
            ([10, 20, 5, 99, 7, 3], [False, True, True, False, True, True], [True, False, True, True, False, True]),
        )
        self.assertEqual(res, [-9, -1, 5, 5, 5, 8])


# ---------------------------------------------------------------------------
# 6. Anti-Bypass `require_clocks` / `require_nested_clocks` & Schema Tests
# ---------------------------------------------------------------------------


class TestAntiBypassAndEvalSchema(unittest.TestCase):
    def test_base_if_bypass_rejected_on_fl02(self) -> None:
        # Functionally equivalent to fl02, but cheats using base-clock `if` instead of `when`/`merge`!
        cheat_fl02 = """
        node solve(x: int, mode: bool) returns (out: int)
        let
            pos = if mode then (0 -> pre(pos)) * 2 + x else (0 -> pre(pos));
            use_plus = true -> pre(next_plus);
            next_plus = if not mode then not use_plus else use_plus;
            neg = if not mode then (0 -> pre(neg)) + (if use_plus then x else -x) else (0 -> pre(neg));
            out = if mode then pos else neg;
        tel
        """
        # Verify it produces the exact right outputs without require_clocks
        task = l4.get_synth_task("fl02_dual_subclock_accumulators")
        raw_res = pf.evaluate_tests(cheat_fl02, task.all_tests, require_clocks=False)
        self.assertTrue(raw_res["passed"], raw_res)

        # MUST be rejected by evaluate_synth (which enforces require_clocks=True)!
        enforced = l4.evaluate_synth("fl02_dual_subclock_accumulators", cheat_fl02)
        self.assertFalse(enforced["passed"])
        self.assertEqual(enforced["error_type"], "PotetoFluxClockError")

    def test_dead_when_decoy_bypass_rejected_on_fl02(self) -> None:
        # Adds a dead unused sub-clocked accumulator while computing `out` on `base`!
        decoy_fl02 = """
        node solve(x: int, mode: bool) returns (out: int)
        let
            dead_sub = (0 -> pre(dead_sub)) + (x when mode);
            pos = if mode then (0 -> pre(pos)) * 2 + x else (0 -> pre(pos));
            use_plus = true -> pre(next_plus);
            next_plus = if not mode then not use_plus else use_plus;
            neg = if not mode then (0 -> pre(neg)) + (if use_plus then x else -x) else (0 -> pre(neg));
            out = if mode then pos else neg;
        tel
        """
        task = l4.get_synth_task("fl02_dual_subclock_accumulators")
        raw_res = pf.evaluate_tests(decoy_fl02, task.all_tests, require_clocks=False)
        self.assertTrue(raw_res["passed"], raw_res)

        enforced = l4.evaluate_synth("fl02_dual_subclock_accumulators", decoy_fl02)
        self.assertFalse(enforced["passed"])
        self.assertEqual(enforced["error_type"], "PotetoFluxClockError")

    def test_depth1_only_solution_rejected_on_fl03_nested_requirement(self) -> None:
        # Uses depth-1 `when valid` only, faking level-2 `high`/`not high` with `if`!
        depth1_fl03 = """
        node solve(val: int, valid: bool, high: bool) returns (out: int)
        let
            v = val when valid;
            h = high when valid;
            prev_hi = if h then v else (0 -> pre(prev_hi));
            prev_lo = if not h then v else (0 -> pre(prev_lo));
            d = if h then v - (0 -> pre(prev_hi)) else v - (0 -> pre(prev_lo));
            out = current(d, 0);
        tel
        """
        task = l4.get_synth_task("fl03_nested_2level_sensor_filter")
        # Confirm it matches all 7 tests functionally
        raw_res = pf.evaluate_tests(depth1_fl03, task.all_tests, require_clocks=True, require_nested_clocks=False)
        self.assertTrue(raw_res["passed"])

        # MUST be rejected by fl03's require_nested_clocks=True!
        enforced = l4.evaluate_synth("fl03_nested_2level_sensor_filter", depth1_fl03)
        self.assertFalse(enforced["passed"])
        self.assertEqual(enforced["error_type"], "PotetoFluxClockError")

    def test_evaluate_tests_schema_wrong_answer_never_none(self) -> None:
        wrong_src = "node solve(sig: bool, rst: bool) returns (cnt: int) let cnt = 0; tel"
        res = l4.evaluate_synth("fl01_rising_edge_watchdog", wrong_src)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_type"], "WrongAnswer")
        self.assertIsNotNone(res["error_message"])
        self.assertIsNotNone(res["first_failure"])
        self.assertEqual(res["first_failure"]["error_type"], "WrongAnswer")

        # Passing result has error_type None
        good_res = l4.evaluate_synth(
            "fl01_rising_edge_watchdog",
            l4.REFERENCE_SOLUTIONS["fl01_rising_edge_watchdog"],
        )
        self.assertTrue(good_res["passed"])
        self.assertIsNone(good_res["error_type"])
        self.assertIsNone(good_res["error_message"])
        self.assertIsNone(good_res["first_failure"])


# ---------------------------------------------------------------------------
# 7. Benchmark Suite Verification: All 42 Synth Tests + Oracles + 6 Traces
# ---------------------------------------------------------------------------


class TestBenchmarkSuite(unittest.TestCase):
    def test_synth_task_structure(self) -> None:
        self.assertEqual(len(l4.SYNTH_TASKS), 6)
        total_tests = 0
        for task in l4.SYNTH_TASKS:
            self.assertEqual(len(task.public_tests), 2, task.id)
            self.assertEqual(len(task.hidden_tests), 5, task.id)
            self.assertEqual(len(task.all_tests), 7, task.id)
            self.assertIn(task.id, l4.REFERENCE_SOLUTIONS)
            prompt = l4.build_synth_prompt(task)
            self.assertIn(task.signature, prompt)
            total_tests += len(task.all_tests)
        self.assertEqual(total_tests, 42)

    def test_all_42_synth_tests_match_reference_and_python_oracles(self) -> None:
        for task in l4.SYNTH_TASKS:
            oracle = ORACLES[task.id]
            for idx, (inp_tuple, expected) in enumerate(task.all_tests):
                oracle_out = oracle(*inp_tuple)
                self.assertTrue(
                    pf.strict_equal(oracle_out, expected),
                    f"Oracle mismatch on {task.id} test #{idx}: {oracle_out!r} != {expected!r}",
                )
            res = l4.evaluate_synth(task.id, l4.REFERENCE_SOLUTIONS[task.id])
            self.assertTrue(res["passed"], f"{task.id} failed: {res}")
            self.assertEqual(res["num_passed"], 7, task.id)
            self.assertEqual(res["num_total"], 7, task.id)

    def test_randomized_reference_vs_oracle_equivalence(self) -> None:
        rng = random.Random(2026)
        for task in l4.SYNTH_TASKS:
            compiled = pf.compile_program(l4.REFERENCE_SOLUTIONS[task.id])
            oracle = ORACLES[task.id]
            for _ in range(20):
                T = rng.randint(1, 18)
                if task.id == "fl01_rising_edge_watchdog":
                    args = (
                        [rng.choice([False, True]) for _ in range(T)],
                        [rng.random() < 0.25 for _ in range(T)],
                    )
                elif task.id == "fl02_dual_subclock_accumulators":
                    args = (
                        [rng.randint(-12, 12) for _ in range(T)],
                        [rng.choice([False, True]) for _ in range(T)],
                    )
                elif task.id == "fl03_nested_2level_sensor_filter":
                    args = (
                        [rng.randint(-20, 20) for _ in range(T)],
                        [rng.choice([False, True]) for _ in range(T)],
                        [rng.choice([False, True]) for _ in range(T)],
                    )
                elif task.id == "fl04_cyclic_protocol_fsm":
                    args = (
                        [rng.choice([0, 1, 2, 3, 5, 8]) for _ in range(T)],
                        [rng.choice([False, True]) for _ in range(T)],
                        [rng.random() < 0.2 for _ in range(T)],
                    )
                elif task.id == "fl05_clocked_sliding_median3":
                    args = (
                        [rng.randint(-15, 25) for _ in range(T)],
                        [rng.choice([False, True]) for _ in range(T)],
                        [rng.random() < 0.25 for _ in range(T)],
                    )
                elif task.id == "fl06_backpressure_rle_expander":
                    args = (
                        [rng.randint(-10, 15) for _ in range(T)],
                        [rng.choice([-1, 0, 1, 2, 3, 4]) for _ in range(T)],
                        [rng.choice([False, True]) for _ in range(T)],
                    )
                else:
                    raise AssertionError(f"Unexpected task {task.id}")

                actual = pf.run_node(compiled, args)
                expected = oracle(*args)
                self.assertTrue(
                    pf.strict_equal(actual, expected),
                    f"Random mismatch on {task.id}: {actual!r} != {expected!r} for {args!r}",
                )

    def test_all_6_trace_tasks(self) -> None:
        self.assertEqual(len(l4.TRACE_TASKS), 6)
        for task in l4.TRACE_TASKS:
            lines = len(task.code.strip().splitlines())
            ticks = len(next(iter(task.input_streams.values())))
            self.assertGreaterEqual(lines, 20, f"{task.id} too short: {lines}")
            self.assertLessEqual(lines, 40, f"{task.id} too long: {lines}")
            self.assertGreaterEqual(ticks, 8, f"{task.id} too few ticks: {ticks}")
            self.assertLessEqual(ticks, 10, f"{task.id} too many ticks: {ticks}")

            actual = pf.run_node(task.code, task.input_streams, func_name=task.func_name)
            self.assertTrue(
                pf.strict_equal(actual, task.expected_output),
                f"{task.id} mismatch: {actual!r} != {task.expected_output!r}",
            )
            prompt = l4.build_trace_prompt(task)
            self.assertIn(task.call_str, prompt)

    def test_spec_worked_examples_run_exactly(self) -> None:
        ex1 = """
        node solve(step: int) returns (out: int)
        let
            out = x * 2;
            x = step + (0 -> pre(x));
        tel
        """
        self.assertEqual(pf.run_node(ex1, ([1, 2, 3, 4],)), [2, 6, 12, 20])

        ex2 = """
        node accum(v: int) returns (s: int)
        let
            s = (0 -> pre(s)) + v;
        tel
        node solve(x: int, sel: bool) returns (out: int)
        let
            a = accum(x when sel);
            b = accum(x when not sel);
            out = merge(sel, a, b);
        tel
        """
        self.assertEqual(
            pf.run_node(ex2, ([10, 5, 20, 7, 30], [True, False, True, False, True])),
            [10, 5, 30, 12, 60],
        )

    def test_verify_all_passes_100_percent(self) -> None:
        report = l4.verify_all()
        self.assertEqual(len(report), 12)
        for tid, info in report.items():
            self.assertTrue(info["passed"], f"verify_all failed on {tid}: {info}")


if __name__ == "__main__":
    unittest.main()
