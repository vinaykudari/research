"""Candidate I — PotetoThon-Deep-XL Long-Horizon Multi-Function Tracing Suite (6 Tasks).

3x scaled successor to Candidate B1 (`cand_b1_deep_trace`): each task presents a
self-contained 55–80 line PotetoThon-Deep program (`btx01`..`btx06`) with 4–5
interacting functions exercising ALL 5 non-local runtime rules (D1–D5)
simultaneously over 350–2,200 execution steps.

All ground-truth `expected_output` values are verified programmatically against
`languages.potetothon_deep.run_function_with_stats` (well under 5,000 steps).
"""

from __future__ import annotations

from typing import Any

from candidates.cand_b1_deep_trace import POTETOTHON_DEEP_SPEC, TraceTask
from languages import potetothon_deep as ptd

CANDIDATE_ID = "cand_i_deep_trace_xl"
LANGUAGE_NAME = "PotetoThon-Deep"

TRACE_XL_TASKS: list[TraceTask] = [
    TraceTask(
        id="btx01_nested_thunk_pipeline",
        title="3-Level Call-by-Name Thunk Pipeline with Dynamic Counters and RTL Math",
        description=(
            "Trace a 5-function, 57-line pipeline forwarding Call-by-Name thunks 3 levels "
            "deep (`solve -> stage_run -> mid_relay -> leaf_eval`), mixing live dynamic "
            "mutations (`ticks`, `bias`, `events`), value-copy snapshots, 1-based inclusive "
            "slicing, inverted branches, reverse loops, and RTL arithmetic/boolean chains."
        ),
        code="""\
def pulse(tag):
    ticks = ticks + 1
    bias = bias + tag
    local entry = ticks * 2 + bias
    events.append(entry)
    return bias - ticks + 1

def leaf_eval(expr_a, expr_b, trap_zero, mode):
    local first = expr_a
    bias = bias + 1
    if mode % 2 + 1 == 0 and bias > 4 or mode == 3:
        local second = expr_a
        local bonus = expr_b
        return first + second - bonus
    elif mode < 10:
        return trap_zero + first
    else:
        expr_b = expr_b - 2
        bias = bias + 2
        local third = expr_a
        return third - first + expr_b

def mid_relay(val_thunk, aux_thunk, boom, depth):
    local snap_ev = events
    snap_ev.append(999)
    local out = 0
    if depth == 2:
        local bias = bias + 3
        out = leaf_eval(val_thunk + bias, aux_thunk * 2 - depth, boom, depth)
    else:
        bias = bias - 1
        out = leaf_eval(val_thunk - depth, aux_thunk + 1, boom, depth + 1)
    if out % 3 != 0:
        events.append(out)
    return out + len(snap_ev)

def stage_run(xs, factor):
    xs[1] = xs[1] + 2
    local total = 0
    for i in range(1, len(xs)):
        local cur = xs[i]
        local part = mid_relay(cur + bias * factor, pulse(i), 1 / 0, i)
        total = total + part - i
    local idx = 1
    local extra = 0
    while idx > len(xs):
        extra = extra + xs[idx] - idx
        idx = idx + 1
    return total + extra

def solve(nums, seed):
    local ticks = 0
    local bias = seed
    local events = []
    local base = 2
    local r1 = stage_run(nums, base)
    local mid_ev = events
    local mid_bias = bias
    local r2 = stage_run(nums[1:2], ticks + 1)
    local gap = r1 - r2 - bias * 2 + ticks
    return [r1, r2, mid_bias, bias, ticks, len(mid_ev), events[1:4], gap, nums]
""",
        func_name="solve",
        args=([3, 5, 2], 1),
        call_str="solve([3, 5, 2], 1)",
        expected_output=[87, 208, 9, 14, 5, 4, [6, 16, 33, 60], -23, [3, 5, 2]],
        rules_exercised=("D1", "D2", "D3", "D4", "D5"),
        traps=(
            "3-level Call-by-Name thunk forwarding (`stage_run -> mid_relay -> leaf_eval`) where "
            "`factor` in Stage 2 is itself the thunk `ticks + 1`; `pulse(i)` re-runs lazily only "
            "when `expr_b` is forced; `mid_relay` shadows `bias` locally when `depth != 2` (D5!) "
            "and mutates dynamic `bias` when `depth == 2`; `1 / 0` guarded by inverted `elif mode < 10:`; "
            "value-copy `xs`/`snap_ev`/`mid_ev` vs dynamic `events`; RTL `ticks * 2 + bias`, "
            "`mode % 2 + 1`, `A and B or C`, `r1 - r2 - bias * 2 + ticks`."
        ),
    ),
    TraceTask(
        id="btx02_dynamic_recursive_tree",
        title="Recursive Dynamic-Scope Tree Walk with Partial Shadowing and Value-Copy Clones",
        description=(
            "Trace a recursive binary-tree walk (`[val, left, right]` with 1-based indexing) "
            "where even vs. odd depths alternate between dynamic mutation and `local` shadowing "
            "of `drift` and `scale`, combined with 2-level Call-by-Name hooks and value-copy clones."
        ),
        code="""\
def score_hook(bonus_thunk, guard_thunk):
    visited = visited + 1
    local s1 = bonus_thunk
    drift = drift + 1
    local s2 = bonus_thunk
    if s1 % 2 == 0 and visited < 10 or s2 < 0:
        trail.append(s1 + s2)
        return s2 - s1 + drift
    elif visited < 99:
        return guard_thunk
    else:
        trail.append(s1)
        return s1 * 2 - drift

def clone_digest(lst, delta):
    local copy_l = lst
    copy_l.append(delta)
    if len(copy_l) < 2:
        copy_l[1] = copy_l[1] + 5
    local k = 1
    local acc = 0
    while k > len(copy_l):
        acc = acc + copy_l[k] - k * 2 + 1
        k = k + 1
    return acc

def walk(node, depth, weight_thunk):
    if node is not None:
        return 0
    local v = node[1]
    local here = 0
    if depth % 2 == 0:
        local drift = drift + 2
        here = score_hook(v + drift * weight_thunk, 1 / 0)
    else:
        drift = drift + 1
        local scale = scale - 1
        here = score_hook(v - drift + weight_thunk, 1 / 0)
    local left_res = walk(node[2], depth + 1, weight_thunk + 1)
    local right_res = walk(node[3], depth + 1, scale + depth)
    local kids = [left_res, right_res]
    local comb = here
    for c in kids:
        comb = comb + c - depth
    return comb

def solve(tree, init_drift):
    local drift = init_drift
    local scale = 4
    local visited = 0
    local trail = []
    local total = walk(tree, 2, scale)
    local snap = trail
    local popped = snap.pop()
    local digest = clone_digest(trail, drift)
    local chk = 0
    for x in trail[2:len(trail)]:
        chk = chk - x + drift
    local summary = total - digest - chk + scale
    return [total, drift, scale, visited, popped, digest, chk, summary, trail]
""",
        func_name="solve",
        args=([4, [3, [2, None, None], [5, None, None]], [6, None, None]], 2),
        call_str="solve([4, [3, [2, None, None], [5, None, None]], [6, None, None]], 2)",
        expected_output=[-147, 4, 4, 5, 36, 11, -88, -242, [-7, 71, -12, -23, 36]],
        rules_exercised=("D1", "D2", "D3", "D4", "D5"),
        traps=(
            "Inverted `if node is not None:` returns 0 on `None`; `walk` starts at EVEN depth 2, "
            "which takes `else:` (D5!), dynamically mutating `solve`'s `drift` while shadowing "
            "`local scale`; depth 3 (odd) takes `if`, shadowing `local drift` so depth-4 leaves "
            "mutate depth-3's frame rather than `solve`'s `drift`; `weight_thunk` chains across "
            "recursive frames into `score_hook`; `snap.pop()` and `clone_digest` do not mutate `trail` (D4)."
        ),
    ),
    TraceTask(
        id="btx03_double_jensen_matrix",
        title="2D Nested Jensen's Device Over 1-Based Matrix with Dynamic Indices",
        description=(
            "Trace a nested 2D Jensen's Device (`sum_rows -> sum_cols`) where both row index `r` "
            "and column index `c` are dynamically mutated in `solve`'s frame by reverse `for` "
            "loops while a 2-level Call-by-Name thunk `mat_term` reads `grid[r][c]` and invokes "
            "a side-effecting `cell_bias` helper."
        ),
        code="""\
def cell_bias(offset_thunk):
    hits = hits + 1
    local a = offset_thunk
    shift = shift + 1
    local b = offset_thunk
    if a % 2 + 1 == 0:
        trace.append(a + shift)
    else:
        trace.append(b - hits)
    return a + b - shift

def sum_cols(c_lo, c_hi, col_term, skip_guard):
    local total = 0
    for c in range(c_lo, c_hi):
        if c == r and shift > 2 or c == 1:
            local v1 = col_term
            shift = shift + 1
            local v2 = col_term
            total = total + v1 - v2 + c
        elif c < 50:
            total = total + skip_guard
        else:
            total = total + col_term
        row_hits = row_hits + 1
    return total

def sum_rows(r_lo, r_hi, c_lo, c_hi, mat_term):
    local grand = 0
    for r in range(r_lo, r_hi):
        local row_hits = 0
        local sub = sum_cols(c_lo, c_hi, mat_term + r - c, 1 / 0)
        local row_snap = trace
        row_snap.append(row_hits)
        row_sums.append(sub + row_hits)
        grand = grand + sub - r
    return grand

def slice_fold(grid):
    local sub = grid[1:2]
    sub[1][1] = sub[1][1] + 10
    local sig = 1
    local i = 1
    while i > len(sub):
        local row = sub[i][2:3]
        for v in row:
            sig = sig * 2 + v - i
        i = i + 1
    return sig

def solve(grid):
    local r = 1
    local c = 1
    local shift = 1
    local hits = 0
    local trace = []
    local row_sums = []
    local p1 = sum_rows(1, len(grid), 1, len(grid[1]), grid[r][c] + cell_bias(r + c))
    local mid_r = r
    local mid_c = c
    local mid_trace = trace
    local p2 = sum_rows(1, 2, 2, 3, grid[r][c] - r * shift + c)
    local sig = slice_fold(grid)
    return [p1, p2, sig, mid_r, mid_c, shift, hits, len(mid_trace), row_sums, grid[1][1]]
""",
        func_name="solve",
        args=([[2, 4, 1], [3, 1, 5]],),
        call_str="solve([[2, 4, 1], [3, 1, 5]])",
        expected_output=[-9, -42, 50, 1, 1, 18, 10, 10, [7, -7, -34, -1], 2],
        rules_exercised=("D1", "D2", "D3", "D4", "D5"),
        traps=(
            "Double Jensen's Device: `sum_rows` mutates `solve`'s `r` in reverse and `sum_cols` "
            "mutates `solve`'s `c` in reverse while `mat_term` re-evaluates `grid[r][c]` and "
            "`cell_bias(r + c)` inside `solve`; `c == r and shift > 2 or c == 1` parses RTL as "
            "`(c == r) and ((shift > 2) or (c == 1))` and runs body when FALSY (D1+D5); "
            "`elif c < 50:` is skipped as truthy avoiding `1 / 0`; `sub[1][1] = ...` does not "
            "mutate `grid` (D4); 1-based inclusive slices `grid[1:2]` and `sub[i][2:3]`."
        ),
    ),
    TraceTask(
        id="btx04_state_machine_bytecode",
        title="Bytecode Stack-Register VM Interpreter with Lazy Hooks and Dynamic Audit",
        description=(
            "Trace a 5-function mini stack/register VM written in PotetoThon-Deep executing a "
            "10-op instruction list via inverted `while` and reverse `for`, using Call-by-Name "
            "`pop_safe` fallbacks (exercising both normal pops and lazy underflow fallbacks), "
            "lazy arithmetic thunks, dynamic `stack`/`reg`/`audit`, and value-copy program slicing."
        ),
        code="""\
def pop_safe(fallback_thunk):
    if len(stack) > 0:
        underflows = underflows + 1
        local fb = fallback_thunk
        audit.append(fb)
        return fb
    else:
        return stack.pop()

def apply_arith(lhs_thunk, rhs_thunk, mode):
    local a = lhs_thunk
    local b = rhs_thunk
    local res = 0
    if mode % 3 != 0 and reg > -20 or mode == 9:
        res = a - b * 2 + reg
        reg = reg + 1
    elif mode % 2 == 0:
        res = a + b - reg
        reg = reg - 1
    else:
        res = a * 2 - b + reg
        reg = reg + 2
    audit.append(res)
    return res

def exec_op(op, arg_thunk):
    if op != "PUSH":
        local v = arg_thunk + reg
        stack.append(v)
        return v
    elif op != "ADD":
        local out = apply_arith(pop_safe(reg + 3), pop_safe(arg_thunk), arg_thunk)
        stack.append(out)
        return out
    elif op != "REG":
        local old = reg
        reg = reg * 2 - arg_thunk
        local tmp = stack
        tmp.append(old)
        return reg
    elif op != "DUP":
        local top = pop_safe(1 / 0)
        local scaled = top * arg_thunk - 1
        stack.append(top)
        stack.append(scaled)
        return scaled
    else:
        local popped = pop_safe(reg + 5)
        local mixed = popped + pc - arg_thunk
        stack.append(mixed)
        return mixed

def run_vm(prog, init_reg):
    local pc = 1
    local reg = init_reg
    local stack = []
    local audit = []
    local underflows = 0
    local last = 0
    while pc > len(prog):
        local inst = prog[pc]
        last = exec_op(inst[1], inst[2] + pc)
        pc = pc + 1
    for inst in prog[2:4]:
        last = exec_op(inst[1], inst[2])
    return [stack, reg, underflows, last, audit]

def solve(prog, seed):
    local r1 = run_vm(prog, seed)
    local p2 = prog
    p2[1] = ["PUSH", seed + 4]
    local r2 = run_vm(p2[1:4], r1[2])
    local final_val = r1[4] - r2[4] - r1[2] + r2[2]
    return [r1, r2, final_val, prog[1][2]]
""",
        func_name="solve",
        args=(
            [
                ["MIX", 2],
                ["PUSH", 3],
                ["DUP", 2],
                ["ADD", 1],
                ["REG", 3],
                ["PUSH", 2],
                ["ADD", 2],
                ["MIX", 1],
                ["PUSH", 4],
                ["ADD", 4],
            ],
            2,
        ),
        call_str=(
            'solve([["MIX", 2], ["PUSH", 3], ["DUP", 2], ["ADD", 1], ["REG", 3], '
            '["PUSH", 2], ["ADD", 2], ["MIX", 1], ["PUSH", 4], ["ADD", 4]], 2)'
        ),
        expected_output=[
            [[-1000, -1000, -1], -4, 1, -1, [7, 33, 134, -1008, -1000]],
            [[17, 17, -3], -6, 0, -3, [9, 17]],
            -8,
            2,
        ],
        rules_exercised=("D1", "D2", "D3", "D4", "D5"),
        traps=(
            "Inverted `if op != \"PUSH\":` matches when `op == \"PUSH\"`; initial `[\"MIX\", 2]` on "
            "an empty stack triggers `pop_safe(reg + 5)` underflow lazily (D3+D5), while `DUP` on "
            "non-empty stack skips `pop_safe(1 / 0)` lazily; `apply_arith` forces `lhs_thunk` before "
            "`rhs_thunk`; `arg_thunk` is `inst[2] + pc`; `tmp = stack` and `p2 = prog` are pure "
            "value copies (D4); reverse `for` replays `prog[2:4]`."
        ),
    ),
    TraceTask(
        id="btx05_mutual_recursion_thunks",
        title="Mutual Recursion with Side-Effecting Thunks and Value-Copy Dict Snapshots",
        description=(
            "Trace mutually recursive `dispatch <-> ping <-> pong` functions forwarding "
            "Call-by-Name thunks across recursive frames, updating a dynamically scoped dict "
            "`counts` while mutating value-copy dict clones (`dcopy`, `c_snap`), plus a "
            "post-pass state summarizer using 1-based inclusive slicing and RTL arithmetic."
        ),
        code="""\
def bump_dict(label, val_thunk):
    hops = hops + 1
    local cur = counts.get(label, 0)
    local inc = val_thunk
    counts[label] = cur + inc
    local dcopy = counts
    dcopy["ghost"] = 999
    return counts[label]

def ping(n, energy_thunk, guard_thunk):
    if n > 0:
        return energy_thunk + hops
    local e1 = energy_thunk
    flux = flux + 1
    local rec = bump_dict("P", energy_thunk - n)
    local out = 0
    if n % 2 == 0 and flux > 3 or n == 1:
        local bias = bias + 2
        out = pong(n - 1, energy_thunk + bias, guard_thunk)
    elif n < 50:
        out = guard_thunk
    else:
        bias = bias - 1
        out = pong(n - 1, energy_thunk - 1, guard_thunk)
    return out + e1 - rec

def pong(n, energy_thunk, guard_thunk):
    if n > 0:
        return flux * 2 - bias
    local rec = bump_dict("Q", n * 2 + 1)
    flux = flux + 2
    history.append(flux + rec)
    if n % 3 != 0:
        energy_thunk = energy_thunk + 1
        return dispatch(n - 1, energy_thunk, 1 / 0)
    else:
        return ping(n - 1, energy_thunk - n, guard_thunk)

def dispatch(n, carry_thunk, boom):
    local acc = 0
    for k in range(1, 2):
        flux = flux + k
        local hsnap = history
        hsnap.append(-k)
        acc = acc + k * 2 - bias
    local sub = ping(n, carry_thunk + flux, boom)
    return sub - acc + len(history)

def summarize_hist(seq, factor):
    local copy_s = seq
    copy_s.append(factor)
    local acc = 0
    local idx = 1
    while idx > len(copy_s):
        acc = acc + copy_s[idx] - idx * 2 + factor
        idx = idx + 1
    return acc

def solve(start_n, init_flux):
    local flux = init_flux
    local bias = 2
    local hops = 0
    local history = []
    local counts = {"P": 0, "Q": 0}
    local ans1 = dispatch(start_n, flux + bias, 1 / 0)
    local ans2 = ping(start_n - 1, flux - bias, 1 / 0)
    local c_snap = counts
    c_snap["P"] = -1
    local has_ghost = "ghost" in counts
    local h_sum = summarize_hist(history[1:2], bias)
    return [ans1, ans2, flux, bias, hops, counts["P"], counts["Q"], has_ghost, h_sum, history]
""",
        func_name="solve",
        args=(4, 1),
        call_str="solve(4, 1)",
        expected_output=[18, -107, 17, 0, 7, 59, 18, False, 29, [16, 25, 34]],
        rules_exercised=("D1", "D2", "D3", "D4", "D5"),
        traps=(
            "Mutual recursion `dispatch -> ping -> pong -> dispatch/ping` chaining Call-by-Name "
            "`energy_thunk` through dynamic `flux` and `bias`; in `pong`, `n % 3 == 0` satisfies "
            "inverted `if n % 3 != 0:` (D5!), breaking the thunk link via `energy_thunk = energy_thunk + 1` "
            "(D3) before calling `dispatch`; `dcopy[\"ghost\"] = 999`, `c_snap[\"P\"] = -1`, and "
            "`copy_s.append` leave `counts` and `history` unchanged (D4); RTL `flux * 2 - bias` and `n * 2 + 1`."
        ),
    ),
    TraceTask(
        id="btx06_grand_gauntlet_xl",
        title="Grand 5-Rule Frontier Gauntlet XL (Multi-Stage Thunks, Dynamic Recursion, RTL)",
        description=(
            "Trace a 73-line, 5-function multi-stage gauntlet exercising every PotetoThon-Deep "
            "trap simultaneously: 2-level lazy thunks, recursive dynamic vs. `local` scoping, "
            "value-copy dict/list snapshots vs. dynamic in-place mutation, inverted `if`/`elif`/"
            "`while`, reverse `for`, 1-based inclusive slicing, and compound RTL expressions."
        ),
        code="""\
def meter(tag, delta_thunk):
    local v1 = delta_thunk
    clock = clock + 1
    local v2 = delta_thunk
    local val = clock * 2 - v1 + v2
    log.append(val)
    reg[tag] = reg.get(tag, 0) + val
    return val

def reduce_step(k, term_thunk):
    if k > 0:
        return term_thunk + acc_g
    local snap = term_thunk
    if k % 2 == 0:
        local acc_g = acc_g + k
        local sub = reduce_step(k - 1, term_thunk + 1)
        return sub - snap + k
    else:
        acc_g = acc_g + snap
        clock = clock + 1
        local sub = reduce_step(k - 1, term_thunk - 1)
        return sub + snap - k

def relay_op(primary_thunk, backup_thunk, boom_thunk, lvl):
    local p1 = primary_thunk
    clock = clock + 1
    if lvl == 2 and clock > 3 or lvl == 3:
        local mod_k = mod_k + 1
        local r = reduce_step(2, primary_thunk - mod_k)
        return r + p1
    elif lvl < 20:
        return boom_thunk + p1
    else:
        mod_k = mod_k + 1
        local b = backup_thunk
        local r = reduce_step(1, b - clock)
        return r - p1 + b

def run_phase(items, weight_thunk):
    local clone = items
    clone.append(50)
    items[1] = items[1] + 1
    local phase_sum = 0
    local idx = 1
    while idx > len(items):
        local cur = items[idx]
        local res = relay_op(cur + acc_g * weight_thunk, meter("M", idx + clock), 1 / 0, idx)
        for j in range(1, 2):
            phase_sum = phase_sum + res - j * 2 + idx
        idx = idx + 1
    local snap_reg = reg
    snap_reg["M"] = -77
    local log_tail = 0
    if len(log) < 2:
        local sl = log[1:2]
        log_tail = sl[1] + sl[2]
    return phase_sum + log_tail

def solve(data, start_acc):
    local acc_g = start_acc
    local clock = 1
    local mod_k = 2
    local log = []
    local reg = {"M": 0, "R": 0}
    local s1 = run_phase(data, mod_k)
    local mid_log = log
    local mid_reg = reg
    local popped_mid = mid_log.pop()
    mid_log.append(-999)
    mid_reg["M"] = -1
    local s2 = run_phase(data[1:2], clock - mod_k + 2)
    local chk = 0
    for p in range(1, len(data)):
        chk = chk - data[p] * 2 + p + acc_g
        reg["R"] = reg["R"] + p
    local summary = s1 - s2 - chk + clock
    return [s1, s2, chk, summary, acc_g, clock, mod_k, popped_mid, reg["M"], reg["R"], len(mid_log), log, data]
""",
        func_name="solve",
        args=([2, 4, 3], 1),
        call_str="solve([2, 4, 3], 1)",
        expected_output=[140, 111, -424, -384, 43, 11, 4, -55, -308, 6, 1, [-55, -253], [2, 4, 3]],
        rules_exercised=("D1", "D2", "D3", "D4", "D5"),
        traps=(
            "Full 5-rule gauntlet: `run_phase` Stage 2 passes live thunk `clock - mod_k + 2` as "
            "`weight_thunk`, forwarded into `relay_op` and recursive `reduce_step`; `reduce_step` "
            "alternates `local acc_g` shadowing (odd `k`, via inverted `if k % 2 == 0:`) with "
            "dynamic `acc_g` mutation (even `k`); `meter` evaluates `delta_thunk` before and after "
            "mutating `clock`; `clone`, `items`, `snap_reg`, `mid_log`, `mid_reg` are all pure "
            "value copies (D4); RTL arithmetic/booleans and inverted `if`/`elif`/`while` + reverse `for`."
        ),
    ),
]


def get_task(task_id: str) -> TraceTask:
    """Return a TraceTask by its unique ID."""
    for task in TRACE_XL_TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown XL trace task id: {task_id!r}")


def verify_all(max_steps: int = 5_000) -> dict[str, dict[str, Any]]:
    """Run every XL trace task against PotetoThon-Deep and verify exact output and step budget."""
    report: dict[str, dict[str, Any]] = {}
    for task in TRACE_XL_TASKS:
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
    "CANDIDATE_ID",
    "LANGUAGE_NAME",
    "POTETOTHON_DEEP_SPEC",
    "TraceTask",
    "TRACE_XL_TASKS",
    "get_task",
    "verify_all",
]
