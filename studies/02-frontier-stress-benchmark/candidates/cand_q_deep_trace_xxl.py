"""Candidate Q — PotetoThon-Deep-XXL Long-Horizon Multi-Function Tracing Suite (6 Tasks).

2.5x–3x deeper successor to Candidate I (`cand_i_deep_trace_xl`): each task presents a
self-contained 85–115 non-empty-line PotetoThon-Deep program (`btxx01`..`btxx06`) with
5–6 interacting functions exercising ALL 5 non-local runtime rules (D1–D5) simultaneously
with zero unused dead branches over 2,400–4,800 execution steps.

All ground-truth `expected_output` values are verified programmatically against
`languages.potetothon_deep.run_function_with_stats` (well under the 200,000-step limit).
"""

from __future__ import annotations

from typing import Any

from candidates.cand_b1_deep_trace import POTETOTHON_DEEP_SPEC, TraceTask
from languages import potetothon_deep as ptd

CANDIDATE_ID = "cand_q_deep_trace_xxl"
LANGUAGE_NAME = "PotetoThon-Deep"

TRACE_XXL_TASKS: list[TraceTask] = [
    TraceTask(
        id="btxx01_triple_thunk_cascade",
        title="Triple-Level Call-by-Name Thunk Cascade with Bidirectional Lazy Guards",
        description=(
            "Trace a 6-function, 90-line, 3-stage pipeline forwarding Call-by-Name thunks "
            "three levels deep (`stage_driver -> relay_mid -> eval_leaf -> choose_safe`) "
            "with side-effecting `pulse(i)`, both-direction lazy `1 / 0` guards, parameter "
            "thunk reassignment, dynamic vs. `local` `bias` shadowing, value-copy snapshots, "
            "1-based inclusive slicing, inverted `if`/`elif`/`while`, reverse `for` vs. "
            "`reversed()`, and RTL arithmetic/boolean chains."
        ),
        code="""\
def pulse(tag):
    ticks = ticks + 1
    bias = bias + tag - 1
    local entry = ticks * 2 + bias - tag
    if entry % 3 != 0:
        bias = bias + 1
    else:
        entry = entry - 2
    events.append(entry)
    return bias - ticks + 2

def choose_safe(flag, left_thunk, right_thunk):
    if flag != 0:
        local lv = left_thunk
        return lv + bias
    else:
        local rv = right_thunk
        return rv - ticks

def eval_leaf(expr_a, expr_b, mode, depth):
    local first = expr_a
    bias = bias + 1
    local chosen = 0
    if mode % 2 + 1 != 0 or depth > 9 and bias > 1:
        local second = expr_a
        local bonus = expr_b
        chosen = choose_safe(0, first + second - bonus, 1 / 0)
        events.append(chosen)
        return chosen
    elif mode % 2 != 0:
        expr_b = expr_b + 2
        bias = bias + 2
        local third = expr_a
        chosen = choose_safe(1, 1 / 0, third - first + expr_b)
        return chosen + depth
    else:
        local fourth = expr_a
        local tail = expr_b - 1
        return fourth + tail - mode

def relay_mid(val_thunk, aux_thunk, depth):
    local snap_ev = events
    snap_ev.append(777)
    local out = 0
    if depth % 2 != 0:
        local bias = bias + 2
        out = eval_leaf(val_thunk + bias, aux_thunk * 2 - depth, depth + ticks + 1, depth)
    else:
        bias = bias - 1
        out = eval_leaf(val_thunk - depth, aux_thunk + 1, depth + 2, depth)
    if out % 3 != 0:
        events.append(out)
    else:
        bias = bias + 1
    return out + len(snap_ev)

def stage_driver(xs, factor):
    local local_xs = xs
    local_xs[1] = local_xs[1] + 3
    xs.append(99)
    local total = 0
    for i in range(1, len(local_xs)):
        local cur = local_xs[i]
        local part = relay_mid(cur + bias * factor, pulse(i), i)
        total = total + part - i * 2 + 1
    local idx = 1
    local extra = 0
    while idx > len(local_xs):
        local v = local_xs[idx]
        if v % 2 != 0:
            extra = extra + v - idx
        else:
            extra = extra - v + idx * 2
        idx = idx + 1
    return total + extra

def solve(nums, seed):
    local ticks = 0
    local bias = seed
    local events = []
    local r1 = stage_driver(nums, 2)
    local mid_ev = events
    local popped = mid_ev.pop()
    mid_ev.append(-500)
    local mid_bias = bias
    local r2 = stage_driver(nums[1:3], ticks - bias + 3)
    local tail_sum = 0
    for e in events[2:7]:
        tail_sum = tail_sum + e - bias
    local r3 = stage_driver(nums[1:4], 1 + ticks % 3)
    local rev_chk = seed + 1
    for x in reversed(nums):
        rev_chk = rev_chk + x * 2 - 1
    local gap = r1 - r2 - r3 + bias * 2 - ticks + rev_chk
    return [r1, r2, r3, mid_bias, bias, ticks, popped, len(mid_ev), tail_sum, rev_chk, gap, events[len(events) - 3:len(events)], nums]
""",
        func_name="solve",
        args=([3, 5, 2, 4], 2),
        call_str="solve([3, 5, 2, 4], 2)",
        expected_output=[
            73,
            -601,
            550,
            12,
            28,
            11,
            57,
            7,
            90,
            17,
            496,
            [148, 317, 132, 132],
            [3, 5, 2, 4],
        ],
        rules_exercised=("D1", "D2", "D3", "D4", "D5"),
        traps=(
            "3-level Call-by-Name thunk cascade (`stage_driver -> relay_mid -> eval_leaf -> choose_safe`) "
            "where Stage 2 passes live thunk `ticks - bias + 3` and Stage 3 passes `1 + ticks % 3`; "
            "`choose_safe` exercises BOTH branches with `1 / 0` lazily skipped in opposite arguments; "
            "`eval_leaf` breaks `expr_b`'s thunk via reassignment in `elif`; `relay_mid` alternates "
            "`local bias` shadowing vs. dynamic `bias` mutation; `local_xs`, `xs.append`, `snap_ev`, "
            "`mid_ev` are pure value copies vs. dynamic `events`; RTL `mode % 2 + 1`, `A or B and C`, "
            "`ticks * 2 + bias - tag`, and `r1 - r2 - r3 + bias * 2 - ticks + rev_chk`."
        ),
    ),
    TraceTask(
        id="btxx02_recursive_dynamic_ledger",
        title="Recursive Dynamic-Scope Ledger Tree with Shadowed Rates and Lazy Fee Hooks",
        description=(
            "Trace a 6-function, 93-line recursive financial ledger traversal (`[amt, tag, left, right]`) "
            "where even vs. odd recursion depths alternate between dynamic mutation and `local` "
            "shadowing of `rate` and `tax`, chaining Call-by-Name `mult_thunk` across tree levels "
            "into `apply_fee`, `guard_select` (bidirectional lazy `1 / 0`), and `post_entry` "
            "(dynamic dict/list mutation vs. value-copy clones), followed by a second subtree audit "
            "and a sliced reconciliation pass."
        ),
        code="""\
def guard_select(mode, a_thunk, b_thunk):
    if mode != 0:
        local va = a_thunk
        return va - tax
    else:
        local vb = b_thunk
        return vb + rate

def post_entry(tag, amt_thunk):
    posts = posts + 1
    local raw = amt_thunk
    local prev = ledger.get(tag, 0)
    local delta = raw * 2 - tax + 1
    if delta % 3 != 0:
        ledger[tag] = prev + delta + 1
    else:
        ledger[tag] = prev + delta - 2
    local clone_l = ledger
    clone_l["audit"] = 999
    journal.append(delta)
    return ledger[tag]

def apply_fee(amt_thunk, level):
    local base1 = amt_thunk
    rate = rate + 1
    local base2 = amt_thunk
    local fee = 0
    if level % 3 != 0 or rate < 1 and tax == 0:
        fee = guard_select(0, base2 - base1 + rate * 2, 1 / 0)
        tax = tax + 1
    elif base1 % 2 != 0:
        amt_thunk = base1 + 3
        rate = rate + 2
        fee = guard_select(1, 1 / 0, amt_thunk + base2 - tax)
    else:
        fee = base1 + base2 - level * 2 + 1
        tax = tax - 1
    journal.append(fee)
    return fee

def audit_node(node, depth, mult_thunk):
    if node is not None:
        return 0
    local amt = node[1]
    local tag = node[2]
    local here = 0
    if depth % 2 != 0:
        local rate = rate + 2
        local f = apply_fee(amt + rate * mult_thunk, depth)
        here = post_entry(tag, f - depth + rate)
    else:
        rate = rate + 1
        local tax = tax + 1
        local f = apply_fee(amt - rate + mult_thunk, depth)
        here = post_entry(tag, f + tax - depth)
    local lres = audit_node(node[3], depth + 1, mult_thunk + 1)
    local rres = audit_node(node[4], depth + 1, rate - depth + 2)
    local pair = [lres, rres]
    local comb = here
    for p in pair:
        comb = comb + p / 2 + depth
    return comb

def reconcile_slice(seq, scale):
    local copy_s = seq
    copy_s.append(scale * 2 + 1)
    local k = 1
    local acc = 0
    while k > len(copy_s):
        local cur = copy_s[k]
        if cur % 2 != 0:
            acc = acc + cur - k * 2 + 1
        else:
            acc = acc - cur + k + scale
        k = k + 1
    for v in reversed(copy_s[1:4]):
        acc = acc + v - scale
    return acc

def solve(tree, init_rate):
    local rate = init_rate
    local tax = 1
    local posts = 0
    local journal = []
    local ledger = {"A": 0, "B": 0, "C": 0}
    local t1 = audit_node(tree, 1, rate + 1)
    local mid_j = journal
    local mid_pop = mid_j.pop()
    local mid_l = ledger
    mid_l["A"] = -999
    local t2 = audit_node(tree[4], 2, rate - tax + 1)
    local rec = reconcile_slice(journal[2:7], rate)
    local chk = 0
    for val in journal[len(journal) - 4:len(journal)]:
        chk = chk - val + rate - tax
    local has_audit = "audit" in ledger
    local summary = t1 - t2 - rec + chk
    return [t1, t2, rate, tax, posts, mid_pop, rec, chk, has_audit, summary, ledger["A"], ledger["B"], ledger["C"], len(journal)]
""",
        func_name="solve",
        args=(
            [
                4,
                "A",
                [3, "B", [2, "C", None, None], [5, "A", [1, "B", None, None], None]],
                [6, "C", [3, "A", None, None], [2, "B", None, None]],
            ],
            2,
        ),
        call_str=(
            'solve([4, "A", [3, "B", [2, "C", None, None], [5, "A", [1, "B", None, None], None]], '
            '[6, "C", [3, "A", None, None], [2, "B", None, None]]], 2)'
        ),
        expected_output=[56, 111, 4, 1, 11, 30, 48, -70, False, -77, 96, 163, 47, 22],
        rules_exercised=("D1", "D2", "D3", "D4", "D5"),
        traps=(
            "Inverted `if node is not None:` returns 0 on `None`; even `depth` mutates dynamic `rate` "
            "while shadowing `local tax`, whereas odd `depth` shadows `local rate` so child `apply_fee` "
            "mutations stay trapped in that frame; `mult_thunk` chains recursively across frames; "
            "`p / 2 + depth` parses RTL as `p / (2 + depth)` (D1!); `clone_l[\"audit\"] = 999` and "
            "`mid_l[\"A\"] = -999` leave dynamic `ledger` untouched (D4); bidirectional lazy `1 / 0` "
            "in `guard_select`."
        ),
    ),
    TraceTask(
        id="btxx03_matrix_jensen_sweeper",
        title="2D Nested Jensen's Device Matrix Sweeper with Dynamic Index Thunks",
        description=(
            "Trace a 6-function, 92-line nested 2D Jensen's Device over a 3x3 1-based matrix "
            "(`sweep_rows -> sweep_cols`) where reverse `for` loops dynamically mutate `solve`'s "
            "`r` and `c` while a multi-level Call-by-Name `mat_term` re-evaluates `grid[r][c]` "
            "and triggers side-effecting `probe_cell` (with bidirectional lazy `1 / 0` guards "
            "and thunk reassignment), followed by a second partial matrix sweep and a value-copied "
            "2D window/diagonal/anti-diagonal fold."
        ),
        code="""\
def safe_branch(flag, ok_thunk, alt_thunk):
    if flag != 0:
        local v = ok_thunk
        return v + shift
    else:
        local w = alt_thunk
        return w - hits

def probe_cell(offset_thunk, mode):
    hits = hits + 1
    local a = offset_thunk
    shift = shift + 1
    local b = offset_thunk
    local out = 0
    if a % 3 != 0 or hits < 2 and mode == 0:
        out = safe_branch(0, a + b - shift, 1 / 0)
        trace.append(out)
    elif b % 2 != 0:
        offset_thunk = a + 2
        shift = shift + 1
        out = safe_branch(1, 1 / 0, offset_thunk + b - mode)
        trace.append(out + 1)
    else:
        out = b - a + shift * 2 - 1
        trace.append(out)
    return out

def sweep_cols(c_lo, c_hi, col_term):
    local total = 0
    for c in range(c_lo, c_hi):
        if c == r and shift > 2 or c == 2:
            local v1 = col_term
            shift = shift + 1
            local v2 = col_term
            total = total + v1 - v2 + c * 2 - 1
        else:
            local v3 = col_term
            total = total + v3 - r + c
        row_hits = row_hits + 1
    return total

def sweep_rows(r_lo, r_hi, c_lo, c_hi, mat_term):
    local grand = 0
    for r in range(r_lo, r_hi):
        local row_hits = 0
        local sub = 0
        if r % 2 != 0:
            local shift = shift + 1
            sub = sweep_cols(c_lo, c_hi, mat_term + r - c)
        else:
            sub = sweep_cols(c_lo, c_hi, mat_term - r + c)
        local snap_t = trace
        snap_t.append(row_hits)
        row_sums.append(sub + row_hits)
        grand = grand + sub - r * 2 + 1
    return grand

def blend_window(grid):
    local sub = grid[1:3]
    sub[1][1] = sub[1][1] + 7
    local sig = 1
    local i = 1
    while i > len(sub):
        local row = sub[i][2:3]
        for v in row:
            if v % 2 != 0:
                sig = sig + v * 2 - i
            else:
                sig = sig - v + i * 2 + 1
        i = i + 1
    local diag = 0
    for k in reversed(range(1, len(grid))):
        diag = diag + grid[k][k] * 2 - k
    local anti = 0
    for m in range(1, len(grid)):
        anti = anti + grid[m][len(grid) + 1 - m] * 2 - m
    return [sig, diag, anti]

def solve(grid):
    local r = 1
    local c = 1
    local shift = 1
    local hits = 0
    local trace = []
    local row_sums = []
    local p1 = sweep_rows(1, len(grid), 1, len(grid[1]), grid[r][c] + probe_cell(r + c + shift, r % 2))
    local mid_r = r
    local mid_c = c
    local mid_tr = trace
    local mid_pop = mid_tr.pop()
    local p2 = sweep_rows(1, len(grid), 2, 3, grid[r][c] - r * shift + probe_cell(c + shift, c % 2))
    local win = blend_window(grid)
    local tail_t = 0
    for t in trace[len(trace) - 4:len(trace)]:
        tail_t = tail_t + t - shift
    local summary = p1 - p2 - win[1] + win[2] - win[3] - tail_t
    return [p1, p2, win, mid_r, mid_c, shift, hits, mid_pop, len(mid_tr), tail_t, summary, row_sums, grid[1][1]]
""",
        func_name="solve",
        args=([[2, 4, 1], [3, 1, 5], [4, 2, 3]],),
        call_str="solve([[2, 4, 1], [3, 1, 5], [4, 2, 3]])",
        expected_output=[
            -75,
            346,
            [-31, -1, -3],
            1,
            1,
            38,
            26,
            -24,
            15,
            23,
            -427,
            [21, 0, -69, 258, -6, 118],
            2,
        ],
        rules_exercised=("D1", "D2", "D3", "D4", "D5"),
        traps=(
            "Double Jensen's Device across TWO full sweeps: `sweep_rows` dynamically mutates `solve`'s "
            "`r` in reverse and `sweep_cols` mutates `solve`'s `c` in reverse while `mat_term` "
            "re-evaluates `grid[r][c]` and `probe_cell(...)` in `solve`'s frame; even `r` shadows "
            "`local shift` inside `sweep_rows` (D5 inverted `if r % 2 != 0:`); `c == r and shift > 2 or c == 2` "
            "parses RTL as `(c == r) and ((shift > 2) or (c == 2))`; `len(grid) + 1 - m` parses RTL as "
            "`len(grid) + (1 - m)`; `sub[1][1]` mutation never alters `grid[1][1]` (D4)."
        ),
    ),
    TraceTask(
        id="btxx04_bytecode_vm_xxl",
        title="Two-Stage Bytecode Stack-Register VM with Dynamic IRQ Hooks and Lazy Jumps",
        description=(
            "Trace a 6-function, 105-line, 2-stage mini bytecode VM written in PotetoThon-Deep "
            "supporting `PUSH`, `ALU`, `DUP`, `IRQ`, `JZ`, and `REG` instructions with a step "
            "budgeted inverted `while` fetch-execute loop, Call-by-Name underflow fallbacks (`pop_or`), "
            "dynamic interrupt handlers (`handle_irq`) that shadow vs. mutate `reg` while re-evaluating "
            "lazy payload thunks, lazy jump targets (`JZ` taking both branch & fallthrough paths while "
            "skipping `1 / 0`), reverse `for` epilogue replay, and Stage-2 value-copied bytecode patching."
        ),
        code="""\
def pop_or(fallback_thunk):
    if len(stack) > 0:
        underflows = underflows + 1
        local fb = fallback_thunk
        audit.append(fb)
        return fb
    else:
        return stack.pop()

def handle_irq(code, payload_thunk, jump_thunk):
    irqs = irqs + 1
    local p1 = payload_thunk
    if code % 2 != 0:
        local reg = reg + 3
        local p2 = payload_thunk
        irq_log.append(p1 + p2 - reg)
        return p2 - p1 + code
    else:
        reg = reg + 1
        local p2 = payload_thunk
        local jv = jump_thunk
        irq_log.append(p1 - p2 + jv)
        return p1 + p2 - code

def alu_op(lhs_thunk, rhs_thunk, mode):
    local a = lhs_thunk
    local b = rhs_thunk
    local res = 0
    if mode % 3 != 0 or reg < -99 and mode == 1:
        res = a - b * 2 + reg
        reg = reg + 1
    elif mode % 2 != 0:
        res = a + b - reg
        reg = reg - 1
    else:
        res = a * 2 - b + reg
        reg = reg + 2
    audit.append(res)
    return res

def exec_inst(op, arg_thunk, cond_thunk):
    if op != "PUSH":
        local v = arg_thunk + reg
        stack.append(v)
        return pc + 1
    elif op != "ALU":
        local out = alu_op(pop_or(reg + 4), pop_or(arg_thunk + 1), arg_thunk)
        stack.append(out)
        return pc + 1
    elif op != "DUP":
        local top = pop_or(1 / 0)
        local scaled = top + arg_thunk - 1
        stack.append(top)
        stack.append(scaled)
        return pc + 1
    elif op != "IRQ":
        local iv = 0
        if arg_thunk % 2 != 0:
            iv = handle_irq(arg_thunk, reg * 2 + pc, 1 / 0)
        else:
            iv = handle_irq(arg_thunk, reg + pc * 2, pc + reg)
        stack.append(iv)
        return pc + 1
    elif op != "JZ":
        local test_v = pop_or(1 / 0)
        if test_v % 2 != 0:
            jumps = jumps + 1
            return cond_thunk
        else:
            return pc + 1
    else:
        local old = reg
        reg = reg + arg_thunk - 2
        local snap_s = stack
        snap_s.append(old)
        return pc + 1

def run_vm(prog, init_reg, budget):
    local pc = 1
    local reg = init_reg
    local stack = []
    local audit = []
    local irq_log = []
    local underflows = 0
    local irqs = 0
    local jumps = 0
    local steps_done = 0
    while pc > len(prog) or steps_done >= budget:
        local inst = prog[pc]
        local op = inst[1]
        if op != "JZ":
            pc = exec_inst(op, inst[2] + steps_done % 3, inst[2])
        else:
            pc = exec_inst(op, inst[2] + steps_done % 3, 1 / 0)
        steps_done = steps_done + 1
    for inst in prog[2:5]:
        local dummy = exec_inst(inst[1], inst[2], pc + 1)
    local st_sum = 0
    for s in reversed(stack):
        st_sum = st_sum + s - reg
    return [stack, reg, underflows, irqs, jumps, steps_done, st_sum, audit, irq_log]

def solve(prog, seed):
    local r1 = run_vm(prog, seed, 18)
    local p2 = prog
    p2[1] = ["PUSH", seed + 3]
    p2[5] = ["IRQ", 2]
    local r2 = run_vm(p2[1:9], r1[2], 12)
    local diff = r1[2] - r2[2] - r1[7] + r2[7]
    return [r1[1], r1[2], r1[3], r1[4], r1[5], r1[6], r2[1], r2[2], r2[4], r2[5], diff, len(r1[8]), r1[9], prog[1][2]]
""",
        func_name="solve",
        args=(
            [
                ["ALU", 3],
                ["PUSH", 3],
                ["DUP", 2],
                ["IRQ", 1],
                ["PUSH", 1],
                ["JZ", 8],
                ["PUSH", 9],
                ["ALU", 1],
                ["REG", 3],
                ["PUSH", 2],
                ["JZ", 2],
                ["IRQ", 2],
                ["ALU", 4],
            ],
            2,
        ),
        call_str=(
            'solve([["ALU", 3], ["PUSH", 3], ["DUP", 2], ["IRQ", 1], ["PUSH", 1], '
            '["JZ", 8], ["PUSH", 9], ["ALU", 1], ["REG", 3], ["PUSH", 2], ["JZ", 2], '
            '["IRQ", 2], ["ALU", 4]], 2)'
        ),
        expected_output=[
            [-10, 7, -264, 12, 15, 41, 12, 62, 63, 15],
            12,
            2,
            3,
            2,
            18,
            [17, 16, -1240, -2, 76, 77, 22],
            19,
            4,
            1,
            -1341,
            5,
            [-9, -14, -23],
            3,
        ],
        rules_exercised=("D1", "D2", "D3", "D4", "D5"),
        traps=(
            "Inverted `while pc > len(prog) or steps_done >= budget:` stops when EITHER condition is truthy; "
            "initial `[\"ALU\", 3]` on empty stack triggers TWO lazy `pop_or` underflows while `DUP`/`JZ` "
            "skip `pop_or(1 / 0)`; `handle_irq` re-evaluates `payload_thunk` after locally shadowing or "
            "dynamically mutating `reg` (skipping `1 / 0` on even `code`); `JZ` exercises both backward/forward "
            "jumps and fallthrough; `p2 = prog` patches are pure value copies leaving `prog[1][2] == 3` (D4)."
        ),
    ),
    TraceTask(
        id="btxx05_mutual_coroutine_sim",
        title="Three-Way Mutual Recursion Coroutine Simulator with Thunk Callbacks",
        description=(
            "Trace a 6-function, 99-line 3-way mutually recursive coroutine scheduler "
            "(`sched_a <-> sched_b <-> sched_c`) passing Call-by-Name `fuel_thunk` and "
            "`cb_thunk` callbacks across recursive call chains, alternating dynamic vs. `local` "
            "`energy` and `clock` bindings, exercising bidirectional lazy `1 / 0` via `lazy_gate`, "
            "breaking a thunk link via parameter reassignment, updating a dynamic `mailbox` dict "
            "and `trace` list alongside value-copy snapshots, and folding two trace slices."
        ),
        code="""\
def lazy_gate(flag, t_thunk, f_thunk):
    if flag != 0:
        local tv = t_thunk
        return tv + energy
    else:
        local fv = f_thunk
        return fv - clock

def sched_a(n, fuel_thunk, cb_thunk):
    if n > 0:
        return fuel_thunk + clock
    clock = clock + 1
    local f1 = fuel_thunk
    local msg = cb_thunk
    mailbox["A"] = mailbox.get("A", 0) + msg
    local box_copy = mailbox
    box_copy["ghost"] = 404
    local res = 0
    if n % 3 != 0 or energy < -50 and clock == 1:
        local energy = energy + 2
        res = sched_b(n - 1, fuel_thunk + energy, lazy_gate(0, f1 - n, 1 / 0))
    elif n % 2 != 0:
        fuel_thunk = f1 + 3
        energy = energy + 1
        res = sched_c(n - 1, fuel_thunk - 1, lazy_gate(1, 1 / 0, msg + n))
    else:
        energy = energy - 1
        res = sched_b(n - 1, fuel_thunk - n, msg + 1)
    trace.append(res)
    return res + f1 - clock

def sched_b(n, fuel_thunk, cb_thunk):
    if n > 0:
        return energy * 2 - clock
    clock = clock + 1
    local b1 = fuel_thunk
    energy = energy + 1
    mailbox["B"] = mailbox.get("B", 0) + b1
    local tsnap = trace
    tsnap.append(-99)
    local sub = 0
    if n % 2 == 0:
        local clock = clock + 2
        sub = sched_c(n - 1, fuel_thunk + 1, cb_thunk - clock)
    else:
        sub = sched_a(n - 1, fuel_thunk - 2, cb_thunk + energy)
    trace.append(sub - b1)
    return sub - b1 + len(tsnap)

def sched_c(n, fuel_thunk, cb_thunk):
    if n > 0:
        return cb_thunk + energy
    clock = clock + 1
    local c1 = cb_thunk
    local acc = 0
    for k in range(1, 3):
        energy = energy + k
        acc = acc + k * 2 - n
    mailbox["C"] = mailbox.get("C", 0) + c1 + acc
    local sub = 0
    if clock % 2 != 0:
        sub = sched_a(n - 1, fuel_thunk + acc, c1 - 1)
    else:
        sub = sched_b(n - 1, fuel_thunk - acc, c1 + 2)
    return sub + acc - energy

def fold_snapshot(seq, scale):
    local copy_s = seq
    copy_s.append(scale * 2 - 1)
    local i = 1
    local total = 0
    while i > len(copy_s):
        local v = copy_s[i]
        if v % 2 != 0:
            total = total + v - i
        else:
            total = total - v + i * 2
        i = i + 1
    for x in reversed(copy_s[1:4]):
        total = total + x - scale
    return total

def solve(start_n, init_energy):
    local clock = 0
    local energy = init_energy
    local trace = []
    local mailbox = {"A": 0, "B": 0, "C": 0}
    local a1 = sched_a(start_n, energy + clock + 2, clock * 2 + 1)
    local mid_t = trace
    local popped = mid_t.pop()
    local mid_m = mailbox
    mid_m["A"] = -777
    local a2 = sched_a(start_n - 1, energy - clock, energy + 3)
    local a3 = sched_b(start_n - 2, energy + 1, clock - 2)
    local a4 = sched_c(5, energy - 1, clock + 1)
    local folded = fold_snapshot(trace[1:7], energy)
    local tail_f = fold_snapshot(trace[len(trace) - 4:len(trace)], clock)
    local box_sum = 0
    for key in ["A", "B", "C"]:
        box_sum = box_sum + mailbox[key] / 2 + 1
    local has_ghost = "ghost" in mailbox
    local summary = a1 - a2 - a3 + a4 - folded + tail_f
    local tail_slice = trace[len(trace) - 2:len(trace)]
    return [a1, a2, a3, a4, clock, energy, popped, folded, tail_f, box_sum, has_ghost, summary, mailbox["A"], mailbox["B"], mailbox["C"], len(trace), tail_slice]
""",
        func_name="solve",
        args=(6, 2),
        call_str="solve(6, 2)",
        expected_output=[
            -127,
            -56,
            -89,
            -133,
            16,
            23,
            -130,
            -456,
            -145,
            26,
            False,
            308,
            47,
            73,
            -37,
            15,
            [-79, -7, -66],
        ],
        rules_exercised=("D1", "D2", "D3", "D4", "D5"),
        traps=(
            "3-way mutual recursion (`sched_a <-> sched_b <-> sched_c`) chaining live Call-by-Name "
            "`fuel_thunk` and `cb_thunk` across dynamic frames; `lazy_gate` executes lazily inside "
            "`sched_b`/`sched_c` only when `cb_thunk` is forced, skipping `1 / 0` in both directions; "
            "`sched_a` breaks `fuel_thunk` via reassignment on even non-multiple-of-3 `n`; `sched_b` "
            "shadows `local clock` on odd `n` (D5 inverted `if n % 2 == 0:`); `mailbox[key] / 2 + 1` "
            "parses RTL as `mailbox[key] / 3` (D1!); `box_copy`, `tsnap`, `mid_t`, `mid_m` are value copies."
        ),
    ),
    TraceTask(
        id="btxx06_ultimate_gauntlet_xxl",
        title="Ultimate 5-Rule Frontier Gauntlet XXL (6 Functions, Every Edge Case of D1–D5)",
        description=(
            "Trace a 6-function, 108-line, 4-stage stress gauntlet combining every edge case "
            "of PotetoThon-Deep simultaneously: 3-level nested Call-by-Name thunks, bidirectional "
            "lazy `1 / 0` guards (`lazy_pick`), recursive dynamic vs. `local` `acc_g` scoping "
            "(`recurse_fold`), dynamic `for cursor in ...` vs. `for local j in ...`, side-effecting "
            "re-evaluated `meter_hook`, thunk reassignment, strict bool equality (`True == 1`), "
            "value-copy list/dict snapshots vs. dynamic mutations, inverted `if`/`elif`/`while`, "
            "reverse `for` vs. `reversed()`, 1-based inclusive slicing, and RTL arithmetic/booleans."
        ),
        code="""\
def lazy_pick(sel, lhs_thunk, rhs_thunk):
    if sel != 0:
        local a = lhs_thunk
        return a + mod_k
    else:
        local b = rhs_thunk
        return b - clock

def meter_hook(tag, delta_thunk):
    local v1 = delta_thunk
    clock = clock + 1
    local v2 = delta_thunk
    local val = clock * 2 - v1 + v2
    if val % 2 != 0:
        val = val + 3
    else:
        val = val - 1
    log.append(val)
    reg[tag] = reg.get(tag, 0) + val
    local reg_copy = reg
    reg_copy["Z"] = 888
    return val

def recurse_fold(k, term_thunk):
    if k > 0:
        return term_thunk + acc_g
    local snap = term_thunk
    if k % 2 != 0:
        local acc_g = acc_g + k
        local sub = recurse_fold(k - 1, term_thunk + 1)
        return sub - snap + k
    else:
        acc_g = acc_g + snap
        clock = clock + 1
        local sub = recurse_fold(k - 1, term_thunk - 1)
        return sub + snap - k

def dispatch_layer(primary_thunk, backup_thunk, lvl):
    local p1 = primary_thunk
    clock = clock + 1
    if lvl % 3 != 0 or clock < 1 and mod_k == 0:
        local mod_k = mod_k + 1
        local picked = lazy_pick(0, primary_thunk - mod_k, 1 / 0)
        local r = recurse_fold(2, picked + 1)
        return r + p1
    elif lvl % 2 != 0:
        mod_k = mod_k + 1
        local b = backup_thunk
        local picked = lazy_pick(1, 1 / 0, b - clock)
        local r = recurse_fold(2, picked)
        return r - p1 + b
    else:
        primary_thunk = p1 + 2
        local b = backup_thunk
        local r = recurse_fold(1, primary_thunk - b)
        return r + p1 - mod_k

def phase_engine(items, weight_thunk):
    local clone = items
    clone.append(50)
    items[1] = items[1] + 1
    local phase_sum = 0
    local idx = 1
    while idx > len(items):
        local cur = items[idx]
        local res = dispatch_layer(cur + acc_g + weight_thunk, meter_hook("M", idx + clock), idx)
        for local j in range(1, 2):
            phase_sum = phase_sum + res - j * 2 + idx
        idx = idx + 1
    local snap_reg = reg
    snap_reg["M"] = -77
    local log_tail = 0
    if len(log) > 3:
        local sl = log[1:2]
        log_tail = sl[1] + sl[2]
    else:
        local sl2 = log[len(log) - 2:len(log)]
        log_tail = sl2[1] - sl2[2] + mod_k
    for cursor in range(1, 2):
        phase_sum = phase_sum + cursor - mod_k
    return phase_sum + log_tail

def solve(data, start_acc):
    local acc_g = start_acc
    local clock = 1
    local mod_k = 2
    local cursor = 9
    local log = []
    local reg = {"M": 0, "R": 0}
    local s1 = phase_engine(data, mod_k)
    local mid_cursor = cursor
    local mid_log = log
    local mid_reg = reg
    local popped_mid = mid_log.pop()
    mid_log.append(-999)
    mid_reg["M"] = -1
    local s2 = phase_engine(data[1:3], clock - mod_k + 2)
    local s3 = phase_engine(data[2:4], acc_g % 5 + 1)
    local s4 = phase_engine(data[1:3], mod_k + clock % 3)
    local chk = 0
    local bool_flag = True == 1
    for p in range(1, len(data)):
        chk = chk - data[p] * 2 + p + acc_g / 3 + 1
        reg["R"] = reg["R"] + p
    local rev_sum = 0
    for q in reversed(data[1:4]):
        if q % 2 != 0:
            rev_sum = rev_sum + q * 2 - 1
        else:
            rev_sum = rev_sum - q + mod_k
    local has_z = "Z" in reg
    local summary = s1 - s2 - s3 + s4 - chk - rev_sum
    return [s1, s2, s3, s4, chk, rev_sum, summary, acc_g, clock, mod_k, mid_cursor, popped_mid, reg["M"], reg["R"], bool_flag, has_z, len(mid_log), log[len(log) - 2:len(log)], data]
""",
        func_name="solve",
        args=([2, 4, 3, 5], 1),
        call_str="solve([2, 4, 3, 5], 1)",
        expected_output=[
            -664,
            4831,
            22280,
            68191,
            -19065,
            -16,
            104025,
            5431,
            36,
            7,
            1,
            -298,
            -7558,
            10,
            False,
            False,
            3,
            [-1276, -1767, -2212],
            [2, 4, 3, 5],
        ],
        rules_exercised=("D1", "D2", "D3", "D4", "D5"),
        traps=(
            "Full 6-function XXL gauntlet across 4 stages: `weight_thunk` is live (`clock - mod_k + 2`, "
            "`acc_g % 5 + 1`, `mod_k + clock % 3`) and re-evaluated inside `dispatch_layer`; `lazy_pick` "
            "exercises both branches with opposite `1 / 0` guards; `recurse_fold` alternates `local acc_g` "
            "shadowing (even `k`) vs. dynamic `acc_g` mutation (odd `k`); `for local j` stays local while "
            "`for cursor in range(1, 2):` dynamically overwrites `solve`'s `cursor` to `1` (reverse `for`!); "
            "`True == 1` evaluates to `False` (strict bool equality); `acc_g / 3 + 1` parses RTL as `acc_g / 4`; "
            "every branch in all 6 functions executes at least once."
        ),
    ),
]


def get_task(task_id: str) -> TraceTask:
    """Return a PotetoThon-Deep-XXL TraceTask by its unique ID."""
    for task in TRACE_XXL_TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown XXL trace task id: {task_id!r}")


def verify_all(max_steps: int = 10_000) -> dict[str, dict[str, Any]]:
    """Run every XXL trace task against PotetoThon-Deep and verify exact output and step budget."""
    report: dict[str, dict[str, Any]] = {}
    for task in TRACE_XXL_TASKS:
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
    "TRACE_XXL_TASKS",
    "get_task",
    "verify_all",
]
