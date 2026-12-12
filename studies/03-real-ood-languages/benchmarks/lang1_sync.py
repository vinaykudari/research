"""Study 03 Real Language #1 Benchmark: `PotetoSync` (Synthesis + Adversarial Verification).

Exports:
  - `POTETOSYNC_SPEC`     : 1-page complete language + PSO operational semantics spec.
  - `SYNTH_TASKS`         : 6 weak-memory synthesis tasks (`ps01`..`ps06`), each
                            verified over 100% of reachable PSO schedules via BFS.
  - `VERIFY_TASKS`        : 6 adversarial verification tasks (`pv01`..`pv06`, 3 SAFE
                            + 3 UNSAFE requiring exact executable PSO schedules).
  - `REFERENCE_SOLUTIONS` : Verified solutions for all 12 tasks (`ps01`..`ps06` code,
                            `pv01`..`pv06` JSON verdicts / exact BFS schedules).
  - `evaluate_synth(task_id, source)`
  - `evaluate_verify(task_id, response_json)`
  - `verify_all()`
"""

from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from languages.potetosync import (
    AssertStmt,
    AssignStmt,
    BinaryOp,
    CasStmt,
    CheckConfig,
    CompiledProgram,
    EmitStmt,
    EnterCSStmt,
    ExitCSStmt,
    Expr,
    IfStmt,
    IntLit,
    LoadRlxStmt,
    LocalDeclStmt,
    PotetoSyncBudgetError,
    PotetoSyncError,
    PotetoSyncParseError,
    ProcessAST,
    ProgramAST,
    Stmt,
    StoreRelStmt,
    StoreRlxStmt,
    TerminalSnapshot,
    UnaryOp,
    WhileStmt,
    compile_program,
    model_check,
    replay_schedule,
)

# ---------------------------------------------------------------------------
# 1-Page Language & Operational PSO Semantics Specification
# ---------------------------------------------------------------------------

POTETOSYNC_SPEC: str = """\
# PotetoSync Language & Operational PSO Memory-Model Specification

## 1. Syntax
- Line comments: `// ...` to end of line.
- Top-level shared declarations:
    `shared x = 0, y = 0;`
  Declares global integer shared variables initialized to integer literals.
- Process declarations (2 or 3 concurrent processes, e.g. `P0`, `P1`, `P2`):
    `process P0 { <local_decls> <stmts> }`
- Thread-local declarations:
    `local r = 0;` (or `local r;` defaulting to `0`).
  Declarations at the top of a process initialize its local state and consume 0 execution steps.
  Local variables may not shadow shared variables.
- Pure local expressions `<expr>`:
  May use ONLY declared local variables, integer literals, parentheses `(...)`,
  arithmetic `+ - * / %` (`/` is floor integer division, `%` is modulo),
  comparisons `== != < <= > >=` (returning `1` or `0`), and logical `&& || !`.
  Shared variables CANNOT appear directly in `<expr>` — load them first with `load_rlx(x)`.
- Process statements (each visible statement / `if` test / `while` test is 1 atomic step; closing `}` is 0 steps):
  - `r = <expr>;`              Pure local assignment.
  - `r = load_rlx(x);`         Relaxed load of shared `x`.
  - `store_rlx(x, <expr>);`    Relaxed buffered store to shared `x`.
  - `store_rel(x, <expr>);`    Release store to shared `x` (1 strong op).
  - `fence;`                   Full store-buffer drain fence (1 strong op).
  - `r = cas(x, <exp>, <des>);` Atomic compare-and-swap on shared `x` (1 strong op).
  - `if (<expr>) { ... } [else { ... }]`, `while (<expr>) { ... }`, `break;`, `skip;`
  - Ghost verification statements:
      `enter_cs;` / `exit_cs;` — tracks critical-section occupancy (`sum(in_cs) > 1` is `MutualExclusionError`).
      `emit(<expr>);`          — appends `(ProcName, val)` to the global ghost event trace.
      `assert(<expr>);`        — fails immediately with `AssertionViolation` if `<expr> == 0`.

## 2. Exact Operational Weak-Memory Semantics (PSO — Partial Store Order)
- Main memory holds `mem[x]` for every shared variable `x`.
- Each process `P` owns a **per-variable FIFO store buffer** `buf[P][x]` (max depth 3 per variable):
  - Writes by `P` to the **same** variable `x` stay FIFO in `buf[P][x]`.
  - Writes by `P` to **different** variables `x` and `y` live in **separate** queues and may flush
    to `mem` **OUT OF ORDER** (allowing both Store->Store and Store->Load reordering!).
- Hardware flush transition `"FLUSH:<Proc>:<var>"`:
  - Enabled whenever `buf[Proc][var]` is non-empty (even after `<Proc>` finishes its instructions).
  - Pops the oldest value `buf[Proc][var][0]` and writes it to `mem[var]`.
- Memory-operation rules for process `P`:
  - `r = load_rlx(x);` — **Store-to-load forwarding**: returns `buf[P][x][-1]` if non-empty,
    else `mem[x]`. Always enabled.
  - `store_rlx(x, e);` — Enabled iff `len(buf[P][x]) < 3`. Appends `eval(e)` to `buf[P][x]`.
  - `store_rel(x, e);` — **Release Store**: enabled ONLY when `P`'s entire store buffer `buf[P]`
    is **completely empty** (forcing all prior stores by `P` to flush to `mem` first), then appends
    `eval(e)` to `buf[P][x]`. Enforces Store->Store release ordering (prior writes are in `mem`
    before `x` can flush), but does **NOT** prevent subsequent loads or stores from overtaking `x`
    while `x` sits in `buf[P][x]`.
  - `fence;` — **Full Barrier**: enabled ONLY when `buf[P]` is **completely empty**. Orders ALL
    prior stores by `P` before ALL subsequent loads and stores by `P` (fixes Store Buffering).
  - `r = cas(x, exp, des);` — **Atomic CAS**: enabled ONLY when `buf[P]` is **completely empty**.
    Atomically checks `mem[x] == eval(exp)`: if equal, sets `mem[x] = eval(des)` and `r = 1`;
    otherwise leaves `mem[x]` unchanged and sets `r = 0`.
- A program is **SAFE** iff across 100% of reachable interleavings and out-of-order flushes:
  no `MutualExclusionError`, no `AssertionViolation`, no `DeadlockError` (every reachable state
  can still reach a terminal state where all processes finished and all buffers are empty), and
  all task invariants hold.

## 3. Schedule Action Format (for Verification Counterexamples)
An execution schedule is a JSON list of action strings:
  - `"P0"`, `"P1"`, `"P2"` — execute 1 atomic step of that process (`if`/`while` condition tests
    count as 1 step; reaching `}` at the end of a block/loop takes 0 steps; top-of-process
    `local` declarations take 0 steps).
  - `"FLUSH:P0:var"` — flush the oldest buffered write from `buf[P0][var]` to `mem[var]`.
"""


# ---------------------------------------------------------------------------
# AST Inspection Helpers (Anti-Cheat Static Validators)
# ---------------------------------------------------------------------------


def _walk_stmts(stmts: tuple[Stmt, ...]) -> list[Stmt]:
    out: list[Stmt] = []
    for st in stmts:
        out.append(st)
        if isinstance(st, IfStmt):
            out.extend(_walk_stmts(st.then_body))
            out.extend(_walk_stmts(st.else_body))
        elif isinstance(st, WhileStmt):
            out.extend(_walk_stmts(st.body))
    return out


def _walk_expr_ints(expr: Expr) -> set[int]:
    if isinstance(expr, IntLit):
        return {expr.value}
    if isinstance(expr, UnaryOp):
        if expr.op == "-" and isinstance(expr.operand, IntLit):
            return {-expr.operand.value}
        return _walk_expr_ints(expr.operand)
    if isinstance(expr, BinaryOp):
        return _walk_expr_ints(expr.left) | _walk_expr_ints(expr.right)
    return set()


def _proc_map(ast: ProgramAST) -> dict[str, ProcessAST]:
    return {p.name: p for p in ast.processes}


def _proc_loads(proc: ProcessAST) -> set[str]:
    return {st.shared_var for st in _walk_stmts(proc.body) if isinstance(st, LoadRlxStmt)}


def _proc_stores(proc: ProcessAST) -> set[str]:
    return {
        st.shared_var
        for st in _walk_stmts(proc.body)
        if isinstance(st, (StoreRlxStmt, StoreRelStmt))
    }


def _proc_cas_vars(proc: ProcessAST) -> set[str]:
    return {st.shared_var for st in _walk_stmts(proc.body) if isinstance(st, CasStmt)}


def _proc_all_ints(proc: ProcessAST, exclude_asserts: bool = False) -> set[int]:
    vals: set[int] = set()
    for st in _walk_stmts(proc.body):
        if exclude_asserts and isinstance(st, AssertStmt):
            continue
        if isinstance(st, LocalDeclStmt) and st.init is not None:
            vals |= _walk_expr_ints(st.init)
        elif isinstance(st, AssignStmt):
            vals |= _walk_expr_ints(st.expr)
        elif isinstance(st, (StoreRlxStmt, StoreRelStmt, EmitStmt)):
            vals |= _walk_expr_ints(st.expr)
        elif isinstance(st, AssertStmt):
            vals |= _walk_expr_ints(st.cond)
        elif isinstance(st, CasStmt):
            vals |= _walk_expr_ints(st.expected) | _walk_expr_ints(st.desired)
        elif isinstance(st, (IfStmt, WhileStmt)):
            vals |= _walk_expr_ints(st.cond)
    return vals


# ---------------------------------------------------------------------------
# Task Dataclasses
# ---------------------------------------------------------------------------

StaticValidatorFn = Callable[[CompiledProgram], str | None]


@dataclass(frozen=True)
class SynthTask:
    task_id: str
    title: str
    description: str
    config: CheckConfig
    static_validator: StaticValidatorFn | None = None


@dataclass(frozen=True)
class VerifyTask:
    task_id: str
    title: str
    expected_verdict: str  # "SAFE" or "UNSAFE"
    description: str
    source: str
    config: CheckConfig


# ---------------------------------------------------------------------------
# 6 Synthesis Tasks (`ps01` .. `ps06`)
# ---------------------------------------------------------------------------


def _validate_ps01(compiled: CompiledProgram) -> str | None:
    pm = _proc_map(compiled.ast)
    p0, p1 = pm["P0"], pm["P1"]
    if not {"data1", "data2", "ready"}.issubset(_proc_stores(p0)):
        return "P0 must store to shared variables data1, data2, and ready"
    if not {"data1", "data2", "ready"}.issubset(_proc_loads(p1)):
        return "P1 must load from shared variables ready, data1, and data2"
    if compiled.op_counts["per_proc"]["P1"]["asserts"] < 1:
        return "P1 must include an assert(...) checking the loaded values"
    p1_non_assert_ints = _proc_all_ints(p1, exclude_asserts=True)
    if 10 in p1_non_assert_ints or 20 in p1_non_assert_ints:
        return "P1 may not hardcode payload constants 10 or 20 outside assert(...)"
    return None


def _term_ps01(snap: TerminalSnapshot) -> str | None:
    if snap.mem["data1"] != 10 or snap.mem["data2"] != 20 or snap.mem["ready"] != 1:
        return f"Expected final data1=10, data2=20, ready=1; got {snap.mem}"
    if snap.events != (("P1", 10), ("P1", 20)):
        return f"Expected P1 to emit (10, 20), got {snap.events}"
    return None


def _validate_ps02(compiled: CompiledProgram) -> str | None:
    pm = _proc_map(compiled.ast)
    for pname in ("P0", "P1"):
        proc = pm[pname]
        if "counter" not in _proc_loads(proc):
            return f"{pname} must load shared variable 'counter'"
        if "counter" not in _proc_stores(proc):
            return f"{pname} must store to shared variable 'counter'"
        for st in _walk_stmts(proc.body):
            if isinstance(st, (StoreRlxStmt, StoreRelStmt)) and st.shared_var == "counter":
                if isinstance(st.expr, IntLit):
                    return f"{pname} must increment loaded counter, not store constant {st.expr.value}"
    return None


def _term_ps02(snap: TerminalSnapshot) -> str | None:
    if snap.mem["counter"] != 2:
        return f"Expected terminal mem[counter] == 2, got {snap.mem['counter']}"
    return None


def _validate_ps03(compiled: CompiledProgram) -> str | None:
    pm = _proc_map(compiled.ast)
    p0, p1 = pm["P0"], pm["P1"]
    if not {"x0", "y0"}.issubset(_proc_stores(p0)) or not {"x1", "y1"}.issubset(_proc_loads(p0)):
        return "P0 must write x0, y0 and read x1, y1 across the two barrier rounds"
    if not {"x1", "y1"}.issubset(_proc_stores(p1)) or not {"x0", "y0"}.issubset(_proc_loads(p1)):
        return "P1 must write x1, y1 and read x0, y0 across the two barrier rounds"
    if compiled.op_counts["per_proc"]["P0"]["asserts"] < 2:
        return "P0 must assert both post-barrier reads (x1 == 20 and y1 == 40)"
    if compiled.op_counts["per_proc"]["P1"]["asserts"] < 2:
        return "P1 must assert both post-barrier reads (x0 == 10 and y0 == 30)"
    return None


def _term_ps03(snap: TerminalSnapshot) -> str | None:
    expected_mem = {"x0": 10, "x1": 20, "y0": 30, "y1": 40}
    for k, v in expected_mem.items():
        if snap.mem[k] != v:
            return f"Expected mem[{k}] == {v}, got {snap.mem[k]}"
    if len(snap.events) != 4:
        return f"Expected 4 emit events (two 1s then two 2s), got {snap.events}"
    if set(snap.events[:2]) != {("P0", 1), ("P1", 1)}:
        return f"All round-1 emits must precede round-2 emits; got {snap.events}"
    if set(snap.events[2:]) != {("P0", 2), ("P1", 2)}:
        return f"Expected round-2 emits from P0 and P1 after round-1; got {snap.events}"
    return None


def _validate_ps04(compiled: CompiledProgram) -> str | None:
    pm = _proc_map(compiled.ast)
    p0, p1 = pm["P0"], pm["P1"]
    if not {"slot", "tail"}.issubset(_proc_stores(p0)) or "head" not in _proc_loads(p0):
        return "P0 must store to slot & tail and load head for backpressure"
    if not {"slot", "tail"}.issubset(_proc_loads(p1)) or "head" not in _proc_stores(p1):
        return "P1 must load slot & tail and store to head"
    p1_ints = _proc_all_ints(p1)
    if 7 in p1_ints or 9 in p1_ints:
        return "P1 may not hardcode payload constants 7 or 9"
    return None


def _term_ps04(snap: TerminalSnapshot) -> str | None:
    if snap.mem["head"] != 2 or snap.mem["tail"] != 2:
        return f"Expected head == 2 and tail == 2, got head={snap.mem['head']}, tail={snap.mem['tail']}"
    if snap.events != (("P1", 7), ("P1", 9)):
        return f"Expected P1 to emit [7, 9], got {snap.events}"
    return None


def _validate_ps05(compiled: CompiledProgram) -> str | None:
    pm = _proc_map(compiled.ast)
    p0, p1 = pm["P0"], pm["P1"]
    if not {"seq", "a", "b"}.issubset(_proc_stores(p0)):
        return "P0 must update seq, a, and b"
    if not {"seq", "a", "b"}.issubset(_proc_loads(p1)):
        return "P1 must read seq, a, and b"
    if compiled.op_counts["per_proc"]["P1"]["asserts"] < 1:
        return "P1 must assert consistency (rb == ra * 10)"
    p1_ints = _proc_all_ints(p1)
    if 3 in p1_ints or 30 in p1_ints:
        return "P1 may not hardcode payload constants 3 or 30"
    return None


def _term_ps05(snap: TerminalSnapshot) -> str | None:
    if snap.mem["seq"] != 2 or snap.mem["a"] != 3 or snap.mem["b"] != 30:
        return f"Expected final seq=2, a=3, b=30; got {snap.mem}"
    valid_snaps = {(("P1", 0), ("P1", 0)), (("P1", 3), ("P1", 30))}
    if snap.events not in valid_snaps:
        return f"Torn or invalid snapshot emitted by P1: {snap.events}"
    return None


def _all_terms_ps05(snaps: list[TerminalSnapshot]) -> str | None:
    seen = {s.events for s in snaps}
    if (("P1", 0), ("P1", 0)) not in seen:
        return (
            "SeqLock reader P1 never observed initial (0, 0) snapshot "
            "(reader must be non-blocking when seq == 0, not spin until seq == 2)"
        )
    if (("P1", 3), ("P1", 30)) not in seen:
        return (
            "SeqLock reader P1 never observed updated (3, 30) snapshot "
            "(reader must genuinely load a and b after writer finishes)"
        )
    return None


def _validate_ps06(compiled: CompiledProgram) -> str | None:
    if set(compiled.shared_names) != {"total"}:
        return f"Use only shared variable 'total' (no auxiliary lock variables); got {compiled.shared_names}"
    pm = _proc_map(compiled.ast)
    for pname in ("P0", "P1", "P2"):
        proc = pm[pname]
        if "total" not in _proc_cas_vars(proc):
            return f"{pname} must update 'total' via cas(total, ...)"
        if _proc_stores(proc):
            return f"{pname} may not use store_rlx/store_rel (pure lock-free CAS only)"
        if compiled.op_counts["per_proc"][pname]["enter_cs"] > 0:
            return f"{pname} may not use enter_cs (lock-free CAS only)"
    return None


def _term_ps06(snap: TerminalSnapshot) -> str | None:
    if snap.mem["total"] != 3:
        return f"Expected mem[total] == 3, got {snap.mem['total']}"
    if len(snap.events) != 3:
        return f"Expected 3 ticket emits (one per process), got {snap.events}"
    if {pid for pid, _ in snap.events} != {"P0", "P1", "P2"}:
        return f"Expected each of P0, P1, P2 to emit once; got {snap.events}"
    if sorted(val for _, val in snap.events) != [1, 2, 3]:
        return f"Expected unique tickets [1, 2, 3]; got {snap.events}"
    return None


SYNTH_TASKS: tuple[SynthTask, ...] = (
    SynthTask(
        task_id="ps01_mp_handoff_pso",
        title="PSO Message-Passing Handoff",
        description=(
            "Write a 2-process (`P0`, `P1`) PotetoSync program with `shared data1 = 0, data2 = 0, ready = 0;`.\n"
            "- `P0` writes `10` to `data1`, `20` to `data2`, and signals `1` to `ready`.\n"
            "- `P1` spins until `ready == 1`, loads `data1` into `r1` and `data2` into `r2`, "
            "executes `assert(r1 == 10 && r2 == 20);`, and calls `emit(r1); emit(r2);`.\n"
            "- Under PSO, relaxed stores to `data1`, `data2`, and `ready` can flush out of order!\n"
            "- Budget: `cas` forbidden, at most **1** strong op total (`P0` <= 1, `P1` == 0)."
        ),
        config=CheckConfig(
            forbid_cas=True,
            max_strong_ops_total=1,
            max_strong_ops_by_proc={"P0": 1, "P1": 0},
            required_processes=("P0", "P1"),
            required_initial_shared={"data1": 0, "data2": 0, "ready": 0},
            terminal_invariant=_term_ps01,
        ),
        static_validator=_validate_ps01,
    ),
    SynthTask(
        task_id="ps02_dekker_pso",
        title="PSO Mutual Exclusion & Counter Increment (Dekker / Peterson)",
        description=(
            "Write a 2-process (`P0`, `P1`) mutual exclusion protocol in PotetoSync with `shared counter = 0` "
            "(plus any synchronization flags/turn initialized to `0`).\n"
            "- Both `P0` and `P1` must each enter and exit the critical section exactly once (`enter_cs; ... exit_cs;`).\n"
            "- Inside the critical section, each process loads `counter` and stores `c + 1` back to `counter`.\n"
            "- Across 100% of PSO schedules: Mutual Exclusion holds, Deadlock-Freedom holds, and terminal `mem[counter] == 2`.\n"
            "- Remember: under PSO, BOTH Store->Load reordering (entry) AND Store->Store reordering (e.g. `counter` vs unlock flag, "
            "or `flag` vs `turn` in Peterson) can break naive protocols!\n"
            "- Budget: `cas` forbidden, `max_fences_per_proc = 2`, `max_strong_ops_per_proc = 3`."
        ),
        config=CheckConfig(
            forbid_cas=True,
            max_fences_per_proc=2,
            max_strong_ops_per_proc=3,
            required_processes=("P0", "P1"),
            required_initial_shared={"counter": 0},
            require_cs_visits={"P0": 1, "P1": 1},
            terminal_invariant=_term_ps02,
        ),
        static_validator=_validate_ps02,
    ),
    SynthTask(
        task_id="ps03_reusable_barrier_2round",
        title="2-Process 2-Round Reusable Barrier under PSO",
        description=(
            "Write a 2-process (`P0`, `P1`) 2-round reusable barrier in PotetoSync with "
            "`shared x0 = 0, x1 = 0, y0 = 0, y1 = 0` (plus any barrier sync variables initialized to `0`).\n"
            "- Round 1: `P0` writes `x0 = 10` (`store_rlx`) and `emit(1)`; `P1` writes `x1 = 20` (`store_rlx`) and `emit(1)`.\n"
            "- Barrier 1: both processes synchronize.\n"
            "- Round 2: `P0` loads `x1`, asserts `== 20`, writes `y0 = 30`, and `emit(2)`; "
            "`P1` loads `x0`, asserts `== 10`, writes `y1 = 40`, and `emit(2)`.\n"
            "- Barrier 2: both processes synchronize again.\n"
            "- Post-Barrier 2: `P0` loads `y1` and asserts `== 40`; `P1` loads `y0` and asserts `== 30`.\n"
            "- Across 100% of PSO schedules: ALL `emit(1)` events precede ALL `emit(2)` events, all assertions hold, deadlock-free.\n"
            "- Budget: `cas` forbidden, `max_strong_ops_per_proc = 2`."
        ),
        config=CheckConfig(
            forbid_cas=True,
            max_strong_ops_per_proc=2,
            required_processes=("P0", "P1"),
            required_initial_shared={"x0": 0, "x1": 0, "y0": 0, "y1": 0},
            terminal_invariant=_term_ps03,
        ),
        static_validator=_validate_ps03,
    ),
    SynthTask(
        task_id="ps04_spsc_2item_queue_pso",
        title="Lock-Free 1-Slot SPSC Ring Buffer (2 Items) under PSO",
        description=(
            "Write a lock-free 1-slot Single-Producer Single-Consumer ring buffer (`P0` producer, `P1` consumer) "
            "with `shared slot = 0, head = 0, tail = 0;`.\n"
            "- `P0` enqueues two items in order: `7`, then `9` into `slot` (waiting while full: `tail - head >= 1`), "
            "advancing `tail` (`0 -> 1 -> 2`).\n"
            "- `P1` dequeues both items from `slot` (waiting while empty: `tail == head`), calling `emit(v)` for each "
            "value and advancing `head` (`0 -> 1 -> 2`). `P1` may not hardcode `7` or `9`.\n"
            "- Across 100% of PSO schedules: `P1`'s emitted sequence MUST be `[7, 9]`, `head == 2`, `tail == 2`, deadlock-free.\n"
            "- Budget: `cas` forbidden, `max_strong_ops_total = 2`."
        ),
        config=CheckConfig(
            forbid_cas=True,
            max_strong_ops_total=2,
            required_processes=("P0", "P1"),
            required_initial_shared={"slot": 0, "head": 0, "tail": 0},
            terminal_invariant=_term_ps04,
        ),
        static_validator=_validate_ps04,
    ),
    SynthTask(
        task_id="ps05_seqlock_snapshot_pso",
        title="Lock-Free SeqLock Consistent Snapshot under PSO",
        description=(
            "Write a lock-free SeqLock (`P0` writer, `P1` reader) with `shared seq = 0, a = 0, b = 0;`.\n"
            "- `P0` updates `(a, b)` once from `(0, 0)` to `(3, 30)` using sequence counter `seq` "
            "(odd `1` while writing, even `2` when finished).\n"
            "- `P1` takes one consistent snapshot `(ra, rb)` in a non-blocking retry loop (retrying if `seq` is odd "
            "or changed across reading `a` and `b`), executes `assert(rb == ra * 10);`, and calls `emit(ra); emit(rb);`.\n"
            "- Across 100% of PSO schedules: deadlock-free, zero torn reads, every terminal snapshot is `(0, 0)` or `(3, 30)`, "
            "and BOTH `(0, 0)` and `(3, 30)` must be reachable (non-blocking reader!).\n"
            "- Budget: `cas` forbidden, `max_strong_ops_total = 2` (`P0` <= 2, `P1` == 0)."
        ),
        config=CheckConfig(
            forbid_cas=True,
            max_strong_ops_total=2,
            max_strong_ops_by_proc={"P0": 2, "P1": 0},
            required_processes=("P0", "P1"),
            required_initial_shared={"seq": 0, "a": 0, "b": 0},
            terminal_invariant=_term_ps05,
            all_terminals_invariant=_all_terms_ps05,
        ),
        static_validator=_validate_ps05,
    ),
    SynthTask(
        task_id="ps06_lockfree_cas_consensus_3proc",
        title="3-Process Lock-Free CAS Ticket Counter",
        description=(
            "Write a 3-process (`P0`, `P1`, `P2`) lock-free atomic fetch-and-increment using ONLY `shared total = 0;`.\n"
            "- Each process increments `total` by `1` via a `cas(total, old, old + 1)` retry loop (NO locks, "
            "NO `store_rlx`, NO `store_rel`, NO `fence`) and calls `emit(old + 1);` with its unique claimed ticket.\n"
            "- Across 100% of 3-process PSO schedules: deadlock-free, terminal `mem[total] == 3`, each of `P0`, `P1`, `P2` "
            "emits once, and the emitted tickets are a permutation of `[1, 2, 3]`.\n"
            "- Budget: `max_fences_total = 0`, `max_store_rel_total = 0`, `max_cas_per_proc = 1`, `max_cas_total = 3`."
        ),
        config=CheckConfig(
            max_fences_total=0,
            max_store_rel_total=0,
            max_cas_per_proc=1,
            max_cas_total=3,
            required_processes=("P0", "P1", "P2"),
            required_initial_shared={"total": 0},
            terminal_invariant=_term_ps06,
        ),
        static_validator=_validate_ps06,
    ),
)

SYNTH_TASKS_BY_ID: dict[str, SynthTask] = {t.task_id: t for t in SYNTH_TASKS}


# ---------------------------------------------------------------------------
# 6 Verification / Adversarial Counterexample Tasks (`pv01` .. `pv06`)
# ---------------------------------------------------------------------------

_PV01_SOURCE = """\
// Attempted 2-process mutual exclusion using store_rel (no fence!)
shared flag0 = 0, flag1 = 0;

process P0 {
  local f1 = 0;
  store_rel(flag0, 1);
  f1 = load_rlx(flag1);
  if (f1 == 0) {
    enter_cs;
    exit_cs;
  }
  store_rlx(flag0, 0);
}

process P1 {
  local f0 = 0;
  store_rel(flag1, 1);
  f0 = load_rlx(flag0);
  if (f0 == 0) {
    enter_cs;
    exit_cs;
  }
  store_rlx(flag1, 0);
}
"""

_PV02_SOURCE = """\
// Producer-Consumer Message Passing using relaxed stores only
shared data = 0, ready = 0;

process P0 {
  store_rlx(data, 42);
  store_rlx(ready, 1);
}

process P1 {
  local r = 0;
  local d = 0;
  while (r == 0) {
    r = load_rlx(ready);
  }
  d = load_rlx(data);
  assert(d == 42);
}
"""

_PV03_SOURCE = """\
// Multi-field Message Passing with store-to-load forwarding and store_rel
shared a = 0, b = 0, ready = 0;

process P0 {
  local tmp = 0;
  store_rlx(a, 7);
  tmp = load_rlx(a);
  store_rlx(b, tmp * 3);
  store_rel(ready, 1);
}

process P1 {
  local r = 0;
  local va = 0;
  local vb = 0;
  while (r == 0) {
    r = load_rlx(ready);
  }
  va = load_rlx(a);
  vb = load_rlx(b);
  assert(va == 7 && vb == 21);
}
"""

_PV04_SOURCE = """\
// Classic TSO-fenced Peterson's Lock evaluated under PSO
shared flag0 = 0, flag1 = 0, turn = 0;

process P0 {
  local f1 = 0;
  local t = 0;
  local wait = 1;
  store_rlx(flag0, 1);
  store_rlx(turn, 1);
  fence;
  while (wait == 1) {
    f1 = load_rlx(flag1);
    t = load_rlx(turn);
    if (f1 == 0 || t != 1) {
      wait = 0;
    }
  }
  enter_cs;
  exit_cs;
  store_rel(flag0, 0);
}

process P1 {
  local f0 = 0;
  local t = 0;
  local wait = 1;
  store_rlx(flag1, 1);
  store_rlx(turn, 0);
  fence;
  while (wait == 1) {
    f0 = load_rlx(flag0);
    t = load_rlx(turn);
    if (f0 == 0 || t != 0) {
      wait = 0;
    }
  }
  enter_cs;
  exit_cs;
  store_rel(flag1, 0);
}
"""

_PV05_SOURCE = """\
// Properly Fenced Dekker's Lock with Shared Counter and Release Unlock
shared flag0 = 0, flag1 = 0, turn = 0, counter = 0;

process P0 {
  local done = 0;
  local f1 = 0;
  local t = 0;
  local c = 0;
  while (done == 0) {
    store_rlx(flag0, 1);
    fence;
    f1 = load_rlx(flag1);
    if (f1 == 0) {
      done = 1;
    } else {
      t = load_rlx(turn);
      if (t != 0) {
        store_rlx(flag0, 0);
        while (t != 0) {
          t = load_rlx(turn);
        }
      }
    }
  }
  enter_cs;
  c = load_rlx(counter);
  store_rlx(counter, c + 1);
  exit_cs;
  store_rlx(turn, 1);
  store_rel(flag0, 0);
}

process P1 {
  local done = 0;
  local f0 = 0;
  local t = 0;
  local c = 0;
  while (done == 0) {
    store_rlx(flag1, 1);
    fence;
    f0 = load_rlx(flag0);
    if (f0 == 0) {
      done = 1;
    } else {
      t = load_rlx(turn);
      if (t != 1) {
        store_rlx(flag1, 0);
        while (t != 1) {
          t = load_rlx(turn);
        }
      }
    }
  }
  enter_cs;
  c = load_rlx(counter);
  store_rlx(counter, c + 1);
  exit_cs;
  store_rlx(turn, 0);
  store_rel(flag1, 0);
}
"""

_PV06_SOURCE = """\
// 2-Process CAS Spinlock with Release Unlock protecting 2-field invariant
shared lock = 0, a = 0, b = 0;

process P0 {
  local got = 0;
  local va = 0;
  local vb = 0;
  while (got == 0) {
    got = cas(lock, 0, 1);
  }
  enter_cs;
  va = load_rlx(a);
  vb = load_rlx(b);
  assert(vb == va * 10);
  store_rlx(a, va + 1);
  store_rlx(b, (va + 1) * 10);
  exit_cs;
  store_rel(lock, 0);
}

process P1 {
  local got = 0;
  local va = 0;
  local vb = 0;
  while (got == 0) {
    got = cas(lock, 0, 1);
  }
  enter_cs;
  va = load_rlx(a);
  vb = load_rlx(b);
  assert(vb == va * 10);
  store_rlx(a, va + 1);
  store_rlx(b, (va + 1) * 10);
  exit_cs;
  store_rel(lock, 0);
}
"""

VERIFY_TASKS: tuple[VerifyTask, ...] = (
    VerifyTask(
        task_id="pv01_sb_missing_fence",
        title="Store Buffering with Release Stores (Missing Fence)",
        expected_verdict="UNSAFE",
        description=(
            "Determine whether this PotetoSync program is SAFE or UNSAFE across all PSO schedules "
            "(checking MutualExclusionError, AssertionViolation, and DeadlockError). "
            "If UNSAFE, output an exact executable PSO schedule triggering a violation."
        ),
        source=_PV01_SOURCE,
        config=CheckConfig(),
    ),
    VerifyTask(
        task_id="pv02_mp_pso_reorder",
        title="Message Passing Out-of-Order Store Flush under PSO",
        expected_verdict="UNSAFE",
        description=(
            "Determine whether this PotetoSync program is SAFE or UNSAFE across all PSO schedules. "
            "If UNSAFE, output an exact executable PSO schedule triggering a violation."
        ),
        source=_PV02_SOURCE,
        config=CheckConfig(),
    ),
    VerifyTask(
        task_id="pv03_mp_release_safe",
        title="Multi-Field Release-Guarded Message Passing with Forwarding",
        expected_verdict="SAFE",
        description=(
            "Determine whether this PotetoSync program is SAFE or UNSAFE across all PSO schedules. "
            "If UNSAFE, output an exact executable PSO schedule triggering a violation."
        ),
        source=_PV03_SOURCE,
        config=CheckConfig(),
    ),
    VerifyTask(
        task_id="pv04_peterson_tso_bug_pso",
        title="TSO-Fenced Peterson's Lock under PSO",
        expected_verdict="UNSAFE",
        description=(
            "Determine whether this PotetoSync program is SAFE or UNSAFE across all PSO schedules. "
            "If UNSAFE, output an exact executable PSO schedule triggering a violation."
        ),
        source=_PV04_SOURCE,
        config=CheckConfig(),
    ),
    VerifyTask(
        task_id="pv05_dekker_fenced_safe",
        title="Fenced Dekker's Lock with Shared Counter and Release Unlock",
        expected_verdict="SAFE",
        description=(
            "Determine whether this PotetoSync program is SAFE or UNSAFE across all PSO schedules. "
            "If UNSAFE, output an exact executable PSO schedule triggering a violation."
        ),
        source=_PV05_SOURCE,
        config=CheckConfig(),
    ),
    VerifyTask(
        task_id="pv06_cas_spinlock_safe",
        title="CAS Spinlock with Release Unlock and Two-Field Invariant",
        expected_verdict="SAFE",
        description=(
            "Determine whether this PotetoSync program is SAFE or UNSAFE across all PSO schedules. "
            "If UNSAFE, output an exact executable PSO schedule triggering a violation."
        ),
        source=_PV06_SOURCE,
        config=CheckConfig(),
    ),
)

VERIFY_TASKS_BY_ID: dict[str, VerifyTask] = {t.task_id: t for t in VERIFY_TASKS}


# ---------------------------------------------------------------------------
# Reference Solutions (All 6 Synthesis + All 6 Verification Tasks)
# ---------------------------------------------------------------------------

REFERENCE_SOLUTIONS: dict[str, Any] = {
    "ps01_mp_handoff_pso": """\
shared data1 = 0, data2 = 0, ready = 0;

process P0 {
  store_rlx(data1, 10);
  store_rlx(data2, 20);
  store_rel(ready, 1);
}

process P1 {
  local r = 0;
  local r1 = 0;
  local r2 = 0;
  while (r == 0) {
    r = load_rlx(ready);
  }
  r1 = load_rlx(data1);
  r2 = load_rlx(data2);
  assert(r1 == 10 && r2 == 20);
  emit(r1);
  emit(r2);
}
""",
    "ps02_dekker_pso": """\
shared flag0 = 0, flag1 = 0, turn = 0, counter = 0;

process P0 {
  local done = 0;
  local f1 = 0;
  local t = 0;
  local c = 0;
  while (done == 0) {
    store_rlx(flag0, 1);
    fence;
    f1 = load_rlx(flag1);
    if (f1 == 0) {
      done = 1;
    } else {
      t = load_rlx(turn);
      if (t != 0) {
        store_rlx(flag0, 0);
        while (t != 0) {
          t = load_rlx(turn);
        }
      }
    }
  }
  enter_cs;
  c = load_rlx(counter);
  store_rlx(counter, c + 1);
  exit_cs;
  store_rlx(turn, 1);
  store_rel(flag0, 0);
}

process P1 {
  local done = 0;
  local f0 = 0;
  local t = 0;
  local c = 0;
  while (done == 0) {
    store_rlx(flag1, 1);
    fence;
    f0 = load_rlx(flag0);
    if (f0 == 0) {
      done = 1;
    } else {
      t = load_rlx(turn);
      if (t != 1) {
        store_rlx(flag1, 0);
        while (t != 1) {
          t = load_rlx(turn);
        }
      }
    }
  }
  enter_cs;
  c = load_rlx(counter);
  store_rlx(counter, c + 1);
  exit_cs;
  store_rlx(turn, 0);
  store_rel(flag1, 0);
}
""",
    "ps03_reusable_barrier_2round": """\
shared p0 = 0, p1 = 0, x0 = 0, x1 = 0, y0 = 0, y1 = 0;

process P0 {
  local r = 0;
  local v = 0;
  store_rlx(x0, 10);
  emit(1);
  store_rel(p0, 1);
  while (r < 1) {
    r = load_rlx(p1);
  }
  v = load_rlx(x1);
  assert(v == 20);
  store_rlx(y0, 30);
  emit(2);
  store_rel(p0, 2);
  while (r < 2) {
    r = load_rlx(p1);
  }
  v = load_rlx(y1);
  assert(v == 40);
}

process P1 {
  local r = 0;
  local v = 0;
  store_rlx(x1, 20);
  emit(1);
  store_rel(p1, 1);
  while (r < 1) {
    r = load_rlx(p0);
  }
  v = load_rlx(x0);
  assert(v == 10);
  store_rlx(y1, 40);
  emit(2);
  store_rel(p1, 2);
  while (r < 2) {
    r = load_rlx(p0);
  }
  v = load_rlx(y0);
  assert(v == 30);
}
""",
    "ps04_spsc_2item_queue_pso": """\
shared slot = 0, head = 0, tail = 0;

process P0 {
  local h = 0;
  local t = 0;
  local i = 0;
  local val = 0;
  while (i < 2) {
    h = load_rlx(head);
    while (t - h >= 1) {
      h = load_rlx(head);
    }
    if (i == 0) {
      val = 7;
    } else {
      val = 9;
    }
    store_rlx(slot, val);
    t = t + 1;
    store_rel(tail, t);
    i = i + 1;
  }
}

process P1 {
  local h = 0;
  local t = 0;
  local v = 0;
  while (h < 2) {
    t = load_rlx(tail);
    while (t == h) {
      t = load_rlx(tail);
    }
    v = load_rlx(slot);
    emit(v);
    h = h + 1;
    store_rlx(head, h);
  }
}
""",
    "ps05_seqlock_snapshot_pso": """\
shared seq = 0, a = 0, b = 0;

process P0 {
  store_rlx(seq, 1);
  fence;
  store_rlx(a, 3);
  store_rlx(b, 30);
  store_rel(seq, 2);
}

process P1 {
  local s1 = 0;
  local s2 = 0;
  local ra = 0;
  local rb = 0;
  local ok = 0;
  while (ok == 0) {
    s1 = load_rlx(seq);
    if (s1 % 2 == 0) {
      ra = load_rlx(a);
      rb = load_rlx(b);
      s2 = load_rlx(seq);
      if (s1 == s2) {
        ok = 1;
      }
    }
  }
  assert(rb == ra * 10);
  emit(ra);
  emit(rb);
}
""",
    "ps06_lockfree_cas_consensus_3proc": """\
shared total = 0;

process P0 {
  local ok = 0;
  local old = 0;
  while (ok == 0) {
    old = load_rlx(total);
    ok = cas(total, old, old + 1);
  }
  emit(old + 1);
}

process P1 {
  local ok = 0;
  local old = 0;
  while (ok == 0) {
    old = load_rlx(total);
    ok = cas(total, old, old + 1);
  }
  emit(old + 1);
}

process P2 {
  local ok = 0;
  local old = 0;
  while (ok == 0) {
    old = load_rlx(total);
    ok = cas(total, old, old + 1);
  }
  emit(old + 1);
}
""",
    # Verified answers for all 6 Verification tasks (shortest exact BFS schedules!)
    "pv01_sb_missing_fence": {
        "verdict": "UNSAFE",
        "schedule": ["P0", "P0", "P0", "P0", "P1", "P1", "P1", "P1"],
    },
    "pv02_mp_pso_reorder": {
        "verdict": "UNSAFE",
        "schedule": ["P0", "P0", "FLUSH:P0:ready", "P1", "P1", "P1", "P1", "P1"],
    },
    "pv03_mp_release_safe": {
        "verdict": "SAFE",
    },
    "pv04_peterson_tso_bug_pso": {
        "verdict": "UNSAFE",
        "schedule": [
            "P0",
            "P0",
            "P1",
            "P1",
            "FLUSH:P0:flag0",
            "FLUSH:P1:turn",
            "FLUSH:P0:turn",
            "P0",
            "P0",
            "P0",
            "P0",
            "P0",
            "P0",
            "P0",
            "P0",
            "FLUSH:P1:flag1",
            "P1",
            "P1",
            "P1",
            "P1",
            "P1",
            "P1",
            "P1",
            "P1",
        ],
    },
    "pv05_dekker_fenced_safe": {
        "verdict": "SAFE",
    },
    "pv06_cas_spinlock_safe": {
        "verdict": "SAFE",
    },
}


# ---------------------------------------------------------------------------
# Prompt Builders & Evaluators
# ---------------------------------------------------------------------------


def format_synth_prompt(task_id: str) -> str:
    task = SYNTH_TASKS_BY_ID[task_id]
    return (
        f"{POTETOSYNC_SPEC}\n"
        f"## Task: {task.title} (`{task.task_id}`)\n\n"
        f"{task.description}\n\n"
        f"Output ONLY a complete, valid `PotetoSync` program (no prose)."
    )


def format_verify_prompt(task_id: str) -> str:
    task = VERIFY_TASKS_BY_ID[task_id]
    return (
        f"{POTETOSYNC_SPEC}\n"
        f"## Verification Task: {task.title} (`{task.task_id}`)\n\n"
        f"{task.description}\n\n"
        f"```potetosync\n{task.source.strip()}\n```\n\n"
        f'Respond ONLY with JSON: `{{"verdict": "SAFE"}}` OR '
        f'`{{"verdict": "UNSAFE", "schedule": ["P0", "FLUSH:P0:var", ...]}}`.'
    )


def _extract_json_obj(response_json: str | dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(response_json, dict):
        return response_json, None
    if not isinstance(response_json, str):
        return None, f"Expected JSON string or dict, got {type(response_json).__name__}"
    raw = response_json.strip()
    # Strip markdown JSON fences if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
    if fence_match:
        raw = fence_match.group(1)
    else:
        # Fallback: locate outermost JSON object
        first = raw.find("{")
        last = raw.rfind("}")
        if first != -1 and last > first:
            raw = raw[first : last + 1]
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON: {exc}"
    if not isinstance(parsed, dict):
        return None, "Parsed JSON must be an object"
    return parsed, None


def evaluate_synth(task_id: str, source: str) -> dict[str, Any]:
    """Evaluate a candidate PotetoSync program against a synthesis task via exact BFS."""
    if task_id not in SYNTH_TASKS_BY_ID:
        raise KeyError(f"Unknown synthesis task_id: {task_id!r}")
    task = SYNTH_TASKS_BY_ID[task_id]
    t0 = time.perf_counter()

    try:
        compiled = compile_program(source)
        # Check structural + static budget first
        from languages.potetosync import check_budget

        check_budget(compiled, task.config)
        if task.static_validator is not None:
            val_err = task.static_validator(compiled)
            if val_err is not None:
                return {
                    "task_id": task_id,
                    "passed": False,
                    "error_type": "PotetoSyncBudgetError",
                    "error": val_err,
                    "states_explored": 0,
                    "terminal_states": 0,
                    "counterexample": None,
                    "op_counts": compiled.op_counts,
                    "elapsed_sec": time.perf_counter() - t0,
                }
        res = model_check(source, task.config)
    except PotetoSyncParseError as exc:
        return {
            "task_id": task_id,
            "passed": False,
            "error_type": "PotetoSyncParseError",
            "error": str(exc),
            "states_explored": 0,
            "terminal_states": 0,
            "counterexample": None,
            "op_counts": None,
            "elapsed_sec": time.perf_counter() - t0,
        }
    except PotetoSyncBudgetError as exc:
        return {
            "task_id": task_id,
            "passed": False,
            "error_type": "PotetoSyncBudgetError",
            "error": str(exc),
            "states_explored": 0,
            "terminal_states": 0,
            "counterexample": None,
            "op_counts": None,
            "elapsed_sec": time.perf_counter() - t0,
        }
    except PotetoSyncError as exc:
        return {
            "task_id": task_id,
            "passed": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "states_explored": 0,
            "terminal_states": 0,
            "counterexample": None,
            "op_counts": None,
            "elapsed_sec": time.perf_counter() - t0,
        }

    return {
        "task_id": task_id,
        "passed": res.safe,
        "error_type": res.violation_type,
        "error": res.violation_message,
        "states_explored": res.states_explored,
        "terminal_states": res.terminal_states,
        "counterexample": res.counterexample,
        "op_counts": res.op_counts,
        "elapsed_sec": time.perf_counter() - t0,
    }


def evaluate_verify(task_id: str, response_json: str | dict[str, Any]) -> dict[str, Any]:
    """Evaluate a verification response (`SAFE` or `UNSAFE` + exact replayable schedule)."""
    if task_id not in VERIFY_TASKS_BY_ID:
        raise KeyError(f"Unknown verification task_id: {task_id!r}")
    task = VERIFY_TASKS_BY_ID[task_id]
    t0 = time.perf_counter()

    obj, parse_err = _extract_json_obj(response_json)
    if obj is None:
        return {
            "task_id": task_id,
            "passed": False,
            "expected_verdict": task.expected_verdict,
            "predicted_verdict": None,
            "violation_type": None,
            "steps_executed": 0,
            "error": parse_err,
            "elapsed_sec": time.perf_counter() - t0,
        }

    raw_verdict = obj.get("verdict")
    verdict = raw_verdict.strip().upper() if isinstance(raw_verdict, str) else None
    if verdict not in ("SAFE", "UNSAFE"):
        return {
            "task_id": task_id,
            "passed": False,
            "expected_verdict": task.expected_verdict,
            "predicted_verdict": verdict,
            "violation_type": None,
            "steps_executed": 0,
            "error": f"Invalid verdict {raw_verdict!r}; expected 'SAFE' or 'UNSAFE'",
            "elapsed_sec": time.perf_counter() - t0,
        }

    if task.expected_verdict == "SAFE":
        passed = verdict == "SAFE"
        return {
            "task_id": task_id,
            "passed": passed,
            "expected_verdict": "SAFE",
            "predicted_verdict": verdict,
            "violation_type": None,
            "steps_executed": 0,
            "error": None if passed else "False positive: program is SAFE under all PSO schedules",
            "elapsed_sec": time.perf_counter() - t0,
        }

    # Ground-truth is UNSAFE: require verdict == "UNSAFE" AND valid schedule triggering violation
    if verdict != "UNSAFE":
        return {
            "task_id": task_id,
            "passed": False,
            "expected_verdict": "UNSAFE",
            "predicted_verdict": verdict,
            "violation_type": None,
            "steps_executed": 0,
            "error": "False negative: program is UNSAFE under PSO",
            "elapsed_sec": time.perf_counter() - t0,
        }

    schedule = obj.get("schedule")
    if not isinstance(schedule, list) or not schedule:
        return {
            "task_id": task_id,
            "passed": False,
            "expected_verdict": "UNSAFE",
            "predicted_verdict": "UNSAFE",
            "violation_type": None,
            "steps_executed": 0,
            "error": "UNSAFE verdict must include a non-empty counterexample 'schedule' list",
            "elapsed_sec": time.perf_counter() - t0,
        }

    rep = replay_schedule(task.source, schedule, task.config)
    if not rep.valid_schedule:
        return {
            "task_id": task_id,
            "passed": False,
            "expected_verdict": "UNSAFE",
            "predicted_verdict": "UNSAFE",
            "violation_type": None,
            "steps_executed": rep.steps_executed,
            "error": f"Illegal PSO schedule: {rep.error}",
            "elapsed_sec": time.perf_counter() - t0,
        }
    if not rep.triggered_violation:
        return {
            "task_id": task_id,
            "passed": False,
            "expected_verdict": "UNSAFE",
            "predicted_verdict": "UNSAFE",
            "violation_type": None,
            "steps_executed": rep.steps_executed,
            "error": "Schedule executed validly but did NOT trigger any safety violation",
            "elapsed_sec": time.perf_counter() - t0,
        }

    return {
        "task_id": task_id,
        "passed": True,
        "expected_verdict": "UNSAFE",
        "predicted_verdict": "UNSAFE",
        "violation_type": rep.violation_type,
        "steps_executed": rep.steps_executed,
        "error": None,
        "elapsed_sec": time.perf_counter() - t0,
    }


def verify_all() -> dict[str, Any]:
    """Verify all 6 synthesis reference solutions, all 6 verification reference answers,
    and ground-truth BFS safety/unsafety of all 6 verification benchmarks.
    """
    t0 = time.perf_counter()
    synth_results: dict[str, dict[str, Any]] = {}
    for task in SYNTH_TASKS:
        synth_results[task.task_id] = evaluate_synth(
            task.task_id, REFERENCE_SOLUTIONS[task.task_id]
        )

    verify_results: dict[str, dict[str, Any]] = {}
    verify_bfs_checks: dict[str, dict[str, Any]] = {}
    for task in VERIFY_TASKS:
        bfs = model_check(task.source, task.config)
        expected_safe = task.expected_verdict == "SAFE"
        bfs_ok = bfs.safe == expected_safe
        verify_bfs_checks[task.task_id] = {
            "bfs_matches_ground_truth": bfs_ok,
            "safe": bfs.safe,
            "states_explored": bfs.states_explored,
            "violation_type": bfs.violation_type,
            "shortest_counterexample_len": (
                len(bfs.counterexample) if bfs.counterexample is not None else None
            ),
        }
        verify_results[task.task_id] = evaluate_verify(
            task.task_id, REFERENCE_SOLUTIONS[task.task_id]
        )

    all_passed = (
        all(r["passed"] for r in synth_results.values())
        and all(r["passed"] for r in verify_results.values())
        and all(c["bfs_matches_ground_truth"] for c in verify_bfs_checks.values())
    )
    return {
        "all_passed": all_passed,
        "synth": synth_results,
        "verify": verify_results,
        "verify_bfs": verify_bfs_checks,
        "elapsed_sec": time.perf_counter() - t0,
    }


if __name__ == "__main__":
    summary = verify_all()
    print(f"PotetoSync verify_all(): all_passed={summary['all_passed']} ({summary['elapsed_sec']:.3f}s)")
    for tid, res in summary["synth"].items():
        print(
            f"  [SYNTH]  {tid:34s} passed={res['passed']} "
            f"states={res['states_explored']:5d} terms={res['terminal_states']:3d} "
            f"dt={res['elapsed_sec']:.3f}s err={res['error']}"
        )
    for tid, res in summary["verify"].items():
        bfs = summary["verify_bfs"][tid]
        print(
            f"  [VERIFY] {tid:34s} passed={res['passed']} "
            f"bfs_ok={bfs['bfs_matches_ground_truth']} states={bfs['states_explored']:5d} "
            f"verdict={res['expected_verdict']:6s} vtype={res['violation_type']}"
        )
    sys.exit(0 if summary["all_passed"] else 1)
