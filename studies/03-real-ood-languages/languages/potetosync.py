"""PotetoSync: Concurrent weak-memory systems language (PSO + Release/Fence/CAS)
backed by an exact explicit-state BFS model checker and deterministic schedule replayer.

Operational Memory Model (SPARC/ARM-style Partial Store Order — PSO):
  - Global shared integer memory: `mem[var]`.
  - Each process `p` has a per-variable FIFO store buffer `buf[p][var]`:
      * Writes to the SAME shared variable by `p` stay FIFO in `buf[p][var]`.
      * Writes to DIFFERENT shared variables by `p` live in separate queues and
        may flush to main memory `mem` OUT OF ORDER (Store-Store + Store-Load
        reordering).
  - Atomic process instructions (1 step = `"<ProcName>"`):
      * `r = <expr>;`           Pure local computation (only locals & ints).
      * `r = load_rlx(x);`      Reads `buf[p][x][-1]` if non-empty (store-to-load
                                forwarding), else `mem[x]`.
      * `store_rlx(x, <expr>);` Appends `val` to `buf[p][x]` (enabled iff
                                `len(buf[p][x]) < max_buf_per_var`).
      * `store_rel(x, <expr>);` Release Store (1 strong op): enabled ONLY when
                                `buf[p]` is completely empty (forcing all prior
                                stores by `p` to flush to `mem` first), then
                                appends `val` to `buf[p][x]`. Enforces Store->Store
                                release ordering, NOT Store->Load fencing.
      * `fence;`                Full Memory Barrier (1 strong op): enabled ONLY
                                when `buf[p]` is completely empty. Orders all
                                prior stores before all subsequent loads & stores.
      * `r = cas(x, exp, des);` Atomic Compare-And-Swap (1 strong op): enabled
                                ONLY when `buf[p]` is completely empty; atomically
                                compares `mem[x] == exp`, and if equal sets
                                `mem[x] = des` and `r = 1`, else `r = 0`.
      * `if (<expr>) { ... } [else { ... }]`, `while (<expr>) { ... }`, `break;`, `skip;`
      * Ghost verification statements: `enter_cs;`, `exit_cs;`, `emit(<expr>);`,
        `assert(<expr>);`.
  - Hardware store-buffer flush transitions (1 step = `"FLUSH:<ProcName>:<var>"`):
      * Enabled whenever `len(buf[p][var]) > 0` (even after process `p` finishes
        its instructions). Pops oldest entry `buf[p][var][0]` and writes it to
        `mem[var]`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PotetoSyncError(Exception):
    """Base error for PotetoSync parsing, budgeting, verification, and replay."""


class PotetoSyncParseError(PotetoSyncError):
    """Syntax or static-semantic error in a PotetoSync program."""


class PotetoSyncBudgetError(PotetoSyncError):
    """Static synchronization-primitive budget or structural constraint exceeded."""


class MutualExclusionError(PotetoSyncError):
    """Two processes entered the critical section simultaneously (or invalid CS op)."""


class AssertionViolation(PotetoSyncError):
    """An `assert(<cond>);` statement evaluated to false (0)."""


class DeadlockError(PotetoSyncError):
    """A reachable state cannot reach any terminal state (deadlock / spin-livelock)."""


class InvariantViolation(PotetoSyncError):
    """A terminal-state or global invariant failed."""


class RuntimeViolation(PotetoSyncError):
    """Runtime error during model checking (e.g., division by zero, event cap)."""


class StateSpaceExceededError(PotetoSyncError):
    """BFS exceeded `max_states` without exhausting reachable states."""


_VIOLATION_CLASSES: dict[str, type[PotetoSyncError]] = {
    "MutualExclusionError": MutualExclusionError,
    "AssertionViolation": AssertionViolation,
    "DeadlockError": DeadlockError,
    "InvariantViolation": InvariantViolation,
    "RuntimeViolation": RuntimeViolation,
    "StateSpaceExceededError": StateSpaceExceededError,
}


class _EvalRuntimeError(Exception):
    """Internal signal for division/modulo by zero during expression evaluation."""


# ---------------------------------------------------------------------------
# Lexer
# ---------------------------------------------------------------------------

KEYWORDS: frozenset[str] = frozenset(
    {
        "shared",
        "process",
        "local",
        "load_rlx",
        "store_rlx",
        "store_rel",
        "fence",
        "cas",
        "if",
        "else",
        "while",
        "break",
        "skip",
        "enter_cs",
        "exit_cs",
        "emit",
        "assert",
    }
)

TWO_CHAR_OPS: frozenset[str] = frozenset({"==", "!=", "<=", ">=", "&&", "||"})
ONE_CHAR_TOKS: frozenset[str] = frozenset("{}();,=+-*/%<>!")


@dataclass(frozen=True)
class Token:
    kind: str  # "IDENT", "INT", "KW", "OP", "EOF"
    value: str
    line: int
    col: int


def tokenize(source: str) -> list[Token]:
    tokens: list[Token] = []
    n = len(source)
    i = 0
    line = 1
    col = 1

    while i < n:
        ch = source[i]
        if ch in " \t\r":
            i += 1
            col += 1
            continue
        if ch == "\n":
            i += 1
            line += 1
            col = 1
            continue
        # Line comment //
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            i += 2
            col += 2
            while i < n and source[i] != "\n":
                i += 1
                col += 1
            continue
        # Block comment /* ... */
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            start_line, start_col = line, col
            i += 2
            col += 2
            closed = False
            while i + 1 < n:
                if source[i] == "*" and source[i + 1] == "/":
                    i += 2
                    col += 2
                    closed = True
                    break
                if source[i] == "\n":
                    i += 1
                    line += 1
                    col = 1
                else:
                    i += 1
                    col += 1
            if not closed:
                raise PotetoSyncParseError(
                    f"Unterminated block comment at line {start_line}, col {start_col}"
                )
            continue
        # Integer literal
        if ch.isdigit():
            start_col = col
            j = i
            while j < n and source[j].isdigit():
                j += 1
            tokens.append(Token("INT", source[i:j], line, start_col))
            col += j - i
            i = j
            continue
        # Identifier or keyword
        if ch.isalpha() or ch == "_":
            start_col = col
            j = i
            while j < n and (source[j].isalnum() or source[j] == "_"):
                j += 1
            word = source[i:j]
            kind = "KW" if word in KEYWORDS else "IDENT"
            tokens.append(Token(kind, word, line, start_col))
            col += j - i
            i = j
            continue
        # Two-character operators
        if i + 1 < n and source[i : i + 2] in TWO_CHAR_OPS:
            tokens.append(Token("OP", source[i : i + 2], line, col))
            i += 2
            col += 2
            continue
        # Single-character punctuation / operators
        if ch in ONE_CHAR_TOKS:
            tokens.append(Token("OP", ch, line, col))
            i += 1
            col += 1
            continue
        raise PotetoSyncParseError(
            f"Unexpected character {ch!r} at line {line}, col {col}"
        )

    tokens.append(Token("EOF", "", line, col))
    return tokens


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Expr:
    pass


@dataclass(frozen=True)
class IntLit(Expr):
    value: int


@dataclass(frozen=True)
class LocalRef(Expr):
    name: str


@dataclass(frozen=True)
class UnaryOp(Expr):
    op: str  # "-", "+", "!"
    operand: Expr


@dataclass(frozen=True)
class BinaryOp(Expr):
    op: str
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Stmt:
    pass


@dataclass(frozen=True)
class LocalDeclStmt(Stmt):
    name: str
    init: Expr | None


@dataclass(frozen=True)
class AssignStmt(Stmt):
    target: str
    expr: Expr


@dataclass(frozen=True)
class LoadRlxStmt(Stmt):
    target: str
    shared_var: str


@dataclass(frozen=True)
class StoreRlxStmt(Stmt):
    shared_var: str
    expr: Expr


@dataclass(frozen=True)
class StoreRelStmt(Stmt):
    shared_var: str
    expr: Expr


@dataclass(frozen=True)
class FenceStmt(Stmt):
    pass


@dataclass(frozen=True)
class CasStmt(Stmt):
    target: str
    shared_var: str
    expected: Expr
    desired: Expr


@dataclass(frozen=True)
class EnterCSStmt(Stmt):
    pass


@dataclass(frozen=True)
class ExitCSStmt(Stmt):
    pass


@dataclass(frozen=True)
class EmitStmt(Stmt):
    expr: Expr


@dataclass(frozen=True)
class AssertStmt(Stmt):
    cond: Expr


@dataclass(frozen=True)
class SkipStmt(Stmt):
    pass


@dataclass(frozen=True)
class BreakStmt(Stmt):
    pass


@dataclass(frozen=True)
class IfStmt(Stmt):
    cond: Expr
    then_body: tuple[Stmt, ...]
    else_body: tuple[Stmt, ...]


@dataclass(frozen=True)
class WhileStmt(Stmt):
    cond: Expr
    body: tuple[Stmt, ...]


@dataclass(frozen=True)
class ProcessAST:
    name: str
    body: tuple[Stmt, ...]


@dataclass(frozen=True)
class ProgramAST:
    shared_decls: tuple[tuple[str, int], ...]
    processes: tuple[ProcessAST, ...]


# ---------------------------------------------------------------------------
# Recursive-Descent Parser
# ---------------------------------------------------------------------------


class _Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self, offset: int = 0) -> Token:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def advance(self) -> Token:
        tok = self.tokens[self.pos]
        if tok.kind != "EOF":
            self.pos += 1
        return tok

    def expect(self, kind: str, value: str | None = None) -> Token:
        tok = self.peek()
        if tok.kind != kind or (value is not None and tok.value != value):
            expected = f"{value!r}" if value is not None else kind
            raise PotetoSyncParseError(
                f"Expected {expected}, got {tok.value or tok.kind!r} "
                f"at line {tok.line}, col {tok.col}"
            )
        return self.advance()

    def match(self, kind: str, value: str | None = None) -> Token | None:
        tok = self.peek()
        if tok.kind == kind and (value is None or tok.value == value):
            return self.advance()
        return None

    def parse_program(self) -> ProgramAST:
        shared_decls: list[tuple[str, int]] = []
        shared_seen: set[str] = set()
        processes: list[ProcessAST] = []
        proc_seen: set[str] = set()

        while self.peek().kind != "EOF":
            tok = self.peek()
            if tok.kind == "KW" and tok.value == "shared":
                self.advance()
                while True:
                    name_tok = self.expect("IDENT")
                    if name_tok.value in shared_seen:
                        raise PotetoSyncParseError(
                            f"Duplicate shared variable {name_tok.value!r} "
                            f"at line {name_tok.line}, col {name_tok.col}"
                        )
                    init_val = 0
                    if self.match("OP", "="):
                        init_val = self.parse_signed_int()
                    shared_seen.add(name_tok.value)
                    shared_decls.append((name_tok.value, init_val))
                    if not self.match("OP", ","):
                        break
                self.expect("OP", ";")
            elif tok.kind == "KW" and tok.value == "process":
                self.advance()
                pname_tok = self.expect("IDENT")
                if pname_tok.value in proc_seen:
                    raise PotetoSyncParseError(
                        f"Duplicate process name {pname_tok.value!r} "
                        f"at line {pname_tok.line}, col {pname_tok.col}"
                    )
                if pname_tok.value in shared_seen:
                    raise PotetoSyncParseError(
                        f"Process name {pname_tok.value!r} collides with shared variable "
                        f"at line {pname_tok.line}, col {pname_tok.col}"
                    )
                self.expect("OP", "{")
                body = self.parse_stmt_list()
                self.expect("OP", "}")
                proc_seen.add(pname_tok.value)
                processes.append(ProcessAST(pname_tok.value, tuple(body)))
            else:
                raise PotetoSyncParseError(
                    f"Expected 'shared' or 'process' at top level, got "
                    f"{tok.value or tok.kind!r} at line {tok.line}, col {tok.col}"
                )

        if not processes:
            raise PotetoSyncParseError("Program must declare at least one process")
        return ProgramAST(tuple(shared_decls), tuple(processes))

    def parse_signed_int(self) -> int:
        sign = 1
        if self.match("OP", "-"):
            sign = -1
        elif self.match("OP", "+"):
            sign = 1
        int_tok = self.expect("INT")
        return sign * int(int_tok.value)

    def parse_stmt_list(self) -> list[Stmt]:
        stmts: list[Stmt] = []
        while self.peek().kind != "EOF" and not (
            self.peek().kind == "OP" and self.peek().value == "}"
        ):
            stmts.extend(self.parse_stmt())
        return stmts

    def parse_stmt(self) -> list[Stmt]:
        tok = self.peek()
        if tok.kind == "KW":
            kw = tok.value
            if kw == "local":
                self.advance()
                decls: list[Stmt] = []
                while True:
                    name_tok = self.expect("IDENT")
                    init_expr: Expr | None = None
                    if self.match("OP", "="):
                        init_expr = self.parse_expr()
                    decls.append(LocalDeclStmt(name_tok.value, init_expr))
                    if not self.match("OP", ","):
                        break
                self.expect("OP", ";")
                return decls
            if kw == "store_rlx":
                self.advance()
                self.expect("OP", "(")
                var_tok = self.expect("IDENT")
                self.expect("OP", ",")
                val_expr = self.parse_expr()
                self.expect("OP", ")")
                self.expect("OP", ";")
                return [StoreRlxStmt(var_tok.value, val_expr)]
            if kw == "store_rel":
                self.advance()
                self.expect("OP", "(")
                var_tok = self.expect("IDENT")
                self.expect("OP", ",")
                val_expr = self.parse_expr()
                self.expect("OP", ")")
                self.expect("OP", ";")
                return [StoreRelStmt(var_tok.value, val_expr)]
            if kw == "fence":
                self.advance()
                self.expect("OP", ";")
                return [FenceStmt()]
            if kw == "enter_cs":
                self.advance()
                self.expect("OP", ";")
                return [EnterCSStmt()]
            if kw == "exit_cs":
                self.advance()
                self.expect("OP", ";")
                return [ExitCSStmt()]
            if kw == "skip":
                self.advance()
                self.expect("OP", ";")
                return [SkipStmt()]
            if kw == "break":
                self.advance()
                self.expect("OP", ";")
                return [BreakStmt()]
            if kw == "emit":
                self.advance()
                self.expect("OP", "(")
                expr = self.parse_expr()
                self.expect("OP", ")")
                self.expect("OP", ";")
                return [EmitStmt(expr)]
            if kw == "assert":
                self.advance()
                self.expect("OP", "(")
                cond = self.parse_expr()
                self.expect("OP", ")")
                self.expect("OP", ";")
                return [AssertStmt(cond)]
            if kw == "if":
                return [self.parse_if_stmt()]
            if kw == "while":
                self.advance()
                self.expect("OP", "(")
                cond = self.parse_expr()
                self.expect("OP", ")")
                self.expect("OP", "{")
                body = self.parse_stmt_list()
                self.expect("OP", "}")
                return [WhileStmt(cond, tuple(body))]
            raise PotetoSyncParseError(
                f"Unexpected keyword {kw!r} at start of statement "
                f"(line {tok.line}, col {tok.col})"
            )

        if tok.kind == "IDENT":
            target_tok = self.advance()
            self.expect("OP", "=")
            rhs_tok = self.peek()
            if rhs_tok.kind == "KW" and rhs_tok.value == "load_rlx":
                self.advance()
                self.expect("OP", "(")
                var_tok = self.expect("IDENT")
                self.expect("OP", ")")
                self.expect("OP", ";")
                return [LoadRlxStmt(target_tok.value, var_tok.value)]
            if rhs_tok.kind == "KW" and rhs_tok.value == "cas":
                self.advance()
                self.expect("OP", "(")
                var_tok = self.expect("IDENT")
                self.expect("OP", ",")
                exp_expr = self.parse_expr()
                self.expect("OP", ",")
                des_expr = self.parse_expr()
                self.expect("OP", ")")
                self.expect("OP", ";")
                return [CasStmt(target_tok.value, var_tok.value, exp_expr, des_expr)]
            val_expr = self.parse_expr()
            self.expect("OP", ";")
            return [AssignStmt(target_tok.value, val_expr)]

        raise PotetoSyncParseError(
            f"Unexpected token {tok.value or tok.kind!r} at line {tok.line}, col {tok.col}"
        )

    def parse_if_stmt(self) -> IfStmt:
        self.expect("KW", "if")
        self.expect("OP", "(")
        cond = self.parse_expr()
        self.expect("OP", ")")
        self.expect("OP", "{")
        then_body = self.parse_stmt_list()
        self.expect("OP", "}")
        else_body: list[Stmt] = []
        if self.match("KW", "else"):
            if self.peek().kind == "KW" and self.peek().value == "if":
                else_body = [self.parse_if_stmt()]
            else:
                self.expect("OP", "{")
                else_body = self.parse_stmt_list()
                self.expect("OP", "}")
        return IfStmt(cond, tuple(then_body), tuple(else_body))

    # Expression grammar with standard C precedence
    def parse_expr(self) -> Expr:
        return self.parse_or()

    def parse_or(self) -> Expr:
        left = self.parse_and()
        while self.match("OP", "||"):
            right = self.parse_and()
            left = BinaryOp("||", left, right)
        return left

    def parse_and(self) -> Expr:
        left = self.parse_equality()
        while self.match("OP", "&&"):
            right = self.parse_equality()
            left = BinaryOp("&&", left, right)
        return left

    def parse_equality(self) -> Expr:
        left = self.parse_relational()
        while True:
            tok = self.peek()
            if tok.kind == "OP" and tok.value in ("==", "!="):
                self.advance()
                right = self.parse_relational()
                left = BinaryOp(tok.value, left, right)
            else:
                break
        return left

    def parse_relational(self) -> Expr:
        left = self.parse_additive()
        while True:
            tok = self.peek()
            if tok.kind == "OP" and tok.value in ("<", "<=", ">", ">="):
                self.advance()
                right = self.parse_additive()
                left = BinaryOp(tok.value, left, right)
            else:
                break
        return left

    def parse_additive(self) -> Expr:
        left = self.parse_multiplicative()
        while True:
            tok = self.peek()
            if tok.kind == "OP" and tok.value in ("+", "-"):
                self.advance()
                right = self.parse_multiplicative()
                left = BinaryOp(tok.value, left, right)
            else:
                break
        return left

    def parse_multiplicative(self) -> Expr:
        left = self.parse_unary()
        while True:
            tok = self.peek()
            if tok.kind == "OP" and tok.value in ("*", "/", "%"):
                self.advance()
                right = self.parse_unary()
                left = BinaryOp(tok.value, left, right)
            else:
                break
        return left

    def parse_unary(self) -> Expr:
        tok = self.peek()
        if tok.kind == "OP" and tok.value in ("-", "+", "!"):
            self.advance()
            return UnaryOp(tok.value, self.parse_unary())
        return self.parse_primary()

    def parse_primary(self) -> Expr:
        tok = self.peek()
        if tok.kind == "INT":
            self.advance()
            return IntLit(int(tok.value))
        if tok.kind == "IDENT":
            self.advance()
            return LocalRef(tok.value)
        if tok.kind == "OP" and tok.value == "(":
            self.advance()
            expr = self.parse_expr()
            self.expect("OP", ")")
            return expr
        raise PotetoSyncParseError(
            f"Expected expression, got {tok.value or tok.kind!r} "
            f"at line {tok.line}, col {tok.col}"
        )


def strip_code_fences(source: str) -> str:
    """Remove outer triple-backtick code fences if present."""
    s = source.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1])
    return source


def parse_program(source: str) -> ProgramAST:
    """Parse PotetoSync source into a validated AST."""
    cleaned = strip_code_fences(source)
    tokens = tokenize(cleaned)
    return _Parser(tokens).parse_program()


# ---------------------------------------------------------------------------
# Compiler to Flat Atomic Instructions
# ---------------------------------------------------------------------------

ExprFn = Callable[[tuple[int, ...]], int]

OP_ASSIGN = 0
OP_LOAD_RLX = 1
OP_STORE_RLX = 2
OP_STORE_REL = 3
OP_FENCE = 4
OP_CAS = 5
OP_ENTER_CS = 6
OP_EXIT_CS = 7
OP_EMIT = 8
OP_ASSERT = 9
OP_SKIP = 10
OP_BRANCH = 11
OP_JUMP = 12


@dataclass(frozen=True)
class Instr:
    op: int
    next_pc: int = 0
    alt_pc: int = 0  # false branch target for OP_BRANCH
    dst: int = -1  # local variable index
    var: int = -1  # shared variable index
    fn1: ExprFn | None = None
    fn2: ExprFn | None = None
    label: str = ""


@dataclass(frozen=True)
class ProcessOpCounts:
    fences: int
    store_rel: int
    cas: int
    store_rlx: int
    load_rlx: int
    enter_cs: int
    exit_cs: int
    emits: int
    asserts: int

    @property
    def strong_ops(self) -> int:
        return self.fences + self.store_rel + self.cas


@dataclass(frozen=True)
class CompiledProcess:
    name: str
    local_names: tuple[str, ...]
    initial_locals: tuple[int, ...]
    instrs: tuple[Instr, ...]
    counts: ProcessOpCounts


@dataclass(frozen=True)
class CompiledProgram:
    ast: ProgramAST
    shared_names: tuple[str, ...]
    shared_index: dict[str, int]
    initial_mem: tuple[int, ...]
    processes: tuple[CompiledProcess, ...]
    proc_index: dict[str, int]
    op_counts: dict[str, Any]


def _const_int(expr: Expr) -> int | None:
    if isinstance(expr, IntLit):
        return expr.value
    if isinstance(expr, UnaryOp) and expr.op in ("-", "+"):
        inner = _const_int(expr.operand)
        if inner is not None:
            return -inner if expr.op == "-" else inner
    return None


def _compile_expr(
    expr: Expr,
    local_index: dict[str, int],
    shared_set: frozenset[str],
    proc_name: str,
) -> ExprFn:
    if isinstance(expr, IntLit):
        val = expr.value
        return lambda _loc, v=val: v
    if isinstance(expr, LocalRef):
        if expr.name in shared_set:
            raise PotetoSyncParseError(
                f"In process {proc_name}: shared variable {expr.name!r} cannot be used "
                f"directly in an expression; load it first with load_rlx({expr.name})"
            )
        if expr.name not in local_index:
            raise PotetoSyncParseError(
                f"In process {proc_name}: undeclared local variable {expr.name!r}"
            )
        idx = local_index[expr.name]
        return lambda loc, i=idx: loc[i]
    if isinstance(expr, UnaryOp):
        fn = _compile_expr(expr.operand, local_index, shared_set, proc_name)
        if expr.op == "-":
            return lambda loc, f=fn: -f(loc)
        if expr.op == "+":
            return fn
        if expr.op == "!":
            return lambda loc, f=fn: 0 if f(loc) else 1
        raise PotetoSyncParseError(f"Unknown unary operator {expr.op!r}")
    if isinstance(expr, BinaryOp):
        fl = _compile_expr(expr.left, local_index, shared_set, proc_name)
        fr = _compile_expr(expr.right, local_index, shared_set, proc_name)
        op = expr.op
        if op == "+":
            return lambda loc, a=fl, b=fr: a(loc) + b(loc)
        if op == "-":
            return lambda loc, a=fl, b=fr: a(loc) - b(loc)
        if op == "*":
            return lambda loc, a=fl, b=fr: a(loc) * b(loc)
        if op == "/":

            def _div(loc: tuple[int, ...], a: ExprFn = fl, b: ExprFn = fr) -> int:
                bv = b(loc)
                if bv == 0:
                    raise _EvalRuntimeError("Division by zero")
                return a(loc) // bv

            return _div
        if op == "%":

            def _mod(loc: tuple[int, ...], a: ExprFn = fl, b: ExprFn = fr) -> int:
                bv = b(loc)
                if bv == 0:
                    raise _EvalRuntimeError("Modulo by zero")
                return a(loc) % bv

            return _mod
        if op == "==":
            return lambda loc, a=fl, b=fr: 1 if a(loc) == b(loc) else 0
        if op == "!=":
            return lambda loc, a=fl, b=fr: 1 if a(loc) != b(loc) else 0
        if op == "<":
            return lambda loc, a=fl, b=fr: 1 if a(loc) < b(loc) else 0
        if op == "<=":
            return lambda loc, a=fl, b=fr: 1 if a(loc) <= b(loc) else 0
        if op == ">":
            return lambda loc, a=fl, b=fr: 1 if a(loc) > b(loc) else 0
        if op == ">=":
            return lambda loc, a=fl, b=fr: 1 if a(loc) >= b(loc) else 0
        if op == "&&":
            return lambda loc, a=fl, b=fr: 1 if (a(loc) != 0 and b(loc) != 0) else 0
        if op == "||":
            return lambda loc, a=fl, b=fr: 1 if (a(loc) != 0 or b(loc) != 0) else 0
        raise PotetoSyncParseError(f"Unknown binary operator {op!r}")
    raise PotetoSyncParseError(f"Unsupported expression node {expr!r}")


def _compile_process(
    proc_ast: ProcessAST,
    shared_index: dict[str, int],
    shared_set: frozenset[str],
) -> CompiledProcess:
    local_names: list[str] = []
    local_index: dict[str, int] = {}
    initial_locals: list[int] = []
    proc_name = proc_ast.name

    # Pass 1: Peel leading constant `local` declarations (0 execution steps)
    exec_body: list[Stmt] = []
    leading = True
    for stmt in proc_ast.body:
        if leading and isinstance(stmt, LocalDeclStmt):
            if stmt.name in shared_set:
                raise PotetoSyncParseError(
                    f"In process {proc_name}: local variable {stmt.name!r} "
                    f"cannot shadow shared variable"
                )
            if stmt.name in local_index:
                raise PotetoSyncParseError(
                    f"In process {proc_name}: duplicate local variable {stmt.name!r}"
                )
            init_const = 0 if stmt.init is None else _const_int(stmt.init)
            if init_const is not None:
                local_index[stmt.name] = len(local_names)
                local_names.append(stmt.name)
                initial_locals.append(init_const)
                continue
            # Non-constant initializer at top -> treat as executable
            leading = False
            exec_body.append(stmt)
        else:
            leading = False
            exec_body.append(stmt)

    # Pass 2: Collect any remaining local declarations inside body (hoisted to 0)
    def _collect_locals(stmts: tuple[Stmt, ...] | list[Stmt]) -> None:
        for st in stmts:
            if isinstance(st, LocalDeclStmt):
                if st.name in shared_set:
                    raise PotetoSyncParseError(
                        f"In process {proc_name}: local variable {st.name!r} "
                        f"cannot shadow shared variable"
                    )
                if st.name in local_index:
                    raise PotetoSyncParseError(
                        f"In process {proc_name}: duplicate local variable {st.name!r}"
                    )
                local_index[st.name] = len(local_names)
                local_names.append(st.name)
                initial_locals.append(0)
            elif isinstance(st, IfStmt):
                _collect_locals(st.then_body)
                _collect_locals(st.else_body)
            elif isinstance(st, WhileStmt):
                _collect_locals(st.body)

    _collect_locals(exec_body)

    # Helpers for validating targets and shared vars
    def _req_local(name: str) -> int:
        if name in shared_set:
            raise PotetoSyncParseError(
                f"In process {proc_name}: cannot assign directly to shared variable "
                f"{name!r}; use store_rlx({name}, ...) or store_rel({name}, ...)"
            )
        if name not in local_index:
            raise PotetoSyncParseError(
                f"In process {proc_name}: undeclared local variable {name!r}"
            )
        return local_index[name]

    def _req_shared(name: str) -> int:
        if name not in shared_index:
            raise PotetoSyncParseError(
                f"In process {proc_name}: undeclared shared variable {name!r}"
            )
        return shared_index[name]

    # Static op counters
    c_fences = 0
    c_store_rel = 0
    c_cas = 0
    c_store_rlx = 0
    c_load_rlx = 0
    c_enter_cs = 0
    c_exit_cs = 0
    c_emits = 0
    c_asserts = 0

    # Symbolic-label instruction emitter (eliminates all hidden Jump steps)
    raw_instrs: list[tuple[int, int, int, int, int, ExprFn | None, ExprFn | None, str]] = []
    label_targets: dict[int, int] = {}
    next_label_id = -1

    def _new_label() -> int:
        nonlocal next_label_id
        lid = next_label_id
        next_label_id -= 1
        return lid

    def _bind(lid: int, pc: int) -> None:
        label_targets[lid] = pc

    def _emit_stmt_list(
        stmts: list[Stmt] | tuple[Stmt, ...],
        cont_target: int,
        break_target: int | None,
    ) -> int:
        # Filter out no-op LocalDeclStmt with None init
        effective: list[Stmt] = []
        for s in stmts:
            if isinstance(s, LocalDeclStmt):
                if s.init is not None:
                    effective.append(AssignStmt(s.name, s.init))
            else:
                effective.append(s)
        if not effective:
            return cont_target
        entry_pc = len(raw_instrs)
        for i, st in enumerate(effective):
            if i + 1 < len(effective):
                nxt_lbl = _new_label()
                _emit_stmt(st, nxt_lbl, break_target)
                _bind(nxt_lbl, len(raw_instrs))
            else:
                _emit_stmt(st, cont_target, break_target)
        return entry_pc

    def _emit_stmt(st: Stmt, cont_target: int, break_target: int | None) -> None:
        nonlocal c_fences, c_store_rel, c_cas, c_store_rlx, c_load_rlx
        nonlocal c_enter_cs, c_exit_cs, c_emits, c_asserts

        if isinstance(st, AssignStmt):
            dst = _req_local(st.target)
            fn = _compile_expr(st.expr, local_index, shared_set, proc_name)
            raw_instrs.append((OP_ASSIGN, cont_target, 0, dst, -1, fn, None, f"{st.target} = <expr>"))
        elif isinstance(st, LoadRlxStmt):
            dst = _req_local(st.target)
            var = _req_shared(st.shared_var)
            c_load_rlx += 1
            raw_instrs.append(
                (OP_LOAD_RLX, cont_target, 0, dst, var, None, None, f"{st.target} = load_rlx({st.shared_var})")
            )
        elif isinstance(st, StoreRlxStmt):
            var = _req_shared(st.shared_var)
            fn = _compile_expr(st.expr, local_index, shared_set, proc_name)
            c_store_rlx += 1
            raw_instrs.append(
                (OP_STORE_RLX, cont_target, 0, -1, var, fn, None, f"store_rlx({st.shared_var}, <expr>)")
            )
        elif isinstance(st, StoreRelStmt):
            var = _req_shared(st.shared_var)
            fn = _compile_expr(st.expr, local_index, shared_set, proc_name)
            c_store_rel += 1
            raw_instrs.append(
                (OP_STORE_REL, cont_target, 0, -1, var, fn, None, f"store_rel({st.shared_var}, <expr>)")
            )
        elif isinstance(st, FenceStmt):
            c_fences += 1
            raw_instrs.append((OP_FENCE, cont_target, 0, -1, -1, None, None, "fence"))
        elif isinstance(st, CasStmt):
            dst = _req_local(st.target)
            var = _req_shared(st.shared_var)
            fn_exp = _compile_expr(st.expected, local_index, shared_set, proc_name)
            fn_des = _compile_expr(st.desired, local_index, shared_set, proc_name)
            c_cas += 1
            raw_instrs.append(
                (OP_CAS, cont_target, 0, dst, var, fn_exp, fn_des, f"{st.target} = cas({st.shared_var}, ...)")
            )
        elif isinstance(st, EnterCSStmt):
            c_enter_cs += 1
            raw_instrs.append((OP_ENTER_CS, cont_target, 0, -1, -1, None, None, "enter_cs"))
        elif isinstance(st, ExitCSStmt):
            c_exit_cs += 1
            raw_instrs.append((OP_EXIT_CS, cont_target, 0, -1, -1, None, None, "exit_cs"))
        elif isinstance(st, EmitStmt):
            fn = _compile_expr(st.expr, local_index, shared_set, proc_name)
            c_emits += 1
            raw_instrs.append((OP_EMIT, cont_target, 0, -1, -1, fn, None, "emit(<expr>)"))
        elif isinstance(st, AssertStmt):
            fn = _compile_expr(st.cond, local_index, shared_set, proc_name)
            c_asserts += 1
            raw_instrs.append((OP_ASSERT, cont_target, 0, -1, -1, fn, None, "assert(<cond>)"))
        elif isinstance(st, SkipStmt):
            raw_instrs.append((OP_SKIP, cont_target, 0, -1, -1, None, None, "skip"))
        elif isinstance(st, BreakStmt):
            if break_target is None:
                raise PotetoSyncParseError(
                    f"In process {proc_name}: 'break' used outside of a while loop"
                )
            raw_instrs.append((OP_JUMP, break_target, 0, -1, -1, None, None, "break"))
        elif isinstance(st, IfStmt):
            cond_fn = _compile_expr(st.cond, local_index, shared_set, proc_name)
            br_idx = len(raw_instrs)
            raw_instrs.append((OP_BRANCH, cont_target, cont_target, -1, -1, cond_fn, None, "if (<cond>)"))
            then_entry = _emit_stmt_list(st.then_body, cont_target, break_target)
            else_entry = _emit_stmt_list(st.else_body, cont_target, break_target)
            raw_instrs[br_idx] = (
                OP_BRANCH,
                then_entry,
                else_entry,
                -1,
                -1,
                cond_fn,
                None,
                "if (<cond>)",
            )
        elif isinstance(st, WhileStmt):
            cond_fn = _compile_expr(st.cond, local_index, shared_set, proc_name)
            head_pc = len(raw_instrs)
            raw_instrs.append((OP_BRANCH, head_pc, cont_target, -1, -1, cond_fn, None, "while (<cond>)"))
            body_entry = _emit_stmt_list(st.body, head_pc, cont_target)
            raw_instrs[head_pc] = (
                OP_BRANCH,
                body_entry,
                cont_target,
                -1,
                -1,
                cond_fn,
                None,
                "while (<cond>)",
            )
        else:
            raise PotetoSyncParseError(f"Unsupported statement {st!r}")

    exit_lbl = _new_label()
    _emit_stmt_list(exec_body, exit_lbl, None)
    _bind(exit_lbl, len(raw_instrs))

    def _resolve(target: int) -> int:
        seen: set[int] = set()
        while target < 0:
            if target in seen:
                raise PotetoSyncParseError("Cyclic label resolution error")
            seen.add(target)
            target = label_targets[target]
        return target

    instrs = tuple(
        Instr(
            op=op,
            next_pc=_resolve(nxt),
            alt_pc=_resolve(alt) if op == OP_BRANCH else 0,
            dst=dst,
            var=var,
            fn1=fn1,
            fn2=fn2,
            label=lbl,
        )
        for (op, nxt, alt, dst, var, fn1, fn2, lbl) in raw_instrs
    )

    counts = ProcessOpCounts(
        fences=c_fences,
        store_rel=c_store_rel,
        cas=c_cas,
        store_rlx=c_store_rlx,
        load_rlx=c_load_rlx,
        enter_cs=c_enter_cs,
        exit_cs=c_exit_cs,
        emits=c_emits,
        asserts=c_asserts,
    )
    return CompiledProcess(
        name=proc_name,
        local_names=tuple(local_names),
        initial_locals=tuple(initial_locals),
        instrs=instrs,
        counts=counts,
    )


def compile_program(source: str) -> CompiledProgram:
    """Parse and compile a PotetoSync program into flat atomic instructions."""
    ast = parse_program(source)
    shared_names = tuple(name for name, _ in ast.shared_decls)
    shared_index = {name: i for i, name in enumerate(shared_names)}
    shared_set = frozenset(shared_names)
    initial_mem = tuple(val for _, val in ast.shared_decls)

    processes = tuple(
        _compile_process(p, shared_index, shared_set) for p in ast.processes
    )
    proc_index = {p.name: i for i, p in enumerate(processes)}

    per_proc = {
        p.name: {
            "fences": p.counts.fences,
            "store_rel": p.counts.store_rel,
            "cas": p.counts.cas,
            "strong_ops": p.counts.strong_ops,
            "store_rlx": p.counts.store_rlx,
            "load_rlx": p.counts.load_rlx,
            "enter_cs": p.counts.enter_cs,
            "exit_cs": p.counts.exit_cs,
            "emits": p.counts.emits,
            "asserts": p.counts.asserts,
        }
        for p in processes
    }
    op_counts = {
        "per_proc": per_proc,
        "total_fences": sum(p.counts.fences for p in processes),
        "total_store_rel": sum(p.counts.store_rel for p in processes),
        "total_cas": sum(p.counts.cas for p in processes),
        "total_strong_ops": sum(p.counts.strong_ops for p in processes),
    }

    return CompiledProgram(
        ast=ast,
        shared_names=shared_names,
        shared_index=shared_index,
        initial_mem=initial_mem,
        processes=processes,
        proc_index=proc_index,
        op_counts=op_counts,
    )


# ---------------------------------------------------------------------------
# Configuration, Results, and Budget Enforcement
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TerminalSnapshot:
    mem: dict[str, int]
    events: tuple[tuple[str, int], ...]
    cs_visits: dict[str, int]


TerminalInvariantFn = Callable[[TerminalSnapshot], str | None]
AllTerminalsInvariantFn = Callable[[list[TerminalSnapshot]], str | None]


@dataclass
class CheckConfig:
    max_states: int = 80_000
    max_buf_per_var: int = 3
    max_events: int = 12
    check_deadlock: bool = True
    # Static budget limits
    forbid_cas: bool = False
    forbid_fence: bool = False
    forbid_store_rel: bool = False
    max_fences_per_proc: int | None = None
    max_fences_total: int | None = None
    max_store_rel_per_proc: int | None = None
    max_store_rel_total: int | None = None
    max_cas_per_proc: int | None = None
    max_cas_total: int | None = None
    max_strong_ops_per_proc: int | None = None
    max_strong_ops_total: int | None = None
    max_strong_ops_by_proc: dict[str, int] | None = None
    # Structural & dynamic requirements
    required_processes: tuple[str, ...] | None = None
    required_initial_shared: dict[str, int] | None = None
    require_cs_visits: dict[str, int] | None = None
    terminal_invariant: TerminalInvariantFn | None = None
    all_terminals_invariant: AllTerminalsInvariantFn | None = None


@dataclass
class ModelCheckResult:
    safe: bool
    states_explored: int
    terminal_states: int
    violation_type: str | None = None
    violation_message: str | None = None
    counterexample: list[str] | None = None
    op_counts: dict[str, Any] = field(default_factory=dict)
    terminal_snapshots: list[TerminalSnapshot] = field(default_factory=list)

    def raise_if_unsafe(self) -> None:
        if not self.safe:
            cls = _VIOLATION_CLASSES.get(self.violation_type or "", PotetoSyncError)
            raise cls(self.violation_message or "Model check failed")


@dataclass
class ReplayResult:
    valid_schedule: bool
    triggered_violation: bool
    violation_type: str | None = None
    violation_message: str | None = None
    steps_executed: int = 0
    terminated: bool = False
    final_mem: dict[str, int] = field(default_factory=dict)
    events: tuple[tuple[str, int], ...] = ()
    error: str | None = None


def check_budget(compiled: CompiledProgram, config: CheckConfig) -> None:
    """Validate structural requirements and static strong-op budgets."""
    counts = compiled.op_counts
    proc_names = tuple(p.name for p in compiled.processes)

    if config.required_processes is not None:
        if set(proc_names) != set(config.required_processes):
            raise PotetoSyncBudgetError(
                f"Expected processes {list(config.required_processes)}, "
                f"found {list(proc_names)}"
            )

    if config.required_initial_shared is not None:
        init_map = dict(zip(compiled.shared_names, compiled.initial_mem))
        for var, req_val in config.required_initial_shared.items():
            if var not in init_map:
                raise PotetoSyncBudgetError(
                    f"Missing required shared variable {var!r} (initial value {req_val})"
                )
            if init_map[var] != req_val:
                raise PotetoSyncBudgetError(
                    f"Shared variable {var!r} must be initialized to {req_val}, "
                    f"got {init_map[var]}"
                )

    if config.forbid_cas and counts["total_cas"] > 0:
        raise PotetoSyncBudgetError(
            f"CAS is forbidden for this task, but found {counts['total_cas']} cas op(s)"
        )
    if config.forbid_fence and counts["total_fences"] > 0:
        raise PotetoSyncBudgetError(
            f"fence is forbidden for this task, but found {counts['total_fences']} fence(s)"
        )
    if config.forbid_store_rel and counts["total_store_rel"] > 0:
        raise PotetoSyncBudgetError(
            f"store_rel is forbidden for this task, but found {counts['total_store_rel']} store_rel op(s)"
        )

    if config.max_fences_total is not None and counts["total_fences"] > config.max_fences_total:
        raise PotetoSyncBudgetError(
            f"Total fences {counts['total_fences']} exceeds budget {config.max_fences_total}"
        )
    if (
        config.max_store_rel_total is not None
        and counts["total_store_rel"] > config.max_store_rel_total
    ):
        raise PotetoSyncBudgetError(
            f"Total store_rel {counts['total_store_rel']} exceeds budget {config.max_store_rel_total}"
        )
    if config.max_cas_total is not None and counts["total_cas"] > config.max_cas_total:
        raise PotetoSyncBudgetError(
            f"Total cas {counts['total_cas']} exceeds budget {config.max_cas_total}"
        )
    if (
        config.max_strong_ops_total is not None
        and counts["total_strong_ops"] > config.max_strong_ops_total
    ):
        raise PotetoSyncBudgetError(
            f"Total strong ops (fence + store_rel + cas) = {counts['total_strong_ops']} "
            f"exceeds budget {config.max_strong_ops_total}"
        )

    for p in compiled.processes:
        pc = p.counts
        if config.max_fences_per_proc is not None and pc.fences > config.max_fences_per_proc:
            raise PotetoSyncBudgetError(
                f"Process {p.name} uses {pc.fences} fence(s), exceeding per-process budget "
                f"{config.max_fences_per_proc}"
            )
        if (
            config.max_store_rel_per_proc is not None
            and pc.store_rel > config.max_store_rel_per_proc
        ):
            raise PotetoSyncBudgetError(
                f"Process {p.name} uses {pc.store_rel} store_rel op(s), exceeding per-process "
                f"budget {config.max_store_rel_per_proc}"
            )
        if config.max_cas_per_proc is not None and pc.cas > config.max_cas_per_proc:
            raise PotetoSyncBudgetError(
                f"Process {p.name} uses {pc.cas} cas op(s), exceeding per-process budget "
                f"{config.max_cas_per_proc}"
            )
        if (
            config.max_strong_ops_per_proc is not None
            and pc.strong_ops > config.max_strong_ops_per_proc
        ):
            raise PotetoSyncBudgetError(
                f"Process {p.name} uses {pc.strong_ops} strong op(s), exceeding per-process "
                f"budget {config.max_strong_ops_per_proc}"
            )
        if (
            config.max_strong_ops_by_proc is not None
            and p.name in config.max_strong_ops_by_proc
            and pc.strong_ops > config.max_strong_ops_by_proc[p.name]
        ):
            raise PotetoSyncBudgetError(
                f"Process {p.name} uses {pc.strong_ops} strong op(s), exceeding budget "
                f"{config.max_strong_ops_by_proc[p.name]} for {p.name}"
            )


# ---------------------------------------------------------------------------
# Single-Step Transition Engine (Shared by BFS Model Checker and Replayer)
# ---------------------------------------------------------------------------

# State tuple layout:
# (pcs, locs, mem, bufs, in_cs, cs_visits, events)
State = tuple[
    tuple[int, ...],
    tuple[tuple[int, ...], ...],
    tuple[int, ...],
    tuple[tuple[tuple[int, ...], ...], ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[tuple[int, int], ...],
]


def _initial_state(compiled: CompiledProgram) -> State:
    n_procs = len(compiled.processes)
    n_shared = len(compiled.shared_names)
    pcs = (0,) * n_procs
    locs = tuple(p.initial_locals for p in compiled.processes)
    mem = compiled.initial_mem
    empty_proc_buf: tuple[tuple[int, ...], ...] = ((),) * n_shared
    bufs = (empty_proc_buf,) * n_procs
    in_cs = (0,) * n_procs
    cs_visits = (0,) * n_procs
    events: tuple[tuple[int, int], ...] = ()
    return (pcs, locs, mem, bufs, in_cs, cs_visits, events)


def _step_flush(
    state: State, p_idx: int, v_idx: int
) -> State:
    pcs, locs, mem, bufs, in_cs, cs_visits, events = state
    p_buf = bufs[p_idx]
    v_queue = p_buf[v_idx]
    val = v_queue[0]
    new_v_queue = v_queue[1:]
    new_p_buf = p_buf[:v_idx] + (new_v_queue,) + p_buf[v_idx + 1 :]
    new_bufs = bufs[:p_idx] + (new_p_buf,) + bufs[p_idx + 1 :]
    new_mem = mem[:v_idx] + (val,) + mem[v_idx + 1 :]
    return (pcs, locs, new_mem, new_bufs, in_cs, cs_visits, events)


def _step_proc(
    compiled: CompiledProgram,
    state: State,
    p_idx: int,
    empty_proc_buf: tuple[tuple[int, ...], ...],
    max_buf_per_var: int,
    max_events: int,
    track_cs_visits: bool,
    max_cs_visit_cap: int,
) -> tuple[State | None, str | None, str | None]:
    """Attempt to execute 1 atomic instruction for process `p_idx`.

    Returns `(next_state, violation_type, violation_message)`.
    If the instruction is currently blocked (precondition not met or terminated),
    returns `(None, None, None)`.
    """
    pcs, locs, mem, bufs, in_cs, cs_visits, events = state
    proc = compiled.processes[p_idx]
    pc = pcs[p_idx]
    if pc >= len(proc.instrs):
        return None, None, None

    instr = proc.instrs[pc]
    op = instr.op
    p_loc = locs[p_idx]
    p_buf = bufs[p_idx]

    # Precondition checks
    if op == OP_STORE_RLX:
        if len(p_buf[instr.var]) >= max_buf_per_var:
            return None, None, None
    elif op == OP_FENCE or op == OP_STORE_REL or op == OP_CAS:
        if p_buf != empty_proc_buf:
            return None, None, None

    new_locs = locs
    new_mem = mem
    new_bufs = bufs
    new_in_cs = in_cs
    new_cs_visits = cs_visits
    new_events = events
    next_pc = instr.next_pc

    try:
        if op == OP_ASSIGN:
            val = instr.fn1(p_loc)  # type: ignore[misc]
            dst = instr.dst
            new_p_loc = p_loc[:dst] + (val,) + p_loc[dst + 1 :]
            new_locs = locs[:p_idx] + (new_p_loc,) + locs[p_idx + 1 :]

        elif op == OP_LOAD_RLX:
            v_q = p_buf[instr.var]
            val = v_q[-1] if v_q else mem[instr.var]
            dst = instr.dst
            new_p_loc = p_loc[:dst] + (val,) + p_loc[dst + 1 :]
            new_locs = locs[:p_idx] + (new_p_loc,) + locs[p_idx + 1 :]

        elif op == OP_STORE_RLX or op == OP_STORE_REL:
            val = instr.fn1(p_loc)  # type: ignore[misc]
            v = instr.var
            new_v_q = p_buf[v] + (val,)
            new_p_buf = p_buf[:v] + (new_v_q,) + p_buf[v + 1 :]
            new_bufs = bufs[:p_idx] + (new_p_buf,) + bufs[p_idx + 1 :]

        elif op == OP_FENCE or op == OP_SKIP or op == OP_JUMP:
            pass

        elif op == OP_CAS:
            exp = instr.fn1(p_loc)  # type: ignore[misc]
            des = instr.fn2(p_loc)  # type: ignore[misc]
            v = instr.var
            if mem[v] == exp:
                new_mem = mem[:v] + (des,) + mem[v + 1 :]
                ok = 1
            else:
                ok = 0
            dst = instr.dst
            new_p_loc = p_loc[:dst] + (ok,) + p_loc[dst + 1 :]
            new_locs = locs[:p_idx] + (new_p_loc,) + locs[p_idx + 1 :]

        elif op == OP_ENTER_CS:
            if in_cs[p_idx] == 1:
                return (
                    None,
                    "MutualExclusionError",
                    f"Process {proc.name} executed enter_cs while already in critical section",
                )
            new_in_cs = in_cs[:p_idx] + (1,) + in_cs[p_idx + 1 :]
            if sum(new_in_cs) > 1:
                holders = [
                    compiled.processes[i].name
                    for i, flag in enumerate(new_in_cs)
                    if flag == 1
                ]
                return (
                    None,
                    "MutualExclusionError",
                    f"Simultaneous critical section entry by {', '.join(holders)}",
                )
            if track_cs_visits:
                nv = min(cs_visits[p_idx] + 1, max_cs_visit_cap)
                new_cs_visits = cs_visits[:p_idx] + (nv,) + cs_visits[p_idx + 1 :]

        elif op == OP_EXIT_CS:
            if in_cs[p_idx] == 0:
                return (
                    None,
                    "MutualExclusionError",
                    f"Process {proc.name} executed exit_cs while not in critical section",
                )
            new_in_cs = in_cs[:p_idx] + (0,) + in_cs[p_idx + 1 :]

        elif op == OP_EMIT:
            val = instr.fn1(p_loc)  # type: ignore[misc]
            if len(events) >= max_events:
                return (
                    None,
                    "RuntimeViolation",
                    f"Process {proc.name} emit() exceeded max_events={max_events}",
                )
            new_events = events + ((p_idx, val),)

        elif op == OP_ASSERT:
            cond_val = instr.fn1(p_loc)  # type: ignore[misc]
            if cond_val == 0:
                return (
                    None,
                    "AssertionViolation",
                    f"Assertion failed in process {proc.name} at pc={pc}",
                )

        elif op == OP_BRANCH:
            cond_val = instr.fn1(p_loc)  # type: ignore[misc]
            next_pc = instr.next_pc if cond_val != 0 else instr.alt_pc

    except _EvalRuntimeError as exc:
        return None, "RuntimeViolation", f"Process {proc.name} at pc={pc}: {exc}"

    # Check if process terminated while still holding CS
    if next_pc >= len(proc.instrs) and new_in_cs[p_idx] == 1:
        return (
            None,
            "MutualExclusionError",
            f"Process {proc.name} terminated while still inside critical section",
        )

    new_pcs = pcs[:p_idx] + (next_pc,) + pcs[p_idx + 1 :]
    return (new_pcs, new_locs, new_mem, new_bufs, new_in_cs, new_cs_visits, new_events), None, None


def _reconstruct_trace(
    parent_id: list[int], parent_action: list[str], sid: int, final_action: str | None = None
) -> list[str]:
    actions: list[str] = []
    if final_action is not None:
        actions.append(final_action)
    cur = sid
    while parent_id[cur] != -1:
        actions.append(parent_action[cur])
        cur = parent_id[cur]
    actions.reverse()
    return actions


def _make_snapshot(compiled: CompiledProgram, state: State) -> TerminalSnapshot:
    _pcs, _locs, mem, _bufs, _in_cs, cs_visits, events = state
    mem_dict = {compiled.shared_names[i]: mem[i] for i in range(len(compiled.shared_names))}
    ev_named = tuple((compiled.processes[pid].name, val) for pid, val in events)
    cs_dict = {compiled.processes[i].name: cs_visits[i] for i in range(len(compiled.processes))}
    return TerminalSnapshot(mem=mem_dict, events=ev_named, cs_visits=cs_dict)


# ---------------------------------------------------------------------------
# Exact Explicit-State BFS Model Checker
# ---------------------------------------------------------------------------


def model_check(
    source: str,
    config: CheckConfig | None = None,
) -> ModelCheckResult:
    """Exhaustively explore ALL reachable PSO states via BFS.

    Raises:
        PotetoSyncParseError: on syntax or static-semantic errors.
        PotetoSyncBudgetError: on static budget or required-structure violations.

    Returns:
        ModelCheckResult describing safety, states explored, terminal states,
        and shortest counterexample schedule on any violation.
    """
    cfg = config if config is not None else CheckConfig()
    compiled = compile_program(source)
    check_budget(compiled, cfg)

    n_procs = len(compiled.processes)
    n_shared = len(compiled.shared_names)
    proc_lens = tuple(len(p.instrs) for p in compiled.processes)
    proc_names = tuple(p.name for p in compiled.processes)
    shared_names = compiled.shared_names
    flush_labels = tuple(
        tuple(f"FLUSH:{proc_names[p]}:{shared_names[v]}" for v in range(n_shared))
        for p in range(n_procs)
    )
    empty_proc_buf: tuple[tuple[int, ...], ...] = ((),) * n_shared
    empty_all_bufs = (empty_proc_buf,) * n_procs

    track_cs = cfg.require_cs_visits is not None
    max_cs_cap = (max(cfg.require_cs_visits.values()) + 1) if cfg.require_cs_visits else 2

    s0 = _initial_state(compiled)
    state_to_id: dict[State, int] = {s0: 0}
    id_to_state: list[State] = [s0]
    parent_id: list[int] = [-1]
    parent_action: list[str] = [""]
    rev_adj: list[list[int]] = [[]] if cfg.check_deadlock else []
    terminal_ids: list[int] = []
    terminal_snapshots: list[TerminalSnapshot] = []

    queue: deque[int] = deque([0])
    max_states = cfg.max_states
    max_buf = cfg.max_buf_per_var
    max_events = cfg.max_events

    while queue:
        sid = queue.popleft()
        st = id_to_state[sid]
        pcs, _locs, _mem, bufs, _in_cs, _cs_v, _events = st

        # Check terminal state
        if pcs == proc_lens and bufs == empty_all_bufs:
            terminal_ids.append(sid)
            snap = _make_snapshot(compiled, st)
            terminal_snapshots.append(snap)
            if cfg.require_cs_visits is not None:
                for pname, req_cnt in cfg.require_cs_visits.items():
                    actual = snap.cs_visits.get(pname, 0)
                    if actual != req_cnt:
                        return ModelCheckResult(
                            safe=False,
                            states_explored=len(id_to_state),
                            terminal_states=len(terminal_ids),
                            violation_type="InvariantViolation",
                            violation_message=(
                                f"Terminal state violated CS visit count for {pname}: "
                                f"expected {req_cnt}, got {actual}"
                            ),
                            counterexample=_reconstruct_trace(parent_id, parent_action, sid),
                            op_counts=compiled.op_counts,
                        )
            if cfg.terminal_invariant is not None:
                err = cfg.terminal_invariant(snap)
                if err is not None:
                    return ModelCheckResult(
                        safe=False,
                        states_explored=len(id_to_state),
                        terminal_states=len(terminal_ids),
                        violation_type="InvariantViolation",
                        violation_message=err,
                        counterexample=_reconstruct_trace(parent_id, parent_action, sid),
                        op_counts=compiled.op_counts,
                    )
            continue

        out_degree = 0

        # 1. Process instruction transitions
        for p_idx in range(n_procs):
            if pcs[p_idx] >= proc_lens[p_idx]:
                continue
            nxt, vtype, vmsg = _step_proc(
                compiled,
                st,
                p_idx,
                empty_proc_buf,
                max_buf,
                max_events,
                track_cs,
                max_cs_cap,
            )
            if vtype is not None:
                return ModelCheckResult(
                    safe=False,
                    states_explored=len(id_to_state),
                    terminal_states=len(terminal_ids),
                    violation_type=vtype,
                    violation_message=vmsg,
                    counterexample=_reconstruct_trace(
                        parent_id, parent_action, sid, final_action=proc_names[p_idx]
                    ),
                    op_counts=compiled.op_counts,
                )
            if nxt is None:
                continue
            out_degree += 1
            nid = state_to_id.get(nxt)
            if nid is None:
                nid = len(id_to_state)
                if nid >= max_states:
                    return ModelCheckResult(
                        safe=False,
                        states_explored=nid,
                        terminal_states=len(terminal_ids),
                        violation_type="StateSpaceExceededError",
                        violation_message=f"State space exceeded max_states={max_states}",
                        op_counts=compiled.op_counts,
                    )
                state_to_id[nxt] = nid
                id_to_state.append(nxt)
                parent_id.append(sid)
                parent_action.append(proc_names[p_idx])
                if cfg.check_deadlock:
                    rev_adj.append([sid])
                queue.append(nid)
            elif cfg.check_deadlock:
                rev_adj[nid].append(sid)

        # 2. Hardware per-variable store-buffer flush transitions
        for p_idx in range(n_procs):
            p_buf = bufs[p_idx]
            if p_buf == empty_proc_buf:
                continue
            for v_idx in range(n_shared):
                if not p_buf[v_idx]:
                    continue
                nxt = _step_flush(st, p_idx, v_idx)
                out_degree += 1
                nid = state_to_id.get(nxt)
                if nid is None:
                    nid = len(id_to_state)
                    if nid >= max_states:
                        return ModelCheckResult(
                            safe=False,
                            states_explored=nid,
                            terminal_states=len(terminal_ids),
                            violation_type="StateSpaceExceededError",
                            violation_message=f"State space exceeded max_states={max_states}",
                            op_counts=compiled.op_counts,
                        )
                    state_to_id[nxt] = nid
                    id_to_state.append(nxt)
                    parent_id.append(sid)
                    parent_action.append(flush_labels[p_idx][v_idx])
                    if cfg.check_deadlock:
                        rev_adj.append([sid])
                    queue.append(nid)
                elif cfg.check_deadlock:
                    rev_adj[nid].append(sid)

        if cfg.check_deadlock and out_degree == 0:
            return ModelCheckResult(
                safe=False,
                states_explored=len(id_to_state),
                terminal_states=len(terminal_ids),
                violation_type="DeadlockError",
                violation_message="Non-terminal state has 0 enabled transitions",
                counterexample=_reconstruct_trace(parent_id, parent_action, sid),
                op_counts=compiled.op_counts,
            )

    # Global deadlock / spin-livelock check: every reachable state must be able to
    # reach at least one terminal state (CTL: AG EF terminated).
    if cfg.check_deadlock:
        total_v = len(id_to_state)
        if not terminal_ids:
            return ModelCheckResult(
                safe=False,
                states_explored=total_v,
                terminal_states=0,
                violation_type="DeadlockError",
                violation_message="Program can never reach a terminal state (spin-deadlock / livelock)",
                counterexample=[],
                op_counts=compiled.op_counts,
            )
        can_reach = bytearray(total_v)
        rqueue: deque[int] = deque()
        for tid in terminal_ids:
            can_reach[tid] = 1
            rqueue.append(tid)
        while rqueue:
            u = rqueue.popleft()
            for prev in rev_adj[u]:
                if not can_reach[prev]:
                    can_reach[prev] = 1
                    rqueue.append(prev)
        for sid in range(total_v):
            if not can_reach[sid]:
                return ModelCheckResult(
                    safe=False,
                    states_explored=total_v,
                    terminal_states=len(terminal_ids),
                    violation_type="DeadlockError",
                    violation_message=(
                        "Reached a trap state from which no terminal state is reachable "
                        "(spin-deadlock / livelock)"
                    ),
                    counterexample=_reconstruct_trace(parent_id, parent_action, sid),
                    op_counts=compiled.op_counts,
                )

    if cfg.all_terminals_invariant is not None:
        err = cfg.all_terminals_invariant(terminal_snapshots)
        if err is not None:
            return ModelCheckResult(
                safe=False,
                states_explored=len(id_to_state),
                terminal_states=len(terminal_ids),
                violation_type="InvariantViolation",
                violation_message=err,
                op_counts=compiled.op_counts,
                terminal_snapshots=terminal_snapshots,
            )

    return ModelCheckResult(
        safe=True,
        states_explored=len(id_to_state),
        terminal_states=len(terminal_ids),
        op_counts=compiled.op_counts,
        terminal_snapshots=terminal_snapshots,
    )


# ---------------------------------------------------------------------------
# Deterministic Schedule Replayer
# ---------------------------------------------------------------------------


def replay_schedule(
    source: str,
    schedule: list[str] | tuple[str, ...],
    config: CheckConfig | None = None,
) -> ReplayResult:
    """Deterministically execute an explicit action schedule under PSO semantics.

    Actions are:
      - `"<ProcName>"` (e.g. `"P0"`) — execute 1 atomic step of that process
      - `"FLUSH:<ProcName>:<var>"` (e.g. `"FLUSH:P0:ready"`) — pop oldest write
        from `buf[ProcName][var]` and commit to `mem[var]`
    """
    cfg = config if config is not None else CheckConfig()
    if not isinstance(schedule, (list, tuple)) or not all(
        isinstance(a, str) for a in schedule
    ):
        return ReplayResult(
            valid_schedule=False,
            triggered_violation=False,
            error="Schedule must be a list of action strings",
        )

    compiled = compile_program(source)
    n_shared = len(compiled.shared_names)
    proc_lens = tuple(len(p.instrs) for p in compiled.processes)
    empty_proc_buf: tuple[tuple[int, ...], ...] = ((),) * n_shared
    empty_all_bufs = (empty_proc_buf,) * len(compiled.processes)
    track_cs = cfg.require_cs_visits is not None
    max_cs_cap = (max(cfg.require_cs_visits.values()) + 1) if cfg.require_cs_visits else 2

    st = _initial_state(compiled)

    for step_idx, raw_action in enumerate(schedule):
        action = raw_action.strip()
        if action.startswith("FLUSH:"):
            parts = action.split(":")
            if len(parts) != 3:
                return ReplayResult(
                    valid_schedule=False,
                    triggered_violation=False,
                    steps_executed=step_idx,
                    error=f"Step {step_idx}: malformed FLUSH action {action!r}; expected 'FLUSH:<Proc>:<var>'",
                )
            _, pname, vname = parts
            if pname not in compiled.proc_index:
                return ReplayResult(
                    valid_schedule=False,
                    triggered_violation=False,
                    steps_executed=step_idx,
                    error=f"Step {step_idx}: unknown process {pname!r} in {action!r}",
                )
            if vname not in compiled.shared_index:
                return ReplayResult(
                    valid_schedule=False,
                    triggered_violation=False,
                    steps_executed=step_idx,
                    error=f"Step {step_idx}: unknown shared variable {vname!r} in {action!r}",
                )
            p_idx = compiled.proc_index[pname]
            v_idx = compiled.shared_index[vname]
            if not st[3][p_idx][v_idx]:
                return ReplayResult(
                    valid_schedule=False,
                    triggered_violation=False,
                    steps_executed=step_idx,
                    error=f"Step {step_idx}: cannot {action}; store buffer buf[{pname}][{vname}] is empty",
                )
            st = _step_flush(st, p_idx, v_idx)
        else:
            if action not in compiled.proc_index:
                return ReplayResult(
                    valid_schedule=False,
                    triggered_violation=False,
                    steps_executed=step_idx,
                    error=f"Step {step_idx}: unknown process {action!r}",
                )
            p_idx = compiled.proc_index[action]
            proc = compiled.processes[p_idx]
            pc = st[0][p_idx]
            if pc >= len(proc.instrs):
                return ReplayResult(
                    valid_schedule=False,
                    triggered_violation=False,
                    steps_executed=step_idx,
                    error=f"Step {step_idx}: process {action} has already terminated",
                )
            nxt, vtype, vmsg = _step_proc(
                compiled,
                st,
                p_idx,
                empty_proc_buf,
                cfg.max_buf_per_var,
                cfg.max_events,
                track_cs,
                max_cs_cap,
            )
            if vtype is not None:
                snap = _make_snapshot(compiled, st)
                return ReplayResult(
                    valid_schedule=True,
                    triggered_violation=True,
                    violation_type=vtype,
                    violation_message=vmsg,
                    steps_executed=step_idx + 1,
                    terminated=False,
                    final_mem=snap.mem,
                    events=snap.events,
                )
            if nxt is None:
                instr = proc.instrs[pc]
                return ReplayResult(
                    valid_schedule=False,
                    triggered_violation=False,
                    steps_executed=step_idx,
                    error=(
                        f"Step {step_idx}: process {action} is blocked at {instr.label!r} "
                        f"(store buffer precondition not satisfied)"
                    ),
                )
            st = nxt

    snap = _make_snapshot(compiled, st)
    terminated = st[0] == proc_lens and st[3] == empty_all_bufs
    if terminated and cfg.terminal_invariant is not None:
        err = cfg.terminal_invariant(snap)
        if err is not None:
            return ReplayResult(
                valid_schedule=True,
                triggered_violation=True,
                violation_type="InvariantViolation",
                violation_message=err,
                steps_executed=len(schedule),
                terminated=True,
                final_mem=snap.mem,
                events=snap.events,
            )

    return ReplayResult(
        valid_schedule=True,
        triggered_violation=False,
        steps_executed=len(schedule),
        terminated=terminated,
        final_mem=snap.mem,
        events=snap.events,
    )
