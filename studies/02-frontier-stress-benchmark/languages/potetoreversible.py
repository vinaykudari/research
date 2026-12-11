"""PotetoReversible: Strictly bijective Janus-inspired reversible computing language.

Every statement in PotetoReversible has an exact, automatic syntactic inverse
(`invert_stmt`), allowing any procedure `proc foo(...)` to execute both forward
(`call foo(...)`) and backward (`uncall foo(...)`).

Key properties:
- No destructive `=` assignment; only invertible updates (`+=`, `-=`, `^=`) and `swap`.
- Strict self-reference prevention (static for scalars and target indices; dynamic
  cell-disjointness check for `arr[i] op= ... arr[j] ...` requiring `i != j`).
- Reversible conditionals `if entry_cond then ... [else ...] fi exit_cond`.
- Reversible loops `from entry_cond [do ...] [loop ...] until exit_cond`.
- Reversible local allocation with mandatory uncomputation:
  - Scalars: `local x = expr1 ... delocal x = expr2`
  - Fixed-size zero-initialized arrays: `local arr[size1] ... delocal arr[size2]`
- Pass-by-reference procedures with strict anti-aliasing checks and automatic
  bijection round-trip verification in `evaluate_tests`.
"""

from __future__ import annotations

import copy
import sys
from dataclasses import dataclass
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PotetoReversibleError(Exception):
    """Base exception for all PotetoReversible errors."""


class PotetoReversibleParseError(PotetoReversibleError):
    """Lexing or parsing error."""


class PotetoReversibleNameError(PotetoReversibleError):
    """Unknown procedure/variable or illegal local shadowing."""


class PotetoReversibleRuntimeError(PotetoReversibleError):
    """Base exception for runtime execution errors."""


class PotetoReversibleTypeError(PotetoReversibleRuntimeError):
    """Type mismatch (int vs bool vs array) or wrong procedure arity."""


class PotetoReversibleBoundsError(PotetoReversibleRuntimeError):
    """Out-of-bounds array access or invalid array allocation size."""


class PotetoReversibleZeroDivError(PotetoReversibleRuntimeError):
    """Division or modulo by zero."""


class PotetoReversibleValueError(PotetoReversibleRuntimeError):
    """Invalid value (e.g., negative or excessive bit-shift amount)."""


class PotetoReversibleStepLimitError(PotetoReversibleRuntimeError):
    """Execution exceeded the configured step budget."""


class PotetoReversibleRecursionError(PotetoReversibleRuntimeError):
    """Execution exceeded the configured call depth limit."""


class ReversibilityError(PotetoReversibleError):
    """Violation of strict bijectivity / reversibility invariants.

    Raised for:
    - Self-referencing updates (`x += x`, `arr[i] += arr[i]`, `arr[arr[0]] += 1`).
    - Self-referencing `swap` index expressions.
    - Variable aliasing in `call`/`uncall` argument lists.
    - Failed `if`/`fi` exit assertions.
    - Failed `from`/`until` entry or re-entry assertions.
    - Failed `local`/`delocal` value or all-zero array assertions.
    - Referencing a local variable inside its own `local`/`delocal` expressions.
    """


class ReversibilityRoundTripError(ReversibilityError):
    """Forward execution succeeded, but `uncall` failed to restore initial state."""


# ---------------------------------------------------------------------------
# Constants & Tokens
# ---------------------------------------------------------------------------

MAX_ARRAY_LEN = 200_000
MAX_SHIFT = 10_000

KEYWORDS: frozenset[str] = frozenset(
    {
        "proc",
        "end",
        "if",
        "then",
        "else",
        "fi",
        "from",
        "do",
        "loop",
        "until",
        "local",
        "delocal",
        "call",
        "uncall",
        "swap",
        "skip",
        "and",
        "or",
        "not",
        "len",
        "abs",
        "true",
        "false",
    }
)

_TWO_CHAR_OPS: dict[str, str] = {
    "+=": "PLUSEQ",
    "-=": "MINUSEQ",
    "^=": "XOREQ",
    "==": "EQEQ",
    "!=": "NEQ",
    "<=": "LE",
    ">=": "GE",
    "<<": "SHL",
    ">>": "SHR",
}

_ONE_CHAR_OPS: dict[str, str] = {
    "+": "PLUS",
    "-": "MINUS",
    "*": "STAR",
    "/": "SLASH",
    "%": "PERCENT",
    "&": "AMP",
    "|": "PIPE",
    "^": "CARET",
    "~": "TILDE",
    "<": "LT",
    ">": "GT",
    "=": "EQ",
    "(": "LPAREN",
    ")": "RPAREN",
    "[": "LBRACKET",
    "]": "RBRACKET",
    ",": "COMMA",
    ";": "SEMI",
}


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int
    col: int


def tokenize(source: str) -> list[Token]:
    """Tokenize PotetoReversible source code into a flat token stream."""
    tokens: list[Token] = []
    n = len(source)
    i = 0
    line = 1
    col = 1

    while i < n:
        ch = source[i]
        # Whitespace
        if ch in " \t\r":
            i += 1
            col += 1
            continue
        if ch == "\n":
            i += 1
            line += 1
            col = 1
            continue
        # Line comment
        if ch == "#":
            while i < n and source[i] != "\n":
                i += 1
            continue
        # Integer literal
        if ch.isdigit():
            start = i
            start_col = col
            while i < n and source[i].isdigit():
                i += 1
                col += 1
            tokens.append(Token("INT", source[start:i], line, start_col))
            continue
        # Identifier or keyword
        if ch.isalpha() or ch == "_":
            start = i
            start_col = col
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
                col += 1
            word = source[start:i]
            kind = word.upper() if word in KEYWORDS else "IDENT"
            tokens.append(Token(kind, word, line, start_col))
            continue
        # Two-character operators
        if i + 1 < n and source[i : i + 2] in _TWO_CHAR_OPS:
            op = source[i : i + 2]
            tokens.append(Token(_TWO_CHAR_OPS[op], op, line, col))
            i += 2
            col += 2
            continue
        # Single-character operators/punctuation
        if ch in _ONE_CHAR_OPS:
            tokens.append(Token(_ONE_CHAR_OPS[ch], ch, line, col))
            i += 1
            col += 1
            continue

        raise PotetoReversibleParseError(
            f"Line {line}, col {col}: unexpected character {ch!r}"
        )

    tokens.append(Token("EOF", "", line, col))
    return tokens


# ---------------------------------------------------------------------------
# AST Definitions
# ---------------------------------------------------------------------------


class Expr:
    """Base class for expression AST nodes."""

    line: int


@dataclass(frozen=True)
class IntLit(Expr):
    value: int
    line: int


@dataclass(frozen=True)
class BoolLit(Expr):
    value: bool
    line: int


@dataclass(frozen=True)
class VarExpr(Expr):
    name: str
    line: int


@dataclass(frozen=True)
class IndexExpr(Expr):
    array: str
    index: Expr
    line: int


@dataclass(frozen=True)
class LenExpr(Expr):
    array: str
    line: int


@dataclass(frozen=True)
class AbsExpr(Expr):
    expr: Expr
    line: int


@dataclass(frozen=True)
class UnaryOp(Expr):
    op: str  # "-", "~", "not"
    operand: Expr
    line: int


@dataclass(frozen=True)
class BinOp(Expr):
    op: str  # "+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"
    left: Expr
    right: Expr
    line: int


@dataclass(frozen=True)
class CmpOp(Expr):
    op: str  # "==", "!=", "<", "<=", ">", ">="
    left: Expr
    right: Expr
    line: int


@dataclass(frozen=True)
class BoolBinOp(Expr):
    op: str  # "and", "or"
    left: Expr
    right: Expr
    line: int


class LVal:
    """Base class for mutable target l-values."""

    line: int


@dataclass(frozen=True)
class ScalarLVal(LVal):
    name: str
    line: int


@dataclass(frozen=True)
class ArrayLVal(LVal):
    array: str
    index: Expr
    line: int


class Stmt:
    """Base class for strictly reversible statement AST nodes."""

    line: int


@dataclass(frozen=True)
class UpdateStmt(Stmt):
    target: LVal
    op: str  # "+=", "-=", "^="
    expr: Expr
    line: int


@dataclass(frozen=True)
class SwapStmt(Stmt):
    left: LVal
    right: LVal
    line: int


@dataclass(frozen=True)
class IfStmt(Stmt):
    entry_cond: Expr
    then_body: tuple[Stmt, ...]
    else_body: tuple[Stmt, ...]
    exit_cond: Expr
    line: int


@dataclass(frozen=True)
class LoopStmt(Stmt):
    entry_cond: Expr
    do_body: tuple[Stmt, ...]
    loop_body: tuple[Stmt, ...]
    exit_cond: Expr
    line: int


@dataclass(frozen=True)
class LocalScalarStmt(Stmt):
    name: str
    init_expr: Expr
    body: tuple[Stmt, ...]
    exit_expr: Expr
    line: int


@dataclass(frozen=True)
class LocalArrayStmt(Stmt):
    name: str
    init_size: Expr
    body: tuple[Stmt, ...]
    exit_size: Expr
    line: int


@dataclass(frozen=True)
class CallStmt(Stmt):
    proc_name: str
    args: tuple[str, ...]
    uncall: bool
    line: int


@dataclass(frozen=True)
class SkipStmt(Stmt):
    line: int


@dataclass(frozen=True)
class ProcDef:
    name: str
    params: tuple[str, ...]
    body: tuple[Stmt, ...]
    inv_body: tuple[Stmt, ...]
    line: int


@dataclass(frozen=True)
class Program:
    procs: dict[str, ProcDef]


# ---------------------------------------------------------------------------
# Exact Automatic Statement & Block Inversion
# ---------------------------------------------------------------------------

_INVERSE_UPDATE_OP: dict[str, str] = {
    "+=": "-=",
    "-=": "+=",
    "^=": "^=",
}


def invert_stmt(stmt: Stmt) -> Stmt:
    """Return the exact syntactic inverse of a PotetoReversible statement."""
    if isinstance(stmt, UpdateStmt):
        return UpdateStmt(
            target=stmt.target,
            op=_INVERSE_UPDATE_OP[stmt.op],
            expr=stmt.expr,
            line=stmt.line,
        )
    if isinstance(stmt, SwapStmt):
        return stmt
    if isinstance(stmt, IfStmt):
        return IfStmt(
            entry_cond=stmt.exit_cond,
            then_body=invert_block(stmt.then_body),
            else_body=invert_block(stmt.else_body),
            exit_cond=stmt.entry_cond,
            line=stmt.line,
        )
    if isinstance(stmt, LoopStmt):
        return LoopStmt(
            entry_cond=stmt.exit_cond,
            do_body=invert_block(stmt.do_body),
            loop_body=invert_block(stmt.loop_body),
            exit_cond=stmt.entry_cond,
            line=stmt.line,
        )
    if isinstance(stmt, LocalScalarStmt):
        return LocalScalarStmt(
            name=stmt.name,
            init_expr=stmt.exit_expr,
            body=invert_block(stmt.body),
            exit_expr=stmt.init_expr,
            line=stmt.line,
        )
    if isinstance(stmt, LocalArrayStmt):
        return LocalArrayStmt(
            name=stmt.name,
            init_size=stmt.exit_size,
            body=invert_block(stmt.body),
            exit_size=stmt.init_size,
            line=stmt.line,
        )
    if isinstance(stmt, CallStmt):
        return CallStmt(
            proc_name=stmt.proc_name,
            args=stmt.args,
            uncall=not stmt.uncall,
            line=stmt.line,
        )
    if isinstance(stmt, SkipStmt):
        return stmt
    raise PotetoReversibleError(f"Unsupported statement node for inversion: {type(stmt).__name__}")


def invert_block(stmts: Sequence[Stmt]) -> tuple[Stmt, ...]:
    """Return the exact inverse of a sequence of statements (reversed & inverted)."""
    return tuple(invert_stmt(s) for s in reversed(stmts))


# ---------------------------------------------------------------------------
# Static Reversibility Analysis Helpers
# ---------------------------------------------------------------------------


def _expr_value_refs(expr: Expr) -> set[str]:
    """Variable names whose mutable value (scalar or array element) is read by `expr`.

    Note: `len(arr)` depends only on the immutable fixed length of `arr`, so it
    does NOT read any mutable array element.
    """
    if isinstance(expr, (IntLit, BoolLit, LenExpr)):
        return set()
    if isinstance(expr, VarExpr):
        return {expr.name}
    if isinstance(expr, IndexExpr):
        return {expr.array} | _expr_value_refs(expr.index)
    if isinstance(expr, AbsExpr):
        return _expr_value_refs(expr.expr)
    if isinstance(expr, UnaryOp):
        return _expr_value_refs(expr.operand)
    if isinstance(expr, (BinOp, CmpOp, BoolBinOp)):
        return _expr_value_refs(expr.left) | _expr_value_refs(expr.right)
    return set()


def _expr_all_refs(expr: Expr) -> set[str]:
    """ALL variable names referenced anywhere in `expr`, including inside `len(...)`."""
    if isinstance(expr, (IntLit, BoolLit)):
        return set()
    if isinstance(expr, VarExpr):
        return {expr.name}
    if isinstance(expr, LenExpr):
        return {expr.array}
    if isinstance(expr, IndexExpr):
        return {expr.array} | _expr_all_refs(expr.index)
    if isinstance(expr, AbsExpr):
        return _expr_all_refs(expr.expr)
    if isinstance(expr, UnaryOp):
        return _expr_all_refs(expr.operand)
    if isinstance(expr, (BinOp, CmpOp, BoolBinOp)):
        return _expr_all_refs(expr.left) | _expr_all_refs(expr.right)
    return set()


def _validate_stmt_static(stmt: Stmt) -> None:
    """Enforce static reversibility constraints across a statement tree."""
    if isinstance(stmt, UpdateStmt):
        if isinstance(stmt.target, ScalarLVal):
            if stmt.target.name in _expr_all_refs(stmt.expr):
                raise ReversibilityError(
                    f"Line {stmt.line}: self-referencing update to scalar "
                    f"'{stmt.target.name}' is not reversible"
                )
        elif isinstance(stmt.target, ArrayLVal):
            arr = stmt.target.array
            if arr in _expr_value_refs(stmt.target.index):
                raise ReversibilityError(
                    f"Line {stmt.line}: target array '{arr}' cannot be read "
                    "inside its own index expression"
                )
    elif isinstance(stmt, SwapStmt):
        left, right = stmt.left, stmt.right
        # Target variables must not affect the index expressions of either side.
        if isinstance(left, ScalarLVal) and isinstance(right, ArrayLVal):
            if left.name in _expr_all_refs(right.index):
                raise ReversibilityError(
                    f"Line {stmt.line}: swap target '{left.name}' cannot appear "
                    "in the other operand's index expression"
                )
            if right.array in _expr_value_refs(right.index):
                raise ReversibilityError(
                    f"Line {stmt.line}: swap target array '{right.array}' cannot "
                    "be read inside its own index expression"
                )
        elif isinstance(left, ArrayLVal) and isinstance(right, ScalarLVal):
            if right.name in _expr_all_refs(left.index):
                raise ReversibilityError(
                    f"Line {stmt.line}: swap target '{right.name}' cannot appear "
                    "in the other operand's index expression"
                )
            if left.array in _expr_value_refs(left.index):
                raise ReversibilityError(
                    f"Line {stmt.line}: swap target array '{left.array}' cannot "
                    "be read inside its own index expression"
                )
        elif isinstance(left, ArrayLVal) and isinstance(right, ArrayLVal):
            targets = {left.array, right.array}
            if targets & _expr_value_refs(left.index) or targets & _expr_value_refs(right.index):
                raise ReversibilityError(
                    f"Line {stmt.line}: swap target arrays cannot be read inside "
                    "swap index expressions"
                )
    elif isinstance(stmt, IfStmt):
        for s in stmt.then_body:
            _validate_stmt_static(s)
        for s in stmt.else_body:
            _validate_stmt_static(s)
    elif isinstance(stmt, LoopStmt):
        for s in stmt.do_body:
            _validate_stmt_static(s)
        for s in stmt.loop_body:
            _validate_stmt_static(s)
    elif isinstance(stmt, LocalScalarStmt):
        if stmt.name in _expr_all_refs(stmt.init_expr):
            raise ReversibilityError(
                f"Line {stmt.line}: local variable '{stmt.name}' cannot appear "
                "in its own initial expression"
            )
        if stmt.name in _expr_all_refs(stmt.exit_expr):
            raise ReversibilityError(
                f"Line {stmt.line}: local variable '{stmt.name}' cannot appear "
                "in its own delocal expression"
            )
        for s in stmt.body:
            _validate_stmt_static(s)
    elif isinstance(stmt, LocalArrayStmt):
        if stmt.name in _expr_all_refs(stmt.init_size):
            raise ReversibilityError(
                f"Line {stmt.line}: local array '{stmt.name}' cannot appear "
                "in its own initial size expression"
            )
        if stmt.name in _expr_all_refs(stmt.exit_size):
            raise ReversibilityError(
                f"Line {stmt.line}: local array '{stmt.name}' cannot appear "
                "in its own delocal size expression"
            )
        for s in stmt.body:
            _validate_stmt_static(s)
    elif isinstance(stmt, CallStmt):
        if len(set(stmt.args)) != len(stmt.args):
            raise ReversibilityError(
                f"Line {stmt.line}: duplicate argument in "
                f"{'uncall' if stmt.uncall else 'call'} to '{stmt.proc_name}' "
                "(variable aliasing is forbidden)"
            )


# ---------------------------------------------------------------------------
# Recursive-Descent Parser
# ---------------------------------------------------------------------------

_CMP_TOKENS: dict[str, str] = {
    "EQEQ": "==",
    "NEQ": "!=",
    "LT": "<",
    "LE": "<=",
    "GT": ">",
    "GE": ">=",
}

_UPDATE_TOKENS: dict[str, str] = {
    "PLUSEQ": "+=",
    "MINUSEQ": "-=",
    "XOREQ": "^=",
}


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
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def expect(self, kind: str, msg: str | None = None) -> Token:
        tok = self.peek()
        if tok.kind != kind:
            detail = msg or f"expected {kind}"
            raise PotetoReversibleParseError(
                f"Line {tok.line}, col {tok.col}: {detail}, got {tok.kind} ({tok.value!r})"
            )
        return self.advance()

    def skip_semis(self) -> None:
        while self.peek().kind == "SEMI":
            self.advance()

    def parse_program(self) -> Program:
        procs: dict[str, ProcDef] = {}
        self.skip_semis()
        while self.peek().kind != "EOF":
            proc = self.parse_proc()
            if proc.name in procs:
                raise PotetoReversibleParseError(
                    f"Line {proc.line}: duplicate procedure definition '{proc.name}'"
                )
            procs[proc.name] = proc
            self.skip_semis()
        return Program(procs=procs)

    def parse_proc(self) -> ProcDef:
        start_tok = self.expect("PROC", "expected 'proc' definition at top level")
        name_tok = self.expect("IDENT", "expected procedure name")
        self.expect("LPAREN", "expected '(' after procedure name")
        params: list[str] = []
        if self.peek().kind != "RPAREN":
            while True:
                p = self.expect("IDENT", "expected parameter name")
                if p.value in params:
                    raise PotetoReversibleParseError(
                        f"Line {p.line}: duplicate parameter '{p.value}' in proc '{name_tok.value}'"
                    )
                params.append(p.value)
                if self.peek().kind == "COMMA":
                    self.advance()
                    continue
                break
        self.expect("RPAREN", "expected ')' after parameter list")
        body = self.parse_stmts(stop_kinds={"END"})
        self.expect("END", f"expected 'end' to close proc '{name_tok.value}'")
        for s in body:
            _validate_stmt_static(s)
        return ProcDef(
            name=name_tok.value,
            params=tuple(params),
            body=body,
            inv_body=invert_block(body),
            line=start_tok.line,
        )

    def parse_stmts(self, stop_kinds: set[str]) -> tuple[Stmt, ...]:
        stmts: list[Stmt] = []
        self.skip_semis()
        while self.peek().kind not in stop_kinds and self.peek().kind != "EOF":
            stmts.append(self.parse_stmt())
            self.skip_semis()
        return tuple(stmts)

    def parse_stmt(self) -> Stmt:
        tok = self.peek()
        if tok.kind == "IF":
            return self.parse_if()
        if tok.kind == "FROM":
            return self.parse_loop()
        if tok.kind == "LOCAL":
            return self.parse_local()
        if tok.kind in ("CALL", "UNCALL"):
            return self.parse_call()
        if tok.kind == "SWAP":
            return self.parse_swap()
        if tok.kind == "SKIP":
            self.advance()
            return SkipStmt(line=tok.line)
        if tok.kind == "IDENT":
            return self.parse_update()
        raise PotetoReversibleParseError(
            f"Line {tok.line}, col {tok.col}: unexpected token {tok.value!r} at start of statement"
        )

    def parse_lval(self) -> LVal:
        name_tok = self.expect("IDENT", "expected variable name")
        if self.peek().kind == "LBRACKET":
            self.advance()
            idx_expr = self.parse_expr()
            self.expect("RBRACKET", "expected ']' after array index")
            return ArrayLVal(array=name_tok.value, index=idx_expr, line=name_tok.line)
        return ScalarLVal(name=name_tok.value, line=name_tok.line)

    def parse_update(self) -> UpdateStmt:
        target = self.parse_lval()
        op_tok = self.peek()
        if op_tok.kind == "EQ":
            raise PotetoReversibleParseError(
                f"Line {op_tok.line}, col {op_tok.col}: destructive assignment '=' is forbidden "
                "in PotetoReversible; use reversible updates (+=, -=, ^=) or swap"
            )
        if op_tok.kind not in _UPDATE_TOKENS:
            raise PotetoReversibleParseError(
                f"Line {op_tok.line}, col {op_tok.col}: expected reversible update operator "
                "(+=, -=, ^=), got {op_tok.value!r}"
            )
        self.advance()
        expr = self.parse_expr()
        return UpdateStmt(target=target, op=_UPDATE_TOKENS[op_tok.kind], expr=expr, line=target.line)

    def parse_swap(self) -> SwapStmt:
        tok = self.expect("SWAP")
        self.expect("LPAREN", "expected '(' after 'swap'")
        left = self.parse_lval()
        self.expect("COMMA", "expected ',' between swap operands")
        right = self.parse_lval()
        self.expect("RPAREN", "expected ')' after swap operands")
        return SwapStmt(left=left, right=right, line=tok.line)

    def parse_call(self) -> CallStmt:
        tok = self.advance()
        uncall = tok.kind == "UNCALL"
        name_tok = self.expect("IDENT", "expected procedure name")
        self.expect("LPAREN", "expected '(' after procedure name")
        args: list[str] = []
        if self.peek().kind != "RPAREN":
            while True:
                arg_tok = self.expect("IDENT", "call/uncall arguments must be variable names")
                if self.peek().kind == "LBRACKET":
                    bad = self.peek()
                    raise PotetoReversibleParseError(
                        f"Line {bad.line}, col {bad.col}: call/uncall arguments must be "
                        "plain variable names, not indexed elements"
                    )
                args.append(arg_tok.value)
                if self.peek().kind == "COMMA":
                    self.advance()
                    continue
                break
        self.expect("RPAREN", "expected ')' after argument list")
        return CallStmt(proc_name=name_tok.value, args=tuple(args), uncall=uncall, line=tok.line)

    def parse_if(self) -> IfStmt:
        tok = self.expect("IF")
        entry_cond = self.parse_expr()
        self.expect("THEN", "expected 'then' after 'if' condition")
        then_body = self.parse_stmts(stop_kinds={"ELSE", "FI"})
        else_body: tuple[Stmt, ...] = ()
        if self.peek().kind == "ELSE":
            self.advance()
            else_body = self.parse_stmts(stop_kinds={"FI"})
        self.expect("FI", "expected 'fi' to close 'if' statement")
        exit_cond = self.parse_expr()
        return IfStmt(
            entry_cond=entry_cond,
            then_body=then_body,
            else_body=else_body,
            exit_cond=exit_cond,
            line=tok.line,
        )

    def parse_loop(self) -> LoopStmt:
        tok = self.expect("FROM")
        entry_cond = self.parse_expr()
        do_body: tuple[Stmt, ...] = ()
        loop_body: tuple[Stmt, ...] = ()
        if self.peek().kind == "DO":
            self.advance()
            do_body = self.parse_stmts(stop_kinds={"LOOP", "UNTIL"})
        if self.peek().kind == "LOOP":
            self.advance()
            loop_body = self.parse_stmts(stop_kinds={"UNTIL"})
        self.expect("UNTIL", "expected 'until' to close 'from' loop")
        exit_cond = self.parse_expr()
        return LoopStmt(
            entry_cond=entry_cond,
            do_body=do_body,
            loop_body=loop_body,
            exit_cond=exit_cond,
            line=tok.line,
        )

    def parse_local(self) -> LocalScalarStmt | LocalArrayStmt:
        tok = self.expect("LOCAL")
        name_tok = self.expect("IDENT", "expected local variable name")
        if self.peek().kind == "LBRACKET":
            # Local fixed-size zero-initialized array: local arr[size1] ... delocal arr[size2]
            self.advance()
            init_size = self.parse_expr()
            self.expect("RBRACKET", "expected ']' after local array size")
            body = self.parse_stmts(stop_kinds={"DELOCAL"})
            self.expect("DELOCAL", f"expected 'delocal {name_tok.value}[...]'")
            end_name = self.expect("IDENT", "expected variable name after 'delocal'")
            if end_name.value != name_tok.value:
                raise PotetoReversibleParseError(
                    f"Line {end_name.line}: delocal '{end_name.value}' does not match "
                    f"opening local '{name_tok.value}' (line {tok.line})"
                )
            self.expect("LBRACKET", f"expected '[' in delocal for local array '{name_tok.value}'")
            exit_size = self.parse_expr()
            self.expect("RBRACKET", "expected ']' after delocal array size")
            return LocalArrayStmt(
                name=name_tok.value,
                init_size=init_size,
                body=body,
                exit_size=exit_size,
                line=tok.line,
            )

        # Local scalar: local x = expr1 ... delocal x = expr2
        self.expect("EQ", "expected '=' or '[' after local variable name")
        init_expr = self.parse_expr()
        body = self.parse_stmts(stop_kinds={"DELOCAL"})
        self.expect("DELOCAL", f"expected 'delocal {name_tok.value} = ...'")
        end_name = self.expect("IDENT", "expected variable name after 'delocal'")
        if end_name.value != name_tok.value:
            raise PotetoReversibleParseError(
                f"Line {end_name.line}: delocal '{end_name.value}' does not match "
                f"opening local '{name_tok.value}' (line {tok.line})"
            )
        self.expect("EQ", f"expected '=' in delocal for local scalar '{name_tok.value}'")
        exit_expr = self.parse_expr()
        return LocalScalarStmt(
            name=name_tok.value,
            init_expr=init_expr,
            body=body,
            exit_expr=exit_expr,
            line=tok.line,
        )

    # -- Expressions (Python-like precedence: comparisons below bitwise) --

    def parse_expr(self) -> Expr:
        return self.parse_or()

    def parse_or(self) -> Expr:
        node = self.parse_and()
        while self.peek().kind == "OR":
            tok = self.advance()
            right = self.parse_and()
            node = BoolBinOp(op="or", left=node, right=right, line=tok.line)
        return node

    def parse_and(self) -> Expr:
        node = self.parse_not()
        while self.peek().kind == "AND":
            tok = self.advance()
            right = self.parse_not()
            node = BoolBinOp(op="and", left=node, right=right, line=tok.line)
        return node

    def parse_not(self) -> Expr:
        if self.peek().kind == "NOT":
            tok = self.advance()
            operand = self.parse_not()
            return UnaryOp(op="not", operand=operand, line=tok.line)
        return self.parse_cmp()

    def parse_cmp(self) -> Expr:
        node = self.parse_bitor()
        if self.peek().kind in _CMP_TOKENS:
            tok = self.advance()
            right = self.parse_bitor()
            if self.peek().kind in _CMP_TOKENS:
                bad = self.peek()
                raise PotetoReversibleParseError(
                    f"Line {bad.line}, col {bad.col}: chained comparisons are not supported; "
                    "combine comparisons with 'and'"
                )
            node = CmpOp(op=_CMP_TOKENS[tok.kind], left=node, right=right, line=tok.line)
        return node

    def parse_bitor(self) -> Expr:
        node = self.parse_bitxor()
        while self.peek().kind == "PIPE":
            tok = self.advance()
            right = self.parse_bitxor()
            node = BinOp(op="|", left=node, right=right, line=tok.line)
        return node

    def parse_bitxor(self) -> Expr:
        node = self.parse_bitand()
        while self.peek().kind == "CARET":
            tok = self.advance()
            right = self.parse_bitand()
            node = BinOp(op="^", left=node, right=right, line=tok.line)
        return node

    def parse_bitand(self) -> Expr:
        node = self.parse_shift()
        while self.peek().kind == "AMP":
            tok = self.advance()
            right = self.parse_shift()
            node = BinOp(op="&", left=node, right=right, line=tok.line)
        return node

    def parse_shift(self) -> Expr:
        node = self.parse_add()
        while self.peek().kind in ("SHL", "SHR"):
            tok = self.advance()
            right = self.parse_add()
            node = BinOp(op=tok.value, left=node, right=right, line=tok.line)
        return node

    def parse_add(self) -> Expr:
        node = self.parse_mul()
        while self.peek().kind in ("PLUS", "MINUS"):
            tok = self.advance()
            right = self.parse_mul()
            node = BinOp(op=tok.value, left=node, right=right, line=tok.line)
        return node

    def parse_mul(self) -> Expr:
        node = self.parse_unary()
        while self.peek().kind in ("STAR", "SLASH", "PERCENT"):
            tok = self.advance()
            right = self.parse_unary()
            node = BinOp(op=tok.value, left=node, right=right, line=tok.line)
        return node

    def parse_unary(self) -> Expr:
        if self.peek().kind in ("MINUS", "TILDE"):
            tok = self.advance()
            operand = self.parse_unary()
            return UnaryOp(op=tok.value, operand=operand, line=tok.line)
        return self.parse_primary()

    def parse_primary(self) -> Expr:
        tok = self.peek()
        if tok.kind == "INT":
            self.advance()
            return IntLit(value=int(tok.value), line=tok.line)
        if tok.kind == "TRUE":
            self.advance()
            return BoolLit(value=True, line=tok.line)
        if tok.kind == "FALSE":
            self.advance()
            return BoolLit(value=False, line=tok.line)
        if tok.kind == "LEN":
            self.advance()
            self.expect("LPAREN", "expected '(' after 'len'")
            arr_tok = self.expect("IDENT", "expected array variable name inside 'len(...)'")
            self.expect("RPAREN", "expected ')' after array variable in 'len(...)'")
            return LenExpr(array=arr_tok.value, line=tok.line)
        if tok.kind == "ABS":
            self.advance()
            self.expect("LPAREN", "expected '(' after 'abs'")
            inner = self.parse_expr()
            self.expect("RPAREN", "expected ')' after 'abs(...)' argument")
            return AbsExpr(expr=inner, line=tok.line)
        if tok.kind == "LPAREN":
            self.advance()
            inner = self.parse_expr()
            self.expect("RPAREN", "expected ')' to close parenthesized expression")
            return inner
        if tok.kind == "IDENT":
            self.advance()
            if self.peek().kind == "LBRACKET":
                self.advance()
                idx_expr = self.parse_expr()
                self.expect("RBRACKET", "expected ']' after array index")
                return IndexExpr(array=tok.value, index=idx_expr, line=tok.line)
            return VarExpr(name=tok.value, line=tok.line)
        raise PotetoReversibleParseError(
            f"Line {tok.line}, col {tok.col}: unexpected token {tok.value!r} in expression"
        )


def parse(source: str) -> Program:
    """Parse PotetoReversible source code into a validated `Program`."""
    tokens = tokenize(source)
    return _Parser(tokens).parse_program()


# ---------------------------------------------------------------------------
# Runtime Storage Cells & Virtual Machine
# ---------------------------------------------------------------------------


class _ScalarCell:
    __slots__ = ("value",)

    def __init__(self, value: int) -> None:
        self.value = value


class _ArrayCell:
    __slots__ = ("values",)

    def __init__(self, values: list[int]) -> None:
        self.values = values


_Cell = _ScalarCell | _ArrayCell


def _to_cell(arg: Any) -> _Cell:
    if type(arg) is int:
        return _ScalarCell(arg)
    if type(arg) is list:
        out: list[int] = []
        for elem in arg:
            if type(elem) is not int:
                raise PotetoReversibleTypeError(
                    f"Array arguments must contain only ints, got {type(elem).__name__}"
                )
            out.append(elem)
        return _ArrayCell(out)
    raise PotetoReversibleTypeError(
        f"Procedure arguments must be int or list[int], got {type(arg).__name__}"
    )


def _from_cell(cell: _Cell) -> int | list[int]:
    if isinstance(cell, _ScalarCell):
        return cell.value
    return list(cell.values)


class _VM:
    def __init__(self, program: Program, max_steps: int, max_depth: int) -> None:
        self.program = program
        self.max_steps = max_steps
        self.max_depth = max_depth
        self.steps = 0
        self.depth = 0

    def _tick(self, line: int) -> None:
        self.steps += 1
        if self.steps > self.max_steps:
            raise PotetoReversibleStepLimitError(
                f"Line {line}: execution exceeded step limit ({self.max_steps})"
            )

    def call_proc(self, proc_name: str, cells: Sequence[_Cell], *, reverse: bool) -> None:
        if proc_name not in self.program.procs:
            raise PotetoReversibleNameError(f"Undefined procedure '{proc_name}'")
        proc = self.program.procs[proc_name]
        if len(cells) != len(proc.params):
            raise PotetoReversibleTypeError(
                f"Procedure '{proc_name}' expects {len(proc.params)} argument(s), "
                f"got {len(cells)}"
            )
        if len({id(c) for c in cells}) != len(cells):
            raise ReversibilityError(
                f"Aliasing forbidden: arguments to '{proc_name}' must be distinct variables"
            )
        self.depth += 1
        if self.depth > self.max_depth:
            raise PotetoReversibleRecursionError(
                f"Maximum call depth ({self.max_depth}) exceeded calling '{proc_name}'"
            )
        try:
            frame: dict[str, _Cell] = dict(zip(proc.params, cells))
            body = proc.inv_body if reverse else proc.body
            self._exec_block(body, frame)
        finally:
            self.depth -= 1

    def _exec_block(self, stmts: Sequence[Stmt], env: dict[str, _Cell]) -> None:
        for stmt in stmts:
            self._exec_stmt(stmt, env)

    def _exec_stmt(self, stmt: Stmt, env: dict[str, _Cell]) -> None:
        if isinstance(stmt, SkipStmt):
            self._tick(stmt.line)
            return

        if isinstance(stmt, UpdateStmt):
            self._tick(stmt.line)
            if isinstance(stmt.target, ScalarLVal):
                cell = self._lookup_scalar(stmt.target.name, env, stmt.line)
                rhs = self._eval_int(stmt.expr, env, forbidden_cell=(id(cell), None))
                cell.value = self._apply_update(cell.value, stmt.op, rhs)
            elif isinstance(stmt.target, ArrayLVal):
                arr = self._lookup_array(stmt.target.array, env, stmt.line)
                idx = self._eval_int(stmt.target.index, env, forbidden_cell=None)
                if idx < 0 or idx >= len(arr.values):
                    raise PotetoReversibleBoundsError(
                        f"Line {stmt.line}: index {idx} out of bounds for "
                        f"'{stmt.target.array}' (len={len(arr.values)})"
                    )
                rhs = self._eval_int(stmt.expr, env, forbidden_cell=(id(arr), idx))
                arr.values[idx] = self._apply_update(arr.values[idx], stmt.op, rhs)
            return

        if isinstance(stmt, SwapStmt):
            self._tick(stmt.line)
            c1, i1 = self._resolve_lval(stmt.left, env)
            c2, i2 = self._resolve_lval(stmt.right, env)
            if (id(c1), i1) == (id(c2), i2):
                return
            v1 = c1.value if i1 is None else c1.values[i1]  # type: ignore[union-attr]
            v2 = c2.value if i2 is None else c2.values[i2]  # type: ignore[union-attr]
            if i1 is None:
                c1.value = v2  # type: ignore[union-attr]
            else:
                c1.values[i1] = v2  # type: ignore[union-attr]
            if i2 is None:
                c2.value = v1  # type: ignore[union-attr]
            else:
                c2.values[i2] = v1  # type: ignore[union-attr]
            return

        if isinstance(stmt, IfStmt):
            self._tick(stmt.line)
            cond = self._eval_bool(stmt.entry_cond, env)
            if cond:
                self._exec_block(stmt.then_body, env)
                if not self._eval_bool(stmt.exit_cond, env):
                    raise ReversibilityError(
                        f"Line {stmt.line}: if/fi exit assertion failed "
                        "(entered then-branch, but fi exit condition was False)"
                    )
            else:
                self._exec_block(stmt.else_body, env)
                if self._eval_bool(stmt.exit_cond, env):
                    raise ReversibilityError(
                        f"Line {stmt.line}: if/fi exit assertion failed "
                        "(entered else-branch, but fi exit condition was True)"
                    )
            return

        if isinstance(stmt, LoopStmt):
            self._tick(stmt.line)
            if not self._eval_bool(stmt.entry_cond, env):
                raise ReversibilityError(
                    f"Line {stmt.line}: from/until entry assertion failed "
                    "(entry condition must be True on loop entry)"
                )
            while True:
                self._exec_block(stmt.do_body, env)
                self._tick(stmt.line)
                if self._eval_bool(stmt.exit_cond, env):
                    break
                self._exec_block(stmt.loop_body, env)
                self._tick(stmt.line)
                if self._eval_bool(stmt.entry_cond, env):
                    raise ReversibilityError(
                        f"Line {stmt.line}: from/until re-entry assertion failed "
                        "(entry condition must be False after loop body)"
                    )
            return

        if isinstance(stmt, LocalScalarStmt):
            self._tick(stmt.line)
            if stmt.name in env:
                raise PotetoReversibleNameError(
                    f"Line {stmt.line}: local variable '{stmt.name}' cannot shadow "
                    "existing variable in scope"
                )
            init_val = self._eval_int(stmt.init_expr, env, forbidden_cell=None)
            cell = _ScalarCell(init_val)
            env[stmt.name] = cell
            try:
                self._exec_block(stmt.body, env)
                exit_val = self._eval_int(stmt.exit_expr, env, forbidden_cell=None)
                if cell.value != exit_val:
                    raise ReversibilityError(
                        f"Line {stmt.line}: delocal mismatch for '{stmt.name}': "
                        f"actual={cell.value}, expected={exit_val}"
                    )
            finally:
                env.pop(stmt.name, None)
            return

        if isinstance(stmt, LocalArrayStmt):
            self._tick(stmt.line)
            if stmt.name in env:
                raise PotetoReversibleNameError(
                    f"Line {stmt.line}: local array '{stmt.name}' cannot shadow "
                    "existing variable in scope"
                )
            init_size = self._eval_int(stmt.init_size, env, forbidden_cell=None)
            if init_size < 0 or init_size > MAX_ARRAY_LEN:
                raise PotetoReversibleBoundsError(
                    f"Line {stmt.line}: invalid local array size {init_size} "
                    f"for '{stmt.name}' (must be in 0..{MAX_ARRAY_LEN})"
                )
            arr_cell = _ArrayCell([0] * init_size)
            env[stmt.name] = arr_cell
            try:
                self._exec_block(stmt.body, env)
                exit_size = self._eval_int(stmt.exit_size, env, forbidden_cell=None)
                if len(arr_cell.values) != exit_size:
                    raise ReversibilityError(
                        f"Line {stmt.line}: delocal size mismatch for array '{stmt.name}': "
                        f"actual_len={len(arr_cell.values)}, expected_len={exit_size}"
                    )
                for idx, v in enumerate(arr_cell.values):
                    if v != 0:
                        raise ReversibilityError(
                            f"Line {stmt.line}: delocal array '{stmt.name}' is not zeroed: "
                            f"{stmt.name}[{idx}] == {v}"
                        )
            finally:
                env.pop(stmt.name, None)
            return

        if isinstance(stmt, CallStmt):
            self._tick(stmt.line)
            arg_cells: list[_Cell] = []
            for name in stmt.args:
                if name not in env:
                    raise PotetoReversibleNameError(
                        f"Line {stmt.line}: undefined variable '{name}'"
                    )
                arg_cells.append(env[name])
            self.call_proc(stmt.proc_name, arg_cells, reverse=stmt.uncall)
            return

        raise PotetoReversibleError(f"Unknown statement type: {type(stmt).__name__}")

    @staticmethod
    def _apply_update(cur: int, op: str, rhs: int) -> int:
        if op == "+=":
            return cur + rhs
        if op == "-=":
            return cur - rhs
        if op == "^=":
            return cur ^ rhs
        raise PotetoReversibleError(f"Unknown update operator {op!r}")

    def _lookup_scalar(self, name: str, env: dict[str, _Cell], line: int) -> _ScalarCell:
        if name not in env:
            raise PotetoReversibleNameError(f"Line {line}: undefined variable '{name}'")
        cell = env[name]
        if not isinstance(cell, _ScalarCell):
            raise PotetoReversibleTypeError(
                f"Line {line}: expected scalar integer variable '{name}', got array"
            )
        return cell

    def _lookup_array(self, name: str, env: dict[str, _Cell], line: int) -> _ArrayCell:
        if name not in env:
            raise PotetoReversibleNameError(f"Line {line}: undefined variable '{name}'")
        cell = env[name]
        if not isinstance(cell, _ArrayCell):
            raise PotetoReversibleTypeError(
                f"Line {line}: expected array variable '{name}', got scalar int"
            )
        return cell

    def _resolve_lval(
        self, lval: LVal, env: dict[str, _Cell]
    ) -> tuple[_ScalarCell | _ArrayCell, int | None]:
        if isinstance(lval, ScalarLVal):
            return (self._lookup_scalar(lval.name, env, lval.line), None)
        if isinstance(lval, ArrayLVal):
            arr = self._lookup_array(lval.array, env, lval.line)
            idx = self._eval_int(lval.index, env, forbidden_cell=None)
            if idx < 0 or idx >= len(arr.values):
                raise PotetoReversibleBoundsError(
                    f"Line {lval.line}: index {idx} out of bounds for "
                    f"'{lval.array}' (len={len(arr.values)})"
                )
            return (arr, idx)
        raise PotetoReversibleError(f"Unknown lval: {type(lval).__name__}")

    def _eval_int(
        self,
        expr: Expr,
        env: dict[str, _Cell],
        forbidden_cell: tuple[int, int | None] | None,
    ) -> int:
        val = self._eval_expr(expr, env, forbidden_cell)
        if type(val) is not int:
            raise PotetoReversibleTypeError(
                f"Line {expr.line}: expected integer expression, got {type(val).__name__}"
            )
        return val

    def _eval_bool(self, expr: Expr, env: dict[str, _Cell]) -> bool:
        val = self._eval_expr(expr, env, forbidden_cell=None)
        if type(val) is not bool:
            raise PotetoReversibleTypeError(
                f"Line {expr.line}: expected boolean condition, got {type(val).__name__}"
            )
        return val

    def _eval_expr(
        self,
        expr: Expr,
        env: dict[str, _Cell],
        forbidden_cell: tuple[int, int | None] | None,
    ) -> int | bool:
        if isinstance(expr, IntLit):
            return expr.value
        if isinstance(expr, BoolLit):
            return expr.value
        if isinstance(expr, VarExpr):
            cell = self._lookup_scalar(expr.name, env, expr.line)
            if forbidden_cell is not None and (id(cell), None) == forbidden_cell:
                raise ReversibilityError(
                    f"Line {expr.line}: self-referencing read of '{expr.name}' is not reversible"
                )
            return cell.value
        if isinstance(expr, IndexExpr):
            arr = self._lookup_array(expr.array, env, expr.line)
            idx = self._eval_int(expr.index, env, forbidden_cell)
            if idx < 0 or idx >= len(arr.values):
                raise PotetoReversibleBoundsError(
                    f"Line {expr.line}: index {idx} out of bounds for "
                    f"'{expr.array}' (len={len(arr.values)})"
                )
            if forbidden_cell is not None and (id(arr), idx) == forbidden_cell:
                raise ReversibilityError(
                    f"Line {expr.line}: self-referencing array update at "
                    f"{expr.array}[{idx}] is not reversible"
                )
            return arr.values[idx]
        if isinstance(expr, LenExpr):
            arr = self._lookup_array(expr.array, env, expr.line)
            return len(arr.values)
        if isinstance(expr, AbsExpr):
            v = self._eval_int(expr.expr, env, forbidden_cell)
            return abs(v)
        if isinstance(expr, UnaryOp):
            if expr.op == "not":
                return not self._eval_bool(expr.operand, env)
            v = self._eval_int(expr.operand, env, forbidden_cell)
            if expr.op == "-":
                return -v
            if expr.op == "~":
                return ~v
            raise PotetoReversibleError(f"Unknown unary operator {expr.op!r}")
        if isinstance(expr, BoolBinOp):
            left_b = self._eval_bool(expr.left, env)
            if expr.op == "and":
                if not left_b:
                    return False
                return self._eval_bool(expr.right, env)
            if expr.op == "or":
                if left_b:
                    return True
                return self._eval_bool(expr.right, env)
            raise PotetoReversibleError(f"Unknown boolean operator {expr.op!r}")
        if isinstance(expr, CmpOp):
            left_i = self._eval_int(expr.left, env, forbidden_cell)
            right_i = self._eval_int(expr.right, env, forbidden_cell)
            if expr.op == "==":
                return left_i == right_i
            if expr.op == "!=":
                return left_i != right_i
            if expr.op == "<":
                return left_i < right_i
            if expr.op == "<=":
                return left_i <= right_i
            if expr.op == ">":
                return left_i > right_i
            if expr.op == ">=":
                return left_i >= right_i
            raise PotetoReversibleError(f"Unknown comparison operator {expr.op!r}")
        if isinstance(expr, BinOp):
            left_i = self._eval_int(expr.left, env, forbidden_cell)
            right_i = self._eval_int(expr.right, env, forbidden_cell)
            op = expr.op
            if op == "+":
                return left_i + right_i
            if op == "-":
                return left_i - right_i
            if op == "*":
                return left_i * right_i
            if op == "/":
                if right_i == 0:
                    raise PotetoReversibleZeroDivError(f"Line {expr.line}: integer division by zero")
                return left_i // right_i
            if op == "%":
                if right_i == 0:
                    raise PotetoReversibleZeroDivError(f"Line {expr.line}: integer modulo by zero")
                return left_i % right_i
            if op == "&":
                return left_i & right_i
            if op == "|":
                return left_i | right_i
            if op == "^":
                return left_i ^ right_i
            if op == "<<":
                if right_i < 0 or right_i > MAX_SHIFT:
                    raise PotetoReversibleValueError(
                        f"Line {expr.line}: invalid left shift amount {right_i} (must be 0..{MAX_SHIFT})"
                    )
                return left_i << right_i
            if op == ">>":
                if right_i < 0:
                    raise PotetoReversibleValueError(
                        f"Line {expr.line}: negative right shift amount {right_i}"
                    )
                return left_i >> right_i
            raise PotetoReversibleError(f"Unknown binary operator {op!r}")

        raise PotetoReversibleError(f"Unknown expression node: {type(expr).__name__}")


# ---------------------------------------------------------------------------
# Strict Equality & Public Execution / Evaluation API
# ---------------------------------------------------------------------------


def strict_equal(a: Any, b: Any) -> bool:
    """Strict structural equality where `bool != int` (`True != 1`, `False != 0`)."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(strict_equal(x, y) for x, y in zip(a, b))
    if type(a) is not type(b):
        return False
    return a == b


def _run_program(
    program: Program,
    proc_name: str,
    args: Sequence[Any],
    *,
    reverse: bool = False,
    max_steps: int = 200_000,
    max_depth: int = 100,
) -> tuple[Any, ...]:
    old_limit = sys.getrecursionlimit()
    needed = max(old_limit, max_depth * 8 + 500)
    raised = False
    if needed > old_limit:
        sys.setrecursionlimit(needed)
        raised = True

    try:
        cells = [_to_cell(copy.deepcopy(a)) for a in args]
        vm = _VM(program=program, max_steps=max_steps, max_depth=max_depth)
        vm.call_proc(proc_name, cells, reverse=reverse)
        return tuple(_from_cell(c) for c in cells)
    except RecursionError as exc:
        raise PotetoReversibleRecursionError(
            f"Maximum call depth ({max_depth}) exceeded"
        ) from exc
    finally:
        if raised:
            try:
                sys.setrecursionlimit(old_limit)
            except RecursionError:
                pass


def run_proc(
    source: str,
    proc_name: str,
    args: Sequence[Any],
    *,
    reverse: bool = False,
    max_steps: int = 200_000,
    max_depth: int = 100,
) -> tuple[Any, ...]:
    """Parse PotetoReversible `source` and run `proc_name` forward (`call`) or backward (`uncall`)."""
    program = parse(source)
    return _run_program(
        program=program,
        proc_name=proc_name,
        args=args,
        reverse=reverse,
        max_steps=max_steps,
        max_depth=max_depth,
    )


def run_roundtrip(
    source: str,
    proc_name: str,
    args: Sequence[Any],
    *,
    max_steps: int = 200_000,
    max_depth: int = 100,
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """Run `call proc_name(*args)` forward and `uncall proc_name(*final)` backward.

    Returns `(final_state, restored_state)`. Raises `ReversibilityRoundTripError`
    if backward execution fails or does not restore `args` bit-for-bit.
    """
    program = parse(source)
    init_state = tuple(copy.deepcopy(a) for a in args)
    final_state = _run_program(
        program=program,
        proc_name=proc_name,
        args=init_state,
        reverse=False,
        max_steps=max_steps,
        max_depth=max_depth,
    )
    try:
        restored_state = _run_program(
            program=program,
            proc_name=proc_name,
            args=final_state,
            reverse=True,
            max_steps=max_steps,
            max_depth=max_depth,
        )
    except PotetoReversibleError as err:
        raise ReversibilityRoundTripError(
            f"Backward execution (uncall {proc_name}) failed: {type(err).__name__}: {err}"
        ) from err

    if not strict_equal(restored_state, init_state):
        raise ReversibilityRoundTripError(
            f"Backward execution (uncall {proc_name}) did not restore initial state: "
            f"expected {init_state!r}, got {restored_state!r}"
        )
    return (final_state, restored_state)


def evaluate_tests(
    source: str,
    tests: Sequence[tuple[Sequence[Any], Sequence[Any]]],
    func_name: str = "solve",
    max_steps: int = 200_000,
    max_depth: int = 100,
) -> dict[str, Any]:
    """Evaluate PotetoReversible `source` against `(init_args, expected_final_args)` tests.

    For every test:
      1. Deep-copy `init_args` and run `call solve(*state)` forward.
      2. Verify `state == expected_final_args` strictly.
      3. AUTOMATIC ROUND-TRIP BIJECTION CHECK: starting from a fresh copy of `state`,
         run `uncall solve(*state)` backward and verify it succeeds and restores
         `init_args` bit-for-bit (otherwise fail with `ReversibilityRoundTripError`).
    """
    num_total = len(tests)
    try:
        program = parse(source)
    except PotetoReversibleError as err:
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": num_total,
            "error_type": type(err).__name__,
            "error_message": str(err),
            "first_failure": None,
        }

    num_passed = 0
    first_failure: dict[str, Any] | None = None

    for idx, (raw_init, raw_expected) in enumerate(tests):
        init_tuple = tuple(copy.deepcopy(a) for a in raw_init)
        exp_tuple = tuple(copy.deepcopy(a) for a in raw_expected)
        args_snapshot = copy.deepcopy(list(init_tuple))

        # 1. Forward execution
        try:
            actual_final = _run_program(
                program=program,
                proc_name=func_name,
                args=init_tuple,
                reverse=False,
                max_steps=max_steps,
                max_depth=max_depth,
            )
        except PotetoReversibleError as err:
            if first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "args": args_snapshot,
                    "expected": exp_tuple,
                    "actual": None,
                    "error_type": type(err).__name__,
                    "error_message": str(err),
                }
            continue

        # 2. Check forward result matches expected final state
        if not strict_equal(actual_final, exp_tuple):
            if first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "args": args_snapshot,
                    "expected": exp_tuple,
                    "actual": actual_final,
                    "error_type": None,
                    "error_message": None,
                }
            continue

        # 3. Automatic backward round-trip bijection check
        try:
            restored = _run_program(
                program=program,
                proc_name=func_name,
                args=actual_final,
                reverse=True,
                max_steps=max_steps,
                max_depth=max_depth,
            )
        except PotetoReversibleError as err:
            rt_err = ReversibilityRoundTripError(
                f"Backward execution (uncall {func_name}) failed: {type(err).__name__}: {err}"
            )
            if first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "args": args_snapshot,
                    "expected": exp_tuple,
                    "actual": None,
                    "error_type": type(rt_err).__name__,
                    "error_message": str(rt_err),
                }
            continue

        if not strict_equal(restored, init_tuple):
            rt_err = ReversibilityRoundTripError(
                f"Backward execution (uncall {func_name}) did not restore initial state: "
                f"expected {init_tuple!r}, got {restored!r}"
            )
            if first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "args": args_snapshot,
                    "expected": exp_tuple,
                    "actual": restored,
                    "error_type": type(rt_err).__name__,
                    "error_message": str(rt_err),
                }
            continue

        num_passed += 1

    passed = num_passed == num_total
    return {
        "passed": passed,
        "num_passed": num_passed,
        "num_total": num_total,
        "error_type": None if first_failure is None else first_failure["error_type"],
        "error_message": None if first_failure is None else first_failure["error_message"],
        "first_failure": first_failure,
    }


__all__ = [
    "MAX_ARRAY_LEN",
    "MAX_SHIFT",
    "KEYWORDS",
    "PotetoReversibleError",
    "PotetoReversibleParseError",
    "PotetoReversibleNameError",
    "PotetoReversibleRuntimeError",
    "PotetoReversibleTypeError",
    "PotetoReversibleBoundsError",
    "PotetoReversibleZeroDivError",
    "PotetoReversibleValueError",
    "PotetoReversibleStepLimitError",
    "PotetoReversibleRecursionError",
    "ReversibilityError",
    "ReversibilityRoundTripError",
    "Token",
    "Expr",
    "IntLit",
    "BoolLit",
    "VarExpr",
    "IndexExpr",
    "LenExpr",
    "AbsExpr",
    "UnaryOp",
    "BinOp",
    "CmpOp",
    "BoolBinOp",
    "LVal",
    "ScalarLVal",
    "ArrayLVal",
    "Stmt",
    "UpdateStmt",
    "SwapStmt",
    "IfStmt",
    "LoopStmt",
    "LocalScalarStmt",
    "LocalArrayStmt",
    "CallStmt",
    "SkipStmt",
    "ProcDef",
    "Program",
    "tokenize",
    "parse",
    "invert_stmt",
    "invert_block",
    "strict_equal",
    "run_proc",
    "run_roundtrip",
    "evaluate_tests",
]
