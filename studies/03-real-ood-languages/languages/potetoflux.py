"""PotetoFlux — Synchronous Multi-Clock Reactive Dataflow Language (Lustre/SCADE-inspired).

Features:
- Simultaneous, arbitrarily ordered, mutually cyclic infinite stream equations.
- Strict static types (`int`, `bool`, with `true != 1`) and static **dependent clock calculus**:
    * `base`
    * `ck on c`
    * `ck on not c`
    * Arbitrarily nestable sub-clocks (`base on valid on high_v`, etc.)
- Clock-polymorphic literals and clock-polymorphic stateful helper node calls.
- Static verification BEFORE execution:
    1. Name, arity, and strict base-type checking (`PotetoFluxNameError`, `PotetoFluxTypeError`)
    2. Static dependent clock unification & verification (`PotetoFluxClockError`)
    3. Exact 2-bit static initialization checking for unguarded `pre` (`PotetoFluxInitError`)
    4. Instantaneous data + clock causality cycle detection & topological sorting
       (`PotetoFluxCausalityError`)
- Synchronous multi-clock simulation engine where `pre(e)` and helper-node state advance
  strictly on active ticks of their own clock.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PotetoFluxError(Exception):
    """Base exception for all PotetoFlux errors."""


class PotetoFluxParseError(PotetoFluxError):
    """Lexical or syntactic error."""


class PotetoFluxStaticError(PotetoFluxError):
    """Base class for static semantic errors."""


class PotetoFluxNameError(PotetoFluxStaticError):
    """Unknown or duplicate identifier/node/equation error."""


class PotetoFluxTypeError(PotetoFluxStaticError):
    """Strict type or arity mismatch (`int` vs `bool`)."""


class PotetoFluxClockError(PotetoFluxStaticError):
    """Static clock calculus mismatch or missing multi-clock requirement."""


class PotetoFluxCausalityError(PotetoFluxStaticError):
    """Instantaneous data/clock dependency cycle or recursive node instantiation."""


class PotetoFluxInitError(PotetoFluxStaticError):
    """Unguarded `pre(...)` read on first tick (static or runtime)."""


class PotetoFluxRuntimeError(PotetoFluxError):
    """Base class for runtime execution errors."""


class PotetoFluxZeroDivError(PotetoFluxRuntimeError):
    """Division or modulo by zero."""


class PotetoFluxStepLimitError(PotetoFluxRuntimeError):
    """Execution exceeded maximum allowed synchronous ticks."""


# ---------------------------------------------------------------------------
# Types & Clocks
# ---------------------------------------------------------------------------


class BaseType(Enum):
    INT = "int"
    BOOL = "bool"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class Clock:
    """Base class for static clock types."""

    @property
    def depth(self) -> int:
        raise NotImplementedError

    def carriers(self) -> frozenset[str]:
        raise NotImplementedError


@dataclass(frozen=True)
class BaseClock(Clock):
    """Master clock of a node (`base`)."""

    @property
    def depth(self) -> int:
        return 0

    def carriers(self) -> frozenset[str]:
        return frozenset()

    def __str__(self) -> str:
        return "base"


@dataclass(frozen=True)
class OnClock(Clock):
    """Dependent sub-clock `<parent> on [not] <cond>`."""

    parent: Clock
    cond: str
    negated: bool = False

    @property
    def depth(self) -> int:
        return self.parent.depth + 1

    def carriers(self) -> frozenset[str]:
        return self.parent.carriers() | {self.cond}

    def __str__(self) -> str:
        if self.negated:
            return f"{self.parent} on not {self.cond}"
        return f"{self.parent} on {self.cond}"


BASE_CLOCK = BaseClock()


# ---------------------------------------------------------------------------
# Lexer
# ---------------------------------------------------------------------------


KEYWORDS: frozenset[str] = frozenset(
    {
        "node",
        "returns",
        "var",
        "let",
        "tel",
        "int",
        "bool",
        "true",
        "false",
        "if",
        "then",
        "else",
        "and",
        "or",
        "not",
        "pre",
        "when",
        "merge",
        "current",
    }
)


@dataclass(frozen=True)
class Token:
    kind: str  # "IDENT", "INT", "KW", "OP", "EOF"
    value: str
    line: int
    col: int


def tokenize(source: str) -> list[Token]:
    """Tokenize PotetoFlux source code."""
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
        # Line comment `-- ...`
        if ch == "-" and i + 1 < n and source[i + 1] == "-":
            while i < n and source[i] != "\n":
                i += 1
            continue
        # Two-char operators
        if i + 1 < n:
            two = source[i : i + 2]
            if two in ("->", "==", "!=", "<=", ">="):
                tokens.append(Token("OP", two, line, col))
                i += 2
                col += 2
                continue
        # Single-char operators / punctuation
        if ch in "+-*/%<>=(),:;":
            tokens.append(Token("OP", ch, line, col))
            i += 1
            col += 1
            continue
        # Integer literal
        if ch.isdigit():
            start_col = col
            start = i
            while i < n and source[i].isdigit():
                i += 1
                col += 1
            tokens.append(Token("INT", source[start:i], line, start_col))
            continue
        # Identifier or keyword
        if ch.isalpha() or ch == "_":
            start_col = col
            start = i
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
                col += 1
            word = source[start:i]
            kind = "KW" if word in KEYWORDS else "IDENT"
            tokens.append(Token(kind, word, line, start_col))
            continue
        raise PotetoFluxParseError(f"Unexpected character {ch!r} at line {line}, col {col}")

    tokens.append(Token("EOF", "", line, col))
    return tokens


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Expr:
    line: int
    col: int


@dataclass(frozen=True)
class IntLit(Expr):
    value: int


@dataclass(frozen=True)
class BoolLit(Expr):
    value: bool


@dataclass(frozen=True)
class Var(Expr):
    name: str


@dataclass(frozen=True)
class UnaryOp(Expr):
    op: str  # "-", "not"
    operand: Expr


@dataclass(frozen=True)
class BinaryOp(Expr):
    op: str  # "+", "-", "*", "/", "%", "==", "!=", "<", "<=", ">", ">=", "and", "or"
    left: Expr
    right: Expr


@dataclass(frozen=True)
class IfExpr(Expr):
    cond: Expr
    then_branch: Expr
    else_branch: Expr


@dataclass(frozen=True)
class FbyExpr(Expr):
    first: Expr
    rest: Expr


@dataclass(frozen=True)
class PreExpr(Expr):
    operand: Expr


@dataclass(frozen=True)
class WhenExpr(Expr):
    expr: Expr
    cond_var: str
    negated: bool


@dataclass(frozen=True)
class MergeExpr(Expr):
    cond_var: str
    true_expr: Expr
    false_expr: Expr


@dataclass(frozen=True)
class CurrentExpr(Expr):
    expr: Expr
    init_expr: Expr


@dataclass(frozen=True)
class CallExpr(Expr):
    callee: str
    args: tuple[Expr, ...]


@dataclass(frozen=True)
class ParamDecl:
    name: str
    base_type: BaseType
    line: int
    col: int


@dataclass(frozen=True)
class Equation:
    lhs: tuple[str, ...]
    rhs: Expr
    line: int
    col: int


@dataclass(frozen=True)
class NodeDef:
    name: str
    params: tuple[ParamDecl, ...]
    returns: tuple[ParamDecl, ...]
    locals_decl: tuple[ParamDecl, ...]
    equations: tuple[Equation, ...]
    line: int
    col: int


@dataclass(frozen=True)
class Program:
    nodes: tuple[NodeDef, ...]


# ---------------------------------------------------------------------------
# Parser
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

    def match(self, kind: str, value: str | None = None) -> Token | None:
        tok = self.peek()
        if tok.kind == kind and (value is None or tok.value == value):
            return self.advance()
        return None

    def expect(self, kind: str, value: str | None = None, msg: str | None = None) -> Token:
        tok = self.peek()
        if tok.kind == kind and (value is None or tok.value == value):
            return self.advance()
        want = msg or (f"{value!r}" if value is not None else kind)
        raise PotetoFluxParseError(
            f"Expected {want} at line {tok.line}, col {tok.col}, got {tok.kind}({tok.value!r})"
        )

    def parse_program(self) -> Program:
        nodes: list[NodeDef] = []
        while self.peek().kind != "EOF":
            nodes.append(self.parse_node())
        if not nodes:
            raise PotetoFluxParseError("Program must define at least one node")
        return Program(tuple(nodes))

    def parse_node(self) -> NodeDef:
        kw = self.expect("KW", "node")
        name_tok = self.expect("IDENT", msg="node name")
        self.expect("OP", "(")
        params = self.parse_param_list(allow_empty=True)
        self.expect("OP", ")")
        self.expect("KW", "returns")
        self.expect("OP", "(")
        returns = self.parse_param_list(allow_empty=False)
        self.expect("OP", ")")

        locals_decl: list[ParamDecl] = []
        if self.match("KW", "var"):
            while not (self.peek().kind == "KW" and self.peek().value == "let"):
                if self.peek().kind == "EOF":
                    raise PotetoFluxParseError(
                        f"Expected 'let' after 'var' section in node '{name_tok.value}'"
                    )
                locals_decl.extend(self.parse_param_group())
                self.expect("OP", ";")

        self.expect("KW", "let")
        equations: list[Equation] = []
        while not (self.peek().kind == "KW" and self.peek().value == "tel"):
            if self.peek().kind == "EOF":
                raise PotetoFluxParseError(
                    f"Expected 'tel' to close node '{name_tok.value}'"
                )
            equations.append(self.parse_equation())
        self.expect("KW", "tel")
        # Optional trailing semicolon after `tel`
        self.match("OP", ";")

        return NodeDef(
            name=name_tok.value,
            params=tuple(params),
            returns=tuple(returns),
            locals_decl=tuple(locals_decl),
            equations=tuple(equations),
            line=kw.line,
            col=kw.col,
        )

    def parse_param_list(self, allow_empty: bool) -> list[ParamDecl]:
        decls: list[ParamDecl] = []
        if self.peek().kind == "OP" and self.peek().value == ")":
            if not allow_empty:
                tok = self.peek()
                raise PotetoFluxParseError(
                    f"Expected at least one return parameter at line {tok.line}, col {tok.col}"
                )
            return decls

        while True:
            decls.extend(self.parse_param_group())
            if self.peek().kind == "OP" and self.peek().value in (",", ";"):
                self.advance()
                if self.peek().kind == "OP" and self.peek().value == ")":
                    break
            else:
                break
        return decls

    def parse_param_group(self) -> list[ParamDecl]:
        names: list[Token] = [self.expect("IDENT", msg="stream parameter name")]
        while (
            self.peek().kind == "OP"
            and self.peek().value == ","
            and self.peek(1).kind == "IDENT"
            and self.peek(2).kind == "OP"
            and self.peek(2).value in (",", ":")
        ):
            self.advance()
            names.append(self.expect("IDENT", msg="stream parameter name"))
        self.expect("OP", ":")
        btype = self.parse_type_name()
        return [ParamDecl(t.value, btype, t.line, t.col) for t in names]

    def parse_type_name(self) -> BaseType:
        tok = self.peek()
        if tok.kind == "KW" and tok.value == "int":
            self.advance()
            return BaseType.INT
        if tok.kind == "KW" and tok.value == "bool":
            self.advance()
            return BaseType.BOOL
        raise PotetoFluxParseError(
            f"Expected type 'int' or 'bool' at line {tok.line}, col {tok.col}, "
            f"got {tok.value!r}"
        )

    def parse_equation(self) -> Equation:
        start = self.peek()
        if self.match("OP", "("):
            lhs_names: list[str] = [self.expect("IDENT", msg="variable name").value]
            while self.match("OP", ","):
                lhs_names.append(self.expect("IDENT", msg="variable name").value)
            self.expect("OP", ")")
            lhs = tuple(lhs_names)
        else:
            lhs = (self.expect("IDENT", msg="left-hand side variable").value,)

        self.expect("OP", "=")
        rhs = self.parse_expr()
        self.expect("OP", ";")
        return Equation(lhs=lhs, rhs=rhs, line=start.line, col=start.col)

    def parse_expr(self) -> Expr:
        if self.peek().kind == "KW" and self.peek().value == "if":
            return self.parse_if()
        return self.parse_fby()

    def parse_if(self) -> IfExpr:
        kw = self.expect("KW", "if")
        cond = self.parse_expr()
        self.expect("KW", "then")
        then_branch = self.parse_expr()
        self.expect("KW", "else")
        else_branch = self.parse_expr()
        return IfExpr(kw.line, kw.col, cond, then_branch, else_branch)

    def parse_fby(self) -> Expr:
        left = self.parse_or()
        if self.match("OP", "->"):
            right = self.parse_expr()
            return FbyExpr(left.line, left.col, left, right)
        return left

    def parse_or(self) -> Expr:
        expr = self.parse_and()
        while self.match("KW", "or"):
            right = self.parse_and()
            expr = BinaryOp(expr.line, expr.col, "or", expr, right)
        return expr

    def parse_and(self) -> Expr:
        expr = self.parse_cmp()
        while self.match("KW", "and"):
            right = self.parse_cmp()
            expr = BinaryOp(expr.line, expr.col, "and", expr, right)
        return expr

    def parse_cmp(self) -> Expr:
        expr = self.parse_add()
        if self.peek().kind == "OP" and self.peek().value in (
            "==",
            "!=",
            "<",
            "<=",
            ">",
            ">=",
        ):
            op = self.advance().value
            right = self.parse_add()
            expr = BinaryOp(expr.line, expr.col, op, expr, right)
        return expr

    def parse_add(self) -> Expr:
        expr = self.parse_mul()
        while self.peek().kind == "OP" and self.peek().value in ("+", "-"):
            op = self.advance().value
            right = self.parse_mul()
            expr = BinaryOp(expr.line, expr.col, op, expr, right)
        return expr

    def parse_mul(self) -> Expr:
        expr = self.parse_unary()
        while self.peek().kind == "OP" and self.peek().value in ("*", "/", "%"):
            op = self.advance().value
            right = self.parse_unary()
            expr = BinaryOp(expr.line, expr.col, op, expr, right)
        return expr

    def parse_unary(self) -> Expr:
        tok = self.peek()
        if tok.kind == "OP" and tok.value == "-":
            self.advance()
            operand = self.parse_unary()
            return UnaryOp(tok.line, tok.col, "-", operand)
        if tok.kind == "KW" and tok.value == "not":
            self.advance()
            operand = self.parse_unary()
            return UnaryOp(tok.line, tok.col, "not", operand)
        return self.parse_when()

    def parse_when(self) -> Expr:
        expr = self.parse_atom()
        while self.match("KW", "when"):
            negated = False
            if self.match("OP", "("):
                if self.match("KW", "not"):
                    negated = True
                if self.peek().kind != "IDENT":
                    bad = self.peek()
                    raise PotetoFluxClockError(
                        f"Clock condition in 'when' at line {bad.line}, col {bad.col} "
                        f"must be a named boolean stream variable (or 'not <var>')"
                    )
                cond_tok = self.advance()
                if not self.match("OP", ")"):
                    bad = self.peek()
                    raise PotetoFluxClockError(
                        f"Clock condition in 'when' at line {bad.line}, col {bad.col} "
                        f"must be a single named boolean stream variable (bind complex "
                        f"conditions to a local stream first)"
                    )
            else:
                if self.match("KW", "not"):
                    negated = True
                if self.peek().kind != "IDENT":
                    bad = self.peek()
                    raise PotetoFluxClockError(
                        f"Clock condition in 'when' at line {bad.line}, col {bad.col} "
                        f"must be a named boolean stream variable (or 'not <var>')"
                    )
                cond_tok = self.advance()
            expr = WhenExpr(expr.line, expr.col, expr, cond_tok.value, negated)
        return expr

    def parse_atom(self) -> Expr:
        tok = self.peek()
        if tok.kind == "INT":
            self.advance()
            return IntLit(tok.line, tok.col, int(tok.value))
        if tok.kind == "KW" and tok.value == "true":
            self.advance()
            return BoolLit(tok.line, tok.col, True)
        if tok.kind == "KW" and tok.value == "false":
            self.advance()
            return BoolLit(tok.line, tok.col, False)
        if tok.kind == "KW" and tok.value == "pre":
            self.advance()
            self.expect("OP", "(")
            inner = self.parse_expr()
            self.expect("OP", ")")
            return PreExpr(tok.line, tok.col, inner)
        if tok.kind == "KW" and tok.value == "merge":
            self.advance()
            self.expect("OP", "(")
            cond_expr = self.parse_expr()
            if not isinstance(cond_expr, Var):
                raise PotetoFluxClockError(
                    f"First argument to 'merge' at line {cond_expr.line}, col {cond_expr.col} "
                    f"must be a named boolean stream variable (bind expressions to a local "
                    f"stream first)"
                )
            self.expect("OP", ",")
            true_expr = self.parse_expr()
            self.expect("OP", ",")
            false_expr = self.parse_expr()
            self.expect("OP", ")")
            return MergeExpr(tok.line, tok.col, cond_expr.name, true_expr, false_expr)
        if tok.kind == "KW" and tok.value == "current":
            self.advance()
            self.expect("OP", "(")
            sub_expr = self.parse_expr()
            self.expect("OP", ",")
            init_expr = self.parse_expr()
            self.expect("OP", ")")
            return CurrentExpr(tok.line, tok.col, sub_expr, init_expr)
        if tok.kind == "OP" and tok.value == "(":
            self.advance()
            inner = self.parse_expr()
            self.expect("OP", ")")
            return inner
        if tok.kind == "IDENT":
            self.advance()
            if self.match("OP", "("):
                args: list[Expr] = []
                if not (self.peek().kind == "OP" and self.peek().value == ")"):
                    args.append(self.parse_expr())
                    while self.match("OP", ","):
                        args.append(self.parse_expr())
                self.expect("OP", ")")
                return CallExpr(tok.line, tok.col, tok.value, tuple(args))
            return Var(tok.line, tok.col, tok.value)
        raise PotetoFluxParseError(
            f"Unexpected token {tok.kind}({tok.value!r}) at line {tok.line}, col {tok.col}"
        )


def parse(source: str) -> Program:
    """Parse PotetoFlux source code into a Program AST."""
    tokens = tokenize(source)
    return _Parser(tokens).parse_program()


# ---------------------------------------------------------------------------
# Static Type & Dependent Clock Unification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _TypeVar:
    id: int


class _TypeUnifier:
    def __init__(self) -> None:
        self._next_id = 0
        self._bindings: dict[int, BaseType | _TypeVar] = {}

    def fresh(self) -> _TypeVar:
        tv = _TypeVar(self._next_id)
        self._next_id += 1
        return tv

    def resolve(self, t: BaseType | _TypeVar) -> BaseType | _TypeVar:
        while isinstance(t, _TypeVar) and t.id in self._bindings:
            t = self._bindings[t.id]
        return t

    def unify(self, a: BaseType | _TypeVar, b: BaseType | _TypeVar, ctx: str) -> BaseType | _TypeVar:
        ra = self.resolve(a)
        rb = self.resolve(b)
        if ra == rb:
            return ra
        if isinstance(ra, _TypeVar):
            self._bindings[ra.id] = rb
            return rb
        if isinstance(rb, _TypeVar):
            self._bindings[rb.id] = ra
            return ra
        raise PotetoFluxTypeError(f"Type mismatch in {ctx}: expected '{ra}', got '{rb}'")


@dataclass(frozen=True)
class _ClockVar:
    id: int


@dataclass(frozen=True)
class _OnTerm:
    parent: _ClockTerm
    cond: str
    negated: bool


_ClockTerm = BaseClock | _ClockVar | _OnTerm


def _fmt_clock_term(term: _ClockTerm, unifier: _ClockUnifier) -> str:
    r = unifier.resolve(term)
    if isinstance(r, BaseClock):
        return "base"
    if isinstance(r, _ClockVar):
        return f"?ck{r.id}"
    parent_s = _fmt_clock_term(r.parent, unifier)
    if r.negated:
        return f"{parent_s} on not {r.cond}"
    return f"{parent_s} on {r.cond}"


class _ClockUnifier:
    def __init__(self) -> None:
        self._next_id = 0
        self._bindings: dict[int, _ClockTerm] = {}

    def fresh(self) -> _ClockVar:
        cv = _ClockVar(self._next_id)
        self._next_id += 1
        return cv

    def resolve(self, c: _ClockTerm) -> _ClockTerm:
        while isinstance(c, _ClockVar) and c.id in self._bindings:
            c = self._bindings[c.id]
        if isinstance(c, _OnTerm):
            return _OnTerm(self.resolve(c.parent), c.cond, c.negated)
        return c

    def _occurs(self, var_id: int, term: _ClockTerm) -> bool:
        r = self.resolve(term)
        if isinstance(r, _ClockVar):
            return r.id == var_id
        if isinstance(r, _OnTerm):
            return self._occurs(var_id, r.parent)
        return False

    def unify(self, a: _ClockTerm, b: _ClockTerm, ctx: str) -> _ClockTerm:
        ra = self.resolve(a)
        rb = self.resolve(b)
        if ra == rb:
            return ra
        if isinstance(ra, _ClockVar):
            if self._occurs(ra.id, rb):
                raise PotetoFluxClockError(
                    f"Cyclic clock constraint in {ctx}: "
                    f"{_fmt_clock_term(ra, self)} = {_fmt_clock_term(rb, self)}"
                )
            self._bindings[ra.id] = rb
            return rb
        if isinstance(rb, _ClockVar):
            if self._occurs(rb.id, ra):
                raise PotetoFluxClockError(
                    f"Cyclic clock constraint in {ctx}: "
                    f"{_fmt_clock_term(rb, self)} = {_fmt_clock_term(ra, self)}"
                )
            self._bindings[rb.id] = ra
            return ra
        if isinstance(ra, _OnTerm) and isinstance(rb, _OnTerm):
            if ra.cond != rb.cond or ra.negated != rb.negated:
                raise PotetoFluxClockError(
                    f"Clock mismatch in {ctx}: '{_fmt_clock_term(ra, self)}' vs "
                    f"'{_fmt_clock_term(rb, self)}'"
                )
            p = self.unify(ra.parent, rb.parent, ctx)
            return _OnTerm(p, ra.cond, ra.negated)
        raise PotetoFluxClockError(
            f"Clock mismatch in {ctx}: '{_fmt_clock_term(ra, self)}' vs "
            f"'{_fmt_clock_term(rb, self)}'"
        )

    def materialize(self, c: _ClockTerm) -> Clock:
        r = self.resolve(c)
        if isinstance(r, BaseClock):
            return BASE_CLOCK
        if isinstance(r, _ClockVar):
            # Default unconstrained polymorphic clock to `base`
            self._bindings[r.id] = BASE_CLOCK
            return BASE_CLOCK
        return OnClock(self.materialize(r.parent), r.cond, r.negated)


@dataclass
class _CurrentConstraint:
    arg_clock: _ClockTerm
    res_clock: _ClockTerm
    init_clock: _ClockTerm
    ctx: str
    resolved: bool = False


# ---------------------------------------------------------------------------
# Lowered / Compiled IR for Synchronous Execution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LoweredExpr:
    pass


@dataclass(frozen=True)
class _LInt(_LoweredExpr):
    value: int


@dataclass(frozen=True)
class _LBool(_LoweredExpr):
    value: bool


@dataclass(frozen=True)
class _LVar(_LoweredExpr):
    name: str


@dataclass(frozen=True)
class _LUnary(_LoweredExpr):
    op: str
    operand: _LoweredExpr


@dataclass(frozen=True)
class _LBinary(_LoweredExpr):
    op: str
    left: _LoweredExpr
    right: _LoweredExpr


@dataclass(frozen=True)
class _LIf(_LoweredExpr):
    cond: _LoweredExpr
    then_branch: _LoweredExpr
    else_branch: _LoweredExpr


@dataclass(frozen=True)
class _LFby(_LoweredExpr):
    clock: Clock
    first: _LoweredExpr
    rest: _LoweredExpr


@dataclass(frozen=True)
class _LPreRead(_LoweredExpr):
    pre_id: int
    clock: Clock


@dataclass(frozen=True)
class _LWhen(_LoweredExpr):
    inner: _LoweredExpr
    cond_var: str
    negated: bool


@dataclass(frozen=True)
class _LMergeRead(_LoweredExpr):
    cond_var: str
    true_var: str
    false_var: str


@dataclass(frozen=True)
class _AssignStep:
    lhs: str
    expr: _LoweredExpr
    clock: Clock
    deps: frozenset[str]


@dataclass(frozen=True)
class _CallStep:
    call_id: int
    callee: str
    lhs: tuple[str, ...]
    args: tuple[_LoweredExpr, ...]
    clock: Clock
    deps: frozenset[str]


@dataclass(frozen=True)
class _CurrentStep:
    cur_id: int
    lhs: str
    in_var: str
    sub_clock: OnClock
    init_expr: _LoweredExpr
    clock: Clock
    deps: frozenset[str]


_ExecStep = _AssignStep | _CallStep | _CurrentStep


@dataclass(frozen=True)
class _PreSlot:
    pre_id: int
    in_var: str
    clock: Clock


@dataclass(frozen=True)
class CompiledNode:
    name: str
    params: tuple[ParamDecl, ...]
    returns: tuple[ParamDecl, ...]
    var_types: dict[str, BaseType]
    var_clocks: dict[str, Clock]
    steps: tuple[_ExecStep, ...]
    pre_slots: tuple[_PreSlot, ...]
    all_clocks: tuple[Clock, ...]
    # For static clock usage & liveness analysis:
    # var -> direct data/clock dependencies (including through `pre`!)
    full_deps: dict[str, frozenset[str]]
    # var -> AST-level info for clock stats
    expr_clocks: tuple[Clock, ...]
    has_when: bool
    has_merge: bool
    has_current: bool


@dataclass(frozen=True)
class CompiledProgram:
    nodes: dict[str, CompiledNode]
    node_order: tuple[str, ...]


@dataclass(frozen=True)
class ClockUsageStats:
    """Live (output-reachable) static clock usage summary for a node."""

    uses_when: bool
    uses_merge: bool
    uses_current: bool
    max_clock_depth: int
    max_state_clock_depth: int
    clocked_node_calls: int
    subclock_pre_count: int
    clocks_used: tuple[str, ...]


# ---------------------------------------------------------------------------
# Compiler: Type/Clock Inference + Init Analysis + Lifting + Causality Sort
# ---------------------------------------------------------------------------


def _collect_node_callees(expr: Expr, out: set[str]) -> None:
    if isinstance(expr, CallExpr):
        out.add(expr.callee)
        for a in expr.args:
            _collect_node_callees(a, out)
    elif isinstance(expr, UnaryOp):
        _collect_node_callees(expr.operand, out)
    elif isinstance(expr, BinaryOp):
        _collect_node_callees(expr.left, out)
        _collect_node_callees(expr.right, out)
    elif isinstance(expr, IfExpr):
        _collect_node_callees(expr.cond, out)
        _collect_node_callees(expr.then_branch, out)
        _collect_node_callees(expr.else_branch, out)
    elif isinstance(expr, FbyExpr):
        _collect_node_callees(expr.first, out)
        _collect_node_callees(expr.rest, out)
    elif isinstance(expr, PreExpr):
        _collect_node_callees(expr.operand, out)
    elif isinstance(expr, WhenExpr):
        _collect_node_callees(expr.expr, out)
    elif isinstance(expr, MergeExpr):
        _collect_node_callees(expr.true_expr, out)
        _collect_node_callees(expr.false_expr, out)
    elif isinstance(expr, CurrentExpr):
        _collect_node_callees(expr.expr, out)
        _collect_node_callees(expr.init_expr, out)


def _check_node_call_dag(node_map: dict[str, NodeDef]) -> list[str]:
    """Ensure node instantiation graph is acyclic (no recursive nodes) and return topo order."""
    callees: dict[str, set[str]] = {}
    for name, nd in node_map.items():
        cs: set[str] = set()
        for eq in nd.equations:
            _collect_node_callees(eq.rhs, cs)
        for c in cs:
            if c not in node_map:
                raise PotetoFluxNameError(f"Unknown node '{c}' called inside node '{name}'")
        callees[name] = cs

    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    order: list[str] = []
    stack: list[str] = []

    def dfs(u: str) -> None:
        state[u] = 1
        stack.append(u)
        for v in sorted(callees[u]):
            st = state.get(v, 0)
            if st == 1:
                cycle = stack[stack.index(v) :] + [v]
                raise PotetoFluxCausalityError(
                    f"Recursive node instantiation cycle detected: {' -> '.join(cycle)}"
                )
            if st == 0:
                dfs(v)
        stack.pop()
        state[u] = 2
        order.append(u)

    for name in node_map:
        if state.get(name, 0) == 0:
            dfs(name)
    return order


def _compile_node(nd: NodeDef, node_map: dict[str, NodeDef]) -> CompiledNode:
    tu = _TypeUnifier()
    cu = _ClockUnifier()

    # 1. Collect declared symbols and validate names
    param_names: set[str] = set()
    return_names: set[str] = set()
    var_type_terms: dict[str, BaseType | _TypeVar] = {}
    var_clock_terms: dict[str, _ClockTerm] = {}

    for p in nd.params:
        if p.name in var_type_terms:
            raise PotetoFluxNameError(
                f"Duplicate parameter '{p.name}' in node '{nd.name}' (line {p.line})"
            )
        param_names.add(p.name)
        var_type_terms[p.name] = p.base_type
        var_clock_terms[p.name] = BASE_CLOCK

    for r in nd.returns:
        if r.name in var_type_terms:
            raise PotetoFluxNameError(
                f"Duplicate parameter/return '{r.name}' in node '{nd.name}' (line {r.line})"
            )
        return_names.add(r.name)
        var_type_terms[r.name] = r.base_type
        var_clock_terms[r.name] = BASE_CLOCK

    for loc in nd.locals_decl:
        if loc.name in var_type_terms:
            raise PotetoFluxNameError(
                f"Duplicate local declaration '{loc.name}' in node '{nd.name}' (line {loc.line})"
            )
        var_type_terms[loc.name] = loc.base_type
        var_clock_terms[loc.name] = cu.fresh()

    # Register all LHS variables (allowing undeclared local streams with inferred types/clocks)
    defined_vars: set[str] = set()
    for eq in nd.equations:
        if len(eq.lhs) > 1 and not isinstance(eq.rhs, CallExpr):
            raise PotetoFluxParseError(
                f"Tuple assignment {eq.lhs} at line {eq.line} requires a helper node call on RHS"
            )
        for name in eq.lhs:
            if name in param_names:
                raise PotetoFluxNameError(
                    f"Cannot assign to input parameter '{name}' in node '{nd.name}' (line {eq.line})"
                )
            if name in defined_vars:
                raise PotetoFluxNameError(
                    f"Multiple equations defining stream '{name}' in node '{nd.name}' (line {eq.line})"
                )
            defined_vars.add(name)
            if name not in var_type_terms:
                var_type_terms[name] = tu.fresh()
                var_clock_terms[name] = cu.fresh()

    for r in nd.returns:
        if r.name not in defined_vars:
            raise PotetoFluxNameError(
                f"Output stream '{r.name}' in node '{nd.name}' has no defining equation"
            )

    # 2. Type & Clock constraint generation across all equations
    expr_type_terms: dict[int, BaseType | _TypeVar] = {}
    expr_clock_terms: dict[int, _ClockTerm] = {}
    current_constraints: list[_CurrentConstraint] = []

    def check_expr(e: Expr) -> tuple[BaseType | _TypeVar, _ClockTerm]:
        ctx = f"node '{nd.name}' line {e.line}"
        if isinstance(e, IntLit):
            t: BaseType | _TypeVar = BaseType.INT
            c: _ClockTerm = cu.fresh()
        elif isinstance(e, BoolLit):
            t = BaseType.BOOL
            c = cu.fresh()
        elif isinstance(e, Var):
            if e.name not in var_type_terms:
                raise PotetoFluxNameError(
                    f"Unknown stream '{e.name}' in {ctx}"
                )
            if e.name not in param_names and e.name not in defined_vars:
                raise PotetoFluxNameError(
                    f"Declared local stream '{e.name}' is used in {ctx} but has no defining equation"
                )
            t = var_type_terms[e.name]
            c = var_clock_terms[e.name]
        elif isinstance(e, UnaryOp):
            ot, oc = check_expr(e.operand)
            if e.op == "-":
                tu.unify(BaseType.INT, ot, f"unary '-' in {ctx}")
                t = BaseType.INT
            else:  # "not"
                tu.unify(BaseType.BOOL, ot, f"unary 'not' in {ctx}")
                t = BaseType.BOOL
            c = oc
        elif isinstance(e, BinaryOp):
            lt, lc = check_expr(e.left)
            rt, rc = check_expr(e.right)
            c = cu.unify(lc, rc, f"operator '{e.op}' in {ctx}")
            if e.op in ("+", "-", "*", "/", "%"):
                tu.unify(BaseType.INT, lt, f"left operand of '{e.op}' in {ctx}")
                tu.unify(BaseType.INT, rt, f"right operand of '{e.op}' in {ctx}")
                t = BaseType.INT
            elif e.op in ("<", "<=", ">", ">="):
                tu.unify(BaseType.INT, lt, f"left operand of '{e.op}' in {ctx}")
                tu.unify(BaseType.INT, rt, f"right operand of '{e.op}' in {ctx}")
                t = BaseType.BOOL
            elif e.op in ("and", "or"):
                tu.unify(BaseType.BOOL, lt, f"left operand of '{e.op}' in {ctx}")
                tu.unify(BaseType.BOOL, rt, f"right operand of '{e.op}' in {ctx}")
                t = BaseType.BOOL
            else:  # "==", "!="
                tu.unify(lt, rt, f"equality '{e.op}' in {ctx}")
                t = BaseType.BOOL
        elif isinstance(e, IfExpr):
            ct, cc = check_expr(e.cond)
            tt, tc = check_expr(e.then_branch)
            et, ec = check_expr(e.else_branch)
            tu.unify(BaseType.BOOL, ct, f"'if' condition in {ctx}")
            t = tu.unify(tt, et, f"'if' branches in {ctx}")
            c1 = cu.unify(cc, tc, f"'if' condition vs then-branch in {ctx}")
            c = cu.unify(c1, ec, f"'if' branches in {ctx}")
        elif isinstance(e, FbyExpr):
            ft, fc = check_expr(e.first)
            rt, rc = check_expr(e.rest)
            t = tu.unify(ft, rt, f"'->' operands in {ctx}")
            c = cu.unify(fc, rc, f"'->' operands in {ctx}")
        elif isinstance(e, PreExpr):
            t, c = check_expr(e.operand)
        elif isinstance(e, WhenExpr):
            if e.cond_var not in var_type_terms:
                raise PotetoFluxNameError(
                    f"Unknown clock variable '{e.cond_var}' in 'when' ({ctx})"
                )
            if e.cond_var not in param_names and e.cond_var not in defined_vars:
                raise PotetoFluxNameError(
                    f"Clock variable '{e.cond_var}' has no defining equation ({ctx})"
                )
            tu.unify(
                BaseType.BOOL,
                var_type_terms[e.cond_var],
                f"clock condition '{e.cond_var}' in 'when' ({ctx})",
            )
            et, ec = check_expr(e.expr)
            cond_ck = var_clock_terms[e.cond_var]
            base_ck = cu.unify(
                ec,
                cond_ck,
                f"'when {'not ' if e.negated else ''}{e.cond_var}' in {ctx}",
            )
            t = et
            c = _OnTerm(base_ck, e.cond_var, e.negated)
        elif isinstance(e, MergeExpr):
            if e.cond_var not in var_type_terms:
                raise PotetoFluxNameError(
                    f"Unknown clock variable '{e.cond_var}' in 'merge' ({ctx})"
                )
            if e.cond_var not in param_names and e.cond_var not in defined_vars:
                raise PotetoFluxNameError(
                    f"Clock variable '{e.cond_var}' has no defining equation ({ctx})"
                )
            tu.unify(
                BaseType.BOOL,
                var_type_terms[e.cond_var],
                f"clock condition '{e.cond_var}' in 'merge' ({ctx})",
            )
            cond_ck = var_clock_terms[e.cond_var]
            tt, tc = check_expr(e.true_expr)
            ft, fc = check_expr(e.false_expr)
            cu.unify(
                tc,
                _OnTerm(cond_ck, e.cond_var, False),
                f"'merge({e.cond_var}, ...)' true branch in {ctx}",
            )
            cu.unify(
                fc,
                _OnTerm(cond_ck, e.cond_var, True),
                f"'merge({e.cond_var}, ...)' false branch in {ctx}",
            )
            t = tu.unify(tt, ft, f"'merge({e.cond_var}, ...)' branches in {ctx}")
            c = cond_ck
        elif isinstance(e, CurrentExpr):
            st, sc = check_expr(e.expr)
            it, ic = check_expr(e.init_expr)
            t = tu.unify(st, it, f"'current(...)' value vs init in {ctx}")
            res_ck = cu.fresh()
            cu.unify(res_ck, ic, f"'current(...)' init clock in {ctx}")
            current_constraints.append(
                _CurrentConstraint(
                    arg_clock=sc,
                    res_clock=res_ck,
                    init_clock=ic,
                    ctx=f"'current(...)' in {ctx}",
                )
            )
            c = res_ck
        elif isinstance(e, CallExpr):
            callee_def = node_map.get(e.callee)
            if callee_def is None:
                raise PotetoFluxNameError(f"Unknown node '{e.callee}' in {ctx}")
            if len(callee_def.returns) != 1:
                raise PotetoFluxTypeError(
                    f"Node '{e.callee}' returns {len(callee_def.returns)} streams and cannot be "
                    f"used inside a scalar expression in {ctx}; unpack with '(a, ...) = {e.callee}(...);'"
                )
            if len(e.args) != len(callee_def.params):
                raise PotetoFluxTypeError(
                    f"Node '{e.callee}' expects {len(callee_def.params)} argument(s), "
                    f"got {len(e.args)} in {ctx}"
                )
            call_ck: _ClockTerm = cu.fresh()
            for idx, (arg_e, pdecl) in enumerate(zip(e.args, callee_def.params)):
                at, ac = check_expr(arg_e)
                tu.unify(pdecl.base_type, at, f"argument #{idx + 1} to '{e.callee}' in {ctx}")
                call_ck = cu.unify(
                    call_ck, ac, f"argument #{idx + 1} clock to '{e.callee}' in {ctx}"
                )
            t = callee_def.returns[0].base_type
            c = call_ck
        else:
            raise PotetoFluxStaticError(f"Unsupported AST expression: {e!r}")

        expr_type_terms[id(e)] = t
        expr_clock_terms[id(e)] = c
        return t, c

    for eq in nd.equations:
        ctx = f"equation for {eq.lhs} in node '{nd.name}' line {eq.line}"
        if len(eq.lhs) > 1:
            assert isinstance(eq.rhs, CallExpr)
            callee_def = node_map.get(eq.rhs.callee)
            if callee_def is None:
                raise PotetoFluxNameError(f"Unknown node '{eq.rhs.callee}' in {ctx}")
            if len(callee_def.returns) != len(eq.lhs):
                raise PotetoFluxTypeError(
                    f"Node '{eq.rhs.callee}' returns {len(callee_def.returns)} stream(s), "
                    f"but {len(eq.lhs)} target(s) provided in {ctx}"
                )
            if len(eq.rhs.args) != len(callee_def.params):
                raise PotetoFluxTypeError(
                    f"Node '{eq.rhs.callee}' expects {len(callee_def.params)} argument(s), "
                    f"got {len(eq.rhs.args)} in {ctx}"
                )
            call_ck: _ClockTerm = cu.fresh()
            for idx, (arg_e, pdecl) in enumerate(zip(eq.rhs.args, callee_def.params)):
                at, ac = check_expr(arg_e)
                tu.unify(pdecl.base_type, at, f"argument #{idx + 1} to '{eq.rhs.callee}' in {ctx}")
                call_ck = cu.unify(
                    call_ck, ac, f"argument #{idx + 1} clock to '{eq.rhs.callee}' in {ctx}"
                )
            for lhs_name, rdecl in zip(eq.lhs, callee_def.returns):
                tu.unify(
                    var_type_terms[lhs_name],
                    rdecl.base_type,
                    f"return '{lhs_name}' in {ctx}",
                )
                call_ck = cu.unify(
                    var_clock_terms[lhs_name],
                    call_ck,
                    f"return '{lhs_name}' clock in {ctx}",
                )
            expr_clock_terms[id(eq.rhs)] = call_ck
        else:
            lhs_name = eq.lhs[0]
            rt, rc = check_expr(eq.rhs)
            tu.unify(var_type_terms[lhs_name], rt, ctx)
            cu.unify(var_clock_terms[lhs_name], rc, ctx)

    # 3. Fixed-point resolution of `current(...)` clock constraints
    while True:
        changed = False
        for cc in current_constraints:
            if cc.resolved:
                continue
            resolved_arg = cu.resolve(cc.arg_clock)
            if isinstance(resolved_arg, _OnTerm):
                cu.unify(cc.res_clock, resolved_arg.parent, cc.ctx)
                cu.unify(cc.init_clock, resolved_arg.parent, cc.ctx)
                cc.resolved = True
                changed = True
            elif isinstance(resolved_arg, BaseClock):
                raise PotetoFluxClockError(
                    f"Clock error in {cc.ctx}: 'current(...)' requires a sub-clocked stream "
                    f"(on 'ck on c' or 'ck on not c'), got stream on clock 'base'"
                )
        if not changed:
            break

    for cc in current_constraints:
        if not cc.resolved:
            raise PotetoFluxClockError(
                f"Clock error in {cc.ctx}: 'current(...)' requires a sub-clocked stream "
                f"(clock depth >= 1), got unconstrained/base expression"
            )

    # 4. Materialize concrete types & clocks
    var_types: dict[str, BaseType] = {}
    var_clocks: dict[str, Clock] = {}
    for name in var_type_terms:
        rt = tu.resolve(var_type_terms[name])
        if not isinstance(rt, BaseType):
            raise PotetoFluxTypeError(
                f"Could not infer concrete type for stream '{name}' in node '{nd.name}'"
            )
        var_types[name] = rt
        var_clocks[name] = cu.materialize(var_clock_terms[name])

    # Verify every return output lives on clock `base`
    for r in nd.returns:
        if var_clocks[r.name] != BASE_CLOCK:
            raise PotetoFluxClockError(
                f"Output stream '{r.name}' in node '{nd.name}' must have clock 'base', "
                f"got '{var_clocks[r.name]}'"
            )

    expr_clocks_map: dict[int, Clock] = {
        eid: cu.materialize(cterm) for eid, cterm in expr_clock_terms.items()
    }

    # Verify `when` clock consistency after final clock materialization
    # (redundant with unification, acts as sanity invariant)
    def _verify_expr_types(e: Expr) -> None:
        eid = id(e)
        if eid in expr_type_terms:
            rt = tu.resolve(expr_type_terms[eid])
            if not isinstance(rt, BaseType):
                raise PotetoFluxTypeError(
                    f"Unresolved type at line {e.line} in node '{nd.name}'"
                )
        if isinstance(e, UnaryOp):
            _verify_expr_types(e.operand)
        elif isinstance(e, BinaryOp):
            _verify_expr_types(e.left)
            _verify_expr_types(e.right)
        elif isinstance(e, IfExpr):
            _verify_expr_types(e.cond)
            _verify_expr_types(e.then_branch)
            _verify_expr_types(e.else_branch)
        elif isinstance(e, FbyExpr):
            _verify_expr_types(e.first)
            _verify_expr_types(e.rest)
        elif isinstance(e, PreExpr):
            _verify_expr_types(e.operand)
        elif isinstance(e, WhenExpr):
            _verify_expr_types(e.expr)
        elif isinstance(e, MergeExpr):
            _verify_expr_types(e.true_expr)
            _verify_expr_types(e.false_expr)
        elif isinstance(e, CurrentExpr):
            _verify_expr_types(e.expr)
            _verify_expr_types(e.init_expr)
        elif isinstance(e, CallExpr):
            for a in e.args:
                _verify_expr_types(a)

    for eq in nd.equations:
        _verify_expr_types(eq.rhs)

    # 5. Exact 2-bit Static Initialization Analysis: `(nil_at_0, nil_at_ge_1)`
    #    `(False, False)` means provably initialized for all ticks `k >= 0`.
    init_state: dict[str, tuple[bool, bool]] = {name: (False, False) for name in var_types}

    def eval_init(e: Expr) -> tuple[bool, bool]:
        if isinstance(e, (IntLit, BoolLit)):
            return (False, False)
        if isinstance(e, Var):
            return init_state[e.name]
        if isinstance(e, UnaryOp):
            return eval_init(e.operand)
        if isinstance(e, BinaryOp):
            l0, l1 = eval_init(e.left)
            r0, r1 = eval_init(e.right)
            return (l0 or r0, l1 or r1)
        if isinstance(e, IfExpr):
            c0, c1 = eval_init(e.cond)
            t0, t1 = eval_init(e.then_branch)
            f0, f1 = eval_init(e.else_branch)
            return (c0 or t0 or f0, c1 or t1 or f1)
        if isinstance(e, FbyExpr):
            f0, _ = eval_init(e.first)
            _, r1 = eval_init(e.rest)
            return (f0, r1)
        if isinstance(e, PreExpr):
            i0, i1 = eval_init(e.operand)
            return (True, i0 or i1)
        if isinstance(e, WhenExpr):
            e0, e1 = eval_init(e.expr)
            c0, c1 = init_state[e.cond_var]
            return (e0 or c0 or c1, e1 or c0 or c1)
        if isinstance(e, MergeExpr):
            c0, c1 = init_state[e.cond_var]
            t0, t1 = eval_init(e.true_expr)
            f0, f1 = eval_init(e.false_expr)
            sub_bad = t0 or t1 or f0 or f1
            return (c0 or sub_bad, c1 or sub_bad)
        if isinstance(e, CurrentExpr):
            s0, s1 = eval_init(e.expr)
            i0, i1 = eval_init(e.init_expr)
            sub_bad = s0 or s1
            return (i0 or sub_bad, i1 or sub_bad)
        if isinstance(e, CallExpr):
            bad = False
            for a in e.args:
                a0, a1 = eval_init(a)
                if a0 or a1:
                    bad = True
            return (bad, bad)
        return (False, False)

    # Monotone least fixed-point over height-2 boolean lattice
    while True:
        changed = False
        for eq in nd.equations:
            if len(eq.lhs) > 1:
                assert isinstance(eq.rhs, CallExpr)
                new_st = eval_init(eq.rhs)
                for lhs_name in eq.lhs:
                    old = init_state[lhs_name]
                    merged = (old[0] or new_st[0], old[1] or new_st[1])
                    if merged != old:
                        init_state[lhs_name] = merged
                        changed = True
            else:
                lhs_name = eq.lhs[0]
                new_st = eval_init(eq.rhs)
                old = init_state[lhs_name]
                merged = (old[0] or new_st[0], old[1] or new_st[1])
                if merged != old:
                    init_state[lhs_name] = merged
                    changed = True
        if not changed:
            break

    # Validate strict initialization constraints at all sinks (outputs, clocks, calls, merge, current, pre-operands)
    def verify_init_sinks(e: Expr) -> None:
        ctx = f"node '{nd.name}' line {e.line}"
        if isinstance(e, UnaryOp):
            verify_init_sinks(e.operand)
        elif isinstance(e, BinaryOp):
            verify_init_sinks(e.left)
            verify_init_sinks(e.right)
        elif isinstance(e, IfExpr):
            verify_init_sinks(e.cond)
            verify_init_sinks(e.then_branch)
            verify_init_sinks(e.else_branch)
        elif isinstance(e, FbyExpr):
            f0, _ = eval_init(e.first)
            if f0:
                raise PotetoFluxInitError(
                    f"Unguarded 'pre' on left-hand side of '->' in {ctx}"
                )
            _, r1 = eval_init(e.rest)
            if r1:
                raise PotetoFluxInitError(
                    f"Nested unguarded 'pre' on right-hand side of '->' (undefined on tick >= 1) in {ctx}"
                )
            verify_init_sinks(e.first)
            verify_init_sinks(e.rest)
        elif isinstance(e, PreExpr):
            i0, i1 = eval_init(e.operand)
            if i0 or i1:
                raise PotetoFluxInitError(
                    f"Unguarded nested 'pre(pre(...))' in {ctx}; guard the inner 'pre' with 'init -> ...'"
                )
            verify_init_sinks(e.operand)
        elif isinstance(e, WhenExpr):
            c0, c1 = init_state[e.cond_var]
            if c0 or c1:
                raise PotetoFluxInitError(
                    f"Clock condition '{e.cond_var}' in 'when' is uninitialized on tick 0 ({ctx})"
                )
            verify_init_sinks(e.expr)
        elif isinstance(e, MergeExpr):
            c0, c1 = init_state[e.cond_var]
            if c0 or c1:
                raise PotetoFluxInitError(
                    f"Clock condition '{e.cond_var}' in 'merge' is uninitialized on tick 0 ({ctx})"
                )
            t0, t1 = eval_init(e.true_expr)
            if t0 or t1:
                raise PotetoFluxInitError(
                    f"True branch of 'merge({e.cond_var}, ...)' uses unguarded 'pre' ({ctx})"
                )
            f0, f1 = eval_init(e.false_expr)
            if f0 or f1:
                raise PotetoFluxInitError(
                    f"False branch of 'merge({e.cond_var}, ...)' uses unguarded 'pre' ({ctx})"
                )
            verify_init_sinks(e.true_expr)
            verify_init_sinks(e.false_expr)
        elif isinstance(e, CurrentExpr):
            s0, s1 = eval_init(e.expr)
            if s0 or s1:
                raise PotetoFluxInitError(
                    f"Sub-clocked stream inside 'current(...)' uses unguarded 'pre' ({ctx})"
                )
            verify_init_sinks(e.expr)
            verify_init_sinks(e.init_expr)
        elif isinstance(e, CallExpr):
            for idx, a in enumerate(e.args):
                a0, a1 = eval_init(a)
                if a0 or a1:
                    raise PotetoFluxInitError(
                        f"Argument #{idx + 1} to node '{e.callee}' uses unguarded 'pre' ({ctx})"
                    )
                verify_init_sinks(a)

    for eq in nd.equations:
        verify_init_sinks(eq.rhs)

    for r in nd.returns:
        r0, r1 = init_state[r.name]
        if r0 or r1:
            raise PotetoFluxInitError(
                f"Output stream '{r.name}' in node '{nd.name}' may be undefined (unguarded 'pre' on first tick)"
            )

    # Also catch any local stream with `nil_at_ge_1 == True` (always invalid)
    for name, (n0, n1) in init_state.items():
        if n1:
            raise PotetoFluxInitError(
                f"Stream '{name}' in node '{nd.name}' is undefined on tick >= 1 (nested unguarded 'pre')"
            )

    # 6. Lower AST by lifting stateful ops (`Pre`, `Current`, `CallExpr`) and `Merge` sub-branches
    lowered_steps: list[_ExecStep] = []
    pre_slots: list[_PreSlot] = []
    pre_counter = 0
    call_counter = 0
    cur_counter = 0
    merge_counter = 0

    all_clocks_set: set[Clock] = {BASE_CLOCK}
    all_clocks_set.update(var_clocks.values())
    all_clocks_set.update(expr_clocks_map.values())

    has_when = False
    has_merge = False
    has_current = False

    def register_clock_chain(ck: Clock) -> None:
        cur = ck
        while isinstance(cur, OnClock):
            all_clocks_set.add(cur)
            cur = cur.parent
        all_clocks_set.add(BASE_CLOCK)

    for ck in list(all_clocks_set):
        register_clock_chain(ck)

    def lowered_inst_deps(le: _LoweredExpr) -> frozenset[str]:
        if isinstance(le, (_LInt, _LBool, _LPreRead)):
            return frozenset()
        if isinstance(le, _LVar):
            return frozenset({le.name})
        if isinstance(le, _LUnary):
            return lowered_inst_deps(le.operand)
        if isinstance(le, _LBinary):
            return lowered_inst_deps(le.left) | lowered_inst_deps(le.right)
        if isinstance(le, _LIf):
            return (
                lowered_inst_deps(le.cond)
                | lowered_inst_deps(le.then_branch)
                | lowered_inst_deps(le.else_branch)
            )
        if isinstance(le, _LFby):
            return lowered_inst_deps(le.first) | lowered_inst_deps(le.rest)
        if isinstance(le, _LWhen):
            return lowered_inst_deps(le.inner) | frozenset({le.cond_var})
        if isinstance(le, _LMergeRead):
            return frozenset({le.cond_var, le.true_var, le.false_var})
        return frozenset()

    # Full deps (including across `pre(...)`) for live clock usage reachability
    full_deps: dict[str, set[str]] = {name: set() for name in var_types}

    def record_full_deps(target: str, deps: set[str]) -> None:
        full_deps.setdefault(target, set()).update(deps)

    def lowered_full_deps(le: _LoweredExpr, pre_in_map: dict[int, str]) -> set[str]:
        if isinstance(le, (_LInt, _LBool)):
            return set()
        if isinstance(le, _LVar):
            return {le.name}
        if isinstance(le, _LPreRead):
            return {pre_in_map[le.pre_id]}
        if isinstance(le, _LUnary):
            return lowered_full_deps(le.operand, pre_in_map)
        if isinstance(le, _LBinary):
            return lowered_full_deps(le.left, pre_in_map) | lowered_full_deps(le.right, pre_in_map)
        if isinstance(le, _LIf):
            return (
                lowered_full_deps(le.cond, pre_in_map)
                | lowered_full_deps(le.then_branch, pre_in_map)
                | lowered_full_deps(le.else_branch, pre_in_map)
            )
        if isinstance(le, _LFby):
            return lowered_full_deps(le.first, pre_in_map) | lowered_full_deps(le.rest, pre_in_map)
        if isinstance(le, _LWhen):
            return lowered_full_deps(le.inner, pre_in_map) | {le.cond_var}
        if isinstance(le, _LMergeRead):
            return {le.cond_var, le.true_var, le.false_var}
        return set()

    def lower_expr(e: Expr) -> _LoweredExpr:
        nonlocal pre_counter, call_counter, cur_counter, merge_counter
        nonlocal has_when, has_merge, has_current
        eck = expr_clocks_map[id(e)]
        register_clock_chain(eck)

        if isinstance(e, IntLit):
            return _LInt(e.value)
        if isinstance(e, BoolLit):
            return _LBool(e.value)
        if isinstance(e, Var):
            return _LVar(e.name)
        if isinstance(e, UnaryOp):
            return _LUnary(e.op, lower_expr(e.operand))
        if isinstance(e, BinaryOp):
            return _LBinary(e.op, lower_expr(e.left), lower_expr(e.right))
        if isinstance(e, IfExpr):
            return _LIf(
                lower_expr(e.cond),
                lower_expr(e.then_branch),
                lower_expr(e.else_branch),
            )
        if isinstance(e, FbyExpr):
            return _LFby(eck, lower_expr(e.first), lower_expr(e.rest))
        if isinstance(e, WhenExpr):
            has_when = True
            return _LWhen(lower_expr(e.expr), e.cond_var, e.negated)
        if isinstance(e, PreExpr):
            inner_l = lower_expr(e.operand)
            pid = pre_counter
            pre_counter += 1
            in_var = f"__pre_in_{pid}"
            deps = lowered_inst_deps(inner_l) | eck.carriers()
            lowered_steps.append(_AssignStep(in_var, inner_l, eck, deps))
            pre_slots.append(_PreSlot(pid, in_var, eck))
            return _LPreRead(pid, eck)
        if isinstance(e, CurrentExpr):
            has_current = True
            sub_ck = expr_clocks_map[id(e.expr)]
            assert isinstance(sub_ck, OnClock)
            inner_l = lower_expr(e.expr)
            init_l = lower_expr(e.init_expr)
            cid = cur_counter
            cur_counter += 1
            in_var = f"__cur_in_{cid}"
            out_var = f"__cur_out_{cid}"
            lowered_steps.append(
                _AssignStep(in_var, inner_l, sub_ck, lowered_inst_deps(inner_l) | sub_ck.carriers())
            )
            cur_deps = (
                frozenset({in_var})
                | sub_ck.carriers()
                | lowered_inst_deps(init_l)
                | eck.carriers()
            )
            lowered_steps.append(
                _CurrentStep(cid, out_var, in_var, sub_ck, init_l, eck, cur_deps)
            )
            return _LVar(out_var)
        if isinstance(e, MergeExpr):
            has_merge = True
            t_ck = expr_clocks_map[id(e.true_expr)]
            f_ck = expr_clocks_map[id(e.false_expr)]
            t_l = lower_expr(e.true_expr)
            f_l = lower_expr(e.false_expr)
            mid = merge_counter
            merge_counter += 1
            tv = f"__merge_t_{mid}"
            fv = f"__merge_f_{mid}"
            lowered_steps.append(
                _AssignStep(tv, t_l, t_ck, lowered_inst_deps(t_l) | t_ck.carriers())
            )
            lowered_steps.append(
                _AssignStep(fv, f_l, f_ck, lowered_inst_deps(f_l) | f_ck.carriers())
            )
            return _LMergeRead(e.cond_var, tv, fv)
        if isinstance(e, CallExpr):
            args_l = tuple(lower_expr(a) for a in e.args)
            call_id = call_counter
            call_counter += 1
            out_var = f"__call_out_{call_id}"
            deps: set[str] = set(eck.carriers())
            for al in args_l:
                deps.update(lowered_inst_deps(al))
            lowered_steps.append(
                _CallStep(call_id, e.callee, (out_var,), args_l, eck, frozenset(deps))
            )
            return _LVar(out_var)
        raise PotetoFluxStaticError(f"Cannot lower expression: {e!r}")

    for eq in nd.equations:
        if len(eq.lhs) > 1:
            assert isinstance(eq.rhs, CallExpr)
            call_ck = expr_clocks_map[id(eq.rhs)]
            register_clock_chain(call_ck)
            args_l = tuple(lower_expr(a) for a in eq.rhs.args)
            call_id = call_counter
            call_counter += 1
            deps_set: set[str] = set(call_ck.carriers())
            for al in args_l:
                deps_set.update(lowered_inst_deps(al))
            lowered_steps.append(
                _CallStep(call_id, eq.rhs.callee, eq.lhs, args_l, call_ck, frozenset(deps_set))
            )
        else:
            lhs_name = eq.lhs[0]
            ck = var_clocks[lhs_name]
            rhs_l = lower_expr(eq.rhs)
            deps_f = lowered_inst_deps(rhs_l) | ck.carriers()
            lowered_steps.append(_AssignStep(lhs_name, rhs_l, ck, deps_f))

    # Build full dependency map (including through `pre`) for live clock analysis
    pre_in_map = {ps.pre_id: ps.in_var for ps in pre_slots}
    for st in lowered_steps:
        if isinstance(st, _AssignStep):
            fd = lowered_full_deps(st.expr, pre_in_map) | set(st.clock.carriers())
            record_full_deps(st.lhs, fd)
        elif isinstance(st, _CurrentStep):
            fd = {st.in_var} | set(st.sub_clock.carriers()) | lowered_full_deps(st.init_expr, pre_in_map)
            record_full_deps(st.lhs, fd)
        elif isinstance(st, _CallStep):
            fd = set(st.clock.carriers())
            for al in st.args:
                fd.update(lowered_full_deps(al, pre_in_map))
            for target in st.lhs:
                record_full_deps(target, fd)

    # 7. Causality Analysis & Topological Sort of Lowered Steps
    def_step_of: dict[str, int] = {}
    for idx, st in enumerate(lowered_steps):
        if isinstance(st, _CallStep):
            for name in st.lhs:
                def_step_of[name] = idx
        else:
            def_step_of[st.lhs] = idx

    # Build step dependency adjacency: step `i` depends on step `j` if `j` defines a var in `i.deps`
    step_deps: list[list[int]] = []
    for idx, st in enumerate(lowered_steps):
        deps_indices: list[int] = []
        seen: set[int] = set()
        for dep_var in sorted(st.deps):
            if dep_var in param_names:
                continue
            j = def_step_of.get(dep_var)
            if j is not None and j not in seen:
                seen.add(j)
                deps_indices.append(j)
        step_deps.append(deps_indices)

    visit_state = [0] * len(lowered_steps)  # 0=unvisited, 1=visiting, 2=done
    topo_order: list[int] = []
    dfs_stack: list[int] = []

    def step_label(idx: int) -> str:
        st = lowered_steps[idx]
        if isinstance(st, _CallStep):
            return ", ".join(st.lhs)
        return st.lhs

    def dfs_topo(u: int) -> None:
        visit_state[u] = 1
        dfs_stack.append(u)
        for v in step_deps[u]:
            if visit_state[v] == 1:
                cycle_nodes = dfs_stack[dfs_stack.index(v) :] + [v]
                cycle_names = [step_label(k) for k in cycle_nodes]
                raise PotetoFluxCausalityError(
                    f"Instantaneous causality cycle in node '{nd.name}': "
                    f"{' -> '.join(cycle_names)} (break feedback cycles with 'pre(...)')"
                )
            if visit_state[v] == 0:
                dfs_topo(v)
        dfs_stack.pop()
        visit_state[u] = 2
        topo_order.append(u)

    for idx in range(len(lowered_steps)):
        if visit_state[idx] == 0:
            dfs_topo(idx)

    sorted_steps = tuple(lowered_steps[i] for i in topo_order)

    # Check unused local streams that had `nil_at_0` (e.g. `dead = pre(x);` never guarded)
    # Wait: a factored `p = pre(acc); acc = 0 -> p + x;` IS used inside `->`, so it's valid!
    # Check if any stream with `init_state[v] == (True, False)` is EVER read outside an `Fby` RHS
    # (already verified by `eval_init` & `verify_init_sinks` for all reachable/output streams).

    # Order clocks by ascending depth so parent clocks always precede children
    sorted_clocks = tuple(sorted(all_clocks_set, key=lambda c: (c.depth, str(c))))

    return CompiledNode(
        name=nd.name,
        params=nd.params,
        returns=nd.returns,
        var_types=var_types,
        var_clocks=var_clocks,
        steps=sorted_steps,
        pre_slots=tuple(pre_slots),
        all_clocks=sorted_clocks,
        full_deps={k: frozenset(v) for k, v in full_deps.items()},
        expr_clocks=tuple(expr_clocks_map.values()),
        has_when=has_when,
        has_merge=has_merge,
        has_current=has_current,
    )


def compile_program(source: str | Program) -> CompiledProgram:
    """Parse (if str) and statically check + compile a PotetoFlux program."""
    prog = parse(source) if isinstance(source, str) else source
    node_map: dict[str, NodeDef] = {}
    for nd in prog.nodes:
        if nd.name in node_map:
            raise PotetoFluxNameError(f"Duplicate node definition '{nd.name}' (line {nd.line})")
        node_map[nd.name] = nd

    node_order = _check_node_call_dag(node_map)
    compiled_nodes: dict[str, CompiledNode] = {}
    for name in node_order:
        compiled_nodes[name] = _compile_node(node_map[name], node_map)

    return CompiledProgram(nodes=compiled_nodes, node_order=tuple(node_order))


def check_program(source: str) -> CompiledProgram:
    """Alias for `compile_program(source)`."""
    return compile_program(source)


# ---------------------------------------------------------------------------
# Live Static Clock Usage Analysis (Anti-Bypass Verification)
# ---------------------------------------------------------------------------


def _live_vars_for_outputs(cnode: CompiledNode, output_vars: set[str]) -> set[str]:
    live: set[str] = set()
    worklist = list(output_vars)
    while worklist:
        v = worklist.pop()
        if v in live:
            continue
        live.add(v)
        for dep in cnode.full_deps.get(v, ()):
            if dep not in live:
                worklist.append(dep)
    return live


def analyze_clock_usage(
    compiled: CompiledProgram | str,
    func_name: str = "solve",
) -> ClockUsageStats:
    """Compute output-reachable (live) clock calculus usage metrics for `func_name`."""
    prog = compile_program(compiled) if isinstance(compiled, str) else compiled
    if func_name not in prog.nodes:
        raise PotetoFluxNameError(f"Entry node '{func_name}' is not defined")

    uses_when = False
    uses_merge = False
    uses_current = False
    max_clock_depth = 0
    max_state_clock_depth = 0
    clocked_node_calls = 0
    subclock_pre_count = 0
    clocks_used: set[str] = set()

    def _expr_has_when_or_merge(le: _LoweredExpr) -> tuple[bool, bool]:
        if isinstance(le, _LWhen):
            w, m = _expr_has_when_or_merge(le.inner)
            return True or w, m
        if isinstance(le, _LMergeRead):
            return False, True
        if isinstance(le, _LUnary):
            return _expr_has_when_or_merge(le.operand)
        if isinstance(le, _LBinary):
            w1, m1 = _expr_has_when_or_merge(le.left)
            w2, m2 = _expr_has_when_or_merge(le.right)
            return w1 or w2, m1 or m2
        if isinstance(le, _LIf):
            w1, m1 = _expr_has_when_or_merge(le.cond)
            w2, m2 = _expr_has_when_or_merge(le.then_branch)
            w3, m3 = _expr_has_when_or_merge(le.else_branch)
            return w1 or w2 or w3, m1 or m2 or m3
        if isinstance(le, _LFby):
            w1, m1 = _expr_has_when_or_merge(le.first)
            w2, m2 = _expr_has_when_or_merge(le.rest)
            return w1 or w2, m1 or m2
        return False, False

    def visit_node(node_name: str, ambient_depth: int, target_outputs: set[str] | None = None) -> None:
        nonlocal uses_when, uses_merge, uses_current
        nonlocal max_clock_depth, max_state_clock_depth
        nonlocal clocked_node_calls, subclock_pre_count

        cnode = prog.nodes[node_name]
        outs = target_outputs if target_outputs is not None else {r.name for r in cnode.returns}
        live = _live_vars_for_outputs(cnode, outs)

        for st in cnode.steps:
            if isinstance(st, _CallStep):
                if not any(v in live for v in st.lhs):
                    continue
                eff_depth = ambient_depth + st.clock.depth
                if eff_depth > max_clock_depth:
                    max_clock_depth = eff_depth
                if eff_depth >= 1:
                    clocked_node_calls += 1
                    uses_when = True
                if ambient_depth == 0:
                    clocks_used.add(str(st.clock))
                callee_node = prog.nodes[st.callee]
                live_callee_outs = {
                    r.name
                    for v, r in zip(st.lhs, callee_node.returns)
                    if v in live
                }
                visit_node(st.callee, eff_depth, live_callee_outs)
            elif isinstance(st, _CurrentStep):
                if st.lhs not in live:
                    continue
                uses_current = True
                eff_depth = ambient_depth + st.sub_clock.depth
                if eff_depth > max_clock_depth:
                    max_clock_depth = eff_depth
                if ambient_depth == 0:
                    clocks_used.add(str(st.sub_clock))
                    clocks_used.add(str(st.clock))
            else:  # _AssignStep
                if st.lhs not in live:
                    continue
                eff_depth = ambient_depth + st.clock.depth
                if eff_depth > max_clock_depth:
                    max_clock_depth = eff_depth
                if eff_depth >= 1:
                    uses_when = True
                if ambient_depth == 0:
                    clocks_used.add(str(st.clock))
                w, m = _expr_has_when_or_merge(st.expr)
                if w:
                    uses_when = True
                if m:
                    uses_merge = True

        for ps in cnode.pre_slots:
            if ps.in_var not in live:
                continue
            eff_depth = ambient_depth + ps.clock.depth
            if eff_depth > max_state_clock_depth:
                max_state_clock_depth = eff_depth
            if eff_depth >= 1:
                subclock_pre_count += 1

    visit_node(func_name, 0)

    return ClockUsageStats(
        uses_when=uses_when,
        uses_merge=uses_merge,
        uses_current=uses_current,
        max_clock_depth=max_clock_depth,
        max_state_clock_depth=max_state_clock_depth,
        clocked_node_calls=clocked_node_calls,
        subclock_pre_count=subclock_pre_count,
        clocks_used=tuple(sorted(clocks_used)),
    )


# ---------------------------------------------------------------------------
# Synchronous Multi-Clock Simulation Engine
# ---------------------------------------------------------------------------


_NIL = object()


class _NodeInstance:
    """Stateful runtime instance of a single compiled PotetoFlux node."""

    def __init__(self, program: CompiledProgram, cnode: CompiledNode) -> None:
        self.program = program
        self.cnode = cnode
        self.pre_regs: dict[int, Any] = {ps.pre_id: _NIL for ps in cnode.pre_slots}
        self.clock_ticks: dict[Clock, int] = {ck: 0 for ck in cnode.all_clocks}
        self.cur_held: dict[int, Any] = {}
        self.sub_nodes: dict[int, _NodeInstance] = {}
        for st in cnode.steps:
            if isinstance(st, _CallStep):
                callee_node = program.nodes[st.callee]
                self.sub_nodes[st.call_id] = _NodeInstance(program, callee_node)

    def _is_clock_active(self, ck: Clock, env: dict[str, Any], cache: dict[Clock, bool]) -> bool:
        cached = cache.get(ck)
        if cached is not None:
            return cached
        if isinstance(ck, BaseClock):
            cache[ck] = True
            return True
        assert isinstance(ck, OnClock)
        if not self._is_clock_active(ck.parent, env, cache):
            cache[ck] = False
            return False
        cond_val = env[ck.cond]
        if cond_val is _NIL:
            raise PotetoFluxInitError(
                f"Clock condition '{ck.cond}' in node '{self.cnode.name}' evaluated to undefined (Nil)"
            )
        active = (not cond_val) if ck.negated else bool(cond_val)
        cache[ck] = active
        return active

    def _eval(self, le: _LoweredExpr, env: dict[str, Any]) -> Any:
        if isinstance(le, _LInt):
            return le.value
        if isinstance(le, _LBool):
            return le.value
        if isinstance(le, _LVar):
            return env[le.name]
        if isinstance(le, _LPreRead):
            return self.pre_regs[le.pre_id]
        if isinstance(le, _LWhen):
            return self._eval(le.inner, env)
        if isinstance(le, _LMergeRead):
            cond_val = env[le.cond_var]
            if cond_val is _NIL:
                raise PotetoFluxInitError(
                    f"Clock condition '{le.cond_var}' in 'merge' is undefined (Nil)"
                )
            val = env[le.true_var] if cond_val else env[le.false_var]
            if val is _NIL:
                raise PotetoFluxInitError(
                    f"Branch of 'merge({le.cond_var}, ...)' evaluated to undefined (Nil)"
                )
            return val
        if isinstance(le, _LFby):
            if self.clock_ticks[le.clock] == 0:
                val = self._eval(le.first, env)
            else:
                val = self._eval(le.rest, env)
            if val is _NIL:
                raise PotetoFluxInitError(
                    f"Undefined (Nil) value produced by '->' in node '{self.cnode.name}'"
                )
            return val
        if isinstance(le, _LIf):
            cond_val = self._eval(le.cond, env)
            if cond_val is _NIL:
                raise PotetoFluxInitError(
                    f"Condition of 'if' evaluated to undefined (Nil) in node '{self.cnode.name}'"
                )
            return self._eval(le.then_branch if cond_val else le.else_branch, env)
        if isinstance(le, _LUnary):
            v = self._eval(le.operand, env)
            if v is _NIL:
                raise PotetoFluxInitError(
                    f"Operand of unary '{le.op}' is undefined (Nil) in node '{self.cnode.name}'"
                )
            if le.op == "-":
                return -v
            return not v
        if isinstance(le, _LBinary):
            lv = self._eval(le.left, env)
            if lv is _NIL:
                raise PotetoFluxInitError(
                    f"Left operand of '{le.op}' is undefined (Nil) in node '{self.cnode.name}'"
                )
            rv = self._eval(le.right, env)
            if rv is _NIL:
                raise PotetoFluxInitError(
                    f"Right operand of '{le.op}' is undefined (Nil) in node '{self.cnode.name}'"
                )
            op = le.op
            if op == "+":
                return lv + rv
            if op == "-":
                return lv - rv
            if op == "*":
                return lv * rv
            if op == "/":
                if rv == 0:
                    raise PotetoFluxZeroDivError(f"Division by zero in node '{self.cnode.name}'")
                return lv // rv
            if op == "%":
                if rv == 0:
                    raise PotetoFluxZeroDivError(f"Modulo by zero in node '{self.cnode.name}'")
                return lv % rv
            if op == "==":
                return (type(lv) is type(rv)) and (lv == rv)
            if op == "!=":
                return not ((type(lv) is type(rv)) and (lv == rv))
            if op == "<":
                return lv < rv
            if op == "<=":
                return lv <= rv
            if op == ">":
                return lv > rv
            if op == ">=":
                return lv >= rv
            if op == "and":
                return lv and rv
            if op == "or":
                return lv or rv
        raise PotetoFluxRuntimeError(f"Unknown lowered expr: {le!r}")

    def step(self, input_vals: Sequence[Any]) -> tuple[Any, ...]:
        """Execute one synchronous tick of this node on its own base clock."""
        env: dict[str, Any] = {}
        active_cache: dict[Clock, bool] = {BASE_CLOCK: True}

        for pdecl, val in zip(self.cnode.params, input_vals):
            env[pdecl.name] = val

        for st in self.cnode.steps:
            if not self._is_clock_active(st.clock, env, active_cache):
                continue
            if isinstance(st, _AssignStep):
                env[st.lhs] = self._eval(st.expr, env)
            elif isinstance(st, _CurrentStep):
                if self._is_clock_active(st.sub_clock, env, active_cache):
                    val = env[st.in_var]
                    if val is _NIL:
                        raise PotetoFluxInitError(
                            f"Sub-clock stream inside 'current(...)' is undefined (Nil)"
                        )
                    self.cur_held[st.cur_id] = val
                    env[st.lhs] = val
                elif st.cur_id in self.cur_held:
                    env[st.lhs] = self.cur_held[st.cur_id]
                else:
                    init_val = self._eval(st.init_expr, env)
                    if init_val is _NIL:
                        raise PotetoFluxInitError(
                            f"Initial value of 'current(...)' is undefined (Nil)"
                        )
                    env[st.lhs] = init_val
            elif isinstance(st, _CallStep):
                arg_vals = []
                for a in st.args:
                    av = self._eval(a, env)
                    if av is _NIL:
                        raise PotetoFluxInitError(
                            f"Argument to node '{st.callee}' is undefined (Nil)"
                        )
                    arg_vals.append(av)
                outs = self.sub_nodes[st.call_id].step(arg_vals)
                for lhs_name, out_val in zip(st.lhs, outs):
                    env[lhs_name] = out_val

        # Collect outputs on `base`
        result: list[Any] = []
        for rdecl in self.cnode.returns:
            v = env[rdecl.name]
            if v is _NIL:
                raise PotetoFluxInitError(
                    f"Output stream '{rdecl.name}' in node '{self.cnode.name}' evaluated to undefined (Nil)"
                )
            result.append(v)

        # Simultaneous end-of-tick register commit for active clocks
        for ps in self.cnode.pre_slots:
            if self._is_clock_active(ps.clock, env, active_cache):
                self.pre_regs[ps.pre_id] = env[ps.in_var]

        # Advance active clock tick counters
        for ck in self.cnode.all_clocks:
            if self._is_clock_active(ck, env, active_cache):
                self.clock_ticks[ck] += 1

        return tuple(result)


def _check_input_value(val: Any, expected: BaseType, param_name: str, tick: int) -> None:
    if expected is BaseType.BOOL:
        if type(val) is not bool:
            raise PotetoFluxTypeError(
                f"Input stream '{param_name}' tick {tick}: expected bool, got {type(val).__name__} ({val!r})"
            )
    else:
        if type(val) is not int:
            raise PotetoFluxTypeError(
                f"Input stream '{param_name}' tick {tick}: expected int (strict, not bool), "
                f"got {type(val).__name__} ({val!r})"
            )


def _normalize_input_streams(
    cnode: CompiledNode,
    input_streams: dict[str, Sequence[Any]] | Sequence[Sequence[Any]],
    max_ticks: int,
) -> tuple[list[Sequence[Any]], int]:
    num_params = len(cnode.params)
    if isinstance(input_streams, dict):
        expected_names = {p.name for p in cnode.params}
        given_names = set(input_streams.keys())
        if given_names != expected_names:
            raise PotetoFluxTypeError(
                f"Node '{cnode.name}' expects input streams {sorted(expected_names)}, "
                f"got {sorted(given_names)}"
            )
        ordered = [input_streams[p.name] for p in cnode.params]
    else:
        if len(input_streams) != num_params:
            raise PotetoFluxTypeError(
                f"Node '{cnode.name}' expects {num_params} input stream(s), got {len(input_streams)}"
            )
        ordered = list(input_streams)

    if num_params == 0:
        return [], 0

    lengths = {len(s) for s in ordered}
    if len(lengths) != 1:
        raise PotetoFluxTypeError(
            f"All input streams to node '{cnode.name}' must have equal length, got {[len(s) for s in ordered]}"
        )
    num_ticks = next(iter(lengths))
    if num_ticks > max_ticks:
        raise PotetoFluxStepLimitError(
            f"Input stream length {num_ticks} exceeds max_ticks={max_ticks}"
        )

    for pdecl, stream in zip(cnode.params, ordered):
        for t, val in enumerate(stream):
            _check_input_value(val, pdecl.base_type, pdecl.name, t)

    return ordered, num_ticks


def run_node(
    source: str | CompiledProgram,
    input_streams: dict[str, Sequence[Any]] | Sequence[Sequence[Any]],
    func_name: str = "solve",
    max_ticks: int = 50_000,
    return_dict: bool = False,
) -> list[Any] | dict[str, list[Any]]:
    """Compile (if needed) and synchronously simulate `func_name` over `input_streams`.

    Returns:
      - `list[Any]` when `func_name` has 1 return stream (unless `return_dict=True`).
      - `dict[str, list[Any]]` when `func_name` has >1 return streams (or `return_dict=True`).
    """
    compiled = compile_program(source) if isinstance(source, str) else source
    if func_name not in compiled.nodes:
        raise PotetoFluxNameError(f"Entry node '{func_name}' is not defined")
    cnode = compiled.nodes[func_name]
    ordered_inputs, num_ticks = _normalize_input_streams(cnode, input_streams, max_ticks)

    inst = _NodeInstance(compiled, cnode)
    outputs: dict[str, list[Any]] = {r.name: [] for r in cnode.returns}
    return_names = [r.name for r in cnode.returns]

    for t in range(num_ticks):
        tick_inputs = [stream[t] for stream in ordered_inputs]
        tick_outs = inst.step(tick_inputs)
        for name, val in zip(return_names, tick_outs):
            outputs[name].append(val)

    if return_dict or len(return_names) > 1:
        return outputs
    return outputs[return_names[0]]


# ---------------------------------------------------------------------------
# Strict Equality & Study-01/02 Compatible Test Evaluator
# ---------------------------------------------------------------------------


def strict_equal(a: Any, b: Any) -> bool:
    """Strict structural equality distinguishing `bool` from `int` (`True != 1`)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(strict_equal(a[k], b[k]) for k in a)
    return bool(a == b)


def evaluate_tests(
    source: str,
    tests: Sequence[tuple[dict[str, Sequence[Any]] | Sequence[Sequence[Any]], Any]],
    func_name: str = "solve",
    max_ticks: int = 50_000,
    require_clocks: bool = False,
    require_nested_clocks: bool = False,
) -> dict[str, Any]:
    """Evaluate PotetoFlux `source` against `(input_streams, expected)` test cases.

    Follows the Study 01/02 evaluation dict schema:
      `passed`, `num_passed`, `num_total`, `error_type`, `error_message`, `first_failure`.
    On output mismatch, `error_type` is always `"WrongAnswer"` (never `None`).
    """
    num_total = len(tests)
    try:
        compiled = compile_program(source)
        if func_name not in compiled.nodes:
            raise PotetoFluxNameError(f"Entry node '{func_name}' is not defined")
        if require_clocks or require_nested_clocks:
            stats = analyze_clock_usage(compiled, func_name=func_name)
            min_depth = 2 if require_nested_clocks else 1
            if stats.max_clock_depth < min_depth or stats.max_state_clock_depth < min_depth:
                level_desc = (
                    "2-level nested sub-clocks (clock depth >= 2)"
                    if require_nested_clocks
                    else "sub-clocked streams (clock depth >= 1)"
                )
                raise PotetoFluxClockError(
                    f"Task requires live {level_desc} with stateful sub-clock computation "
                    f"(`when` + `merge`/`current` + sub-clocked `pre` or clocked helper node), "
                    f"but found max_clock_depth={stats.max_clock_depth}, "
                    f"max_state_clock_depth={stats.max_state_clock_depth}"
                )
    except PotetoFluxError as err:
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

    for idx, (raw_inputs, expected) in enumerate(tests):
        inputs_snapshot = copy.deepcopy(raw_inputs)
        try:
            actual = run_node(
                compiled,
                raw_inputs,
                func_name=func_name,
                max_ticks=max_ticks,
            )
        except PotetoFluxError as err:
            if first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "args": inputs_snapshot,
                    "expected": copy.deepcopy(expected),
                    "actual": None,
                    "error_type": type(err).__name__,
                    "error_message": str(err),
                }
            continue

        if strict_equal(actual, expected):
            num_passed += 1
        elif first_failure is None:
            first_failure = {
                "test_index": idx,
                "args": inputs_snapshot,
                "expected": copy.deepcopy(expected),
                "actual": actual,
                "error_type": "WrongAnswer",
                "error_message": f"Expected {expected!r}, got {actual!r}",
            }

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
    "PotetoFluxError",
    "PotetoFluxParseError",
    "PotetoFluxStaticError",
    "PotetoFluxNameError",
    "PotetoFluxTypeError",
    "PotetoFluxClockError",
    "PotetoFluxCausalityError",
    "PotetoFluxInitError",
    "PotetoFluxRuntimeError",
    "PotetoFluxZeroDivError",
    "PotetoFluxStepLimitError",
    "BaseType",
    "Clock",
    "BaseClock",
    "OnClock",
    "BASE_CLOCK",
    "KEYWORDS",
    "Token",
    "Expr",
    "IntLit",
    "BoolLit",
    "Var",
    "UnaryOp",
    "BinaryOp",
    "IfExpr",
    "FbyExpr",
    "PreExpr",
    "WhenExpr",
    "MergeExpr",
    "CurrentExpr",
    "CallExpr",
    "ParamDecl",
    "Equation",
    "NodeDef",
    "Program",
    "CompiledNode",
    "CompiledProgram",
    "ClockUsageStats",
    "tokenize",
    "parse",
    "compile_program",
    "check_program",
    "analyze_clock_usage",
    "run_node",
    "strict_equal",
    "evaluate_tests",
]
