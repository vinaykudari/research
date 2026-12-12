"""PotetoSystolic: 2D Spatial Mesh / Systolic-Array Hardware Description Language.

Inspired by real-world spatial array architectures (Cerebras CSL, AMD Xilinx AI Engine,
Stanford Spatial, and Kung-Leiserson / Google TPU systolic arrays), PotetoSystolic executes
a SINGLE homogeneous tile program synchronously across every processing element (PE) `(r, c)`
of an arbitrary parameterized `R x C` 2D grid.

Key architectural properties:
  - Zero global memory, zero shared mutable state, zero diagonal wiring.
  - Zero coordinate cheating (`row`, `col`, `R`, `C`, `tick_num` do not exist): every tile
    sees ONLY its local boundary edge flags (`is_n`, `is_s`, `is_w`, `is_e`), its immutable
    reset payload (`init_val`), its own local registers (`reg`), and 1-cycle registered
    packets arriving from its four cardinal neighbors (`N`, `S`, `W`, `E`).
  - Strictly O(1) combinational logic per tick (no loops or recursion inside `tick`).
  - Strict static register budget enforcement (`max_regs`), static `emit` prohibition when
    configured (`allow_emit=False`), and dynamic per-direction send-conflict detection
    (`PotetoSystolicConflictError`).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Sequence


# ---------------------------------------------------------------------------
# Exception Hierarchy
# ---------------------------------------------------------------------------


class PotetoSystolicError(Exception):
    """Base exception for all PotetoSystolic syntax, static, and simulation errors."""


class PotetoSystolicParseError(PotetoSystolicError):
    """Raised on lexical or syntactic errors."""


class PotetoSystolicStaticError(PotetoSystolicError):
    """Base exception for static semantic / structural violations."""


class PotetoSystolicNameError(PotetoSystolicStaticError):
    """Raised on undefined names, duplicate declarations, or writes to read-only signals."""


class PotetoSystolicBudgetError(PotetoSystolicStaticError):
    """Raised when a tile exceeds `max_regs` or uses a forbidden construct (e.g. `emit`)."""


class PotetoSystolicRuntimeError(PotetoSystolicError):
    """Base exception for cycle-accurate simulation runtime errors."""


class PotetoSystolicConflictError(PotetoSystolicRuntimeError):
    """Raised when a tile calls `send_<dir>` more than once in the same direction on one tick."""


class PotetoSystolicZeroDivError(PotetoSystolicRuntimeError):
    """Raised on integer division or modulo by zero."""


class PotetoSystolicStepLimitError(PotetoSystolicRuntimeError):
    """Raised when mesh simulation dimensions/ticks exceed configured safety limits."""


# ---------------------------------------------------------------------------
# Language Constants
# ---------------------------------------------------------------------------

KEYWORDS: frozenset[str] = frozenset(
    {
        "tile",
        "reg",
        "tick",
        "let",
        "if",
        "else",
        "send_n",
        "send_s",
        "send_w",
        "send_e",
        "emit",
    }
)

BUILTIN_SIGNALS: frozenset[str] = frozenset(
    {
        "is_n",
        "is_s",
        "is_w",
        "is_e",
        "init_val",
        "in_n",
        "in_s",
        "in_w",
        "in_e",
        "vn",
        "vs",
        "vw",
        "ve",
    }
)

BUILTIN_FUNCS: dict[str, int] = {
    "min": 2,
    "max": 2,
    "abs": 1,
}

FORBIDDEN_COORD_HINTS: frozenset[str] = frozenset(
    {"row", "col", "r", "c", "R", "C", "rows", "cols", "tick_num", "cycle", "t"}
)

SEND_DIRECTIONS: dict[str, str] = {
    "send_n": "n",
    "send_s": "s",
    "send_w": "w",
    "send_e": "e",
}

MAX_INT_BITS: int = 10_000


# ---------------------------------------------------------------------------
# Lexer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int
    col: int


_TWO_CHAR_OPS: dict[str, str] = {
    "==": "EQ",
    "!=": "NEQ",
    "<=": "LE",
    ">=": "GE",
    "&&": "AND",
    "||": "OR",
}

_ONE_CHAR_TOKENS: dict[str, str] = {
    "{": "LBRACE",
    "}": "RBRACE",
    "(": "LPAREN",
    ")": "RPAREN",
    ";": "SEMI",
    ",": "COMMA",
    "=": "ASSIGN",
    "<": "LT",
    ">": "GT",
    "!": "BANG",
    "+": "PLUS",
    "-": "MINUS",
    "*": "STAR",
    "/": "SLASH",
    "%": "PERCENT",
}


def tokenize(source: str) -> list[Token]:
    """Tokenize PotetoSystolic source code into a flat token stream ending with EOF."""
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

        # Line comment // ...
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            i += 2
            col += 2
            while i < n and source[i] != "\n":
                i += 1
                col += 1
            continue

        # Two-character operators
        if i + 1 < n:
            two = source[i : i + 2]
            if two in _TWO_CHAR_OPS:
                tokens.append(Token(_TWO_CHAR_OPS[two], two, line, col))
                i += 2
                col += 2
                continue

        # Single-character operators and delimiters
        if ch in _ONE_CHAR_TOKENS:
            tokens.append(Token(_ONE_CHAR_TOKENS[ch], ch, line, col))
            i += 1
            col += 1
            continue

        # Integer literals
        if ch.isdigit():
            start_col = col
            start_i = i
            while i < n and source[i].isdigit():
                i += 1
                col += 1
            tokens.append(Token("INT", source[start_i:i], line, start_col))
            continue

        # Identifiers & keywords
        if ch.isalpha() or ch == "_":
            start_col = col
            start_i = i
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
                col += 1
            ident = source[start_i:i]
            kind = "KW" if ident in KEYWORDS else "IDENT"
            tokens.append(Token(kind, ident, line, start_col))
            continue

        raise PotetoSystolicParseError(
            f"Unexpected character {ch!r} at line {line}, column {col}"
        )

    tokens.append(Token("EOF", "", line, col))
    return tokens


# ---------------------------------------------------------------------------
# AST Nodes
# ---------------------------------------------------------------------------


class Expr:
    """Base AST node for combinational expressions."""


@dataclass(frozen=True)
class IntLit(Expr):
    value: int
    line: int


@dataclass(frozen=True)
class VarExpr(Expr):
    name: str
    line: int


@dataclass(frozen=True)
class UnaryExpr(Expr):
    op: str
    operand: Expr
    line: int


@dataclass(frozen=True)
class BinaryExpr(Expr):
    op: str
    left: Expr
    right: Expr
    line: int


@dataclass(frozen=True)
class BuiltinCallExpr(Expr):
    func: str
    args: tuple[Expr, ...]
    line: int


class Stmt:
    """Base AST node for statements inside `tick { ... }`."""


@dataclass(frozen=True)
class LetStmt(Stmt):
    name: str
    expr: Expr
    line: int


@dataclass(frozen=True)
class AssignStmt(Stmt):
    name: str
    expr: Expr
    line: int


@dataclass(frozen=True)
class IfStmt(Stmt):
    cond: Expr
    then_body: tuple[Stmt, ...]
    else_body: tuple[Stmt, ...]
    line: int


@dataclass(frozen=True)
class SendStmt(Stmt):
    direction: str  # "n", "s", "w", "e"
    expr: Expr
    line: int


@dataclass(frozen=True)
class EmitStmt(Stmt):
    expr: Expr
    line: int


@dataclass(frozen=True)
class RegDecl:
    name: str
    init_value: int
    line: int


@dataclass(frozen=True)
class TileDef:
    name: str
    regs: tuple[RegDecl, ...]
    body: tuple[Stmt, ...]
    line: int


@dataclass(frozen=True)
class Program:
    tiles: tuple[TileDef, ...]


@dataclass(frozen=True)
class TileStats:
    name: str
    num_regs: int
    reg_names: tuple[str, ...]
    uses_emit: bool
    send_dirs: frozenset[str]
    signals_read: frozenset[str]


@dataclass(frozen=True)
class CompiledTile:
    tile: TileDef
    reg_index: dict[str, int]
    reg_inits: tuple[int, ...]
    stats: TileStats


@dataclass(frozen=True)
class CompiledProgram:
    tiles: dict[str, CompiledTile]


# ---------------------------------------------------------------------------
# Recursive-Descent Parser
# ---------------------------------------------------------------------------


class _Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def _peek(self, offset: int = 0) -> Token:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def _advance(self) -> Token:
        tok = self.tokens[self.pos]
        if tok.kind != "EOF":
            self.pos += 1
        return tok

    def _expect(self, kind: str, value: str | None = None) -> Token:
        tok = self._peek()
        if tok.kind != kind or (value is not None and tok.value != value):
            expected = f"{value!r}" if value is not None else kind
            found = tok.value if tok.value else tok.kind
            raise PotetoSystolicParseError(
                f"Expected {expected}, got {found!r} at line {tok.line}, column {tok.col}"
            )
        return self._advance()

    def parse_program(self) -> Program:
        tiles: list[TileDef] = []
        while self._peek().kind != "EOF":
            tiles.append(self._parse_tile())
        if not tiles:
            raise PotetoSystolicParseError("Program must define at least one `tile`")
        return Program(tuple(tiles))

    def _parse_tile(self) -> TileDef:
        kw = self._expect("KW", "tile")
        name_tok = self._expect("IDENT")
        self._expect("LBRACE")

        regs: list[RegDecl] = []
        tick_body: tuple[Stmt, ...] | None = None

        while self._peek().kind != "RBRACE":
            tok = self._peek()
            if tok.kind == "EOF":
                raise PotetoSystolicParseError(
                    f"Unterminated tile '{name_tok.value}' starting at line {kw.line}"
                )
            if tok.kind == "KW" and tok.value == "reg":
                if tick_body is not None:
                    raise PotetoSystolicParseError(
                        f"`reg` declarations must appear before `tick {{ ... }}` (line {tok.line})"
                    )
                regs.append(self._parse_reg_decl())
            elif tok.kind == "KW" and tok.value == "tick":
                if tick_body is not None:
                    raise PotetoSystolicParseError(
                        f"Duplicate `tick {{ ... }}` block in tile '{name_tok.value}' (line {tok.line})"
                    )
                self._advance()
                tick_body = self._parse_block()
            else:
                raise PotetoSystolicParseError(
                    f"Expected `reg` or `tick` inside tile '{name_tok.value}', "
                    f"got {tok.value!r} at line {tok.line}, column {tok.col}"
                )

        self._expect("RBRACE")
        if tick_body is None:
            raise PotetoSystolicParseError(
                f"Tile '{name_tok.value}' is missing a `tick {{ ... }}` block"
            )
        return TileDef(name=name_tok.value, regs=tuple(regs), body=tick_body, line=kw.line)

    def _parse_reg_decl(self) -> RegDecl:
        kw = self._expect("KW", "reg")
        name_tok = self._expect("IDENT")
        self._expect("ASSIGN")
        sign = 1
        if self._peek().kind == "MINUS":
            self._advance()
            sign = -1
        elif self._peek().kind == "PLUS":
            self._advance()
        val_tok = self._expect("INT")
        self._expect("SEMI")
        return RegDecl(name=name_tok.value, init_value=sign * int(val_tok.value), line=kw.line)

    def _parse_block(self) -> tuple[Stmt, ...]:
        lbrace = self._expect("LBRACE")
        stmts: list[Stmt] = []
        while self._peek().kind != "RBRACE":
            if self._peek().kind == "EOF":
                raise PotetoSystolicParseError(
                    f"Unterminated block starting at line {lbrace.line}"
                )
            stmts.append(self._parse_stmt())
        self._expect("RBRACE")
        return tuple(stmts)

    def _parse_stmt(self) -> Stmt:
        tok = self._peek()

        if tok.kind == "KW" and tok.value == "let":
            self._advance()
            name_tok = self._expect("IDENT")
            self._expect("ASSIGN")
            expr = self._parse_expr()
            self._expect("SEMI")
            return LetStmt(name=name_tok.value, expr=expr, line=tok.line)

        if tok.kind == "KW" and tok.value == "if":
            return self._parse_if()

        if tok.kind == "KW" and tok.value in SEND_DIRECTIONS:
            self._advance()
            self._expect("LPAREN")
            expr = self._parse_expr()
            self._expect("RPAREN")
            self._expect("SEMI")
            return SendStmt(direction=SEND_DIRECTIONS[tok.value], expr=expr, line=tok.line)

        if tok.kind == "KW" and tok.value == "emit":
            self._advance()
            self._expect("LPAREN")
            expr = self._parse_expr()
            self._expect("RPAREN")
            self._expect("SEMI")
            return EmitStmt(expr=expr, line=tok.line)

        if tok.kind == "IDENT":
            name_tok = self._advance()
            if self._peek().kind == "ASSIGN":
                self._advance()
                expr = self._parse_expr()
                self._expect("SEMI")
                return AssignStmt(name=name_tok.value, expr=expr, line=name_tok.line)
            raise PotetoSystolicParseError(
                f"Expected '=' after identifier '{name_tok.value}' at line {name_tok.line}, "
                f"column {self._peek().col}"
            )

        raise PotetoSystolicParseError(
            f"Unexpected token {tok.value!r} at start of statement "
            f"(line {tok.line}, column {tok.col})"
        )

    def _parse_if(self) -> IfStmt:
        kw = self._expect("KW", "if")
        self._expect("LPAREN")
        cond = self._parse_expr()
        self._expect("RPAREN")
        then_body = self._parse_block()
        else_body: tuple[Stmt, ...] = ()
        if self._peek().kind == "KW" and self._peek().value == "else":
            self._advance()
            if self._peek().kind == "KW" and self._peek().value == "if":
                else_body = (self._parse_if(),)
            else:
                else_body = self._parse_block()
        return IfStmt(cond=cond, then_body=then_body, else_body=else_body, line=kw.line)

    # Precedence climbing (C precedence: || < && < ==/!= < </<=/>/>= < +/- < *//% < unary)

    def _parse_expr(self) -> Expr:
        return self._parse_or()

    def _parse_or(self) -> Expr:
        left = self._parse_and()
        while self._peek().kind == "OR":
            op = self._advance()
            right = self._parse_and()
            left = BinaryExpr("||", left, right, op.line)
        return left

    def _parse_and(self) -> Expr:
        left = self._parse_equality()
        while self._peek().kind == "AND":
            op = self._advance()
            right = self._parse_equality()
            left = BinaryExpr("&&", left, right, op.line)
        return left

    def _parse_equality(self) -> Expr:
        left = self._parse_comparison()
        while self._peek().kind in ("EQ", "NEQ"):
            op = self._advance()
            right = self._parse_comparison()
            left = BinaryExpr(op.value, left, right, op.line)
        return left

    def _parse_comparison(self) -> Expr:
        left = self._parse_additive()
        while self._peek().kind in ("LT", "LE", "GT", "GE"):
            op = self._advance()
            right = self._parse_additive()
            left = BinaryExpr(op.value, left, right, op.line)
        return left

    def _parse_additive(self) -> Expr:
        left = self._parse_multiplicative()
        while self._peek().kind in ("PLUS", "MINUS"):
            op = self._advance()
            right = self._parse_multiplicative()
            left = BinaryExpr(op.value, left, right, op.line)
        return left

    def _parse_multiplicative(self) -> Expr:
        left = self._parse_unary()
        while self._peek().kind in ("STAR", "SLASH", "PERCENT"):
            op = self._advance()
            right = self._parse_unary()
            left = BinaryExpr(op.value, left, right, op.line)
        return left

    def _parse_unary(self) -> Expr:
        tok = self._peek()
        if tok.kind in ("MINUS", "PLUS", "BANG"):
            self._advance()
            operand = self._parse_unary()
            return UnaryExpr(tok.value, operand, tok.line)
        return self._parse_primary()

    def _parse_primary(self) -> Expr:
        tok = self._peek()

        if tok.kind == "INT":
            self._advance()
            return IntLit(int(tok.value), tok.line)

        if tok.kind == "LPAREN":
            self._advance()
            expr = self._parse_expr()
            self._expect("RPAREN")
            return expr

        if tok.kind == "IDENT":
            self._advance()
            if self._peek().kind == "LPAREN":
                self._advance()
                args: list[Expr] = []
                if self._peek().kind != "RPAREN":
                    args.append(self._parse_expr())
                    while self._peek().kind == "COMMA":
                        self._advance()
                        args.append(self._parse_expr())
                self._expect("RPAREN")
                return BuiltinCallExpr(tok.value, tuple(args), tok.line)
            return VarExpr(tok.value, tok.line)

        raise PotetoSystolicParseError(
            f"Expected expression, got {tok.value!r} ({tok.kind}) at line {tok.line}, column {tok.col}"
        )


def parse(source: str) -> Program:
    """Parse PotetoSystolic source text into an AST `Program`."""
    tokens = tokenize(source)
    return _Parser(tokens).parse_program()


# ---------------------------------------------------------------------------
# Static Checker & Compiler
# ---------------------------------------------------------------------------


def _check_expr(
    expr: Expr,
    reg_names: set[str],
    let_names: set[str],
    signals_read: set[str],
) -> None:
    if isinstance(expr, IntLit):
        return
    if isinstance(expr, VarExpr):
        name = expr.name
        if name in BUILTIN_SIGNALS:
            signals_read.add(name)
            return
        if name in reg_names or name in let_names:
            return
        if name in BUILTIN_FUNCS:
            raise PotetoSystolicNameError(
                f"Built-in function '{name}' must be called with parentheses (line {expr.line})"
            )
        if name in FORBIDDEN_COORD_HINTS:
            raise PotetoSystolicNameError(
                f"Undefined identifier '{name}' at line {expr.line}: global grid coordinates / "
                "dimensions / tick counters are forbidden; tiles see only local signals "
                "`is_n, is_s, is_w, is_e, init_val, in_n/s/w/e, vn/vs/vw/ve`"
            )
        raise PotetoSystolicNameError(f"Undefined identifier '{name}' at line {expr.line}")

    if isinstance(expr, UnaryExpr):
        _check_expr(expr.operand, reg_names, let_names, signals_read)
        return

    if isinstance(expr, BinaryExpr):
        _check_expr(expr.left, reg_names, let_names, signals_read)
        _check_expr(expr.right, reg_names, let_names, signals_read)
        return

    if isinstance(expr, BuiltinCallExpr):
        if expr.func not in BUILTIN_FUNCS:
            raise PotetoSystolicNameError(
                f"Unknown function '{expr.func}' at line {expr.line}; "
                f"only {sorted(BUILTIN_FUNCS)} are supported"
            )
        expected_arity = BUILTIN_FUNCS[expr.func]
        if len(expr.args) != expected_arity:
            raise PotetoSystolicStaticError(
                f"Function '{expr.func}' expects {expected_arity} argument(s), "
                f"got {len(expr.args)} at line {expr.line}"
            )
        for arg in expr.args:
            _check_expr(arg, reg_names, let_names, signals_read)
        return

    raise PotetoSystolicStaticError(f"Unknown expression node: {expr!r}")


def _check_block(
    stmts: tuple[Stmt, ...],
    reg_names: set[str],
    outer_lets: set[str],
    signals_read: set[str],
    send_dirs: set[str],
    uses_emit_box: list[bool],
) -> None:
    local_lets: set[str] = set()
    visible_lets = set(outer_lets)

    for st in stmts:
        if isinstance(st, LetStmt):
            _check_expr(st.expr, reg_names, visible_lets, signals_read)
            if st.name in BUILTIN_SIGNALS or st.name in BUILTIN_FUNCS:
                raise PotetoSystolicNameError(
                    f"Cannot declare `let {st.name}`: shadows built-in symbol (line {st.line})"
                )
            if st.name in reg_names:
                raise PotetoSystolicNameError(
                    f"Cannot declare `let {st.name}`: shadows register '{st.name}' (line {st.line})"
                )
            if st.name in visible_lets:
                raise PotetoSystolicNameError(
                    f"Duplicate `let {st.name}` in enclosing scope (line {st.line})"
                )
            local_lets.add(st.name)
            visible_lets.add(st.name)
        elif isinstance(st, AssignStmt):
            _check_expr(st.expr, reg_names, visible_lets, signals_read)
            if st.name in BUILTIN_SIGNALS:
                raise PotetoSystolicNameError(
                    f"Cannot assign to read-only hardware signal '{st.name}' (line {st.line})"
                )
            if st.name not in reg_names and st.name not in visible_lets:
                raise PotetoSystolicNameError(
                    f"Cannot assign to undeclared identifier '{st.name}' (line {st.line})"
                )
        elif isinstance(st, IfStmt):
            _check_expr(st.cond, reg_names, visible_lets, signals_read)
            _check_block(
                st.then_body, reg_names, visible_lets, signals_read, send_dirs, uses_emit_box
            )
            if st.else_body:
                _check_block(
                    st.else_body, reg_names, visible_lets, signals_read, send_dirs, uses_emit_box
                )
        elif isinstance(st, SendStmt):
            _check_expr(st.expr, reg_names, visible_lets, signals_read)
            send_dirs.add(st.direction)
        elif isinstance(st, EmitStmt):
            _check_expr(st.expr, reg_names, visible_lets, signals_read)
            uses_emit_box[0] = True
        else:
            raise PotetoSystolicStaticError(f"Unknown statement node: {st!r}")


def compile_program(
    source: str | Program,
    *,
    tile_name: str | None = None,
    max_regs: int | None = None,
    allow_emit: bool = True,
) -> CompiledProgram:
    """Parse (if needed) and statically validate a PotetoSystolic program."""
    prog = parse(source) if isinstance(source, str) else source
    compiled_tiles: dict[str, CompiledTile] = {}

    for tile in prog.tiles:
        if tile.name in compiled_tiles:
            raise PotetoSystolicNameError(
                f"Duplicate tile definition '{tile.name}' at line {tile.line}"
            )

        reg_names_list: list[str] = []
        reg_names_set: set[str] = set()
        reg_inits: list[int] = []
        for rdecl in tile.regs:
            if rdecl.name in BUILTIN_SIGNALS or rdecl.name in BUILTIN_FUNCS:
                raise PotetoSystolicNameError(
                    f"Register '{rdecl.name}' shadows built-in symbol (line {rdecl.line})"
                )
            if rdecl.name in reg_names_set:
                raise PotetoSystolicNameError(
                    f"Duplicate register declaration '{rdecl.name}' in tile '{tile.name}' "
                    f"(line {rdecl.line})"
                )
            reg_names_set.add(rdecl.name)
            reg_names_list.append(rdecl.name)
            reg_inits.append(rdecl.init_value)

        signals_read: set[str] = set()
        send_dirs: set[str] = set()
        uses_emit_box = [False]
        _check_block(
            tile.body,
            reg_names_set,
            set(),
            signals_read,
            send_dirs,
            uses_emit_box,
        )

        stats = TileStats(
            name=tile.name,
            num_regs=len(reg_names_list),
            reg_names=tuple(reg_names_list),
            uses_emit=uses_emit_box[0],
            send_dirs=frozenset(send_dirs),
            signals_read=frozenset(signals_read),
        )
        compiled_tiles[tile.name] = CompiledTile(
            tile=tile,
            reg_index={name: idx for idx, name in enumerate(reg_names_list)},
            reg_inits=tuple(reg_inits),
            stats=stats,
        )

    if tile_name is not None:
        if tile_name not in compiled_tiles:
            raise PotetoSystolicNameError(
                f"Required tile '{tile_name}' is not defined (found: {sorted(compiled_tiles)})"
            )
        ct = compiled_tiles[tile_name]
        if max_regs is not None and ct.stats.num_regs > max_regs:
            raise PotetoSystolicBudgetError(
                f"Tile '{tile_name}' declares {ct.stats.num_regs} register(s), "
                f"exceeding budget max_regs={max_regs}"
            )
        if not allow_emit and ct.stats.uses_emit:
            raise PotetoSystolicBudgetError(
                f"Tile '{tile_name}' uses `emit(...)`, which is forbidden for this task"
            )
    else:
        for ct in compiled_tiles.values():
            if max_regs is not None and ct.stats.num_regs > max_regs:
                raise PotetoSystolicBudgetError(
                    f"Tile '{ct.tile.name}' declares {ct.stats.num_regs} register(s), "
                    f"exceeding budget max_regs={max_regs}"
                )
            if not allow_emit and ct.stats.uses_emit:
                raise PotetoSystolicBudgetError(
                    f"Tile '{ct.tile.name}' uses `emit(...)`, which is forbidden for this task"
                )

    return CompiledProgram(tiles=compiled_tiles)


def check_program(
    source: str,
    *,
    tile_name: str = "solve",
    max_regs: int | None = None,
    allow_emit: bool = True,
) -> TileStats:
    """Parse and statically check `source`, returning `TileStats` for `tile_name`."""
    cp = compile_program(source, tile_name=tile_name, max_regs=max_regs, allow_emit=allow_emit)
    return cp.tiles[tile_name].stats


# ---------------------------------------------------------------------------
# Cycle-Accurate Parameterized 2D Spatial Mesh Simulator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MeshSpec:
    """Configuration for one parameterized `R x C` spatial mesh simulation run.

    Boundary injection tuples are `(tick, index, value)`:
      - `in_w`: `(t, r, v)` injected into West port of tile `(r, 0)` at tick `t`
      - `in_e`: `(t, r, v)` injected into East port of tile `(r, C - 1)` at tick `t`
      - `in_n`: `(t, c, v)` injected into North port of tile `(0, c)` at tick `t`
      - `in_s`: `(t, c, v)` injected into South port of tile `(R - 1, c)` at tick `t`
    """

    rows: int
    cols: int
    ticks: int
    init_vals: tuple[tuple[int, ...], ...] | None = None
    in_w: tuple[tuple[int, int, int], ...] = ()
    in_e: tuple[tuple[int, int, int], ...] = ()
    in_n: tuple[tuple[int, int, int], ...] = ()
    in_s: tuple[tuple[int, int, int], ...] = ()


@dataclass(frozen=True)
class SimulationResult:
    """Complete deterministic record of a cycle-accurate 2D mesh simulation."""

    rows: int
    cols: int
    ticks: int
    reg_names: tuple[str, ...]
    final_regs: dict[str, list[list[int]]]
    out_n: list[tuple[int, int, int]]  # (tick, col, val) exiting North edge of r=0
    out_s: list[tuple[int, int, int]]  # (tick, col, val) exiting South edge of r=R-1
    out_w: list[tuple[int, int, int]]  # (tick, row, val) exiting West edge of c=0
    out_e: list[tuple[int, int, int]]  # (tick, row, val) exiting East edge of c=C-1
    emits: list[tuple[int, int, int, int]]  # (tick, row, col, val)


def _check_int_bounds(val: int, r: int, c: int, tick: int) -> int:
    if val.bit_length() > MAX_INT_BITS:
        raise PotetoSystolicRuntimeError(
            f"Integer bit-width limit ({MAX_INT_BITS} bits) exceeded at tile ({r}, {c}) tick {tick}"
        )
    return val


def _eval_expr(
    expr: Expr,
    regs: list[int],
    reg_index: dict[str, int],
    lets: dict[str, int],
    signals: dict[str, int],
    r: int,
    c: int,
    tick: int,
) -> int:
    if isinstance(expr, IntLit):
        return expr.value

    if isinstance(expr, VarExpr):
        name = expr.name
        if name in signals:
            return signals[name]
        if name in lets:
            return lets[name]
        return regs[reg_index[name]]

    if isinstance(expr, UnaryExpr):
        v = _eval_expr(expr.operand, regs, reg_index, lets, signals, r, c, tick)
        if expr.op == "-":
            return -v
        if expr.op == "+":
            return v
        # "!"
        return 1 if v == 0 else 0

    if isinstance(expr, BinaryExpr):
        op = expr.op
        if op == "&&":
            lv = _eval_expr(expr.left, regs, reg_index, lets, signals, r, c, tick)
            if lv == 0:
                return 0
            rv = _eval_expr(expr.right, regs, reg_index, lets, signals, r, c, tick)
            return 1 if rv != 0 else 0
        if op == "||":
            lv = _eval_expr(expr.left, regs, reg_index, lets, signals, r, c, tick)
            if lv != 0:
                return 1
            rv = _eval_expr(expr.right, regs, reg_index, lets, signals, r, c, tick)
            return 1 if rv != 0 else 0

        lv = _eval_expr(expr.left, regs, reg_index, lets, signals, r, c, tick)
        rv = _eval_expr(expr.right, regs, reg_index, lets, signals, r, c, tick)

        if op == "+":
            return _check_int_bounds(lv + rv, r, c, tick)
        if op == "-":
            return _check_int_bounds(lv - rv, r, c, tick)
        if op == "*":
            return _check_int_bounds(lv * rv, r, c, tick)
        if op == "/":
            if rv == 0:
                raise PotetoSystolicZeroDivError(
                    f"Division by zero at tile ({r}, {c}) tick {tick} (line {expr.line})"
                )
            return lv // rv
        if op == "%":
            if rv == 0:
                raise PotetoSystolicZeroDivError(
                    f"Modulo by zero at tile ({r}, {c}) tick {tick} (line {expr.line})"
                )
            return lv % rv
        if op == "==":
            return 1 if lv == rv else 0
        if op == "!=":
            return 1 if lv != rv else 0
        if op == "<":
            return 1 if lv < rv else 0
        if op == "<=":
            return 1 if lv <= rv else 0
        if op == ">":
            return 1 if lv > rv else 0
        if op == ">=":
            return 1 if lv >= rv else 0
        raise PotetoSystolicRuntimeError(f"Unsupported binary operator {op!r}")

    if isinstance(expr, BuiltinCallExpr):
        args = [
            _eval_expr(a, regs, reg_index, lets, signals, r, c, tick)
            for a in expr.args
        ]
        if expr.func == "min":
            return args[0] if args[0] <= args[1] else args[1]
        if expr.func == "max":
            return args[0] if args[0] >= args[1] else args[1]
        if expr.func == "abs":
            return abs(args[0])
        raise PotetoSystolicRuntimeError(f"Unsupported builtin {expr.func!r}")

    raise PotetoSystolicRuntimeError(f"Unsupported expression node {expr!r}")


def _exec_block(
    stmts: tuple[Stmt, ...],
    regs: list[int],
    reg_index: dict[str, int],
    lets: dict[str, int],
    signals: dict[str, int],
    sends: dict[str, int],
    emits_out: list[tuple[int, int, int, int]],
    r: int,
    c: int,
    tick: int,
) -> None:
    declared_here: list[str] = []
    try:
        for st in stmts:
            if isinstance(st, LetStmt):
                val = _eval_expr(st.expr, regs, reg_index, lets, signals, r, c, tick)
                lets[st.name] = val
                declared_here.append(st.name)
            elif isinstance(st, AssignStmt):
                val = _eval_expr(st.expr, regs, reg_index, lets, signals, r, c, tick)
                if st.name in lets:
                    lets[st.name] = val
                else:
                    regs[reg_index[st.name]] = val
            elif isinstance(st, IfStmt):
                cond = _eval_expr(st.cond, regs, reg_index, lets, signals, r, c, tick)
                branch = st.then_body if cond != 0 else st.else_body
                if branch:
                    _exec_block(
                        branch, regs, reg_index, lets, signals, sends, emits_out, r, c, tick
                    )
            elif isinstance(st, SendStmt):
                if st.direction in sends:
                    raise PotetoSystolicConflictError(
                        f"Tile ({r}, {c}) called `send_{st.direction}` more than once "
                        f"on tick {tick} (line {st.line})"
                    )
                val = _eval_expr(st.expr, regs, reg_index, lets, signals, r, c, tick)
                sends[st.direction] = val
            elif isinstance(st, EmitStmt):
                val = _eval_expr(st.expr, regs, reg_index, lets, signals, r, c, tick)
                emits_out.append((tick, r, c, val))
            else:
                raise PotetoSystolicRuntimeError(f"Unknown statement node {st!r}")
    finally:
        for name in declared_here:
            del lets[name]


def _validate_mesh(mesh: MeshSpec, max_tile_ticks: int) -> tuple[
    list[list[int]],
    dict[tuple[int, int], int],
    dict[tuple[int, int], int],
    dict[tuple[int, int], int],
    dict[tuple[int, int], int],
]:
    if mesh.rows < 1 or mesh.cols < 1:
        raise ValueError(f"Mesh dimensions must be >= 1, got ({mesh.rows}, {mesh.cols})")
    if mesh.ticks < 0:
        raise ValueError(f"Mesh ticks must be >= 0, got {mesh.ticks}")
    if mesh.rows * mesh.cols * max(1, mesh.ticks) > max_tile_ticks:
        raise PotetoSystolicStepLimitError(
            f"Simulation size {mesh.rows}x{mesh.cols}x{mesh.ticks} exceeds "
            f"max_tile_ticks={max_tile_ticks}"
        )

    if mesh.init_vals is None:
        init_grid = [[0] * mesh.cols for _ in range(mesh.rows)]
    else:
        if len(mesh.init_vals) != mesh.rows or any(len(row) != mesh.cols for row in mesh.init_vals):
            raise ValueError(
                f"init_vals shape does not match ({mesh.rows}, {mesh.cols})"
            )
        init_grid = [[int(v) for v in row] for row in mesh.init_vals]

    def _index_edge(
        entries: tuple[tuple[int, int, int], ...],
        limit: int,
        edge_name: str,
    ) -> dict[tuple[int, int], int]:
        table: dict[tuple[int, int], int] = {}
        for t, idx, val in entries:
            if t < 0:
                raise ValueError(f"{edge_name}: negative tick {t}")
            if not (0 <= idx < limit):
                raise ValueError(f"{edge_name}: index {idx} out of range [0, {limit})")
            key = (t, idx)
            if key in table:
                raise ValueError(f"{edge_name}: duplicate injection at tick={t}, idx={idx}")
            table[key] = int(val)
        return table

    in_w_map = _index_edge(mesh.in_w, mesh.rows, "in_w")
    in_e_map = _index_edge(mesh.in_e, mesh.rows, "in_e")
    in_n_map = _index_edge(mesh.in_n, mesh.cols, "in_n")
    in_s_map = _index_edge(mesh.in_s, mesh.cols, "in_s")
    return init_grid, in_w_map, in_e_map, in_n_map, in_s_map


def simulate_mesh(
    source: str | CompiledProgram,
    mesh: MeshSpec,
    *,
    tile_name: str = "solve",
    max_regs: int | None = None,
    allow_emit: bool = True,
    max_tile_ticks: int = 500_000,
) -> SimulationResult:
    """Compile (if needed) and synchronously simulate `tile_name` on `mesh`."""
    compiled = (
        compile_program(source, tile_name=tile_name, max_regs=max_regs, allow_emit=allow_emit)
        if isinstance(source, str)
        else source
    )
    if tile_name not in compiled.tiles:
        raise PotetoSystolicNameError(f"Required tile '{tile_name}' is not defined")
    ct = compiled.tiles[tile_name]
    if max_regs is not None and ct.stats.num_regs > max_regs:
        raise PotetoSystolicBudgetError(
            f"Tile '{tile_name}' declares {ct.stats.num_regs} register(s), "
            f"exceeding budget max_regs={max_regs}"
        )
    if not allow_emit and ct.stats.uses_emit:
        raise PotetoSystolicBudgetError(
            f"Tile '{tile_name}' uses `emit(...)`, which is forbidden for this task"
        )

    init_grid, in_w_map, in_e_map, in_n_map, in_s_map = _validate_mesh(mesh, max_tile_ticks)
    rows, cols = mesh.rows, mesh.cols

    # Per-tile isolated register banks
    tile_regs: list[list[list[int]]] = [
        [list(ct.reg_inits) for _ in range(cols)]
        for _ in range(rows)
    ]

    # Pending internal packets arriving at tick t:
    # (r, c) -> dict mapping direction ("n", "s", "w", "e") of ARRIVAL port to value
    # E.g. tile (r, c-1) calls send_e(v) on t-1 -> pending[(r, c)]["w"] = v at tick t.
    pending_in: dict[tuple[int, int], dict[str, int]] = {}

    out_n: list[tuple[int, int, int]] = []
    out_s: list[tuple[int, int, int]] = []
    out_w: list[tuple[int, int, int]] = []
    out_e: list[tuple[int, int, int]] = []
    emits: list[tuple[int, int, int, int]] = []

    reg_index = ct.reg_index
    body = ct.tile.body

    for t in range(mesh.ticks):
        next_pending: dict[tuple[int, int], dict[str, int]] = {}

        for r in range(rows):
            is_n = 1 if r == 0 else 0
            is_s = 1 if r == rows - 1 else 0
            for c in range(cols):
                is_w = 1 if c == 0 else 0
                is_e = 1 if c == cols - 1 else 0

                inbox = pending_in.get((r, c))

                # Incoming North port (from (r-1, c) send_s, or external in_n if r==0)
                if is_n:
                    ext = in_n_map.get((t, c))
                    if ext is not None:
                        in_n, vn = ext, 1
                    else:
                        in_n, vn = 0, 0
                elif inbox is not None and "n" in inbox:
                    in_n, vn = inbox["n"], 1
                else:
                    in_n, vn = 0, 0

                # Incoming South port (from (r+1, c) send_n, or external in_s if r==rows-1)
                if is_s:
                    ext = in_s_map.get((t, c))
                    if ext is not None:
                        in_s, vs = ext, 1
                    else:
                        in_s, vs = 0, 0
                elif inbox is not None and "s" in inbox:
                    in_s, vs = inbox["s"], 1
                else:
                    in_s, vs = 0, 0

                # Incoming West port (from (r, c-1) send_e, or external in_w if c==0)
                if is_w:
                    ext = in_w_map.get((t, r))
                    if ext is not None:
                        in_w, vw = ext, 1
                    else:
                        in_w, vw = 0, 0
                elif inbox is not None and "w" in inbox:
                    in_w, vw = inbox["w"], 1
                else:
                    in_w, vw = 0, 0

                # Incoming East port (from (r, c+1) send_w, or external in_e if c==cols-1)
                if is_e:
                    ext = in_e_map.get((t, r))
                    if ext is not None:
                        in_e, ve = ext, 1
                    else:
                        in_e, ve = 0, 0
                elif inbox is not None and "e" in inbox:
                    in_e, ve = inbox["e"], 1
                else:
                    in_e, ve = 0, 0

                signals = {
                    "is_n": is_n,
                    "is_s": is_s,
                    "is_w": is_w,
                    "is_e": is_e,
                    "init_val": init_grid[r][c],
                    "in_n": in_n,
                    "in_s": in_s,
                    "in_w": in_w,
                    "in_e": in_e,
                    "vn": vn,
                    "vs": vs,
                    "vw": vw,
                    "ve": ve,
                }

                sends: dict[str, int] = {}
                lets: dict[str, int] = {}
                _exec_block(
                    body,
                    tile_regs[r][c],
                    reg_index,
                    lets,
                    signals,
                    sends,
                    emits,
                    r,
                    c,
                    t,
                )

                # Route outgoing packets to t+1 neighbors or external boundary outputs
                if "n" in sends:
                    val = sends["n"]
                    if r > 0:
                        next_pending.setdefault((r - 1, c), {})["s"] = val
                    else:
                        out_n.append((t, c, val))
                if "s" in sends:
                    val = sends["s"]
                    if r + 1 < rows:
                        next_pending.setdefault((r + 1, c), {})["n"] = val
                    else:
                        out_s.append((t, c, val))
                if "w" in sends:
                    val = sends["w"]
                    if c > 0:
                        next_pending.setdefault((r, c - 1), {})["e"] = val
                    else:
                        out_w.append((t, r, val))
                if "e" in sends:
                    val = sends["e"]
                    if c + 1 < cols:
                        next_pending.setdefault((r, c + 1), {})["w"] = val
                    else:
                        out_e.append((t, r, val))

        pending_in = next_pending

    final_regs: dict[str, list[list[int]]] = {}
    for name, idx in reg_index.items():
        final_regs[name] = [
            [tile_regs[r][c][idx] for c in range(cols)]
            for r in range(rows)
        ]

    return SimulationResult(
        rows=rows,
        cols=cols,
        ticks=mesh.ticks,
        reg_names=ct.stats.reg_names,
        final_regs=final_regs,
        out_n=out_n,
        out_s=out_s,
        out_w=out_w,
        out_e=out_e,
        emits=emits,
    )


# ---------------------------------------------------------------------------
# Strict Equality, Output Extractors & Study-01/02/03 Compatible Evaluator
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


def extract_result(
    res: SimulationResult,
    mode: str | Callable[[SimulationResult, MeshSpec], Any],
    mesh: MeshSpec,
) -> Any:
    """Project a `SimulationResult` into a JSON-comparable benchmark value."""
    if callable(mode):
        return mode(res, mesh)

    if mode == "out_e_values":
        return [v for (_, _, v) in res.out_e]
    if mode == "out_e_row1_values":
        return [v for (_, r, v) in res.out_e if r == 1]
    if mode == "out_e_timed":
        return [[t, r, v] for (t, r, v) in res.out_e]
    if mode == "out_s_timed":
        return [[t, c, v] for (t, c, v) in res.out_s]
    if mode == "out_s_by_col":
        return [
            [v for (_, c2, v) in res.out_s if c2 == c]
            for c in range(res.cols)
        ]
    if mode == "out_w_values":
        return [v for (_, _, v) in res.out_w]
    if mode == "emits_timed":
        return [[t, r, c, v] for (t, r, c, v) in res.emits]
    if mode == "emit_grid_once":
        counts = [[0] * res.cols for _ in range(res.rows)]
        grid: list[list[int | None]] = [[None] * res.cols for _ in range(res.rows)]
        for _, r, c, v in res.emits:
            counts[r][c] += 1
            grid[r][c] = v
        if all(counts[r][c] == 1 for r in range(res.rows) for c in range(res.cols)):
            return [[int(grid[r][c]) for c in range(res.cols)] for r in range(res.rows)]
        return {
            "error": "Each tile must call emit() exactly once",
            "counts": counts,
            "emits": [[t, r, c, v] for (t, r, c, v) in res.emits],
        }
    if mode == "corner_se_emit_once":
        target = (res.rows - 1, res.cols - 1)
        if len(res.emits) == 1 and (res.emits[0][1], res.emits[0][2]) == target:
            return res.emits[0][3]
        return {
            "error": f"Expected exactly 1 emit from SE corner {target}",
            "emits": [[t, r, c, v] for (t, r, c, v) in res.emits],
        }
    if mode == "goal_emit_once_or_empty":
        if mesh.init_vals is None:
            raise ValueError("goal_emit_once_or_empty requires mesh.init_vals")
        goals = [
            (r, c)
            for r in range(res.rows)
            for c in range(res.cols)
            if mesh.init_vals[r][c] == 3
        ]
        if len(goals) != 1:
            raise ValueError(f"Expected unique goal tile (init_val==3), found {goals}")
        goal_rc = goals[0]
        if not res.emits:
            return []
        if len(res.emits) == 1 and (res.emits[0][1], res.emits[0][2]) == goal_rc:
            return [res.emits[0][3]]
        return {
            "error": f"Expected 0 or 1 emit strictly from goal tile {goal_rc}",
            "emits": [[t, r, c, v] for (t, r, c, v) in res.emits],
        }
    if mode.startswith("final_reg:"):
        reg_name = mode.split(":", 1)[1]
        if reg_name not in res.final_regs:
            raise PotetoSystolicNameError(
                f"Expected register '{reg_name}' not found (declared: {list(res.reg_names)})"
            )
        return res.final_regs[reg_name]

    raise ValueError(f"Unknown output extraction mode: {mode!r}")


def evaluate_tests(
    source: str,
    tests: Sequence[tuple[MeshSpec, Any]],
    *,
    extractor: str | Callable[[SimulationResult, MeshSpec], Any] = "out_e_values",
    tile_name: str = "solve",
    max_regs: int | None = None,
    allow_emit: bool = True,
    max_tile_ticks: int = 500_000,
) -> dict[str, Any]:
    """Evaluate PotetoSystolic `source` against `(MeshSpec, expected)` test cases.

    Follows the Study 01/02/03 evaluation dict schema:
      `passed`, `num_passed`, `num_total`, `error_type`, `error_message`, `first_failure`.
    On output mismatch, `error_type` is always `"WrongAnswer"` (never `None`).
    """
    num_total = len(tests)
    try:
        compiled = compile_program(
            source,
            tile_name=tile_name,
            max_regs=max_regs,
            allow_emit=allow_emit,
        )
    except PotetoSystolicError as err:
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

    for idx, (mesh, expected) in enumerate(tests):
        try:
            sim_res = simulate_mesh(
                compiled,
                mesh,
                tile_name=tile_name,
                max_regs=max_regs,
                allow_emit=allow_emit,
                max_tile_ticks=max_tile_ticks,
            )
            actual = extract_result(sim_res, extractor, mesh)
        except PotetoSystolicError as err:
            if first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "mesh": {
                        "rows": mesh.rows,
                        "cols": mesh.cols,
                        "ticks": mesh.ticks,
                    },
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
                "mesh": {
                    "rows": mesh.rows,
                    "cols": mesh.cols,
                    "ticks": mesh.ticks,
                },
                "expected": copy.deepcopy(expected),
                "actual": actual,
                "error_type": "WrongAnswer",
                "error_message": (
                    f"Test {idx} ({mesh.rows}x{mesh.cols}, {mesh.ticks} ticks): "
                    f"expected {expected!r}, got {actual!r}"
                ),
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
    "PotetoSystolicError",
    "PotetoSystolicParseError",
    "PotetoSystolicStaticError",
    "PotetoSystolicNameError",
    "PotetoSystolicBudgetError",
    "PotetoSystolicRuntimeError",
    "PotetoSystolicConflictError",
    "PotetoSystolicZeroDivError",
    "PotetoSystolicStepLimitError",
    "KEYWORDS",
    "BUILTIN_SIGNALS",
    "BUILTIN_FUNCS",
    "Token",
    "Expr",
    "IntLit",
    "VarExpr",
    "UnaryExpr",
    "BinaryExpr",
    "BuiltinCallExpr",
    "Stmt",
    "LetStmt",
    "AssignStmt",
    "IfStmt",
    "SendStmt",
    "EmitStmt",
    "RegDecl",
    "TileDef",
    "Program",
    "TileStats",
    "CompiledTile",
    "CompiledProgram",
    "MeshSpec",
    "SimulationResult",
    "tokenize",
    "parse",
    "compile_program",
    "check_program",
    "simulate_mesh",
    "strict_equal",
    "extract_result",
    "evaluate_tests",
]
