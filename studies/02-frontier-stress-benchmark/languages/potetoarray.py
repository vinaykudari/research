"""PotetoArray: Loop-free, index-free, pure tacit/functional array language.

Built on NumPy (`int64`) internally for fast exact integer array computation.
NO `for` loops, NO `while` loops, NO `if` statements, NO mutable variables (pure
SSA bindings), NO scalar `arr[i]` indexing, NO infix operators, and NO user
helper functions or recursion.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PotetoArrayError(Exception):
    """Base exception for all PotetoArray errors."""


class PotetoArrayParseError(PotetoArrayError):
    """Lexing, syntax, or paradigm-violation error."""


class PotetoArrayNameError(PotetoArrayError):
    """Unknown variable, primitive, or missing entry function."""


class PotetoArrayRedeclareError(PotetoArrayError):
    """Attempt to rebind an existing SSA variable or duplicate parameter."""


class PotetoArrayRuntimeError(PotetoArrayError):
    """Base exception for runtime errors."""


class PotetoArrayTypeError(PotetoArrayRuntimeError):
    """Wrong argument count, rank mismatch, or invalid input type."""


class PotetoArrayShapeError(PotetoArrayRuntimeError):
    """Incompatible array shapes for broadcasting, concat, reshape, etc."""


class PotetoArrayBoundsError(PotetoArrayRuntimeError):
    """Out-of-bounds gather/scatter index, empty reduction, or negative size."""


class PotetoArrayZeroDivError(PotetoArrayRuntimeError):
    """Division or modulo by zero."""


class PotetoArrayLimitError(PotetoArrayRuntimeError):
    """Exceeded array element limit, rank limit, or operation budget."""


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MAX_OPS = 10_000
DEFAULT_MAX_ELEMENTS = 2_000_000
MAX_NDIM = 6

FORBIDDEN_KEYWORDS: frozenset[str] = frozenset(
    {
        "for",
        "while",
        "if",
        "elif",
        "else",
        "def",
        "lambda",
        "class",
        "import",
        "from",
        "try",
        "except",
        "finally",
        "with",
        "break",
        "continue",
        "pass",
        "yield",
        "async",
        "await",
        "match",
        "case",
        "in",
        "is",
        "global",
        "nonlocal",
        "del",
        "assert",
        "raise",
        "True",
        "False",
        "None",
    }
)

PRIMITIVE_ARITIES: dict[str, int] = {
    # Generators & Shape
    "iota": 1,
    "zeros": 1,
    "ones": 1,
    "full": 2,
    "len": 1,
    "shape": 1,
    "reshape": 2,
    "ravel": 1,
    "trans": 1,
    "rev": 1,
    "rot": 2,
    "take": 2,
    "drop": 2,
    "pad": 4,
    "concat": 2,
    "stack": 2,
    "hconcat": 2,
    # Elementwise (NumPy broadcasting, 0/1 booleans)
    "add": 2,
    "sub": 2,
    "mul": 2,
    "div": 2,
    "mod": 2,
    "neg": 1,
    "abs": 1,
    "min": 2,
    "max": 2,
    "eq": 2,
    "neq": 2,
    "lt": 2,
    "le": 2,
    "gt": 2,
    "ge": 2,
    "and": 2,
    "or": 2,
    "not": 1,
    "select": 3,
    # Reductions & Prefix Scans (along last axis)
    "fold_add": 1,
    "fold_mul": 1,
    "fold_min": 1,
    "fold_max": 1,
    "scan_add": 1,
    "scan_mul": 1,
    "scan_min": 1,
    "scan_max": 1,
    "seg_scan_add": 2,
    "seg_scan_max": 2,
    "seg_scan_min": 2,
    # Outer / Window / Indexing / Permutation / 2D Stencil
    "outer_add": 2,
    "outer_sub": 2,
    "outer_mul": 2,
    "outer_mod": 2,
    "outer_eq": 2,
    "outer_neq": 2,
    "outer_lt": 2,
    "outer_le": 2,
    "outer_gt": 2,
    "outer_ge": 2,
    "windows": 2,
    "where": 1,
    "compress": 2,
    "rep": 2,
    "gather": 2,
    "grade_asc": 1,
    "grade_desc": 1,
    "diff": 1,
    "unique": 1,
    "scatter_add": 3,
    "row_col_shift": 4,
}

BUILTINS: frozenset[str] = frozenset(PRIMITIVE_ARITIES.keys())


# ---------------------------------------------------------------------------
# AST & Token Definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Token:
    kind: str  # IDENT, INT, LPAREN, RPAREN, LBRACKET, RBRACKET, COMMA, COLON, EQ, MINUS, NEWLINE, EOF
    value: Any
    line: int
    col: int


@dataclass(frozen=True)
class IntLit:
    value: int
    line: int
    col: int


@dataclass(frozen=True)
class ListLit:
    elements: tuple[Any, ...]
    line: int
    col: int


@dataclass(frozen=True)
class VarRef:
    name: str
    line: int
    col: int


@dataclass(frozen=True)
class CallExpr:
    name: str
    args: tuple[Any, ...]
    line: int
    col: int


@dataclass(frozen=True)
class AssignStmt:
    target: str
    expr: Any
    line: int
    col: int


@dataclass(frozen=True)
class ReturnStmt:
    expr: Any
    line: int
    col: int


@dataclass(frozen=True)
class Program:
    func_name: str
    params: tuple[str, ...]
    bindings: tuple[AssignStmt, ...]
    return_stmt: ReturnStmt


# ---------------------------------------------------------------------------
# Strict Equality & Python <-> NumPy Conversion
# ---------------------------------------------------------------------------


def strict_equal(a: Any, b: Any) -> bool:
    """Strict structural equality where bool != int."""
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(strict_equal(x, y) for x, y in zip(a, b))
    return a == b


def _validate_nested_ints(val: Any) -> None:
    if type(val) is int:
        return
    if type(val) is bool:
        raise PotetoArrayTypeError(
            "Boolean inputs are not allowed in PotetoArray; use 0/1 integers"
        )
    if isinstance(val, (list, tuple)):
        if not val:
            return
        first_is_seq = isinstance(val[0], (list, tuple))
        for item in val:
            if isinstance(item, (list, tuple)) != first_is_seq:
                raise PotetoArrayShapeError("Ragged nested list input")
            _validate_nested_ints(item)
        if first_is_seq:
            first_len = len(val[0])
            for item in val[1:]:
                if len(item) != first_len:
                    raise PotetoArrayShapeError("Ragged nested list input")
        return
    raise PotetoArrayTypeError(
        f"Unsupported input type for PotetoArray: {type(val).__name__}"
    )


def _to_array(val: Any, max_elements: int = DEFAULT_MAX_ELEMENTS) -> np.ndarray:
    if isinstance(val, np.ndarray):
        arr = np.asarray(val, dtype=np.int64)
    else:
        _validate_nested_ints(val)
        try:
            arr = np.asarray(val, dtype=np.int64)
        except (ValueError, OverflowError) as exc:
            raise PotetoArrayShapeError(f"Invalid array input: {exc}") from exc
    if arr.ndim > MAX_NDIM:
        raise PotetoArrayLimitError(f"Array rank {arr.ndim} exceeds limit ({MAX_NDIM})")
    if arr.size > max_elements:
        raise PotetoArrayLimitError(
            f"Array size {arr.size} exceeds limit ({max_elements})"
        )
    return arr.copy()


def _to_python(arr: np.ndarray) -> Any:
    if arr.ndim == 0:
        return int(arr.item())
    return arr.tolist()


# ---------------------------------------------------------------------------
# Lexer
# ---------------------------------------------------------------------------

_SINGLE_CHAR = {
    "(": "LPAREN",
    ")": "RPAREN",
    "[": "LBRACKET",
    "]": "RBRACKET",
    ",": "COMMA",
    ":": "COLON",
    "=": "EQ",
    "-": "MINUS",
}

_FORBIDDEN_INFIX = set("+*/%<>!&|^~.@;{}\"'")


def tokenize(source: str) -> list[Token]:
    """Tokenize PotetoArray source with implicit line continuation inside () and []."""
    tokens: list[Token] = []
    n = len(source)
    i = 0
    line = 1
    col = 1
    nesting = 0

    while i < n:
        ch = source[i]

        if ch in " \t\r":
            i += 1
            col += 1
            continue

        if ch == "#":
            while i < n and source[i] != "\n":
                i += 1
            continue

        if ch == "\n":
            if nesting == 0 and tokens and tokens[-1].kind != "NEWLINE":
                tokens.append(Token("NEWLINE", "\n", line, col))
            i += 1
            line += 1
            col = 1
            continue

        start_line, start_col = line, col

        # Detect '==' specifically for clear error message
        if ch == "=" and i + 1 < n and source[i + 1] == "=":
            raise PotetoArrayParseError(
                f"Line {start_line}, col {start_col}: infix '==' is forbidden in PotetoArray; "
                "use eq(a, b)"
            )

        if ch in _SINGLE_CHAR:
            kind = _SINGLE_CHAR[ch]
            if kind in ("LPAREN", "LBRACKET"):
                nesting += 1
            elif kind in ("RPAREN", "RBRACKET"):
                nesting = max(0, nesting - 1)
            tokens.append(Token(kind, ch, start_line, start_col))
            i += 1
            col += 1
            continue

        if ch.isdigit():
            start = i
            while i < n and source[i].isdigit():
                i += 1
                col += 1
            if i < n and source[i] == ".":
                raise PotetoArrayParseError(
                    f"Line {start_line}, col {start_col}: floating-point literals are not supported in PotetoArray"
                )
            if i < n and (source[i].isalpha() or source[i] == "_"):
                raise PotetoArrayParseError(
                    f"Line {start_line}, col {start_col}: invalid numeric token"
                )
            tokens.append(Token("INT", int(source[start:i]), start_line, start_col))
            continue

        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
                col += 1
            word = source[start:i]
            tokens.append(Token("IDENT", word, start_line, start_col))
            continue

        if ch in _FORBIDDEN_INFIX:
            raise PotetoArrayParseError(
                f"Line {start_line}, col {start_col}: token {ch!r} is forbidden in PotetoArray; "
                "use prefix array combinators (add, sub, mul, div, mod, lt, eq, ...)"
            )

        raise PotetoArrayParseError(
            f"Line {start_line}, col {start_col}: unexpected character {ch!r}"
        )

    if tokens and tokens[-1].kind != "NEWLINE":
        tokens.append(Token("NEWLINE", "\n", line, col))
    tokens.append(Token("EOF", None, line, col))
    return tokens


# ---------------------------------------------------------------------------
# Parser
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
        self.pos += 1
        return tok

    def _expect(self, kind: str, msg: str | None = None) -> Token:
        tok = self._peek()
        if tok.kind != kind:
            detail = msg or f"expected {kind}, found {tok.value!r}"
            raise PotetoArrayParseError(f"Line {tok.line}, col {tok.col}: {detail}")
        return self._advance()

    def _skip_newlines(self) -> None:
        while self._peek().kind == "NEWLINE":
            self._advance()

    def parse_program(self) -> Program:
        self._skip_newlines()
        head = self._peek()
        if head.kind == "EOF":
            raise PotetoArrayParseError("Empty PotetoArray program")
        if head.kind == "IDENT" and head.value == "def":
            raise PotetoArrayParseError(
                f"Line {head.line}, col {head.col}: use 'fn solve(...):' instead of 'def'"
            )
        if head.kind != "IDENT" or head.value != "fn":
            raise PotetoArrayParseError(
                f"Line {head.line}, col {head.col}: program must start with 'fn <name>(...):', "
                f"found {head.value!r}"
            )
        self._advance()  # consume 'fn'

        fn_tok = self._expect("IDENT", "expected function name after 'fn'")
        func_name = fn_tok.value
        if func_name in FORBIDDEN_KEYWORDS or func_name in BUILTINS or func_name in ("fn", "return"):
            raise PotetoArrayParseError(
                f"Line {fn_tok.line}, col {fn_tok.col}: invalid function name '{func_name}'"
            )

        self._expect("LPAREN", "expected '(' after function name")
        params: list[str] = []
        param_set: set[str] = set()
        if self._peek().kind != "RPAREN":
            while True:
                ptok = self._expect("IDENT", "expected parameter name")
                pname = ptok.value
                if pname in FORBIDDEN_KEYWORDS or pname in ("fn", "return"):
                    raise PotetoArrayParseError(
                        f"Line {ptok.line}, col {ptok.col}: cannot use keyword '{pname}' as parameter"
                    )
                if pname in BUILTINS:
                    raise PotetoArrayParseError(
                        f"Line {ptok.line}, col {ptok.col}: parameter '{pname}' shadows builtin primitive"
                    )
                if pname in param_set:
                    raise PotetoArrayRedeclareError(
                        f"Line {ptok.line}, col {ptok.col}: duplicate parameter '{pname}'"
                    )
                params.append(pname)
                param_set.add(pname)
                if self._peek().kind == "COMMA":
                    self._advance()
                else:
                    break
        self._expect("RPAREN", "expected ')' after parameter list")
        self._expect("COLON", "expected ':' after function signature")
        self._expect("NEWLINE", "expected newline after ':'")
        self._skip_newlines()

        bindings: list[AssignStmt] = []
        return_stmt: ReturnStmt | None = None
        bound: set[str] = set(param_set)

        while self._peek().kind != "EOF":
            tok = self._peek()
            if tok.kind == "IDENT" and tok.value == "fn":
                raise PotetoArrayParseError(
                    f"Line {tok.line}, col {tok.col}: only a single 'fn' definition is allowed "
                    "(no helper functions or recursion in PotetoArray)"
                )
            if tok.kind == "IDENT" and tok.value in FORBIDDEN_KEYWORDS:
                raise PotetoArrayParseError(
                    f"Line {tok.line}, col {tok.col}: '{tok.value}' is forbidden in PotetoArray "
                    "(loop-free, branch-free SSA array language)"
                )
            if return_stmt is not None:
                raise PotetoArrayParseError(
                    f"Line {tok.line}, col {tok.col}: statements after 'return' are not allowed"
                )

            if tok.kind == "IDENT" and tok.value == "return":
                self._advance()
                expr = self._parse_expr(bound, func_name)
                self._expect("NEWLINE", "expected end of line after return expression")
                return_stmt = ReturnStmt(expr=expr, line=tok.line, col=tok.col)
            else:
                # Must be `name = expr`
                if tok.kind != "IDENT":
                    raise PotetoArrayParseError(
                        f"Line {tok.line}, col {tok.col}: expected SSA binding 'name = expr' "
                        f"or 'return expr', found {tok.value!r}"
                    )
                if self._peek(1).kind != "EQ":
                    if self._peek(1).kind == "LBRACKET":
                        raise PotetoArrayParseError(
                            f"Line {tok.line}, col {tok.col}: indexed assignment is forbidden in PotetoArray"
                        )
                    raise PotetoArrayParseError(
                        f"Line {tok.line}, col {tok.col}: expected '=' after '{tok.value}' "
                        "(only 'name = expr' and 'return expr' statements are allowed)"
                    )
                target_tok = self._advance()
                target = target_tok.value
                if target in BUILTINS:
                    raise PotetoArrayParseError(
                        f"Line {target_tok.line}, col {target_tok.col}: "
                        f"cannot shadow builtin primitive '{target}'"
                    )
                if target in bound:
                    raise PotetoArrayRedeclareError(
                        f"Line {target_tok.line}, col {target_tok.col}: "
                        f"cannot rebind immutable SSA variable '{target}'"
                    )
                self._advance()  # consume '='
                expr = self._parse_expr(bound, func_name)
                self._expect("NEWLINE", "expected end of line after binding expression")
                bindings.append(AssignStmt(target=target, expr=expr, line=target_tok.line, col=target_tok.col))
                bound.add(target)

            self._skip_newlines()

        if return_stmt is None:
            raise PotetoArrayParseError(
                f"Function '{func_name}' must end with a 'return <expr>' statement"
            )

        return Program(
            func_name=func_name,
            params=tuple(params),
            bindings=tuple(bindings),
            return_stmt=return_stmt,
        )

    def _parse_expr(self, bound: set[str], func_name: str) -> Any:
        tok = self._peek()

        # Negative integer literal
        if tok.kind == "MINUS":
            self._advance()
            nxt = self._peek()
            if nxt.kind != "INT":
                raise PotetoArrayParseError(
                    f"Line {tok.line}, col {tok.col}: unary '-' is only allowed on integer "
                    "literals; use neg(expr) for arrays/variables"
                )
            self._advance()
            node: Any = IntLit(-nxt.value, tok.line, tok.col)
        elif tok.kind == "INT":
            self._advance()
            node = IntLit(tok.value, tok.line, tok.col)
        elif tok.kind == "LBRACKET":
            self._advance()
            elems: list[Any] = []
            if self._peek().kind != "RBRACKET":
                while True:
                    elems.append(self._parse_expr(bound, func_name))
                    if self._peek().kind == "COMMA":
                        self._advance()
                        if self._peek().kind == "RBRACKET":
                            break
                    else:
                        break
            self._expect("RBRACKET", "expected ']' to close list literal")
            node = ListLit(tuple(elems), tok.line, tok.col)
        elif tok.kind == "LPAREN":
            self._advance()
            node = self._parse_expr(bound, func_name)
            self._expect("RPAREN", "expected ')'")
        elif tok.kind == "IDENT":
            name = tok.value
            if name in FORBIDDEN_KEYWORDS or name in ("fn", "return"):
                raise PotetoArrayParseError(
                    f"Line {tok.line}, col {tok.col}: '{name}' is forbidden in PotetoArray expressions"
                )
            self._advance()
            if self._peek().kind == "LPAREN":
                # Primitive combinator call
                if name == func_name:
                    raise PotetoArrayParseError(
                        f"Line {tok.line}, col {tok.col}: recursion ('{name}(...)') is forbidden in PotetoArray"
                    )
                if name not in PRIMITIVE_ARITIES:
                    raise PotetoArrayNameError(
                        f"Line {tok.line}, col {tok.col}: unknown array primitive '{name}'"
                    )
                self._advance()  # consume '('
                args: list[Any] = []
                if self._peek().kind != "RPAREN":
                    while True:
                        args.append(self._parse_expr(bound, func_name))
                        if self._peek().kind == "COMMA":
                            self._advance()
                            if self._peek().kind == "RPAREN":
                                break
                        else:
                            break
                self._expect("RPAREN", f"expected ')' after arguments to '{name}'")
                expected_arity = PRIMITIVE_ARITIES[name]
                if len(args) != expected_arity:
                    raise PotetoArrayTypeError(
                        f"Line {tok.line}, col {tok.col}: '{name}' expects {expected_arity} "
                        f"argument(s), got {len(args)}"
                    )
                node = CallExpr(name=name, args=tuple(args), line=tok.line, col=tok.col)
            else:
                if name not in bound:
                    if name in BUILTINS:
                        raise PotetoArrayParseError(
                            f"Line {tok.line}, col {tok.col}: primitive '{name}' must be called with '(...)'"
                        )
                    raise PotetoArrayNameError(
                        f"Line {tok.line}, col {tok.col}: undefined variable '{name}'"
                    )
                node = VarRef(name=name, line=tok.line, col=tok.col)
        else:
            raise PotetoArrayParseError(
                f"Line {tok.line}, col {tok.col}: unexpected token {tok.value!r} in expression"
            )

        # Explicitly reject subscripting `[i]` and binary `-`
        nxt = self._peek()
        if nxt.kind == "LBRACKET":
            raise PotetoArrayParseError(
                f"Line {nxt.line}, col {nxt.col}: subscripting '[...]' is forbidden in PotetoArray; "
                "use gather(), take(), drop(), or compress()"
            )
        if nxt.kind == "MINUS":
            raise PotetoArrayParseError(
                f"Line {nxt.line}, col {nxt.col}: infix '-' is forbidden in PotetoArray; use sub(a, b)"
            )
        return node


def parse(source: str) -> Program:
    """Parse and statically validate PotetoArray source code."""
    tokens = tokenize(source)
    return _Parser(tokens).parse_program()


# ---------------------------------------------------------------------------
# Array Primitives Runtime
# ---------------------------------------------------------------------------


def _scalar_int(arr: np.ndarray, op: str, arg_name: str = "argument") -> int:
    if arr.ndim != 0:
        raise PotetoArrayTypeError(
            f"'{op}' expects scalar {arg_name}, got shape {arr.shape}"
        )
    return int(arr.item())


def _parse_shape_arg(
    arr: np.ndarray, op: str, allow_neg_one: bool = False
) -> tuple[int, ...]:
    if arr.ndim == 0:
        dims = (int(arr.item()),)
    elif arr.ndim == 1:
        dims = tuple(int(x) for x in arr.tolist())
    else:
        raise PotetoArrayTypeError(
            f"'{op}' expects 1D shape list (or scalar), got shape {arr.shape}"
        )
    if len(dims) > MAX_NDIM:
        raise PotetoArrayLimitError(f"'{op}' shape rank {len(dims)} exceeds limit ({MAX_NDIM})")
    neg_ones = 0
    for d in dims:
        if d == -1 and allow_neg_one:
            neg_ones += 1
        elif d < 0:
            raise PotetoArrayBoundsError(f"'{op}' dimension must be non-negative, got {d}")
    if neg_ones > 1:
        raise PotetoArrayShapeError(f"'{op}' allows at most one -1 dimension in shape")
    return dims


def _check_shape_size(dims: tuple[int, ...], op: str, max_elements: int) -> None:
    if len(dims) > MAX_NDIM:
        raise PotetoArrayLimitError(f"'{op}' output rank {len(dims)} exceeds limit ({MAX_NDIM})")
    total = 1
    for d in dims:
        if d == 0:
            return
        total *= d
        if total > max_elements:
            raise PotetoArrayLimitError(
                f"'{op}' output size exceeds limit ({max_elements})"
            )


def _check_broadcast(
    arrays: Sequence[np.ndarray], op: str, max_elements: int
) -> tuple[int, ...]:
    try:
        out_shape = np.broadcast_shapes(*(a.shape for a in arrays))
    except ValueError as exc:
        shapes = ", ".join(str(a.shape) for a in arrays)
        raise PotetoArrayShapeError(
            f"'{op}' cannot broadcast shapes ({shapes})"
        ) from exc
    _check_shape_size(out_shape, op, max_elements)
    return out_shape


def _as_i64(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=np.int64)


def _seg_scan_1d(flags: np.ndarray, arr: np.ndarray, kind: str) -> np.ndarray:
    L = arr.shape[0]
    if L == 0:
        return arr.copy()
    reset = flags != 0
    reset = reset.copy()
    reset[0] = True
    starts = np.flatnonzero(reset)

    if kind == "add":
        cs = np.cumsum(arr, dtype=np.int64)
        prev = np.zeros(starts.shape[0], dtype=np.int64)
        if starts.shape[0] > 1:
            prev[1:] = cs[starts[1:] - 1]
        seg_ids = np.cumsum(reset, dtype=np.int64) - 1
        return cs - prev[seg_ids]

    out = np.empty(L, dtype=np.int64)
    ufunc = np.maximum if kind == "max" else np.minimum
    num_segs = starts.shape[0]
    for s_idx in range(num_segs):
        s = int(starts[s_idx])
        e = int(starts[s_idx + 1]) if s_idx + 1 < num_segs else L
        out[s:e] = ufunc.accumulate(arr[s:e])
    return out


def _seg_scan(flags: np.ndarray, arr: np.ndarray, kind: str, op: str) -> np.ndarray:
    if arr.ndim == 0 or flags.ndim == 0:
        raise PotetoArrayTypeError(f"'{op}' requires arrays of rank >= 1")
    if flags.shape != arr.shape:
        raise PotetoArrayShapeError(
            f"'{op}' requires matching shapes for flags {flags.shape} and values {arr.shape}"
        )
    if arr.ndim == 1:
        return _seg_scan_1d(flags, arr, kind)
    L = arr.shape[-1]
    f2 = flags.reshape(-1, L)
    a2 = arr.reshape(-1, L)
    out = np.empty_like(a2)
    for r in range(a2.shape[0]):
        out[r] = _seg_scan_1d(f2[r], a2[r], kind)
    return out.reshape(arr.shape)


class _Evaluator:
    def __init__(self, max_ops: int, max_elements: int) -> None:
        self.max_ops = max_ops
        self.max_elements = max_elements
        self.ops = 0

    def _tick(self) -> None:
        self.ops += 1
        if self.ops > self.max_ops:
            raise PotetoArrayLimitError(f"Operation limit ({self.max_ops}) exceeded")

    def eval_expr(self, node: Any, env: dict[str, np.ndarray]) -> np.ndarray:
        self._tick()
        if isinstance(node, IntLit):
            return np.asarray(node.value, dtype=np.int64)
        if isinstance(node, VarRef):
            return env[node.name]
        if isinstance(node, ListLit):
            if not node.elements:
                return np.empty((0,), dtype=np.int64)
            vals = [self.eval_expr(e, env) for e in node.elements]
            first_shape = vals[0].shape
            for v in vals[1:]:
                if v.shape != first_shape:
                    raise PotetoArrayShapeError(
                        f"Ragged list literal: elements have shapes {first_shape} and {v.shape}"
                    )
            out_shape = (len(vals),) + first_shape
            _check_shape_size(out_shape, "list literal", self.max_elements)
            return np.stack(vals, axis=0).astype(np.int64, copy=False)
        if isinstance(node, CallExpr):
            args = [self.eval_expr(a, env) for a in node.args]
            return self._exec_prim(node.name, args)
        raise PotetoArrayRuntimeError(f"Unknown AST node: {type(node).__name__}")

    def _exec_prim(self, op: str, args: list[np.ndarray]) -> np.ndarray:
        max_el = self.max_elements

        # --- Generators & Shape ---
        if op == "iota":
            n = _scalar_int(args[0], op, "n")
            if n < 0:
                raise PotetoArrayBoundsError(f"'iota' requires n >= 0, got {n}")
            if n > max_el:
                raise PotetoArrayLimitError(f"'iota({n})' exceeds element limit ({max_el})")
            return np.arange(n, dtype=np.int64)

        if op == "zeros":
            dims = _parse_shape_arg(args[0], op)
            _check_shape_size(dims, op, max_el)
            return np.zeros(dims, dtype=np.int64)

        if op == "ones":
            dims = _parse_shape_arg(args[0], op)
            _check_shape_size(dims, op, max_el)
            return np.ones(dims, dtype=np.int64)

        if op == "full":
            dims = _parse_shape_arg(args[0], op)
            val = _scalar_int(args[1], op, "val")
            _check_shape_size(dims, op, max_el)
            return np.full(dims, val, dtype=np.int64)

        if op == "len":
            a = args[0]
            if a.ndim == 0:
                raise PotetoArrayTypeError("'len' cannot be called on a 0-D scalar")
            return _as_i64(a.shape[0])

        if op == "shape":
            return np.asarray(args[0].shape, dtype=np.int64)

        if op == "reshape":
            a = args[0]
            dims = _parse_shape_arg(args[1], op, allow_neg_one=True)
            try:
                out = a.reshape(dims).copy()
            except ValueError as exc:
                raise PotetoArrayShapeError(
                    f"'reshape' cannot reshape array of size {a.size} into {dims}"
                ) from exc
            if out.ndim > MAX_NDIM:
                raise PotetoArrayLimitError(f"'reshape' rank {out.ndim} exceeds limit ({MAX_NDIM})")
            return out

        if op == "ravel":
            return args[0].ravel().copy()

        if op == "trans":
            a = args[0]
            if a.ndim < 2:
                raise PotetoArrayTypeError(
                    f"'trans' requires rank >= 2 array, got shape {a.shape}"
                )
            return np.transpose(a).copy()

        if op == "rev":
            a = args[0]
            if a.ndim == 0:
                raise PotetoArrayTypeError("'rev' requires rank >= 1 array")
            return a[..., ::-1].copy()

        if op == "rot":
            a = args[0]
            if a.ndim == 0:
                raise PotetoArrayTypeError("'rot' requires rank >= 1 array")
            k = _scalar_int(args[1], op, "k")
            if a.shape[-1] == 0:
                return a.copy()
            return np.roll(a, k, axis=-1).copy()

        if op == "take":
            a = args[0]
            if a.ndim == 0:
                raise PotetoArrayTypeError("'take' requires rank >= 1 array")
            k = _scalar_int(args[1], op, "k")
            L = a.shape[-1]
            if k == 0:
                return a[..., :0].copy()
            if k > 0:
                return a[..., :k].copy()
            start = max(0, L + k)
            return a[..., start:].copy()

        if op == "drop":
            a = args[0]
            if a.ndim == 0:
                raise PotetoArrayTypeError("'drop' requires rank >= 1 array")
            k = _scalar_int(args[1], op, "k")
            L = a.shape[-1]
            if k == 0:
                return a.copy()
            if k > 0:
                return a[..., k:].copy()
            end = max(0, L + k)
            return a[..., :end].copy()

        if op == "pad":
            a = args[0]
            if a.ndim == 0:
                raise PotetoArrayTypeError("'pad' requires rank >= 1 array")
            left = _scalar_int(args[1], op, "left")
            right = _scalar_int(args[2], op, "right")
            val = _scalar_int(args[3], op, "val")
            if left < 0 or right < 0:
                raise PotetoArrayBoundsError(
                    f"'pad' widths must be non-negative, got left={left}, right={right}"
                )
            out_shape = a.shape[:-1] + (a.shape[-1] + left + right,)
            _check_shape_size(out_shape, op, max_el)
            pad_width = [(0, 0)] * (a.ndim - 1) + [(left, right)]
            return np.pad(a, pad_width, mode="constant", constant_values=val)

        if op == "concat":
            a, b = args
            if a.ndim == 0 or b.ndim == 0:
                raise PotetoArrayTypeError("'concat' requires rank >= 1 arrays")
            if a.ndim != b.ndim or a.shape[1:] != b.shape[1:]:
                raise PotetoArrayShapeError(
                    f"'concat' incompatible shapes {a.shape} and {b.shape}"
                )
            out_shape = (a.shape[0] + b.shape[0],) + a.shape[1:]
            _check_shape_size(out_shape, op, max_el)
            return np.concatenate([a, b], axis=0)

        if op == "stack":
            a, b = args
            if a.shape != b.shape:
                raise PotetoArrayShapeError(
                    f"'stack' requires identical shapes, got {a.shape} and {b.shape}"
                )
            out_shape = (2,) + a.shape
            _check_shape_size(out_shape, op, max_el)
            return np.stack([a, b], axis=0)

        if op == "hconcat":
            a, b = args
            if a.ndim == 0 or b.ndim == 0:
                raise PotetoArrayTypeError("'hconcat' requires rank >= 1 arrays")
            if a.ndim != b.ndim or a.shape[:-1] != b.shape[:-1]:
                raise PotetoArrayShapeError(
                    f"'hconcat' incompatible shapes {a.shape} and {b.shape}"
                )
            out_shape = a.shape[:-1] + (a.shape[-1] + b.shape[-1],)
            _check_shape_size(out_shape, op, max_el)
            return np.concatenate([a, b], axis=-1)

        # --- Elementwise ---
        if op == "neg":
            return _as_i64(-args[0])
        if op == "abs":
            return _as_i64(np.abs(args[0]))
        if op == "not":
            return _as_i64(args[0] == 0)

        if op in (
            "add",
            "sub",
            "mul",
            "div",
            "mod",
            "min",
            "max",
            "eq",
            "neq",
            "lt",
            "le",
            "gt",
            "ge",
            "and",
            "or",
        ):
            a, b = args
            out_shape = _check_broadcast((a, b), op, max_el)
            if op in ("div", "mod"):
                b_bc = np.broadcast_to(b, out_shape)
                if b_bc.size > 0 and np.any(b_bc == 0):
                    raise PotetoArrayZeroDivError(f"'{op}' division or modulo by zero")
                if op == "div":
                    return _as_i64(np.floor_divide(a, b))
                return _as_i64(np.remainder(a, b))
            if op == "add":
                return _as_i64(np.add(a, b))
            if op == "sub":
                return _as_i64(np.subtract(a, b))
            if op == "mul":
                return _as_i64(np.multiply(a, b))
            if op == "min":
                return _as_i64(np.minimum(a, b))
            if op == "max":
                return _as_i64(np.maximum(a, b))
            if op == "eq":
                return _as_i64(np.equal(a, b))
            if op == "neq":
                return _as_i64(np.not_equal(a, b))
            if op == "lt":
                return _as_i64(np.less(a, b))
            if op == "le":
                return _as_i64(np.less_equal(a, b))
            if op == "gt":
                return _as_i64(np.greater(a, b))
            if op == "ge":
                return _as_i64(np.greater_equal(a, b))
            if op == "and":
                return _as_i64((a != 0) & (b != 0))
            return _as_i64((a != 0) | (b != 0))

        if op == "select":
            cond, t, f = args
            _check_broadcast((cond, t, f), op, max_el)
            return _as_i64(np.where(cond != 0, t, f))

        # --- Reductions & Scans (along last axis) ---
        if op in (
            "fold_add",
            "fold_mul",
            "fold_min",
            "fold_max",
            "scan_add",
            "scan_mul",
            "scan_min",
            "scan_max",
        ):
            a = args[0]
            if a.ndim == 0:
                raise PotetoArrayTypeError(f"'{op}' requires rank >= 1 array")
            if op == "fold_add":
                return _as_i64(np.sum(a, axis=-1, dtype=np.int64))
            if op == "fold_mul":
                return _as_i64(np.prod(a, axis=-1, dtype=np.int64))
            if op == "fold_min":
                if a.shape[-1] == 0:
                    raise PotetoArrayBoundsError("'fold_min' on empty last axis")
                return _as_i64(np.min(a, axis=-1))
            if op == "fold_max":
                if a.shape[-1] == 0:
                    raise PotetoArrayBoundsError("'fold_max' on empty last axis")
                return _as_i64(np.max(a, axis=-1))
            if op == "scan_add":
                return _as_i64(np.cumsum(a, axis=-1, dtype=np.int64))
            if op == "scan_mul":
                return _as_i64(np.cumprod(a, axis=-1, dtype=np.int64))
            if op == "scan_min":
                if a.shape[-1] == 0:
                    return a.copy()
                return _as_i64(np.minimum.accumulate(a, axis=-1))
            if a.shape[-1] == 0:
                return a.copy()
            return _as_i64(np.maximum.accumulate(a, axis=-1))

        if op == "seg_scan_add":
            return _seg_scan(args[0], args[1], "add", op)
        if op == "seg_scan_max":
            return _seg_scan(args[0], args[1], "max", op)
        if op == "seg_scan_min":
            return _seg_scan(args[0], args[1], "min", op)

        # --- Outer Products ---
        if op.startswith("outer_"):
            a, b = args
            if a.ndim != 1 or b.ndim != 1:
                raise PotetoArrayTypeError(
                    f"'{op}' requires two 1D arrays, got shapes {a.shape} and {b.shape}"
                )
            _check_shape_size((a.shape[0], b.shape[0]), op, max_el)
            aa = a[:, None]
            bb = b[None, :]
            if op == "outer_add":
                return _as_i64(aa + bb)
            if op == "outer_sub":
                return _as_i64(aa - bb)
            if op == "outer_mul":
                return _as_i64(aa * bb)
            if op == "outer_mod":
                if a.shape[0] > 0 and b.shape[0] > 0 and np.any(b == 0):
                    raise PotetoArrayZeroDivError("'outer_mod' modulo by zero")
                return _as_i64(np.remainder(aa, bb))
            if op == "outer_eq":
                return _as_i64(aa == bb)
            if op == "outer_neq":
                return _as_i64(aa != bb)
            if op == "outer_lt":
                return _as_i64(aa < bb)
            if op == "outer_le":
                return _as_i64(aa <= bb)
            if op == "outer_gt":
                return _as_i64(aa > bb)
            if op == "outer_ge":
                return _as_i64(aa >= bb)

        # --- Window / Indexing / Permutation / Grid ---
        if op == "windows":
            a = args[0]
            if a.ndim != 1:
                raise PotetoArrayTypeError(f"'windows' requires 1D array, got shape {a.shape}")
            k = _scalar_int(args[1], op, "k")
            if k <= 0:
                raise PotetoArrayBoundsError(f"'windows' requires k >= 1, got {k}")
            n = a.shape[0]
            if n < k:
                return np.empty((0, k), dtype=np.int64)
            _check_shape_size((n - k + 1, k), op, max_el)
            return np.lib.stride_tricks.sliding_window_view(a, k).copy()

        if op == "where":
            mask = args[0]
            if mask.ndim != 1:
                raise PotetoArrayTypeError(f"'where' requires 1D mask, got shape {mask.shape}")
            return np.flatnonzero(mask != 0).astype(np.int64)

        if op == "compress":
            mask, a = args
            if mask.ndim != 1:
                raise PotetoArrayTypeError(f"'compress' requires 1D mask, got shape {mask.shape}")
            if a.ndim == 0:
                raise PotetoArrayTypeError("'compress' requires rank >= 1 array")
            if mask.shape[0] != a.shape[0]:
                raise PotetoArrayShapeError(
                    f"'compress' mask length {mask.shape[0]} != axis-0 length {a.shape[0]}"
                )
            return a[mask != 0].copy()

        if op == "rep":
            a, counts = args
            if a.ndim != 1:
                raise PotetoArrayTypeError(f"'rep' requires 1D array, got shape {a.shape}")
            if counts.ndim == 0:
                c = int(counts.item())
                if c < 0:
                    raise PotetoArrayBoundsError(f"'rep' count must be >= 0, got {c}")
                _check_shape_size((a.shape[0] * c,), op, max_el)
                return np.repeat(a, c).astype(np.int64, copy=False)
            if counts.ndim != 1 or counts.shape[0] != a.shape[0]:
                raise PotetoArrayShapeError(
                    f"'rep' counts shape {counts.shape} incompatible with array shape {a.shape}"
                )
            if counts.size > 0 and np.any(counts < 0):
                raise PotetoArrayBoundsError("'rep' counts must all be >= 0")
            total = int(np.sum(counts, dtype=np.int64))
            if total > max_el:
                raise PotetoArrayLimitError(f"'rep' output length {total} exceeds limit ({max_el})")
            return np.repeat(a, counts).astype(np.int64, copy=False)

        if op == "gather":
            a, idx = args
            if a.ndim == 0:
                raise PotetoArrayTypeError("'gather' requires rank >= 1 source array")
            out_shape = idx.shape + a.shape[1:]
            _check_shape_size(out_shape, op, max_el)
            if idx.size == 0:
                return np.empty(out_shape, dtype=np.int64)
            n = a.shape[0]
            if np.any(idx < 0) or np.any(idx >= n):
                raise PotetoArrayBoundsError(
                    f"'gather' index out of bounds for axis-0 length {n}"
                )
            return _as_i64(a[idx]).copy()

        if op == "grade_asc":
            a = args[0]
            if a.ndim != 1:
                raise PotetoArrayTypeError(f"'grade_asc' requires 1D array, got shape {a.shape}")
            return np.argsort(a, kind="stable").astype(np.int64)

        if op == "grade_desc":
            a = args[0]
            if a.ndim != 1:
                raise PotetoArrayTypeError(f"'grade_desc' requires 1D array, got shape {a.shape}")
            if a.size == 0:
                return np.empty((0,), dtype=np.int64)
            if int(a.min()) > np.iinfo(np.int64).min:
                return np.argsort(-a, kind="stable").astype(np.int64)
            order = sorted(range(a.shape[0]), key=lambda i: (-int(a[i]), i))
            return np.asarray(order, dtype=np.int64)

        if op == "diff":
            a = args[0]
            if a.ndim == 0:
                raise PotetoArrayTypeError("'diff' requires rank >= 1 array")
            if a.shape[-1] <= 1:
                return np.empty(a.shape[:-1] + (0,), dtype=np.int64)
            return np.diff(a, axis=-1).astype(np.int64, copy=False)

        if op == "unique":
            a = args[0]
            if a.ndim != 1:
                raise PotetoArrayTypeError(f"'unique' requires 1D array, got shape {a.shape}")
            return np.unique(a).astype(np.int64, copy=False)

        if op == "scatter_add":
            n = _scalar_int(args[0], op, "n")
            if n < 0:
                raise PotetoArrayBoundsError(f"'scatter_add' requires n >= 0, got {n}")
            if n > max_el:
                raise PotetoArrayLimitError(
                    f"'scatter_add' output length {n} exceeds limit ({max_el})"
                )
            idx, vals = args[1], args[2]
            if idx.ndim != 1:
                raise PotetoArrayTypeError(
                    f"'scatter_add' requires 1D idx, got shape {idx.shape}"
                )
            if vals.ndim == 0:
                vals_arr = np.full(idx.shape, int(vals.item()), dtype=np.int64)
            elif vals.ndim == 1 and vals.shape[0] == idx.shape[0]:
                vals_arr = vals
            else:
                raise PotetoArrayShapeError(
                    f"'scatter_add' vals shape {vals.shape} incompatible with idx shape {idx.shape}"
                )
            if idx.size > 0 and (np.any(idx < 0) or np.any(idx >= n)):
                raise PotetoArrayBoundsError(
                    f"'scatter_add' index out of bounds for output length {n}"
                )
            out = np.zeros(n, dtype=np.int64)
            if idx.size > 0:
                np.add.at(out, idx, vals_arr)
            return out

        if op == "row_col_shift":
            mat = args[0]
            if mat.ndim != 2:
                raise PotetoArrayTypeError(
                    f"'row_col_shift' requires 2D matrix, got shape {mat.shape}"
                )
            dr = _scalar_int(args[1], op, "dr")
            dc = _scalar_int(args[2], op, "dc")
            fill = _scalar_int(args[3], op, "fill")
            R, C = mat.shape
            out = np.full((R, C), fill, dtype=np.int64)
            if abs(dr) < R and abs(dc) < C:
                src_r0 = max(0, -dr)
                src_r1 = min(R, R - dr)
                dst_r0 = max(0, dr)
                dst_r1 = min(R, R + dr)
                src_c0 = max(0, -dc)
                src_c1 = min(C, C - dc)
                dst_c0 = max(0, dc)
                dst_c1 = min(C, C + dc)
                out[dst_r0:dst_r1, dst_c0:dst_c1] = mat[src_r0:src_r1, src_c0:src_c1]
            return out

        raise PotetoArrayNameError(f"Unknown primitive '{op}'")


def _run_program(
    program: Program,
    func_name: str,
    args: Sequence[Any],
    max_ops: int = DEFAULT_MAX_OPS,
    max_elements: int = DEFAULT_MAX_ELEMENTS,
) -> Any:
    if program.func_name != func_name:
        raise PotetoArrayNameError(
            f"Entry function '{func_name}' not found (program defines '{program.func_name}')"
        )
    if len(args) != len(program.params):
        raise PotetoArrayTypeError(
            f"Function '{func_name}' expects {len(program.params)} argument(s), got {len(args)}"
        )

    env: dict[str, np.ndarray] = {}
    for pname, raw_arg in zip(program.params, args):
        env[pname] = _to_array(copy.deepcopy(raw_arg), max_elements=max_elements)

    evaluator = _Evaluator(max_ops=max_ops, max_elements=max_elements)
    for stmt in program.bindings:
        env[stmt.target] = evaluator.eval_expr(stmt.expr, env)
    result = evaluator.eval_expr(program.return_stmt.expr, env)
    return _to_python(result)


def run_function(
    source: str,
    func_name: str,
    args: Sequence[Any],
    max_ops: int = DEFAULT_MAX_OPS,
    max_elements: int = DEFAULT_MAX_ELEMENTS,
) -> Any:
    """Parse PotetoArray `source` and execute `func_name` with deep-copied `args`."""
    program = parse(source)
    return _run_program(
        program=program,
        func_name=func_name,
        args=args,
        max_ops=max_ops,
        max_elements=max_elements,
    )


def evaluate_tests(
    source: str,
    tests: Sequence[tuple[Sequence[Any], Any]],
    func_name: str = "solve",
    max_ops: int = DEFAULT_MAX_OPS,
    max_elements: int = DEFAULT_MAX_ELEMENTS,
) -> dict[str, Any]:
    """Evaluate PotetoArray `source` against a sequence of `(args_tuple, expected)` tests."""
    num_total = len(tests)
    try:
        program = parse(source)
    except PotetoArrayError as err:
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

    for idx, (raw_args, expected) in enumerate(tests):
        args_snapshot = copy.deepcopy(list(raw_args))
        try:
            actual = _run_program(
                program=program,
                func_name=func_name,
                args=raw_args,
                max_ops=max_ops,
                max_elements=max_elements,
            )
        except PotetoArrayError as err:
            if first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "args": args_snapshot,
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
                "args": args_snapshot,
                "expected": copy.deepcopy(expected),
                "actual": actual,
                "error_type": None,
                "error_message": None,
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
    "BUILTINS",
    "PRIMITIVE_ARITIES",
    "PotetoArrayError",
    "PotetoArrayParseError",
    "PotetoArrayNameError",
    "PotetoArrayRedeclareError",
    "PotetoArrayRuntimeError",
    "PotetoArrayTypeError",
    "PotetoArrayShapeError",
    "PotetoArrayBoundsError",
    "PotetoArrayZeroDivError",
    "PotetoArrayLimitError",
    "Token",
    "IntLit",
    "ListLit",
    "VarRef",
    "CallExpr",
    "AssignStmt",
    "ReturnStmt",
    "Program",
    "tokenize",
    "parse",
    "run_function",
    "evaluate_tests",
    "strict_equal",
]
