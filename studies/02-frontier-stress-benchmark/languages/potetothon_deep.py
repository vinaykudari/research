"""PotetoThon-Deep interpreter: a non-local runtime Anti-Python language.

Enforces 5 crisp, orthogonal, non-local runtime rules:
  - D1: Zero arithmetic operator precedence, strict right-to-left associativity:
        Level 1 (lowest): `or`, `and` (equal precedence, strictly right-to-left, short-circuiting)
        Level 2: `not` (unary prefix)
        Level 3: comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`, `in`, `not in`, `is`, `is not`)
                 right-to-left, non-chained
        Level 4: arithmetic (`+`, `-`, `*`, `/`, `%`) ALL equal precedence, strictly right-to-left
                 (`/` is integer floor division, `%` is modulo)
        Level 5: unary `-` / `+` on atom/postfix (`-3 + 5 == 2`, `-(3 + 5) == -8`)
        Parentheses `( ... )` override grouping normally.
  - D2: Dynamic scoping (no lexical closures):
        Variable lookups walk the active dynamic call stack from current frame upward to global.
        `x = expr` mutates the nearest existing binding of `x` on the dynamic stack in place,
        or creates `x` in the current frame if `x` does not exist anywhere on the stack.
        `local x = expr` ALWAYS creates/updates `x` strictly in the current frame.
        Function parameters are always fresh bindings in the callee's frame.
        `for x in seq:` assigns `x` via D2 dynamic assignment (`for local x in seq:` binds locally).
  - D3: Call-by-Name (lazy thunk re-evaluation of user function arguments):
        Arguments to user-defined `def` functions are NOT evaluated at the call site; each
        parameter is bound to an unevaluated thunk `(expr_ast, caller_frame)` pointing to the
        caller's live dynamic call-stack chain. Every read of parameter `p` re-evaluates its
        thunk in the caller's live frame. Assigning `p = val` replaces the parameter binding
        with an eager value. Built-ins and methods evaluate arguments eagerly left-to-right.
  - D4: Pure value-copy collections & 1-based indexing:
        Lists and dicts are deep-copied on variable read, assignment, parameter pass/materialization,
        and return. `.append(v)` and `.pop()` operate at the BACK in-place on the target variable's
        own binding. Lists/strings/tuples are 1-based indexed (0 and negative raise PTDIndexError);
        slicing `s[a:b]` is 1-based inclusive on both ends; `range(n)` is 1..n, `range(a, b)` is a..b.
  - D5: Inverted `if`/`elif`/`while` & reverse `for`:
        `if`/`elif` execute when condition is FALSY; `else` when all prior conditions were TRUTHY.
        `while` repeats WHILE condition is FALSY (stops when truthy).
        `for x in seq:` iterates from LAST element to FIRST element (`reversed(seq)` for front-to-back).

Public API:
  - parse(source: str) -> Program
  - run_function(source: str, func_name: str, args: Sequence[Any],
                 max_steps: int = 200_000, max_depth: int = 200) -> Any
  - run_function_with_stats(source: str, func_name: str, args: Sequence[Any],
                            max_steps: int = 200_000, max_depth: int = 200) -> tuple[Any, int]
  - evaluate_tests(source: str, tests: Sequence[tuple[tuple[Any, ...], Any]],
                   func_name: str = "solve", max_steps: int = 200_000,
                   max_depth: int = 200) -> dict[str, Any]
"""

from __future__ import annotations

import copy
import math
import sys
from dataclasses import dataclass
from typing import Any, Callable, Sequence


# =============================================================================
# Exceptions
# =============================================================================


class PotetoThonDeepError(Exception):
    """Base exception for all PotetoThon-Deep parse and runtime errors."""


class PTDParseError(PotetoThonDeepError):
    """Lexing or parsing error with source location and optional diagnostic tag."""

    def __init__(
        self,
        message: str,
        line: int | None = None,
        col: int | None = None,
        tag: str | None = None,
    ) -> None:
        self.message = message
        self.line = line
        self.col = col
        self.tag = tag
        parts: list[str] = []
        if line is not None:
            loc = f"line {line}, col {col}" if col is not None else f"line {line}"
            parts.append(f"[{loc}]")
        if tag:
            parts.append(f"[{tag}]")
        parts.append(message)
        super().__init__(" ".join(parts))


class PTDRuntimeError(PotetoThonDeepError):
    """Base class for PotetoThon-Deep runtime errors."""


class PTDIndexError(PTDRuntimeError):
    """Sequence index or slice out of bounds (including 0/negative under Rule D4)."""


class PTDKeyError(PTDRuntimeError):
    """Missing dictionary key."""


class PTDNameError(PTDRuntimeError):
    """Undefined variable or function name."""


class PTDTypeError(PTDRuntimeError):
    """Invalid operand type, argument count/type, or unsupported operation."""


class PTDZeroDivError(PTDRuntimeError):
    """Division or modulo by zero."""


class PTDValueError(PTDRuntimeError):
    """Operation received an argument of the right type but inappropriate value."""


class PTDStepLimitError(PTDRuntimeError):
    """Execution exceeded the configured step budget."""


class PTDRecursionError(PTDRuntimeError):
    """Call/thunk stack exceeded the configured maximum recursion depth."""


# =============================================================================
# Value Helpers & Strict Bool-Aware Equality
# =============================================================================


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _copy_val(val: Any) -> Any:
    """Deep-copy mutable collections (lists, dicts, and tuples containing them) per Rule D4."""
    if isinstance(val, list):
        return [_copy_val(x) for x in val]
    if isinstance(val, dict):
        return {_copy_val(k): _copy_val(v) for k, v in val.items()}
    if isinstance(val, tuple):
        return tuple(_copy_val(x) for x in val)
    return val


def strict_equal(a: Any, b: Any) -> bool:
    """Strict bool-aware structural equality (True != 1, False != 0, list != tuple)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if a is None or b is None:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        if math.isnan(a) or math.isnan(b):
            return False
        if math.isinf(a) or math.isinf(b):
            return a == b
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        if len(a) != len(b):
            return False
        b_items = list(b.items())
        used = [False] * len(b_items)
        for ak, av in a.items():
            matched = False
            for idx, (bk, bv) in enumerate(b_items):
                if not used[idx] and strict_equal(ak, bk):
                    if not strict_equal(av, bv):
                        return False
                    used[idx] = True
                    matched = True
                    break
            if not matched:
                return False
        return True
    return bool(a == b)


def _check_hashable(key: Any) -> None:
    if isinstance(key, (list, dict)):
        raise PTDTypeError(f"Unhashable type: '{type(key).__name__}'")
    if isinstance(key, tuple):
        for item in key:
            _check_hashable(item)
    try:
        hash(key)
    except TypeError as exc:
        raise PTDTypeError(f"Unhashable type: '{type(key).__name__}'") from exc


# =============================================================================
# Lexer (Indentation-Aware)
# =============================================================================

KEYWORDS: dict[str, str] = {
    "def": "DEF",
    "local": "LOCAL",
    "if": "IF",
    "elif": "ELIF",
    "else": "ELSE",
    "while": "WHILE",
    "for": "FOR",
    "in": "IN",
    "return": "RETURN",
    "break": "BREAK",
    "continue": "CONTINUE",
    "pass": "PASS",
    "and": "AND",
    "or": "OR",
    "not": "NOT",
    "is": "IS",
    "True": "TRUE",
    "False": "FALSE",
    "None": "NONE",
}

UNSUPPORTED_KEYWORDS: set[str] = {
    "import",
    "from",
    "as",
    "class",
    "lambda",
    "try",
    "except",
    "finally",
    "raise",
    "with",
    "yield",
    "global",
    "nonlocal",
    "del",
    "assert",
    "async",
    "await",
}

COMPOUND_ASSIGN_TOKENS: dict[str, str] = {
    "PLUS_EQ": "+",
    "MINUS_EQ": "-",
    "STAR_EQ": "*",
    "SLASH_EQ": "/",
    "PERCENT_EQ": "%",
}

_TWO_CHAR_OPS: dict[str, str] = {
    "==": "EQEQ",
    "!=": "NEQ",
    "<=": "LE",
    ">=": "GE",
    "+=": "PLUS_EQ",
    "-=": "MINUS_EQ",
    "*=": "STAR_EQ",
    "/=": "SLASH_EQ",
    "%=": "PERCENT_EQ",
    "->": "ARROW",
}

_ONE_CHAR_OPS: dict[str, str] = {
    "+": "PLUS",
    "-": "MINUS",
    "*": "STAR",
    "/": "SLASH",
    "%": "PERCENT",
    "=": "EQ",
    "<": "LT",
    ">": "GT",
    "(": "LPAREN",
    ")": "RPAREN",
    "[": "LBRACKET",
    "]": "RBRACKET",
    "{": "LBRACE",
    "}": "RBRACE",
    ",": "COMMA",
    ":": "COLON",
    ".": "DOT",
    ";": "SEMI",
}


@dataclass(frozen=True)
class Token:
    kind: str
    value: Any
    line: int
    col: int


def tokenize(source: str) -> list[Token]:
    """Lex PotetoThon-Deep source into tokens including INDENT, DEDENT, NEWLINE, and EOF."""
    src = source.replace("\r\n", "\n").replace("\r", "\n")
    n = len(src)
    pos = 0
    line = 1
    col = 1

    tokens: list[Token] = []
    indent_stack: list[int] = [0]
    indent_char: str | None = None
    bracket_depth = 0
    at_line_start = True

    def advance(count: int = 1) -> None:
        nonlocal pos, line, col
        for _ in range(count):
            if pos < n and src[pos] == "\n":
                line += 1
                col = 1
            else:
                col += 1
            pos += 1

    def read_string(quote: str, raw: bool, start_line: int, start_col: int) -> str:
        triple = src[pos : pos + 3] == quote * 3
        advance(3 if triple else 1)
        chars: list[str] = []
        while pos < n:
            if triple and src[pos : pos + 3] == quote * 3:
                advance(3)
                return "".join(chars)
            if not triple and src[pos] == quote:
                advance(1)
                return "".join(chars)
            ch = src[pos]
            if not triple and ch == "\n":
                raise PTDParseError(
                    "Unterminated string literal",
                    line=start_line,
                    col=start_col,
                    tag="LEX_ERROR",
                )
            if ch == "\\":
                if raw:
                    if pos + 1 < n and src[pos + 1] in (quote, "\\"):
                        chars.append("\\")
                        chars.append(src[pos + 1])
                        advance(2)
                        continue
                    chars.append("\\")
                    advance(1)
                    continue
                advance(1)
                if pos >= n:
                    raise PTDParseError(
                        "Unterminated string escape",
                        line=start_line,
                        col=start_col,
                        tag="LEX_ERROR",
                    )
                esc = src[pos]
                advance(1)
                esc_map = {
                    "n": "\n",
                    "t": "\t",
                    "r": "\r",
                    "\\": "\\",
                    "'": "'",
                    '"': '"',
                    "0": "\0",
                }
                if esc in esc_map:
                    chars.append(esc_map[esc])
                elif esc == "\n":
                    pass
                else:
                    chars.append("\\")
                    chars.append(esc)
            else:
                chars.append(ch)
                advance(1)

        raise PTDParseError(
            "Unterminated string literal",
            line=start_line,
            col=start_col,
            tag="LEX_ERROR",
        )

    while pos < n:
        if at_line_start and bracket_depth == 0:
            ws_line = line
            has_space = False
            has_tab = False
            indent = 0
            while pos < n and src[pos] in (" ", "\t"):
                if src[pos] == " ":
                    has_space = True
                    indent += 1
                else:
                    has_tab = True
                    indent += 4
                advance(1)

            if pos >= n:
                break
            if src[pos] == "\n":
                advance(1)
                continue
            if src[pos] == "#":
                while pos < n and src[pos] != "\n":
                    advance(1)
                if pos < n and src[pos] == "\n":
                    advance(1)
                continue

            if has_space and has_tab:
                raise PTDParseError(
                    "Inconsistent use of tabs and spaces in indentation",
                    line=ws_line,
                    col=1,
                    tag="INDENT_ERROR",
                )
            if has_space or has_tab:
                cur_char = " " if has_space else "\t"
                if indent_char is None:
                    indent_char = cur_char
                elif indent_char != cur_char:
                    raise PTDParseError(
                        "Inconsistent use of tabs and spaces in indentation",
                        line=ws_line,
                        col=1,
                        tag="INDENT_ERROR",
                    )

            cur_indent = indent_stack[-1]
            if indent > cur_indent:
                indent_stack.append(indent)
                tokens.append(Token("INDENT", indent, ws_line, 1))
            elif indent < cur_indent:
                while indent_stack and indent_stack[-1] > indent:
                    indent_stack.pop()
                    tokens.append(Token("DEDENT", indent, ws_line, 1))
                if not indent_stack or indent_stack[-1] != indent:
                    raise PTDParseError(
                        "Unindent does not match any outer indentation level",
                        line=ws_line,
                        col=1,
                        tag="INDENT_ERROR",
                    )
            at_line_start = False

        if pos >= n:
            break

        ch = src[pos]

        if ch in (" ", "\t"):
            advance(1)
            continue

        if ch == "\\":
            if pos + 1 < n and src[pos + 1] == "\n":
                advance(2)
                continue
            raise PTDParseError(
                "Unexpected character '\\'",
                line=line,
                col=col,
                tag="LEX_ERROR",
            )

        if ch == "#":
            while pos < n and src[pos] != "\n":
                advance(1)
            continue

        if ch == "\n":
            nl_line, nl_col = line, col
            advance(1)
            if bracket_depth == 0:
                if tokens and tokens[-1].kind not in ("NEWLINE", "INDENT", "DEDENT"):
                    tokens.append(Token("NEWLINE", "\n", nl_line, nl_col))
                at_line_start = True
            continue

        if ch in ("'", '"'):
            s_line, s_col = line, col
            val = read_string(ch, raw=False, start_line=s_line, start_col=s_col)
            tokens.append(Token("STRING", val, s_line, s_col))
            continue

        if ch.isdigit() or (ch == "." and pos + 1 < n and src[pos + 1].isdigit()):
            num_line, num_col = line, col
            start = pos
            is_float = False
            if ch == ".":
                is_float = True
                advance(1)
                while pos < n and (src[pos].isdigit() or src[pos] == "_"):
                    advance(1)
            else:
                while pos < n and (src[pos].isdigit() or src[pos] == "_"):
                    advance(1)
                if pos < n and src[pos] == ".":
                    nxt_ch = src[pos + 1] if pos + 1 < n else ""
                    if nxt_ch.isdigit() or (not nxt_ch.isalpha() and nxt_ch != "_"):
                        is_float = True
                        advance(1)
                        while pos < n and (src[pos].isdigit() or src[pos] == "_"):
                            advance(1)
            if pos < n and src[pos] in ("e", "E"):
                exp_pos = pos + 1
                if exp_pos < n and src[exp_pos] in ("+", "-"):
                    exp_pos += 1
                if exp_pos < n and src[exp_pos].isdigit():
                    is_float = True
                    advance(exp_pos - pos)
                    while pos < n and (src[pos].isdigit() or src[pos] == "_"):
                        advance(1)
            raw_num = src[start:pos].replace("_", "")
            try:
                val_num: int | float = float(raw_num) if is_float else int(raw_num)
                tokens.append(Token("NUMBER", val_num, num_line, num_col))
            except ValueError as exc:
                raise PTDParseError(
                    f"Invalid numeric literal {raw_num!r}",
                    line=num_line,
                    col=num_col,
                    tag="LEX_ERROR",
                ) from exc
            continue

        if ch.isalpha() or ch == "_":
            id_line, id_col = line, col
            start = pos
            while pos < n and (src[pos].isalnum() or src[pos] == "_"):
                advance(1)
            word = src[start:pos]
            if pos < n and src[pos] in ("'", '"') and word in ("f", "F", "r", "R", "b", "B"):
                if word in ("f", "F"):
                    raise PTDParseError(
                        "f-strings are not supported in PotetoThon-Deep; use str() and '+'",
                        line=id_line,
                        col=id_col,
                        tag="UNSUPPORTED_SYNTAX",
                    )
                if word in ("b", "B"):
                    raise PTDParseError(
                        "Byte string literals are not supported in PotetoThon-Deep",
                        line=id_line,
                        col=id_col,
                        tag="UNSUPPORTED_SYNTAX",
                    )
                val = read_string(src[pos], raw=True, start_line=id_line, start_col=id_col)
                tokens.append(Token("STRING", val, id_line, id_col))
                continue
            if word in KEYWORDS:
                tokens.append(Token(KEYWORDS[word], word, id_line, id_col))
            elif word in UNSUPPORTED_KEYWORDS:
                tokens.append(Token("UNSUPPORTED_KW", word, id_line, id_col))
            else:
                tokens.append(Token("IDENT", word, id_line, id_col))
            continue

        op_line, op_col = line, col
        two = src[pos : pos + 2]
        if two == "//":
            raise PTDParseError(
                "'//' is not supported in PotetoThon-Deep; use '/' for integer floor division",
                line=op_line,
                col=op_col,
                tag="UNSUPPORTED_SYNTAX",
            )
        if two == "**":
            raise PTDParseError(
                "'**' is not supported in PotetoThon-Deep",
                line=op_line,
                col=op_col,
                tag="UNSUPPORTED_SYNTAX",
            )
        if two == ":=":
            raise PTDParseError(
                "Walrus operator ':=' is not supported in PotetoThon-Deep",
                line=op_line,
                col=op_col,
                tag="UNSUPPORTED_SYNTAX",
            )
        if two in _TWO_CHAR_OPS:
            tokens.append(Token(_TWO_CHAR_OPS[two], two, op_line, op_col))
            advance(2)
            continue

        if ch in _ONE_CHAR_OPS:
            kind = _ONE_CHAR_OPS[ch]
            if ch in ("(", "[", "{"):
                bracket_depth += 1
            elif ch in (")", "]", "}"):
                bracket_depth -= 1
                if bracket_depth < 0:
                    raise PTDParseError(
                        f"Unmatched closing bracket {ch!r}",
                        line=op_line,
                        col=op_col,
                        tag="LEX_ERROR",
                    )
            tokens.append(Token(kind, ch, op_line, op_col))
            advance(1)
            continue

        raise PTDParseError(
            f"Unexpected character {ch!r}",
            line=op_line,
            col=op_col,
            tag="LEX_ERROR",
        )

    if bracket_depth > 0:
        raise PTDParseError(
            "Unclosed bracket or parenthesis at end of file",
            line=line,
            col=col,
            tag="LEX_ERROR",
        )

    if tokens and tokens[-1].kind not in ("NEWLINE", "DEDENT"):
        tokens.append(Token("NEWLINE", "\n", line, col))

    while len(indent_stack) > 1:
        indent_stack.pop()
        tokens.append(Token("DEDENT", indent_stack[-1], line, col))

    tokens.append(Token("EOF", "", line, col))
    return tokens


# =============================================================================
# AST Nodes
# =============================================================================


@dataclass
class ASTNode:
    line: int
    col: int


@dataclass
class Literal(ASTNode):
    value: Any


@dataclass
class Name(ASTNode):
    id: str


@dataclass
class ListLiteral(ASTNode):
    elements: list[ASTNode]


@dataclass
class TupleLiteral(ASTNode):
    elements: list[ASTNode]


@dataclass
class DictLiteral(ASTNode):
    items: list[tuple[ASTNode, ASTNode]]


@dataclass
class UnaryOp(ASTNode):
    op: str  # '+', '-', 'not'
    operand: ASTNode


@dataclass
class BinOp(ASTNode):
    op: str  # '+', '-', '*', '/', '%'
    left: ASTNode
    right: ASTNode


@dataclass
class BoolOp(ASTNode):
    op: str  # 'and', 'or'
    left: ASTNode
    right: ASTNode


@dataclass
class CompareOp(ASTNode):
    op: str  # '==', '!=', '<', '<=', '>', '>=', 'in', 'not in', 'is', 'is not'
    left: ASTNode
    right: ASTNode


@dataclass
class Subscript(ASTNode):
    obj: ASTNode
    index: ASTNode


@dataclass
class Slice(ASTNode):
    obj: ASTNode
    start: ASTNode | None
    stop: ASTNode | None
    step: ASTNode | None


@dataclass
class Attr(ASTNode):
    obj: ASTNode
    name: str


@dataclass
class Call(ASTNode):
    func: ASTNode
    args: list[ASTNode]
    kwargs: list[tuple[str, ASTNode]]


# --- Statements ---


@dataclass
class Program(ASTNode):
    body: list[ASTNode]


@dataclass
class Assign(ASTNode):
    targets: list[Name | Subscript]  # 1 target for normal assign, >1 for tuple unpack
    value: ASTNode
    is_local: bool = False


@dataclass
class AugAssign(ASTNode):
    target: Name | Subscript
    op: str  # '+', '-', '*', '/', '%'
    value: ASTNode


@dataclass
class ExprStmt(ASTNode):
    expr: ASTNode


@dataclass
class ReturnStmt(ASTNode):
    value: ASTNode | None


@dataclass
class BreakStmt(ASTNode):
    pass


@dataclass
class ContinueStmt(ASTNode):
    pass


@dataclass
class PassStmt(ASTNode):
    pass


@dataclass
class IfStmt(ASTNode):
    branches: list[tuple[ASTNode, list[ASTNode]]]
    else_body: list[ASTNode] | None


@dataclass
class WhileStmt(ASTNode):
    cond: ASTNode
    body: list[ASTNode]


@dataclass
class ForStmt(ASTNode):
    target: str
    iterable: ASTNode
    body: list[ASTNode]
    is_local: bool = False


@dataclass
class FuncDef(ASTNode):
    name: str
    params: list[tuple[str, ASTNode | None]]
    body: list[ASTNode]


# =============================================================================
# Parser (Rule D1 Strict Right-to-Left Precedence)
# =============================================================================


class Parser:
    """Recursive-descent parser for PotetoThon-Deep enforcing Rule D1."""

    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.loop_depth = 0
        self.func_depth = 0

    def cur(self) -> Token:
        return self.tokens[self.pos]

    def peek(self, offset: int = 1) -> Token:
        idx = self.pos + offset
        if idx < len(self.tokens):
            return self.tokens[idx]
        return self.tokens[-1]

    def advance(self) -> Token:
        tok = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def match(self, kind: str) -> Token | None:
        if self.cur().kind == kind:
            return self.advance()
        return None

    def expect(self, kind: str, msg: str | None = None) -> Token:
        tok = self.cur()
        if tok.kind != kind:
            raise PTDParseError(
                msg or f"Expected {kind}, got {tok.kind} ({tok.value!r})",
                line=tok.line,
                col=tok.col,
                tag="SYNTAX_ERROR",
            )
        return self.advance()

    def parse_program(self) -> Program:
        body: list[ASTNode] = []
        while self.cur().kind != "EOF":
            if self.cur().kind == "NEWLINE":
                self.advance()
                continue
            body.extend(self.parse_stmt())
        return Program(line=1, col=1, body=body)

    def parse_stmt(self) -> list[ASTNode]:
        tok = self.cur()
        if tok.kind == "UNSUPPORTED_KW":
            raise PTDParseError(
                f"Keyword '{tok.value}' is not supported in PotetoThon-Deep",
                line=tok.line,
                col=tok.col,
                tag="UNSUPPORTED_SYNTAX",
            )
        if tok.kind == "DEF":
            return [self.parse_funcdef()]
        if tok.kind == "IF":
            return [self.parse_if()]
        if tok.kind == "WHILE":
            return [self.parse_while()]
        if tok.kind == "FOR":
            return [self.parse_for()]
        return self.parse_simple_stmt_line()

    def parse_suite(self) -> list[ASTNode]:
        if self.match("NEWLINE"):
            self.expect("INDENT", "Expected an indented block")
            stmts: list[ASTNode] = []
            while self.cur().kind not in ("DEDENT", "EOF"):
                if self.cur().kind == "NEWLINE":
                    self.advance()
                    continue
                stmts.extend(self.parse_stmt())
            self.expect("DEDENT", "Expected dedent after indented block")
            if not stmts:
                tok = self.cur()
                raise PTDParseError(
                    "Empty block is not allowed; use 'pass'",
                    line=tok.line,
                    col=tok.col,
                    tag="SYNTAX_ERROR",
                )
            return stmts
        return self.parse_simple_stmt_line()

    def parse_funcdef(self) -> FuncDef:
        def_tok = self.expect("DEF")
        name_tok = self.expect("IDENT", "Expected function name after 'def'")
        self.expect("LPAREN", "Expected '(' after function name")
        params: list[tuple[str, ASTNode | None]] = []
        seen: set[str] = set()
        seen_default = False
        if self.cur().kind != "RPAREN":
            while True:
                if self.cur().kind == "STAR":
                    raise PTDParseError(
                        "*args/**kwargs parameters are not supported in PotetoThon-Deep",
                        line=self.cur().line,
                        col=self.cur().col,
                        tag="UNSUPPORTED_SYNTAX",
                    )
                p_tok = self.expect("IDENT", "Expected parameter name")
                if p_tok.value in seen:
                    raise PTDParseError(
                        f"Duplicate parameter name {p_tok.value!r}",
                        line=p_tok.line,
                        col=p_tok.col,
                        tag="SYNTAX_ERROR",
                    )
                seen.add(p_tok.value)
                # Optional ignored type annotation: `param: int`
                if self.match("COLON"):
                    self.parse_expr()
                default_expr: ASTNode | None = None
                if self.match("EQ"):
                    seen_default = True
                    default_expr = self.parse_expr()
                elif seen_default:
                    raise PTDParseError(
                        "Non-default parameter follows default parameter",
                        line=p_tok.line,
                        col=p_tok.col,
                        tag="SYNTAX_ERROR",
                    )
                params.append((p_tok.value, default_expr))
                if not self.match("COMMA"):
                    break
                if self.cur().kind == "RPAREN":
                    break
        self.expect("RPAREN", "Expected ')' after parameter list")
        if self.match("ARROW"):
            self.parse_expr()
        self.expect("COLON", "Expected ':' after function header")

        prev_loop = self.loop_depth
        self.loop_depth = 0
        self.func_depth += 1
        try:
            body = self.parse_suite()
        finally:
            self.func_depth -= 1
            self.loop_depth = prev_loop

        return FuncDef(
            line=def_tok.line,
            col=def_tok.col,
            name=name_tok.value,
            params=params,
            body=body,
        )

    def parse_if(self) -> IfStmt:
        if_tok = self.expect("IF")
        cond = self.parse_expr()
        self.expect("COLON", "Expected ':' after 'if' condition")
        body = self.parse_suite()
        branches: list[tuple[ASTNode, list[ASTNode]]] = [(cond, body)]

        while self.match("ELIF"):
            elif_cond = self.parse_expr()
            self.expect("COLON", "Expected ':' after 'elif' condition")
            elif_body = self.parse_suite()
            branches.append((elif_cond, elif_body))

        else_body: list[ASTNode] | None = None
        if self.match("ELSE"):
            self.expect("COLON", "Expected ':' after 'else'")
            else_body = self.parse_suite()

        return IfStmt(line=if_tok.line, col=if_tok.col, branches=branches, else_body=else_body)

    def parse_while(self) -> WhileStmt:
        w_tok = self.expect("WHILE")
        cond = self.parse_expr()
        self.expect("COLON", "Expected ':' after 'while' condition")
        self.loop_depth += 1
        try:
            body = self.parse_suite()
        finally:
            self.loop_depth -= 1
        return WhileStmt(line=w_tok.line, col=w_tok.col, cond=cond, body=body)

    def parse_for(self) -> ForStmt:
        f_tok = self.expect("FOR")
        is_local = self.match("LOCAL") is not None
        target_tok = self.expect("IDENT", "Expected loop variable name after 'for'")
        self.expect("IN", "Expected 'in' after loop variable")
        iterable = self.parse_expr()
        self.expect("COLON", "Expected ':' after 'for' iterable")
        self.loop_depth += 1
        try:
            body = self.parse_suite()
        finally:
            self.loop_depth -= 1
        return ForStmt(
            line=f_tok.line,
            col=f_tok.col,
            target=target_tok.value,
            iterable=iterable,
            body=body,
            is_local=is_local,
        )

    def parse_simple_stmt_line(self) -> list[ASTNode]:
        stmts: list[ASTNode] = [self.parse_simple_stmt()]
        while self.match("SEMI"):
            if self.cur().kind in ("NEWLINE", "EOF", "DEDENT"):
                break
            stmts.append(self.parse_simple_stmt())
        if self.cur().kind == "NEWLINE":
            self.advance()
        elif self.cur().kind not in ("EOF", "DEDENT"):
            tok = self.cur()
            raise PTDParseError(
                f"Unexpected token {tok.kind} ({tok.value!r}) at end of statement",
                line=tok.line,
                col=tok.col,
                tag="SYNTAX_ERROR",
            )
        return stmts

    def _validate_target(self, node: ASTNode, allow_subscript: bool = True) -> Name | Subscript:
        if isinstance(node, Name):
            return node
        if isinstance(node, Subscript):
            if not allow_subscript:
                raise PTDParseError(
                    "'local' can only declare simple variable names, not subscripts",
                    line=node.line,
                    col=node.col,
                    tag="SYNTAX_ERROR",
                )
            return node
        raise PTDParseError(
            "Invalid assignment target (must be variable name or subscript)",
            line=node.line,
            col=node.col,
            tag="SYNTAX_ERROR",
        )

    def parse_simple_stmt(self) -> ASTNode:
        tok = self.cur()
        if tok.kind == "UNSUPPORTED_KW":
            raise PTDParseError(
                f"Keyword '{tok.value}' is not supported in PotetoThon-Deep",
                line=tok.line,
                col=tok.col,
                tag="UNSUPPORTED_SYNTAX",
            )
        if tok.kind == "PASS":
            self.advance()
            return PassStmt(line=tok.line, col=tok.col)
        if tok.kind == "BREAK":
            self.advance()
            if self.loop_depth == 0:
                raise PTDParseError(
                    "'break' outside loop",
                    line=tok.line,
                    col=tok.col,
                    tag="SYNTAX_ERROR",
                )
            return BreakStmt(line=tok.line, col=tok.col)
        if tok.kind == "CONTINUE":
            self.advance()
            if self.loop_depth == 0:
                raise PTDParseError(
                    "'continue' outside loop",
                    line=tok.line,
                    col=tok.col,
                    tag="SYNTAX_ERROR",
                )
            return ContinueStmt(line=tok.line, col=tok.col)
        if tok.kind == "RETURN":
            self.advance()
            if self.func_depth == 0:
                raise PTDParseError(
                    "'return' outside function",
                    line=tok.line,
                    col=tok.col,
                    tag="SYNTAX_ERROR",
                )
            if self.cur().kind in ("NEWLINE", "SEMI", "EOF", "DEDENT"):
                return ReturnStmt(line=tok.line, col=tok.col, value=None)
            val = self.parse_expr_or_tuple()
            return ReturnStmt(line=tok.line, col=tok.col, value=val)

        if tok.kind == "LOCAL":
            self.advance()
            first = self.expect("IDENT", "Expected variable name after 'local'")
            targets: list[Name | Subscript] = [Name(line=first.line, col=first.col, id=first.value)]
            while self.match("COMMA"):
                nxt = self.expect("IDENT", "Expected variable name after ',' in 'local'")
                targets.append(Name(line=nxt.line, col=nxt.col, id=nxt.value))
            if self.cur().kind in COMPOUND_ASSIGN_TOKENS:
                raise PTDParseError(
                    "'local' cannot be used with compound assignment",
                    line=self.cur().line,
                    col=self.cur().col,
                    tag="SYNTAX_ERROR",
                )
            self.expect("EQ", "Expected '=' in 'local' declaration")
            rhs = self.parse_expr_or_tuple()
            return Assign(line=tok.line, col=tok.col, targets=targets, value=rhs, is_local=True)

        # Normal expression, assignment, tuple assignment, or compound assignment
        lhs = self.parse_expr()
        if self.cur().kind == "COMMA":
            items = [lhs]
            while self.match("COMMA"):
                if self.cur().kind in ("EQ", "NEWLINE", "SEMI", "EOF", "DEDENT"):
                    break
                items.append(self.parse_expr())
            if self.match("EQ"):
                targets = [self._validate_target(x) for x in items]
                rhs = self.parse_expr_or_tuple()
                return Assign(line=tok.line, col=tok.col, targets=targets, value=rhs, is_local=False)
            return ExprStmt(
                line=tok.line,
                col=tok.col,
                expr=TupleLiteral(line=tok.line, col=tok.col, elements=items),
            )

        if self.match("EQ"):
            target = self._validate_target(lhs)
            rhs = self.parse_expr_or_tuple()
            return Assign(line=tok.line, col=tok.col, targets=[target], value=rhs, is_local=False)

        if self.cur().kind in COMPOUND_ASSIGN_TOKENS:
            op_tok = self.advance()
            target = self._validate_target(lhs)
            rhs = self.parse_expr()
            return AugAssign(
                line=op_tok.line,
                col=op_tok.col,
                target=target,
                op=COMPOUND_ASSIGN_TOKENS[op_tok.kind],
                value=rhs,
            )

        return ExprStmt(line=tok.line, col=tok.col, expr=lhs)

    def parse_expr_or_tuple(self) -> ASTNode:
        first = self.parse_expr()
        if self.cur().kind == "COMMA":
            items = [first]
            while self.match("COMMA"):
                if self.cur().kind in ("NEWLINE", "SEMI", "EOF", "DEDENT", "RPAREN", "RBRACKET"):
                    break
                items.append(self.parse_expr())
            return TupleLiteral(line=first.line, col=first.col, elements=items)
        return first

    # -------------------------------------------------------------------------
    # Expression Grammar — Rule D1 (Strict Right-to-Left, Zero Arithmetic Prec)
    # -------------------------------------------------------------------------
    # Level 1 (lowest):  or, and   (equal precedence, strictly right-to-left)
    # Level 2:           not       (unary prefix)
    # Level 3:           ==, !=, <, <=, >, >=, in, not in, is, is not (RTL, non-chained)
    # Level 4:           +, -, *, /, %  (ALL equal precedence, strictly right-to-left)
    # Level 5:           unary -, +
    # Level 6:           postfix (call, subscript, slice, attr) & atoms
    # -------------------------------------------------------------------------

    def parse_expr(self) -> ASTNode:
        return self.parse_bool()

    def parse_bool(self) -> ASTNode:
        left = self.parse_not()
        if self.cur().kind in ("AND", "OR"):
            op_tok = self.advance()
            right = self.parse_bool()
            return BoolOp(
                line=op_tok.line,
                col=op_tok.col,
                op=op_tok.value,
                left=left,
                right=right,
            )
        return left

    def parse_not(self) -> ASTNode:
        if self.cur().kind == "NOT":
            op_tok = self.advance()
            operand = self.parse_not()
            return UnaryOp(line=op_tok.line, col=op_tok.col, op="not", operand=operand)
        return self.parse_compare()

    def parse_compare(self) -> ASTNode:
        left = self.parse_arith()
        tok = self.cur()
        cmp_op: str | None = None
        if tok.kind in ("EQEQ", "NEQ", "LT", "LE", "GT", "GE", "IN"):
            cmp_op = self.advance().value
        elif tok.kind == "NOT" and self.peek().kind == "IN":
            self.advance()
            self.advance()
            cmp_op = "not in"
        elif tok.kind == "IS":
            self.advance()
            if self.match("NOT"):
                cmp_op = "is not"
            else:
                cmp_op = "is"

        if cmp_op is not None:
            right = self.parse_compare()
            return CompareOp(
                line=tok.line,
                col=tok.col,
                op=cmp_op,
                left=left,
                right=right,
            )
        return left

    def parse_arith(self) -> ASTNode:
        left = self.parse_unary()
        if self.cur().kind in ("PLUS", "MINUS", "STAR", "SLASH", "PERCENT"):
            op_tok = self.advance()
            right = self.parse_arith()
            return BinOp(
                line=op_tok.line,
                col=op_tok.col,
                op=op_tok.value,
                left=left,
                right=right,
            )
        return left

    def parse_unary(self) -> ASTNode:
        if self.cur().kind in ("MINUS", "PLUS"):
            op_tok = self.advance()
            operand = self.parse_unary()
            return UnaryOp(line=op_tok.line, col=op_tok.col, op=op_tok.value, operand=operand)
        return self.parse_postfix()

    def parse_postfix(self) -> ASTNode:
        node = self.parse_atom()
        while True:
            tok = self.cur()
            if tok.kind == "LPAREN":
                self.advance()
                args: list[ASTNode] = []
                kwargs: list[tuple[str, ASTNode]] = []
                seen_kw = False
                if self.cur().kind != "RPAREN":
                    while True:
                        if self.cur().kind == "IDENT" and self.peek().kind == "EQ":
                            kw_tok = self.advance()
                            self.advance()
                            val_expr = self.parse_expr()
                            kwargs.append((kw_tok.value, val_expr))
                            seen_kw = True
                        else:
                            if seen_kw:
                                raise PTDParseError(
                                    "Positional argument follows keyword argument",
                                    line=self.cur().line,
                                    col=self.cur().col,
                                    tag="SYNTAX_ERROR",
                                )
                            args.append(self.parse_expr())
                        if not self.match("COMMA"):
                            break
                        if self.cur().kind == "RPAREN":
                            break
                self.expect("RPAREN", "Expected ')' after call arguments")
                node = Call(line=tok.line, col=tok.col, func=node, args=args, kwargs=kwargs)
            elif tok.kind == "LBRACKET":
                self.advance()
                node = self._parse_subscript_or_slice(node, tok)
            elif tok.kind == "DOT":
                self.advance()
                attr_tok = self.expect("IDENT", "Expected attribute/method name after '.'")
                node = Attr(line=tok.line, col=tok.col, obj=node, name=attr_tok.value)
            else:
                break
        return node

    def _parse_subscript_or_slice(self, obj: ASTNode, lb_tok: Token) -> ASTNode:
        start: ASTNode | None = None
        if self.cur().kind != "COLON":
            start = self.parse_expr()
        if self.match("COLON"):
            stop: ASTNode | None = None
            step: ASTNode | None = None
            if self.cur().kind not in ("COLON", "RBRACKET"):
                stop = self.parse_expr()
            if self.match("COLON"):
                if self.cur().kind != "RBRACKET":
                    step = self.parse_expr()
            self.expect("RBRACKET", "Expected ']' after slice")
            return Slice(line=lb_tok.line, col=lb_tok.col, obj=obj, start=start, stop=stop, step=step)
        self.expect("RBRACKET", "Expected ']' after subscript index")
        assert start is not None
        return Subscript(line=lb_tok.line, col=lb_tok.col, obj=obj, index=start)

    def parse_atom(self) -> ASTNode:
        tok = self.cur()
        if tok.kind == "NUMBER":
            self.advance()
            return Literal(line=tok.line, col=tok.col, value=tok.value)
        if tok.kind == "STRING":
            self.advance()
            return Literal(line=tok.line, col=tok.col, value=tok.value)
        if tok.kind == "TRUE":
            self.advance()
            return Literal(line=tok.line, col=tok.col, value=True)
        if tok.kind == "FALSE":
            self.advance()
            return Literal(line=tok.line, col=tok.col, value=False)
        if tok.kind == "NONE":
            self.advance()
            return Literal(line=tok.line, col=tok.col, value=None)
        if tok.kind == "IDENT":
            self.advance()
            return Name(line=tok.line, col=tok.col, id=tok.value)
        if tok.kind == "LPAREN":
            self.advance()
            if self.match("RPAREN"):
                return TupleLiteral(line=tok.line, col=tok.col, elements=[])
            first = self.parse_expr()
            if self.match("COMMA"):
                elems = [first]
                while self.cur().kind != "RPAREN":
                    elems.append(self.parse_expr())
                    if not self.match("COMMA"):
                        break
                self.expect("RPAREN", "Expected ')' to close tuple")
                return TupleLiteral(line=tok.line, col=tok.col, elements=elems)
            self.expect("RPAREN", "Expected ')' to close grouped expression")
            return first
        if tok.kind == "LBRACKET":
            self.advance()
            elems = []
            if self.cur().kind != "RBRACKET":
                while True:
                    elems.append(self.parse_expr())
                    if self.cur().kind == "FOR":
                        raise PTDParseError(
                            "List comprehensions are not supported in PotetoThon-Deep",
                            line=self.cur().line,
                            col=self.cur().col,
                            tag="UNSUPPORTED_SYNTAX",
                        )
                    if not self.match("COMMA"):
                        break
                    if self.cur().kind == "RBRACKET":
                        break
            self.expect("RBRACKET", "Expected ']' to close list literal")
            return ListLiteral(line=tok.line, col=tok.col, elements=elems)
        if tok.kind == "LBRACE":
            self.advance()
            items: list[tuple[ASTNode, ASTNode]] = []
            if self.cur().kind != "RBRACE":
                while True:
                    k_expr = self.parse_expr()
                    self.expect("COLON", "Expected ':' in dictionary literal")
                    v_expr = self.parse_expr()
                    items.append((k_expr, v_expr))
                    if not self.match("COMMA"):
                        break
                    if self.cur().kind == "RBRACE":
                        break
            self.expect("RBRACE", "Expected '}' to close dictionary literal")
            return DictLiteral(line=tok.line, col=tok.col, items=items)

        raise PTDParseError(
            f"Unexpected token {tok.kind} ({tok.value!r}) in expression",
            line=tok.line,
            col=tok.col,
            tag="SYNTAX_ERROR",
        )


def parse(source: str) -> Program:
    """Parse PotetoThon-Deep source code into an AST Program."""
    tokens = tokenize(source)
    parser = Parser(tokens)
    return parser.parse_program()


# =============================================================================
# Runtime Data Structures (Dynamic Frames & Call-by-Name Thunks)
# =============================================================================


class _ReturnSignal(Exception):
    def __init__(self, value: Any) -> None:
        self.value = value


class _BreakSignal(Exception):
    pass


class _ContinueSignal(Exception):
    pass


class Frame:
    """Dynamic call-stack frame (Rule D2 — NO lexical closures)."""

    __slots__ = ("parent", "values", "name")

    def __init__(self, parent: Frame | None = None, name: str = "<global>") -> None:
        self.parent = parent
        self.values: dict[str, Any] = {}
        self.name = name

    def find_frame(self, var_name: str) -> Frame | None:
        """Walk the dynamic call stack upward to locate an existing binding."""
        cur: Frame | None = self
        while cur is not None:
            if var_name in cur.values:
                return cur
            cur = cur.parent
        return None


@dataclass
class _Thunk:
    """Unevaluated Call-by-Name argument bound to caller's live dynamic frame (Rule D3)."""

    expr: ASTNode
    eval_frame: Frame


@dataclass
class _UserFunction:
    """User-defined function (NO lexical closure; executes under dynamic caller frame)."""

    name: str
    params: list[tuple[str, Any]]  # (param_name, evaluated_default_or_SENTINEL)
    body: list[ASTNode]


_NO_DEFAULT = object()


@dataclass
class _BuiltinFunc:
    name: str
    fn: Callable[[list[Any], dict[str, Any]], Any]


@dataclass
class _BuiltinType:
    name: str
    py_type: type
    ctor: Callable[[list[Any], dict[str, Any]], Any]


@dataclass
class _BoundMethod:
    obj: Any
    name: str
    fn: Callable[[list[Any], dict[str, Any]], Any]


# =============================================================================
# Evaluator
# =============================================================================


class Evaluator:
    """Tree-walking evaluator enforcing PotetoThon-Deep Rules D1–D5."""

    def __init__(self, max_steps: int = 200_000, max_depth: int = 200) -> None:
        self.max_steps = max_steps
        self.max_depth = max_depth
        self.steps = 0
        self.depth = 0
        self.builtins: dict[str, Any] = self._build_builtins()

    def _tick(self, count: int = 1) -> None:
        self.steps += count
        if self.steps > self.max_steps:
            raise PTDStepLimitError(f"Execution exceeded step budget ({self.max_steps})")

    def _check_no_kwargs(self, name: str, kwargs: dict[str, Any]) -> None:
        if kwargs:
            bad = next(iter(kwargs))
            raise PTDTypeError(f"{name}() got an unexpected keyword argument '{bad}'")

    def _build_builtins(self) -> dict[str, Any]:
        def bi_len(args: list[Any], kwargs: dict[str, Any]) -> int:
            self._check_no_kwargs("len", kwargs)
            if len(args) != 1:
                raise PTDTypeError(f"len() expected 1 argument, got {len(args)}")
            x = args[0]
            if not isinstance(x, (list, tuple, str, dict)):
                raise PTDTypeError(f"object of type '{type(x).__name__}' has no len()")
            return len(x)

        def bi_range(args: list[Any], kwargs: dict[str, Any]) -> list[int]:
            self._check_no_kwargs("range", kwargs)
            if len(args) not in (1, 2, 3):
                raise PTDTypeError(f"range() expected 1 to 3 arguments, got {len(args)}")
            for a in args:
                if not _is_int(a):
                    raise PTDTypeError(f"range() integer argument expected, got '{type(a).__name__}'")
            if len(args) == 1:
                start, stop, step = 1, args[0], 1
            elif len(args) == 2:
                start, stop, step = args[0], args[1], 1
            else:
                start, stop, step = args[0], args[1], args[2]
            if step == 0:
                raise PTDValueError("range() arg 3 (step) must not be zero")
            # Rule D4: 1-based / inclusive both ends
            out: list[int] = []
            if step > 0:
                cur = start
                while cur <= stop:
                    self._tick()
                    out.append(cur)
                    cur += step
            else:
                cur = start
                while cur >= stop:
                    self._tick()
                    out.append(cur)
                    cur += step
            return out

        def bi_reversed(args: list[Any], kwargs: dict[str, Any]) -> Any:
            self._check_no_kwargs("reversed", kwargs)
            if len(args) != 1:
                raise PTDTypeError(f"reversed() expected 1 argument, got {len(args)}")
            x = args[0]
            if isinstance(x, str):
                return x[::-1]
            if isinstance(x, (list, tuple)):
                return [_copy_val(item) for item in reversed(x)]
            raise PTDTypeError(f"'{type(x).__name__}' object is not reversible")

        def bi_sorted(args: list[Any], kwargs: dict[str, Any]) -> list[Any]:
            reverse = False
            for k, v in kwargs.items():
                if k == "reverse":
                    reverse = bool(v)
                else:
                    raise PTDTypeError(f"sorted() got an unexpected keyword argument '{k}'")
            if len(args) != 1:
                raise PTDTypeError(f"sorted() expected 1 positional argument, got {len(args)}")
            x = args[0]
            if isinstance(x, str):
                items: list[Any] = list(x)
            elif isinstance(x, (list, tuple)):
                items = [_copy_val(el) for el in x]
            elif isinstance(x, dict):
                items = [_copy_val(k) for k in x.keys()]
            else:
                raise PTDTypeError(f"'{type(x).__name__}' object is not iterable")
            try:
                return sorted(items, reverse=reverse)
            except TypeError as exc:
                raise PTDTypeError(str(exc)) from exc

        def bi_abs(args: list[Any], kwargs: dict[str, Any]) -> int | float:
            self._check_no_kwargs("abs", kwargs)
            if len(args) != 1:
                raise PTDTypeError(f"abs() expected 1 argument, got {len(args)}")
            x = args[0]
            if not _is_number(x):
                raise PTDTypeError(f"bad operand type for abs(): '{type(x).__name__}'")
            return abs(x)

        def bi_min(args: list[Any], kwargs: dict[str, Any]) -> Any:
            self._check_no_kwargs("min", kwargs)
            if len(args) == 0:
                raise PTDTypeError("min() expected at least 1 argument, got 0")
            items = list(args[0]) if len(args) == 1 and isinstance(args[0], (list, tuple, str)) else args
            if len(items) == 0:
                raise PTDValueError("min() arg is an empty sequence")
            try:
                return _copy_val(min(items))
            except TypeError as exc:
                raise PTDTypeError(str(exc)) from exc

        def bi_max(args: list[Any], kwargs: dict[str, Any]) -> Any:
            self._check_no_kwargs("max", kwargs)
            if len(args) == 0:
                raise PTDTypeError("max() expected at least 1 argument, got 0")
            items = list(args[0]) if len(args) == 1 and isinstance(args[0], (list, tuple, str)) else args
            if len(items) == 0:
                raise PTDValueError("max() arg is an empty sequence")
            try:
                return _copy_val(max(items))
            except TypeError as exc:
                raise PTDTypeError(str(exc)) from exc

        def bi_sum(args: list[Any], kwargs: dict[str, Any]) -> int | float:
            self._check_no_kwargs("sum", kwargs)
            if len(args) not in (1, 2):
                raise PTDTypeError(f"sum() expected 1 or 2 arguments, got {len(args)}")
            seq = args[0]
            start: int | float = 0 if len(args) == 1 else args[1]
            if not _is_number(start):
                raise PTDTypeError("sum() start value must be numeric")
            if not isinstance(seq, (list, tuple)):
                raise PTDTypeError(f"'{type(seq).__name__}' object is not iterable")
            acc: int | float = start
            for el in seq:
                if not _is_number(el):
                    raise PTDTypeError(f"unsupported operand type(s) for sum(): '{type(el).__name__}'")
                acc += el
            return acc

        def bi_ord(args: list[Any], kwargs: dict[str, Any]) -> int:
            self._check_no_kwargs("ord", kwargs)
            if len(args) != 1 or not isinstance(args[0], str) or len(args[0]) != 1:
                raise PTDTypeError("ord() expected a single-character string")
            return ord(args[0])

        def bi_chr(args: list[Any], kwargs: dict[str, Any]) -> str:
            self._check_no_kwargs("chr", kwargs)
            if len(args) != 1 or not _is_int(args[0]):
                raise PTDTypeError("chr() expected an int")
            try:
                return chr(args[0])
            except ValueError as exc:
                raise PTDValueError(str(exc)) from exc

        def bi_isinstance(args: list[Any], kwargs: dict[str, Any]) -> bool:
            self._check_no_kwargs("isinstance", kwargs)
            if len(args) != 2:
                raise PTDTypeError(f"isinstance() expected 2 arguments, got {len(args)}")
            obj, type_spec = args
            if isinstance(type_spec, _BuiltinType):
                return type(obj) is type_spec.py_type
            if isinstance(type_spec, tuple):
                for ts in type_spec:
                    if not isinstance(ts, _BuiltinType):
                        raise PTDTypeError("isinstance() arg 2 must be a type or tuple of types")
                    if type(obj) is ts.py_type:
                        return True
                return False
            raise PTDTypeError("isinstance() arg 2 must be a type or tuple of types")

        def bi_int(args: list[Any], kwargs: dict[str, Any]) -> int:
            self._check_no_kwargs("int", kwargs)
            if len(args) == 0:
                return 0
            if len(args) != 1:
                raise PTDTypeError(f"int() expected at most 1 argument, got {len(args)}")
            x = args[0]
            if isinstance(x, bool):
                return 1 if x else 0
            if isinstance(x, (int, float, str)):
                try:
                    return int(x)
                except ValueError as exc:
                    raise PTDValueError(str(exc)) from exc
            raise PTDTypeError(f"int() argument must be a string or number, not '{type(x).__name__}'")

        def bi_float(args: list[Any], kwargs: dict[str, Any]) -> float:
            self._check_no_kwargs("float", kwargs)
            if len(args) == 0:
                return 0.0
            if len(args) != 1:
                raise PTDTypeError(f"float() expected at most 1 argument, got {len(args)}")
            x = args[0]
            if isinstance(x, (int, float, str, bool)):
                try:
                    return float(x)
                except ValueError as exc:
                    raise PTDValueError(str(exc)) from exc
            raise PTDTypeError(f"float() argument must be a string or number, not '{type(x).__name__}'")

        def bi_str(args: list[Any], kwargs: dict[str, Any]) -> str:
            self._check_no_kwargs("str", kwargs)
            if len(args) == 0:
                return ""
            if len(args) != 1:
                raise PTDTypeError(f"str() expected at most 1 argument, got {len(args)}")
            return str(args[0])

        def bi_bool(args: list[Any], kwargs: dict[str, Any]) -> bool:
            self._check_no_kwargs("bool", kwargs)
            if len(args) == 0:
                return False
            if len(args) != 1:
                raise PTDTypeError(f"bool() expected at most 1 argument, got {len(args)}")
            return bool(args[0])

        def bi_list(args: list[Any], kwargs: dict[str, Any]) -> list[Any]:
            self._check_no_kwargs("list", kwargs)
            if len(args) == 0:
                return []
            if len(args) != 1:
                raise PTDTypeError(f"list() expected at most 1 argument, got {len(args)}")
            x = args[0]
            if isinstance(x, str):
                return list(x)
            if isinstance(x, (list, tuple)):
                return [_copy_val(el) for el in x]
            if isinstance(x, dict):
                return [_copy_val(k) for k in x.keys()]
            raise PTDTypeError(f"'{type(x).__name__}' object is not iterable")

        def bi_dict(args: list[Any], kwargs: dict[str, Any]) -> dict[Any, Any]:
            if len(args) > 1:
                raise PTDTypeError(f"dict() expected at most 1 positional argument, got {len(args)}")
            out: dict[Any, Any] = {}
            if len(args) == 1:
                x = args[0]
                if isinstance(x, dict):
                    out = _copy_val(x)
                elif isinstance(x, (list, tuple)):
                    for item in x:
                        if not isinstance(item, (list, tuple)) or len(item) != 2:
                            raise PTDValueError("dict() sequence element must have length 2")
                        _check_hashable(item[0])
                        out[_copy_val(item[0])] = _copy_val(item[1])
                else:
                    raise PTDTypeError(f"dict() argument must be a dict or pair sequence, not '{type(x).__name__}'")
            for k, v in kwargs.items():
                out[k] = _copy_val(v)
            return out

        builtins: dict[str, Any] = {}
        for name, fn in (
            ("len", bi_len),
            ("range", bi_range),
            ("reversed", bi_reversed),
            ("sorted", bi_sorted),
            ("abs", bi_abs),
            ("min", bi_min),
            ("max", bi_max),
            ("sum", bi_sum),
            ("ord", bi_ord),
            ("chr", bi_chr),
            ("isinstance", bi_isinstance),
        ):
            builtins[name] = _BuiltinFunc(name=name, fn=fn)

        for name, py_t, ctor in (
            ("int", int, bi_int),
            ("float", float, bi_float),
            ("str", str, bi_str),
            ("bool", bool, bi_bool),
            ("list", list, bi_list),
            ("dict", dict, bi_dict),
        ):
            builtins[name] = _BuiltinType(name=name, py_type=py_t, ctor=ctor)

        return builtins

    # -------------------------------------------------------------------------
    # Program & Statement Execution
    # -------------------------------------------------------------------------

    def exec_program(self, program: Program) -> Frame:
        global_frame = Frame(parent=None, name="<global>")
        for stmt in program.body:
            self._exec_stmt(stmt, global_frame)
        return global_frame

    def _exec_block(self, stmts: list[ASTNode], frame: Frame) -> None:
        for stmt in stmts:
            self._exec_stmt(stmt, frame)

    def _assign_name(self, var_name: str, val: Any, frame: Frame, is_local: bool) -> None:
        """Assign value to variable enforcing Rule D2 (Dynamic Scoping) & D4 (Value Copy)."""
        copied = _copy_val(val)
        if is_local:
            frame.values[var_name] = copied
            return
        existing = frame.find_frame(var_name)
        if existing is not None:
            existing.values[var_name] = copied
        else:
            frame.values[var_name] = copied

    def _force_thunk(self, thunk: _Thunk) -> Any:
        """Re-evaluate a Call-by-Name thunk in its caller's live dynamic frame (Rule D3)."""
        self.depth += 1
        if self.depth > self.max_depth:
            self.depth -= 1
            raise PTDRecursionError(f"Maximum recursion/thunk depth ({self.max_depth}) exceeded")
        try:
            self._tick()
            return _copy_val(self._eval(thunk.expr, thunk.eval_frame))
        finally:
            self.depth -= 1

    def _resolve_lvalue_container(self, node: ASTNode, frame: Frame) -> Any:
        """Resolve the LIVE mutable container for in-place subscript/method mutation.

        - For `Name(id)`: walks dynamic stack (Rule D2). If binding is a `_Thunk`
          (Rule D3 parameter), materializes a fresh deep copy into that frame first
          (so mutating a passed parameter never mutates the caller's collection per Rule D4!).
        - For `Subscript(obj, idx)`: navigates into the live nested container.
        - For any other expression: evaluates normally (fresh temporary).
        """
        if isinstance(node, Name):
            owner = frame.find_frame(node.id)
            if owner is None:
                if node.id in self.builtins:
                    return self.builtins[node.id]
                raise PTDNameError(f"Name '{node.id}' is not defined")
            val = owner.values[node.id]
            if isinstance(val, _Thunk):
                # Materialize thunk as an eager local copy in owner's frame (D3 + D4)
                val = self._force_thunk(val)
                owner.values[node.id] = val
            return val

        if isinstance(node, Subscript):
            container = self._resolve_lvalue_container(node.obj, frame)
            idx = self._eval(node.index, frame)
            return self._get_subscript_raw(container, idx)

        return self._eval(node, frame)

    def _exec_stmt(self, stmt: ASTNode, frame: Frame) -> None:
        self._tick()

        if isinstance(stmt, PassStmt):
            return

        if isinstance(stmt, BreakStmt):
            raise _BreakSignal()

        if isinstance(stmt, ContinueStmt):
            raise _ContinueSignal()

        if isinstance(stmt, ReturnStmt):
            val = None if stmt.value is None else _copy_val(self._eval(stmt.value, frame))
            raise _ReturnSignal(val)

        if isinstance(stmt, ExprStmt):
            self._eval(stmt.expr, frame)
            return

        if isinstance(stmt, FuncDef):
            compiled_params: list[tuple[str, Any]] = []
            for p_name, def_expr in stmt.params:
                if def_expr is None:
                    compiled_params.append((p_name, _NO_DEFAULT))
                else:
                    compiled_params.append((p_name, _copy_val(self._eval(def_expr, frame))))
            fn = _UserFunction(name=stmt.name, params=compiled_params, body=stmt.body)
            # Function definitions bind in the current frame
            frame.values[stmt.name] = fn
            return

        if isinstance(stmt, Assign):
            val = self._eval(stmt.value, frame)
            if len(stmt.targets) == 1:
                self._assign_single_target(stmt.targets[0], val, frame, stmt.is_local)
            else:
                if not isinstance(val, (list, tuple)):
                    raise PTDTypeError(f"Cannot unpack non-sequence of type '{type(val).__name__}'")
                if len(val) != len(stmt.targets):
                    raise PTDValueError(
                        f"Expected {len(stmt.targets)} values to unpack, got {len(val)}"
                    )
                for tgt, item in zip(stmt.targets, val):
                    self._assign_single_target(tgt, item, frame, stmt.is_local)
            return

        if isinstance(stmt, AugAssign):
            if isinstance(stmt.target, Name):
                cur_val = self._eval(stmt.target, frame)
                rhs_val = self._eval(stmt.value, frame)
                new_val = self._apply_binop(stmt.op, cur_val, rhs_val)
                self._assign_name(stmt.target.id, new_val, frame, is_local=False)
            else:
                container = self._resolve_lvalue_container(stmt.target.obj, frame)
                idx = self._eval(stmt.target.index, frame)
                cur_val = _copy_val(self._get_subscript_raw(container, idx))
                rhs_val = self._eval(stmt.value, frame)
                new_val = self._apply_binop(stmt.op, cur_val, rhs_val)
                self._set_subscript(container, idx, new_val)
            return

        if isinstance(stmt, IfStmt):
            # Rule D5: inverted polarity — branch runs when condition is FALSY
            for cond_expr, body in stmt.branches:
                cond_val = self._eval(cond_expr, frame)
                if not bool(cond_val):
                    self._exec_block(body, frame)
                    return
            if stmt.else_body is not None:
                self._exec_block(stmt.else_body, frame)
            return

        if isinstance(stmt, WhileStmt):
            # Rule D5: inverted polarity — repeats WHILE condition is FALSY
            while True:
                self._tick()
                cond_val = self._eval(stmt.cond, frame)
                if bool(cond_val):
                    break
                try:
                    self._exec_block(stmt.body, frame)
                except _BreakSignal:
                    break
                except _ContinueSignal:
                    continue
            return

        if isinstance(stmt, ForStmt):
            # Rule D5: reverse iteration (LAST element to FIRST element)
            seq = self._eval(stmt.iterable, frame)
            if isinstance(seq, str):
                items: list[Any] = list(reversed(seq))
            elif isinstance(seq, (list, tuple)):
                items = list(reversed(seq))
            elif isinstance(seq, dict):
                items = list(reversed(list(seq.keys())))
            else:
                raise PTDTypeError(f"'{type(seq).__name__}' object is not iterable")

            for elem in items:
                self._tick()
                self._assign_name(stmt.target, elem, frame, is_local=stmt.is_local)
                try:
                    self._exec_block(stmt.body, frame)
                except _BreakSignal:
                    break
                except _ContinueSignal:
                    continue
            return

        raise PTDRuntimeError(f"Unknown statement node: {type(stmt).__name__}")

    def _assign_single_target(
        self, target: Name | Subscript, val: Any, frame: Frame, is_local: bool
    ) -> None:
        if isinstance(target, Name):
            self._assign_name(target.id, val, frame, is_local=is_local)
            return
        if isinstance(target, Subscript):
            container = self._resolve_lvalue_container(target.obj, frame)
            idx = self._eval(target.index, frame)
            self._set_subscript(container, idx, val)
            return
        raise PTDRuntimeError(f"Invalid assignment target node: {type(target).__name__}")

    # -------------------------------------------------------------------------
    # Indexing & Slicing (Rule D4: 1-Based Indexing & Inclusive Slicing)
    # -------------------------------------------------------------------------

    def _to_py_index(self, seq_len: int, idx: Any) -> int:
        if not _is_int(idx):
            raise PTDTypeError(f"Sequence index must be int, got '{type(idx).__name__}'")
        if idx < 1 or idx > seq_len:
            raise PTDIndexError(
                f"Index {idx} out of 1-based bounds [1, {seq_len}]"
            )
        return idx - 1

    def _get_subscript_raw(self, container: Any, idx: Any) -> Any:
        if isinstance(container, (list, tuple, str)):
            py_idx = self._to_py_index(len(container), idx)
            return container[py_idx]
        if isinstance(container, dict):
            _check_hashable(idx)
            # Bool-aware dict lookup
            for k, v in container.items():
                if strict_equal(k, idx):
                    return v
            raise PTDKeyError(f"Key not found: {idx!r}")
        raise PTDTypeError(f"'{type(container).__name__}' object is not subscriptable")

    def _set_subscript(self, container: Any, idx: Any, val: Any) -> None:
        copied = _copy_val(val)
        if isinstance(container, list):
            py_idx = self._to_py_index(len(container), idx)
            container[py_idx] = copied
            return
        if isinstance(container, dict):
            _check_hashable(idx)
            # Update existing bool-aware matching key if present
            for k in list(container.keys()):
                if strict_equal(k, idx):
                    container[k] = copied
                    return
            container[_copy_val(idx)] = copied
            return
        raise PTDTypeError(f"'{type(container).__name__}' object does not support item assignment")

    def _eval_slice(
        self,
        obj: Any,
        start_val: Any,
        stop_val: Any,
        step_val: Any,
    ) -> Any:
        if not isinstance(obj, (list, tuple, str)):
            raise PTDTypeError(f"'{type(obj).__name__}' object is not sliceable")
        length = len(obj)

        if step_val is None:
            step = 1
        else:
            if not _is_int(step_val):
                raise PTDTypeError("Slice step must be an int")
            step = step_val
            if step == 0:
                raise PTDValueError("Slice step cannot be zero")

        if start_val is not None and not _is_int(start_val):
            raise PTDTypeError("Slice start must be an int")
        if stop_val is not None and not _is_int(stop_val):
            raise PTDTypeError("Slice stop must be an int")

        if step > 0:
            a = 1 if start_val is None else start_val
            b = length if stop_val is None else stop_val
            if a > b:
                if start_val is not None and a < 1:
                    raise PTDIndexError(f"Slice start {a} out of 1-based bounds")
                if stop_val is not None and b > length:
                    raise PTDIndexError(f"Slice stop {b} out of 1-based bounds")
                return "" if isinstance(obj, str) else ([] if isinstance(obj, list) else ())
            if a < 1 or b > length:
                raise PTDIndexError(
                    f"Slice [{a}:{b}] out of 1-based bounds [1, {length}]"
                )
            indices = range(a - 1, b, step)
        else:
            a = length if start_val is None else start_val
            b = 1 if stop_val is None else stop_val
            if a < b:
                if start_val is not None and a > length:
                    raise PTDIndexError(f"Slice start {a} out of 1-based bounds")
                if stop_val is not None and b < 1:
                    raise PTDIndexError(f"Slice stop {b} out of 1-based bounds")
                return "" if isinstance(obj, str) else ([] if isinstance(obj, list) else ())
            if b < 1 or a > length:
                raise PTDIndexError(
                    f"Slice [{a}:{b}:{step}] out of 1-based bounds [1, {length}]"
                )
            indices = range(a - 1, b - 2, step)

        if isinstance(obj, str):
            return "".join(obj[i] for i in indices)
        if isinstance(obj, list):
            return [_copy_val(obj[i]) for i in indices]
        return tuple(_copy_val(obj[i]) for i in indices)

    # -------------------------------------------------------------------------
    # Expression Evaluation
    # -------------------------------------------------------------------------

    def _eval(self, node: ASTNode, frame: Frame) -> Any:
        self._tick()

        if isinstance(node, Literal):
            return node.value

        if isinstance(node, Name):
            owner = frame.find_frame(node.id)
            if owner is not None:
                val = owner.values[node.id]
                if isinstance(val, _Thunk):
                    return self._force_thunk(val)
                return _copy_val(val)
            if node.id in self.builtins:
                return self.builtins[node.id]
            raise PTDNameError(f"Name '{node.id}' is not defined")

        if isinstance(node, ListLiteral):
            return [_copy_val(self._eval(el, frame)) for el in node.elements]

        if isinstance(node, TupleLiteral):
            return tuple(_copy_val(self._eval(el, frame)) for el in node.elements)

        if isinstance(node, DictLiteral):
            out: dict[Any, Any] = {}
            for k_node, v_node in node.items:
                k = self._eval(k_node, frame)
                _check_hashable(k)
                v = self._eval(v_node, frame)
                out[_copy_val(k)] = _copy_val(v)
            return out

        if isinstance(node, UnaryOp):
            operand = self._eval(node.operand, frame)
            if node.op == "not":
                return not bool(operand)
            if node.op == "-":
                if not _is_number(operand):
                    raise PTDTypeError(f"bad operand type for unary -: '{type(operand).__name__}'")
                return -operand
            if node.op == "+":
                if not _is_number(operand):
                    raise PTDTypeError(f"bad operand type for unary +: '{type(operand).__name__}'")
                return +operand
            raise PTDRuntimeError(f"Unknown unary operator: {node.op!r}")

        if isinstance(node, BinOp):
            left = self._eval(node.left, frame)
            right = self._eval(node.right, frame)
            return self._apply_binop(node.op, left, right)

        if isinstance(node, BoolOp):
            left = self._eval(node.left, frame)
            if node.op == "and":
                return left if not bool(left) else self._eval(node.right, frame)
            if node.op == "or":
                return left if bool(left) else self._eval(node.right, frame)
            raise PTDRuntimeError(f"Unknown bool operator: {node.op!r}")

        if isinstance(node, CompareOp):
            left = self._eval(node.left, frame)
            right = self._eval(node.right, frame)
            return self._apply_compare(node.op, left, right)

        if isinstance(node, Subscript):
            container = self._eval(node.obj, frame)
            idx = self._eval(node.index, frame)
            return _copy_val(self._get_subscript_raw(container, idx))

        if isinstance(node, Slice):
            obj = self._eval(node.obj, frame)
            s_val = None if node.start is None else self._eval(node.start, frame)
            e_val = None if node.stop is None else self._eval(node.stop, frame)
            st_val = None if node.step is None else self._eval(node.step, frame)
            return self._eval_slice(obj, s_val, e_val, st_val)

        if isinstance(node, Attr):
            # Bind methods onto the live lvalue container for mutating methods (Rule D2 + D4)
            return self._eval_attr(node, frame)

        if isinstance(node, Call):
            return self._eval_call(node, frame)

        raise PTDRuntimeError(f"Unknown expression node: {type(node).__name__}")

    def _apply_binop(self, op: str, left: Any, right: Any) -> Any:
        if op == "+":
            if _is_number(left) and _is_number(right):
                return left + right
            if isinstance(left, str) and isinstance(right, str):
                return left + right
            if isinstance(left, list) and isinstance(right, list):
                return [_copy_val(x) for x in left] + [_copy_val(x) for x in right]
            if isinstance(left, tuple) and isinstance(right, tuple):
                return tuple(_copy_val(x) for x in left) + tuple(_copy_val(x) for x in right)
            raise PTDTypeError(
                f"unsupported operand type(s) for +: '{type(left).__name__}' and '{type(right).__name__}'"
            )

        if op == "-":
            if _is_number(left) and _is_number(right):
                return left - right
            raise PTDTypeError(
                f"unsupported operand type(s) for -: '{type(left).__name__}' and '{type(right).__name__}'"
            )

        if op == "*":
            if _is_number(left) and _is_number(right):
                return left * right
            if isinstance(left, str) and _is_int(right):
                return left * right
            if _is_int(left) and isinstance(right, str):
                return left * right
            if isinstance(left, list) and _is_int(right):
                if right <= 0:
                    return []
                out: list[Any] = []
                for _ in range(right):
                    out.extend(_copy_val(x) for x in left)
                return out
            if _is_int(left) and isinstance(right, list):
                if left <= 0:
                    return []
                out = []
                for _ in range(left):
                    out.extend(_copy_val(x) for x in right)
                return out
            raise PTDTypeError(
                f"unsupported operand type(s) for *: '{type(left).__name__}' and '{type(right).__name__}'"
            )

        if op == "/":
            # Rule D1: `/` is integer floor division
            if not (_is_number(left) and _is_number(right)):
                raise PTDTypeError(
                    f"unsupported operand type(s) for /: '{type(left).__name__}' and '{type(right).__name__}'"
                )
            if right == 0:
                raise PTDZeroDivError("Division by zero")
            if _is_int(left) and _is_int(right):
                return left // right
            return int(math.floor(left / right))

        if op == "%":
            if not (_is_number(left) and _is_number(right)):
                raise PTDTypeError(
                    f"unsupported operand type(s) for %: '{type(left).__name__}' and '{type(right).__name__}'"
                )
            if right == 0:
                raise PTDZeroDivError("Modulo by zero")
            return left % right

        raise PTDRuntimeError(f"Unknown binary operator: {op!r}")

    def _apply_compare(self, op: str, left: Any, right: Any) -> bool:
        if op == "==":
            return strict_equal(left, right)
        if op == "!=":
            return not strict_equal(left, right)
        if op == "is":
            if left is None or right is None or isinstance(left, bool) or isinstance(right, bool):
                return left is right
            return strict_equal(left, right)
        if op == "is not":
            return not self._apply_compare("is", left, right)
        if op in ("in", "not in"):
            if isinstance(right, str):
                if not isinstance(left, str):
                    raise PTDTypeError(f"'in <string>' requires string as left operand, not '{type(left).__name__}'")
                found = left in right
            elif isinstance(right, (list, tuple)):
                found = any(strict_equal(left, el) for el in right)
            elif isinstance(right, dict):
                found = any(strict_equal(left, k) for k in right.keys())
            else:
                raise PTDTypeError(f"argument of type '{type(right).__name__}' is not iterable")
            return found if op == "in" else not found

        # Ordering comparisons: reject bool vs number
        if isinstance(left, bool) or isinstance(right, bool):
            raise PTDTypeError(
                f"'{op}' not supported between '{type(left).__name__}' and '{type(right).__name__}'"
            )
        try:
            if op == "<":
                return bool(left < right)
            if op == "<=":
                return bool(left <= right)
            if op == ">":
                return bool(left > right)
            if op == ">=":
                return bool(left >= right)
        except TypeError as exc:
            raise PTDTypeError(str(exc)) from exc
        raise PTDRuntimeError(f"Unknown comparison operator: {op!r}")

    # -------------------------------------------------------------------------
    # Attributes & Methods (Rule D4 Value-Copy + In-Place on Variable Binding)
    # -------------------------------------------------------------------------

    def _eval_attr(self, node: Attr, frame: Frame) -> _BoundMethod:
        mutating_methods = {"append", "pop"}
        if node.name in mutating_methods:
            obj = self._resolve_lvalue_container(node.obj, frame)
        else:
            obj = self._eval(node.obj, frame)

        if isinstance(obj, list):
            if node.name == "append":
                def m_append(args: list[Any], kwargs: dict[str, Any]) -> None:
                    self._check_no_kwargs("list.append", kwargs)
                    if len(args) != 1:
                        raise PTDTypeError(f"list.append() takes exactly 1 argument ({len(args)} given)")
                    obj.append(_copy_val(args[0]))
                    return None
                return _BoundMethod(obj=obj, name="append", fn=m_append)

            if node.name == "pop":
                def m_pop(args: list[Any], kwargs: dict[str, Any]) -> Any:
                    self._check_no_kwargs("list.pop", kwargs)
                    if len(args) == 0:
                        if not obj:
                            raise PTDIndexError("pop from empty list")
                        return _copy_val(obj.pop())
                    if len(args) == 1:
                        py_idx = self._to_py_index(len(obj), args[0])
                        return _copy_val(obj.pop(py_idx))
                    raise PTDTypeError(f"list.pop() expected at most 1 argument, got {len(args)}")
                return _BoundMethod(obj=obj, name="pop", fn=m_pop)

            if node.name == "copy":
                def m_lcopy(args: list[Any], kwargs: dict[str, Any]) -> list[Any]:
                    self._check_no_kwargs("list.copy", kwargs)
                    if args:
                        raise PTDTypeError("list.copy() takes no arguments")
                    return _copy_val(obj)
                return _BoundMethod(obj=obj, name="copy", fn=m_lcopy)

        if isinstance(obj, dict):
            if node.name == "get":
                def m_get(args: list[Any], kwargs: dict[str, Any]) -> Any:
                    self._check_no_kwargs("dict.get", kwargs)
                    if len(args) not in (1, 2):
                        raise PTDTypeError(f"dict.get() expected 1 or 2 arguments, got {len(args)}")
                    key = args[0]
                    default = None if len(args) == 1 else args[1]
                    _check_hashable(key)
                    for k, v in obj.items():
                        if strict_equal(k, key):
                            return _copy_val(v)
                    return _copy_val(default)
                return _BoundMethod(obj=obj, name="get", fn=m_get)

            if node.name == "keys":
                def m_keys(args: list[Any], kwargs: dict[str, Any]) -> list[Any]:
                    self._check_no_kwargs("dict.keys", kwargs)
                    if args:
                        raise PTDTypeError("dict.keys() takes no arguments")
                    return [_copy_val(k) for k in obj.keys()]
                return _BoundMethod(obj=obj, name="keys", fn=m_keys)

            if node.name == "values":
                def m_values(args: list[Any], kwargs: dict[str, Any]) -> list[Any]:
                    self._check_no_kwargs("dict.values", kwargs)
                    if args:
                        raise PTDTypeError("dict.values() takes no arguments")
                    return [_copy_val(v) for v in obj.values()]
                return _BoundMethod(obj=obj, name="values", fn=m_values)

            if node.name == "items":
                def m_items(args: list[Any], kwargs: dict[str, Any]) -> list[tuple[Any, Any]]:
                    self._check_no_kwargs("dict.items", kwargs)
                    if args:
                        raise PTDTypeError("dict.items() takes no arguments")
                    return [(_copy_val(k), _copy_val(v)) for k, v in obj.items()]
                return _BoundMethod(obj=obj, name="items", fn=m_items)

            if node.name == "pop":
                def m_dpop(args: list[Any], kwargs: dict[str, Any]) -> Any:
                    self._check_no_kwargs("dict.pop", kwargs)
                    if len(args) not in (1, 2):
                        raise PTDTypeError(f"dict.pop() expected 1 or 2 arguments, got {len(args)}")
                    key = args[0]
                    _check_hashable(key)
                    for k in list(obj.keys()):
                        if strict_equal(k, key):
                            return _copy_val(obj.pop(k))
                    if len(args) == 2:
                        return _copy_val(args[1])
                    raise PTDKeyError(f"Key not found: {key!r}")
                return _BoundMethod(obj=obj, name="pop", fn=m_dpop)

            if node.name == "copy":
                def m_dcopy(args: list[Any], kwargs: dict[str, Any]) -> dict[Any, Any]:
                    self._check_no_kwargs("dict.copy", kwargs)
                    if args:
                        raise PTDTypeError("dict.copy() takes no arguments")
                    return _copy_val(obj)
                return _BoundMethod(obj=obj, name="copy", fn=m_dcopy)

        if isinstance(obj, str):
            if node.name == "split":
                def m_split(args: list[Any], kwargs: dict[str, Any]) -> list[str]:
                    self._check_no_kwargs("str.split", kwargs)
                    if len(args) == 0:
                        return obj.split()
                    if len(args) == 1:
                        sep = args[0]
                        if not isinstance(sep, str):
                            raise PTDTypeError("str.split() separator must be a string")
                        return list(obj) if sep == "" else obj.split(sep)
                    raise PTDTypeError(f"str.split() expected at most 1 argument, got {len(args)}")
                return _BoundMethod(obj=obj, name="split", fn=m_split)

            if node.name == "join":
                def m_join(args: list[Any], kwargs: dict[str, Any]) -> str:
                    self._check_no_kwargs("str.join", kwargs)
                    if len(args) != 1 or not isinstance(args[0], (list, tuple)):
                        raise PTDTypeError("str.join() expected a sequence of strings")
                    for s in args[0]:
                        if not isinstance(s, str):
                            raise PTDTypeError("str.join() sequence item must be str")
                    return obj.join(args[0])
                return _BoundMethod(obj=obj, name="join", fn=m_join)

            if node.name in ("lower", "upper", "strip"):
                def m_str_noarg(args: list[Any], kwargs: dict[str, Any], _m: str = node.name) -> str:
                    self._check_no_kwargs(f"str.{_m}", kwargs)
                    if args:
                        raise PTDTypeError(f"str.{_m}() takes no arguments")
                    return getattr(obj, _m)()
                return _BoundMethod(obj=obj, name=node.name, fn=m_str_noarg)

        raise PTDTypeError(f"'{type(obj).__name__}' object has no attribute '{node.name}'")

    # -------------------------------------------------------------------------
    # Function Calls (Rule D2 Dynamic Frame + Rule D3 Call-by-Name Thunks)
    # -------------------------------------------------------------------------

    def _eval_call(self, call: Call, caller_frame: Frame) -> Any:
        callee = self._eval(call.func, caller_frame)

        if isinstance(callee, _UserFunction):
            return self._invoke_user_call_by_name(callee, call.args, call.kwargs, caller_frame)

        # Built-ins, types, and methods evaluate arguments eagerly left-to-right
        eval_args = [_copy_val(self._eval(a, caller_frame)) for a in call.args]
        eval_kwargs = {k: _copy_val(self._eval(v, caller_frame)) for k, v in call.kwargs}

        if isinstance(callee, _BuiltinFunc):
            return _copy_val(callee.fn(eval_args, eval_kwargs))
        if isinstance(callee, _BuiltinType):
            return _copy_val(callee.ctor(eval_args, eval_kwargs))
        if isinstance(callee, _BoundMethod):
            return _copy_val(callee.fn(eval_args, eval_kwargs))

        raise PTDTypeError(f"'{type(callee).__name__}' object is not callable")

    def _invoke_user_call_by_name(
        self,
        fn: _UserFunction,
        arg_nodes: list[ASTNode],
        kwarg_nodes: list[tuple[str, ASTNode]],
        caller_frame: Frame,
    ) -> Any:
        """Invoke a user function with Rule D2 dynamic caller frame and Rule D3 thunks."""
        self.depth += 1
        if self.depth > self.max_depth:
            self.depth -= 1
            raise PTDRecursionError(f"Maximum recursion depth ({self.max_depth}) exceeded")

        try:
            callee_frame = Frame(parent=caller_frame, name=fn.name)
            param_names = [p[0] for p in fn.params]
            if len(arg_nodes) > len(param_names):
                raise PTDTypeError(
                    f"{fn.name}() takes {len(param_names)} positional arguments but {len(arg_nodes)} were given"
                )

            bound: set[str] = set()
            for p_name, expr_node in zip(param_names, arg_nodes):
                callee_frame.values[p_name] = _Thunk(expr=expr_node, eval_frame=caller_frame)
                bound.add(p_name)

            for k, expr_node in kwarg_nodes:
                if k not in param_names:
                    raise PTDTypeError(f"{fn.name}() got an unexpected keyword argument '{k}'")
                if k in bound:
                    raise PTDTypeError(f"{fn.name}() got multiple values for argument '{k}'")
                callee_frame.values[k] = _Thunk(expr=expr_node, eval_frame=caller_frame)
                bound.add(k)

            for p_name, default_val in fn.params:
                if p_name not in bound:
                    if default_val is _NO_DEFAULT:
                        raise PTDTypeError(f"{fn.name}() missing required argument: '{p_name}'")
                    callee_frame.values[p_name] = _copy_val(default_val)

            try:
                self._exec_block(fn.body, callee_frame)
            except _ReturnSignal as ret:
                return _copy_val(ret.value)
            return None
        finally:
            self.depth -= 1

    def invoke_entrypoint(
        self,
        fn: _UserFunction,
        eager_args: Sequence[Any],
        global_frame: Frame,
    ) -> Any:
        """Invoke top-level entrypoint with Python-supplied eager test arguments."""
        self.depth += 1
        if self.depth > self.max_depth:
            self.depth -= 1
            raise PTDRecursionError(f"Maximum recursion depth ({self.max_depth}) exceeded")
        try:
            callee_frame = Frame(parent=global_frame, name=fn.name)
            param_names = [p[0] for p in fn.params]
            if len(eager_args) > len(param_names):
                raise PTDTypeError(
                    f"{fn.name}() takes {len(param_names)} positional arguments but {len(eager_args)} were given"
                )
            for p_name, val in zip(param_names, eager_args):
                callee_frame.values[p_name] = _copy_val(val)
            for idx in range(len(eager_args), len(fn.params)):
                p_name, default_val = fn.params[idx]
                if default_val is _NO_DEFAULT:
                    raise PTDTypeError(f"{fn.name}() missing required argument: '{p_name}'")
                callee_frame.values[p_name] = _copy_val(default_val)
            try:
                self._exec_block(fn.body, callee_frame)
            except _ReturnSignal as ret:
                return _copy_val(ret.value)
            return None
        finally:
            self.depth -= 1


# =============================================================================
# Public API
# =============================================================================


def _run_parsed_with_stats(
    program: Program,
    func_name: str,
    args: Sequence[Any],
    max_steps: int = 200_000,
    max_depth: int = 200,
) -> tuple[Any, int]:
    old_limit = sys.getrecursionlimit()
    needed_limit = max(2000, max_depth * 14 + 500)
    raised = False
    if old_limit < needed_limit:
        sys.setrecursionlimit(needed_limit)
        raised = True
    try:
        evaluator = Evaluator(max_steps=max_steps, max_depth=max_depth)
        global_frame = evaluator.exec_program(program)
        if func_name not in global_frame.values:
            raise PTDNameError(f"Function '{func_name}' is not defined")
        fn = global_frame.values[func_name]
        if not isinstance(fn, _UserFunction):
            raise PTDTypeError(f"'{func_name}' is not a user-defined function")
        copied_args = [copy.deepcopy(a) for a in args]
        result = evaluator.invoke_entrypoint(fn, copied_args, global_frame)
        return result, evaluator.steps
    except RecursionError as exc:
        raise PTDRecursionError(f"Maximum recursion depth ({max_depth}) exceeded") from exc
    finally:
        if raised:
            try:
                sys.setrecursionlimit(old_limit)
            except RecursionError:
                pass


def run_function_with_stats(
    source: str,
    func_name: str,
    args: Sequence[Any],
    max_steps: int = 200_000,
    max_depth: int = 200,
) -> tuple[Any, int]:
    """Parse and run `func_name(*args)` returning `(result, steps_executed)`."""
    program = parse(source)
    return _run_parsed_with_stats(
        program=program,
        func_name=func_name,
        args=args,
        max_steps=max_steps,
        max_depth=max_depth,
    )


def run_function(
    source: str,
    func_name: str,
    args: Sequence[Any],
    max_steps: int = 200_000,
    max_depth: int = 200,
) -> Any:
    """Parse and run `func_name(*args)` in PotetoThon-Deep."""
    result, _ = run_function_with_stats(
        source=source,
        func_name=func_name,
        args=args,
        max_steps=max_steps,
        max_depth=max_depth,
    )
    return result


def evaluate_tests(
    source: str,
    tests: Sequence[tuple[tuple[Any, ...], Any]],
    func_name: str = "solve",
    max_steps: int = 200_000,
    max_depth: int = 200,
) -> dict[str, Any]:
    """Evaluate PotetoThon-Deep source against a sequence of `(args_tuple, expected)` tests.

    Returns a dictionary matching Study 01's exact schema:
      {
        "passed": bool,
        "num_passed": int,
        "num_total": int,
        "error_type": str | None,
        "error_message": str | None,
        "first_failure": dict | None,
      }
    """
    num_total = len(tests)
    try:
        program = parse(source)
    except PotetoThonDeepError as exc:
        err_type = type(exc).__name__
        err_msg = str(exc)
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": num_total,
            "error_type": err_type,
            "error_message": err_msg,
            "first_failure": {
                "test_index": 0,
                "args": None,
                "expected": None,
                "actual": None,
                "error_type": err_type,
                "error_message": err_msg,
            },
        }

    if num_total == 0:
        try:
            ev = Evaluator(max_steps=max_steps, max_depth=max_depth)
            gframe = ev.exec_program(program)
            if func_name not in gframe.values:
                raise PTDNameError(f"Function '{func_name}' is not defined")
            if not isinstance(gframe.values[func_name], _UserFunction):
                raise PTDTypeError(f"'{func_name}' is not callable")
        except PotetoThonDeepError as exc:
            err_type = type(exc).__name__
            err_msg = str(exc)
            return {
                "passed": False,
                "num_passed": 0,
                "num_total": 0,
                "error_type": err_type,
                "error_message": err_msg,
                "first_failure": {
                    "test_index": 0,
                    "args": None,
                    "expected": None,
                    "actual": None,
                    "error_type": err_type,
                    "error_message": err_msg,
                },
            }
        return {
            "passed": True,
            "num_passed": 0,
            "num_total": 0,
            "error_type": None,
            "error_message": None,
            "first_failure": None,
        }

    num_passed = 0
    first_failure: dict[str, Any] | None = None

    for idx, (args, expected) in enumerate(tests):
        try:
            actual, _ = _run_parsed_with_stats(
                program=program,
                func_name=func_name,
                args=args,
                max_steps=max_steps,
                max_depth=max_depth,
            )
        except PotetoThonDeepError as exc:
            if first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "args": args,
                    "expected": expected,
                    "actual": None,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
            continue

        if strict_equal(actual, expected):
            num_passed += 1
        elif first_failure is None:
            first_failure = {
                "test_index": idx,
                "args": args,
                "expected": expected,
                "actual": actual,
                "error_type": "WrongAnswer",
                "error_message": f"Expected {expected!r}, got {actual!r}",
            }

    passed = num_passed == num_total
    return {
        "passed": passed,
        "num_passed": num_passed,
        "num_total": num_total,
        "error_type": None if passed else first_failure["error_type"],  # type: ignore[index]
        "error_message": None if passed else first_failure["error_message"],  # type: ignore[index]
        "first_failure": first_failure,
    }


__all__ = [
    "PotetoThonDeepError",
    "PTDParseError",
    "PTDRuntimeError",
    "PTDIndexError",
    "PTDKeyError",
    "PTDNameError",
    "PTDTypeError",
    "PTDZeroDivError",
    "PTDValueError",
    "PTDStepLimitError",
    "PTDRecursionError",
    "Program",
    "Token",
    "tokenize",
    "parse",
    "run_function",
    "run_function_with_stats",
    "evaluate_tests",
    "strict_equal",
]
