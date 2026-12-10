"""PotetoThon interpreter supporting three modes: 'full', 'syntax_only', and 'semantics_only'.

Rules summary:
  Syntax / operator inversions (active in 'full' and 'syntax_only'):
    - P3: Left-to-right assignment (`expr = target`, target must be Name or Subscript)
    - P4: Swapped `/` (floor div) <-> `//` (float div) and `%` (power) <-> `**` (modulo)

  Semantic inversions (active in 'full' and 'semantics_only'):
    - P1: 1-based indexing (0 and negative invalid), 1-based inclusive slicing, inclusive range()
    - P2: Inverted `if`/`elif`/`else`/`while` polarity (executes when FALSY)
    - P5: Reversed list methods (`.append` front / `.push` back, `.pop` front / `.pop_back` back)
          and descending default `sorted(xs)` (`asc=True` for ascending)
    - P6: Reverse `for` loop iteration (last-to-first; `reversed(seq)` for front-to-back)
    - P7: Reversed `+` concatenation for strings and lists (`a + b` -> `b` then `a`)

Public API:
  - parse(source: str, mode: str = "full") -> Program
  - run_function(source: str, func_name: str, args: Sequence[Any],
                 mode: str = "full", max_steps: int = 300_000, max_depth: int = 500) -> Any
  - evaluate_tests(source: str, tests: Sequence[tuple[tuple[Any, ...], Any]],
                   func_name: str = "solve", mode: str = "full",
                   max_steps: int = 300_000) -> dict[str, Any]
"""

from __future__ import annotations

import copy
import math
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

VALID_MODES: tuple[str, ...] = ("full", "syntax_only", "semantics_only")


# =============================================================================
# Exceptions
# =============================================================================


class PotetoThonError(Exception):
    """Base exception for all PotetoThon parse and runtime errors."""


class PTParseError(PotetoThonError):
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


class PTRuntimeError(PotetoThonError):
    """Base class for PotetoThon runtime errors."""


class PTIndexError(PTRuntimeError):
    """Sequence index or slice out of bounds (including 0/negative under Rule P1)."""


class PTKeyError(PTRuntimeError):
    """Missing dictionary key."""


class PTNameError(PTRuntimeError):
    """Undefined variable or function name."""


class PTTypeError(PTRuntimeError):
    """Invalid operand type, argument count/type, or unsupported attribute/operation."""


class PTZeroDivError(PTRuntimeError):
    """Division or modulo by zero."""


class PTValueError(PTRuntimeError):
    """Operation received an argument of the right type but inappropriate value."""


class PTStepLimitError(PTRuntimeError):
    """Execution exceeded the configured step budget."""


class PTRecursionError(PTRuntimeError):
    """Call stack exceeded the configured maximum recursion depth."""


# =============================================================================
# Mode Validation & Strict Equality Helper
# =============================================================================


def _validate_mode(mode: str) -> tuple[bool, bool]:
    """Validate mode and return (use_syntax_inversions, use_semantic_inversions)."""
    if mode not in VALID_MODES:
        raise ValueError(
            f"Invalid PotetoThon mode {mode!r}; expected one of {VALID_MODES}"
        )
    use_syntax = mode in ("full", "syntax_only")
    use_semantics = mode in ("full", "semantics_only")
    return use_syntax, use_semantics


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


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
        # Match keys with bool-awareness so {True: 1} != {1: 1}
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


# =============================================================================
# Lexer (Indentation-Aware)
# =============================================================================

KEYWORDS: dict[str, str] = {
    "def": "DEF",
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
    "PLUS_EQ": "+=",
    "MINUS_EQ": "-=",
    "STAR_EQ": "*=",
    "SLASH_EQ": "/=",
    "DSLASH_EQ": "//=",
    "PERCENT_EQ": "%=",
    "DSTAR_EQ": "**=",
}

_THREE_CHAR_OPS: dict[str, str] = {
    "**=": "DSTAR_EQ",
    "//=": "DSLASH_EQ",
}

_TWO_CHAR_OPS: dict[str, str] = {
    "**": "DSTAR",
    "//": "DSLASH",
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
    """Lex PotetoThon source into tokens including INDENT, DEDENT, NEWLINE, and EOF."""
    src = source.replace("\r\n", "\n").replace("\r", "\n")
    n = len(src)
    pos = 0
    line = 1
    col = 1

    tokens: list[Token] = []
    indent_stack: list[int] = [0]
    indent_char: str | None = None  # enforce no mixing tabs & spaces across file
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
        nonlocal pos, line, col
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
                raise PTParseError(
                    "Unterminated string literal",
                    line=start_line,
                    col=start_col,
                    tag="LEX_ERROR",
                )
            if ch == "\\":
                if raw:
                    if pos + 1 < n:
                        nxt = src[pos + 1]
                        if nxt == quote or nxt == "\\":
                            chars.append("\\")
                            chars.append(nxt)
                            advance(2)
                            continue
                    chars.append("\\")
                    advance(1)
                    continue
                advance(1)
                if pos >= n:
                    raise PTParseError(
                        "Unterminated string escape",
                        line=start_line,
                        col=start_col,
                        tag="LEX_ERROR",
                    )
                esc = src[pos]
                advance(1)
                if esc == "n":
                    chars.append("\n")
                elif esc == "t":
                    chars.append("\t")
                elif esc == "r":
                    chars.append("\r")
                elif esc == "\\":
                    chars.append("\\")
                elif esc == "'":
                    chars.append("'")
                elif esc == '"':
                    chars.append('"')
                elif esc == "0":
                    chars.append("\0")
                elif esc == "a":
                    chars.append("\a")
                elif esc == "b":
                    chars.append("\b")
                elif esc == "f":
                    chars.append("\f")
                elif esc == "v":
                    chars.append("\v")
                elif esc == "\n":
                    pass  # escaped newline inside string
                elif esc == "x":
                    hex_str = src[pos : pos + 2]
                    if len(hex_str) != 2 or not all(
                        c in "0123456789abcdefABCDEF" for c in hex_str
                    ):
                        raise PTParseError(
                            "Invalid \\x escape sequence",
                            line=line,
                            col=col,
                            tag="LEX_ERROR",
                        )
                    advance(2)
                    chars.append(chr(int(hex_str, 16)))
                elif esc == "u":
                    hex_str = src[pos : pos + 4]
                    if len(hex_str) != 4 or not all(
                        c in "0123456789abcdefABCDEF" for c in hex_str
                    ):
                        raise PTParseError(
                            "Invalid \\u escape sequence",
                            line=line,
                            col=col,
                            tag="LEX_ERROR",
                        )
                    advance(4)
                    chars.append(chr(int(hex_str, 16)))
                else:
                    chars.append("\\")
                    chars.append(esc)
            else:
                chars.append(ch)
                advance(1)

        raise PTParseError(
            "Unterminated string literal",
            line=start_line,
            col=start_col,
            tag="LEX_ERROR",
        )

    while pos < n:
        # Handle indentation at start of logical line when not inside brackets
        if at_line_start and bracket_depth == 0:
            ws_start = pos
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

            # Skip blank lines and comment-only lines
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
                raise PTParseError(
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
                    raise PTParseError(
                        "Inconsistent use of tabs and spaces in indentation",
                        line=ws_line,
                        col=1,
                        tag="INDENT_ERROR",
                    )

            _ = ws_start
            cur_indent = indent_stack[-1]
            if indent > cur_indent:
                indent_stack.append(indent)
                tokens.append(Token("INDENT", indent, ws_line, 1))
            elif indent < cur_indent:
                while indent_stack and indent_stack[-1] > indent:
                    indent_stack.pop()
                    tokens.append(Token("DEDENT", indent, ws_line, 1))
                if not indent_stack or indent_stack[-1] != indent:
                    raise PTParseError(
                        "Unindent does not match any outer indentation level",
                        line=ws_line,
                        col=1,
                        tag="INDENT_ERROR",
                    )
            at_line_start = False

        if pos >= n:
            break

        ch = src[pos]

        # Horizontal whitespace inside line
        if ch in (" ", "\t"):
            advance(1)
            continue

        # Explicit line continuation with backslash
        if ch == "\\":
            if pos + 1 < n and src[pos + 1] == "\n":
                advance(2)
                continue
            raise PTParseError(
                "Unexpected character '\\' (line continuation must be followed immediately by newline)",
                line=line,
                col=col,
                tag="LEX_ERROR",
            )

        # Comments
        if ch == "#":
            while pos < n and src[pos] != "\n":
                advance(1)
            continue

        # Newline
        if ch == "\n":
            nl_line, nl_col = line, col
            advance(1)
            if bracket_depth == 0:
                if tokens and tokens[-1].kind not in ("NEWLINE", "INDENT", "DEDENT"):
                    tokens.append(Token("NEWLINE", "\n", nl_line, nl_col))
                at_line_start = True
            continue

        # String literal
        if ch in ("'", '"'):
            s_line, s_col = line, col
            val = read_string(ch, raw=False, start_line=s_line, start_col=s_col)
            tokens.append(Token("STRING", val, s_line, s_col))
            continue

        # Number literal (int or float, including .5 and scientific notation 1e9)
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
                    # Treat as float if followed by digit or non-identifier char
                    nxt_ch = src[pos + 1] if pos + 1 < n else ""
                    if nxt_ch.isdigit() or (not nxt_ch.isalpha() and nxt_ch != "_"):
                        is_float = True
                        advance(1)
                        while pos < n and (src[pos].isdigit() or src[pos] == "_"):
                            advance(1)
            # Scientific notation exponent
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
                if is_float:
                    tokens.append(Token("NUMBER", float(raw_num), num_line, num_col))
                else:
                    tokens.append(Token("NUMBER", int(raw_num), num_line, num_col))
            except ValueError as exc:
                raise PTParseError(
                    f"Invalid numeric literal {raw_num!r}",
                    line=num_line,
                    col=num_col,
                    tag="LEX_ERROR",
                ) from exc
            continue

        # Identifiers, keywords, and string prefixes (f"...", r"...")
        if ch.isalpha() or ch == "_":
            id_line, id_col = line, col
            start = pos
            while pos < n and (src[pos].isalnum() or src[pos] == "_"):
                advance(1)
            word = src[start:pos]
            if pos < n and src[pos] in ("'", '"') and word in ("f", "F", "rf", "fr", "RF", "FR", "r", "R", "b", "B"):
                if "f" in word.lower():
                    raise PTParseError(
                        "f-strings are not supported in PotetoThon; use str() and '+' instead",
                        line=id_line,
                        col=id_col,
                        tag="UNSUPPORTED_SYNTAX",
                    )
                if "b" in word.lower():
                    raise PTParseError(
                        "Byte string literals are not supported in PotetoThon",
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

        # Multi-char operators (3-char then 2-char)
        op_line, op_col = line, col
        three = src[pos : pos + 3]
        if three in _THREE_CHAR_OPS:
            tokens.append(Token(_THREE_CHAR_OPS[three], three, op_line, op_col))
            advance(3)
            continue

        two = src[pos : pos + 2]
        if two == ":=":
            raise PTParseError(
                "Walrus operator ':=' is not supported in PotetoThon",
                line=op_line,
                col=op_col,
                tag="UNSUPPORTED_SYNTAX",
            )
        if two in _TWO_CHAR_OPS:
            tokens.append(Token(_TWO_CHAR_OPS[two], two, op_line, op_col))
            advance(2)
            continue

        # Single-char operators & delimiters
        if ch in _ONE_CHAR_OPS:
            kind = _ONE_CHAR_OPS[ch]
            if ch in ("(", "[", "{"):
                bracket_depth += 1
            elif ch in (")", "]", "}"):
                bracket_depth -= 1
                if bracket_depth < 0:
                    raise PTParseError(
                        f"Unmatched closing bracket {ch!r}",
                        line=op_line,
                        col=op_col,
                        tag="LEX_ERROR",
                    )
            tokens.append(Token(kind, ch, op_line, op_col))
            advance(1)
            continue

        raise PTParseError(
            f"Unexpected character {ch!r}",
            line=op_line,
            col=op_col,
            tag="LEX_ERROR",
        )

    if bracket_depth > 0:
        raise PTParseError(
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


# --- Expressions ---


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
    op: str  # '+', '-', '*', '/', '//', '%', '**'
    left: ASTNode
    right: ASTNode


@dataclass
class BoolOp(ASTNode):
    op: str  # 'and', 'or'
    left: ASTNode
    right: ASTNode


@dataclass
class Compare(ASTNode):
    left: ASTNode
    ops: list[str]
    comparators: list[ASTNode]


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
    mode: str


@dataclass
class Assign(ASTNode):
    target: Name | Subscript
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
    branches: list[tuple[ASTNode, list[ASTNode]]]  # [(cond, body), ...]
    else_body: list[ASTNode] | None


@dataclass
class WhileStmt(ASTNode):
    cond: ASTNode
    body: list[ASTNode]


@dataclass
class ForStmt(ASTNode):
    targets: tuple[str, ...]
    iter_expr: ASTNode
    body: list[ASTNode]


@dataclass
class FuncDef(ASTNode):
    name: str
    params: list[tuple[str, ASTNode | None]]  # (param_name, default_expr)
    body: list[ASTNode]


# =============================================================================
# Recursive-Descent Parser
# =============================================================================


class Parser:
    """Recursive-descent parser parameterized by PotetoThon mode."""

    def __init__(self, tokens: list[Token], mode: str = "full") -> None:
        self.tokens = tokens
        self.pos = 0
        self.mode = mode
        self.use_syntax_inversions, self.use_semantic_inversions = _validate_mode(mode)
        self.func_depth = 0
        self.loop_depth = 0

    def cur(self) -> Token:
        return self.tokens[self.pos]

    def peek(self, offset: int = 1) -> Token:
        idx = self.pos + offset
        if idx < len(self.tokens):
            return self.tokens[idx]
        return self.tokens[-1]

    def match(self, *kinds: str) -> Token | None:
        if self.cur().kind in kinds:
            tok = self.cur()
            self.pos += 1
            return tok
        return None

    def expect(self, kind: str, msg: str | None = None) -> Token:
        tok = self.cur()
        if tok.kind != kind:
            if tok.kind == "UNSUPPORTED_KW":
                self._raise_unsupported_kw(tok)
            raise PTParseError(
                msg or f"Expected {kind}, got {tok.kind} ({tok.value!r})",
                line=tok.line,
                col=tok.col,
                tag="SYNTAX_ERROR",
            )
        self.pos += 1
        return tok

    def _raise_unsupported_kw(self, tok: Token) -> None:
        raise PTParseError(
            f"'{tok.value}' is not supported in PotetoThon",
            line=tok.line,
            col=tok.col,
            tag="UNSUPPORTED_SYNTAX",
        )

    def parse_program(self) -> Program:
        stmts: list[ASTNode] = []
        while self.cur().kind != "EOF":
            if self.cur().kind == "NEWLINE":
                self.pos += 1
                continue
            stmts.extend(self.parse_stmt())
        return Program(line=1, col=1, body=stmts, mode=self.mode)

    def parse_stmt(self) -> list[ASTNode]:
        tok = self.cur()
        if tok.kind == "UNSUPPORTED_KW":
            self._raise_unsupported_kw(tok)
        if tok.kind == "DEF":
            return [self.parse_funcdef()]
        if tok.kind == "IF":
            return [self.parse_if()]
        if tok.kind == "WHILE":
            return [self.parse_while()]
        if tok.kind == "FOR":
            return [self.parse_for()]
        if tok.kind == "INDENT":
            raise PTParseError(
                "Unexpected indentation",
                line=tok.line,
                col=tok.col,
                tag="INDENT_ERROR",
            )
        if tok.kind == "ELIF":
            raise PTParseError(
                "'elif' without matching 'if'",
                line=tok.line,
                col=tok.col,
                tag="SYNTAX_ERROR",
            )
        if tok.kind == "ELSE":
            raise PTParseError(
                "'else' without matching 'if'",
                line=tok.line,
                col=tok.col,
                tag="SYNTAX_ERROR",
            )
        return self.parse_simple_stmt_line()

    def parse_simple_stmt_line(self) -> list[ASTNode]:
        stmts: list[ASTNode] = [self.parse_small_stmt()]
        while self.match("SEMI"):
            if self.cur().kind in ("NEWLINE", "EOF"):
                break
            stmts.append(self.parse_small_stmt())
        if self.cur().kind not in ("NEWLINE", "EOF"):
            tok = self.cur()
            if tok.kind == "IF":
                raise PTParseError(
                    "Inline conditional expressions ('a if cond else b') are not supported in PotetoThon; use an if/else block",
                    line=tok.line,
                    col=tok.col,
                    tag="UNSUPPORTED_SYNTAX",
                )
            if tok.kind == "UNSUPPORTED_KW":
                self._raise_unsupported_kw(tok)
            raise PTParseError(
                f"Unexpected token {tok.value!r} at end of statement",
                line=tok.line,
                col=tok.col,
                tag="SYNTAX_ERROR",
            )
        self.match("NEWLINE")
        return stmts

    def parse_small_stmt(self) -> ASTNode:
        tok = self.cur()
        if tok.kind == "UNSUPPORTED_KW":
            self._raise_unsupported_kw(tok)
        if tok.kind == "PASS":
            self.pos += 1
            return PassStmt(line=tok.line, col=tok.col)
        if tok.kind == "BREAK":
            if self.loop_depth == 0:
                raise PTParseError(
                    "'break' outside loop",
                    line=tok.line,
                    col=tok.col,
                    tag="SYNTAX_ERROR",
                )
            self.pos += 1
            return BreakStmt(line=tok.line, col=tok.col)
        if tok.kind == "CONTINUE":
            if self.loop_depth == 0:
                raise PTParseError(
                    "'continue' outside loop",
                    line=tok.line,
                    col=tok.col,
                    tag="SYNTAX_ERROR",
                )
            self.pos += 1
            return ContinueStmt(line=tok.line, col=tok.col)
        if tok.kind == "RETURN":
            if self.func_depth == 0:
                raise PTParseError(
                    "'return' outside function",
                    line=tok.line,
                    col=tok.col,
                    tag="SYNTAX_ERROR",
                )
            self.pos += 1
            if self.cur().kind in ("NEWLINE", "SEMI", "EOF"):
                return ReturnStmt(line=tok.line, col=tok.col, value=None)
            expr = self.parse_expr()
            if self.cur().kind == "COMMA":
                elems = [expr]
                while self.match("COMMA"):
                    if self.cur().kind in ("NEWLINE", "SEMI", "EOF"):
                        break
                    elems.append(self.parse_expr())
                expr = TupleLiteral(line=expr.line, col=expr.col, elements=elems)
            return ReturnStmt(line=tok.line, col=tok.col, value=expr)

        # Expression or assignment statement
        lhs = self.parse_expr()

        # Check for tuple unpacking attempt before '=' or compound op
        if self.cur().kind == "COMMA":
            comma_tok = self.cur()
            # Consume comma-separated exprs to inspect whether '=' follows
            while self.match("COMMA"):
                if self.cur().kind in ("EQ", "NEWLINE", "SEMI", "EOF") or (
                    self.cur().kind in COMPOUND_ASSIGN_TOKENS
                ):
                    break
                self.parse_expr()
            if self.cur().kind == "EQ" or self.cur().kind in COMPOUND_ASSIGN_TOKENS:
                raise PTParseError(
                    "Tuple unpacking assignment is not supported in PotetoThon; assign one target per statement",
                    line=comma_tok.line,
                    col=comma_tok.col,
                    tag="TUPLE_UNPACK",
                )
            raise PTParseError(
                "Unexpected comma in statement",
                line=comma_tok.line,
                col=comma_tok.col,
                tag="SYNTAX_ERROR",
            )

        # Compound assignment operators are forbidden in all modes
        if self.cur().kind in COMPOUND_ASSIGN_TOKENS:
            op_tok = self.cur()
            op_str = COMPOUND_ASSIGN_TOKENS[op_tok.kind]
            raise PTParseError(
                f"Compound assignment '{op_str}' is not supported; use explicit assignment",
                line=op_tok.line,
                col=op_tok.col,
                tag="COMPOUND_ASSIGN",
            )

        # Simple assignment '='
        if self.cur().kind == "EQ":
            eq_tok = self.cur()
            self.pos += 1
            rhs = self.parse_expr()
            if self.cur().kind == "COMMA":
                raise PTParseError(
                    "Tuple unpacking assignment is not supported in PotetoThon; assign one target per statement",
                    line=self.cur().line,
                    col=self.cur().col,
                    tag="TUPLE_UNPACK",
                )
            if self.cur().kind == "EQ":
                raise PTParseError(
                    "Chained assignment ('a = b = c') is not supported; assign one target per statement",
                    line=self.cur().line,
                    col=self.cur().col,
                    tag="CHAINED_ASSIGN",
                )

            if self.use_syntax_inversions:
                # Rule P3: expr = target
                if isinstance(rhs, Slice):
                    raise PTParseError(
                        "Slice assignment is not supported in PotetoThon",
                        line=rhs.line,
                        col=rhs.col,
                        tag="INVALID_TARGET",
                    )
                if not isinstance(rhs, (Name, Subscript)):
                    if isinstance(lhs, (Name, Subscript)):
                        raise PTParseError(
                            "Invalid assignment target on right-hand side of '=' "
                            "(PotetoThon Rule P3 requires 'expr = target', e.g., '0 = x' instead of 'x = 0')",
                            line=eq_tok.line,
                            col=eq_tok.col,
                            tag="P3_ASSIGN_ORDER",
                        )
                    raise PTParseError(
                        "Invalid assignment target on right-hand side of '=' "
                        "(PotetoThon Rule P3 requires 'expr = target' where target is a variable or subscript)",
                        line=eq_tok.line,
                        col=eq_tok.col,
                        tag="P3_ASSIGN_ORDER",
                    )
                return Assign(line=eq_tok.line, col=eq_tok.col, target=rhs, value=lhs)
            else:
                # semantics_only: standard Python target = expr
                if isinstance(lhs, Slice):
                    raise PTParseError(
                        "Slice assignment is not supported in PotetoThon",
                        line=lhs.line,
                        col=lhs.col,
                        tag="INVALID_TARGET",
                    )
                if not isinstance(lhs, (Name, Subscript)):
                    raise PTParseError(
                        "Invalid assignment target on left-hand side of '=' "
                        "(semantics_only mode uses standard 'target = expr' where target is a variable or subscript)",
                        line=eq_tok.line,
                        col=eq_tok.col,
                        tag="ASSIGN_TARGET",
                    )
                return Assign(line=eq_tok.line, col=eq_tok.col, target=lhs, value=rhs)

        return ExprStmt(line=lhs.line, col=lhs.col, expr=lhs)

    def parse_suite(self) -> list[ASTNode]:
        if self.match("NEWLINE"):
            self.expect("INDENT", "Expected an indented block")
            stmts: list[ASTNode] = []
            while self.cur().kind not in ("DEDENT", "EOF"):
                if self.cur().kind == "NEWLINE":
                    self.pos += 1
                    continue
                stmts.extend(self.parse_stmt())
            self.expect("DEDENT", "Expected dedent after indented block")
            if not stmts:
                tok = self.cur()
                raise PTParseError(
                    "Empty block is not allowed; use 'pass'",
                    line=tok.line,
                    col=tok.col,
                    tag="SYNTAX_ERROR",
                )
            return stmts
        # Inline single-line suite (e.g., `if cond: return 0`)
        return self.parse_simple_stmt_line()

    def parse_funcdef(self) -> FuncDef:
        def_tok = self.expect("DEF")
        name_tok = self.expect("IDENT", "Expected function name after 'def'")
        self.expect("LPAREN", "Expected '(' after function name")
        params: list[tuple[str, ASTNode | None]] = []
        seen_names: set[str] = set()
        seen_default = False
        if self.cur().kind != "RPAREN":
            while True:
                if self.cur().kind in ("STAR", "DSTAR"):
                    raise PTParseError(
                        "*args/**kwargs parameters are not supported in PotetoThon",
                        line=self.cur().line,
                        col=self.cur().col,
                        tag="UNSUPPORTED_SYNTAX",
                    )
                p_tok = self.expect("IDENT", "Expected parameter name")
                if p_tok.value in seen_names:
                    raise PTParseError(
                        f"Duplicate parameter name {p_tok.value!r}",
                        line=p_tok.line,
                        col=p_tok.col,
                        tag="SYNTAX_ERROR",
                    )
                seen_names.add(p_tok.value)
                # Optional ignored type annotation: `param: int`
                if self.match("COLON"):
                    self.parse_expr()
                default_expr: ASTNode | None = None
                if self.match("EQ"):
                    seen_default = True
                    default_expr = self.parse_expr()
                elif seen_default:
                    raise PTParseError(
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
        # Optional ignored return type annotation: `-> int`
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

        return IfStmt(
            line=if_tok.line,
            col=if_tok.col,
            branches=branches,
            else_body=else_body,
        )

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
        targets: list[str] = []
        paren = bool(self.match("LPAREN"))
        t_tok = self.expect("IDENT", "Expected loop variable name after 'for'")
        targets.append(t_tok.value)
        while self.match("COMMA"):
            if paren and self.cur().kind == "RPAREN":
                break
            if not paren and self.cur().kind == "IN":
                break
            nxt = self.expect("IDENT", "Expected loop variable name after ','")
            targets.append(nxt.value)
        if paren:
            self.expect("RPAREN", "Expected ')' after loop targets")
        self.expect("IN", "Expected 'in' in 'for' statement")
        iter_expr = self.parse_expr()
        self.expect("COLON", "Expected ':' after 'for' iterable")
        self.loop_depth += 1
        try:
            body = self.parse_suite()
        finally:
            self.loop_depth -= 1
        return ForStmt(
            line=f_tok.line,
            col=f_tok.col,
            targets=tuple(targets),
            iter_expr=iter_expr,
            body=body,
        )

    # --- Expressions (precedence climbing / recursive descent) ---

    def parse_expr(self) -> ASTNode:
        return self.parse_or()

    def parse_or(self) -> ASTNode:
        node = self.parse_and()
        while self.cur().kind == "OR":
            tok = self.cur()
            self.pos += 1
            right = self.parse_and()
            node = BoolOp(line=tok.line, col=tok.col, op="or", left=node, right=right)
        return node

    def parse_and(self) -> ASTNode:
        node = self.parse_not()
        while self.cur().kind == "AND":
            tok = self.cur()
            self.pos += 1
            right = self.parse_not()
            node = BoolOp(line=tok.line, col=tok.col, op="and", left=node, right=right)
        return node

    def parse_not(self) -> ASTNode:
        if self.cur().kind == "NOT":
            tok = self.cur()
            self.pos += 1
            operand = self.parse_not()
            return UnaryOp(line=tok.line, col=tok.col, op="not", operand=operand)
        return self.parse_comparison()

    def parse_comparison(self) -> ASTNode:
        left = self.parse_add()
        ops: list[str] = []
        comparators: list[ASTNode] = []

        while True:
            tok = self.cur()
            if tok.kind in ("EQEQ", "NEQ", "LT", "LE", "GT", "GE", "IN"):
                ops.append(tok.value)
                self.pos += 1
                comparators.append(self.parse_add())
            elif tok.kind == "NOT" and self.peek().kind == "IN":
                ops.append("not in")
                self.pos += 2
                comparators.append(self.parse_add())
            elif tok.kind == "IS":
                self.pos += 1
                if self.cur().kind == "NOT":
                    self.pos += 1
                    ops.append("is not")
                else:
                    ops.append("is")
                comparators.append(self.parse_add())
            else:
                break

        if not ops:
            return left
        return Compare(
            line=left.line,
            col=left.col,
            left=left,
            ops=ops,
            comparators=comparators,
        )

    def parse_add(self) -> ASTNode:
        node = self.parse_mul()
        while self.cur().kind in ("PLUS", "MINUS"):
            tok = self.cur()
            self.pos += 1
            right = self.parse_mul()
            node = BinOp(line=tok.line, col=tok.col, op=tok.value, left=node, right=right)
        return node

    def parse_mul(self) -> ASTNode:
        # In P4 modes (full, syntax_only): ** is modulo (mul precedence), % is power (power precedence).
        # In standard operator mode (semantics_only): % is modulo (mul precedence), ** is power.
        mul_kinds = (
            ("STAR", "SLASH", "DSLASH", "DSTAR")
            if self.use_syntax_inversions
            else ("STAR", "SLASH", "DSLASH", "PERCENT")
        )
        node = self.parse_unary()
        while self.cur().kind in mul_kinds:
            tok = self.cur()
            self.pos += 1
            right = self.parse_unary()
            node = BinOp(line=tok.line, col=tok.col, op=tok.value, left=node, right=right)
        return node

    def parse_unary(self) -> ASTNode:
        if self.cur().kind in ("PLUS", "MINUS"):
            tok = self.cur()
            self.pos += 1
            operand = self.parse_unary()
            return UnaryOp(line=tok.line, col=tok.col, op=tok.value, operand=operand)
        return self.parse_power()

    def parse_power(self) -> ASTNode:
        # Matches Python exact precedence: -2 ** 2 == -(2 ** 2) == -4; 2 ** -1 == 0.5; 2 ** 3 ** 2 == 512.
        # Under Rule P4: `%` is the power operator.
        power_kind = "PERCENT" if self.use_syntax_inversions else "DSTAR"
        node = self.parse_postfix()
        if self.cur().kind == power_kind:
            tok = self.cur()
            self.pos += 1
            right = self.parse_unary()
            return BinOp(line=tok.line, col=tok.col, op=tok.value, left=node, right=right)
        return node

    def parse_postfix(self) -> ASTNode:
        node = self.parse_atom()
        while True:
            tok = self.cur()
            if tok.kind == "LPAREN":
                node = self._parse_call(node)
            elif tok.kind == "LBRACKET":
                node = self._parse_subscript_or_slice(node)
            elif tok.kind == "DOT":
                self.pos += 1
                attr_tok = self.expect("IDENT", "Expected attribute/method name after '.'")
                node = Attr(line=tok.line, col=tok.col, obj=node, name=attr_tok.value)
            else:
                break
        return node

    def _parse_call(self, func: ASTNode) -> Call:
        lp = self.expect("LPAREN")
        args: list[ASTNode] = []
        kwargs: list[tuple[str, ASTNode]] = []
        seen_kw: set[str] = set()
        if self.cur().kind != "RPAREN":
            while True:
                if self.cur().kind in ("STAR", "DSTAR"):
                    raise PTParseError(
                        "Argument unpacking (*args/**kwargs) is not supported in PotetoThon",
                        line=self.cur().line,
                        col=self.cur().col,
                        tag="UNSUPPORTED_SYNTAX",
                    )
                if self.cur().kind == "IDENT" and self.peek().kind == "EQ":
                    kw_tok = self.cur()
                    self.pos += 2
                    if kw_tok.value in seen_kw:
                        raise PTParseError(
                            f"Duplicate keyword argument {kw_tok.value!r}",
                            line=kw_tok.line,
                            col=kw_tok.col,
                            tag="SYNTAX_ERROR",
                        )
                    seen_kw.add(kw_tok.value)
                    kwargs.append((kw_tok.value, self.parse_expr()))
                else:
                    if kwargs:
                        raise PTParseError(
                            "Positional argument follows keyword argument",
                            line=self.cur().line,
                            col=self.cur().col,
                            tag="SYNTAX_ERROR",
                        )
                    val = self.parse_expr()
                    if self.cur().kind == "FOR":
                        raise PTParseError(
                            "Generator expressions are not supported in PotetoThon; use explicit loops",
                            line=self.cur().line,
                            col=self.cur().col,
                            tag="UNSUPPORTED_SYNTAX",
                        )
                    args.append(val)
                if not self.match("COMMA"):
                    break
                if self.cur().kind == "RPAREN":
                    break
        self.expect("RPAREN", "Expected ')' after call arguments")
        return Call(line=lp.line, col=lp.col, func=func, args=args, kwargs=kwargs)

    def _parse_subscript_or_slice(self, obj: ASTNode) -> ASTNode:
        lb = self.expect("LBRACKET")
        start: ASTNode | None = None
        if self.cur().kind != "COLON":
            start = self.parse_expr()
            if self.match("RBRACKET"):
                return Subscript(line=lb.line, col=lb.col, obj=obj, index=start)

        self.expect("COLON", "Expected ':' or ']' inside subscript")
        stop: ASTNode | None = None
        if self.cur().kind not in ("COLON", "RBRACKET"):
            stop = self.parse_expr()

        step: ASTNode | None = None
        if self.match("COLON"):
            if self.cur().kind != "RBRACKET":
                step = self.parse_expr()

        self.expect("RBRACKET", "Expected ']' after slice")
        return Slice(line=lb.line, col=lb.col, obj=obj, start=start, stop=stop, step=step)

    def parse_atom(self) -> ASTNode:
        tok = self.cur()
        if tok.kind == "UNSUPPORTED_KW":
            self._raise_unsupported_kw(tok)
        if tok.kind == "NUMBER":
            self.pos += 1
            return Literal(line=tok.line, col=tok.col, value=tok.value)
        if tok.kind == "STRING":
            self.pos += 1
            return Literal(line=tok.line, col=tok.col, value=tok.value)
        if tok.kind == "TRUE":
            self.pos += 1
            return Literal(line=tok.line, col=tok.col, value=True)
        if tok.kind == "FALSE":
            self.pos += 1
            return Literal(line=tok.line, col=tok.col, value=False)
        if tok.kind == "NONE":
            self.pos += 1
            return Literal(line=tok.line, col=tok.col, value=None)
        if tok.kind == "IDENT":
            self.pos += 1
            return Name(line=tok.line, col=tok.col, id=tok.value)

        if tok.kind == "LPAREN":
            self.pos += 1
            if self.match("RPAREN"):
                return TupleLiteral(line=tok.line, col=tok.col, elements=[])
            first = self.parse_expr()
            if self.cur().kind == "FOR":
                raise PTParseError(
                    "Generator expressions/comprehensions are not supported in PotetoThon; use explicit loops",
                    line=self.cur().line,
                    col=self.cur().col,
                    tag="UNSUPPORTED_SYNTAX",
                )
            if self.match("COMMA"):
                elems = [first]
                while self.cur().kind != "RPAREN":
                    elems.append(self.parse_expr())
                    if not self.match("COMMA"):
                        break
                self.expect("RPAREN", "Expected ')' after tuple literal")
                return TupleLiteral(line=tok.line, col=tok.col, elements=elems)
            self.expect("RPAREN", "Expected ')' after parenthesized expression")
            return first

        if tok.kind == "LBRACKET":
            self.pos += 1
            elems: list[ASTNode] = []
            if self.cur().kind != "RBRACKET":
                first = self.parse_expr()
                if self.cur().kind == "FOR":
                    raise PTParseError(
                        "List comprehensions are not supported in PotetoThon; use explicit loops",
                        line=self.cur().line,
                        col=self.cur().col,
                        tag="UNSUPPORTED_SYNTAX",
                    )
                elems.append(first)
                while self.match("COMMA"):
                    if self.cur().kind == "RBRACKET":
                        break
                    elems.append(self.parse_expr())
            self.expect("RBRACKET", "Expected ']' after list literal")
            return ListLiteral(line=tok.line, col=tok.col, elements=elems)

        if tok.kind == "LBRACE":
            self.pos += 1
            items: list[tuple[ASTNode, ASTNode]] = []
            if self.cur().kind != "RBRACE":
                while True:
                    key = self.parse_expr()
                    if self.cur().kind == "FOR":
                        raise PTParseError(
                            "Set/dict comprehensions are not supported in PotetoThon; use explicit loops",
                            line=self.cur().line,
                            col=self.cur().col,
                            tag="UNSUPPORTED_SYNTAX",
                        )
                    if self.cur().kind in ("COMMA", "RBRACE"):
                        raise PTParseError(
                            "Set literals are not supported in PotetoThon; use a dict or list",
                            line=self.cur().line,
                            col=self.cur().col,
                            tag="UNSUPPORTED_SYNTAX",
                        )
                    self.expect("COLON", "Expected ':' between dict key and value")
                    val = self.parse_expr()
                    if self.cur().kind == "FOR":
                        raise PTParseError(
                            "Dict comprehensions are not supported in PotetoThon; use explicit loops",
                            line=self.cur().line,
                            col=self.cur().col,
                            tag="UNSUPPORTED_SYNTAX",
                        )
                    items.append((key, val))
                    if not self.match("COMMA"):
                        break
                    if self.cur().kind == "RBRACE":
                        break
            self.expect("RBRACE", "Expected '}' after dict literal")
            return DictLiteral(line=tok.line, col=tok.col, items=items)

        raise PTParseError(
            f"Unexpected token {tok.kind} ({tok.value!r}) in expression",
            line=tok.line,
            col=tok.col,
            tag="SYNTAX_ERROR",
        )


def parse(source: str, mode: str = "full") -> Program:
    """Lex and parse PotetoThon source code under the specified mode."""
    _validate_mode(mode)
    tokens = tokenize(source)
    parser = Parser(tokens, mode=mode)
    try:
        return parser.parse_program()
    except RecursionError as exc:
        raise PTParseError(
            "Expression or block nesting exceeds parser recursion limit",
            tag="SYNTAX_ERROR",
        ) from exc


# =============================================================================
# Runtime Environment & Callable Representations
# =============================================================================


class _ReturnSignal(Exception):
    def __init__(self, value: Any) -> None:
        self.value = value


class _BreakSignal(Exception):
    pass


class _ContinueSignal(Exception):
    pass


class Env:
    """Lexically scoped variable environment."""

    def __init__(self, parent: Env | None = None) -> None:
        self.values: dict[str, Any] = {}
        self.parent = parent

    def get(self, name: str) -> Any:
        env: Env | None = self
        while env is not None:
            if name in env.values:
                return env.values[name]
            env = env.parent
        raise PTNameError(f"Name '{name}' is not defined")

    def set_local(self, name: str, value: Any) -> None:
        self.values[name] = value


@dataclass
class _UserFunction:
    name: str
    params: list[tuple[str, Any, bool]]  # (name, default_val, has_default)
    body: list[ASTNode]
    closure: Env


@dataclass
class _BuiltinFunc:
    name: str
    fn: Callable[[list[Any], dict[str, Any]], Any]


@dataclass
class _BuiltinType:
    name: str
    py_type: type
    constructor: Callable[[list[Any], dict[str, Any]], Any]


@dataclass
class _BoundMethod:
    obj: Any
    name: str
    fn: Callable[[list[Any], dict[str, Any]], Any]


# =============================================================================
# Evaluator
# =============================================================================


class Evaluator:
    """Tree-walking evaluator for PotetoThon ASTs."""

    MAX_EXPONENT = 10_000
    MAX_POWER_BITS = 100_000

    def __init__(
        self,
        mode: str = "full",
        max_steps: int = 300_000,
        max_depth: int = 500,
    ) -> None:
        self.mode = mode
        self.use_syntax_inversions, self.use_semantic_inversions = _validate_mode(mode)
        self.max_steps = max_steps
        self.max_depth = max_depth
        self.steps = 0
        self.call_depth = 0
        self.builtins_env = self._build_builtins()

    def _tick(self, amount: int = 1) -> None:
        self.steps += amount
        if self.steps > self.max_steps:
            raise PTStepLimitError(
                f"Execution exceeded step limit of {self.max_steps} steps"
            )

    def _branch_taken(self, cond_val: Any) -> bool:
        if self.use_semantic_inversions:
            return not bool(cond_val)  # Rule P2: executes when FALSY
        return bool(cond_val)

    def _check_no_kwargs(self, name: str, kwargs: dict[str, Any]) -> None:
        if kwargs:
            bad = next(iter(kwargs))
            raise PTTypeError(f"{name}() got an unexpected keyword argument '{bad}'")

    def _ensure_hashable(self, key: Any) -> None:
        try:
            hash(key)
        except TypeError as exc:
            raise PTTypeError(f"unhashable type: '{type(key).__name__}'") from exc

    def _is_iterable_value(self, obj: Any) -> bool:
        return isinstance(obj, (list, str, tuple, dict))

    def _to_seq_items(self, obj: Any) -> list[Any]:
        if isinstance(obj, list):
            return list(obj)
        if isinstance(obj, str):
            return list(obj)
        if isinstance(obj, tuple):
            return list(obj)
        if isinstance(obj, dict):
            return list(obj.keys())
        raise PTTypeError(f"'{type(obj).__name__}' object is not iterable")

    # --- Built-ins ---

    def _build_builtins(self) -> Env:
        env = Env()

        def bi_len(args: list[Any], kwargs: dict[str, Any]) -> int:
            self._check_no_kwargs("len", kwargs)
            if len(args) != 1:
                raise PTTypeError(f"len() takes exactly one argument ({len(args)} given)")
            x = args[0]
            if not isinstance(x, (list, str, dict, tuple)):
                raise PTTypeError(f"object of type '{type(x).__name__}' has no len()")
            return len(x)

        def bi_range(args: list[Any], kwargs: dict[str, Any]) -> list[int]:
            self._check_no_kwargs("range", kwargs)
            if not (1 <= len(args) <= 3):
                raise PTTypeError(f"range expected 1 to 3 arguments, got {len(args)}")
            for a in args:
                if not _is_int(a):
                    raise PTTypeError(
                        f"'{type(a).__name__}' object cannot be interpreted as an integer"
                    )

            if self.use_semantic_inversions:
                # Rule P1: inclusive range
                if len(args) == 1:
                    n = args[0]
                    if n < 1:
                        return []
                    py_range = range(1, n + 1)
                elif len(args) == 2:
                    a, b = args
                    if a > b:
                        return []
                    py_range = range(a, b + 1)
                else:
                    a, b, step = args
                    if step == 0:
                        raise PTValueError("range() arg 3 must not be zero")
                    if step > 0:
                        py_range = range(a, b + 1, step) if a <= b else range(0)
                    else:
                        py_range = range(a, b - 1, step) if a >= b else range(0)
            else:
                # Standard Python range
                if len(args) == 3 and args[2] == 0:
                    raise PTValueError("range() arg 3 must not be zero")
                py_range = range(*args)

            size = len(py_range)
            if size > self.max_steps - self.steps:
                raise PTStepLimitError(
                    f"range() of length {size} exceeds remaining step budget"
                )
            if size > 0:
                self._tick(size)
            return list(py_range)

        def bi_sorted(args: list[Any], kwargs: dict[str, Any]) -> list[Any]:
            if len(args) != 1:
                raise PTTypeError(f"sorted expected 1 positional argument, got {len(args)}")
            items = self._to_seq_items(args[0])
            key_fn = None

            if self.use_semantic_inversions:
                # Rule P5: descending by default; asc=True for ascending
                allowed = {"asc", "key"}
                for k in kwargs:
                    if k == "reverse":
                        raise PTTypeError(
                            "In PotetoThon, sorted() uses 'asc=True' for ascending order, not 'reverse'"
                        )
                    if k not in allowed:
                        raise PTTypeError(
                            f"sorted() got an unexpected keyword argument '{k}'"
                        )
                asc_val = kwargs.get("asc", False)
                if not isinstance(asc_val, bool):
                    raise PTTypeError("sorted() 'asc' argument must be a bool")
                reverse_flag = not asc_val
                key_fn = kwargs.get("key")
            else:
                # Standard Python sorted: ascending by default; reverse=True for descending
                allowed = {"reverse", "key"}
                for k in kwargs:
                    if k not in allowed:
                        raise PTTypeError(
                            f"sorted() got an unexpected keyword argument '{k}'"
                        )
                rev_val = kwargs.get("reverse", False)
                if not isinstance(rev_val, bool):
                    raise PTTypeError("sorted() 'reverse' argument must be a bool")
                reverse_flag = rev_val
                key_fn = kwargs.get("key")

            if len(items) > 1:
                self._tick(len(items))

            try:
                if key_fn is not None:
                    return sorted(
                        items,
                        key=lambda item: self._invoke_callable(key_fn, [item], {}),
                        reverse=reverse_flag,
                    )
                return sorted(items, reverse=reverse_flag)
            except TypeError as exc:
                raise PTTypeError(str(exc)) from exc

        def bi_reversed(args: list[Any], kwargs: dict[str, Any]) -> Any:
            self._check_no_kwargs("reversed", kwargs)
            if len(args) != 1:
                raise PTTypeError(
                    f"reversed() takes exactly one argument ({len(args)} given)"
                )
            seq = args[0]
            if isinstance(seq, str):
                return seq[::-1]
            if isinstance(seq, list):
                return list(reversed(seq))
            if isinstance(seq, tuple):
                return list(reversed(seq))
            if isinstance(seq, dict):
                return list(reversed(list(seq.keys())))
            raise PTTypeError(f"'{type(seq).__name__}' object is not reversible")

        def bi_int(args: list[Any], kwargs: dict[str, Any]) -> int:
            self._check_no_kwargs("int", kwargs)
            if len(args) == 0:
                return 0
            if len(args) != 1:
                raise PTTypeError(f"int() takes at most 1 argument ({len(args)} given)")
            x = args[0]
            if isinstance(x, bool):
                return int(x)
            if isinstance(x, (int, float)):
                try:
                    return int(x)
                except (ValueError, OverflowError) as exc:
                    raise PTValueError(str(exc)) from exc
            if isinstance(x, str):
                try:
                    return int(x.strip())
                except ValueError as exc:
                    raise PTValueError(f"invalid literal for int(): {x!r}") from exc
            raise PTTypeError(
                f"int() argument must be a string or a number, not '{type(x).__name__}'"
            )

        def bi_float(args: list[Any], kwargs: dict[str, Any]) -> float:
            self._check_no_kwargs("float", kwargs)
            if len(args) == 0:
                return 0.0
            if len(args) != 1:
                raise PTTypeError(f"float() takes at most 1 argument ({len(args)} given)")
            x = args[0]
            if isinstance(x, (bool, int, float)):
                return float(x)
            if isinstance(x, str):
                try:
                    return float(x.strip())
                except ValueError as exc:
                    raise PTValueError(f"could not convert string to float: {x!r}") from exc
            raise PTTypeError(
                f"float() argument must be a string or a number, not '{type(x).__name__}'"
            )

        def bi_str(args: list[Any], kwargs: dict[str, Any]) -> str:
            self._check_no_kwargs("str", kwargs)
            if len(args) == 0:
                return ""
            if len(args) != 1:
                raise PTTypeError(f"str() takes at most 1 argument ({len(args)} given)")
            return str(args[0])

        def bi_bool(args: list[Any], kwargs: dict[str, Any]) -> bool:
            self._check_no_kwargs("bool", kwargs)
            if len(args) == 0:
                return False
            if len(args) != 1:
                raise PTTypeError(f"bool() takes at most 1 argument ({len(args)} given)")
            return bool(args[0])

        def bi_abs(args: list[Any], kwargs: dict[str, Any]) -> int | float:
            self._check_no_kwargs("abs", kwargs)
            if len(args) != 1:
                raise PTTypeError(f"abs() takes exactly one argument ({len(args)} given)")
            x = args[0]
            if not _is_number(x):
                raise PTTypeError(f"bad operand type for abs(): '{type(x).__name__}'")
            return abs(x)

        def _bi_minmax(
            name: str,
            py_fn: Callable[..., Any],
            args: list[Any],
            kwargs: dict[str, Any],
        ) -> Any:
            allowed = {"key"}
            for k in kwargs:
                if k not in allowed:
                    raise PTTypeError(f"{name}() got an unexpected keyword argument '{k}'")
            key_fn = kwargs.get("key")
            if len(args) == 0:
                raise PTTypeError(f"{name}() expected at least 1 argument, got 0")
            if len(args) == 1:
                items = self._to_seq_items(args[0])
                if not items:
                    raise PTValueError(f"{name}() arg is an empty sequence")
            else:
                items = args
            try:
                if key_fn is not None:
                    return py_fn(
                        items,
                        key=lambda item: self._invoke_callable(key_fn, [item], {}),
                    )
                return py_fn(items)
            except TypeError as exc:
                raise PTTypeError(str(exc)) from exc

        def bi_min(args: list[Any], kwargs: dict[str, Any]) -> Any:
            return _bi_minmax("min", min, args, kwargs)

        def bi_max(args: list[Any], kwargs: dict[str, Any]) -> Any:
            return _bi_minmax("max", max, args, kwargs)

        def bi_sum(args: list[Any], kwargs: dict[str, Any]) -> int | float:
            self._check_no_kwargs("sum", kwargs)
            if not (1 <= len(args) <= 2):
                raise PTTypeError(f"sum() takes 1 or 2 arguments ({len(args)} given)")
            items = self._to_seq_items(args[0])
            total: Any = 0 if len(args) == 1 else args[1]
            if not _is_number(total):
                raise PTTypeError(
                    f"sum() start value must be a number, not '{type(total).__name__}'"
                )
            for item in items:
                if not _is_number(item):
                    raise PTTypeError(
                        f"unsupported operand type(s) for sum(): '{type(item).__name__}'"
                    )
                total = total + item
            return total

        def bi_list(args: list[Any], kwargs: dict[str, Any]) -> list[Any]:
            self._check_no_kwargs("list", kwargs)
            if len(args) == 0:
                return []
            if len(args) != 1:
                raise PTTypeError(f"list() takes at most 1 argument ({len(args)} given)")
            return self._to_seq_items(args[0])

        def bi_dict(args: list[Any], kwargs: dict[str, Any]) -> dict[Any, Any]:
            if len(args) > 1:
                raise PTTypeError(f"dict() takes at most 1 positional argument ({len(args)} given)")
            result: dict[Any, Any] = {}
            if len(args) == 1:
                src = args[0]
                if isinstance(src, dict):
                    result.update(src)
                elif self._is_iterable_value(src):
                    for pair in self._to_seq_items(src):
                        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                            raise PTValueError(
                                "dictionary update sequence element must have length 2"
                            )
                        k, v = pair[0], pair[1]
                        self._ensure_hashable(k)
                        result[k] = v
                else:
                    raise PTTypeError(f"'{type(src).__name__}' object is not iterable")
            for k, v in kwargs.items():
                result[k] = v
            return result

        def bi_ord(args: list[Any], kwargs: dict[str, Any]) -> int:
            self._check_no_kwargs("ord", kwargs)
            if len(args) != 1:
                raise PTTypeError(f"ord() takes exactly one argument ({len(args)} given)")
            c = args[0]
            if not isinstance(c, str) or len(c) != 1:
                raise PTTypeError(
                    f"ord() expected a character, got {type(c).__name__!r}"
                )
            return ord(c)

        def bi_chr(args: list[Any], kwargs: dict[str, Any]) -> str:
            self._check_no_kwargs("chr", kwargs)
            if len(args) != 1:
                raise PTTypeError(f"chr() takes exactly one argument ({len(args)} given)")
            n = args[0]
            if not _is_int(n):
                raise PTTypeError(
                    f"chr() expected an int, got '{type(n).__name__}'"
                )
            try:
                return chr(n)
            except ValueError as exc:
                raise PTValueError(str(exc)) from exc

        def bi_isinstance(args: list[Any], kwargs: dict[str, Any]) -> bool:
            self._check_no_kwargs("isinstance", kwargs)
            if len(args) != 2:
                raise PTTypeError(
                    f"isinstance() expected 2 arguments, got {len(args)}"
                )
            obj, type_spec = args
            if isinstance(type_spec, _BuiltinType):
                return type(obj) is type_spec.py_type
            if isinstance(type_spec, tuple):
                for item in type_spec:
                    if not isinstance(item, _BuiltinType):
                        raise PTTypeError(
                            "isinstance() arg 2 must be a type or tuple of types"
                        )
                return any(type(obj) is item.py_type for item in type_spec)
            raise PTTypeError("isinstance() arg 2 must be a type or tuple of types")

        # Register built-in functions
        for name, fn in (
            ("len", bi_len),
            ("range", bi_range),
            ("sorted", bi_sorted),
            ("reversed", bi_reversed),
            ("abs", bi_abs),
            ("min", bi_min),
            ("max", bi_max),
            ("sum", bi_sum),
            ("ord", bi_ord),
            ("chr", bi_chr),
            ("isinstance", bi_isinstance),
        ):
            env.set_local(name, _BuiltinFunc(name=name, fn=fn))

        # Register built-in types (callable constructors AND valid isinstance() targets)
        for name, py_t, ctor in (
            ("int", int, bi_int),
            ("float", float, bi_float),
            ("str", str, bi_str),
            ("bool", bool, bi_bool),
            ("list", list, bi_list),
            ("dict", dict, bi_dict),
        ):
            env.set_local(name, _BuiltinType(name=name, py_type=py_t, constructor=ctor))

        return env

    # --- Method Resolution ---

    def _get_bound_method(self, obj: Any, name: str) -> _BoundMethod:
        if isinstance(obj, list):
            return self._get_list_method(obj, name)
        if isinstance(obj, str):
            return self._get_str_method(obj, name)
        if isinstance(obj, dict):
            return self._get_dict_method(obj, name)
        raise PTTypeError(f"'{type(obj).__name__}' object has no attribute '{name}'")

    def _get_list_method(self, xs: list[Any], name: str) -> _BoundMethod:
        if name == "append":

            def m_append(args: list[Any], kwargs: dict[str, Any]) -> None:
                self._check_no_kwargs("list.append", kwargs)
                if len(args) != 1:
                    raise PTTypeError(
                        f"list.append() takes exactly one argument ({len(args)} given)"
                    )
                if self.use_semantic_inversions:
                    xs.insert(0, args[0])  # Rule P5: insert at FRONT
                else:
                    xs.append(args[0])
                return None

            return _BoundMethod(xs, name, m_append)

        if name == "push":
            if not self.use_semantic_inversions:
                raise PTTypeError(
                    "'list' object has no attribute 'push' in syntax_only mode (use 'append')"
                )

            def m_push(args: list[Any], kwargs: dict[str, Any]) -> None:
                self._check_no_kwargs("list.push", kwargs)
                if len(args) != 1:
                    raise PTTypeError(
                        f"list.push() takes exactly one argument ({len(args)} given)"
                    )
                xs.append(args[0])  # Rule P5: append to BACK
                return None

            return _BoundMethod(xs, name, m_push)

        if name == "pop":

            def m_pop(args: list[Any], kwargs: dict[str, Any]) -> Any:
                self._check_no_kwargs("list.pop", kwargs)
                if len(args) > 1:
                    raise PTTypeError(
                        f"list.pop() expected at most 1 argument, got {len(args)}"
                    )
                if not xs:
                    raise PTIndexError("pop from empty list")
                if len(args) == 0:
                    return xs.pop(0) if self.use_semantic_inversions else xs.pop()
                idx = args[0]
                if not _is_int(idx):
                    raise PTTypeError(
                        f"'{type(idx).__name__}' object cannot be interpreted as an integer"
                    )
                if self.use_semantic_inversions:
                    if idx < 1 or idx > len(xs):
                        raise PTIndexError(
                            f"1-based index {idx} out of bounds for length {len(xs)} "
                            "(index 0 and negative indices are invalid in PotetoThon)"
                        )
                    return xs.pop(idx - 1)
                try:
                    return xs.pop(idx)
                except IndexError as exc:
                    raise PTIndexError(str(exc)) from exc

            return _BoundMethod(xs, name, m_pop)

        if name == "pop_back":
            if not self.use_semantic_inversions:
                raise PTTypeError(
                    "'list' object has no attribute 'pop_back' in syntax_only mode (use 'pop')"
                )

            def m_pop_back(args: list[Any], kwargs: dict[str, Any]) -> Any:
                self._check_no_kwargs("list.pop_back", kwargs)
                if len(args) != 0:
                    raise PTTypeError(
                        f"list.pop_back() takes no arguments ({len(args)} given)"
                    )
                if not xs:
                    raise PTIndexError("pop_back from empty list")
                return xs.pop()

            return _BoundMethod(xs, name, m_pop_back)

        if name == "copy":

            def m_copy(args: list[Any], kwargs: dict[str, Any]) -> list[Any]:
                self._check_no_kwargs("list.copy", kwargs)
                if len(args) != 0:
                    raise PTTypeError(f"list.copy() takes no arguments ({len(args)} given)")
                return xs.copy()

            return _BoundMethod(xs, name, m_copy)

        raise PTTypeError(f"'list' object has no attribute '{name}'")

    def _get_str_method(self, s: str, name: str) -> _BoundMethod:
        if name == "split":

            def m_split(args: list[Any], kwargs: dict[str, Any]) -> list[str]:
                self._check_no_kwargs("str.split", kwargs)
                if len(args) > 2:
                    raise PTTypeError(
                        f"str.split() takes at most 2 arguments ({len(args)} given)"
                    )
                if len(args) == 0:
                    return s.split()
                sep = args[0]
                if sep is not None and not isinstance(sep, str):
                    raise PTTypeError(
                        f"str.split() sep must be str or None, not '{type(sep).__name__}'"
                    )
                if len(args) == 2:
                    maxsplit = args[1]
                    if not _is_int(maxsplit):
                        raise PTTypeError("str.split() maxsplit must be an int")
                    if sep == "":
                        if maxsplit < 0:
                            return list(s)
                        if maxsplit == 0:
                            return [s] if s else []
                        chars = list(s)
                        if len(chars) <= maxsplit:
                            return chars
                        return chars[:maxsplit] + ["".join(chars[maxsplit:])]
                    return s.split(sep, maxsplit)
                if sep == "":
                    return list(s)  # Spec: sep == "" splits into 1-char strings
                return s.split(sep)

            return _BoundMethod(s, name, m_split)

        if name == "join":

            def m_join(args: list[Any], kwargs: dict[str, Any]) -> str:
                self._check_no_kwargs("str.join", kwargs)
                if len(args) != 1:
                    raise PTTypeError(
                        f"str.join() takes exactly one argument ({len(args)} given)"
                    )
                items = self._to_seq_items(args[0])
                for item in items:
                    if not isinstance(item, str):
                        raise PTTypeError(
                            f"sequence item expected str instance, '{type(item).__name__}' found"
                        )
                return s.join(items)

            return _BoundMethod(s, name, m_join)

        if name == "lower":

            def m_lower(args: list[Any], kwargs: dict[str, Any]) -> str:
                self._check_no_kwargs("str.lower", kwargs)
                if len(args) != 0:
                    raise PTTypeError(f"str.lower() takes no arguments ({len(args)} given)")
                return s.lower()

            return _BoundMethod(s, name, m_lower)

        if name == "upper":

            def m_upper(args: list[Any], kwargs: dict[str, Any]) -> str:
                self._check_no_kwargs("str.upper", kwargs)
                if len(args) != 0:
                    raise PTTypeError(f"str.upper() takes no arguments ({len(args)} given)")
                return s.upper()

            return _BoundMethod(s, name, m_upper)

        if name == "strip":

            def m_strip(args: list[Any], kwargs: dict[str, Any]) -> str:
                self._check_no_kwargs("str.strip", kwargs)
                if len(args) > 1:
                    raise PTTypeError(
                        f"str.strip() takes at most 1 argument ({len(args)} given)"
                    )
                if len(args) == 0 or args[0] is None:
                    return s.strip()
                if not isinstance(args[0], str):
                    raise PTTypeError(
                        f"str.strip() arg must be None or str, not '{type(args[0]).__name__}'"
                    )
                return s.strip(args[0])

            return _BoundMethod(s, name, m_strip)

        raise PTTypeError(f"'str' object has no attribute '{name}'")

    def _get_dict_method(self, d: dict[Any, Any], name: str) -> _BoundMethod:
        if name == "get":

            def m_get(args: list[Any], kwargs: dict[str, Any]) -> Any:
                allowed = {"default"}
                for k in kwargs:
                    if k not in allowed:
                        raise PTTypeError(
                            f"dict.get() got an unexpected keyword argument '{k}'"
                        )
                if len(args) < 1 or len(args) > 2:
                    raise PTTypeError(
                        f"dict.get() expected 1 or 2 positional arguments, got {len(args)}"
                    )
                if len(args) == 2 and "default" in kwargs:
                    raise PTTypeError("dict.get() got multiple values for 'default'")
                key = args[0]
                self._ensure_hashable(key)
                default = args[1] if len(args) == 2 else kwargs.get("default", None)
                return d.get(key, default)

            return _BoundMethod(d, name, m_get)

        if name == "keys":

            def m_keys(args: list[Any], kwargs: dict[str, Any]) -> list[Any]:
                self._check_no_kwargs("dict.keys", kwargs)
                if len(args) != 0:
                    raise PTTypeError(f"dict.keys() takes no arguments ({len(args)} given)")
                return list(d.keys())

            return _BoundMethod(d, name, m_keys)

        if name == "values":

            def m_values(args: list[Any], kwargs: dict[str, Any]) -> list[Any]:
                self._check_no_kwargs("dict.values", kwargs)
                if len(args) != 0:
                    raise PTTypeError(
                        f"dict.values() takes no arguments ({len(args)} given)"
                    )
                return list(d.values())

            return _BoundMethod(d, name, m_values)

        if name == "items":

            def m_items(args: list[Any], kwargs: dict[str, Any]) -> list[list[Any]]:
                self._check_no_kwargs("dict.items", kwargs)
                if len(args) != 0:
                    raise PTTypeError(
                        f"dict.items() takes no arguments ({len(args)} given)"
                    )
                return [[k, v] for k, v in d.items()]

            return _BoundMethod(d, name, m_items)

        if name == "pop":

            def m_pop(args: list[Any], kwargs: dict[str, Any]) -> Any:
                self._check_no_kwargs("dict.pop", kwargs)
                if not (1 <= len(args) <= 2):
                    raise PTTypeError(
                        f"dict.pop() expected 1 or 2 arguments, got {len(args)}"
                    )
                key = args[0]
                self._ensure_hashable(key)
                if key in d:
                    return d.pop(key)
                if len(args) == 2:
                    return args[1]
                raise PTKeyError(f"Key not found: {key!r}")

            return _BoundMethod(d, name, m_pop)

        if name == "copy":

            def m_copy(args: list[Any], kwargs: dict[str, Any]) -> dict[Any, Any]:
                self._check_no_kwargs("dict.copy", kwargs)
                if len(args) != 0:
                    raise PTTypeError(f"dict.copy() takes no arguments ({len(args)} given)")
                return d.copy()

            return _BoundMethod(d, name, m_copy)

        raise PTTypeError(f"'dict' object has no attribute '{name}'")

    # --- Indexing & Slicing (Rule P1) ---

    def _eval_subscript_get(self, obj: Any, idx: Any) -> Any:
        if isinstance(obj, dict):
            self._ensure_hashable(idx)
            if idx not in obj:
                raise PTKeyError(f"Key not found: {idx!r}")
            return obj[idx]

        if isinstance(obj, (list, str, tuple)):
            if not _is_int(idx):
                raise PTTypeError(
                    f"sequence indices must be integers (not '{type(idx).__name__}')"
                )
            if self.use_semantic_inversions:
                # Rule P1: 1-based indexing; 0 and negative are INVALID
                if idx < 1 or idx > len(obj):
                    raise PTIndexError(
                        f"1-based index {idx} out of bounds for length {len(obj)} "
                        "(index 0 and negative indices are invalid in PotetoThon)"
                    )
                return obj[idx - 1]
            # syntax_only: standard Python 0-based indexing
            try:
                return obj[idx]
            except IndexError as exc:
                raise PTIndexError(str(exc)) from exc

        raise PTTypeError(f"'{type(obj).__name__}' object is not subscriptable")

    def _eval_subscript_set(self, obj: Any, idx: Any, value: Any) -> None:
        if isinstance(obj, dict):
            self._ensure_hashable(idx)
            obj[idx] = value
            return

        if isinstance(obj, list):
            if not _is_int(idx):
                raise PTTypeError(
                    f"list indices must be integers (not '{type(idx).__name__}')"
                )
            if self.use_semantic_inversions:
                if idx < 1 or idx > len(obj):
                    raise PTIndexError(
                        f"1-based index {idx} out of bounds for length {len(obj)} "
                        "(index 0 and negative indices are invalid in PotetoThon)"
                    )
                obj[idx - 1] = value
                return
            try:
                obj[idx] = value
                return
            except IndexError as exc:
                raise PTIndexError(str(exc)) from exc

        raise PTTypeError(
            f"'{type(obj).__name__}' object does not support item assignment"
        )

    def _eval_slice(
        self, obj: Any, start: Any, stop: Any, step: Any
    ) -> Any:
        if not isinstance(obj, (list, str, tuple)):
            raise PTTypeError(f"'{type(obj).__name__}' object is not subscriptable")

        for bound_name, bound_val in (("start", start), ("stop", stop), ("step", step)):
            if bound_val is not None and not _is_int(bound_val):
                raise PTTypeError(
                    f"slice {bound_name} must be an integer or None (not '{type(bound_val).__name__}')"
                )

        if step == 0:
            raise PTValueError("slice step cannot be zero")

        if not self.use_semantic_inversions:
            # syntax_only: standard Python slicing
            return obj[start:stop:step]

        # Rule P1: 1-based INCLUSIVE slicing
        n = len(obj)
        empty: Any = "" if isinstance(obj, str) else ([] if isinstance(obj, list) else ())
        actual_step = 1 if step is None else step

        if actual_step > 0:
            a = 1 if start is None else start
            b = n if stop is None else stop
            if a > b:
                return empty
            if a < 1 or b > n:
                raise PTIndexError(
                    f"1-based slice [{a}:{b}] out of bounds for length {n} "
                    "(requires 1 <= start and stop <= len)"
                )
            return obj[a - 1 : b : actual_step]
        else:
            a = n if start is None else start
            b = 1 if stop is None else stop
            if a < b:
                return empty
            if b < 1 or a > n:
                raise PTIndexError(
                    f"1-based slice [{a}:{b}:{actual_step}] out of bounds for length {n}"
                )
            py_stop = None if b == 1 else b - 2
            return obj[a - 1 : py_stop : actual_step]

    # --- Operators (Rules P4 & P7) ---

    def _eval_power(self, left: Any, right: Any) -> int | float:
        if not (_is_number(left) and _is_number(right)):
            raise PTTypeError(
                f"unsupported operand type(s) for power: '{type(left).__name__}' and '{type(right).__name__}'"
            )
        if abs(right) > self.MAX_EXPONENT:
            raise PTValueError(
                f"Exponent {right} exceeds maximum allowed magnitude {self.MAX_EXPONENT}"
            )
        if (
            isinstance(left, int)
            and isinstance(right, int)
            and right > 0
            and abs(left) > 1
            and left.bit_length() * right > self.MAX_POWER_BITS
        ):
            raise PTValueError("Power result exceeds maximum allowed bit size")
        try:
            res = left**right
        except ZeroDivisionError as exc:
            raise PTZeroDivError("0.0 cannot be raised to a negative power") from exc
        except OverflowError as exc:
            raise PTValueError("Power result overflowed float range") from exc
        if isinstance(res, complex):
            raise PTValueError("Complex numbers are not supported in PotetoThon")
        return res

    def _eval_binop(self, op: str, left: Any, right: Any) -> Any:
        if op == "+":
            if _is_number(left) and _is_number(right):
                return left + right
            if isinstance(left, str) and isinstance(right, str):
                # Rule P7: reversed concatenation
                return (right + left) if self.use_semantic_inversions else (left + right)
            if isinstance(left, list) and isinstance(right, list):
                return (right + left) if self.use_semantic_inversions else (left + right)
            if isinstance(left, tuple) and isinstance(right, tuple):
                return (right + left) if self.use_semantic_inversions else (left + right)
            raise PTTypeError(
                f"unsupported operand type(s) for +: '{type(left).__name__}' and '{type(right).__name__}'"
            )

        if op == "-":
            if _is_number(left) and _is_number(right):
                return left - right
            raise PTTypeError(
                f"unsupported operand type(s) for -: '{type(left).__name__}' and '{type(right).__name__}'"
            )

        if op == "*":
            if _is_number(left) and _is_number(right):
                return left * right
            if isinstance(left, (str, list, tuple)) and _is_int(right):
                if right <= 0:
                    return left * 0
                out_len = len(left) * right
                if out_len > self.max_steps:
                    raise PTStepLimitError(
                        f"Sequence repetition of length {out_len} exceeds step limit"
                    )
                if out_len > 0:
                    self._tick(min(out_len, self.max_steps))
                return left * right
            if _is_int(left) and isinstance(right, (str, list, tuple)):
                if left <= 0:
                    return right * 0
                out_len = len(right) * left
                if out_len > self.max_steps:
                    raise PTStepLimitError(
                        f"Sequence repetition of length {out_len} exceeds step limit"
                    )
                if out_len > 0:
                    self._tick(min(out_len, self.max_steps))
                return left * right
            raise PTTypeError(
                f"unsupported operand type(s) for *: '{type(left).__name__}' and '{type(right).__name__}'"
            )

        if op == "/":
            if not (_is_number(left) and _is_number(right)):
                raise PTTypeError(
                    f"unsupported operand type(s) for /: '{type(left).__name__}' and '{type(right).__name__}'"
                )
            if right == 0:
                raise PTZeroDivError("division by zero")
            # Rule P4: `/` is integer floor division; otherwise standard float division
            return (left // right) if self.use_syntax_inversions else (left / right)

        if op == "//":
            if not (_is_number(left) and _is_number(right)):
                raise PTTypeError(
                    f"unsupported operand type(s) for //: '{type(left).__name__}' and '{type(right).__name__}'"
                )
            if right == 0:
                raise PTZeroDivError("division by zero")
            # Rule P4: `//` is floating-point division; otherwise standard floor division
            return (left / right) if self.use_syntax_inversions else (left // right)

        if op == "%":
            if self.use_syntax_inversions:
                # Rule P4: `%` is exponentiation
                return self._eval_power(left, right)
            if not (_is_number(left) and _is_number(right)):
                raise PTTypeError(
                    f"unsupported operand type(s) for %: '{type(left).__name__}' and '{type(right).__name__}'"
                )
            if right == 0:
                raise PTZeroDivError("modulo by zero")
            return left % right

        if op == "**":
            if self.use_syntax_inversions:
                # Rule P4: `**` is modulo
                if not (_is_number(left) and _is_number(right)):
                    raise PTTypeError(
                        f"unsupported operand type(s) for **: '{type(left).__name__}' and '{type(right).__name__}'"
                    )
                if right == 0:
                    raise PTZeroDivError("modulo by zero")
                return left % right
            return self._eval_power(left, right)

        raise PTRuntimeError(f"Unknown binary operator {op!r}")

    def _apply_compare(self, op: str, left: Any, right: Any) -> bool:
        if op == "==":
            return bool(left == right)
        if op == "!=":
            return bool(left != right)
        if op == "is":
            return left is right
        if op == "is not":
            return left is not right
        if op in ("in", "not in"):
            if isinstance(right, str):
                if not isinstance(left, str):
                    raise PTTypeError(
                        f"'in <string>' requires string as left operand, not '{type(left).__name__}'"
                    )
                found = left in right
            elif isinstance(right, dict):
                self._ensure_hashable(left)
                found = left in right
            elif isinstance(right, (list, tuple)):
                found = left in right
            else:
                raise PTTypeError(
                    f"argument of type '{type(right).__name__}' is not iterable"
                )
            return found if op == "in" else (not found)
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
            raise PTTypeError(str(exc)) from exc
        raise PTRuntimeError(f"Unknown comparison operator {op!r}")

    # --- Invocation ---

    def _invoke_callable(
        self, callee: Any, args: list[Any], kwargs: dict[str, Any]
    ) -> Any:
        self._tick()
        if isinstance(callee, _BuiltinFunc):
            return callee.fn(args, kwargs)
        if isinstance(callee, _BuiltinType):
            return callee.constructor(args, kwargs)
        if isinstance(callee, _BoundMethod):
            return callee.fn(args, kwargs)
        if isinstance(callee, _UserFunction):
            self.call_depth += 1
            if self.call_depth > self.max_depth:
                self.call_depth -= 1
                raise PTRecursionError(
                    f"Maximum recursion depth ({self.max_depth}) exceeded"
                )
            try:
                local_env = Env(parent=callee.closure)
                param_names = [p[0] for p in callee.params]
                if len(args) > len(param_names):
                    raise PTTypeError(
                        f"{callee.name}() takes at most {len(param_names)} positional arguments "
                        f"but {len(args)} were given"
                    )
                bound: dict[str, Any] = {}
                for name, val in zip(param_names, args):
                    bound[name] = val
                for kw_name, kw_val in kwargs.items():
                    if kw_name not in param_names:
                        raise PTTypeError(
                            f"{callee.name}() got an unexpected keyword argument '{kw_name}'"
                        )
                    if kw_name in bound:
                        raise PTTypeError(
                            f"{callee.name}() got multiple values for argument '{kw_name}'"
                        )
                    bound[kw_name] = kw_val
                for p_name, default_val, has_default in callee.params:
                    if p_name in bound:
                        local_env.set_local(p_name, bound[p_name])
                    elif has_default:
                        local_env.set_local(p_name, default_val)
                    else:
                        raise PTTypeError(
                            f"{callee.name}() missing required positional argument: '{p_name}'"
                        )

                try:
                    self.exec_block(callee.body, local_env)
                except _ReturnSignal as ret:
                    return ret.value
                return None
            finally:
                self.call_depth -= 1

        raise PTTypeError(f"'{type(callee).__name__}' object is not callable")

    # --- Statement & Expression Execution ---

    def exec_program(self, program: Program) -> Env:
        global_env = Env(parent=self.builtins_env)
        self.exec_block(program.body, global_env)
        return global_env

    def exec_block(self, stmts: list[ASTNode], env: Env) -> None:
        for stmt in stmts:
            self.exec_stmt(stmt, env)

    def exec_stmt(self, stmt: ASTNode, env: Env) -> None:
        self._tick()

        if isinstance(stmt, PassStmt):
            return

        if isinstance(stmt, ExprStmt):
            self.eval_expr(stmt.expr, env)
            return

        if isinstance(stmt, Assign):
            val = self.eval_expr(stmt.value, env)
            if isinstance(stmt.target, Name):
                env.set_local(stmt.target.id, val)
            elif isinstance(stmt.target, Subscript):
                obj = self.eval_expr(stmt.target.obj, env)
                idx = self.eval_expr(stmt.target.index, env)
                self._eval_subscript_set(obj, idx, val)
            else:
                raise PTTypeError("Invalid assignment target")
            return

        if isinstance(stmt, ReturnStmt):
            val = None if stmt.value is None else self.eval_expr(stmt.value, env)
            raise _ReturnSignal(val)

        if isinstance(stmt, BreakStmt):
            raise _BreakSignal()

        if isinstance(stmt, ContinueStmt):
            raise _ContinueSignal()

        if isinstance(stmt, FuncDef):
            resolved_params: list[tuple[str, Any, bool]] = []
            for p_name, default_node in stmt.params:
                if default_node is None:
                    resolved_params.append((p_name, None, False))
                else:
                    resolved_params.append(
                        (p_name, self.eval_expr(default_node, env), True)
                    )
            fn_obj = _UserFunction(
                name=stmt.name,
                params=resolved_params,
                body=stmt.body,
                closure=env,
            )
            env.set_local(stmt.name, fn_obj)
            return

        if isinstance(stmt, IfStmt):
            for cond_node, body in stmt.branches:
                cond_val = self.eval_expr(cond_node, env)
                if self._branch_taken(cond_val):
                    self.exec_block(body, env)
                    return
            if stmt.else_body is not None:
                self.exec_block(stmt.else_body, env)
            return

        if isinstance(stmt, WhileStmt):
            while True:
                self._tick()
                cond_val = self.eval_expr(stmt.cond, env)
                if not self._branch_taken(cond_val):
                    break
                try:
                    self.exec_block(stmt.body, env)
                except _BreakSignal:
                    break
                except _ContinueSignal:
                    continue
            return

        if isinstance(stmt, ForStmt):
            iterable = self.eval_expr(stmt.iter_expr, env)
            items = self._to_seq_items(iterable)
            if self.use_semantic_inversions:
                items.reverse()  # Rule P6: iterate LAST to FIRST
            for item in items:
                self._tick()
                if len(stmt.targets) == 1:
                    env.set_local(stmt.targets[0], item)
                else:
                    unpacked = self._to_seq_items(item)
                    if len(unpacked) != len(stmt.targets):
                        raise PTValueError(
                            f"Cannot unpack {len(unpacked)} values into {len(stmt.targets)} targets"
                        )
                    for t_name, t_val in zip(stmt.targets, unpacked):
                        env.set_local(t_name, t_val)
                try:
                    self.exec_block(stmt.body, env)
                except _BreakSignal:
                    break
                except _ContinueSignal:
                    continue
            return

        raise PTRuntimeError(f"Unsupported statement node: {type(stmt).__name__}")

    def eval_expr(self, node: ASTNode, env: Env) -> Any:
        if isinstance(node, Literal):
            return node.value

        if isinstance(node, Name):
            return env.get(node.id)

        if isinstance(node, ListLiteral):
            return [self.eval_expr(el, env) for el in node.elements]

        if isinstance(node, TupleLiteral):
            return tuple(self.eval_expr(el, env) for el in node.elements)

        if isinstance(node, DictLiteral):
            res: dict[Any, Any] = {}
            for k_node, v_node in node.items:
                k = self.eval_expr(k_node, env)
                self._ensure_hashable(k)
                v = self.eval_expr(v_node, env)
                res[k] = v
            return res

        if isinstance(node, UnaryOp):
            val = self.eval_expr(node.operand, env)
            if node.op == "not":
                return not bool(val)
            if not _is_number(val):
                raise PTTypeError(
                    f"bad operand type for unary {node.op}: '{type(val).__name__}'"
                )
            return -val if node.op == "-" else +val

        if isinstance(node, BoolOp):
            left_val = self.eval_expr(node.left, env)
            if node.op == "and":
                return self.eval_expr(node.right, env) if bool(left_val) else left_val
            if node.op == "or":
                return left_val if bool(left_val) else self.eval_expr(node.right, env)
            raise PTRuntimeError(f"Unknown boolean operator {node.op!r}")

        if isinstance(node, BinOp):
            left_val = self.eval_expr(node.left, env)
            right_val = self.eval_expr(node.right, env)
            return self._eval_binop(node.op, left_val, right_val)

        if isinstance(node, Compare):
            left_val = self.eval_expr(node.left, env)
            for op, comp_node in zip(node.ops, node.comparators):
                right_val = self.eval_expr(comp_node, env)
                if not self._apply_compare(op, left_val, right_val):
                    return False
                left_val = right_val
            return True

        if isinstance(node, Subscript):
            obj = self.eval_expr(node.obj, env)
            idx = self.eval_expr(node.index, env)
            return self._eval_subscript_get(obj, idx)

        if isinstance(node, Slice):
            obj = self.eval_expr(node.obj, env)
            start = None if node.start is None else self.eval_expr(node.start, env)
            stop = None if node.stop is None else self.eval_expr(node.stop, env)
            step = None if node.step is None else self.eval_expr(node.step, env)
            return self._eval_slice(obj, start, stop, step)

        if isinstance(node, Attr):
            obj = self.eval_expr(node.obj, env)
            return self._get_bound_method(obj, node.name)

        if isinstance(node, Call):
            callee = self.eval_expr(node.func, env)
            args = [self.eval_expr(a, env) for a in node.args]
            kwargs = {k: self.eval_expr(v, env) for k, v in node.kwargs}
            return self._invoke_callable(callee, args, kwargs)

        raise PTRuntimeError(f"Unsupported expression node: {type(node).__name__}")


# =============================================================================
# Public API
# =============================================================================


def run_function(
    source: str,
    func_name: str,
    args: Sequence[Any],
    mode: str = "full",
    max_steps: int = 300_000,
    max_depth: int = 500,
) -> Any:
    """Parse and execute PotetoThon source, then invoke `func_name(*deepcopy(args))`."""
    program = parse(source, mode=mode)
    return _run_parsed_function(
        program=program,
        func_name=func_name,
        args=args,
        mode=mode,
        max_steps=max_steps,
        max_depth=max_depth,
    )


def _run_parsed_function(
    program: Program,
    func_name: str,
    args: Sequence[Any],
    mode: str = "full",
    max_steps: int = 300_000,
    max_depth: int = 500,
) -> Any:
    needed_limit = max_depth * 8 + 500
    old_limit = sys.getrecursionlimit()
    raised_limit = False
    if old_limit < needed_limit:
        sys.setrecursionlimit(needed_limit)
        raised_limit = True
    try:
        evaluator = Evaluator(mode=mode, max_steps=max_steps, max_depth=max_depth)
        global_env = evaluator.exec_program(program)
        if func_name not in global_env.values:
            raise PTNameError(f"Function '{func_name}' is not defined")
        fn = global_env.values[func_name]
        copied_args = [copy.deepcopy(a) for a in args]
        return evaluator._invoke_callable(fn, copied_args, {})
    except RecursionError as exc:
        raise PTRecursionError(
            f"Maximum recursion depth ({max_depth}) exceeded"
        ) from exc
    finally:
        if raised_limit:
            try:
                sys.setrecursionlimit(old_limit)
            except RecursionError:
                pass


def evaluate_tests(
    source: str,
    tests: Sequence[tuple[tuple[Any, ...], Any]],
    func_name: str = "solve",
    mode: str = "full",
    max_steps: int = 300_000,
    max_depth: int = 500,
) -> dict[str, Any]:
    """Evaluate PotetoThon source against a sequence of (args_tuple, expected) tests.

    Returns a dictionary:
      {
        "passed": bool,
        "num_passed": int,
        "num_total": int,
        "error_type": str | None,
        "error_message": str | None,
        "first_failure": dict | None,
      }
    """
    _validate_mode(mode)
    num_total = len(tests)

    try:
        program = parse(source, mode=mode)
    except PotetoThonError as exc:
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

    # If there are no test cases, still verify module executes and func_name is callable
    if num_total == 0:
        try:
            ev = Evaluator(mode=mode, max_steps=max_steps, max_depth=max_depth)
            genv = ev.exec_program(program)
            if func_name not in genv.values:
                raise PTNameError(f"Function '{func_name}' is not defined")
            fn = genv.values[func_name]
            if not isinstance(fn, (_UserFunction, _BuiltinFunc, _BuiltinType, _BoundMethod)):
                raise PTTypeError(f"'{func_name}' is not callable")
        except PotetoThonError as exc:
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
            actual = _run_parsed_function(
                program=program,
                func_name=func_name,
                args=args,
                mode=mode,
                max_steps=max_steps,
                max_depth=max_depth,
            )
        except PotetoThonError as exc:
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
    "VALID_MODES",
    "PotetoThonError",
    "PTParseError",
    "PTRuntimeError",
    "PTIndexError",
    "PTKeyError",
    "PTNameError",
    "PTTypeError",
    "PTZeroDivError",
    "PTValueError",
    "PTStepLimitError",
    "PTRecursionError",
    "Program",
    "Token",
    "tokenize",
    "parse",
    "run_function",
    "evaluate_tests",
    "strict_equal",
]
