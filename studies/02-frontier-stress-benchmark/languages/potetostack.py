"""PotetoStack: Pure concatenative stack-machine programming language.

Zero named local variables, no assignment, no random-access stack indexing,
and no array subscripting. All computation happens via postfix RPN operations
on an explicit Data Stack, an Auxiliary Stack (`>r`, `r>`, `r@`), immutable
lists/strings, and first-class quotations `[ ... ]`.
"""

from __future__ import annotations

import copy
import re
import sys
from dataclasses import dataclass
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PotetoStackError(Exception):
    """Base exception for all PotetoStack errors."""


class PotetoStackParseError(PotetoStackError):
    """Lexing or parsing error."""


class PotetoStackNameError(PotetoStackError):
    """Unknown word or missing entry word."""


class PotetoStackRuntimeError(PotetoStackError):
    """Base exception for execution errors."""


class PotetoStackStackError(PotetoStackRuntimeError):
    """Stack underflow, unbalanced stack exit, or combinator stack violation."""


class PotetoStackTypeError(PotetoStackRuntimeError):
    """Type mismatch in a primitive or combinator."""


class PotetoStackBoundsError(PotetoStackRuntimeError):
    """Empty sequence operation or out-of-range codepoint."""


class PotetoStackValueError(PotetoStackRuntimeError):
    """Invalid value conversion (e.g. str->int, ord)."""


class PotetoStackZeroDivError(PotetoStackRuntimeError):
    """Division or modulo by zero."""


class PotetoStackStepLimitError(PotetoStackRuntimeError):
    """Execution exceeded the configured step budget."""


class PotetoStackRecursionError(PotetoStackRuntimeError):
    """Execution exceeded the configured call depth limit."""


# ---------------------------------------------------------------------------
# Constants & AST / IR Types
# ---------------------------------------------------------------------------

MAX_SEQ_LEN = 200_000

_INT_RE = re.compile(r"^-?[0-9]+$")
_STR_TO_INT_RE = re.compile(r"^[+-]?[0-9]+$")

BUILTINS: frozenset[str] = frozenset(
    {
        # Data stack manipulation
        "dup",
        "drop",
        "swap",
        "over",
        "rot",
        "-rot",
        "nip",
        "tuck",
        "2dup",
        "2drop",
        "2swap",
        "depth",
        # Aux stack
        ">r",
        "r>",
        "r@",
        # Arithmetic, comparison, logic
        "+",
        "-",
        "*",
        "/",
        "%",
        "neg",
        "abs",
        "min",
        "max",
        "=",
        "!=",
        "<",
        "<=",
        ">",
        ">=",
        "and",
        "or",
        "not",
        # Immutable list & string ops
        "cons",
        "snoc",
        "uncons",
        "unsnoc",
        "head",
        "tail",
        "len",
        "empty?",
        "concat",
        "rev",
        "str-uncons",
        "str-chars",
        "str-join",
        "ord",
        "chr",
        "int->str",
        "str->int",
        # Higher-order combinators
        "call",
        "if",
        "when",
        "while",
        "dip",
        "bi",
        "each",
        "map",
        "filter",
    }
)


@dataclass(frozen=True)
class Token:
    kind: str  # COLON, SEMI, LBRACKET, RBRACKET, EMPTY_LIST, INT, BOOL, STR, WORD
    value: Any
    line: int
    col: int


@dataclass(frozen=True)
class PushLit:
    value: Any
    line: int
    col: int


@dataclass(frozen=True)
class WordCall:
    name: str
    line: int
    col: int


@dataclass(frozen=True)
class Quotation:
    ops: tuple[Any, ...]

    def __repr__(self) -> str:
        return f"Quotation({len(self.ops)} ops)"


@dataclass(frozen=True)
class Program:
    words: dict[str, tuple[Any, ...]]
    order: tuple[str, ...]


# ---------------------------------------------------------------------------
# Strict Type & Value Helpers
# ---------------------------------------------------------------------------


def _is_int(v: Any) -> bool:
    return type(v) is int


def _is_bool(v: Any) -> bool:
    return type(v) is bool


def _is_str(v: Any) -> bool:
    return type(v) is str


def _is_list(v: Any) -> bool:
    return type(v) is tuple


def _type_name(v: Any) -> str:
    if type(v) is bool:
        return "bool"
    if type(v) is int:
        return "int"
    if type(v) is str:
        return "str"
    if type(v) is tuple:
        return "list"
    if isinstance(v, Quotation):
        return "quotation"
    return type(v).__name__


def strict_equal(a: Any, b: Any) -> bool:
    """Strict structural equality where bool != int."""
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, Quotation):
        return a.ops == b.ops
    return a == b


def _to_internal(val: Any) -> Any:
    """Convert Python input value to immutable PotetoStack runtime value."""
    if type(val) in (int, bool, str):
        return val
    if isinstance(val, (list, tuple)):
        return tuple(_to_internal(x) for x in val)
    if isinstance(val, Quotation):
        return val
    raise PotetoStackTypeError(
        f"Unsupported input value type for PotetoStack: {type(val).__name__}"
    )


def _to_python(val: Any) -> Any:
    """Convert internal PotetoStack value back to standard Python value."""
    if type(val) is tuple:
        return [_to_python(x) for x in val]
    return val


# ---------------------------------------------------------------------------
# Lexer
# ---------------------------------------------------------------------------

_DELIMITERS = frozenset(" \t\r\n[];{}\"#")
_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "n": "\n",
    "t": "\t",
    "r": "\r",
    "0": "\0",
}


def tokenize(source: str) -> list[Token]:
    """Tokenize PotetoStack source code."""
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

        # Comment
        if ch == "#":
            while i < n and source[i] != "\n":
                i += 1
            continue

        start_line, start_col = line, col

        # Self-delimiting tokens
        if ch == "[":
            tokens.append(Token("LBRACKET", "[", start_line, start_col))
            i += 1
            col += 1
            continue
        if ch == "]":
            tokens.append(Token("RBRACKET", "]", start_line, start_col))
            i += 1
            col += 1
            continue
        if ch == ";":
            tokens.append(Token("SEMI", ";", start_line, start_col))
            i += 1
            col += 1
            continue
        if ch == "{":
            if i + 1 < n and source[i + 1] == "}":
                tokens.append(Token("EMPTY_LIST", (), start_line, start_col))
                i += 2
                col += 2
                continue
            raise PotetoStackParseError(
                f"Line {start_line}, col {start_col}: unexpected '{{'; "
                "only empty list literal '{}' is supported (build lists with 'cons' or 'snoc')"
            )
        if ch == "}":
            raise PotetoStackParseError(
                f"Line {start_line}, col {start_col}: unexpected '}}'"
            )

        # String literal
        if ch == '"':
            i += 1
            col += 1
            chars: list[str] = []
            closed = False
            while i < n:
                c = source[i]
                if c == '"':
                    i += 1
                    col += 1
                    closed = True
                    break
                if c == "\n":
                    raise PotetoStackParseError(
                        f"Line {start_line}, col {start_col}: unterminated string literal"
                    )
                if c == "\\":
                    i += 1
                    col += 1
                    if i >= n:
                        raise PotetoStackParseError(
                            f"Line {start_line}, col {start_col}: unterminated escape sequence"
                        )
                    esc = source[i]
                    if esc not in _ESCAPES:
                        raise PotetoStackParseError(
                            f"Line {line}, col {col}: invalid string escape '\\{esc}'"
                        )
                    chars.append(_ESCAPES[esc])
                    i += 1
                    col += 1
                else:
                    chars.append(c)
                    i += 1
                    col += 1
            if not closed:
                raise PotetoStackParseError(
                    f"Line {start_line}, col {start_col}: unterminated string literal"
                )
            tokens.append(Token("STR", "".join(chars), start_line, start_col))
            continue

        # Word / literal token
        start = i
        while i < n and source[i] not in _DELIMITERS:
            i += 1
            col += 1
        lexeme = source[start:i]

        if lexeme == ":":
            tokens.append(Token("COLON", ":", start_line, start_col))
        elif lexeme == "true":
            tokens.append(Token("BOOL", True, start_line, start_col))
        elif lexeme == "false":
            tokens.append(Token("BOOL", False, start_line, start_col))
        elif _INT_RE.match(lexeme):
            tokens.append(Token("INT", int(lexeme), start_line, start_col))
        else:
            tokens.append(Token("WORD", lexeme, start_line, start_col))

    return tokens


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def _parse_ops(
    tokens: list[Token], pos: int, end_kind: str, open_tok: Token
) -> tuple[tuple[Any, ...], int]:
    ops: list[Any] = []
    n = len(tokens)
    while pos < n:
        tok = tokens[pos]
        if tok.kind == end_kind:
            return tuple(ops), pos + 1
        if tok.kind == "LBRACKET":
            inner_ops, pos = _parse_ops(tokens, pos + 1, "RBRACKET", tok)
            ops.append(PushLit(Quotation(inner_ops), tok.line, tok.col))
            continue
        if tok.kind == "RBRACKET":
            raise PotetoStackParseError(
                f"Line {tok.line}, col {tok.col}: unexpected ']' without matching '['"
            )
        if tok.kind == "SEMI":
            raise PotetoStackParseError(
                f"Line {tok.line}, col {tok.col}: unexpected ';' before closing ']' "
                f"(opened at line {open_tok.line}, col {open_tok.col})"
            )
        if tok.kind == "COLON":
            raise PotetoStackParseError(
                f"Line {tok.line}, col {tok.col}: nested word definition ':' is not allowed"
            )
        if tok.kind in ("INT", "BOOL", "STR", "EMPTY_LIST"):
            ops.append(PushLit(tok.value, tok.line, tok.col))
            pos += 1
            continue
        if tok.kind == "WORD":
            ops.append(WordCall(tok.value, tok.line, tok.col))
            pos += 1
            continue
        raise PotetoStackParseError(
            f"Line {tok.line}, col {tok.col}: unexpected token {tok.value!r}"
        )

    expected = "';'" if end_kind == "SEMI" else "']'"
    raise PotetoStackParseError(
        f"Line {open_tok.line}, col {open_tok.col}: unclosed block, expected {expected}"
    )


def _validate_ops(ops: tuple[Any, ...], known_words: set[str]) -> None:
    for op in ops:
        if isinstance(op, WordCall):
            if op.name not in known_words:
                hint = ""
                if op.name in ("pick", "roll", "nth", "get", "set", "let", "var", "local"):
                    hint = " (random-access indexing and named local variables are forbidden in PotetoStack)"
                raise PotetoStackNameError(
                    f"Line {op.line}, col {op.col}: unknown word '{op.name}'{hint}"
                )
        elif isinstance(op, PushLit) and isinstance(op.value, Quotation):
            _validate_ops(op.value.ops, known_words)


def parse(source: str) -> Program:
    """Parse PotetoStack source into a validated Program."""
    tokens = tokenize(source)
    words: dict[str, tuple[Any, ...]] = {}
    order: list[str] = []
    pos = 0
    n = len(tokens)

    while pos < n:
        tok = tokens[pos]
        if tok.kind != "COLON":
            raise PotetoStackParseError(
                f"Line {tok.line}, col {tok.col}: top-level code must be word definitions "
                f"starting with ':', found {tok.value!r}"
            )
        if pos + 1 >= n:
            raise PotetoStackParseError(
                f"Line {tok.line}, col {tok.col}: expected word name after ':'"
            )
        name_tok = tokens[pos + 1]
        if name_tok.kind != "WORD":
            raise PotetoStackParseError(
                f"Line {name_tok.line}, col {name_tok.col}: invalid word name {name_tok.value!r}"
            )
        name = name_tok.value
        if name in BUILTINS:
            raise PotetoStackParseError(
                f"Line {name_tok.line}, col {name_tok.col}: cannot redefine builtin word '{name}'"
            )
        if name in words:
            raise PotetoStackParseError(
                f"Line {name_tok.line}, col {name_tok.col}: duplicate definition of word '{name}'"
            )
        body, pos = _parse_ops(tokens, pos + 2, "SEMI", tok)
        words[name] = body
        order.append(name)

    if not words:
        raise PotetoStackParseError("Program contains no word definitions")

    known = set(BUILTINS) | set(words.keys())
    for body in words.values():
        _validate_ops(body, known)

    return Program(words=words, order=tuple(order))


# ---------------------------------------------------------------------------
# Virtual Machine / Interpreter
# ---------------------------------------------------------------------------


class _VM:
    def __init__(self, program: Program, max_steps: int, max_depth: int) -> None:
        self.program = program
        self.max_steps = max_steps
        self.max_depth = max_depth
        self.steps = 0
        self.depth = 0
        self.data: list[Any] = []
        self.aux: list[Any] = []

    def _tick(self) -> None:
        self.steps += 1
        if self.steps > self.max_steps:
            raise PotetoStackStepLimitError(
                f"Step limit ({self.max_steps}) exceeded"
            )

    def _need(self, k: int, op: str) -> None:
        if len(self.data) < k:
            raise PotetoStackStackError(
                f"'{op}' requires {k} item(s) on data stack, found {len(self.data)}"
            )

    def _need_aux(self, k: int, op: str) -> None:
        if len(self.aux) < k:
            raise PotetoStackStackError(
                f"'{op}' requires {k} item(s) on aux stack, found {len(self.aux)}"
            )

    def _pop(self, op: str) -> Any:
        if not self.data:
            raise PotetoStackStackError(f"'{op}' data stack underflow")
        return self.data.pop()

    def _pop_int(self, op: str) -> int:
        v = self._pop(op)
        if not _is_int(v):
            raise PotetoStackTypeError(
                f"'{op}' expects int, got {_type_name(v)}"
            )
        return v

    def _pop_bool(self, op: str) -> bool:
        v = self._pop(op)
        if not _is_bool(v):
            raise PotetoStackTypeError(
                f"'{op}' expects strict bool, got {_type_name(v)}"
            )
        return v

    def _pop_str(self, op: str) -> str:
        v = self._pop(op)
        if not _is_str(v):
            raise PotetoStackTypeError(
                f"'{op}' expects str, got {_type_name(v)}"
            )
        return v

    def _pop_list(self, op: str) -> tuple[Any, ...]:
        v = self._pop(op)
        if not _is_list(v):
            raise PotetoStackTypeError(
                f"'{op}' expects list, got {_type_name(v)}"
            )
        return v

    def _pop_quot(self, op: str) -> Quotation:
        v = self._pop(op)
        if not isinstance(v, Quotation):
            raise PotetoStackTypeError(
                f"'{op}' expects quotation, got {_type_name(v)}"
            )
        return v

    def exec_ops(self, ops: tuple[Any, ...]) -> None:
        self.depth += 1
        if self.depth > self.max_depth:
            raise PotetoStackRecursionError(
                f"Maximum call depth ({self.max_depth}) exceeded"
            )
        try:
            for op in ops:
                self._tick()
                if isinstance(op, PushLit):
                    self.data.append(op.value)
                else:
                    self._exec_word(op.name)
        finally:
            self.depth -= 1

    def _exec_word(self, name: str) -> None:
        data = self.data
        aux = self.aux

        # User-defined word
        user_body = self.program.words.get(name)
        if user_body is not None:
            self.exec_ops(user_body)
            return

        # --- Data stack ops ---
        if name == "dup":
            self._need(1, name)
            data.append(data[-1])
        elif name == "drop":
            self._need(1, name)
            data.pop()
        elif name == "swap":
            self._need(2, name)
            data[-2], data[-1] = data[-1], data[-2]
        elif name == "over":
            self._need(2, name)
            data.append(data[-2])
        elif name == "rot":
            self._need(3, name)
            a, b, c = data[-3], data[-2], data[-1]
            data[-3], data[-2], data[-1] = b, c, a
        elif name == "-rot":
            self._need(3, name)
            a, b, c = data[-3], data[-2], data[-1]
            data[-3], data[-2], data[-1] = c, a, b
        elif name == "nip":
            self._need(2, name)
            del data[-2]
        elif name == "tuck":
            self._need(2, name)
            a, b = data[-2], data[-1]
            data[-2:] = [b, a, b]
        elif name == "2dup":
            self._need(2, name)
            data.append(data[-2])
            data.append(data[-2])
        elif name == "2drop":
            self._need(2, name)
            del data[-2:]
        elif name == "2swap":
            self._need(4, name)
            a, b, c, d = data[-4], data[-3], data[-2], data[-1]
            data[-4:] = [c, d, a, b]
        elif name == "depth":
            data.append(len(data))

        # --- Aux stack ops ---
        elif name == ">r":
            self._need(1, name)
            aux.append(data.pop())
        elif name == "r>":
            self._need_aux(1, name)
            data.append(aux.pop())
        elif name == "r@":
            self._need_aux(1, name)
            data.append(aux[-1])

        # --- Arithmetic ---
        elif name == "+":
            self._need(2, name)
            b = self._pop_int(name)
            a = self._pop_int(name)
            data.append(a + b)
        elif name == "-":
            self._need(2, name)
            b = self._pop_int(name)
            a = self._pop_int(name)
            data.append(a - b)
        elif name == "*":
            self._need(2, name)
            b = self._pop_int(name)
            a = self._pop_int(name)
            data.append(a * b)
        elif name == "/":
            self._need(2, name)
            b = self._pop_int(name)
            a = self._pop_int(name)
            if b == 0:
                raise PotetoStackZeroDivError("Division by zero")
            data.append(a // b)
        elif name == "%":
            self._need(2, name)
            b = self._pop_int(name)
            a = self._pop_int(name)
            if b == 0:
                raise PotetoStackZeroDivError("Modulo by zero")
            data.append(a % b)
        elif name == "neg":
            a = self._pop_int(name)
            data.append(-a)
        elif name == "abs":
            a = self._pop_int(name)
            data.append(abs(a))
        elif name == "min":
            self._need(2, name)
            b = self._pop_int(name)
            a = self._pop_int(name)
            data.append(a if a < b else b)
        elif name == "max":
            self._need(2, name)
            b = self._pop_int(name)
            a = self._pop_int(name)
            data.append(a if a > b else b)

        # --- Comparisons & Logic ---
        elif name == "=":
            self._need(2, name)
            b = data.pop()
            a = data.pop()
            data.append(strict_equal(a, b))
        elif name == "!=":
            self._need(2, name)
            b = data.pop()
            a = data.pop()
            data.append(not strict_equal(a, b))
        elif name in ("<", "<=", ">", ">="):
            self._need(2, name)
            b = data.pop()
            a = data.pop()
            if not ((_is_int(a) and _is_int(b)) or (_is_str(a) and _is_str(b))):
                raise PotetoStackTypeError(
                    f"'{name}' requires two ints or two strs, got "
                    f"{_type_name(a)} and {_type_name(b)}"
                )
            if name == "<":
                data.append(a < b)
            elif name == "<=":
                data.append(a <= b)
            elif name == ">":
                data.append(a > b)
            else:
                data.append(a >= b)
        elif name == "and":
            self._need(2, name)
            b = self._pop_bool(name)
            a = self._pop_bool(name)
            data.append(a and b)
        elif name == "or":
            self._need(2, name)
            b = self._pop_bool(name)
            a = self._pop_bool(name)
            data.append(a or b)
        elif name == "not":
            a = self._pop_bool(name)
            data.append(not a)

        # --- Immutable List & String Ops ---
        elif name == "cons":
            self._need(2, name)
            lst = self._pop_list(name)
            x = data.pop()
            if len(lst) + 1 > MAX_SEQ_LEN:
                raise PotetoStackRuntimeError(f"List length exceeds limit ({MAX_SEQ_LEN})")
            data.append((x,) + lst)
        elif name == "snoc":
            self._need(2, name)
            x = data.pop()
            lst = self._pop_list(name)
            if len(lst) + 1 > MAX_SEQ_LEN:
                raise PotetoStackRuntimeError(f"List length exceeds limit ({MAX_SEQ_LEN})")
            data.append(lst + (x,))
        elif name == "uncons":
            lst = self._pop_list(name)
            if not lst:
                raise PotetoStackBoundsError("'uncons' on empty list")
            data.append(lst[1:])
            data.append(lst[0])
        elif name == "unsnoc":
            lst = self._pop_list(name)
            if not lst:
                raise PotetoStackBoundsError("'unsnoc' on empty list")
            data.append(lst[:-1])
            data.append(lst[-1])
        elif name == "head":
            lst = self._pop_list(name)
            if not lst:
                raise PotetoStackBoundsError("'head' on empty list")
            data.append(lst[0])
        elif name == "tail":
            lst = self._pop_list(name)
            if not lst:
                raise PotetoStackBoundsError("'tail' on empty list")
            data.append(lst[1:])
        elif name == "len":
            seq = self._pop(name)
            if not (_is_list(seq) or _is_str(seq)):
                raise PotetoStackTypeError(
                    f"'len' expects list or str, got {_type_name(seq)}"
                )
            data.append(len(seq))
        elif name == "empty?":
            seq = self._pop(name)
            if not (_is_list(seq) or _is_str(seq)):
                raise PotetoStackTypeError(
                    f"'empty?' expects list or str, got {_type_name(seq)}"
                )
            data.append(len(seq) == 0)
        elif name == "concat":
            self._need(2, name)
            b = data.pop()
            a = data.pop()
            if _is_list(a) and _is_list(b):
                if len(a) + len(b) > MAX_SEQ_LEN:
                    raise PotetoStackRuntimeError(f"List length exceeds limit ({MAX_SEQ_LEN})")
                data.append(a + b)
            elif _is_str(a) and _is_str(b):
                if len(a) + len(b) > MAX_SEQ_LEN:
                    raise PotetoStackRuntimeError(f"String length exceeds limit ({MAX_SEQ_LEN})")
                data.append(a + b)
            else:
                raise PotetoStackTypeError(
                    f"'concat' expects two lists or two strs, got "
                    f"{_type_name(a)} and {_type_name(b)}"
                )
        elif name == "rev":
            seq = self._pop(name)
            if _is_list(seq) or _is_str(seq):
                data.append(seq[::-1])
            else:
                raise PotetoStackTypeError(
                    f"'rev' expects list or str, got {_type_name(seq)}"
                )
        elif name == "str-uncons":
            s = self._pop_str(name)
            if not s:
                raise PotetoStackBoundsError("'str-uncons' on empty str")
            data.append(s[1:])
            data.append(s[0])
        elif name == "str-chars":
            s = self._pop_str(name)
            data.append(tuple(s))
        elif name == "str-join":
            self._need(2, name)
            sep = self._pop_str(name)
            lst = self._pop_list(name)
            for item in lst:
                if not _is_str(item):
                    raise PotetoStackTypeError(
                        f"'str-join' requires list of str, found {_type_name(item)}"
                    )
            total_len = sum(len(x) for x in lst) + max(0, len(lst) - 1) * len(sep)
            if total_len > MAX_SEQ_LEN:
                raise PotetoStackRuntimeError(f"String length exceeds limit ({MAX_SEQ_LEN})")
            data.append(sep.join(lst))
        elif name == "ord":
            ch = self._pop_str(name)
            if len(ch) != 1:
                raise PotetoStackValueError(
                    f"'ord' expects 1-character str, got length {len(ch)}"
                )
            data.append(ord(ch))
        elif name == "chr":
            code = self._pop_int(name)
            if code < 0 or code > 0x10FFFF:
                raise PotetoStackBoundsError(f"'chr' codepoint out of range: {code}")
            data.append(chr(code))
        elif name == "int->str":
            v = self._pop_int(name)
            data.append(str(v))
        elif name == "str->int":
            s = self._pop_str(name)
            if not _STR_TO_INT_RE.match(s):
                raise PotetoStackValueError(f"'str->int' invalid integer string: {s!r}")
            data.append(int(s))

        # --- Higher-Order Combinators ---
        elif name == "call":
            q = self._pop_quot(name)
            self.exec_ops(q.ops)
        elif name == "if":
            self._need(3, name)
            else_q = self._pop_quot(name)
            then_q = self._pop_quot(name)
            cond = self._pop_bool(name)
            self.exec_ops(then_q.ops if cond else else_q.ops)
        elif name == "when":
            self._need(2, name)
            then_q = self._pop_quot(name)
            cond = self._pop_bool(name)
            if cond:
                self.exec_ops(then_q.ops)
        elif name == "while":
            self._need(2, name)
            body_q = self._pop_quot(name)
            pred_q = self._pop_quot(name)
            while True:
                self._tick()
                self.exec_ops(pred_q.ops)
                cond = self._pop_bool("while")
                if not cond:
                    break
                self.exec_ops(body_q.ops)
        elif name == "dip":
            self._need(2, name)
            q = self._pop_quot(name)
            saved = data.pop()
            self.exec_ops(q.ops)
            data.append(saved)
        elif name == "bi":
            self._need(3, name)
            q = self._pop_quot(name)
            p = self._pop_quot(name)
            x = data.pop()
            data.append(x)
            self.exec_ops(p.ops)
            data.append(x)
            self.exec_ops(q.ops)
        elif name == "each":
            self._need(2, name)
            q = self._pop_quot(name)
            lst = self._pop_list(name)
            for elem in lst:
                self._tick()
                data.append(elem)
                self.exec_ops(q.ops)
        elif name == "map":
            self._need(2, name)
            q = self._pop_quot(name)
            lst = self._pop_list(name)
            base_depth = len(data)
            out: list[Any] = []
            for elem in lst:
                self._tick()
                data.append(elem)
                self.exec_ops(q.ops)
                if len(data) != base_depth + 1:
                    raise PotetoStackStackError(
                        f"'map' quotation must leave net +0 items (1 result replacing element), "
                        f"expected stack depth {base_depth + 1}, got {len(data)}"
                    )
                out.append(data.pop())
            data.append(tuple(out))
        elif name == "filter":
            self._need(2, name)
            q = self._pop_quot(name)
            lst = self._pop_list(name)
            base_depth = len(data)
            out_f: list[Any] = []
            for elem in lst:
                self._tick()
                data.append(elem)
                self.exec_ops(q.ops)
                if len(data) != base_depth + 1:
                    raise PotetoStackStackError(
                        f"'filter' quotation must leave net +0 items (1 bool replacing element), "
                        f"expected stack depth {base_depth + 1}, got {len(data)}"
                    )
                keep = self._pop_bool("filter")
                if keep:
                    out_f.append(elem)
            data.append(tuple(out_f))
        else:
            raise PotetoStackNameError(f"Unknown word '{name}'")


def _run_program(
    program: Program,
    func_name: str,
    args: Sequence[Any],
    max_steps: int = 300_000,
    max_depth: int = 300,
) -> Any:
    if func_name not in program.words:
        raise PotetoStackNameError(f"Entry word '{func_name}' is not defined")

    old_limit = sys.getrecursionlimit()
    needed = max_depth * 4 + 200
    raised = False
    if old_limit < needed:
        sys.setrecursionlimit(needed)
        raised = True

    try:
        vm = _VM(program=program, max_steps=max_steps, max_depth=max_depth)
        for arg in args:
            vm.data.append(_to_internal(copy.deepcopy(arg)))
        vm.exec_ops(program.words[func_name])
        if len(vm.data) != 1:
            raise PotetoStackStackError(
                f"Entry word '{func_name}' must finish with exactly 1 item on data stack, "
                f"found {len(vm.data)}"
            )
        if len(vm.aux) != 0:
            raise PotetoStackStackError(
                f"Entry word '{func_name}' must finish with an empty aux stack, "
                f"found {len(vm.aux)} item(s)"
            )
        return _to_python(vm.data[0])
    except RecursionError as exc:
        raise PotetoStackRecursionError(
            f"Maximum call depth ({max_depth}) exceeded"
        ) from exc
    finally:
        if raised:
            try:
                sys.setrecursionlimit(old_limit)
            except RecursionError:
                pass


def run_function(
    source: str,
    func_name: str,
    args: Sequence[Any],
    max_steps: int = 300_000,
    max_depth: int = 300,
) -> Any:
    """Parse PotetoStack `source` and execute `func_name` with deep-copied `args`."""
    program = parse(source)
    return _run_program(
        program=program,
        func_name=func_name,
        args=args,
        max_steps=max_steps,
        max_depth=max_depth,
    )


def evaluate_tests(
    source: str,
    tests: Sequence[tuple[Sequence[Any], Any]],
    func_name: str = "solve",
    max_steps: int = 300_000,
    max_depth: int = 300,
) -> dict[str, Any]:
    """Evaluate PotetoStack `source` against a sequence of `(args_tuple, expected)` tests."""
    num_total = len(tests)
    try:
        program = parse(source)
    except PotetoStackError as err:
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
                max_steps=max_steps,
                max_depth=max_depth,
            )
        except PotetoStackError as err:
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
    "PotetoStackError",
    "PotetoStackParseError",
    "PotetoStackNameError",
    "PotetoStackRuntimeError",
    "PotetoStackStackError",
    "PotetoStackTypeError",
    "PotetoStackBoundsError",
    "PotetoStackValueError",
    "PotetoStackZeroDivError",
    "PotetoStackStepLimitError",
    "PotetoStackRecursionError",
    "Token",
    "PushLit",
    "WordCall",
    "Quotation",
    "Program",
    "tokenize",
    "parse",
    "run_function",
    "evaluate_tests",
    "strict_equal",
]
