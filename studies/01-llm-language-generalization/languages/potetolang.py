"""PotetoLang (v1.0) Lexer, Recursive-Descent Parser, AST, and Tree-Walking Evaluator.

Implements the complete PotetoLang formal specification with:
- Value-first rightward bindings (`=>`, `=>>`, `:=>`) and enforced immutability
- Prefix-bracket built-in operations (no infix operators)
- Strict booleans (`yay`/`nay`) and type-safe equality (`1 != yay`)
- 1-based indexing and 1-based inclusive slicing
- Lexical scoping, closures, recursion, and bounded step/recursion execution
"""

from __future__ import annotations

import copy
import functools
import math
import sys
from dataclasses import dataclass
from typing import Any, Sequence


# =============================================================================
# 1. Exception Hierarchy
# =============================================================================


class PotetoLangError(Exception):
    """Base exception for all PotetoLang parse and runtime errors."""


class PotetoParseError(PotetoLangError):
    """Raised on lexical or syntactic errors in PotetoLang source code."""

    def __init__(self, detail: str, line: int = 1, col: int = 1) -> None:
        self.detail = detail
        self.line = line
        self.col = col
        super().__init__(f"ParseError at line {line}, col {col}: {detail}")


class PotetoRuntimeError(PotetoLangError):
    """Base exception for all PotetoLang runtime errors."""


class PotetoMutabilityError(PotetoRuntimeError):
    """Raised when reassigning (`:=>`) an immutable variable, parameter, or walk variable."""


class PotetoRedeclareError(PotetoRuntimeError):
    """Raised when declaring (`=>` or `=>>` or `craft`) a name already declared in the same block."""


class PotetoNameError(PotetoRuntimeError):
    """Raised when referencing an undeclared variable, function, or built-in."""


class PotetoBoundsError(PotetoRuntimeError):
    """Raised on out-of-bounds 1-based indexing, slicing, or popping an empty list."""


class PotetoTypeError(PotetoRuntimeError):
    """Raised on type mismatches, strict boolean violations, or wrong argument counts."""


class PotetoKeyError(PotetoRuntimeError):
    """Raised when `get[map | key]` looks up a missing key."""


class PotetoZeroDivError(PotetoRuntimeError):
    """Raised on division, modulo, or negative power of zero."""


class PotetoStepLimitError(PotetoRuntimeError):
    """Raised when execution exceeds the configured step budget."""


class PotetoRecursionError(PotetoRuntimeError):
    """Raised when function call nesting exceeds the configured recursion depth."""


# =============================================================================
# 2. Strict Value Model & Helpers
# =============================================================================


def _is_bool(x: Any) -> bool:
    return type(x) is bool


def _is_int(x: Any) -> bool:
    return type(x) is int


def _is_float(x: Any) -> bool:
    return type(x) is float


def _is_num(x: Any) -> bool:
    t = type(x)
    return t is int or t is float


def _is_str(x: Any) -> bool:
    return type(x) is str


def _is_list(x: Any) -> bool:
    return type(x) is list


def _is_map(x: Any) -> bool:
    return isinstance(x, PotetoMap)


def _is_nil(x: Any) -> bool:
    return x is None


def _is_valid_map_key(k: Any) -> bool:
    t = type(k)
    return t is str or t is int or t is bool


def _type_name(x: Any) -> str:
    if x is None:
        return "nil"
    t = type(x)
    if t is bool:
        return "bool"
    if t is int:
        return "int"
    if t is float:
        return "float"
    if t is str:
        return "str"
    if t is list:
        return "list"
    if isinstance(x, PotetoMap):
        return "map"
    if isinstance(x, _PotetoFunction):
        return "function"
    return t.__name__


class PotetoMap:
    """Insertion-ordered map that distinguishes `int` keys from `bool` keys (e.g. `1` != `yay`)."""

    __slots__ = ("_entries",)

    def __init__(self, items: Sequence[tuple[Any, Any]] = ()) -> None:
        # Internal dict maps (type(key), key) -> (key, value)
        self._entries: dict[tuple[type, Any], tuple[Any, Any]] = {}
        for k, v in items:
            self.set_item(k, v)

    @staticmethod
    def _tag_key_for_write(key: Any) -> tuple[type, Any]:
        if not _is_valid_map_key(key):
            raise PotetoTypeError(
                f"map keys must be str, int, or bool, got {_type_name(key)}"
            )
        return (type(key), key)

    @staticmethod
    def _tag_key_for_lookup(key: Any) -> tuple[type, Any] | None:
        t = type(key)
        if t is str or t is int or t is bool:
            return (t, key)
        if t is list or isinstance(key, PotetoMap) or isinstance(key, _PotetoFunction):
            raise PotetoTypeError(
                f"unhashable map key of type {_type_name(key)} (expected str, int, or bool)"
            )
        # float / nil cannot be stored as map keys, so lookup simply misses
        return None

    def __len__(self) -> int:
        return len(self._entries)

    def has_key(self, key: Any) -> bool:
        tag = self._tag_key_for_lookup(key)
        if tag is None:
            return False
        return tag in self._entries

    def get_item(self, key: Any) -> Any:
        tag = self._tag_key_for_lookup(key)
        if tag is None or tag not in self._entries:
            raise PotetoKeyError(f"key {key!r} not found in map")
        return self._entries[tag][1]

    def get_or(self, key: Any, default: Any) -> Any:
        tag = self._tag_key_for_lookup(key)
        if tag is None or tag not in self._entries:
            return default
        return self._entries[tag][1]

    def set_item(self, key: Any, value: Any) -> None:
        tag = self._tag_key_for_write(key)
        self._entries[tag] = (key, value)

    def delete_key(self, key: Any) -> None:
        tag = self._tag_key_for_lookup(key)
        if tag is not None:
            self._entries.pop(tag, None)

    def keys_list(self) -> list[Any]:
        return [k for k, _ in self._entries.values()]

    def items_list(self) -> list[tuple[Any, Any]]:
        return list(self._entries.values())

    def copy(self) -> PotetoMap:
        new_map = PotetoMap()
        new_map._entries = dict(self._entries)
        return new_map

    def __repr__(self) -> str:
        inner = " | ".join(f"{k!r} => {v!r}" for k, v in self._entries.values())
        return f"%{{{inner}}}"


def strict_equal(a: Any, b: Any) -> bool:
    """Type-aware equality matching PotetoLang semantics.

    - `bool` only equals `bool` (`True != 1`, `False != 0`)
    - `int` and `float` compare numerically (`1 == 1.0`)
    - `None` only equals `None`
    - `list` and `dict`/`PotetoMap` compare recursively with strict bool distinction
    """
    ta = type(a)
    tb = type(b)

    if ta is bool or tb is bool:
        return ta is bool and tb is bool and a == b

    if (ta is int or ta is float) and (tb is int or tb is float):
        return a == b

    if a is None or b is None:
        return a is None and b is None

    if ta is str and tb is str:
        return a == b

    if ta is list and tb is list:
        if len(a) != len(b):
            return False
        return all(strict_equal(x, y) for x, y in zip(a, b))

    if isinstance(a, PotetoMap) and isinstance(b, PotetoMap):
        if len(a._entries) != len(b._entries):
            return False
        for tag, (_, va) in a._entries.items():
            if tag not in b._entries:
                return False
            if not strict_equal(va, b._entries[tag][1]):
                return False
        return True

    if ta is dict and tb is dict:
        if len(a) != len(b):
            return False
        tagged_b: dict[tuple[type, Any], Any] = {}
        for kb, vb in b.items():
            tk = (bool, kb) if type(kb) is bool else (type(kb), kb)
            tagged_b[tk] = vb
        for ka, va in a.items():
            tk = (bool, ka) if type(ka) is bool else (type(ka), ka)
            if tk not in tagged_b:
                return False
            if not strict_equal(va, tagged_b[tk]):
                return False
        return True

    if isinstance(a, PotetoMap) and tb is dict:
        if len(a._entries) != len(b):
            return False
        for kb, vb in b.items():
            tk = (bool, kb) if type(kb) is bool else (type(kb), kb)
            if tk not in a._entries:
                return False
            if not strict_equal(a._entries[tk][1], vb):
                return False
        return True

    if ta is dict and isinstance(b, PotetoMap):
        return strict_equal(b, a)

    return False


def _strict_compare_order(a: Any, b: Any, op: str) -> bool:
    """Strict ordering comparison for `lt`, `le`, `gt`, `ge`.

    Supports:
    - numbers (`int`/`float`, rejecting `bool`)
    - strings
    - lists (lexicographically, recursing on elements)
    """
    if _is_num(a) and _is_num(b):
        if op == "lt":
            return a < b
        if op == "le":
            return a <= b
        if op == "gt":
            return a > b
        return a >= b

    if _is_str(a) and _is_str(b):
        if op == "lt":
            return a < b
        if op == "le":
            return a <= b
        if op == "gt":
            return a > b
        return a >= b

    if _is_list(a) and _is_list(b):
        for x, y in zip(a, b):
            if _strict_compare_order(x, y, "lt"):
                return op in ("lt", "le")
            if _strict_compare_order(x, y, "gt"):
                return op in ("gt", "ge")
            if not strict_equal(x, y):
                # e.g. NaN inside list
                return False
        la, lb = len(a), len(b)
        if op == "lt":
            return la < lb
        if op == "le":
            return la <= lb
        if op == "gt":
            return la > lb
        return la >= lb

    raise PotetoTypeError(
        f"cannot compare {_type_name(a)} and {_type_name(b)} with '{op}'"
    )


def _validate_sortable_element(x: Any) -> None:
    if _is_num(x):
        if _is_float(x) and math.isnan(x):
            raise PotetoTypeError("cannot sort list containing NaN")
        return
    if _is_str(x):
        return
    if _is_list(x):
        for item in x:
            _validate_sortable_element(item)
        return
    raise PotetoTypeError(f"cannot sort element of type {_type_name(x)}")


def _sort_cmp(a: Any, b: Any) -> int:
    if _strict_compare_order(a, b, "lt"):
        return -1
    if _strict_compare_order(a, b, "gt"):
        return 1
    return 0


def _from_python(val: Any) -> Any:
    """Deep-copy a Python value into internal PotetoLang representation."""
    t = type(val)
    if val is None or t is bool or t is int or t is float or t is str:
        return val
    if t is list:
        return [_from_python(item) for item in val]
    if t is dict:
        pm = PotetoMap()
        for k, v in val.items():
            pm.set_item(_from_python(k), _from_python(v))
        return pm
    if isinstance(val, PotetoMap):
        return PotetoMap([(_from_python(k), _from_python(v)) for k, v in val.items_list()])
    return copy.deepcopy(val)


def _to_python(val: Any) -> Any:
    """Convert internal PotetoLang representation back to native Python values."""
    t = type(val)
    if val is None or t is bool or t is int or t is float or t is str:
        return val
    if t is list:
        return [_to_python(item) for item in val]
    if isinstance(val, PotetoMap):
        return {_to_python(k): _to_python(v) for k, v in val.items_list()}
    return val


def _format_poteto_str(val: Any, seen: set[int] | None = None) -> str:
    """Format a PotetoLang value as a string for `to_str[x]`."""
    if _is_str(val):
        return val
    if _is_bool(val):
        return "yay" if val else "nay"
    if _is_nil(val):
        return "nil"
    if _is_int(val) or _is_float(val):
        return str(val)
    if _is_list(val):
        if seen is None:
            seen = set()
        oid = id(val)
        if oid in seen:
            return "{...}"
        seen.add(oid)
        try:
            if not val:
                return "{}"
            inner = " | ".join(_format_poteto_str(item, seen) for item in val)
            return "{" + inner + "}"
        finally:
            seen.remove(oid)
    if _is_map(val):
        if seen is None:
            seen = set()
        oid = id(val)
        if oid in seen:
            return "%{...}"
        seen.add(oid)
        try:
            if len(val) == 0:
                return "%{}"
            inner = " | ".join(
                f"{_format_poteto_str(k, seen)} => {_format_poteto_str(v, seen)}"
                for k, v in val.items_list()
            )
            return "%{" + inner + "}"
        finally:
            seen.remove(oid)
    raise PotetoTypeError(f"cannot convert {_type_name(val)} to str")


# =============================================================================
# 3. Lexer
# =============================================================================


KEYWORDS: frozenset[str] = frozenset(
    {
        "yay",
        "nay",
        "nil",
        "when",
        "spin",
        "walk",
        "halt",
        "skip",
        "craft",
        "call",
        "yield",
    }
)


@dataclass(slots=True, frozen=True)
class Token:
    kind: str
    value: Any
    line: int
    col: int


def tokenize(source: str) -> list[Token]:
    """Tokenize PotetoLang source into a list of Tokens ending with EOF."""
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

        # Comments: `;;` to end of line
        if ch == ";":
            if i + 1 < n and source[i + 1] == ";":
                i += 2
                col += 2
                while i < n and source[i] != "\n":
                    i += 1
                    col += 1
                continue
            raise PotetoParseError(
                "unexpected ';'; PotetoLang uses '~' to terminate statements and ';;' for comments",
                line,
                col,
            )

        start_line = line
        start_col = col

        # Three-character tokens
        if i + 2 < n:
            tri = source[i : i + 3]
            if tri == "=>>":
                tokens.append(Token("DECL_MUT", "=>>", start_line, start_col))
                i += 3
                col += 3
                continue
            if tri == ":=>":
                tokens.append(Token("REASSIGN", ":=>", start_line, start_col))
                i += 3
                col += 3
                continue

        # Two-character tokens (valid and diagnostic-invalid)
        if i + 1 < n:
            pair = source[i : i + 2]
            if pair == "=>":
                tokens.append(Token("DECL_IMMUT", "=>", start_line, start_col))
                i += 2
                col += 2
                continue
            if pair == "%{":
                tokens.append(Token("MAP_OPEN", "%{", start_line, start_col))
                i += 2
                col += 2
                continue
            if pair == "<<":
                tokens.append(Token("BLOCK_OPEN", "<<", start_line, start_col))
                i += 2
                col += 2
                continue
            if pair == ">>":
                tokens.append(Token("BLOCK_CLOSE", ">>", start_line, start_col))
                i += 2
                col += 2
                continue
            if pair in ("==", "!=", "<=", ">=", "&&", "||", "//", "**", "+=", "-=", "*=", "/="):
                raise PotetoParseError(
                    f"unexpected infix operator '{pair}'; PotetoLang has no infix operators "
                    "(use prefix built-ins like eq[a | b], add[a | b], both[a | b])",
                    start_line,
                    start_col,
                )
            if pair == ":=":
                raise PotetoParseError(
                    "unexpected ':='; use ':=>' for mutable variable reassignment",
                    start_line,
                    start_col,
                )
            if pair == "->":
                raise PotetoParseError(
                    "unexpected '->'; use '=>' for immutable binding or '=>>' for mutable binding",
                    start_line,
                    start_col,
                )
            if pair == "<-":
                raise PotetoParseError(
                    "unexpected '<-'; PotetoLang uses rightward bindings: 'expr => name ~'",
                    start_line,
                    start_col,
                )

        # Single-character punctuation tokens
        if ch == "~":
            tokens.append(Token("TILDE", "~", start_line, start_col))
            i += 1
            col += 1
            continue
        if ch == "|":
            tokens.append(Token("PIPE", "|", start_line, start_col))
            i += 1
            col += 1
            continue
        if ch == "?":
            tokens.append(Token("QUESTION", "?", start_line, start_col))
            i += 1
            col += 1
            continue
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
        if ch == "{":
            tokens.append(Token("LBRACE", "{", start_line, start_col))
            i += 1
            col += 1
            continue
        if ch == "}":
            tokens.append(Token("RBRACE", "}", start_line, start_col))
            i += 1
            col += 1
            continue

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
                    raise PotetoParseError(
                        "unterminated string literal (raw newline inside quotes)",
                        start_line,
                        start_col,
                    )
                if c == "\\":
                    if i + 1 >= n:
                        raise PotetoParseError(
                            "unterminated escape sequence in string literal",
                            line,
                            col,
                        )
                    esc = source[i + 1]
                    if esc == "n":
                        chars.append("\n")
                    elif esc == "t":
                        chars.append("\t")
                    elif esc == "r":
                        chars.append("\r")
                    elif esc == '"':
                        chars.append('"')
                    elif esc == "\\":
                        chars.append("\\")
                    else:
                        raise PotetoParseError(
                            f"invalid escape sequence '\\{esc}' in string literal",
                            line,
                            col,
                        )
                    i += 2
                    col += 2
                else:
                    chars.append(c)
                    i += 1
                    col += 1
            if not closed:
                raise PotetoParseError(
                    "unterminated string literal", start_line, start_col
                )
            tokens.append(Token("STRING", "".join(chars), start_line, start_col))
            continue

        # Numeric literal: optional `-` ONLY when immediately followed by ASCII digit
        if ch.isdigit() or (ch == "-" and i + 1 < n and source[i + 1].isdigit()):
            j = i
            if ch == "-":
                j += 1
            while j < n and source[j].isdigit():
                j += 1
            is_float = False
            if j < n and source[j] == ".":
                if j + 1 < n and source[j + 1].isdigit():
                    is_float = True
                    j += 1
                    while j < n and source[j].isdigit():
                        j += 1
                else:
                    raise PotetoParseError(
                        f"malformed float literal '{source[i : j + 1]}'",
                        start_line,
                        start_col,
                    )
            if j < n and (source[j].isalpha() or source[j] == "_"):
                raise PotetoParseError(
                    f"invalid numeric literal suffix in '{source[i : j + 1]}'",
                    start_line,
                    start_col,
                )
            lexeme = source[i:j]
            if is_float:
                tokens.append(Token("FLOAT", float(lexeme), start_line, start_col))
            else:
                tokens.append(Token("INT", int(lexeme), start_line, start_col))
            col += j - i
            i = j
            continue

        # Identifiers and keywords: [a-zA-Z_][a-zA-Z0-9_]*
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (source[j].isalnum() or source[j] == "_"):
                j += 1
            ident = source[i:j]
            kind = ident.upper() if ident in KEYWORDS else "IDENT"
            tokens.append(Token(kind, ident, start_line, start_col))
            col += j - i
            i = j
            continue

        # Diagnostic error messages for common disallowed syntax
        if ch == ",":
            raise PotetoParseError(
                "unexpected comma ','; PotetoLang uses '|' as separator, never ','",
                start_line,
                start_col,
            )
        if ch == "=":
            raise PotetoParseError(
                "unexpected '='; PotetoLang uses rightward bindings: "
                "'expr => name ~' (immutable), 'expr =>> name ~' (mutable), 'expr :=> name ~' (reassign)",
                start_line,
                start_col,
            )
        if ch == "-":
            raise PotetoParseError(
                "unexpected infix operator '-'; PotetoLang has no infix operators "
                "(use sub[a | b] or neg[a]; negative numeric literals must have '-' immediately before a digit)",
                start_line,
                start_col,
            )
        if ch in ("+", "*", "/", "%", "<", ">", "!", "&", "^"):
            raise PotetoParseError(
                f"unexpected infix operator '{ch}'; PotetoLang has no infix operators "
                "(use prefix built-ins like add[a | b], mul[a | b], lt[a | b])",
                start_line,
                start_col,
            )
        if ch in ("(", ")"):
            raise PotetoParseError(
                f"unexpected '{ch}'; PotetoLang uses '[...]' for calls/conditions, "
                "'{...}' for lists, and '<<...>>' for blocks",
                start_line,
                start_col,
            )
        if ch == ":":
            raise PotetoParseError(
                "unexpected ':'; PotetoLang uses '<< ... >>' for blocks and ':=>' for reassignment",
                start_line,
                start_col,
            )
        if ch == ".":
            raise PotetoParseError(
                "unexpected '.'; PotetoLang has no dot/method syntax (use prefix built-ins like push[xs | x])",
                start_line,
                start_col,
            )
        if ch == "'":
            raise PotetoParseError(
                "unexpected single quote \"'\"; PotetoLang strings use double quotes '\"...\"'",
                start_line,
                start_col,
            )

        raise PotetoParseError(f"unexpected character {ch!r}", start_line, start_col)

    tokens.append(Token("EOF", None, line, col))
    return tokens


# =============================================================================
# 4. AST Nodes
# =============================================================================


class Expr:
    """Base AST expression node."""

    __slots__ = ()


class Stmt:
    """Base AST statement node."""

    __slots__ = ()


@dataclass(slots=True)
class Program:
    stmts: list[Stmt]


@dataclass(slots=True)
class LiteralExpr(Expr):
    value: Any
    line: int
    col: int


@dataclass(slots=True)
class VarRef(Expr):
    name: str
    line: int
    col: int


@dataclass(slots=True)
class ListLit(Expr):
    elements: list[Expr]
    line: int
    col: int


@dataclass(slots=True)
class MapLit(Expr):
    entries: list[tuple[Expr, Expr]]
    line: int
    col: int


@dataclass(slots=True)
class BuiltinCall(Expr):
    name: str
    args: list[Expr]
    line: int
    col: int


@dataclass(slots=True)
class FuncCall(Expr):
    name: str
    args: list[Expr]
    line: int
    col: int


@dataclass(slots=True)
class BindImmutStmt(Stmt):
    expr: Expr
    name: str
    line: int
    col: int


@dataclass(slots=True)
class BindMutStmt(Stmt):
    expr: Expr
    name: str
    line: int
    col: int


@dataclass(slots=True)
class ReassignStmt(Stmt):
    expr: Expr
    name: str
    line: int
    col: int


@dataclass(slots=True)
class ExprStmt(Stmt):
    expr: Expr
    line: int
    col: int


@dataclass(slots=True)
class YieldStmt(Stmt):
    expr: Expr | None
    line: int
    col: int


@dataclass(slots=True)
class HaltStmt(Stmt):
    line: int
    col: int


@dataclass(slots=True)
class SkipStmt(Stmt):
    line: int
    col: int


@dataclass(slots=True)
class WhenBranch:
    cond: Expr | None  # None represents wildcard `_`
    body: list[Stmt]
    line: int
    col: int


@dataclass(slots=True)
class WhenStmt(Stmt):
    branches: list[WhenBranch]
    line: int
    col: int


@dataclass(slots=True)
class SpinStmt(Stmt):
    cond: Expr
    body: list[Stmt]
    line: int
    col: int


@dataclass(slots=True)
class WalkStmt(Stmt):
    iterable: Expr
    var_name: str
    body: list[Stmt]
    line: int
    col: int


@dataclass(slots=True)
class CraftStmt(Stmt):
    name: str
    params: list[str]
    body: list[Stmt]
    line: int
    col: int


# =============================================================================
# 5. Recursive-Descent Parser
# =============================================================================


_PYTHON_KEYWORD_HINTS: dict[str, str] = {
    "def": "use 'craft fname [p1 | p2] << ... >>' to define functions",
    "if": "use 'when << cond ? << ... >> >>' for branching",
    "elif": "add another guard 'cond ? << ... >>' inside 'when << ... >>'",
    "else": "use wildcard '_ ? << ... >>' inside 'when << ... >>'",
    "while": "use 'spin [cond] << ... >>' for while loops",
    "for": "use 'walk expr => item << ... >>' for loops",
    "return": "use 'yield expr ~' to return values",
    "break": "use 'halt ~' to break out of loops",
    "continue": "use 'skip ~' to continue to next loop iteration",
    "True": "use 'yay' for boolean true",
    "False": "use 'nay' for boolean false",
    "None": "use 'nil' for null",
    "and": "use 'both[a | b]' for boolean AND",
    "or": "use 'either[a | b]' for boolean OR",
    "not": "use 'flip[a]' for boolean NOT",
}


class _Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.loop_depth = 0
        self.func_depth = 0

    def _cur(self) -> Token:
        return self.tokens[self.pos]

    def _peek(self, offset: int = 1) -> Token:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def _advance(self) -> Token:
        tok = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def _expect(self, kind: str, message: str | None = None) -> Token:
        tok = self._cur()
        if tok.kind != kind:
            if message is not None:
                raise PotetoParseError(
                    f"{message}, got {tok.kind} ({tok.value!r})", tok.line, tok.col
                )
            raise PotetoParseError(
                f"expected {kind}, got {tok.kind} ({tok.value!r})", tok.line, tok.col
            )
        return self._advance()

    def _expect_tilde(self, context: str) -> Token:
        tok = self._cur()
        if tok.kind != "TILDE":
            raise PotetoParseError(
                f"missing '~' statement terminator after {context} (got {tok.kind} {tok.value!r})",
                tok.line,
                tok.col,
            )
        return self._advance()

    def parse_program(self) -> Program:
        stmts: list[Stmt] = []
        while self._cur().kind != "EOF":
            stmts.append(self._parse_stmt())
        return Program(stmts=stmts)

    def _parse_block(self) -> list[Stmt]:
        self._expect("BLOCK_OPEN", "expected '<<' to open block")
        stmts: list[Stmt] = []
        while self._cur().kind not in ("BLOCK_CLOSE", "EOF"):
            stmts.append(self._parse_stmt())
        self._expect("BLOCK_CLOSE", "expected '>>' to close block")
        return stmts

    def _parse_stmt(self) -> Stmt:
        tok = self._cur()
        kind = tok.kind

        if kind == "CRAFT":
            return self._parse_craft()
        if kind == "WHEN":
            return self._parse_when()
        if kind == "SPIN":
            return self._parse_spin()
        if kind == "WALK":
            return self._parse_walk()
        if kind == "YIELD":
            return self._parse_yield()
        if kind == "HALT":
            return self._parse_halt()
        if kind == "SKIP":
            return self._parse_skip()
        if kind == "TILDE":
            raise PotetoParseError(
                "unexpected '~'; block constructs (craft/when/spin/walk) do not take a trailing '~', "
                "and empty statements are not allowed",
                tok.line,
                tok.col,
            )

        # Expression-led statement: `expr => name ~`, `expr =>> name ~`, `expr :=> name ~`, or `expr ~`
        expr = self._parse_expr()
        nxt = self._cur()

        if nxt.kind == "DECL_IMMUT":
            self._advance()
            name_tok = self._expect("IDENT", "expected variable name after '=>'")
            self._expect_tilde(f"immutable binding '=> {name_tok.value}'")
            return BindImmutStmt(expr=expr, name=name_tok.value, line=tok.line, col=tok.col)

        if nxt.kind == "DECL_MUT":
            self._advance()
            name_tok = self._expect("IDENT", "expected variable name after '=>>'")
            self._expect_tilde(f"mutable binding '=>> {name_tok.value}'")
            return BindMutStmt(expr=expr, name=name_tok.value, line=tok.line, col=tok.col)

        if nxt.kind == "REASSIGN":
            self._advance()
            name_tok = self._expect("IDENT", "expected variable name after ':=>'")
            self._expect_tilde(f"reassignment ':=> {name_tok.value}'")
            return ReassignStmt(expr=expr, name=name_tok.value, line=tok.line, col=tok.col)

        if nxt.kind == "TILDE":
            self._advance()
            return ExprStmt(expr=expr, line=tok.line, col=tok.col)

        # Helpful diagnostic when missing `~` or using non-PotetoLang syntax
        hint = ""
        if isinstance(expr, VarRef) and expr.name in _PYTHON_KEYWORD_HINTS:
            hint = f" (hint: {_PYTHON_KEYWORD_HINTS[expr.name]})"
        elif nxt.kind == "LBRACKET":
            hint = " (PotetoLang does not support expr[i] subscripting; use at[seq | i])"
        elif nxt.kind in ("INT", "FLOAT") and isinstance(nxt.value, (int, float)) and nxt.value < 0:
            hint = " (no infix subtraction; use sub[a | b])"

        raise PotetoParseError(
            f"missing '~' statement terminator (expected '~', '=>', '=>>', or ':=>', "
            f"got {nxt.kind} {nxt.value!r}){hint}",
            nxt.line,
            nxt.col,
        )

    def _parse_craft(self) -> CraftStmt:
        tok = self._advance()  # 'craft'
        name_tok = self._expect("IDENT", "expected function name after 'craft'")
        self._expect("LBRACKET", "expected '[' for parameter list after function name")
        params: list[str] = []
        if self._cur().kind != "RBRACKET":
            p = self._expect("IDENT", "expected parameter name in 'craft' parameter list")
            params.append(p.value)
            while self._cur().kind == "PIPE":
                self._advance()
                p = self._expect("IDENT", "expected parameter name after '|' in 'craft'")
                params.append(p.value)
        self._expect(
            "RBRACKET",
            "expected ']' or '|' in 'craft' parameter list",
        )

        saved_loop_depth = self.loop_depth
        self.loop_depth = 0
        self.func_depth += 1
        try:
            body = self._parse_block()
        finally:
            self.func_depth -= 1
            self.loop_depth = saved_loop_depth

        return CraftStmt(
            name=name_tok.value, params=params, body=body, line=tok.line, col=tok.col
        )

    def _parse_when(self) -> WhenStmt:
        tok = self._advance()  # 'when'
        self._expect("BLOCK_OPEN", "expected '<<' after 'when'")
        branches: list[WhenBranch] = []
        while self._cur().kind not in ("BLOCK_CLOSE", "EOF"):
            btok = self._cur()
            if btok.kind == "IDENT" and btok.value == "_" and self._peek().kind == "QUESTION":
                self._advance()  # '_'
                self._advance()  # '?'
                body = self._parse_block()
                branches.append(WhenBranch(cond=None, body=body, line=btok.line, col=btok.col))
            else:
                cond = self._parse_expr()
                self._expect("QUESTION", "expected '?' after guard expression in 'when'")
                body = self._parse_block()
                branches.append(WhenBranch(cond=cond, body=body, line=btok.line, col=btok.col))
        self._expect("BLOCK_CLOSE", "expected '>>' to close 'when' block")
        return WhenStmt(branches=branches, line=tok.line, col=tok.col)

    def _parse_spin(self) -> SpinStmt:
        tok = self._advance()  # 'spin'
        self._expect("LBRACKET", "expected '[' for condition after 'spin'")
        cond = self._parse_expr()
        self._expect("RBRACKET", "expected ']' after 'spin' condition")
        self.loop_depth += 1
        try:
            body = self._parse_block()
        finally:
            self.loop_depth -= 1
        return SpinStmt(cond=cond, body=body, line=tok.line, col=tok.col)

    def _parse_walk(self) -> WalkStmt:
        tok = self._advance()  # 'walk'
        iterable = self._parse_expr()
        nxt = self._cur()
        if nxt.kind in ("DECL_MUT", "REASSIGN"):
            raise PotetoParseError(
                f"'walk' loop variables are always immutable; use 'walk <expr> => <name> << ... >>', not '{nxt.value}'",
                nxt.line,
                nxt.col,
            )
        self._expect("DECL_IMMUT", "expected '=>' after iterable in 'walk'")
        var_tok = self._expect("IDENT", "expected loop variable name after '=>' in 'walk'")
        self.loop_depth += 1
        try:
            body = self._parse_block()
        finally:
            self.loop_depth -= 1
        return WalkStmt(
            iterable=iterable,
            var_name=var_tok.value,
            body=body,
            line=tok.line,
            col=tok.col,
        )

    def _parse_yield(self) -> YieldStmt:
        tok = self._advance()  # 'yield'
        if self.func_depth == 0:
            raise PotetoParseError(
                "'yield' can only be used inside a 'craft' function",
                tok.line,
                tok.col,
            )
        if self._cur().kind == "TILDE":
            self._advance()
            return YieldStmt(expr=None, line=tok.line, col=tok.col)
        expr = self._parse_expr()
        self._expect_tilde("'yield' expression")
        return YieldStmt(expr=expr, line=tok.line, col=tok.col)

    def _parse_halt(self) -> HaltStmt:
        tok = self._advance()  # 'halt'
        if self.loop_depth == 0:
            raise PotetoParseError(
                "'halt' can only be used inside a 'spin' or 'walk' loop",
                tok.line,
                tok.col,
            )
        self._expect_tilde("'halt'")
        return HaltStmt(line=tok.line, col=tok.col)

    def _parse_skip(self) -> SkipStmt:
        tok = self._advance()  # 'skip'
        if self.loop_depth == 0:
            raise PotetoParseError(
                "'skip' can only be used inside a 'spin' or 'walk' loop",
                tok.line,
                tok.col,
            )
        self._expect_tilde("'skip'")
        return SkipStmt(line=tok.line, col=tok.col)

    def _parse_arg_list(self, context: str) -> list[Expr]:
        self._expect("LBRACKET", f"expected '[' to start argument list for {context}")
        args: list[Expr] = []
        if self._cur().kind != "RBRACKET":
            args.append(self._parse_expr())
            while self._cur().kind == "PIPE":
                self._advance()
                args.append(self._parse_expr())
        self._expect(
            "RBRACKET",
            f"expected ']' or '|' in argument list for {context}",
        )
        return args

    def _parse_expr(self) -> Expr:
        tok = self._cur()
        kind = tok.kind

        if kind in ("INT", "FLOAT", "STRING"):
            self._advance()
            return LiteralExpr(value=tok.value, line=tok.line, col=tok.col)

        if kind == "YAY":
            self._advance()
            return LiteralExpr(value=True, line=tok.line, col=tok.col)

        if kind == "NAY":
            self._advance()
            return LiteralExpr(value=False, line=tok.line, col=tok.col)

        if kind == "NIL":
            self._advance()
            return LiteralExpr(value=None, line=tok.line, col=tok.col)

        if kind == "LBRACE":
            return self._parse_list_lit()

        if kind == "MAP_OPEN":
            return self._parse_map_lit()

        if kind == "CALL":
            self._advance()
            fname_tok = self._expect("IDENT", "expected function name after 'call'")
            args = self._parse_arg_list(f"call {fname_tok.value}")
            return FuncCall(name=fname_tok.value, args=args, line=tok.line, col=tok.col)

        if kind == "IDENT":
            self._advance()
            if self._cur().kind == "LBRACKET":
                args = self._parse_arg_list(f"built-in '{tok.value}'")
                return BuiltinCall(name=tok.value, args=args, line=tok.line, col=tok.col)
            return VarRef(name=tok.value, line=tok.line, col=tok.col)

        raise PotetoParseError(
            f"expected expression, got {kind} ({tok.value!r})", tok.line, tok.col
        )

    def _parse_list_lit(self) -> ListLit:
        tok = self._advance()  # '{'
        elements: list[Expr] = []
        if self._cur().kind != "RBRACE":
            elements.append(self._parse_expr())
            while self._cur().kind == "PIPE":
                self._advance()
                elements.append(self._parse_expr())
        self._expect("RBRACE", "expected '}' or '|' in list literal")
        return ListLit(elements=elements, line=tok.line, col=tok.col)

    def _parse_map_lit(self) -> MapLit:
        tok = self._advance()  # '%{'
        entries: list[tuple[Expr, Expr]] = []
        if self._cur().kind != "RBRACE":
            k = self._parse_expr()
            self._expect("DECL_IMMUT", "expected '=>' between map key and value")
            v = self._parse_expr()
            entries.append((k, v))
            while self._cur().kind == "PIPE":
                self._advance()
                k = self._parse_expr()
                self._expect("DECL_IMMUT", "expected '=>' between map key and value")
                v = self._parse_expr()
                entries.append((k, v))
        self._expect("RBRACE", "expected '}' or '|' in map literal")
        return MapLit(entries=entries, line=tok.line, col=tok.col)


def parse(source: str) -> Program:
    """Parse PotetoLang source code into an AST `Program`."""
    tokens = tokenize(source)
    return _Parser(tokens).parse_program()


# =============================================================================
# 6. Runtime Environment, Closures, and Control-Flow Signals
# =============================================================================


@dataclass(slots=True)
class _Binding:
    value: Any
    mutable: bool


class _Env:
    __slots__ = ("bindings", "parent")

    def __init__(self, parent: _Env | None = None) -> None:
        self.bindings: dict[str, _Binding] = {}
        self.parent = parent

    def define(self, name: str, value: Any, mutable: bool) -> None:
        if name in self.bindings:
            raise PotetoRedeclareError(
                f"variable '{name}' is already declared in the current block"
            )
        self.bindings[name] = _Binding(value=value, mutable=mutable)

    def get(self, name: str) -> Any:
        env: _Env | None = self
        while env is not None:
            binding = env.bindings.get(name)
            if binding is not None:
                return binding.value
            env = env.parent
        raise PotetoNameError(f"undefined variable '{name}'")

    def lookup_binding(self, name: str) -> _Binding | None:
        env: _Env | None = self
        while env is not None:
            binding = env.bindings.get(name)
            if binding is not None:
                return binding
            env = env.parent
        return None

    def reassign(self, name: str, value: Any) -> None:
        env: _Env | None = self
        while env is not None:
            binding = env.bindings.get(name)
            if binding is not None:
                if not binding.mutable:
                    raise PotetoMutabilityError(
                        f"cannot reassign immutable variable '{name}' with ':=>' "
                        "(declare mutable variables with '=>>')"
                    )
                binding.value = value
                return
            env = env.parent
        raise PotetoNameError(f"cannot reassign undeclared variable '{name}'")


@dataclass(slots=True)
class _PotetoFunction:
    name: str
    params: list[str]
    body: list[Stmt]
    closure: _Env


class _YieldSignal(Exception):
    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value


class _HaltSignal(Exception):
    __slots__ = ()


class _SkipSignal(Exception):
    __slots__ = ()


# =============================================================================
# 7. Built-in Operations
# =============================================================================


BUILTINS: frozenset[str] = frozenset(
    {
        # Arithmetic (11)
        "add",
        "sub",
        "mul",
        "div",
        "fdiv",
        "rem",
        "pow",
        "neg",
        "abs",
        "min",
        "max",
        # Comparison (6)
        "eq",
        "neq",
        "lt",
        "le",
        "gt",
        "ge",
        # Boolean logic (3)
        "both",
        "either",
        "flip",
        # Lists & Strings (12)
        "len",
        "at",
        "put",
        "slice",
        "push",
        "pop",
        "glue",
        "has",
        "sort",
        "rev",
        "range",
        "copy",
        # Maps (5)
        "get",
        "get_or",
        "set",
        "del",
        "keys",
        # Strings, Conversions & Type Predicates (15)
        "split",
        "join",
        "lower",
        "upper",
        "trim",
        "ord",
        "chr",
        "to_int",
        "to_float",
        "to_str",
        "is_int",
        "is_str",
        "is_list",
        "is_map",
        "is_nil",
    }
)


def _check_arity(name: str, args: list[Any], expected: int) -> None:
    if len(args) != expected:
        raise PotetoTypeError(
            f"built-in '{name}' expects {expected} argument(s), got {len(args)}"
        )


def _require_num(name: str, val: Any, pos: int) -> int | float:
    if not _is_num(val):
        raise PotetoTypeError(
            f"built-in '{name}' argument {pos} must be a number (int/float), got {_type_name(val)}"
        )
    return val


def _require_int(name: str, val: Any, pos: int) -> int:
    if not _is_int(val):
        raise PotetoTypeError(
            f"built-in '{name}' argument {pos} must be an int, got {_type_name(val)}"
        )
    return val


def _require_str(name: str, val: Any, pos: int) -> str:
    if not _is_str(val):
        raise PotetoTypeError(
            f"built-in '{name}' argument {pos} must be a str, got {_type_name(val)}"
        )
    return val


def _require_list(name: str, val: Any, pos: int) -> list[Any]:
    if not _is_list(val):
        raise PotetoTypeError(
            f"built-in '{name}' argument {pos} must be a list, got {_type_name(val)}"
        )
    return val


def _require_map(name: str, val: Any, pos: int) -> PotetoMap:
    if not _is_map(val):
        raise PotetoTypeError(
            f"built-in '{name}' argument {pos} must be a map, got {_type_name(val)}"
        )
    return val


def _require_bool(context: str, val: Any) -> bool:
    if not _is_bool(val):
        raise PotetoTypeError(
            f"{context} requires a strict boolean (yay/nay), got {_type_name(val)}"
        )
    return val


# =============================================================================
# 8. Tree-Walking Evaluator
# =============================================================================


class _Interpreter:
    def __init__(self, max_steps: int = 300_000, max_depth: int = 500) -> None:
        self.max_steps = max_steps
        self.max_depth = max_depth
        self.steps = 0
        self.depth = 0
        self.global_env = _Env()

    def _tick(self, amount: int = 1) -> None:
        self.steps += amount
        if self.steps > self.max_steps:
            raise PotetoStepLimitError(
                f"execution exceeded maximum step limit ({self.max_steps})"
            )

    def exec_program(self, program: Program) -> None:
        for stmt in program.stmts:
            self._exec_stmt(stmt, self.global_env)

    def call_top_level(self, func_name: str, args: list[Any]) -> Any:
        binding = self.global_env.lookup_binding(func_name)
        if binding is None:
            raise PotetoNameError(f"function '{func_name}' is not defined")
        fn = binding.value
        if not isinstance(fn, _PotetoFunction):
            raise PotetoTypeError(
                f"'{func_name}' is not a function (got {_type_name(fn)})"
            )
        return self._invoke_function(fn, args)

    def _exec_block(self, stmts: list[Stmt], env: _Env) -> None:
        for stmt in stmts:
            self._exec_stmt(stmt, env)

    def _exec_stmt(self, stmt: Stmt, env: _Env) -> None:
        self._tick()
        t = type(stmt)

        if t is BindImmutStmt:
            val = self._eval_expr(stmt.expr, env)
            env.define(stmt.name, val, mutable=False)
            return

        if t is BindMutStmt:
            val = self._eval_expr(stmt.expr, env)
            env.define(stmt.name, val, mutable=True)
            return

        if t is ReassignStmt:
            val = self._eval_expr(stmt.expr, env)
            env.reassign(stmt.name, val)
            return

        if t is ExprStmt:
            self._eval_expr(stmt.expr, env)
            return

        if t is YieldStmt:
            val = None if stmt.expr is None else self._eval_expr(stmt.expr, env)
            raise _YieldSignal(val)

        if t is HaltStmt:
            raise _HaltSignal()

        if t is SkipStmt:
            raise _SkipSignal()

        if t is CraftStmt:
            # Validate unique parameter names
            seen_params: set[str] = set()
            for p in stmt.params:
                if p in seen_params:
                    raise PotetoRedeclareError(
                        f"duplicate parameter '{p}' in function '{stmt.name}'"
                    )
                seen_params.add(p)
            fn = _PotetoFunction(
                name=stmt.name,
                params=stmt.params,
                body=stmt.body,
                closure=env,
            )
            env.define(stmt.name, fn, mutable=False)
            return

        if t is WhenStmt:
            for branch in stmt.branches:
                if branch.cond is None:
                    branch_env = _Env(parent=env)
                    self._exec_block(branch.body, branch_env)
                    return
                cond_val = self._eval_expr(branch.cond, env)
                if _require_bool("'when' guard condition", cond_val):
                    branch_env = _Env(parent=env)
                    self._exec_block(branch.body, branch_env)
                    return
            return

        if t is SpinStmt:
            while True:
                self._tick()
                cond_val = self._eval_expr(stmt.cond, env)
                if not _require_bool("'spin' condition", cond_val):
                    break
                iter_env = _Env(parent=env)
                try:
                    self._exec_block(stmt.body, iter_env)
                except _SkipSignal:
                    continue
                except _HaltSignal:
                    break
            return

        if t is WalkStmt:
            coll = self._eval_expr(stmt.iterable, env)
            if _is_list(coll):
                items: Sequence[Any] = list(coll)
            elif _is_str(coll):
                items = coll
            elif _is_map(coll):
                items = coll.keys_list()
            else:
                raise PotetoTypeError(
                    f"'walk' requires a list, str, or map, got {_type_name(coll)}"
                )
            for item in items:
                self._tick()
                iter_env = _Env(parent=env)
                iter_env.define(stmt.var_name, item, mutable=False)
                try:
                    self._exec_block(stmt.body, iter_env)
                except _SkipSignal:
                    continue
                except _HaltSignal:
                    break
            return

        raise PotetoRuntimeError(f"unsupported statement node: {stmt!r}")

    def _invoke_function(self, fn: _PotetoFunction, args: list[Any]) -> Any:
        if len(args) != len(fn.params):
            raise PotetoTypeError(
                f"function '{fn.name}' expects {len(fn.params)} argument(s), got {len(args)}"
            )
        if self.depth >= self.max_depth:
            raise PotetoRecursionError(
                f"maximum recursion depth ({self.max_depth}) exceeded calling '{fn.name}'"
            )
        self._tick()
        call_env = _Env(parent=fn.closure)
        for p, a in zip(fn.params, args):
            call_env.define(p, a, mutable=False)

        self.depth += 1
        try:
            self._exec_block(fn.body, call_env)
            return None
        except _YieldSignal as sig:
            return sig.value
        finally:
            self.depth -= 1

    def _eval_expr(self, expr: Expr, env: _Env) -> Any:
        t = type(expr)

        if t is LiteralExpr:
            return expr.value

        if t is VarRef:
            return env.get(expr.name)

        if t is ListLit:
            return [self._eval_expr(el, env) for el in expr.elements]

        if t is MapLit:
            pm = PotetoMap()
            for k_expr, v_expr in expr.entries:
                k = self._eval_expr(k_expr, env)
                v = self._eval_expr(v_expr, env)
                pm.set_item(k, v)
            return pm

        if t is FuncCall:
            binding = env.lookup_binding(expr.name)
            if binding is None:
                if expr.name in BUILTINS:
                    raise PotetoNameError(
                        f"undefined user function '{expr.name}' "
                        f"('{expr.name}' is a built-in and must be called without 'call': {expr.name}[...])"
                    )
                raise PotetoNameError(f"undefined function '{expr.name}'")
            fn = binding.value
            if not isinstance(fn, _PotetoFunction):
                raise PotetoTypeError(
                    f"'{expr.name}' is not a function (got {_type_name(fn)})"
                )
            args = [self._eval_expr(a, env) for a in expr.args]
            return self._invoke_function(fn, args)

        if t is BuiltinCall:
            return self._eval_builtin(expr, env)

        raise PotetoRuntimeError(f"unsupported expression node: {expr!r}")

    def _eval_builtin(self, node: BuiltinCall, env: _Env) -> Any:
        name = node.name
        arg_nodes = node.args
        self._tick()

        # Short-circuiting boolean operators
        if name == "both":
            if len(arg_nodes) != 2:
                raise PotetoTypeError(
                    f"built-in 'both' expects 2 argument(s), got {len(arg_nodes)}"
                )
            left = self._eval_expr(arg_nodes[0], env)
            if not _require_bool("built-in 'both' argument 1", left):
                return False
            right = self._eval_expr(arg_nodes[1], env)
            return _require_bool("built-in 'both' argument 2", right)

        if name == "either":
            if len(arg_nodes) != 2:
                raise PotetoTypeError(
                    f"built-in 'either' expects 2 argument(s), got {len(arg_nodes)}"
                )
            left = self._eval_expr(arg_nodes[0], env)
            if _require_bool("built-in 'either' argument 1", left):
                return True
            right = self._eval_expr(arg_nodes[1], env)
            return _require_bool("built-in 'either' argument 2", right)

        if name not in BUILTINS:
            binding = env.lookup_binding(name)
            if binding is not None:
                if isinstance(binding.value, _PotetoFunction):
                    raise PotetoNameError(
                        f"unknown built-in '{name}'; '{name}' is a user function and must be invoked with 'call {name}[...]'"
                    )
                if _is_list(binding.value) or _is_str(binding.value):
                    raise PotetoNameError(
                        f"unknown built-in '{name}'; PotetoLang uses 'at[{name} | i]' for 1-based indexing, not '{name}[i]'"
                    )
                if _is_map(binding.value):
                    raise PotetoNameError(
                        f"unknown built-in '{name}'; PotetoLang uses 'get[{name} | key]' for map access, not '{name}[key]'"
                    )
            raise PotetoNameError(f"unknown built-in '{name}'")

        args = [self._eval_expr(a, env) for a in arg_nodes]

        # --- Arithmetic ---
        if name == "add":
            _check_arity(name, args, 2)
            a = _require_num(name, args[0], 1)
            b = _require_num(name, args[1], 2)
            return a + b

        if name == "sub":
            _check_arity(name, args, 2)
            a = _require_num(name, args[0], 1)
            b = _require_num(name, args[1], 2)
            return a - b

        if name == "mul":
            _check_arity(name, args, 2)
            a = _require_num(name, args[0], 1)
            b = _require_num(name, args[1], 2)
            return a * b

        if name == "div":
            _check_arity(name, args, 2)
            a = _require_num(name, args[0], 1)
            b = _require_num(name, args[1], 2)
            if b == 0:
                raise PotetoZeroDivError("division by zero in 'div'")
            q = a // b
            if _is_int(q):
                return q
            if not math.isfinite(q):
                raise PotetoTypeError("non-finite result in 'div'")
            return int(q)

        if name == "fdiv":
            _check_arity(name, args, 2)
            a = _require_num(name, args[0], 1)
            b = _require_num(name, args[1], 2)
            if b == 0:
                raise PotetoZeroDivError("division by zero in 'fdiv'")
            return a / b

        if name == "rem":
            _check_arity(name, args, 2)
            a = _require_num(name, args[0], 1)
            b = _require_num(name, args[1], 2)
            if b == 0:
                raise PotetoZeroDivError("modulo by zero in 'rem'")
            return a % b

        if name == "pow":
            _check_arity(name, args, 2)
            a = _require_num(name, args[0], 1)
            b = _require_num(name, args[1], 2)
            if _is_int(a) and _is_int(b) and abs(a) > 1 and b > 1_000_000:
                raise PotetoStepLimitError("exponent too large in 'pow'")
            try:
                res = a**b
            except ZeroDivisionError as exc:
                raise PotetoZeroDivError("zero cannot be raised to a negative power") from exc
            except OverflowError as exc:
                raise PotetoTypeError("numeric overflow in 'pow'") from exc
            if isinstance(res, complex):
                raise PotetoTypeError("complex result not supported in 'pow'")
            return res

        if name == "neg":
            _check_arity(name, args, 1)
            a = _require_num(name, args[0], 1)
            return -a

        if name == "abs":
            _check_arity(name, args, 1)
            a = _require_num(name, args[0], 1)
            return abs(a)

        if name == "min":
            _check_arity(name, args, 2)
            a = _require_num(name, args[0], 1)
            b = _require_num(name, args[1], 2)
            return a if a <= b else b

        if name == "max":
            _check_arity(name, args, 2)
            a = _require_num(name, args[0], 1)
            b = _require_num(name, args[1], 2)
            return a if a >= b else b

        # --- Comparison ---
        if name == "eq":
            _check_arity(name, args, 2)
            return strict_equal(args[0], args[1])

        if name == "neq":
            _check_arity(name, args, 2)
            return not strict_equal(args[0], args[1])

        if name in ("lt", "le", "gt", "ge"):
            _check_arity(name, args, 2)
            return _strict_compare_order(args[0], args[1], name)

        # --- Boolean NOT ---
        if name == "flip":
            _check_arity(name, args, 1)
            return not _require_bool("built-in 'flip' argument 1", args[0])

        # --- Lists & Strings ---
        if name == "len":
            _check_arity(name, args, 1)
            x = args[0]
            if _is_list(x) or _is_str(x) or _is_map(x):
                return len(x)
            raise PotetoTypeError(
                f"built-in 'len' expects list, str, or map, got {_type_name(x)}"
            )

        if name == "at":
            _check_arity(name, args, 2)
            seq = args[0]
            if not (_is_list(seq) or _is_str(seq)):
                raise PotetoTypeError(
                    f"built-in 'at' argument 1 must be list or str, got {_type_name(seq)}"
                )
            idx = _require_int(name, args[1], 2)
            if idx < 1 or idx > len(seq):
                raise PotetoBoundsError(
                    f"index {idx} out of bounds for length {len(seq)} (PotetoLang is 1-based)"
                )
            return seq[idx - 1]

        if name == "put":
            _check_arity(name, args, 3)
            lst = _require_list(name, args[0], 1)
            idx = _require_int(name, args[1], 2)
            if idx < 1 or idx > len(lst):
                raise PotetoBoundsError(
                    f"index {idx} out of bounds for length {len(lst)} (PotetoLang is 1-based)"
                )
            lst[idx - 1] = args[2]
            return lst

        if name == "slice":
            _check_arity(name, args, 3)
            seq = args[0]
            if not (_is_list(seq) or _is_str(seq)):
                raise PotetoTypeError(
                    f"built-in 'slice' argument 1 must be list or str, got {_type_name(seq)}"
                )
            start = _require_int(name, args[1], 2)
            end = _require_int(name, args[2], 3)
            if start > end:
                return [] if _is_list(seq) else ""
            if start < 1 or end > len(seq):
                raise PotetoBoundsError(
                    f"slice [{start}..{end}] out of bounds for length {len(seq)} (PotetoLang is 1-based inclusive)"
                )
            return seq[start - 1 : end]

        if name == "push":
            _check_arity(name, args, 2)
            lst = _require_list(name, args[0], 1)
            lst.append(args[1])
            return lst

        if name == "pop":
            _check_arity(name, args, 1)
            lst = _require_list(name, args[0], 1)
            if not lst:
                raise PotetoBoundsError("cannot pop from empty list")
            return lst.pop()

        if name == "glue":
            _check_arity(name, args, 2)
            a, b = args[0], args[1]
            if _is_str(a) and _is_str(b):
                return a + b
            if _is_list(a) and _is_list(b):
                return a + b
            raise PotetoTypeError(
                f"built-in 'glue' requires two strings or two lists, got {_type_name(a)} and {_type_name(b)}"
            )

        if name == "has":
            _check_arity(name, args, 2)
            coll, item = args[0], args[1]
            if _is_list(coll):
                return any(strict_equal(el, item) for el in coll)
            if _is_str(coll):
                sub = _require_str(name, item, 2)
                return sub in coll
            if _is_map(coll):
                return coll.has_key(item)
            raise PotetoTypeError(
                f"built-in 'has' argument 1 must be list, str, or map, got {_type_name(coll)}"
            )

        if name == "sort":
            _check_arity(name, args, 1)
            lst = _require_list(name, args[0], 1)
            if not lst:
                return []
            for el in lst:
                _validate_sortable_element(el)
            return sorted(lst, key=functools.cmp_to_key(_sort_cmp))

        if name == "rev":
            _check_arity(name, args, 1)
            seq = args[0]
            if _is_list(seq):
                return list(reversed(seq))
            if _is_str(seq):
                return seq[::-1]
            raise PotetoTypeError(
                f"built-in 'rev' expects list or str, got {_type_name(seq)}"
            )

        if name == "range":
            _check_arity(name, args, 2)
            start = _require_int(name, args[0], 1)
            end = _require_int(name, args[1], 2)
            if start > end:
                return []
            count = end - start + 1
            if self.steps + count > self.max_steps:
                raise PotetoStepLimitError(
                    f"range[{start} | {end}] of size {count} exceeds remaining step budget ({self.max_steps})"
                )
            self.steps += count
            return list(range(start, end + 1))

        if name == "copy":
            _check_arity(name, args, 1)
            coll = args[0]
            if _is_list(coll):
                return list(coll)
            if _is_map(coll):
                return coll.copy()
            raise PotetoTypeError(
                f"built-in 'copy' expects list or map, got {_type_name(coll)}"
            )

        # --- Maps ---
        if name == "get":
            _check_arity(name, args, 2)
            mp = _require_map(name, args[0], 1)
            return mp.get_item(args[1])

        if name == "get_or":
            _check_arity(name, args, 3)
            mp = _require_map(name, args[0], 1)
            return mp.get_or(args[1], args[2])

        if name == "set":
            _check_arity(name, args, 3)
            mp = _require_map(name, args[0], 1)
            mp.set_item(args[1], args[2])
            return mp

        if name == "del":
            _check_arity(name, args, 2)
            mp = _require_map(name, args[0], 1)
            mp.delete_key(args[1])
            return mp

        if name == "keys":
            _check_arity(name, args, 1)
            mp = _require_map(name, args[0], 1)
            return mp.keys_list()

        # --- Strings, Conversions & Type Predicates ---
        if name == "split":
            _check_arity(name, args, 2)
            s = _require_str(name, args[0], 1)
            sep = _require_str(name, args[1], 2)
            if sep == "":
                return list(s)
            return s.split(sep)

        if name == "join":
            _check_arity(name, args, 2)
            lst = _require_list(name, args[0], 1)
            sep = _require_str(name, args[1], 2)
            for idx, item in enumerate(lst, start=1):
                if not _is_str(item):
                    raise PotetoTypeError(
                        f"built-in 'join' requires a list of strings, element {idx} is {_type_name(item)}"
                    )
            return sep.join(lst)

        if name == "lower":
            _check_arity(name, args, 1)
            return _require_str(name, args[0], 1).lower()

        if name == "upper":
            _check_arity(name, args, 1)
            return _require_str(name, args[0], 1).upper()

        if name == "trim":
            _check_arity(name, args, 1)
            return _require_str(name, args[0], 1).strip()

        if name == "ord":
            _check_arity(name, args, 1)
            ch = _require_str(name, args[0], 1)
            if len(ch) != 1:
                raise PotetoTypeError(
                    f"built-in 'ord' expects a 1-character string, got length {len(ch)}"
                )
            return ord(ch)

        if name == "chr":
            _check_arity(name, args, 1)
            code = _require_int(name, args[0], 1)
            if code < 0 or code > 0x10FFFF:
                raise PotetoTypeError(
                    f"built-in 'chr' code point {code} out of valid Unicode range [0..1114111]"
                )
            return chr(code)

        if name == "to_int":
            _check_arity(name, args, 1)
            x = args[0]
            if _is_int(x):
                return x
            if _is_float(x):
                if not math.isfinite(x):
                    raise PotetoTypeError(f"cannot convert non-finite float {x!r} to int")
                return int(x)
            if _is_str(x):
                try:
                    return int(x)
                except ValueError as exc:
                    raise PotetoTypeError(f"cannot convert string {x!r} to int") from exc
            raise PotetoTypeError(f"cannot convert {_type_name(x)} to int")

        if name == "to_float":
            _check_arity(name, args, 1)
            x = args[0]
            if _is_float(x):
                return x
            if _is_int(x):
                return float(x)
            if _is_str(x):
                try:
                    return float(x)
                except ValueError as exc:
                    raise PotetoTypeError(f"cannot convert string {x!r} to float") from exc
            raise PotetoTypeError(f"cannot convert {_type_name(x)} to float")

        if name == "to_str":
            _check_arity(name, args, 1)
            return _format_poteto_str(args[0])

        if name == "is_int":
            _check_arity(name, args, 1)
            return _is_int(args[0])

        if name == "is_str":
            _check_arity(name, args, 1)
            return _is_str(args[0])

        if name == "is_list":
            _check_arity(name, args, 1)
            return _is_list(args[0])

        if name == "is_map":
            _check_arity(name, args, 1)
            return _is_map(args[0])

        if name == "is_nil":
            _check_arity(name, args, 1)
            return _is_nil(args[0])

        raise PotetoNameError(f"unknown built-in '{name}'")


# =============================================================================
# 9. Public API
# =============================================================================


def _run_program(
    program: Program,
    func_name: str,
    args: Sequence[Any],
    max_steps: int = 300_000,
    max_depth: int = 500,
) -> Any:
    """Execute a parsed Program and invoke `func_name` with deep-copied arguments."""
    copied_args = [_from_python(a) for a in args]
    needed_recursion_limit = max_depth * 6 + 500
    old_limit = sys.getrecursionlimit()
    raised_limit = False
    if old_limit < needed_recursion_limit:
        sys.setrecursionlimit(needed_recursion_limit)
        raised_limit = True
    try:
        interp = _Interpreter(max_steps=max_steps, max_depth=max_depth)
        interp.exec_program(program)
        result = interp.call_top_level(func_name, copied_args)
        return _to_python(result)
    except RecursionError as exc:
        raise PotetoRecursionError(
            f"maximum recursion depth ({max_depth}) exceeded"
        ) from exc
    finally:
        if raised_limit:
            try:
                sys.setrecursionlimit(old_limit)
            except RecursionError:
                pass


def run_function(
    source: str,
    func_name: str,
    args: Sequence[Any],
    max_steps: int = 300_000,
    max_depth: int = 500,
) -> Any:
    """Parse PotetoLang `source` and execute `func_name` with deep-copied `args`."""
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
    max_depth: int = 500,
) -> dict[str, Any]:
    """Evaluate PotetoLang `source` against a sequence of `(args_tuple, expected)` tests."""
    num_total = len(tests)
    try:
        program = parse(source)
    except PotetoLangError as err:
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
        except PotetoLangError as err:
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
    "PotetoLangError",
    "PotetoParseError",
    "PotetoRuntimeError",
    "PotetoMutabilityError",
    "PotetoRedeclareError",
    "PotetoNameError",
    "PotetoBoundsError",
    "PotetoTypeError",
    "PotetoKeyError",
    "PotetoZeroDivError",
    "PotetoStepLimitError",
    "PotetoRecursionError",
    "PotetoMap",
    "Program",
    "Token",
    "tokenize",
    "parse",
    "run_function",
    "evaluate_tests",
    "strict_equal",
]
