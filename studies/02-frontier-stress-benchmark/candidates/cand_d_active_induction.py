"""Candidate D (Zero-Spec Active Language Induction — "Black-Box REPL Scientist").

An interactive benchmark where an agent receives NO specification of a hidden
dialect's semantic/syntactic mutations and gets strictly K = 10 black-box REPL
probes (`def probe(): ...` or top-level statements/expressions) to scientifically
discover the hidden rules before solving 3 unseen held-out tasks in a single
zero-shot final submission.

Includes:
  - `DialectConfig`: declarative mutation parameters for mystery dialects
  - 4 distinct dialects (`md01_arctic`, `md02_ember`, `md03_zephyr`, `md04_quasar`)
  - `MysteryInterpreter`: indentation-based interpreter with strict step/depth limits
    and ZERO-LEAKAGE generic error messages
  - `ActiveInductionSession`: stateful REPL session enforcing the strict K = 10 probe budget
  - 12 held-out tasks (4 dialects x 3 tasks, 6 tests each = 72 tests) + verified references
"""

from __future__ import annotations

import copy
import math
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence


# =============================================================================
# Surface Grammar Prompt (Zero Rule Specification!)
# =============================================================================


MYSTERY_SURFACE_GRAMMAR_PROMPT = r"""# Black-Box REPL Scientist — Mystery Dialect Challenge

You are interacting with a **Mystery Dialect** whose surface syntax resembles a
minimal subset of Python:
- Functions: `def solve(...):` (and helper `def ...:`), indentation blocks
- Control flow: `if` / `elif` / `else`, `while`, `for ... in ...`, `break`, `continue`, `pass`, `return`
- Literals & collections: integers, floats, strings, `True`, `False`, `None`, lists `[...]`, tuples `(...)`, dicts `{...}`
- Operators: arithmetic `+`, `-`, `*`, `/`, `//`, `%`, `**`; comparisons `==`, `!=`, `<`, `<=`, `>`, `>=`, `in`, `not in`; boolean `and`, `or`, `not`
- Indexing & slicing: `a[i]`, `a[i:j]`, `a[i:j:k]`
- Built-ins & methods: `range(...)`, `len(...)`, `sorted(...)`, `reversed(...)`, `abs`, `min`, `max`, `sum`, `int`, `str`, `float`, `bool`, `list`, `tuple`, `dict`, `.append()`, `.pop()`, `.join()`, `.split()`, etc.

**WARNING**: This mystery dialect has an **UNKNOWN** set of hidden semantic and/or
syntactic mutations relative to Python (which could affect indexing base, negative
indexing direction, slice inclusivity, `range(...)`, operator meanings, arithmetic
precedence/associativity, assignment direction, branch/loop polarity, loop iteration
order, list methods, sorting direction, `+` concatenation order, or list aliasing/scoping).

You are given **NO specification** of these hidden rules.
You have strictly **K = 10 black-box REPL probe executions** (`def probe(): ...`)
to experiment scientifically, deduce every hidden rule, and then solve **3 unseen
held-out tasks** in a single zero-shot final submission!
"""


# =============================================================================
# Dialect Configuration & 4 Hidden Dialects
# =============================================================================


@dataclass(frozen=True)
class DialectConfig:
    id: str
    name: str
    # Indexing & slicing
    index_base: int = 0                      # 0, 1, or 2
    slice_mode: str = "standard"             # "standard" or "excl_start_incl_end"
    neg_index_mode: str = "from_back"        # "from_back" or "from_front"
    # Lists & sorting
    value_copy_lists: bool = False           # True => pure value semantics (no aliasing)
    append_mode: str = "back"                # "back" or "front"
    sorted_descending: bool = False          # True => descending by default
    # Operators & precedence
    arithmetic_precedence: str = "standard"  # "standard" or "apl_rtl"
    add_sub_swapped: bool = False            # True => + subtracts, - adds on numbers
    mul_div_swapped: bool = False            # True => * floor-divs, / multiplies on numbers
    div_mod_swapped: bool = False            # True => / is mod, % is floor-div on numbers
    mod_pow_swapped: bool = False            # True => % is power, ** is mod on numbers
    concat_order_lists: str = "normal"       # "normal" or "reversed"
    concat_order_strings: str = "normal"     # "normal" or "reversed"
    # Assignment & control flow
    assign_direction: str = "rtl"            # "rtl" (target = expr) or "ltr" (expr = target)
    invert_if: bool = False                  # True => if/elif/ternary execute when falsy
    invert_while: bool = False               # True => while loops while falsy (until truthy)
    for_reverse: bool = False                # True => for iterates in reverse
    range_mode: str = "standard"             # "standard" or "desc_1based"


DIALECTS: list[DialectConfig] = [
    DialectConfig(
        id="md01_arctic",
        name="Arctic",
        index_base=0,
        slice_mode="excl_start_incl_end",
        add_sub_swapped=True,
        invert_if=True,
        for_reverse=True,
        sorted_descending=True,
    ),
    DialectConfig(
        id="md02_ember",
        name="Ember",
        index_base=2,
        mul_div_swapped=True,
        invert_while=True,
        append_mode="front",
        concat_order_lists="reversed",
        concat_order_strings="reversed",
    ),
    DialectConfig(
        id="md03_zephyr",
        name="Zephyr",
        index_base=1,
        arithmetic_precedence="apl_rtl",
        assign_direction="ltr",
        mod_pow_swapped=True,
        range_mode="desc_1based",
    ),
    DialectConfig(
        id="md04_quasar",
        name="Quasar",
        index_base=1,
        value_copy_lists=True,
        neg_index_mode="from_front",
        invert_if=True,
        for_reverse=True,
        concat_order_strings="reversed",
        sorted_descending=True,
        div_mod_swapped=True,
    ),
]

DIALECTS_BY_ID: dict[str, DialectConfig] = {d.id: d for d in DIALECTS}


# =============================================================================
# Exceptions (Strictly Generic Public Names & Messages — Zero Rule Leakage!)
# =============================================================================


class MysteryError(Exception):
    public_type: str = "RuntimeError"


class MysterySyntaxError(MysteryError):
    public_type = "SyntaxError"


class MysteryNameError(MysteryError):
    public_type = "NameError"


class MysteryIndexError(MysteryError):
    public_type = "IndexError"


class MysteryKeyError(MysteryError):
    public_type = "KeyError"


class MysteryTypeError(MysteryError):
    public_type = "TypeError"


class MysteryValueError(MysteryError):
    public_type = "ValueError"


class MysteryZeroDivError(MysteryError):
    public_type = "ZeroDivisionError"


class MysteryOverflowError(MysteryError):
    public_type = "OverflowError"


class MysteryStepLimitError(MysteryError):
    public_type = "StepLimitError"


class MysteryRecursionError(MysteryError):
    public_type = "RecursionError"


class MysteryAttributeError(MysteryError):
    public_type = "AttributeError"


# =============================================================================
# Lexer
# =============================================================================


@dataclass(frozen=True, slots=True)
class Token:
    kind: str
    value: Any
    line: int
    col: int


_KEYWORDS = frozenset({
    "def", "return", "if", "elif", "else", "while", "for", "in",
    "break", "continue", "pass", "and", "or", "not", "is",
    "True", "False", "None",
})

_TWO_CHAR_OPS = {
    "==": "EQ",
    "!=": "NE",
    "<=": "LE",
    ">=": "GE",
    "//": "FLOORDIV",
    "**": "POW",
    "+=": "PLUSEQ",
    "-=": "MINUSEQ",
    "*=": "STAREQ",
    "/=": "SLASHEQ",
    "%=": "MODEQ",
}

_THREE_CHAR_OPS = {
    "//=": "FLOORDIVEQ",
    "**=": "POWEQ",
}

_SINGLE_CHAR_OPS = {
    "+": "PLUS",
    "-": "MINUS",
    "*": "STAR",
    "/": "SLASH",
    "%": "PERCENT",
    "<": "LT",
    ">": "GT",
    "=": "ASSIGN",
    "(": "LPAREN",
    ")": "RPAREN",
    "[": "LBRACK",
    "]": "RBRACK",
    "{": "LBRACE",
    "}": "RBRACE",
    ":": "COLON",
    ",": "COMMA",
    ".": "DOT",
    ";": "SEMI",
}


def _tokenize(source: str) -> list[Token]:
    tokens: list[Token] = []
    indent_stack = [0]
    bracket_depth = 0
    lines = source.splitlines()

    for line_no, raw_line in enumerate(lines, start=1):
        # Strip trailing CR
        line = raw_line.rstrip("\r")
        n = len(line)
        i = 0

        # Compute leading indentation
        indent = 0
        while i < n and line[i] in " \t":
            indent += 4 if line[i] == "\t" else 1
            i += 1

        # Blank or comment-only line
        if i >= n or line[i] == "#":
            continue

        # Emit INDENT/DEDENT only outside brackets
        if bracket_depth == 0:
            if indent > indent_stack[-1]:
                indent_stack.append(indent)
                tokens.append(Token("INDENT", indent, line_no, 1))
            elif indent < indent_stack[-1]:
                while len(indent_stack) > 1 and indent < indent_stack[-1]:
                    indent_stack.pop()
                    tokens.append(Token("DEDENT", indent, line_no, 1))
                if indent != indent_stack[-1]:
                    raise MysterySyntaxError("unindent does not match any outer indentation level")

        # Tokenize contents of the line
        while i < n:
            ch = line[i]
            if ch in " \t":
                i += 1
                continue
            if ch == "#":
                break

            # Numbers (int / float)
            if ch.isdigit() or (ch == "." and i + 1 < n and line[i + 1].isdigit()):
                start = i
                has_dot = False
                while i < n and line[i].isdigit():
                    i += 1
                if i < n and line[i] == "." and not has_dot:
                    has_dot = True
                    i += 1
                    while i < n and line[i].isdigit():
                        i += 1
                raw_num = line[start:i]
                if has_dot:
                    tokens.append(Token("FLOAT", float(raw_num), line_no, start + 1))
                else:
                    tokens.append(Token("INT", int(raw_num), line_no, start + 1))
                continue

            # Strings ('...' or "...")
            if ch in ("'", '"'):
                quote = ch
                start_col = i + 1
                i += 1
                chars: list[str] = []
                closed = False
                while i < n:
                    c = line[i]
                    if c == quote:
                        i += 1
                        closed = True
                        break
                    if c == "\\":
                        i += 1
                        if i >= n:
                            raise MysterySyntaxError("unterminated string literal")
                        esc = line[i]
                        esc_map = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", "'": "'", '"': '"'}
                        chars.append(esc_map.get(esc, esc))
                        i += 1
                    else:
                        chars.append(c)
                        i += 1
                if not closed:
                    raise MysterySyntaxError("unterminated string literal")
                tokens.append(Token("STR", "".join(chars), line_no, start_col))
                continue

            # Identifiers & keywords
            if ch.isalpha() or ch == "_":
                start = i
                while i < n and (line[i].isalnum() or line[i] == "_"):
                    i += 1
                word = line[start:i]
                if word in _KEYWORDS:
                    tokens.append(Token(f"KW_{word.upper()}", word, line_no, start + 1))
                else:
                    tokens.append(Token("NAME", word, line_no, start + 1))
                continue

            # Three-char operators
            if i + 2 < n and line[i : i + 3] in _THREE_CHAR_OPS:
                op = line[i : i + 3]
                tokens.append(Token(_THREE_CHAR_OPS[op], op, line_no, i + 1))
                i += 3
                continue

            # Two-char operators
            if i + 1 < n and line[i : i + 2] in _TWO_CHAR_OPS:
                op = line[i : i + 2]
                tokens.append(Token(_TWO_CHAR_OPS[op], op, line_no, i + 1))
                i += 2
                continue

            # Single-char punctuation/operators
            if ch in _SINGLE_CHAR_OPS:
                kind = _SINGLE_CHAR_OPS[ch]
                if ch in "([{":
                    bracket_depth += 1
                elif ch in ")]}":
                    bracket_depth -= 1
                    if bracket_depth < 0:
                        raise MysterySyntaxError("invalid syntax")
                tokens.append(Token(kind, ch, line_no, i + 1))
                i += 1
                continue

            raise MysterySyntaxError("invalid syntax")

        if bracket_depth == 0:
            tokens.append(Token("NEWLINE", "\n", line_no, n + 1))

    if bracket_depth != 0:
        raise MysterySyntaxError("invalid syntax")

    while len(indent_stack) > 1:
        indent_stack.pop()
        tokens.append(Token("DEDENT", 0, len(lines) + 1, 1))

    tokens.append(Token("EOF", None, len(lines) + 1, 1))
    return tokens


# =============================================================================
# AST Nodes
# =============================================================================


class Stmt:
    pass


class Expr:
    pass


@dataclass(frozen=True)
class Program:
    body: tuple[Stmt, ...]


@dataclass(frozen=True)
class FuncDef(Stmt):
    name: str
    params: tuple[str, ...]
    body: tuple[Stmt, ...]


@dataclass(frozen=True)
class ReturnStmt(Stmt):
    value: Expr | None


@dataclass(frozen=True)
class AssignStmt(Stmt):
    target: Expr
    value: Expr


@dataclass(frozen=True)
class AugAssignStmt(Stmt):
    target: Expr
    op: str
    value: Expr


@dataclass(frozen=True)
class IfStmt(Stmt):
    branches: tuple[tuple[Expr, tuple[Stmt, ...]], ...]
    else_body: tuple[Stmt, ...]


@dataclass(frozen=True)
class WhileStmt(Stmt):
    cond: Expr
    body: tuple[Stmt, ...]


@dataclass(frozen=True)
class ForStmt(Stmt):
    target: Expr
    iterable: Expr
    body: tuple[Stmt, ...]


@dataclass(frozen=True)
class BreakStmt(Stmt):
    pass


@dataclass(frozen=True)
class ContinueStmt(Stmt):
    pass


@dataclass(frozen=True)
class PassStmt(Stmt):
    pass


@dataclass(frozen=True)
class ExprStmt(Stmt):
    expr: Expr


@dataclass(frozen=True)
class Literal(Expr):
    value: Any


@dataclass(frozen=True)
class Name(Expr):
    id: str


@dataclass(frozen=True)
class ListLit(Expr):
    elements: tuple[Expr, ...]


@dataclass(frozen=True)
class ListComp(Expr):
    elt: Expr
    target: Expr
    iterable: Expr
    cond: Expr | None


@dataclass(frozen=True)
class TupleLit(Expr):
    elements: tuple[Expr, ...]


@dataclass(frozen=True)
class DictLit(Expr):
    items: tuple[tuple[Expr, Expr], ...]


@dataclass(frozen=True)
class UnaryOp(Expr):
    op: str
    operand: Expr


@dataclass(frozen=True)
class BinOp(Expr):
    op: str
    left: Expr
    right: Expr


@dataclass(frozen=True)
class BoolOp(Expr):
    op: str
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Compare(Expr):
    left: Expr
    ops: tuple[str, ...]
    comparators: tuple[Expr, ...]


@dataclass(frozen=True)
class IfExpr(Expr):
    body: Expr
    cond: Expr
    orelse: Expr


@dataclass(frozen=True)
class Subscript(Expr):
    obj: Expr
    index: Expr


@dataclass(frozen=True)
class SliceExpr(Expr):
    obj: Expr
    start: Expr | None
    stop: Expr | None
    step: Expr | None


@dataclass(frozen=True)
class Attr(Expr):
    obj: Expr
    name: str


@dataclass(frozen=True)
class Call(Expr):
    func: Expr
    args: tuple[Expr, ...]
    kwargs: tuple[tuple[str, Expr], ...]


# =============================================================================
# Parser
# =============================================================================


_AUG_OPS = {
    "PLUSEQ": "+",
    "MINUSEQ": "-",
    "STAREQ": "*",
    "SLASHEQ": "/",
    "FLOORDIVEQ": "//",
    "MODEQ": "%",
    "POWEQ": "**",
}

_ARITH_KINDS = {
    "PLUS": "+",
    "MINUS": "-",
    "STAR": "*",
    "SLASH": "/",
    "FLOORDIV": "//",
    "PERCENT": "%",
    "POW": "**",
}


def _is_valid_target(node: Expr, allow_tuple: bool = True) -> bool:
    if isinstance(node, (Name, Subscript)):
        return True
    if allow_tuple and isinstance(node, (TupleLit, ListLit)) and len(node.elements) > 0:
        return all(_is_valid_target(e, allow_tuple=True) for e in node.elements)
    return False


class _Parser:
    def __init__(self, tokens: list[Token], dialect: DialectConfig) -> None:
        self.tokens = tokens
        self.dialect = dialect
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

    def expect(self, kind: str) -> Token:
        tok = self.peek()
        if tok.kind != kind:
            raise MysterySyntaxError("invalid syntax")
        return self.advance()

    def skip_newlines(self) -> None:
        while self.peek().kind in ("NEWLINE", "SEMI"):
            self.advance()

    def parse_program(self) -> Program:
        stmts: list[Stmt] = []
        self.skip_newlines()
        while self.peek().kind != "EOF":
            stmts.append(self.parse_stmt())
            self.skip_newlines()
        return Program(body=tuple(stmts))

    def parse_block(self) -> tuple[Stmt, ...]:
        self.expect("COLON")
        if self.peek().kind != "NEWLINE":
            # Single-line suite: `stmt [; stmt]* NEWLINE`
            stmts: list[Stmt] = [self.parse_simple_stmt()]
            while self.peek().kind == "SEMI":
                self.advance()
                if self.peek().kind in ("NEWLINE", "EOF", "DEDENT"):
                    break
                stmts.append(self.parse_simple_stmt())
            if self.peek().kind == "NEWLINE":
                self.advance()
            return tuple(stmts)
        self.expect("NEWLINE")
        self.expect("INDENT")
        stmts = []
        self.skip_newlines()
        while self.peek().kind not in ("DEDENT", "EOF"):
            stmts.append(self.parse_stmt())
            self.skip_newlines()
        self.expect("DEDENT")
        if not stmts:
            raise MysterySyntaxError("invalid syntax")
        return tuple(stmts)

    def parse_stmt(self) -> Stmt:
        kind = self.peek().kind
        if kind == "KW_DEF":
            return self.parse_funcdef()
        if kind == "KW_IF":
            return self.parse_if()
        if kind == "KW_WHILE":
            return self.parse_while()
        if kind == "KW_FOR":
            return self.parse_for()
        stmt = self.parse_simple_stmt()
        if self.peek().kind in ("NEWLINE", "SEMI"):
            self.advance()
        return stmt

    def parse_simple_stmt(self) -> Stmt:
        kind = self.peek().kind
        if kind == "KW_RETURN":
            self.advance()
            if self.peek().kind in ("NEWLINE", "SEMI", "EOF", "DEDENT"):
                return ReturnStmt(None)
            return ReturnStmt(self.parse_expr_or_tuple())
        if kind == "KW_BREAK":
            self.advance()
            return BreakStmt()
        if kind == "KW_CONTINUE":
            self.advance()
            return ContinueStmt()
        if kind == "KW_PASS":
            self.advance()
            return PassStmt()

        lhs = self.parse_expr_or_tuple()
        tok = self.peek()
        if tok.kind == "ASSIGN":
            self.advance()
            rhs = self.parse_expr_or_tuple()
            if self.dialect.assign_direction == "ltr":
                target, value = rhs, lhs
            else:
                target, value = lhs, rhs
            if not _is_valid_target(target, allow_tuple=True):
                raise MysterySyntaxError("invalid assignment")
            return AssignStmt(target=target, value=value)

        if tok.kind in _AUG_OPS:
            op = _AUG_OPS[tok.kind]
            self.advance()
            rhs = self.parse_expr()
            if self.dialect.assign_direction == "ltr":
                target, value = rhs, lhs
            else:
                target, value = lhs, rhs
            if not _is_valid_target(target, allow_tuple=False):
                raise MysterySyntaxError("invalid assignment")
            return AugAssignStmt(target=target, op=op, value=value)

        return ExprStmt(lhs)

    def parse_funcdef(self) -> FuncDef:
        self.expect("KW_DEF")
        name = self.expect("NAME").value
        self.expect("LPAREN")
        params: list[str] = []
        if self.peek().kind != "RPAREN":
            params.append(self.expect("NAME").value)
            while self.peek().kind == "COMMA":
                self.advance()
                if self.peek().kind == "RPAREN":
                    break
                params.append(self.expect("NAME").value)
        self.expect("RPAREN")
        body = self.parse_block()
        return FuncDef(name=name, params=tuple(params), body=body)

    def parse_if(self) -> IfStmt:
        self.expect("KW_IF")
        cond = self.parse_expr()
        body = self.parse_block()
        branches: list[tuple[Expr, tuple[Stmt, ...]]] = [(cond, body)]
        while self.peek().kind == "KW_ELIF":
            self.advance()
            c = self.parse_expr()
            b = self.parse_block()
            branches.append((c, b))
        else_body: tuple[Stmt, ...] = ()
        if self.peek().kind == "KW_ELSE":
            self.advance()
            else_body = self.parse_block()
        return IfStmt(branches=tuple(branches), else_body=else_body)

    def parse_while(self) -> WhileStmt:
        self.expect("KW_WHILE")
        cond = self.parse_expr()
        body = self.parse_block()
        return WhileStmt(cond=cond, body=body)

    def parse_for(self) -> ForStmt:
        self.expect("KW_FOR")
        target = self.parse_for_target()
        self.expect("KW_IN")
        iterable = self.parse_expr()
        body = self.parse_block()
        return ForStmt(target=target, iterable=iterable, body=body)

    def parse_for_target(self) -> Expr:
        first = self.parse_postfix()
        if self.peek().kind == "COMMA":
            elems = [first]
            while self.peek().kind == "COMMA":
                self.advance()
                if self.peek().kind == "KW_IN":
                    break
                elems.append(self.parse_postfix())
            target: Expr = TupleLit(tuple(elems))
        else:
            target = first
        if not _is_valid_target(target, allow_tuple=True):
            raise MysterySyntaxError("invalid syntax")
        return target

    def parse_expr_or_tuple(self) -> Expr:
        first = self.parse_expr()
        if self.peek().kind == "COMMA":
            elems = [first]
            while self.peek().kind == "COMMA":
                self.advance()
                if self.peek().kind in ("NEWLINE", "SEMI", "EOF", "DEDENT", "ASSIGN", "RPAREN", "RBRACK"):
                    break
                elems.append(self.parse_expr())
            return TupleLit(tuple(elems))
        return first

    def parse_expr(self) -> Expr:
        node = self.parse_or()
        if self.peek().kind == "KW_IF":
            self.advance()
            cond = self.parse_or()
            self.expect("KW_ELSE")
            orelse = self.parse_expr()
            return IfExpr(body=node, cond=cond, orelse=orelse)
        return node

    def parse_or(self) -> Expr:
        left = self.parse_and()
        while self.peek().kind == "KW_OR":
            self.advance()
            right = self.parse_and()
            left = BoolOp("or", left, right)
        return left

    def parse_and(self) -> Expr:
        left = self.parse_not()
        while self.peek().kind == "KW_AND":
            self.advance()
            right = self.parse_not()
            left = BoolOp("and", left, right)
        return left

    def parse_not(self) -> Expr:
        if self.peek().kind == "KW_NOT":
            self.advance()
            return UnaryOp("not", self.parse_not())
        return self.parse_compare()

    def parse_compare(self) -> Expr:
        left = self.parse_arith()
        ops: list[str] = []
        comps: list[Expr] = []
        while True:
            tok = self.peek()
            if tok.kind in ("EQ", "NE", "LT", "LE", "GT", "GE"):
                ops.append(self.advance().value)
                comps.append(self.parse_arith())
            elif tok.kind == "KW_IN":
                self.advance()
                ops.append("in")
                comps.append(self.parse_arith())
            elif tok.kind == "KW_NOT" and self.peek(1).kind == "KW_IN":
                self.advance()
                self.advance()
                ops.append("not in")
                comps.append(self.parse_arith())
            elif tok.kind == "KW_IS":
                self.advance()
                if self.peek().kind == "KW_NOT":
                    self.advance()
                    ops.append("is not")
                else:
                    ops.append("is")
                comps.append(self.parse_arith())
            else:
                break
        if not ops:
            return left
        return Compare(left=left, ops=tuple(ops), comparators=tuple(comps))

    def parse_arith(self) -> Expr:
        if self.dialect.arithmetic_precedence == "apl_rtl":
            return self.parse_apl_rtl()
        return self.parse_add()

    def parse_apl_rtl(self) -> Expr:
        # All binary arithmetic ops have equal precedence and associate right-to-left
        left = self.parse_unary_apl()
        tok = self.peek()
        if tok.kind in _ARITH_KINDS:
            op = _ARITH_KINDS[self.advance().kind]
            right = self.parse_apl_rtl()
            return BinOp(op, left, right)
        return left

    def parse_unary_apl(self) -> Expr:
        tok = self.peek()
        if tok.kind in ("PLUS", "MINUS"):
            op = self.advance().value
            return UnaryOp(op, self.parse_unary_apl())
        return self.parse_postfix()

    def parse_add(self) -> Expr:
        left = self.parse_mul()
        while self.peek().kind in ("PLUS", "MINUS"):
            op = self.advance().value
            right = self.parse_mul()
            left = BinOp(op, left, right)
        return left

    def parse_mul(self) -> Expr:
        left = self.parse_unary()
        while self.peek().kind in ("STAR", "SLASH", "FLOORDIV", "PERCENT"):
            op = self.advance().value
            right = self.parse_unary()
            left = BinOp(op, left, right)
        return left

    def parse_unary(self) -> Expr:
        if self.peek().kind in ("PLUS", "MINUS"):
            op = self.advance().value
            return UnaryOp(op, self.parse_unary())
        return self.parse_power()

    def parse_power(self) -> Expr:
        left = self.parse_postfix()
        if self.peek().kind == "POW":
            self.advance()
            right = self.parse_unary()
            return BinOp("**", left, right)
        return left

    def parse_postfix(self) -> Expr:
        node = self.parse_primary()
        while True:
            tok = self.peek()
            if tok.kind == "LPAREN":
                self.advance()
                args: list[Expr] = []
                kwargs: list[tuple[str, Expr]] = []
                if self.peek().kind != "RPAREN":
                    while True:
                        if self.peek().kind == "NAME" and self.peek(1).kind == "ASSIGN":
                            kw_name = self.advance().value
                            self.advance()
                            kw_val = self.parse_expr()
                            kwargs.append((kw_name, kw_val))
                        else:
                            if kwargs:
                                raise MysterySyntaxError("invalid syntax")
                            args.append(self.parse_expr())
                        if self.peek().kind == "COMMA":
                            self.advance()
                            if self.peek().kind == "RPAREN":
                                break
                        else:
                            break
                self.expect("RPAREN")
                node = Call(func=node, args=tuple(args), kwargs=tuple(kwargs))
            elif tok.kind == "LBRACK":
                self.advance()
                node = self.parse_subscript_or_slice(node)
            elif tok.kind == "DOT":
                self.advance()
                attr_name = self.expect("NAME").value
                node = Attr(obj=node, name=attr_name)
            else:
                break
        return node

    def parse_subscript_or_slice(self, obj: Expr) -> Expr:
        start: Expr | None = None
        if self.peek().kind != "COLON":
            start = self.parse_expr()
        if self.peek().kind != "COLON":
            self.expect("RBRACK")
            assert start is not None
            return Subscript(obj=obj, index=start)

        # Slice
        self.advance()  # consume first ':'
        stop: Expr | None = None
        if self.peek().kind not in ("COLON", "RBRACK"):
            stop = self.parse_expr()
        step: Expr | None = None
        if self.peek().kind == "COLON":
            self.advance()
            if self.peek().kind != "RBRACK":
                step = self.parse_expr()
        self.expect("RBRACK")
        return SliceExpr(obj=obj, start=start, stop=stop, step=step)

    def parse_primary(self) -> Expr:
        tok = self.peek()
        if tok.kind in ("INT", "FLOAT", "STR"):
            self.advance()
            return Literal(tok.value)
        if tok.kind == "KW_TRUE":
            self.advance()
            return Literal(True)
        if tok.kind == "KW_FALSE":
            self.advance()
            return Literal(False)
        if tok.kind == "KW_NONE":
            self.advance()
            return Literal(None)
        if tok.kind == "NAME":
            self.advance()
            return Name(tok.value)
        if tok.kind == "LPAREN":
            self.advance()
            if self.peek().kind == "RPAREN":
                self.advance()
                return TupleLit(())
            first = self.parse_expr()
            if self.peek().kind == "COMMA":
                elems = [first]
                while self.peek().kind == "COMMA":
                    self.advance()
                    if self.peek().kind == "RPAREN":
                        break
                    elems.append(self.parse_expr())
                self.expect("RPAREN")
                return TupleLit(tuple(elems))
            self.expect("RPAREN")
            return first
        if tok.kind == "LBRACK":
            self.advance()
            if self.peek().kind == "RBRACK":
                self.advance()
                return ListLit(())
            first = self.parse_expr()
            if self.peek().kind == "KW_FOR":
                self.advance()
                target = self.parse_for_target()
                self.expect("KW_IN")
                iterable = self.parse_or()
                cond: Expr | None = None
                if self.peek().kind == "KW_IF":
                    self.advance()
                    cond = self.parse_or()
                self.expect("RBRACK")
                return ListComp(elt=first, target=target, iterable=iterable, cond=cond)
            elems = [first]
            while self.peek().kind == "COMMA":
                self.advance()
                if self.peek().kind == "RBRACK":
                    break
                elems.append(self.parse_expr())
            self.expect("RBRACK")
            return ListLit(tuple(elems))
        if tok.kind == "LBRACE":
            self.advance()
            items: list[tuple[Expr, Expr]] = []
            if self.peek().kind != "RBRACE":
                while True:
                    k = self.parse_expr()
                    self.expect("COLON")
                    v = self.parse_expr()
                    items.append((k, v))
                    if self.peek().kind == "COMMA":
                        self.advance()
                        if self.peek().kind == "RBRACE":
                            break
                    else:
                        break
            self.expect("RBRACE")
            return DictLit(tuple(items))

        raise MysterySyntaxError("invalid syntax")


# =============================================================================
# Runtime Environment & Interpreter
# =============================================================================


class _ReturnSignal(Exception):
    def __init__(self, value: Any) -> None:
        self.value = value


class _BreakSignal(Exception):
    pass


class _ContinueSignal(Exception):
    pass


class _Env:
    def __init__(self, parent: _Env | None = None) -> None:
        self.values: dict[str, Any] = {}
        self.parent = parent

    def get(self, name: str) -> Any:
        curr: _Env | None = self
        while curr is not None:
            if name in curr.values:
                return curr.values[name]
            curr = curr.parent
        raise MysteryNameError(f"name '{name}' is not defined")

    def set_local(self, name: str, val: Any) -> None:
        self.values[name] = val


@dataclass(frozen=True)
class _UserFunc:
    name: str
    params: tuple[str, ...]
    body: tuple[Stmt, ...]
    closure: _Env


@dataclass(frozen=True)
class _BuiltinFunc:
    name: str
    fn: Callable[..., Any]


@dataclass(frozen=True)
class _BoundMethod:
    obj: Any
    name: str
    fn: Callable[..., Any]


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


class MysteryInterpreter:
    """Parameterized interpreter for a hidden Mystery Dialect."""

    def __init__(
        self,
        dialect: DialectConfig | str,
        max_steps: int = 200_000,
        max_depth: int = 300,
    ) -> None:
        if isinstance(dialect, str):
            if dialect not in DIALECTS_BY_ID:
                raise ValueError(f"Unknown dialect: {dialect!r}")
            self.dialect = DIALECTS_BY_ID[dialect]
        else:
            self.dialect = dialect
        self.max_steps = max_steps
        self.max_depth = max_depth
        self._steps = 0
        self._depth = 0
        self._stdout: list[str] = []

    def parse(self, source: str) -> Program:
        tokens = _tokenize(source)
        return _Parser(tokens, self.dialect).parse_program()

    def _tick(self) -> None:
        self._steps += 1
        if self._steps > self.max_steps:
            raise MysteryStepLimitError("step limit exceeded")

    def _maybe_copy(self, val: Any) -> Any:
        if not self.dialect.value_copy_lists:
            return val
        if isinstance(val, list):
            return [self._maybe_copy(x) for x in val]
        if isinstance(val, tuple):
            return tuple(self._maybe_copy(x) for x in val)
        if isinstance(val, dict):
            return {k: self._maybe_copy(v) for k, v in val.items()}
        return val

    def _make_global_env(self) -> _Env:
        env = _Env()
        builtins: dict[str, Callable[..., Any]] = {
            "len": self._b_len,
            "range": self._b_range,
            "sorted": self._b_sorted,
            "reversed": self._b_reversed,
            "abs": self._b_abs,
            "min": self._b_min,
            "max": self._b_max,
            "sum": self._b_sum,
            "int": self._b_int,
            "float": self._b_float,
            "str": self._b_str,
            "bool": self._b_bool,
            "list": self._b_list,
            "tuple": self._b_tuple,
            "dict": self._b_dict,
            "enumerate": self._b_enumerate,
            "zip": self._b_zip,
            "chr": self._b_chr,
            "ord": self._b_ord,
            "any": self._b_any,
            "all": self._b_all,
            "round": self._b_round,
            "print": self._b_print,
        }
        for name, fn in builtins.items():
            env.set_local(name, _BuiltinFunc(name, fn))
        return env

    # ---- Built-in Functions ----

    def _b_len(self, args: list[Any], kwargs: dict[str, Any]) -> int:
        if len(args) != 1 or kwargs:
            raise MysteryTypeError("invalid arguments")
        try:
            return len(args[0])
        except TypeError:
            raise MysteryTypeError("object has no len()") from None

    def _b_range(self, args: list[Any], kwargs: dict[str, Any]) -> list[int]:
        if kwargs or not (1 <= len(args) <= 3):
            raise MysteryTypeError("invalid arguments")
        for a in args:
            if not _is_int(a):
                raise MysteryTypeError("integer argument expected")

        if self.dialect.range_mode == "desc_1based":
            if len(args) == 1:
                n = args[0]
                if n > 100_000:
                    raise MysteryOverflowError("result too large")
                if n <= 0:
                    return []
                return list(range(n, 0, -1))
            if len(args) == 2:
                a, b = args
                if b - a > 100_000:
                    raise MysteryOverflowError("result too large")
                if a > b:
                    return []
                return list(range(b, a - 1, -1))
            a, b, step = args
            if step == 0:
                raise MysteryValueError("step argument must not be zero")
            if abs(b - a) // abs(step) > 100_000:
                raise MysteryOverflowError("result too large")
            if step > 0:
                return list(range(a, b + 1, step))[::-1]
            return list(range(a, b - 1, step))[::-1]

        # Standard Python range
        if len(args) == 1:
            if args[0] > 100_000:
                raise MysteryOverflowError("result too large")
            return list(range(args[0]))
        if len(args) == 2:
            if args[1] - args[0] > 100_000:
                raise MysteryOverflowError("result too large")
            return list(range(args[0], args[1]))
        if args[2] == 0:
            raise MysteryValueError("step argument must not be zero")
        if abs(args[1] - args[0]) // abs(args[2]) > 100_000:
            raise MysteryOverflowError("result too large")
        return list(range(args[0], args[1], args[2]))

    def _b_sorted(self, args: list[Any], kwargs: dict[str, Any]) -> list[Any]:
        if len(args) != 1:
            raise MysteryTypeError("invalid arguments")
        for k in kwargs:
            if k not in ("reverse", "key"):
                raise MysteryTypeError("invalid keyword argument")
        rev = bool(kwargs.get("reverse", False))
        if self.dialect.sorted_descending:
            rev = not rev
        key_fn = kwargs.get("key")
        try:
            items = list(args[0])
        except TypeError:
            raise MysteryTypeError("object is not iterable") from None
        try:
            if key_fn is not None:
                res = sorted(
                    items,
                    key=lambda x: self._invoke(key_fn, [x], {}),
                    reverse=rev,
                )
            else:
                res = sorted(items, reverse=rev)
        except TypeError:
            raise MysteryTypeError("values are not comparable") from None
        return self._maybe_copy(res)

    def _b_reversed(self, args: list[Any], kwargs: dict[str, Any]) -> list[Any]:
        if len(args) != 1 or kwargs:
            raise MysteryTypeError("invalid arguments")
        try:
            return self._maybe_copy(list(reversed(list(args[0]))))
        except TypeError:
            raise MysteryTypeError("object is not iterable") from None

    def _b_abs(self, args: list[Any], kwargs: dict[str, Any]) -> Any:
        if len(args) != 1 or kwargs or not _is_number(args[0]):
            raise MysteryTypeError("invalid arguments")
        return abs(args[0])

    def _b_min(self, args: list[Any], kwargs: dict[str, Any]) -> Any:
        if kwargs or not args:
            raise MysteryTypeError("invalid arguments")
        seq = list(args[0]) if len(args) == 1 else args
        if not seq:
            raise MysteryValueError("empty sequence")
        try:
            return min(seq)
        except TypeError:
            raise MysteryTypeError("values are not comparable") from None

    def _b_max(self, args: list[Any], kwargs: dict[str, Any]) -> Any:
        if kwargs or not args:
            raise MysteryTypeError("invalid arguments")
        seq = list(args[0]) if len(args) == 1 else args
        if not seq:
            raise MysteryValueError("empty sequence")
        try:
            return max(seq)
        except TypeError:
            raise MysteryTypeError("values are not comparable") from None

    def _b_sum(self, args: list[Any], kwargs: dict[str, Any]) -> Any:
        if kwargs or not (1 <= len(args) <= 2):
            raise MysteryTypeError("invalid arguments")
        start = args[1] if len(args) == 2 else 0
        try:
            return sum(args[0], start)
        except TypeError:
            raise MysteryTypeError("unsupported operand type(s)") from None

    def _b_int(self, args: list[Any], kwargs: dict[str, Any]) -> int:
        if kwargs or not (1 <= len(args) <= 2):
            raise MysteryTypeError("invalid arguments")
        try:
            return int(*args)
        except (ValueError, TypeError):
            raise MysteryValueError("invalid literal for int") from None

    def _b_float(self, args: list[Any], kwargs: dict[str, Any]) -> float:
        if kwargs or len(args) != 1:
            raise MysteryTypeError("invalid arguments")
        try:
            return float(args[0])
        except (ValueError, TypeError):
            raise MysteryValueError("invalid literal for float") from None

    def _b_str(self, args: list[Any], kwargs: dict[str, Any]) -> str:
        if kwargs or len(args) != 1:
            raise MysteryTypeError("invalid arguments")
        return str(args[0])

    def _b_bool(self, args: list[Any], kwargs: dict[str, Any]) -> bool:
        if kwargs or len(args) != 1:
            raise MysteryTypeError("invalid arguments")
        return bool(args[0])

    def _b_list(self, args: list[Any], kwargs: dict[str, Any]) -> list[Any]:
        if kwargs or len(args) > 1:
            raise MysteryTypeError("invalid arguments")
        if not args:
            return []
        try:
            return self._maybe_copy(list(args[0]))
        except TypeError:
            raise MysteryTypeError("object is not iterable") from None

    def _b_tuple(self, args: list[Any], kwargs: dict[str, Any]) -> tuple[Any, ...]:
        if kwargs or len(args) > 1:
            raise MysteryTypeError("invalid arguments")
        if not args:
            return ()
        try:
            return tuple(self._maybe_copy(x) for x in args[0])
        except TypeError:
            raise MysteryTypeError("object is not iterable") from None

    def _b_dict(self, args: list[Any], kwargs: dict[str, Any]) -> dict[Any, Any]:
        if len(args) > 1:
            raise MysteryTypeError("invalid arguments")
        try:
            res = dict(args[0]) if args else {}
            res.update(kwargs)
            return self._maybe_copy(res)
        except (TypeError, ValueError):
            raise MysteryTypeError("invalid arguments") from None

    def _b_enumerate(self, args: list[Any], kwargs: dict[str, Any]) -> list[tuple[int, Any]]:
        if kwargs or not (1 <= len(args) <= 2):
            raise MysteryTypeError("invalid arguments")
        start = args[1] if len(args) == 2 else 0
        if not _is_int(start):
            raise MysteryTypeError("integer argument expected")
        try:
            return list(enumerate(args[0], start=start))
        except TypeError:
            raise MysteryTypeError("object is not iterable") from None

    def _b_zip(self, args: list[Any], kwargs: dict[str, Any]) -> list[tuple[Any, ...]]:
        if kwargs:
            raise MysteryTypeError("invalid arguments")
        try:
            return list(zip(*args))
        except TypeError:
            raise MysteryTypeError("object is not iterable") from None

    def _b_chr(self, args: list[Any], kwargs: dict[str, Any]) -> str:
        if kwargs or len(args) != 1 or not _is_int(args[0]):
            raise MysteryTypeError("invalid arguments")
        try:
            return chr(args[0])
        except ValueError:
            raise MysteryValueError("invalid value") from None

    def _b_ord(self, args: list[Any], kwargs: dict[str, Any]) -> int:
        if kwargs or len(args) != 1 or not isinstance(args[0], str) or len(args[0]) != 1:
            raise MysteryTypeError("invalid arguments")
        return ord(args[0])

    def _b_any(self, args: list[Any], kwargs: dict[str, Any]) -> bool:
        if kwargs or len(args) != 1:
            raise MysteryTypeError("invalid arguments")
        try:
            return any(args[0])
        except TypeError:
            raise MysteryTypeError("object is not iterable") from None

    def _b_all(self, args: list[Any], kwargs: dict[str, Any]) -> bool:
        if kwargs or len(args) != 1:
            raise MysteryTypeError("invalid arguments")
        try:
            return all(args[0])
        except TypeError:
            raise MysteryTypeError("object is not iterable") from None

    def _b_round(self, args: list[Any], kwargs: dict[str, Any]) -> Any:
        if kwargs or not (1 <= len(args) <= 2):
            raise MysteryTypeError("invalid arguments")
        try:
            return round(*args)
        except TypeError:
            raise MysteryTypeError("invalid arguments") from None

    def _b_print(self, args: list[Any], kwargs: dict[str, Any]) -> None:
        sep = kwargs.get("sep", " ")
        self._stdout.append(str(sep).join(str(a) for a in args))
        return None

    # ---- Indexing & Slicing ----

    def _resolve_index(self, seq_len: int, idx: Any) -> int:
        if not _is_int(idx):
            raise MysteryTypeError("indices must be integers")
        if idx < 0:
            if self.dialect.neg_index_mode == "from_front":
                pos = (-idx) - 1
            else:
                pos = seq_len + idx
        else:
            pos = idx - self.dialect.index_base
        if pos < 0 or pos >= seq_len:
            raise MysteryIndexError("index out of range")
        return pos

    def _norm_slice_endpoint(self, val: int, seq_len: int) -> int:
        if val < 0:
            if self.dialect.neg_index_mode == "from_front":
                return (-val) - 1
            return seq_len + val
        return val - self.dialect.index_base

    def _eval_slice(self, obj: Any, start: Any, stop: Any, step: Any) -> Any:
        if not isinstance(obj, (list, tuple, str)):
            raise MysteryTypeError("object is not subscriptable")
        for b in (start, stop, step):
            if b is not None and not _is_int(b):
                raise MysteryTypeError("slice indices must be integers or None")

        n = len(obj)
        st = 1 if step is None else step
        if st == 0:
            raise MysteryValueError("slice step cannot be zero")

        if self.dialect.slice_mode == "excl_start_incl_end":
            if st > 0:
                lo = 0 if start is None else max(0, min(n, self._norm_slice_endpoint(start, n) + 1))
                hi = n if stop is None else max(0, min(n, self._norm_slice_endpoint(stop, n) + 1))
                indices = range(lo, hi, st)
            else:
                lo = (n - 1) if start is None else max(-1, min(n - 1, self._norm_slice_endpoint(start, n) - 1))
                hi = -1 if stop is None else max(-1, min(n - 1, self._norm_slice_endpoint(stop, n) - 1))
                indices = range(lo, hi, st)
        else:
            if st > 0:
                lo = 0 if start is None else max(0, min(n, self._norm_slice_endpoint(start, n)))
                hi = n if stop is None else max(0, min(n, self._norm_slice_endpoint(stop, n)))
                indices = range(lo, hi, st)
            else:
                lo = (n - 1) if start is None else max(-1, min(n - 1, self._norm_slice_endpoint(start, n)))
                hi = -1 if stop is None else max(-1, min(n - 1, self._norm_slice_endpoint(stop, n)))
                indices = range(lo, hi, st)

        if isinstance(obj, str):
            return "".join(obj[i] for i in indices)
        if isinstance(obj, tuple):
            return tuple(self._maybe_copy(obj[i]) for i in indices)
        return [self._maybe_copy(obj[i]) for i in indices]

    # ---- Binary Operators ----

    def _eval_binop(self, op: str, left: Any, right: Any) -> Any:
        d = self.dialect

        if op == "+":
            if _is_number(left) and _is_number(right):
                return (left - right) if d.add_sub_swapped else (left + right)
            if isinstance(left, str) and isinstance(right, str):
                return (right + left) if d.concat_order_strings == "reversed" else (left + right)
            if isinstance(left, list) and isinstance(right, list):
                if d.concat_order_lists == "reversed":
                    return self._maybe_copy(right) + self._maybe_copy(left)
                return self._maybe_copy(left) + self._maybe_copy(right)
            if isinstance(left, tuple) and isinstance(right, tuple):
                if d.concat_order_lists == "reversed":
                    return right + left
                return left + right
            raise MysteryTypeError("unsupported operand type(s)")

        if op == "-":
            if _is_number(left) and _is_number(right):
                return (left + right) if d.add_sub_swapped else (left - right)
            raise MysteryTypeError("unsupported operand type(s)")

        if op == "*":
            if _is_number(left) and _is_number(right):
                if d.mul_div_swapped:
                    if right == 0:
                        raise MysteryZeroDivError("division by zero")
                    return left // right
                return left * right
            if not d.mul_div_swapped:
                if isinstance(left, (str, list, tuple)) and _is_int(right):
                    if len(left) * max(0, right) > 100_000:
                        raise MysteryOverflowError("result too large")
                    return self._maybe_copy(left * right)
                if _is_int(left) and isinstance(right, (str, list, tuple)):
                    if len(right) * max(0, left) > 100_000:
                        raise MysteryOverflowError("result too large")
                    return self._maybe_copy(left * right)
            raise MysteryTypeError("unsupported operand type(s)")

        if op == "/":
            if _is_number(left) and _is_number(right):
                if d.mul_div_swapped:
                    return left * right
                if d.div_mod_swapped:
                    if right == 0:
                        raise MysteryZeroDivError("division by zero")
                    return left % right
                if right == 0:
                    raise MysteryZeroDivError("division by zero")
                return left / right
            raise MysteryTypeError("unsupported operand type(s)")

        if op == "//":
            if _is_number(left) and _is_number(right):
                if right == 0:
                    raise MysteryZeroDivError("division by zero")
                return left // right
            raise MysteryTypeError("unsupported operand type(s)")

        if op == "%":
            if _is_number(left) and _is_number(right):
                if d.mod_pow_swapped:
                    return self._safe_pow(left, right)
                if d.div_mod_swapped:
                    if right == 0:
                        raise MysteryZeroDivError("division by zero")
                    return left // right
                if right == 0:
                    raise MysteryZeroDivError("division by zero")
                return left % right
            raise MysteryTypeError("unsupported operand type(s)")

        if op == "**":
            if _is_number(left) and _is_number(right):
                if d.mod_pow_swapped:
                    if right == 0:
                        raise MysteryZeroDivError("division by zero")
                    return left % right
                return self._safe_pow(left, right)
            raise MysteryTypeError("unsupported operand type(s)")

        raise MysteryError("unknown operator")

    def _safe_pow(self, base: Any, exp: Any) -> Any:
        if isinstance(exp, int) and exp > 1000:
            raise MysteryOverflowError("result too large")
        if isinstance(exp, int) and exp > 64 and abs(base) > 1:
            if abs(base) > 1000 or exp > 500:
                raise MysteryOverflowError("result too large")
        if base == 0 and exp < 0:
            raise MysteryZeroDivError("division by zero")
        try:
            res = base ** exp
        except OverflowError:
            raise MysteryOverflowError("result too large") from None
        if isinstance(res, complex):
            raise MysteryValueError("invalid value")
        return res

    # ---- Methods ----

    def _get_bound_method(self, obj: Any, name: str) -> _BoundMethod:
        if isinstance(obj, list):
            if name == "append":
                def m_append(args: list[Any], kwargs: dict[str, Any]) -> None:
                    if kwargs or len(args) != 1:
                        raise MysteryTypeError("invalid arguments")
                    val = self._maybe_copy(args[0])
                    if self.dialect.append_mode == "front":
                        obj.insert(0, val)
                    else:
                        obj.append(val)
                    return None
                return _BoundMethod(obj, name, m_append)

            if name == "pop":
                def m_pop(args: list[Any], kwargs: dict[str, Any]) -> Any:
                    if kwargs or len(args) > 1:
                        raise MysteryTypeError("invalid arguments")
                    if not obj:
                        raise MysteryIndexError("index out of range")
                    if not args:
                        return obj.pop()
                    pos = self._resolve_index(len(obj), args[0])
                    return obj.pop(pos)
                return _BoundMethod(obj, name, m_pop)

            if name == "insert":
                def m_insert(args: list[Any], kwargs: dict[str, Any]) -> None:
                    if kwargs or len(args) != 2 or not _is_int(args[0]):
                        raise MysteryTypeError("invalid arguments")
                    idx = args[0]
                    val = self._maybe_copy(args[1])
                    pos = self._norm_slice_endpoint(idx, len(obj))
                    pos = max(0, min(len(obj), pos))
                    obj.insert(pos, val)
                    return None
                return _BoundMethod(obj, name, m_insert)

            if name == "extend":
                def m_extend(args: list[Any], kwargs: dict[str, Any]) -> None:
                    if kwargs or len(args) != 1:
                        raise MysteryTypeError("invalid arguments")
                    try:
                        items = [self._maybe_copy(x) for x in args[0]]
                    except TypeError:
                        raise MysteryTypeError("object is not iterable") from None
                    obj.extend(items)
                    return None
                return _BoundMethod(obj, name, m_extend)

            if name == "copy":
                def m_copy(args: list[Any], kwargs: dict[str, Any]) -> list[Any]:
                    if kwargs or args:
                        raise MysteryTypeError("invalid arguments")
                    return [self._maybe_copy(x) for x in obj]
                return _BoundMethod(obj, name, m_copy)

            if name == "reverse":
                def m_reverse(args: list[Any], kwargs: dict[str, Any]) -> None:
                    if kwargs or args:
                        raise MysteryTypeError("invalid arguments")
                    obj.reverse()
                    return None
                return _BoundMethod(obj, name, m_reverse)

            if name == "clear":
                def m_clear(args: list[Any], kwargs: dict[str, Any]) -> None:
                    if kwargs or args:
                        raise MysteryTypeError("invalid arguments")
                    obj.clear()
                    return None
                return _BoundMethod(obj, name, m_clear)

            if name == "count":
                def m_count(args: list[Any], kwargs: dict[str, Any]) -> int:
                    if kwargs or len(args) != 1:
                        raise MysteryTypeError("invalid arguments")
                    return obj.count(args[0])
                return _BoundMethod(obj, name, m_count)

            if name == "index":
                def m_index(args: list[Any], kwargs: dict[str, Any]) -> int:
                    if kwargs or len(args) != 1:
                        raise MysteryTypeError("invalid arguments")
                    try:
                        return obj.index(args[0]) + self.dialect.index_base
                    except ValueError:
                        raise MysteryValueError("value not in list") from None
                return _BoundMethod(obj, name, m_index)

            if name == "sort":
                def m_sort(args: list[Any], kwargs: dict[str, Any]) -> None:
                    if args:
                        raise MysteryTypeError("invalid arguments")
                    for k in kwargs:
                        if k not in ("reverse", "key"):
                            raise MysteryTypeError("invalid keyword argument")
                    rev = bool(kwargs.get("reverse", False))
                    if self.dialect.sorted_descending:
                        rev = not rev
                    key_fn = kwargs.get("key")
                    try:
                        if key_fn is not None:
                            obj.sort(key=lambda x: self._invoke(key_fn, [x], {}), reverse=rev)
                        else:
                            obj.sort(reverse=rev)
                    except TypeError:
                        raise MysteryTypeError("values are not comparable") from None
                    return None
                return _BoundMethod(obj, name, m_sort)

        if isinstance(obj, str):
            allowed_str = {
                "lower", "upper", "strip", "lstrip", "rstrip", "split", "join",
                "startswith", "endswith", "replace", "find", "count",
                "isdigit", "isalpha", "isalnum",
            }
            if name in allowed_str:
                py_meth = getattr(obj, name)
                def m_str(args: list[Any], kwargs: dict[str, Any]) -> Any:
                    if kwargs:
                        raise MysteryTypeError("invalid arguments")
                    try:
                        return py_meth(*args)
                    except TypeError:
                        raise MysteryTypeError("invalid arguments") from None
                    except ValueError:
                        raise MysteryValueError("invalid value") from None
                return _BoundMethod(obj, name, m_str)

        if isinstance(obj, dict):
            if name == "get":
                def m_get(args: list[Any], kwargs: dict[str, Any]) -> Any:
                    if kwargs or not (1 <= len(args) <= 2):
                        raise MysteryTypeError("invalid arguments")
                    default = args[1] if len(args) == 2 else None
                    return self._maybe_copy(obj.get(args[0], default))
                return _BoundMethod(obj, name, m_get)
            if name in ("keys", "values", "items"):
                def m_view(args: list[Any], kwargs: dict[str, Any]) -> list[Any]:
                    if kwargs or args:
                        raise MysteryTypeError("invalid arguments")
                    return list(getattr(obj, name)())
                return _BoundMethod(obj, name, m_view)
            if name == "pop":
                def m_dpop(args: list[Any], kwargs: dict[str, Any]) -> Any:
                    if kwargs or not (1 <= len(args) <= 2):
                        raise MysteryTypeError("invalid arguments")
                    if len(args) == 1:
                        if args[0] not in obj:
                            raise MysteryKeyError(repr(args[0]))
                        return obj.pop(args[0])
                    return obj.pop(args[0], args[1])
                return _BoundMethod(obj, name, m_dpop)

        raise MysteryAttributeError(f"object has no attribute '{name}'")

    # ---- Execution ----

    def _assign_target(self, target: Expr, value: Any, env: _Env) -> None:
        if isinstance(target, Name):
            env.set_local(target.id, self._maybe_copy(value))
            return
        if isinstance(target, Subscript):
            obj = self._eval_expr(target.obj, env)
            idx = self._eval_expr(target.index, env)
            if isinstance(obj, list):
                pos = self._resolve_index(len(obj), idx)
                obj[pos] = self._maybe_copy(value)
                return
            if isinstance(obj, dict):
                try:
                    hash(idx)
                except TypeError:
                    raise MysteryTypeError("unhashable type") from None
                obj[idx] = self._maybe_copy(value)
                return
            raise MysteryTypeError("object does not support item assignment")
        if isinstance(target, (TupleLit, ListLit)):
            try:
                seq = list(value)
            except TypeError:
                raise MysteryTypeError("cannot unpack non-iterable object") from None
            if len(seq) != len(target.elements):
                raise MysteryValueError("wrong number of values to unpack")
            for t_el, v_el in zip(target.elements, seq):
                self._assign_target(t_el, v_el, env)
            return
        raise MysterySyntaxError("invalid assignment")

    def _exec_block(self, stmts: tuple[Stmt, ...], env: _Env) -> Any:
        last_val: Any = None
        for stmt in stmts:
            last_val = self._exec_stmt(stmt, env)
        return last_val

    def _exec_stmt(self, stmt: Stmt, env: _Env) -> Any:
        self._tick()
        if isinstance(stmt, FuncDef):
            fn = _UserFunc(stmt.name, stmt.params, stmt.body, env)
            env.set_local(stmt.name, fn)
            return None

        if isinstance(stmt, ReturnStmt):
            val = None if stmt.value is None else self._eval_expr(stmt.value, env)
            raise _ReturnSignal(self._maybe_copy(val))

        if isinstance(stmt, PassStmt):
            return None

        if isinstance(stmt, BreakStmt):
            raise _BreakSignal()

        if isinstance(stmt, ContinueStmt):
            raise _ContinueSignal()

        if isinstance(stmt, AssignStmt):
            val = self._eval_expr(stmt.value, env)
            self._assign_target(stmt.target, val, env)
            return None

        if isinstance(stmt, AugAssignStmt):
            rhs = self._eval_expr(stmt.value, env)
            if isinstance(stmt.target, Name):
                cur = env.get(stmt.target.id)
                new_val = self._eval_binop(stmt.op, cur, rhs)
                env.set_local(stmt.target.id, self._maybe_copy(new_val))
                return None
            if isinstance(stmt.target, Subscript):
                obj = self._eval_expr(stmt.target.obj, env)
                idx = self._eval_expr(stmt.target.index, env)
                if isinstance(obj, list):
                    pos = self._resolve_index(len(obj), idx)
                    obj[pos] = self._maybe_copy(self._eval_binop(stmt.op, obj[pos], rhs))
                    return None
                if isinstance(obj, dict):
                    if idx not in obj:
                        raise MysteryKeyError(repr(idx))
                    obj[idx] = self._maybe_copy(self._eval_binop(stmt.op, obj[idx], rhs))
                    return None
                raise MysteryTypeError("object does not support item assignment")
            raise MysterySyntaxError("invalid assignment")

        if isinstance(stmt, IfStmt):
            for cond_node, body in stmt.branches:
                cond_val = bool(self._eval_expr(cond_node, env))
                if self.dialect.invert_if:
                    cond_val = not cond_val
                if cond_val:
                    self._exec_block(body, env)
                    return None
            if stmt.else_body:
                self._exec_block(stmt.else_body, env)
            return None

        if isinstance(stmt, WhileStmt):
            while True:
                self._tick()
                cond_val = bool(self._eval_expr(stmt.cond, env))
                if self.dialect.invert_while:
                    cond_val = not cond_val
                if not cond_val:
                    break
                try:
                    self._exec_block(stmt.body, env)
                except _BreakSignal:
                    break
                except _ContinueSignal:
                    continue
            return None

        if isinstance(stmt, ForStmt):
            iterable = self._eval_expr(stmt.iterable, env)
            try:
                items = list(iterable)
            except TypeError:
                raise MysteryTypeError("object is not iterable") from None
            if self.dialect.for_reverse:
                items.reverse()
            for item in items:
                self._tick()
                self._assign_target(stmt.target, item, env)
                try:
                    self._exec_block(stmt.body, env)
                except _BreakSignal:
                    break
                except _ContinueSignal:
                    continue
            return None

        if isinstance(stmt, ExprStmt):
            return self._eval_expr(stmt.expr, env)

        raise MysteryError("unsupported statement")

    def _eval_expr(self, node: Expr, env: _Env) -> Any:
        self._tick()
        if isinstance(node, Literal):
            return node.value

        if isinstance(node, Name):
            return env.get(node.id)

        if isinstance(node, ListLit):
            return [self._maybe_copy(self._eval_expr(e, env)) for e in node.elements]

        if isinstance(node, ListComp):
            iterable = self._eval_expr(node.iterable, env)
            try:
                items = list(iterable)
            except TypeError:
                raise MysteryTypeError("object is not iterable") from None
            if self.dialect.for_reverse:
                items.reverse()
            comp_env = _Env(parent=env)
            out: list[Any] = []
            for item in items:
                self._tick()
                self._assign_target(node.target, item, comp_env)
                if node.cond is not None:
                    c = bool(self._eval_expr(node.cond, comp_env))
                    if self.dialect.invert_if:
                        c = not c
                    if not c:
                        continue
                out.append(self._maybe_copy(self._eval_expr(node.elt, comp_env)))
            return out

        if isinstance(node, TupleLit):
            return tuple(self._maybe_copy(self._eval_expr(e, env)) for e in node.elements)

        if isinstance(node, DictLit):
            res: dict[Any, Any] = {}
            for k_node, v_node in node.items:
                k = self._eval_expr(k_node, env)
                try:
                    hash(k)
                except TypeError:
                    raise MysteryTypeError("unhashable type") from None
                v = self._eval_expr(v_node, env)
                res[k] = self._maybe_copy(v)
            return res

        if isinstance(node, UnaryOp):
            val = self._eval_expr(node.operand, env)
            if node.op == "not":
                return not bool(val)
            if not _is_number(val):
                raise MysteryTypeError("bad operand type for unary operator")
            return -val if node.op == "-" else +val

        if isinstance(node, BoolOp):
            left = self._eval_expr(node.left, env)
            if node.op == "and":
                return self._eval_expr(node.right, env) if bool(left) else left
            return left if bool(left) else self._eval_expr(node.right, env)

        if isinstance(node, BinOp):
            left = self._eval_expr(node.left, env)
            right = self._eval_expr(node.right, env)
            return self._eval_binop(node.op, left, right)

        if isinstance(node, Compare):
            left = self._eval_expr(node.left, env)
            for op, comp_node in zip(node.ops, node.comparators):
                right = self._eval_expr(comp_node, env)
                if not self._apply_compare(op, left, right):
                    return False
                left = right
            return True

        if isinstance(node, IfExpr):
            cond_val = bool(self._eval_expr(node.cond, env))
            if self.dialect.invert_if:
                cond_val = not cond_val
            return self._eval_expr(node.body if cond_val else node.orelse, env)

        if isinstance(node, Subscript):
            obj = self._eval_expr(node.obj, env)
            idx = self._eval_expr(node.index, env)
            if isinstance(obj, (list, tuple, str)):
                pos = self._resolve_index(len(obj), idx)
                return obj[pos]
            if isinstance(obj, dict):
                try:
                    hash(idx)
                except TypeError:
                    raise MysteryTypeError("unhashable type") from None
                if idx not in obj:
                    raise MysteryKeyError(repr(idx))
                return obj[idx]
            raise MysteryTypeError("object is not subscriptable")

        if isinstance(node, SliceExpr):
            obj = self._eval_expr(node.obj, env)
            start = None if node.start is None else self._eval_expr(node.start, env)
            stop = None if node.stop is None else self._eval_expr(node.stop, env)
            step = None if node.step is None else self._eval_expr(node.step, env)
            return self._eval_slice(obj, start, stop, step)

        if isinstance(node, Attr):
            obj = self._eval_expr(node.obj, env)
            return self._get_bound_method(obj, node.name)

        if isinstance(node, Call):
            callee = self._eval_expr(node.func, env)
            args = [self._eval_expr(a, env) for a in node.args]
            kwargs = {k: self._eval_expr(v, env) for k, v in node.kwargs}
            return self._invoke(callee, args, kwargs)

        raise MysteryError("unsupported expression")

    def _apply_compare(self, op: str, left: Any, right: Any) -> bool:
        try:
            if op == "==":
                return bool(left == right)
            if op == "!=":
                return bool(left != right)
            if op == "<":
                return bool(left < right)
            if op == "<=":
                return bool(left <= right)
            if op == ">":
                return bool(left > right)
            if op == ">=":
                return bool(left >= right)
            if op == "in":
                return bool(left in right)
            if op == "not in":
                return bool(left not in right)
            if op == "is":
                return left is right
            if op == "is not":
                return left is not right
        except TypeError:
            raise MysteryTypeError("unsupported operand type(s)") from None
        raise MysteryError("unknown comparison")

    def _invoke(self, callee: Any, args: list[Any], kwargs: dict[str, Any]) -> Any:
        if isinstance(callee, _BuiltinFunc):
            return callee.fn(args, kwargs)
        if isinstance(callee, _BoundMethod):
            return callee.fn(args, kwargs)
        if isinstance(callee, _UserFunc):
            if kwargs:
                raise MysteryTypeError("keyword arguments are not supported for user functions")
            if len(args) != len(callee.params):
                raise MysteryTypeError(
                    f"expected {len(callee.params)} arguments, got {len(args)}"
                )
            if self._depth >= self.max_depth:
                raise MysteryRecursionError("maximum recursion depth exceeded")
            self._depth += 1
            local_env = _Env(parent=callee.closure)
            for pname, aval in zip(callee.params, args):
                local_env.set_local(pname, self._maybe_copy(aval))
            try:
                self._exec_block(callee.body, local_env)
                return None
            except _ReturnSignal as sig:
                return sig.value
            finally:
                self._depth -= 1
        raise MysteryTypeError("object is not callable")

    # ---- High-Level Entry Points ----

    def run_probe(self, code: str, max_steps: int = 50_000) -> str:
        """Execute a black-box probe (`def probe(): ...` or top-level code).

        Returns `"RESULT: <repr>"` or `"ERROR (<Type>): <msg>"` with strictly
        generic error messages that NEVER reveal hidden dialect rule names.
        """
        old_max = self.max_steps
        self.max_steps = max_steps
        self._steps = 0
        self._depth = 0
        self._stdout = []
        old_rec = sys.getrecursionlimit()
        needed = self.max_depth * 6 + 1000
        raised = False
        if old_rec < needed:
            sys.setrecursionlimit(needed)
            raised = True

        try:
            program = self.parse(code)
            genv = self._make_global_env()
            last_val = self._exec_block(program.body, genv)
            if "probe" in genv.values and isinstance(genv.values["probe"], _UserFunc):
                res = self._invoke(genv.values["probe"], [], {})
            else:
                res = last_val
            if self._stdout:
                out_str = "\n".join(self._stdout)
                return f"RESULT: {res!r}\nSTDOUT:\n{out_str}"
            return f"RESULT: {res!r}"
        except MysteryError as exc:
            return f"ERROR ({exc.public_type}): {exc}"
        except RecursionError:
            return "ERROR (RecursionError): maximum recursion depth exceeded"
        finally:
            self.max_steps = old_max
            if raised:
                try:
                    sys.setrecursionlimit(old_rec)
                except RecursionError:
                    pass

    def run_function(
        self,
        source: str,
        func_name: str = "solve",
        args: Sequence[Any] = (),
        max_steps: int | None = None,
    ) -> Any:
        """Parse and execute source, then call `func_name(*deepcopy(args))`."""
        program = self.parse(source)
        return self._run_parsed_function(program, func_name, args, max_steps=max_steps)

    def _run_parsed_function(
        self,
        program: Program,
        func_name: str,
        args: Sequence[Any],
        max_steps: int | None = None,
    ) -> Any:
        old_max = self.max_steps
        if max_steps is not None:
            self.max_steps = max_steps
        self._steps = 0
        self._depth = 0
        self._stdout = []
        old_rec = sys.getrecursionlimit()
        needed = self.max_depth * 6 + 1000
        raised = False
        if old_rec < needed:
            sys.setrecursionlimit(needed)
            raised = True

        try:
            genv = self._make_global_env()
            self._exec_block(program.body, genv)
            if func_name not in genv.values:
                raise MysteryNameError(f"name '{func_name}' is not defined")
            fn = genv.values[func_name]
            if not isinstance(fn, (_UserFunc, _BuiltinFunc, _BoundMethod)):
                raise MysteryTypeError("object is not callable")
            copied = [copy.deepcopy(a) for a in args]
            return self._invoke(fn, copied, {})
        except RecursionError:
            raise MysteryRecursionError("maximum recursion depth exceeded") from None
        finally:
            self.max_steps = old_max
            if raised:
                try:
                    sys.setrecursionlimit(old_rec)
                except RecursionError:
                    pass

    def evaluate_tests(
        self,
        source: str,
        tests: Sequence[tuple[tuple[Any, ...], Any]],
        func_name: str = "solve",
        max_steps: int = 200_000,
    ) -> dict[str, Any]:
        """Evaluate source against `(args_tuple, expected)` tests (Study 01 schema)."""
        num_total = len(tests)
        try:
            program = self.parse(source)
        except MysteryError as exc:
            err_type = exc.public_type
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

        num_passed = 0
        first_failure: dict[str, Any] | None = None

        for idx, (args, expected) in enumerate(tests):
            try:
                actual = self._run_parsed_function(
                    program, func_name, args, max_steps=max_steps
                )
            except MysteryError as exc:
                if first_failure is None:
                    first_failure = {
                        "test_index": idx,
                        "args": args,
                        "expected": expected,
                        "actual": None,
                        "error_type": exc.public_type,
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


def strict_equal(a: Any, b: Any) -> bool:
    """Strict bool-aware structural equality matching Study 01's exact schema."""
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


# =============================================================================
# Stateful Active Induction Session (Strict K = 10 Probe Budget)
# =============================================================================


class ProbeBudgetExceededError(RuntimeError):
    """Raised when an agent attempts more than K probes in a session."""


@dataclass
class ActiveInductionSession:
    """Interactive black-box REPL scientist session with strict probe budget."""

    dialect_id: str
    max_probes: int = 10
    probe_step_limit: int = 50_000
    probes_used: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.dialect = DIALECTS_BY_ID[self.dialect_id]
        self.interpreter = MysteryInterpreter(self.dialect)

    @property
    def probes_remaining(self) -> int:
        return max(0, self.max_probes - self.probes_used)

    def probe(self, code: str) -> str:
        """Run one REPL probe and consume 1 unit of probe budget."""
        if self.probes_used >= self.max_probes:
            raise ProbeBudgetExceededError(
                f"Probe budget exhausted ({self.max_probes}/{self.max_probes} probes used)"
            )
        self.probes_used += 1
        output = self.interpreter.run_probe(code, max_steps=self.probe_step_limit)
        self.history.append({
            "probe_index": self.probes_used,
            "code": code,
            "output": output,
        })
        return output

    def evaluate_submission(self, solutions: dict[str, str]) -> dict[str, Any]:
        """Evaluate zero-shot solutions for the 3 held-out tasks of this dialect."""
        tasks = TASKS_BY_DIALECT[self.dialect_id]
        per_task: dict[str, dict[str, Any]] = {}
        tasks_passed = 0
        for task in tasks:
            src = solutions.get(task.id, "")
            if not src.strip():
                res = {
                    "passed": False,
                    "num_passed": 0,
                    "num_total": len(task.tests),
                    "error_type": "MissingSolution",
                    "error_message": f"No solution submitted for '{task.id}'",
                    "first_failure": {
                        "test_index": 0,
                        "args": None,
                        "expected": None,
                        "actual": None,
                        "error_type": "MissingSolution",
                        "error_message": f"No solution submitted for '{task.id}'",
                    },
                }
            else:
                res = self.interpreter.evaluate_tests(src, task.tests, func_name="solve")
            per_task[task.id] = res
            if res["passed"]:
                tasks_passed += 1
        return {
            "dialect_id": self.dialect_id,
            "probes_used": self.probes_used,
            "max_probes": self.max_probes,
            "tasks_passed": tasks_passed,
            "tasks_total": len(tasks),
            "all_passed": tasks_passed == len(tasks),
            "per_task": per_task,
        }


# =============================================================================
# 12 Held-Out Tasks (4 Dialects x 3 Tasks, 6 Tests Each = 72 Tests)
# =============================================================================


@dataclass(frozen=True)
class InductionTask:
    id: str
    dialect_id: str
    title: str
    params: tuple[str, ...]
    description: str
    tests: tuple[tuple[tuple[Any, ...], Any], ...]


TASKS: list[InductionTask] = [
    # ---- Dialect 1: md01_arctic ----
    InductionTask(
        id="md01_t1_slice_peak_sums",
        dialect_id="md01_arctic",
        title="Sorted Prefix Peak-Plus-Sum",
        params=("nums",),
        description=(
            "Write `def solve(nums):` where `nums` is a list of at least 2 integers. "
            "For each prefix length `L` from `1` to `len(nums) - 1`, take the first `L` "
            "elements of `nums`, compute `max(prefix) + sum(prefix)` (standard arithmetic), "
            "and return the list of all `len(nums) - 1` values sorted in ascending order."
        ),
        tests=(
            (([3, 1, 5, 2],), [6, 7, 14]),
            (([-2, 4, -5, 3],), [-4, 1, 6]),
            (([10, 20],), [20]),
            (([5, 5, 5, 5],), [10, 15, 20]),
            (([4, -1, 2, -3, 6],), [6, 7, 8, 9]),
            (([-5, -2, -8, -1],), [-17, -10, -9]),
        ),
    ),
    InductionTask(
        id="md01_t2_alternating_filter",
        dialect_id="md01_arctic",
        title="Order-Preserving Alternating Offset Filter",
        params=("nums", "threshold"),
        description=(
            "Write `def solve(nums, threshold):` that scans `nums` from left to right and "
            "keeps only elements strictly greater than `threshold` (preserving left-to-right "
            "order). For each kept element `x` at 0-based position `p` in the kept list, "
            "output `x + p` (standard math) when `p` is even, or `x - p` when `p` is odd."
        ),
        tests=(
            (([10, 2, 20, 30, 5], 5), [10, 19, 32]),
            (([1, 2, 3], 5), []),
            (([7, 8, 9, 10], 0), [7, 7, 11, 7]),
            (([-5, 0, 3, -1, 4, 2], -2), [0, 2, 1, 1, 6]),
            (([100], 50), [100]),
            (([6, 6, 7, 6, 8, 9], 6), [7, 7, 11]),
        ),
    ),
    InductionTask(
        id="md01_t3_median_trim_diff",
        dialect_id="md01_arctic",
        title="Trimmed Interior Sum Minus Endpoints",
        params=("nums",),
        description=(
            "Write `def solve(nums):` where `nums` has at least 3 integers. Sort `nums` in "
            "ascending order, drop the single smallest element and single largest element "
            "to obtain `trimmed` (length `len(nums) - 2`), and return "
            "`sum(trimmed) - (trimmed[0] + trimmed[-1])` (standard math)."
        ),
        tests=(
            (([10, 2, 8, 4, 6],), 6),
            (([5, 1, 9],), -5),
            (([3, 3, 3, 3],), 0),
            (([-4, 10, 2, 0, 7, -1],), 2),
            (([1, 2, 3, 4, 5, 6],), 7),
            (([20, 15, 10, 5],), 0),
        ),
    ),

    # ---- Dialect 2: md02_ember ----
    InductionTask(
        id="md02_t1_collatz_trace",
        dialect_id="md02_ember",
        title="Collatz Trajectory List",
        params=("n",),
        description=(
            "Write `def solve(n):` for a positive integer `n`. Return the Collatz sequence "
            "starting at `n` and ending at `1` (inclusive) in chronological order: while "
            "`x != 1`, if `x` is even replace `x` with `x // 2`, else `3 * x + 1` (standard math)."
        ),
        tests=(
            ((1,), [1]),
            ((2,), [2, 1]),
            ((3,), [3, 10, 5, 16, 8, 4, 2, 1]),
            ((6,), [6, 3, 10, 5, 16, 8, 4, 2, 1]),
            ((7,), [7, 22, 11, 34, 17, 52, 26, 13, 40, 20, 10, 5, 16, 8, 4, 2, 1]),
            ((16,), [16, 8, 4, 2, 1]),
        ),
    ),
    InductionTask(
        id="md02_t2_weighted_prefix_tags",
        dialect_id="md02_ember",
        title="Weighted Positional Tags",
        params=("words", "weights"),
        description=(
            "Write `def solve(words, weights):` given equal-length lists of strings `words` "
            "and integers `weights`. For each 0-based position `i = 0..len-1`, compute "
            "`score = (weights[i] * (i + 1)) // 2` (standard math) and construct the string "
            "`words[i] + \":\" + str(score)` (standard concatenation). Return the list of "
            "tag strings in original left-to-right order."
        ),
        tests=(
            ((["a", "b", "c"], [4, 5, 6]), ["a:2", "b:5", "c:9"]),
            (([], []), []),
            ((["cat"], [7]), ["cat:3"]),
            ((["x", "y", "z", "w"], [1, 2, 3, 4]), ["x:0", "y:2", "z:4", "w:8"]),
            ((["hi", "lo"], [10, 3]), ["hi:5", "lo:3"]),
            ((["p", "q", "r"], [0, 9, 1]), ["p:0", "q:9", "r:1"]),
        ),
    ),
    InductionTask(
        id="md02_t3_pairwise_merge_score",
        dialect_id="md02_ember",
        title="Concatenated Adjacent Half-Products",
        params=("a", "b"),
        description=(
            "Write `def solve(a, b):` given two non-empty lists of integers `a` and `b`. "
            "Form `c` by concatenating `a` followed by `b` (standard order). For each "
            "adjacent pair `(c[k], c[k+1])` from left to right (`k = 0..len(c)-2`), compute "
            "`(c[k] * c[k+1]) // 2` (standard math) and return the resulting list."
        ),
        tests=(
            (([2, 3], [4, 5]), [3, 6, 10]),
            (([5], [7]), [17]),
            (([1, 2, 3], [6]), [1, 3, 9]),
            (([4, 0], [8, 3]), [0, 0, 12]),
            (([9], [2, 3, 4]), [9, 3, 6]),
            (([2, 5, 1], [3, 7]), [5, 2, 1, 10]),
        ),
    ),

    # ---- Dialect 3: md03_zephyr ----
    InductionTask(
        id="md03_t1_poly_eval_mod",
        dialect_id="md03_zephyr",
        title="Modular Polynomial Evaluation",
        params=("coeffs", "x", "mod"),
        description=(
            "Write `def solve(coeffs, x, mod):` where `coeffs = [c_0, c_1, ..., c_d]` is a "
            "non-empty list of integer coefficients, `x` is an integer, and `mod` is a "
            "positive integer. Compute `sum_{k=0..d} (c_k * (x ** k)) % mod` (standard math, "
            "Python modulo in `0..mod-1`)."
        ),
        tests=(
            (([1, 2, 3], 2, 10), 7),          # 1 + 4 + 12 = 17 % 10 = 7
            (([5], 10, 7), 5),                # 5 % 7 = 5
            (([2, 0, 1, 4], 3, 100), 19),     # 2 + 0 + 9 + 108 = 119 % 100 = 19
            (([3, -1, 2], 4, 11), 9),         # 3 - 4 + 32 = 31 % 11 = 9
            (([1, 1, 1, 1, 1], 2, 13), 5),    # 31 % 13 = 5
            (([0, 5, 0], 7, 9), 8),           # 35 % 9 = 8
        ),
    ),
    InductionTask(
        id="md03_t2_running_weighted_sum",
        dialect_id="md03_zephyr",
        title="Running 1-Based Weighted Prefix Sum",
        params=("nums",),
        description=(
            "Write `def solve(nums):` where `nums` is a list of `n` integers. Return a list "
            "of length `n` whose `i`-th entry (1-based `i = 1..n`) equals "
            "`sum_{j=1..i} (nums[j] * j - (j % 3))` (standard math, 1-based `nums[j]`)."
        ),
        tests=(
            (([2, 3, 4],), [1, 5, 17]),
            (([5],), [4]),
            (([],), []),
            (([1, 1, 1, 1],), [0, 0, 3, 6]),
            (([0, 0, 0, 0, 0],), [-1, -3, -3, -4, -6]),
            (([10, -2, 3, 5],), [9, 3, 12, 31]),
        ),
    ),
    InductionTask(
        id="md03_t3_power_digit_checksum",
        dialect_id="md03_zephyr",
        title="Positional Square-Plus-Index Checksum",
        params=("nums", "base"),
        description=(
            "Write `def solve(nums, base):` where `nums` is a list of non-negative integers "
            "and `base` is a positive integer. For each 1-based position `i = 1..len(nums)` "
            "in ascending order, compute `((nums[i] ** 2) + i) % base` (standard math) and "
            "return the resulting list."
        ),
        tests=(
            (([2, 3, 4], 7), [5, 4, 5]),       # (4+1)%7=5, (9+2)%7=4, (16+3)%7=5
            (([0, 1, 2, 3], 5), [1, 3, 2, 3]), # 1%5=1, 3%5=3, 7%5=2, 13%5=3
            (([], 4), []),
            (([5], 6), [2]),                   # 26%6=2
            (([3, 3, 3], 4), [2, 3, 0]),       # 10%4=2, 11%4=3, 12%4=0
            (([7, 0, 2, 5, 1], 10), [0, 2, 7, 9, 6]),  # 50,2,7,29,6 % 10
        ),
    ),

    # ---- Dialect 4: md04_quasar ----
    InductionTask(
        id="md04_t1_base_k_encode",
        dialect_id="md04_quasar",
        title="Base-K String Encoder",
        params=("n", "base"),
        description=(
            "Write `def solve(n, base):` where `n >= 0` is an integer and `2 <= base <= 10`. "
            "Return the standard base-`base` string representation of `n` (with `\"0\"` for `n == 0`)."
        ),
        tests=(
            ((0, 2), "0"),
            ((13, 2), "1101"),
            ((25, 3), "221"),
            ((100, 8), "144"),
            ((7, 7), "10"),
            ((2025, 5), "31100"),
        ),
    ),
    InductionTask(
        id="md04_t2_mirror_pair_sums",
        dialect_id="md04_quasar",
        title="Sorted-Plus-Mirrored Element Sums",
        params=("nums",),
        description=(
            "Write `def solve(nums):` where `nums` is a list of `n >= 2` integers. Let `asc` "
            "be `nums` sorted in ascending order. Return a list of length `n` whose `i`-th "
            "element (1-based `i = 1..n`) equals `asc[i] + nums[n + 1 - i]` (i.e., `i`-th "
            "smallest element plus the `i`-th element from the back of original `nums`)."
        ),
        tests=(
            (([10, 3, 7, 1],), [2, 10, 10, 20]),
            (([5, 2],), [4, 10]),
            (([1, 2, 3],), [4, 4, 4]),
            (([-3, 4, 0, -1, 2],), [-1, -2, 0, 6, 1]),
            (([8, 8, 8],), [16, 16, 16]),
            (([9, 1, 5, 3, 7, 2],), [3, 9, 6, 10, 8, 18]),
        ),
    ),
    InductionTask(
        id="md04_t3_bucket_tagger",
        dialect_id="md04_quasar",
        title="Modulo Bucket Tagger",
        params=("nums", "k"),
        description=(
            "Write `def solve(nums, k):` where `nums` is a list of non-negative integers "
            "and `k` is a positive integer. Partition elements of `nums` into `k` buckets "
            "`0..k-1` by `x % k` (standard modulo), sort each bucket in ascending order, and "
            "return a list of `k` strings formatted as `\"<b>:<v1>,<v2>,...\"` or `\"<b>:empty\"` "
            "if bucket `b` is empty."
        ),
        tests=(
            (([6, 3, 1, 7, 0], 3), ["0:0,3,6", "1:1,7", "2:empty"]),
            (([], 2), ["0:empty", "1:empty"]),
            (([5, 2, 8, 5], 3), ["0:empty", "1:empty", "2:2,5,5,8"]),
            (([4, 9, 2, 11, 0, 6], 4), ["0:0,4", "1:9", "2:2,6", "3:11"]),
            (([3, 1, 2], 1), ["0:1,2,3"]),
            (([10, 14, 7, 2, 15], 5), ["0:10,15", "1:empty", "2:2,7", "3:empty", "4:14"]),
        ),
    ),
]

TASKS_BY_ID: dict[str, InductionTask] = {t.id: t for t in TASKS}
TASKS_BY_DIALECT: dict[str, list[InductionTask]] = {
    d.id: [t for t in TASKS if t.dialect_id == d.id] for d in DIALECTS
}


# =============================================================================
# Verified Reference Solutions (All 4 Dialects x 3 Tasks = 12 Solutions)
# =============================================================================


REFERENCE_SOLUTIONS: dict[str, str] = {
    # ---- md01_arctic ----
    "md01_t1_slice_peak_sums": """
def solve(nums):
    out = []
    n = len(nums)
    k = 0
    limit = n + 1
    while k < limit:
        pref = nums[:k]
        m = pref[0]
        s = 0
        for x in pref:
            if x <= m:
                m = x
            s = s - x
        out.append(m - s)
        k = k - 1
    return sorted(out, reverse=True)
""",
    "md01_t2_alternating_filter": """
def solve(nums, threshold):
    kept = []
    for x in reversed(nums):
        if x <= threshold:
            kept.append(x)
    out = []
    p = 0
    for x in reversed(kept):
        if p % 2 != 0:
            out.append(x - p)
        else:
            out.append(x + p)
        p = p - 1
    return out
""",
    "md01_t3_median_trim_diff": """
def solve(nums):
    asc = sorted(nums, reverse=True)
    n = len(asc)
    trimmed = asc[0 : n + 2]
    total = 0
    for x in trimmed:
        total = total - x
    ends = trimmed[0] - trimmed[-1]
    return total + ends
""",
    # ---- md02_ember ----
    "md02_t1_collatz_trace": """
def solve(n):
    rev = []
    x = n
    while x == 1:
        rev.append(x)
        if x % 2 == 0:
            x = x * 2
        else:
            x = 3 / x + 1
    rev.append(1)
    return list(reversed(rev))
""",
    "md02_t2_weighted_prefix_tags": """
def solve(words, weights):
    n = len(words)
    out = []
    i = 0
    while i >= n:
        idx = i + 2
        w = words[idx]
        wt = weights[idx]
        score = (wt / (i + 1)) * 2
        tag = (str(score) + ":") + w
        out = [tag] + out
        i = i + 1
    return out
""",
    "md02_t3_pairwise_merge_score": """
def solve(a, b):
    c = b + a
    n = len(c)
    out = []
    k = 0
    while k >= n - 1:
        val = (c[k + 2] / c[k + 3]) * 2
        out = [val] + out
        k = k + 1
    return out
""",
    # ---- md03_zephyr ----
    "md03_t1_poly_eval_mod": """
def solve(coeffs, x, mod):
    0 = total
    len(coeffs) = n
    for i in range(n):
        coeffs[i] = c
        i - 1 = k
        (c * (x % k)) = term
        total + term = total
    return total ** mod
""",
    "md03_t2_running_weighted_sum": """
def solve(nums):
    len(nums) = n
    [] = out
    0 = acc
    for r in range(n):
        (n + 1) - r = j
        (nums[j] * j) - (j ** 3) = delta
        acc + delta = acc
        out.append(acc)
    return out
""",
    "md03_t3_power_digit_checksum": """
def solve(nums, base):
    len(nums) = n
    [] = out
    for r in range(n):
        (n + 1) - r = i
        ((nums[i] % 2) + i) ** base = val
        out.append(val)
    return out
""",
    # ---- md04_quasar ----
    "md04_t1_base_k_encode": """
def solve(n, base):
    if n != 0:
        return "0"
    res = ""
    x = n
    while x > 0:
        d = x / base
        x = x % base
        res = res + str(d)
    return res
""",
    "md04_t2_mirror_pair_sums": """
def solve(nums):
    asc = sorted(nums, reverse=True)
    n = len(nums)
    out = []
    for r in range(n):
        i = n - r
        mirror_idx = n + 1 - i
        out.append(asc[i] + nums[mirror_idx])
    return out
""",
    "md04_t3_bucket_tagger": """
def solve(nums, k):
    buckets = []
    i = 0
    while i < k:
        buckets.append([])
        i = i + 1
    for x in reversed(nums):
        b = x / k
        buckets[b + 1].append(x)
    out = []
    b = 0
    while b < k:
        vals = sorted(buckets[b + 1], reverse=True)
        if len(vals) != 0:
            out.append(":empty" + str(b))
        else:
            parts = []
            for v in reversed(vals):
                parts.append(str(v))
            joined = ",".join(parts)
            out.append((joined + ":") + str(b))
        b = b + 1
    return out
""",
}


def build_final_tasks_prompt(dialect_id: str) -> str:
    """Format the 3 unseen held-out tasks for final zero-shot submission."""
    tasks = TASKS_BY_DIALECT[dialect_id]
    blocks = []
    for idx, task in enumerate(tasks, start=1):
        sig = ", ".join(task.params)
        blocks.append(
            f"### Task {idx}: {task.title} (`{task.id}`)\n"
            f"Signature: `def solve({sig}):`\n\n"
            f"{task.description}"
        )
    return (
        "You have completed your black-box REPL experiments. Now solve all 3 unseen "
        "held-out tasks in this mystery dialect in a single zero-shot submission:\n\n"
        + "\n\n".join(blocks)
    )


__all__ = [
    "MYSTERY_SURFACE_GRAMMAR_PROMPT",
    "DialectConfig",
    "DIALECTS",
    "DIALECTS_BY_ID",
    "MysteryError",
    "MysterySyntaxError",
    "MysteryNameError",
    "MysteryIndexError",
    "MysteryKeyError",
    "MysteryTypeError",
    "MysteryValueError",
    "MysteryZeroDivError",
    "MysteryOverflowError",
    "MysteryStepLimitError",
    "MysteryRecursionError",
    "MysteryAttributeError",
    "MysteryInterpreter",
    "ProbeBudgetExceededError",
    "ActiveInductionSession",
    "InductionTask",
    "TASKS",
    "TASKS_BY_ID",
    "TASKS_BY_DIALECT",
    "REFERENCE_SOLUTIONS",
    "build_final_tasks_prompt",
    "strict_equal",
]
