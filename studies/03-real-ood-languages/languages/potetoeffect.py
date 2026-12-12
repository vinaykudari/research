"""PotetoEffect: A pure functional language with first-class multi-shot algebraic
effects and delimited continuations (deep `handle` and shallow `shallow_handle`).

Zero mutable variables, zero `while`/`for` loops, zero assignment statements.
Evaluated via an explicit, 100% pure trampolined CEK / delimited-continuation
machine so multi-shot `resume(k, v1)` followed by `resume(k, v2)` clones
suspended call stacks cleanly with zero shared mutable state and strict step
and continuation-depth budgets.

Public API:
  - tokenize(source)
  - parse(source)
  - extract_effect_features(source)
  - from_python(value)
  - to_python(value)
  - strict_equal(a, b)
  - run_function(source, func_name="solve", args=(), max_steps=150_000, max_depth=500)
  - run_function_with_stats(source, func_name="solve", args=(), max_steps=150_000, max_depth=500)
  - evaluate_tests(source, tests, func_name="solve", max_steps=150_000, max_depth=500)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


# =============================================================================
# Exceptions
# =============================================================================


class PotetoEffectError(Exception):
    """Base exception for all PotetoEffect errors."""


class PotetoEffectSyntaxError(PotetoEffectError):
    """Lexing or parsing error in PotetoEffect source."""


class PotetoEffectRuntimeError(PotetoEffectError):
    """Base runtime error during CEK evaluation."""


class PotetoEffectTypeError(PotetoEffectRuntimeError):
    """Type or arity mismatch at runtime."""


class PotetoEffectNameError(PotetoEffectRuntimeError):
    """Reference to an undefined variable or function."""


class PotetoEffectEvalError(PotetoEffectRuntimeError):
    """Arithmetic or domain error (e.g., division by zero, head of empty list)."""


class PotetoEffectMatchError(PotetoEffectRuntimeError):
    """Non-exhaustive pattern match or failed destructuring at runtime."""


class PotetoEffectUnhandledEffectError(PotetoEffectRuntimeError):
    """An effect was performed with no enclosing handler for that effect name."""


class PotetoEffectStepLimitError(PotetoEffectRuntimeError):
    """Execution exceeded the maximum allowed CEK step budget."""


class PotetoEffectDepthError(PotetoEffectRuntimeError):
    """Continuation stack depth exceeded the maximum allowed depth budget."""


# =============================================================================
# Lexer
# =============================================================================

KEYWORDS: frozenset[str] = frozenset(
    {
        "def",
        "let",
        "in",
        "if",
        "then",
        "else",
        "match",
        "fn",
        "handle",
        "shallow_handle",
        "with",
        "return",
        "perform",
        "resume",
        "true",
        "false",
        "and",
        "or",
        "not",
    }
)

_TWO_CHAR_TOKENS: dict[str, str] = {
    "=>": "ARROW",
    "::": "CONS",
    "++": "CONCAT",
    "==": "EQ",
    "!=": "NEQ",
    "<=": "LE",
    ">=": "GE",
}

_ONE_CHAR_TOKENS: dict[str, str] = {
    "(": "LPAREN",
    ")": "RPAREN",
    "[": "LBRACKET",
    "]": "RBRACKET",
    "{": "LBRACE",
    "}": "RBRACE",
    ",": "COMMA",
    ";": "SEMI",
    "|": "BAR",
    "=": "ASSIGN",
    "+": "PLUS",
    "-": "MINUS",
    "*": "STAR",
    "/": "SLASH",
    "%": "PERCENT",
    "<": "LT",
    ">": "GT",
}

_STRING_ESCAPES: dict[str, str] = {
    "n": "\n",
    "t": "\t",
    "r": "\r",
    "\\": "\\",
    '"': '"',
}


@dataclass(frozen=True, slots=True)
class Token:
    kind: str
    value: Any
    line: int
    col: int


def tokenize(source: str) -> list[Token]:
    """Lex PotetoEffect source code into a list of tokens ending with EOF."""
    tokens: list[Token] = []
    n = len(source)
    i = 0
    line = 1
    col = 1

    while i < n:
        ch = source[i]

        # Whitespace
        if ch in (" ", "\t", "\r"):
            i += 1
            col += 1
            continue
        if ch == "\n":
            i += 1
            line += 1
            col = 1
            continue

        # Line comment: -- ...
        if ch == "-" and i + 1 < n and source[i + 1] == "-":
            i += 2
            col += 2
            while i < n and source[i] != "\n":
                i += 1
                col += 1
            continue

        # Integer literal
        if ch.isdigit():
            start = i
            start_col = col
            while i < n and source[i].isdigit():
                i += 1
                col += 1
            tokens.append(Token("INT", int(source[start:i]), line, start_col))
            continue

        # String literal
        if ch == '"':
            start_line = line
            start_col = col
            i += 1
            col += 1
            buf: list[str] = []
            closed = False
            while i < n:
                c = source[i]
                if c == '"':
                    i += 1
                    col += 1
                    closed = True
                    break
                if c == "\n":
                    raise PotetoEffectSyntaxError(
                        f"Unterminated string literal at line {start_line}, col {start_col}"
                    )
                if c == "\\":
                    i += 1
                    col += 1
                    if i >= n:
                        raise PotetoEffectSyntaxError(
                            f"Unterminated escape sequence at line {line}, col {col}"
                        )
                    esc = source[i]
                    if esc not in _STRING_ESCAPES:
                        raise PotetoEffectSyntaxError(
                            f"Invalid escape '\\{esc}' at line {line}, col {col}"
                        )
                    buf.append(_STRING_ESCAPES[esc])
                    i += 1
                    col += 1
                else:
                    buf.append(c)
                    i += 1
                    col += 1
            if not closed:
                raise PotetoEffectSyntaxError(
                    f"Unterminated string literal at line {start_line}, col {start_col}"
                )
            tokens.append(Token("STR", "".join(buf), start_line, start_col))
            continue

        # Identifier or keyword
        if ch.isalpha() or ch == "_":
            start = i
            start_col = col
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
                col += 1
            word = source[start:i]
            if word in KEYWORDS:
                tokens.append(Token(word.upper(), word, line, start_col))
            else:
                tokens.append(Token("IDENT", word, line, start_col))
            continue

        # Two-character operators
        if i + 1 < n:
            two = source[i : i + 2]
            tok_kind = _TWO_CHAR_TOKENS.get(two)
            if tok_kind is not None:
                tokens.append(Token(tok_kind, two, line, col))
                i += 2
                col += 2
                continue

        # Single-character operators/delimiters
        tok_kind = _ONE_CHAR_TOKENS.get(ch)
        if tok_kind is not None:
            tokens.append(Token(tok_kind, ch, line, col))
            i += 1
            col += 1
            continue

        raise PotetoEffectSyntaxError(
            f"Unexpected character {ch!r} at line {line}, col {col}"
        )

    tokens.append(Token("EOF", None, line, col))
    return tokens


# =============================================================================
# AST
# =============================================================================


class Pattern:
    """Base AST node for patterns."""


@dataclass(frozen=True, slots=True)
class PatWild(Pattern):
    pass


@dataclass(frozen=True, slots=True)
class PatVar(Pattern):
    name: str


@dataclass(frozen=True, slots=True)
class PatUnit(Pattern):
    pass


@dataclass(frozen=True, slots=True)
class PatLit(Pattern):
    value: Any


@dataclass(frozen=True, slots=True)
class PatNil(Pattern):
    pass


@dataclass(frozen=True, slots=True)
class PatCons(Pattern):
    head: Pattern
    tail: Pattern


@dataclass(frozen=True, slots=True)
class PatTuple(Pattern):
    elems: tuple[Pattern, ...]


class Expr:
    """Base AST node for expressions."""


@dataclass(frozen=True, slots=True)
class LitExpr(Expr):
    value: Any


@dataclass(frozen=True, slots=True)
class VarExpr(Expr):
    name: str


@dataclass(frozen=True, slots=True)
class ListExpr(Expr):
    elems: tuple[Expr, ...]


@dataclass(frozen=True, slots=True)
class TupleExpr(Expr):
    elems: tuple[Expr, ...]


@dataclass(frozen=True, slots=True)
class UnaryExpr(Expr):
    op: str
    operand: Expr


@dataclass(frozen=True, slots=True)
class BinExpr(Expr):
    op: str
    left: Expr
    right: Expr


@dataclass(frozen=True, slots=True)
class LetExpr(Expr):
    pat: Pattern
    value: Expr
    body: Expr


@dataclass(frozen=True, slots=True)
class IfExpr(Expr):
    cond: Expr
    then_branch: Expr
    else_branch: Expr


@dataclass(frozen=True, slots=True)
class MatchExpr(Expr):
    scrutinee: Expr
    arms: tuple[tuple[Pattern, Expr], ...]


@dataclass(frozen=True, slots=True)
class FnExpr(Expr):
    params: tuple[Pattern, ...]
    body: Expr


@dataclass(frozen=True, slots=True)
class CallExpr(Expr):
    callee: Expr
    args: tuple[Expr, ...]


@dataclass(frozen=True, slots=True)
class PerformExpr(Expr):
    effect_name: str
    arg: Expr


@dataclass(frozen=True, slots=True)
class ResumeExpr(Expr):
    cont_expr: Expr
    val_expr: Expr


@dataclass(frozen=True, slots=True)
class HandleExpr(Expr):
    body: Expr
    return_clause: tuple[Pattern, Expr] | None
    effect_clauses: dict[str, tuple[Pattern, str, Expr]]
    is_deep: bool


@dataclass(frozen=True, slots=True)
class DefDecl:
    name: str
    params: tuple[Pattern, ...]
    body: Expr


@dataclass(frozen=True, slots=True)
class Program:
    defs: tuple[DefDecl, ...]
    by_name: dict[str, DefDecl]


# =============================================================================
# Runtime Values (100% Pure & Immutable)
# =============================================================================


@dataclass(frozen=True, slots=True)
class NilVal:
    @property
    def length(self) -> int:
        return 0

    def __repr__(self) -> str:
        return "[]"


NIL = NilVal()


@dataclass(frozen=True, slots=True)
class ConsVal:
    head: Any
    tail: NilVal | ConsVal
    length: int

    def __repr__(self) -> str:
        return repr(_list_to_py_list(self))


@dataclass(frozen=True, slots=True)
class TupleVal:
    items: tuple[Any, ...]

    def __repr__(self) -> str:
        return repr(self.items)


UNIT = TupleVal(())


@dataclass(frozen=True, slots=True)
class EnvNode:
    bindings: dict[str, Any]
    parent: EnvNode | None


@dataclass(frozen=True, slots=True)
class ClosureVal:
    params: tuple[Pattern, ...]
    body: Expr
    env: EnvNode
    name: str | None = None

    def __repr__(self) -> str:
        label = self.name or "<fn>"
        return f"<closure {label}/{len(self.params)}>"


@dataclass(frozen=True, slots=True)
class BuiltinVal:
    name: str

    def __repr__(self) -> str:
        return f"<builtin {self.name}>"


@dataclass(frozen=True, slots=True)
class ContVal:
    frames: tuple[Frame, ...]

    def __repr__(self) -> str:
        return f"<continuation depth={len(self.frames)}>"


# =============================================================================
# Parser
# =============================================================================


def _pattern_bound_vars(pat: Pattern, seen: set[str], where: str) -> None:
    """Validate that a pattern binds each variable name at most once."""
    if isinstance(pat, PatVar):
        if pat.name in seen:
            raise PotetoEffectSyntaxError(
                f"Duplicate bound variable '{pat.name}' in {where}"
            )
        seen.add(pat.name)
    elif isinstance(pat, PatCons):
        _pattern_bound_vars(pat.head, seen, where)
        _pattern_bound_vars(pat.tail, seen, where)
    elif isinstance(pat, PatTuple):
        for elem in pat.elems:
            _pattern_bound_vars(elem, seen, where)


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

    def match_tok(self, kind: str) -> Token | None:
        if self.peek().kind == kind:
            return self.advance()
        return None

    def expect(self, kind: str, msg: str | None = None) -> Token:
        tok = self.peek()
        if tok.kind != kind:
            detail = msg or f"Expected {kind}"
            raise PotetoEffectSyntaxError(
                f"{detail}, got {tok.kind} ({tok.value!r}) at line {tok.line}, col {tok.col}"
            )
        return self.advance()

    # -- Program & Top-level declarations -------------------------------------

    def parse_program(self) -> Program:
        defs: list[DefDecl] = []
        by_name: dict[str, DefDecl] = {}
        while self.peek().kind != "EOF":
            decl = self.parse_def()
            if decl.name in by_name:
                raise PotetoEffectSyntaxError(
                    f"Duplicate function definition '{decl.name}'"
                )
            defs.append(decl)
            by_name[decl.name] = decl
        return Program(tuple(defs), by_name)

    def parse_def(self) -> DefDecl:
        self.expect("DEF", "Expected 'def'")
        name_tok = self.expect("IDENT", "Expected function name after 'def'")
        params = self.parse_param_list(f"def {name_tok.value}")
        self.expect("ASSIGN", "Expected '=' after parameter list")
        body = self.parse_expr()
        self.expect("SEMI", "Expected ';' at end of function definition")
        return DefDecl(name_tok.value, params, body)

    def parse_param_list(self, where: str) -> tuple[Pattern, ...]:
        self.expect("LPAREN", f"Expected '(' in {where}")
        params: list[Pattern] = []
        seen: set[str] = set()
        if self.peek().kind != "RPAREN":
            while True:
                p = self.parse_param_pattern()
                _pattern_bound_vars(p, seen, where)
                params.append(p)
                if not self.match_tok("COMMA"):
                    break
                if self.peek().kind == "RPAREN":
                    break
        self.expect("RPAREN", f"Expected ')' in {where}")
        return tuple(params)

    def parse_param_pattern(self) -> Pattern:
        tok = self.peek()
        if tok.kind == "IDENT":
            self.advance()
            return PatWild() if tok.value == "_" else PatVar(tok.value)
        if tok.kind == "LPAREN":
            self.advance()
            if self.match_tok("RPAREN"):
                return PatUnit()
            first = self.parse_param_pattern()
            if self.match_tok("COMMA"):
                elems = [first]
                if self.peek().kind != "RPAREN":
                    while True:
                        elems.append(self.parse_param_pattern())
                        if not self.match_tok("COMMA"):
                            break
                        if self.peek().kind == "RPAREN":
                            break
                self.expect("RPAREN", "Expected ')' in tuple parameter pattern")
                return PatTuple(tuple(elems))
            self.expect("RPAREN", "Expected ')' in parenthesized parameter pattern")
            return first
        raise PotetoEffectSyntaxError(
            f"Expected parameter pattern, got {tok.kind} ({tok.value!r}) "
            f"at line {tok.line}, col {tok.col}"
        )

    # -- Patterns -------------------------------------------------------------

    def parse_pattern(self) -> Pattern:
        head = self.parse_atomic_pattern()
        if self.match_tok("CONS"):
            tail = self.parse_pattern()
            return PatCons(head, tail)
        return head

    def parse_atomic_pattern(self) -> Pattern:
        tok = self.peek()
        if tok.kind == "IDENT":
            self.advance()
            return PatWild() if tok.value == "_" else PatVar(tok.value)
        if tok.kind == "INT":
            self.advance()
            return PatLit(tok.value)
        if tok.kind == "MINUS":
            self.advance()
            num = self.expect("INT", "Expected integer after '-' in pattern")
            return PatLit(-num.value)
        if tok.kind == "TRUE":
            self.advance()
            return PatLit(True)
        if tok.kind == "FALSE":
            self.advance()
            return PatLit(False)
        if tok.kind == "STR":
            self.advance()
            return PatLit(tok.value)
        if tok.kind == "LBRACKET":
            self.advance()
            if self.match_tok("RBRACKET"):
                return PatNil()
            elems: list[Pattern] = []
            while True:
                elems.append(self.parse_pattern())
                if not self.match_tok("COMMA"):
                    break
                if self.peek().kind == "RBRACKET":
                    break
            self.expect("RBRACKET", "Expected ']' in list pattern")
            pat: Pattern = PatNil()
            for elem in reversed(elems):
                pat = PatCons(elem, pat)
            return pat
        if tok.kind == "LPAREN":
            self.advance()
            if self.match_tok("RPAREN"):
                return PatUnit()
            first = self.parse_pattern()
            if self.match_tok("COMMA"):
                elems = [first]
                if self.peek().kind != "RPAREN":
                    while True:
                        elems.append(self.parse_pattern())
                        if not self.match_tok("COMMA"):
                            break
                        if self.peek().kind == "RPAREN":
                            break
                self.expect("RPAREN", "Expected ')' in tuple pattern")
                return PatTuple(tuple(elems))
            self.expect("RPAREN", "Expected ')' in parenthesized pattern")
            return first
        raise PotetoEffectSyntaxError(
            f"Expected pattern, got {tok.kind} ({tok.value!r}) at line {tok.line}, col {tok.col}"
        )

    # -- Expressions ----------------------------------------------------------

    def parse_expr(self) -> Expr:
        tok = self.peek()
        if tok.kind == "LET":
            return self.parse_let()
        if tok.kind == "IF":
            return self.parse_if()
        if tok.kind == "FN":
            return self.parse_fn()
        return self.parse_or()

    def parse_let(self) -> Expr:
        self.expect("LET")
        pat = self.parse_pattern()
        _pattern_bound_vars(pat, set(), "let binding")
        self.expect("ASSIGN", "Expected '=' in let binding")
        val_expr = self.parse_expr()
        self.expect("IN", "Expected 'in' in let expression")
        body_expr = self.parse_expr()
        return LetExpr(pat, val_expr, body_expr)

    def parse_if(self) -> Expr:
        self.expect("IF")
        cond = self.parse_expr()
        self.expect("THEN", "Expected 'then' in if expression")
        then_branch = self.parse_expr()
        self.expect("ELSE", "Expected 'else' in if expression")
        else_branch = self.parse_expr()
        return IfExpr(cond, then_branch, else_branch)

    def parse_fn(self) -> Expr:
        self.expect("FN")
        params = self.parse_param_list("fn closure")
        self.expect("ARROW", "Expected '=>' after fn parameters")
        body = self.parse_expr()
        return FnExpr(params, body)

    def parse_match(self) -> Expr:
        self.expect("MATCH")
        scrutinee = self.parse_expr()
        self.expect("LBRACE", "Expected '{' in match expression")
        arms: list[tuple[Pattern, Expr]] = []
        self.match_tok("BAR")  # allow optional leading '|'
        if self.peek().kind == "RBRACE":
            tok = self.peek()
            raise PotetoEffectSyntaxError(
                f"Empty match expression at line {tok.line}, col {tok.col}"
            )
        while True:
            pat = self.parse_pattern()
            _pattern_bound_vars(pat, set(), "match arm")
            self.expect("ARROW", "Expected '=>' in match arm")
            arm_expr = self.parse_expr()
            arms.append((pat, arm_expr))
            if not self.match_tok("BAR"):
                break
        self.expect("RBRACE", "Expected '}' to close match expression")
        return MatchExpr(scrutinee, tuple(arms))

    def parse_handle(self, is_deep: bool) -> Expr:
        self.advance()  # consume HANDLE or SHALLOW_HANDLE
        body = self.parse_expr()
        self.expect("WITH", "Expected 'with' in handler expression")
        self.expect("LBRACE", "Expected '{' after 'with'")

        return_clause: tuple[Pattern, Expr] | None = None
        effect_clauses: dict[str, tuple[Pattern, str, Expr]] = {}

        self.match_tok("BAR")  # allow optional leading '|'
        if self.peek().kind != "RBRACE":
            while True:
                tok = self.peek()
                if tok.kind == "RETURN":
                    if return_clause is not None:
                        raise PotetoEffectSyntaxError(
                            f"Duplicate 'return' clause at line {tok.line}, col {tok.col}"
                        )
                    self.advance()
                    ret_pat = self.parse_pattern()
                    _pattern_bound_vars(ret_pat, set(), "return clause")
                    self.expect("ARROW", "Expected '=>' in return clause")
                    ret_expr = self.parse_expr()
                    return_clause = (ret_pat, ret_expr)
                elif tok.kind == "IDENT":
                    eff_tok = self.advance()
                    eff_name = eff_tok.value
                    if eff_name in effect_clauses:
                        raise PotetoEffectSyntaxError(
                            f"Duplicate handler clause for effect '{eff_name}' "
                            f"at line {eff_tok.line}, col {eff_tok.col}"
                        )
                    self.expect("LPAREN", f"Expected '(' after effect '{eff_name}'")
                    arg_pat = self.parse_pattern()
                    seen: set[str] = set()
                    _pattern_bound_vars(arg_pat, seen, f"effect clause '{eff_name}'")
                    self.expect(
                        "COMMA",
                        f"Expected ',' between arg and continuation in effect clause '{eff_name}'",
                    )
                    k_tok = self.expect(
                        "IDENT",
                        f"Expected continuation identifier in effect clause '{eff_name}'",
                    )
                    k_name = k_tok.value
                    if k_name != "_" and k_name in seen:
                        raise PotetoEffectSyntaxError(
                            f"Duplicate bound variable '{k_name}' in effect clause '{eff_name}'"
                        )
                    self.expect("RPAREN", f"Expected ')' in effect clause '{eff_name}'")
                    self.expect("ARROW", f"Expected '=>' in effect clause '{eff_name}'")
                    clause_expr = self.parse_expr()
                    effect_clauses[eff_name] = (arg_pat, k_name, clause_expr)
                else:
                    raise PotetoEffectSyntaxError(
                        f"Expected 'return' or effect name in handler block, "
                        f"got {tok.kind} ({tok.value!r}) at line {tok.line}, col {tok.col}"
                    )
                if not self.match_tok("BAR"):
                    break

        self.expect("RBRACE", "Expected '}' to close handler block")
        return HandleExpr(body, return_clause, effect_clauses, is_deep)

    # -- Operator precedence climbing -----------------------------------------

    def parse_or(self) -> Expr:
        left = self.parse_and()
        while self.match_tok("OR"):
            right = self.parse_and()
            left = BinExpr("or", left, right)
        return left

    def parse_and(self) -> Expr:
        left = self.parse_not()
        while self.match_tok("AND"):
            right = self.parse_not()
            left = BinExpr("and", left, right)
        return left

    def parse_not(self) -> Expr:
        if self.match_tok("NOT"):
            return UnaryExpr("not", self.parse_not())
        return self.parse_cmp()

    def parse_cmp(self) -> Expr:
        left = self.parse_list_op()
        tok = self.peek()
        if tok.kind in ("EQ", "NEQ", "LT", "LE", "GT", "GE"):
            self.advance()
            right = self.parse_list_op()
            return BinExpr(tok.value, left, right)
        return left

    def parse_list_op(self) -> Expr:
        # :: and ++ are right-associative at the same precedence level
        left = self.parse_add()
        tok = self.peek()
        if tok.kind in ("CONS", "CONCAT"):
            self.advance()
            right = self.parse_list_op()
            return BinExpr(tok.value, left, right)
        return left

    def parse_add(self) -> Expr:
        left = self.parse_mul()
        while self.peek().kind in ("PLUS", "MINUS"):
            op = self.advance().value
            right = self.parse_mul()
            left = BinExpr(op, left, right)
        return left

    def parse_mul(self) -> Expr:
        left = self.parse_unary()
        while self.peek().kind in ("STAR", "SLASH", "PERCENT"):
            op = self.advance().value
            right = self.parse_unary()
            left = BinExpr(op, left, right)
        return left

    def parse_unary(self) -> Expr:
        tok = self.peek()
        if tok.kind == "MINUS":
            self.advance()
            return UnaryExpr("-", self.parse_unary())
        # Allow prefix expressions cleanly on the RHS of operators, e.g. `1 + if b then 2 else 3`
        if tok.kind == "LET":
            return self.parse_let()
        if tok.kind == "IF":
            return self.parse_if()
        if tok.kind == "FN":
            return self.parse_fn()
        return self.parse_postfix()

    def parse_postfix(self) -> Expr:
        expr = self.parse_primary()
        while self.peek().kind == "LPAREN":
            self.advance()
            args: list[Expr] = []
            if self.peek().kind != "RPAREN":
                while True:
                    args.append(self.parse_expr())
                    if not self.match_tok("COMMA"):
                        break
                    if self.peek().kind == "RPAREN":
                        break
            self.expect("RPAREN", "Expected ')' in function call")
            expr = CallExpr(expr, tuple(args))
        return expr

    def parse_primary(self) -> Expr:
        tok = self.peek()

        if tok.kind == "INT":
            self.advance()
            return LitExpr(tok.value)
        if tok.kind == "TRUE":
            self.advance()
            return LitExpr(True)
        if tok.kind == "FALSE":
            self.advance()
            return LitExpr(False)
        if tok.kind == "STR":
            self.advance()
            return LitExpr(tok.value)
        if tok.kind == "IDENT":
            self.advance()
            return VarExpr(tok.value)
        if tok.kind == "MATCH":
            return self.parse_match()
        if tok.kind == "HANDLE":
            return self.parse_handle(is_deep=True)
        if tok.kind == "SHALLOW_HANDLE":
            return self.parse_handle(is_deep=False)
        if tok.kind == "PERFORM":
            self.advance()
            eff_tok = self.expect("IDENT", "Expected effect name after 'perform'")
            self.expect("LPAREN", f"Expected '(' after effect '{eff_tok.value}'")
            if self.match_tok("RPAREN"):
                arg_expr: Expr = LitExpr(UNIT)
            else:
                arg_expr = self.parse_expr()
                self.expect("RPAREN", f"Expected ')' after argument to '{eff_tok.value}'")
            return PerformExpr(eff_tok.value, arg_expr)
        if tok.kind == "RESUME":
            self.advance()
            self.expect("LPAREN", "Expected '(' after 'resume'")
            k_expr = self.parse_expr()
            self.expect("COMMA", "Expected ',' between continuation and value in 'resume'")
            val_expr = self.parse_expr()
            self.expect("RPAREN", "Expected ')' at end of 'resume'")
            return ResumeExpr(k_expr, val_expr)
        if tok.kind == "LBRACKET":
            self.advance()
            elems: list[Expr] = []
            if self.peek().kind != "RBRACKET":
                while True:
                    elems.append(self.parse_expr())
                    if not self.match_tok("COMMA"):
                        break
                    if self.peek().kind == "RBRACKET":
                        break
            self.expect("RBRACKET", "Expected ']' to close list literal")
            if not elems:
                return LitExpr(NIL)
            return ListExpr(tuple(elems))
        if tok.kind == "LPAREN":
            self.advance()
            if self.match_tok("RPAREN"):
                return LitExpr(UNIT)
            first = self.parse_expr()
            if self.match_tok("COMMA"):
                tup_elems = [first]
                if self.peek().kind != "RPAREN":
                    while True:
                        tup_elems.append(self.parse_expr())
                        if not self.match_tok("COMMA"):
                            break
                        if self.peek().kind == "RPAREN":
                            break
                self.expect("RPAREN", "Expected ')' to close tuple literal")
                return TupleExpr(tuple(tup_elems))
            self.expect("RPAREN", "Expected ')' after parenthesized expression")
            return first

        raise PotetoEffectSyntaxError(
            f"Unexpected token {tok.kind} ({tok.value!r}) at line {tok.line}, col {tok.col}"
        )


def parse(source: str) -> Program:
    """Parse PotetoEffect source into an immutable Program AST."""
    tokens = tokenize(source)
    return _Parser(tokens).parse_program()


def extract_effect_features(source: str) -> dict[str, Any]:
    """Inspect a PotetoEffect program's AST for algebraic effect constructs."""
    program = parse(source)
    performed: set[str] = set()
    handled_deep: set[str] = set()
    handled_shallow: set[str] = set()
    perform_count = 0
    handle_count = 0
    shallow_handle_count = 0
    resume_count = 0

    stack: list[Expr] = [d.body for d in program.defs]
    while stack:
        node = stack.pop()
        if isinstance(node, PerformExpr):
            perform_count += 1
            performed.add(node.effect_name)
            stack.append(node.arg)
        elif isinstance(node, ResumeExpr):
            resume_count += 1
            stack.append(node.cont_expr)
            stack.append(node.val_expr)
        elif isinstance(node, HandleExpr):
            if node.is_deep:
                handle_count += 1
                handled_deep.update(node.effect_clauses.keys())
            else:
                shallow_handle_count += 1
                handled_shallow.update(node.effect_clauses.keys())
            stack.append(node.body)
            if node.return_clause is not None:
                stack.append(node.return_clause[1])
            for _pat, _k, clause_body in node.effect_clauses.values():
                stack.append(clause_body)
        elif isinstance(node, (ListExpr, TupleExpr)):
            stack.extend(node.elems)
        elif isinstance(node, UnaryExpr):
            stack.append(node.operand)
        elif isinstance(node, BinExpr):
            stack.append(node.left)
            stack.append(node.right)
        elif isinstance(node, LetExpr):
            stack.append(node.value)
            stack.append(node.body)
        elif isinstance(node, IfExpr):
            stack.append(node.cond)
            stack.append(node.then_branch)
            stack.append(node.else_branch)
        elif isinstance(node, MatchExpr):
            stack.append(node.scrutinee)
            for _p, arm_body in node.arms:
                stack.append(arm_body)
        elif isinstance(node, FnExpr):
            stack.append(node.body)
        elif isinstance(node, CallExpr):
            stack.append(node.callee)
            stack.extend(node.args)

    return {
        "perform_count": perform_count,
        "handle_count": handle_count,
        "shallow_handle_count": shallow_handle_count,
        "resume_count": resume_count,
        "performed_effects": sorted(performed),
        "handled_deep_effects": sorted(handled_deep),
        "handled_shallow_effects": sorted(handled_shallow),
    }


# =============================================================================
# Runtime Value Helpers & Python Conversion
# =============================================================================


def _is_int(v: Any) -> bool:
    return type(v) is int


def _is_bool(v: Any) -> bool:
    return type(v) is bool


def _is_list(v: Any) -> bool:
    return v is NIL or isinstance(v, ConsVal)


def _py_seq_to_list(items: Sequence[Any]) -> NilVal | ConsVal:
    acc: NilVal | ConsVal = NIL
    for item in reversed(items):
        acc = ConsVal(item, acc, acc.length + 1)
    return acc


def _list_to_py_list(xs: NilVal | ConsVal) -> list[Any]:
    out: list[Any] = []
    cur = xs
    while isinstance(cur, ConsVal):
        out.append(cur.head)
        cur = cur.tail
    return out


def _concat_lists(a: NilVal | ConsVal, b: NilVal | ConsVal) -> NilVal | ConsVal:
    if a is NIL:
        return b
    if b is NIL:
        return a
    items = _list_to_py_list(a)
    acc: NilVal | ConsVal = b
    for item in reversed(items):
        acc = ConsVal(item, acc, acc.length + 1)
    return acc


def _rev_list(xs: NilVal | ConsVal) -> NilVal | ConsVal:
    acc: NilVal | ConsVal = NIL
    cur = xs
    while isinstance(cur, ConsVal):
        acc = ConsVal(cur.head, acc, acc.length + 1)
        cur = cur.tail
    return acc


def _values_equal(a: Any, b: Any) -> bool:
    """Iterative structural equality with strict bool/int & list/tuple separation."""
    work: list[tuple[Any, Any]] = [(a, b)]
    while work:
        x, y = work.pop()
        if x is y:
            continue
        if type(x) is bool or type(y) is bool:
            if not (type(x) is bool and type(y) is bool and x == y):
                return False
            continue
        if type(x) is int or type(y) is int:
            if not (type(x) is int and type(y) is int and x == y):
                return False
            continue
        if type(x) is str or type(y) is str:
            if not (type(x) is str and type(y) is str and x == y):
                return False
            continue
        if _is_list(x) or _is_list(y):
            if not (_is_list(x) and _is_list(y)):
                return False
            if x.length != y.length:
                return False
            cx, cy = x, y
            while isinstance(cx, ConsVal) and isinstance(cy, ConsVal):
                work.append((cx.head, cy.head))
                cx = cx.tail
                cy = cy.tail
            continue
        if isinstance(x, TupleVal) or isinstance(y, TupleVal):
            if not (isinstance(x, TupleVal) and isinstance(y, TupleVal)):
                return False
            if len(x.items) != len(y.items):
                return False
            for xi, yi in zip(x.items, y.items):
                work.append((xi, yi))
            continue
        return False
    return True


def from_python(value: Any) -> Any:
    """Convert a Python value (`int`, `bool`, `str`, `list`, `tuple`) to PotetoEffect."""
    if type(value) is bool or type(value) is int or type(value) is str:
        return value
    if isinstance(value, list):
        return _py_seq_to_list([from_python(x) for x in value])
    if isinstance(value, tuple):
        if not value:
            return UNIT
        return TupleVal(tuple(from_python(x) for x in value))
    if value is NIL or isinstance(value, (ConsVal, TupleVal, ClosureVal, BuiltinVal, ContVal)):
        return value
    raise PotetoEffectTypeError(
        f"Unsupported input value of type {type(value).__name__}: {value!r}"
    )


def to_python(value: Any) -> Any:
    """Convert a PotetoEffect runtime value back to a pure Python value."""
    if type(value) is bool or type(value) is int or type(value) is str:
        return value
    if _is_list(value):
        return [to_python(x) for x in _list_to_py_list(value)]
    if isinstance(value, TupleVal):
        return tuple(to_python(x) for x in value.items)
    return value


def strict_equal(a: Any, b: Any) -> bool:
    """Strict Python equality (bool != int, list != tuple, recursive containers)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        if len(a) != len(b):
            return False
        for k, v in a.items():
            if k not in b or not strict_equal(v, b[k]):
                return False
        return True
    return bool(a == b)


# =============================================================================
# Pattern Matching & Builtins
# =============================================================================


def _match_pattern(pat: Pattern, val: Any, bindings: dict[str, Any]) -> bool:
    """Iterative pattern matcher populating `bindings` on success."""
    work: list[tuple[Pattern, Any]] = [(pat, val)]
    while work:
        p, v = work.pop()
        if isinstance(p, PatWild):
            continue
        if isinstance(p, PatVar):
            bindings[p.name] = v
            continue
        if isinstance(p, PatUnit):
            if not (isinstance(v, TupleVal) and len(v.items) == 0):
                return False
            continue
        if isinstance(p, PatLit):
            if not _values_equal(v, p.value):
                return False
            continue
        if isinstance(p, PatNil):
            if v is not NIL:
                return False
            continue
        if isinstance(p, PatCons):
            if not isinstance(v, ConsVal):
                return False
            work.append((p.tail, v.tail))
            work.append((p.head, v.head))
            continue
        if isinstance(p, PatTuple):
            if not (isinstance(v, TupleVal) and len(v.items) == len(p.elems)):
                return False
            for sub_p, sub_v in zip(reversed(p.elems), reversed(v.items)):
                work.append((sub_p, sub_v))
            continue
        return False
    return True


def _env_lookup(env: EnvNode | None, name: str) -> Any:
    cur = env
    while cur is not None:
        if name in cur.bindings:
            return cur.bindings[name]
        cur = cur.parent
    raise PotetoEffectNameError(f"Undefined identifier '{name}'")


def _apply_builtin(name: str, args: tuple[Any, ...]) -> Any:
    if name == "len":
        if len(args) != 1:
            raise PotetoEffectTypeError(f"len() expects 1 argument, got {len(args)}")
        v = args[0]
        if _is_list(v):
            return v.length
        if isinstance(v, TupleVal):
            return len(v.items)
        if type(v) is str:
            return len(v)
        raise PotetoEffectTypeError(f"len() expects list, tuple, or str")

    if name == "head":
        if len(args) != 1:
            raise PotetoEffectTypeError(f"head() expects 1 argument, got {len(args)}")
        v = args[0]
        if v is NIL:
            raise PotetoEffectEvalError("head() called on empty list")
        if not isinstance(v, ConsVal):
            raise PotetoEffectTypeError("head() expects a list")
        return v.head

    if name == "tail":
        if len(args) != 1:
            raise PotetoEffectTypeError(f"tail() expects 1 argument, got {len(args)}")
        v = args[0]
        if v is NIL:
            raise PotetoEffectEvalError("tail() called on empty list")
        if not isinstance(v, ConsVal):
            raise PotetoEffectTypeError("tail() expects a list")
        return v.tail

    if name == "rev":
        if len(args) != 1:
            raise PotetoEffectTypeError(f"rev() expects 1 argument, got {len(args)}")
        v = args[0]
        if _is_list(v):
            return _rev_list(v)
        if type(v) is str:
            return v[::-1]
        raise PotetoEffectTypeError("rev() expects a list or str")

    if name == "fst":
        if len(args) != 1:
            raise PotetoEffectTypeError(f"fst() expects 1 argument, got {len(args)}")
        v = args[0]
        if not (isinstance(v, TupleVal) and len(v.items) == 2):
            raise PotetoEffectTypeError("fst() expects a 2-tuple")
        return v.items[0]

    if name == "snd":
        if len(args) != 1:
            raise PotetoEffectTypeError(f"snd() expects 1 argument, got {len(args)}")
        v = args[0]
        if not (isinstance(v, TupleVal) and len(v.items) == 2):
            raise PotetoEffectTypeError("snd() expects a 2-tuple")
        return v.items[1]

    if name == "abs":
        if len(args) != 1:
            raise PotetoEffectTypeError(f"abs() expects 1 argument, got {len(args)}")
        v = args[0]
        if not _is_int(v):
            raise PotetoEffectTypeError("abs() expects an int")
        return abs(v)

    if name == "min":
        if len(args) != 2:
            raise PotetoEffectTypeError(f"min() expects 2 arguments, got {len(args)}")
        a, b = args
        if not (_is_int(a) and _is_int(b)):
            raise PotetoEffectTypeError("min() expects two ints")
        return a if a <= b else b

    if name == "max":
        if len(args) != 2:
            raise PotetoEffectTypeError(f"max() expects 2 arguments, got {len(args)}")
        a, b = args
        if not (_is_int(a) and _is_int(b)):
            raise PotetoEffectTypeError("max() expects two ints")
        return a if a >= b else b

    if name == "is_list":
        if len(args) != 1:
            raise PotetoEffectTypeError(f"is_list() expects 1 argument, got {len(args)}")
        return _is_list(args[0])

    raise PotetoEffectNameError(f"Unknown builtin '{name}'")


BUILTIN_NAMES: tuple[str, ...] = (
    "len",
    "head",
    "tail",
    "rev",
    "fst",
    "snd",
    "abs",
    "min",
    "max",
    "is_list",
)


def _apply_binop(op: str, left: Any, right: Any) -> Any:
    if op == "+":
        if _is_int(left) and _is_int(right):
            return left + right
        if type(left) is str and type(right) is str:
            return left + right
        raise PotetoEffectTypeError("Operator '+' expects two ints or two strs")
    if op == "-":
        if _is_int(left) and _is_int(right):
            return left - right
        raise PotetoEffectTypeError("Operator '-' expects two ints")
    if op == "*":
        if _is_int(left) and _is_int(right):
            return left * right
        raise PotetoEffectTypeError("Operator '*' expects two ints")
    if op == "/":
        if _is_int(left) and _is_int(right):
            if right == 0:
                raise PotetoEffectEvalError("Division by zero")
            return left // right
        raise PotetoEffectTypeError("Operator '/' expects two ints")
    if op == "%":
        if _is_int(left) and _is_int(right):
            if right == 0:
                raise PotetoEffectEvalError("Modulo by zero")
            return left % right
        raise PotetoEffectTypeError("Operator '%' expects two ints")
    if op == "::":
        if not _is_list(right):
            raise PotetoEffectTypeError("Right operand of '::' must be a list")
        return ConsVal(left, right, right.length + 1)
    if op == "++":
        if _is_list(left) and _is_list(right):
            return _concat_lists(left, right)
        if type(left) is str and type(right) is str:
            return left + right
        raise PotetoEffectTypeError("Operator '++' expects two lists (or two strs)")
    if op == "==":
        return _values_equal(left, right)
    if op == "!=":
        return not _values_equal(left, right)
    if op in ("<", "<=", ">", ">="):
        if (_is_int(left) and _is_int(right)) or (type(left) is str and type(right) is str):
            if op == "<":
                return left < right
            if op == "<=":
                return left <= right
            if op == ">":
                return left > right
            return left >= right
        raise PotetoEffectTypeError(f"Operator '{op}' expects two ints or two strs")
    raise PotetoEffectEvalError(f"Unknown binary operator '{op}'")


# =============================================================================
# Trampolined CEK Machine with First-Class Delimited Continuations
# =============================================================================


class Frame:
    """Base continuation frame (immutable)."""


@dataclass(frozen=True, slots=True)
class UnaryFrame(Frame):
    op: str


@dataclass(frozen=True, slots=True)
class BinLeftFrame(Frame):
    op: str
    right: Expr
    env: EnvNode


@dataclass(frozen=True, slots=True)
class BinRightFrame(Frame):
    op: str
    left_val: Any


@dataclass(frozen=True, slots=True)
class BoolCheckFrame(Frame):
    op: str


@dataclass(frozen=True, slots=True)
class ListElemFrame(Frame):
    evaluated: tuple[Any, ...]
    remaining: tuple[Expr, ...]
    env: EnvNode


@dataclass(frozen=True, slots=True)
class TupleElemFrame(Frame):
    evaluated: tuple[Any, ...]
    remaining: tuple[Expr, ...]
    env: EnvNode


@dataclass(frozen=True, slots=True)
class LetFrame(Frame):
    pat: Pattern
    body: Expr
    env: EnvNode


@dataclass(frozen=True, slots=True)
class IfFrame(Frame):
    then_branch: Expr
    else_branch: Expr
    env: EnvNode


@dataclass(frozen=True, slots=True)
class MatchFrame(Frame):
    arms: tuple[tuple[Pattern, Expr], ...]
    env: EnvNode


@dataclass(frozen=True, slots=True)
class CallFnFrame(Frame):
    args: tuple[Expr, ...]
    env: EnvNode


@dataclass(frozen=True, slots=True)
class CallArgFrame(Frame):
    callee: Any
    evaluated: tuple[Any, ...]
    remaining: tuple[Expr, ...]
    env: EnvNode


@dataclass(frozen=True, slots=True)
class PerformFrame(Frame):
    effect_name: str


@dataclass(frozen=True, slots=True)
class ResumeKFrame(Frame):
    val_expr: Expr
    env: EnvNode


@dataclass(frozen=True, slots=True)
class ResumeValFrame(Frame):
    cont_val: ContVal


@dataclass(frozen=True, slots=True)
class HandlerFrame(Frame):
    return_clause: tuple[Pattern, Expr] | None
    effect_clauses: dict[str, tuple[Pattern, str, Expr]]
    env: EnvNode
    is_deep: bool


@dataclass(frozen=True, slots=True)
class ContNode:
    frame: Frame
    next: ContNode | None
    depth: int


def _push_frame(frame: Frame, k: ContNode | None, max_depth: int) -> ContNode:
    new_depth = (k.depth if k is not None else 0) + 1
    if new_depth > max_depth:
        raise PotetoEffectDepthError(
            f"Continuation stack depth exceeded limit of {max_depth}"
        )
    return ContNode(frame, k, new_depth)


def _build_global_env(program: Program) -> EnvNode:
    """Create the shared immutable global environment for all mutually recursive defs."""
    global_bindings: dict[str, Any] = {}
    global_env = EnvNode(global_bindings, None)
    for bname in BUILTIN_NAMES:
        global_bindings[bname] = BuiltinVal(bname)
    for decl in program.defs:
        global_bindings[decl.name] = ClosureVal(
            params=decl.params,
            body=decl.body,
            env=global_env,
            name=decl.name,
        )
    return global_env


def _run_parsed_with_stats(
    program: Program,
    func_name: str = "solve",
    args: Sequence[Any] = (),
    max_steps: int = 150_000,
    max_depth: int = 500,
) -> tuple[Any, int]:
    """Execute `func_name(*args)` on a parsed Program using the trampolined CEK machine."""
    if func_name not in program.by_name:
        raise PotetoEffectNameError(f"Function '{func_name}' is not defined")

    global_env = _build_global_env(program)
    entry_closure: ClosureVal = global_env.bindings[func_name]
    arg_vals = tuple(from_python(a) for a in args)

    if len(arg_vals) != len(entry_closure.params):
        raise PotetoEffectTypeError(
            f"Function '{func_name}' expects {len(entry_closure.params)} argument(s), "
            f"got {len(arg_vals)}"
        )

    init_bindings: dict[str, Any] = {}
    for pat, aval in zip(entry_closure.params, arg_vals):
        if not _match_pattern(pat, aval, init_bindings):
            raise PotetoEffectMatchError(
                f"Argument {aval!r} did not match parameter pattern of '{func_name}'"
            )

    mode_eval = True
    expr: Expr = entry_closure.body
    env: EnvNode = EnvNode(init_bindings, global_env) if init_bindings else global_env
    val: Any = None
    k: ContNode | None = None
    steps = 0

    while True:
        steps += 1
        if steps > max_steps:
            raise PotetoEffectStepLimitError(
                f"Execution exceeded step limit of {max_steps}"
            )

        if mode_eval:
            # --- EVAL MODE ---
            if isinstance(expr, LitExpr):
                val = expr.value
                mode_eval = False
            elif isinstance(expr, VarExpr):
                val = _env_lookup(env, expr.name)
                mode_eval = False
            elif isinstance(expr, FnExpr):
                val = ClosureVal(expr.params, expr.body, env)
                mode_eval = False
            elif isinstance(expr, UnaryExpr):
                k = _push_frame(UnaryFrame(expr.op), k, max_depth)
                expr = expr.operand
            elif isinstance(expr, BinExpr):
                k = _push_frame(BinLeftFrame(expr.op, expr.right, env), k, max_depth)
                expr = expr.left
            elif isinstance(expr, ListExpr):
                if not expr.elems:
                    val = NIL
                    mode_eval = False
                else:
                    k = _push_frame(ListElemFrame((), expr.elems[1:], env), k, max_depth)
                    expr = expr.elems[0]
            elif isinstance(expr, TupleExpr):
                if not expr.elems:
                    val = UNIT
                    mode_eval = False
                else:
                    k = _push_frame(TupleElemFrame((), expr.elems[1:], env), k, max_depth)
                    expr = expr.elems[0]
            elif isinstance(expr, LetExpr):
                k = _push_frame(LetFrame(expr.pat, expr.body, env), k, max_depth)
                expr = expr.value
            elif isinstance(expr, IfExpr):
                k = _push_frame(IfFrame(expr.then_branch, expr.else_branch, env), k, max_depth)
                expr = expr.cond
            elif isinstance(expr, MatchExpr):
                k = _push_frame(MatchFrame(expr.arms, env), k, max_depth)
                expr = expr.scrutinee
            elif isinstance(expr, CallExpr):
                k = _push_frame(CallFnFrame(expr.args, env), k, max_depth)
                expr = expr.callee
            elif isinstance(expr, PerformExpr):
                k = _push_frame(PerformFrame(expr.effect_name), k, max_depth)
                expr = expr.arg
            elif isinstance(expr, ResumeExpr):
                k = _push_frame(ResumeKFrame(expr.val_expr, env), k, max_depth)
                expr = expr.cont_expr
            elif isinstance(expr, HandleExpr):
                k = _push_frame(
                    HandlerFrame(
                        expr.return_clause,
                        expr.effect_clauses,
                        env,
                        expr.is_deep,
                    ),
                    k,
                    max_depth,
                )
                expr = expr.body
            else:
                raise PotetoEffectEvalError(f"Unsupported AST node: {type(expr).__name__}")
        else:
            # --- APPLY CONTINUATION MODE ---
            if k is None:
                return to_python(val), steps

            frame = k.frame
            k = k.next

            if isinstance(frame, UnaryFrame):
                if frame.op == "-":
                    if not _is_int(val):
                        raise PotetoEffectTypeError("Unary '-' expects an int")
                    val = -val
                elif frame.op == "not":
                    if not _is_bool(val):
                        raise PotetoEffectTypeError("Unary 'not' expects a bool")
                    val = not val
                else:
                    raise PotetoEffectEvalError(f"Unknown unary op '{frame.op}'")
            elif isinstance(frame, BinLeftFrame):
                if frame.op == "and":
                    if not _is_bool(val):
                        raise PotetoEffectTypeError("Operator 'and' expects bool operands")
                    if not val:
                        val = False
                    else:
                        k = _push_frame(BoolCheckFrame("and"), k, max_depth)
                        expr = frame.right
                        env = frame.env
                        mode_eval = True
                elif frame.op == "or":
                    if not _is_bool(val):
                        raise PotetoEffectTypeError("Operator 'or' expects bool operands")
                    if val:
                        val = True
                    else:
                        k = _push_frame(BoolCheckFrame("or"), k, max_depth)
                        expr = frame.right
                        env = frame.env
                        mode_eval = True
                else:
                    k = _push_frame(BinRightFrame(frame.op, val), k, max_depth)
                    expr = frame.right
                    env = frame.env
                    mode_eval = True
            elif isinstance(frame, BinRightFrame):
                val = _apply_binop(frame.op, frame.left_val, val)
            elif isinstance(frame, BoolCheckFrame):
                if not _is_bool(val):
                    raise PotetoEffectTypeError(
                        f"Operator '{frame.op}' expects bool operands"
                    )
            elif isinstance(frame, ListElemFrame):
                next_eval = frame.evaluated + (val,)
                if frame.remaining:
                    k = _push_frame(
                        ListElemFrame(next_eval, frame.remaining[1:], frame.env),
                        k,
                        max_depth,
                    )
                    expr = frame.remaining[0]
                    env = frame.env
                    mode_eval = True
                else:
                    val = _py_seq_to_list(next_eval)
            elif isinstance(frame, TupleElemFrame):
                next_eval = frame.evaluated + (val,)
                if frame.remaining:
                    k = _push_frame(
                        TupleElemFrame(next_eval, frame.remaining[1:], frame.env),
                        k,
                        max_depth,
                    )
                    expr = frame.remaining[0]
                    env = frame.env
                    mode_eval = True
                else:
                    val = TupleVal(next_eval)
            elif isinstance(frame, LetFrame):
                bindings: dict[str, Any] = {}
                if not _match_pattern(frame.pat, val, bindings):
                    raise PotetoEffectMatchError(
                        f"Let-binding pattern match failed for value {val!r}"
                    )
                env = EnvNode(bindings, frame.env) if bindings else frame.env
                expr = frame.body
                mode_eval = True
            elif isinstance(frame, IfFrame):
                if not _is_bool(val):
                    raise PotetoEffectTypeError(
                        f"If condition must be bool, got {type(val).__name__}"
                    )
                expr = frame.then_branch if val else frame.else_branch
                env = frame.env
                mode_eval = True
            elif isinstance(frame, MatchFrame):
                matched = False
                for pat, arm_body in frame.arms:
                    bindings = {}
                    if _match_pattern(pat, val, bindings):
                        env = EnvNode(bindings, frame.env) if bindings else frame.env
                        expr = arm_body
                        mode_eval = True
                        matched = True
                        break
                if not matched:
                    raise PotetoEffectMatchError(
                        f"Non-exhaustive match for value {val!r}"
                    )
            elif isinstance(frame, CallFnFrame):
                if not frame.args:
                    callee = val
                    if isinstance(callee, ClosureVal):
                        if len(callee.params) != 0:
                            raise PotetoEffectTypeError(
                                f"Function expects {len(callee.params)} argument(s), got 0"
                            )
                        env = callee.env
                        expr = callee.body
                        mode_eval = True
                    elif isinstance(callee, BuiltinVal):
                        val = _apply_builtin(callee.name, ())
                    elif isinstance(callee, ContVal):
                        raise PotetoEffectTypeError(
                            "Cannot call a continuation directly; use resume(k, val)"
                        )
                    else:
                        raise PotetoEffectTypeError(
                            f"Cannot call non-function value of type {type(callee).__name__}"
                        )
                else:
                    k = _push_frame(
                        CallArgFrame(val, (), frame.args[1:], frame.env),
                        k,
                        max_depth,
                    )
                    expr = frame.args[0]
                    env = frame.env
                    mode_eval = True
            elif isinstance(frame, CallArgFrame):
                next_eval = frame.evaluated + (val,)
                if frame.remaining:
                    k = _push_frame(
                        CallArgFrame(frame.callee, next_eval, frame.remaining[1:], frame.env),
                        k,
                        max_depth,
                    )
                    expr = frame.remaining[0]
                    env = frame.env
                    mode_eval = True
                else:
                    callee = frame.callee
                    if isinstance(callee, ClosureVal):
                        if len(next_eval) != len(callee.params):
                            raise PotetoEffectTypeError(
                                f"Function expects {len(callee.params)} argument(s), "
                                f"got {len(next_eval)}"
                            )
                        bindings = {}
                        for p, av in zip(callee.params, next_eval):
                            if not _match_pattern(p, av, bindings):
                                raise PotetoEffectMatchError(
                                    f"Argument {av!r} did not match parameter pattern"
                                )
                        env = EnvNode(bindings, callee.env) if bindings else callee.env
                        expr = callee.body
                        mode_eval = True
                    elif isinstance(callee, BuiltinVal):
                        val = _apply_builtin(callee.name, next_eval)
                    elif isinstance(callee, ContVal):
                        raise PotetoEffectTypeError(
                            "Cannot call a continuation directly; use resume(k, val)"
                        )
                    else:
                        raise PotetoEffectTypeError(
                            f"Cannot call non-function value of type {type(callee).__name__}"
                        )
            elif isinstance(frame, PerformFrame):
                eff_name = frame.effect_name
                captured_prefix: list[Frame] = []
                scan = k
                found_handler: HandlerFrame | None = None
                rest_k: ContNode | None = None

                while scan is not None:
                    cur_f = scan.frame
                    if isinstance(cur_f, HandlerFrame) and eff_name in cur_f.effect_clauses:
                        found_handler = cur_f
                        rest_k = scan.next
                        break
                    captured_prefix.append(cur_f)
                    scan = scan.next

                if found_handler is None:
                    raise PotetoEffectUnhandledEffectError(
                        f"Unhandled effect '{eff_name}'"
                    )

                if found_handler.is_deep:
                    captured_frames = tuple(captured_prefix) + (found_handler,)
                else:
                    captured_frames = tuple(captured_prefix)

                cont_val = ContVal(captured_frames)
                arg_pat, k_name, clause_body = found_handler.effect_clauses[eff_name]
                bindings = {}
                if not _match_pattern(arg_pat, val, bindings):
                    raise PotetoEffectMatchError(
                        f"Effect '{eff_name}' argument {val!r} did not match handler pattern"
                    )
                if k_name != "_":
                    bindings[k_name] = cont_val

                env = EnvNode(bindings, found_handler.env) if bindings else found_handler.env
                expr = clause_body
                k = rest_k
                mode_eval = True
            elif isinstance(frame, ResumeKFrame):
                if not isinstance(val, ContVal):
                    raise PotetoEffectTypeError(
                        f"First argument to resume() must be a continuation, "
                        f"got {type(val).__name__}"
                    )
                k = _push_frame(ResumeValFrame(val), k, max_depth)
                expr = frame.val_expr
                env = frame.env
                mode_eval = True
            elif isinstance(frame, ResumeValFrame):
                base_depth = k.depth if k is not None else 0
                frames_to_splice = frame.cont_val.frames
                if base_depth + len(frames_to_splice) > max_depth:
                    raise PotetoEffectDepthError(
                        f"Continuation stack depth exceeded limit of {max_depth}"
                    )
                spliced = k
                for sf in reversed(frames_to_splice):
                    base_depth += 1
                    spliced = ContNode(sf, spliced, base_depth)
                k = spliced
                # Continue in apply mode with `val` passed into the resumed continuation
            elif isinstance(frame, HandlerFrame):
                if frame.return_clause is not None:
                    ret_pat, ret_body = frame.return_clause
                    bindings = {}
                    if not _match_pattern(ret_pat, val, bindings):
                        raise PotetoEffectMatchError(
                            f"Handler return pattern failed to match {val!r}"
                        )
                    env = EnvNode(bindings, frame.env) if bindings else frame.env
                    expr = ret_body
                    mode_eval = True
                # If return_clause is None, pass `val` straight through to `k`
            else:
                raise PotetoEffectEvalError(f"Unknown frame: {type(frame).__name__}")


# =============================================================================
# Public Execution & Test Evaluation API
# =============================================================================


def run_function_with_stats(
    source: str,
    func_name: str = "solve",
    args: Sequence[Any] = (),
    max_steps: int = 150_000,
    max_depth: int = 500,
) -> tuple[Any, int]:
    """Parse and run `func_name(*args)` returning `(result, steps)`."""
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
    func_name: str = "solve",
    args: Sequence[Any] = (),
    max_steps: int = 150_000,
    max_depth: int = 500,
) -> Any:
    """Parse and run `func_name(*args)` returning the evaluated result."""
    result, _steps = run_function_with_stats(
        source=source,
        func_name=func_name,
        args=args,
        max_steps=max_steps,
        max_depth=max_depth,
    )
    return result


def evaluate_tests(
    source: str,
    tests: Sequence[tuple[Sequence[Any], Any]],
    func_name: str = "solve",
    max_steps: int = 150_000,
    max_depth: int = 500,
) -> dict[str, Any]:
    """Evaluate a PotetoEffect candidate program against `(args, expected)` tests.

    Follows the Study 01/02 schema: `error_type` is `"WrongAnswer"` on output
    mismatch (never `None` when `passed` is `False`).
    """
    num_total = len(tests)
    try:
        program = parse(source)
    except PotetoEffectError as exc:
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
                "args": tests[0][0] if num_total > 0 else None,
                "expected": tests[0][1] if num_total > 0 else None,
                "actual": None,
                "error_type": err_type,
                "error_message": err_msg,
            },
        }

    if num_total == 0:
        if func_name not in program.by_name:
            err_type = "PotetoEffectNameError"
            err_msg = f"Function '{func_name}' is not defined"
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
            actual, _steps = _run_parsed_with_stats(
                program=program,
                func_name=func_name,
                args=args,
                max_steps=max_steps,
                max_depth=max_depth,
            )
        except PotetoEffectError as exc:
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
    "PotetoEffectError",
    "PotetoEffectSyntaxError",
    "PotetoEffectRuntimeError",
    "PotetoEffectTypeError",
    "PotetoEffectNameError",
    "PotetoEffectEvalError",
    "PotetoEffectMatchError",
    "PotetoEffectUnhandledEffectError",
    "PotetoEffectStepLimitError",
    "PotetoEffectDepthError",
    "Token",
    "Pattern",
    "PatWild",
    "PatVar",
    "PatUnit",
    "PatLit",
    "PatNil",
    "PatCons",
    "PatTuple",
    "Expr",
    "LitExpr",
    "VarExpr",
    "ListExpr",
    "TupleExpr",
    "UnaryExpr",
    "BinExpr",
    "LetExpr",
    "IfExpr",
    "MatchExpr",
    "FnExpr",
    "CallExpr",
    "PerformExpr",
    "ResumeExpr",
    "HandleExpr",
    "DefDecl",
    "Program",
    "NilVal",
    "NIL",
    "ConsVal",
    "TupleVal",
    "UNIT",
    "ClosureVal",
    "BuiltinVal",
    "ContVal",
    "tokenize",
    "parse",
    "extract_effect_features",
    "from_python",
    "to_python",
    "strict_equal",
    "run_function",
    "run_function_with_stats",
    "evaluate_tests",
]
