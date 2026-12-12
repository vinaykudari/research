"""PotetoProof: Minimal Dependently-Typed Proof-Carrying Programming Language.

A real, clean, strictly constructive dependently-typed language with a
ZERO-SMT, ZERO-TACTIC trusted proof kernel:
  - Built-in inductive data types:
      * `Nat`     : `Z`, `S(n: Nat)`
      * `Bool`    : `True`, `False`
      * `Bin`     : `One`, `B0(b: Bin)`, `B1(b: Bin)`
      * `ListNat` : `Nil`, `Cons(h: Nat, t: ListNat)`
      * `Vec(n)`  : `VNil : Vec(Z)`, `VCons(k: Nat, h: Nat, t: Vec(k)) : Vec(S(k))`
      * `Expr`    : `EVal(n: Nat)`, `EAdd(e1: Expr, e2: Expr)`, `EMul(e1: Expr, e2: Expr)`
      * `Op`      : `OPush(n: Nat)`, `OAdd`, `OMul`
      * `ListOp`  : `ONil`, `OCons(op: Op, ops: ListOp)`
      * `Tree`    : `Leaf`, `Node(l: Tree, v: Nat, r: Tree)`
  - Built-in propositional equality type:
      * `Eq(T, lhs, rhs)`
  - Constructive proof combinators:
      * `refl` / `refl(a)`
      * `sym(p)`
      * `trans(p, q)`
      * `chain(p1, p2, ..., pk)` (left-associated `trans` sugar)
      * `cong(x => body, p)`
      * `subst(x => TypeExpr, p, term)`
      * `j_elim(y, q => MotiveType, base, p)` (Paulin-Mohring J-eliminator)
  - Strict soundness guarantees enforced by the kernel on EVERY `fn`:
      1. Top-to-bottom declaration order (no mutual recursion; no prelude shadowing).
      2. Strict bidirectional dependent type-checking with capture-avoiding
         substitution and guarded WHNF beta-iota conversion.
      3. Exhaustive pattern matching (with dependent `Vec(n)` index refinement
         and optional `match e as h { ... }` equality witness binding).
      4. Strict lexicographic structural termination checking (circular /
         non-terminating proofs are immediately rejected with `TerminationError`).

Public API:
  - `parse(source: str) -> Program`
  - `parse_signature(sig_source: str) -> FnSignature`
  - `typecheck_program(source: str, max_reductions: int = 50_000) -> CheckedProgram`
  - `normalize_expr(source: str, expr_source: str, max_reductions: int = 50_000) -> Expr`
  - `evaluate_proof(prelude_source, target_signature, submitted_source, max_reductions=50_000) -> dict`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PotetoProofError(Exception):
    """Base exception for all PotetoProof parsing and kernel errors."""


class ParseError(PotetoProofError):
    """Lexical or syntax error in PotetoProof source code."""

    def __init__(self, message: str, line: int | None = None) -> None:
        self.message = message
        self.line = line
        full = f"[line {line}] {message}" if line is not None else message
        super().__init__(full)


class ProofTypeError(PotetoProofError):
    """Dependent type-checking or conversion error."""

    def __init__(self, message: str, line: int | None = None) -> None:
        self.message = message
        self.line = line
        full = f"[line {line}] {message}" if line is not None else message
        super().__init__(full)


class ExhaustivenessError(PotetoProofError):
    """Pattern match is missing one or more constructors (or has duplicates)."""

    def __init__(self, message: str, line: int | None = None) -> None:
        self.message = message
        self.line = line
        full = f"[line {line}] {message}" if line is not None else message
        super().__init__(full)


class TerminationError(PotetoProofError):
    """Recursive function failed strict structural termination verification."""

    def __init__(self, message: str, line: int | None = None) -> None:
        self.message = message
        self.line = line
        full = f"[line {line}] {message}" if line is not None else message
        super().__init__(full)


class RedefinitionError(PotetoProofError):
    """Attempted to redefine or shadow a prelude, built-in, or earlier function."""

    def __init__(self, message: str, line: int | None = None) -> None:
        self.message = message
        self.line = line
        full = f"[line {line}] {message}" if line is not None else message
        super().__init__(full)


class SignatureError(PotetoProofError):
    """Submitted program is missing a required theorem/function or has wrong type."""


class ReductionLimitError(PotetoProofError):
    """Definitional normalization exceeded the configured reduction fuel."""


# Convenient aliases
PotetoProofParseError = ParseError
PotetoProofTypeError = ProofTypeError


# ---------------------------------------------------------------------------
# AST Representation
# ---------------------------------------------------------------------------


class TypeExpr:
    """Base class for PotetoProof type expressions."""


@dataclass(frozen=True)
class BaseType(TypeExpr):
    name: str


@dataclass(frozen=True)
class VecType(TypeExpr):
    length: Expr


@dataclass(frozen=True)
class EqType(TypeExpr):
    ty: TypeExpr
    lhs: Expr
    rhs: Expr


class Expr:
    """Base class for PotetoProof term / proof expressions."""


@dataclass(frozen=True)
class Var(Expr):
    name: str


@dataclass(frozen=True)
class Ctor(Expr):
    name: str
    args: tuple[Expr, ...]


@dataclass(frozen=True)
class Call(Expr):
    name: str
    args: tuple[Expr, ...]


@dataclass(frozen=True)
class Let(Expr):
    name: str
    ann: TypeExpr | None
    val: Expr
    body: Expr


@dataclass(frozen=True)
class MatchArm:
    ctor: str
    params: tuple[str, ...]
    body: Expr


@dataclass(frozen=True)
class Match(Expr):
    scrut: Expr
    as_var: str | None
    arms: tuple[MatchArm, ...]


@dataclass(frozen=True)
class Refl(Expr):
    term: Expr | None


@dataclass(frozen=True)
class Sym(Expr):
    proof: Expr


@dataclass(frozen=True)
class Trans(Expr):
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Cong(Expr):
    var: str
    body: Expr
    proof: Expr


@dataclass(frozen=True)
class Subst(Expr):
    var: str
    motive: TypeExpr
    proof: Expr
    term: Expr


@dataclass(frozen=True)
class JElim(Expr):
    y_var: str
    q_var: str
    motive: TypeExpr
    base: Expr
    proof: Expr


@dataclass(frozen=True)
class Param:
    name: str
    ty: TypeExpr


@dataclass(frozen=True)
class FnSignature:
    name: str
    params: tuple[Param, ...]
    ret_ty: TypeExpr


@dataclass(frozen=True)
class FnDef:
    name: str
    params: tuple[Param, ...]
    ret_ty: TypeExpr
    body: Expr
    line: int = 0

    @property
    def signature(self) -> FnSignature:
        return FnSignature(self.name, self.params, self.ret_ty)


@dataclass(frozen=True)
class Program:
    defs: tuple[FnDef, ...]


# ---------------------------------------------------------------------------
# Built-in Inductive Type Definitions
# ---------------------------------------------------------------------------

BASE_TYPE_NAMES: frozenset[str] = frozenset(
    {"Nat", "Bool", "Bin", "ListNat", "Expr", "Op", "ListOp", "Tree"}
)

ALL_TYPE_NAMES: frozenset[str] = BASE_TYPE_NAMES | frozenset({"Vec", "Eq"})

# Map: non-indexed base type -> ordered tuple of (ctor_name, (arg_type_name, ...))
SIMPLE_INDUCTIVES: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "Nat": (
        ("Z", ()),
        ("S", ("Nat",)),
    ),
    "Bool": (
        ("True", ()),
        ("False", ()),
    ),
    "Bin": (
        ("One", ()),
        ("B0", ("Bin",)),
        ("B1", ("Bin",)),
    ),
    "ListNat": (
        ("Nil", ()),
        ("Cons", ("Nat", "ListNat")),
    ),
    "Expr": (
        ("EVal", ("Nat",)),
        ("EAdd", ("Expr", "Expr")),
        ("EMul", ("Expr", "Expr")),
    ),
    "Op": (
        ("OPush", ("Nat",)),
        ("OAdd", ()),
        ("OMul", ()),
    ),
    "ListOp": (
        ("ONil", ()),
        ("OCons", ("Op", "ListOp")),
    ),
    "Tree": (
        ("Leaf", ()),
        ("Node", ("Tree", "Nat", "Tree")),
    ),
}

# Reverse lookup for simple constructors: ctor_name -> (type_name, arg_type_names)
SIMPLE_CTOR_INFO: dict[str, tuple[str, tuple[str, ...]]] = {
    ctor_name: (type_name, arg_types)
    for type_name, ctors in SIMPLE_INDUCTIVES.items()
    for ctor_name, arg_types in ctors
}

VEC_CTORS: frozenset[str] = frozenset({"VNil", "VCons"})
ALL_CTORS: frozenset[str] = frozenset(SIMPLE_CTOR_INFO.keys()) | VEC_CTORS

KEYWORDS: frozenset[str] = frozenset(
    {
        "fn",
        "let",
        "match",
        "as",
        "refl",
        "sym",
        "trans",
        "chain",
        "cong",
        "subst",
        "j_elim",
    }
)

RESERVED_NAMES: frozenset[str] = KEYWORDS | ALL_TYPE_NAMES | ALL_CTORS


# ---------------------------------------------------------------------------
# Pretty Printing (for diagnostics)
# ---------------------------------------------------------------------------


def format_type(ty: TypeExpr) -> str:
    if isinstance(ty, BaseType):
        return ty.name
    if isinstance(ty, VecType):
        return f"Vec({format_expr(ty.length)})"
    if isinstance(ty, EqType):
        return f"Eq({format_type(ty.ty)}, {format_expr(ty.lhs)}, {format_expr(ty.rhs)})"
    raise AssertionError(f"Unknown TypeExpr: {ty!r}")


def format_expr(e: Expr) -> str:
    if isinstance(e, Var):
        return e.name
    if isinstance(e, Ctor):
        if not e.args:
            return e.name
        return f"{e.name}({', '.join(format_expr(a) for a in e.args)})"
    if isinstance(e, Call):
        return f"{e.name}({', '.join(format_expr(a) for a in e.args)})"
    if isinstance(e, Let):
        ann = f": {format_type(e.ann)}" if e.ann is not None else ""
        return f"(let {e.name}{ann} = {format_expr(e.val)}; {format_expr(e.body)})"
    if isinstance(e, Match):
        as_part = f" as {e.as_var}" if e.as_var is not None else ""
        arms = ", ".join(
            f"{arm.ctor}({', '.join(arm.params)}) => {format_expr(arm.body)}"
            if arm.params
            else f"{arm.ctor} => {format_expr(arm.body)}"
            for arm in e.arms
        )
        return f"match {format_expr(e.scrut)}{as_part} {{ {arms} }}"
    if isinstance(e, Refl):
        return "refl" if e.term is None else f"refl({format_expr(e.term)})"
    if isinstance(e, Sym):
        return f"sym({format_expr(e.proof)})"
    if isinstance(e, Trans):
        return f"trans({format_expr(e.left)}, {format_expr(e.right)})"
    if isinstance(e, Cong):
        return f"cong({e.var} => {format_expr(e.body)}, {format_expr(e.proof)})"
    if isinstance(e, Subst):
        return (
            f"subst({e.var} => {format_type(e.motive)}, "
            f"{format_expr(e.proof)}, {format_expr(e.term)})"
        )
    if isinstance(e, JElim):
        return (
            f"j_elim({e.y_var}, {e.q_var} => {format_type(e.motive)}, "
            f"{format_expr(e.base)}, {format_expr(e.proof)})"
        )
    raise AssertionError(f"Unknown Expr: {e!r}")


def format_signature(sig: FnSignature) -> str:
    params_str = ", ".join(f"{p.name}: {format_type(p.ty)}" for p in sig.params)
    return f"fn {sig.name}({params_str}) -> {format_type(sig.ret_ty)}"


# ---------------------------------------------------------------------------
# Lexer & Recursive-Descent Parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int


def tokenize(source: str) -> list[Token]:
    tokens: list[Token] = []
    i = 0
    n = len(source)
    line = 1

    while i < n:
        ch = source[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch in " \t\r":
            i += 1
            continue
        # Line comment //
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        # Block comment /* ... */
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            start_line = line
            i += 2
            closed = False
            while i + 1 < n:
                if source[i] == "\n":
                    line += 1
                if source[i] == "*" and source[i + 1] == "/":
                    i += 2
                    closed = True
                    break
                i += 1
            if not closed:
                raise ParseError("Unterminated block comment '/*'", start_line)
            continue
        # Two-character punctuation
        if ch == "-" and i + 1 < n and source[i + 1] == ">":
            tokens.append(Token("ARROW", "->", line))
            i += 2
            continue
        if ch == "=" and i + 1 < n and source[i + 1] == ">":
            tokens.append(Token("FATARROW", "=>", line))
            i += 2
            continue
        # Single-character punctuation
        single_map = {
            "(": "LPAREN",
            ")": "RPAREN",
            "{": "LBRACE",
            "}": "RBRACE",
            ",": "COMMA",
            ":": "COLON",
            ";": "SEMI",
            "=": "EQ",
        }
        if ch in single_map:
            tokens.append(Token(single_map[ch], ch, line))
            i += 1
            continue
        # Identifier
        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
            word = source[start:i]
            tokens.append(Token("IDENT", word, line))
            continue
        raise ParseError(f"Unexpected character {ch!r}", line)

    tokens.append(Token("EOF", "", line))
    return tokens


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
        tok = self.peek()
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def expect(self, kind: str, value: str | None = None) -> Token:
        tok = self.peek()
        if tok.kind != kind or (value is not None and tok.value != value):
            want = f"{value!r}" if value is not None else kind
            got = f"{tok.value!r}" if tok.value else tok.kind
            raise ParseError(f"Expected {want}, got {got}", tok.line)
        return self.advance()

    def expect_var_ident(self, role: str = "identifier") -> Token:
        tok = self.expect("IDENT")
        if tok.value in RESERVED_NAMES:
            raise ParseError(
                f"Expected {role}, got reserved name {tok.value!r}", tok.line
            )
        return tok

    def parse_program(self) -> Program:
        defs: list[FnDef] = []
        while self.peek().kind != "EOF":
            defs.append(self.parse_fn_def())
        return Program(tuple(defs))

    def parse_fn_signature(self) -> tuple[FnSignature, int]:
        fn_tok = self.expect("IDENT", "fn")
        name_tok = self.expect_var_ident("function name")
        self.expect("LPAREN")
        params: list[Param] = []
        seen_params: set[str] = set()
        if self.peek().kind != "RPAREN":
            while True:
                p_tok = self.expect_var_ident("parameter name")
                if p_tok.value in seen_params:
                    raise ParseError(
                        f"Duplicate parameter name {p_tok.value!r} in fn {name_tok.value!r}",
                        p_tok.line,
                    )
                seen_params.add(p_tok.value)
                self.expect("COLON")
                p_ty = self.parse_type()
                params.append(Param(p_tok.value, p_ty))
                if self.peek().kind == "COMMA":
                    self.advance()
                    if self.peek().kind == "RPAREN":
                        break
                else:
                    break
        self.expect("RPAREN")
        self.expect("ARROW")
        ret_ty = self.parse_type()
        return FnSignature(name_tok.value, tuple(params), ret_ty), fn_tok.line

    def parse_fn_def(self) -> FnDef:
        sig, line = self.parse_fn_signature()
        self.expect("LBRACE")
        body = self.parse_expr()
        self.expect("RBRACE")
        return FnDef(sig.name, sig.params, sig.ret_ty, body, line)

    def parse_type(self) -> TypeExpr:
        tok = self.expect("IDENT")
        name = tok.value
        if name in BASE_TYPE_NAMES:
            if self.peek().kind == "LPAREN":
                raise ParseError(
                    f"Base type {name!r} takes no type arguments", tok.line
                )
            return BaseType(name)
        if name == "Vec":
            self.expect("LPAREN")
            length = self.parse_expr()
            self.expect("RPAREN")
            return VecType(length)
        if name == "Eq":
            self.expect("LPAREN")
            ty = self.parse_type()
            self.expect("COMMA")
            lhs = self.parse_expr()
            self.expect("COMMA")
            rhs = self.parse_expr()
            self.expect("RPAREN")
            return EqType(ty, lhs, rhs)
        raise ParseError(f"Unknown type {name!r}", tok.line)

    def parse_expr(self) -> Expr:
        tok = self.peek()
        if tok.kind == "IDENT":
            if tok.value == "let":
                return self.parse_let()
            if tok.value == "match":
                return self.parse_match()
        return self.parse_atom()

    def parse_let(self) -> Expr:
        self.expect("IDENT", "let")
        name_tok = self.expect_var_ident("local variable name")
        ann: TypeExpr | None = None
        if self.peek().kind == "COLON":
            self.advance()
            ann = self.parse_type()
        self.expect("EQ")
        val = self.parse_expr()
        self.expect("SEMI")
        body = self.parse_expr()
        return Let(name_tok.value, ann, val, body)

    def parse_match(self) -> Expr:
        match_tok = self.expect("IDENT", "match")
        scrut = self.parse_expr()
        as_var: str | None = None
        if self.peek().kind == "IDENT" and self.peek().value == "as":
            self.advance()
            as_var = self.expect_var_ident("equality witness variable").value
        self.expect("LBRACE")
        arms: list[MatchArm] = []
        if self.peek().kind != "RBRACE":
            while True:
                ctor_tok = self.expect("IDENT")
                if ctor_tok.value not in ALL_CTORS:
                    raise ParseError(
                        f"Expected constructor name in match arm, got {ctor_tok.value!r}",
                        ctor_tok.line,
                    )
                params: list[str] = []
                seen_arm_params: set[str] = set()
                if self.peek().kind == "LPAREN":
                    self.advance()
                    if self.peek().kind != "RPAREN":
                        while True:
                            p_tok = self.expect_var_ident("pattern variable")
                            if p_tok.value in seen_arm_params:
                                raise ParseError(
                                    f"Duplicate pattern variable {p_tok.value!r}",
                                    p_tok.line,
                                )
                            if as_var is not None and p_tok.value == as_var:
                                raise ParseError(
                                    f"Pattern variable {p_tok.value!r} collides with 'as {as_var}' witness",
                                    p_tok.line,
                                )
                            seen_arm_params.add(p_tok.value)
                            params.append(p_tok.value)
                            if self.peek().kind == "COMMA":
                                self.advance()
                                if self.peek().kind == "RPAREN":
                                    break
                            else:
                                break
                    self.expect("RPAREN")
                self.expect("FATARROW")
                arm_body = self.parse_expr()
                arms.append(MatchArm(ctor_tok.value, tuple(params), arm_body))
                if self.peek().kind == "COMMA":
                    self.advance()
                    if self.peek().kind == "RBRACE":
                        break
                else:
                    break
        self.expect("RBRACE")
        if not arms:
            raise ExhaustivenessError("Empty match expression", match_tok.line)
        return Match(scrut, as_var, tuple(arms))

    def parse_expr_list(self) -> tuple[Expr, ...]:
        args: list[Expr] = []
        if self.peek().kind != "RPAREN":
            while True:
                args.append(self.parse_expr())
                if self.peek().kind == "COMMA":
                    self.advance()
                    if self.peek().kind == "RPAREN":
                        break
                else:
                    break
        return tuple(args)

    def parse_atom(self) -> Expr:
        tok = self.peek()
        if tok.kind == "LPAREN":
            self.advance()
            inner = self.parse_expr()
            self.expect("RPAREN")
            return inner
        if tok.kind != "IDENT":
            raise ParseError(
                f"Expected expression, got {tok.value!r}" if tok.value else f"Expected expression, got {tok.kind}",
                tok.line,
            )
        name = tok.value
        self.advance()

        if name == "refl":
            if self.peek().kind == "LPAREN":
                self.advance()
                if self.peek().kind == "RPAREN":
                    raise ParseError(
                        "Write 'refl' (without parens) or 'refl(expr)'", tok.line
                    )
                term = self.parse_expr()
                self.expect("RPAREN")
                return Refl(term)
            return Refl(None)

        if name == "sym":
            self.expect("LPAREN")
            p = self.parse_expr()
            self.expect("RPAREN")
            return Sym(p)

        if name == "trans":
            self.expect("LPAREN")
            p = self.parse_expr()
            self.expect("COMMA")
            q = self.parse_expr()
            self.expect("RPAREN")
            return Trans(p, q)

        if name == "chain":
            self.expect("LPAREN")
            items = self.parse_expr_list()
            self.expect("RPAREN")
            if not items:
                raise ParseError("chain(...) requires at least 1 proof argument", tok.line)
            acc = items[0]
            for nxt in items[1:]:
                acc = Trans(acc, nxt)
            return acc

        if name == "cong":
            self.expect("LPAREN")
            v = self.expect_var_ident("cong binder variable").value
            self.expect("FATARROW")
            body = self.parse_expr()
            self.expect("COMMA")
            p = self.parse_expr()
            self.expect("RPAREN")
            return Cong(v, body, p)

        if name == "subst":
            self.expect("LPAREN")
            v = self.expect_var_ident("subst binder variable").value
            self.expect("FATARROW")
            motive = self.parse_type()
            self.expect("COMMA")
            p = self.parse_expr()
            self.expect("COMMA")
            term = self.parse_expr()
            self.expect("RPAREN")
            return Subst(v, motive, p, term)

        if name == "j_elim":
            self.expect("LPAREN")
            y_tok = self.expect_var_ident("j_elim endpoint binder")
            self.expect("COMMA")
            q_tok = self.expect_var_ident("j_elim proof binder")
            if y_tok.value == q_tok.value:
                raise ParseError(
                    f"j_elim binders must have distinct names (got {y_tok.value!r} twice)",
                    q_tok.line,
                )
            self.expect("FATARROW")
            motive = self.parse_type()
            self.expect("COMMA")
            base = self.parse_expr()
            self.expect("COMMA")
            p = self.parse_expr()
            self.expect("RPAREN")
            return JElim(y_tok.value, q_tok.value, motive, base, p)

        if name in ALL_TYPE_NAMES:
            raise ParseError(
                f"Type name {name!r} cannot be used as a term expression", tok.line
            )
        if name in KEYWORDS:
            raise ParseError(f"Unexpected keyword {name!r}", tok.line)

        if name in ALL_CTORS:
            expected_arity = (
                0
                if name == "VNil"
                else 3
                if name == "VCons"
                else len(SIMPLE_CTOR_INFO[name][1])
            )
            if self.peek().kind == "LPAREN":
                if expected_arity == 0:
                    raise ParseError(
                        f"Constructor {name!r} takes 0 arguments (write {name!r}, not '{name}()')",
                        tok.line,
                    )
                self.advance()
                args = self.parse_expr_list()
                self.expect("RPAREN")
                if len(args) != expected_arity:
                    raise ParseError(
                        f"Constructor {name!r} expects {expected_arity} argument(s), got {len(args)}",
                        tok.line,
                    )
                return Ctor(name, args)
            if expected_arity != 0:
                raise ParseError(
                    f"Constructor {name!r} expects {expected_arity} argument(s)",
                    tok.line,
                )
            return Ctor(name, ())

        # Regular identifier: function call if followed by '(', else variable
        if self.peek().kind == "LPAREN":
            self.advance()
            args = self.parse_expr_list()
            self.expect("RPAREN")
            return Call(name, args)
        return Var(name)


def parse(source: str) -> Program:
    """Parse a PotetoProof program (sequence of top-level `fn` definitions)."""
    tokens = tokenize(source)
    parser = _Parser(tokens)
    return parser.parse_program()


def parse_signature(sig_source: str) -> FnSignature:
    """Parse a single function/theorem signature `fn name(p1: T1, ...) -> Ret`."""
    tokens = tokenize(sig_source)
    parser = _Parser(tokens)
    sig, _line = parser.parse_fn_signature()
    if parser.peek().kind != "EOF":
        tok = parser.peek()
        raise ParseError(
            f"Unexpected trailing token {tok.value!r} in signature", tok.line
        )
    return sig


def parse_expr_str(expr_source: str) -> Expr:
    """Parse a standalone PotetoProof expression."""
    tokens = tokenize(expr_source)
    parser = _Parser(tokens)
    expr = parser.parse_expr()
    if parser.peek().kind != "EOF":
        tok = parser.peek()
        raise ParseError(
            f"Unexpected trailing token {tok.value!r} in expression", tok.line
        )
    return expr


# ---------------------------------------------------------------------------
# Free Variables & Capture-Avoiding Simultaneous Substitution
# ---------------------------------------------------------------------------


def free_vars_type(ty: TypeExpr) -> set[str]:
    if isinstance(ty, BaseType):
        return set()
    if isinstance(ty, VecType):
        return free_vars_expr(ty.length)
    if isinstance(ty, EqType):
        return free_vars_type(ty.ty) | free_vars_expr(ty.lhs) | free_vars_expr(ty.rhs)
    raise AssertionError(f"Unknown TypeExpr: {ty!r}")


def free_vars_expr(e: Expr) -> set[str]:
    if isinstance(e, Var):
        return {e.name}
    if isinstance(e, Ctor):
        out: set[str] = set()
        for a in e.args:
            out |= free_vars_expr(a)
        return out
    if isinstance(e, Call):
        out = set()
        for a in e.args:
            out |= free_vars_expr(a)
        return out
    if isinstance(e, Let):
        out = free_vars_expr(e.val) | (free_vars_expr(e.body) - {e.name})
        if e.ann is not None:
            out |= free_vars_type(e.ann)
        return out
    if isinstance(e, Match):
        out = free_vars_expr(e.scrut)
        for arm in e.arms:
            bound = set(arm.params)
            if e.as_var is not None:
                bound.add(e.as_var)
            out |= free_vars_expr(arm.body) - bound
        return out
    if isinstance(e, Refl):
        return set() if e.term is None else free_vars_expr(e.term)
    if isinstance(e, Sym):
        return free_vars_expr(e.proof)
    if isinstance(e, Trans):
        return free_vars_expr(e.left) | free_vars_expr(e.right)
    if isinstance(e, Cong):
        return free_vars_expr(e.proof) | (free_vars_expr(e.body) - {e.var})
    if isinstance(e, Subst):
        return (
            free_vars_expr(e.proof)
            | free_vars_expr(e.term)
            | (free_vars_type(e.motive) - {e.var})
        )
    if isinstance(e, JElim):
        return (
            free_vars_expr(e.base)
            | free_vars_expr(e.proof)
            | (free_vars_type(e.motive) - {e.y_var, e.q_var})
        )
    raise AssertionError(f"Unknown Expr: {e!r}")


def _fresh_name(base: str, avoid: set[str]) -> str:
    stem = base.split("$")[0] if "$" in base else base
    if stem not in avoid and stem not in RESERVED_NAMES:
        return stem
    idx = 1
    while True:
        cand = f"{stem}${idx}"
        if cand not in avoid:
            return cand
        idx += 1


def _all_rhs_fv(sub: dict[str, Expr]) -> set[str]:
    out: set[str] = set()
    for v in sub.values():
        out |= free_vars_expr(v)
    return out


def subst_type(ty: TypeExpr, sub: dict[str, Expr]) -> TypeExpr:
    if not sub:
        return ty
    if isinstance(ty, BaseType):
        return ty
    if isinstance(ty, VecType):
        return VecType(subst_expr(ty.length, sub))
    if isinstance(ty, EqType):
        return EqType(
            subst_type(ty.ty, sub),
            subst_expr(ty.lhs, sub),
            subst_expr(ty.rhs, sub),
        )
    raise AssertionError(f"Unknown TypeExpr: {ty!r}")


def subst_expr(e: Expr, sub: dict[str, Expr]) -> Expr:
    if not sub:
        return e
    if isinstance(e, Var):
        return sub.get(e.name, e)
    if isinstance(e, Ctor):
        return Ctor(e.name, tuple(subst_expr(a, sub) for a in e.args))
    if isinstance(e, Call):
        return Call(e.name, tuple(subst_expr(a, sub) for a in e.args))
    if isinstance(e, Let):
        new_ann = subst_type(e.ann, sub) if e.ann is not None else None
        new_val = subst_expr(e.val, sub)
        inner_sub = {k: v for k, v in sub.items() if k != e.name}
        if not inner_sub:
            return Let(e.name, new_ann, new_val, e.body)
        rhs_fv = _all_rhs_fv(inner_sub)
        new_name = e.name
        if new_name in rhs_fv:
            avoid = rhs_fv | free_vars_expr(e.body) | set(inner_sub.keys())
            new_name = _fresh_name(e.name, avoid)
            inner_sub[e.name] = Var(new_name)
        return Let(new_name, new_ann, new_val, subst_expr(e.body, inner_sub))
    if isinstance(e, Match):
        new_scrut = subst_expr(e.scrut, sub)
        new_arms: list[MatchArm] = []
        # If as_var might be captured by sub, rename it uniformly across all arms
        new_as_var = e.as_var
        if new_as_var is not None:
            sub_no_as = {k: v for k, v in sub.items() if k != new_as_var}
            rhs_fv_as = _all_rhs_fv(sub_no_as)
            if new_as_var in rhs_fv_as:
                avoid_as = rhs_fv_as | set(sub_no_as.keys())
                for arm in e.arms:
                    avoid_as |= free_vars_expr(arm.body) | set(arm.params)
                new_as_var = _fresh_name(new_as_var, avoid_as)
        for arm in e.arms:
            bound = set(arm.params)
            if e.as_var is not None:
                bound.add(e.as_var)
            inner_sub = {k: v for k, v in sub.items() if k not in bound}
            if e.as_var is not None and new_as_var != e.as_var:
                inner_sub[e.as_var] = Var(new_as_var)  # type: ignore[arg-type]
            if not inner_sub:
                new_arms.append(arm)
                continue
            rhs_fv = _all_rhs_fv(inner_sub)
            avoid = (
                rhs_fv
                | free_vars_expr(arm.body)
                | set(inner_sub.keys())
                | set(arm.params)
                | ({new_as_var} if new_as_var is not None else set())
            )
            new_params: list[str] = []
            for p in arm.params:
                if p in rhs_fv or (new_as_var is not None and p == new_as_var):
                    fp = _fresh_name(p, avoid)
                    avoid.add(fp)
                    inner_sub[p] = Var(fp)
                    new_params.append(fp)
                else:
                    new_params.append(p)
            new_arms.append(
                MatchArm(arm.ctor, tuple(new_params), subst_expr(arm.body, inner_sub))
            )
        return Match(new_scrut, new_as_var, tuple(new_arms))
    if isinstance(e, Refl):
        return Refl(None if e.term is None else subst_expr(e.term, sub))
    if isinstance(e, Sym):
        return Sym(subst_expr(e.proof, sub))
    if isinstance(e, Trans):
        return Trans(subst_expr(e.left, sub), subst_expr(e.right, sub))
    if isinstance(e, Cong):
        new_proof = subst_expr(e.proof, sub)
        inner_sub = {k: v for k, v in sub.items() if k != e.var}
        if not inner_sub:
            return Cong(e.var, e.body, new_proof)
        rhs_fv = _all_rhs_fv(inner_sub)
        new_var = e.var
        if new_var in rhs_fv:
            avoid = rhs_fv | free_vars_expr(e.body) | set(inner_sub.keys())
            new_var = _fresh_name(e.var, avoid)
            inner_sub[e.var] = Var(new_var)
        return Cong(new_var, subst_expr(e.body, inner_sub), new_proof)
    if isinstance(e, Subst):
        new_proof = subst_expr(e.proof, sub)
        new_term = subst_expr(e.term, sub)
        inner_sub = {k: v for k, v in sub.items() if k != e.var}
        if not inner_sub:
            return Subst(e.var, e.motive, new_proof, new_term)
        rhs_fv = _all_rhs_fv(inner_sub)
        new_var = e.var
        if new_var in rhs_fv:
            avoid = rhs_fv | free_vars_type(e.motive) | set(inner_sub.keys())
            new_var = _fresh_name(e.var, avoid)
            inner_sub[e.var] = Var(new_var)
        return Subst(new_var, subst_type(e.motive, inner_sub), new_proof, new_term)
    if isinstance(e, JElim):
        new_base = subst_expr(e.base, sub)
        new_proof = subst_expr(e.proof, sub)
        inner_sub = {k: v for k, v in sub.items() if k not in (e.y_var, e.q_var)}
        if not inner_sub:
            return JElim(e.y_var, e.q_var, e.motive, new_base, new_proof)
        rhs_fv = _all_rhs_fv(inner_sub)
        avoid = rhs_fv | free_vars_type(e.motive) | set(inner_sub.keys()) | {e.y_var, e.q_var}
        new_y = e.y_var
        if new_y in rhs_fv:
            new_y = _fresh_name(e.y_var, avoid)
            avoid.add(new_y)
            inner_sub[e.y_var] = Var(new_y)
        new_q = e.q_var
        if new_q in rhs_fv or new_q == new_y:
            new_q = _fresh_name(e.q_var, avoid)
            avoid.add(new_q)
            inner_sub[e.q_var] = Var(new_q)
        return JElim(new_y, new_q, subst_type(e.motive, inner_sub), new_base, new_proof)
    raise AssertionError(f"Unknown Expr: {e!r}")


# ---------------------------------------------------------------------------
# Checked Function Entry & Normalizer / Definitional Conversion
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckedFn:
    sig: FnSignature
    body: Expr | None  # None while currently checking this fn itself
    is_recursive: bool
    dec_params: tuple[int, ...]  # Lexicographic decreasing parameter indices


class _Fuel:
    def __init__(self, limit: int) -> None:
        self.remaining = limit

    def tick(self) -> None:
        self.remaining -= 1
        if self.remaining < 0:
            raise ReductionLimitError(
                "Definitional normalization exceeded maximum reduction budget"
            )


class _Kernel:
    """Trusted dependent type-checking, conversion, and termination kernel."""

    def __init__(self, max_reductions: int = 50_000) -> None:
        self.funcs: dict[str, CheckedFn] = {}
        self.fuel = _Fuel(max_reductions)
        self._fresh_counter = 0

    def fresh(self, stem: str) -> str:
        self._fresh_counter += 1
        base = stem.split("$")[0] if "$" in stem else stem
        return f"{base}${self._fresh_counter}"

    # --- Guarded WHNF Reduction ---

    def whnf(self, e: Expr, def_env: dict[str, Expr]) -> Expr:
        while True:
            self.fuel.tick()
            if isinstance(e, Var):
                val = def_env.get(e.name)
                if val is not None:
                    e = val
                    continue
                return e

            if isinstance(e, Let):
                e = subst_expr(e.body, {e.name: e.val})
                continue

            if isinstance(e, Match):
                ws = self.whnf(e.scrut, def_env)
                if isinstance(ws, Ctor):
                    matched_arm = None
                    for arm in e.arms:
                        if arm.ctor == ws.name:
                            matched_arm = arm
                            break
                    if matched_arm is None:
                        return Match(ws, e.as_var, e.arms)
                    sub: dict[str, Expr] = {
                        p: a for p, a in zip(matched_arm.params, ws.args)
                    }
                    if e.as_var is not None:
                        sub[e.as_var] = Refl(ws)
                    e = subst_expr(matched_arm.body, sub)
                    continue
                return Match(ws, e.as_var, e.arms)

            if isinstance(e, Call):
                cf = self.funcs.get(e.name)
                if cf is None or cf.body is None:
                    return e
                if not cf.is_recursive:
                    sub = {p.name: a for p, a in zip(cf.sig.params, e.args)}
                    e = subst_expr(cf.body, sub)
                    continue
                # Guarded unfolding for recursive functions:
                # Unfold iff every lexicographic decreasing argument reduces to a Ctor.
                can_unfold = bool(cf.dec_params)
                new_args = list(e.args)
                for idx in cf.dec_params:
                    warg = self.whnf(e.args[idx], def_env)
                    new_args[idx] = warg
                    if not isinstance(warg, Ctor):
                        can_unfold = False
                        break
                if can_unfold:
                    sub = {p.name: a for p, a in zip(cf.sig.params, new_args)}
                    e = subst_expr(cf.body, sub)
                    continue
                return e

            if isinstance(e, Sym):
                wp = self.whnf(e.proof, def_env)
                if isinstance(wp, Refl):
                    return wp
                return Sym(wp)

            if isinstance(e, Trans):
                wp = self.whnf(e.left, def_env)
                if isinstance(wp, Refl):
                    e = e.right
                    continue
                wq = self.whnf(e.right, def_env)
                if isinstance(wq, Refl):
                    return wp
                return Trans(wp, wq)

            if isinstance(e, Cong):
                wp = self.whnf(e.proof, def_env)
                if isinstance(wp, Refl):
                    if wp.term is None:
                        return Refl(None)
                    return Refl(subst_expr(e.body, {e.var: wp.term}))
                return Cong(e.var, e.body, wp)

            if isinstance(e, Subst):
                wp = self.whnf(e.proof, def_env)
                if isinstance(wp, Refl):
                    e = e.term
                    continue
                return Subst(e.var, e.motive, wp, e.term)

            if isinstance(e, JElim):
                wp = self.whnf(e.proof, def_env)
                if isinstance(wp, Refl):
                    e = e.base
                    continue
                return JElim(e.y_var, e.q_var, e.motive, e.base, wp)

            # Ctor, Refl are already in WHNF
            return e

    def full_nf(self, e: Expr, def_env: dict[str, Expr]) -> Expr:
        """Normalize an expression completely (for testing / inspecting values)."""
        w = self.whnf(e, def_env)
        if isinstance(w, Ctor):
            return Ctor(w.name, tuple(self.full_nf(a, def_env) for a in w.args))
        if isinstance(w, Call):
            return Call(w.name, tuple(self.full_nf(a, def_env) for a in w.args))
        if isinstance(w, Match):
            arms_nf = []
            for a in w.arms:
                bound = set(a.params)
                if w.as_var is not None:
                    bound.add(w.as_var)
                inner_env = {k: v for k, v in def_env.items() if k not in bound}
                arms_nf.append(MatchArm(a.ctor, a.params, self.full_nf(a.body, inner_env)))
            return Match(self.full_nf(w.scrut, def_env), w.as_var, tuple(arms_nf))
        if isinstance(w, Refl):
            return Refl(None if w.term is None else self.full_nf(w.term, def_env))
        if isinstance(w, Sym):
            return Sym(self.full_nf(w.proof, def_env))
        if isinstance(w, Trans):
            return Trans(self.full_nf(w.left, def_env), self.full_nf(w.right, def_env))
        if isinstance(w, Cong):
            inner_env = {k: v for k, v in def_env.items() if k != w.var}
            return Cong(w.var, self.full_nf(w.body, inner_env), self.full_nf(w.proof, def_env))
        if isinstance(w, Subst):
            inner_env = {k: v for k, v in def_env.items() if k != w.var}
            return Subst(
                w.var,
                self.full_nf_type(w.motive, inner_env),
                self.full_nf(w.proof, def_env),
                self.full_nf(w.term, def_env),
            )
        if isinstance(w, JElim):
            inner_env = {k: v for k, v in def_env.items() if k not in (w.y_var, w.q_var)}
            return JElim(
                w.y_var,
                w.q_var,
                self.full_nf_type(w.motive, inner_env),
                self.full_nf(w.base, def_env),
                self.full_nf(w.proof, def_env),
            )
        return w

    def full_nf_type(self, ty: TypeExpr, def_env: dict[str, Expr]) -> TypeExpr:
        if isinstance(ty, BaseType):
            return ty
        if isinstance(ty, VecType):
            return VecType(self.full_nf(ty.length, def_env))
        if isinstance(ty, EqType):
            return EqType(
                self.full_nf_type(ty.ty, def_env),
                self.full_nf(ty.lhs, def_env),
                self.full_nf(ty.rhs, def_env),
            )
        raise AssertionError(f"Unknown TypeExpr: {ty!r}")

    # --- Definitional Conversion ---

    def conv_type(self, t1: TypeExpr, t2: TypeExpr, def_env: dict[str, Expr]) -> bool:
        if t1 == t2:
            return True
        if isinstance(t1, BaseType) and isinstance(t2, BaseType):
            return t1.name == t2.name
        if isinstance(t1, VecType) and isinstance(t2, VecType):
            return self.conv(t1.length, t2.length, def_env)
        if isinstance(t1, EqType) and isinstance(t2, EqType):
            return (
                self.conv_type(t1.ty, t2.ty, def_env)
                and self.conv(t1.lhs, t2.lhs, def_env)
                and self.conv(t1.rhs, t2.rhs, def_env)
            )
        return False

    def conv(self, e1: Expr, e2: Expr, def_env: dict[str, Expr]) -> bool:
        if e1 == e2:
            return True
        w1 = self.whnf(e1, def_env)
        w2 = self.whnf(e2, def_env)
        if w1 == w2:
            return True

        if isinstance(w1, Var) and isinstance(w2, Var):
            return w1.name == w2.name

        if isinstance(w1, Ctor) and isinstance(w2, Ctor):
            return (
                w1.name == w2.name
                and len(w1.args) == len(w2.args)
                and all(self.conv(a, b, def_env) for a, b in zip(w1.args, w2.args))
            )

        if isinstance(w1, Call) and isinstance(w2, Call):
            return (
                w1.name == w2.name
                and len(w1.args) == len(w2.args)
                and all(self.conv(a, b, def_env) for a, b in zip(w1.args, w2.args))
            )

        if isinstance(w1, Match) and isinstance(w2, Match):
            if not self.conv(w1.scrut, w2.scrut, def_env):
                return False
            arms1 = {arm.ctor: arm for arm in w1.arms}
            arms2 = {arm.ctor: arm for arm in w2.arms}
            if set(arms1.keys()) != set(arms2.keys()):
                return False
            for ctor_name in arms1:
                a1 = arms1[ctor_name]
                a2 = arms2[ctor_name]
                if len(a1.params) != len(a2.params):
                    return False
                fvars = [Var(self.fresh(p)) for p in a1.params]
                sub1 = {p: v for p, v in zip(a1.params, fvars)}
                sub2 = {p: v for p, v in zip(a2.params, fvars)}
                if w1.as_var is not None or w2.as_var is not None:
                    vh = Var(self.fresh("eq"))
                    if w1.as_var is not None:
                        sub1[w1.as_var] = vh
                    if w2.as_var is not None:
                        sub2[w2.as_var] = vh
                b1 = subst_expr(a1.body, sub1)
                b2 = subst_expr(a2.body, sub2)
                if not self.conv(b1, b2, def_env):
                    return False
            return True

        if isinstance(w1, Refl) and isinstance(w2, Refl):
            if w1.term is None or w2.term is None:
                return True
            return self.conv(w1.term, w2.term, def_env)

        if isinstance(w1, Sym) and isinstance(w2, Sym):
            return self.conv(w1.proof, w2.proof, def_env)

        if isinstance(w1, Trans) and isinstance(w2, Trans):
            return self.conv(w1.left, w2.left, def_env) and self.conv(
                w1.right, w2.right, def_env
            )

        if isinstance(w1, Cong) and isinstance(w2, Cong):
            fv = Var(self.fresh(w1.var))
            b1 = subst_expr(w1.body, {w1.var: fv})
            b2 = subst_expr(w2.body, {w2.var: fv})
            return self.conv(b1, b2, def_env) and self.conv(w1.proof, w2.proof, def_env)

        if isinstance(w1, Subst) and isinstance(w2, Subst):
            fv = Var(self.fresh(w1.var))
            m1 = subst_type(w1.motive, {w1.var: fv})
            m2 = subst_type(w2.motive, {w2.var: fv})
            return (
                self.conv_type(m1, m2, def_env)
                and self.conv(w1.proof, w2.proof, def_env)
                and self.conv(w1.term, w2.term, def_env)
            )

        if isinstance(w1, JElim) and isinstance(w2, JElim):
            vy = Var(self.fresh(w1.y_var))
            vq = Var(self.fresh(w1.q_var))
            m1 = subst_type(w1.motive, {w1.y_var: vy, w1.q_var: vq})
            m2 = subst_type(w2.motive, {w2.y_var: vy, w2.q_var: vq})
            return (
                self.conv_type(m1, m2, def_env)
                and self.conv(w1.base, w2.base, def_env)
                and self.conv(w1.proof, w2.proof, def_env)
            )

        return False

    # --- Typing Context ---

    @dataclass(frozen=True)
    class Ctx:
        var_types: dict[str, TypeExpr]
        def_env: dict[str, Expr]
        free_vars: frozenset[str]
        origins: dict[str, frozenset[tuple[int, bool]]]

    def _empty_ctx(self) -> _Kernel.Ctx:
        return _Kernel.Ctx({}, {}, frozenset(), {})

    def _extend_free(
        self,
        ctx: _Kernel.Ctx,
        name: str,
        ty: TypeExpr,
        origin: frozenset[tuple[int, bool]] = frozenset(),
    ) -> _Kernel.Ctx:
        vt = dict(ctx.var_types)
        vt[name] = ty
        de = dict(ctx.def_env)
        de.pop(name, None)
        orig = dict(ctx.origins)
        orig[name] = origin
        return _Kernel.Ctx(vt, de, ctx.free_vars | {name}, orig)

    def _extend_def(
        self,
        ctx: _Kernel.Ctx,
        name: str,
        ty: TypeExpr,
        val: Expr,
        origin: frozenset[tuple[int, bool]] = frozenset(),
    ) -> _Kernel.Ctx:
        vt = dict(ctx.var_types)
        vt[name] = ty
        de = dict(ctx.def_env)
        de[name] = val
        orig = dict(ctx.origins)
        orig[name] = origin
        return _Kernel.Ctx(vt, de, ctx.free_vars - {name}, orig)

    def _apply_refinement(
        self, ctx: _Kernel.Ctx, refine: dict[str, Expr]
    ) -> _Kernel.Ctx:
        if not refine:
            return ctx
        vt = {k: subst_type(t, refine) for k, t in ctx.var_types.items()}
        de = {k: subst_expr(v, refine) for k, v in ctx.def_env.items()}
        de.update(refine)
        fvs = ctx.free_vars - set(refine.keys())
        return _Kernel.Ctx(vt, de, fvs, dict(ctx.origins))

    # --- Type Well-Formedness Checking ---

    def check_type(self, ctx: _Kernel.Ctx, ty: TypeExpr, line: int | None) -> TypeExpr:
        if isinstance(ty, BaseType):
            if ty.name not in BASE_TYPE_NAMES:
                raise ProofTypeError(f"Unknown base type {ty.name!r}", line)
            return ty
        if isinstance(ty, VecType):
            len_elab = self.check(ctx, ty.length, BaseType("Nat"), line)
            return VecType(len_elab)
        if isinstance(ty, EqType):
            t_elab = self.check_type(ctx, ty.ty, line)
            lhs_elab = self.check(ctx, ty.lhs, t_elab, line)
            rhs_elab = self.check(ctx, ty.rhs, t_elab, line)
            return EqType(t_elab, lhs_elab, rhs_elab)
        raise ProofTypeError(f"Invalid type expression: {ty!r}", line)

    # --- Bidirectional Type Checking ---

    def check(
        self,
        ctx: _Kernel.Ctx,
        expr: Expr,
        expected: TypeExpr,
        line: int | None,
    ) -> Expr:
        # Checked mode for bare `refl`
        if isinstance(expr, Refl) and expr.term is None:
            if not isinstance(expected, EqType):
                raise ProofTypeError(
                    f"'refl' requires an Eq(...) type, got expected type {format_type(expected)}",
                    line,
                )
            if not self.conv(expected.lhs, expected.rhs, ctx.def_env):
                lhs_nf = self.full_nf(expected.lhs, ctx.def_env)
                rhs_nf = self.full_nf(expected.rhs, ctx.def_env)
                raise ProofTypeError(
                    f"'refl' failed: LHS '{format_expr(lhs_nf)}' is not definitionally equal to RHS '{format_expr(rhs_nf)}'",
                    line,
                )
            return Refl(expected.lhs)

        # Checked mode for `let`
        if isinstance(expr, Let):
            if expr.ann is not None:
                val_ty = self.check_type(ctx, expr.ann, line)
                val_elab = self.check(ctx, expr.val, val_ty, line)
            else:
                val_elab, val_ty = self.infer(ctx, expr.val, line)
            xf = self.fresh(expr.name)
            origin = (
                ctx.origins.get(val_elab.name, frozenset())
                if isinstance(val_elab, Var)
                else frozenset()
            )
            inner_ctx = self._extend_def(ctx, xf, val_ty, val_elab, origin)
            body_renamed = subst_expr(expr.body, {expr.name: Var(xf)})
            body_elab = self.check(inner_ctx, body_renamed, expected, line)
            return Let(xf, val_ty, val_elab, body_elab)

        # Checked mode for `match` (supports dependent refinement on `expected`!)
        if isinstance(expr, Match):
            return self._check_match(ctx, expr, expected, line)

        # Fallback: synthesize and compare via definitional conversion
        elab, actual = self.infer(ctx, expr, line)
        if not self.conv_type(actual, expected, ctx.def_env):
            actual_nf = self.full_nf_type(actual, ctx.def_env)
            expected_nf = self.full_nf_type(expected, ctx.def_env)
            raise ProofTypeError(
                f"Type mismatch: expected {format_type(expected_nf)}, got {format_type(actual_nf)} "
                f"for expression '{format_expr(expr)}'",
                line,
            )
        return elab

    def infer(
        self, ctx: _Kernel.Ctx, expr: Expr, line: int | None
    ) -> tuple[Expr, TypeExpr]:
        if isinstance(expr, Var):
            ty = ctx.var_types.get(expr.name)
            if ty is None:
                raise ProofTypeError(f"Unbound variable {expr.name!r}", line)
            return expr, ty

        if isinstance(expr, Ctor):
            return self._infer_ctor(ctx, expr, line)

        if isinstance(expr, Call):
            cf = self.funcs.get(expr.name)
            if cf is None:
                raise ProofTypeError(f"Unknown function {expr.name!r}", line)
            sig = cf.sig
            if len(expr.args) != len(sig.params):
                raise ProofTypeError(
                    f"Function {expr.name!r} expects {len(sig.params)} argument(s), got {len(expr.args)}",
                    line,
                )
            param_sub: dict[str, Expr] = {}
            elab_args: list[Expr] = []
            for p, a in zip(sig.params, expr.args):
                p_ty = subst_type(p.ty, param_sub)
                ea = self.check(ctx, a, p_ty, line)
                elab_args.append(ea)
                param_sub[p.name] = ea
            ret_ty = subst_type(sig.ret_ty, param_sub)
            return Call(expr.name, tuple(elab_args)), ret_ty

        if isinstance(expr, Let):
            if expr.ann is not None:
                val_ty = self.check_type(ctx, expr.ann, line)
                val_elab = self.check(ctx, expr.val, val_ty, line)
            else:
                val_elab, val_ty = self.infer(ctx, expr.val, line)
            xf = self.fresh(expr.name)
            origin = (
                ctx.origins.get(val_elab.name, frozenset())
                if isinstance(val_elab, Var)
                else frozenset()
            )
            inner_ctx = self._extend_def(ctx, xf, val_ty, val_elab, origin)
            body_renamed = subst_expr(expr.body, {expr.name: Var(xf)})
            body_elab, body_ty = self.infer(inner_ctx, body_renamed, line)
            # Substitute out local xf so it cannot escape its scope
            out_ty = subst_type(body_ty, {xf: val_elab})
            return Let(xf, val_ty, val_elab, body_elab), out_ty

        if isinstance(expr, Match):
            return self._infer_match(ctx, expr, line)

        if isinstance(expr, Refl):
            if expr.term is None:
                raise ProofTypeError(
                    "Cannot infer type of bare 'refl' without expected Eq(...) type; "
                    "write 'refl(expr)' or add a type annotation",
                    line,
                )
            t_elab, t_ty = self.infer(ctx, expr.term, line)
            return Refl(t_elab), EqType(t_ty, t_elab, t_elab)

        if isinstance(expr, Sym):
            p_elab, p_ty = self.infer(ctx, expr.proof, line)
            if not isinstance(p_ty, EqType):
                raise ProofTypeError(
                    f"'sym' expects an Eq(...) proof, got {format_type(p_ty)}", line
                )
            return Sym(p_elab), EqType(p_ty.ty, p_ty.rhs, p_ty.lhs)

        if isinstance(expr, Trans):
            l_elab, l_ty = self.infer(ctx, expr.left, line)
            r_elab, r_ty = self.infer(ctx, expr.right, line)
            if not isinstance(l_ty, EqType):
                raise ProofTypeError(
                    f"'trans' left argument must be Eq(...), got {format_type(l_ty)}",
                    line,
                )
            if not isinstance(r_ty, EqType):
                raise ProofTypeError(
                    f"'trans' right argument must be Eq(...), got {format_type(r_ty)}",
                    line,
                )
            if not self.conv_type(l_ty.ty, r_ty.ty, ctx.def_env):
                raise ProofTypeError(
                    f"'trans' equality types do not match: {format_type(l_ty.ty)} vs {format_type(r_ty.ty)}",
                    line,
                )
            if not self.conv(l_ty.rhs, r_ty.lhs, ctx.def_env):
                m1 = self.full_nf(l_ty.rhs, ctx.def_env)
                m2 = self.full_nf(r_ty.lhs, ctx.def_env)
                raise ProofTypeError(
                    f"'trans' middle terms do not match: '{format_expr(m1)}' != '{format_expr(m2)}'",
                    line,
                )
            return Trans(l_elab, r_elab), EqType(l_ty.ty, l_ty.lhs, r_ty.rhs)

        if isinstance(expr, Cong):
            p_elab, p_ty = self.infer(ctx, expr.proof, line)
            if not isinstance(p_ty, EqType):
                raise ProofTypeError(
                    f"'cong' expects an Eq(...) proof as second argument, got {format_type(p_ty)}",
                    line,
                )
            xf = self.fresh(expr.var)
            inner_ctx = self._extend_free(ctx, xf, p_ty.ty)
            body_renamed = subst_expr(expr.body, {expr.var: Var(xf)})
            body_elab, body_ty = self.infer(inner_ctx, body_renamed, line)
            body_ty_nf = self.full_nf_type(body_ty, inner_ctx.def_env)
            if xf in free_vars_type(body_ty_nf):
                raise ProofTypeError(
                    f"'cong' body type '{format_type(body_ty_nf)}' depends on bound variable {expr.var!r}; "
                    f"use 'subst' or 'j_elim' for dependent types",
                    line,
                )
            lhs_out = subst_expr(body_elab, {xf: p_ty.lhs})
            rhs_out = subst_expr(body_elab, {xf: p_ty.rhs})
            return Cong(xf, body_elab, p_elab), EqType(body_ty_nf, lhs_out, rhs_out)

        if isinstance(expr, Subst):
            p_elab, p_ty = self.infer(ctx, expr.proof, line)
            if not isinstance(p_ty, EqType):
                raise ProofTypeError(
                    f"'subst' expects an Eq(...) proof, got {format_type(p_ty)}", line
                )
            xf = self.fresh(expr.var)
            inner_ctx = self._extend_free(ctx, xf, p_ty.ty)
            motive_renamed = subst_type(expr.motive, {expr.var: Var(xf)})
            motive_elab = self.check_type(inner_ctx, motive_renamed, line)
            src_ty = subst_type(motive_elab, {xf: p_ty.lhs})
            term_elab = self.check(ctx, expr.term, src_ty, line)
            dst_ty = subst_type(motive_elab, {xf: p_ty.rhs})
            return Subst(xf, motive_elab, p_elab, term_elab), dst_ty

        if isinstance(expr, JElim):
            p_elab, p_ty = self.infer(ctx, expr.proof, line)
            if not isinstance(p_ty, EqType):
                raise ProofTypeError(
                    f"'j_elim' expects an Eq(...) proof as last argument, got {format_type(p_ty)}",
                    line,
                )
            yf = self.fresh(expr.y_var)
            qf = self.fresh(expr.q_var)
            ctx1 = self._extend_free(ctx, yf, p_ty.ty)
            ctx2 = self._extend_free(ctx1, qf, EqType(p_ty.ty, p_ty.lhs, Var(yf)))
            motive_renamed = subst_type(
                expr.motive, {expr.y_var: Var(yf), expr.q_var: Var(qf)}
            )
            motive_elab = self.check_type(ctx2, motive_renamed, line)
            base_ty = subst_type(motive_elab, {yf: p_ty.lhs, qf: Refl(p_ty.lhs)})
            base_elab = self.check(ctx, expr.base, base_ty, line)
            res_ty = subst_type(motive_elab, {yf: p_ty.rhs, qf: p_elab})
            return JElim(yf, qf, motive_elab, base_elab, p_elab), res_ty

        raise ProofTypeError(f"Unsupported expression: {expr!r}", line)

    def _infer_ctor(
        self, ctx: _Kernel.Ctx, ctor: Ctor, line: int | None
    ) -> tuple[Expr, TypeExpr]:
        if ctor.name == "VNil":
            if ctor.args:
                raise ProofTypeError("VNil takes 0 arguments", line)
            return ctor, VecType(Ctor("Z", ()))
        if ctor.name == "VCons":
            if len(ctor.args) != 3:
                raise ProofTypeError(
                    f"VCons expects 3 arguments (k, h, t), got {len(ctor.args)}", line
                )
            ek = self.check(ctx, ctor.args[0], BaseType("Nat"), line)
            eh = self.check(ctx, ctor.args[1], BaseType("Nat"), line)
            et = self.check(ctx, ctor.args[2], VecType(ek), line)
            return Ctor("VCons", (ek, eh, et)), VecType(Ctor("S", (ek,)))
        info = SIMPLE_CTOR_INFO.get(ctor.name)
        if info is None:
            raise ProofTypeError(f"Unknown constructor {ctor.name!r}", line)
        type_name, arg_types = info
        if len(ctor.args) != len(arg_types):
            raise ProofTypeError(
                f"Constructor {ctor.name!r} expects {len(arg_types)} argument(s), got {len(ctor.args)}",
                line,
            )
        elab_args = tuple(
            self.check(ctx, a, BaseType(tname), line)
            for a, tname in zip(ctor.args, arg_types)
        )
        return Ctor(ctor.name, elab_args), BaseType(type_name)

    # --- Dependent Pattern Matching & Exhaustiveness ---

    def _prepare_match_branches(
        self,
        ctx: _Kernel.Ctx,
        expr: Match,
        line: int | None,
    ) -> tuple[Expr, TypeExpr, list[tuple[MatchArm, _Kernel.Ctx, dict[str, Expr], tuple[str, ...], str | None]]]:
        """Validate scrutinee, exhaustiveness, and construct per-branch contexts."""
        scrut_elab, scrut_ty = self.infer(ctx, expr.scrut, line)
        scrut_is_free_var = (
            isinstance(scrut_elab, Var) and scrut_elab.name in ctx.free_vars
        )
        scrut_origin = (
            ctx.origins.get(scrut_elab.name, frozenset())
            if isinstance(scrut_elab, Var)
            else frozenset()
        )
        sub_origin = frozenset((i, True) for (i, _) in scrut_origin)

        # Check duplicate constructors in arms
        seen_ctors: set[str] = set()
        for arm in expr.arms:
            if arm.ctor in seen_ctors:
                raise ExhaustivenessError(
                    f"Duplicate match arm for constructor {arm.ctor!r}", line
                )
            seen_ctors.add(arm.ctor)

        if isinstance(scrut_ty, EqType):
            raise ProofTypeError(
                "Cannot pattern-match on an Eq(...) proof; use 'subst' or 'j_elim' instead",
                line,
            )

        branches: list[
            tuple[MatchArm, _Kernel.Ctx, dict[str, Expr], tuple[str, ...], str | None]
        ] = []

        # Case 1: Non-indexed inductive type
        if isinstance(scrut_ty, BaseType):
            expected_ctors = {
                cname: arg_tys for cname, arg_tys in SIMPLE_INDUCTIVES[scrut_ty.name]
            }
            for arm in expr.arms:
                if arm.ctor not in expected_ctors:
                    raise ProofTypeError(
                        f"Constructor {arm.ctor!r} does not belong to type {scrut_ty.name!r}",
                        line,
                    )
            missing = [c for c in expected_ctors if c not in seen_ctors]
            if missing:
                raise ExhaustivenessError(
                    f"Non-exhaustive match on {scrut_ty.name}: missing constructor(s) {', '.join(missing)}",
                    line,
                )

            for arm in expr.arms:
                arg_tys = expected_ctors[arm.ctor]
                if len(arm.params) != len(arg_tys):
                    raise ProofTypeError(
                        f"Pattern {arm.ctor!r} expects {len(arg_tys)} binding(s), got {len(arm.params)}",
                        line,
                    )
                fresh_params = tuple(self.fresh(p) for p in arm.params)
                ctor_expr = Ctor(arm.ctor, tuple(Var(fp) for fp in fresh_params))
                refine: dict[str, Expr] = {}
                if scrut_is_free_var:
                    assert isinstance(scrut_elab, Var)
                    refine[scrut_elab.name] = ctor_expr
                bctx = self._apply_refinement(ctx, refine)
                for fp, aty in zip(fresh_params, arg_tys):
                    bctx = self._extend_free(bctx, fp, BaseType(aty), sub_origin)
                as_fresh: str | None = None
                if expr.as_var is not None:
                    as_fresh = self.fresh(expr.as_var)
                    scrut_ref = subst_expr(scrut_elab, refine)
                    bctx = self._extend_free(
                        bctx, as_fresh, EqType(scrut_ty, scrut_ref, ctor_expr)
                    )
                branches.append((arm, bctx, refine, fresh_params, as_fresh))

            return scrut_elab, scrut_ty, branches

        # Case 2: Length-indexed Vec(idx)
        if isinstance(scrut_ty, VecType):
            for arm in expr.arms:
                if arm.ctor not in VEC_CTORS:
                    raise ProofTypeError(
                        f"Constructor {arm.ctor!r} does not belong to Vec", line
                    )
            idx_whnf = self.whnf(scrut_ty.length, ctx.def_env)

            # Subcase 2a: idx is a free Nat variable `n`
            if isinstance(idx_whnf, Var) and idx_whnf.name in ctx.free_vars:
                n_var = idx_whnf.name
                n_origin = ctx.origins.get(n_var, frozenset())
                n_sub_origin = frozenset((i, True) for (i, _) in n_origin)
                missing = [c for c in ("VNil", "VCons") if c not in seen_ctors]
                if missing:
                    raise ExhaustivenessError(
                        f"Non-exhaustive match on Vec({n_var}): missing constructor(s) {', '.join(missing)}",
                        line,
                    )
                for arm in expr.arms:
                    if arm.ctor == "VNil":
                        if arm.params:
                            raise ProofTypeError(
                                f"Pattern 'VNil' expects 0 bindings, got {len(arm.params)}",
                                line,
                            )
                        refine = {n_var: Ctor("Z", ())}
                        if scrut_is_free_var:
                            assert isinstance(scrut_elab, Var)
                            refine[scrut_elab.name] = Ctor("VNil", ())
                        bctx = self._apply_refinement(ctx, refine)
                        as_fresh = None
                        if expr.as_var is not None:
                            as_fresh = self.fresh(expr.as_var)
                            scrut_ref = subst_expr(scrut_elab, refine)
                            bctx = self._extend_free(
                                bctx,
                                as_fresh,
                                EqType(VecType(Ctor("Z", ())), scrut_ref, Ctor("VNil", ())),
                            )
                        branches.append((arm, bctx, refine, (), as_fresh))
                    else:  # VCons(k, h, t)
                        if len(arm.params) != 3:
                            raise ProofTypeError(
                                f"Pattern 'VCons' expects 3 bindings (k, h, t), got {len(arm.params)}",
                                line,
                            )
                        kf, hf, tf = (self.fresh(p) for p in arm.params)
                        ctor_expr = Ctor("VCons", (Var(kf), Var(hf), Var(tf)))
                        refine = {n_var: Ctor("S", (Var(kf),))}
                        if scrut_is_free_var:
                            assert isinstance(scrut_elab, Var)
                            refine[scrut_elab.name] = ctor_expr
                        bctx = self._apply_refinement(ctx, refine)
                        bctx = self._extend_free(
                            bctx, kf, BaseType("Nat"), n_sub_origin | sub_origin
                        )
                        bctx = self._extend_free(bctx, hf, BaseType("Nat"), sub_origin)
                        bctx = self._extend_free(bctx, tf, VecType(Var(kf)), sub_origin)
                        as_fresh = None
                        if expr.as_var is not None:
                            as_fresh = self.fresh(expr.as_var)
                            scrut_ref = subst_expr(scrut_elab, refine)
                            bctx = self._extend_free(
                                bctx,
                                as_fresh,
                                EqType(
                                    VecType(Ctor("S", (Var(kf),))),
                                    scrut_ref,
                                    ctor_expr,
                                ),
                            )
                        branches.append((arm, bctx, refine, (kf, hf, tf), as_fresh))
                return scrut_elab, scrut_ty, branches

            # Subcase 2b: idx is Z -> only VNil is possible
            if isinstance(idx_whnf, Ctor) and idx_whnf.name == "Z":
                if "VNil" not in seen_ctors:
                    raise ExhaustivenessError(
                        "Non-exhaustive match on Vec(Z): missing constructor 'VNil'", line
                    )
                if "VCons" in seen_ctors:
                    raise ProofTypeError(
                        "Unreachable 'VCons' branch when matching on Vec(Z); omit 'VCons'",
                        line,
                    )
                arm = expr.arms[0]
                if arm.params:
                    raise ProofTypeError(
                        f"Pattern 'VNil' expects 0 bindings, got {len(arm.params)}", line
                    )
                refine = {}
                if scrut_is_free_var:
                    assert isinstance(scrut_elab, Var)
                    refine[scrut_elab.name] = Ctor("VNil", ())
                bctx = self._apply_refinement(ctx, refine)
                as_fresh = None
                if expr.as_var is not None:
                    as_fresh = self.fresh(expr.as_var)
                    scrut_ref = subst_expr(scrut_elab, refine)
                    bctx = self._extend_free(
                        bctx,
                        as_fresh,
                        EqType(VecType(Ctor("Z", ())), scrut_ref, Ctor("VNil", ())),
                    )
                branches.append((arm, bctx, refine, (), as_fresh))
                return scrut_elab, scrut_ty, branches

            # Subcase 2c: idx is S(e) -> only VCons is possible
            if isinstance(idx_whnf, Ctor) and idx_whnf.name == "S":
                inner_len = idx_whnf.args[0]
                if "VCons" not in seen_ctors:
                    raise ExhaustivenessError(
                        "Non-exhaustive match on Vec(S(...)): missing constructor 'VCons'",
                        line,
                    )
                if "VNil" in seen_ctors:
                    raise ProofTypeError(
                        "Unreachable 'VNil' branch when matching on Vec(S(...)); omit 'VNil'",
                        line,
                    )
                arm = expr.arms[0]
                if len(arm.params) != 3:
                    raise ProofTypeError(
                        f"Pattern 'VCons' expects 3 bindings (k, h, t), got {len(arm.params)}",
                        line,
                    )
                kf, hf, tf = (self.fresh(p) for p in arm.params)
                ctor_expr = Ctor("VCons", (inner_len, Var(hf), Var(tf)))
                refine = {}
                if scrut_is_free_var:
                    assert isinstance(scrut_elab, Var)
                    refine[scrut_elab.name] = ctor_expr
                bctx = self._apply_refinement(ctx, refine)
                k_origin = (
                    ctx.origins.get(inner_len.name, frozenset())
                    if isinstance(inner_len, Var)
                    else frozenset()
                )
                bctx = self._extend_def(bctx, kf, BaseType("Nat"), inner_len, k_origin)
                bctx = self._extend_free(bctx, hf, BaseType("Nat"), sub_origin)
                bctx = self._extend_free(bctx, tf, VecType(inner_len), sub_origin)
                as_fresh = None
                if expr.as_var is not None:
                    as_fresh = self.fresh(expr.as_var)
                    scrut_ref = subst_expr(scrut_elab, refine)
                    bctx = self._extend_free(
                        bctx,
                        as_fresh,
                        EqType(
                            VecType(Ctor("S", (inner_len,))),
                            scrut_ref,
                            ctor_expr,
                        ),
                    )
                branches.append((arm, bctx, refine, (kf, hf, tf), as_fresh))
                return scrut_elab, scrut_ty, branches

            raise ProofTypeError(
                f"Cannot pattern-match on Vec({format_expr(idx_whnf)}): length index must be "
                f"a free Nat variable or constructor (Z / S(...))",
                line,
            )

        raise ProofTypeError(f"Cannot pattern-match on type {format_type(scrut_ty)}", line)

    def _check_match(
        self,
        ctx: _Kernel.Ctx,
        expr: Match,
        expected: TypeExpr,
        line: int | None,
    ) -> Expr:
        scrut_elab, _scrut_ty, branches = self._prepare_match_branches(ctx, expr, line)
        elab_arms: list[MatchArm] = []
        # Note: in elaborated AST, if as_var is present, all arms must share a single as_var name.
        common_as = self.fresh(expr.as_var) if expr.as_var is not None else None
        for arm, bctx, refine, fresh_params, as_fresh in branches:
            rename: dict[str, Expr] = {
                orig: Var(fp) for orig, fp in zip(arm.params, fresh_params)
            }
            if expr.as_var is not None and as_fresh is not None:
                rename[expr.as_var] = Var(as_fresh)
            body_renamed = subst_expr(arm.body, rename)
            exp_ref = subst_type(expected, refine)
            body_elab = self.check(bctx, body_renamed, exp_ref, line)
            if common_as is not None and as_fresh is not None and as_fresh != common_as:
                body_elab = subst_expr(body_elab, {as_fresh: Var(common_as)})
            elab_arms.append(MatchArm(arm.ctor, fresh_params, body_elab))
        return Match(scrut_elab, common_as, tuple(elab_arms))

    def _infer_match(
        self, ctx: _Kernel.Ctx, expr: Match, line: int | None
    ) -> tuple[Expr, TypeExpr]:
        scrut_elab, _scrut_ty, branches = self._prepare_match_branches(ctx, expr, line)
        elab_arms: list[MatchArm] = []
        common_as = self.fresh(expr.as_var) if expr.as_var is not None else None
        result_ty: TypeExpr | None = None
        for arm, bctx, _refine, fresh_params, as_fresh in branches:
            rename: dict[str, Expr] = {
                orig: Var(fp) for orig, fp in zip(arm.params, fresh_params)
            }
            if expr.as_var is not None and as_fresh is not None:
                rename[expr.as_var] = Var(as_fresh)
            body_renamed = subst_expr(arm.body, rename)
            body_elab, arm_ty = self.infer(bctx, body_renamed, line)
            arm_ty_nf = self.full_nf_type(arm_ty, bctx.def_env)
            local_bound = set(fresh_params)
            if as_fresh is not None:
                local_bound.add(as_fresh)
            escaped = local_bound & free_vars_type(arm_ty_nf)
            if escaped:
                raise ProofTypeError(
                    f"Pattern variable(s) {sorted(escaped)} escape match branch type "
                    f"'{format_type(arm_ty_nf)}'; place match in a typed function body or add a let annotation",
                    line,
                )
            if result_ty is None:
                result_ty = arm_ty_nf
            elif not self.conv_type(result_ty, arm_ty_nf, ctx.def_env):
                raise ProofTypeError(
                    f"Match branches have incompatible types: "
                    f"{format_type(result_ty)} vs {format_type(arm_ty_nf)}",
                    line,
                )
            if common_as is not None and as_fresh is not None and as_fresh != common_as:
                body_elab = subst_expr(body_elab, {as_fresh: Var(common_as)})
            elab_arms.append(MatchArm(arm.ctor, fresh_params, body_elab))
        assert result_ty is not None
        return Match(scrut_elab, common_as, tuple(elab_arms)), result_ty

    # --- Structural Termination Checker ---

    def _verify_termination(
        self, fn_def: FnDef, elab_body: Expr
    ) -> tuple[bool, tuple[int, ...]]:
        """Verify strict lexicographic structural termination on `fn_def`.

        Returns `(is_recursive, dec_params)`. Raises `TerminationError` if
        any self-call could fail to decrease structurally.
        """
        fn_name = fn_def.name
        num_params = len(fn_def.params)

        # Which parameters are inductive data types (eligible for structural decrease)?
        inductive_param_indices: set[int] = set()
        init_origins: dict[str, frozenset[tuple[int, bool]]] = {}
        init_vec_idx: dict[str, str] = {}
        for idx, p in enumerate(fn_def.params):
            if isinstance(p.ty, (BaseType, VecType)):
                inductive_param_indices.add(idx)
                init_origins[p.name] = frozenset({(idx, False)})
            else:
                init_origins[p.name] = frozenset()
            if isinstance(p.ty, VecType) and isinstance(p.ty.length, Var):
                init_vec_idx[p.name] = p.ty.length.name

        # Collect call-site relation rows: for each self-call, list of '<', '=', '?' per param
        call_rows: list[list[str]] = []
        matched_params: set[int] = set()

        def walk_type(
            ty: TypeExpr,
            origins: dict[str, frozenset[tuple[int, bool]]],
            vec_idx: dict[str, str],
        ) -> None:
            if isinstance(ty, BaseType):
                return
            if isinstance(ty, VecType):
                walk_expr(ty.length, origins, vec_idx)
            elif isinstance(ty, EqType):
                walk_type(ty.ty, origins, vec_idx)
                walk_expr(ty.lhs, origins, vec_idx)
                walk_expr(ty.rhs, origins, vec_idx)

        def walk_expr(
            e: Expr,
            origins: dict[str, frozenset[tuple[int, bool]]],
            vec_idx: dict[str, str],
        ) -> None:
            if isinstance(e, Var):
                return
            if isinstance(e, Ctor):
                for a in e.args:
                    walk_expr(a, origins, vec_idx)
                return
            if isinstance(e, Call):
                for a in e.args:
                    walk_expr(a, origins, vec_idx)
                if e.name == fn_name:
                    row: list[str] = []
                    for i in range(num_params):
                        if i not in inductive_param_indices:
                            row.append("?")
                            continue
                        arg = e.args[i]
                        if isinstance(arg, Var):
                            orig = origins.get(arg.name, frozenset())
                            if (i, True) in orig:
                                row.append("<")
                            elif (i, False) in orig:
                                row.append("=")
                            else:
                                row.append("?")
                        else:
                            row.append("?")
                    call_rows.append(row)
                return
            if isinstance(e, Let):
                if e.ann is not None:
                    walk_type(e.ann, origins, vec_idx)
                walk_expr(e.val, origins, vec_idx)
                new_orig = dict(origins)
                new_vec = dict(vec_idx)
                if isinstance(e.val, Var):
                    new_orig[e.name] = origins.get(e.val.name, frozenset())
                    if e.val.name in vec_idx:
                        new_vec[e.name] = vec_idx[e.val.name]
                else:
                    new_orig[e.name] = frozenset()
                    new_vec.pop(e.name, None)
                walk_expr(e.body, new_orig, new_vec)
                return
            if isinstance(e, Match):
                walk_expr(e.scrut, origins, vec_idx)
                scrut_orig = (
                    origins.get(e.scrut.name, frozenset())
                    if isinstance(e.scrut, Var)
                    else frozenset()
                )
                for p_idx, is_strict in scrut_orig:
                    if not is_strict:
                        matched_params.add(p_idx)
                strict_sub = frozenset((i, True) for (i, _) in scrut_orig)
                n_var = (
                    vec_idx.get(e.scrut.name) if isinstance(e.scrut, Var) else None
                )
                n_strict_sub = (
                    frozenset((i, True) for (i, _) in origins.get(n_var, frozenset()))
                    if n_var is not None
                    else frozenset()
                )
                for arm in e.arms:
                    new_orig = dict(origins)
                    new_vec = dict(vec_idx)
                    if arm.ctor == "VCons" and len(arm.params) == 3:
                        k_name, h_name, t_name = arm.params
                        new_orig[k_name] = strict_sub | n_strict_sub
                        new_orig[h_name] = strict_sub
                        new_orig[t_name] = strict_sub
                        new_vec[t_name] = k_name
                    else:
                        for p in arm.params:
                            new_orig[p] = strict_sub
                            new_vec.pop(p, None)
                    if e.as_var is not None:
                        new_orig[e.as_var] = frozenset()
                        new_vec.pop(e.as_var, None)
                    walk_expr(arm.body, new_orig, new_vec)
                return
            if isinstance(e, Refl):
                if e.term is not None:
                    walk_expr(e.term, origins, vec_idx)
                return
            if isinstance(e, Sym):
                walk_expr(e.proof, origins, vec_idx)
                return
            if isinstance(e, Trans):
                walk_expr(e.left, origins, vec_idx)
                walk_expr(e.right, origins, vec_idx)
                return
            if isinstance(e, Cong):
                walk_expr(e.proof, origins, vec_idx)
                new_orig = dict(origins)
                new_orig[e.var] = frozenset()
                new_vec = dict(vec_idx)
                new_vec.pop(e.var, None)
                walk_expr(e.body, new_orig, new_vec)
                return
            if isinstance(e, Subst):
                walk_expr(e.proof, origins, vec_idx)
                walk_expr(e.term, origins, vec_idx)
                new_orig = dict(origins)
                new_orig[e.var] = frozenset()
                new_vec = dict(vec_idx)
                new_vec.pop(e.var, None)
                walk_type(e.motive, new_orig, new_vec)
                return
            if isinstance(e, JElim):
                walk_expr(e.base, origins, vec_idx)
                walk_expr(e.proof, origins, vec_idx)
                new_orig = dict(origins)
                new_orig[e.y_var] = frozenset()
                new_orig[e.q_var] = frozenset()
                new_vec = dict(vec_idx)
                new_vec.pop(e.y_var, None)
                new_vec.pop(e.q_var, None)
                walk_type(e.motive, new_orig, new_vec)
                return

        walk_expr(elab_body, init_origins, init_vec_idx)

        if not call_rows:
            return False, ()

        # Greedy lexicographic structural decrease finder
        remaining = list(range(len(call_rows)))
        used: set[int] = set()
        order: list[int] = []

        while remaining:
            candidates: list[int] = []
            for i in range(num_params):
                if i in used or i not in inductive_param_indices:
                    continue
                rels = [call_rows[r][i] for r in remaining]
                if all(rel in ("<", "=") for rel in rels) and any(
                    rel == "<" for rel in rels
                ):
                    candidates.append(i)
            if not candidates:
                raise TerminationError(
                    f"Function {fn_name!r} failed structural termination check: "
                    f"no parameter (or lexicographic tuple of parameters) strictly decreases "
                    f"at every recursive call",
                    fn_def.line,
                )
            # Prefer a parameter that resolves ALL remaining calls and is directly matched
            best = max(
                candidates,
                key=lambda idx: (
                    sum(1 for r in remaining if call_rows[r][idx] == "<"),
                    1 if idx in matched_params else 0,
                    -idx,
                ),
            )
            order.append(best)
            used.add(best)
            remaining = [r for r in remaining if call_rows[r][best] != "<"]

        return True, tuple(order)

    # --- Top-Level Function Checking ---

    def check_fn(self, fn_def: FnDef) -> CheckedFn:
        if fn_def.name in self.funcs:
            raise RedefinitionError(
                f"Function {fn_def.name!r} is already defined", fn_def.line
            )
        if fn_def.name in RESERVED_NAMES:
            raise RedefinitionError(
                f"Cannot define function with reserved name {fn_def.name!r}", fn_def.line
            )

        # Check signature well-formedness using ONLY previously defined functions
        sig_ctx = self._empty_ctx()
        elab_params: list[Param] = []
        for idx, p in enumerate(fn_def.params):
            pty_elab = self.check_type(sig_ctx, p.ty, fn_def.line)
            elab_params.append(Param(p.name, pty_elab))
            origin = (
                frozenset({(idx, False)})
                if isinstance(pty_elab, (BaseType, VecType))
                else frozenset()
            )
            sig_ctx = self._extend_free(sig_ctx, p.name, pty_elab, origin)
        ret_elab = self.check_type(sig_ctx, fn_def.ret_ty, fn_def.line)
        elab_sig = FnSignature(fn_def.name, tuple(elab_params), ret_elab)

        # Register signature (without body) so self-calls can be type-checked
        self.funcs[fn_def.name] = CheckedFn(elab_sig, None, False, ())
        try:
            elab_body = self.check(sig_ctx, fn_def.body, ret_elab, fn_def.line)
            is_rec, dec_params = self._verify_termination(
                FnDef(fn_def.name, elab_sig.params, elab_sig.ret_ty, elab_body, fn_def.line),
                elab_body,
            )
        except Exception:
            self.funcs.pop(fn_def.name, None)
            raise

        checked = CheckedFn(elab_sig, elab_body, is_rec, dec_params)
        self.funcs[fn_def.name] = checked
        return checked

    def check_signature_well_formed(self, sig: FnSignature) -> FnSignature:
        ctx = self._empty_ctx()
        elab_params: list[Param] = []
        for p in sig.params:
            pty = self.check_type(ctx, p.ty, None)
            elab_params.append(Param(p.name, pty))
            ctx = self._extend_free(ctx, p.name, pty)
        ret = self.check_type(ctx, sig.ret_ty, None)
        return FnSignature(sig.name, tuple(elab_params), ret)

    def signatures_match(self, actual: FnSignature, expected: FnSignature) -> bool:
        """Check alpha-equivalent, definitionally equal dependent function signatures."""
        if actual.name != expected.name:
            return False
        if len(actual.params) != len(expected.params):
            return False
        sub_a: dict[str, Expr] = {}
        sub_e: dict[str, Expr] = {}
        for pa, pe in zip(actual.params, expected.params):
            ta = subst_type(pa.ty, sub_a)
            te = subst_type(pe.ty, sub_e)
            if not self.conv_type(ta, te, {}):
                return False
            fv = Var(self.fresh(pe.name))
            sub_a[pa.name] = fv
            sub_e[pe.name] = fv
        ra = subst_type(actual.ret_ty, sub_a)
        re = subst_type(expected.ret_ty, sub_e)
        return self.conv_type(ra, re, {})


# ---------------------------------------------------------------------------
# Public Kernel Entrypoints
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckedProgram:
    funcs: dict[str, CheckedFn]
    order: tuple[str, ...]


def typecheck_program(source: str, max_reductions: int = 50_000) -> CheckedProgram:
    """Parse and strictly type-/termination-check a PotetoProof program."""
    prog = parse(source)
    kernel = _Kernel(max_reductions=max_reductions)
    order: list[str] = []
    for fn_def in prog.defs:
        kernel.check_fn(fn_def)
        order.append(fn_def.name)
    return CheckedProgram(dict(kernel.funcs), tuple(order))


def normalize_expr(
    source: str, expr_source: str, max_reductions: int = 50_000
) -> Expr:
    """Typecheck `source`, then typecheck and fully normalize `expr_source`."""
    prog = parse(source)
    kernel = _Kernel(max_reductions=max_reductions)
    for fn_def in prog.defs:
        kernel.check_fn(fn_def)
    expr = parse_expr_str(expr_source)
    elab, _ty = kernel.infer(kernel._empty_ctx(), expr, None)
    return kernel.full_nf(elab, {})


def evaluate_proof(
    prelude_source: str,
    target_signature: str | Sequence[str],
    submitted_source: str,
    max_reductions: int = 50_000,
) -> dict[str, Any]:
    """Verify a submitted PotetoProof program against a prelude & target signature(s).

    Soundness contract:
      1. Prelude functions are parsed & checked first; submitted code CANNOT
         redefine or shadow any prelude function (`RedefinitionError`).
      2. Every submitted `fn` is checked for strict dependent typing,
         exhaustive pattern matching, and lexicographic structural termination.
      3. Every required target signature must be defined in `submitted_source`
         with an alpha-equivalent, definitionally equal dependent type.

    Returns a Study 01/02-compatible evaluation dict:
      `passed`, `num_passed`, `num_total`, `error_type`, `error_message`, `first_failure`.
    """
    if isinstance(target_signature, str):
        target_sig_strs: list[str] = [target_signature]
    else:
        target_sig_strs = list(target_signature)

    num_total = len(target_sig_strs)

    kernel = _Kernel(max_reductions=max_reductions)

    # 1. Check trusted prelude
    prelude_prog = parse(prelude_source)
    prelude_names: set[str] = set()
    for fn_def in prelude_prog.defs:
        kernel.check_fn(fn_def)
        prelude_names.add(fn_def.name)

    # 2. Parse target signatures upfront (in prelude + later submitted scope)
    raw_target_sigs = [parse_signature(s) for s in target_sig_strs]

    # 3. Parse & check submitted source
    try:
        sub_prog = parse(submitted_source)
        submitted_names: set[str] = set()
        for fn_def in sub_prog.defs:
            if fn_def.name in prelude_names:
                raise RedefinitionError(
                    f"Cannot redefine or shadow prelude function {fn_def.name!r}",
                    fn_def.line,
                )
            kernel.check_fn(fn_def)
            submitted_names.add(fn_def.name)
    except PotetoProofError as err:
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": num_total,
            "error_type": type(err).__name__,
            "error_message": str(err),
            "first_failure": {
                "check": "kernel",
                "error_type": type(err).__name__,
                "error_message": str(err),
            },
        }

    # 4. Verify each required target signature against submitted definitions
    num_passed = 0
    first_failure: dict[str, Any] | None = None

    for idx, (sig_str, raw_sig) in enumerate(zip(target_sig_strs, raw_target_sigs)):
        try:
            expected_sig = kernel.check_signature_well_formed(raw_sig)
        except PotetoProofError as err:
            # Target signature mentions a submitted function that wasn't defined or has wrong type
            err_msg = f"Target signature #{idx} ({raw_sig.name!r}) could not be resolved: {err}"
            if first_failure is None:
                first_failure = {
                    "check": "signature",
                    "target_index": idx,
                    "target": sig_str,
                    "error_type": "SignatureError",
                    "error_message": err_msg,
                }
            continue

        if expected_sig.name not in submitted_names:
            err_msg = (
                f"Required definition {expected_sig.name!r} is missing from submission "
                f"(expected: {format_signature(expected_sig)})"
            )
            if first_failure is None:
                first_failure = {
                    "check": "signature",
                    "target_index": idx,
                    "target": sig_str,
                    "error_type": "SignatureError",
                    "error_message": err_msg,
                }
            continue

        actual_sig = kernel.funcs[expected_sig.name].sig
        if kernel.signatures_match(actual_sig, expected_sig):
            num_passed += 1
        elif first_failure is None:
            err_msg = (
                f"Signature mismatch for {expected_sig.name!r}: "
                f"expected `{format_signature(expected_sig)}`, "
                f"got `{format_signature(actual_sig)}`"
            )
            first_failure = {
                "check": "signature",
                "target_index": idx,
                "target": sig_str,
                "error_type": "SignatureError",
                "error_message": err_msg,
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
    "PotetoProofError",
    "ParseError",
    "PotetoProofParseError",
    "ProofTypeError",
    "PotetoProofTypeError",
    "ExhaustivenessError",
    "TerminationError",
    "RedefinitionError",
    "SignatureError",
    "ReductionLimitError",
    "TypeExpr",
    "BaseType",
    "VecType",
    "EqType",
    "Expr",
    "Var",
    "Ctor",
    "Call",
    "Let",
    "MatchArm",
    "Match",
    "Refl",
    "Sym",
    "Trans",
    "Cong",
    "Subst",
    "JElim",
    "Param",
    "FnSignature",
    "FnDef",
    "Program",
    "CheckedFn",
    "CheckedProgram",
    "format_type",
    "format_expr",
    "format_signature",
    "parse",
    "parse_signature",
    "parse_expr_str",
    "typecheck_program",
    "normalize_expr",
    "evaluate_proof",
]
