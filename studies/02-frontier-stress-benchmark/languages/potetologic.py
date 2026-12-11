"""PotetoLogic: A novel-syntax pure relational & backtracking logic programming engine.

Computation occurs strictly via facts, Horn rules, unification (with occurs check),
SLD-resolution backtracking search, explicit grounded arithmetic (`calc`), cut (`cut`),
negation-as-failure (`not`), list membership (`in_list`), integer range generation
(`range_gen`), solution collection (`collect`), and list length (`len_list`).
There are NO loops, NO mutable variables, and NO imperative statements.

Public API:
  - tokenize(source)
  - parse(source)
  - run_query_first(source, pred_name="solve", input_args=(), max_steps=200_000, max_depth=1000)
  - run_query_first_with_stats(source, pred_name="solve", input_args=(), max_steps=200_000, max_depth=1000)
  - run_query_all(source, pred_name="solve", input_args=(), max_steps=200_000, max_depth=1000, limit=1000)
  - evaluate_tests(source, tests, func_name="solve", max_steps=200_000, max_depth=1000)
  - strict_equal(a, b)
"""

from __future__ import annotations

import copy
import math
import re
import sys
from dataclasses import dataclass
from typing import Any, Iterator, Sequence


# =============================================================================
# Exceptions
# =============================================================================


class PotetoLogicError(Exception):
    """Base exception for all PotetoLogic errors."""


class PotetoLogicSyntaxError(PotetoLogicError):
    """Lexing or parsing error in PotetoLogic source."""


class PotetoLogicRuntimeError(PotetoLogicError):
    """Runtime error during SLD-resolution."""


class PotetoLogicNoSolutionError(PotetoLogicRuntimeError):
    """Raised when a query has zero solutions."""


class PotetoLogicStepLimitError(PotetoLogicRuntimeError):
    """Raised when search exceeds the maximum inference step limit."""


class PotetoLogicDepthError(PotetoLogicRuntimeError):
    """Raised when recursion depth exceeds the maximum allowed depth."""


class PotetoLogicEvalError(PotetoLogicRuntimeError):
    """Raised when an arithmetic expression is invalid, ungrounded, or divides by zero."""


class PotetoLogicPredicateError(PotetoLogicRuntimeError):
    """Raised when a queried predicate is not defined in the program."""


# =============================================================================
# Terms & AST
# =============================================================================


class Term:
    """Base class for PotetoLogic terms."""


@dataclass(frozen=True, slots=True)
class Var(Term):
    """Syntactic logic variable (`?X`, `?_`)."""
    name: str


@dataclass(frozen=True, slots=True)
class LogicVar(Term):
    """Runtime instantiated logic variable with a unique integer ID."""
    vid: int
    name: str


@dataclass(frozen=True, slots=True)
class Atom(Term):
    """Symbolic atom (`red`, `none`, `ok`)."""
    name: str


@dataclass(frozen=True, slots=True)
class IntTerm(Term):
    """Integer literal term."""
    value: int


@dataclass(frozen=True, slots=True)
class StrTerm(Term):
    """String literal term."""
    value: str


@dataclass(frozen=True, slots=True)
class NilTerm(Term):
    """Empty list `{}`."""


NIL = NilTerm()


@dataclass(frozen=True, slots=True)
class Cons(Term):
    """List cons cell `{head :: tail}`."""
    head: Term
    tail: Term


@dataclass(frozen=True, slots=True)
class Compound(Term):
    """Compound term `functor[arg1 | arg2 | ...]`."""
    functor: str
    args: tuple[Term, ...]


@dataclass(frozen=True, slots=True)
class ConjGoal(Term):
    """Conjunction of goals (used inside `not[...]` and `collect[...]`)."""
    goals: tuple[Term, ...]


@dataclass(frozen=True, slots=True)
class Clause:
    """Fact (empty body) or Horn rule (`head <= g1 & g2 ...`)."""
    head_name: str
    head_args: tuple[Term, ...]
    body: tuple[Term, ...]
    line: int = 0


@dataclass(frozen=True)
class Program:
    clauses: tuple[Clause, ...]
    by_pred: dict[tuple[str, int], tuple[Clause, ...]]


@dataclass(frozen=True, slots=True)
class UnboundVar:
    """Sentinel returned by `to_python` if an answer contains an unbound variable."""
    name: str

    def __repr__(self) -> str:
        return f"?{self.name}"


# =============================================================================
# Lexer
# =============================================================================


@dataclass(frozen=True, slots=True)
class Token:
    kind: str
    value: Any
    line: int
    col: int


_ATOM_RE = re.compile(r"^[a-z][a-zA-Z0-9_]*$")


def tokenize(source: str) -> list[Token]:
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

        # Line comment: -- to end of line
        if ch == "-" and i + 1 < n and source[i + 1] == "-":
            i += 2
            col += 2
            while i < n and source[i] != "\n":
                i += 1
                col += 1
            continue

        # Two-character operators
        if ch == "<" and i + 1 < n and source[i + 1] == "=":
            tokens.append(Token("ARROW", "<=", line, col))
            i += 2
            col += 2
            continue
        if ch == ":" and i + 1 < n and source[i + 1] == ":":
            tokens.append(Token("CONS", "::", line, col))
            i += 2
            col += 2
            continue

        # Single-character punctuation
        single_map = {
            "|": "PIPE",
            "&": "AMP",
            ".": "DOT",
            "[": "LBRACK",
            "]": "RBRACK",
            "{": "LBRACE",
            "}": "RBRACE",
            "(": "LPAREN",
            ")": "RPAREN",
        }
        if ch in single_map:
            tokens.append(Token(single_map[ch], ch, line, col))
            i += 1
            col += 1
            continue

        # Logic variable: ?Name or ?_
        if ch == "?":
            start_col = col
            i += 1
            col += 1
            start = i
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
                col += 1
            if i == start:
                raise PotetoLogicSyntaxError(
                    f"Line {line}, col {start_col}: expected variable name after '?'"
                )
            tokens.append(Token("VAR", source[start:i], line, start_col))
            continue

        # Integer literal: optional leading '-' followed by digits
        if ch.isdigit() or (ch == "-" and i + 1 < n and source[i + 1].isdigit()):
            start_col = col
            start = i
            if ch == "-":
                i += 1
                col += 1
            while i < n and source[i].isdigit():
                i += 1
                col += 1
            tokens.append(Token("INT", int(source[start:i]), line, start_col))
            continue

        # String literal: "..."
        if ch == '"':
            start_line, start_col = line, col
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
                    raise PotetoLogicSyntaxError(
                        f"Line {start_line}, col {start_col}: unterminated string literal"
                    )
                if c == "\\":
                    i += 1
                    col += 1
                    if i >= n:
                        raise PotetoLogicSyntaxError(
                            f"Line {start_line}, col {start_col}: unterminated escape sequence"
                        )
                    esc = source[i]
                    esc_map = {
                        "n": "\n",
                        "t": "\t",
                        "r": "\r",
                        "\\": "\\",
                        '"': '"',
                    }
                    if esc in esc_map:
                        chars.append(esc_map[esc])
                    else:
                        chars.append(esc)
                    i += 1
                    col += 1
                else:
                    chars.append(c)
                    i += 1
                    col += 1
            if not closed:
                raise PotetoLogicSyntaxError(
                    f"Line {start_line}, col {start_col}: unterminated string literal"
                )
            tokens.append(Token("STR", "".join(chars), start_line, start_col))
            continue

        # Atom: [a-z][a-zA-Z0-9_]*
        if "a" <= ch <= "z":
            start_col = col
            start = i
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
                col += 1
            tokens.append(Token("ATOM", source[start:i], line, start_col))
            continue

        raise PotetoLogicSyntaxError(
            f"Line {line}, col {col}: unexpected character {ch!r}"
        )

    tokens.append(Token("EOF", None, line, col))
    return tokens


# =============================================================================
# Parser
# =============================================================================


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
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def expect(self, kind: str, desc: str | None = None) -> Token:
        tok = self.peek()
        if tok.kind != kind:
            expected = desc or kind
            raise PotetoLogicSyntaxError(
                f"Line {tok.line}, col {tok.col}: expected {expected}, got {tok.kind} ({tok.value!r})"
            )
        return self.advance()

    def parse_program(self) -> Program:
        clauses: list[Clause] = []
        while self.peek().kind != "EOF":
            clauses.append(self.parse_clause())
        by_pred: dict[tuple[str, int], list[Clause]] = {}
        for c in clauses:
            key = (c.head_name, len(c.head_args))
            by_pred.setdefault(key, []).append(c)
        frozen_index = {k: tuple(v) for k, v in by_pred.items()}
        return Program(clauses=tuple(clauses), by_pred=frozen_index)

    def parse_clause(self) -> Clause:
        kw = self.expect("ATOM", "'fact' or 'rule'")
        if kw.value == "fact":
            head_name, head_args = self.parse_head()
            self.expect("DOT", "'.'")
            return Clause(head_name=head_name, head_args=head_args, body=(), line=kw.line)
        if kw.value == "rule":
            head_name, head_args = self.parse_head()
            self.expect("ARROW", "'<='")
            body = self.parse_goal_seq()
            self.expect("DOT", "'.'")
            return Clause(head_name=head_name, head_args=head_args, body=body, line=kw.line)
        raise PotetoLogicSyntaxError(
            f"Line {kw.line}, col {kw.col}: expected 'fact' or 'rule', got {kw.value!r}"
        )

    def parse_head(self) -> tuple[str, tuple[Term, ...]]:
        name_tok = self.expect("ATOM", "predicate name")
        if self.peek().kind == "LBRACK":
            args = self.parse_arg_list()
            return name_tok.value, args
        return name_tok.value, ()

    def parse_arg_list(self) -> tuple[Term, ...]:
        self.expect("LBRACK", "'['")
        args: list[Term] = []
        if self.peek().kind != "RBRACK":
            args.append(self.parse_term())
            while self.peek().kind == "PIPE":
                self.advance()
                args.append(self.parse_term())
        self.expect("RBRACK", "']'")
        return tuple(args)

    def parse_goal_seq(self) -> tuple[Term, ...]:
        goals: list[Term] = []
        goals.extend(self.parse_goal_unit())
        while self.peek().kind == "AMP":
            self.advance()
            goals.extend(self.parse_goal_unit())
        return tuple(goals)

    def parse_goal_unit(self) -> tuple[Term, ...]:
        tok = self.peek()
        if tok.kind == "LPAREN":
            self.advance()
            inner = self.parse_goal_seq()
            self.expect("RPAREN", "')'")
            return inner
        if tok.kind != "ATOM":
            raise PotetoLogicSyntaxError(
                f"Line {tok.line}, col {tok.col}: expected goal predicate, got {tok.kind} ({tok.value!r})"
            )
        name = self.advance().value
        if self.peek().kind != "LBRACK":
            return (Compound(name, ()),)

        # Special built-in goal forms that take a subgoal (possibly conjunction)
        if name == "not":
            self.advance()  # consume '['
            subgoals = self.parse_goal_seq()
            self.expect("RBRACK", "']'")
            return (Compound("not", (ConjGoal(subgoals),)),)
        if name == "collect":
            self.advance()  # consume '['
            template = self.parse_term()
            self.expect("PIPE", "'|'")
            subgoals = self.parse_goal_seq()
            self.expect("PIPE", "'|'")
            out_list = self.parse_term()
            self.expect("RBRACK", "']'")
            return (Compound("collect", (template, ConjGoal(subgoals), out_list)),)

        args = self.parse_arg_list()
        return (Compound(name, args),)

    def parse_term(self) -> Term:
        tok = self.peek()
        if tok.kind == "VAR":
            self.advance()
            return Var(tok.value)
        if tok.kind == "INT":
            self.advance()
            return IntTerm(tok.value)
        if tok.kind == "STR":
            self.advance()
            return StrTerm(tok.value)
        if tok.kind == "ATOM":
            self.advance()
            if self.peek().kind == "LBRACK":
                args = self.parse_arg_list()
                if not args:
                    return Atom(tok.value)
                return Compound(tok.value, args)
            return Atom(tok.value)
        if tok.kind == "LBRACE":
            return self.parse_list()
        raise PotetoLogicSyntaxError(
            f"Line {tok.line}, col {tok.col}: expected term, got {tok.kind} ({tok.value!r})"
        )

    def parse_list(self) -> Term:
        self.expect("LBRACE", "'{'")
        if self.peek().kind == "RBRACE":
            self.advance()
            return NIL
        elems: list[Term] = [self.parse_term()]
        while self.peek().kind == "PIPE":
            self.advance()
            elems.append(self.parse_term())
        tail: Term = NIL
        if self.peek().kind == "CONS":
            self.advance()
            tail = self.parse_term()
        self.expect("RBRACE", "'}'")
        res = tail
        for elem in reversed(elems):
            res = Cons(elem, res)
        return res


def parse(source: str) -> Program:
    """Lex and parse PotetoLogic source into a Program."""
    tokens = tokenize(source)
    return _Parser(tokens).parse_program()


# =============================================================================
# Python <-> PotetoLogic Term Conversion
# =============================================================================


def from_python(value: Any) -> Term:
    """Convert a Python value into a ground PotetoLogic term."""
    if isinstance(value, Term):
        return value
    if isinstance(value, bool):
        return Atom("true" if value else "false")
    if isinstance(value, int):
        return IntTerm(value)
    if isinstance(value, str):
        if _ATOM_RE.match(value):
            return Atom(value)
        return StrTerm(value)
    if isinstance(value, (list, tuple)):
        res: Term = NIL
        for item in reversed(value):
            res = Cons(from_python(item), res)
        return res
    if value is None:
        return Atom("none")
    raise PotetoLogicRuntimeError(f"Unsupported input type for PotetoLogic: {type(value).__name__}")


def to_python(term: Term) -> Any:
    """Convert a resolved PotetoLogic term into Python primitives."""
    if isinstance(term, IntTerm):
        return term.value
    if isinstance(term, Atom):
        return term.name
    if isinstance(term, StrTerm):
        return term.value
    if isinstance(term, NilTerm):
        return []
    if isinstance(term, Cons):
        items: list[Any] = []
        curr: Term = term
        while isinstance(curr, Cons):
            items.append(to_python(curr.head))
            curr = curr.tail
        if isinstance(curr, NilTerm):
            return items
        # Improper list
        return ("cons", items, to_python(curr))
    if isinstance(term, Compound):
        return (term.functor, tuple(to_python(a) for a in term.args))
    if isinstance(term, (LogicVar, Var)):
        return UnboundVar(term.name)
    raise PotetoLogicRuntimeError(f"Cannot convert term to Python: {term!r}")


# =============================================================================
# SLD-Resolution Engine
# =============================================================================


_BUILTINS = frozenset({
    ("eq", 2),
    ("neq", 2),
    ("calc", 2),
    ("lt", 2),
    ("le", 2),
    ("gt", 2),
    ("ge", 2),
    ("not", 1),
    ("cut", 0),
    ("in_list", 2),
    ("range_gen", 3),
    ("collect", 3),
    ("len_list", 2),
})


class _Engine:
    def __init__(self, program: Program, max_steps: int = 200_000, max_depth: int = 1000) -> None:
        self.program = program
        self.max_steps = max_steps
        self.max_depth = max_depth
        self.steps = 0
        self.next_vid = 1
        self.bindings: dict[int, Term] = {}
        self.trail: list[int] = []

    def tick(self) -> None:
        self.steps += 1
        if self.steps > self.max_steps:
            raise PotetoLogicStepLimitError(
                f"Search exceeded step limit of {self.max_steps}"
            )

    def fresh_var(self, name: str = "_") -> LogicVar:
        vid = self.next_vid
        self.next_vid += 1
        return LogicVar(vid, name)

    def deref(self, term: Term) -> Term:
        while isinstance(term, LogicVar) and term.vid in self.bindings:
            term = self.bindings[term.vid]
        return term

    def undo(self, mark: int) -> None:
        trail = self.trail
        bindings = self.bindings
        while len(trail) > mark:
            del bindings[trail.pop()]

    def occurs(self, vid: int, term: Term) -> bool:
        term = self.deref(term)
        if isinstance(term, LogicVar):
            return term.vid == vid
        if isinstance(term, Cons):
            return self.occurs(vid, term.head) or self.occurs(vid, term.tail)
        if isinstance(term, Compound):
            return any(self.occurs(vid, a) for a in term.args)
        return False

    def unify(self, a: Term, b: Term) -> bool:
        a = self.deref(a)
        b = self.deref(b)
        if a == b:
            return True
        if isinstance(a, LogicVar):
            if self.occurs(a.vid, b):
                return False
            self.bindings[a.vid] = b
            self.trail.append(a.vid)
            return True
        if isinstance(b, LogicVar):
            if self.occurs(b.vid, a):
                return False
            self.bindings[b.vid] = a
            self.trail.append(b.vid)
            return True
        if isinstance(a, Cons) and isinstance(b, Cons):
            return self.unify(a.head, b.head) and self.unify(a.tail, b.tail)
        if isinstance(a, Compound) and isinstance(b, Compound):
            if a.functor != b.functor or len(a.args) != len(b.args):
                return False
            for x, y in zip(a.args, b.args):
                if not self.unify(x, y):
                    return False
            return True
        return False

    def resolve_deep(self, term: Term, copy_unbound: dict[int, LogicVar] | None = None) -> Term:
        """Fully dereference a term. If `copy_unbound` is provided, replace unbound vars with fresh copies."""
        term = self.deref(term)
        if isinstance(term, LogicVar):
            if copy_unbound is not None:
                if term.vid not in copy_unbound:
                    copy_unbound[term.vid] = self.fresh_var(term.name)
                return copy_unbound[term.vid]
            return term
        if isinstance(term, Cons):
            return Cons(
                self.resolve_deep(term.head, copy_unbound),
                self.resolve_deep(term.tail, copy_unbound),
            )
        if isinstance(term, Compound):
            return Compound(
                term.functor,
                tuple(self.resolve_deep(a, copy_unbound) for a in term.args),
            )
        if isinstance(term, ConjGoal):
            return ConjGoal(
                tuple(self.resolve_deep(g, copy_unbound) for g in term.goals)
            )
        return term

    def is_ground(self, term: Term) -> bool:
        term = self.deref(term)
        if isinstance(term, LogicVar):
            return False
        if isinstance(term, Cons):
            return self.is_ground(term.head) and self.is_ground(term.tail)
        if isinstance(term, Compound):
            return all(self.is_ground(a) for a in term.args)
        return True

    def rename_term(self, term: Term, var_map: dict[str, LogicVar]) -> Term:
        if isinstance(term, Var):
            if term.name == "_":
                return self.fresh_var("_")
            if term.name not in var_map:
                var_map[term.name] = self.fresh_var(term.name)
            return var_map[term.name]
        if isinstance(term, Cons):
            return Cons(
                self.rename_term(term.head, var_map),
                self.rename_term(term.tail, var_map),
            )
        if isinstance(term, Compound):
            return Compound(
                term.functor,
                tuple(self.rename_term(a, var_map) for a in term.args),
            )
        if isinstance(term, ConjGoal):
            return ConjGoal(
                tuple(self.rename_term(g, var_map) for g in term.goals)
            )
        return term

    def eval_arith(self, expr: Term) -> int:
        expr = self.deref(expr)
        if isinstance(expr, IntTerm):
            return expr.value
        if isinstance(expr, LogicVar):
            raise PotetoLogicEvalError(
                f"Ungrounded variable '?{expr.name}' in arithmetic expression"
            )
        if isinstance(expr, Compound):
            fn = expr.functor
            args = expr.args
            if fn == "add" and len(args) == 2:
                return self.eval_arith(args[0]) + self.eval_arith(args[1])
            if fn == "sub" and len(args) == 2:
                return self.eval_arith(args[0]) - self.eval_arith(args[1])
            if fn == "mul" and len(args) == 2:
                return self.eval_arith(args[0]) * self.eval_arith(args[1])
            if fn == "div" and len(args) == 2:
                a = self.eval_arith(args[0])
                b = self.eval_arith(args[1])
                if b == 0:
                    raise PotetoLogicEvalError("Division by zero in div")
                return a // b
            if fn == "rem" and len(args) == 2:
                a = self.eval_arith(args[0])
                b = self.eval_arith(args[1])
                if b == 0:
                    raise PotetoLogicEvalError("Division by zero in rem")
                return a % b
            if fn == "abs" and len(args) == 1:
                return abs(self.eval_arith(args[0]))
            if fn == "neg" and len(args) == 1:
                return -self.eval_arith(args[0])
            if fn == "min" and len(args) == 2:
                return min(self.eval_arith(args[0]), self.eval_arith(args[1]))
            if fn == "max" and len(args) == 2:
                return max(self.eval_arith(args[0]), self.eval_arith(args[1]))
            raise PotetoLogicEvalError(
                f"Unsupported arithmetic operator '{fn}/{len(args)}'"
            )
        raise PotetoLogicEvalError(
            f"Expected integer or arithmetic expression, got {expr!r}"
        )

    def solve_goals(
        self,
        goals: tuple[Term, ...],
        idx: int,
        cut_box: list[int],
        depth: int,
    ) -> Iterator[None]:
        if idx >= len(goals):
            yield
            return

        goal = goals[idx]
        if isinstance(goal, Compound) and goal.functor == "cut" and len(goal.args) == 0:
            self.tick()
            if idx > cut_box[0]:
                cut_box[0] = idx
            yield from self.solve_goals(goals, idx + 1, cut_box, depth)
            return

        for _ in self.solve_single(goal, depth):
            yield from self.solve_goals(goals, idx + 1, cut_box, depth)
            if cut_box[0] > idx:
                return

    def solve_single(self, goal: Term, depth: int) -> Iterator[None]:
        self.tick()
        goal = self.deref(goal)
        if isinstance(goal, Atom):
            name = goal.name
            args: tuple[Term, ...] = ()
        elif isinstance(goal, Compound):
            name = goal.functor
            args = goal.args
        elif isinstance(goal, ConjGoal):
            sub_cut = [-1]
            yield from self.solve_goals(goal.goals, 0, sub_cut, depth)
            return
        else:
            raise PotetoLogicRuntimeError(f"Invalid goal: {goal!r}")

        arity = len(args)

        # ---- Built-ins ----
        if name == "eq" and arity == 2:
            mark = len(self.trail)
            if self.unify(args[0], args[1]):
                try:
                    yield
                finally:
                    self.undo(mark)
            else:
                self.undo(mark)
            return

        if name == "neq" and arity == 2:
            if not self.is_ground(args[0]) or not self.is_ground(args[1]):
                return
            a = self.resolve_deep(args[0])
            b = self.resolve_deep(args[1])
            if a != b:
                yield
            return

        if name == "calc" and arity == 2:
            val = self.eval_arith(args[1])
            mark = len(self.trail)
            if self.unify(args[0], IntTerm(val)):
                try:
                    yield
                finally:
                    self.undo(mark)
            else:
                self.undo(mark)
            return

        if name in ("lt", "le", "gt", "ge") and arity == 2:
            a_val = self.eval_arith(args[0])
            b_val = self.eval_arith(args[1])
            ok = (
                (a_val < b_val) if name == "lt" else
                (a_val <= b_val) if name == "le" else
                (a_val > b_val) if name == "gt" else
                (a_val >= b_val)
            )
            if ok:
                yield
            return

        if name == "not" and arity == 1:
            sub = args[0]
            subgoals = sub.goals if isinstance(sub, ConjGoal) else (sub,)
            sub_cut = [-1]
            mark = len(self.trail)
            gen = self.solve_goals(subgoals, 0, sub_cut, depth + 1)
            found = False
            try:
                next(gen)
                found = True
            except StopIteration:
                found = False
            finally:
                gen.close()
                self.undo(mark)
            if not found:
                yield
            return

        if name == "in_list" and arity == 2:
            elem = args[0]
            curr = self.deref(args[1])
            while isinstance(curr, Cons):
                self.tick()
                mark = len(self.trail)
                if self.unify(elem, curr.head):
                    try:
                        yield
                    finally:
                        self.undo(mark)
                else:
                    self.undo(mark)
                curr = self.deref(curr.tail)
            return

        if name == "range_gen" and arity == 3:
            target = self.deref(args[0])
            lo = self.eval_arith(args[1])
            hi = self.eval_arith(args[2])
            if lo > hi:
                return
            if isinstance(target, IntTerm):
                if lo <= target.value <= hi:
                    yield
                return
            if not isinstance(target, LogicVar):
                return
            for v in range(lo, hi + 1):
                self.tick()
                mark = len(self.trail)
                if self.unify(args[0], IntTerm(v)):
                    try:
                        yield
                    finally:
                        self.undo(mark)
                else:
                    self.undo(mark)
            return

        if name == "collect" and arity == 3:
            template = args[0]
            sub = args[1]
            out_arg = args[2]
            subgoals = sub.goals if isinstance(sub, ConjGoal) else (sub,)
            sub_cut = [-1]
            collected: list[Term] = []
            mark = len(self.trail)
            gen = self.solve_goals(subgoals, 0, sub_cut, depth + 1)
            try:
                for _ in gen:
                    collected.append(self.resolve_deep(template, copy_unbound={}))
            finally:
                gen.close()
                self.undo(mark)
            result_list: Term = NIL
            for item in reversed(collected):
                result_list = Cons(item, result_list)
            mark2 = len(self.trail)
            if self.unify(out_arg, result_list):
                try:
                    yield
                finally:
                    self.undo(mark2)
            else:
                self.undo(mark2)
            return

        if name == "len_list" and arity == 2:
            curr = self.deref(args[0])
            count = 0
            while isinstance(curr, Cons):
                count += 1
                curr = self.deref(curr.tail)
            if not isinstance(curr, NilTerm):
                return
            mark = len(self.trail)
            if self.unify(args[1], IntTerm(count)):
                try:
                    yield
                finally:
                    self.undo(mark)
            else:
                self.undo(mark)
            return

        # ---- User-defined predicates ----
        if depth >= self.max_depth:
            raise PotetoLogicDepthError(
                f"Maximum recursion depth ({self.max_depth}) exceeded"
            )

        clauses = self.program.by_pred.get((name, arity))
        if not clauses:
            return

        my_cut = [-1]
        for clause in clauses:
            self.tick()
            var_map: dict[str, LogicVar] = {}
            head_args = tuple(self.rename_term(t, var_map) for t in clause.head_args)
            mark = len(self.trail)
            matched = True
            for g_arg, h_arg in zip(args, head_args):
                if not self.unify(g_arg, h_arg):
                    matched = False
                    break
            if not matched:
                self.undo(mark)
                continue
            body_goals = tuple(self.rename_term(g, var_map) for g in clause.body)
            try:
                yield from self.solve_goals(body_goals, 0, my_cut, depth + 1)
            finally:
                self.undo(mark)
            if my_cut[0] >= 0:
                return


# =============================================================================
# Public Execution & Evaluation API
# =============================================================================


def _run_parsed_first(
    program: Program,
    pred_name: str,
    input_args: Sequence[Any],
    max_steps: int = 200_000,
    max_depth: int = 1000,
) -> tuple[Any, int]:
    arity = len(input_args) + 1
    if (pred_name, arity) not in program.by_pred:
        raise PotetoLogicPredicateError(
            f"Predicate '{pred_name}/{arity}' is not defined"
        )

    needed_limit = max_depth * 6 + 1000
    old_limit = sys.getrecursionlimit()
    raised_limit = False
    if old_limit < needed_limit:
        sys.setrecursionlimit(needed_limit)
        raised_limit = True

    try:
        engine = _Engine(program, max_steps=max_steps, max_depth=max_depth)
        ans_var = engine.fresh_var("ANS")
        term_args = tuple(from_python(copy.deepcopy(a)) for a in input_args) + (ans_var,)
        goal = Compound(pred_name, term_args)
        gen = engine.solve_single(goal, depth=0)
        try:
            next(gen)
            resolved = engine.resolve_deep(ans_var)
            return to_python(resolved), engine.steps
        except StopIteration:
            raise PotetoLogicNoSolutionError(
                f"No solution found for '{pred_name}/{arity}'"
            ) from None
        finally:
            gen.close()
    except RecursionError as exc:
        raise PotetoLogicDepthError(
            f"Maximum recursion depth ({max_depth}) exceeded"
        ) from exc
    finally:
        if raised_limit:
            try:
                sys.setrecursionlimit(old_limit)
            except RecursionError:
                pass


def run_query_first_with_stats(
    source: str,
    pred_name: str = "solve",
    input_args: Sequence[Any] = (),
    max_steps: int = 200_000,
    max_depth: int = 1000,
) -> tuple[Any, int]:
    """Parse and run `pred_name[in1 | ... | ?ANS]`, returning `(answer, steps)`."""
    program = parse(source)
    return _run_parsed_first(
        program=program,
        pred_name=pred_name,
        input_args=input_args,
        max_steps=max_steps,
        max_depth=max_depth,
    )


def run_query_first(
    source: str,
    pred_name: str = "solve",
    input_args: Sequence[Any] = (),
    max_steps: int = 200_000,
    max_depth: int = 1000,
) -> Any:
    """Parse and run `pred_name[in1 | ... | ?ANS]`, returning the first solution."""
    ans, _ = run_query_first_with_stats(
        source=source,
        pred_name=pred_name,
        input_args=input_args,
        max_steps=max_steps,
        max_depth=max_depth,
    )
    return ans


def run_query_all(
    source: str,
    pred_name: str = "solve",
    input_args: Sequence[Any] = (),
    max_steps: int = 200_000,
    max_depth: int = 1000,
    limit: int = 1000,
) -> list[Any]:
    """Parse and run `pred_name[in1 | ... | ?ANS]`, returning up to `limit` solutions."""
    program = parse(source)
    arity = len(input_args) + 1
    if (pred_name, arity) not in program.by_pred:
        raise PotetoLogicPredicateError(
            f"Predicate '{pred_name}/{arity}' is not defined"
        )

    needed_limit = max_depth * 6 + 1000
    old_limit = sys.getrecursionlimit()
    raised_limit = False
    if old_limit < needed_limit:
        sys.setrecursionlimit(needed_limit)
        raised_limit = True

    try:
        engine = _Engine(program, max_steps=max_steps, max_depth=max_depth)
        ans_var = engine.fresh_var("ANS")
        term_args = tuple(from_python(copy.deepcopy(a)) for a in input_args) + (ans_var,)
        goal = Compound(pred_name, term_args)
        gen = engine.solve_single(goal, depth=0)
        results: list[Any] = []
        try:
            for _ in gen:
                results.append(to_python(engine.resolve_deep(ans_var)))
                if len(results) >= limit:
                    break
        finally:
            gen.close()
        return results
    except RecursionError as exc:
        raise PotetoLogicDepthError(
            f"Maximum recursion depth ({max_depth}) exceeded"
        ) from exc
    finally:
        if raised_limit:
            try:
                sys.setrecursionlimit(old_limit)
            except RecursionError:
                pass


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


def evaluate_tests(
    source: str,
    tests: Sequence[tuple[tuple[Any, ...], Any]],
    func_name: str = "solve",
    max_steps: int = 200_000,
    max_depth: int = 1000,
) -> dict[str, Any]:
    """Evaluate PotetoLogic source against `(args_tuple, expected)` tests.

    Returns the exact Study 01 evaluation dictionary schema:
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
    except PotetoLogicError as exc:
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
        has_pred = any(name == func_name for (name, _arity) in program.by_pred)
        if not has_pred:
            err_type = "PotetoLogicPredicateError"
            err_msg = f"Predicate '{func_name}' is not defined"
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
            actual, _steps = _run_parsed_first(
                program=program,
                pred_name=func_name,
                input_args=args,
                max_steps=max_steps,
                max_depth=max_depth,
            )
        except PotetoLogicError as exc:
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
    "PotetoLogicError",
    "PotetoLogicSyntaxError",
    "PotetoLogicRuntimeError",
    "PotetoLogicNoSolutionError",
    "PotetoLogicStepLimitError",
    "PotetoLogicDepthError",
    "PotetoLogicEvalError",
    "PotetoLogicPredicateError",
    "Term",
    "Var",
    "LogicVar",
    "Atom",
    "IntTerm",
    "StrTerm",
    "NilTerm",
    "NIL",
    "Cons",
    "Compound",
    "ConjGoal",
    "Clause",
    "Program",
    "UnboundVar",
    "Token",
    "tokenize",
    "parse",
    "from_python",
    "to_python",
    "run_query_first",
    "run_query_first_with_stats",
    "run_query_all",
    "evaluate_tests",
    "strict_equal",
]
