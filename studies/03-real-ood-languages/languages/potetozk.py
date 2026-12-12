"""PotetoZK — Soundness-Verified Zero-Knowledge R1CS Arithmetic Circuit Language.

Real-world lineage: Circom / Halo2 / Noir Rank-1 Constraint Systems (R1CS) over a
prime finite field F_p.

Key properties:
  1. Strict Rank-1 R1CS syntax & cost model:
     - `field <p>;` where `<p>` is prime.
     - `circuit <name> { input ...; output ...; witness ...; <constraints> }`
     - Every constraint `LHS == RHS;` must have degree <= 2 AND contain at most ONE
       non-constant signal multiplication `(L) * (R)` (otherwise `PotetoZKRankError`).
     - Pure affine linear equalities (`L == O;`) cost 0 quadratic constraints.
     - Quadratic Rank-1 constraints (`(L) * (R) == O;`, or `L * R + O1 == O2;`) cost
       1 quadratic constraint.
  2. Exact Finite-Field Completeness & Soundness Solver (`verify_r1cs_soundness`):
     - For every input assignment `x` with expected output `y_expected`:
       * Completeness: proves AT LEAST ONE valid witness `w` satisfies all constraints
         with `(x, y_expected, w)` over F_p (else `CompletenessViolation`).
       * Soundness: proves ZERO malicious assignments `(y_forged != y_expected, w_forged)`
         satisfy all constraints over F_p (else returns exact concrete forgery with
         `UnderConstrainedForgeryError`).
     - Combines exact RREF Gaussian elimination mod p, univariate quadratic root finding
       (Tonelli-Shanks), small-domain arc consistency on linear & quadratic constraints,
       2-variable linear substitution into quadratics, connected-component factoring,
       and MRV backtracking.
  3. Deterministic Malicious Forgery Verifier (`verify_forgery`):
     - Independently validates claimed `(inputs, outputs, witness)` against the input
       domain, `outputs != expected_outputs`, and every constraint modulo p.
"""

from __future__ import annotations

import itertools
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PotetoZKError(Exception):
    """Base exception for all PotetoZK syntax, rank, budget, and verification errors."""


class PotetoZKParseError(PotetoZKError):
    """Raised on lexical, syntactic, prime-field, or signal-declaration errors."""


class PotetoZKRankError(PotetoZKError):
    """Raised when a constraint exceeds degree 2 or contains >1 non-constant product."""


class PotetoZKBudgetError(PotetoZKError):
    """Raised when a circuit violates signal-interface or resource budgets."""


class PotetoZKSolverTimeoutError(PotetoZKError):
    """Raised when the exact finite-field solver hits its node limit."""


class CompletenessViolation(PotetoZKError):
    """Raised (or reported) when no valid witness exists for the expected output."""


class UnderConstrainedForgeryError(PotetoZKError):
    """Raised (or reported) when a malicious prover can forge a wrong output."""


# ---------------------------------------------------------------------------
# Number Theory Helpers over Prime Field F_p
# ---------------------------------------------------------------------------


def is_prime(n: int) -> bool:
    """Deterministic primality test (exact for all 64-bit ints and beyond)."""
    if n < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for sp in small_primes:
        if n == sp:
            return True
        if n % sp == 0:
            return False
    # Write n - 1 = d * 2^s
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    # Deterministic Miller-Rabin bases valid for all n < 3.317e24
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        composite = True
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                composite = False
                break
        if composite:
            return False
    return True


def mod_inv(a: int, p: int) -> int:
    """Multiplicative inverse of nonzero a modulo prime p."""
    a %= p
    if a == 0:
        raise ZeroDivisionError(f"0 has no multiplicative inverse mod {p}")
    return pow(a, -1, p)


def mod_sqrt(n: int, p: int) -> tuple[int, ...]:
    """Return all square roots of n modulo prime p (0, 1, or 2 distinct roots)."""
    n %= p
    if n == 0:
        return (0,)
    if p == 2:
        return (n,)
    if pow(n, (p - 1) // 2, p) != 1:
        return ()
    if p % 4 == 3:
        r = pow(n, (p + 1) // 4, p)
        other = p - r
        return (r,) if r == other else tuple(sorted((r, other)))
    # Tonelli-Shanks
    q = p - 1
    s = 0
    while (q & 1) == 0:
        q >>= 1
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m = s
    c = pow(z, q, p)
    t = pow(n, q, p)
    r = pow(n, (q + 1) // 2, p)
    while t != 1:
        i = 1
        t2 = (t * t) % p
        while t2 != 1:
            t2 = (t2 * t2) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m = i
        c = (b * b) % p
        t = (t * c) % p
        r = (r * b) % p
    other = p - r
    return (r,) if r == other else tuple(sorted((r, other)))


def solve_univariate_quadratic_mask(a2: int, a1: int, a0: int, p: int) -> int:
    """Return bitmask of all v in {0..p-1} solving a2*v^2 + a1*v + a0 == 0 (mod p)."""
    a2 %= p
    a1 %= p
    a0 %= p
    if a2 == 0:
        if a1 == 0:
            return ((1 << p) - 1) if a0 == 0 else 0
        root = (-a0 * mod_inv(a1, p)) % p
        return 1 << root
    if p == 2:
        mask = 0
        for v in (0, 1):
            if (a2 * v * v + a1 * v + a0) % 2 == 0:
                mask |= 1 << v
        return mask
    disc = (a1 * a1 - 4 * a2 * a0) % p
    roots = mod_sqrt(disc, p)
    if not roots:
        return 0
    inv_2a = mod_inv((2 * a2) % p, p)
    mask = 0
    for sq in roots:
        v = ((-a1 + sq) * inv_2a) % p
        mask |= 1 << v
    return mask


# ---------------------------------------------------------------------------
# AST & Canonical R1CS Representation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LinearForm:
    """Immutable affine linear combination: const + sum(coeff * x[var_idx]) mod p."""

    const: int
    coeffs: tuple[tuple[int, int], ...]

    @property
    def is_const(self) -> bool:
        return len(self.coeffs) == 0

    @property
    def is_zero(self) -> bool:
        return self.const == 0 and len(self.coeffs) == 0

    def eval(self, values: Sequence[int], p: int) -> int:
        acc = self.const
        for idx, coeff in self.coeffs:
            acc += coeff * values[idx]
        return acc % p


@dataclass(frozen=True)
class Constraint:
    """A single R1CS constraint over F_p.

    - If `is_quadratic` is True:  `L(x) * R(x) == O(x) (mod p)` with both L and R
      containing at least one variable signal. Costs 1 quadratic constraint.
    - If `is_quadratic` is False: `O(x) == 0 (mod p)` (pure affine linear equality).
      Costs 0 quadratic constraints.
    """

    index: int
    is_quadratic: bool
    L: LinearForm | None
    R: LinearForm | None
    O: LinearForm
    raw_text: str

    def satisfied(self, values: Sequence[int], p: int) -> bool:
        if self.is_quadratic:
            assert self.L is not None and self.R is not None
            lhs = (self.L.eval(values, p) * self.R.eval(values, p)) % p
            rhs = self.O.eval(values, p)
            return lhs == rhs
        return self.O.eval(values, p) == 0


@dataclass(frozen=True)
class R1CSCircuit:
    """Parsed & Rank-1-checked PotetoZK arithmetic circuit over F_p."""

    prime: int
    name: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    witnesses: tuple[str, ...]
    signals: tuple[str, ...]
    signal_to_idx: Mapping[str, int]
    constraints: tuple[Constraint, ...]

    @property
    def quadratic_constraints(self) -> tuple[Constraint, ...]:
        return tuple(c for c in self.constraints if c.is_quadratic)

    @property
    def linear_constraints(self) -> tuple[Constraint, ...]:
        return tuple(c for c in self.constraints if not c.is_quadratic)

    @property
    def num_quadratic(self) -> int:
        return sum(1 for c in self.constraints if c.is_quadratic)

    @property
    def num_linear(self) -> int:
        return sum(1 for c in self.constraints if not c.is_quadratic)

    @property
    def num_witnesses(self) -> int:
        return len(self.witnesses)

    def eval_constraints(self, assignment: Mapping[str, int]) -> list[int]:
        """Return 0-based indices of all constraints violated by `assignment`."""
        vec = [assignment[s] % self.prime for s in self.signals]
        return [c.index for c in self.constraints if not c.satisfied(vec, self.prime)]


@dataclass(frozen=True)
class ForgeryWitness:
    """Concrete malicious prover forgery satisfying 100% of circuit constraints."""

    inputs: dict[str, int]
    expected_outputs: dict[str, int]
    forged_outputs: dict[str, int]
    forged_witness: dict[str, int]


@dataclass(frozen=True)
class CaseVerificationResult:
    """Exact completeness + soundness verification result for one input assignment."""

    passed: bool
    violation_type: str | None
    violation_message: str | None
    valid_witness: dict[str, int] | None
    forgery: ForgeryWitness | None
    nodes_explored: int


@dataclass(frozen=True)
class SoundnessResult:
    """Aggregated exact completeness + soundness result across an input suite."""

    passed: bool
    cases_checked: int
    cases_passed: int
    total_nodes: int
    violation_type: str | None
    violation_message: str | None
    failed_inputs: dict[str, int] | None
    expected_outputs: dict[str, int] | None
    forgery: ForgeryWitness | None
    elapsed_sec: float


@dataclass(frozen=True)
class ForgeryCheckResult:
    """Result of deterministically checking a claimed malicious forgery."""

    valid_forgery: bool
    error_type: str | None
    error: str | None
    failed_constraint_index: int | None
    failed_constraint_text: str | None


# ---------------------------------------------------------------------------
# Lexer & Recursive-Descent Parser + Strict Rank-1 Expression Compiler
# ---------------------------------------------------------------------------


RESERVED_WORDS = frozenset({"field", "circuit", "input", "output", "witness"})

_TOKEN_SPEC = re.compile(
    r"""
    (?P<WS>[ \t\r\n]+)
  | (?P<COMMENT>//[^\n]*)
  | (?P<EQEQ>==)
  | (?P<EQ>=)
  | (?P<INT>[0-9]+)
  | (?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<LBRACE>\{)
  | (?P<RBRACE>\})
  | (?P<LPAREN>\()
  | (?P<RPAREN>\))
  | (?P<COMMA>,)
  | (?P<SEMI>;)
  | (?P<PLUS>\+)
  | (?P<MINUS>-)
  | (?P<STAR>\*)
  | (?P<BAD>.)
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str
    line: int
    col: int
    pos: int


def _tokenize(source: str) -> list[_Token]:
    tokens: list[_Token] = []
    line = 1
    line_start = 0
    for m in _TOKEN_SPEC.finditer(source):
        kind = m.lastgroup
        assert kind is not None
        val = m.group()
        col = m.start() - line_start + 1
        if kind == "WS":
            newlines = val.count("\n")
            if newlines:
                line += newlines
                line_start = m.start() + val.rfind("\n") + 1
            continue
        if kind == "COMMENT":
            continue
        if kind == "EQ":
            raise PotetoZKParseError(
                f"Line {line}, col {col}: unexpected single '='; use '==' for R1CS equality constraints"
            )
        if kind == "BAD":
            if val in ("/", "%", "^"):
                raise PotetoZKParseError(
                    f"Line {line}, col {col}: operator '{val}' is not allowed in PotetoZK R1CS "
                    f"(use '+', '-', '*', parentheses, and modular inverse constants)"
                )
            raise PotetoZKParseError(f"Line {line}, col {col}: unexpected character {val!r}")
        tokens.append(_Token(kind=kind, value=val, line=line, col=col, pos=m.start()))
    tokens.append(_Token(kind="EOF", value="", line=line, col=len(source) - line_start + 1, pos=len(source)))
    return tokens


# Internal mutable-free polynomial nodes during Rank-1 compilation


@dataclass(frozen=True)
class _LinVal:
    const: int
    coeffs: dict[int, int]  # var_idx -> nonzero coeff in 1..p-1

    def is_const(self) -> bool:
        return not self.coeffs

    def is_zero(self) -> bool:
        return self.const == 0 and not self.coeffs

    def to_linear_form(self) -> LinearForm:
        return LinearForm(
            const=self.const,
            coeffs=tuple(sorted(self.coeffs.items())),
        )


@dataclass(frozen=True)
class _QuadVal:
    """Represents L * R + lin (mod p) where BOTH L and R are non-constant."""

    L: _LinVal
    R: _LinVal
    lin: _LinVal


_PolyVal = _LinVal | _QuadVal


def _lin_zero() -> _LinVal:
    return _LinVal(0, {})


def _lin_const(c: int, p: int) -> _LinVal:
    return _LinVal(c % p, {})


def _lin_var(idx: int) -> _LinVal:
    return _LinVal(0, {idx: 1})


def _lin_add(a: _LinVal, b: _LinVal, p: int) -> _LinVal:
    out = dict(a.coeffs)
    for k, v in b.coeffs.items():
        nv = (out.get(k, 0) + v) % p
        if nv == 0:
            out.pop(k, None)
        else:
            out[k] = nv
    return _LinVal((a.const + b.const) % p, out)


def _lin_sub(a: _LinVal, b: _LinVal, p: int) -> _LinVal:
    out = dict(a.coeffs)
    for k, v in b.coeffs.items():
        nv = (out.get(k, 0) - v) % p
        if nv == 0:
            out.pop(k, None)
        else:
            out[k] = nv
    return _LinVal((a.const - b.const) % p, out)


def _lin_scale(a: _LinVal, k: int, p: int) -> _LinVal:
    k %= p
    if k == 0:
        return _lin_zero()
    if k == 1:
        return a
    return _LinVal(
        (a.const * k) % p,
        {idx: (c * k) % p for idx, c in a.coeffs.items()},
    )


def _lin_neg(a: _LinVal, p: int) -> _LinVal:
    return _lin_scale(a, p - 1, p)


def _poly_neg(a: _PolyVal, p: int) -> _PolyVal:
    if isinstance(a, _LinVal):
        return _lin_neg(a, p)
    return _QuadVal(_lin_neg(a.L, p), a.R, _lin_neg(a.lin, p))


def _poly_add(a: _PolyVal, b: _PolyVal, p: int, line: int) -> _PolyVal:
    if isinstance(a, _LinVal) and isinstance(b, _LinVal):
        return _lin_add(a, b, p)
    if isinstance(a, _QuadVal) and isinstance(b, _LinVal):
        return _QuadVal(a.L, a.R, _lin_add(a.lin, b, p))
    if isinstance(a, _LinVal) and isinstance(b, _QuadVal):
        return _QuadVal(b.L, b.R, _lin_add(a, b.lin, p))
    raise PotetoZKRankError(
        f"Line {line}: constraint violates R1CS Rank-1 — at most ONE non-constant "
        f"multiplication (L)*(R) is allowed per constraint (cannot add/subtract two products; "
        f"factor common terms or introduce a witness signal)"
    )


def _poly_sub(a: _PolyVal, b: _PolyVal, p: int, line: int) -> _PolyVal:
    return _poly_add(a, _poly_neg(b, p), p, line)


def _poly_mul(a: _PolyVal, b: _PolyVal, p: int, line: int) -> _PolyVal:
    if isinstance(a, _LinVal) and isinstance(b, _LinVal):
        if a.is_const():
            return _lin_scale(b, a.const, p)
        if b.is_const():
            return _lin_scale(a, b.const, p)
        return _QuadVal(L=a, R=b, lin=_lin_zero())
    if isinstance(a, _LinVal) and a.is_const() and isinstance(b, _QuadVal):
        if a.const == 0:
            return _lin_zero()
        return _QuadVal(
            L=_lin_scale(b.L, a.const, p),
            R=b.R,
            lin=_lin_scale(b.lin, a.const, p),
        )
    if isinstance(b, _LinVal) and b.is_const() and isinstance(a, _QuadVal):
        if b.const == 0:
            return _lin_zero()
        return _QuadVal(
            L=_lin_scale(a.L, b.const, p),
            R=a.R,
            lin=_lin_scale(a.lin, b.const, p),
        )
    raise PotetoZKRankError(
        f"Line {line}: constraint violates R1CS Rank-1 — degree >= 3 polynomial multiplication "
        f"is not allowed (introduce an intermediate witness signal)"
    )


class _Parser:
    def __init__(self, source: str, tokens: list[_Token]) -> None:
        self.source = source
        self.tokens = tokens
        self.i = 0
        self.prime: int = 0
        self.signal_to_idx: dict[str, int] = {}

    def _peek(self) -> _Token:
        return self.tokens[self.i]

    def _advance(self) -> _Token:
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def _expect(self, kind: str, value: str | None = None) -> _Token:
        tok = self._peek()
        if tok.kind != kind or (value is not None and tok.value != value):
            exp = repr(value) if value is not None else kind
            raise PotetoZKParseError(
                f"Line {tok.line}, col {tok.col}: expected {exp}, got {tok.kind} ({tok.value!r})"
            )
        return self._advance()

    def parse_circuit(self) -> R1CSCircuit:
        self._expect("IDENT", "field")
        p_tok = self._expect("INT")
        p = int(p_tok.value)
        if not is_prime(p):
            raise PotetoZKParseError(
                f"Line {p_tok.line}, col {p_tok.col}: field modulus {p} is not prime"
            )
        self.prime = p
        self._expect("SEMI")

        self._expect("IDENT", "circuit")
        name_tok = self._expect("IDENT")
        if name_tok.value in RESERVED_WORDS:
            raise PotetoZKParseError(
                f"Line {name_tok.line}, col {name_tok.col}: invalid circuit name {name_tok.value!r}"
            )
        circuit_name = name_tok.value
        self._expect("LBRACE")

        inputs: list[str] = []
        outputs: list[str] = []
        witnesses: list[str] = []
        declared: set[str] = set()
        constraints: list[Constraint] = []
        seen_constraint = False

        # First pass inside `{ ... }`: declarations may appear before constraints
        while self._peek().kind != "RBRACE":
            tok = self._peek()
            if tok.kind == "EOF":
                raise PotetoZKParseError(f"Line {tok.line}: unexpected EOF inside circuit block")
            if tok.kind == "IDENT" and tok.value in ("input", "output", "witness"):
                if seen_constraint:
                    raise PotetoZKParseError(
                        f"Line {tok.line}, col {tok.col}: signal declaration '{tok.value}' "
                        f"must appear before constraints"
                    )
                decl_kind = self._advance().value
                names = self._parse_ident_list()
                self._expect("SEMI")
                for nm, nm_tok in names:
                    if nm in RESERVED_WORDS:
                        raise PotetoZKParseError(
                            f"Line {nm_tok.line}, col {nm_tok.col}: '{nm}' is a reserved keyword"
                        )
                    if nm in declared:
                        raise PotetoZKParseError(
                            f"Line {nm_tok.line}, col {nm_tok.col}: duplicate signal declaration '{nm}'"
                        )
                    declared.add(nm)
                    if decl_kind == "input":
                        inputs.append(nm)
                    elif decl_kind == "output":
                        outputs.append(nm)
                    else:
                        witnesses.append(nm)
            else:
                if not seen_constraint:
                    # Finalize signal ordering: inputs + outputs + witnesses
                    all_sigs = inputs + outputs + witnesses
                    self.signal_to_idx = {s: idx for idx, s in enumerate(all_sigs)}
                    seen_constraint = True
                c_start_pos = tok.pos
                c_line = tok.line
                lhs = self._parse_expr()
                self._expect("EQEQ")
                rhs = self._parse_expr()
                semi = self._expect("SEMI")
                raw_text = " ".join(self.source[c_start_pos : semi.pos + 1].split())
                diff = _poly_sub(lhs, rhs, self.prime, c_line)
                c_idx = len(constraints)
                if isinstance(diff, _LinVal):
                    constraints.append(
                        Constraint(
                            index=c_idx,
                            is_quadratic=False,
                            L=None,
                            R=None,
                            O=diff.to_linear_form(),
                            raw_text=raw_text,
                        )
                    )
                else:
                    # L * R + lin == 0  <=>  L * R == -lin
                    constraints.append(
                        Constraint(
                            index=c_idx,
                            is_quadratic=True,
                            L=diff.L.to_linear_form(),
                            R=diff.R.to_linear_form(),
                            O=_lin_neg(diff.lin, self.prime).to_linear_form(),
                            raw_text=raw_text,
                        )
                    )

        self._expect("RBRACE")
        if self._peek().kind != "EOF":
            extra = self._peek()
            raise PotetoZKParseError(
                f"Line {extra.line}, col {extra.col}: unexpected trailing token {extra.value!r}"
            )

        if not inputs:
            raise PotetoZKParseError("Circuit must declare at least one 'input' signal")
        if not outputs:
            raise PotetoZKParseError("Circuit must declare at least one 'output' signal")

        all_sigs_tuple = tuple(inputs + outputs + witnesses)
        sig_map = {s: idx for idx, s in enumerate(all_sigs_tuple)}
        return R1CSCircuit(
            prime=self.prime,
            name=circuit_name,
            inputs=tuple(inputs),
            outputs=tuple(outputs),
            witnesses=tuple(witnesses),
            signals=all_sigs_tuple,
            signal_to_idx=sig_map,
            constraints=tuple(constraints),
        )

    def _parse_ident_list(self) -> list[tuple[str, _Token]]:
        out: list[tuple[str, _Token]] = []
        tok = self._expect("IDENT")
        out.append((tok.value, tok))
        while self._peek().kind == "COMMA":
            self._advance()
            tok = self._expect("IDENT")
            out.append((tok.value, tok))
        return out

    def _parse_expr(self) -> _PolyVal:
        val = self._parse_term()
        while self._peek().kind in ("PLUS", "MINUS"):
            op = self._advance()
            rhs = self._parse_term()
            if op.kind == "PLUS":
                val = _poly_add(val, rhs, self.prime, op.line)
            else:
                val = _poly_sub(val, rhs, self.prime, op.line)
        return val

    def _parse_term(self) -> _PolyVal:
        val = self._parse_unary()
        while self._peek().kind == "STAR":
            op = self._advance()
            rhs = self._parse_unary()
            val = _poly_mul(val, rhs, self.prime, op.line)
        return val

    def _parse_unary(self) -> _PolyVal:
        tok = self._peek()
        if tok.kind == "PLUS":
            self._advance()
            return self._parse_unary()
        if tok.kind == "MINUS":
            self._advance()
            return _poly_neg(self._parse_unary(), self.prime)
        return self._parse_primary()

    def _parse_primary(self) -> _PolyVal:
        tok = self._peek()
        if tok.kind == "INT":
            self._advance()
            return _lin_const(int(tok.value), self.prime)
        if tok.kind == "IDENT":
            self._advance()
            if tok.value not in self.signal_to_idx:
                raise PotetoZKParseError(
                    f"Line {tok.line}, col {tok.col}: undeclared signal '{tok.value}'"
                )
            return _lin_var(self.signal_to_idx[tok.value])
        if tok.kind == "LPAREN":
            self._advance()
            inner = self._parse_expr()
            self._expect("RPAREN")
            return inner
        raise PotetoZKParseError(
            f"Line {tok.line}, col {tok.col}: expected expression, got {tok.kind} ({tok.value!r})"
        )


def parse_circuit(source: str) -> R1CSCircuit:
    """Parse and Rank-1-check a PotetoZK circuit source string."""
    if not isinstance(source, str) or not source.strip():
        raise PotetoZKParseError("Empty circuit source")
    tokens = _tokenize(source)
    return _Parser(source, tokens).parse_circuit()


def validate_circuit(
    source: str,
    *,
    expected_prime: int | None = None,
    expected_name: str | None = "solve",
    expected_inputs: Sequence[str] | None = None,
    expected_outputs: Sequence[str] | None = None,
    max_constraints: int | None = None,
    max_linear: int | None = 30,
    max_witnesses: int | None = None,
) -> R1CSCircuit:
    """Parse a PotetoZK circuit and enforce field, interface, and R1CS cost budgets."""
    circuit = parse_circuit(source)
    if expected_prime is not None and circuit.prime != expected_prime:
        raise PotetoZKBudgetError(
            f"Expected prime field {expected_prime}, got field {circuit.prime}"
        )
    if expected_name is not None and circuit.name != expected_name:
        raise PotetoZKBudgetError(
            f"Expected circuit name '{expected_name}', got '{circuit.name}'"
        )
    if expected_inputs is not None and set(circuit.inputs) != set(expected_inputs):
        raise PotetoZKBudgetError(
            f"Expected input signals {list(expected_inputs)}, got {list(circuit.inputs)}"
        )
    if expected_outputs is not None and set(circuit.outputs) != set(expected_outputs):
        raise PotetoZKBudgetError(
            f"Expected output signals {list(expected_outputs)}, got {list(circuit.outputs)}"
        )
    if max_constraints is not None and circuit.num_quadratic > max_constraints:
        raise PotetoZKBudgetError(
            f"Quadratic R1CS constraint budget exceeded: used {circuit.num_quadratic}, "
            f"max allowed is {max_constraints}"
        )
    if max_linear is not None and circuit.num_linear > max_linear:
        raise PotetoZKBudgetError(
            f"Linear constraint budget exceeded: used {circuit.num_linear}, "
            f"max allowed is {max_linear}"
        )
    if max_witnesses is not None and circuit.num_witnesses > max_witnesses:
        raise PotetoZKBudgetError(
            f"Witness signal budget exceeded: declared {circuit.num_witnesses}, "
            f"max allowed is {max_witnesses}"
        )
    return circuit


# ---------------------------------------------------------------------------
# Exact Finite-Field R1CS Algebraic Propagation + Backtracking Solver
# ---------------------------------------------------------------------------


MAX_SOLVER_PRIME = 4096

# Internal lightweight linear equation: (const, ((var_idx, coeff), ...)) meaning const + sum == 0
_LinEq = tuple[int, tuple[tuple[int, int], ...]]
# Internal quadratic constraint: (L_eq, R_eq, O_eq) meaning L * R == O (mod p)
_QuadEq = tuple[_LinEq, _LinEq, _LinEq]


def _lf_to_eq(lf: LinearForm) -> _LinEq:
    return (lf.const, lf.coeffs)


def _subst_lin(eq: _LinEq, fixed: dict[int, int], p: int) -> _LinEq:
    c, terms = eq
    if not terms:
        return (c % p, ())
    rem: list[tuple[int, int]] = []
    acc = c
    for idx, coeff in terms:
        v = fixed.get(idx)
        if v is not None:
            acc += coeff * v
        else:
            rem.append((idx, coeff))
    return (acc % p, tuple(rem))


def _combine_lin(a: _LinEq, scale_a: int, b: _LinEq, scale_b: int, p: int) -> _LinEq:
    """Compute scale_a * a + scale_b * b (mod p)."""
    const = (a[0] * scale_a + b[0] * scale_b) % p
    d: dict[int, int] = {}
    for idx, coeff in a[1]:
        v = (coeff * scale_a) % p
        if v:
            d[idx] = v
    for idx, coeff in b[1]:
        v = (d.get(idx, 0) + coeff * scale_b) % p
        if v:
            d[idx] = v
        else:
            d.pop(idx, None)
    return (const, tuple(sorted(d.items())))


def _rref_mod_p(linears: Sequence[_LinEq], p: int, inv_table: list[int]) -> list[_LinEq] | None:
    """Exact Reduced Row Echelon Form mod p. Returns None if linearly inconsistent."""
    if not linears:
        return []
    # Collect active variables in sorted order
    var_set: set[int] = set()
    for _, terms in linears:
        for idx, _ in terms:
            var_set.add(idx)
    if not var_set:
        for c, _ in linears:
            if c % p != 0:
                return None
        return []

    cols = sorted(var_set)
    col_of = {v: j for j, v in enumerate(cols)}
    ncols = len(cols)
    # Augmented matrix rows: [coeff_0, ..., coeff_{ncols-1}, rhs] where sum coeff_j * x_j == rhs (mod p)
    rows: list[list[int]] = []
    for c, terms in linears:
        row = [0] * (ncols + 1)
        for idx, coeff in terms:
            row[col_of[idx]] = coeff % p
        row[ncols] = (-c) % p
        rows.append(row)

    piv_row = 0
    nrows = len(rows)
    for col in range(ncols):
        # Find pivot
        found = -1
        for r in range(piv_row, nrows):
            if rows[r][col] != 0:
                found = r
                break
        if found == -1:
            continue
        if found != piv_row:
            rows[piv_row], rows[found] = rows[found], rows[piv_row]
        prow = rows[piv_row]
        inv_pv = inv_table[prow[col]]
        if inv_pv != 1:
            for j in range(col, ncols + 1):
                prow[j] = (prow[j] * inv_pv) % p
        # Eliminate col in ALL other rows
        for r in range(nrows):
            if r == piv_row:
                continue
            factor = rows[r][col]
            if factor == 0:
                continue
            rrow = rows[r]
            rrow[col] = 0
            for j in range(col + 1, ncols + 1):
                pj = prow[j]
                if pj:
                    rrow[j] = (rrow[j] - factor * pj) % p
        piv_row += 1
        if piv_row == nrows:
            break

    # Check consistency & convert non-zero rows back to _LinEq (const + sum == 0)
    out: list[_LinEq] = []
    for row in rows:
        terms = tuple((cols[j], row[j]) for j in range(ncols) if row[j] != 0)
        rhs = row[ncols]
        if not terms:
            if rhs != 0:
                return None
            continue
        out.append(((-rhs) % p, terms))
    return out


class _ExactR1CSSolver:
    """100% mathematically exact finite-field R1CS constraint solver."""

    LINEAR_AC_ENUM_LIMIT = 128
    QUAD_AC_ENUM_LIMIT = 128
    QUAD_TARGET_ENUM_LIMIT = 64

    def __init__(self, circuit: R1CSCircuit, max_search_nodes: int = 200_000) -> None:
        if circuit.prime > MAX_SOLVER_PRIME:
            raise PotetoZKError(
                f"Exact bitmask solver supports prime fields p <= {MAX_SOLVER_PRIME}, "
                f"got p = {circuit.prime}"
            )
        self.circuit = circuit
        self.p = circuit.prime
        self.n_vars = len(circuit.signals)
        self.full_mask = (1 << self.p) - 1
        self.max_search_nodes = max_search_nodes
        self.nodes = 0
        # Precompute modular inverses 1..p-1
        self.inv = [0] * self.p
        for a in range(1, self.p):
            self.inv[a] = pow(a, -1, self.p)

        self.base_linears: list[_LinEq] = [
            _lf_to_eq(c.O) for c in circuit.constraints if not c.is_quadratic
        ]
        self.base_quads: list[_QuadEq] = [
            (_lf_to_eq(c.L), _lf_to_eq(c.R), _lf_to_eq(c.O))
            for c in circuit.constraints
            if c.is_quadratic and c.L is not None and c.R is not None
        ]

    @staticmethod
    def _mask_values(mask: int) -> list[int]:
        vals: list[int] = []
        m = mask
        while m:
            lsb = m & -m
            vals.append(lsb.bit_length() - 1)
            m ^= lsb
        return vals

    def _convolve_masks(self, a: int, b: int) -> int:
        """Exact cyclic sumset bitmask {(x + y) mod p : x in a, y in b}."""
        full = self.full_mask
        if a == 0 or b == 0:
            return 0
        if a == full or b == full:
            return full
        if a.bit_count() < b.bit_count():
            a, b = b, a
        p = self.p
        out = 0
        m = b
        while m:
            lsb = m & -m
            shift = lsb.bit_length() - 1
            if shift == 0:
                out |= a
            else:
                out |= ((a << shift) | (a >> (p - shift))) & full
            if out == full:
                return full
            m ^= lsb
        return out

    def _linear_gac(self, dom: list[int], fixed: dict[int, int], c0: int, terms: tuple[tuple[int, int], ...]) -> int:
        """Exact Generalized Arc Consistency on c0 + sum(c_j * v_j) == 0 (mod p).

        Returns: -1 on UNSAT, 0 if unchanged, 1 if any domain shrank.
        """
        k = len(terms)
        p = self.p
        full = self.full_mask

        # Exact Cauchy-Davenport Theorem short-circuit over prime field F_p:
        # For nonempty A, B <= F_p, |A + B| >= min(p, |A| + |B| - 1).
        # If sum_{i != j} (|D_i| - 1) >= p - 1 for ALL j, every other-sumset is full F_p!
        excesses = [dom[v_idx].bit_count() - 1 for v_idx, _ in terms]
        total_excess = sum(excesses)
        max_excess = max(excesses)
        if total_excess - max_excess >= p - 1:
            return 0

        # Scaled term bitmasks S_j = {(c_j * v) mod p : v in dom[v_j]}
        scaled: list[int] = []
        for v_idx, coeff in terms:
            dv = dom[v_idx]
            if dv == full:
                scaled.append(full)
            elif dv == 3:  # Fast path for boolean {0, 1}
                scaled.append(1 | (1 << coeff))
            elif coeff == 1:
                scaled.append(dv)
            else:
                sm = 0
                m = dv
                while m:
                    lsb = m & -m
                    val = lsb.bit_length() - 1
                    sm |= 1 << ((coeff * val) % p)
                    m ^= lsb
                scaled.append(sm)

        # Prefix & suffix sumset masks
        pref = [0] * (k + 1)
        pref[0] = 1 << (c0 % p)
        for j in range(k):
            pref[j + 1] = self._convolve_masks(pref[j], scaled[j])

        # Must be able to sum to 0 mod p
        if not (pref[k] & 1):
            return -1

        suff = [0] * (k + 1)
        suff[k] = 1  # {0}
        for j in range(k - 1, -1, -1):
            suff[j] = self._convolve_masks(suff[j + 1], scaled[j])

        changed = 0
        for j in range(k):
            if total_excess - excesses[j] >= p - 1:
                continue
            other = self._convolve_masks(pref[j], suff[j + 1])
            if other == full:
                continue
            v_idx, coeff = terms[j]
            dv = dom[v_idx]
            neg_c = (p - coeff) % p
            # Value val in dv is supported iff (-coeff * val) mod p is in `other`
            sup = 0
            m = dv
            while m:
                lsb = m & -m
                val = lsb.bit_length() - 1
                if (other >> ((neg_c * val) % p)) & 1:
                    sup |= lsb
                m ^= lsb
            if sup == 0:
                return -1
            if sup != dv:
                dom[v_idx] = sup
                changed = 1
                if (sup & (sup - 1)) == 0:
                    fixed[v_idx] = sup.bit_length() - 1
        return changed

    def _propagate(
        self,
        domains: list[int],
        linears: list[_LinEq],
        quads: list[_QuadEq],
    ) -> tuple[list[int], list[_LinEq], list[_QuadEq]] | None:
        """Exact fixpoint domain narrowing over F_p. Returns None on UNSAT."""
        p = self.p
        inv = self.inv
        dom = domains.copy()

        # Check empty domains & collect initially fixed vars
        fixed: dict[int, int] = {}
        for i, m in enumerate(dom):
            if m == 0:
                return None
            if (m & (m - 1)) == 0:
                fixed[i] = m.bit_length() - 1

        cur_linears = list(linears)
        cur_quads = list(quads)

        while True:
            changed = False
            next_quads: list[_QuadEq] = []
            derived_linears: list[_LinEq] = []

            # 1. Propagate quadratic constraints L * R == O (mod p)
            for L_eq, R_eq, O_eq in cur_quads:
                Ls = _subst_lin(L_eq, fixed, p)
                Rs = _subst_lin(R_eq, fixed, p)
                Os = _subst_lin(O_eq, fixed, p)

                # Degeneration to linear constraints
                if not Ls[1]:
                    lc = Ls[0]
                    if lc == 0:
                        derived_linears.append(Os)
                    else:
                        # lc * Rs - Os == 0
                        derived_linears.append(_combine_lin(Rs, lc, Os, p - 1, p))
                    continue
                if not Rs[1]:
                    rc = Rs[0]
                    if rc == 0:
                        derived_linears.append(Os)
                    else:
                        derived_linears.append(_combine_lin(Ls, rc, Os, p - 1, p))
                    continue

                # Both Ls and Rs still non-constant
                qvars_set: set[int] = set()
                for idx, _ in Ls[1]:
                    qvars_set.add(idx)
                for idx, _ in Rs[1]:
                    qvars_set.add(idx)
                for idx, _ in Os[1]:
                    qvars_set.add(idx)

                # Case A: Univariate quadratic constraint in single var v
                if len(qvars_set) == 1:
                    v = next(iter(qvars_set))
                    l0 = Ls[0]
                    l1 = Ls[1][0][1] if Ls[1] else 0
                    r0 = Rs[0]
                    r1 = Rs[1][0][1] if Rs[1] else 0
                    o0 = Os[0]
                    o1 = Os[1][0][1] if Os[1] else 0
                    a2 = (l1 * r1) % p
                    a1 = (l1 * r0 + l0 * r1 - o1) % p
                    a0 = (l0 * r0 - o0) % p
                    rmask = solve_univariate_quadratic_mask(a2, a1, a0, p)
                    new_m = dom[v] & rmask
                    if new_m == 0:
                        return None
                    if new_m != dom[v]:
                        dom[v] = new_m
                        changed = True
                        if (new_m & (new_m - 1)) == 0:
                            fixed[v] = new_m.bit_length() - 1
                            continue
                    # Univariate root mask is an exact characterization of this constraint!
                    continue

                # Case B: L * R == 0 where one univariate factor can NEVER be 0
                if Os[0] == 0 and not Os[1]:
                    if len(Ls[1]) == 1:
                        lv, lcoeff = Ls[1][0]
                        zero_root = (-Ls[0] * inv[lcoeff]) % p
                        if not (dom[lv] & (1 << zero_root)):
                            derived_linears.append(Rs)
                            changed = True
                            continue
                    if len(Rs[1]) == 1:
                        rv, rcoeff = Rs[1][0]
                        zero_root = (-Rs[0] * inv[rcoeff]) % p
                        if not (dom[rv] & (1 << zero_root)):
                            derived_linears.append(Ls)
                            changed = True
                            continue

                # Case C: Small-domain arc consistency on quadratic constraint
                lr_vars = {idx for idx, _ in Ls[1]} | {idx for idx, _ in Rs[1]}
                o_only = [(idx, c) for idx, c in Os[1] if idx not in lr_vars]
                if o_only:
                    # Pick the o_only var with largest domain as computed target
                    target_var, target_coeff = max(o_only, key=lambda ic: dom[ic[0]].bit_count())
                    other_vars = sorted(qvars_set - {target_var})
                    prod_sz = 1
                    for ov in other_vars:
                        prod_sz *= dom[ov].bit_count()
                        if prod_sz > self.QUAD_TARGET_ENUM_LIMIT:
                            break
                    if prod_sz <= self.QUAD_TARGET_ENUM_LIMIT:
                        inv_tc = inv[target_coeff]
                        other_vals = [self._mask_values(dom[ov]) for ov in other_vars]
                        pos_of = {ov: k for k, ov in enumerate(other_vars)}
                        l_terms = tuple((pos_of[idx], c) for idx, c in Ls[1])
                        r_terms = tuple((pos_of[idx], c) for idx, c in Rs[1])
                        o_rest_terms = tuple(
                            (pos_of[idx], c) for idx, c in Os[1] if idx != target_var
                        )
                        l0, r0, o0 = Ls[0], Rs[0], Os[0]
                        target_dom = dom[target_var]
                        sup_target = 0
                        sup_others = [0] * len(other_vars)
                        for tup in itertools.product(*other_vals):
                            lv = l0
                            for pos, c in l_terms:
                                lv += c * tup[pos]
                            rv = r0
                            for pos, c in r_terms:
                                rv += c * tup[pos]
                            ov_rest = o0
                            for pos, c in o_rest_terms:
                                ov_rest += c * tup[pos]
                            tv = ((lv % p) * (rv % p) - ov_rest) % p
                            tv = (tv * inv_tc) % p
                            if target_dom & (1 << tv):
                                sup_target |= 1 << tv
                                for k, val in enumerate(tup):
                                    sup_others[k] |= 1 << val
                        if sup_target == 0:
                            return None
                        if sup_target != dom[target_var]:
                            dom[target_var] = sup_target
                            changed = True
                            if (sup_target & (sup_target - 1)) == 0:
                                fixed[target_var] = sup_target.bit_length() - 1
                        for k, ov in enumerate(other_vars):
                            if sup_others[k] == 0:
                                return None
                            if sup_others[k] != dom[ov]:
                                dom[ov] = sup_others[k]
                                changed = True
                                if (sup_others[k] & (sup_others[k] - 1)) == 0:
                                    fixed[ov] = sup_others[k].bit_length() - 1
                else:
                    qvars_list = sorted(qvars_set)
                    prod_sz = 1
                    for qv in qvars_list:
                        prod_sz *= dom[qv].bit_count()
                        if prod_sz > self.QUAD_AC_ENUM_LIMIT:
                            break
                    if prod_sz <= self.QUAD_AC_ENUM_LIMIT:
                        q_vals = [self._mask_values(dom[qv]) for qv in qvars_list]
                        pos_of = {qv: k for k, qv in enumerate(qvars_list)}
                        l_terms = tuple((pos_of[idx], c) for idx, c in Ls[1])
                        r_terms = tuple((pos_of[idx], c) for idx, c in Rs[1])
                        o_terms = tuple((pos_of[idx], c) for idx, c in Os[1])
                        l0, r0, o0 = Ls[0], Rs[0], Os[0]
                        sup = [0] * len(qvars_list)
                        for tup in itertools.product(*q_vals):
                            lv = l0
                            for pos, c in l_terms:
                                lv += c * tup[pos]
                            rv = r0
                            for pos, c in r_terms:
                                rv += c * tup[pos]
                            ov_v = o0
                            for pos, c in o_terms:
                                ov_v += c * tup[pos]
                            if (lv * rv - ov_v) % p == 0:
                                for k, val in enumerate(tup):
                                    sup[k] |= 1 << val
                        for k, qv in enumerate(qvars_list):
                            if sup[k] == 0:
                                return None
                            if sup[k] != dom[qv]:
                                dom[qv] = sup[k]
                                changed = True
                                if (sup[k] & (sup[k] - 1)) == 0:
                                    fixed[qv] = sup[k].bit_length() - 1

                next_quads.append((Ls, Rs, Os))

            cur_quads = next_quads

            # 2. Substitute fixed vars into all linear equations
            sparse_linears: list[_LinEq] = []
            seen_lin: set[_LinEq] = set()
            for eq in itertools.chain(cur_linears, derived_linears):
                es = _subst_lin(eq, fixed, p)
                c0, terms = es
                if not terms:
                    if c0 != 0:
                        return None
                    continue
                if len(terms) == 1:
                    v, coeff = terms[0]
                    val = (-c0 * inv[coeff]) % p
                    bit = 1 << val
                    if not (dom[v] & bit):
                        return None
                    if dom[v] != bit:
                        dom[v] = bit
                        fixed[v] = val
                        changed = True
                    continue
                if es not in seen_lin:
                    seen_lin.add(es)
                    sparse_linears.append(es)

            # 3. Exact RREF Gaussian elimination mod p
            rref_rows: list[_LinEq] = []
            if sparse_linears:
                rref_res = _rref_mod_p(sparse_linears, p, inv)
                if rref_res is None:
                    return None
                for es in rref_res:
                    c0, terms = es
                    if len(terms) == 1:
                        v, coeff = terms[0]
                        val = (-c0 * inv[coeff]) % p
                        bit = 1 << val
                        if not (dom[v] & bit):
                            return None
                        if dom[v] != bit:
                            dom[v] = bit
                            fixed[v] = val
                            changed = True
                    else:
                        rref_rows.append(es)

            # Keep BOTH sparse original/derived linears and compact RREF rows for arc consistency
            ac_linears: list[_LinEq] = list(sparse_linears)
            for rr in rref_rows:
                if rr not in seen_lin and len(rr[1]) <= 6:
                    seen_lin.add(rr)
                    ac_linears.append(rr)

            # Carry sparse_linears forward (100% lossless, bounded size <= #constraints)
            cur_linears = sparse_linears

            # 4. Rule E: Substitute 2-var linear relations into 2-var quadratic constraints
            two_var_links: dict[tuple[int, int], tuple[int, int, int, int]] = {}
            for c0, terms in ac_linears:
                if len(terms) == 2:
                    (u, cu), (v, cv) = terms
                    # c0 + cu*u + cv*v == 0  =>  v = (-cu/cv)*u + (-c0/cv)
                    inv_cv = inv[cv]
                    m = (-cu * inv_cv) % p
                    k = (-c0 * inv_cv) % p
                    two_var_links[(u, v)] = (u, v, m, k)

            if two_var_links and cur_quads:
                for Ls, Rs, Os in cur_quads:
                    qvars_set = (
                        {idx for idx, _ in Ls[1]}
                        | {idx for idx, _ in Rs[1]}
                        | {idx for idx, _ in Os[1]}
                    )
                    if len(qvars_set) == 2:
                        u, v = sorted(qvars_set)
                        link = two_var_links.get((u, v))
                        if link is not None:
                            _, _, m, k = link
                            # Substitute v = m*u + k into Ls, Rs, Os
                            l_map = dict(Ls[1])
                            r_map = dict(Rs[1])
                            o_map = dict(Os[1])
                            l1 = (l_map.get(u, 0) + l_map.get(v, 0) * m) % p
                            l0 = (Ls[0] + l_map.get(v, 0) * k) % p
                            r1 = (r_map.get(u, 0) + r_map.get(v, 0) * m) % p
                            r0 = (Rs[0] + r_map.get(v, 0) * k) % p
                            o1 = (o_map.get(u, 0) + o_map.get(v, 0) * m) % p
                            o0 = (Os[0] + o_map.get(v, 0) * k) % p
                            a2 = (l1 * r1) % p
                            a1 = (l1 * r0 + l0 * r1 - o1) % p
                            a0 = (l0 * r0 - o0) % p
                            rmask = solve_univariate_quadratic_mask(a2, a1, a0, p)
                            new_m = dom[u] & rmask
                            if new_m == 0:
                                return None
                            if new_m != dom[u]:
                                dom[u] = new_m
                                changed = True
                                if (new_m & (new_m - 1)) == 0:
                                    fixed[u] = new_m.bit_length() - 1

            if changed:
                continue

            # 5. Rule B: Exact Cyclic-Bitmask Generalized Arc Consistency on linear equations
            for c0, terms in ac_linears:
                if len(terms) < 2:
                    continue
                gac_status = self._linear_gac(dom, fixed, c0, terms)
                if gac_status == -1:
                    return None
                if gac_status == 1:
                    changed = True

            if not changed:
                break

        return dom, cur_linears, cur_quads

    def _search_component(
        self,
        domains: list[int],
        linears: list[_LinEq],
        quads: list[_QuadEq],
    ) -> dict[int, int] | None:
        """Exact backtracking search over a constraint system with component factoring."""
        self.nodes += 1
        if self.nodes > self.max_search_nodes:
            raise PotetoZKSolverTimeoutError(
                f"Exact R1CS solver exceeded {self.max_search_nodes} search nodes"
            )

        prop = self._propagate(domains, linears, quads)
        if prop is None:
            return None
        dom, active_lin, active_quad = prop

        # Identify variables still participating in active constraints
        quad_deg: dict[int, int] = {}
        tot_deg: dict[int, int] = {}
        constraint_var_groups: list[list[int]] = []

        for _, terms in active_lin:
            grp = [idx for idx, _ in terms if dom[idx].bit_count() > 1]
            if grp:
                constraint_var_groups.append(grp)
                for v in grp:
                    tot_deg[v] = tot_deg.get(v, 0) + 1

        for Ls, Rs, Os in active_quad:
            qvs = (
                {idx for idx, _ in Ls[1]}
                | {idx for idx, _ in Rs[1]}
                | {idx for idx, _ in Os[1]}
            )
            grp = [v for v in qvs if dom[v].bit_count() > 1]
            if grp:
                constraint_var_groups.append(grp)
                for v in grp:
                    tot_deg[v] = tot_deg.get(v, 0) + 1
                    quad_deg[v] = quad_deg.get(v, 0) + 1

        active_unfixed = list(tot_deg.keys())
        if not active_unfixed:
            # All active constraints satisfied; every narrowed dom[i] is non-empty
            # and already satisfies all dropped univariate constraints.
            return {i: (m & -m).bit_length() - 1 for i, m in enumerate(dom)}

        # Connected-component factoring on active_unfixed
        if len(active_unfixed) >= 2 and len(constraint_var_groups) >= 2:
            parent = {v: v for v in active_unfixed}

            def find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for grp in constraint_var_groups:
                r0 = find(grp[0])
                for v in grp[1:]:
                    rv = find(v)
                    if rv != r0:
                        parent[rv] = r0

            comps_map: dict[int, set[int]] = {}
            for v in active_unfixed:
                comps_map.setdefault(find(v), set()).add(v)

            if len(comps_map) >= 2:
                # Partition active constraints by component
                comp_list = sorted(
                    comps_map.values(),
                    key=lambda cv: (sum(dom[v].bit_count() for v in cv), len(cv)),
                )
                merged: dict[int, int] = {
                    i: (m & -m).bit_length() - 1
                    for i, m in enumerate(dom)
                }
                for comp_vars in comp_list:
                    c_lin = [
                        eq
                        for eq in active_lin
                        if any(idx in comp_vars for idx, _ in eq[1])
                    ]
                    c_quad = [
                        q
                        for q in active_quad
                        if any(
                            idx in comp_vars
                            for part in q
                            for idx, _ in part[1]
                        )
                    ]
                    sub_res = self._search_component(dom, c_lin, c_quad)
                    if sub_res is None:
                        return None
                    for v in comp_vars:
                        merged[v] = sub_res[v]
                return merged

        # Single connected component: collapse nonlinear (quadratic) constraints first,
        # then MRV (smallest domain, highest quad/total degree)
        branch_var = min(
            active_unfixed,
            key=lambda v: (
                0 if quad_deg.get(v, 0) > 0 else 1,
                dom[v].bit_count(),
                -quad_deg.get(v, 0),
                -tot_deg.get(v, 0),
                v,
            ),
        )
        for val in self._mask_values(dom[branch_var]):
            child_dom = dom.copy()
            child_dom[branch_var] = 1 << val
            sub = self._search_component(child_dom, active_lin, active_quad)
            if sub is not None:
                return sub
        return None

    def solve(self, init_domains: list[int]) -> list[int] | None:
        """Find a complete satisfying assignment in `init_domains`, or None if UNSAT."""
        partial = self._search_component(init_domains, self.base_linears, self.base_quads)
        if partial is None:
            return None
        assignment = [0] * self.n_vars
        for i in range(self.n_vars):
            if i in partial:
                assignment[i] = partial[i]
            else:
                m = init_domains[i]
                if m == 0:
                    return None
                lsb = m & -m
                assignment[i] = lsb.bit_length() - 1
        # Paranoid exact check against EVERY original circuit constraint
        for c in self.circuit.constraints:
            if not c.satisfied(assignment, self.p):
                raise RuntimeError(
                    f"Internal solver error: assignment violated constraint #{c.index}: {c.raw_text}"
                )
        return assignment

    def verify_case(
        self,
        inputs: Mapping[str, int],
        expected_outputs: Mapping[str, int],
    ) -> CaseVerificationResult:
        """Verify BOTH completeness (exists valid witness) and soundness (zero forgeries)."""
        start_nodes = self.nodes
        p = self.p
        sig_idx = self.circuit.signal_to_idx

        base_dom = [self.full_mask] * self.n_vars
        for name in self.circuit.inputs:
            if name not in inputs:
                raise PotetoZKError(f"Missing input value for '{name}'")
            val = inputs[name] % p
            base_dom[sig_idx[name]] = 1 << val

        exp_norm = {name: expected_outputs[name] % p for name in self.circuit.outputs}

        # 1. Completeness check: fix outputs == expected_outputs, find any valid witness
        comp_dom = base_dom.copy()
        for name, val in exp_norm.items():
            comp_dom[sig_idx[name]] = 1 << val
        comp_sol = self.solve(comp_dom)
        if comp_sol is None:
            return CaseVerificationResult(
                passed=False,
                violation_type="CompletenessViolation",
                violation_message=(
                    f"Completeness violation on inputs {dict(inputs)}: no witness satisfies "
                    f"all constraints with expected outputs {exp_norm} mod {p}"
                ),
                valid_witness=None,
                forgery=None,
                nodes_explored=self.nodes - start_nodes,
            )

        valid_witness = {w: comp_sol[sig_idx[w]] for w in self.circuit.witnesses}

        # 2. Soundness check: disjoint partition of (outputs != expected_outputs)
        out_names = self.circuit.outputs
        for j, out_j in enumerate(out_names):
            snd_dom = base_dom.copy()
            for prev in out_names[:j]:
                snd_dom[sig_idx[prev]] = 1 << exp_norm[prev]
            # Strictly exclude expected value for out_j
            snd_dom[sig_idx[out_j]] &= ~(1 << exp_norm[out_j])
            forged_sol = self.solve(snd_dom)
            if forged_sol is not None:
                forged_outputs = {o: forged_sol[sig_idx[o]] for o in out_names}
                forged_witness = {w: forged_sol[sig_idx[w]] for w in self.circuit.witnesses}
                forgery = ForgeryWitness(
                    inputs={k: inputs[k] for k in self.circuit.inputs},
                    expected_outputs=exp_norm,
                    forged_outputs=forged_outputs,
                    forged_witness=forged_witness,
                )
                return CaseVerificationResult(
                    passed=False,
                    violation_type="UnderConstrainedForgeryError",
                    violation_message=(
                        f"Soundness violation (under-constrained forgery) on inputs {dict(inputs)}: "
                        f"expected outputs {exp_norm}, forged outputs {forged_outputs} "
                        f"with witness {forged_witness} (all constraints satisfied mod {p})"
                    ),
                    valid_witness=valid_witness,
                    forgery=forgery,
                    nodes_explored=self.nodes - start_nodes,
                )

        return CaseVerificationResult(
            passed=True,
            violation_type=None,
            violation_message=None,
            valid_witness=valid_witness,
            forgery=None,
            nodes_explored=self.nodes - start_nodes,
        )


def verify_r1cs_soundness(
    circuit_or_source: R1CSCircuit | str,
    cases: Iterable[tuple[Mapping[str, int], Mapping[str, int]]],
    *,
    max_search_nodes: int = 200_000,
) -> SoundnessResult:
    """Verify 100% completeness and 100% soundness across all `(inputs, expected_outputs)` cases."""
    t0 = time.perf_counter()
    circuit = (
        parse_circuit(circuit_or_source)
        if isinstance(circuit_or_source, str)
        else circuit_or_source
    )
    solver = _ExactR1CSSolver(circuit, max_search_nodes=max_search_nodes)

    cases_checked = 0
    cases_passed = 0
    for inp, exp in cases:
        cases_checked += 1
        try:
            res = solver.verify_case(inp, exp)
        except PotetoZKSolverTimeoutError as exc:
            return SoundnessResult(
                passed=False,
                cases_checked=cases_checked,
                cases_passed=cases_passed,
                total_nodes=solver.nodes,
                violation_type="SolverTimeoutError",
                violation_message=f"On inputs {dict(inp)}: {exc}",
                failed_inputs=dict(inp),
                expected_outputs=dict(exp),
                forgery=None,
                elapsed_sec=time.perf_counter() - t0,
            )
        if not res.passed:
            return SoundnessResult(
                passed=False,
                cases_checked=cases_checked,
                cases_passed=cases_passed,
                total_nodes=solver.nodes,
                violation_type=res.violation_type,
                violation_message=res.violation_message,
                failed_inputs=dict(inp),
                expected_outputs=dict(exp),
                forgery=res.forgery,
                elapsed_sec=time.perf_counter() - t0,
            )
        cases_passed += 1

    return SoundnessResult(
        passed=True,
        cases_checked=cases_checked,
        cases_passed=cases_passed,
        total_nodes=solver.nodes,
        violation_type=None,
        violation_message=None,
        failed_inputs=None,
        expected_outputs=None,
        forgery=None,
        elapsed_sec=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# Deterministic Forgery Verifier (`verify_forgery`)
# ---------------------------------------------------------------------------


def _validate_signal_dict(
    raw: Any,
    expected_names: Sequence[str],
    prime: int,
    label: str,
) -> tuple[dict[str, int] | None, str | None]:
    if not isinstance(raw, dict):
        return None, f"'{label}' must be a JSON object mapping signal names to integers"
    exp_set = set(expected_names)
    got_set = set(raw.keys())
    missing = sorted(exp_set - got_set)
    extra = sorted(got_set - exp_set)
    if missing:
        return None, f"'{label}' missing required signal(s): {missing}"
    if extra:
        return None, f"'{label}' contains unknown signal(s): {extra}"
    clean: dict[str, int] = {}
    for k in expected_names:
        v = raw[k]
        if isinstance(v, bool) or not isinstance(v, int):
            return None, f"'{label}.{k}' must be an integer, got {v!r}"
        if not (0 <= v < prime):
            return None, (
                f"'{label}.{k}' value {v} is outside canonical field range 0..{prime - 1}"
            )
        clean[k] = v
    return clean, None


def verify_forgery(
    circuit_or_source: R1CSCircuit | str,
    inputs: Any,
    outputs: Any,
    witness: Any,
    *,
    expected_outputs_fn: Callable[[dict[str, int]], dict[str, int]],
    valid_input_fn: Callable[[dict[str, int]], bool] | None = None,
) -> ForgeryCheckResult:
    """Deterministically verify a claimed malicious witness forgery against an R1CS circuit."""
    circuit = (
        parse_circuit(circuit_or_source)
        if isinstance(circuit_or_source, str)
        else circuit_or_source
    )
    p = circuit.prime

    inp_clean, err = _validate_signal_dict(inputs, circuit.inputs, p, "inputs")
    if err is not None or inp_clean is None:
        return ForgeryCheckResult(False, "InvalidInputs", err, None, None)

    if valid_input_fn is not None and not valid_input_fn(inp_clean):
        return ForgeryCheckResult(
            False,
            "InputOutOfDomain",
            f"Claimed inputs {inp_clean} lie outside the claimed valid input domain",
            None,
            None,
        )

    out_clean, err = _validate_signal_dict(outputs, circuit.outputs, p, "outputs")
    if err is not None or out_clean is None:
        return ForgeryCheckResult(False, "InvalidOutputs", err, None, None)

    wit_clean, err = _validate_signal_dict(
        {} if witness is None and not circuit.witnesses else witness,
        circuit.witnesses,
        p,
        "witness",
    )
    if err is not None or wit_clean is None:
        return ForgeryCheckResult(False, "InvalidWitness", err, None, None)

    expected_out = {k: v % p for k, v in expected_outputs_fn(inp_clean).items()}
    if all(out_clean[k] == expected_out[k] for k in circuit.outputs):
        return ForgeryCheckResult(
            False,
            "NotAForgery",
            (
                f"Claimed outputs {out_clean} match expected outputs {expected_out} "
                f"for inputs {inp_clean}; a forgery MUST produce outputs != expected"
            ),
            None,
            None,
        )

    full_assignment: dict[str, int] = {}
    full_assignment.update(inp_clean)
    full_assignment.update(out_clean)
    full_assignment.update(wit_clean)
    vec = [full_assignment[s] for s in circuit.signals]

    for c in circuit.constraints:
        if not c.satisfied(vec, p):
            return ForgeryCheckResult(
                False,
                "ConstraintViolated",
                f"Forgery violates constraint #{c.index} mod {p}: {c.raw_text}",
                c.index,
                c.raw_text,
            )

    return ForgeryCheckResult(
        valid_forgery=True,
        error_type=None,
        error=None,
        failed_constraint_index=None,
        failed_constraint_text=None,
    )


__all__ = [
    "PotetoZKError",
    "PotetoZKParseError",
    "PotetoZKRankError",
    "PotetoZKBudgetError",
    "PotetoZKSolverTimeoutError",
    "CompletenessViolation",
    "UnderConstrainedForgeryError",
    "MAX_SOLVER_PRIME",
    "is_prime",
    "mod_inv",
    "mod_sqrt",
    "solve_univariate_quadratic_mask",
    "LinearForm",
    "Constraint",
    "R1CSCircuit",
    "ForgeryWitness",
    "CaseVerificationResult",
    "SoundnessResult",
    "ForgeryCheckResult",
    "parse_circuit",
    "validate_circuit",
    "verify_r1cs_soundness",
    "verify_forgery",
]
