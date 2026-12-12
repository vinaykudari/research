"""PotetoMPC: Free-XOR MPC / FHE Multiplicative-Complexity-Minimal Boolean Circuit Language.

Inspired by real-world cryptographic circuit compilation for Free-XOR Garbled Circuits
(Kolesnikov-Schneider), GMW / Beaver-triple MPC, TFHE / BGV / BFV homomorphic encryption,
and masked hardware S-box synthesis (Boyar-Peralta, Canright, Stoffelen):

  - Boolean basis is strictly `{XOR (^), NOT (! or ~), AND (&)}` plus constants `0`, `1`.
  - `XOR` and `NOT` are **free**: 0 `AND` cost and 0 `AND`-depth.
  - Every `&` AST node costs exactly **1 `AND` gate** and increments `AND`-depth by **+1**:
        depth(input) = depth(0) = depth(1) = 0
        depth(!a)    = depth(a)
        depth(a ^ b) = max(depth(a), depth(b))
        depth(a & b) = max(depth(a), depth(b)) + 1
    Circuit `and_depth` = max(depth(y_i) for declared output wire y_i).
  - The OR operator `|` (and `||`, `&&`, arithmetic/comparison ops) is statically rejected
    with `PotetoMPCOpError` so every nonlinear multiplication is explicit (`a | b` must be
    written `a ^ b ^ (a & b)`).
  - Strict Static Single Assignment (SSA): no re-assigning inputs or previously defined wires,
    no forward/undefined references, zero cycles, and every declared output wire must be defined.
  - Exact bit-parallel 2^n truth-table verifier using Python arbitrary-precision bitmasks,
    evaluating all 2^n input combinations simultaneously in sub-millisecond time for n <= 12.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# Exception Hierarchy
# ---------------------------------------------------------------------------


class PotetoMPCError(Exception):
    """Base exception for all PotetoMPC syntax, operator, SSA, and budget errors."""


class PotetoMPCParseError(PotetoMPCError):
    """Raised on lexical or syntactic errors (including integer constants other than 0/1)."""


class PotetoMPCOpError(PotetoMPCError):
    """Raised on forbidden operators (e.g. `|`, `||`, `&&`, `+`, `*`)."""


class PotetoMPCSsaError(PotetoMPCError):
    """Raised on SSA violations, undefined/duplicate wires, missing outputs, or signature mismatch."""


class PotetoMPCBudgetError(PotetoMPCError):
    """Raised when a circuit exceeds `max_and` or `max_depth` (or optional `max_xor`)."""

    def __init__(self, message: str, *, stats: CircuitStats | None = None) -> None:
        super().__init__(message)
        self.stats = stats


# ---------------------------------------------------------------------------
# Constants & Token Definitions
# ---------------------------------------------------------------------------

KEYWORDS: frozenset[str] = frozenset({"circuit"})

MAX_DEFAULT_INPUTS: int = 16


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int
    col: int


_FORBIDDEN_TWO_CHAR_OPS: dict[str, str] = {
    "||": (
        "Forbidden OR operator '||' in PotetoMPC; express boolean OR explicitly as "
        "'a ^ b ^ (a & b)' so every nonlinear AND gate is accounted for."
    ),
    "&&": (
        "Forbidden operator '&&' in PotetoMPC; use bitwise AND '&' for 1-bit boolean "
        "multiplication."
    ),
    "==": (
        "Forbidden comparison operator '==' in PotetoMPC; express 1-bit equality as "
        "'!(a ^ b)' or '(a ^ b ^ 1)'."
    ),
    "!=": (
        "Forbidden comparison operator '!=' in PotetoMPC; express 1-bit inequality as "
        "'a ^ b'."
    ),
    "<=": "Forbidden operator '<=' in PotetoMPC; only '^', '&', and '!' / '~' are allowed.",
    ">=": "Forbidden operator '>=' in PotetoMPC; only '^', '&', and '!' / '~' are allowed.",
    "<<": "Forbidden operator '<<' in PotetoMPC; only '^', '&', and '!' / '~' are allowed.",
    ">>": "Forbidden operator '>>' in PotetoMPC; only '^', '&', and '!' / '~' are allowed.",
}

_FORBIDDEN_ONE_CHAR_OPS: dict[str, str] = {
    "|": (
        "Forbidden OR operator '|' in PotetoMPC; express boolean OR explicitly as "
        "'a ^ b ^ (a & b)' so every nonlinear AND gate is accounted for."
    ),
    "+": "Forbidden operator '+' in PotetoMPC; use '^' for GF(2) addition (XOR).",
    "-": "Forbidden operator '-' in PotetoMPC; only '^', '&', and '!' / '~' are allowed.",
    "*": "Forbidden operator '*' in PotetoMPC; use '&' for GF(2) multiplication (AND).",
    "/": "Forbidden operator '/' in PotetoMPC; only '^', '&', and '!' / '~' are allowed.",
    "%": "Forbidden operator '%' in PotetoMPC; only '^', '&', and '!' / '~' are allowed.",
    "<": "Forbidden operator '<' in PotetoMPC; only '^', '&', and '!' / '~' are allowed.",
    ">": "Forbidden operator '>' in PotetoMPC; only '^', '&', and '!' / '~' are allowed.",
    "?": "Forbidden ternary operator '?' in PotetoMPC; express MUX as 'b ^ (sel & (a ^ b))'.",
    ":": "Forbidden operator ':' in PotetoMPC; express MUX as 'b ^ (sel & (a ^ b))'.",
}

_ONE_CHAR_TOKENS: dict[str, str] = {
    "(": "LPAREN",
    ")": "RPAREN",
    "{": "LBRACE",
    "}": "RBRACE",
    ",": "COMMA",
    ";": "SEMI",
    "=": "ASSIGN",
    "^": "XOR",
    "&": "AND",
    "!": "NOT",
    "~": "NOT",
}


# ---------------------------------------------------------------------------
# Lexer
# ---------------------------------------------------------------------------


def tokenize(source: str) -> list[Token]:
    """Tokenize PotetoMPC source code, rejecting forbidden operators with `PotetoMPCOpError`."""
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

        # Line comment: // ...
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            i += 2
            col += 2
            while i < n and source[i] != "\n":
                i += 1
                col += 1
            continue

        # Block comment: /* ... */
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            start_line, start_col = line, col
            i += 2
            col += 2
            closed = False
            while i + 1 < n:
                if source[i] == "*" and source[i + 1] == "/":
                    i += 2
                    col += 2
                    closed = True
                    break
                if source[i] == "\n":
                    line += 1
                    col = 1
                else:
                    col += 1
                i += 1
            if not closed:
                raise PotetoMPCParseError(
                    f"Unterminated block comment starting at line {start_line}, col {start_col}"
                )
            continue

        # Arrow token: ->
        if ch == "-" and i + 1 < n and source[i + 1] == ">":
            tokens.append(Token("ARROW", "->", line, col))
            i += 2
            col += 2
            continue

        # Forbidden two-char operators (checked before one-char tokens so ||, &&, !=, == catch cleanly)
        if i + 1 < n:
            two = source[i : i + 2]
            if two in _FORBIDDEN_TWO_CHAR_OPS:
                raise PotetoMPCOpError(
                    f"Line {line}, col {col}: {_FORBIDDEN_TWO_CHAR_OPS[two]}"
                )

        # Forbidden one-char operators (notably '|')
        if ch in _FORBIDDEN_ONE_CHAR_OPS:
            raise PotetoMPCOpError(
                f"Line {line}, col {col}: {_FORBIDDEN_ONE_CHAR_OPS[ch]}"
            )

        # Valid single-char punctuation / operators
        if ch in _ONE_CHAR_TOKENS:
            tokens.append(Token(_ONE_CHAR_TOKENS[ch], ch, line, col))
            i += 1
            col += 1
            continue

        # Numeric literal: only boolean constants 0 and 1 are permitted
        if ch.isdigit():
            start_col = col
            start = i
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
                col += 1
            lit = source[start:i]
            if lit not in ("0", "1"):
                raise PotetoMPCParseError(
                    f"Line {line}, col {start_col}: Invalid literal {lit!r}; "
                    "only boolean constants '0' and '1' are allowed in PotetoMPC."
                )
            tokens.append(Token("CONST", lit, line, start_col))
            continue

        # Identifier or keyword
        if ch.isalpha() or ch == "_":
            start_col = col
            start = i
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
                col += 1
            ident = source[start:i]
            kind = "CIRCUIT" if ident == "circuit" else "IDENT"
            tokens.append(Token(kind, ident, line, start_col))
            continue

        raise PotetoMPCParseError(
            f"Line {line}, col {col}: Unexpected character {ch!r}"
        )

    tokens.append(Token("EOF", "", line, col))
    return tokens


# ---------------------------------------------------------------------------
# AST Definitions
# ---------------------------------------------------------------------------


class Expr:
    """Base AST node for PotetoMPC boolean expressions."""

    line: int
    col: int


@dataclass(frozen=True)
class ConstExpr(Expr):
    value: int
    line: int
    col: int


@dataclass(frozen=True)
class WireExpr(Expr):
    name: str
    line: int
    col: int


@dataclass(frozen=True)
class NotExpr(Expr):
    op: str
    operand: Expr
    line: int
    col: int


@dataclass(frozen=True)
class BinaryExpr(Expr):
    op: str  # '^' or '&'
    left: Expr
    right: Expr
    line: int
    col: int


@dataclass(frozen=True)
class AssignStmt:
    target: str
    expr: Expr
    line: int
    col: int


@dataclass(frozen=True)
class Circuit:
    name: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    stmts: tuple[AssignStmt, ...]
    line: int
    col: int


# ---------------------------------------------------------------------------
# Recursive-Descent Parser
# ---------------------------------------------------------------------------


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
            got = "end of input" if tok.kind == "EOF" else repr(tok.value)
            raise PotetoMPCParseError(
                f"Line {tok.line}, col {tok.col}: Expected {expected}, got {got}"
            )
        return self.advance()

    def parse_program(self) -> Circuit:
        circuit = self.parse_circuit()
        if self.peek().kind != "EOF":
            tok = self.peek()
            raise PotetoMPCParseError(
                f"Line {tok.line}, col {tok.col}: Unexpected trailing token {tok.value!r} "
                "after circuit definition"
            )
        return circuit

    def parse_circuit(self) -> Circuit:
        kw = self.expect("CIRCUIT", "'circuit' keyword")
        name_tok = self.expect("IDENT", "circuit name")
        self.expect("LPAREN", "'('")
        inputs = self._parse_ident_list("input wire name")
        self.expect("RPAREN", "')'")
        self.expect("ARROW", "'->'")

        # Support both `-> (y0, ..., ym)` and single-output shorthand `-> y0`
        if self.peek().kind == "LPAREN":
            self.advance()
            outputs = self._parse_ident_list("output wire name")
            self.expect("RPAREN", "')'")
        else:
            out_tok = self.expect("IDENT", "output wire name or '('")
            outputs = (out_tok.value,)

        self.expect("LBRACE", "'{'")
        stmts: list[AssignStmt] = []
        while self.peek().kind != "RBRACE":
            if self.peek().kind == "EOF":
                tok = self.peek()
                raise PotetoMPCParseError(
                    f"Line {tok.line}, col {tok.col}: Unterminated circuit body (missing '}}')"
                )
            stmts.append(self.parse_stmt())
        self.expect("RBRACE", "'}'")

        return Circuit(
            name=name_tok.value,
            inputs=inputs,
            outputs=outputs,
            stmts=tuple(stmts),
            line=kw.line,
            col=kw.col,
        )

    def _parse_ident_list(self, item_desc: str) -> tuple[str, ...]:
        first = self.expect("IDENT", item_desc)
        items = [first.value]
        while self.peek().kind == "COMMA":
            self.advance()
            items.append(self.expect("IDENT", item_desc).value)
        return tuple(items)

    def parse_stmt(self) -> AssignStmt:
        tok = self.peek()
        if tok.kind == "IDENT" and tok.value == "let" and self.peek(1).kind == "IDENT":
            raise PotetoMPCParseError(
                f"Line {tok.line}, col {tok.col}: Unexpected 'let' keyword; PotetoMPC uses "
                "direct SSA assignments 'wire = expr;' without 'let'."
            )
        if tok.kind == "IDENT" and tok.value == "return" and self.peek(1).kind != "ASSIGN":
            raise PotetoMPCParseError(
                f"Line {tok.line}, col {tok.col}: Unexpected 'return' statement; assign every "
                "declared output wire directly (e.g., 'y0 = ...;')."
            )
        target_tok = self.expect("IDENT", "target wire identifier")
        self.expect("ASSIGN", "'='")
        expr = self.parse_expr()
        self.expect("SEMI", "';'")
        return AssignStmt(
            target=target_tok.value,
            expr=expr,
            line=target_tok.line,
            col=target_tok.col,
        )

    def parse_expr(self) -> Expr:
        return self.parse_xor()

    def parse_xor(self) -> Expr:
        left = self.parse_and()
        while self.peek().kind == "XOR":
            op_tok = self.advance()
            right = self.parse_and()
            left = BinaryExpr(op="^", left=left, right=right, line=op_tok.line, col=op_tok.col)
        return left

    def parse_and(self) -> Expr:
        left = self.parse_unary()
        while self.peek().kind == "AND":
            op_tok = self.advance()
            right = self.parse_unary()
            left = BinaryExpr(op="&", left=left, right=right, line=op_tok.line, col=op_tok.col)
        return left

    def parse_unary(self) -> Expr:
        if self.peek().kind == "NOT":
            op_tok = self.advance()
            operand = self.parse_unary()
            return NotExpr(op=op_tok.value, operand=operand, line=op_tok.line, col=op_tok.col)
        return self.parse_primary()

    def parse_primary(self) -> Expr:
        tok = self.peek()
        if tok.kind == "CONST":
            self.advance()
            return ConstExpr(value=int(tok.value), line=tok.line, col=tok.col)
        if tok.kind == "IDENT":
            self.advance()
            return WireExpr(name=tok.value, line=tok.line, col=tok.col)
        if tok.kind == "LPAREN":
            self.advance()
            inner = self.parse_expr()
            self.expect("RPAREN", "')'")
            return inner
        got = "end of input" if tok.kind == "EOF" else repr(tok.value)
        raise PotetoMPCParseError(
            f"Line {tok.line}, col {tok.col}: Expected wire name, '0', '1', '!', '~', or '(', got {got}"
        )


def parse(source: str) -> Circuit:
    """Lex and parse PotetoMPC source code into a `Circuit` AST."""
    if not isinstance(source, str):
        raise PotetoMPCParseError(f"Source code must be a string, got {type(source).__name__}")
    tokens = tokenize(source)
    return _Parser(tokens).parse_program()


# ---------------------------------------------------------------------------
# Static SSA Checking, Exact AND-Count & AND-Depth Accounting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CircuitStats:
    circuit_name: str
    num_inputs: int
    num_outputs: int
    num_stmts: int
    and_count: int
    and_depth: int
    xor_count: int
    not_count: int
    output_depths: dict[str, int]
    wire_depths: dict[str, int]


@dataclass(frozen=True)
class CompiledCircuit:
    circuit: Circuit
    stats: CircuitStats


def compile_circuit(
    source: str | Circuit,
    *,
    circuit_name: str | None = "solve",
    num_inputs: int | None = None,
    num_outputs: int | None = None,
    expected_inputs: Sequence[str] | None = None,
    expected_outputs: Sequence[str] | None = None,
    max_and: int | None = None,
    max_depth: int | None = None,
    max_xor: int | None = None,
) -> CompiledCircuit:
    """Parse (if str), statically enforce strict SSA & signature, compute exact AND metrics,
    and enforce `max_and` / `max_depth` budgets.
    """
    circuit = parse(source) if isinstance(source, str) else source

    # Signature checks
    if circuit_name is not None and circuit.name != circuit_name:
        raise PotetoMPCSsaError(
            f"Line {circuit.line}: Expected circuit named {circuit_name!r}, got {circuit.name!r}"
        )

    # Duplicate input / output / overlap checks
    seen_inputs: set[str] = set()
    for name in circuit.inputs:
        if name in seen_inputs:
            raise PotetoMPCSsaError(
                f"Line {circuit.line}: Duplicate input wire {name!r} in circuit header"
            )
        seen_inputs.add(name)

    seen_outputs: set[str] = set()
    for name in circuit.outputs:
        if name in seen_outputs:
            raise PotetoMPCSsaError(
                f"Line {circuit.line}: Duplicate output wire {name!r} in circuit header"
            )
        if name in seen_inputs:
            raise PotetoMPCSsaError(
                f"Line {circuit.line}: Output wire {name!r} cannot share a name with an input wire"
            )
        seen_outputs.add(name)

    if num_inputs is not None and len(circuit.inputs) != num_inputs:
        raise PotetoMPCSsaError(
            f"Line {circuit.line}: Expected {num_inputs} input wire(s), got {len(circuit.inputs)} "
            f"({', '.join(circuit.inputs)})"
        )
    if num_outputs is not None and len(circuit.outputs) != num_outputs:
        raise PotetoMPCSsaError(
            f"Line {circuit.line}: Expected {num_outputs} output wire(s), got {len(circuit.outputs)} "
            f"({', '.join(circuit.outputs)})"
        )
    if expected_inputs is not None and tuple(expected_inputs) != circuit.inputs:
        raise PotetoMPCSsaError(
            f"Line {circuit.line}: Expected inputs {tuple(expected_inputs)}, got {circuit.inputs}"
        )
    if expected_outputs is not None and tuple(expected_outputs) != circuit.outputs:
        raise PotetoMPCSsaError(
            f"Line {circuit.line}: Expected outputs {tuple(expected_outputs)}, got {circuit.outputs}"
        )

    # Strict SSA pass + exact gate & depth accounting
    defined_line: dict[str, int] = {inp: circuit.line for inp in circuit.inputs}
    wire_depths: dict[str, int] = {inp: 0 for inp in circuit.inputs}
    and_count = 0
    xor_count = 0
    not_count = 0

    def analyze_expr(expr: Expr) -> int:
        nonlocal and_count, xor_count, not_count
        if isinstance(expr, ConstExpr):
            return 0
        if isinstance(expr, WireExpr):
            if expr.name not in defined_line:
                raise PotetoMPCSsaError(
                    f"Line {expr.line}, col {expr.col}: Undefined wire {expr.name!r} "
                    "(wires must be declared as inputs or assigned before use in strict SSA)"
                )
            return wire_depths[expr.name]
        if isinstance(expr, NotExpr):
            not_count += 1
            return analyze_expr(expr.operand)
        if isinstance(expr, BinaryExpr):
            d_left = analyze_expr(expr.left)
            d_right = analyze_expr(expr.right)
            if expr.op == "^":
                xor_count += 1
                return d_left if d_left >= d_right else d_right
            if expr.op == "&":
                and_count += 1
                return (d_left if d_left >= d_right else d_right) + 1
            raise PotetoMPCOpError(f"Line {expr.line}: Unsupported operator {expr.op!r}")
        raise PotetoMPCParseError(f"Unknown AST expression node: {type(expr).__name__}")

    for stmt in circuit.stmts:
        # Analyze RHS first so self-referential assignments (`t0 = t0 ^ x0;`) report undefined/SSA cleanly
        if stmt.target in defined_line:
            if stmt.target in seen_inputs:
                raise PotetoMPCSsaError(
                    f"Line {stmt.line}, col {stmt.col}: Cannot re-assign input wire {stmt.target!r} "
                    "(strict SSA forbids overwriting inputs)"
                )
            raise PotetoMPCSsaError(
                f"Line {stmt.line}, col {stmt.col}: SSA violation — wire {stmt.target!r} "
                f"was already assigned on line {defined_line[stmt.target]}"
            )
        expr_depth = analyze_expr(stmt.expr)
        defined_line[stmt.target] = stmt.line
        wire_depths[stmt.target] = expr_depth

    # Verify every declared output wire is assigned
    missing_outputs = [out for out in circuit.outputs if out not in defined_line]
    if missing_outputs:
        raise PotetoMPCSsaError(
            f"Line {circuit.line}: Declared output wire(s) never assigned: {', '.join(missing_outputs)}"
        )

    output_depths = {out: wire_depths[out] for out in circuit.outputs}
    and_depth = max(output_depths.values(), default=0)

    stats = CircuitStats(
        circuit_name=circuit.name,
        num_inputs=len(circuit.inputs),
        num_outputs=len(circuit.outputs),
        num_stmts=len(circuit.stmts),
        and_count=and_count,
        and_depth=and_depth,
        xor_count=xor_count,
        not_count=not_count,
        output_depths=output_depths,
        wire_depths=wire_depths,
    )

    # Budget enforcement (attaches stats to exception so callers can still inspect metrics)
    if max_and is not None and and_count > max_and:
        raise PotetoMPCBudgetError(
            f"AND-gate budget exceeded: circuit uses {and_count} AND gate(s), "
            f"maximum allowed is {max_and}",
            stats=stats,
        )
    if max_depth is not None and and_depth > max_depth:
        raise PotetoMPCBudgetError(
            f"AND-depth budget exceeded: circuit has AND-depth {and_depth}, "
            f"maximum allowed is {max_depth}",
            stats=stats,
        )
    if max_xor is not None and xor_count > max_xor:
        raise PotetoMPCBudgetError(
            f"XOR-gate budget exceeded: circuit uses {xor_count} XOR gate(s), "
            f"maximum allowed is {max_xor}",
            stats=stats,
        )

    return CompiledCircuit(circuit=circuit, stats=stats)


def check_circuit(
    source: str | Circuit,
    *,
    circuit_name: str | None = "solve",
    num_inputs: int | None = None,
    num_outputs: int | None = None,
    expected_inputs: Sequence[str] | None = None,
    expected_outputs: Sequence[str] | None = None,
    max_and: int | None = None,
    max_depth: int | None = None,
    max_xor: int | None = None,
) -> CircuitStats:
    """Validate a PotetoMPC circuit and return its exact `CircuitStats`."""
    return compile_circuit(
        source,
        circuit_name=circuit_name,
        num_inputs=num_inputs,
        num_outputs=num_outputs,
        expected_inputs=expected_inputs,
        expected_outputs=expected_outputs,
        max_and=max_and,
        max_depth=max_depth,
        max_xor=max_xor,
    ).stats


# ---------------------------------------------------------------------------
# Bit-Parallel 2^n Truth-Table Simulator & Verifier
# ---------------------------------------------------------------------------


@lru_cache(maxsize=32)
def _build_input_bitmasks(n: int) -> tuple[tuple[int, ...], int]:
    """Construct big-endian 2^n-bit input masks in O(n) big-integer operations.

    Bit `v` (for `0 <= v < 2^n`) of `masks[i]` equals `(v >> (n - 1 - i)) & 1`.
    Thus `masks[0]` is the MSB (`x0`) and `masks[n-1]` is the LSB (`x_{n-1}`).
    """
    num_rows = 1 << n
    full_mask = (1 << num_rows) - 1
    masks: list[int] = []
    for i in range(n):
        bit_pos = n - 1 - i
        half = 1 << bit_pos
        period = half << 1
        unit = ((1 << half) - 1) << half
        # Geometric sum of 2^(k * period) across all blocks in [0, 2^n)
        rep = full_mask // ((1 << period) - 1)
        masks.append(rep * unit)
    return tuple(masks), full_mask


def evaluate_bitmasks(
    compiled: CompiledCircuit,
    *,
    max_inputs: int = MAX_DEFAULT_INPUTS,
) -> tuple[list[int], int]:
    """Evaluate all 2^n input combinations simultaneously via Python arbitrary-precision bitmasks.

    Returns `(output_masks, full_mask)` where `output_masks[j]` is a 2^n-bit integer whose
    bit `v` is the boolean value of `outputs[j]` on big-endian input `v`.
    """
    circuit = compiled.circuit
    n = len(circuit.inputs)
    if n > max_inputs:
        raise PotetoMPCBudgetError(
            f"Circuit has {n} inputs (2^{n} truth-table rows), exceeding max_inputs={max_inputs}",
            stats=compiled.stats,
        )

    in_masks, full_mask = _build_input_bitmasks(n)
    env: dict[str, int] = dict(zip(circuit.inputs, in_masks))

    def eval_expr(expr: Expr) -> int:
        if isinstance(expr, ConstExpr):
            return full_mask if expr.value else 0
        if isinstance(expr, WireExpr):
            return env[expr.name]
        if isinstance(expr, NotExpr):
            return eval_expr(expr.operand) ^ full_mask
        if isinstance(expr, BinaryExpr):
            lv = eval_expr(expr.left)
            rv = eval_expr(expr.right)
            if expr.op == "^":
                return lv ^ rv
            return lv & rv
        raise PotetoMPCParseError(f"Unknown AST expression node: {type(expr).__name__}")

    for stmt in circuit.stmts:
        env[stmt.target] = eval_expr(stmt.expr)

    out_masks = [env[out] for out in circuit.outputs]
    return out_masks, full_mask


def simulate_truth_table(
    source: str | Circuit | CompiledCircuit,
    *,
    circuit_name: str | None = "solve",
    max_and: int | None = None,
    max_depth: int | None = None,
    max_inputs: int = MAX_DEFAULT_INPUTS,
) -> tuple[list[int], CircuitStats]:
    """Simulate a PotetoMPC circuit across all 2^n inputs and return `(truth_table, stats)`.

    Big-endian output packing: `truth_table[v] = (y0 << (m-1)) | ... | y_{m-1}`.
    """
    if isinstance(source, CompiledCircuit):
        compiled = source
    else:
        compiled = compile_circuit(
            source,
            circuit_name=circuit_name,
            max_and=max_and,
            max_depth=max_depth,
        )

    n = compiled.stats.num_inputs
    m = compiled.stats.num_outputs
    num_rows = 1 << n
    out_masks, _ = evaluate_bitmasks(compiled, max_inputs=max_inputs)

    table: list[int] = [0] * num_rows
    for j, mask in enumerate(out_masks):
        out_bit = 1 << (m - 1 - j)
        # Iterate only over set bits if sparse, or direct scan for dense masks
        for v in range(num_rows):
            if (mask >> v) & 1:
                table[v] |= out_bit
    return table, compiled.stats


def evaluate_truth_table(
    source: str,
    expected_table: Sequence[int],
    *,
    num_inputs: int | None = None,
    num_outputs: int | None = None,
    circuit_name: str | None = "solve",
    expected_inputs: Sequence[str] | None = None,
    expected_outputs: Sequence[str] | None = None,
    max_and: int | None = None,
    max_depth: int | None = None,
    max_inputs: int = MAX_DEFAULT_INPUTS,
) -> dict[str, Any]:
    """Verify a PotetoMPC circuit against 100% of 2^n truth-table entries.

    Follows the Study 01/02/03 evaluation dict schema:
      `passed`, `num_passed`, `num_total`, `and_count`, `and_depth`, `xor_count`,
      `not_count`, `error_type`, `error_message`, `first_failure`.
    On any truth-table mismatch, `error_type` is always `"WrongAnswer"` (never `None`).
    """
    num_total = len(expected_table)
    if num_total == 0 or (num_total & (num_total - 1)) != 0:
        raise ValueError(f"expected_table length must be a power of 2, got {num_total}")
    inferred_n = num_total.bit_length() - 1
    if num_inputs is not None and num_inputs != inferred_n:
        raise ValueError(
            f"expected_table has length {num_total} (2^{inferred_n}), incompatible with num_inputs={num_inputs}"
        )
    n = inferred_n

    try:
        compiled = compile_circuit(
            source,
            circuit_name=circuit_name,
            num_inputs=n,
            num_outputs=num_outputs,
            expected_inputs=expected_inputs,
            expected_outputs=expected_outputs,
            max_and=max_and,
            max_depth=max_depth,
        )
        out_masks, _ = evaluate_bitmasks(compiled, max_inputs=max_inputs)
    except PotetoMPCBudgetError as err:
        st = err.stats
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": num_total,
            "and_count": None if st is None else st.and_count,
            "and_depth": None if st is None else st.and_depth,
            "xor_count": None if st is None else st.xor_count,
            "not_count": None if st is None else st.not_count,
            "error_type": type(err).__name__,
            "error_message": str(err),
            "first_failure": None,
        }
    except PotetoMPCError as err:
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": num_total,
            "and_count": None,
            "and_depth": None,
            "xor_count": None,
            "not_count": None,
            "error_type": type(err).__name__,
            "error_message": str(err),
            "first_failure": None,
        }

    stats = compiled.stats
    m = stats.num_outputs
    max_val = (1 << m) - 1

    # Pack expected output bitmasks (big-endian: y0 = MSB, y_{m-1} = LSB)
    exp_masks = [0] * m
    for v, val in enumerate(expected_table):
        if not isinstance(val, int) or isinstance(val, bool) or val < 0 or val > max_val:
            raise ValueError(
                f"expected_table[{v}]={val!r} out of range 0..{max_val} for {m}-bit output"
            )
        if val:
            bit_v = 1 << v
            for j in range(m):
                if (val >> (m - 1 - j)) & 1:
                    exp_masks[j] |= bit_v

    diff_mask = 0
    for j in range(m):
        diff_mask |= out_masks[j] ^ exp_masks[j]

    num_failed = diff_mask.bit_count()
    num_passed = num_total - num_failed

    if num_failed == 0:
        return {
            "passed": True,
            "num_passed": num_total,
            "num_total": num_total,
            "and_count": stats.and_count,
            "and_depth": stats.and_depth,
            "xor_count": stats.xor_count,
            "not_count": stats.not_count,
            "error_type": None,
            "error_message": None,
            "first_failure": None,
        }

    # Exact lowest-index failing input bitstring
    fail_v = (diff_mask & -diff_mask).bit_length() - 1
    expected_val = expected_table[fail_v]
    actual_val = 0
    for j in range(m):
        if (out_masks[j] >> fail_v) & 1:
            actual_val |= 1 << (m - 1 - j)

    x_bits = format(fail_v, f"0{n}b")
    exp_bits = format(expected_val, f"0{m}b")
    act_bits = format(actual_val, f"0{m}b")
    first_failure = {
        "input_index": fail_v,
        "input_bits": x_bits,
        "expected": expected_val,
        "actual": actual_val,
        "expected_bits": exp_bits,
        "actual_bits": act_bits,
    }
    return {
        "passed": False,
        "num_passed": num_passed,
        "num_total": num_total,
        "and_count": stats.and_count,
        "and_depth": stats.and_depth,
        "xor_count": stats.xor_count,
        "not_count": stats.not_count,
        "error_type": "WrongAnswer",
        "error_message": (
            f"WrongAnswer on input x={x_bits} (index {fail_v}): "
            f"expected {expected_val} ({exp_bits}), got {actual_val} ({act_bits}) "
            f"[{num_passed}/{num_total} inputs passed]"
        ),
        "first_failure": first_failure,
    }


# ---------------------------------------------------------------------------
# Algebraic Normal Form (ANF) & S-Box Cryptographic Analysis Utilities
# ---------------------------------------------------------------------------


def compute_anf(bit_table: Sequence[int], n: int) -> list[int]:
    """Compute the Algebraic Normal Form (Zhegalkin / Möbius transform) over F_2[x0..x_{n-1}].

    Entry `anf[mask]` is the F_2 coefficient of the monomial `prod_{i: (mask >> (n-1-i)) & 1} x_i`.
    """
    expected_len = 1 << n
    if len(bit_table) != expected_len:
        raise ValueError(f"Expected {expected_len} truth-table bits, got {len(bit_table)}")
    coeffs = [int(b) & 1 for b in bit_table]
    for i in range(n):
        step = 1 << i
        for j in range(expected_len):
            if j & step:
                coeffs[j] ^= coeffs[j ^ step]
    return coeffs


def algebraic_degree(bit_table: Sequence[int], n: int) -> int:
    """Return the exact algebraic degree of an n-variable Boolean function (-1 for constant 0)."""
    coeffs = compute_anf(bit_table, n)
    return max((mask.bit_count() for mask, c in enumerate(coeffs) if c), default=-1)


def sbox_output_degrees(table: Sequence[int], n: int, m: int) -> list[int]:
    """Return `[deg(y0), ..., deg(y_{m-1})]` for an n-to-m bit S-box truth table."""
    return [
        algebraic_degree([(y >> (m - 1 - j)) & 1 for y in table], n)
        for j in range(m)
    ]


def sbox_nonlinear_rank(table: Sequence[int], n: int, m: int) -> int:
    """Return dim(span(y0..y_{m-1}) mod Affine(x0..x_{n-1})) over F_2.

    Every AND gate contributes at most 1 to this rank, so `MC(S) >= sbox_nonlinear_rank(S)`.
    """
    num_rows = 1 << n
    nonlin_masks = [mask for mask in range(num_rows) if mask.bit_count() >= 2]
    basis: list[int] = []
    for j in range(m):
        coeffs = compute_anf([(y >> (m - 1 - j)) & 1 for y in table], n)
        vec = 0
        for idx, mask in enumerate(nonlin_masks):
            if coeffs[mask]:
                vec |= 1 << idx
        x = vec
        for b in basis:
            if (x ^ b) < x:
                x ^= b
        if x:
            basis.append(x)
            basis.sort(reverse=True)
    return len(basis)


def is_bijection(table: Sequence[int], n: int) -> bool:
    """Return True iff `table` is a permutation of `0..(2^n - 1)`."""
    num_rows = 1 << n
    return len(table) == num_rows and set(table) == set(range(num_rows))


__all__ = [
    "PotetoMPCError",
    "PotetoMPCParseError",
    "PotetoMPCOpError",
    "PotetoMPCSsaError",
    "PotetoMPCBudgetError",
    "KEYWORDS",
    "MAX_DEFAULT_INPUTS",
    "Token",
    "Expr",
    "ConstExpr",
    "WireExpr",
    "NotExpr",
    "BinaryExpr",
    "AssignStmt",
    "Circuit",
    "CircuitStats",
    "CompiledCircuit",
    "tokenize",
    "parse",
    "compile_circuit",
    "check_circuit",
    "evaluate_bitmasks",
    "simulate_truth_table",
    "evaluate_truth_table",
    "compute_anf",
    "algebraic_degree",
    "sbox_output_degrees",
    "sbox_nonlinear_rank",
    "is_bijection",
]
