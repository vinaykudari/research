"""Study 03 Real Language #6 (`PotetoQ`): Entanglement-Safe Quantum Circuit Language
and Exact 2^(n+m) Complex Unitary & Ancilla-Uncomputation Verifier.

Inspired by Silq, Q#, and Clifford+T fault-tolerant phase-polynomial synthesis.

Core design:
  - Clean structured quantum circuit syntax with `//` line comments (and `/* ... */`
    block comments), non-recursive reusable `gate` macros, `inv` adjoint invocation,
    `uncompute { ... }` automatic Hermitian-adjoint blocks, and `within { ... } apply { ... }`
    conjugation sugar.
  - Big-endian qubit ordering convention:
      `circuit solve(q[n], anc[m])` places `q[0]` at MSB (bit `n+m-1`) through
      `q[n-1]` at bit `m`, followed by `anc[0]` at bit `m-1` through `anc[m-1]`
      at LSB (bit `0`). Computational basis state `|q[0]...q[n-1] anc[0]...anc[m-1]>`.
  - Strict static validation:
      * No-cloning / duplicate qubit wire rejection (both on primitive gates and
        on `gate` macro call sites).
      * Out-of-bounds register indexing and unknown register/gate rejection.
      * Static cycle detection across all `gate` macro definitions.
      * Post-expansion `allowed_gates` enforcement (preventing disallowed primitives
        from sneaking in via `gate` macros, `inv`, or `uncompute`).
      * Post-expansion gate-count, T-count (`t` + `tdg`), and CX-count budget checks.
  - Exact `numpy.complex128` vectorized statevector & full-basis unitary simulator:
      * Verifies 100% of `2^n` computational basis inputs `|x> ⊗ |0>^m` simultaneously.
      * Strict ancilla cleanliness check (`AncillaEntanglementError`): if ANY basis
        input `|x>` leaves probability mass > 1e-9 outside `anc == 0`, fails
        immediately and reports the exact offending basis state `|x>`.
      * Exact Hilbert-Schmidt unitary fidelity verification (with or without global
        phase) across all `2^n` basis states.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PotetoQError(Exception):
    """Base class for all PotetoQ parsing, validation, budget, and verification errors."""


class PotetoQParseError(PotetoQError):
    """Raised on lexical or syntactic errors in PotetoQ source code."""


class PotetoQGateError(PotetoQError):
    """Raised on static gate/qubit/register/recursion/disallowed-gate errors."""


class PotetoQBudgetError(PotetoQError):
    """Raised when expanded gate count, T-count, or CX-count exceeds the task budget."""


class AncillaEntanglementError(PotetoQError):
    """Raised when ancilla qubits remain dirty or entangled (`anc != |0...0>`) on any input."""

    def __init__(
        self,
        message: str,
        *,
        worst_input_int: int,
        worst_input_bits: str,
        max_leakage: float,
        dirty_inputs: int,
        total_inputs: int,
    ) -> None:
        super().__init__(message)
        self.worst_input_int = worst_input_int
        self.worst_input_bits = worst_input_bits
        self.max_leakage = max_leakage
        self.dirty_inputs = dirty_inputs
        self.total_inputs = total_inputs


# ---------------------------------------------------------------------------
# Primitive Gate Definitions (Standard Nielsen & Chuang)
# ---------------------------------------------------------------------------

PRIMITIVE_ARITY: dict[str, int] = {
    # Single-qubit gates
    "x": 1,
    "y": 1,
    "z": 1,
    "h": 1,
    "s": 1,
    "sdg": 1,
    "t": 1,
    "tdg": 1,
    # Two-qubit gates
    "cx": 2,
    "cz": 2,
    "swap": 2,
    "cs": 2,
    "csdg": 2,
    # Three-qubit gates
    "ccx": 3,
    "ccz": 3,
}

PRIMITIVE_ADJOINT: dict[str, str] = {
    "x": "x",
    "y": "y",
    "z": "z",
    "h": "h",
    "s": "sdg",
    "sdg": "s",
    "t": "tdg",
    "tdg": "t",
    "cx": "cx",
    "cz": "cz",
    "swap": "swap",
    "cs": "csdg",
    "csdg": "cs",
    "ccx": "ccx",
    "ccz": "ccz",
}

ALL_PRIMITIVE_GATES: frozenset[str] = frozenset(PRIMITIVE_ARITY.keys())
T_GATES: frozenset[str] = frozenset({"t", "tdg"})
KEYWORDS: frozenset[str] = frozenset({"gate", "circuit", "inv", "uncompute", "within", "apply"})

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_PHASE_T = complex(_INV_SQRT2, _INV_SQRT2)       # exp(+i * pi / 4)
_PHASE_TDG = complex(_INV_SQRT2, -_INV_SQRT2)    # exp(-i * pi / 4)

SINGLE_QUBIT_MATRICES: dict[str, np.ndarray] = {
    "x": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    "h": np.array([[_INV_SQRT2, _INV_SQRT2], [_INV_SQRT2, -_INV_SQRT2]], dtype=np.complex128),
    "s": np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128),
    "sdg": np.array([[1.0, 0.0], [0.0, -1.0j]], dtype=np.complex128),
    "t": np.array([[1.0, 0.0], [0.0, _PHASE_T]], dtype=np.complex128),
    "tdg": np.array([[1.0, 0.0], [0.0, _PHASE_TDG]], dtype=np.complex128),
}

_COMMON_CASE_HINTS: dict[str, str] = {
    "cnot": "cx",
    "toffoli": "ccx",
    "ccnot": "ccx",
    "not": "x",
    "hadamard": "h",
    "tdagger": "tdg",
    "sdag": "sdg",
    "sdagger": "sdg",
    "tdag": "tdg",
}

DEFAULT_MAX_TOTAL_QUBITS = 12
DEFAULT_MAX_EXPANDED_GATES = 100_000


# ---------------------------------------------------------------------------
# AST Definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QubitRef:
    name: str
    index: int | None
    line: int = 0

    def format(self) -> str:
        if self.index is None:
            return self.name
        return f"{self.name}[{self.index}]"


@dataclass(frozen=True)
class GateCallStmt:
    name: str
    args: tuple[QubitRef, ...]
    inverted: bool = False
    line: int = 0


@dataclass(frozen=True)
class UncomputeBlock:
    body: tuple[Stmt, ...]
    line: int = 0


@dataclass(frozen=True)
class WithinApplyBlock:
    within_body: tuple[Stmt, ...]
    apply_body: tuple[Stmt, ...]
    line: int = 0


Stmt = GateCallStmt | UncomputeBlock | WithinApplyBlock


@dataclass(frozen=True)
class GateDef:
    name: str
    params: tuple[str, ...]
    body: tuple[Stmt, ...]
    line: int = 0


@dataclass(frozen=True)
class RegDecl:
    name: str
    size: int
    line: int = 0


@dataclass(frozen=True)
class CircuitDef:
    name: str
    regs: tuple[RegDecl, ...]
    body: tuple[Stmt, ...]
    line: int = 0


@dataclass(frozen=True)
class Program:
    gates: dict[str, GateDef]
    circuits: dict[str, CircuitDef]


@dataclass(frozen=True)
class PrimitiveOp:
    gate: str
    wires: tuple[int, ...]
    line: int = 0


@dataclass(frozen=True)
class CompiledCircuit:
    name: str
    regs: tuple[RegDecl, ...]
    n_data: int
    n_anc: int
    total_qubits: int
    ops: tuple[PrimitiveOp, ...]
    gate_count: int
    t_count: int
    cx_count: int
    gate_histogram: dict[str, int]
    uses_uncompute: bool
    uses_gate_macros: bool
    uses_inv: bool


# ---------------------------------------------------------------------------
# Lexer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str
    line: int
    col: int


_SINGLE_CHAR_TOKENS: dict[str, str] = {
    "{": "LBRACE",
    "}": "RBRACE",
    "(": "LPAREN",
    ")": "RPAREN",
    "[": "LBRACKET",
    "]": "RBRACKET",
    ",": "COMMA",
    ";": "SEMI",
}


def _tokenize(source: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    n = len(source)
    line = 1
    col = 1

    while i < n:
        ch = source[i]

        if ch == "\n":
            i += 1
            line += 1
            col = 1
            continue
        if ch in " \t\r":
            i += 1
            col += 1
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
                raise PotetoQParseError(
                    f"Line {start_line}:{start_col}: Unterminated block comment '/*'"
                )
            continue

        if ch in _SINGLE_CHAR_TOKENS:
            tokens.append(_Token(_SINGLE_CHAR_TOKENS[ch], ch, line, col))
            i += 1
            col += 1
            continue

        if ch == "-" or ch.isdigit():
            start_col = col
            start_i = i
            if ch == "-":
                if i + 1 >= n or not source[i + 1].isdigit():
                    raise PotetoQParseError(
                        f"Line {line}:{col}: Unexpected character '-'"
                    )
                i += 1
                col += 1
            while i < n and source[i].isdigit():
                i += 1
                col += 1
            tokens.append(_Token("INT", source[start_i:i], line, start_col))
            continue

        if ch.isalpha() or ch == "_":
            start_col = col
            start_i = i
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
                col += 1
            tokens.append(_Token("IDENT", source[start_i:i], line, start_col))
            continue

        raise PotetoQParseError(
            f"Line {line}:{col}: Unexpected character {ch!r}"
        )

    tokens.append(_Token("EOF", "", line, col))
    return tokens


# ---------------------------------------------------------------------------
# Recursive-Descent Parser
# ---------------------------------------------------------------------------


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def _peek(self, offset: int = 0) -> _Token:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def _advance(self) -> _Token:
        tok = self.tokens[self.pos]
        if tok.kind != "EOF":
            self.pos += 1
        return tok

    def _expect(self, kind: str, value: str | None = None) -> _Token:
        tok = self._peek()
        if tok.kind != kind or (value is not None and tok.value != value):
            expected = f"{kind}({value!r})" if value is not None else kind
            raise PotetoQParseError(
                f"Line {tok.line}:{tok.col}: Expected {expected}, got {tok.kind}({tok.value!r})"
            )
        return self._advance()

    def parse_program(self) -> Program:
        gates: dict[str, GateDef] = {}
        circuits: dict[str, CircuitDef] = {}

        while self._peek().kind != "EOF":
            tok = self._peek()
            if tok.kind == "IDENT" and tok.value == "gate":
                gdef = self._parse_gate_def()
                if gdef.name in PRIMITIVE_ARITY:
                    raise PotetoQGateError(
                        f"Line {gdef.line}: Cannot redefine primitive gate '{gdef.name}'"
                    )
                if gdef.name in KEYWORDS:
                    raise PotetoQParseError(
                        f"Line {gdef.line}: Cannot name a gate after reserved keyword '{gdef.name}'"
                    )
                if gdef.name in gates:
                    raise PotetoQParseError(
                        f"Line {gdef.line}: Duplicate gate definition '{gdef.name}'"
                    )
                gates[gdef.name] = gdef
            elif tok.kind == "IDENT" and tok.value == "circuit":
                cdef = self._parse_circuit_def()
                if cdef.name in circuits:
                    raise PotetoQParseError(
                        f"Line {cdef.line}: Duplicate circuit definition '{cdef.name}'"
                    )
                circuits[cdef.name] = cdef
            else:
                raise PotetoQParseError(
                    f"Line {tok.line}:{tok.col}: Expected 'gate' or 'circuit' declaration, "
                    f"got {tok.value!r}"
                )

        if not circuits:
            raise PotetoQParseError("Program must declare at least one 'circuit' definition")

        return Program(gates=gates, circuits=circuits)

    def _parse_gate_def(self) -> GateDef:
        kw = self._expect("IDENT", "gate")
        name_tok = self._expect("IDENT")
        self._expect("LPAREN")
        params: list[str] = []
        seen: set[str] = set()
        if self._peek().kind != "RPAREN":
            while True:
                p_tok = self._expect("IDENT")
                if p_tok.value in KEYWORDS:
                    raise PotetoQParseError(
                        f"Line {p_tok.line}: Parameter name cannot be keyword '{p_tok.value}'"
                    )
                if p_tok.value in seen:
                    raise PotetoQGateError(
                        f"Line {p_tok.line}: Duplicate formal qubit parameter '{p_tok.value}' "
                        f"in gate '{name_tok.value}'"
                    )
                seen.add(p_tok.value)
                params.append(p_tok.value)
                if self._peek().kind == "COMMA":
                    self._advance()
                else:
                    break
        self._expect("RPAREN")
        if not params:
            raise PotetoQParseError(
                f"Line {kw.line}: Gate '{name_tok.value}' must declare at least one qubit parameter"
            )
        body = self._parse_block()
        return GateDef(
            name=name_tok.value,
            params=tuple(params),
            body=body,
            line=kw.line,
        )

    def _parse_circuit_def(self) -> CircuitDef:
        kw = self._expect("IDENT", "circuit")
        name_tok = self._expect("IDENT")
        self._expect("LPAREN")
        regs: list[RegDecl] = []
        seen: set[str] = set()
        if self._peek().kind != "RPAREN":
            while True:
                r_tok = self._expect("IDENT")
                if r_tok.value in KEYWORDS:
                    raise PotetoQParseError(
                        f"Line {r_tok.line}: Register name cannot be keyword '{r_tok.value}'"
                    )
                if r_tok.value in seen:
                    raise PotetoQParseError(
                        f"Line {r_tok.line}: Duplicate register '{r_tok.value}' "
                        f"in circuit '{name_tok.value}'"
                    )
                self._expect("LBRACKET")
                size_tok = self._expect("INT")
                size = int(size_tok.value)
                if size < 0:
                    raise PotetoQParseError(
                        f"Line {size_tok.line}: Register '{r_tok.value}' size must be non-negative, got {size}"
                    )
                self._expect("RBRACKET")
                seen.add(r_tok.value)
                regs.append(RegDecl(name=r_tok.value, size=size, line=r_tok.line))
                if self._peek().kind == "COMMA":
                    self._advance()
                else:
                    break
        self._expect("RPAREN")
        if not regs or sum(r.size for r in regs) == 0:
            raise PotetoQParseError(
                f"Line {kw.line}: Circuit '{name_tok.value}' must declare at least 1 qubit"
            )
        body = self._parse_block()
        return CircuitDef(
            name=name_tok.value,
            regs=tuple(regs),
            body=body,
            line=kw.line,
        )

    def _parse_block(self) -> tuple[Stmt, ...]:
        self._expect("LBRACE")
        stmts: list[Stmt] = []
        while self._peek().kind != "RBRACE":
            if self._peek().kind == "EOF":
                tok = self._peek()
                raise PotetoQParseError(f"Line {tok.line}: Unclosed '{{' block")
            if self._peek().kind == "SEMI":
                # Harmless empty statement
                self._advance()
                continue
            stmts.append(self._parse_stmt())
        self._expect("RBRACE")
        return tuple(stmts)

    def _parse_stmt(self) -> Stmt:
        tok = self._peek()
        if tok.kind != "IDENT":
            raise PotetoQParseError(
                f"Line {tok.line}:{tok.col}: Expected gate statement or block, got {tok.value!r}"
            )

        if tok.value == "uncompute":
            self._advance()
            body = self._parse_block()
            if self._peek().kind == "SEMI":
                self._advance()
            return UncomputeBlock(body=body, line=tok.line)

        if tok.value == "within":
            self._advance()
            within_body = self._parse_block()
            self._expect("IDENT", "apply")
            apply_body = self._parse_block()
            if self._peek().kind == "SEMI":
                self._advance()
            return WithinApplyBlock(
                within_body=within_body,
                apply_body=apply_body,
                line=tok.line,
            )

        inverted = False
        if tok.value == "inv":
            inverted = True
            self._advance()

        gate_tok = self._expect("IDENT")
        if gate_tok.value in KEYWORDS:
            raise PotetoQParseError(
                f"Line {gate_tok.line}: Unexpected keyword '{gate_tok.value}' where gate name expected"
            )

        args: list[QubitRef] = []
        if self._peek().kind == "LPAREN":
            self._advance()
            if self._peek().kind != "RPAREN":
                while True:
                    args.append(self._parse_qref())
                    if self._peek().kind == "COMMA":
                        self._advance()
                    else:
                        break
            self._expect("RPAREN")
        else:
            # Space/comma-separated gate arguments: e.g. `cx q[0], q[1];`
            if self._peek().kind != "SEMI":
                while True:
                    args.append(self._parse_qref())
                    if self._peek().kind == "COMMA":
                        self._advance()
                    else:
                        break

        self._expect("SEMI")
        return GateCallStmt(
            name=gate_tok.value,
            args=tuple(args),
            inverted=inverted,
            line=gate_tok.line,
        )

    def _parse_qref(self) -> QubitRef:
        tok = self._expect("IDENT")
        if tok.value in KEYWORDS:
            raise PotetoQParseError(
                f"Line {tok.line}: Unexpected keyword '{tok.value}' where qubit reference expected"
            )
        if self._peek().kind == "LBRACKET":
            self._advance()
            idx_tok = self._expect("INT")
            idx = int(idx_tok.value)
            self._expect("RBRACKET")
            return QubitRef(name=tok.value, index=idx, line=tok.line)
        return QubitRef(name=tok.value, index=None, line=tok.line)


def parse_program(source: str) -> Program:
    """Parse PotetoQ source code into an AST `Program`."""
    if not isinstance(source, str) or not source.strip():
        raise PotetoQParseError("Empty PotetoQ source code")
    tokens = _tokenize(source)
    return _Parser(tokens).parse_program()


# ---------------------------------------------------------------------------
# Static Validation, Cycle Checking & Macro/Uncompute Expansion
# ---------------------------------------------------------------------------


def _iter_gate_calls(stmts: tuple[Stmt, ...]) -> Iterable[GateCallStmt]:
    for st in stmts:
        if isinstance(st, GateCallStmt):
            yield st
        elif isinstance(st, UncomputeBlock):
            yield from _iter_gate_calls(st.body)
        elif isinstance(st, WithinApplyBlock):
            yield from _iter_gate_calls(st.within_body)
            yield from _iter_gate_calls(st.apply_body)


def _check_gate_definitions(prog: Program) -> None:
    """Validate all `gate` macro definitions statically (calls, arity, params, recursion)."""
    # 1. Validate calls and parameter references inside every gate definition
    for gdef in prog.gates.values():
        param_set = set(gdef.params)
        for call in _iter_gate_calls(gdef.body):
            if call.name not in PRIMITIVE_ARITY and call.name not in prog.gates:
                hint = _unknown_gate_hint(call.name)
                raise PotetoQGateError(
                    f"Line {call.line}: Unknown gate '{call.name}' in gate '{gdef.name}'{hint}"
                )
            expected_arity = (
                PRIMITIVE_ARITY[call.name]
                if call.name in PRIMITIVE_ARITY
                else len(prog.gates[call.name].params)
            )
            if len(call.args) != expected_arity:
                raise PotetoQGateError(
                    f"Line {call.line}: Gate '{call.name}' expects {expected_arity} qubit "
                    f"argument(s), got {len(call.args)}"
                )
            seen_refs: set[str] = set()
            for qref in call.args:
                if qref.index is not None:
                    raise PotetoQGateError(
                        f"Line {qref.line}: Indexed register '{qref.format()}' cannot be used "
                        f"inside reusable gate '{gdef.name}'; use formal parameters {gdef.params}"
                    )
                if qref.name not in param_set:
                    raise PotetoQGateError(
                        f"Line {qref.line}: Unknown qubit parameter '{qref.name}' in gate '{gdef.name}'"
                    )
                if qref.name in seen_refs:
                    raise PotetoQGateError(
                        f"Line {call.line}: Duplicate qubit argument '{qref.name}' in gate call "
                        f"'{call.name}' (no-cloning / aliasing violation)"
                    )
                seen_refs.add(qref.name)

    # 2. Cycle detection across all gate macros (DFS 3-color)
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

    def dfs(gname: str, stack: list[str]) -> None:
        state[gname] = 1
        stack.append(gname)
        gdef = prog.gates[gname]
        for call in _iter_gate_calls(gdef.body):
            if call.name in prog.gates:
                st = state.get(call.name, 0)
                if st == 1:
                    cycle_start = stack.index(call.name)
                    cycle = " -> ".join(stack[cycle_start:] + [call.name])
                    raise PotetoQGateError(
                        f"Line {call.line}: Recursive gate definition detected: {cycle}"
                    )
                if st == 0:
                    dfs(call.name, stack)
        stack.pop()
        state[gname] = 2

    for gname in prog.gates:
        if state.get(gname, 0) == 0:
            dfs(gname, [])


def _unknown_gate_hint(name: str) -> str:
    low = name.lower()
    if low in PRIMITIVE_ARITY:
        return f" (hint: primitive gate names are lowercase; use '{low}')"
    if low in _COMMON_CASE_HINTS:
        return f" (hint: use '{_COMMON_CASE_HINTS[low]}')"
    return ""


def compile_circuit(
    source: str,
    *,
    circuit_name: str = "solve",
    expected_n_data: int | None = None,
    expected_n_anc: int | None = None,
    allowed_gates: Iterable[str] | None = None,
    max_gates: int | None = None,
    max_t: int | None = None,
    max_cx: int | None = None,
    max_total_qubits: int = DEFAULT_MAX_TOTAL_QUBITS,
    max_expanded_gates: int = DEFAULT_MAX_EXPANDED_GATES,
) -> CompiledCircuit:
    """Parse, statically validate, expand macros/uncompute, and check budgets."""
    prog = parse_program(source)
    _check_gate_definitions(prog)

    if circuit_name not in prog.circuits:
        avail = ", ".join(sorted(prog.circuits.keys()))
        raise PotetoQParseError(
            f"Required circuit '{circuit_name}' not found (declared: {avail})"
        )
    cdef = prog.circuits[circuit_name]

    # Map registers to big-endian wire indices [0 .. total_qubits - 1]
    reg_offsets: dict[str, tuple[int, int]] = {}
    cursor = 0
    for reg in cdef.regs:
        reg_offsets[reg.name] = (cursor, reg.size)
        cursor += reg.size
    total_qubits = cursor

    if total_qubits > max_total_qubits:
        raise PotetoQGateError(
            f"Circuit '{circuit_name}' declares {total_qubits} qubits, exceeding limit {max_total_qubits}"
        )

    # Determine data & ancilla counts
    if expected_n_data is not None:
        # Strict canonical register check: q[expected_n_data] and optional anc[expected_n_anc]
        exp_anc = 0 if expected_n_anc is None else expected_n_anc
        reg_names = [r.name for r in cdef.regs]
        if "q" not in reg_offsets:
            raise PotetoQGateError(
                f"Circuit '{circuit_name}' must declare data register 'q[{expected_n_data}]', "
                f"got registers {reg_names}"
            )
        if reg_names[0] != "q":
            raise PotetoQGateError(
                f"Circuit '{circuit_name}' must declare 'q' as its first register, got {reg_names}"
            )
        actual_n_data = reg_offsets["q"][1]
        if actual_n_data != expected_n_data:
            raise PotetoQGateError(
                f"Circuit '{circuit_name}' declared q[{actual_n_data}], expected q[{expected_n_data}]"
            )
        extra_regs = [r for r in cdef.regs if r.name not in ("q", "anc")]
        if extra_regs:
            raise PotetoQGateError(
                f"Circuit '{circuit_name}' declared unexpected register(s): "
                f"{[r.name for r in extra_regs]} (only 'q' and 'anc' allowed)"
            )
        actual_n_anc = reg_offsets["anc"][1] if "anc" in reg_offsets else 0
        if actual_n_anc != exp_anc:
            raise PotetoQGateError(
                f"Circuit '{circuit_name}' declared anc[{actual_n_anc}], expected anc[{exp_anc}]"
            )
        n_data = actual_n_data
        n_anc = actual_n_anc
    else:
        if "q" in reg_offsets and all(r.name in ("q", "anc") for r in cdef.regs) and cdef.regs[0].name == "q":
            n_data = reg_offsets["q"][1]
            n_anc = reg_offsets["anc"][1] if "anc" in reg_offsets else 0
        else:
            n_data = total_qubits
            n_anc = 0

    # Expand statements into primitive operations
    ops: list[PrimitiveOp] = []
    flags = {"uses_uncompute": False, "uses_gate_macros": False, "uses_inv": False}

    def resolve_wire(qref: QubitRef, env: dict[str, int] | None) -> int:
        if env is not None:
            if qref.index is not None:
                raise PotetoQGateError(
                    f"Line {qref.line}: Unexpected indexed register '{qref.format()}' inside gate macro"
                )
            if qref.name not in env:
                raise PotetoQGateError(
                    f"Line {qref.line}: Unknown qubit parameter '{qref.name}'"
                )
            return env[qref.name]
        # Top-level circuit register lookup
        if qref.index is None:
            raise PotetoQGateError(
                f"Line {qref.line}: Unindexed qubit reference '{qref.name}' in circuit "
                f"'{circuit_name}'; use '{qref.name}[i]'"
            )
        if qref.name not in reg_offsets:
            raise PotetoQGateError(
                f"Line {qref.line}: Unknown qubit register '{qref.name}' in circuit '{circuit_name}'"
            )
        base, size = reg_offsets[qref.name]
        if qref.index < 0 or qref.index >= size:
            raise PotetoQGateError(
                f"Line {qref.line}: Qubit index {qref.name}[{qref.index}] out of bounds "
                f"(valid range: 0..{size - 1})" if size > 0 else
                f"Line {qref.line}: Register '{qref.name}' has size 0; cannot index {qref.format()}"
            )
        return base + qref.index

    def expand_stmts(
        stmts: tuple[Stmt, ...],
        env: dict[str, int] | None,
        inverted: bool,
    ) -> None:
        ordered = reversed(stmts) if inverted else stmts
        for st in ordered:
            if isinstance(st, UncomputeBlock):
                flags["uses_uncompute"] = True
                expand_stmts(st.body, env, not inverted)
            elif isinstance(st, WithinApplyBlock):
                flags["uses_uncompute"] = True
                # (W^\dagger A W) when not inverted; (W^\dagger A^\dagger W) when inverted
                expand_stmts(st.within_body, env, False)
                expand_stmts(st.apply_body, env, inverted)
                expand_stmts(st.within_body, env, True)
            elif isinstance(st, GateCallStmt):
                if st.inverted:
                    flags["uses_inv"] = True
                eff_inv = st.inverted ^ inverted

                wires = tuple(resolve_wire(qref, env) for qref in st.args)
                if len(set(wires)) != len(wires):
                    arg_str = ", ".join(q.format() for q in st.args)
                    raise PotetoQGateError(
                        f"Line {st.line}: Duplicate qubit wire in '{st.name} {arg_str}' "
                        "(no-cloning / invalid qubit reuse)"
                    )

                if st.name in PRIMITIVE_ARITY:
                    expected_arity = PRIMITIVE_ARITY[st.name]
                    if len(wires) != expected_arity:
                        raise PotetoQGateError(
                            f"Line {st.line}: Primitive gate '{st.name}' expects "
                            f"{expected_arity} qubit argument(s), got {len(wires)}"
                        )
                    prim_name = PRIMITIVE_ADJOINT[st.name] if eff_inv else st.name
                    if len(ops) >= max_expanded_gates:
                        raise PotetoQBudgetError(
                            f"Expanded circuit exceeds maximum allowed size ({max_expanded_gates} gates)"
                        )
                    ops.append(PrimitiveOp(gate=prim_name, wires=wires, line=st.line))
                elif st.name in prog.gates:
                    flags["uses_gate_macros"] = True
                    gdef = prog.gates[st.name]
                    if len(wires) != len(gdef.params):
                        raise PotetoQGateError(
                            f"Line {st.line}: Gate macro '{st.name}' expects "
                            f"{len(gdef.params)} qubit argument(s), got {len(wires)}"
                        )
                    sub_env = dict(zip(gdef.params, wires))
                    expand_stmts(gdef.body, sub_env, eff_inv)
                else:
                    hint = _unknown_gate_hint(st.name)
                    raise PotetoQGateError(
                        f"Line {st.line}: Unknown gate '{st.name}'{hint}"
                    )

    expand_stmts(cdef.body, env=None, inverted=False)

    # Check allowed primitive gates AFTER expansion
    allowed_set: frozenset[str] | None = None
    if allowed_gates is not None:
        allowed_set = frozenset(allowed_gates)
        unknown_allowed = allowed_set - ALL_PRIMITIVE_GATES
        if unknown_allowed:
            raise ValueError(f"Unknown gate(s) in allowed_gates: {sorted(unknown_allowed)}")
        for op in ops:
            if op.gate not in allowed_set:
                raise PotetoQGateError(
                    f"Line {op.line}: Disallowed primitive gate '{op.gate}' "
                    f"(allowed gates: {sorted(allowed_set)})"
                )

    # Compute exact gate statistics
    hist: dict[str, int] = {}
    for op in ops:
        hist[op.gate] = hist.get(op.gate, 0) + 1
    gate_count = len(ops)
    t_count = hist.get("t", 0) + hist.get("tdg", 0)
    cx_count = hist.get("cx", 0)

    # Enforce budgets
    if max_gates is not None and gate_count > max_gates:
        raise PotetoQBudgetError(
            f"Total gate count {gate_count} exceeds budget max_gates={max_gates}"
        )
    if max_t is not None and t_count > max_t:
        raise PotetoQBudgetError(
            f"T-count (`t` + `tdg`) {t_count} exceeds budget max_t={max_t}"
        )
    if max_cx is not None and cx_count > max_cx:
        raise PotetoQBudgetError(
            f"CX-count {cx_count} exceeds budget max_cx={max_cx}"
        )

    return CompiledCircuit(
        name=cdef.name,
        regs=cdef.regs,
        n_data=n_data,
        n_anc=n_anc,
        total_qubits=total_qubits,
        ops=tuple(ops),
        gate_count=gate_count,
        t_count=t_count,
        cx_count=cx_count,
        gate_histogram=hist,
        uses_uncompute=flags["uses_uncompute"],
        uses_gate_macros=flags["uses_gate_macros"],
        uses_inv=flags["uses_inv"],
    )


def get_circuit_stats(source: str, circuit_name: str = "solve") -> dict[str, Any]:
    """Compile and return static gate counts and structure metadata for a circuit."""
    cc = compile_circuit(source, circuit_name=circuit_name)
    return {
        "name": cc.name,
        "n_data": cc.n_data,
        "n_anc": cc.n_anc,
        "total_qubits": cc.total_qubits,
        "gate_count": cc.gate_count,
        "t_count": cc.t_count,
        "cx_count": cc.cx_count,
        "gate_histogram": dict(cc.gate_histogram),
        "uses_uncompute": cc.uses_uncompute,
        "uses_gate_macros": cc.uses_gate_macros,
        "uses_inv": cc.uses_inv,
    }


# ---------------------------------------------------------------------------
# Exact Vectorized 2^(n+m) Complex128 Quantum Simulator
# ---------------------------------------------------------------------------


def _apply_ops_to_tensor(ops: Sequence[PrimitiveOp], total_qubits: int, state: np.ndarray) -> None:
    """Apply primitive gates in-place to tensor of shape `(2,) * total_qubits + (batch,)`."""
    ndim = state.ndim
    all_slices = [slice(None)] * ndim

    for op in ops:
        g = op.gate
        w = op.wires

        if g == "x":
            q0 = w[0]
            idx0 = list(all_slices); idx0[q0] = 0
            idx1 = list(all_slices); idx1[q0] = 1
            t0, t1 = tuple(idx0), tuple(idx1)
            tmp = state[t0].copy()
            state[t0] = state[t1]
            state[t1] = tmp

        elif g == "z":
            idx1 = list(all_slices); idx1[w[0]] = 1
            state[tuple(idx1)] *= -1.0

        elif g == "s":
            idx1 = list(all_slices); idx1[w[0]] = 1
            state[tuple(idx1)] *= 1.0j

        elif g == "sdg":
            idx1 = list(all_slices); idx1[w[0]] = 1
            state[tuple(idx1)] *= -1.0j

        elif g == "t":
            idx1 = list(all_slices); idx1[w[0]] = 1
            state[tuple(idx1)] *= _PHASE_T

        elif g == "tdg":
            idx1 = list(all_slices); idx1[w[0]] = 1
            state[tuple(idx1)] *= _PHASE_TDG

        elif g == "y":
            q0 = w[0]
            idx0 = list(all_slices); idx0[q0] = 0
            idx1 = list(all_slices); idx1[q0] = 1
            t0, t1 = tuple(idx0), tuple(idx1)
            a0 = state[t0].copy()
            a1 = state[t1].copy()
            state[t0] = -1.0j * a1
            state[t1] = 1.0j * a0

        elif g == "h":
            q0 = w[0]
            idx0 = list(all_slices); idx0[q0] = 0
            idx1 = list(all_slices); idx1[q0] = 1
            t0, t1 = tuple(idx0), tuple(idx1)
            a0 = state[t0].copy()
            a1 = state[t1].copy()
            state[t0] = _INV_SQRT2 * (a0 + a1)
            state[t1] = _INV_SQRT2 * (a0 - a1)

        elif g == "cx":
            ctrl, tgt = w
            idx0 = list(all_slices); idx0[ctrl] = 1; idx0[tgt] = 0
            idx1 = list(all_slices); idx1[ctrl] = 1; idx1[tgt] = 1
            t0, t1 = tuple(idx0), tuple(idx1)
            tmp = state[t0].copy()
            state[t0] = state[t1]
            state[t1] = tmp

        elif g == "cz":
            a, b = w
            idx = list(all_slices); idx[a] = 1; idx[b] = 1
            state[tuple(idx)] *= -1.0

        elif g == "cs":
            a, b = w
            idx = list(all_slices); idx[a] = 1; idx[b] = 1
            state[tuple(idx)] *= 1.0j

        elif g == "csdg":
            a, b = w
            idx = list(all_slices); idx[a] = 1; idx[b] = 1
            state[tuple(idx)] *= -1.0j

        elif g == "swap":
            a, b = w
            idx01 = list(all_slices); idx01[a] = 0; idx01[b] = 1
            idx10 = list(all_slices); idx10[a] = 1; idx10[b] = 0
            t01, t10 = tuple(idx01), tuple(idx10)
            tmp = state[t01].copy()
            state[t01] = state[t10]
            state[t10] = tmp

        elif g == "ccx":
            c1, c2, tgt = w
            idx0 = list(all_slices); idx0[c1] = 1; idx0[c2] = 1; idx0[tgt] = 0
            idx1 = list(all_slices); idx1[c1] = 1; idx1[c2] = 1; idx1[tgt] = 1
            t0, t1 = tuple(idx0), tuple(idx1)
            tmp = state[t0].copy()
            state[t0] = state[t1]
            state[t1] = tmp

        elif g == "ccz":
            a, b, c = w
            idx = list(all_slices); idx[a] = 1; idx[b] = 1; idx[c] = 1
            state[tuple(idx)] *= -1.0

        else:  # pragma: no cover
            raise PotetoQGateError(f"Unsupported primitive gate '{g}'")


def simulate_statevector(
    source: str,
    *,
    initial_state: np.ndarray | None = None,
    circuit_name: str = "solve",
    allowed_gates: Iterable[str] | None = None,
    max_gates: int | None = None,
    max_t: int | None = None,
    max_cx: int | None = None,
) -> np.ndarray:
    """Simulate a PotetoQ circuit from `|0...0>` (or `initial_state`) and return 1D complex128 vector."""
    cc = compile_circuit(
        source,
        circuit_name=circuit_name,
        allowed_gates=allowed_gates,
        max_gates=max_gates,
        max_t=max_t,
        max_cx=max_cx,
    )
    dim = 1 << cc.total_qubits
    if initial_state is None:
        vec = np.zeros(dim, dtype=np.complex128)
        vec[0] = 1.0 + 0.0j
    else:
        vec = np.asarray(initial_state, dtype=np.complex128).copy()
        if vec.shape != (dim,):
            raise ValueError(f"initial_state must have shape ({dim},), got {vec.shape}")
    tensor = vec.reshape((2,) * cc.total_qubits + (1,))
    _apply_ops_to_tensor(cc.ops, cc.total_qubits, tensor)
    return tensor.reshape(dim)


def simulate_full_unitary(source: str, *, circuit_name: str = "solve") -> np.ndarray:
    """Return the exact `2^N x 2^N` unitary matrix of a PotetoQ circuit over all declared qubits."""
    cc = compile_circuit(source, circuit_name=circuit_name)
    dim = 1 << cc.total_qubits
    mat = np.eye(dim, dtype=np.complex128)
    tensor = mat.reshape((2,) * cc.total_qubits + (dim,))
    _apply_ops_to_tensor(cc.ops, cc.total_qubits, tensor)
    return tensor.reshape(dim, dim)


def simulate_probs(source: str, *, circuit_name: str = "solve") -> np.ndarray:
    """Start from `|0...0>`, run the circuit, and return exact float64 measurement probabilities."""
    psi = simulate_statevector(source, circuit_name=circuit_name)
    return (psi.real * psi.real + psi.imag * psi.imag).astype(np.float64)


def simulate_probs_16ths(
    source: str,
    *,
    circuit_name: str = "solve",
    tol: float = 1e-9,
) -> list[int]:
    """Start from `|0...0>`, run circuit, verify every `16 * P(k)` is an exact integer, return list."""
    probs = simulate_probs(source, circuit_name=circuit_name)
    scaled = 16.0 * probs
    rounded = np.rint(scaled).astype(int)
    max_dev = float(np.max(np.abs(scaled - rounded)))
    if max_dev > tol:
        bad_idx = int(np.argmax(np.abs(scaled - rounded)))
        raise PotetoQError(
            f"Probability 16 * P({bad_idx}) = {scaled[bad_idx]:.12f} is not an exact integer "
            f"(deviation {max_dev:.3e} > tol={tol:.1e})"
        )
    result = [int(v) for v in rounded.tolist()]
    if sum(result) != 16:
        raise PotetoQError(f"Rounded 16*P(k) values sum to {sum(result)}, expected 16")
    return result


# ---------------------------------------------------------------------------
# Exact Full-Basis Unitary & State-Prep Verifiers
# ---------------------------------------------------------------------------


def verify_unitary(
    source: str,
    target_unitary: np.ndarray,
    n_data: int,
    n_anc: int = 0,
    *,
    allowed_gates: Iterable[str] | None = None,
    max_gates: int | None = None,
    max_t: int | None = None,
    max_cx: int | None = None,
    allow_global_phase: bool = True,
    tol: float = 1e-9,
    circuit_name: str = "solve",
) -> dict[str, Any]:
    """Verify a PotetoQ circuit against an exact `2^n x 2^n` unitary across ALL `2^n` basis states.

    Raises:
      - `PotetoQParseError`, `PotetoQGateError`, `PotetoQBudgetError` on static/budget failures.
      - `AncillaEntanglementError` immediately if ANY basis state `|x> ⊗ |0>^m` leaves
        probability mass > `tol` outside `anc == |0...0>`.
    Returns:
      - Dict with `passed`, `fidelity`, `max_error`, `max_ancilla_leakage`, `gate_count`,
        `t_count`, `cx_count`, `gate_histogram`, `error_type`, `error_message`, `worst_input`.
    """
    dim_data = 1 << n_data
    dim_anc = 1 << n_anc
    target = np.asarray(target_unitary, dtype=np.complex128)
    if target.shape != (dim_data, dim_data):
        raise ValueError(
            f"target_unitary must have shape ({dim_data}, {dim_data}), got {target.shape}"
        )

    cc = compile_circuit(
        source,
        circuit_name=circuit_name,
        expected_n_data=n_data,
        expected_n_anc=n_anc,
        allowed_gates=allowed_gates,
        max_gates=max_gates,
        max_t=max_t,
        max_cx=max_cx,
    )

    # Prepare all 2^n computational basis inputs |x> ⊗ |0>^m simultaneously
    dim_total = dim_data * dim_anc
    batch_mat = np.zeros((dim_total, dim_data), dtype=np.complex128)
    for x in range(dim_data):
        batch_mat[x << n_anc, x] = 1.0 + 0.0j

    tensor = batch_mat.reshape((2,) * cc.total_qubits + (dim_data,))
    _apply_ops_to_tensor(cc.ops, cc.total_qubits, tensor)

    # Reshape to (data_out, anc_out, data_in)
    psi_3d = tensor.reshape((dim_data, dim_anc, dim_data))

    # Strict Ancilla Cleanliness Check across ALL 2^n inputs
    if n_anc > 0:
        dirty_block = psi_3d[:, 1:, :]
        leakages = np.sum(dirty_block.real * dirty_block.real + dirty_block.imag * dirty_block.imag, axis=(0, 1))
        max_leakage = float(np.max(leakages))
        if max_leakage > tol:
            worst_x = int(np.argmax(leakages))
            worst_bits = f"|{worst_x:0{n_data}b}>"
            dirty_count = int(np.sum(leakages > tol))
            raise AncillaEntanglementError(
                f"Ancilla register left dirty/entangled on {dirty_count}/{dim_data} basis inputs! "
                f"Worst input {worst_bits} had ancilla!=0 probability mass {max_leakage:.6g} "
                f"(tolerance {tol:.1e}). All ancillas must be cleanly uncomputed to |{'0' * n_anc}>.",
                worst_input_int=worst_x,
                worst_input_bits=worst_bits,
                max_leakage=max_leakage,
                dirty_inputs=dirty_count,
                total_inputs=dim_data,
            )
    else:
        max_leakage = 0.0

    # Extract effective 2^n x 2^n unitary on the anc == |0...0> subspace
    u_eff = psi_3d[:, 0, :]

    inner = np.trace(target.conj().T @ u_eff)
    fidelity = float(np.abs(inner) / dim_data)

    if allow_global_phase:
        if np.abs(inner) > 1e-15:
            global_phase = inner / np.abs(inner)
        else:
            global_phase = 1.0 + 0.0j
        diff = u_eff - global_phase * target
        max_err = float(np.max(np.abs(diff)))
        passed = bool(fidelity >= 1.0 - tol)
    else:
        global_phase = 1.0 + 0.0j
        diff = u_eff - target
        max_err = float(np.max(np.abs(diff)))
        passed = bool(max_err <= tol)

    worst_input: str | None = None
    error_type: str | None = None
    error_message: str | None = None

    if not passed:
        col_errs = np.linalg.norm(diff, axis=0)
        worst_x = int(np.argmax(col_errs))
        worst_input = f"|{worst_x:0{n_data}b}>"
        error_type = "UnitaryMismatch"
        error_message = (
            f"Effective unitary does not match target (Hilbert-Schmidt fidelity={fidelity:.9f}, "
            f"max_entry_error={max_err:.6g}, worst input {worst_input} L2 error={col_errs[worst_x]:.6g})"
        )

    return {
        "passed": passed,
        "fidelity": fidelity,
        "max_error": max_err,
        "max_ancilla_leakage": max_leakage,
        "global_phase": complex(global_phase),
        "gate_count": cc.gate_count,
        "t_count": cc.t_count,
        "cx_count": cc.cx_count,
        "gate_histogram": dict(cc.gate_histogram),
        "uses_uncompute": cc.uses_uncompute,
        "uses_gate_macros": cc.uses_gate_macros,
        "uses_inv": cc.uses_inv,
        "worst_input": worst_input,
        "error_type": error_type,
        "error_message": error_message,
    }


def verify_state_prep(
    source: str,
    target_probs_or_state: np.ndarray,
    n_data: int,
    n_anc: int = 0,
    *,
    mode: str = "auto",
    allowed_gates: Iterable[str] | None = None,
    max_gates: int | None = None,
    max_t: int | None = None,
    max_cx: int | None = None,
    allow_global_phase: bool = True,
    tol: float = 1e-9,
    circuit_name: str = "solve",
) -> dict[str, Any]:
    """Verify state preparation starting from `|0>^(n+m)` with strict ancilla cleanliness.

    `mode`:
      - `"state"`: `target_probs_or_state` is a complex unit statevector of length `2^n`.
      - `"probs"`: `target_probs_or_state` is a real probability vector of length `2^n` summing to 1.
      - `"auto"` (default): uses `"state"` if `target_probs_or_state` is complex or has negative
        entries or norm^2 == 1 with sum != 1, otherwise `"probs"` when real non-negative summing to 1.
    """
    dim_data = 1 << n_data
    dim_anc = 1 << n_anc
    arr = np.asarray(target_probs_or_state)
    if arr.shape != (dim_data,):
        raise ValueError(f"Expected target vector of shape ({dim_data},), got {arr.shape}")

    if mode == "auto":
        if np.iscomplexobj(arr) or np.any(arr < -1e-12):
            resolved_mode = "state"
        else:
            s = float(np.sum(arr))
            n2 = float(np.sum(arr * arr))
            if abs(s - 1.0) <= 1e-6 and abs(n2 - 1.0) > 1e-6:
                resolved_mode = "probs"
            elif abs(n2 - 1.0) <= 1e-6:
                resolved_mode = "state"
            else:
                resolved_mode = "probs"
    elif mode in ("state", "probs"):
        resolved_mode = mode
    else:
        raise ValueError(f"mode must be 'auto', 'state', or 'probs', got {mode!r}")

    cc = compile_circuit(
        source,
        circuit_name=circuit_name,
        expected_n_data=n_data,
        expected_n_anc=n_anc,
        allowed_gates=allowed_gates,
        max_gates=max_gates,
        max_t=max_t,
        max_cx=max_cx,
    )

    dim_total = dim_data * dim_anc
    vec = np.zeros(dim_total, dtype=np.complex128)
    vec[0] = 1.0 + 0.0j
    tensor = vec.reshape((2,) * cc.total_qubits + (1,))
    _apply_ops_to_tensor(cc.ops, cc.total_qubits, tensor)

    psi_2d = tensor.reshape((dim_data, dim_anc))
    if n_anc > 0:
        dirty = psi_2d[:, 1:]
        leakage = float(np.sum(dirty.real * dirty.real + dirty.imag * dirty.imag))
        if leakage > tol:
            zero_bits = f"|{'0' * n_data}>"
            raise AncillaEntanglementError(
                f"Ancilla register left dirty/entangled on input {zero_bits} "
                f"(ancilla!=0 probability mass {leakage:.6g} > tol={tol:.1e})",
                worst_input_int=0,
                worst_input_bits=zero_bits,
                max_leakage=leakage,
                dirty_inputs=1,
                total_inputs=1,
            )
    else:
        leakage = 0.0

    psi_data = psi_2d[:, 0]
    probs_data = (psi_data.real * psi_data.real + psi_data.imag * psi_data.imag).astype(np.float64)

    if resolved_mode == "state":
        target_vec = arr.astype(np.complex128)
        overlap = np.vdot(target_vec, psi_data)
        fidelity = float(np.abs(overlap))
        if allow_global_phase:
            phase = overlap / np.abs(overlap) if np.abs(overlap) > 1e-15 else 1.0 + 0.0j
            max_err = float(np.max(np.abs(psi_data - phase * target_vec)))
            passed = bool(fidelity >= 1.0 - tol)
        else:
            max_err = float(np.max(np.abs(psi_data - target_vec)))
            passed = bool(max_err <= tol)
        error_type = None if passed else "StatePrepMismatch"
        error_message = (
            None
            if passed
            else f"Prepared state does not match target (overlap={fidelity:.9f}, max_err={max_err:.6g})"
        )
    else:
        target_p = arr.astype(np.float64)
        max_err = float(np.max(np.abs(probs_data - target_p)))
        fidelity = float(np.sum(np.sqrt(np.maximum(0.0, probs_data * target_p))))
        passed = bool(max_err <= tol)
        error_type = None if passed else "ProbabilityMismatch"
        error_message = (
            None
            if passed
            else f"Prepared probabilities do not match target (max_prob_err={max_err:.6g})"
        )

    return {
        "passed": passed,
        "mode": resolved_mode,
        "fidelity": fidelity,
        "max_error": max_err,
        "max_ancilla_leakage": leakage,
        "gate_count": cc.gate_count,
        "t_count": cc.t_count,
        "cx_count": cc.cx_count,
        "gate_histogram": dict(cc.gate_histogram),
        "error_type": error_type,
        "error_message": error_message,
    }


__all__ = [
    "PotetoQError",
    "PotetoQParseError",
    "PotetoQGateError",
    "PotetoQBudgetError",
    "AncillaEntanglementError",
    "PRIMITIVE_ARITY",
    "PRIMITIVE_ADJOINT",
    "ALL_PRIMITIVE_GATES",
    "T_GATES",
    "SINGLE_QUBIT_MATRICES",
    "QubitRef",
    "GateCallStmt",
    "UncomputeBlock",
    "WithinApplyBlock",
    "GateDef",
    "RegDecl",
    "CircuitDef",
    "Program",
    "PrimitiveOp",
    "CompiledCircuit",
    "parse_program",
    "compile_circuit",
    "get_circuit_stats",
    "simulate_statevector",
    "simulate_full_unitary",
    "simulate_probs",
    "simulate_probs_16ths",
    "verify_unitary",
    "verify_state_prep",
]
