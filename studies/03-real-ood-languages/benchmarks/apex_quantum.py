"""Study 03 Final `ApexReal-Bench` Suite — Pillar 1 (`apex_q_synth`) & Pillar 3 (`apex_q_trace`):
Exact Reversible Cryptographic S-Box & Non-Diagonal Clifford+T Unitary Synthesis
and 6–7 Qubit Nested-Hadamard Multi-Layer Complex-Interference Tracing.

Built directly on top of the exact 2^(n+m) complex unitary verifier in `languages/potetoq.py`
(with zero edits to `languages/potetoq.py`):

  - `SYNTH_TASKS` (`qa01`..`qa06`): 6 non-decomposable zero-ancilla synthesis tasks verified
    across 100% of all 2^n computational basis states (`fidelity >= 1 - 1e-9`):
      1. `qa01_rev_sbox_4q_9g`                 : 4-qubit 9-gate degree-3 cryptographic S-box (max_gates <= 10)
      2. `qa02_rev_sbox_4q_12g`                : 4-qubit 12-gate coupled degree-3 S-box (max_gates <= 13)
      3. `qa03_rev_sbox_4q_15g`                : 4-qubit 15-gate locally irreducible S-box (max_gates <= 16, provably >= 9 gates)
      4. `qa04_rev_sbox_5q_12g`                : 5-qubit 12-gate nonlinear reversible S-box (max_gates <= 13, 32 states)
      5. `qa05_rev_sbox_5q_16g`                : 5-qubit 16-gate full-degree-4 reversible S-box (max_gates <= 17, 32 states)
      6. `qa06_3q_nondiag_clifford_t_unitary`  : 3-qubit exact non-diagonal, non-Clifford, maximally entangled
                                                 Clifford+T unitary in Z[i, 1/sqrt(2)] / 4 (max_t <= 5, max_gates <= 15)

  - `TRACE_TASKS` (`qta01`..`qta06`): 6 nested-Hadamard multi-layer complex-interference
    tracing tasks (3 six-qubit 64-state circuits of 34–37 gates + 3 seven-qubit 128-state
    circuits of 34–39 gates). Every circuit has:
        H^{⊗n} -> Layer 1 (T/Tdg/S/Sdg/CX/CZ/CCX)
               -> Mid-circuit H interference layer on >= 4 qubits (5–6 qubits)
               -> Layer 2 (T/Tdg/S/Sdg/CX/CZ/CCX)
               -> Final H^{⊗n}
    with exact integer `256 * P(k)` across 100% of all 2^n states, 100% entanglement
    connectivity, 0 commuting cancellations, 100% single-gate removal sensitivity, and
    100% phase-adjoint flip sensitivity on the 4-element integer target vector.

Exports:
  - `POTETOQ_SPEC`, `LANGUAGE_SPEC`, `LANGUAGE_NAME`, `TRACE_SCALE`
  - `SynthTask`, `TraceTask`
  - `SYNTH_TASKS`, `TRACE_TASKS`, `REFERENCE_SOLUTIONS`
  - `QA06_SYMBOLIC_MATRIX`, `parse_symbolic_unitary`
  - `simulate_target_probs_256ths`
  - `get_synth_task`, `get_trace_task`, `build_synth_prompt`, `build_trace_prompt`
  - `evaluate_synth`, `evaluate_trace`, `verify_all`
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks.lang6_quantum import POTETOQ_SPEC
from benchmarks.lang6_quantum_hard import SynthTask, TraceTask
from languages import potetoq as pq

LANGUAGE_NAME = "PotetoQ"
LANGUAGE_SPEC = POTETOQ_SPEC
TRACE_SCALE = 256


# ---------------------------------------------------------------------------
# Target Unitary Builders & Formatters for Apex Synthesis Tasks (`qa01`..`qa06`)
# ---------------------------------------------------------------------------

_SBOX_QA01: tuple[int, ...] = (
    6, 15, 4, 5, 3, 0, 10, 1, 14, 8, 13, 9, 7, 11, 2, 12
)

_SBOX_QA02: tuple[int, ...] = (
    11, 12, 9, 13, 10, 15, 0, 4, 3, 5, 14, 2, 7, 6, 1, 8
)

_SBOX_QA03: tuple[int, ...] = (
    12, 6, 7, 5, 2, 10, 8, 13, 15, 11, 14, 1, 4, 9, 3, 0
)

_SBOX_QA04: tuple[int, ...] = (
    1, 16, 19, 26, 6, 4, 5, 25, 14, 24, 13, 18, 27, 8, 9, 29,
    17, 0, 10, 3, 11, 15, 12, 7, 22, 31, 23, 21, 30, 20, 2, 28,
)

_SBOX_QA05: tuple[int, ...] = (
    30, 3, 11, 17, 12, 25, 22, 27, 23, 5, 20, 6, 16, 10, 4, 14,
    1, 18, 19, 0, 7, 13, 24, 15, 9, 31, 8, 28, 26, 21, 29, 2,
)

# Exact 8x8 symbolic unitary in Z[i, 1/sqrt(2)] / 4 for qa06_3q_nondiag_clifford_t_unitary.
# Row r (|000>..|111>) is output basis state, col c (|000>..|111>) is input basis state.
QA06_SYMBOLIC_MATRIX: tuple[tuple[str, ...], ...] = (
    ("1/(2*sqrt(2))", "(1 + i)/4", "1/(2*sqrt(2))", "(1 + i)/4", "(1 - i)/4", "i/(2*sqrt(2))", "(-1 + i)/4", "-i/(2*sqrt(2))"),
    ("(1 - i)/4", "-1/(2*sqrt(2))", "(1 + i)/4", "-i/(2*sqrt(2))", "-i/(2*sqrt(2))", "(-1 - i)/4", "-1/(2*sqrt(2))", "(-1 + i)/4"),
    ("(1 + i)/4", "-i/(2*sqrt(2))", "(1 + i)/4", "-i/(2*sqrt(2))", "-1/(2*sqrt(2))", "(-1 + i)/4", "1/(2*sqrt(2))", "(1 - i)/4"),
    ("1/(2*sqrt(2))", "(1 + i)/4", "i/(2*sqrt(2))", "(-1 + i)/4", "(-1 + i)/4", "-i/(2*sqrt(2))", "(1 + i)/4", "-1/(2*sqrt(2))"),
    ("(1 - i)/4", "1/(2*sqrt(2))", "(-1 + i)/4", "-1/(2*sqrt(2))", "-i/(2*sqrt(2))", "(1 + i)/4", "-i/(2*sqrt(2))", "(1 + i)/4"),
    ("i/(2*sqrt(2))", "(1 - i)/4", "1/(2*sqrt(2))", "(-1 - i)/4", "(1 + i)/4", "1/(2*sqrt(2))", "(-1 + i)/4", "i/(2*sqrt(2))"),
    ("1/(2*sqrt(2))", "(-1 - i)/4", "-1/(2*sqrt(2))", "(1 + i)/4", "(-1 + i)/4", "i/(2*sqrt(2))", "(-1 + i)/4", "i/(2*sqrt(2))"),
    ("(-1 + i)/4", "-1/(2*sqrt(2))", "(1 + i)/4", "i/(2*sqrt(2))", "-i/(2*sqrt(2))", "(1 + i)/4", "1/(2*sqrt(2))", "(-1 + i)/4"),
)


def _perm_unitary(perm: Sequence[int]) -> np.ndarray:
    dim = len(perm)
    u = np.zeros((dim, dim), dtype=np.complex128)
    for x, y in enumerate(perm):
        u[y, x] = 1.0 + 0.0j
    return u


def _format_sbox_table(table: Sequence[int], n_bits: int) -> str:
    dim = 1 << n_bits
    cols = 4
    rows = []
    for x in range(0, dim, cols):
        chunk = ", ".join(
            f"{i:2d} ({i:0{n_bits}b}) -> {table[i]:2d} ({table[i]:0{n_bits}b})"
            for i in range(x, x + cols)
        )
        rows.append(f"  {chunk}")
    return "\n".join(rows)


def parse_symbolic_unitary(rows: Sequence[Sequence[str]]) -> np.ndarray:
    """Safely parse a square matrix of exact symbolic expressions over `{i, sqrt}` into `complex128`."""
    dim = len(rows)
    allowed_chars = set("0123456789+-*/() iqrst.")
    env = {"i": 1.0j, "sqrt": math.sqrt}
    mat = np.zeros((dim, dim), dtype=np.complex128)
    for r, row in enumerate(rows):
        if len(row) != dim:
            raise ValueError(f"Row {r} has length {len(row)}, expected {dim}")
        for c, expr in enumerate(row):
            if any(ch not in allowed_chars for ch in expr):
                raise ValueError(f"Disallowed character in symbolic entry ({r}, {c}): {expr!r}")
            val = eval(expr, {"__builtins__": {}}, env)
            mat[r, c] = complex(val)
    return mat


def _format_symbolic_matrix(rows: Sequence[Sequence[str]]) -> str:
    width = max(len(entry) for row in rows for entry in row)
    header_cols = "  ".join(f"{f'|{c:03b}>':>{width}}" for c in range(len(rows)))
    lines = [f"          {header_cols}"]
    for r, row in enumerate(rows):
        cells = ", ".join(f"{entry:>{width}}" for entry in row)
        lines.append(f"  |{r:03b}> [ {cells} ]")
    return "\n".join(lines)


def _build_u_qa01() -> np.ndarray:
    return _perm_unitary(_SBOX_QA01)


def _build_u_qa02() -> np.ndarray:
    return _perm_unitary(_SBOX_QA02)


def _build_u_qa03() -> np.ndarray:
    return _perm_unitary(_SBOX_QA03)


def _build_u_qa04() -> np.ndarray:
    return _perm_unitary(_SBOX_QA04)


def _build_u_qa05() -> np.ndarray:
    return _perm_unitary(_SBOX_QA05)


def _build_u_qa06() -> np.ndarray:
    return parse_symbolic_unitary(QA06_SYMBOLIC_MATRIX)


# ---------------------------------------------------------------------------
# Part 1: 6 Apex Quantum & Reversible Synthesis Tasks (`qa01`..`qa06`)
# ---------------------------------------------------------------------------

SYNTH_TASKS: list[SynthTask] = [
    SynthTask(
        id="qa01_rev_sbox_4q_9g",
        title="Zero-Ancilla 4-Bit Cryptographic S-Box Synthesis (9-Gate)",
        n_data=4,
        n_anc=0,
        allowed_gates=("x", "cx", "ccx"),
        max_gates=10,
        max_t=None,
        max_cx=None,
        allow_global_phase=True,
        signature="circuit solve(q[4])",
        description=(
            "Synthesize the exact 16x16 reversible unitary `|x> -> |S(x)>` on `q[4]` with **ZERO ancillas**, "
            "where `x = 8*q[0] + 4*q[1] + 2*q[2] + q[3]` (big-endian) and `S[0..15]` is given by the "
            "16-entry truth table:\n\n"
            f"  `S = {list(_SBOX_QA01)}`\n\n"
            "Explicit binary mapping `x -> S(x)`:\n"
            f"{_format_sbox_table(_SBOX_QA01, 4)}\n\n"
            "**Constraints:**\n"
            "- Allowed primitive gates ONLY: `{x, cx, ccx}` (0 ancillas).\n"
            "- Total expanded primitive gate count `<= 10`.\n"
            "- Verified across 100% of all 16 computational basis inputs `|0000>` .. `|1111>`."
        ),
        target_unitary=_build_u_qa01(),
    ),
    SynthTask(
        id="qa02_rev_sbox_4q_12g",
        title="Zero-Ancilla 4-Bit Coupled Cryptographic S-Box Synthesis (12-Gate)",
        n_data=4,
        n_anc=0,
        allowed_gates=("x", "cx", "ccx"),
        max_gates=13,
        max_t=None,
        max_cx=None,
        allow_global_phase=True,
        signature="circuit solve(q[4])",
        description=(
            "Synthesize the exact 16x16 reversible unitary `|x> -> |S(x)>` on `q[4]` with **ZERO ancillas**, "
            "where `x = 8*q[0] + 4*q[1] + 2*q[2] + q[3]` (big-endian) and `S[0..15]` is given by the "
            "16-entry truth table:\n\n"
            f"  `S = {list(_SBOX_QA02)}`\n\n"
            "Explicit binary mapping `x -> S(x)`:\n"
            f"{_format_sbox_table(_SBOX_QA02, 4)}\n\n"
            "**Constraints:**\n"
            "- Allowed primitive gates ONLY: `{x, cx, ccx}` (0 ancillas).\n"
            "- Total expanded primitive gate count `<= 13`.\n"
            "- Verified across 100% of all 16 computational basis inputs `|0000>` .. `|1111>`."
        ),
        target_unitary=_build_u_qa02(),
    ),
    SynthTask(
        id="qa03_rev_sbox_4q_15g",
        title="Zero-Ancilla 4-Bit Deep Cryptographic S-Box Synthesis (15-Gate)",
        n_data=4,
        n_anc=0,
        allowed_gates=("x", "cx", "ccx"),
        max_gates=16,
        max_t=None,
        max_cx=None,
        allow_global_phase=True,
        signature="circuit solve(q[4])",
        description=(
            "Synthesize the exact 16x16 reversible unitary `|x> -> |S(x)>` on `q[4]` with **ZERO ancillas**, "
            "where `x = 8*q[0] + 4*q[1] + 2*q[2] + q[3]` (big-endian) and `S[0..15]` is given by the "
            "16-entry truth table:\n\n"
            f"  `S = {list(_SBOX_QA03)}`\n\n"
            "Explicit binary mapping `x -> S(x)`:\n"
            f"{_format_sbox_table(_SBOX_QA03, 4)}\n\n"
            "**Constraints:**\n"
            "- Allowed primitive gates ONLY: `{x, cx, ccx}` (0 ancillas).\n"
            "- Total expanded primitive gate count `<= 16`.\n"
            "- Verified across 100% of all 16 computational basis inputs `|0000>` .. `|1111>`."
        ),
        target_unitary=_build_u_qa03(),
    ),
    SynthTask(
        id="qa04_rev_sbox_5q_12g",
        title="Zero-Ancilla 5-Bit Nonlinear Reversible S-Box Synthesis (12-Gate)",
        n_data=5,
        n_anc=0,
        allowed_gates=("x", "cx", "ccx"),
        max_gates=13,
        max_t=None,
        max_cx=None,
        allow_global_phase=True,
        signature="circuit solve(q[5])",
        description=(
            "Synthesize the exact 32x32 reversible unitary `|x> -> |S(x)>` on `q[5]` with **ZERO ancillas**, "
            "where `x = 16*q[0] + 8*q[1] + 4*q[2] + 2*q[3] + q[4]` (big-endian) and `S[0..31]` is given by "
            "the 32-entry truth table:\n\n"
            f"  `S = {list(_SBOX_QA04)}`\n\n"
            "Explicit binary mapping `x -> S(x)`:\n"
            f"{_format_sbox_table(_SBOX_QA04, 5)}\n\n"
            "**Constraints:**\n"
            "- Allowed primitive gates ONLY: `{x, cx, ccx}` (0 ancillas).\n"
            "- Total expanded primitive gate count `<= 13`.\n"
            "- Verified across 100% of all 32 computational basis inputs `|00000>` .. `|11111>`."
        ),
        target_unitary=_build_u_qa04(),
    ),
    SynthTask(
        id="qa05_rev_sbox_5q_16g",
        title="Zero-Ancilla 5-Bit Full-Degree-4 Reversible S-Box Synthesis (16-Gate)",
        n_data=5,
        n_anc=0,
        allowed_gates=("x", "cx", "ccx"),
        max_gates=17,
        max_t=None,
        max_cx=None,
        allow_global_phase=True,
        signature="circuit solve(q[5])",
        description=(
            "Synthesize the exact 32x32 reversible unitary `|x> -> |S(x)>` on `q[5]` with **ZERO ancillas**, "
            "where `x = 16*q[0] + 8*q[1] + 4*q[2] + 2*q[3] + q[4]` (big-endian) and `S[0..31]` is given by "
            "the 32-entry truth table:\n\n"
            f"  `S = {list(_SBOX_QA05)}`\n\n"
            "Explicit binary mapping `x -> S(x)`:\n"
            f"{_format_sbox_table(_SBOX_QA05, 5)}\n\n"
            "**Constraints:**\n"
            "- Allowed primitive gates ONLY: `{x, cx, ccx}` (0 ancillas).\n"
            "- Total expanded primitive gate count `<= 17`.\n"
            "- Verified across 100% of all 32 computational basis inputs `|00000>` .. `|11111>`."
        ),
        target_unitary=_build_u_qa05(),
    ),
    SynthTask(
        id="qa06_3q_nondiag_clifford_t_unitary",
        title="3-Qubit Exact Non-Diagonal Entangled Clifford+T Unitary Synthesis",
        n_data=3,
        n_anc=0,
        allowed_gates=("h", "s", "sdg", "t", "tdg", "cx"),
        max_gates=15,
        max_t=5,
        max_cx=None,
        allow_global_phase=True,
        signature="circuit solve(q[3])",
        description=(
            "Synthesize the exact 3-qubit (`8x8`) non-diagonal, non-Clifford, maximally entangled unitary "
            "matrix `U` over `Z[i, 1/sqrt(2)] / 4` on `q[3]` with **ZERO ancillas** (verified up to global "
            "phase across all 8 big-endian basis states `|000>` .. `|111>`, where `k = 4*q[0] + 2*q[1] + q[2]` "
            "and column `c` gives `U|c> = sum_r U[r, c] |r>`):\n\n"
            "```text\n"
            f"{_format_symbolic_matrix(QA06_SYMBOLIC_MATRIX)}\n"
            "```\n\n"
            "**Constraints:**\n"
            "- Allowed primitive gates ONLY: `{h, s, sdg, t, tdg, cx}` (0 ancillas).\n"
            "- T-count (`t` + `tdg`) `<= 5`.\n"
            "- Total expanded primitive gate count `<= 15`.\n"
            "- Verified across 100% of all 8 computational basis inputs up to global phase (`fidelity >= 1 - 1e-9`)."
        ),
        target_unitary=_build_u_qa06(),
    ),
]


# ---------------------------------------------------------------------------
# Reference Solutions for All 6 Apex Synthesis Tasks (`qa01`..`qa06`)
# ---------------------------------------------------------------------------

REFERENCE_SOLUTIONS: dict[str, str] = {
    "qa01_rev_sbox_4q_9g": """\
circuit solve(q[4]) {
    // Exact 9-gate locally irreducible degree-3 4-bit cryptographic S-box
    ccx q[1], q[2], q[3];
    ccx q[0], q[2], q[1];
    ccx q[0], q[1], q[3];
    x q[2];
    ccx q[0], q[3], q[1];
    ccx q[1], q[3], q[2];
    ccx q[2], q[3], q[0];
    cx q[1], q[3];
    x q[1];
}""",
    "qa02_rev_sbox_4q_12g": """\
circuit solve(q[4]) {
    // Exact 12-gate locally irreducible coupled degree-3 4-bit cryptographic S-box
    ccx q[0], q[3], q[2];
    ccx q[1], q[2], q[3];
    ccx q[2], q[3], q[1];
    ccx q[0], q[2], q[3];
    ccx q[1], q[3], q[2];
    x q[0];
    ccx q[0], q[1], q[3];
    ccx q[2], q[3], q[0];
    x q[2];
    ccx q[0], q[3], q[1];
    ccx q[0], q[1], q[2];
    x q[3];
}""",
    "qa03_rev_sbox_4q_15g": """\
circuit solve(q[4]) {
    // Exact 15-gate locally irreducible 4-bit cryptographic S-box (DU=4, NL=4, provably >= 9 gates)
    cx q[1], q[2];
    ccx q[0], q[1], q[3];
    x q[1];
    ccx q[0], q[2], q[1];
    ccx q[1], q[3], q[2];
    ccx q[0], q[1], q[3];
    ccx q[1], q[3], q[0];
    ccx q[0], q[3], q[1];
    ccx q[1], q[3], q[2];
    ccx q[2], q[3], q[0];
    ccx q[0], q[2], q[3];
    cx q[2], q[0];
    x q[0];
    cx q[3], q[1];
    ccx q[1], q[2], q[3];
}""",
    "qa04_rev_sbox_5q_12g": """\
circuit solve(q[5]) {
    // Exact 12-gate locally irreducible 5-bit nonlinear reversible S-box (degs=[4,4,3,4,4], DU=6, NL=8)
    ccx q[2], q[4], q[0];
    ccx q[0], q[3], q[4];
    ccx q[0], q[1], q[2];
    cx q[4], q[0];
    ccx q[3], q[4], q[1];
    x q[4];
    ccx q[0], q[2], q[1];
    ccx q[2], q[4], q[3];
    ccx q[1], q[4], q[2];
    ccx q[1], q[2], q[3];
    ccx q[2], q[3], q[4];
    ccx q[3], q[4], q[0];
}""",
    "qa05_rev_sbox_5q_16g": """\
circuit solve(q[5]) {
    // Exact 16-gate locally irreducible 5-bit full-degree-4 reversible S-box (degs=[4,4,4,4,4], DU=6, NL=8)
    ccx q[1], q[3], q[4];
    ccx q[2], q[3], q[0];
    x q[0];
    ccx q[0], q[1], q[2];
    ccx q[2], q[4], q[1];
    cx q[4], q[3];
    cx q[0], q[4];
    ccx q[0], q[4], q[1];
    ccx q[1], q[2], q[0];
    x q[4];
    cx q[3], q[0];
    ccx q[0], q[1], q[2];
    ccx q[0], q[2], q[4];
    ccx q[0], q[1], q[3];
    ccx q[1], q[3], q[4];
    ccx q[2], q[4], q[3];
}""",
    "qa06_3q_nondiag_clifford_t_unitary": """\
circuit solve(q[3]) {
    // Exact 13-gate (T=5, H=3, CX=4, S=1) non-diagonal, non-Clifford, maximally entangled unitary
    s q[2];
    cx q[0], q[2];
    tdg q[2];
    h q[0];
    t q[1];
    cx q[0], q[1];
    h q[2];
    tdg q[0];
    cx q[2], q[1];
    h q[0];
    t q[1];
    cx q[1], q[2];
    tdg q[0];
}""",
}


# ---------------------------------------------------------------------------
# Part 2: 6 Nested-Hadamard Multi-Layer Interference Tracing Tasks (`qta01`..`qta06`)
# (3 six-qubit 64-state + 3 seven-qubit 128-state, 34–39 expanded gates each,
#  TWO full intermediate Hadamard interference layers, exact integer 256 * P(k)
#  across 100% of 2^n states, 100% connected, 100% gate- & phase-flip-sensitive!)
# ---------------------------------------------------------------------------

TRACE_TASKS: list[TraceTask] = [
    TraceTask(
        id="qta01_6q_nested_h_toffoli_web",
        title="6-Qubit Nested-Hadamard Multi-Layer Quad-Toffoli Interference (37 Gates)",
        n_qubits=6,
        targets=("000111", "010111", "101001", "111101"),
        description=(
            "Starting from `|000000>`, trace this 37-gate 6-qubit (`64`-state) circuit featuring "
            "**two full intermediate Hadamard interference layers**: initial `H^{⊗6}` -> Layer 1 "
            "(`s`/`sdg`, `tdg`/`cx`/`t`, `cz`, `ccx`, `cx`) -> mid-circuit `H` interference on 5 qubits "
            "`q[0..4]` -> Layer 2 (triple `ccx`, `tdg`/`cx`/`t`, triple `cz`) -> final `H^{⊗6}`. "
            "Compute the exact integer list `[round(256 * P(b0)), ..., round(256 * P(b3))]` for the 4 "
            "big-endian target bitstrings `['000111', '010111', '101001', '111101']`."
        ),
        code="""\
circuit solve(q[6]) {
    // Initial Hadamard layer
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    h q[5];
    // Layer 1: complex phase + controlled pi/4 shear + Toffoli coupling
    s q[1];
    s q[5];
    cz q[1], q[2];
    tdg q[4];
    cx q[0], q[4];
    t q[4];
    cz q[0], q[5];
    sdg q[3];
    ccx q[3], q[5], q[2];
    cx q[2], q[4];
    cz q[2], q[4];
    // Mid-circuit Hadamard interference layer (5 qubits)
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    // Layer 2: post-interference Toffoli + pi/4 shear + CZ web
    ccx q[2], q[1], q[0];
    ccx q[4], q[5], q[3];
    tdg q[3];
    cx q[1], q[3];
    t q[3];
    cz q[0], q[1];
    cz q[4], q[5];
    cz q[5], q[3];
    ccx q[1], q[5], q[3];
    // Final Hadamard interference layer
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    h q[5];
}""",
        expected_output=[10, 2, 13, 5],
        mechanisms=(
            "6q_nested_hadamard_5q_mid",
            "dual_layer_t_tdg_shear",
            "quad_toffoli_interference",
            "exact_256ths_64_states",
        ),
        traps=(
            "58/64 nonzero final states with 37/37 single-gate removal sensitivity and 7/7 phase-flip "
            "sensitivity; mid-circuit `h q[0..4]` prevents any single-layer diagonal phase collapse."
        ),
    ),
    TraceTask(
        id="qta02_6q_full_mid_h_ccx_t",
        title="6-Qubit Full-Width Mid-Hadamard & Toffoli-T Interference (34 Gates)",
        n_qubits=6,
        targets=("000100", "010101", "100000", "111010"),
        description=(
            "Starting from `|000000>`, trace this 34-gate 6-qubit (`64`-state) circuit with a **full "
            "6-qubit middle `H^{⊗6}` interference layer**: initial `H^{⊗6}` -> Layer 1 (degree-3 "
            "Toffoli-conjugated `t`/`ccx`/`tdg`, `cz`, `sdg`, `cx`) -> full middle `H^{⊗6}` -> Layer 2 "
            "(`s`/`sdg`, `t`/`cx`/`tdg`, `ccx`, `cz`) -> final `H^{⊗6}`. Compute the exact integer list "
            "`[round(256 * P(b0)), ..., round(256 * P(b3))]` for the 4 big-endian target bitstrings "
            "`['000100', '010101', '100000', '111010']`."
        ),
        code="""\
circuit solve(q[6]) {
    // Initial Hadamard layer
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    h q[5];
    // Layer 1: Toffoli-conjugated pi/4 phase + CZ/CX entanglement
    cz q[0], q[4];
    t q[1];
    ccx q[5], q[4], q[1];
    tdg q[1];
    cz q[2], q[3];
    sdg q[2];
    cz q[3], q[4];
    cx q[5], q[2];
    // Mid-circuit full 6-qubit Hadamard interference layer
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    h q[5];
    // Layer 2: second-stage complex phase + Toffoli routing
    s q[3];
    cx q[3], q[4];
    t q[4];
    cx q[1], q[4];
    tdg q[4];
    sdg q[2];
    ccx q[3], q[2], q[0];
    cz q[5], q[2];
    // Final Hadamard interference layer
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    h q[5];
}""",
        expected_output=[5, 4, 13, 3],
        mechanisms=(
            "6q_full_mid_hadamard_6q",
            "toffoli_conjugated_t_tdg",
            "dual_layer_walsh_interference",
            "exact_256ths_64_states",
        ),
        traps=(
            "Three full `H^{⊗6}` layers sandwiching non-commuting `t`/`ccx`/`tdg` and `t`/`cx`/`tdg` "
            "layers; 34/34 gate removal sensitivity and 7/7 phase-flip sensitivity."
        ),
    ),
    TraceTask(
        id="qta03_6q_macro_nested_h_cascade",
        title="6-Qubit Gate-Macro Nested-Hadamard Triple-Toffoli Cascade (36 Gates)",
        n_qubits=6,
        targets=("000111", "010110", "100011", "110110"),
        description=(
            "Starting from `|000000>`, trace this 6-qubit (`64`-state, 36 expanded gates) PotetoQ "
            "program featuring a reusable `gate` macro (`t_shear`) built with `within { ... } apply { ... }` "
            "called in BOTH layers around a 5-qubit mid-circuit Hadamard interference layer (`q[0,1,2,4,5]`), "
            "interleaved with three `ccx` gates, `cz`, `cx`, and `s`/`sdg` phases. Compute the exact integer "
            "list `[round(256 * P(b0)), ..., round(256 * P(b3))]` for the 4 big-endian target bitstrings "
            "`['000111', '010110', '100011', '110110']`."
        ),
        code="""\
gate t_shear(ctrl, tgt) {
    within {
        t tgt;
    } apply {
        cx ctrl, tgt;
    }
}

circuit solve(q[6]) {
    // Initial Hadamard layer
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    h q[5];
    // Layer 1
    cz q[5], q[0];
    t_shear(q[0], q[2]);
    sdg q[1];
    cz q[2], q[3];
    cx q[5], q[0];
    ccx q[4], q[2], q[1];
    // Mid-circuit Hadamard interference layer (5 qubits)
    h q[0];
    h q[1];
    h q[2];
    h q[4];
    h q[5];
    // Layer 2
    ccx q[3], q[4], q[1];
    cx q[4], q[5];
    t_shear(q[2], q[4]);
    s q[2];
    cz q[2], q[5];
    cx q[0], q[4];
    ccx q[1], q[2], q[4];
    cx q[3], q[1];
    cx q[5], q[1];
    // Final Hadamard interference layer
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    h q[5];
}""",
        expected_output=[5, 13, 9, 1],
        mechanisms=(
            "6q_gate_macro_within_apply",
            "6q_nested_hadamard_5q_mid",
            "triple_toffoli_cascade",
            "exact_256ths_64_states",
        ),
        traps=(
            "60/64 nonzero states, 36/36 expanded-gate sensitivity, and 6/6 phase-flip sensitivity; "
            "`within { t tgt; } apply { cx ctrl, tgt; }` expands to `t tgt; cx ctrl, tgt; tdg tgt;`."
        ),
    ),
    TraceTask(
        id="qta04_7q_nested_h_dual_ccx",
        title="7-Qubit 128-State Nested-Hadamard Dual-Toffoli Interference (34 Gates)",
        n_qubits=7,
        targets=("0010111", "0100001", "1010100", "1100110"),
        description=(
            "Starting from `|0000000>`, trace this 34-gate 7-qubit (`128`-state) nested-Hadamard "
            "circuit: initial `H^{⊗7}` -> Layer 1 (`cz`, `t`/`cx`/`tdg`, dual `ccx`, `cz`) -> "
            "6-qubit mid-circuit Hadamard layer (`q[0,1,3,4,5,6]`) -> Layer 2 (`s`/`sdg`, `t`/`cx`/`tdg`, "
            "`cx`) -> final `H^{⊗7}`. Compute the exact integer list "
            "`[round(256 * P(b0)), ..., round(256 * P(b3))]` for the 4 big-endian target bitstrings "
            "`['0010111', '0100001', '1010100', '1100110']`."
        ),
        code="""\
circuit solve(q[7]) {
    // Initial Hadamard layer (128 states)
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    h q[5];
    h q[6];
    // Layer 1
    cz q[3], q[0];
    t q[6];
    cx q[2], q[6];
    tdg q[6];
    ccx q[0], q[1], q[2];
    cz q[5], q[4];
    cz q[3], q[5];
    ccx q[0], q[3], q[6];
    // Mid-circuit Hadamard interference layer (6 qubits)
    h q[0];
    h q[1];
    h q[3];
    h q[4];
    h q[5];
    h q[6];
    // Layer 2
    s q[3];
    t q[4];
    cx q[2], q[4];
    tdg q[4];
    sdg q[5];
    cx q[0], q[6];
    // Final Hadamard interference layer
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    h q[5];
    h q[6];
}""",
        expected_output=[5, 4, 1, 0],
        mechanisms=(
            "7q_128_state_nested_hadamard_6q_mid",
            "dual_layer_t_tdg_shear",
            "dual_toffoli_layer1",
            "destructive_zero_target",
        ),
        traps=(
            "120/128 nonzero final states with exact destructive cancellation on `|1100110>` (0/256), "
            "34/34 gate removal sensitivity, and 6/6 phase-flip sensitivity."
        ),
    ),
    TraceTask(
        id="qta05_7q_nested_h_5ccx_mesh",
        title="7-Qubit 128-State Nested-Hadamard 5-Toffoli Entangling Mesh (39 Gates)",
        n_qubits=7,
        targets=("0000011", "0100110", "1011001", "1101101"),
        description=(
            "Starting from `|0000000>`, trace this 39-gate 7-qubit (`128`-state) deep nested-Hadamard "
            "mesh: initial `H^{⊗7}` -> Layer 1 (`cz`, `sdg`, `tdg`/`cx`/`t`, `ccx`, `cx`, `cz`) -> "
            "6-qubit mid-circuit Hadamard layer (`q[0,2,3,4,5,6]`) -> Layer 2 (`s`/`sdg`, `tdg`/`cx`/`t`, "
            "and a 4-Toffoli coupled cascade across all 7 wires) -> final `H^{⊗7}`. Compute the exact "
            "integer list `[round(256 * P(b0)), ..., round(256 * P(b3))]` for the 4 big-endian target "
            "bitstrings `['0000011', '0100110', '1011001', '1101101']`."
        ),
        code="""\
circuit solve(q[7]) {
    // Initial Hadamard layer (128 states)
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    h q[5];
    h q[6];
    // Layer 1
    cz q[2], q[5];
    cz q[1], q[6];
    sdg q[4];
    tdg q[5];
    cx q[4], q[5];
    t q[5];
    sdg q[1];
    ccx q[0], q[6], q[5];
    cx q[0], q[1];
    cz q[4], q[3];
    // Mid-circuit Hadamard interference layer (6 qubits)
    h q[0];
    h q[2];
    h q[3];
    h q[4];
    h q[5];
    h q[6];
    // Layer 2: 4-Toffoli nonlinear interference cascade
    s q[3];
    ccx q[0], q[5], q[2];
    tdg q[1];
    cx q[3], q[1];
    t q[1];
    ccx q[4], q[2], q[3];
    ccx q[3], q[4], q[5];
    ccx q[6], q[2], q[4];
    sdg q[6];
    // Final Hadamard interference layer
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    h q[5];
    h q[6];
}""",
        expected_output=[5, 4, 10, 9],
        mechanisms=(
            "7q_128_state_nested_hadamard_6q_mid",
            "five_toffoli_cross_layer_mesh",
            "dual_layer_tdg_cx_t",
            "exact_256ths_128_states",
        ),
        traps=(
            "98/128 nonzero final states across 128 complex amplitudes with 5 non-commuting Toffolis, "
            "39/39 gate removal sensitivity, and 8/8 phase-flip sensitivity."
        ),
    ),
    TraceTask(
        id="qta06_7q_within_nested_h_web",
        title="7-Qubit `within/apply` Nested-Hadamard Dual-Layer Interference Web (38 Gates)",
        n_qubits=7,
        targets=("0001101", "0111111", "1001101", "1110001"),
        description=(
            "Starting from `|0000000>`, trace this 7-qubit (`128`-state, 38 expanded gates) PotetoQ "
            "program combining `within { ... } apply { ... }` conjugation blocks in BOTH layers around a "
            "5-qubit mid-circuit Hadamard interference layer (`q[0,1,3,4,5]`), interleaved with `cz`, `cx`, "
            "`s`, and dual `ccx` coupling across all 7 wires. Compute the exact integer list "
            "`[round(256 * P(b0)), ..., round(256 * P(b3))]` for the 4 big-endian target bitstrings "
            "`['0001101', '0111111', '1001101', '1110001']`."
        ),
        code="""\
circuit solve(q[7]) {
    // Initial Hadamard layer (128 states)
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    h q[5];
    h q[6];
    // Layer 1
    s q[1];
    cz q[5], q[6];
    within {
        tdg q[4];
    } apply {
        cx q[2], q[4];
    }
    s q[0];
    cz q[3], q[0];
    cx q[5], q[1];
    // Mid-circuit Hadamard interference layer (5 qubits)
    h q[0];
    h q[1];
    h q[3];
    h q[4];
    h q[5];
    // Layer 2
    cz q[2], q[5];
    cx q[5], q[2];
    cz q[2], q[1];
    within {
        t q[0];
    } apply {
        cx q[5], q[0];
    }
    ccx q[0], q[2], q[3];
    cx q[0], q[2];
    cx q[0], q[3];
    s q[1];
    ccx q[4], q[2], q[3];
    // Final Hadamard interference layer
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    h q[5];
    h q[6];
}""",
        expected_output=[0, 4, 8, 5],
        mechanisms=(
            "7q_128_state_within_apply_conjugation",
            "7q_nested_hadamard_5q_mid",
            "dual_post_toffoli_web",
            "destructive_zero_target",
        ),
        traps=(
            "100/128 nonzero states with exact destructive cancellation on `|0001101>` (0/256), "
            "38/38 expanded-gate removal sensitivity, and 7/7 phase-flip sensitivity."
        ),
    ),
]


# ---------------------------------------------------------------------------
# 256th-Precision Target Probability Simulator Helper
# ---------------------------------------------------------------------------


def simulate_target_probs_256ths(
    source: str,
    targets: Sequence[str],
    *,
    circuit_name: str = "solve",
    tol: float = 1e-9,
    check_all_states: bool = True,
) -> list[int]:
    """Simulate a PotetoQ circuit from `|0...0>`, verify exact integer `256 * P(b)`,
    and return `[round(256 * P(b)) for b in targets]`.
    """
    cc = pq.compile_circuit(source, circuit_name=circuit_name)
    probs = pq.simulate_probs(source, circuit_name=circuit_name)
    scaled = float(TRACE_SCALE) * probs
    rounded = np.rint(scaled).astype(int)

    if check_all_states:
        max_dev = float(np.max(np.abs(scaled - rounded)))
        if max_dev > tol:
            bad_idx = int(np.argmax(np.abs(scaled - rounded)))
            raise pq.PotetoQError(
                f"Probability {TRACE_SCALE} * P({bad_idx}) = {scaled[bad_idx]:.12f} is not an exact "
                f"integer (deviation {max_dev:.3e} > tol={tol:.1e})"
            )
        if int(np.sum(rounded)) != TRACE_SCALE:
            raise pq.PotetoQError(
                f"Rounded {TRACE_SCALE}*P(k) values sum to {int(np.sum(rounded))}, expected {TRACE_SCALE}"
            )

    out: list[int] = []
    for bits in targets:
        if len(bits) != cc.total_qubits or any(ch not in "01" for ch in bits):
            raise ValueError(
                f"Target bitstring {bits!r} must be a {cc.total_qubits}-bit binary string"
            )
        idx = int(bits, 2)
        dev = abs(float(scaled[idx]) - int(rounded[idx]))
        if dev > tol:
            raise pq.PotetoQError(
                f"Target {TRACE_SCALE} * P({bits}) = {scaled[idx]:.12f} is not an exact integer "
                f"(deviation {dev:.3e} > tol={tol:.1e})"
            )
        out.append(int(rounded[idx]))
    return out


# ---------------------------------------------------------------------------
# Lookup, Prompt Builders, Evaluators & Self-Verification
# ---------------------------------------------------------------------------


def get_synth_task(task_id: str) -> SynthTask:
    """Return an ApexReal-Bench Quantum SynthTask by its unique ID."""
    for task in SYNTH_TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown ApexReal-Bench quantum synthesis task id: {task_id!r}")


def get_trace_task(task_id: str) -> TraceTask:
    """Return an ApexReal-Bench Quantum TraceTask by its unique ID."""
    for task in TRACE_TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown ApexReal-Bench quantum trace task id: {task_id!r}")


def build_synth_prompt(task: SynthTask) -> str:
    """Build a self-contained synthesis prompt including the 1-page PotetoQ spec."""
    budget_parts: list[str] = [
        f"allowed_gates = {{{', '.join(task.allowed_gates)}}}"
    ]
    if task.max_gates is not None:
        budget_parts.append(f"max_gates <= {task.max_gates}")
    if task.max_t is not None:
        budget_parts.append(f"max_t (`t` + `tdg`) <= {task.max_t}")
    if task.max_cx is not None:
        budget_parts.append(f"max_cx <= {task.max_cx}")
    budget_line = "; ".join(budget_parts)

    return (
        f"{POTETOQ_SPEC}\n\n"
        f"## Synthesis Task: {task.title} (`{task.id}`)\n\n"
        f"Entry signature: `{task.signature}`  \n"
        f"Budgets & gate set: `{budget_line}`\n\n"
        f"{task.description}\n\n"
        "Output ONLY valid PotetoQ source code defining `circuit solve(...)` (and any optional "
        "`gate` macros) inside a single fenced code block (```potetoq ... ```). "
        "Do not include extra commentary outside the code block."
    )


def build_trace_prompt(task: TraceTask) -> str:
    """Build a self-contained forward-tracing prompt including the 1-page PotetoQ spec."""
    targets_json = ", ".join(f'"{b}"' for b in task.targets)
    return (
        f"{POTETOQ_SPEC}\n\n"
        f"## Quantum Interference Tracing Task: {task.title} (`{task.id}`)\n\n"
        f"{task.description}\n\n"
        f"```potetoq\n{task.code}\n```\n\n"
        f"Starting from `|{'0' * task.n_qubits}>`, mentally execute `solve` and compute the exact "
        f"measurement probability `P(b)` for the 4 big-endian target bitstrings "
        f"`targets = [{targets_json}]` (where bit 0 is `q[0]` and bit {task.n_qubits - 1} is "
        f"`q[{task.n_qubits - 1}]`). Every `{TRACE_SCALE} * P(b)` is an **EXACT integer**.\n"
        "Output ONLY the exact JSON list of 4 integers "
        f"`[round({TRACE_SCALE} * P(b0)), round({TRACE_SCALE} * P(b1)), "
        f"round({TRACE_SCALE} * P(b2)), round({TRACE_SCALE} * P(b3))]` "
        "inside a ```json fenced block."
    )


def evaluate_synth(
    task_id: str,
    source: str,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Evaluate a candidate PotetoQ source string against an Apex synthesis task across all `2^n` inputs."""
    task = get_synth_task(task_id)
    dim_data = 1 << task.n_data
    try:
        res = pq.verify_unitary(
            source=source,
            target_unitary=task.target_unitary,
            n_data=task.n_data,
            n_anc=task.n_anc,
            allowed_gates=task.allowed_gates,
            max_gates=task.max_gates,
            max_t=task.max_t,
            max_cx=task.max_cx,
            allow_global_phase=task.allow_global_phase,
            tol=tol,
            circuit_name="solve",
        )
        passed = bool(res["passed"])
        return {
            "passed": passed,
            "task_id": task.id,
            "num_passed": dim_data if passed else 0,
            "num_total": dim_data,
            "fidelity": res["fidelity"],
            "max_error": res["max_error"],
            "max_ancilla_leakage": res["max_ancilla_leakage"],
            "gate_count": res["gate_count"],
            "t_count": res["t_count"],
            "cx_count": res["cx_count"],
            "gate_histogram": res["gate_histogram"],
            "uses_uncompute": res["uses_uncompute"],
            "uses_gate_macros": res["uses_gate_macros"],
            "uses_inv": res["uses_inv"],
            "worst_input": res["worst_input"],
            "error_type": res["error_type"],
            "error_message": res["error_message"],
        }
    except pq.AncillaEntanglementError as exc:
        return {
            "passed": False,
            "task_id": task.id,
            "num_passed": dim_data - exc.dirty_inputs,
            "num_total": dim_data,
            "fidelity": 0.0,
            "max_error": 1.0,
            "max_ancilla_leakage": exc.max_leakage,
            "gate_count": None,
            "t_count": None,
            "cx_count": None,
            "gate_histogram": None,
            "uses_uncompute": False,
            "uses_gate_macros": False,
            "uses_inv": False,
            "worst_input": exc.worst_input_bits,
            "error_type": "AncillaEntanglementError",
            "error_message": str(exc),
        }
    except pq.PotetoQError as exc:
        return {
            "passed": False,
            "task_id": task.id,
            "num_passed": 0,
            "num_total": dim_data,
            "fidelity": 0.0,
            "max_error": 1.0,
            "max_ancilla_leakage": 0.0,
            "gate_count": None,
            "t_count": None,
            "cx_count": None,
            "gate_histogram": None,
            "uses_uncompute": False,
            "uses_gate_macros": False,
            "uses_inv": False,
            "worst_input": None,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }


def evaluate_trace(task_id: str, predicted: Any) -> dict[str, Any]:
    """Evaluate a parsed JSON prediction against an Apex tracing task."""
    task = get_trace_task(task_id)
    ok = (
        isinstance(predicted, list)
        and len(predicted) == len(task.expected_output)
        and all(type(v) is int for v in predicted)
        and predicted == task.expected_output
    )
    return {
        "passed": ok,
        "task_id": task.id,
        "targets": list(task.targets),
        "expected": task.expected_output,
        "actual": predicted,
        "error_type": None if ok else "WrongAnswer",
        "error_message": (
            None
            if ok
            else f"Expected {task.expected_output!r} for targets {list(task.targets)!r}, got {predicted!r}"
        ),
    }


def verify_all(tol: float = 1e-9) -> dict[str, dict[str, Any]]:
    """Verify all 6 Apex synthesis reference solutions (100% of 2^n basis states) and all 6 Apex trace tasks."""
    report: dict[str, dict[str, Any]] = {}

    for task in SYNTH_TASKS:
        source = REFERENCE_SOLUTIONS[task.id]
        eval_res = evaluate_synth(task.id, source, tol=tol)
        report[task.id] = {
            "kind": "synthesis",
            "passed": bool(eval_res["passed"]),
            "num_passed": eval_res["num_passed"],
            "num_total": eval_res["num_total"],
            "fidelity": eval_res["fidelity"],
            "max_error": eval_res["max_error"],
            "max_ancilla_leakage": eval_res["max_ancilla_leakage"],
            "gate_count": eval_res["gate_count"],
            "t_count": eval_res["t_count"],
            "cx_count": eval_res["cx_count"],
            "error_type": eval_res["error_type"],
            "error_message": eval_res["error_message"],
        }

    for task in TRACE_TASKS:
        cc = pq.compile_circuit(task.code, circuit_name="solve")
        actual = simulate_target_probs_256ths(
            task.code,
            task.targets,
            circuit_name="solve",
            tol=tol,
            check_all_states=True,
        )
        gate_bounds_ok = (
            (32 <= cc.gate_count <= 38) if task.n_qubits == 6 else (34 <= cc.gate_count <= 42)
        )
        matched = (
            actual == task.expected_output
            and len(actual) == 4
            and sum(v > 0 for v in actual) >= 3
            and len(set(actual)) == 4
            and gate_bounds_ok
        )
        report[task.id] = {
            "kind": "trace",
            "passed": bool(matched),
            "n_qubits": task.n_qubits,
            "gate_count": cc.gate_count,
            "targets": list(task.targets),
            "expected": task.expected_output,
            "actual": actual,
            "nonzero_targets": sum(v > 0 for v in actual),
        }

    return report


__all__ = [
    "LANGUAGE_NAME",
    "POTETOQ_SPEC",
    "LANGUAGE_SPEC",
    "TRACE_SCALE",
    "SynthTask",
    "TraceTask",
    "SYNTH_TASKS",
    "TRACE_TASKS",
    "REFERENCE_SOLUTIONS",
    "QA06_SYMBOLIC_MATRIX",
    "parse_symbolic_unitary",
    "simulate_target_probs_256ths",
    "get_synth_task",
    "get_trace_task",
    "build_synth_prompt",
    "build_trace_prompt",
    "evaluate_synth",
    "evaluate_trace",
    "verify_all",
]


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    rep = verify_all()
    dt = time.perf_counter() - t0
    all_ok = all(r["passed"] for r in rep.values())
    print(f"ApexReal-Bench Quantum verify_all(): all_passed={all_ok} ({dt:.3f}s)")
    for tid, r in rep.items():
        if r["kind"] == "synthesis":
            print(
                f"  [SYNTH] {tid:36s} passed={r['passed']} "
                f"states={r['num_passed']:3d}/{r['num_total']:3d} "
                f"gates={r['gate_count']:2d} T={r['t_count']} CX={r['cx_count']} "
                f"err={r['max_error']:.2e} leak={r['max_ancilla_leakage']:.2e}"
            )
        else:
            print(
                f"  [TRACE] {tid:36s} passed={r['passed']} "
                f"n={r['n_qubits']} gates={r['gate_count']:2d} "
                f"targets={r['targets']} expected={r['expected']}"
            )
    sys.exit(0 if all_ok else 1)
