"""Study 03 Round-3 Hardened Benchmark: `PotetoQ-Hard`
(Escalated Reversible Cryptographic / Arithmetic / Clifford+T / Uncomputation Synthesis
& 5–6 Qubit Complex-Interference Tracing).

Built directly on top of the exact 2^(n+m) complex unitary & strict ancilla-uncomputation
verifier in `languages/potetoq.py`, pushing cleanly past the 15k-token linear-scratchpad
horizon:

  - `SYNTH_TASKS` (`pqh01`..`pqh06`): 6 non-textbook exact unitary synthesis tasks:
      1. `pqh01_rev_sbox_deg3_9g`              : 4-bit nonlinear degree-3 cryptographic S-box (0 ancillas, <= 10 gates)
      2. `pqh02_rev_sbox_coupled_12g`          : Harder coupled degree-3 4-bit cryptographic S-box (0 ancillas, <= 14 gates)
      3. `pqh03_rev_5bit_mul3_add5`            : Zero-ancilla 5-bit reversible modular arithmetic `|x> -> |(3*x + 5) mod 32>` (<= 18 gates)
      4. `pqh04_5q_phase_poly_coupled_ct`      : 5-qubit 4-cubic coupled Clifford+T phase polynomial (T <= 12, CX <= 26)
      5. `pqh05_5q_uncomputed_popcount3_oracle`: 5-qubit + 2-ancilla exact `popcount(x) == 3` phase oracle (<= 24 gates, 0 leakage)
      6. `pqh06_exact_2x2_reversible_multiplier`: 8-qubit zero-ancilla in-place reversible 2x2 multiplier (<= 22 gates)

  - `TRACE_TASKS` (`pqht01`..`pqht06`): 6 high-complexity interference tracing tasks
    (3 five-qubit 32-state circuits + 3 six-qubit 64-state circuits, 26–30 expanded gates
    each, 100% entangled across all qubits, 100% gate-sensitive on the 4-element integer
    vector `[round(64 * P(b0)), ..., round(64 * P(b3))]`).

Exports:
  - `POTETOQ_SPEC`, `LANGUAGE_SPEC`, `LANGUAGE_NAME`
  - `SynthTask`, `TraceTask`
  - `SYNTH_TASKS`, `TRACE_TASKS`, `REFERENCE_SOLUTIONS`
  - `simulate_target_probs_64ths`
  - `get_synth_task`, `get_trace_task`, `build_synth_prompt`, `build_trace_prompt`
  - `evaluate_synth`, `evaluate_trace`, `verify_all`
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks.lang6_quantum import POTETOQ_SPEC
from languages import potetoq as pq

LANGUAGE_NAME = "PotetoQ"
LANGUAGE_SPEC = POTETOQ_SPEC


# ---------------------------------------------------------------------------
# Target Unitary Builders for Hard Synthesis Tasks (`pqh01`..`pqh06`)
# ---------------------------------------------------------------------------

_SBOX_PQH01: tuple[int, ...] = (
    6, 15, 4, 5, 3, 0, 10, 1, 14, 8, 13, 9, 7, 11, 2, 12
)

_SBOX_PQH02: tuple[int, ...] = (
    11, 12, 9, 13, 10, 15, 0, 4, 3, 5, 14, 2, 7, 6, 1, 8
)


def _perm_unitary(perm: Sequence[int]) -> np.ndarray:
    dim = len(perm)
    u = np.zeros((dim, dim), dtype=np.complex128)
    for x, y in enumerate(perm):
        u[y, x] = 1.0 + 0.0j
    return u


def _format_sbox_table(table: Sequence[int]) -> str:
    rows = []
    for x in range(0, 16, 4):
        chunk = ", ".join(f"{i:2d} ({i:04b}) -> {table[i]:2d} ({table[i]:04b})" for i in range(x, x + 4))
        rows.append(f"  {chunk}")
    return "\n".join(rows)


def _build_u_pqh01() -> np.ndarray:
    """4-bit nonlinear degree-3 cryptographic S-box permutation (exact 9-gate `{x, cx, ccx}`)."""
    return _perm_unitary(_SBOX_PQH01)


def _build_u_pqh02() -> np.ndarray:
    """Harder 4-bit coupled degree-3 cryptographic S-box permutation (exact 12-gate `{x, cx, ccx}`)."""
    return _perm_unitary(_SBOX_PQH02)


def _build_u_pqh03() -> np.ndarray:
    """5-qubit zero-ancilla reversible modular arithmetic: |x> -> |(3*x + 5) mod 32>."""
    return _perm_unitary([(3 * x + 5) % 32 for x in range(32)])


def _build_u_pqh04() -> np.ndarray:
    """5-qubit 4-cubic coupled Clifford+T phase polynomial over Z_8:
    P(x) = 4*x0*x1*x2 + 4*x1*x2*x3 + 4*x2*x3*x4 + 4*x0*x2*x4 + 2*x0*x4 + 2*x1*x4 + x0.
    """
    u = np.zeros((32, 32), dtype=np.complex128)
    for x in range(32):
        x0, x1, x2, x3, x4 = [(x >> (4 - i)) & 1 for i in range(5)]
        deg = (
            4 * x0 * x1 * x2
            + 4 * x1 * x2 * x3
            + 4 * x2 * x3 * x4
            + 4 * x0 * x2 * x4
            + 2 * x0 * x4
            + 2 * x1 * x4
            + x0
        ) % 8
        u[x, x] = np.exp(1.0j * math.pi * deg / 4.0)
    return u


def _build_u_pqh05() -> np.ndarray:
    """5-qubit exact Hamming-weight-3 phase oracle: (-1)^[popcount(x) == 3] (10/32 states flipped)."""
    return np.diag(
        [-1.0 if bin(x).count("1") == 3 else 1.0 for x in range(32)]
    ).astype(np.complex128)


def _build_u_pqh06() -> np.ndarray:
    """8-qubit zero-ancilla in-place reversible 2x2 multiplier: |a, b, p> -> |a, b, p XOR (a*b)>."""
    u = np.zeros((256, 256), dtype=np.complex128)
    for x in range(256):
        a = (x >> 6) & 3
        b = (x >> 4) & 3
        p = x & 15
        y = (a << 6) | (b << 4) | (p ^ (a * b))
        u[y, x] = 1.0 + 0.0j
    return u


# ---------------------------------------------------------------------------
# Task Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SynthTask:
    id: str
    title: str
    n_data: int
    n_anc: int
    allowed_gates: tuple[str, ...]
    max_gates: int | None
    max_t: int | None
    max_cx: int | None
    allow_global_phase: bool
    signature: str
    description: str
    target_unitary: np.ndarray


@dataclass(frozen=True)
class TraceTask:
    id: str
    title: str
    n_qubits: int
    targets: tuple[str, ...]
    description: str
    code: str
    expected_output: list[int]
    mechanisms: tuple[str, ...]
    traps: str


# ---------------------------------------------------------------------------
# 6 Escalated Quantum Unitary Synthesis Tasks (`pqh01`..`pqh06`)
# ---------------------------------------------------------------------------

SYNTH_TASKS: list[SynthTask] = [
    SynthTask(
        id="pqh01_rev_sbox_deg3_9g",
        title="Zero-Ancilla 4-Bit Cryptographic Degree-3 S-Box Synthesis (9-Gate)",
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
            "where `x = 8*q[0] + 4*q[1] + 2*q[2] + q[3]` (big-endian) and `S[0..15]` is the nonlinear "
            "algebraic-degree-3 4-bit cryptographic S-box (optimal differential uniformity 4, nonlinearity 4, "
            "zero fixed points, every output bit has algebraic degree 3 and depends on all 4 input bits):\n\n"
            f"  `S = {list(_SBOX_PQH01)}`\n\n"
            "Explicit binary mapping `x -> S(x)`:\n"
            f"{_format_sbox_table(_SBOX_PQH01)}\n\n"
            "**Constraints:**\n"
            "- Allowed primitive gates ONLY: `{x, cx, ccx}` (0 ancillas).\n"
            "- Total expanded primitive gate count `<= 10`.\n"
            "- Verified across 100% of all 16 computational basis inputs `|0000>` .. `|1111>`."
        ),
        target_unitary=_build_u_pqh01(),
    ),
    SynthTask(
        id="pqh02_rev_sbox_coupled_12g",
        title="Zero-Ancilla 4-Bit Coupled Degree-3 Cryptographic S-Box Synthesis (12-Gate)",
        n_data=4,
        n_anc=0,
        allowed_gates=("x", "cx", "ccx"),
        max_gates=14,
        max_t=None,
        max_cx=None,
        allow_global_phase=True,
        signature="circuit solve(q[4])",
        description=(
            "Synthesize the exact 16x16 reversible unitary `|x> -> |S(x)>` on `q[4]` with **ZERO ancillas**, "
            "where `x = 8*q[0] + 4*q[1] + 2*q[2] + q[3]` (big-endian) and `S[0..15]` is an interwoven "
            "algebraic-degree-3 4-bit cryptographic S-box (optimal differential uniformity 4, nonlinearity 4, "
            "zero fixed points, cycle structure `[6, 10]`, every output bit has degree 3 and depends on all 4 inputs):\n\n"
            f"  `S = {list(_SBOX_PQH02)}`\n\n"
            "Explicit binary mapping `x -> S(x)`:\n"
            f"{_format_sbox_table(_SBOX_PQH02)}\n\n"
            "**Constraints:**\n"
            "- Allowed primitive gates ONLY: `{x, cx, ccx}` (0 ancillas).\n"
            "- Total expanded primitive gate count `<= 14`.\n"
            "- Verified across 100% of all 16 computational basis inputs `|0000>` .. `|1111>`."
        ),
        target_unitary=_build_u_pqh02(),
    ),
    SynthTask(
        id="pqh03_rev_5bit_mul3_add5",
        title="Zero-Ancilla 5-Bit In-Place Reversible Modular Arithmetic |(3*x + 5) mod 32>",
        n_data=5,
        n_anc=0,
        allowed_gates=("x", "cx", "ccx"),
        max_gates=18,
        max_t=None,
        max_cx=None,
        allow_global_phase=True,
        signature="circuit solve(q[5])",
        description=(
            "Synthesize the exact 32x32 in-place reversible 5-bit modular affine arithmetic unitary "
            "on `q[5]` with **ZERO ancillas**, where `x = 16*q[0] + 8*q[1] + 4*q[2] + 2*q[3] + q[4]` "
            "(big-endian):\n\n"
            "  `|x> -> |(3 * x + 5) mod 32>`\n\n"
            "for all 32 computational basis states `0 <= x <= 31` (for example: `|00000> -> |00101>` (0->5), "
            "`|00001> -> |01000>` (1->8), `|01001> -> |00000>` (9->0), `|11111> -> |00010>` (31->2)).\n\n"
            "**Note:** Neither `x -> 3*x mod 32` nor `x -> (x + 5) mod 32` is an even permutation on 32 states, "
            "so neither can be realized separately on `q[5]` with 0 ancillas using `{x, cx, ccx}` — only their "
            "joint composition `(3*x + 5) mod 32` is even and realizable! You must exploit in-place degree-3 "
            "carry factorization across all 5 bits without external ancillas.\n\n"
            "**Constraints:**\n"
            "- Allowed primitive gates ONLY: `{x, cx, ccx}` (0 ancillas).\n"
            "- Total expanded primitive gate count `<= 18`.\n"
            "- Verified across 100% of all 32 computational basis inputs."
        ),
        target_unitary=_build_u_pqh03(),
    ),
    SynthTask(
        id="pqh04_5q_phase_poly_coupled_ct",
        title="5-Qubit 4-Cubic Coupled Clifford+T Phase Polynomial over Z_8",
        n_data=5,
        n_anc=0,
        allowed_gates=("t", "tdg", "s", "sdg", "z", "cx"),
        max_gates=None,
        max_t=12,
        max_cx=26,
        allow_global_phase=True,
        signature="circuit solve(q[5])",
        description=(
            "Synthesize the exact 5-qubit (`32`-state) diagonal phase unitary (0 ancillas) mapping every "
            "computational basis state `|x0 x1 x2 x3 x4>` (where `x_i = q[i]`) to:\n\n"
            "  `|x0 x1 x2 x3 x4> -> exp(i * (pi/4) * P(x)) |x0 x1 x2 x3 x4>`\n\n"
            "where `P(x)` is the 4-cubic coupled polynomial over `Z_8`:\n\n"
            "  `P(x) = 4*x0*x1*x2 + 4*x1*x2*x3 + 4*x2*x3*x4 + 4*x0*x2*x4 + 2*x0*x4 + 2*x1*x4 + x0`\n\n"
            "(Naive separate synthesis of 4 cubic terms costs 28 T-gates; joint parity-basis cancellation "
            "over `Z_8` collapses the T-count dramatically while shared CNOT walks minimize CX-count!)\n\n"
            "**Constraints:**\n"
            "- Allowed primitive gates ONLY: `{t, tdg, s, sdg, z, cx}` (NO `h`, `ccx`, `ccz`, `cz`).\n"
            "- T-count (`t` + `tdg`) `<= 12` and CX-count (`cx`) `<= 26`.\n"
            "- Verified across all 32 computational basis states (up to global phase); all parity "
            "computations on `q[0..4]` must restore `|x0 x1 x2 x3 x4>`."
        ),
        target_unitary=_build_u_pqh04(),
    ),
    SynthTask(
        id="pqh05_5q_uncomputed_popcount3_oracle",
        title="Entanglement-Free 5-Qubit Exact Weight-3 Phase Oracle (2 Ancillas)",
        n_data=5,
        n_anc=2,
        allowed_gates=("x", "h", "z", "cx", "cz", "ccx"),
        max_gates=24,
        max_t=None,
        max_cx=None,
        allow_global_phase=True,
        signature="circuit solve(q[5], anc[2])",
        description=(
            "Synthesize the exact 5-qubit Hamming-weight-3 phase oracle on `q[5]` using **ONLY 2 clean ancillas** "
            "`anc[2]`, mapping every computational basis state `|x0 x1 x2 x3 x4>` to:\n\n"
            "  `|x0 x1 x2 x3 x4> -> (-1)^[x0 + x1 + x2 + x3 + x4 == 3] |x0 x1 x2 x3 x4>`\n\n"
            "flipping the phase on all 10 weight-3 bitstrings and leaving the other 22 bitstrings "
            "(weights 0, 1, 2, 4, 5) unchanged.\n\n"
            "**Constraints:**\n"
            "- Allowed primitive gates ONLY: `{x, h, z, cx, cz, ccx}`.\n"
            "- Total expanded primitive gate count `<= 24`.\n"
            "- **Strict ancilla cleanliness**: BOTH `anc[0]` and `anc[1]` start in `|0>` and MUST be cleanly "
            "uncomputed back to `|00>` across 100% of all 32 computational basis inputs (leakage `<= 1e-9`)."
        ),
        target_unitary=_build_u_pqh05(),
    ),
    SynthTask(
        id="pqh06_exact_2x2_reversible_multiplier",
        title="Zero-Ancilla 8-Qubit In-Place Reversible 2-Bit x 2-Bit Multiplier",
        n_data=8,
        n_anc=0,
        allowed_gates=("x", "cx", "ccx"),
        max_gates=22,
        max_t=None,
        max_cx=None,
        allow_global_phase=True,
        signature="circuit solve(q[8])",
        description=(
            "Synthesize the exact 8-qubit (`256`-state) in-place reversible 2-bit × 2-bit multiplier "
            "on `q[8]` with **ZERO external ancillas**, where:\n"
            "- `a = 2*q[0] + q[1]` (2-bit big-endian unsigned integer, `0..3`),\n"
            "- `b = 2*q[2] + q[3]` (2-bit big-endian unsigned integer, `0..3`),\n"
            "- `p = 8*q[4] + 4*q[5] + 2*q[6] + q[7]` (4-bit big-endian accumulator, **arbitrary input `0..15`**),\n\n"
            "mapping EVERY one of the 256 computational basis states to:\n\n"
            "  `|a, b, p> -> |a, b, p XOR (a * b)>`\n\n"
            "(Notice `p` starts in an ARBITRARY unknown 4-bit state — NOT `|0000>`! Because the high bit "
            "carry `a1 & a0 & b1 & b0` has algebraic degree 4 while your largest gate is 3-qubit `ccx`, you "
            "must cleanly borrow dirty qubits in-place and restore them for ALL 256 inputs.)\n\n"
            "**Constraints:**\n"
            "- Allowed primitive gates ONLY: `{x, cx, ccx}` (0 ancillas).\n"
            "- Total expanded primitive gate count `<= 22`.\n"
            "- Verified across 100% of all 256 computational basis inputs."
        ),
        target_unitary=_build_u_pqh06(),
    ),
]


# ---------------------------------------------------------------------------
# Reference Solutions for All 6 Hard Synthesis Tasks
# ---------------------------------------------------------------------------

REFERENCE_SOLUTIONS: dict[str, str] = {
    "pqh01_rev_sbox_deg3_9g": """\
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
    "pqh02_rev_sbox_coupled_12g": """\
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
    "pqh03_rev_5bit_mul3_add5": """\
circuit solve(q[5]) {
    // Exact 14-gate zero-ancilla 5-bit reversible modular arithmetic: |x> -> |(3*x + 5) mod 32>
    // Uses in-place reversible basis change on (q[2], q[3], q[4]) to place
    //   T = x4 ^ (x3 ^ x4) * (x2 ^ x4 ^ 1) = x3 ^ x4 ^ MAJ(x2, x3, x4)
    // directly onto q[4], updates y0 = x0 ^ x2 ^ (x1 & ~T) and y1 = x1 ^ T, then uncomputes.
    cx q[2], q[0];         // q0 = x0 ^ x2
    cx q[4], q[3];         // q3 = x3 ^ x4
    cx q[4], q[2];         // q2 = x2 ^ x4
    x q[2];                // q2 = x2 ^ x4 ^ 1
    ccx q[3], q[2], q[4];  // q4 = T
    x q[4];                // q4 = ~T
    ccx q[1], q[4], q[0];  // q0 = x0 ^ x2 ^ (x1 & ~T) = y0
    x q[4];                // q4 = T
    cx q[4], q[1];         // q1 = x1 ^ T = y1
    ccx q[3], q[2], q[4];  // restore q4 = x4
    cx q[4], q[2];         // q2 = x2 ^ 1
    cx q[3], q[2];         // q2 = x2 ^ x3 ^ x4 ^ 1 = y2
    cx q[4], q[3];         // q3 = x3 = y3
    x q[4];                // q4 = x4 ^ 1 = y4
}""",
    "pqh04_5q_phase_poly_coupled_ct": """\
circuit solve(q[5]) {
    // Exact 5-qubit parity-basis decomposition over Z_8 (9 T/Tdg, 19 CX):
    //   Singles: 4*x0 + 3*x1 + 4*x2 + 2*x3 + 4*x4
    //   Pairs:   -(x0^x1) - 2*(x0^x2) - 2*(x0^x4) - 2*(x1^x2) - (x1^x3)
    //            - (x1^x4) - 2*(x2^x3) - 2*(x2^x4) - (x3^x4)
    //   Triples: +(x0^x1^x2) + (x1^x2^x3) + (x2^x3^x4) + (x0^x2^x4)
    z q[0];
    s q[1];
    t q[1];
    z q[2];
    s q[3];
    z q[4];

    // Coupled x2-star + x0^x4 Steiner walk (11 CX covering 9 parities)
    cx q[0], q[4];
    sdg q[4];           // x0^x4 : -2
    cx q[4], q[2];
    t q[2];             // x0^x2^x4 : +1
    cx q[0], q[2];
    sdg q[2];           // x2^x4 : -2
    cx q[3], q[2];
    t q[2];             // x2^x3^x4 : +1
    cx q[0], q[4];      // restore q4 = x4
    cx q[4], q[2];
    sdg q[2];           // x2^x3 : -2
    cx q[1], q[2];
    t q[2];             // x1^x2^x3 : +1
    cx q[3], q[2];
    sdg q[2];           // x1^x2 : -2
    cx q[0], q[2];
    t q[2];             // x0^x1^x2 : +1
    cx q[1], q[2];
    sdg q[2];           // x0^x2 : -2
    cx q[0], q[2];      // restore q2 = x2

    // Remaining 4 pair parities: x0^x1, x1^x3, x1^x4, x3^x4
    cx q[0], q[1];
    tdg q[1];
    cx q[0], q[1];

    cx q[3], q[1];
    tdg q[1];
    cx q[3], q[1];

    cx q[1], q[4];
    tdg q[4];
    cx q[1], q[4];

    cx q[3], q[4];
    tdg q[4];
    cx q[3], q[4];
}""",
    "pqh05_5q_uncomputed_popcount3_oracle": """\
gate popcount5_mod4(a, b, c, d, e, lo, hi) {
    cx a, lo;
    ccx b, lo, hi;
    cx b, lo;
    ccx c, lo, hi;
    cx c, lo;
    ccx d, lo, hi;
    cx d, lo;
    ccx e, lo, hi;
    cx e, lo;
}

circuit solve(q[5], anc[2]) {
    // For 5 bits, popcount(x) in {0..5}, so popcount(x) == 3 iff popcount(x) mod 4 == 3
    // (since 3 + 4 = 7 > 5), i.e. anc[0] == 1 and anc[1] == 1!
    popcount5_mod4(q[0], q[1], q[2], q[3], q[4], anc[0], anc[1]);
    cz anc[0], anc[1];
    inv popcount5_mod4(q[0], q[1], q[2], q[3], q[4], anc[0], anc[1]);
}""",
    "pqh06_exact_2x2_reversible_multiplier": """\
circuit solve(q[8]) {
    // q[0..1] = (a1, a0), q[2..3] = (b1, b0), q[4..7] = (p3, p2, p1, p0)
    // Product bits:
    //   prod0 = a0 & b0
    //   prod1 = (a1 & b0) ^ (a0 & b1)
    //   prod2 = (a1 & b1) ^ Z,   prod3 = Z,   where Z = (a0 & b0) & (a1 & b1)
    // Borrow dirty qubits q[7]=p0 and q[6]=p1 via Barenco 2-dirty-ancilla C^4X
    // conjugated by cx q[4], q[5] to XOR Z into BOTH p3 and p2 simultaneously (14 gates total!):
    cx q[4], q[5];
    ccx q[7], q[6], q[4];
    ccx q[1], q[3], q[7];
    ccx q[7], q[6], q[4];
    ccx q[0], q[2], q[6];
    ccx q[7], q[6], q[4];
    ccx q[1], q[3], q[7];
    ccx q[7], q[6], q[4];
    ccx q[0], q[2], q[6];
    cx q[4], q[5];

    // Remaining degree-2 terms into p2, p1, p0:
    ccx q[0], q[2], q[5];
    ccx q[0], q[3], q[6];
    ccx q[1], q[2], q[6];
    ccx q[1], q[3], q[7];
}""",
}


# ---------------------------------------------------------------------------
# 6 Escalated Complex-Interference Tracing Tasks (`pqht01`..`pqht06`)
# (3 five-qubit 32-state + 3 six-qubit 64-state, 26–30 expanded gates,
#  100% connected, 100% gate-sensitive on the 4-element integer 64*P vector!)
# ---------------------------------------------------------------------------

TRACE_TASKS: list[TraceTask] = [
    TraceTask(
        id="pqht01_5q_t_interferometer_toffoli",
        title="5-Qubit Controlled pi/4 Interferometer + Triple-Toffoli Interference (26 Gates)",
        n_qubits=5,
        targets=("00000", "00011", "00110", "10111"),
        description=(
            "Starting from `|00000>`, trace this 26-gate 5-qubit (`32`-state) circuit combining a "
            "controlled `t`/`tdg` pi/4 Mach-Zehnder interferometer (`h`/`cz`/`h`/`tdg`) with three "
            "interleaved `ccx` gates, `cz` entanglement, `x` bit-flips, `sdg` phases, and final `H^{⊗5}` "
            "interference. Compute the exact integer list `[round(64 * P(b0)), ..., round(64 * P(b3))]` "
            "for the 4 big-endian target bitstrings `['00000', '00011', '00110', '10111']`."
        ),
        code="""\
circuit solve(q[5]) {
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    t q[1];
    cx q[0], q[1];
    tdg q[1];
    h q[1];
    cz q[1], q[3];
    h q[1];
    tdg q[0];
    ccx q[0], q[2], q[3];
    cz q[4], q[3];
    ccx q[4], q[1], q[2];
    x q[3];
    sdg q[1];
    cz q[2], q[1];
    ccx q[1], q[3], q[4];
    sdg q[4];
    sdg q[1];
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
}""",
        expected_output=[2, 4, 5, 1],
        mechanisms=("5q_t_tdg_interferometer", "triple_toffoli_cascade", "cz_sdg_coupling", "5q_walsh_hadamard"),
        traps=(
            "All 26 gates actively shift the 4-element answer `[2, 4, 5, 1]`. Three non-commuting Toffolis "
            "interleaved with `cz`, `x q[3]`, and `sdg` route the controlled pi/4 phases across all 32 states."
        ),
    ),
    TraceTask(
        id="pqht02_5q_clifford_t_cubic_cascade",
        title="5-Qubit Clifford+T Cubic Phase Polynomial + Dual-Toffoli Cascade (27 Gates)",
        n_qubits=5,
        targets=("00111", "01011", "01100", "10010"),
        description=(
            "Starting from `|00000>`, trace this 27-gate 5-qubit (`32`-state) Clifford+T circuit combining "
            "a 3-qubit parity-basis degree-3 phase polynomial (`t`, `tdg`, `s`, `sdg`, `cx`) with coupled "
            "`cz`, `cx`, `x`, dual `ccx` branching into `q[3..4]`, and final `H^{⊗5}` interference. "
            "Compute the exact integer list `[round(64 * P(b0)), ..., round(64 * P(b3))]` for the 4 "
            "big-endian target bitstrings `['00111', '01011', '01100', '10010']`."
        ),
        code="""\
circuit solve(q[5]) {
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    s q[0];
    t q[1];
    s q[2];
    cx q[0], q[2];
    tdg q[2];
    cx q[1], q[2];
    t q[2];
    cx q[0], q[2];
    sdg q[2];
    cx q[1], q[2];
    s q[4];
    cz q[3], q[0];
    sdg q[2];
    x q[4];
    cx q[3], q[0];
    ccx q[3], q[2], q[4];
    ccx q[0], q[4], q[1];
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
}""",
        expected_output=[2, 1, 4, 5],
        mechanisms=("5q_clifford_t_parity_poly", "x_shifted_toffoli_chain", "cz_cx_coupling", "5q_walsh_hadamard"),
        traps=(
            "All 27 gates alter `[2, 1, 4, 5]`; `x q[4]` flips `q[4]` AFTER `s q[4]` and BEFORE the two "
            "chained Toffolis `ccx q[3], q[2], q[4]` and `ccx q[0], q[4], q[1]`."
        ),
    ),
    TraceTask(
        id="pqht03_5q_macro_uncompute_interference",
        title="5-Qubit Gate Macro & Uncompute Non-Commuting Phase Interference (26 Gates)",
        n_qubits=5,
        targets=("00110", "01001", "10110", "11001"),
        description=(
            "Starting from `|00000>`, trace this 5-qubit (`32`-state, 26 expanded gates) PotetoQ program "
            "featuring a reusable `gate` macro (`parity_toff`) conjugated by an `uncompute { ... }` "
            "Hermitian-adjoint block around non-commuting mid-circuit `cz`/`sdg`/`cx` gates, followed by "
            "coupled `cx`/`ccx`/`cz` routing and `H^{⊗5}`. Compute the exact integer list "
            "`[round(64 * P(b0)), ..., round(64 * P(b3))]` for the 4 big-endian target bitstrings "
            "`['00110', '01001', '10110', '11001']`."
        ),
        code="""\
gate parity_toff(a, b, c) {
    cx a, b;
    s b;
    ccx a, b, c;
}

circuit solve(q[5]) {
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    s q[2];
    sdg q[4];
    parity_toff(q[0], q[2], q[4]);
    cz q[1], q[4];
    sdg q[4];
    cx q[3], q[2];
    uncompute {
        parity_toff(q[0], q[2], q[4]);
    }
    cx q[4], q[0];
    sdg q[4];
    ccx q[1], q[4], q[2];
    cz q[4], q[3];
    ccx q[3], q[4], q[2];
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
}""",
        expected_output=[10, 5, 4, 1],
        mechanisms=("5q_gate_macro", "uncompute_adjoint_noncommuting", "phase_kickback", "dual_post_toffoli"),
        traps=(
            "`cx q[3], q[2]` inside the conjugated region prevents `uncompute { parity_toff }` from "
            "trivially cancelling `s q[2]` or `ccx q[0], q[2], q[4]`, leaving all 26 expanded gates active."
        ),
    ),
    TraceTask(
        id="pqht04_6q_t_interferometer_router",
        title="6-Qubit Controlled pi/4 Interferometer + Triple-Toffoli Router (29 Gates)",
        n_qubits=6,
        targets=("000100", "010101", "100001", "100110"),
        description=(
            "Starting from `|000000>`, trace this 29-gate 6-qubit (`64`-state) circuit combining a "
            "controlled `t`/`tdg` pi/4 interferometer (`h`/`cz`/`h`/`tdg`) with three coupled `ccx` "
            "gates, four `cz` couplings, `cx`, `s`/`sdg` phases, and final `H^{⊗6}` interference. "
            "Compute the exact integer list `[round(64 * P(b0)), ..., round(64 * P(b3))]` for the 4 "
            "big-endian target bitstrings `['000100', '010101', '100001', '100110']`."
        ),
        code="""\
circuit solve(q[6]) {
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    h q[5];
    t q[1];
    cx q[0], q[1];
    tdg q[1];
    h q[1];
    cz q[1], q[2];
    h q[1];
    tdg q[0];
    sdg q[5];
    cz q[4], q[0];
    cx q[5], q[0];
    ccx q[3], q[1], q[0];
    ccx q[1], q[4], q[5];
    ccx q[2], q[3], q[4];
    cz q[2], q[3];
    s q[1];
    cz q[1], q[3];
    cz q[4], q[5];
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    h q[5];
}""",
        expected_output=[4, 2, 5, 1],
        mechanisms=("6q_t_tdg_interferometer", "triple_toffoli_router", "multi_cz_phase_web", "6q_walsh_hadamard"),
        traps=(
            "64 complex amplitudes with 43/64 non-zero final states and 29/29 gate sensitivity: "
            "the 3 chained Toffolis mix the pi/4 interferometer on `q[0..2]` with `q[3..5]` before 3 final `cz` layers."
        ),
    ),
    TraceTask(
        id="pqht05_6q_clifford_t_entangled_cascade",
        title="6-Qubit Clifford+T Cubic Phase Polynomial + 6-Wire Entangling Cascade (30 Gates)",
        n_qubits=6,
        targets=("010001", "011110", "100100", "101000"),
        description=(
            "Starting from `|000000>`, trace this 30-gate 6-qubit (`64`-state) Clifford+T cascade "
            "combining a parity-basis degree-3 `t`/`tdg`/`s`/`sdg`/`cx` phase polynomial on `q[0..2]` "
            "with interleaved `cx`, `cz`, `ccx`, and `s` coupling across all 6 qubits `q[0..5]`, "
            "followed by `H^{⊗6}`. Compute the exact integer list `[round(64 * P(b0)), ..., round(64 * P(b3))]` "
            "for the 4 big-endian target bitstrings `['010001', '011110', '100100', '101000']`."
        ),
        code="""\
circuit solve(q[6]) {
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    h q[5];
    s q[0];
    t q[1];
    s q[2];
    cx q[0], q[2];
    tdg q[2];
    cx q[1], q[2];
    t q[2];
    cx q[0], q[2];
    sdg q[2];
    cx q[1], q[2];
    cx q[4], q[0];
    cz q[0], q[5];
    cx q[5], q[1];
    ccx q[0], q[4], q[2];
    cz q[3], q[0];
    s q[2];
    cx q[1], q[4];
    cz q[4], q[0];
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    h q[5];
}""",
        expected_output=[2, 1, 5, 4],
        mechanisms=("6q_clifford_t_parity_poly", "6q_cx_cz_toffoli_web", "6q_walsh_hadamard"),
        traps=(
            "All 30 gates (including every `t`/`tdg`/`s`/`sdg`) shift `[2, 1, 5, 4]`. "
            "Notice `cx q[4], q[0]` and `cx q[5], q[1]` shear the 3-qubit cubic phase table into `q[4], q[5]` "
            "BEFORE `ccx q[0], q[4], q[2]` and `s q[2]`!"
        ),
    ),
    TraceTask(
        id="pqht06_6q_within_apply_interference",
        title="6-Qubit Gate Macro & `within/apply` Conjugation Interference (29 Gates)",
        n_qubits=6,
        targets=("000110", "001001", "011111", "110110"),
        description=(
            "Starting from `|000000>`, trace this 6-qubit (`64`-state, 29 expanded gates) PotetoQ "
            "program featuring a reusable `gate` macro (`parity_toff`) inside a `within { ... } apply { ... }` "
            "conjugation block (recall `within { A } apply { B }` expands to `A; B; uncompute { A }`), "
            "followed by dual `ccx`, `cz`, `s`/`sdg`, and `H^{⊗6}` interference. Compute the exact "
            "integer list `[round(64 * P(b0)), ..., round(64 * P(b3))]` for the 4 big-endian target "
            "bitstrings `['000110', '001001', '011111', '110110']`."
        ),
        code="""\
gate parity_toff(a, b, c) {
    cx a, b;
    s b;
    ccx a, b, c;
}

circuit solve(q[6]) {
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    h q[5];
    s q[1];
    sdg q[5];
    within {
        parity_toff(q[0], q[1], q[5]);
    } apply {
        cz q[2], q[5];
        sdg q[5];
        cx q[4], q[1];
        cz q[3], q[4];
    }
    cz q[5], q[4];
    ccx q[5], q[1], q[3];
    sdg q[1];
    s q[2];
    ccx q[2], q[4], q[1];
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    h q[4];
    h q[5];
}""",
        expected_output=[2, 4, 0, 1],
        mechanisms=("6q_gate_macro", "within_apply_conjugation", "destructive_zero_target", "dual_post_toffoli"),
        traps=(
            "All 29 expanded gates alter `[2, 4, 0, 1]`, including exact destructive cancellation on `|011111>` "
            "(probability 0) alongside 44/64 non-zero states across the 64-amplitude register."
        ),
    ),
]


# ---------------------------------------------------------------------------
# 64th-Precision Target Probability Simulator Helper
# ---------------------------------------------------------------------------


def simulate_target_probs_64ths(
    source: str,
    targets: Sequence[str],
    *,
    circuit_name: str = "solve",
    tol: float = 1e-9,
    check_all_states: bool = True,
) -> list[int]:
    """Simulate a PotetoQ circuit from `|0...0>`, verify exact integer `64 * P(b)`,
    and return `[round(64 * P(b)) for b in targets]`.
    """
    cc = pq.compile_circuit(source, circuit_name=circuit_name)
    probs = pq.simulate_probs(source, circuit_name=circuit_name)
    scaled = 64.0 * probs
    rounded = np.rint(scaled).astype(int)

    if check_all_states:
        max_dev = float(np.max(np.abs(scaled - rounded)))
        if max_dev > tol:
            bad_idx = int(np.argmax(np.abs(scaled - rounded)))
            raise pq.PotetoQError(
                f"Probability 64 * P({bad_idx}) = {scaled[bad_idx]:.12f} is not an exact integer "
                f"(deviation {max_dev:.3e} > tol={tol:.1e})"
            )
        if int(np.sum(rounded)) != 64:
            raise pq.PotetoQError(
                f"Rounded 64*P(k) values sum to {int(np.sum(rounded))}, expected 64"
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
                f"Target 64 * P({bits}) = {scaled[idx]:.12f} is not an exact integer "
                f"(deviation {dev:.3e} > tol={tol:.1e})"
            )
        out.append(int(rounded[idx]))
    return out


# ---------------------------------------------------------------------------
# Lookup, Prompt Builders, Evaluators & Self-Verification
# ---------------------------------------------------------------------------


def get_synth_task(task_id: str) -> SynthTask:
    """Return a PotetoQ-Hard SynthTask by its unique ID."""
    for task in SYNTH_TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown PotetoQ-Hard synthesis task id: {task_id!r}")


def get_trace_task(task_id: str) -> TraceTask:
    """Return a PotetoQ-Hard TraceTask by its unique ID."""
    for task in TRACE_TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown PotetoQ-Hard trace task id: {task_id!r}")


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
        f"`q[{task.n_qubits - 1}]`). Every `64 * P(b)` is an **EXACT integer**.\n"
        "Output ONLY the exact JSON list of 4 integers "
        "`[round(64 * P(b0)), round(64 * P(b1)), round(64 * P(b2)), round(64 * P(b3))]` "
        "inside a ```json fenced block."
    )


def evaluate_synth(
    task_id: str,
    source: str,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Evaluate a candidate PotetoQ source string against a synthesis task across all `2^n` inputs."""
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
    """Evaluate a parsed JSON prediction against a PotetoQ-Hard tracing task."""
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
    """Verify all 6 hard synthesis reference solutions (100% of 2^n basis states) and all 6 hard trace tasks."""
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
        actual = simulate_target_probs_64ths(
            task.code,
            task.targets,
            circuit_name="solve",
            tol=tol,
            check_all_states=True,
        )
        matched = (
            actual == task.expected_output
            and len(actual) == 4
            and sum(v > 0 for v in actual) >= 3
            and 22 <= cc.gate_count <= 32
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
    "SynthTask",
    "TraceTask",
    "SYNTH_TASKS",
    "TRACE_TASKS",
    "REFERENCE_SOLUTIONS",
    "simulate_target_probs_64ths",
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
    print(f"PotetoQ-Hard verify_all(): all_passed={all_ok} ({dt:.3f}s)")
    for tid, r in rep.items():
        if r["kind"] == "synthesis":
            print(
                f"  [SYNTH] {tid:40s} passed={r['passed']} "
                f"states={r['num_passed']:3d}/{r['num_total']:3d} "
                f"gates={r['gate_count']} T={r['t_count']} CX={r['cx_count']} "
                f"err={r['max_error']:.2e} leak={r['max_ancilla_leakage']:.2e}"
            )
        else:
            print(
                f"  [TRACE] {tid:40s} passed={r['passed']} "
                f"n={r['n_qubits']} gates={r['gate_count']} "
                f"targets={r['targets']} expected={r['expected']}"
            )
    sys.exit(0 if all_ok else 1)
