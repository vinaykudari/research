"""Study 03 Real Language #6 (`PotetoQ`): Entanglement-Safe Quantum Programming
Language Benchmark Suite (Silq / Q# / Clifford+T reversible uncomputation paradigm).

Exports:
  - `POTETOQ_SPEC`        : Concise 1-page language specification with exact gate matrices,
                            big-endian qubit ordering, `uncompute { ... }` / `inv` semantics,
                            strict ancilla-cleanliness rules, and 2 tiny worked examples
                            (Bell pair & 2-qubit ancilla-uncomputed phase flip).
  - `SYNTH_TASKS`         : 6 non-textbook quantum unitary synthesis tasks (`pq01`..`pq06`),
                            verified across 100% of all `2^n` computational basis inputs
                            with zero finite-test shortcuts.
  - `TRACE_TASKS`         : 6 complex-interference quantum tracing tasks (`pqt01`..`pqt06`,
                            2 three-qubit + 4 four-qubit circuits, 16–22 primitive gates,
                            exact integer `16 * P(k)` vectors summing to 16, zero dead gates,
                            100% phase-sensitive).
  - `REFERENCE_SOLUTIONS` : 100% verified PotetoQ reference solutions for `pq01`..`pq06`.
  - `get_synth_task`, `get_trace_task`, `build_synth_prompt`, `build_trace_prompt`,
    `evaluate_synth`, `verify_all`.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from languages import potetoq as pq

LANGUAGE_NAME = "PotetoQ"


# ---------------------------------------------------------------------------
# 1-Page PotetoQ Language Specification
# ---------------------------------------------------------------------------

POTETOQ_SPEC: str = r"""# PotetoQ Language Specification (v1.0)

PotetoQ is an **entanglement-safe quantum circuit programming language** inspired by **Silq**,
**Q#**, and **Clifford+T reversible synthesis**. Every circuit is statically checked for gate
legality, no-cloning wire safety, recursion freedom, and gate budgets, then verified by an exact
$2^{n+m}$ complex unitary simulator across **100% of computational basis states**.

## 1. Syntax, Registers & Big-Endian Ordering
- Comments: `// ...` to end of line (or `/* ... */`).
- **Entry circuit**: `circuit solve(q[n]) { ... }` (0 ancillas) or `circuit solve(q[n], anc[m]) { ... }`.
- **Big-endian qubit ordering**: Basis states are indexed as
  `|q[0] q[1] ... q[n-1] anc[0] ... anc[m-1]>`, where `q[0]` is the **most significant bit**
  (weight $2^{n+m-1}$) and the last declared qubit is the **least significant bit** (weight $2^0$).
  For `q[3]` (0 ancillas), index `k` ($0 \le k \le 7$) corresponds to
  `|000>, |001>, |010>, |011>, |100>, |101>, |110>, |111>` in binary order.
- **Reusable `gate` macros** (non-recursive; static cycle check; formal qubit parameters):
  ```potetoq
  gate my_block(a, b, c) {
      cx a, b;
      ccx a, b, c;
  }
  ```
  Call macros as `my_block(q[0], q[1], anc[0]);` or `my_block q[0], q[1], anc[0];`.
- **Hermitian adjoint sugar**:
  - `inv <gate_name>(args...);` (or `inv <gate_name> args...;`): applies the exact adjoint $U^\dagger$.
  - `uncompute { stmts }`: applies the exact Hermitian adjoint $U^\dagger$ of `stmts` in **reverse
    statement order** with each primitive gate replaced by its adjoint.
  - `within { A } apply { B }`: sugar for `A; B; uncompute { A }`.
  - All `gate` macros, `inv`, and `uncompute` blocks are fully expanded into primitive gates before
    checking `allowed_gates` and gate/T/CX budgets!

## 2. Exact Primitive Gate Set (Standard Nielsen & Chuang)
- **Single-qubit** (acting on basis $|0\rangle, |1\rangle$):
  - `x`: $\begin{pmatrix}0&1\\1&0\end{pmatrix}$ (bit-flip), `y`: $\begin{pmatrix}0&-i\\i&0\end{pmatrix}$, `z`: $\begin{pmatrix}1&0\\0&-1\end{pmatrix}$ (phase-flip)
  - `h`: $\frac{1}{\sqrt{2}}\begin{pmatrix}1&1\\1&-1\end{pmatrix}$ (Hadamard)
  - `s`: $\text{diag}(1, i)$, `sdg`: $\text{diag}(1, -i)$ (adjoint of `s`)
  - `t`: $\text{diag}(1, e^{i\pi/4})$, `tdg`: $\text{diag}(1, e^{-i\pi/4})$ (adjoint of `t`); note $e^{\pm i\pi/4} = \frac{1 \pm i}{\sqrt{2}}$
- **Two-qubit**:
  - `cx ctrl, tgt`: $|c, t\rangle \mapsto |c, t \oplus c\rangle$ (CNOT)
  - `cz a, b`: $|a, b\rangle \mapsto (-1)^{ab}|a, b\rangle$
  - `swap a, b`: $|a, b\rangle \mapsto |b, a\rangle$
  - `cs ctrl, tgt`: $|a, b\rangle \mapsto i^{ab}|a, b\rangle$, `csdg ctrl, tgt`: $|a, b\rangle \mapsto (-i)^{ab}|a, b\rangle$
- **Three-qubit**:
  - `ccx c1, c2, tgt`: $|c_1, c_2, t\rangle \mapsto |c_1, c_2, t \oplus (c_1 \land c_2)\rangle$ (Toffoli)
  - `ccz a, b, c`: $|a, b, c\rangle \mapsto (-1)^{abc}|a, b, c\rangle$
- **Adjoints**: `s <-> sdg`, `t <-> tdg`, `cs <-> csdg`; all other primitive gates are Hermitian ($U^\dagger = U$).
- **Budgets**: `gate_count` = total expanded primitives; `t_count` = expanded `t` + `tdg`; `cx_count` = expanded `cx`.

## 3. Static Safety & Strict Ancilla Cleanliness
- **No-cloning**: Every qubit wire passed to a single gate or macro call must be distinct (`cx q[0], q[0];` raises `PotetoQGateError`).
- **Allowed gates**: Every task specifies its exact `allowed_gates` subset; disallowed gates fail statically after expansion.
- **Strict Ancilla Cleanliness (`AncillaEntanglementError`)**: Every ancilla starts in $|0\rangle$. For **EVERY** computational basis input $|x\rangle \otimes |0\rangle^{\otimes m}$ ($0 \le x < 2^n$), the final probability mass outside `anc == |0...0>` must be $\le 10^{-9}$. Leaving any ancilla dirty or entangled on even a single basis input fails immediately!

## 4. Worked Mini-Examples
```potetoq
// Example 1: Bell pair preparation from |00> -> (|00> + |11>)/sqrt(2)
// Measurement probabilities: P(00)=1/2, P(01)=0, P(10)=0, P(11)=1/2 -> 16*P = [8, 0, 0, 8]
circuit solve(q[2]) {
    h q[0];
    cx q[0], q[1];
}

// Example 2: 2-qubit phase flip |q0 q1> -> (-1)^(q0 & q1) |q0 q1> using 1 clean ancilla
circuit solve(q[2], anc[1]) {
    ccx q[0], q[1], anc[0];     // anc[0] = q[0] & q[1]
    z anc[0];                   // apply phase (-1)^(q[0] & q[1])
    uncompute {
        ccx q[0], q[1], anc[0]; // cleanly restores anc[0] back to |0> for all 4 inputs!
    }
}
```
"""

LANGUAGE_SPEC = POTETOQ_SPEC


# ---------------------------------------------------------------------------
# Target Unitary Builders for Synthesis Tasks (`pq01`..`pq06`)
# ---------------------------------------------------------------------------


def _build_u_pq01() -> np.ndarray:
    """3-qubit diagonal phase polynomial: exp(i*pi/4 * (4*x0*x1*x2 + 2*x0*x2 - 2*x1*x2 + x0))."""
    u = np.zeros((8, 8), dtype=np.complex128)
    for x in range(8):
        x0, x1, x2 = (x >> 2) & 1, (x >> 1) & 1, x & 1
        deg = (4 * x0 * x1 * x2 + 2 * x0 * x2 - 2 * x1 * x2 + x0) % 8
        u[x, x] = np.exp(1.0j * math.pi * deg / 4.0)
    return u


def _build_u_pq02() -> np.ndarray:
    """3-qubit majority phase oracle: (-1)^[x0 + x1 + x2 >= 2]."""
    u = np.zeros((8, 8), dtype=np.complex128)
    for x in range(8):
        x0, x1, x2 = (x >> 2) & 1, (x >> 1) & 1, x & 1
        u[x, x] = -1.0 if (x0 + x1 + x2 >= 2) else 1.0
    return u


def _build_u_pq03() -> np.ndarray:
    """4-qubit in-place 2-bit modular adder: |a, b> -> |a, (a + b) mod 4>."""
    u = np.zeros((16, 16), dtype=np.complex128)
    for x in range(16):
        a = (x >> 2) & 3
        b = x & 3
        y = (a << 2) | ((a + b) & 3)
        u[y, x] = 1.0
    return u


def _build_u_pq04() -> np.ndarray:
    """4-qubit exact weight-2 phase oracle: (-1)^[x0 + x1 + x2 + x3 == 2]."""
    u = np.zeros((16, 16), dtype=np.complex128)
    for x in range(16):
        u[x, x] = -1.0 if bin(x).count("1") == 2 else 1.0
    return u


def _build_u_pq05() -> np.ndarray:
    """4-qubit full 16x16 Grover iterate G = D * O_M for cyclic pairs {0011, 0110, 1100, 1001}."""
    marked = {0b0011, 0b0110, 0b1100, 0b1001}
    o_m = np.diag([-1.0 if x in marked else 1.0 for x in range(16)]).astype(np.complex128)
    s_vec = np.ones((16, 1), dtype=np.complex128) / 4.0
    diffuser = 2.0 * (s_vec @ s_vec.conj().T) - np.eye(16, dtype=np.complex128)
    return diffuser @ o_m


def _build_u_pq06() -> np.ndarray:
    """4-qubit diagonal phase polynomial: exp(i*pi/4 * (4*x0*x1*x2 + 4*x1*x2*x3 + 2*x0*x3))."""
    u = np.zeros((16, 16), dtype=np.complex128)
    for x in range(16):
        x0, x1, x2, x3 = (x >> 3) & 1, (x >> 2) & 1, (x >> 1) & 1, x & 1
        deg = (4 * x0 * x1 * x2 + 4 * x1 * x2 * x3 + 2 * x0 * x3) % 8
        u[x, x] = np.exp(1.0j * math.pi * deg / 4.0)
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
    description: str
    code: str
    expected_output: list[int]
    mechanisms: tuple[str, ...]
    traps: str


# ---------------------------------------------------------------------------
# 6 Non-Textbook Quantum Unitary Synthesis Tasks (`pq01`..`pq06`)
# ---------------------------------------------------------------------------

SYNTH_TASKS: list[SynthTask] = [
    SynthTask(
        id="pq01_phase_poly_3q_clifford_t",
        title="3-Qubit Clifford+T Phase Polynomial over Z_8",
        n_data=3,
        n_anc=0,
        allowed_gates=("t", "tdg", "s", "sdg", "z", "cx"),
        max_gates=None,
        max_t=7,
        max_cx=8,
        allow_global_phase=True,
        signature="circuit solve(q[3])",
        description=(
            "Synthesize the exact 3-qubit diagonal phase unitary (0 ancillas) mapping every "
            "computational basis state `|x0 x1 x2>` (where `x0 = q[0]`, `x1 = q[1]`, `x2 = q[2]`) to:\n\n"
            "  `|x0 x1 x2> -> exp(i * (pi/4) * (4*x0*x1*x2 + 2*x0*x2 - 2*x1*x2 + x0)) |x0 x1 x2>`\n\n"
            "**Constraints:**\n"
            "- Allowed primitive gates ONLY: `{t, tdg, s, sdg, z, cx}` (NO `h`, `ccx`, `ccz`, `cz`).\n"
            "- T-count (`t` + `tdg`) <= 7 and CX-count (`cx`) <= 8.\n"
            "- Verified across all 8 computational basis states (up to global phase); all parity "
            "computations on `q[0..2]` must be restored to the original basis state `|x0 x1 x2>`."
        ),
        target_unitary=_build_u_pq01(),
    ),
    SynthTask(
        id="pq02_uncomputed_majority3_oracle",
        title="Entanglement-Free 3-Qubit Majority Phase Oracle",
        n_data=3,
        n_anc=1,
        allowed_gates=("x", "h", "z", "cx", "ccx"),
        max_gates=14,
        max_t=None,
        max_cx=None,
        allow_global_phase=True,
        signature="circuit solve(q[3], anc[1])",
        description=(
            "Synthesize the exact 3-qubit majority phase oracle on `q[3]` using 1 clean ancilla `anc[1]`, "
            "mapping every computational basis state `|x0 x1 x2>` to:\n\n"
            "  `|x0 x1 x2> -> (-1)^[x0 + x1 + x2 >= 2] |x0 x1 x2>`\n\n"
            "i.e. flipping the phase of `|011>, |101>, |110>, |111>` and leaving `|000>, |001>, |010>, |100>` unchanged.\n\n"
            "**Constraints:**\n"
            "- Allowed primitive gates ONLY: `{x, h, z, cx, ccx}`.\n"
            "- Total expanded primitive gate count <= 14.\n"
            "- **Strict ancilla cleanliness**: `anc[0]` starts in `|0>` and MUST be cleanly uncomputed back "
            "to `|0>` for 100% of all 8 input basis states (zero entanglement / leakage <= 1e-9)."
        ),
        target_unitary=_build_u_pq02(),
    ),
    SynthTask(
        id="pq03_inplace_2bit_modular_adder",
        title="In-Place Zero-Ancilla 2-Bit Reversible Modular Adder",
        n_data=4,
        n_anc=0,
        allowed_gates=("x", "cx", "ccx"),
        max_gates=6,
        max_t=None,
        max_cx=None,
        allow_global_phase=True,
        signature="circuit solve(q[4])",
        description=(
            "Synthesize the exact 4-qubit in-place reversible 2-bit modular adder (0 ancillas), where "
            "`q[0..1]` encodes 2-bit big-endian integer `a = 2*q[0] + q[1]` and `q[2..3]` encodes "
            "2-bit big-endian integer `b = 2*q[2] + q[3]`:\n\n"
            "  `|a, b> -> |a, (a + b) mod 4>`\n\n"
            "for all 16 computational basis states (for example: `|01 01> -> |01 10>`, `|11 11> -> |11 10>`, "
            "`|10 11> -> |10 01>`, `|11 01> -> |11 00>`).\n\n"
            "**Constraints:**\n"
            "- Allowed primitive gates ONLY: `{x, cx, ccx}`.\n"
            "- Total expanded primitive gate count <= 6.\n"
            "- Zero ancillas: be careful not to overwrite the low bit `q[3]` before propagating its carry!"
        ),
        target_unitary=_build_u_pq03(),
    ),
    SynthTask(
        id="pq04_uncomputed_popcount2_4q_oracle",
        title="Entanglement-Free 4-Qubit Exact Weight-2 Phase Oracle",
        n_data=4,
        n_anc=2,
        allowed_gates=("x", "h", "z", "cx", "cz", "ccx"),
        max_gates=40,
        max_t=None,
        max_cx=None,
        allow_global_phase=True,
        signature="circuit solve(q[4], anc[2])",
        description=(
            "Synthesize the exact 4-qubit Hamming-weight-2 phase oracle on `q[4]` using 2 clean ancillas "
            "`anc[2]`, mapping every computational basis state `|x0 x1 x2 x3>` to:\n\n"
            "  `|x0 x1 x2 x3> -> (-1)^[x0 + x1 + x2 + x3 == 2] |x0 x1 x2 x3>`\n\n"
            "flipping the phase on all 6 weight-2 bitstrings (`0011, 0101, 0110, 1001, 1010, 1100`) "
            "and leaving the other 10 bitstrings unchanged.\n\n"
            "**Constraints:**\n"
            "- Allowed primitive gates ONLY: `{x, h, z, cx, cz, ccx}`.\n"
            "- Total expanded primitive gate count <= 40.\n"
            "- **Strict ancilla cleanliness**: BOTH `anc[0]` and `anc[1]` MUST be cleanly uncomputed back "
            "to `|00>` across all 16 computational basis inputs."
        ),
        target_unitary=_build_u_pq04(),
    ),
    SynthTask(
        id="pq05_perfect_grover_cyclic_pairs",
        title="Full 16x16 Grover Iterate Unitary for Cyclic Adjacent Pairs",
        n_data=4,
        n_anc=2,
        allowed_gates=("x", "h", "z", "cx", "cz", "ccx"),
        max_gates=45,
        max_t=None,
        max_cx=None,
        allow_global_phase=True,
        signature="circuit solve(q[4], anc[2])",
        description=(
            "Synthesize the exact **full 16x16 1-step Grover operator unitary** `G = D * O_M` on `q[4]` "
            "(using 2 clean ancillas `anc[2]`), where:\n\n"
            "  1. `O_M` is the 4-qubit phase oracle flipping the sign of the 4 cyclic adjacent-pair "
            "bitstrings `M = {|0011>, |0110>, |1100>, |1001>}` (and leaving the other 12 basis states unchanged), and\n"
            "  2. `D = 2|s><s| - I` is the 4-qubit Grover diffusion operator about the uniform superposition "
            "`|s> = H^{⊗4} |0000>`.\n\n"
            "(Sanity check: since |M|/N = 4/16 = 1/4, applying `G` once to `|s>` concentrates 100% of "
            "probability mass uniformly on `M`, with exact probability 0.25 on each marked state!)\n\n"
            "**Important:** Your circuit `solve(q[4], anc[2])` must realize the **full 16x16 unitary** "
            "`G = D * O_M` (apply `O_M` first, then `D`, up to global phase) across ALL 16 computational "
            "basis inputs — do NOT prepend an initial `H^{⊗4}` state-preparation layer before `O_M`.\n\n"
            "**Constraints:**\n"
            "- Allowed primitive gates ONLY: `{x, h, z, cx, cz, ccx}`.\n"
            "- Total expanded primitive gate count <= 45.\n"
            "- **Strict ancilla cleanliness**: BOTH `anc[0]` and `anc[1]` MUST return cleanly to `|00>` "
            "across all 16 computational basis inputs."
        ),
        target_unitary=_build_u_pq05(),
    ),
    SynthTask(
        id="pq06_phase_poly_4q_clifford_t",
        title="4-Qubit Joint Clifford+T Phase Polynomial over Z_8",
        n_data=4,
        n_anc=0,
        allowed_gates=("t", "tdg", "s", "sdg", "z", "cx"),
        max_gates=None,
        max_t=14,
        max_cx=16,
        allow_global_phase=True,
        signature="circuit solve(q[4])",
        description=(
            "Synthesize the exact 4-qubit diagonal phase unitary (0 ancillas) mapping every "
            "computational basis state `|x0 x1 x2 x3>` (with `x_i = q[i]`) to:\n\n"
            "  `|x0 x1 x2 x3> -> exp(i * (pi/4) * (4*x0*x1*x2 + 4*x1*x2*x3 + 2*x0*x3)) |x0 x1 x2 x3>`\n\n"
            "(Two overlapping degree-3 terms sharing `x1, x2` plus a degree-2 cross term `2*x0*x3`!)\n\n"
            "**Constraints:**\n"
            "- Allowed primitive gates ONLY: `{t, tdg, s, sdg, z, cx}` (NO `h`, `ccx`, `ccz`, `cz`).\n"
            "- T-count (`t` + `tdg`) <= 14 and CX-count (`cx`) <= 16.\n"
            "- Verified across all 16 computational basis states (up to global phase); all parity "
            "operations on `q[0..3]` must restore `|x0 x1 x2 x3>`."
        ),
        target_unitary=_build_u_pq06(),
    ),
]


# ---------------------------------------------------------------------------
# Reference Solutions for All 6 Synthesis Tasks
# ---------------------------------------------------------------------------

REFERENCE_SOLUTIONS: dict[str, str] = {
    "pq01_phase_poly_3q_clifford_t": """\
circuit solve(q[3]) {
    // Walsh-Hadamard parity-basis expansion over Z_8:
    // 4*x0*x1*x2 + 2*x0*x2 - 2*x1*x2 + x0
    //   = 3*x0 + x2 - (x0^x1) - 2*(x0^x2) + (x0^x1^x2) (mod 8)
    s q[0];
    t q[0];
    t q[2];
    cx q[0], q[2];
    sdg q[2];
    cx q[1], q[2];
    t q[2];
    cx q[0], q[1];
    tdg q[1];
    cx q[1], q[2];
    cx q[0], q[1];
}""",
    "pq02_uncomputed_majority3_oracle": """\
circuit solve(q[3], anc[1]) {
    // MAJ(x0, x1, x2) = (x0 & x1) ^ ((x0 ^ x1) & x2)
    ccx q[0], q[1], anc[0];
    cx q[0], q[1];
    ccx q[1], q[2], anc[0];
    z anc[0];
    uncompute {
        ccx q[0], q[1], anc[0];
        cx q[0], q[1];
        ccx q[1], q[2], anc[0];
    }
}""",
    "pq03_inplace_2bit_modular_adder": """\
circuit solve(q[4]) {
    // a = 2*q[0] + q[1], b = 2*q[2] + q[3]
    // Propagate carry (q[1] & q[3]) into q[2] BEFORE modifying q[3]
    ccx q[1], q[3], q[2];
    cx q[0], q[2];
    cx q[1], q[3];
}""",
    "pq04_uncomputed_popcount2_4q_oracle": """\
gate popcount_mod4(a, b, c, d, lo, hi) {
    cx a, lo;
    ccx b, lo, hi;
    cx b, lo;
    ccx c, lo, hi;
    cx c, lo;
    ccx d, lo, hi;
    cx d, lo;
}

circuit solve(q[4], anc[2]) {
    // (anc[1]=hi, anc[0]=lo) = popcount(q) mod 4; weight == 2 iff (hi == 1, lo == 0)
    popcount_mod4(q[0], q[1], q[2], q[3], anc[0], anc[1]);
    x anc[0];
    cz anc[0], anc[1];
    x anc[0];
    inv popcount_mod4(q[0], q[1], q[2], q[3], anc[0], anc[1]);
}""",
    "pq05_perfect_grover_cyclic_pairs": """\
gate oracle_cyclic_pairs(q0, q1, q2, q3, a0, a1) {
    // M = {0011, 0110, 1100, 1001} iff (q0 ^ q2) & (q1 ^ q3)
    cx q0, a0;
    cx q2, a0;
    cx q1, a1;
    cx q3, a1;
    cz a0, a1;
    uncompute {
        cx q0, a0;
        cx q2, a0;
        cx q1, a1;
        cx q3, a1;
    }
}

gate diffuser_4q(q0, q1, q2, q3, a0, a1) {
    // -(2|s><s| - I) = H^4 X^4 (CCCZ) X^4 H^4
    h q0; h q1; h q2; h q3;
    x q0; x q1; x q2; x q3;
    ccx q0, q1, a0;
    ccx q2, q3, a1;
    cz a0, a1;
    uncompute {
        ccx q0, q1, a0;
        ccx q2, q3, a1;
    }
    x q0; x q1; x q2; x q3;
    h q0; h q1; h q2; h q3;
}

circuit solve(q[4], anc[2]) {
    oracle_cyclic_pairs(q[0], q[1], q[2], q[3], anc[0], anc[1]);
    diffuser_4q(q[0], q[1], q[2], q[3], anc[0], anc[1]);
}""",
    "pq06_phase_poly_4q_clifford_t": """\
circuit solve(q[4]) {
    // Joint parity-basis decomposition over Z_8 (7 T/Tdg, 13 CX):
    // 2*(x0 + x1 + x2 + x3) - 2*(x1^x2)
    //   - (x0^x1) - (x0^x2) - (x0^x3) - (x1^x3) - (x2^x3)
    //   + (x0^x1^x2) + (x1^x2^x3) (mod 8)
    s q[0];
    s q[1];
    s q[2];
    s q[3];

    // Block 1: (x1^x2), (x0^x1^x2), (x1^x2^x3), (x2^x3)
    cx q[1], q[2];
    sdg q[2];
    cx q[0], q[2];
    t q[2];
    cx q[0], q[2];
    cx q[3], q[2];
    t q[2];
    cx q[1], q[2];
    tdg q[2];
    cx q[3], q[2];

    // Block 2: (x0^x1), (x0^x2), (x0^x3), (x1^x3)
    cx q[0], q[1];
    tdg q[1];
    cx q[0], q[2];
    tdg q[2];
    cx q[0], q[3];
    tdg q[3];
    cx q[1], q[3];
    tdg q[3];
    cx q[0], q[1];
    cx q[1], q[3];
    cx q[0], q[2];
}""",
}


# ---------------------------------------------------------------------------
# 6 Devilish Complex-Interference Tracing Tasks (`pqt01`..`pqt06`)
# ---------------------------------------------------------------------------

TRACE_TASKS: list[TraceTask] = [
    TraceTask(
        id="pqt01_t_interferometer_3q",
        title="3-Qubit Controlled pi/4 Interferometer + Toffoli Interference",
        n_qubits=3,
        description=(
            "Starting from `|000>`, trace the exact 3-qubit complex statevector through a "
            "controlled `t`/`tdg` pi/4 Mach-Zehnder gadget, `cz` conjugation, `s`/`sdg` phase shifts, "
            "`ccx` branching, and final `H^{⊗3}` interference. Output the exact JSON list of 8 "
            "integers `[round(16 * P(0)), ..., round(16 * P(7))]` (big-endian `|q[0] q[1] q[2]>`, summing to 16)."
        ),
        code="""\
circuit solve(q[3]) {
    h q[0];
    h q[1];
    h q[2];
    t q[1];
    cx q[0], q[1];
    tdg q[1];
    h q[1];
    cz q[1], q[2];
    h q[1];
    tdg q[0];
    s q[1];
    ccx q[0], q[2], q[1];
    sdg q[2];
    h q[0];
    h q[1];
    h q[2];
}""",
        expected_output=[4, 2, 2, 0, 0, 2, 2, 4],
        mechanisms=("controlled_t_tdg_pi_over_4", "hadamard_cz_conjugation", "toffoli_branching", "s_sdg_phase"),
        traps=(
            "Before `tdg q[0]`, the `q[0]=1` branch carries `exp(±i*pi/4)` phases that flip orientation "
            "when `q[2]=1` (`h cz h` acts as controlled-X); `tdg q[0]` rotates them into `{1, -i}`, "
            "and `ccx q[0], q[2], q[1]` swaps `q[1]` amplitudes on `|1*1>` AFTER `s q[1]`."
        ),
    ),
    TraceTask(
        id="pqt02_clifford_t_cubic_3q",
        title="3-Qubit Clifford+T Degree-3 Phase Polynomial + Toffoli Twist",
        n_qubits=3,
        description=(
            "Starting from `|000>`, trace the exact 3-qubit complex amplitudes through a parity-basis "
            "Clifford+T degree-3 phase polynomial (`t`, `tdg`, `s`, `sdg`, `cx`), followed by `x`, "
            "`ccx`, `sdg`, and `H^{⊗3}` interference. Output the exact JSON list of 8 integers "
            "`[round(16 * P(0)), ..., round(16 * P(7))]` (big-endian `|q[0] q[1] q[2]>`, summing to 16)."
        ),
        code="""\
circuit solve(q[3]) {
    h q[0];
    h q[1];
    h q[2];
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
    x q[0];
    ccx q[0], q[2], q[1];
    sdg q[1];
    h q[0];
    h q[1];
    h q[2];
}""",
        expected_output=[0, 2, 10, 0, 2, 0, 0, 2],
        mechanisms=("clifford_t_parity_poly", "x_shifted_toffoli", "walsh_hadamard_interference"),
        traps=(
            "The three `t`/`tdg` gates on `q[1]`, `q[0]^q[2]`, and `q[0]^q[1]^q[2]` cancel all odd "
            "multiples of `pi/4` into exact `Z_4` phases `{±1, ±i}`; then `x q[0]` shifts the Toffoli "
            "trigger onto original `q[0]=0, q[2]=1` before `sdg q[1]` concentrates 10/16 mass on `|010>`."
        ),
    ),
    TraceTask(
        id="pqt03_dual_toffoli_phase_4q",
        title="4-Qubit Dual-Toffoli Complex Phase Interference",
        n_qubits=4,
        description=(
            "Starting from `|0000>`, trace the exact 4-qubit complex statevector through two "
            "interleaved `ccx` gates coupled with `s`, `sdg`, `cz`, `cx`, and `H^{⊗4}` interference. "
            "Output the exact JSON list of 16 integers `[round(16 * P(0)), ..., round(16 * P(15))]` "
            "(big-endian `|q[0] q[1] q[2] q[3]>`, summing to 16)."
        ),
        code="""\
circuit solve(q[4]) {
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    s q[0];
    cz q[0], q[1];
    sdg q[2];
    ccx q[0], q[2], q[1];
    cz q[1], q[3];
    s q[3];
    ccx q[1], q[2], q[3];
    cx q[0], q[2];
    h q[0];
    h q[1];
    h q[2];
    h q[3];
}""",
        expected_output=[1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 4, 1, 4, 1, 0],
        mechanisms=("dual_toffoli_permutation", "complex_i_phases", "cz_entanglement", "4q_walsh_hadamard"),
        traps=(
            "The first `ccx q[0], q[2], q[1]` permutes `q[1]` AFTER `cz q[0], q[1]` and BEFORE `cz q[1], q[3]`, "
            "creating an effective degree-3 `ccz`-like phase interaction that feeds into the second `ccx` and `cx`."
        ),
    ),
    TraceTask(
        id="pqt04_t_toffoli_router_4q",
        title="4-Qubit Controlled pi/4 Interferometer with Toffoli & CZ Router",
        n_qubits=4,
        description=(
            "Starting from `|0000>`, trace the exact 4-qubit complex amplitudes through a controlled "
            "`t`/`tdg` pi/4 interferometer (`h`/`cz`/`h`/`tdg`), `s` phase shift, `ccx` router, `cz`, "
            "and `H^{⊗4}` interference. Output the exact JSON list of 16 integers "
            "`[round(16 * P(0)), ..., round(16 * P(15))]` (big-endian `|q[0] q[1] q[2] q[3]>`, summing to 16)."
        ),
        code="""\
circuit solve(q[4]) {
    h q[0];
    h q[1];
    h q[2];
    h q[3];
    t q[2];
    cx q[0], q[2];
    tdg q[2];
    h q[2];
    cz q[1], q[2];
    h q[2];
    tdg q[0];
    s q[3];
    ccx q[0], q[1], q[3];
    cz q[2], q[3];
    h q[0];
    h q[1];
    h q[2];
    h q[3];
}""",
        expected_output=[1, 4, 2, 1, 0, 1, 1, 0, 1, 0, 2, 1, 0, 1, 1, 0],
        mechanisms=("4q_t_tdg_interferometer", "hadamard_cz_conjugation", "toffoli_after_s", "4q_interference"),
        traps=(
            "Four distinct non-uniform probability levels (`0, 1, 2, 4` sixteenths): `ccx q[0], q[1], q[3]` "
            "swaps `q[3]` AFTER `s q[3]` (multiplying `|11*0>` by `i` and `|11*1>` by `1` in reverse), "
            "then `cz q[2], q[3]` couples it with the `t`/`tdg` interferometer output on `q[2]`."
        ),
    ),
    TraceTask(
        id="pqt05_macro_uncompute_4q",
        title="4-Qubit Gate Macro & Uncompute Phase-Kickback Interference",
        n_qubits=4,
        description=(
            "Starting from `|0000>`, trace this 4-qubit PotetoQ program featuring a reusable `gate` "
            "macro (`parity_toff`) and an `uncompute { ... }` Hermitian-adjoint block! Remember that "
            "`uncompute { parity_toff(a, b, c); }` runs `ccx a, b, c; sdg b; cx a, b;` in exact reverse "
            "adjoint order. Output the exact JSON list of 16 integers `[round(16 * P(0)), ..., round(16 * P(15))]` "
            "(big-endian `|q[0] q[1] q[2] q[3]>`, summing to 16)."
        ),
        code="""\
gate parity_toff(a, b, c) {
    cx a, b;
    s b;
    ccx a, b, c;
}

circuit solve(q[4]) {
    h q[0];
    h q[1];
    h q[2];
    s q[1];
    parity_toff(q[0], q[1], q[3]);
    cz q[2], q[3];
    s q[3];
    uncompute {
        parity_toff(q[0], q[1], q[3]);
    }
    ccx q[1], q[2], q[3];
    sdg q[2];
    cx q[0], q[3];
    h q[0];
    h q[1];
    h q[2];
}""",
        expected_output=[1, 1, 1, 1, 1, 1, 1, 1, 0, 2, 2, 2, 2, 0, 0, 0],
        mechanisms=("gate_macro", "uncompute_adjoint", "phase_kickback", "asymmetric_sector_interference"),
        traps=(
            "`parity_toff` computes `q[3] = q[0] & (q[0] ^ q[1]) = q[0] & (~q[1])`; `cz` and `s` kick "
            "a phase onto `q[3]=1` before `uncompute` cleanly restores `q[3]=0` AND applies `sdg` on "
            "`q[0]^q[1]`. Notice `q[3]` is NOT Hadamarded at the end, splitting `q[3]=0` and `q[3]=1` sectors!"
        ),
    ),
    TraceTask(
        id="pqt06_clifford_t_cascade_4q",
        title="4-Qubit Clifford+T Parity-Basis Cascade & Toffoli Interference",
        n_qubits=4,
        description=(
            "Starting from `|0000>`, trace the full 22-gate 4-qubit Clifford+T cascade combining a "
            "3-qubit parity-basis `t`/`tdg`/`s`/`sdg` phase polynomial with 4th-qubit `s`, `cz`, "
            "`ccx`, `sdg`, and `H^{⊗4}` interference. Output the exact JSON list of 16 integers "
            "`[round(16 * P(0)), ..., round(16 * P(15))]` (big-endian `|q[0] q[1] q[2] q[3]>`, summing to 16)."
        ),
        code="""\
circuit solve(q[4]) {
    h q[0];
    h q[1];
    h q[2];
    h q[3];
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
    s q[3];
    cz q[2], q[3];
    ccx q[0], q[2], q[3];
    sdg q[1];
    h q[0];
    h q[1];
    h q[2];
    h q[3];
}""",
        expected_output=[1, 1, 0, 2, 1, 1, 2, 2, 2, 0, 1, 1, 0, 0, 1, 1],
        mechanisms=("4q_clifford_t_parity_poly", "cz_toffoli_cascade", "complex_walsh_hadamard"),
        traps=(
            "Every single one of the 22 gates (including all 3 `t`/`tdg` and all 5 `s`/`sdg` gates) "
            "alters the final 16-state integer probability vector; `ccx q[0], q[2], q[3]` permutes "
            "`q[3]` AFTER both `s q[3]` and `cz q[2], q[3]`."
        ),
    ),
]


# ---------------------------------------------------------------------------
# Lookup, Prompt Builders, Evaluators & Self-Verification
# ---------------------------------------------------------------------------


def get_synth_task(task_id: str) -> SynthTask:
    """Return a SynthTask by its unique ID."""
    for task in SYNTH_TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown PotetoQ synthesis task id: {task_id!r}")


def get_trace_task(task_id: str) -> TraceTask:
    """Return a TraceTask by its unique ID."""
    for task in TRACE_TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown PotetoQ trace task id: {task_id!r}")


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
    n_states = 1 << task.n_qubits
    return (
        f"{POTETOQ_SPEC}\n\n"
        f"## Quantum Interference Tracing Task: {task.title} (`{task.id}`)\n\n"
        f"{task.description}\n\n"
        f"```potetoq\n{task.code}\n```\n\n"
        f"Starting from `|{'0' * task.n_qubits}>`, mentally execute `solve` and compute the exact "
        f"measurement probability `P(k)` for every big-endian computational basis state `k = 0 .. {n_states - 1}`. "
        f"Every `16 * P(k)` is an EXACT integer (summing to `16`).\n"
        f"Output ONLY the exact JSON list of `{n_states}` integers `[round(16 * P(0)), ..., round(16 * P({n_states - 1}))]` "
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
    """Evaluate a parsed JSON prediction against a PotetoQ tracing task."""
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
        "expected": task.expected_output,
        "actual": predicted,
        "error_type": None if ok else "WrongAnswer",
        "error_message": (
            None
            if ok
            else f"Expected {task.expected_output!r}, got {predicted!r}"
        ),
    }


def verify_all(tol: float = 1e-9) -> dict[str, dict[str, Any]]:
    """Verify all 6 synthesis reference solutions (100% of 2^n basis states) and all 6 trace tasks."""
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
        actual = pq.simulate_probs_16ths(task.code, circuit_name="solve", tol=tol)
        matched = (
            actual == task.expected_output
            and len(actual) == (1 << task.n_qubits)
            and sum(actual) == 16
            and 12 <= cc.gate_count <= 22
        )
        report[task.id] = {
            "kind": "trace",
            "passed": bool(matched),
            "n_qubits": task.n_qubits,
            "gate_count": cc.gate_count,
            "expected": task.expected_output,
            "actual": actual,
            "sum": sum(actual),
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
    "get_synth_task",
    "get_trace_task",
    "build_synth_prompt",
    "build_trace_prompt",
    "evaluate_synth",
    "evaluate_trace",
    "verify_all",
]
