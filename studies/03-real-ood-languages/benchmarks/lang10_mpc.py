"""Study 03 Real Language #10 (`PotetoMPC`): Free-XOR MPC / FHE Multiplicative-Complexity-Minimal
Boolean Circuit Synthesis Benchmark Suite (Boyar-Peralta / Garbled Circuits / TFHE / Masked
Hardware S-Box lineage).

Exports:
  - `POTETOMPC_SPEC`       : Concise 1-page Free-XOR MPC / FHE circuit specification with
                             exact `AND`-count & `AND`-depth rules, big-endian convention,
                             and 2 verified worked mini-examples (1-AND 2-to-1 MUX and
                             1-AND Full Adder).
  - `SPEC_WORKED_EXAMPLES` : Verified tuples `(name, source, expected_table, max_and, max_depth)`
                             matching the worked examples in `POTETOMPC_SPEC`.
  - `SYNTH_TASKS`          : 6 provably-optimal nonlinear Boolean circuit synthesis tasks
                             (`mpc01`..`mpc06`), verified across 100% of 2^n truth-table inputs
                             under strict exact `max_and` and `max_depth` budgets:
                               1. `mpc01_exact_weight2_of_4`        (4->1, max_and=3, max_depth=2)
                               2. `mpc02_majority5_optimal_3and`    (5->1, max_and=3)
                               3. `mpc03_exact_weight2_of_6_5and_d3`(6->1, max_and=5, max_depth=3)
                               4. `mpc04_gf16_inverse_sbox_5and_d3` (4->4, max_and=5, max_depth=3)
                               5. `mpc05_scrambled_4bit_sbox_4and`  (4->4, max_and=4; fresh deg-3 S-box)
                               6. `mpc06_scrambled_5bit_sbox_5and_d1`(5->5, max_and=5, max_depth=1; fresh FHE S-box)
  - `REFERENCE_SOLUTIONS`  : 100% verified PotetoMPC reference circuits for `mpc01`..`mpc06`.
  - `get_synth_task`, `build_synth_prompt`, `evaluate_synth`, `verify_all`.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from languages import potetompc as mpc

LANGUAGE_NAME = "PotetoMPC"


# ---------------------------------------------------------------------------
# 1-Page Language & Free-XOR MPC / FHE Cost Model Specification
# ---------------------------------------------------------------------------

POTETOMPC_SPEC: str = r"""# PotetoMPC Language Specification (v1.0)

PotetoMPC is a **Free-XOR MPC / FHE Multiplicative-Complexity-Minimal Boolean Circuit Language**
modeled after **Boyar-Peralta circuit synthesis**, **Free-XOR Garbled Circuits**, **GMW / Beaver-triple
MPC**, **TFHE / BGV / BFV homomorphic encryption**, and **masked cryptographic S-box compilers**.
In these protocols, linear gates (`XOR`, `NOT`) are locally free (`0` communication rounds, `0`
bootstrapping noise, `0` Beaver triples), while every nonlinear `AND` gate incurs unit cost and
increases multiplicative depth by `+1`.

## 1. Syntax & Strict SSA Structure
- Comments: `// ...` to end of line (or `/* ... */`).
- Every program defines a single circuit with inputs and declared output wires:
  ```
  circuit solve(x0, x1, x2, x3) -> (y0, y1, y2, y3) {
      t0 = x0 ^ x1;
      t1 = t0 & (x2 ^ 1);
      t2 = !t1 ^ x3;
      y0 = t0 ^ t1;
      ...
  }
  ```
  Single-output circuits may write either `-> (y0)` or shorthand `-> y0`.
- Statements are strictly **Static Single Assignment (SSA)**: `wire = <expr>;` (no `let`, no `return`).
  - Re-assigning an input wire or any previously assigned wire raises `PotetoMPCSsaError`.
  - Referencing an undefined wire (or self-referencing) raises `PotetoMPCSsaError` (zero cycles).
  - Every declared output wire in the header MUST be assigned in the body (`PotetoMPCSsaError`).

## 2. Permitted Boolean Basis & Operator Precedence
- Only `{XOR (^), NOT (! or ~), AND (&)}`, constants `0` and `1`, parentheses `(...)`, and
  previously defined wires are allowed.
- **Forbidden operators**: `|` (OR) is **STATICALLY REJECTED** with `PotetoMPCOpError` (likewise
  `||`, `&&`, `+`, `*`, comparisons, ternary). Express boolean OR explicitly as `a ^ b ^ (a & b)`
  so every nonlinear multiplication is explicit.
- Precedence (highest -> lowest):
  1. Parentheses `(...)`, constants `0`, `1`, wire names
  2. Unary NOT `!`, `~` (right-associative: `!!a`, `!(a ^ b)`)
  3. Binary AND `&` (left-associative: `a & b & c` parses as `(a & b) & c`)
  4. Binary XOR `^` (left-associative: `a ^ b ^ c` parses as `(a ^ b) ^ c`)

## 3. Exact `AND`-Count & `AND`-Depth Accounting
- **`and_count`**: Every `&` operator node in the AST counts as **1 `AND` gate** (including any
  `&` with constant `0` or `1`, and including unused wires). `^`, `!`, `~` cost **0 `AND` gates**.
- **`and_depth`**:
  - `depth(input) = depth(0) = depth(1) = 0`
  - `depth(!a) = depth(~a) = depth(a)`
  - `depth(a ^ b) = max(depth(a), depth(b))`
  - `depth(a & b) = max(depth(a), depth(b)) + 1`
  - Circuit `and_depth = max(depth(y_i) for declared output wire y_i)`.
  - Note: because `&` is left-associative, `(a & b) & (c & d)` has `and_depth = 2` (3 ANDs),
    whereas `a & b & c & d` parses as `(((a & b) & c) & d)` with `and_depth = 3` (3 ANDs).
- Exceeding `max_and` or `max_depth` raises `PotetoMPCBudgetError`.

## 4. Exact Big-Endian Bit & Truth-Table Convention
- Every circuit is verified exhaustively across **100% of all `2^n` inputs** `v in 0..(2^n - 1)`:
  - Input bit `x0` is the **MSB** `(v >> (n - 1)) & 1`, down to `x_{n-1}` as the **LSB** `v & 1`.
  - Output integer is packed big-endian: `out = (y0 << (m - 1)) | ... | y_{m-1}` (for 1-output
    circuits, `y0 in {0, 1}`).

## 5. Worked Mini-Examples
```
// Example 1: 1-AND, depth-1 2-to-1 MUX: y0 = (sel ? a : b)
// Naive (sel & a) | (!sel & b) costs 3 ANDs; Free-XOR algebraic factoring costs 1 AND!
circuit solve(sel, a, b) -> y0 {
    d = a ^ b;
    p = sel & d;       // 1 AND, depth 1
    y0 = b ^ p;
}

// Example 2: 1-AND, depth-1 Full Adder: (a, b, c) -> (cout, sum) where 2*cout + sum = a + b + c
// Naive (a & b) | (b & c) | (a & c) costs 5 ANDs; Boyar-Peralta identity costs 1 AND!
circuit solve(a, b, c) -> (cout, s) {
    t0 = a ^ b;
    t1 = a ^ c;
    p = t0 & t1;       // 1 AND, depth 1
    cout = a ^ p;
    s = t0 ^ c;
}
```
"""

LANGUAGE_SPEC = POTETOMPC_SPEC


# ---------------------------------------------------------------------------
# Deterministic Mathematical Truth-Table Builders
# ---------------------------------------------------------------------------


def _mat_vec_f2(matrix_rows: tuple[int, ...], vec: int, n: int) -> int:
    """Multiply an n x n GF(2) matrix (MSB-first row bitmasks) by n-bit vector `vec`."""
    out = 0
    for row in matrix_rows:
        bit = (row & vec).bit_count() & 1
        out = (out << 1) | bit
    return out


def _gf16_mul(a: int, b: int, poly: int = 0b10011) -> int:
    """Multiplication in GF(2^4) = GF(2)[x] / (x^4 + x + 1)."""
    res = 0
    for _ in range(4):
        if b & 1:
            res ^= a
        a <<= 1
        if a & 0x10:
            a ^= poly
        b >>= 1
    return res


def _gf16_inv(x: int) -> int:
    """Multiplicative inverse x^14 in GF(2^4) mod (x^4 + x + 1), with 0 -> 0."""
    if x == 0:
        return 0
    for y in range(1, 16):
        if _gf16_mul(x, y) == 1:
            return y
    raise AssertionError(f"Inverse not found for {x}")


def _build_gf16_inv_table() -> tuple[int, ...]:
    return tuple(_gf16_inv(x) for x in range(16))


# Private deterministic parameters for mpc05 (fresh 4-bit S-box; NOT revealed in prompt!)
# A4, B4 in GL(4, F_2) with rank 4; optimal-DDT (max_DDT=4) 4-AND Feistel core;
# every output bit has exact algebraic degree 3, nonlinear rank = 4 (proves MC >= 4),
# zero fixed points, and depends on all 4 inputs.
_MPC05_A4: tuple[int, ...] = (0b1101, 0b0111, 0b1011, 0b0011)
_MPC05_B4: tuple[int, ...] = (0b1101, 0b0111, 0b1011, 0b1001)
_MPC05_CIN: int = 0b0101
_MPC05_COUT: int = 0b1101


def _mpc05_core(u: int) -> int:
    u0, u1, u2, u3 = (u >> 3) & 1, (u >> 2) & 1, (u >> 1) & 1, u & 1
    v0 = u0 ^ (u1 & u2)
    v1 = u1 ^ (v0 & u3)
    v2 = u2 ^ (v1 & u3)
    v3 = u3 ^ (v0 & v2)
    return (v0 << 3) | (v1 << 2) | (v2 << 1) | v3


def _build_mpc05_table() -> tuple[int, ...]:
    return tuple(
        _mat_vec_f2(_MPC05_B4, _mpc05_core(_mat_vec_f2(_MPC05_A4, x, 4) ^ _MPC05_CIN), 4)
        ^ _MPC05_COUT
        for x in range(16)
    )


# Private deterministic parameters for mpc06 (fresh 5-bit FHE depth-1 S-box; NOT revealed in prompt!)
# A5, B5 in GL(5, F_2) with rank 5 sandwiching 5-bit Keccak chi_5 bijection;
# every output bit has exact algebraic degree 2 (6-8 quadratic monomials per bit),
# nonlinear rank = 5 (proves MC >= 5), depth = 1, zero fixed points, depends on all 5 inputs.
_MPC06_A5: tuple[int, ...] = (0b10110, 0b11001, 0b01110, 0b10011, 0b01101)
_MPC06_B5: tuple[int, ...] = (0b11010, 0b01101, 0b10101, 0b11001, 0b00111)
_MPC06_CIN: int = 0b10101
_MPC06_COUT: int = 0b00101


def _mpc06_chi5(u: int) -> int:
    bits = [(u >> (4 - i)) & 1 for i in range(5)]
    out = [bits[i] ^ ((bits[(i + 1) % 5] ^ 1) & bits[(i + 2) % 5]) for i in range(5)]
    return sum(out[i] << (4 - i) for i in range(5))


def _build_mpc06_table() -> tuple[int, ...]:
    return tuple(
        _mat_vec_f2(_MPC06_B5, _mpc06_chi5(_mat_vec_f2(_MPC06_A5, x, 5) ^ _MPC06_CIN), 5)
        ^ _MPC06_COUT
        for x in range(32)
    )


def _format_sbox_table(table: tuple[int, ...], n: int, m: int, name: str) -> str:
    """Format an n-to-m truth table cleanly with integer array and big-endian binary rows."""
    lines = [f"`{name} = {list(table)}`", "", f"| `v` | `({', '.join(f'x{i}' for i in range(n))})` | `{name}[v]` | `({', '.join(f'y{i}' for i in range(m))})` |"]
    lines.append("|---:|:---:|---:|:---:|")
    for v, out in enumerate(table):
        lines.append(f"| `{v}` | `{format(v, f'0{n}b')}` | `{out}` | `{format(out, f'0{m}b')}` |")
    return "\n".join(lines)


# Precomputed truth tables
_TT_MPC01: tuple[int, ...] = tuple(int(v.bit_count() == 2) for v in range(16))
_TT_MPC02: tuple[int, ...] = tuple(int(v.bit_count() >= 3) for v in range(32))
_TT_MPC03: tuple[int, ...] = tuple(int(v.bit_count() == 2) for v in range(64))
_TT_MPC04: tuple[int, ...] = _build_gf16_inv_table()
_TT_MPC05: tuple[int, ...] = _build_mpc05_table()
_TT_MPC06: tuple[int, ...] = _build_mpc06_table()


# ---------------------------------------------------------------------------
# Spec Worked Examples (for automated verification in tests)
# ---------------------------------------------------------------------------

SPEC_WORKED_EXAMPLES: tuple[tuple[str, str, tuple[int, ...], int, int, int, int], ...] = (
    (
        "worked_example_1_mux_1and",
        """
circuit solve(sel, a, b) -> y0 {
    d = a ^ b;
    p = sel & d;
    y0 = b ^ p;
}
""".strip(),
        tuple((((v >> 1) & 1) if ((v >> 2) & 1) else (v & 1)) for v in range(8)),
        3,
        1,
        1,
        1,
    ),
    (
        "worked_example_2_full_adder_1and",
        """
circuit solve(a, b, c) -> (cout, s) {
    t0 = a ^ b;
    t1 = a ^ c;
    p = t0 & t1;
    cout = a ^ p;
    s = t0 ^ c;
}
""".strip(),
        tuple(v.bit_count() for v in range(8)),
        3,
        2,
        1,
        1,
    ),
)


# ---------------------------------------------------------------------------
# Task Dataclass & 6 Benchmark Synthesis Tasks (`mpc01`..`mpc06`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MPCTask:
    """Single PotetoMPC multiplicative-complexity-minimal synthesis task."""

    id: str
    title: str
    num_inputs: int
    num_outputs: int
    max_and: int
    max_depth: int | None
    description: str
    truth_table: tuple[int, ...]
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]


SYNTH_TASKS: tuple[MPCTask, ...] = (
    MPCTask(
        id="mpc01_exact_weight2_of_4",
        title="Exact Weight-2 Symmetric Function of 4 Bits (E_2^4)",
        num_inputs=4,
        num_outputs=1,
        max_and=3,
        max_depth=2,
        description=(
            "Synthesize the 4-input symmetric Boolean function `E_2^4(x0, x1, x2, x3) -> y0` "
            "that outputs `1` if and only if **exactly 2** of the 4 input bits equal `1` "
            "(`popcount(x0, x1, x2, x3) == 2`), and `0` otherwise.\n\n"
            "- Signature: `circuit solve(x0, x1, x2, x3) -> y0`\n"
            "- Strict budget: **`and_count <= 3`** AND **`and_depth <= 2`** "
            "(exact Boyar-Peralta multiplicative complexity & depth optimum; naive pairwise "
            "enumeration or adder-based circuits use 4–6 ANDs or depth 3).\n"
            f"- Truth table (big-endian `v = 0..15`): `{list(_TT_MPC01)}`"
        ),
        truth_table=_TT_MPC01,
        input_names=("x0", "x1", "x2", "x3"),
        output_names=("y0",),
    ),
    MPCTask(
        id="mpc02_majority5_optimal_3and",
        title="Optimal 3-AND Majority-5 Threshold Function (T_3^5)",
        num_inputs=5,
        num_outputs=1,
        max_and=3,
        max_depth=None,
        description=(
            "Synthesize the 5-input Majority threshold Boolean function "
            "`T_3^5(x0, x1, x2, x3, x4) -> y0` that outputs `1` if and only if **at least 3** "
            "of the 5 input bits equal `1` (`popcount(x0, x1, x2, x3, x4) >= 3`), and `0` otherwise.\n\n"
            "- Signature: `circuit solve(x0, x1, x2, x3, x4) -> y0`\n"
            "- Strict budget: **`and_count <= 3`** (exact Boyar-Peralta multiplicative complexity "
            "optimum, matching the algebraic degree lower bound `deg(T_3^5) - 1 = 3`; stacking "
            "two 1-AND full adders requires 4 ANDs and exceeds the budget).\n"
            f"- Truth table (big-endian `v = 0..31`): `{list(_TT_MPC02)}`"
        ),
        truth_table=_TT_MPC02,
        input_names=("x0", "x1", "x2", "x3", "x4"),
        output_names=("y0",),
    ),
    MPCTask(
        id="mpc03_exact_weight2_of_6_5and_d3",
        title="Simultaneously AND-Count- & Depth-Optimal Exact Weight-2 of 6 Bits (E_2^6)",
        num_inputs=6,
        num_outputs=1,
        max_and=5,
        max_depth=3,
        description=(
            "Synthesize the 6-input symmetric Boolean function "
            "`E_2^6(x0, x1, x2, x3, x4, x5) -> y0` that outputs `1` if and only if **exactly 2** "
            "of the 6 input bits equal `1` (`popcount(x0..x5) == 2`), and `0` otherwise.\n\n"
            "- Signature: `circuit solve(x0, x1, x2, x3, x4, x5) -> y0`\n"
            "- Strict budget: **`and_count <= 5`** AND **`and_depth <= 3`**.\n"
            "  Notice `E_2^6` has full algebraic degree `6`, which forces BOTH `and_count >= 5` "
            "and `and_depth >= ceil(log2(6)) = 3`; you must hit both lower bounds simultaneously "
            "(naive popcount + compare circuits use 6–8 ANDs or depth 4)."
        ),
        truth_table=_TT_MPC03,
        input_names=("x0", "x1", "x2", "x3", "x4", "x5"),
        output_names=("y0",),
    ),
    MPCTask(
        id="mpc04_gf16_inverse_sbox_5and_d3",
        title="AES Tower-Field GF(2^4) Multiplicative Inverse S-Box",
        num_inputs=4,
        num_outputs=4,
        max_and=5,
        max_depth=3,
        description=(
            "Synthesize the 4-bit cryptographic **GF(2^4) Multiplicative Inverse S-Box** "
            "`S(x) = x^14 mod (x^4 + x + 1)` (with `S(0) = 0`), where the 4-bit integer "
            "`x = (x0 << 3) | (x1 << 2) | (x2 << 1) | x3` represents the polynomial "
            "`x0*z^3 + x1*z^2 + x2*z + x3` over `GF(2)[z] / (z^4 + z + 1)` and output "
            "`(y0, y1, y2, y3)` represents `S(x)` in the same big-endian basis.\n\n"
            "- Signature: `circuit solve(x0, x1, x2, x3) -> (y0, y1, y2, y3)`\n"
            "- Strict budget: **`and_count <= 5`** AND **`and_depth <= 3`**.\n"
            "  All four output bits have linearly independent algebraic degree-3 components "
            "(proving `and_count >= 5` and `and_depth >= 3` at 5 ANDs); naive tower-field "
            "multiplication uses 9 ANDs and direct ANF uses 10+ ANDs.\n\n"
            "### Exact 16-Entry Truth Table\n"
            f"{_format_sbox_table(_TT_MPC04, 4, 4, 'GF16_INV')}"
        ),
        truth_table=_TT_MPC04,
        input_names=("x0", "x1", "x2", "x3"),
        output_names=("y0", "y1", "y2", "y3"),
    ),
    MPCTask(
        id="mpc05_scrambled_4bit_sbox_4and",
        title="Optimal 4-AND Synthesis of a Degree-3 4-Bit Cryptographic S-Box",
        num_inputs=4,
        num_outputs=4,
        max_and=4,
        max_depth=None,
        description=(
            "Synthesize the 4-bit nonlinear bijective S-box `S_fresh4: {0,1}^4 -> {0,1}^4` "
            "defined exclusively by the 16-entry big-endian truth table below.\n\n"
            "- Signature: `circuit solve(x0, x1, x2, x3) -> (y0, y1, y2, y3)`\n"
            "- Strict budget: **`and_count <= 4`** (exact optimal multiplicative complexity; "
            "all four output bits have full algebraic degree `3` and depend on all four inputs, "
            "with no affine component).\n\n"
            "### Exact 16-Entry Truth Table\n"
            f"{_format_sbox_table(_TT_MPC05, 4, 4, 'S_fresh4')}"
        ),
        truth_table=_TT_MPC05,
        input_names=("x0", "x1", "x2", "x3"),
        output_names=("y0", "y1", "y2", "y3"),
    ),
    MPCTask(
        id="mpc06_scrambled_5bit_sbox_5and_d1",
        title="Depth-1 FHE Optimal 5-AND Synthesis of a 5-Bit Cryptographic S-Box",
        num_inputs=5,
        num_outputs=5,
        max_and=5,
        max_depth=1,
        description=(
            "Synthesize the 5-bit nonlinear bijective FHE S-box `S_fresh5: {0,1}^5 -> {0,1}^5` "
            "defined exclusively by the 32-entry big-endian truth table below.\n\n"
            "- Signature: `circuit solve(x0, x1, x2, x3, x4) -> (y0, y1, y2, y3, y4)`\n"
            "- Strict budget: **`and_count <= 5`** AND **`and_depth <= 1`** (single multiplicative "
            "layer! All 5 `AND` gates must execute in parallel on affine functions of the inputs, "
            "and the 5 outputs must be affine combinations of the inputs and those 5 `AND` outputs).\n\n"
            "### Exact 32-Entry Truth Table\n"
            f"{_format_sbox_table(_TT_MPC06, 5, 5, 'S_fresh5')}"
        ),
        truth_table=_TT_MPC06,
        input_names=("x0", "x1", "x2", "x3", "x4"),
        output_names=("y0", "y1", "y2", "y3", "y4"),
    ),
)


# ---------------------------------------------------------------------------
# 100% Verified Reference Solutions (`mpc01`..`mpc06`)
# ---------------------------------------------------------------------------

REFERENCE_SOLUTIONS: dict[str, str] = {
    # mpc01: E_2^4 — 3 ANDs, depth 2 (exact Boyar-Peralta optimal)
    "mpc01_exact_weight2_of_4": """
circuit solve(x0, x1, x2, x3) -> y0 {
    // a = 1 iff x0!=x1 and x2!=x3 (weight 2 on {1010, 1001, 0110, 0101})
    // b = 1 iff x0!=x2 and x1!=x3 (weight 2 on {1100, 1001, 0110, 0011})
    // E_2^4 = a | b = a ^ b ^ (a & b)
    a = (x0 ^ x1) & (x2 ^ x3);   // AND #1, depth 1
    b = (x0 ^ x2) & (x1 ^ x3);   // AND #2, depth 1
    c = a & b;                   // AND #3, depth 2
    y0 = a ^ b ^ c;
}
""".strip(),
    # mpc02: T_3^5 (Majority-5) — 3 ANDs, depth 3 (exact optimal; deg = 4 => MC >= 3)
    "mpc02_majority5_optimal_3and": """
circuit solve(x0, x1, x2, x3, x4) -> y0 {
    // 1-AND Full Adder on (x0, x1, x2) -> carry c1, sum s1
    a = x0 ^ x1;
    b = x0 ^ x2;
    c1 = x0 ^ (a & b);           // AND #1, depth 1
    s1 = a ^ x2;
    // If c1 == 0: need s1 & x3 & x4; if c1 == 1: need s1 | x3 | x4 = 1 ^ (!s1 & !x3 & !x4).
    // Folding both branches via XOR with c1 uses only 2 more ANDs!
    p = s1 ^ c1;
    q = x3 ^ c1;
    r = x4 ^ c1;
    u = p & q;                   // AND #2, depth 2
    v = u & r;                   // AND #3, depth 3
    y0 = c1 ^ v;
}
""".strip(),
    # mpc03: E_2^6 — 5 ANDs, depth 3 (simultaneously optimal in AND-count and AND-depth!)
    "mpc03_exact_weight2_of_6_5and_d3": """
circuit solve(x0, x1, x2, x3, x4, x5) -> y0 {
    // Two parallel 1-AND Full Adders on (x0,x1,x2) and (x3,x4,x5)
    s1 = x0 ^ x1 ^ x2;
    c1 = x0 ^ ((x0 ^ x1) & (x0 ^ x2));     // AND #1, depth 1
    s2 = x3 ^ x4 ^ x5;
    c2 = x3 ^ ((x3 ^ x4) & (x3 ^ x5));     // AND #2, depth 1
    // Weight is 2 iff s1 == s2 AND exact-weight-1(c1, c2, s1) == 1.
    // exact-weight-1(c1, c2, s1) = (c1 ^ c2 ^ s1) & !Maj(c1, c2, s1).
    // Grouping (c1 ^ c2 ^ s1) & !(s1 ^ s2) in parallel with Maj keeps depth = 3!
    m = c1 ^ ((c1 ^ c2) & (c1 ^ s1));      // AND #3, depth 2
    p = (c1 ^ c2 ^ s1) & !(s1 ^ s2);       // AND #4, depth 2
    y0 = p & !m;                           // AND #5, depth 3
}
""".strip(),
    # mpc04: GF(2^4) inverse mod (x^4 + x + 1) — 5 ANDs, depth 3 (exact optimal)
    "mpc04_gf16_inverse_sbox_5and_d3": """
circuit solve(x0, x1, x2, x3) -> (y0, y1, y2, y3) {
    m0 = x0 & x1;                                 // AND #1, depth 1
    m1 = x3 & (x0 ^ x1 ^ x2 ^ m0);                // AND #2, depth 2
    m2 = (x0 ^ x1 ^ x2 ^ x3) & (x1 ^ x2 ^ m0);    // AND #3, depth 2
    m3 = (x1 ^ x2) & (x0 ^ x1 ^ m0 ^ m1 ^ m2);    // AND #4, depth 3
    m4 = (x0 ^ x1 ^ x3) & (x0 ^ m0 ^ m1);         // AND #5, depth 3
    y0 = x0 ^ m1 ^ m2;
    y1 = x0 ^ x1 ^ m1;
    y2 = x0 ^ x1 ^ m2 ^ m3;
    y3 = x1 ^ x3 ^ m1 ^ m3 ^ m4;
}
""".strip(),
    # mpc05: Fresh affine-scrambled degree-3 4-bit S-box — 4 ANDs (exact optimal)
    "mpc05_scrambled_4bit_sbox_4and": """
circuit solve(x0, x1, x2, x3) -> (y0, y1, y2, y3) {
    // Hidden input affine transform u = A4 * x ^ c_in
    u0 = x0 ^ x1 ^ x3;
    u1 = x1 ^ x2 ^ x3 ^ 1;
    u2 = x0 ^ x2 ^ x3;
    u3 = x2 ^ x3 ^ 1;
    // 4-AND optimal-DDT bijective nonlinear core
    v0 = u0 ^ (u1 & u2);         // AND #1, depth 1
    v1 = u1 ^ (v0 & u3);         // AND #2, depth 2
    v2 = u2 ^ (v1 & u3);         // AND #3, depth 3
    v3 = u3 ^ (v0 & v2);         // AND #4, depth 4
    // Hidden output affine transform y = B4 * v ^ c_out
    y0 = v0 ^ v1 ^ v3 ^ 1;
    y1 = v1 ^ v2 ^ v3 ^ 1;
    y2 = v0 ^ v2 ^ v3;
    y3 = v0 ^ v3 ^ 1;
}
""".strip(),
    # mpc06: Fresh affine-scrambled 5-bit FHE depth-1 S-box — 5 ANDs, depth 1 (exact optimal)
    "mpc06_scrambled_5bit_sbox_5and_d1": """
circuit solve(x0, x1, x2, x3, x4) -> (y0, y1, y2, y3, y4) {
    // Hidden input affine transform u = A5 * x ^ c_in
    u0 = x0 ^ x2 ^ x3 ^ 1;
    u1 = x0 ^ x1 ^ x4;
    u2 = x1 ^ x2 ^ x3 ^ 1;
    u3 = x0 ^ x3 ^ x4;
    u4 = x1 ^ x2 ^ x4 ^ 1;
    // Parallel depth-1 5-AND nonlinear bijection (Keccak chi_5 core)
    v0 = u0 ^ (!u1 & u2);        // AND #1, depth 1
    v1 = u1 ^ (!u2 & u3);        // AND #2, depth 1
    v2 = u2 ^ (!u3 & u4);        // AND #3, depth 1
    v3 = u3 ^ (!u4 & u0);        // AND #4, depth 1
    v4 = u4 ^ (!u0 & u1);        // AND #5, depth 1
    // Hidden output affine transform y = B5 * v ^ c_out
    y0 = v0 ^ v1 ^ v3;
    y1 = v1 ^ v2 ^ v4;
    y2 = v0 ^ v2 ^ v4 ^ 1;
    y3 = v0 ^ v1 ^ v4;
    y4 = v2 ^ v3 ^ v4 ^ 1;
}
""".strip(),
}


# ---------------------------------------------------------------------------
# Lookup, Prompt Construction, Evaluation & Self-Verification
# ---------------------------------------------------------------------------


def get_synth_task(task_id: str) -> MPCTask:
    """Return an `MPCTask` by its unique ID."""
    for task in SYNTH_TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown PotetoMPC synthesis task id: {task_id!r}")


def build_synth_prompt(task: MPCTask) -> str:
    """Build a self-contained synthesis prompt including the 1-page spec and task budgets."""
    in_sig = ", ".join(task.input_names)
    out_sig = (
        task.output_names[0]
        if len(task.output_names) == 1
        else f"({', '.join(task.output_names)})"
    )
    depth_line = (
        f"- Multiplicative depth budget: `max_depth = {task.max_depth}` (circuit `and_depth <= {task.max_depth}`)"
        if task.max_depth is not None
        else "- Multiplicative depth budget: unrestricted (only `max_and` is bounded)"
    )
    return (
        f"{POTETOMPC_SPEC}\n\n"
        f"## Synthesis Task: {task.title} (`{task.id}`)\n\n"
        f"- Required signature: `circuit solve({in_sig}) -> {out_sig}`\n"
        f"- Multiplicative complexity budget: `max_and = {task.max_and}` (circuit `and_count <= {task.max_and}`)\n"
        f"{depth_line}\n"
        f"- Verification: exhaustive across all `2^{task.num_inputs} = {1 << task.num_inputs}` input combinations\n\n"
        f"{task.description}\n\n"
        "Output ONLY valid PotetoMPC source code defining `circuit solve(...) -> ... { ... }` "
        "inside a single fenced code block (```potetompc ... ```)."
    )


def evaluate_synth(task_id: str, source: str) -> dict[str, Any]:
    """Evaluate a candidate PotetoMPC source string against 100% of 2^n truth-table inputs."""
    task = get_synth_task(task_id)
    return mpc.evaluate_truth_table(
        source=source,
        expected_table=task.truth_table,
        num_inputs=task.num_inputs,
        num_outputs=task.num_outputs,
        circuit_name="solve",
        max_and=task.max_and,
        max_depth=task.max_depth,
    )


def verify_all() -> dict[str, dict[str, Any]]:
    """Verify all 6 synthesis reference solutions and both spec worked examples."""
    report: dict[str, dict[str, Any]] = {}

    for name, source, table, n_in, n_out, max_and, max_depth in SPEC_WORKED_EXAMPLES:
        res = mpc.evaluate_truth_table(
            source=source,
            expected_table=table,
            num_inputs=n_in,
            num_outputs=n_out,
            circuit_name="solve",
            max_and=max_and,
            max_depth=max_depth,
        )
        report[name] = {
            "kind": "worked_example",
            "passed": bool(res["passed"]),
            "num_passed": res["num_passed"],
            "num_total": res["num_total"],
            "and_count": res["and_count"],
            "and_depth": res["and_depth"],
            "xor_count": res["xor_count"],
            "error_type": res["error_type"],
            "error_message": res["error_message"],
        }

    for task in SYNTH_TASKS:
        source = REFERENCE_SOLUTIONS[task.id]
        res = evaluate_synth(task.id, source)
        degs = mpc.sbox_output_degrees(task.truth_table, task.num_inputs, task.num_outputs)
        nlr = mpc.sbox_nonlinear_rank(task.truth_table, task.num_inputs, task.num_outputs)
        report[task.id] = {
            "kind": "synthesis",
            "passed": bool(res["passed"]),
            "num_passed": res["num_passed"],
            "num_total": res["num_total"],
            "and_count": res["and_count"],
            "max_and": task.max_and,
            "and_depth": res["and_depth"],
            "max_depth": task.max_depth,
            "xor_count": res["xor_count"],
            "output_degrees": degs,
            "nonlinear_rank": nlr,
            "is_bijection": (
                mpc.is_bijection(task.truth_table, task.num_inputs)
                if task.num_inputs == task.num_outputs
                else None
            ),
            "error_type": res["error_type"],
            "error_message": res["error_message"],
        }

    return report


__all__ = [
    "LANGUAGE_NAME",
    "POTETOMPC_SPEC",
    "LANGUAGE_SPEC",
    "SPEC_WORKED_EXAMPLES",
    "MPCTask",
    "SYNTH_TASKS",
    "REFERENCE_SOLUTIONS",
    "get_synth_task",
    "build_synth_prompt",
    "evaluate_synth",
    "verify_all",
]
