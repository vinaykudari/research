"""Study 03 ApexReal-Bench — Pillar 2 (`apex_mpc_synth`) & Pillar 4 (`apex_tile_synth`).

Built directly on top of the verified `languages/potetompc.py` (Free-XOR MPC / FHE
multiplicative-complexity-minimal Boolean circuit verifier) and `languages/potetotile.py`
(Winfree aTAM tau=2 2D cooperative DNA tile self-assembly verifier) without modifying
any existing language modules.

Pillar 2 — `MPC_SYNTH_TASKS` (`ma01`..`ma06`, 6 non-decomposable FHE/MPC optimal-AND tasks):
  1. `ma01_gf16_inverse_5and_d3`        : 4->4, max_and=5, max_depth=3 (GF(2^4) inverse anchor)
  2. `ma02_scrambled_gf16_inv_5and_d3`  : 4->4, max_and=5, max_depth=3 (opaque rank-4 deg-3 S-box)
  3. `ma03_scrambled_5bit_deg3_5and`    : 5->5, max_and=5              (opaque 5-bit deg-3 S-box)
  4. `ma04_scrambled_5bit_deg4_6and_d3` : 5->5, max_and=6, max_depth=3 (opaque 5-bit deg-4 rank-5 S-box)
  5. `ma05_scrambled_6bit_chi3x2_6and_d1`: 6->6, max_and=6, max_depth=1 (opaque 6-bit depth-1 S-box)
  6. `ma06_scrambled_6bit_deg3_6and`    : 6->6, max_and=6              (opaque 6-bit deg>=4 rank-6 S-box)

Pillar 4 — `TILE_SYNTH_TASKS` (`ta01`..`ta06`, 6 ultra-hard 2D cooperative DNA tile tasks):
  1. `ta01_binary_counter_exact_halt`       : max_tile_types=16 (reuses `pt02` anchor)
  2. `ta02_boustrophedon_bit_sort_crystal`  : max_tile_types=22 (reuses `pt03` anchor)
  3. `ta03_2d_palindrome_crystal`           : max_tile_types=28 (reuses `pt05` anchor)
  4. `ta04_2d_bit_reversal_crystal`         : max_tile_types=36 (ref=34, strictly in 0 <= x < N)
  5. `ta05_2d_rule30_chaotic_crystal`       : max_tile_types=24 (ref=22, non-collapsing 4-fn Rule 30)
  6. `ta06_2d_ratio_2to1_crystal`           : max_tile_types=32 (ref=30, non-regular `#1 == 2*#0`)

Exports:
  - `POTETOMPC_SPEC`, `POTETOTILE_SPEC`, `MPCTask`, `TileTask`
  - `MPC_SYNTH_TASKS`, `TILE_SYNTH_TASKS`
  - `MPC_REFERENCE_SOLUTIONS`, `TILE_REFERENCE_SOLUTIONS`
  - `get_mpc_task`, `get_tile_task`
  - `build_mpc_prompt`, `build_tile_prompt`
  - `evaluate_mpc`, `evaluate_tile`, `verify_all`
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks import lang10_mpc as l10
from benchmarks import lang11_tile as l11
from benchmarks.lang10_mpc import MPCTask, POTETOMPC_SPEC, _format_sbox_table, _mat_vec_f2
from benchmarks.lang11_tile import POTETOTILE_SPEC, SynthTask as TileTask
from languages import potetompc as mpc
from languages import potetotile as pt


# ===========================================================================
# PART 1: PILLAR 2 — `MPC_SYNTH_TASKS` (`ma01` .. `ma06`)
# ===========================================================================

# ---------------------------------------------------------------------------
# Private Deterministic Mathematical Builders (NEVER leaked in prompts!)
# ---------------------------------------------------------------------------

# ma01: Exact reuse of GF(2^4) multiplicative inverse (mpc04 anchor)
_TT_MA01: tuple[int, ...] = l10._TT_MPC04

# ma02: Fresh dense invertible A4, B4 in GL(4, F_2) + nonzero affine constants
# sandwiching GF(2^4) inverse. Bijection, deg=[3,3,3,3], nlr=4, deg3_rank=4
# (provably impossible in <= 4 AND gates!), max_DDT=4, 0 fixed points.
_MA02_A4: tuple[int, ...] = (0b0111, 0b0101, 0b1101, 0b1110)
_MA02_B4: tuple[int, ...] = (0b0111, 0b0101, 0b1101, 0b1011)
_MA02_CIN: int = 0b1001
_MA02_COUT: int = 0b1101


def _build_ma02_table() -> tuple[int, ...]:
    return tuple(
        _mat_vec_f2(_MA02_B4, _TT_MA01[_mat_vec_f2(_MA02_A4, x, 4) ^ _MA02_CIN], 4) ^ _MA02_COUT
        for x in range(16)
    )


# ma03: 5-bit 5-AND pure degree-3 bijective core (d3r=4, nlr=5, max_DDT=8)
# sandwiched between dense A5, B5 in GL(5, F_2) + nonzero affine constants.
# All 5 outputs exact degree 3, nlr=5, 0 fixed points, all 5 inputs active per bit.
_MA03_A5: tuple[int, ...] = (0b01101, 0b10111, 0b11011, 0b11001, 0b11110)
_MA03_B5: tuple[int, ...] = (0b10011, 0b11110, 0b11101, 0b11011, 0b00111)
_MA03_CIN: int = 0b01011
_MA03_COUT: int = 0b01111


def _ma03_core(u: int) -> int:
    u0, u1, u2, u3, u4 = ((u >> (4 - i)) & 1 for i in range(5))
    v0 = u0 ^ (u1 & u2)
    v1 = u1 ^ ((v0 ^ u3) & (u3 ^ u4))
    v2 = u2 ^ (u4 & v0)
    v3 = u3 ^ ((v1 ^ u4) & (v2 ^ u4))
    v4 = u4 ^ ((v0 ^ v1) & (v1 ^ v3))
    return (v0 << 4) | (v1 << 3) | (v2 << 2) | (v3 << 1) | v4


def _build_ma03_table() -> tuple[int, ...]:
    return tuple(
        _mat_vec_f2(_MA03_B5, _ma03_core(_mat_vec_f2(_MA03_A5, x, 5) ^ _MA03_CIN), 5) ^ _MA03_COUT
        for x in range(32)
    )


# ma04: 5-bit 6-AND depth-3 bijective core with d3r=5 (provably impossible in <= 5 ANDs!),
# d4r=2, max_DDT=8, sandwiched between dense A5, B5 in GL(5, F_2) + nonzero constants.
# All 5 outputs full algebraic degree 4, nlr=5, d3r=5, 0 fixed points, all 5 inputs active.
_MA04_A5: tuple[int, ...] = (0b01011, 0b10011, 0b11101, 0b11100, 0b00111)
_MA04_B5: tuple[int, ...] = (0b01111, 0b11011, 0b11100, 0b10111, 0b01110)
_MA04_CIN: int = 0b01010
_MA04_COUT: int = 0b00011


def _ma04_core(u: int) -> int:
    u0, u1, u2, u3, u4 = ((u >> (4 - i)) & 1 for i in range(5))
    w0 = u0 ^ (u1 & u2)
    v1 = u1 ^ ((w0 ^ u2) & (u3 ^ u4))
    v2 = u2 ^ ((w0 ^ u4) & u3)
    v3 = u3 ^ (v2 & u4)
    v4 = u4 ^ (w0 & v1)
    v0 = w0 ^ (v2 & (v1 ^ v2))
    return (v0 << 4) | (v1 << 3) | (v2 << 2) | (v3 << 1) | v4


def _build_ma04_table() -> tuple[int, ...]:
    return tuple(
        _mat_vec_f2(_MA04_B5, _ma04_core(_mat_vec_f2(_MA04_A5, x, 5) ^ _MA04_CIN), 5) ^ _MA04_COUT
        for x in range(32)
    )


# ma05: 6-bit 6-AND depth-1 bijective core (parallel 3-bit chi_3 x chi_3) sandwiched
# between dense A6, B6 in GL(6, F_2) + nonzero constants.
# Bijection, all 6 outputs exact degree 2 (8..12 quadratic monomials each), nlr=6, 0 fixed points.
_MA05_A6: tuple[int, ...] = (0b011010, 0b101010, 0b111100, 0b101101, 0b001111, 0b010011)
_MA05_B6: tuple[int, ...] = (0b101100, 0b100011, 0b011010, 0b110100, 0b011011, 0b011101)
_MA05_CIN: int = 0b010111
_MA05_COUT: int = 0b101101


def _ma05_core(u: int) -> int:
    b = [(u >> (5 - i)) & 1 for i in range(6)]
    o = [
        b[0] ^ ((b[1] ^ 1) & b[2]),
        b[1] ^ ((b[2] ^ 1) & b[0]),
        b[2] ^ ((b[0] ^ 1) & b[1]),
        b[3] ^ ((b[4] ^ 1) & b[5]),
        b[4] ^ ((b[5] ^ 1) & b[3]),
        b[5] ^ ((b[3] ^ 1) & b[4]),
    ]
    return sum(o[i] << (5 - i) for i in range(6))


def _build_ma05_table() -> tuple[int, ...]:
    return tuple(
        _mat_vec_f2(_MA05_B6, _ma05_core(_mat_vec_f2(_MA05_A6, x, 6) ^ _MA05_CIN), 6) ^ _MA05_COUT
        for x in range(64)
    )


# ma06: 6-bit 6-AND high-degree bijective core (d3r=5, d4r=3, nlr=6) sandwiched
# between dense A6, B6 in GL(6, F_2) + nonzero constants.
# Bijection, all 6 outputs degree >= 4 (>= 3), nlr=6, 0 fixed points, all 6 inputs active.
_MA06_A6: tuple[int, ...] = (0b110010, 0b011011, 0b011101, 0b101101, 0b100011, 0b100110)
_MA06_B6: tuple[int, ...] = (0b110011, 0b011101, 0b101100, 0b111100, 0b011110, 0b100111)
_MA06_CIN: int = 0b111010
_MA06_COUT: int = 0b111100


def _ma06_core(u: int) -> int:
    u0, u1, u2, u3, u4, u5 = ((u >> (5 - i)) & 1 for i in range(6))
    v0 = u0 ^ (u1 & u2)
    v1 = u1 ^ ((u2 ^ u3) & v0)
    v2 = u2 ^ ((v0 ^ u5) & u5)
    v3 = u3 ^ (v1 & u4)
    v4 = u4 ^ (v1 & u5)
    v5 = u5 ^ ((v0 ^ v4) & (v3 ^ v4))
    return (v0 << 5) | (v1 << 4) | (v2 << 3) | (v3 << 2) | (v4 << 1) | v5


def _build_ma06_table() -> tuple[int, ...]:
    return tuple(
        _mat_vec_f2(_MA06_B6, _ma06_core(_mat_vec_f2(_MA06_A6, x, 6) ^ _MA06_CIN), 6) ^ _MA06_COUT
        for x in range(64)
    )


_TT_MA02: tuple[int, ...] = _build_ma02_table()
_TT_MA03: tuple[int, ...] = _build_ma03_table()
_TT_MA04: tuple[int, ...] = _build_ma04_table()
_TT_MA05: tuple[int, ...] = _build_ma05_table()
_TT_MA06: tuple[int, ...] = _build_ma06_table()


# ---------------------------------------------------------------------------
# 6 Apex MPC Synthesis Tasks (`ma01` .. `ma06`)
# ---------------------------------------------------------------------------

_MPC04_TASK = l10.get_synth_task("mpc04_gf16_inverse_sbox_5and_d3")

MPC_SYNTH_TASKS: tuple[MPCTask, ...] = (
    MPCTask(
        id="ma01_gf16_inverse_5and_d3",
        title=_MPC04_TASK.title,
        num_inputs=_MPC04_TASK.num_inputs,
        num_outputs=_MPC04_TASK.num_outputs,
        max_and=_MPC04_TASK.max_and,
        max_depth=_MPC04_TASK.max_depth,
        description=_MPC04_TASK.description,
        truth_table=_TT_MA01,
        input_names=_MPC04_TASK.input_names,
        output_names=_MPC04_TASK.output_names,
    ),
    MPCTask(
        id="ma02_scrambled_gf16_inv_5and_d3",
        title="Optimal 5-AND Depth-3 Synthesis of an Opaque 4-Bit Rank-4 Degree-3 S-Box",
        num_inputs=4,
        num_outputs=4,
        max_and=5,
        max_depth=3,
        description=(
            "Synthesize the 4-bit nonlinear bijective S-box `S_apex4: {0,1}^4 -> {0,1}^4` "
            "defined exclusively by the 16-entry big-endian truth table below.\n\n"
            "- Signature: `circuit solve(x0, x1, x2, x3) -> (y0, y1, y2, y3)`\n"
            "- Strict budget: **`and_count <= 5`** AND **`and_depth <= 3`**.\n"
            "  All four output bits have linearly independent algebraic degree-3 components "
            "(proving `and_count >= 5` is mathematically required; no 4-AND circuit exists) "
            "and depend on all four inputs.\n\n"
            "### Exact 16-Entry Truth Table\n"
            f"{_format_sbox_table(_TT_MA02, 4, 4, 'S_apex4')}"
        ),
        truth_table=_TT_MA02,
        input_names=("x0", "x1", "x2", "x3"),
        output_names=("y0", "y1", "y2", "y3"),
    ),
    MPCTask(
        id="ma03_scrambled_5bit_deg3_5and",
        title="Optimal 5-AND Synthesis of an Opaque 5-Bit Degree-3 Bijective S-Box",
        num_inputs=5,
        num_outputs=5,
        max_and=5,
        max_depth=None,
        description=(
            "Synthesize the 5-bit nonlinear bijective S-box `S_apex5a: {0,1}^5 -> {0,1}^5` "
            "defined exclusively by the 32-entry big-endian truth table below.\n\n"
            "- Signature: `circuit solve(x0, x1, x2, x3, x4) -> (y0, y1, y2, y3, y4)`\n"
            "- Strict budget: **`and_count <= 5`** (exact optimal multiplicative complexity; "
            "all five output bits have full algebraic degree `3`, full nonlinear rank `5`, "
            "and depend on all five inputs).\n\n"
            "### Exact 32-Entry Truth Table\n"
            f"{_format_sbox_table(_TT_MA03, 5, 5, 'S_apex5a')}"
        ),
        truth_table=_TT_MA03,
        input_names=("x0", "x1", "x2", "x3", "x4"),
        output_names=("y0", "y1", "y2", "y3", "y4"),
    ),
    MPCTask(
        id="ma04_scrambled_5bit_deg4_6and_d3",
        title="Optimal 6-AND Depth-3 Synthesis of an Opaque 5-Bit Degree-4 Bijective S-Box",
        num_inputs=5,
        num_outputs=5,
        max_and=6,
        max_depth=3,
        description=(
            "Synthesize the 5-bit nonlinear bijective S-box `S_apex5b: {0,1}^5 -> {0,1}^5` "
            "defined exclusively by the 32-entry big-endian truth table below.\n\n"
            "- Signature: `circuit solve(x0, x1, x2, x3, x4) -> (y0, y1, y2, y3, y4)`\n"
            "- Strict budget: **`and_count <= 6`** AND **`and_depth <= 3`**.\n"
            "  All five output bits have full algebraic degree `4` and linearly independent "
            "degree >= 3 components (proving `and_count >= 6` is mathematically required; "
            "no 5-AND circuit exists), and every output depends on all five inputs.\n\n"
            "### Exact 32-Entry Truth Table\n"
            f"{_format_sbox_table(_TT_MA04, 5, 5, 'S_apex5b')}"
        ),
        truth_table=_TT_MA04,
        input_names=("x0", "x1", "x2", "x3", "x4"),
        output_names=("y0", "y1", "y2", "y3", "y4"),
    ),
    MPCTask(
        id="ma05_scrambled_6bit_chi3x2_6and_d1",
        title="Depth-1 FHE Optimal 6-AND Synthesis of an Opaque 6-Bit Bijective S-Box",
        num_inputs=6,
        num_outputs=6,
        max_and=6,
        max_depth=1,
        description=(
            "Synthesize the 6-bit nonlinear bijective FHE S-box `S_apex6a: {0,1}^6 -> {0,1}^6` "
            "defined exclusively by the 64-entry big-endian truth table below.\n\n"
            "- Signature: `circuit solve(x0, x1, x2, x3, x4, x5) -> (y0, y1, y2, y3, y4, y5)`\n"
            "- Strict budget: **`and_count <= 6`** AND **`and_depth <= 1`** (single multiplicative "
            "layer: all 6 `AND` gates must execute in parallel on affine functions of the inputs, "
            "and all 6 outputs must be affine combinations of the inputs and those 6 `AND` outputs).\n\n"
            "### Exact 64-Entry Truth Table\n"
            f"{_format_sbox_table(_TT_MA05, 6, 6, 'S_apex6a')}"
        ),
        truth_table=_TT_MA05,
        input_names=("x0", "x1", "x2", "x3", "x4", "x5"),
        output_names=("y0", "y1", "y2", "y3", "y4", "y5"),
    ),
    MPCTask(
        id="ma06_scrambled_6bit_deg3_6and",
        title="Optimal 6-AND Synthesis of an Opaque 6-Bit High-Degree Bijective S-Box",
        num_inputs=6,
        num_outputs=6,
        max_and=6,
        max_depth=None,
        description=(
            "Synthesize the 6-bit nonlinear bijective S-box `S_apex6b: {0,1}^6 -> {0,1}^6` "
            "defined exclusively by the 64-entry big-endian truth table below.\n\n"
            "- Signature: `circuit solve(x0, x1, x2, x3, x4, x5) -> (y0, y1, y2, y3, y4, y5)`\n"
            "- Strict budget: **`and_count <= 6`** (exact optimal multiplicative complexity; "
            "all six output bits have algebraic degree `>= 4`, full nonlinear rank `6`, "
            "and depend on all six inputs).\n\n"
            "### Exact 64-Entry Truth Table\n"
            f"{_format_sbox_table(_TT_MA06, 6, 6, 'S_apex6b')}"
        ),
        truth_table=_TT_MA06,
        input_names=("x0", "x1", "x2", "x3", "x4", "x5"),
        output_names=("y0", "y1", "y2", "y3", "y4", "y5"),
    ),
)


# ---------------------------------------------------------------------------
# 100% Verified PotetoMPC Reference Solutions (`ma01` .. `ma06`)
# ---------------------------------------------------------------------------

MPC_REFERENCE_SOLUTIONS: dict[str, str] = {
    # ma01: GF(2^4) inverse — 5 ANDs, depth 3
    "ma01_gf16_inverse_5and_d3": l10.REFERENCE_SOLUTIONS["mpc04_gf16_inverse_sbox_5and_d3"],
    # ma02: Affine-scrambled GF(2^4) inverse — 5 ANDs, depth 3
    "ma02_scrambled_gf16_inv_5and_d3": """\
circuit solve(x0, x1, x2, x3) -> (y0, y1, y2, y3) {
    // Hidden input affine layer: u = A4 * x ^ c_in
    u0 = x1 ^ x2 ^ x3 ^ 1;
    u1 = x1 ^ x3;
    u2 = x0 ^ x1 ^ x3;
    u3 = x0 ^ x1 ^ x2 ^ 1;
    // 5-AND depth-3 GF(2^4) multiplicative inverse core
    m0 = u0 & u1;                                 // AND #1, depth 1
    m1 = u3 & (u0 ^ u1 ^ u2 ^ m0);                // AND #2, depth 2
    m2 = (u0 ^ u1 ^ u2 ^ u3) & (u1 ^ u2 ^ m0);    // AND #3, depth 2
    m3 = (u1 ^ u2) & (u0 ^ u1 ^ m0 ^ m1 ^ m2);    // AND #4, depth 3
    m4 = (u0 ^ u1 ^ u3) & (u0 ^ m0 ^ m1);         // AND #5, depth 3
    v0 = u0 ^ m1 ^ m2;
    v1 = u0 ^ u1 ^ m1;
    v2 = u0 ^ u1 ^ m2 ^ m3;
    v3 = u1 ^ u3 ^ m1 ^ m3 ^ m4;
    // Hidden output affine layer: y = B4 * v ^ c_out
    y0 = v1 ^ v2 ^ v3 ^ 1;
    y1 = v1 ^ v3 ^ 1;
    y2 = v0 ^ v1 ^ v3;
    y3 = v0 ^ v2 ^ v3 ^ 1;
}""",
    # ma03: Affine-scrambled 5-bit pure deg-3 5-AND bijection — 5 ANDs, depth 4
    "ma03_scrambled_5bit_deg3_5and": """\
circuit solve(x0, x1, x2, x3, x4) -> (y0, y1, y2, y3, y4) {
    // Hidden input affine layer: u = A5 * x ^ c_in
    u0 = x1 ^ x2 ^ x4;
    u1 = x0 ^ x2 ^ x3 ^ x4 ^ 1;
    u2 = x0 ^ x1 ^ x3 ^ x4;
    u3 = x0 ^ x1 ^ x4 ^ 1;
    u4 = x0 ^ x1 ^ x2 ^ x3 ^ 1;
    // 5-AND degree-3 bijective core
    v0 = u0 ^ (u1 & u2);                          // AND #1, depth 1
    v1 = u1 ^ ((v0 ^ u3) & (u3 ^ u4));            // AND #2, depth 2
    v2 = u2 ^ (u4 & v0);                          // AND #3, depth 2
    v3 = u3 ^ ((v1 ^ u4) & (v2 ^ u4));            // AND #4, depth 3
    v4 = u4 ^ ((v0 ^ v1) & (v1 ^ v3));            // AND #5, depth 4
    // Hidden output affine layer: y = B5 * v ^ c_out
    y0 = v0 ^ v3 ^ v4;
    y1 = v0 ^ v1 ^ v2 ^ v3 ^ 1;
    y2 = v0 ^ v1 ^ v2 ^ v4 ^ 1;
    y3 = v0 ^ v1 ^ v3 ^ v4 ^ 1;
    y4 = v2 ^ v3 ^ v4 ^ 1;
}""",
    # ma04: Affine-scrambled 5-bit deg-4 rank-5 6-AND depth-3 bijection — 6 ANDs, depth 3
    "ma04_scrambled_5bit_deg4_6and_d3": """\
circuit solve(x0, x1, x2, x3, x4) -> (y0, y1, y2, y3, y4) {
    // Hidden input affine layer: u = A5 * x ^ c_in
    u0 = x1 ^ x3 ^ x4;
    u1 = x0 ^ x3 ^ x4 ^ 1;
    u2 = x0 ^ x1 ^ x2 ^ x4;
    u3 = x0 ^ x1 ^ x2 ^ 1;
    u4 = x2 ^ x3 ^ x4;
    // 6-AND depth-3 bijective core (deg_ge_3_rank = 5 => provably impossible in <= 5 ANDs)
    w0 = u0 ^ (u1 & u2);                          // AND #1, depth 1
    v1 = u1 ^ ((w0 ^ u2) & (u3 ^ u4));            // AND #2, depth 2
    v2 = u2 ^ ((w0 ^ u4) & u3);                   // AND #3, depth 2
    v3 = u3 ^ (v2 & u4);                          // AND #4, depth 3
    v4 = u4 ^ (w0 & v1);                          // AND #5, depth 3
    v0 = w0 ^ (v2 & (v1 ^ v2));                   // AND #6, depth 3
    // Hidden output affine layer: y = B5 * v ^ c_out
    y0 = v1 ^ v2 ^ v3 ^ v4;
    y1 = v0 ^ v1 ^ v3 ^ v4;
    y2 = v0 ^ v1 ^ v2;
    y3 = v0 ^ v2 ^ v3 ^ v4 ^ 1;
    y4 = v1 ^ v2 ^ v3 ^ 1;
}""",
    # ma05: Affine-scrambled 6-bit depth-1 chi3 x chi3 bijection — 6 ANDs, depth 1
    "ma05_scrambled_6bit_chi3x2_6and_d1": """\
circuit solve(x0, x1, x2, x3, x4, x5) -> (y0, y1, y2, y3, y4, y5) {
    // Hidden input affine layer: u = A6 * x ^ c_in
    u0 = x1 ^ x2 ^ x4;
    u1 = x0 ^ x2 ^ x4 ^ 1;
    u2 = x0 ^ x1 ^ x2 ^ x3;
    u3 = x0 ^ x2 ^ x3 ^ x5 ^ 1;
    u4 = x2 ^ x3 ^ x4 ^ x5 ^ 1;
    u5 = x1 ^ x4 ^ x5 ^ 1;
    // 6 parallel depth-1 ANDs (chi_3 x chi_3 bijection)
    v0 = u0 ^ (!u1 & u2);                         // AND #1, depth 1
    v1 = u1 ^ (!u2 & u0);                         // AND #2, depth 1
    v2 = u2 ^ (!u0 & u1);                         // AND #3, depth 1
    v3 = u3 ^ (!u4 & u5);                         // AND #4, depth 1
    v4 = u4 ^ (!u5 & u3);                         // AND #5, depth 1
    v5 = u5 ^ (!u3 & u4);                         // AND #6, depth 1
    // Hidden output affine layer: y = B6 * v ^ c_out
    y0 = v0 ^ v2 ^ v3 ^ 1;
    y1 = v0 ^ v4 ^ v5;
    y2 = v1 ^ v2 ^ v4 ^ 1;
    y3 = v0 ^ v1 ^ v3 ^ 1;
    y4 = v1 ^ v2 ^ v4 ^ v5;
    y5 = v1 ^ v2 ^ v3 ^ v5 ^ 1;
}""",
    # ma06: Affine-scrambled 6-bit 6-AND high-degree bijection — 6 ANDs, depth 4
    "ma06_scrambled_6bit_deg3_6and": """\
circuit solve(x0, x1, x2, x3, x4, x5) -> (y0, y1, y2, y3, y4, y5) {
    // Hidden input affine layer: u = A6 * x ^ c_in
    u0 = x0 ^ x1 ^ x4 ^ 1;
    u1 = x1 ^ x2 ^ x4 ^ x5 ^ 1;
    u2 = x1 ^ x2 ^ x3 ^ x5 ^ 1;
    u3 = x0 ^ x2 ^ x3 ^ x5;
    u4 = x0 ^ x4 ^ x5 ^ 1;
    u5 = x0 ^ x3 ^ x4;
    // 6-AND high-degree bijective core (d3r = 5, d4r = 3, nlr = 6)
    v0 = u0 ^ (u1 & u2);                          // AND #1, depth 1
    v1 = u1 ^ ((u2 ^ u3) & v0);                   // AND #2, depth 2
    v2 = u2 ^ ((v0 ^ u5) & u5);                   // AND #3, depth 2
    v3 = u3 ^ (v1 & u4);                          // AND #4, depth 3
    v4 = u4 ^ (v1 & u5);                          // AND #5, depth 3
    v5 = u5 ^ ((v0 ^ v4) & (v3 ^ v4));            // AND #6, depth 4
    // Hidden output affine layer: y = B6 * v ^ c_out
    y0 = v0 ^ v1 ^ v4 ^ v5 ^ 1;
    y1 = v1 ^ v2 ^ v3 ^ v5 ^ 1;
    y2 = v0 ^ v2 ^ v3 ^ 1;
    y3 = v0 ^ v1 ^ v2 ^ v3 ^ 1;
    y4 = v1 ^ v2 ^ v3 ^ v4;
    y5 = v0 ^ v3 ^ v4 ^ v5;
}""",
}


# ===========================================================================
# PART 2: PILLAR 4 — `TILE_SYNTH_TASKS` (`ta01` .. `ta06`)
# ===========================================================================

# ---------------------------------------------------------------------------
# Seed Builders, Oracles & Checkers for `ta04`, `ta05`, `ta06`
# ---------------------------------------------------------------------------


def _check_ta04_reversal(
    res: pt.SimulationResult,
    seed: pt.SeedAssembly,
    expected_reversed: str,
) -> tuple[bool, Any, str | None]:
    n = len(expected_reversed)
    max_height = 2 * n + 2
    bad_coords = [pos for pos in res.assembly if not (0 <= pos[0] < n and pos[1] >= 0)]
    if bad_coords:
        return (
            False,
            {"out_of_bounds": sorted(bad_coords)[:8]},
            f"Tiles placed outside 0 <= x < {n}, y >= 0: {sorted(bad_coords)[:8]}",
        )
    if res.height > max_height:
        return (
            False,
            {"height": res.height, "max_height": max_height},
            f"Crystal height {res.height} exceeds bound 2*N + 2 = {max_height}",
        )
    top_y = res.max_y
    top_row = [
        res.assembly[(x, top_y)].out if (x, top_y) in res.assembly else None
        for x in range(n)
    ]
    if any(ch is None for ch in top_row):
        return (
            False,
            {"top_y": top_y, "top_row": top_row},
            f"Top row y={top_y} has missing tiles across 0..{n - 1}: {top_row}",
        )
    actual_str = "".join(str(ch) for ch in top_row)
    if actual_str != expected_reversed:
        return (
            False,
            {"top_y": top_y, "actual": actual_str},
            f"Top row y={top_y} expected reversed '{expected_reversed}', got '{actual_str}'",
        )
    return True, actual_str, None


def _oracle_rule30_history(bits: str, steps: int) -> list[str]:
    """Pure-Python Rule 30 CA (`next = L ^ (C | R)`) with fixed 0 boundary conditions."""
    cur = [int(c) for c in bits]
    n = len(cur)
    history = [bits]
    for _ in range(steps):
        nxt = [
            (0 if i == 0 else cur[i - 1]) ^ (cur[i] | (0 if i == n - 1 else cur[i + 1]))
            for i in range(n)
        ]
        cur = nxt
        history.append("".join(str(b) for b in cur))
    return history


def _check_ta05_rule30(
    res: pt.SimulationResult,
    seed: pt.SeedAssembly,
    expected_history: list[str],
) -> tuple[bool, Any, str | None]:
    return l11._check_pt06(res, seed, expected_history)


def _check_ta06_ratio2to1(
    res: pt.SimulationResult,
    seed: pt.SeedAssembly,
    expected_verdict: str,
) -> tuple[bool, Any, str | None]:
    n = int(seed.metadata["N"])
    max_height = n + 4
    bad_coords = [pos for pos in res.assembly if not (-1 <= pos[0] <= n and pos[1] >= 0)]
    if bad_coords:
        return (
            False,
            {"out_of_bounds": sorted(bad_coords)[:8]},
            f"Tiles placed outside -1 <= x <= {n}, y >= 0: {sorted(bad_coords)[:8]}",
        )
    if res.max_y < 1:
        return False, {"max_y": res.max_y}, "Crystal failed to grow above seed row y=0"
    if res.height > max_height:
        return (
            False,
            {"height": res.height, "max_height": max_height},
            f"Crystal height {res.height} exceeds bound N + 4 = {max_height}",
        )
    corner = (n, res.max_y)
    tile = res.assembly.get(corner)
    if tile is None:
        return (
            False,
            {"top_right": corner, "actual": None},
            f"Top-right corner {corner} is empty (must hold verdict tile '{expected_verdict}')",
        )
    if tile.out != expected_verdict:
        return (
            False,
            {"top_right": corner, "actual": tile.out},
            f"Top-right corner {corner} expected '{expected_verdict}', got '{tile.out}'",
        )
    return True, tile.out, None


# ---------------------------------------------------------------------------
# 6 Apex Tile Synthesis Tasks (`ta01` .. `ta06`)
# ---------------------------------------------------------------------------

_PT02_TASK = l11.get_synth_task("pt02_binary_counter_exact_halt")
_PT03_TASK = l11.get_synth_task("pt03_boustrophedon_bit_sort_crystal")
_PT05_TASK = l11.get_synth_task("pt05_2d_palindrome_crystal")

TILE_SYNTH_TASKS: tuple[TileTask, ...] = (
    TileTask(
        id="ta01_binary_counter_exact_halt",
        title=_PT02_TASK.title,
        max_tile_types=_PT02_TASK.max_tile_types,
        max_tiles_placed=_PT02_TASK.max_tiles_placed,
        description=_PT02_TASK.description,
        public_tests=_PT02_TASK.public_tests,
        hidden_tests=_PT02_TASK.hidden_tests,
        public_summaries=_PT02_TASK.public_summaries,
        checker=_PT02_TASK.checker,
    ),
    TileTask(
        id="ta02_boustrophedon_bit_sort_crystal",
        title=_PT03_TASK.title,
        max_tile_types=_PT03_TASK.max_tile_types,
        max_tiles_placed=_PT03_TASK.max_tiles_placed,
        description=_PT03_TASK.description,
        public_tests=_PT03_TASK.public_tests,
        hidden_tests=_PT03_TASK.hidden_tests,
        public_summaries=_PT03_TASK.public_summaries,
        checker=_PT03_TASK.checker,
    ),
    TileTask(
        id="ta03_2d_palindrome_crystal",
        title=_PT05_TASK.title,
        max_tile_types=_PT05_TASK.max_tile_types,
        max_tiles_placed=_PT05_TASK.max_tiles_placed,
        description=_PT05_TASK.description,
        public_tests=_PT05_TASK.public_tests,
        hidden_tests=_PT05_TASK.hidden_tests,
        public_summaries=_PT05_TASK.public_summaries,
        checker=_PT05_TASK.checker,
    ),
    TileTask(
        id="ta04_2d_bit_reversal_crystal",
        title="2D Cooperative DNA Bit-Reversal Crystal",
        max_tile_types=36,
        max_tiles_placed=500,
        description=(
            "Given an arbitrary `N`-bit seed string `s = s[0]..s[N - 1]` in `{0, 1}^N` "
            "(`N in {3, 4, 5, 6, 7}`) along `(0, 0) .. (N - 1, 0)` with exposed North glues:\n"
            "- `(0, 0)`: `N: L0` or `L1` (**strength 2**), `[out: 0]` or `[out: 1]`\n"
            "- `(x, 0)` for `1 <= x <= N - 2`: `N: b0` or `b1` (strength 1), `[out: 0]` / `[out: 1]`\n"
            "- `(N - 1, 0)`: `N: R0` or `R1` (strength 1), `[out: 0]` / `[out: 1]`\n\n"
            "Assemble a bounded, deterministic, 100% confluent 2D crystal strictly within "
            "`0 <= x < N`, `y >= 0`, with total height `max_y + 1 <= 2*N + 2`, that halts "
            "cleanly with its **TOP ROW** `y = max_y` completely filled across `x = 0 .. N - 1` "
            "and whose `[out: 0]` / `[out: 1]` labels read the exact reversed string "
            "`s[N - 1]..s[0]`."
        ),
        public_tests=(
            (l11._make_pt03_seed("100"), "001"),
            (l11._make_pt03_seed("1011"), "1101"),
        ),
        hidden_tests=(
            (l11._make_pt03_seed("0011"), "1100"),
            (l11._make_pt03_seed("11010"), "01011"),
            (l11._make_pt03_seed("100110"), "011001"),
            (l11._make_pt03_seed("101101"), "101101"),
            (l11._make_pt03_seed("1101001"), "1001011"),
        ),
        public_summaries=(
            "`N = 3, s = '100'` -> top row `y = max_y` reads `'001'` (`height <= 8`).",
            "`N = 4, s = '1011'` -> top row `y = max_y` reads `'1101'` (`height <= 10`).",
        ),
        checker=_check_ta04_reversal,
    ),
    TileTask(
        id="ta05_2d_rule30_chaotic_crystal",
        title="2D Rule 30 Chaotic Cellular Automaton Crystal (T Exact Steps)",
        max_tile_types=24,
        max_tiles_placed=500,
        description=(
            "Given an **L-shaped seed** encoding an `N`-bit initial state `s in {0, 1}^N` "
            "(`N in {4, 5, 6, 7}`) and an exact step count `T in {3, 4, 5, 6}` "
            "(`2 rows per CA step`, total crystal height `2*T + 1`):\n"
            "- Corner `(-1, 0)`: all glues `_`, `[out: B]`\n"
            "- South row `(0, 0) .. (N - 2, 0)`: `N: b0` or `b1` (strength 1), `[out: 0]` / `[out: 1]`\n"
            "- South-right `(N - 1, 0)`: `N: R0` or `R1` (strength 1), `[out: 0]` / `[out: 1]`\n"
            "- West step markers for `k = 1 .. T`:\n"
            "  - `(-1, 2*k - 1)` (odd row): `E: step` (**strength 1** — cooperative nucleation!), `[out: B]`\n"
            "  - `(-1, 2*k)` (even row): all glues `_`, `[out: B]`\n\n"
            "Simulate **Rule 30** (`next = L ^ (C | R)`, i.e. "
            "`111->0, 110->0, 101->0, 100->1, 011->1, 010->1, 001->1, 000->0`) "
            "with **fixed `0` boundary conditions** outside `0 .. N - 1` for exactly `T` steps "
            "using 2 rows per step (odd row `2*k - 1` bundles left+center; even row `2*k` "
            "computes step `k`). Notice that all four `(L, C)` pairs yield distinct functions "
            "of `R` (`id`, `1`, `not`, `0`), and all four `(next, old_C)` pairs occur at `R = 0`. "
            "The terminal crystal MUST occupy **EXACTLY** the rectangle "
            "`0 <= x < N, 0 <= y <= 2*T` (plus the West seed column `(-1, 0..2*T)`) with ZERO "
            "overgrowth above `y = 2*T`, and for EVERY `k = 0 .. T`, row `y = 2*k` across "
            "`x = 0 .. N - 1` MUST output `[out: 0]` / `[out: 1]` equal to Rule 30 step `k`."
        ),
        public_tests=(
            (l11._make_pt06_seed("0010", 3), _oracle_rule30_history("0010", 3)),
            (l11._make_pt06_seed("01001", 3), _oracle_rule30_history("01001", 3)),
        ),
        hidden_tests=(
            (l11._make_pt06_seed("1001", 4), _oracle_rule30_history("1001", 4)),
            (l11._make_pt06_seed("00100", 4), _oracle_rule30_history("00100", 4)),
            (l11._make_pt06_seed("101010", 5), _oracle_rule30_history("101010", 5)),
            (l11._make_pt06_seed("000100", 6), _oracle_rule30_history("000100", 6)),
            (l11._make_pt06_seed("1001011", 6), _oracle_rule30_history("1001011", 6)),
        ),
        public_summaries=(
            "`N = 4, T = 3, s = '0010'` -> steps 0..3 at `y = 0, 2, 4, 6`: "
            f"`{_oracle_rule30_history('0010', 3)}`.",
            "`N = 5, T = 3, s = '01001'` -> steps 0..3 at `y = 0, 2, 4, 6`: "
            f"`{_oracle_rule30_history('01001', 3)}`.",
        ),
        checker=_check_ta05_rule30,
    ),
    TileTask(
        id="ta06_2d_ratio_2to1_crystal",
        title="2D Non-Regular 2-to-1 Ratio (`#1 == 2 * #0`) Decision Crystal",
        max_tile_types=32,
        max_tiles_placed=500,
        description=(
            "Given a framed length-`N` binary seed `s in {0, 1}^N` (`N in {3, 4, 5, 6, 7, 8, 9}`) "
            "along `(-1, 0), (0, 0), ..., (N - 1, 0), (N, 0)` with exposed North glues:\n"
            "- `(-1, 0)`: `N: turn_L` (**strength 2**), `[out: B]` (left starter border)\n"
            "- `(x, 0)` for `0 <= x <= N - 1`: `N: b0` or `b1` (strength 1), `[out: 0]` / `[out: 1]`\n"
            "- `(N, 0)`: `N: wall_R` (strength 1), `[out: B]` (right verdict border)\n\n"
            "Decide the non-regular context-free language **`count(1s) == 2 * count(0s)`** "
            "(impossible in any fixed-width 1-row pass!). Assemble a bounded, deterministic, "
            "100% confluent 2D crystal strictly within `-1 <= x <= N`, `0 <= y`, with "
            "`max_y >= 1` and total height `max_y + 1 <= N + 4`, halting cleanly with the "
            "top-right corner tile `(N, max_y)` carrying `[out: YES]` iff "
            "`count(1s) == 2 * count(0s)`, else `[out: NO]`."
        ),
        public_tests=(
            (l11._make_pt04_seed("101"), "YES"),
            (l11._make_pt04_seed("1110"), "NO"),
        ),
        hidden_tests=(
            (l11._make_pt04_seed("000"), "NO"),
            (l11._make_pt04_seed("11101"), "NO"),
            (l11._make_pt04_seed("110110"), "YES"),
            (l11._make_pt04_seed("00011111"), "NO"),
            (l11._make_pt04_seed("111101001"), "YES"),
        ),
        public_summaries=(
            "`N = 3, s = '101'` (two 1s, one 0) -> top-right corner `(3, max_y)` has `[out: YES]` (`height <= 7`).",
            "`N = 4, s = '1110'` (three 1s, one 0) -> top-right corner `(4, max_y)` has `[out: NO]` (`height <= 8`).",
        ),
        checker=_check_ta06_ratio2to1,
    ),
)


# ---------------------------------------------------------------------------
# 100% Verified PotetoTile Reference Solutions (`ta01` .. `ta06`)
# ---------------------------------------------------------------------------

TILE_REFERENCE_SOLUTIONS: dict[str, str] = {
    "ta01_binary_counter_exact_halt": l11.REFERENCE_SOLUTIONS["pt02_binary_counter_exact_halt"],
    "ta02_boustrophedon_bit_sort_crystal": l11.REFERENCE_SOLUTIONS["pt03_boustrophedon_bit_sort_crystal"],
    "ta03_2d_palindrome_crystal": l11.REFERENCE_SOLUTIONS["pt05_2d_palindrome_crystal"],
    # 34 tile types (budget 36): Shift-right LR + carry-left-and-freeze RL bit-reversal crystal.
    "ta04_2d_bit_reversal_crystal": """\
// 2D cooperative DNA bit-reversal crystal strictly inside 0 <= x < N (34 tile types).
// Each round-trip leaves a `hole` at the leftmost active column, shifts active bits East by 1,
// picks up the rightmost bit at x=N-1 (`T(u, v)`), carries it West (`c0`/`c1`), and freezes
// it at the hole (`F0`/`F1` or `FL0`/`FL1`). After N-1 round-trips, a final LR `seek` sweep
// reaches `R0`/`R1` and halts with the exact reversed bitstring across top row y = 2*N - 1.
strength 2: L0, L1, FL0, FL1, T00, T01, T10, T11;

// Odd rows (LR): cross frozen prefix (`seek`), open hole at first active cell, shift active East
tile LR_L0       [out: 0] { N: holeL, E: sh0,  S: L0,  W: _    };
tile LR_L1       [out: 1] { N: holeL, E: sh1,  S: L1,  W: _    };
tile LR_FL0      [out: 0] { N: mFL0,  E: seek, S: FL0, W: _    };
tile LR_FL1      [out: 1] { N: mFL1,  E: seek, S: FL1, W: _    };
tile LR_F0       [out: 0] { N: mF0,   E: seek, S: F0,  W: seek };
tile LR_F1       [out: 1] { N: mF1,   E: seek, S: F1,  W: seek };
tile LR_seek_b0  [out: 0] { N: hole,  E: sh0,  S: b0,  W: seek };
tile LR_seek_b1  [out: 1] { N: hole,  E: sh1,  S: b1,  W: seek };
tile LR_sh0_b0   [out: 0] { N: m0,    E: sh0,  S: b0,  W: sh0  };
tile LR_sh0_b1   [out: 0] { N: m0,    E: sh1,  S: b1,  W: sh0  };
tile LR_sh1_b0   [out: 1] { N: m1,    E: sh0,  S: b0,  W: sh1  };
tile LR_sh1_b1   [out: 1] { N: m1,    E: sh1,  S: b1,  W: sh1  };
tile LR_R_sh0_0  [out: 0] { N: T00,   E: _,    S: R0,  W: sh0  };
tile LR_R_sh0_1  [out: 0] { N: T01,   E: _,    S: R1,  W: sh0  };
tile LR_R_sh1_0  [out: 1] { N: T10,   E: _,    S: R0,  W: sh1  };
tile LR_R_sh1_1  [out: 1] { N: T11,   E: _,    S: R1,  W: sh1  };
tile LR_R_halt0  [out: 0] { N: _,     E: _,    S: R0,  W: seek };
tile LR_R_halt1  [out: 1] { N: _,     E: _,    S: R1,  W: seek };

// Even rows (RL): carry rightmost bit West (`c0`/`c1`) and freeze at `hole` / `holeL`
tile RL_T00      [out: 0] { N: R0,    E: _,    S: T00,   W: c0  };
tile RL_T01      [out: 0] { N: R0,    E: _,    S: T01,   W: c1  };
tile RL_T10      [out: 1] { N: R1,    E: _,    S: T10,   W: c0  };
tile RL_T11      [out: 1] { N: R1,    E: _,    S: T11,   W: c1  };
tile RL_m0_c0    [out: 0] { N: b0,    E: c0,   S: m0,    W: c0  };
tile RL_m0_c1    [out: 0] { N: b0,    E: c1,   S: m0,    W: c1  };
tile RL_m1_c0    [out: 1] { N: b1,    E: c0,   S: m1,    W: c0  };
tile RL_m1_c1    [out: 1] { N: b1,    E: c1,   S: m1,    W: c1  };
tile RL_hole_c0  [out: 0] { N: F0,    E: c0,   S: hole,  W: ret };
tile RL_hole_c1  [out: 1] { N: F1,    E: c1,   S: hole,  W: ret };
tile RL_holeL_c0 [out: 0] { N: FL0,   E: c0,   S: holeL, W: _   };
tile RL_holeL_c1 [out: 1] { N: FL1,   E: c1,   S: holeL, W: _   };
tile RL_mF0      [out: 0] { N: F0,    E: ret,  S: mF0,   W: ret };
tile RL_mF1      [out: 1] { N: F1,    E: ret,  S: mF1,   W: ret };
tile RL_mFL0     [out: 0] { N: FL0,   E: ret,  S: mFL0,  W: _   };
tile RL_mFL1     [out: 1] { N: FL1,   E: ret,  S: mFL1,  W: _   };
""",
    # 22 tile types (budget 24): Exact 2-row-per-step Rule 30 chaotic CA crystal!
    "ta05_2d_rule30_chaotic_crystal": """\
// 2D Rule 30 chaotic cellular automaton crystal (22 tile types, 2 rows per CA step).
// Rule 30: next = L ^ (C | R) with fixed 0 boundaries.
// All 4 (L, C) pairs map to distinct non-collapsing functions of R:
//   (0, 0) -> f_id   (next = R,     old C = 0)
//   (0, 1) -> f_one  (next = 1,     old C = 1)
//   (1, 0) -> f_not  (next = 1 - R, old C = 0)
//   (1, 1) -> f_zero (next = 0,     old C = 1)
// Right boundary R = 0 produces all 4 distinct (next, old C) turn glues: t00, t11, t10, t01.
strength 2: t00, t11, t10, t01;

// Odd rows (LR): cooperative nucleation at x=0 with West seed `step` (L = 0 boundary)
tile LR_L0     [out: B] { N: f_id,   E: e0, S: b0,  W: step };
tile LR_L1     [out: B] { N: f_one,  E: e1, S: b1,  W: step };
tile LR_00     [out: B] { N: f_id,   E: e0, S: b0,  W: e0   };
tile LR_01     [out: B] { N: f_one,  E: e1, S: b1,  W: e0   };
tile LR_10     [out: B] { N: f_not,  E: e0, S: b0,  W: e1   };
tile LR_11     [out: B] { N: f_zero, E: e1, S: b1,  W: e1   };
tile LR_R_00   [out: B] { N: t00,    E: _,  S: R0,  W: e0   };
tile LR_R_01   [out: B] { N: t11,    E: _,  S: R1,  W: e0   };
tile LR_R_10   [out: B] { N: t10,    E: _,  S: R0,  W: e1   };
tile LR_R_11   [out: B] { N: t01,    E: _,  S: R1,  W: e1   };

// Even rows (RL): evaluate Rule 30 using R from East and propagate old C West
tile RL_t00    [out: 0] { N: R0,     E: _,  S: t00,    W: r0 };
tile RL_t11    [out: 1] { N: R1,     E: _,  S: t11,    W: r1 };
tile RL_t10    [out: 1] { N: R1,     E: _,  S: t10,    W: r0 };
tile RL_t01    [out: 0] { N: R0,     E: _,  S: t01,    W: r1 };
tile RL_id_0   [out: 0] { N: b0,     E: r0, S: f_id,   W: r0 };
tile RL_id_1   [out: 1] { N: b1,     E: r1, S: f_id,   W: r0 };
tile RL_one_0  [out: 1] { N: b1,     E: r0, S: f_one,  W: r1 };
tile RL_one_1  [out: 1] { N: b1,     E: r1, S: f_one,  W: r1 };
tile RL_not_0  [out: 1] { N: b1,     E: r0, S: f_not,  W: r0 };
tile RL_not_1  [out: 0] { N: b0,     E: r1, S: f_not,  W: r0 };
tile RL_zero_0 [out: 0] { N: b0,     E: r0, S: f_zero, W: r1 };
tile RL_zero_1 [out: 0] { N: b0,     E: r1, S: f_zero, W: r1 };
""",
    # 30 tile types (budget 32): Iterative (0, 1, 1) triple-cancellation ratio crystal!
    "ta06_2d_ratio_2to1_crystal": """\
// 2D non-regular ratio crystal deciding count(1s) == 2 * count(0s) (30 tile types).
// Each LR pass cancels one unordered multiset triple {0, 1, 1} into `X` via the 6-state
// multiset-subset automaton: s00={}, s10={0}, s01={1}, s11={0,1}, s02={1,1}, done={0,1,1}.
// Right wall halts with YES on s00, NO on {s10, s01, s11, s02}, or turns RL on done.
strength 2: turn_L, turn_R;

// Odd rows (LR): cancel one (0, 1, 1) triple per pass
tile StartLR    [out: B]   { N: wall_L, E: s00,  S: turn_L, W: _    };

tile LR_X_00    [out: X]   { N: mX,     E: s00,  S: bX,     W: s00  };
tile LR_0_00    [out: X]   { N: mX,     E: s10,  S: b0,     W: s00  };
tile LR_1_00    [out: X]   { N: mX,     E: s01,  S: b1,     W: s00  };

tile LR_X_10    [out: X]   { N: mX,     E: s10,  S: bX,     W: s10  };
tile LR_0_10    [out: 0]   { N: m0,     E: s10,  S: b0,     W: s10  };
tile LR_1_10    [out: X]   { N: mX,     E: s11,  S: b1,     W: s10  };

tile LR_X_01    [out: X]   { N: mX,     E: s01,  S: bX,     W: s01  };
tile LR_0_01    [out: X]   { N: mX,     E: s11,  S: b0,     W: s01  };
tile LR_1_01    [out: X]   { N: mX,     E: s02,  S: b1,     W: s01  };

tile LR_X_11    [out: X]   { N: mX,     E: s11,  S: bX,     W: s11  };
tile LR_0_11    [out: 0]   { N: m0,     E: s11,  S: b0,     W: s11  };
tile LR_1_11    [out: X]   { N: mX,     E: done, S: b1,     W: s11  };

tile LR_X_02    [out: X]   { N: mX,     E: s02,  S: bX,     W: s02  };
tile LR_0_02    [out: X]   { N: mX,     E: done, S: b0,     W: s02  };
tile LR_1_02    [out: 1]   { N: m1,     E: s02,  S: b1,     W: s02  };

tile LR_X_dn    [out: X]   { N: mX,     E: done, S: bX,     W: done };
tile LR_0_dn    [out: 0]   { N: m0,     E: done, S: b0,     W: done };
tile LR_1_dn    [out: 1]   { N: m1,     E: done, S: b1,     W: done };

tile End_YES    [out: YES] { N: _,      E: _,    S: wall_R, W: s00  };
tile End_NO_10  [out: NO]  { N: _,      E: _,    S: wall_R, W: s10  };
tile End_NO_01  [out: NO]  { N: _,      E: _,    S: wall_R, W: s01  };
tile End_NO_11  [out: NO]  { N: _,      E: _,    S: wall_R, W: s11  };
tile End_NO_02  [out: NO]  { N: _,      E: _,    S: wall_R, W: s02  };
tile End_GO     [out: B]   { N: turn_R, E: _,    S: wall_R, W: done };

// Even rows (RL): copy uncancelled bits back to x=-1
tile StartRL    [out: B]   { N: wall_R, E: _,    S: turn_R, W: ret  };
tile RL_0       [out: 0]   { N: b0,     E: ret,  S: m0,     W: ret  };
tile RL_1       [out: 1]   { N: b1,     E: ret,  S: m1,     W: ret  };
tile RL_X       [out: X]   { N: bX,     E: ret,  S: mX,     W: ret  };
tile TurnL      [out: B]   { N: turn_L, E: ret,  S: wall_L, W: _    };
""",
}


# ===========================================================================
# Lookup, Prompt Construction, Evaluation & Self-Verification
# ===========================================================================


def get_mpc_task(task_id: str) -> MPCTask:
    """Return an Apex PotetoMPC `MPCTask` by its unique ID."""
    for task in MPC_SYNTH_TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown Apex PotetoMPC task id: {task_id!r}")


def get_tile_task(task_id: str) -> TileTask:
    """Return an Apex PotetoTile `TileTask` by its unique ID."""
    for task in TILE_SYNTH_TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown Apex PotetoTile task id: {task_id!r}")


def build_mpc_prompt(task: MPCTask) -> str:
    """Build a self-contained zero-leakage synthesis prompt for an Apex PotetoMPC task.

    NOTE: Uses the opaque short task code (`ma01`..`ma06`) in the prompt header so
    internal descriptive IDs (e.g. `gf16_inv`, `chi3x2`) are NEVER leaked to models.
    """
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
    public_code = task.id.split("_", 1)[0]
    return (
        f"{POTETOMPC_SPEC}\n\n"
        f"## Synthesis Task: {task.title} (`{public_code}`)\n\n"
        f"- Required signature: `circuit solve({in_sig}) -> {out_sig}`\n"
        f"- Multiplicative complexity budget: `max_and = {task.max_and}` (circuit `and_count <= {task.max_and}`)\n"
        f"{depth_line}\n"
        f"- Verification: exhaustive across all `2^{task.num_inputs} = {1 << task.num_inputs}` input combinations\n\n"
        f"{task.description}\n\n"
        "Output ONLY valid PotetoMPC source code defining `circuit solve(...) -> ... { ... }` "
        "inside a single fenced code block (```potetompc ... ```)."
    )


def build_tile_prompt(task: TileTask) -> str:
    """Build a self-contained synthesis prompt for an Apex PotetoTile task."""
    return l11.build_synth_prompt(task)


def evaluate_mpc(task_id: str, source: str) -> dict[str, Any]:
    """Evaluate a candidate PotetoMPC source string against 100% of 2^n truth-table inputs."""
    task = get_mpc_task(task_id)
    return mpc.evaluate_truth_table(
        source=source,
        expected_table=task.truth_table,
        num_inputs=task.num_inputs,
        num_outputs=task.num_outputs,
        circuit_name="solve",
        max_and=task.max_and,
        max_depth=task.max_depth,
    )


def evaluate_tile(
    task_id: str,
    source: str,
    include_hidden: bool = True,
    *,
    verify_confluence: bool = True,
    random_trials: int = 3,
) -> dict[str, Any]:
    """Evaluate a candidate PotetoTile source string against an Apex tile task."""
    task = get_tile_task(task_id)
    tests = task.all_tests if include_hidden else task.public_tests
    return pt.evaluate_tests(
        source=source,
        tests=tests,
        checker=task.checker,
        max_tile_types=task.max_tile_types,
        max_tiles_placed=task.max_tiles_placed,
        verify_confluence=verify_confluence,
        random_trials=random_trials,
    )


def verify_all() -> dict[str, dict[str, Any]]:
    """Verify all 6 Apex MPC reference circuits and all 6 Apex DNA Tile reference crystals."""
    report: dict[str, dict[str, Any]] = {}

    for task in MPC_SYNTH_TASKS:
        source = MPC_REFERENCE_SOLUTIONS[task.id]
        res = evaluate_mpc(task.id, source)
        degs = mpc.sbox_output_degrees(task.truth_table, task.num_inputs, task.num_outputs)
        nlr = mpc.sbox_nonlinear_rank(task.truth_table, task.num_inputs, task.num_outputs)
        report[task.id] = {
            "pillar": "apex_mpc_synth",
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
            "is_bijection": mpc.is_bijection(task.truth_table, task.num_inputs),
            "error_type": res["error_type"],
            "error_message": res["error_message"],
        }

    for task in TILE_SYNTH_TASKS:
        source = TILE_REFERENCE_SOLUTIONS[task.id]
        parsed = pt.parse_tileset(source, max_tile_types=task.max_tile_types)
        res = evaluate_tile(
            task.id,
            source,
            include_hidden=True,
            verify_confluence=True,
            random_trials=3,
        )
        report[task.id] = {
            "pillar": "apex_tile_synth",
            "passed": bool(res["passed"]),
            "num_passed": res["num_passed"],
            "num_total": res["num_total"],
            "num_tile_types": parsed.num_tile_types,
            "max_tile_types": task.max_tile_types,
            "error_type": res["error_type"],
            "error_message": res["error_message"],
        }

    return report


__all__ = [
    "POTETOMPC_SPEC",
    "POTETOTILE_SPEC",
    "MPCTask",
    "TileTask",
    "MPC_SYNTH_TASKS",
    "TILE_SYNTH_TASKS",
    "MPC_REFERENCE_SOLUTIONS",
    "TILE_REFERENCE_SOLUTIONS",
    "get_mpc_task",
    "get_tile_task",
    "build_mpc_prompt",
    "build_tile_prompt",
    "evaluate_mpc",
    "evaluate_tile",
    "verify_all",
]
