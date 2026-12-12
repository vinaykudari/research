"""Study 03 Real Language #11 (`PotetoTile`): 2D Cooperative DNA Tile Self-Assembly
Benchmark Suite (Erik Winfree's Abstract Tile Assembly Model, aTAM at tau = 2).

Inspired by Caltech / MIT DNA Nanotechnology & Molecular Computing (Winfree 1998,
Rothemund & Winfree 2000/2004, Doty 2012).

Exports:
  - `POTETOTILE_SPEC`     : Concise 1-page specification of PotetoTile syntax, tau = 2
                            cooperative binding, strict directed confluence across all
                            attachment orders, coordinate system, and 2 verified worked
                            mini-examples (1D strength-2 bar & 2D cooperative XOR quadrant).
  - `SYNTH_TASKS`         : 6 ultra-hard, zero-shortcut 2D DNA tile synthesis tasks
                            (`pt01`..`pt06`), each evaluated across 2 public + 5 hidden =
                            7 multi-width unseen inputs (42 tests total), verified under
                            multiple attachment schedules (BFS, LIFO, coord-asc/desc, random)
                            with tight `max_tile_types` budgets.
  - `REFERENCE_SOLUTIONS` : 100% verified PotetoTile reference solutions for `pt01`..`pt06`.
  - `WORKED_EXAMPLES`     : Executable seed + source + expected output for both spec examples.
  - `get_synth_task`, `build_synth_prompt`, `evaluate_synth`, `verify_all`.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from languages import potetotile as pt

LANGUAGE_NAME = "PotetoTile"


# ---------------------------------------------------------------------------
# 1-Page Language & Exact aTAM (tau = 2) Specification
# ---------------------------------------------------------------------------

POTETOTILE_SPEC: str = r"""# PotetoTile Language Specification (aTAM, temperature tau = 2)

PotetoTile is a **2D cooperative DNA tile self-assembly language** implementing
Erik Winfree's **Abstract Tile Assembly Model (`aTAM`) at temperature `tau = 2`**
(Caltech / MIT DNA nanotechnology). There are **NO integers, NO loops, NO variables,
NO global clock, and NO global coordinates**. Computation emerges purely from a finite
set of **non-rotatable unit-square DNA tile types** binding asynchronously on `Z^2`
(`+x = East`, `+y = North`).

## 1. Syntax (`//` line comments)
```potetotile
// Declare strong (strength-2) glues. Any undeclared non-null glue defaults to strength 1.
// The null glue `_` ALWAYS has strength 0 and cannot be declared.
strength 2: s_start, turn_e, turn_w;

// Declare finite non-rotatable square tile types:
//   tile Name [out: <label>] { N: gN, E: gE, S: gS, W: gW };
// `[out: <label>]` sets the tile's observable output label (defaults to `Name` if omitted).
// Omitted sides default to `_`.
tile Copy0 [out: 0] { N: b0, E: go, S: b0, W: go };
tile Copy1 [out: 1] { N: b1, E: go, S: b1, W: go };
```
- **Tile budget**: Total declared `tile` types MUST NOT exceed the task's `max_tile_types`
  (`PotetoTileBudgetError`). Duplicate tile names or conflicting strength declarations are
  rejected (`PotetoTileStaticError`).
- **Seed glue strengths**: Each task provides a pre-placed **seed assembly** whose exposed
  glues have fixed task-defined strengths (`1` unless stated as `strength 2`). You may
  redeclare a seed glue with its matching strength, but overriding a seed glue's strength
  is illegal (`PotetoTileStaticError`).

## 2. Exact `tau = 2` Cooperative Binding Semantics
- Coordinates are `(x, y) in Z^2`:
  - `N` faces `(x, y + 1)`'s `S` glue; `S` faces `(x, y - 1)`'s `N` glue.
  - `E` faces `(x + 1, y)`'s `W` glue; `W` faces `(x - 1, y)`'s `E` glue.
- For any empty site `(x, y)` adjacent to at least one placed tile, a tile type `T` has
  **binding strength** equal to the sum over all 4 occupied orthogonal neighbors of:
  - `strength(g)` if `T`'s glue on that side equals the neighbor's facing glue `g != _`,
  - `0` if either glue is `_` or the two glues do not match (mismatches are allowed in
    standard aTAM and contribute `0` energy, NOT a hard block).
- `T` is **attachable** at `(x, y)` iff **total binding strength >= 2**:
  - One strength-2 glue suffices (`2 >= 2`, unilateral growth).
  - One strength-1 glue does **NOT** suffice (`1 < 2`, halts unless aided).
  - Two strength-1 glues on two adjacent sides suffice (`1 + 1 = 2 >= 2`, cooperative binding!).

## 3. Strict Directed Confluence & Termination (Zero Race Conditions!)
- **Frontier uniqueness**: At EVERY reachable step of EVERY attachment schedule, if **two or
  more distinct tile types** can attach at the same empty site `(x, y)`, the simulator
  immediately rejects the program with `NonDeterministicTileError`.
- **Schedule confluence**: Every test runs multiple attachment orders (BFS, LIFO,
  coordinate-ascending, coordinate-descending, and randomized schedules). ALL schedules MUST
  halt cleanly (never exceeding `max_tiles_placed` -> `RunawayGrowthError`) and produce the
  **EXACT SAME final tile type at every `(x, y)`**!

## 4. Two Verified Worked Mini-Examples
```potetotile
// Example 1: 1D strength-2 horizontal bar growing East from seed (0,0) with E: s1 (str 2).
// Produces (0,0)=S, (1,0)=1, (2,0)=2, then halts cleanly via null glue `_`.
strength 2: s1, s2;
tile Step1 [out: 1] { N: _, E: s2, S: _, W: s1 };
tile Step2 [out: 2] { N: _, E: _,  S: _, W: s2 };
```
```potetotile
// Example 2: 2D cooperative XOR-stripe quadrant (all glues strength 1!).
// L-shaped seed: South row (0..3, 0) exposes N: b0, b1, b0, b1 (str 1);
// West column (-1, 1..3) exposes E: w1, w0, w1 (str 1); corner (-1, 0) has all `_`.
// Every tile requires BOTH S and W (1 + 1 = 2) and outputs bit = S XOR W to N and E.
tile Xor00 [out: 0] { N: b0, E: w0, S: b0, W: w0 };
tile Xor01 [out: 1] { N: b1, E: w1, S: b0, W: w1 };
tile Xor10 [out: 1] { N: b1, E: w1, S: b1, W: w0 };
tile Xor11 [out: 0] { N: b0, E: w0, S: b1, W: w1 };
```
"""

LANGUAGE_SPEC = POTETOTILE_SPEC


# ---------------------------------------------------------------------------
# Task Dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SynthTask:
    """Single PotetoTile parameterized 2D synthesis task (2 public + 5 hidden = 7 tests)."""

    id: str
    title: str
    max_tile_types: int
    max_tiles_placed: int
    description: str
    public_tests: tuple[tuple[pt.SeedAssembly, Any], ...]
    hidden_tests: tuple[tuple[pt.SeedAssembly, Any], ...]
    public_summaries: tuple[str, ...]
    checker: Callable[[pt.SimulationResult, pt.SeedAssembly, Any], tuple[bool, Any, str | None]]

    @property
    def all_tests(self) -> tuple[tuple[pt.SeedAssembly, Any], ...]:
        return self.public_tests + self.hidden_tests


# ---------------------------------------------------------------------------
# Seed Builders & Independent Oracles
# ---------------------------------------------------------------------------


def _seed_tile(
    name: str,
    out: str,
    *,
    n: str = pt.NULL_GLUE,
    e: str = pt.NULL_GLUE,
    s: str = pt.NULL_GLUE,
    w: str = pt.NULL_GLUE,
) -> pt.TileSpec:
    return pt.TileSpec(name=name, out=out, north=n, east=e, south=s, west=w, is_seed=True)


# --- Worked Examples ---

def _make_example1_seed() -> pt.SeedAssembly:
    return pt.SeedAssembly(
        tiles={(0, 0): _seed_tile("Seed0", "S", e="s1")},
        glue_strengths={"s1": 2},
        width=1,
        metadata={"example": "1d_bar"},
    )


def _make_example2_seed() -> pt.SeedAssembly:
    south_bits = [0, 1, 0, 1]
    west_bits = [1, 0, 1]
    tiles: dict[tuple[int, int], pt.TileSpec] = {
        (-1, 0): _seed_tile("Corner", "C"),
    }
    for x, b in enumerate(south_bits):
        tiles[(x, 0)] = _seed_tile(f"S_{x}", str(b), n=f"b{b}")
    for idx, b in enumerate(west_bits, start=1):
        tiles[(-1, idx)] = _seed_tile(f"W_{idx}", str(b), e=f"w{b}")
    return pt.SeedAssembly(
        tiles=tiles,
        glue_strengths={},
        width=len(south_bits),
        metadata={"example": "2d_xor_quadrant"},
    )


WORKED_EXAMPLES: tuple[dict[str, Any], ...] = (
    {
        "name": "example1_1d_strength2_bar",
        "source": (
            "strength 2: s1, s2;\n"
            "tile Step1 [out: 1] { N: _, E: s2, S: _, W: s1 };\n"
            "tile Step2 [out: 2] { N: _, E: _,  S: _, W: s2 };\n"
        ),
        "seed": _make_example1_seed(),
        "expected": {(0, 0): "S", (1, 0): "1", (2, 0): "2"},
    },
    {
        "name": "example2_2d_xor_quadrant",
        "source": (
            "tile Xor00 [out: 0] { N: b0, E: w0, S: b0, W: w0 };\n"
            "tile Xor01 [out: 1] { N: b1, E: w1, S: b0, W: w1 };\n"
            "tile Xor10 [out: 1] { N: b1, E: w1, S: b1, W: w0 };\n"
            "tile Xor11 [out: 0] { N: b0, E: w0, S: b1, W: w1 };\n"
        ),
        "seed": _make_example2_seed(),
        # Row 0 (seed): 0 1 0 1; West (y=1..3): 1, 0, 1
        # y=1: x=0: 0^1=1, x=1: 1^1=0, x=2: 0^0=0, x=3: 1^0=1 -> [1,0,0,1]
        # y=2: x=0: 1^0=1, x=1: 0^1=1, x=2: 0^1=1, x=3: 1^1=0 -> [1,1,1,0]
        # y=3: x=0: 1^1=0, x=1: 1^0=1, x=2: 1^1=0, x=3: 0^0=0 -> [0,1,0,0]
        "expected_rows": [
            ["1", "0", "0", "1"],
            ["1", "1", "1", "0"],
            ["0", "1", "0", "0"],
        ],
    },
)


# --- Task 1: Exact N x N Square ---

def _make_pt01_seed(n: int) -> pt.SeedAssembly:
    assert n >= 3
    tiles: dict[tuple[int, int], pt.TileSpec] = {}
    for x in range(n):
        if x == 0:
            g = "L"
        elif x == n - 1:
            g = "R"
        else:
            g = "M"
        tiles[(x, 0)] = _seed_tile(f"Seed_{x}", "S", n=g)
    return pt.SeedAssembly(
        tiles=tiles,
        glue_strengths={"L": 2},
        width=n,
        metadata={"N": n},
    )


def _check_pt01(
    res: pt.SimulationResult,
    seed: pt.SeedAssembly,
    expected_n: int,
) -> tuple[bool, Any, str | None]:
    expected_coords = {(x, y) for x in range(expected_n) for y in range(expected_n)}
    actual_coords = set(res.assembly.keys())
    if actual_coords == expected_coords:
        return True, {"N": expected_n, "total_tiles": res.total_tiles}, None
    missing = sorted(expected_coords - actual_coords)[:8]
    extra = sorted(actual_coords - expected_coords)[:8]
    return (
        False,
        {"total_tiles": res.total_tiles, "missing_sample": missing, "extra_sample": extra},
        f"Expected exact {expected_n}x{expected_n} square (0..{expected_n - 1})^2; "
        f"missing={missing}, extra={extra}",
    )


# --- Task 2: Exact-Halt Binary Counter ---

def _bits_of(val: int, n: int) -> str:
    return format(val, f"0{n}b")


def _make_pt02_seed(n: int, v0: int) -> pt.SeedAssembly:
    assert 0 <= v0 <= (1 << n) - 2
    bits = _bits_of(v0, n)
    tiles: dict[tuple[int, int], pt.TileSpec] = {
        (-1, 0): _seed_tile("Seed_WL", "B", n="wall_L"),
        (n, 0): _seed_tile("Seed_TR", "B", n="turn_R"),
    }
    for x, ch in enumerate(bits):
        tiles[(x, 0)] = _seed_tile(f"Seed_{x}", ch, n=f"b{ch}")
    return pt.SeedAssembly(
        tiles=tiles,
        glue_strengths={"turn_R": 2},
        width=n,
        metadata={"N": n, "v0": v0, "bits": bits},
    )


def _check_pt02(
    res: pt.SimulationResult,
    seed: pt.SeedAssembly,
    expected_rows: list[str],
) -> tuple[bool, Any, str | None]:
    n = int(seed.metadata["N"])
    max_expected_y = len(expected_rows) - 1
    out_of_bounds = [
        pos for pos in res.assembly
        if not (-1 <= pos[0] <= n and 0 <= pos[1] <= max_expected_y)
    ]
    if out_of_bounds:
        sample = sorted(out_of_bounds, key=lambda p: (p[1], p[0]))[:8]
        return (
            False,
            {"max_y": res.max_y, "out_of_bounds": sample},
            f"Overgrowth or out-of-bounds tiles (allowed x in -1..{n}, y in 0..{max_expected_y}): {sample}",
        )
    actual_rows: list[str] = []
    for y, exp_str in enumerate(expected_rows):
        row_chars: list[str] = []
        for x in range(n):
            t = res.assembly.get((x, y))
            row_chars.append("?" if t is None else t.out)
        actual_str = "".join(row_chars)
        actual_rows.append(actual_str)
        if actual_str != exp_str:
            return (
                False,
                {"row_y": y, "actual_row": actual_str, "expected_row": exp_str},
                f"Row y={y} mismatch: expected '{exp_str}', got '{actual_str}'",
            )
    return True, actual_rows, None


# --- Task 3: Boustrophedon Bit-Sorting Crystal ---

def _make_pt03_seed(bits: str) -> pt.SeedAssembly:
    n = len(bits)
    assert n >= 3
    tiles: dict[tuple[int, int], pt.TileSpec] = {}
    for x, ch in enumerate(bits):
        if x == 0:
            g = f"L{ch}"
        elif x == n - 1:
            g = f"R{ch}"
        else:
            g = f"b{ch}"
        tiles[(x, 0)] = _seed_tile(f"Seed_{x}", ch, n=g)
    return pt.SeedAssembly(
        tiles=tiles,
        glue_strengths={"L0": 2, "L1": 2},
        width=n,
        metadata={"N": n, "bits": bits},
    )


def _check_pt03(
    res: pt.SimulationResult,
    seed: pt.SeedAssembly,
    expected_sorted: str,
) -> tuple[bool, Any, str | None]:
    n = len(expected_sorted)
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
    if actual_str != expected_sorted:
        return (
            False,
            {"top_y": top_y, "actual": actual_str},
            f"Top row y={top_y} expected sorted '{expected_sorted}', got '{actual_str}'",
        )
    return True, actual_str, None


# --- Task 4: Balanced Bitstring Crystal (`count(1) == count(0)`) ---

def _make_pt04_seed(bits: str) -> pt.SeedAssembly:
    n = len(bits)
    tiles: dict[tuple[int, int], pt.TileSpec] = {
        (-1, 0): _seed_tile("Seed_TL", "B", n="turn_L"),
        (n, 0): _seed_tile("Seed_WR", "B", n="wall_R"),
    }
    for x, ch in enumerate(bits):
        tiles[(x, 0)] = _seed_tile(f"Seed_{x}", ch, n=f"b{ch}")
    return pt.SeedAssembly(
        tiles=tiles,
        glue_strengths={"turn_L": 2},
        width=n,
        metadata={"N": n, "bits": bits},
    )


def _check_pt04(
    res: pt.SimulationResult,
    seed: pt.SeedAssembly,
    expected_verdict: str,
) -> tuple[bool, Any, str | None]:
    n = int(seed.metadata["N"])
    max_height = n + 2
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
            f"Crystal height {res.height} exceeds bound N + 2 = {max_height}",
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


# --- Task 5: 2D Layer-Peeling Palindrome Crystal ---

def _make_pt05_seed(bits: str) -> pt.SeedAssembly:
    n = len(bits)
    assert n >= 3
    tiles: dict[tuple[int, int], pt.TileSpec] = {}
    for x, ch in enumerate(bits):
        if x == 0:
            g = f"L{ch}"
        elif x == n - 1:
            g = f"R{ch}"
        else:
            g = f"b{ch}"
        tiles[(x, 0)] = _seed_tile(f"Seed_{x}", ch, n=g)
    return pt.SeedAssembly(
        tiles=tiles,
        glue_strengths={"L0": 2, "L1": 2},
        width=n,
        metadata={"N": n, "bits": bits},
    )


def _check_pt05(
    res: pt.SimulationResult,
    seed: pt.SeedAssembly,
    expected_verdict: str,
) -> tuple[bool, Any, str | None]:
    n = int(seed.metadata["N"])
    max_height = n + 2
    bad_coords = [pos for pos in res.assembly if not (0 <= pos[0] < n and pos[1] >= 0)]
    if bad_coords:
        return (
            False,
            {"out_of_bounds": sorted(bad_coords)[:8]},
            f"Tiles placed outside 0 <= x < {n}, y >= 0: {sorted(bad_coords)[:8]}",
        )
    if res.max_y < 1:
        return False, {"max_y": res.max_y}, "Crystal failed to grow above seed row y=0"
    if res.height > max_height:
        return (
            False,
            {"height": res.height, "max_height": max_height},
            f"Crystal height {res.height} exceeds bound N + 2 = {max_height}",
        )
    top_x = max(x for (x, y) in res.assembly if y == res.max_y)
    top_right = (top_x, res.max_y)
    actual = res.assembly[top_right].out
    if actual != expected_verdict:
        return (
            False,
            {"top_right": top_right, "actual": actual},
            f"Top-right tile {top_right} expected '{expected_verdict}', got '{actual}'",
        )
    return True, actual, None


# --- Task 6: 2D Rule 110 Cellular Automaton Crystal ---

def _oracle_rule110_history(bits: str, steps: int) -> list[str]:
    """Pure-Python Rule 110 CA with fixed 0 boundary conditions outside 0..N-1."""
    table = {
        (1, 1, 1): 0,
        (1, 1, 0): 1,
        (1, 0, 1): 1,
        (1, 0, 0): 0,
        (0, 1, 1): 1,
        (0, 1, 0): 1,
        (0, 0, 1): 1,
        (0, 0, 0): 0,
    }
    cur = [int(c) for c in bits]
    n = len(cur)
    history = [bits]
    for _ in range(steps):
        nxt = [
            table[(0 if i == 0 else cur[i - 1], cur[i], 0 if i == n - 1 else cur[i + 1])]
            for i in range(n)
        ]
        cur = nxt
        history.append("".join(str(b) for b in cur))
    return history


def _make_pt06_seed(bits: str, steps: int) -> pt.SeedAssembly:
    n = len(bits)
    assert n >= 3 and steps >= 1
    tiles: dict[tuple[int, int], pt.TileSpec] = {
        (-1, 0): _seed_tile("Seed_Corner", "B"),
    }
    for x, ch in enumerate(bits):
        g = f"R{ch}" if x == n - 1 else f"b{ch}"
        tiles[(x, 0)] = _seed_tile(f"Seed_{x}", ch, n=g)
    for k in range(1, steps + 1):
        tiles[(-1, 2 * k - 1)] = _seed_tile(f"Seed_Step_{k}", "B", e="step")
        tiles[(-1, 2 * k)] = _seed_tile(f"Seed_Even_{k}", "B")
    return pt.SeedAssembly(
        tiles=tiles,
        glue_strengths={},  # `step`, `b0`, `b1`, `R0`, `R1` are ALL strength 1!
        width=n,
        metadata={"N": n, "T": steps, "bits": bits},
    )


def _check_pt06(
    res: pt.SimulationResult,
    seed: pt.SeedAssembly,
    expected_history: list[str],
) -> tuple[bool, Any, str | None]:
    n = int(seed.metadata["N"])
    steps = int(seed.metadata["T"])
    expected_coords = {(-1, y) for y in range(2 * steps + 1)} | {
        (x, y) for x in range(n) for y in range(2 * steps + 1)
    }
    actual_coords = set(res.assembly.keys())
    if actual_coords != expected_coords:
        missing = sorted(expected_coords - actual_coords, key=lambda p: (p[1], p[0]))[:8]
        extra = sorted(actual_coords - expected_coords, key=lambda p: (p[1], p[0]))[:8]
        return (
            False,
            {"missing_sample": missing, "extra_sample": extra},
            f"Expected exact {n}x{2 * steps + 1} crystal (plus West seed column); "
            f"missing={missing}, extra={extra}",
        )
    actual_history: list[str] = []
    for k, exp_row in enumerate(expected_history):
        y = 2 * k
        got_row = "".join(res.assembly[(x, y)].out for x in range(n))
        actual_history.append(got_row)
        if got_row != exp_row:
            return (
                False,
                {"step": k, "row_y": y, "actual": got_row, "expected": exp_row},
                f"CA step {k} (row y={y}) mismatch: expected '{exp_row}', got '{got_row}'",
            )
    return True, actual_history, None


# ---------------------------------------------------------------------------
# 6 Ultra-Hard Synthesis Tasks (`pt01` .. `pt06`)
# ---------------------------------------------------------------------------

SYNTH_TASKS: tuple[SynthTask, ...] = (
    SynthTask(
        id="pt01_square_nxn_crystal",
        title="Winfree Exact N x N Self-Assembling Square",
        max_tile_types=10,
        max_tiles_placed=400,
        description=(
            "Given a horizontal South seed bar of arbitrary length `N >= 3` occupying "
            "`(0, 0) .. (N - 1, 0)` (all South/West/East exterior glues are `_`), whose "
            "exposed North glues are:\n"
            "- `(0, 0)`: `N: L` (**strength 2**)\n"
            "- `(x, 0)` for `1 <= x <= N - 2`: `N: M` (strength 1)\n"
            "- `(N - 1, 0)`: `N: R` (strength 1)\n\n"
            "Design a deterministic, 100% confluent `aTAM` (`tau = 2`) tileset that "
            "assembles an **EXACT filled `N x N` square** occupying precisely the set of "
            "coordinates `{(x, y) : 0 <= x < N, 0 <= y < N}` — with **ZERO** missing "
            "interior tiles and **ZERO** overgrowth outside `0 <= x < N, 0 <= y < N` "
            "(the crystal must halt automatically at row `y = N - 1`). Output labels on "
            "grown tiles are unconstrained."
        ),
        public_tests=(
            (_make_pt01_seed(3), 3),
            (_make_pt01_seed(4), 4),
        ),
        hidden_tests=(
            (_make_pt01_seed(5), 5),
            (_make_pt01_seed(6), 6),
            (_make_pt01_seed(7), 7),
            (_make_pt01_seed(8), 8),
            (_make_pt01_seed(9), 9),
        ),
        public_summaries=(
            "`N = 3`: seed `(0..2, 0)` with North glues `[L(2), M(1), R(1)]` -> exact 3x3 square (9 total tiles).",
            "`N = 4`: seed `(0..3, 0)` with North glues `[L(2), M(1), M(1), R(1)]` -> exact 4x4 square (16 total tiles).",
        ),
        checker=_check_pt01,
    ),
    SynthTask(
        id="pt02_binary_counter_exact_halt",
        title="2D DNA Binary Counter with Automatic All-1s Halt",
        max_tile_types=16,
        max_tiles_placed=500,
        description=(
            "Given a framed South seed row `(-1, 0), (0, 0), ..., (N - 1, 0), (N, 0)` "
            "encoding an `N`-bit MSB-first unsigned binary integer `v0 in [0, 2^N - 2]` "
            "(`N in {3, 4, 5}`) with exposed North glues:\n"
            "- `(-1, 0)`: `N: wall_L` (strength 1), `[out: B]` (left border column)\n"
            "- `(x, 0)` for `0 <= x <= N - 1`: `N: b0` or `b1` (strength 1), `[out: 0]` or `[out: 1]`\n"
            "- `(N, 0)`: `N: turn_R` (**strength 2**), `[out: B]` (right border starter)\n\n"
            "Assemble a deterministic 2D DNA binary counter growing Northward such that:\n"
            "1. For EVERY row `y = 0, 1, ..., 2^N - 1 - v0`, columns `x = 0 .. N - 1` "
            "   are filled and their `[out: 0]` / `[out: 1]` labels read the exact `N`-bit "
            "   MSB-first binary representation of `v0 + y` (1 row per increment!).\n"
            "2. The crystal **HALTS AUTOMATICALLY** immediately upon completing the all-ones "
            "   row `11...1` at `y = 2^N - 1 - v0` — ZERO tiles may be placed at "
            "   `y > 2^N - 1 - v0` or outside `-1 <= x <= N`!"
        ),
        public_tests=(
            (_make_pt02_seed(3, 5), ["101", "110", "111"]),
            (_make_pt02_seed(3, 4), ["100", "101", "110", "111"]),
        ),
        hidden_tests=(
            (_make_pt02_seed(3, 0), [_bits_of(v, 3) for v in range(0, 8)]),
            (_make_pt02_seed(3, 6), ["110", "111"]),
            (_make_pt02_seed(4, 0), [_bits_of(v, 4) for v in range(0, 16)]),
            (_make_pt02_seed(4, 9), [_bits_of(v, 4) for v in range(9, 16)]),
            (_make_pt02_seed(5, 19), [_bits_of(v, 5) for v in range(19, 32)]),
        ),
        public_summaries=(
            "`N = 3, v0 = 5 (101)`: rows `y=0..2` encode `101, 110, 111`, then exact halt (zero tiles at `y >= 3`).",
            "`N = 3, v0 = 4 (100)`: rows `y=0..3` encode `100, 101, 110, 111`, then exact halt (zero tiles at `y >= 4`).",
        ),
        checker=_check_pt02,
    ),
    SynthTask(
        id="pt03_boustrophedon_bit_sort_crystal",
        title="Boustrophedon 2D Cooperative Bit-Sorting Crystal",
        max_tile_types=22,
        max_tiles_placed=400,
        description=(
            "Given an arbitrary `N`-bit seed string `s in {0, 1}^N` (`N in {3, 4, 5, 6, 7}`) "
            "along `(0, 0) .. (N - 1, 0)` with exposed North glues:\n"
            "- `(0, 0)`: `N: L0` or `L1` (**strength 2**), `[out: 0]` or `[out: 1]`\n"
            "- `(x, 0)` for `1 <= x <= N - 2`: `N: b0` or `b1` (strength 1), `[out: 0]` / `[out: 1]`\n"
            "- `(N - 1, 0)`: `N: R0` or `R1` (strength 1), `[out: 0]` / `[out: 1]`\n\n"
            "Assemble a deterministic, 100% confluent 2D crystal strictly within `0 <= x < N`, "
            "`y >= 0`, with total height `max_y + 1 <= 2*N + 2`, that halts cleanly with its "
            "**TOP ROW** `y = max_y` completely filled across `x = 0 .. N - 1` and whose "
            "`[out: 0]` / `[out: 1]` labels read the exact sorted string `0^k 1^(N - k)` "
            "(all `0`s on the left, all `1`s on the right)."
        ),
        public_tests=(
            (_make_pt03_seed("100"), "001"),
            (_make_pt03_seed("1010"), "0011"),
        ),
        hidden_tests=(
            (_make_pt03_seed("0011"), "0011"),
            (_make_pt03_seed("11010"), "00111"),
            (_make_pt03_seed("111000"), "000111"),
            (_make_pt03_seed("111111"), "111111"),
            (_make_pt03_seed("1011001"), "0001111"),
        ),
        public_summaries=(
            "`N = 3, s = '100'` -> top row `y = max_y` reads `'001'` (`height <= 8`).",
            "`N = 4, s = '1010'` -> top row `y = max_y` reads `'0011'` (`height <= 10`).",
        ),
        checker=_check_pt03,
    ),
    SynthTask(
        id="pt04_2d_balanced_bits_crystal",
        title="2D Exact Balanced Bitstring (`#1 == #0`) Crystal",
        max_tile_types=24,
        max_tiles_placed=400,
        description=(
            "Given a framed length-`N` binary seed `s in {0, 1}^N` (`N in {4, 5, 6, 7, 8}`) "
            "along `(-1, 0), (0, 0), ..., (N - 1, 0), (N, 0)` with exposed North glues:\n"
            "- `(-1, 0)`: `N: turn_L` (**strength 2**), `[out: B]` (left starter border)\n"
            "- `(x, 0)` for `0 <= x <= N - 1`: `N: b0` or `b1` (strength 1), `[out: 0]` / `[out: 1]`\n"
            "- `(N, 0)`: `N: wall_R` (strength 1), `[out: B]` (right verdict border)\n\n"
            "Decide whether **`count(1s) == count(0s)`** (a non-regular language impossible in "
            "any 1-row finite-state pass!). Assemble a bounded, deterministic 2D crystal "
            "strictly within `-1 <= x <= N`, `0 <= y`, with `max_y >= 1` and total height "
            "`max_y + 1 <= N + 2`, halting cleanly with the top-right corner tile `(N, max_y)` "
            "carrying `[out: YES]` iff `count(1s) == count(0s)`, else `[out: NO]`."
        ),
        public_tests=(
            (_make_pt04_seed("0110"), "YES"),
            (_make_pt04_seed("10101"), "NO"),
        ),
        hidden_tests=(
            (_make_pt04_seed("0000"), "NO"),
            (_make_pt04_seed("111000"), "YES"),
            (_make_pt04_seed("101101"), "NO"),
            (_make_pt04_seed("0011010"), "NO"),
            (_make_pt04_seed("00001111"), "YES"),
        ),
        public_summaries=(
            "`N = 4, s = '0110'` (two 0s, two 1s) -> top-right corner `(4, max_y)` has `[out: YES]` (`height <= 6`).",
            "`N = 5, s = '10101'` (two 0s, three 1s) -> top-right corner `(5, max_y)` has `[out: NO]` (`height <= 7`).",
        ),
        checker=_check_pt04,
    ),
    SynthTask(
        id="pt05_2d_palindrome_crystal",
        title="2D Layer-Peeling Palindrome Decision Crystal",
        max_tile_types=28,
        max_tiles_placed=400,
        description=(
            "Given a length-`N` binary seed `s in {0, 1}^N` (`N in {3, 4, 5, 6, 7}`) along "
            "`(0, 0) .. (N - 1, 0)` with exposed North glues:\n"
            "- `(0, 0)`: `N: L0` or `L1` (**strength 2**), `[out: 0]` / `[out: 1]`\n"
            "- `(x, 0)` for `1 <= x <= N - 2`: `N: b0` or `b1` (strength 1), `[out: 0]` / `[out: 1]`\n"
            "- `(N - 1, 0)`: `N: R0` or `R1` (strength 1), `[out: 0]` / `[out: 1]`\n\n"
            "Decide whether `s` is a **palindrome** (`s == rev(s)`). Assemble a bounded, "
            "deterministic 2D crystal strictly within `0 <= x < N`, `0 <= y`, with `max_y >= 1` "
            "and total height `max_y + 1 <= N + 2`. Let `top_right = (max(x for (x, y) in "
            "assembly if y == max_y), max_y)` be the rightmost occupied tile on the top row. "
            "The crystal must halt cleanly with `top_right` carrying `[out: YES]` iff "
            "`s == rev(s)`, else `[out: NO]`."
        ),
        public_tests=(
            (_make_pt05_seed("101"), "YES"),
            (_make_pt05_seed("1011"), "NO"),
        ),
        hidden_tests=(
            (_make_pt05_seed("1001"), "YES"),
            (_make_pt05_seed("11010"), "NO"),
            (_make_pt05_seed("011110"), "YES"),
            (_make_pt05_seed("1010101"), "YES"),
            (_make_pt05_seed("1001101"), "NO"),
        ),
        public_summaries=(
            "`N = 3, s = '101'` -> palindrome: top-right tile on `y = max_y` has `[out: YES]` (`height <= 5`).",
            "`N = 4, s = '1011'` -> not a palindrome: top-right tile on `y = max_y` has `[out: NO]` (`height <= 6`).",
        ),
        checker=_check_pt05,
    ),
    SynthTask(
        id="pt06_2d_rule110_steps_crystal",
        title="2D Rule 110 Cellular Automaton Crystal (T Exact Steps)",
        max_tile_types=26,
        max_tiles_placed=500,
        description=(
            "Given an **L-shaped seed** encoding an `N`-bit initial state `s in {0, 1}^N` "
            "(`N in {4, 5, 6, 7}`) and an exact step count `T >= 1` (`2 rows per CA step`, "
            "total crystal height `2*T + 1`):\n"
            "- Corner `(-1, 0)`: all glues `_`, `[out: B]`\n"
            "- South row `(0, 0) .. (N - 2, 0)`: `N: b0` or `b1` (strength 1), `[out: 0]` / `[out: 1]`\n"
            "- South-right `(N - 1, 0)`: `N: R0` or `R1` (strength 1), `[out: 0]` / `[out: 1]`\n"
            "- West step markers for `k = 1 .. T`:\n"
            "  - `(-1, 2*k - 1)` (odd row): `E: step` (**strength 1** — cooperative nucleation!), `[out: B]`\n"
            "  - `(-1, 2*k)` (even row): all glues `_`, `[out: B]`\n\n"
            "Simulate **Rule 110** (`111->0, 110->1, 101->1, 100->0, 011->1, 010->1, 001->1, 000->0`) "
            "with **fixed `0` boundary conditions** outside `0 .. N - 1` for exactly `T` steps "
            "using 2 rows per step (odd row `2*k - 1` bundles left+center; even row `2*k` "
            "computes step `k`). The terminal crystal MUST occupy **EXACTLY** the rectangle "
            "`0 <= x < N, 0 <= y <= 2*T` (plus the West seed column `(-1, 0..2*T)`) with ZERO "
            "overgrowth above `y = 2*T`, and for EVERY `k = 0 .. T`, row `y = 2*k` across "
            "`x = 0 .. N - 1` MUST output `[out: 0]` / `[out: 1]` equal to Rule 110 step `k`."
        ),
        public_tests=(
            (_make_pt06_seed("0010", 3), _oracle_rule110_history("0010", 3)),
            (_make_pt06_seed("01101", 3), _oracle_rule110_history("01101", 3)),
        ),
        hidden_tests=(
            (_make_pt06_seed("1101", 4), _oracle_rule110_history("1101", 4)),
            (_make_pt06_seed("10110", 4), _oracle_rule110_history("10110", 4)),
            (_make_pt06_seed("011101", 5), _oracle_rule110_history("011101", 5)),
            (_make_pt06_seed("110101", 6), _oracle_rule110_history("110101", 6)),
            (_make_pt06_seed("0011011", 6), _oracle_rule110_history("0011011", 6)),
        ),
        public_summaries=(
            "`N = 4, T = 3, s = '0010'` -> steps 0..3 at `y = 0, 2, 4, 6`: `['0010', '0110', '1110', '1010']`.",
            "`N = 5, T = 3, s = '01101'` -> steps 0..3 at `y = 0, 2, 4, 6`: `['01101', '11111', '10001', '10011']`.",
        ),
        checker=_check_pt06,
    ),
)


# ---------------------------------------------------------------------------
# 100% Verified Reference Solutions (`pt01` .. `pt06`)
# ---------------------------------------------------------------------------

REFERENCE_SOLUTIONS: dict[str, str] = {
    # 7 tile types (budget 10): Winfree diagonal-signal exact N x N square.
    "pt01_square_nxn_crystal": """\
// Classic Winfree diagonal-signal N x N self-assembling square (7 tile types).
// Diagonal `(k, k)` emits strength-2 `up` for k < N - 1, then halts cleanly upon hitting `S: R` at (N-1, N-1).
strength 2: L, up;

tile SeedL      [out: A] { N: A,  E: d, S: L,  W: _ };
tile DiagMid    [out: D] { N: up, E: r, S: M,  W: d };
tile DiagEnd    [out: D] { N: _,  E: _, S: R,  W: d };
tile UpFromDiag [out: U] { N: A,  E: d, S: up, W: l };
tile FillLeft   [out: A] { N: A,  E: l, S: A,  W: l };
tile FillRight  [out: M] { N: M,  E: r, S: M,  W: r };
tile RightEdge  [out: R] { N: R,  E: _, S: R,  W: r };
""",
    # 16 tile types (budget 16): Boustrophedon 1-row-per-increment exact-halt binary counter!
    # Odd rows grow RL adding +1 and precomputing next row's bits (`n0`/`n1`) via `all1_new_right`;
    # Even rows grow LR writing `n0`/`n1` and tracking `all1_left` (`a1`) to halt at `11...1`!
    "pt02_binary_counter_exact_halt": """\
// Exact-halt boustrophedon 2D binary counter (16 tile types, 1 row per increment).
strength 2: turn_R, turn_L;

// Odd rows (Right-to-Left): add +1 and precompute next row's exact bits (n0 / n1)
tile StartRL  [out: B] { N: wall_R, E: _,     S: turn_R, W: inc   };
tile RL_LSB0  [out: 1] { N: n0,     E: inc,   S: b0,     W: c0_a1 };
tile RL_LSB1  [out: 0] { N: n1,     E: inc,   S: b1,     W: c1    };
tile RL_0_c1  [out: 1] { N: n1,     E: c1,    S: b0,     W: c0_a0 };
tile RL_1_c1  [out: 0] { N: n0,     E: c1,    S: b1,     W: c1    };
tile RL_0_a1  [out: 0] { N: n1,     E: c0_a1, S: b0,     W: c0_a0 };
tile RL_1_a1  [out: 1] { N: n0,     E: c0_a1, S: b1,     W: c0_a1 };
tile RL_0_a0  [out: 0] { N: n0,     E: c0_a0, S: b0,     W: c0_a0 };
tile RL_1_a0  [out: 1] { N: n1,     E: c0_a0, S: b1,     W: c0_a0 };
// Left border turns into LR only when NOT all-1s (`c0_a0`); `c0_a1` leaves x=-1 unattached -> HALT!
tile TurnL    [out: B] { N: turn_L, E: c0_a0, S: wall_L, W: _     };

// Even rows (Left-to-Right): write precomputed n0/n1 and track all-1s (`a1` vs `a0`)
tile StartLR  [out: B] { N: wall_L, E: a1,    S: turn_L, W: _     };
tile LR_0_a0  [out: 0] { N: b0,     E: a0,    S: n0,     W: a0    };
tile LR_0_a1  [out: 0] { N: b0,     E: a0,    S: n0,     W: a1    };
tile LR_1_a0  [out: 1] { N: b1,     E: a0,    S: n1,     W: a0    };
tile LR_1_a1  [out: 1] { N: b1,     E: a1,    S: n1,     W: a1    };
// Right border turns into RL only when NOT all-1s (`a0`); `a1` leaves x=N unattached -> HALT!
tile TurnR    [out: B] { N: turn_R, E: _,     S: wall_R, W: a0    };
""",
    # 22 tile types (budget 22): Boustrophedon min/max bubble-transport sorter strictly in 0..N-1.
    "pt03_boustrophedon_bit_sort_crystal": """\
// Boustrophedon 2D cooperative bit-sorting crystal strictly inside 0 <= x < N (22 tile types).
// Odd rows (LR) carry max rightward and pack (min, max) at x=N-1;
// Even rows (RL) carry min leftward, detecting any (E=0, S=1) swap (`r0d`), halting once clean!
strength 2: L0, L1, R00, R01, R11;

// Odd rows (Left-to-Right): carry max East, write min North
tile LR_L0    [out: G] { N: L_gap, E: e0,  S: L0,    W: _   };
tile LR_L1    [out: G] { N: L_gap, E: e1,  S: L1,    W: _   };
tile LR_00    [out: 0] { N: m0,    E: e0,  S: b0,    W: e0  };
tile LR_01    [out: 0] { N: m0,    E: e1,  S: b1,    W: e0  };
tile LR_10    [out: 0] { N: m0,    E: e1,  S: b0,    W: e1  };
tile LR_11    [out: 1] { N: m1,    E: e1,  S: b1,    W: e1  };
tile LR_R00   [out: P] { N: R00,   E: _,   S: R0,    W: e0  };
tile LR_R01   [out: P] { N: R01,   E: _,   S: R1,    W: e0  };
tile LR_R10   [out: P] { N: R01,   E: _,   S: R0,    W: e1  };
tile LR_R11   [out: P] { N: R11,   E: _,   S: R1,    W: e1  };

// Even rows (Right-to-Left): carry min West, write max North, track dirty swap `r0d`
tile RL_R00   [out: 0] { N: R0,    E: _,   S: R00,   W: r0  };
tile RL_R01   [out: 1] { N: R1,    E: _,   S: R01,   W: r0  };
tile RL_R11   [out: 1] { N: R1,    E: _,   S: R11,   W: r1  };
tile RL_0_r0  [out: 0] { N: b0,    E: r0,  S: m0,    W: r0  };
tile RL_1_r0  [out: 1] { N: b1,    E: r0,  S: m1,    W: r0d };
tile RL_0_r1  [out: 1] { N: b1,    E: r1,  S: m0,    W: r0  };
tile RL_1_r1  [out: 1] { N: b1,    E: r1,  S: m1,    W: r1  };
tile RL_0_r0d [out: 0] { N: b0,    E: r0d, S: m0,    W: r0d };
tile RL_1_r0d [out: 1] { N: b1,    E: r0d, S: m1,    W: r0d };
tile RL_L_r0  [out: 0] { N: _,     E: r0,  S: L_gap, W: _   };
tile RL_L_r1  [out: 1] { N: _,     E: r1,  S: L_gap, W: _   };
tile RL_L_r0d [out: 0] { N: L0,    E: r0d, S: L_gap, W: _   };
""",
    # 22 tile types (budget 24): Iterative 0-1 pair cancellation across rows (`seek/need1/need0/done`).
    "pt04_2d_balanced_bits_crystal": """\
// 2D exact balanced bitstring (`#1 == #0`) cancellation crystal (22 tile types).
// Each LR pass cancels one (0, 1) pair into `X`; RL copies back.
// Reaches right wall in `seek` => all cancelled => YES; in `need0`/`need1` => imbalanced => NO.
strength 2: turn_L, turn_R;

// Odd rows (Left-to-Right): cancel one opposite pair per round-trip
tile StartLR   [out: B]   { N: wall_L, E: seek,  S: turn_L, W: _     };
tile LR_X_sk   [out: X]   { N: mX,     E: seek,  S: bX,     W: seek  };
tile LR_0_sk   [out: X]   { N: mX,     E: need1, S: b0,     W: seek  };
tile LR_1_sk   [out: X]   { N: mX,     E: need0, S: b1,     W: seek  };
tile LR_X_n1   [out: X]   { N: mX,     E: need1, S: bX,     W: need1 };
tile LR_0_n1   [out: 0]   { N: m0,     E: need1, S: b0,     W: need1 };
tile LR_1_n1   [out: X]   { N: mX,     E: done,  S: b1,     W: need1 };
tile LR_X_n0   [out: X]   { N: mX,     E: need0, S: bX,     W: need0 };
tile LR_1_n0   [out: 1]   { N: m1,     E: need0, S: b1,     W: need0 };
tile LR_0_n0   [out: X]   { N: mX,     E: done,  S: b0,     W: need0 };
tile LR_X_dn   [out: X]   { N: mX,     E: done,  S: bX,     W: done  };
tile LR_0_dn   [out: 0]   { N: m0,     E: done,  S: b0,     W: done  };
tile LR_1_dn   [out: 1]   { N: m1,     E: done,  S: b1,     W: done  };
tile End_YES   [out: YES] { N: _,      E: _,     S: wall_R, W: seek  };
tile End_NO1   [out: NO]  { N: _,      E: _,     S: wall_R, W: need1 };
tile End_NO0   [out: NO]  { N: _,      E: _,     S: wall_R, W: need0 };
tile End_GO    [out: B]   { N: turn_R, E: _,     S: wall_R, W: done  };

// Even rows (Right-to-Left): copy remaining bits back to x=-1
tile StartRL   [out: B]   { N: wall_R, E: _,     S: turn_R, W: ret   };
tile RL_0      [out: 0]   { N: b0,     E: ret,   S: m0,     W: ret   };
tile RL_1      [out: 1]   { N: b1,     E: ret,   S: m1,     W: ret   };
tile RL_X      [out: X]   { N: bX,     E: ret,   S: mX,     W: ret   };
tile TurnL     [out: B]   { N: turn_L, E: ret,   S: wall_L, W: _     };
""",
    # 28 tile types (budget 28): Shrinking inverted-pyramid layer-peeling palindrome crystal!
    "pt05_2d_palindrome_crystal": """\
// 2D inverted-pyramid layer-peeling palindrome crystal (28 tile types).
// Each LR pass peels the leftmost active bit (`f0`/`f1`), marks the next cell as new left edge (`Lw0`/`Lw1`),
// carries the peeled bit East (`c0`/`c1`), and compares it against the rightmost active bit (`R0`/`R1`).
// On match, the crystal shrinks by 1 on BOTH sides until 2 bits (`f*` + `R*`) or 1 middle bit (`Lw*` + `ret_R`) remain!
strength 2: L0, L1, ok_R, done_yes;

// Odd rows (LR): peel leftmost bit and check rightmost bit
tile LR_L0      [out: P]   { N: _,        E: f0,    S: L0,   W: _     };
tile LR_L1      [out: P]   { N: _,        E: f1,    S: L1,   W: _     };
tile LR_f0_0    [out: 0]   { N: Lw0,      E: c0,    S: b0,   W: f0    };
tile LR_f0_1    [out: 1]   { N: Lw1,      E: c0,    S: b1,   W: f0    };
tile LR_f1_0    [out: 0]   { N: Lw0,      E: c1,    S: b0,   W: f1    };
tile LR_f1_1    [out: 1]   { N: Lw1,      E: c1,    S: b1,   W: f1    };
tile LR_c0_0    [out: 0]   { N: b0,       E: c0,    S: b0,   W: c0    };
tile LR_c0_1    [out: 1]   { N: b1,       E: c0,    S: b1,   W: c0    };
tile LR_c1_0    [out: 0]   { N: b0,       E: c1,    S: b0,   W: c1    };
tile LR_c1_1    [out: 1]   { N: b1,       E: c1,    S: b1,   W: c1    };
tile LR_R_c0_0  [out: M]   { N: ok_R,     E: _,     S: R0,   W: c0    };
tile LR_R_c1_1  [out: M]   { N: ok_R,     E: _,     S: R1,   W: c1    };
tile LR_R_c0_1  [out: NO]  { N: _,        E: _,     S: R1,   W: c0    };
tile LR_R_c1_0  [out: NO]  { N: _,        E: _,     S: R0,   W: c1    };
tile LR_R_f0_0  [out: YES] { N: _,        E: _,     S: R0,   W: f0    };
tile LR_R_f1_1  [out: YES] { N: _,        E: _,     S: R1,   W: f1    };
tile LR_R_f0_1  [out: NO]  { N: _,        E: _,     S: R1,   W: f0    };
tile LR_R_f1_0  [out: NO]  { N: _,        E: _,     S: R0,   W: f1    };

// Even rows (RL): shrink right edge by 1, return to new left edge `Lw0`/`Lw1`
tile RL_start   [out: P]   { N: _,        E: _,     S: ok_R, W: ret_R };
tile RL_R0      [out: 0]   { N: R0,       E: ret_R, S: b0,   W: ret   };
tile RL_R1      [out: 1]   { N: R1,       E: ret_R, S: b1,   W: ret   };
tile RL_0       [out: 0]   { N: b0,       E: ret,   S: b0,   W: ret   };
tile RL_1       [out: 1]   { N: b1,       E: ret,   S: b1,   W: ret   };
tile RL_L0      [out: 0]   { N: L0,       E: ret,   S: Lw0,  W: _     };
tile RL_L1      [out: 1]   { N: L1,       E: ret,   S: Lw1,  W: _     };
tile RL_mid0    [out: 0]   { N: done_yes, E: ret_R, S: Lw0,  W: _     };
tile RL_mid1    [out: 1]   { N: done_yes, E: ret_R, S: Lw1,  W: _     };
tile TopYes     [out: YES] { N: _,        E: _,     S: done_yes, W: _ };
""",
    # 18 tile types (budget 26): Exact 2-row-per-step Rule 110 CA with cooperative L-frame nucleation!
    "pt06_2d_rule110_steps_crystal": """\
// 2D Rule 110 cellular automaton crystal (18 tile types, 2 rows per CA step).
// Rule 110 algebraic collapse for (L, C) -> function of R:
//   C=0 (any L): f_id  (next = R,     old C = 0)
//   L=0, C=1:    f_one (next = 1,     old C = 1)
//   L=1, C=1:    f_not (next = 1 - R, old C = 1)
// At right boundary R=0, Rule 110 always gives next = C (`turn0` / `turn1`).
strength 2: turn0, turn1;

// Odd rows (LR): cooperative nucleation at x=0 with West seed `step` (L = 0 boundary)
tile LR_L0    [out: B] { N: f_id,  E: e0, S: b0,    W: step };
tile LR_L1    [out: B] { N: f_one, E: e1, S: b1,    W: step };
tile LR_00    [out: B] { N: f_id,  E: e0, S: b0,    W: e0   };
tile LR_01    [out: B] { N: f_one, E: e1, S: b1,    W: e0   };
tile LR_10    [out: B] { N: f_id,  E: e0, S: b0,    W: e1   };
tile LR_11    [out: B] { N: f_not, E: e1, S: b1,    W: e1   };
tile LR_R_00  [out: B] { N: turn0, E: _,  S: R0,    W: e0   };
tile LR_R_10  [out: B] { N: turn0, E: _,  S: R0,    W: e1   };
tile LR_R_01  [out: B] { N: turn1, E: _,  S: R1,    W: e0   };
tile LR_R_11  [out: B] { N: turn1, E: _,  S: R1,    W: e1   };

// Even rows (RL): apply Rule 110 using R from East and propagate old C West
tile RL_R0    [out: 0] { N: R0,    E: _,  S: turn0, W: r0   };
tile RL_R1    [out: 1] { N: R1,    E: _,  S: turn1, W: r1   };
tile RL_id_0  [out: 0] { N: b0,    E: r0, S: f_id,  W: r0   };
tile RL_id_1  [out: 1] { N: b1,    E: r1, S: f_id,  W: r0   };
tile RL_one_0 [out: 1] { N: b1,    E: r0, S: f_one, W: r1   };
tile RL_one_1 [out: 1] { N: b1,    E: r1, S: f_one, W: r1   };
tile RL_not_0 [out: 1] { N: b1,    E: r0, S: f_not, W: r1   };
tile RL_not_1 [out: 0] { N: b0,    E: r1, S: f_not, W: r1   };
""",
}


# ---------------------------------------------------------------------------
# Lookup, Prompt Builder, Evaluator & Self-Verification
# ---------------------------------------------------------------------------


def get_synth_task(task_id: str) -> SynthTask:
    """Return a SynthTask by its unique ID."""
    for task in SYNTH_TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown PotetoTile synthesis task id: {task_id!r}")


def build_synth_prompt(task: SynthTask) -> str:
    """Build a self-contained synthesis prompt including the 1-page spec and public examples."""
    examples = "\n".join(
        f"- Example {idx}: {summary}"
        for idx, summary in enumerate(task.public_summaries, start=1)
    )
    return (
        f"{POTETOTILE_SPEC}\n\n"
        f"## Synthesis Task: {task.title} (`{task.id}`)\n\n"
        f"- Tile-type budget: `max_tile_types = {task.max_tile_types}`\n"
        f"- Attachment confluence: MUST be 100% deterministic across ALL attachment orders\n\n"
        f"{task.description}\n\n"
        f"### Public Examples\n{examples}\n\n"
        "Output ONLY valid PotetoTile source code inside a single fenced code block "
        "(```potetotile ... ```)."
    )


def evaluate_synth(
    task_id: str,
    source: str,
    include_hidden: bool = True,
    *,
    verify_confluence: bool = True,
    random_trials: int = 3,
) -> dict[str, Any]:
    """Evaluate a candidate PotetoTile source string against a synthesis task."""
    task = get_synth_task(task_id)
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
    """Verify all 6 synthesis reference solutions (42 tests) and both spec worked examples."""
    report: dict[str, dict[str, Any]] = {}

    for task in SYNTH_TASKS:
        source = REFERENCE_SOLUTIONS[task.id]
        parsed = pt.parse_tileset(source, max_tile_types=task.max_tile_types)
        eval_res = evaluate_synth(
            task.id,
            source,
            include_hidden=True,
            verify_confluence=True,
            random_trials=3,
        )
        report[task.id] = {
            "kind": "synthesis",
            "passed": bool(eval_res["passed"]),
            "num_passed": eval_res["num_passed"],
            "num_total": eval_res["num_total"],
            "num_tile_types": parsed.num_tile_types,
            "max_tile_types": task.max_tile_types,
            "error_type": eval_res["error_type"],
            "error_message": eval_res["error_message"],
        }

    # Verify worked examples too
    ex1 = WORKED_EXAMPLES[0]
    res1 = pt.simulate_atam(ex1["source"], ex1["seed"], verify_confluence=True)
    got1 = {pos: t.out for pos, t in res1.assembly.items()}
    report[ex1["name"]] = {
        "kind": "worked_example",
        "passed": got1 == ex1["expected"],
        "schedules_verified": res1.schedules_verified,
    }

    ex2 = WORKED_EXAMPLES[1]
    res2 = pt.simulate_atam(ex2["source"], ex2["seed"], verify_confluence=True)
    got2 = [
        [res2.assembly[(x, y)].out for x in range(4)]
        for y in (1, 2, 3)
    ]
    report[ex2["name"]] = {
        "kind": "worked_example",
        "passed": got2 == ex2["expected_rows"],
        "schedules_verified": res2.schedules_verified,
    }

    return report


__all__ = [
    "LANGUAGE_NAME",
    "POTETOTILE_SPEC",
    "LANGUAGE_SPEC",
    "SynthTask",
    "WORKED_EXAMPLES",
    "SYNTH_TASKS",
    "REFERENCE_SOLUTIONS",
    "get_synth_task",
    "build_synth_prompt",
    "evaluate_synth",
    "verify_all",
]
