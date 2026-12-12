"""Study 03 Real Language #11: `PotetoTile` — 2D Cooperative DNA Tile Self-Assembly
Programming Language (Erik Winfree's Abstract Tile Assembly Model, aTAM at tau = 2).

Inspired by Caltech / MIT DNA Nanotechnology & Molecular Computing (Erik Winfree 1998,
Paul Rothemund & Erik Winfree 2000/2004, David Doty).

Core computational model:
  - Strict finite alphabet of non-rotatable unit-square DNA tile types on Z^2
    (`+x = East`, `+y = North`).
  - Zero integers, zero loops, zero variables, zero global state, zero clock!
  - Each tile has 4 directional glues `(N, E, S, W)` (`_` = null glue of strength 0)
    and an optional output label `[out: <label>]` (defaults to the tile name).
  - Undeclared non-null glues default to strength `1`; strong glues are declared with
    `strength 2: g1, g2, ...;`.
  - Exact temperature `tau = 2` cooperative binding:
      A tile type `T` can attach at an empty site `(x, y)` iff the sum of strengths
      of matching non-null glues shared with its currently occupied orthogonal
      neighbors `(x, y+1), (x+1, y), (x, y-1), (x-1, y)` is `>= 2`.
      (Mismatching glues contribute `0` strength, per standard Winfree aTAM.)
  - Exact directedness / confluence enforcement (`NonDeterministicTileError`):
      1. At EVERY reachable frontier site `(x, y)` during simulation, if two or more
         distinct tile types are simultaneously attachable (`binding >= 2`), reject
         immediately with `NonDeterministicTileError`.
      2. Run multiple distinct attachment schedules (BFS, LIFO, coordinate-ascending,
         coordinate-descending, and randomized orders) and assert 100% identical
         final tile placement at every `(x, y)` coordinate!
  - Strict runaway growth bound (`RunawayGrowthError`) and static tile-type budget
    (`PotetoTileBudgetError`).

Public API:
  - `TileSpec`, `TileSet`, `SeedAssembly`, `SimulationResult`
  - `parse_tileset`, `simulate_atam`, `evaluate_tests`, `render_ascii`, `strict_equal`
  - Exceptions: `PotetoTileError`, `PotetoTileParseError`, `PotetoTileStaticError`,
    `PotetoTileBudgetError`, `PotetoTileRuntimeError`, `NonDeterministicTileError`,
    `RunawayGrowthError`
"""

from __future__ import annotations

import copy
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

NULL_GLUE = "_"
TAU = 2

# ---------------------------------------------------------------------------
# Exception Hierarchy
# ---------------------------------------------------------------------------


class PotetoTileError(Exception):
    """Base class for all PotetoTile language & aTAM simulation errors."""


class PotetoTileParseError(PotetoTileError):
    """Raised on lexical or syntactic errors in PotetoTile source code."""


class PotetoTileStaticError(PotetoTileError):
    """Raised on static semantic errors (duplicate tile, invalid strength, seed override)."""


class PotetoTileBudgetError(PotetoTileError):
    """Raised when a tileset exceeds a task's `max_tile_types` budget."""


class PotetoTileRuntimeError(PotetoTileError):
    """Base class for aTAM assembly simulation errors."""


class NonDeterministicTileError(PotetoTileRuntimeError):
    """Raised when >= 2 tile types can attach at the same site or schedules diverge."""

    def __init__(
        self,
        message: str,
        *,
        coord: tuple[int, int] | None = None,
        competing_tiles: tuple[str, ...] = (),
        schedule: str | None = None,
    ) -> None:
        super().__init__(message)
        self.coord = coord
        self.competing_tiles = competing_tiles
        self.schedule = schedule


class RunawayGrowthError(PotetoTileRuntimeError):
    """Raised when an assembly exceeds `max_tiles_placed` (infinite/runaway growth)."""

    def __init__(self, message: str, *, max_tiles_placed: int) -> None:
        super().__init__(message)
        self.max_tiles_placed = max_tiles_placed


# ---------------------------------------------------------------------------
# Core Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TileSpec:
    """Single non-rotatable square DNA tile type (or placed seed tile)."""

    name: str
    out: str
    north: str = NULL_GLUE
    east: str = NULL_GLUE
    south: str = NULL_GLUE
    west: str = NULL_GLUE
    is_seed: bool = False


@dataclass(frozen=True)
class TileSet:
    """Parsed PotetoTile program: finite tile types + explicit glue strength table."""

    tiles: tuple[TileSpec, ...]
    declared_strengths: dict[str, int] = field(default_factory=dict)

    @property
    def num_tile_types(self) -> int:
        return len(self.tiles)

    def glue_strength(self, glue: str) -> int:
        if glue == NULL_GLUE:
            return 0
        return self.declared_strengths.get(glue, 1)


@dataclass(frozen=True)
class SeedAssembly:
    """Initial pre-placed seed assembly for a PotetoTile simulation."""

    tiles: dict[tuple[int, int], TileSpec]
    glue_strengths: dict[str, int] = field(default_factory=dict)
    width: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def seed_glue_strength(self, glue: str) -> int:
        if glue == NULL_GLUE:
            return 0
        return self.glue_strengths.get(glue, 1)

    def all_seed_glues(self) -> set[str]:
        glues: set[str] = set()
        for tile in self.tiles.values():
            for g in (tile.north, tile.east, tile.south, tile.west):
                if g != NULL_GLUE:
                    glues.add(g)
        for g in self.glue_strengths:
            if g != NULL_GLUE:
                glues.add(g)
        return glues


@dataclass(frozen=True)
class SimulationResult:
    """Completed deterministic terminal assembly from `simulate_atam`."""

    assembly: dict[tuple[int, int], TileSpec]
    seed_coords: frozenset[tuple[int, int]]
    tiles_placed: int
    total_tiles: int
    min_x: int
    max_x: int
    min_y: int
    max_y: int
    schedules_verified: int
    attach_order: tuple[tuple[int, int, str], ...]

    @property
    def height(self) -> int:
        return self.max_y - self.min_y + 1

    @property
    def width(self) -> int:
        return self.max_x - self.min_x + 1

    def row_outputs(self, y: int, xs: Sequence[int]) -> list[str | None]:
        return [self.assembly[(x, y)].out if (x, y) in self.assembly else None for x in xs]


# ---------------------------------------------------------------------------
# Lexer & Recursive-Descent Parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Token:
    kind: str  # "WORD", "INT", "NEG_INT", "PUNCT", "EOF"
    value: str
    line: int
    col: int


_PUNCT_CHARS = frozenset(":;,{}[]")


def _tokenize(source: str) -> list[_Token]:
    tokens: list[_Token] = []
    n = len(source)
    i = 0
    line = 1
    col = 1

    while i < n:
        ch = source[i]
        if ch in " \t\r":
            i += 1
            col += 1
            continue
        if ch == "\n":
            i += 1
            line += 1
            col = 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            i += 2
            col += 2
            while i < n and source[i] != "\n":
                i += 1
                col += 1
            continue
        if ch in _PUNCT_CHARS:
            tokens.append(_Token("PUNCT", ch, line, col))
            i += 1
            col += 1
            continue
        if ch == "-" and i + 1 < n and source[i + 1].isdigit():
            start_col = col
            j = i + 1
            while j < n and source[j].isdigit():
                j += 1
            if j < n and (source[j].isalpha() or source[j] == "_"):
                raise PotetoTileParseError(
                    f"Line {line}, col {start_col}: invalid negative token '{source[i:j + 1]}'"
                )
            tokens.append(_Token("NEG_INT", source[i:j], line, start_col))
            col += j - i
            i = j
            continue
        if ch.isalnum() or ch == "_":
            start_col = col
            j = i
            while j < n and (source[j].isalnum() or source[j] == "_"):
                j += 1
            lexeme = source[i:j]
            kind = "INT" if lexeme.isdigit() else "WORD"
            tokens.append(_Token(kind, lexeme, line, start_col))
            col += j - i
            i = j
            continue
        raise PotetoTileParseError(
            f"Line {line}, col {col}: unexpected character {ch!r}"
        )

    tokens.append(_Token("EOF", "", line, col))
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> _Token:
        return self.tokens[self.pos]

    def advance(self) -> _Token:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def expect_punct(self, ch: str) -> _Token:
        tok = self.peek()
        if tok.kind == "PUNCT" and tok.value == ch:
            return self.advance()
        raise PotetoTileParseError(
            f"Line {tok.line}, col {tok.col}: expected '{ch}', got {tok.value or 'EOF'!r}"
        )

    def expect_word(self, word: str) -> _Token:
        tok = self.peek()
        if tok.kind == "WORD" and tok.value == word:
            return self.advance()
        raise PotetoTileParseError(
            f"Line {tok.line}, col {tok.col}: expected '{word}', got {tok.value or 'EOF'!r}"
        )

    def parse_glue_token(self, *, allow_null: bool) -> tuple[str, _Token]:
        tok = self.peek()
        if tok.kind in ("WORD", "INT"):
            self.advance()
            if tok.value == NULL_GLUE and not allow_null:
                raise PotetoTileStaticError(
                    f"Line {tok.line}, col {tok.col}: null glue '_' cannot have an explicit strength declaration"
                )
            return tok.value, tok
        raise PotetoTileParseError(
            f"Line {tok.line}, col {tok.col}: expected glue identifier, got {tok.value or 'EOF'!r}"
        )

    def parse_tile_name(self) -> tuple[str, _Token]:
        tok = self.peek()
        if tok.kind != "WORD":
            raise PotetoTileParseError(
                f"Line {tok.line}, col {tok.col}: expected tile name identifier, got {tok.value or 'EOF'!r}"
            )
        if tok.value == NULL_GLUE or tok.value in ("tile", "strength"):
            raise PotetoTileParseError(
                f"Line {tok.line}, col {tok.col}: invalid tile name {tok.value!r}"
            )
        if tok.value[0].isdigit():
            raise PotetoTileParseError(
                f"Line {tok.line}, col {tok.col}: tile name {tok.value!r} must not start with a digit"
            )
        self.advance()
        return tok.value, tok

    def parse_out_label(self) -> str:
        tok = self.peek()
        if tok.kind in ("WORD", "INT", "NEG_INT"):
            self.advance()
            return tok.value
        raise PotetoTileParseError(
            f"Line {tok.line}, col {tok.col}: expected output label after 'out:', got {tok.value or 'EOF'!r}"
        )

    def parse_program(self) -> TileSet:
        strengths: dict[str, int] = {}
        tiles: list[TileSpec] = []
        seen_tile_names: set[str] = set()

        while self.peek().kind != "EOF":
            tok = self.peek()
            if tok.kind == "WORD" and tok.value == "strength":
                self._parse_strength_decl(strengths)
            elif tok.kind == "WORD" and tok.value == "tile":
                tile = self._parse_tile_decl(seen_tile_names)
                tiles.append(tile)
            else:
                raise PotetoTileParseError(
                    f"Line {tok.line}, col {tok.col}: expected 'strength' or 'tile' declaration, "
                    f"got {tok.value!r}"
                )

        if not tiles:
            raise PotetoTileStaticError("Tileset must declare at least one `tile` type")

        return TileSet(tiles=tuple(tiles), declared_strengths=strengths)

    def _parse_strength_decl(self, strengths: dict[str, int]) -> None:
        self.expect_word("strength")
        val_tok = self.peek()
        if val_tok.kind != "INT":
            raise PotetoTileParseError(
                f"Line {val_tok.line}, col {val_tok.col}: expected integer strength (1 or 2), "
                f"got {val_tok.value or 'EOF'!r}"
            )
        self.advance()
        strength_val = int(val_tok.value)
        if strength_val not in (1, 2):
            raise PotetoTileStaticError(
                f"Line {val_tok.line}, col {val_tok.col}: glue strength must be 1 or 2 "
                f"(tau=2 aTAM; null glue '_' has implicit strength 0), got {strength_val}"
            )
        self.expect_punct(":")
        glue_names: list[tuple[str, _Token]] = []
        g, gtok = self.parse_glue_token(allow_null=False)
        glue_names.append((g, gtok))
        while self.peek().kind == "PUNCT" and self.peek().value == ",":
            self.advance()
            if self.peek().kind == "PUNCT" and self.peek().value == ";":
                break
            g, gtok = self.parse_glue_token(allow_null=False)
            glue_names.append((g, gtok))
        self.expect_punct(";")

        for g, gtok in glue_names:
            prev = strengths.get(g)
            if prev is not None and prev != strength_val:
                raise PotetoTileStaticError(
                    f"Line {gtok.line}, col {gtok.col}: conflicting strength declarations for "
                    f"glue '{g}' ({prev} vs {strength_val})"
                )
            strengths[g] = strength_val

    def _parse_tile_decl(self, seen_tile_names: set[str]) -> TileSpec:
        self.expect_word("tile")
        name, name_tok = self.parse_tile_name()
        if name in seen_tile_names:
            raise PotetoTileStaticError(
                f"Line {name_tok.line}, col {name_tok.col}: duplicate tile name '{name}'"
            )
        seen_tile_names.add(name)

        out_label = name
        if self.peek().kind == "PUNCT" and self.peek().value == "[":
            self.advance()
            self.expect_word("out")
            self.expect_punct(":")
            out_label = self.parse_out_label()
            self.expect_punct("]")

        self.expect_punct("{")
        sides: dict[str, str] = {}
        while not (self.peek().kind == "PUNCT" and self.peek().value == "}"):
            side_tok = self.peek()
            if side_tok.kind != "WORD" or side_tok.value not in ("N", "E", "S", "W"):
                raise PotetoTileParseError(
                    f"Line {side_tok.line}, col {side_tok.col}: expected side 'N', 'E', 'S', or 'W', "
                    f"got {side_tok.value or 'EOF'!r}"
                )
            self.advance()
            side = side_tok.value
            if side in sides:
                raise PotetoTileParseError(
                    f"Line {side_tok.line}, col {side_tok.col}: duplicate side '{side}' in tile '{name}'"
                )
            self.expect_punct(":")
            glue, _ = self.parse_glue_token(allow_null=True)
            sides[side] = glue
            if self.peek().kind == "PUNCT" and self.peek().value == ",":
                self.advance()
            elif not (self.peek().kind == "PUNCT" and self.peek().value == "}"):
                bad = self.peek()
                raise PotetoTileParseError(
                    f"Line {bad.line}, col {bad.col}: expected ',' or '}}' in tile '{name}', "
                    f"got {bad.value or 'EOF'!r}"
                )

        if not sides:
            raise PotetoTileParseError(
                f"Line {name_tok.line}, col {name_tok.col}: tile '{name}' body '{{}}' cannot be empty"
            )
        self.expect_punct("}")
        if self.peek().kind == "PUNCT" and self.peek().value == ";":
            self.advance()

        return TileSpec(
            name=name,
            out=out_label,
            north=sides.get("N", NULL_GLUE),
            east=sides.get("E", NULL_GLUE),
            south=sides.get("S", NULL_GLUE),
            west=sides.get("W", NULL_GLUE),
            is_seed=False,
        )


def parse_tileset(source: str, *, max_tile_types: int | None = None) -> TileSet:
    """Parse PotetoTile source code into a validated `TileSet`."""
    if not isinstance(source, str) or not source.strip():
        raise PotetoTileParseError("Empty PotetoTile source code")
    tokens = _tokenize(source)
    tileset = _Parser(tokens).parse_program()
    if max_tile_types is not None and tileset.num_tile_types > max_tile_types:
        raise PotetoTileBudgetError(
            f"Tileset declares {tileset.num_tile_types} tile types, "
            f"exceeding budget max_tile_types={max_tile_types}"
        )
    return tileset


# ---------------------------------------------------------------------------
# Exact aTAM (tau = 2) Cooperative Binding & Confluence Simulator
# ---------------------------------------------------------------------------


_NEIGHBOR_DELTAS: tuple[tuple[int, int], ...] = (
    (0, 1),   # N
    (1, 0),   # E
    (0, -1),  # S
    (-1, 0),  # W
)


def _compile_for_simulation(
    tileset: TileSet,
    seed: SeedAssembly,
) -> tuple[
    dict[tuple[int, int], tuple[int, int, int, int, TileSpec]],
    list[tuple[int, int, int, int, TileSpec]],
    list[int],
    dict[int, tuple[int, ...]],
    dict[int, tuple[int, ...]],
    dict[int, tuple[int, ...]],
    dict[int, tuple[int, ...]],
]:
    """Validate seed glue strengths and compile tiles into integer-indexed tables."""
    if not seed.tiles:
        raise PotetoTileStaticError("SeedAssembly must contain at least one seed tile")

    seed_glues = seed.all_seed_glues()
    for g, declared_s in tileset.declared_strengths.items():
        if g in seed_glues:
            expected_s = seed.seed_glue_strength(g)
            if declared_s != expected_s:
                raise PotetoTileStaticError(
                    f"Cannot override task-defined seed glue '{g}' strength "
                    f"(seed requires strength {expected_s}, program declared strength {declared_s})"
                )

    glue_to_id: dict[str, int] = {NULL_GLUE: 0}
    strength_by_id: list[int] = [0]

    def intern(g: str) -> int:
        gid = glue_to_id.get(g)
        if gid is not None:
            return gid
        gid = len(strength_by_id)
        glue_to_id[g] = gid
        if g in seed_glues:
            s = seed.seed_glue_strength(g)
        else:
            s = tileset.glue_strength(g)
        strength_by_id.append(s)
        return gid

    seed_grid: dict[tuple[int, int], tuple[int, int, int, int, TileSpec]] = {}
    for pos, tile in seed.tiles.items():
        seed_grid[pos] = (
            intern(tile.north),
            intern(tile.east),
            intern(tile.south),
            intern(tile.west),
            tile,
        )

    compiled_tiles: list[tuple[int, int, int, int, TileSpec]] = []
    by_n_mut: dict[int, list[int]] = {}
    by_e_mut: dict[int, list[int]] = {}
    by_s_mut: dict[int, list[int]] = {}
    by_w_mut: dict[int, list[int]] = {}

    for idx, tile in enumerate(tileset.tiles):
        nid = intern(tile.north)
        eid = intern(tile.east)
        sid = intern(tile.south)
        wid = intern(tile.west)
        compiled_tiles.append((nid, eid, sid, wid, tile))
        if nid:
            by_n_mut.setdefault(nid, []).append(idx)
        if eid:
            by_e_mut.setdefault(eid, []).append(idx)
        if sid:
            by_s_mut.setdefault(sid, []).append(idx)
        if wid:
            by_w_mut.setdefault(wid, []).append(idx)

    by_n = {k: tuple(v) for k, v in by_n_mut.items()}
    by_e = {k: tuple(v) for k, v in by_e_mut.items()}
    by_s = {k: tuple(v) for k, v in by_s_mut.items()}
    by_w = {k: tuple(v) for k, v in by_w_mut.items()}

    return seed_grid, compiled_tiles, strength_by_id, by_n, by_e, by_s, by_w


def _run_single_schedule(
    schedule_name: str,
    seed_grid: dict[tuple[int, int], tuple[int, int, int, int, TileSpec]],
    compiled_tiles: list[tuple[int, int, int, int, TileSpec]],
    strength_by_id: list[int],
    by_n: dict[int, tuple[int, ...]],
    by_e: dict[int, tuple[int, ...]],
    by_s: dict[int, tuple[int, ...]],
    by_w: dict[int, tuple[int, ...]],
    *,
    max_tiles_placed: int,
    rng_seed: int | None = None,
) -> tuple[dict[tuple[int, int], tuple[int, int, int, int, TileSpec]], int, list[tuple[int, int, str]]]:
    """Execute one deterministic or randomized attachment schedule with exact local uniqueness."""
    grid = dict(seed_grid)
    ready: dict[tuple[int, int], int] = {}
    fifo: deque[tuple[int, int]] = deque()
    lifo: list[tuple[int, int]] = []
    rng = random.Random(rng_seed) if rng_seed is not None else None

    def find_attachable(x: int, y: int) -> list[int]:
        # Neighbor exposed glues facing empty site (x, y):
        #   North neighbor (x, y+1)'s south glue -> matches tile's N glue (index 2 of tuple)
        #   East  neighbor (x+1, y)'s west  glue -> matches tile's E glue (index 3 of tuple)
        #   South neighbor (x, y-1)'s north glue -> matches tile's S glue (index 0 of tuple)
        #   West  neighbor (x-1, y)'s east  glue -> matches tile's W glue (index 1 of tuple)
        nb_n = grid.get((x, y + 1))
        nb_e = grid.get((x + 1, y))
        nb_s = grid.get((x, y - 1))
        nb_w = grid.get((x - 1, y))

        gn = nb_n[2] if nb_n is not None else 0
        ge = nb_e[3] if nb_e is not None else 0
        gs = nb_s[0] if nb_s is not None else 0
        gw = nb_w[1] if nb_w is not None else 0

        if (
            strength_by_id[gn]
            + strength_by_id[ge]
            + strength_by_id[gs]
            + strength_by_id[gw]
            < TAU
        ):
            return []

        scores: dict[int, int] = {}
        if gn:
            w = strength_by_id[gn]
            for tidx in by_n.get(gn, ()):
                scores[tidx] = scores.get(tidx, 0) + w
        if ge:
            w = strength_by_id[ge]
            for tidx in by_e.get(ge, ()):
                scores[tidx] = scores.get(tidx, 0) + w
        if gs:
            w = strength_by_id[gs]
            for tidx in by_s.get(gs, ()):
                scores[tidx] = scores.get(tidx, 0) + w
        if gw:
            w = strength_by_id[gw]
            for tidx in by_w.get(gw, ()):
                scores[tidx] = scores.get(tidx, 0) + w

        return [tidx for tidx, sc in scores.items() if sc >= TAU]

    def inspect_site(pos: tuple[int, int]) -> None:
        if pos in grid:
            return
        matches = find_attachable(pos[0], pos[1])
        if len(matches) >= 2:
            names = tuple(sorted(compiled_tiles[m][4].name for m in matches))
            raise NonDeterministicTileError(
                f"Nondeterministic attachment at {pos} under schedule '{schedule_name}': "
                f"multiple tile types can bind with strength >= {TAU}: {list(names)}",
                coord=pos,
                competing_tiles=names,
                schedule=schedule_name,
            )
        if len(matches) == 1:
            tidx = matches[0]
            prev = ready.get(pos)
            if prev is None:
                ready[pos] = tidx
                if schedule_name == "bfs":
                    fifo.append(pos)
                elif schedule_name == "lifo":
                    lifo.append(pos)
            elif prev != tidx:
                names = tuple(sorted((compiled_tiles[prev][4].name, compiled_tiles[tidx][4].name)))
                raise NonDeterministicTileError(
                    f"Nondeterministic attachment change at {pos} under schedule '{schedule_name}': "
                    f"{list(names)}",
                    coord=pos,
                    competing_tiles=names,
                    schedule=schedule_name,
                )

    # Seed initial frontier in deterministic sorted coordinate order
    initial_frontier: set[tuple[int, int]] = set()
    for sx, sy in seed_grid:
        for dx, dy in _NEIGHBOR_DELTAS:
            npos = (sx + dx, sy + dy)
            if npos not in grid:
                initial_frontier.add(npos)
    for pos in sorted(initial_frontier, key=lambda p: (p[1], p[0])):
        inspect_site(pos)

    placed = 0
    attach_order: list[tuple[int, int, str]] = []

    while ready:
        if schedule_name == "bfs":
            while True:
                pos = fifo.popleft()
                if pos in ready:
                    break
        elif schedule_name == "lifo":
            while True:
                pos = lifo.pop()
                if pos in ready:
                    break
        elif schedule_name == "coord_asc":
            pos = min(ready.keys(), key=lambda p: (p[1], p[0]))
        elif schedule_name == "coord_desc":
            pos = max(ready.keys(), key=lambda p: (p[1], p[0]))
        elif schedule_name.startswith("random"):
            assert rng is not None
            keys = sorted(ready.keys(), key=lambda p: (p[1], p[0]))
            pos = rng.choice(keys)
        else:
            raise ValueError(f"Unknown attachment schedule: {schedule_name!r}")

        tidx = ready.pop(pos)
        placed += 1
        if placed > max_tiles_placed:
            raise RunawayGrowthError(
                f"Runaway assembly growth under schedule '{schedule_name}': "
                f"exceeded max_tiles_placed={max_tiles_placed} at {pos}",
                max_tiles_placed=max_tiles_placed,
            )

        tile_entry = compiled_tiles[tidx]
        grid[pos] = tile_entry
        attach_order.append((pos[0], pos[1], tile_entry[4].name))

        px, py = pos
        for dx, dy in _NEIGHBOR_DELTAS:
            npos = (px + dx, py + dy)
            if npos not in grid:
                inspect_site(npos)

    return grid, placed, attach_order


def simulate_atam(
    tileset: str | TileSet,
    seed: SeedAssembly,
    *,
    max_tile_types: int | None = None,
    max_tiles_placed: int = 500,
    verify_confluence: bool = True,
    random_trials: int = 3,
) -> SimulationResult:
    """Simulate a PotetoTile tileset on `seed` under exact tau = 2 aTAM semantics.

    When `verify_confluence=True` (default), verifies BOTH local frontier uniqueness
    at every step AND exact final-assembly confluence across BFS, LIFO, coordinate-
    ascending, coordinate-descending, and `random_trials` randomized schedules.
    """
    parsed = (
        parse_tileset(tileset, max_tile_types=max_tile_types)
        if isinstance(tileset, str)
        else tileset
    )
    if max_tile_types is not None and parsed.num_tile_types > max_tile_types:
        raise PotetoTileBudgetError(
            f"Tileset declares {parsed.num_tile_types} tile types, "
            f"exceeding budget max_tile_types={max_tile_types}"
        )

    (
        seed_grid,
        compiled_tiles,
        strength_by_id,
        by_n,
        by_e,
        by_s,
        by_w,
    ) = _compile_for_simulation(parsed, seed)

    schedules: list[tuple[str, int | None]] = [("bfs", None)]
    if verify_confluence:
        schedules.extend(
            [
                ("lifo", None),
                ("coord_desc", None),
                ("coord_asc", None),
            ]
        )
        for trial in range(random_trials):
            schedules.append((f"random_{trial}", 1009 * (trial + 1) + 37))

    ref_grid, ref_placed, ref_order = _run_single_schedule(
        schedules[0][0],
        seed_grid,
        compiled_tiles,
        strength_by_id,
        by_n,
        by_e,
        by_s,
        by_w,
        max_tiles_placed=max_tiles_placed,
        rng_seed=schedules[0][1],
    )

    for sched_name, rseed in schedules[1:]:
        alt_grid, _, _ = _run_single_schedule(
            sched_name,
            seed_grid,
            compiled_tiles,
            strength_by_id,
            by_n,
            by_e,
            by_s,
            by_w,
            max_tiles_placed=max_tiles_placed,
            rng_seed=rseed,
        )
        if alt_grid.keys() != ref_grid.keys():
            diff_coords = sorted(
                set(ref_grid.keys()) ^ set(alt_grid.keys()),
                key=lambda p: (p[1], p[0]),
            )
            c = diff_coords[0]
            ref_t = ref_grid[c][4].name if c in ref_grid else "<empty>"
            alt_t = alt_grid[c][4].name if c in alt_grid else "<empty>"
            raise NonDeterministicTileError(
                f"Schedule confluence failure between 'bfs' and '{sched_name}' at {c}: "
                f"'bfs' placed {ref_t}, '{sched_name}' placed {alt_t}",
                coord=c,
                competing_tiles=tuple(sorted((ref_t, alt_t))),
                schedule=sched_name,
            )
        for pos in sorted(ref_grid.keys(), key=lambda p: (p[1], p[0])):
            ref_name = ref_grid[pos][4].name
            alt_name = alt_grid[pos][4].name
            if ref_name != alt_name:
                raise NonDeterministicTileError(
                    f"Schedule confluence failure between 'bfs' and '{sched_name}' at {pos}: "
                    f"'bfs' placed {ref_name}, '{sched_name}' placed {alt_name}",
                    coord=pos,
                    competing_tiles=tuple(sorted((ref_name, alt_name))),
                    schedule=sched_name,
                )

    assembly = {pos: entry[4] for pos, entry in ref_grid.items()}
    xs = [p[0] for p in assembly]
    ys = [p[1] for p in assembly]
    return SimulationResult(
        assembly=assembly,
        seed_coords=frozenset(seed.tiles.keys()),
        tiles_placed=ref_placed,
        total_tiles=len(assembly),
        min_x=min(xs),
        max_x=max(xs),
        min_y=min(ys),
        max_y=max(ys),
        schedules_verified=len(schedules),
        attach_order=tuple(ref_order),
    )


# ---------------------------------------------------------------------------
# Diagnostics, Strict Equality & Study 01/02/03 Compatible Evaluator
# ---------------------------------------------------------------------------


def render_ascii(res: SimulationResult, *, cell_width: int = 3) -> str:
    """Render a terminal 2D crystal as a North-up ASCII grid of tile output labels."""
    lines: list[str] = []
    for y in range(res.max_y, res.min_y - 1, -1):
        row_cells: list[str] = []
        for x in range(res.min_x, res.max_x + 1):
            tile = res.assembly.get((x, y))
            tok = "." if tile is None else tile.out
            row_cells.append(tok.rjust(cell_width))
        lines.append(f"y={y:2d} | " + " ".join(row_cells))
    return "\n".join(lines)


def strict_equal(a: Any, b: Any) -> bool:
    """Strict structural equality distinguishing `bool` from `int` (`True != 1`)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, set):
        return a == b
    return bool(a == b)


def _default_extractor(res: SimulationResult, _seed: SeedAssembly) -> dict[tuple[int, int], str]:
    return {pos: tile.out for pos, tile in res.assembly.items()}


def evaluate_tests(
    source: str,
    tests: Sequence[tuple[SeedAssembly, Any]],
    *,
    checker: Callable[[SimulationResult, SeedAssembly, Any], tuple[bool, Any, str | None]] | None = None,
    extractor: Callable[[SimulationResult, SeedAssembly], Any] | None = None,
    max_tile_types: int | None = None,
    max_tiles_placed: int = 500,
    verify_confluence: bool = True,
    random_trials: int = 3,
) -> dict[str, Any]:
    """Evaluate PotetoTile `source` against `(SeedAssembly, expected)` test cases.

    Follows the Study 01/02/03 evaluation dict schema:
      `passed`, `num_passed`, `num_total`, `error_type`, `error_message`, `first_failure`.
    On output mismatch, `error_type` is always `"WrongAnswer"` (never `None`).
    """
    num_total = len(tests)
    try:
        tileset = parse_tileset(source, max_tile_types=max_tile_types)
    except PotetoTileError as err:
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": num_total,
            "error_type": type(err).__name__,
            "error_message": str(err),
            "first_failure": None,
        }

    num_passed = 0
    first_failure: dict[str, Any] | None = None

    for idx, (seed, expected) in enumerate(tests):
        try:
            sim_res = simulate_atam(
                tileset,
                seed,
                max_tile_types=max_tile_types,
                max_tiles_placed=max_tiles_placed,
                verify_confluence=verify_confluence,
                random_trials=random_trials,
            )
        except PotetoTileError as err:
            if first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "seed_meta": dict(seed.metadata),
                    "expected": copy.deepcopy(expected),
                    "actual": None,
                    "error_type": type(err).__name__,
                    "error_message": str(err),
                }
            continue

        if checker is not None:
            ok, actual, reason = checker(sim_res, seed, expected)
            if ok:
                num_passed += 1
            elif first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "seed_meta": dict(seed.metadata),
                    "expected": copy.deepcopy(expected),
                    "actual": actual,
                    "error_type": "WrongAnswer",
                    "error_message": (
                        f"Test {idx} ({seed.metadata}): {reason or f'expected {expected!r}, got {actual!r}'}"
                    ),
                }
        else:
            ext = extractor if extractor is not None else _default_extractor
            actual = ext(sim_res, seed)
            if strict_equal(actual, expected):
                num_passed += 1
            elif first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "seed_meta": dict(seed.metadata),
                    "expected": copy.deepcopy(expected),
                    "actual": actual,
                    "error_type": "WrongAnswer",
                    "error_message": (
                        f"Test {idx} ({seed.metadata}): expected {expected!r}, got {actual!r}"
                    ),
                }

    passed = num_passed == num_total
    return {
        "passed": passed,
        "num_passed": num_passed,
        "num_total": num_total,
        "error_type": None if first_failure is None else first_failure["error_type"],
        "error_message": None if first_failure is None else first_failure["error_message"],
        "first_failure": first_failure,
        "num_tile_types": tileset.num_tile_types,
    }


__all__ = [
    "NULL_GLUE",
    "TAU",
    "PotetoTileError",
    "PotetoTileParseError",
    "PotetoTileStaticError",
    "PotetoTileBudgetError",
    "PotetoTileRuntimeError",
    "NonDeterministicTileError",
    "RunawayGrowthError",
    "TileSpec",
    "TileSet",
    "SeedAssembly",
    "SimulationResult",
    "parse_tileset",
    "simulate_atam",
    "render_ascii",
    "strict_equal",
    "evaluate_tests",
]
