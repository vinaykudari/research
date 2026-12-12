"""PotetoChem: Population Protocol & Rate-Independent Chemical Reaction Network (CRN)
programming language backed by an exact multiset-BFS + iterative Tarjan-SCC
stable-consensus and confluence model checker.

Two supported execution paradigms:
  1. Rate-Independent Terminating CRNs (`mode="crn"`):
       - Reactions have stoichiometry `1 <= sum(LHS) <= 3` and `0 <= sum(RHS) <= 3`.
       - No `output YES/NO` block; output is the terminal count of a designated species
         (typically `Y`).
       - Correct iff across 100% of reachable multiset states and firing orders:
           * Zero divergence (bounded molecule count / state space).
           * Zero livelock (every bottom SCC is a single deadlocked state with 0 enabled
             reactions).
           * 100% confluence (every terminal state has `state[out_species] == expected_y`).
  2. 2-in/2-out Population Protocols (`mode="population"`, Angluin et al.):
       - Every reaction is strictly bimolecular and mass-conserving:
         `sum(LHS) == 2` and `sum(RHS) == 2`.
       - `output YES: ...; output NO: ...;` partitions 100% of declared species into
         boolean output votes.
       - Stably computes `expected` ("YES" or "NO") from initial multiset `s0` under
         100% of fair meeting schedules iff EVERY Bottom (Terminal) SCC of the exact
         reachable state graph consists solely of 100%-unanimous `expected` states.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Literal


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PotetoChemError(Exception):
    """Base error for PotetoChem parsing, static validation, and model checking."""


class PotetoChemParseError(PotetoChemError):
    """Syntax or static-semantic error in a PotetoChem source program."""


class PotetoChemBudgetError(PotetoChemError):
    """Static species/reaction budget, mode stoichiometry, or interface violation."""


class ConfluenceViolation(PotetoChemError):
    """A terminating CRN reached a terminal state with the wrong output count."""


class LivelockError(PotetoChemError):
    """A CRN entered a bottom SCC that never terminates (cycle or self-loop)."""


class DivergenceError(PotetoChemError):
    """State space or molecule count exceeded bounds (unbounded growth / divergence)."""


class StableConsensusViolation(PotetoChemError):
    """A Population Protocol has a bottom SCC containing non-unanimous or wrong votes."""


_VIOLATION_CLASSES: dict[str, type[PotetoChemError]] = {
    "ConfluenceViolation": ConfluenceViolation,
    "LivelockError": LivelockError,
    "DivergenceError": DivergenceError,
    "StableConsensusViolation": StableConsensusViolation,
}


# ---------------------------------------------------------------------------
# Lexer
# ---------------------------------------------------------------------------

RESERVED_KEYWORDS: frozenset[str] = frozenset(
    {"species", "output", "reactions", "YES", "NO"}
)

SINGLE_CHAR_TOKENS: frozenset[str] = frozenset(",;:+{}")


@dataclass(frozen=True)
class Token:
    kind: str  # "IDENT", "INT", "KW", "ARROW", "SYM", "EOF"
    value: str
    line: int
    col: int


def tokenize(source: str) -> list[Token]:
    """Tokenize PotetoChem source code (with `//` line comments)."""
    tokens: list[Token] = []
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
        if ch == "-" and i + 1 < n and source[i + 1] == ">":
            tokens.append(Token("ARROW", "->", line, col))
            i += 2
            col += 2
            continue
        if ch in SINGLE_CHAR_TOKENS:
            tokens.append(Token("SYM", ch, line, col))
            i += 1
            col += 1
            continue
        if ch.isdigit():
            start_col = col
            j = i
            while j < n and source[j].isdigit():
                j += 1
            # Reject identifiers starting with digits like `2A` without space?
            # Wait: let's check if an identifier immediately follows digits -> syntax error
            # so `2 A` is required (clean, unambiguous stoichiometry syntax).
            if j < n and (source[j].isalpha() or source[j] == "_"):
                raise PotetoChemParseError(
                    f"Line {line}, col {start_col}: missing whitespace between "
                    f"stoichiometric coefficient {source[i:j]!r} and species identifier"
                )
            tokens.append(Token("INT", source[i:j], line, start_col))
            col += j - i
            i = j
            continue
        if ch.isalpha() or ch == "_":
            start_col = col
            j = i
            while j < n and (source[j].isalnum() or source[j] == "_"):
                j += 1
            word = source[i:j]
            kind = "KW" if word in RESERVED_KEYWORDS else "IDENT"
            tokens.append(Token(kind, word, line, start_col))
            col += j - i
            i = j
            continue
        raise PotetoChemParseError(
            f"Line {line}, col {col}: unexpected character {ch!r}"
        )

    tokens.append(Token("EOF", "", line, col))
    return tokens


# ---------------------------------------------------------------------------
# AST / Compiled Program
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Reaction:
    """A single compiled chemical reaction with 0-based index."""

    index: int
    lhs: tuple[tuple[int, int], ...]      # ((sp_idx, count), ...) sorted by sp_idx
    rhs: tuple[tuple[int, int], ...]      # ((sp_idx, count), ...) sorted by sp_idx
    delta: tuple[tuple[int, int], ...]    # ((sp_idx, net_change), ...) non-zero only
    lhs_total: int
    rhs_total: int
    net_mass: int
    lhs_dict: dict[str, int]
    rhs_dict: dict[str, int]
    text: str


@dataclass(frozen=True)
class ChemProgram:
    """Parsed and compiled PotetoChem program."""

    species: tuple[str, ...]
    species_index: dict[str, int]
    reactions: tuple[Reaction, ...]
    output_yes: tuple[str, ...] | None
    output_no: tuple[str, ...] | None
    output_map: dict[str, str] | None
    yes_mask: tuple[bool, ...] | None


def _format_multiset(counts: dict[str, int], order: tuple[str, ...]) -> str:
    parts: list[str] = []
    for sp in order:
        c = counts.get(sp, 0)
        if c == 1:
            parts.append(sp)
        elif c > 1:
            parts.append(f"{c} {sp}")
    return " + ".join(parts) if parts else "0"


# ---------------------------------------------------------------------------
# Recursive-Descent Parser
# ---------------------------------------------------------------------------


class _Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> Token:
        return self.tokens[self.pos]

    def advance(self) -> Token:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def expect(self, kind: str, value: str | None = None) -> Token:
        tok = self.peek()
        if tok.kind != kind or (value is not None and tok.value != value):
            exp = f"{value!r}" if value is not None else kind
            got = f"{tok.value!r}" if tok.value else tok.kind
            raise PotetoChemParseError(
                f"Line {tok.line}, col {tok.col}: expected {exp}, got {got}"
            )
        return self.advance()

    def parse_program(self) -> ChemProgram:
        species_list: list[str] = []
        species_seen: set[str] = set()
        output_yes_raw: list[tuple[str, Token]] | None = None
        output_no_raw: list[tuple[str, Token]] | None = None
        raw_reactions: list[tuple[dict[str, int], dict[str, int], list[Token]]] | None = None

        while self.peek().kind != "EOF":
            tok = self.peek()
            if tok.kind == "KW" and tok.value == "species":
                self._parse_species_decl(species_list, species_seen)
            elif tok.kind == "KW" and tok.value == "output":
                label, items = self._parse_output_decl()
                if label == "YES":
                    if output_yes_raw is not None:
                        raise PotetoChemParseError(
                            f"Line {tok.line}, col {tok.col}: duplicate 'output YES' declaration"
                        )
                    output_yes_raw = items
                else:
                    if output_no_raw is not None:
                        raise PotetoChemParseError(
                            f"Line {tok.line}, col {tok.col}: duplicate 'output NO' declaration"
                        )
                    output_no_raw = items
            elif tok.kind == "KW" and tok.value == "reactions":
                if raw_reactions is not None:
                    raise PotetoChemParseError(
                        f"Line {tok.line}, col {tok.col}: duplicate 'reactions' block"
                    )
                raw_reactions = self._parse_reactions_block()
            else:
                raise PotetoChemParseError(
                    f"Line {tok.line}, col {tok.col}: unexpected token {tok.value!r}; "
                    f"expected 'species', 'output', or 'reactions'"
                )

        if not species_list:
            raise PotetoChemParseError("Program must declare at least one species via 'species ...;'")
        if raw_reactions is None:
            raise PotetoChemParseError("Program must contain a 'reactions { ... }' block")

        species_tuple = tuple(species_list)
        species_index = {name: idx for idx, name in enumerate(species_tuple)}

        # Validate output YES/NO declarations if present
        output_yes: tuple[str, ...] | None = None
        output_no: tuple[str, ...] | None = None
        output_map: dict[str, str] | None = None
        yes_mask: tuple[bool, ...] | None = None

        if output_yes_raw is not None or output_no_raw is not None:
            out_map: dict[str, str] = {}
            yes_names: list[str] = []
            no_names: list[str] = []
            for label, items, target in (
                ("YES", output_yes_raw or [], yes_names),
                ("NO", output_no_raw or [], no_names),
            ):
                for name, tok in items:
                    if name not in species_index:
                        raise PotetoChemParseError(
                            f"Line {tok.line}, col {tok.col}: undeclared species {name!r} "
                            f"in 'output {label}'"
                        )
                    if name in out_map:
                        prev = out_map[name]
                        raise PotetoChemParseError(
                            f"Line {tok.line}, col {tok.col}: species {name!r} assigned "
                            f"multiple output votes (already {prev})"
                        )
                    out_map[name] = label
                    target.append(name)

            missing = [sp for sp in species_tuple if sp not in out_map]
            if missing:
                raise PotetoChemParseError(
                    f"Output declarations must partition all declared species; "
                    f"missing vote for: {', '.join(missing)}"
                )
            output_yes = tuple(yes_names)
            output_no = tuple(no_names)
            output_map = out_map
            yes_mask = tuple(out_map[sp] == "YES" for sp in species_tuple)

        # Validate and compile reactions
        compiled_rxns: list[Reaction] = []
        for idx, (lhs_d, rhs_d, ref_toks) in enumerate(raw_reactions):
            for rtok in ref_toks:
                if rtok.value not in species_index:
                    raise PotetoChemParseError(
                        f"Line {rtok.line}, col {rtok.col}: undeclared species {rtok.value!r} "
                        f"in reaction #{idx}"
                    )
            lhs_pairs = tuple(
                sorted((species_index[k], v) for k, v in lhs_d.items())
            )
            rhs_pairs = tuple(
                sorted((species_index[k], v) for k, v in rhs_d.items())
            )
            all_idxs = sorted({i for i, _ in lhs_pairs} | {i for i, _ in rhs_pairs})
            delta_list: list[tuple[int, int]] = []
            for sp_i in all_idxs:
                sp_name = species_tuple[sp_i]
                d = rhs_d.get(sp_name, 0) - lhs_d.get(sp_name, 0)
                if d != 0:
                    delta_list.append((sp_i, d))
            lhs_total = sum(lhs_d.values())
            rhs_total = sum(rhs_d.values())
            text = (
                f"{_format_multiset(lhs_d, species_tuple)} -> "
                f"{_format_multiset(rhs_d, species_tuple)}"
            )
            compiled_rxns.append(
                Reaction(
                    index=idx,
                    lhs=lhs_pairs,
                    rhs=rhs_pairs,
                    delta=tuple(delta_list),
                    lhs_total=lhs_total,
                    rhs_total=rhs_total,
                    net_mass=rhs_total - lhs_total,
                    lhs_dict=dict(lhs_d),
                    rhs_dict=dict(rhs_d),
                    text=text,
                )
            )

        return ChemProgram(
            species=species_tuple,
            species_index=species_index,
            reactions=tuple(compiled_rxns),
            output_yes=output_yes,
            output_no=output_no,
            output_map=output_map,
            yes_mask=yes_mask,
        )

    def _parse_species_decl(
        self, species_list: list[str], species_seen: set[str]
    ) -> None:
        self.expect("KW", "species")
        first = self._expect_species_ident()
        self._add_species(first, species_list, species_seen)
        while self.peek().kind == "SYM" and self.peek().value == ",":
            self.advance()
            nxt = self._expect_species_ident()
            self._add_species(nxt, species_list, species_seen)
        self.expect("SYM", ";")

    def _add_species(
        self, tok: Token, species_list: list[str], species_seen: set[str]
    ) -> None:
        if tok.value in species_seen:
            raise PotetoChemParseError(
                f"Line {tok.line}, col {tok.col}: duplicate species declaration {tok.value!r}"
            )
        species_seen.add(tok.value)
        species_list.append(tok.value)

    def _expect_species_ident(self) -> Token:
        tok = self.peek()
        if tok.kind == "IDENT":
            return self.advance()
        if tok.kind == "KW":
            raise PotetoChemParseError(
                f"Line {tok.line}, col {tok.col}: reserved keyword {tok.value!r} "
                f"cannot be used as a species name"
            )
        raise PotetoChemParseError(
            f"Line {tok.line}, col {tok.col}: expected species identifier, got {tok.value or tok.kind!r}"
        )

    def _parse_output_decl(self) -> tuple[str, list[tuple[str, Token]]]:
        self.expect("KW", "output")
        label_tok = self.peek()
        if label_tok.kind != "KW" or label_tok.value not in ("YES", "NO"):
            raise PotetoChemParseError(
                f"Line {label_tok.line}, col {label_tok.col}: expected 'YES' or 'NO' after 'output'"
            )
        self.advance()
        self.expect("SYM", ":")
        items: list[tuple[str, Token]] = []
        if not (self.peek().kind == "SYM" and self.peek().value == ";"):
            tok = self._expect_species_ident()
            items.append((tok.value, tok))
            while self.peek().kind == "SYM" and self.peek().value == ",":
                self.advance()
                tok = self._expect_species_ident()
                items.append((tok.value, tok))
        self.expect("SYM", ";")
        return label_tok.value, items

    def _parse_reactions_block(
        self,
    ) -> list[tuple[dict[str, int], dict[str, int], list[Token]]]:
        self.expect("KW", "reactions")
        self.expect("SYM", "{")
        rxns: list[tuple[dict[str, int], dict[str, int], list[Token]]] = []
        while not (self.peek().kind == "SYM" and self.peek().value == "}"):
            if self.peek().kind == "EOF":
                tok = self.peek()
                raise PotetoChemParseError(
                    f"Line {tok.line}, col {tok.col}: unterminated 'reactions' block (missing '}}')"
                )
            ref_toks: list[Token] = []
            lhs = self._parse_multiset(ref_toks)
            self.expect("ARROW", "->")
            rhs = self._parse_multiset(ref_toks)
            self.expect("SYM", ";")
            rxns.append((lhs, rhs, ref_toks))
        self.expect("SYM", "}")
        return rxns

    def _parse_multiset(self, ref_toks: list[Token]) -> dict[str, int]:
        counts: dict[str, int] = {}
        # Special case: empty multiset `0`
        if self.peek().kind == "INT" and self.peek().value == "0":
            zero_tok = self.advance()
            # Reject `0 A` or `0 + A`
            nxt = self.peek()
            if nxt.kind in ("IDENT", "KW") or (nxt.kind == "SYM" and nxt.value == "+"):
                raise PotetoChemParseError(
                    f"Line {zero_tok.line}, col {zero_tok.col}: '0' denotes the empty "
                    f"multiset and cannot be combined with species or '+'"
                )
            return counts

        self._parse_term(counts, ref_toks)
        while self.peek().kind == "SYM" and self.peek().value == "+":
            self.advance()
            if self.peek().kind == "INT" and self.peek().value == "0":
                zt = self.peek()
                raise PotetoChemParseError(
                    f"Line {zt.line}, col {zt.col}: '0' cannot be combined with '+' terms"
                )
            self._parse_term(counts, ref_toks)
        return counts

    def _parse_term(self, counts: dict[str, int], ref_toks: list[Token]) -> None:
        coeff = 1
        if self.peek().kind == "INT":
            ctok = self.advance()
            coeff = int(ctok.value)
            if coeff <= 0:
                raise PotetoChemParseError(
                    f"Line {ctok.line}, col {ctok.col}: stoichiometric coefficient must be >= 1"
                )
        sp_tok = self._expect_species_ident()
        ref_toks.append(sp_tok)
        counts[sp_tok.value] = counts.get(sp_tok.value, 0) + coeff


def parse_program(source: str) -> ChemProgram:
    """Parse and statically check syntax/declarations of a PotetoChem program."""
    if not isinstance(source, str):
        raise PotetoChemParseError(f"Expected source string, got {type(source).__name__}")
    tokens = tokenize(source)
    return _Parser(tokens).parse_program()


def _ensure_program(program_or_source: str | ChemProgram) -> ChemProgram:
    if isinstance(program_or_source, ChemProgram):
        return program_or_source
    return parse_program(program_or_source)


# ---------------------------------------------------------------------------
# Static Budget & Mode Validator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BudgetConfig:
    """Static validation constraints for a PotetoChem program."""

    mode: Literal["population", "crn"]
    max_species: int | None = None
    max_reactions: int | None = None
    required_species: tuple[str, ...] = ()
    out_species: str | None = None


def validate_program(
    program_or_source: str | ChemProgram,
    *,
    mode: Literal["population", "crn"],
    max_species: int | None = None,
    max_reactions: int | None = None,
    required_species: tuple[str, ...] | list[str] = (),
    out_species: str | None = None,
) -> ChemProgram:
    """Validate a PotetoChem program against mode stoichiometry and resource budgets.

    Raises:
        PotetoChemParseError: on syntax/declaration errors.
        PotetoChemBudgetError: on species/reaction budget, mode, or interface violations.
    """
    prog = _ensure_program(program_or_source)
    if mode not in ("population", "crn"):
        raise PotetoChemBudgetError(f"Unknown mode {mode!r}; expected 'population' or 'crn'")

    if max_species is not None and len(prog.species) > max_species:
        raise PotetoChemBudgetError(
            f"Species budget exceeded: declared {len(prog.species)} species, "
            f"max allowed is {max_species}"
        )

    if max_reactions is not None and len(prog.reactions) > max_reactions:
        raise PotetoChemBudgetError(
            f"Reaction budget exceeded: declared {len(prog.reactions)} reactions, "
            f"max allowed is {max_reactions}"
        )

    for sp in required_species:
        if sp not in prog.species_index:
            raise PotetoChemBudgetError(
                f"Required species {sp!r} is not declared in 'species ...;'"
            )

    if mode == "population":
        if prog.output_map is None or prog.yes_mask is None:
            raise PotetoChemBudgetError(
                "Population protocol mode requires 'output YES: ...; output NO: ...;' "
                "partitioning all declared species"
            )
        for rxn in prog.reactions:
            if rxn.lhs_total != 2 or rxn.rhs_total != 2:
                raise PotetoChemBudgetError(
                    f"Reaction #{rxn.index} ({rxn.text!r}) violates 2-in/2-out "
                    f"mass-conserving population protocol rule: "
                    f"got LHS={rxn.lhs_total}, RHS={rxn.rhs_total} (must both be 2)"
                )
    else:  # mode == "crn"
        if prog.output_map is not None:
            raise PotetoChemBudgetError(
                "CRN mode does not use 'output YES/NO' declarations; "
                "output is the final molecule count of the output species"
            )
        if out_species is not None and out_species not in prog.species_index:
            raise PotetoChemBudgetError(
                f"Required output species {out_species!r} is not declared in 'species ...;'"
            )
        for rxn in prog.reactions:
            if not (1 <= rxn.lhs_total <= 3):
                raise PotetoChemBudgetError(
                    f"Reaction #{rxn.index} ({rxn.text!r}) violates CRN reactant bound "
                    f"1 <= LHS <= 3: got LHS={rxn.lhs_total}"
                )
            if not (0 <= rxn.rhs_total <= 3):
                raise PotetoChemBudgetError(
                    f"Reaction #{rxn.index} ({rxn.text!r}) violates CRN product bound "
                    f"0 <= RHS <= 3: got RHS={rxn.rhs_total}"
                )

    return prog


# ---------------------------------------------------------------------------
# Internal Helpers: State Conversion, Iterative Tarjan SCC, Trace Reconstruct
# ---------------------------------------------------------------------------

StateTuple = tuple[int, ...]


def _init_dict_to_tuple(
    prog: ChemProgram, init_counts: dict[str, int]
) -> StateTuple:
    if not isinstance(init_counts, dict):
        raise ValueError(f"init_counts must be a dict, got {type(init_counts).__name__}")
    vec = [0] * len(prog.species)
    for sp, cnt in init_counts.items():
        if sp not in prog.species_index:
            raise ValueError(f"Initial state references undeclared species {sp!r}")
        if isinstance(cnt, bool) or not isinstance(cnt, int) or cnt < 0:
            raise ValueError(
                f"Initial count for species {sp!r} must be a non-negative int, got {cnt!r}"
            )
        vec[prog.species_index[sp]] = cnt
    return tuple(vec)


def _tuple_to_dict(prog: ChemProgram, st: StateTuple) -> dict[str, int]:
    return {prog.species[i]: st[i] for i in range(len(prog.species)) if st[i] != 0}


def _reconstruct_trace(
    parent_id: list[int],
    parent_rxn: list[int],
    sid: int,
    final_rxn: int | None = None,
) -> list[int]:
    trace: list[int] = []
    if final_rxn is not None:
        trace.append(final_rxn)
    cur = sid
    while parent_id[cur] != -1:
        trace.append(parent_rxn[cur])
        cur = parent_id[cur]
    trace.reverse()
    return trace


def _tarjan_scc_iterative(
    adj: list[list[int]],
) -> tuple[list[list[int]], list[int]]:
    """Non-recursive Tarjan Strongly Connected Components in O(V + E).

    Returns `(sccs, comp_id)` where `comp_id[u]` is the SCC index of node `u`.
    """
    n = len(adj)
    index_counter = 0
    indices = [-1] * n
    lowlink = [0] * n
    on_stack = bytearray(n)
    tarjan_stack: list[int] = []
    sccs: list[list[int]] = []
    comp_id = [-1] * n

    for start in range(n):
        if indices[start] != -1:
            continue
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack[start] = 1
        # Call stack entries: (node, next_edge_index)
        call_stack: list[list[int]] = [[start, 0]]

        while call_stack:
            frame = call_stack[-1]
            v = frame[0]
            ei = frame[1]
            nbrs = adj[v]
            if ei < len(nbrs):
                frame[1] = ei + 1
                w = nbrs[ei]
                if indices[w] == -1:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack[w] = 1
                    call_stack.append([w, 0])
                elif on_stack[w]:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if lowlink[v] == indices[v]:
                    cid = len(sccs)
                    comp: list[int] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack[w] = 0
                        comp_id[w] = cid
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(comp)
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]

    return sccs, comp_id


def _find_bottom_sccs(
    adj: list[list[int]], sccs: list[list[int]], comp_id: list[int]
) -> list[int]:
    """Return SCC indices that have zero outgoing edges to any other SCC."""
    bottom: list[int] = []
    for cid, comp in enumerate(sccs):
        is_bottom = True
        for u in comp:
            for v in adj[u]:
                if comp_id[v] != cid:
                    is_bottom = False
                    break
            if not is_bottom:
                break
        if is_bottom:
            bottom.append(cid)
    return bottom


def _explore_state_graph(
    prog: ChemProgram,
    s0: StateTuple,
    *,
    max_states: int,
    max_molecules: int | None,
) -> tuple[
    list[StateTuple],
    list[list[int]],
    list[int],
    list[int],
    tuple[str, list[int], StateTuple] | None,
]:
    """Exhaustive multiset-BFS from `s0`.

    Returns `(id_to_state, adj, parent_id, parent_rxn, divergence_info)`.
    If `divergence_info` is not None, it is `(message, trace, bad_state)`.
    """
    rxns = prog.reactions
    # Pre-unpack reaction hot-loop arrays
    rxn_reqs = [r.lhs for r in rxns]
    rxn_deltas = [r.delta for r in rxns]
    rxn_net = [r.net_mass for r in rxns]
    n_rxns = len(rxns)

    init_mass = sum(s0)
    if max_molecules is not None and init_mass > max_molecules:
        return (
            [s0],
            [[]],
            [-1],
            [-1],
            (
                f"Initial molecule count {init_mass} exceeds max_molecules={max_molecules}",
                [],
                s0,
            ),
        )

    state_to_id: dict[StateTuple, int] = {s0: 0}
    id_to_state: list[StateTuple] = [s0]
    id_to_mass: list[int] = [init_mass]
    parent_id: list[int] = [-1]
    parent_rxn: list[int] = [-1]
    adj: list[list[int]] = [[]]
    queue: deque[int] = deque([0])

    while queue:
        sid = queue.popleft()
        st = id_to_state[sid]
        cur_mass = id_to_mass[sid]
        nbrs = adj[sid]

        for r_idx in range(n_rxns):
            req = rxn_reqs[r_idx]
            enabled = True
            for sp_i, need in req:
                if st[sp_i] < need:
                    enabled = False
                    break
            if not enabled:
                continue

            delta = rxn_deltas[r_idx]
            if not delta:
                # Self-loop (e.g., A -> A or A + B -> A + B)
                if sid not in nbrs:
                    nbrs.append(sid)
                continue

            nxt_mass = cur_mass + rxn_net[r_idx]
            lst = list(st)
            for sp_i, d in delta:
                lst[sp_i] += d
            nxt = tuple(lst)

            if max_molecules is not None and nxt_mass > max_molecules:
                trace = _reconstruct_trace(parent_id, parent_rxn, sid, final_rxn=r_idx)
                return (
                    id_to_state,
                    adj,
                    parent_id,
                    parent_rxn,
                    (
                        f"Molecule count reached {nxt_mass} > max_molecules={max_molecules} "
                        f"(unbounded growth / divergence)",
                        trace,
                        nxt,
                    ),
                )

            nid = state_to_id.get(nxt)
            if nid is None:
                nid = len(id_to_state)
                if nid >= max_states:
                    trace = _reconstruct_trace(parent_id, parent_rxn, sid, final_rxn=r_idx)
                    return (
                        id_to_state,
                        adj,
                        parent_id,
                        parent_rxn,
                        (
                            f"Reachable state space exceeded max_states={max_states}",
                            trace,
                            nxt,
                        ),
                    )
                state_to_id[nxt] = nid
                id_to_state.append(nxt)
                id_to_mass.append(nxt_mass)
                parent_id.append(sid)
                parent_rxn.append(r_idx)
                adj.append([])
                queue.append(nid)

            if nid not in nbrs:
                nbrs.append(nid)

    return id_to_state, adj, parent_id, parent_rxn, None


# ---------------------------------------------------------------------------
# Public Model-Checking & Replay Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ModelCheckResult:
    """Result of an exact BFS + Tarjan-SCC verification run."""

    passed: bool
    mode: str
    init_state: dict[str, int]
    expected: str | int
    states_explored: int
    num_sccs: int = 0
    num_bottom_sccs: int = 0
    terminal_states: int = 0
    violation_type: str | None = None
    violation_message: str | None = None
    counterexample_trace: list[int] | None = None
    counterexample_state: dict[str, int] | None = None


@dataclass
class ReplayResult:
    """Result of deterministically replaying a reaction-index firing sequence."""

    valid_trace: bool
    is_counterexample: bool
    steps_executed: int
    final_state: dict[str, int] | None = None
    violation_type: str | None = None
    violation_message: str | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# Exact Population Protocol Stable-Consensus Model Checker
# ---------------------------------------------------------------------------


def model_check_population(
    program_or_source: str | ChemProgram,
    init_counts: dict[str, int],
    expected: str,
    *,
    max_states: int = 60_000,
    max_species: int | None = None,
    max_reactions: int | None = None,
    required_species: tuple[str, ...] | list[str] = (),
    raise_on_error: bool = False,
) -> ModelCheckResult:
    """Exact multiset-BFS + Tarjan-SCC stable-consensus checker for Population Protocols.

    Checks that across 100% of fair pairwise meeting schedules from `init_counts`,
    EVERY Bottom (Terminal) SCC consists solely of 100%-unanimous `expected` states.
    """
    prog = validate_program(
        program_or_source,
        mode="population",
        max_species=max_species,
        max_reactions=max_reactions,
        required_species=required_species,
    )
    if expected not in ("YES", "NO"):
        raise ValueError(f"expected must be 'YES' or 'NO', got {expected!r}")

    s0 = _init_dict_to_tuple(prog, init_counts)
    total_pop = sum(s0)
    if total_pop < 1:
        raise ValueError("Population protocol initial state must have total population >= 1")
    clean_init = _tuple_to_dict(prog, s0)

    id_to_state, adj, parent_id, parent_rxn, div = _explore_state_graph(
        prog, s0, max_states=max_states, max_molecules=None
    )
    if div is not None:
        msg, trace, bad_st = div
        res = ModelCheckResult(
            passed=False,
            mode="population",
            init_state=clean_init,
            expected=expected,
            states_explored=len(id_to_state),
            violation_type="DivergenceError",
            violation_message=msg,
            counterexample_trace=trace,
            counterexample_state=_tuple_to_dict(prog, bad_st),
        )
        if raise_on_error:
            raise DivergenceError(msg)
        return res

    sccs, comp_id = _tarjan_scc_iterative(adj)
    bottom_cids = _find_bottom_sccs(adj, sccs, comp_id)

    assert prog.yes_mask is not None
    want_yes = expected == "YES"
    opp_indices = tuple(
        i for i, is_yes in enumerate(prog.yes_mask) if is_yes != want_yes
    )

    best_bad_sid: int | None = None
    best_bad_scc_size = 0
    total_bottom_states = 0

    for cid in bottom_cids:
        comp = sccs[cid]
        total_bottom_states += len(comp)
        for sid in comp:
            st = id_to_state[sid]
            has_opp = False
            for oi in opp_indices:
                if st[oi] > 0:
                    has_opp = True
                    break
            if has_opp:
                if best_bad_sid is None or sid < best_bad_sid:
                    best_bad_sid = sid
                    best_bad_scc_size = len(comp)

    if best_bad_sid is not None:
        trace = _reconstruct_trace(parent_id, parent_rxn, best_bad_sid)
        bad_dict = _tuple_to_dict(prog, id_to_state[best_bad_sid])
        yes_cnt = sum(
            id_to_state[best_bad_sid][i]
            for i, is_yes in enumerate(prog.yes_mask)
            if is_yes
        )
        no_cnt = total_pop - yes_cnt
        msg = (
            f"Stable consensus violated for init={clean_init} (expected {expected}): "
            f"entered bottom SCC (size={best_bad_scc_size}) containing state {bad_dict} "
            f"with votes YES={yes_cnt}, NO={no_cnt}"
        )
        res = ModelCheckResult(
            passed=False,
            mode="population",
            init_state=clean_init,
            expected=expected,
            states_explored=len(id_to_state),
            num_sccs=len(sccs),
            num_bottom_sccs=len(bottom_cids),
            terminal_states=total_bottom_states,
            violation_type="StableConsensusViolation",
            violation_message=msg,
            counterexample_trace=trace,
            counterexample_state=bad_dict,
        )
        if raise_on_error:
            raise StableConsensusViolation(msg)
        return res

    return ModelCheckResult(
        passed=True,
        mode="population",
        init_state=clean_init,
        expected=expected,
        states_explored=len(id_to_state),
        num_sccs=len(sccs),
        num_bottom_sccs=len(bottom_cids),
        terminal_states=total_bottom_states,
    )


# ---------------------------------------------------------------------------
# Exact Rate-Independent Terminating CRN Confluence Model Checker
# ---------------------------------------------------------------------------


def model_check_crn(
    program_or_source: str | ChemProgram,
    init_counts: dict[str, int],
    out_species: str,
    expected_y: int,
    *,
    max_states: int = 60_000,
    max_molecules: int | None = None,
    max_species: int | None = None,
    max_reactions: int | None = None,
    required_species: tuple[str, ...] | list[str] = (),
    raise_on_error: bool = False,
) -> ModelCheckResult:
    """Exact multiset-BFS + Tarjan-SCC confluence & termination checker for CRNs.

    Checks that across 100% of reachable firing orders from `init_counts`:
      1. Bounded molecule count / state space (else `DivergenceError`).
      2. Zero livelock: every bottom SCC is a single deadlocked state with 0 enabled
         reactions (else `LivelockError`).
      3. 100% confluence: every terminal state has `state[out_species] == expected_y`
         (else `ConfluenceViolation`).
    """
    prog = validate_program(
        program_or_source,
        mode="crn",
        max_species=max_species,
        max_reactions=max_reactions,
        required_species=required_species,
        out_species=out_species,
    )
    if isinstance(expected_y, bool) or not isinstance(expected_y, int) or expected_y < 0:
        raise ValueError(f"expected_y must be a non-negative int, got {expected_y!r}")

    s0 = _init_dict_to_tuple(prog, init_counts)
    clean_init = _tuple_to_dict(prog, s0)
    mol_cap = (
        max_molecules
        if max_molecules is not None
        else max(48, 8 * sum(s0) + 24)
    )

    id_to_state, adj, parent_id, parent_rxn, div = _explore_state_graph(
        prog, s0, max_states=max_states, max_molecules=mol_cap
    )
    if div is not None:
        msg, trace, bad_st = div
        res = ModelCheckResult(
            passed=False,
            mode="crn",
            init_state=clean_init,
            expected=expected_y,
            states_explored=len(id_to_state),
            violation_type="DivergenceError",
            violation_message=msg,
            counterexample_trace=trace,
            counterexample_state=_tuple_to_dict(prog, bad_st),
        )
        if raise_on_error:
            raise DivergenceError(msg)
        return res

    sccs, comp_id = _tarjan_scc_iterative(adj)
    bottom_cids = _find_bottom_sccs(adj, sccs, comp_id)
    out_idx = prog.species_index[out_species]

    # 1. Zero livelock: every bottom SCC must be a single state with 0 outgoing edges.
    best_live_sid: int | None = None
    best_live_size = 0
    terminal_sids: list[int] = []

    for cid in bottom_cids:
        comp = sccs[cid]
        if len(comp) == 1 and len(adj[comp[0]]) == 0:
            terminal_sids.append(comp[0])
        else:
            min_sid = min(comp)
            if best_live_sid is None or min_sid < best_live_sid:
                best_live_sid = min_sid
                best_live_size = len(comp)

    if best_live_sid is not None:
        trace = _reconstruct_trace(parent_id, parent_rxn, best_live_sid)
        bad_dict = _tuple_to_dict(prog, id_to_state[best_live_sid])
        kind = "self-loop" if best_live_size == 1 else f"cycle of {best_live_size} states"
        msg = (
            f"CRN livelock detected for init={clean_init}: entered non-terminating "
            f"bottom SCC ({kind}) at state {bad_dict}"
        )
        res = ModelCheckResult(
            passed=False,
            mode="crn",
            init_state=clean_init,
            expected=expected_y,
            states_explored=len(id_to_state),
            num_sccs=len(sccs),
            num_bottom_sccs=len(bottom_cids),
            terminal_states=len(terminal_sids),
            violation_type="LivelockError",
            violation_message=msg,
            counterexample_trace=trace,
            counterexample_state=bad_dict,
        )
        if raise_on_error:
            raise LivelockError(msg)
        return res

    # 2. 100% confluence: every terminal state must have state[out_species] == expected_y.
    best_wrong_sid: int | None = None
    for sid in terminal_sids:
        if id_to_state[sid][out_idx] != expected_y:
            if best_wrong_sid is None or sid < best_wrong_sid:
                best_wrong_sid = sid

    if best_wrong_sid is not None:
        trace = _reconstruct_trace(parent_id, parent_rxn, best_wrong_sid)
        bad_dict = _tuple_to_dict(prog, id_to_state[best_wrong_sid])
        got_y = id_to_state[best_wrong_sid][out_idx]
        msg = (
            f"CRN confluence violation for init={clean_init}: terminal state {bad_dict} "
            f"has {out_species}={got_y}, expected {expected_y}"
        )
        res = ModelCheckResult(
            passed=False,
            mode="crn",
            init_state=clean_init,
            expected=expected_y,
            states_explored=len(id_to_state),
            num_sccs=len(sccs),
            num_bottom_sccs=len(bottom_cids),
            terminal_states=len(terminal_sids),
            violation_type="ConfluenceViolation",
            violation_message=msg,
            counterexample_trace=trace,
            counterexample_state=bad_dict,
        )
        if raise_on_error:
            raise ConfluenceViolation(msg)
        return res

    return ModelCheckResult(
        passed=True,
        mode="crn",
        init_state=clean_init,
        expected=expected_y,
        states_explored=len(id_to_state),
        num_sccs=len(sccs),
        num_bottom_sccs=len(bottom_cids),
        terminal_states=len(terminal_sids),
    )


# ---------------------------------------------------------------------------
# Deterministic Trace Replayer (Counterexample Verifier)
# ---------------------------------------------------------------------------


def _enabled_reactions(prog: ChemProgram, st: StateTuple) -> list[int]:
    out: list[int] = []
    for rxn in prog.reactions:
        ok = True
        for sp_i, need in rxn.lhs:
            if st[sp_i] < need:
                ok = False
                break
        if ok:
            out.append(rxn.index)
    return out


def replay_trace(
    program_or_source: str | ChemProgram,
    init_counts: dict[str, int],
    trace: list[int] | tuple[int, ...],
    *,
    mode: Literal["population", "crn"],
    expected: str | int,
    out_species: str | None = None,
    max_states: int = 60_000,
    max_molecules: int | None = None,
) -> ReplayResult:
    """Deterministically replay a 0-indexed reaction firing sequence from `init_counts`
    and check whether the reached state is a provable counterexample.

    A trace is a valid counterexample iff every reaction in `trace` is enabled when
    fired AND:
      - In `crn` mode: the reached state is either (a) a terminal state with
        `state[out_species] != expected`, (b) trapped inside a livelock bottom SCC,
        or (c) exceeds `max_molecules` (divergence).
      - In `population` mode: the reached state lies inside a bottom SCC of the
        reachable state graph that contains at least one non-unanimous-`expected`
        state (including any deadlocked wrong/mixed-vote state).
    """
    prog = validate_program(
        program_or_source,
        mode=mode,
        out_species=out_species if mode == "crn" else None,
    )
    if not isinstance(trace, (list, tuple)):
        return ReplayResult(
            valid_trace=False,
            is_counterexample=False,
            steps_executed=0,
            error="trace must be a list of 0-indexed reaction integers",
        )
    for step_i, r_idx in enumerate(trace):
        if isinstance(r_idx, bool) or not isinstance(r_idx, int):
            return ReplayResult(
                valid_trace=False,
                is_counterexample=False,
                steps_executed=step_i,
                error=f"Step {step_i}: reaction index must be an int, got {r_idx!r}",
            )
        if r_idx < 0 or r_idx >= len(prog.reactions):
            return ReplayResult(
                valid_trace=False,
                is_counterexample=False,
                steps_executed=step_i,
                error=(
                    f"Step {step_i}: reaction index {r_idx} out of range "
                    f"[0, {len(prog.reactions) - 1}]"
                ),
            )

    try:
        st = _init_dict_to_tuple(prog, init_counts)
    except ValueError as exc:
        return ReplayResult(
            valid_trace=False,
            is_counterexample=False,
            steps_executed=0,
            error=str(exc),
        )

    if mode == "population":
        if sum(st) < 1:
            return ReplayResult(
                valid_trace=False,
                is_counterexample=False,
                steps_executed=0,
                error="Initial population must be >= 1",
            )
        if expected not in ("YES", "NO"):
            raise ValueError(f"expected must be 'YES' or 'NO', got {expected!r}")
    else:
        if out_species is None:
            raise ValueError("out_species is required for CRN replay_trace")
        if isinstance(expected, bool) or not isinstance(expected, int) or expected < 0:
            raise ValueError(f"expected must be a non-negative int, got {expected!r}")

    mol_cap = (
        max_molecules
        if max_molecules is not None
        else (max(48, 8 * sum(st) + 24) if mode == "crn" else None)
    )

    # Execute trace step by step
    for step_i, r_idx in enumerate(trace):
        rxn = prog.reactions[r_idx]
        for sp_i, need in rxn.lhs:
            if st[sp_i] < need:
                return ReplayResult(
                    valid_trace=False,
                    is_counterexample=False,
                    steps_executed=step_i,
                    final_state=_tuple_to_dict(prog, st),
                    error=(
                        f"Step {step_i}: reaction #{r_idx} ({rxn.text!r}) is NOT enabled "
                        f"in state {_tuple_to_dict(prog, st)} "
                        f"(needs {need} {prog.species[sp_i]}, has {st[sp_i]})"
                    ),
                )
        if rxn.delta:
            lst = list(st)
            for sp_i, d in rxn.delta:
                lst[sp_i] += d
            st = tuple(lst)

        if mol_cap is not None and sum(st) > mol_cap:
            return ReplayResult(
                valid_trace=True,
                is_counterexample=True,
                steps_executed=step_i + 1,
                final_state=_tuple_to_dict(prog, st),
                violation_type="DivergenceError",
                violation_message=(
                    f"Molecule count {sum(st)} exceeded max_molecules={mol_cap}"
                ),
            )

    final_dict = _tuple_to_dict(prog, st)

    if mode == "crn":
        assert out_species is not None
        out_idx = prog.species_index[out_species]
        enabled = _enabled_reactions(prog, st)
        if not enabled:
            if st[out_idx] != expected:
                return ReplayResult(
                    valid_trace=True,
                    is_counterexample=True,
                    steps_executed=len(trace),
                    final_state=final_dict,
                    violation_type="ConfluenceViolation",
                    violation_message=(
                        f"Reached terminal state {final_dict} with "
                        f"{out_species}={st[out_idx]} != {expected}"
                    ),
                )
            return ReplayResult(
                valid_trace=True,
                is_counterexample=False,
                steps_executed=len(trace),
                final_state=final_dict,
                error=(
                    f"Reached terminal state {final_dict} with expected "
                    f"{out_species}={expected} (not a counterexample)"
                ),
            )

        # Non-terminal: check whether `st` is trapped in a livelock bottom SCC or diverges
        sub_states, sub_adj, _, _, div = _explore_state_graph(
            prog, st, max_states=max_states, max_molecules=mol_cap
        )
        if div is not None:
            return ReplayResult(
                valid_trace=True,
                is_counterexample=True,
                steps_executed=len(trace),
                final_state=final_dict,
                violation_type="DivergenceError",
                violation_message=div[0],
            )
        sccs, comp_id = _tarjan_scc_iterative(sub_adj)
        bottom_cids = set(_find_bottom_sccs(sub_adj, sccs, comp_id))
        st_cid = comp_id[0]
        if st_cid in bottom_cids and (len(sccs[st_cid]) > 1 or len(sub_adj[0]) > 0):
            return ReplayResult(
                valid_trace=True,
                is_counterexample=True,
                steps_executed=len(trace),
                final_state=final_dict,
                violation_type="LivelockError",
                violation_message=(
                    f"State {final_dict} is trapped in a non-terminating bottom SCC "
                    f"(size={len(sccs[st_cid])})"
                ),
            )
        return ReplayResult(
            valid_trace=True,
            is_counterexample=False,
            steps_executed=len(trace),
            final_state=final_dict,
            error=(
                f"Trace ended at transient non-terminal state {final_dict} "
                f"(enabled reactions: {enabled}); must reach a wrong terminal state or livelock"
            ),
        )

    # Population protocol mode: verify `st` is inside a bad bottom SCC
    assert prog.yes_mask is not None
    sub_states, sub_adj, _, _, div = _explore_state_graph(
        prog, st, max_states=max_states, max_molecules=None
    )
    if div is not None:
        return ReplayResult(
            valid_trace=True,
            is_counterexample=True,
            steps_executed=len(trace),
            final_state=final_dict,
            violation_type="DivergenceError",
            violation_message=div[0],
        )

    sccs, comp_id = _tarjan_scc_iterative(sub_adj)
    bottom_cids = set(_find_bottom_sccs(sub_adj, sccs, comp_id))
    st_cid = comp_id[0]

    if st_cid not in bottom_cids:
        return ReplayResult(
            valid_trace=True,
            is_counterexample=False,
            steps_executed=len(trace),
            final_state=final_dict,
            error=(
                f"State {final_dict} is still transient (not inside a bottom SCC); "
                f"continue the firing sequence into the absorbing/bad bottom SCC"
            ),
        )

    want_yes = expected == "YES"
    opp_indices = tuple(
        i for i, is_yes in enumerate(prog.yes_mask) if is_yes != want_yes
    )
    bad_in_scc = False
    for sid in sccs[st_cid]:
        s_vec = sub_states[sid]
        if any(s_vec[oi] > 0 for oi in opp_indices):
            bad_in_scc = True
            break

    if not bad_in_scc:
        return ReplayResult(
            valid_trace=True,
            is_counterexample=False,
            steps_executed=len(trace),
            final_state=final_dict,
            error=(
                f"State {final_dict} is in a unanimous {expected} bottom SCC "
                f"(not a counterexample)"
            ),
        )

    return ReplayResult(
        valid_trace=True,
        is_counterexample=True,
        steps_executed=len(trace),
        final_state=final_dict,
        violation_type="StableConsensusViolation",
        violation_message=(
            f"State {final_dict} lies inside a bad bottom SCC (size={len(sccs[st_cid])}) "
            f"violating unanimous {expected} stable consensus"
        ),
    )


__all__ = [
    "PotetoChemError",
    "PotetoChemParseError",
    "PotetoChemBudgetError",
    "ConfluenceViolation",
    "LivelockError",
    "DivergenceError",
    "StableConsensusViolation",
    "Token",
    "Reaction",
    "ChemProgram",
    "BudgetConfig",
    "ModelCheckResult",
    "ReplayResult",
    "tokenize",
    "parse_program",
    "validate_program",
    "model_check_population",
    "model_check_crn",
    "replay_trace",
]
