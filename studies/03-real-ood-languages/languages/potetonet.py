"""Study 03 Real Language #5 (`PotetoNet`): Lafont Interaction Nets / Optimal Graph Reduction.

Implements the mathematical and runtime core of Yves Lafont's Interaction Nets (1990)
and John Lamping's Optimal Reduction / HigherOrderCO's HVM & Bend:
  - Agents with 1 implicit principal port (port 0) and k >= 0 ordered auxiliary ports (1..k).
  - Unoriented linear wire connections (`term1 ~ term2;`) with zero ambient variables.
  - Strict linearity validation (LHS interface wires occur ONCE in RHS; fresh RHS wires
    occur TWICE in RHS; zero self-loops `w ~ w`).
  - Strong Confluence static enforcement (at most ONE rule per unordered agent pair `{A, B}`,
    uniform agent arities, and port-swap symmetry for self-interaction rules `A >< A`).
  - Exact degree-2 stub-contraction graph reducer (correctly handling aux-to-aux active-pair
    connections and detecting runtime vicious circles / free wire loops) supporting FIFO,
    LIFO, and randomized active-pair scheduling to verify Strong Confluence invariance.
  - Strict zero-garbage normal form verification (zero unhandled active pairs, zero
    unreachable nodes, zero free wire loops, canonical data decoding).
  - Built-in encoders/decoders for Peano `Nat` (`Z/0, S/1`), `ListNat` (`Nil/0, Cons/2`),
    canonical little-endian `Bin` (`BE/0, B0/1, B1/1`, rejecting trailing `B0(BE)`), and
    `Tree` (`Leaf/0, Node/3`).
"""

from __future__ import annotations

import copy
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence


# ---------------------------------------------------------------------------
# Error Taxonomy
# ---------------------------------------------------------------------------


class PotetoNetError(Exception):
    """Base class for all PotetoNet errors."""


class PotetoNetParseError(PotetoNetError):
    """Lexical or syntactic error in PotetoNet source."""


class PotetoNetStaticError(PotetoNetError):
    """Base class for static validation errors."""


class PotetoNetLinearityError(PotetoNetStaticError):
    """Violation of strict wire linearity (missing/duplicated/singleton/triple wire or self-loop)."""


class PotetoNetRuleError(PotetoNetStaticError):
    """Violation of Interaction Net rule invariants (arity mismatch, duplicate pair, asymmetric A >< A)."""


class PotetoNetRuntimeError(PotetoNetError):
    """Base class for graph-reduction and normal-form errors."""


class PotetoNetMissingRuleError(PotetoNetRuntimeError):
    """An active pair (A, B) has no matching interaction rule."""


class PotetoNetStepLimitError(PotetoNetRuntimeError):
    """Graph reduction exceeded the allowed interaction step budget."""


class PotetoNetGarbageError(PotetoNetRuntimeError):
    """Normal form contains disconnected unreachable nodes or free wire loops (vicious circles)."""


class PotetoNetDecodeError(PotetoNetRuntimeError):
    """Normal form reachable from the root port is not a valid canonical value of the target type."""


# ---------------------------------------------------------------------------
# Lexer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int
    col: int


def tokenize(source: str) -> list[Token]:
    """Tokenize PotetoNet source code (supporting `//` and `/* ... */` comments)."""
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

        # Line comment //
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            i += 2
            col += 2
            while i < n and source[i] != "\n":
                i += 1
                col += 1
            continue

        # Block comment /* ... */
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
                raise PotetoNetParseError(
                    f"Unterminated block comment starting at line {start_line}, col {start_col}"
                )
            continue

        # Two-character operators
        if ch == ">" and i + 1 < n and source[i + 1] == "<":
            tokens.append(Token("ACTIVE", "><", line, col))
            i += 2
            col += 2
            continue
        if ch == "=" and i + 1 < n and source[i + 1] == ">":
            tokens.append(Token("ARROW", "=>", line, col))
            i += 2
            col += 2
            continue

        # Single-character punctuation
        single = {
            "(": "LPAREN",
            ")": "RPAREN",
            "{": "LBRACE",
            "}": "RBRACE",
            ",": "COMMA",
            ";": "SEMI",
            "~": "TILDE",
            "/": "SLASH",
        }
        if ch in single:
            tokens.append(Token(single[ch], ch, line, col))
            i += 1
            col += 1
            continue

        # Integer literal (used for agent arity declarations)
        if ch.isdigit():
            start_col = col
            start = i
            while i < n and source[i].isdigit():
                i += 1
                col += 1
            tokens.append(Token("INT", source[start:i], line, start_col))
            continue

        # Identifiers: UpperCase -> AGENT, lowercase/_ -> WIRE
        if ch.isalpha() or ch == "_":
            start_col = col
            start = i
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
                col += 1
            word = source[start:i]
            kind = "AGENT" if word[0].isupper() else "WIRE"
            tokens.append(Token(kind, word, line, start_col))
            continue

        raise PotetoNetParseError(
            f"Unexpected character {ch!r} at line {line}, col {col}"
        )

    tokens.append(Token("EOF", "", line, col))
    return tokens


# ---------------------------------------------------------------------------
# AST Data Structures
# ---------------------------------------------------------------------------


class Term:
    """Base AST node for a wire endpoint term."""


@dataclass(frozen=True)
class VarTerm(Term):
    name: str
    line: int = 0
    col: int = 0


@dataclass(frozen=True)
class AgentTerm(Term):
    name: str
    args: tuple[Term, ...]
    line: int = 0
    col: int = 0


@dataclass(frozen=True)
class WireStmt:
    left: Term
    right: Term
    line: int = 0
    col: int = 0


@dataclass(frozen=True)
class AgentDecl:
    name: str
    arity: int
    line: int = 0
    col: int = 0


@dataclass(frozen=True)
class RuleDef:
    left_agent: str
    left_vars: tuple[str, ...]
    right_agent: str
    right_vars: tuple[str, ...]
    body: tuple[WireStmt, ...]
    line: int = 0
    col: int = 0


@dataclass(frozen=True)
class NetDef:
    name: str
    params: tuple[str, ...]
    body: tuple[WireStmt, ...]
    line: int = 0
    col: int = 0


@dataclass(frozen=True)
class Program:
    agent_decls: dict[str, int]
    arities: dict[str, int]
    rules: dict[tuple[str, str], RuleDef]  # keyed by canonical (min(A,B), max(A,B))
    rule_list: tuple[RuleDef, ...]
    nets: dict[str, NetDef]


# ---------------------------------------------------------------------------
# Parser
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
        if tok.kind != "EOF":
            self.pos += 1
        return tok

    def expect(self, kind: str, value: str | None = None) -> Token:
        tok = self.peek()
        if tok.kind != kind or (value is not None and tok.value != value):
            expected = f"{kind}({value!r})" if value is not None else kind
            raise PotetoNetParseError(
                f"Expected {expected}, got {tok.kind}({tok.value!r}) at line {tok.line}, col {tok.col}"
            )
        return self.advance()

    def parse_program_raw(self) -> tuple[list[AgentDecl], list[RuleDef], list[NetDef]]:
        agent_decls: list[AgentDecl] = []
        rules: list[RuleDef] = []
        nets: list[NetDef] = []

        while self.peek().kind != "EOF":
            tok = self.peek()
            if tok.kind == "WIRE" and tok.value == "agent":
                agent_decls.append(self._parse_agent_decl())
            elif tok.kind == "WIRE" and tok.value == "rule":
                rules.append(self._parse_rule_def())
            elif tok.kind == "WIRE" and tok.value == "net":
                nets.append(self._parse_net_def())
            else:
                raise PotetoNetParseError(
                    f"Expected top-level 'agent', 'rule', or 'net' declaration, got "
                    f"{tok.kind}({tok.value!r}) at line {tok.line}, col {tok.col}"
                )

        return agent_decls, rules, nets

    def _parse_agent_decl(self) -> AgentDecl:
        kw = self.expect("WIRE", "agent")
        name_tok = self.expect("AGENT")
        self.expect("SLASH")
        arity_tok = self.expect("INT")
        self.expect("SEMI")
        return AgentDecl(
            name=name_tok.value,
            arity=int(arity_tok.value),
            line=kw.line,
            col=kw.col,
        )

    def _parse_var_list_opt(self) -> tuple[str, ...]:
        if self.peek().kind != "LPAREN":
            return ()
        self.advance()  # '('
        names: list[str] = []
        if self.peek().kind != "RPAREN":
            while True:
                wtok = self.expect("WIRE")
                names.append(wtok.value)
                if self.peek().kind == "COMMA":
                    self.advance()
                else:
                    break
        self.expect("RPAREN")
        return tuple(names)

    def _parse_rule_def(self) -> RuleDef:
        kw = self.expect("WIRE", "rule")
        left_agent = self.expect("AGENT").value
        left_vars = self._parse_var_list_opt()
        self.expect("ACTIVE")
        right_agent = self.expect("AGENT").value
        right_vars = self._parse_var_list_opt()
        self.expect("ARROW")
        body = self._parse_wire_block()
        return RuleDef(
            left_agent=left_agent,
            left_vars=left_vars,
            right_agent=right_agent,
            right_vars=right_vars,
            body=body,
            line=kw.line,
            col=kw.col,
        )

    def _parse_net_def(self) -> NetDef:
        kw = self.expect("WIRE", "net")
        name_tok = self.expect("WIRE")
        params = self._parse_var_list_opt()
        body = self._parse_wire_block()
        return NetDef(
            name=name_tok.value,
            params=params,
            body=body,
            line=kw.line,
            col=kw.col,
        )

    def _parse_wire_block(self) -> tuple[WireStmt, ...]:
        self.expect("LBRACE")
        stmts: list[WireStmt] = []
        while self.peek().kind != "RBRACE":
            if self.peek().kind == "EOF":
                tok = self.peek()
                raise PotetoNetParseError(
                    f"Unexpected end of file inside '{{ ... }}' block at line {tok.line}, col {tok.col}"
                )
            stmts.append(self.parse_wire_stmt())
        self.expect("RBRACE")
        return tuple(stmts)

    def parse_wire_stmts_all(self) -> tuple[WireStmt, ...]:
        stmts: list[WireStmt] = []
        while self.peek().kind != "EOF":
            stmts.append(self.parse_wire_stmt())
        return tuple(stmts)

    def parse_wire_stmt(self) -> WireStmt:
        start = self.peek()
        left = self.parse_term()
        self.expect("TILDE")
        right = self.parse_term()
        self.expect("SEMI")
        return WireStmt(left=left, right=right, line=start.line, col=start.col)

    def parse_term(self) -> Term:
        tok = self.peek()
        if tok.kind == "WIRE":
            self.advance()
            return VarTerm(name=tok.value, line=tok.line, col=tok.col)
        if tok.kind == "AGENT":
            self.advance()
            args: list[Term] = []
            if self.peek().kind == "LPAREN":
                self.advance()
                if self.peek().kind != "RPAREN":
                    while True:
                        args.append(self.parse_term())
                        if self.peek().kind == "COMMA":
                            self.advance()
                        else:
                            break
                self.expect("RPAREN")
            return AgentTerm(name=tok.value, args=tuple(args), line=tok.line, col=tok.col)
        raise PotetoNetParseError(
            f"Expected agent constructor or wire variable, got {tok.kind}({tok.value!r}) "
            f"at line {tok.line}, col {tok.col}"
        )


def parse_wire_statements(source: str) -> tuple[WireStmt, ...]:
    """Parse a sequence of `term1 ~ term2;` wire statements."""
    tokens = tokenize(source)
    return _Parser(tokens).parse_wire_stmts_all()


# ---------------------------------------------------------------------------
# Static Validation: Arities, Strict Linearity, Strong Confluence & Symmetry
# ---------------------------------------------------------------------------


def _collect_term_info(
    term: Term,
    var_counts: dict[str, int],
    agent_uses: list[tuple[str, int, int, int]],
) -> None:
    if isinstance(term, VarTerm):
        var_counts[term.name] = var_counts.get(term.name, 0) + 1
    elif isinstance(term, AgentTerm):
        agent_uses.append((term.name, len(term.args), term.line, term.col))
        for arg in term.args:
            _collect_term_info(arg, var_counts, agent_uses)
    else:
        raise PotetoNetParseError(f"Unknown term node: {term!r}")


def _validate_wire_block_linearity(
    context_label: str,
    interface_vars: Sequence[str],
    stmts: Sequence[WireStmt],
    agent_uses: list[tuple[str, int, int, int]],
) -> None:
    """Validate strict linearity on a rule RHS or net body.

    - No duplicate names in `interface_vars`.
    - Every wire in `interface_vars` MUST occur EXACTLY ONCE in `stmts`.
    - Every fresh local wire introduced in `stmts` MUST occur EXACTLY TWICE in `stmts`.
    - No direct self-loop `w ~ w;` (vicious circle).
    """
    seen_iface: set[str] = set()
    for v in interface_vars:
        if v in seen_iface:
            raise PotetoNetLinearityError(
                f"{context_label}: duplicate interface wire '{v}'"
            )
        seen_iface.add(v)

    var_counts: dict[str, int] = {}
    for stmt in stmts:
        if (
            isinstance(stmt.left, VarTerm)
            and isinstance(stmt.right, VarTerm)
            and stmt.left.name == stmt.right.name
        ):
            raise PotetoNetLinearityError(
                f"{context_label}: self-loop wire '{stmt.left.name} ~ {stmt.right.name}' "
                f"is forbidden (vicious circle) at line {stmt.line}"
            )
        _collect_term_info(stmt.left, var_counts, agent_uses)
        _collect_term_info(stmt.right, var_counts, agent_uses)

    for v in interface_vars:
        cnt = var_counts.get(v, 0)
        if cnt != 1:
            raise PotetoNetLinearityError(
                f"{context_label}: interface wire '{v}' must occur exactly 1 time in body, "
                f"but occurs {cnt} time(s)"
            )

    for v, cnt in var_counts.items():
        if v not in seen_iface and cnt != 2:
            raise PotetoNetLinearityError(
                f"{context_label}: local wire '{v}' must occur exactly 2 times in body, "
                f"but occurs {cnt} time(s)"
            )

    # Also detect pure-local closed wire cycles like `r ~ s; s ~ r;` statically
    pure_wire_edges: dict[str, list[str]] = {}
    for stmt in stmts:
        if isinstance(stmt.left, VarTerm) and isinstance(stmt.right, VarTerm):
            u, w = stmt.left.name, stmt.right.name
            if u not in seen_iface and w not in seen_iface:
                pure_wire_edges.setdefault(u, []).append(w)
                pure_wire_edges.setdefault(w, []).append(u)
    if pure_wire_edges:
        # Any connected component where every vertex has degree 2 in pure_wire_edges is a vicious circle
        visited: set[str] = set()
        for start in pure_wire_edges:
            if start in visited:
                continue
            comp: list[str] = []
            stack = [start]
            visited.add(start)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nxt in pure_wire_edges.get(cur, ()):
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
            if all(len(pure_wire_edges.get(x, ())) == 2 for x in comp):
                raise PotetoNetLinearityError(
                    f"{context_label}: local wires {sorted(comp)} form a disconnected "
                    f"wire loop (vicious circle)"
                )


def _check_self_rule_symmetry(rule: RuleDef) -> None:
    """Verify that a self-interaction rule `A(a1..ak) >< A(b1..bk) => RHS` is symmetric
    under swapping `(a1..ak) <-> (b1..bk)` (required for Lafont Strong Confluence).
    """
    k = len(rule.left_vars)
    assert k == len(rule.right_vars)

    # Build a small graph of the RHS:
    # Boundary endpoints: ("L", i) for left_vars[i], ("R", i) for right_vars[i].
    # Internal node ports: ("N", node_idx, port_idx).
    # Local wires: resolved directly into edges between endpoints.
    iface_map: dict[str, tuple[str, int]] = {}
    for i, v in enumerate(rule.left_vars):
        iface_map[v] = ("L", i)
    for i, v in enumerate(rule.right_vars):
        iface_map[v] = ("R", i)

    node_names: list[str] = []
    local_wire_eps: dict[str, list[Any]] = {}
    raw_edges: list[tuple[Any, Any]] = []

    def lower(term: Term) -> Any:
        if isinstance(term, VarTerm):
            if term.name in iface_map:
                return iface_map[term.name]
            return ("W", term.name)
        assert isinstance(term, AgentTerm)
        nid = len(node_names)
        node_names.append(term.name)
        for port_idx, arg in enumerate(term.args, start=1):
            child_ep = lower(arg)
            add_ep_edge(("N", nid, port_idx), child_ep)
        return ("N", nid, 0)

    def add_ep_edge(e1: Any, e2: Any) -> None:
        if e1[0] == "W" and e2[0] == "W":
            # Chain of local wire-to-wire statements
            local_wire_eps.setdefault(e1[1], []).append(e2)
            local_wire_eps.setdefault(e2[1], []).append(e1)
        elif e1[0] == "W":
            local_wire_eps.setdefault(e1[1], []).append(e2)
        elif e2[0] == "W":
            local_wire_eps.setdefault(e2[1], []).append(e1)
        else:
            raw_edges.append((e1, e2))

    for stmt in rule.body:
        e1 = lower(stmt.left)
        e2 = lower(stmt.right)
        add_ep_edge(e1, e2)

    # Resolve all local ("W", name) wires into direct endpoint-to-endpoint edges
    adj: dict[Any, Any] = {}

    def record_edge(u: Any, v: Any) -> None:
        adj[u] = v
        adj[v] = u

    for u, v in raw_edges:
        record_edge(u, v)

    # Walk chains through local ("W", name) vertices
    seen_non_w: set[Any] = set()
    for wname, nbrs in local_wire_eps.items():
        for ep in nbrs:
            if ep[0] != "W" and ep not in seen_non_w:
                # Walk from ep -> ("W", wname) -> ... -> non-W
                prev = ep
                cur: Any = ("W", wname)
                while cur[0] == "W":
                    c_nbrs = local_wire_eps[cur[1]]
                    nxt = c_nbrs[1] if c_nbrs[0] == prev else c_nbrs[0]
                    prev, cur = cur, nxt
                seen_non_w.add(ep)
                seen_non_w.add(cur)
                record_edge(ep, cur)

    def swap_boundary(ep: Any) -> Any:
        if ep[0] == "L":
            return ("R", ep[1])
        if ep[0] == "R":
            return ("L", ep[1])
        return ep

    num_nodes = len(node_names)

    # Backtracking isomorphism check finding bijection pi: 0..num_nodes-1 -> 0..num_nodes-1
    # such that mapping boundary L<->R and ("N", u, p) -> ("N", pi[u], p) preserves adj.
    mapping: dict[int, int] = {}
    used_targets: set[int] = set()

    def propagate(init_pairs: list[tuple[int, int]]) -> tuple[bool, list[int]]:
        added: list[int] = []
        queue: deque[tuple[int, int]] = deque(init_pairs)
        while queue:
            u, v = queue.popleft()
            if u in mapping:
                if mapping[u] != v:
                    return False, added
                continue
            if v in used_targets or node_names[u] != node_names[v]:
                return False, added
            mapping[u] = v
            used_targets.add(v)
            added.append(u)

            # Check all ports of u against ports of v
            p = 0
            while ("N", u, p) in adj:
                u_nbr = adj[("N", u, p)]
                v_nbr = adj[("N", v, p)]
                if u_nbr[0] in ("L", "R"):
                    if v_nbr != swap_boundary(u_nbr):
                        return False, added
                else:
                    if v_nbr[0] != "N" or v_nbr[2] != u_nbr[2]:
                        return False, added
                    queue.append((u_nbr[1], v_nbr[1]))
                p += 1
        return True, added

    # Seed from all boundary ports (deterministically fixes every reachable component!)
    init_pairs: list[tuple[int, int]] = []
    for side in ("L", "R"):
        for i in range(k):
            ep = (side, i)
            swapped = swap_boundary(ep)
            ep_nbr = adj[ep]
            sw_nbr = adj[swapped]
            if ep_nbr[0] in ("L", "R"):
                if sw_nbr != swap_boundary(ep_nbr):
                    raise PotetoNetRuleError(
                        f"Self-interaction rule '{rule.left_agent} >< {rule.right_agent}' "
                        f"at line {rule.line} is asymmetric under swapping the two agents' ports"
                    )
            else:
                if sw_nbr[0] != "N" or sw_nbr[2] != ep_nbr[2]:
                    raise PotetoNetRuleError(
                        f"Self-interaction rule '{rule.left_agent} >< {rule.right_agent}' "
                        f"at line {rule.line} is asymmetric under swapping the two agents' ports"
                    )
                init_pairs.append((ep_nbr[1], sw_nbr[1]))

    ok, _ = propagate(init_pairs)
    if not ok:
        raise PotetoNetRuleError(
            f"Self-interaction rule '{rule.left_agent} >< {rule.right_agent}' "
            f"at line {rule.line} is asymmetric under swapping the two agents' ports"
        )

    # Handle any remaining unmapped internal nodes (only possible if RHS has isolated internal subgraphs)
    def search() -> bool:
        if len(mapping) == num_nodes:
            return True
        u = next(i for i in range(num_nodes) if i not in mapping)
        for v in range(num_nodes):
            if v in used_targets or node_names[v] != node_names[u]:
                continue
            step_ok, added = propagate([(u, v)])
            if step_ok and search():
                return True
            for x in added:
                used_targets.remove(mapping.pop(x))
        return False

    if not search():
        raise PotetoNetRuleError(
            f"Self-interaction rule '{rule.left_agent} >< {rule.right_agent}' "
            f"at line {rule.line} is asymmetric under swapping the two agents' ports"
        )


def parse_program(source: str) -> Program:
    """Parse and statically validate a complete PotetoNet program."""
    tokens = tokenize(source)
    agent_decls_list, rules_list, nets_list = _Parser(tokens).parse_program_raw()

    # 1. Explicit agent arity declarations
    agent_decls: dict[str, int] = {}
    arities: dict[str, int] = {}
    arity_origin: dict[str, str] = {}

    for decl in agent_decls_list:
        if decl.name in agent_decls:
            if agent_decls[decl.name] != decl.arity:
                raise PotetoNetRuleError(
                    f"Conflicting agent declaration '{decl.name}/{decl.arity}' at line {decl.line}; "
                    f"previously declared as '{decl.name}/{agent_decls[decl.name]}'"
                )
        else:
            agent_decls[decl.name] = decl.arity
            arities[decl.name] = decl.arity
            arity_origin[decl.name] = f"agent declaration at line {decl.line}"

    def register_arity(name: str, arity: int, where: str) -> None:
        if name in arities:
            if arities[name] != arity:
                raise PotetoNetRuleError(
                    f"Agent '{name}' used with arity {arity} ({where}), "
                    f"but expected arity {arities[name]} (from {arity_origin[name]})"
                )
        else:
            arities[name] = arity
            arity_origin[name] = where

    # 2. Validate rules: arities, uniqueness of unordered pair {A, B}, linearity, A >< A symmetry
    rules_map: dict[tuple[str, str], RuleDef] = {}
    for rule in rules_list:
        ctx = f"Rule '{rule.left_agent} >< {rule.right_agent}' (line {rule.line})"
        register_arity(rule.left_agent, len(rule.left_vars), f"{ctx} LHS")
        register_arity(rule.right_agent, len(rule.right_vars), f"{ctx} LHS")

        pair_key = (
            (rule.left_agent, rule.right_agent)
            if rule.left_agent <= rule.right_agent
            else (rule.right_agent, rule.left_agent)
        )
        if pair_key in rules_map:
            prev = rules_map[pair_key]
            raise PotetoNetRuleError(
                f"Duplicate interaction rule for unordered pair {{{pair_key[0]}, {pair_key[1]}}} "
                f"at line {rule.line} (already defined at line {prev.line}); "
                f"Lafont Strong Confluence allows at most one rule per unordered agent pair"
            )

        agent_uses: list[tuple[str, int, int, int]] = []
        _validate_wire_block_linearity(
            ctx,
            rule.left_vars + rule.right_vars,
            rule.body,
            agent_uses,
        )
        for aname, aarity, aline, _ in agent_uses:
            register_arity(aname, aarity, f"{ctx} RHS line {aline}")

        if rule.left_agent == rule.right_agent:
            _check_self_rule_symmetry(rule)

        rules_map[pair_key] = rule

    # 3. Validate nets: unique names, linearity, arities
    nets_map: dict[str, NetDef] = {}
    for net in nets_list:
        if net.name in nets_map:
            raise PotetoNetRuleError(
                f"Duplicate net definition '{net.name}' at line {net.line}"
            )
        ctx = f"Net '{net.name}' (line {net.line})"
        agent_uses = []
        _validate_wire_block_linearity(ctx, net.params, net.body, agent_uses)
        for aname, aarity, aline, _ in agent_uses:
            register_arity(aname, aarity, f"{ctx} line {aline}")
        nets_map[net.name] = net

    return Program(
        agent_decls=agent_decls,
        arities=arities,
        rules=rules_map,
        rule_list=tuple(rules_list),
        nets=nets_map,
    )


# ---------------------------------------------------------------------------
# Graph Representation & Exact Interaction Net Reducer
# ---------------------------------------------------------------------------

ROOT_NODE_ID = 0
Port = tuple[int, int]  # (node_id, port_idx); port_idx == 0 is principal port


@dataclass
class AgentNode:
    node_id: int
    name: str
    arity: int


@dataclass
class NetGraph:
    """Exact bidirectional port-graph representation of an Interaction Net."""

    nodes: dict[int, AgentNode] = field(default_factory=dict)
    links: dict[Port, Port] = field(default_factory=dict)
    root_wires: dict[str, Port] = field(default_factory=dict)
    next_node_id: int = 1
    wire_loops: int = 0

    def alloc_node(self, name: str, arity: int) -> int:
        nid = self.next_node_id
        self.next_node_id += 1
        self.nodes[nid] = AgentNode(node_id=nid, name=name, arity=arity)
        return nid

    def connect(self, p1: Port, p2: Port) -> None:
        if p1 == p2:
            self.wire_loops += 1
            return
        self.links[p1] = p2
        self.links[p2] = p1

    def is_active_pair_edge(self, p1: Port, p2: Port) -> bool:
        return (
            p1[0] != ROOT_NODE_ID
            and p2[0] != ROOT_NODE_ID
            and p1[1] == 0
            and p2[1] == 0
        )

    def reachable_nodes(self, root_wire: str | None = None) -> set[int]:
        """Return all real agent node IDs reachable from `root_wire` (or all root wires)."""
        starts: list[Port] = []
        if root_wire is not None:
            if root_wire not in self.root_wires:
                raise PotetoNetRuntimeError(f"Unknown root wire {root_wire!r}")
            starts.append(self.root_wires[root_wire])
        else:
            starts.extend(self.root_wires.values())

        visited_nodes: set[int] = set()
        queue: deque[int] = deque()

        for rp in starts:
            nbr = self.links.get(rp)
            if nbr is not None and nbr[0] != ROOT_NODE_ID and nbr[0] not in visited_nodes:
                visited_nodes.add(nbr[0])
                queue.append(nbr[0])

        while queue:
            nid = queue.popleft()
            node = self.nodes[nid]
            for port_idx in range(node.arity + 1):
                nbr = self.links.get((nid, port_idx))
                if nbr is not None and nbr[0] != ROOT_NODE_ID and nbr[0] not in visited_nodes:
                    visited_nodes.add(nbr[0])
                    queue.append(nbr[0])

        return visited_nodes

    def garbage_nodes(self, root_wire: str | None = None) -> set[int]:
        """Return all real agent node IDs unreachable from `root_wire` (or all roots)."""
        return set(self.nodes.keys()) - self.reachable_nodes(root_wire)

    def active_pairs(self) -> list[tuple[int, int]]:
        """Return all current principal-to-principal active pairs `(u, v)` with `u < v`."""
        pairs: list[tuple[int, int]] = []
        for nid in self.nodes:
            nbr = self.links.get((nid, 0))
            if nbr is not None and nbr[0] != ROOT_NODE_ID and nbr[1] == 0 and nid < nbr[0]:
                pairs.append((nid, nbr[0]))
        return pairs


def _build_wire_block_into_graph(
    graph: NetGraph,
    stmts: Sequence[WireStmt],
    iface_ports: dict[str, Port],
    active_sink: list[tuple[int, int]],
) -> None:
    """Instantiate `stmts` into `graph`, binding `iface_ports` via exact degree-2 wire resolution.

    Supports arbitrary chaining of local wire-to-wire statements and aux-to-aux connections.
    """
    # Map every wire name -> list of incident endpoints (real ports or other wire names)
    # Use tagged endpoints: ("P", (nid, port_idx)) for concrete ports, ("W", name) for local wires.
    wire_adj: dict[str, list[Any]] = {}
    direct_edges: list[tuple[Port, Port]] = []

    def add_edge(e1: Any, e2: Any) -> None:
        if e1[0] == "P" and e2[0] == "P":
            direct_edges.append((e1[1], e2[1]))
        elif e1[0] == "W" and e2[0] == "W":
            wire_adj.setdefault(e1[1], []).append(e2)
            wire_adj.setdefault(e2[1], []).append(e1)
        elif e1[0] == "W":
            wire_adj.setdefault(e1[1], []).append(e2)
        else:
            wire_adj.setdefault(e2[1], []).append(e1)

    def lower(term: Term) -> Any:
        if isinstance(term, VarTerm):
            if term.name in iface_ports:
                return ("P", iface_ports[term.name])
            return ("W", term.name)
        assert isinstance(term, AgentTerm)
        nid = graph.alloc_node(term.name, len(term.args))
        for port_idx, arg in enumerate(term.args, start=1):
            child_ep = lower(arg)
            add_edge(("P", (nid, port_idx)), child_ep)
        return ("P", (nid, 0))

    for stmt in stmts:
        e1 = lower(stmt.left)
        e2 = lower(stmt.right)
        add_edge(e1, e2)

    def connect_ports(p1: Port, p2: Port) -> None:
        graph.connect(p1, p2)
        if graph.is_active_pair_edge(p1, p2):
            u, v = (p1[0], p2[0]) if p1[0] < p2[0] else (p2[0], p1[0])
            active_sink.append((u, v))

    for p1, p2 in direct_edges:
        connect_ports(p1, p2)

    # Resolve all local wires (degree-2 chains)
    visited_wires: set[str] = set()
    seen_port_starts: set[Port] = set()
    for wname, nbrs in wire_adj.items():
        for ep in nbrs:
            if ep[0] == "P" and ep[1] not in seen_port_starts:
                prev: Any = ep
                cur: Any = ("W", wname)
                while cur[0] == "W":
                    visited_wires.add(cur[1])
                    c_nbrs = wire_adj[cur[1]]
                    nxt = c_nbrs[1] if c_nbrs[0] == prev else c_nbrs[0]
                    prev, cur = cur, nxt
                assert cur[0] == "P"
                seen_port_starts.add(ep[1])
                seen_port_starts.add(cur[1])
                connect_ports(ep[1], cur[1])

    # Any remaining unvisited local wire belongs to a closed pure-wire loop
    for wname in wire_adj:
        if wname not in visited_wires:
            cur_w = wname
            prev_ep: Any = None
            while cur_w not in visited_wires:
                visited_wires.add(cur_w)
                c_nbrs = wire_adj[cur_w]
                nxt_ep = c_nbrs[0] if prev_ep is None or c_nbrs[0] != prev_ep else c_nbrs[1]
                prev_ep = ("W", cur_w)
                cur_w = nxt_ep[1]
            graph.wire_loops += 1


def build_initial_graph(
    program: Program,
    initial_wires: NetDef | str | Sequence[WireStmt],
    root_wire: str = "out",
) -> tuple[NetGraph, list[tuple[int, int]]]:
    """Build a fresh `NetGraph` from initial wire specifications and validate against `program`."""
    params: tuple[str, ...]
    stmts: tuple[WireStmt, ...]

    if isinstance(initial_wires, NetDef):
        params = initial_wires.params
        stmts = initial_wires.body
        ctx = f"Net '{initial_wires.name}'"
    elif isinstance(initial_wires, str):
        stripped = initial_wires.strip()
        if "~" not in stripped and stripped in program.nets:
            ndef = program.nets[stripped]
            params = ndef.params
            stmts = ndef.body
            ctx = f"Net '{ndef.name}'"
        else:
            params = (root_wire,)
            stmts = parse_wire_statements(stripped)
            ctx = "Initial net"
    else:
        params = (root_wire,)
        stmts = tuple(initial_wires)
        ctx = "Initial net"

    agent_uses: list[tuple[str, int, int, int]] = []
    _validate_wire_block_linearity(ctx, params, stmts, agent_uses)

    # Check agent arity consistency against the program AND within initial_wires
    local_arities = dict(program.arities)
    for aname, aarity, aline, _ in agent_uses:
        if aname in local_arities:
            if local_arities[aname] != aarity:
                raise PotetoNetRuleError(
                    f"{ctx}: agent '{aname}' used with arity {aarity} (line {aline}), "
                    f"but program defines '{aname}' with arity {local_arities[aname]}"
                )
        else:
            local_arities[aname] = aarity

    graph = NetGraph()
    iface_ports: dict[str, Port] = {}
    for idx, pname in enumerate(params):
        rp = (ROOT_NODE_ID, idx)
        graph.root_wires[pname] = rp
        iface_ports[pname] = rp

    active_pairs: list[tuple[int, int]] = []
    _build_wire_block_into_graph(graph, stmts, iface_ports, active_pairs)
    return graph, active_pairs


def _fire_rule(
    graph: NetGraph,
    u_id: int,
    v_id: int,
    rule: RuleDef,
    new_active_out: list[tuple[int, int]],
) -> None:
    """Fire `rule` on active pair `(u_id, v_id)` using exact degree-2 stub contraction.

    Handles ALL graph topologies including aux-to-aux wires directly between `u_id` and `v_id`,
    self-wires on `u_id` or `v_id`, empty annihilation rules, wire-to-wire fusion `a ~ b`,
    and runtime closed wire loops (vicious circles).
    """
    u_node = graph.nodes[u_id]
    v_node = graph.nodes[v_id]

    # Align rule LHS (left_agent, right_agent) with (u_node, v_node)
    if u_node.name == rule.left_agent and v_node.name == rule.right_agent:
        left_id, right_id = u_id, v_id
    elif u_node.name == rule.right_agent and v_node.name == rule.left_agent:
        left_id, right_id = v_id, u_id
    else:
        raise PotetoNetRuntimeError(
            f"Rule {rule.left_agent} >< {rule.right_agent} does not match "
            f"active pair ({u_node.name}, {v_node.name})"
        )

    # 1. Remove the active principal-to-principal edge
    del graph.links[(left_id, 0)]
    del graph.links[(right_id, 0)]

    # 2. Record old-side neighbors of every auxiliary port stub of left_id and right_id
    stubs: set[Port] = set()
    old_nbr: dict[Port, Port] = {}
    var_to_stub: dict[str, Port] = {}

    for i, vname in enumerate(rule.left_vars, start=1):
        st = (left_id, i)
        stubs.add(st)
        var_to_stub[vname] = st
        old_nbr[st] = graph.links.pop(st)

    for j, vname in enumerate(rule.right_vars, start=1):
        st = (right_id, j)
        stubs.add(st)
        var_to_stub[vname] = st
        old_nbr[st] = graph.links.pop(st)

    # Remove deleted nodes from graph.nodes (stubs keep their Port identities temporarily)
    del graph.nodes[left_id]
    del graph.nodes[right_id]

    # 3. Build RHS subgraph into a temporary edge map for stubs (rhs_nbr) while directly
    #    wiring any non-stub to non-stub fresh ports into graph.links!
    rhs_wire_adj: dict[str, list[Any]] = {}
    rhs_direct: list[tuple[Port, Port]] = []

    def add_rhs_edge(e1: Any, e2: Any) -> None:
        if e1[0] == "P" and e2[0] == "P":
            rhs_direct.append((e1[1], e2[1]))
        elif e1[0] == "W" and e2[0] == "W":
            rhs_wire_adj.setdefault(e1[1], []).append(e2)
            rhs_wire_adj.setdefault(e2[1], []).append(e1)
        elif e1[0] == "W":
            rhs_wire_adj.setdefault(e1[1], []).append(e2)
        else:
            rhs_wire_adj.setdefault(e2[1], []).append(e1)

    def lower_rhs(term: Term) -> Any:
        if isinstance(term, VarTerm):
            if term.name in var_to_stub:
                return ("P", var_to_stub[term.name])
            return ("W", term.name)
        assert isinstance(term, AgentTerm)
        nid = graph.alloc_node(term.name, len(term.args))
        for port_idx, arg in enumerate(term.args, start=1):
            child_ep = lower_rhs(arg)
            add_rhs_edge(("P", (nid, port_idx)), child_ep)
        return ("P", (nid, 0))

    for stmt in rule.body:
        e1 = lower_rhs(stmt.left)
        e2 = lower_rhs(stmt.right)
        add_rhs_edge(e1, e2)

    # Resolve RHS local wires into port-to-port pairs (some ports may be stubs)
    resolved_rhs_pairs: list[tuple[Port, Port]] = list(rhs_direct)
    visited_rhs_wires: set[str] = set()
    seen_rhs_port_starts: set[Port] = set()

    for wname, nbrs in rhs_wire_adj.items():
        for ep in nbrs:
            if ep[0] == "P" and ep[1] not in seen_rhs_port_starts:
                prev: Any = ep
                cur: Any = ("W", wname)
                while cur[0] == "W":
                    visited_rhs_wires.add(cur[1])
                    c_nbrs = rhs_wire_adj[cur[1]]
                    nxt = c_nbrs[1] if c_nbrs[0] == prev else c_nbrs[0]
                    prev, cur = cur, nxt
                assert cur[0] == "P"
                seen_rhs_port_starts.add(ep[1])
                seen_rhs_port_starts.add(cur[1])
                resolved_rhs_pairs.append((ep[1], cur[1]))

    # Detect any closed local wire loop on RHS (should be caught statically, guard anyway)
    for wname in rhs_wire_adj:
        if wname not in visited_rhs_wires:
            cur_w = wname
            prev_ep: Any = None
            while cur_w not in visited_rhs_wires:
                visited_rhs_wires.add(cur_w)
                c_nbrs = rhs_wire_adj[cur_w]
                nxt_ep = c_nbrs[0] if prev_ep is None or c_nbrs[0] != prev_ep else c_nbrs[1]
                prev_ep = ("W", cur_w)
                cur_w = nxt_ep[1]
            graph.wire_loops += 1

    # Separate rhs edges touching stubs from fresh-to-fresh edges
    rhs_nbr: dict[Port, Port] = {}

    def finalize_edge(p1: Port, p2: Port) -> None:
        graph.connect(p1, p2)
        if graph.is_active_pair_edge(p1, p2):
            a, b = (p1[0], p2[0]) if p1[0] < p2[0] else (p2[0], p1[0])
            new_active_out.append((a, b))

    for p1, p2 in resolved_rhs_pairs:
        if p1 in stubs or p2 in stubs:
            if p1 in stubs:
                rhs_nbr[p1] = p2
            if p2 in stubs:
                rhs_nbr[p2] = p1
        else:
            finalize_edge(p1, p2)

    # 4. Contract all degree-2 stubs by walking alternating old_nbr / rhs_nbr paths
    visited_stubs: set[Port] = set()

    # Collect all boundary entries into stubs from non-stub ports
    # Each non-stub endpoint p adjacent to a stub s enters from either "old" or "rhs" side.
    boundary_entries: list[tuple[Port, Port, str]] = []  # (non_stub_port, first_stub, entered_side)
    for st in stubs:
        on = old_nbr[st]
        if on not in stubs:
            boundary_entries.append((on, st, "old"))
        rn = rhs_nbr[st]
        if rn not in stubs:
            boundary_entries.append((rn, st, "rhs"))

    paired_non_stubs: set[Port] = set()
    for start_port, first_stub, entered_side in boundary_entries:
        if start_port in paired_non_stubs:
            continue
        cur_stub = first_stub
        side = entered_side
        while True:
            visited_stubs.add(cur_stub)
            # Leave via the opposite side
            if side == "old":
                nxt = rhs_nbr[cur_stub]
                next_entered = "rhs"
            else:
                nxt = old_nbr[cur_stub]
                next_entered = "old"
            if nxt not in stubs:
                paired_non_stubs.add(start_port)
                paired_non_stubs.add(nxt)
                finalize_edge(start_port, nxt)
                break
            cur_stub = nxt
            side = next_entered

    # Any remaining unvisited stub lies on a closed alternating cycle of pure wires -> wire loop!
    for st in stubs:
        if st in visited_stubs:
            continue
        cur_stub = st
        side = "old"
        while cur_stub not in visited_stubs:
            visited_stubs.add(cur_stub)
            nxt = rhs_nbr[cur_stub] if side == "old" else old_nbr[cur_stub]
            cur_stub = nxt
            side = "rhs" if side == "old" else "old"
        graph.wire_loops += 1


def reduce_net(
    program: Program | str,
    initial_wires: NetDef | NetGraph | str | Sequence[WireStmt],
    root_wire: str = "out",
    max_steps: int = 50_000,
    strategy: str = "fifo",
    seed: int = 0,
    check_garbage: bool = False,
) -> tuple[NetGraph, int, set[int]]:
    """Reduce an Interaction Net to normal form.

    Parameters:
      - `program`       : parsed `Program` or PotetoNet source string.
      - `initial_wires` : `NetDef`, `NetGraph`, net name in `program.nets`, wire-statement string,
                          or sequence of `WireStmt`.
      - `root_wire`     : designated output wire name (default `"out"`).
      - `max_steps`     : maximum number of interaction steps allowed.
      - `strategy`      : active-pair reduction order (`"fifo"`, `"lifo"`, or `"random"`).
                          By Lafont's Strong Confluence theorem, ALL strategies produce the
                          exact same normal form AND exact same interaction step count.
      - `seed`          : RNG seed used when `strategy == "random"`.
      - `check_garbage` : if True, raises `PotetoNetGarbageError` when unreachable nodes
                          or free wire loops remain at normal form.

    Returns:
      `(normal_form_graph, steps, garbage_nodes)`
    """
    prog = parse_program(program) if isinstance(program, str) else program
    if strategy not in ("fifo", "lifo", "random"):
        raise ValueError(f"Unknown reduction strategy {strategy!r}; expected 'fifo', 'lifo', or 'random'")

    if isinstance(initial_wires, NetGraph):
        graph = copy.deepcopy(initial_wires)
        init_active = graph.active_pairs()
    else:
        graph, init_active = build_initial_graph(prog, initial_wires, root_wire=root_wire)

    rng = random.Random(seed) if strategy == "random" else None
    queue: deque[tuple[int, int]] = deque(init_active)
    steps = 0
    new_active: list[tuple[int, int]] = []

    while queue:
        if strategy == "fifo":
            u_id, v_id = queue.popleft()
        elif strategy == "lifo":
            u_id, v_id = queue.pop()
        else:
            assert rng is not None
            idx = rng.randrange(len(queue))
            # Swap-pop from deque via rotation or indexing
            u_id, v_id = queue[idx]
            del queue[idx]

        # Sanity check: pair must still exist as a live principal-to-principal edge
        if u_id not in graph.nodes or v_id not in graph.nodes:
            continue
        if graph.links.get((u_id, 0)) != (v_id, 0):
            continue

        u_name = graph.nodes[u_id].name
        v_name = graph.nodes[v_id].name
        pair_key = (u_name, v_name) if u_name <= v_name else (v_name, u_name)
        rule = prog.rules.get(pair_key)
        if rule is None:
            raise PotetoNetMissingRuleError(
                f"Active pair '{u_name} >< {v_name}' has no matching interaction rule "
                f"(after {steps} interaction step(s))"
            )

        if steps >= max_steps:
            raise PotetoNetStepLimitError(
                f"Interaction step budget exceeded (limit={max_steps}, active pair '{u_name} >< {v_name}' pending)"
            )

        new_active.clear()
        _fire_rule(graph, u_id, v_id, rule, new_active)
        steps += 1
        if new_active:
            queue.extend(new_active)

    # Double-check zero active pairs remain anywhere in the graph
    remaining_active = graph.active_pairs()
    if remaining_active:
        u_id, v_id = remaining_active[0]
        raise PotetoNetMissingRuleError(
            f"Active pair '{graph.nodes[u_id].name} >< {graph.nodes[v_id].name}' "
            f"has no matching interaction rule"
        )

    eff_root = root_wire if root_wire in graph.root_wires else None
    garbage = graph.garbage_nodes(eff_root)
    if check_garbage and (garbage or graph.wire_loops > 0):
        parts: list[str] = []
        if garbage:
            names = sorted(graph.nodes[nid].name for nid in garbage)
            parts.append(f"{len(garbage)} unreachable garbage node(s) ({names})")
        if graph.wire_loops > 0:
            parts.append(f"{graph.wire_loops} disconnected free wire loop(s)")
        raise PotetoNetGarbageError(
            "Normal form failed strict zero-garbage check: " + " and ".join(parts)
        )

    return graph, steps, garbage


# ---------------------------------------------------------------------------
# Canonical Data Encoders & Decoders (Nat, ListNat, Bin, Tree)
# ---------------------------------------------------------------------------


def encode_nat(n: int) -> Term:
    """Encode a non-negative Python int as a Peano Nat term (`Z/0`, `S/1`)."""
    if type(n) is not int or n < 0:
        raise ValueError(f"Nat must be a non-negative int, got {n!r}")
    term: Term = AgentTerm("Z", ())
    for _ in range(n):
        term = AgentTerm("S", (term,))
    return term


def encode_list_nat(xs: Sequence[int]) -> Term:
    """Encode a sequence of non-negative ints as a `ListNat` term (`Nil/0`, `Cons/2`)."""
    term: Term = AgentTerm("Nil", ())
    for x in reversed(xs):
        term = AgentTerm("Cons", (encode_nat(x), term))
    return term


def encode_bin(n: int) -> Term:
    """Encode a non-negative int as a canonical little-endian `Bin` term (`BE/0`, `B0/1`, `B1/1`).

    Canonical invariant: `0 -> BE()`, and no trailing `B0(BE())` ever occurs.
    """
    if type(n) is not int or n < 0:
        raise ValueError(f"Bin must be a non-negative int, got {n!r}")
    if n == 0:
        return AgentTerm("BE", ())
    bits: list[int] = []
    cur = n
    while cur > 0:
        bits.append(cur & 1)
        cur >>= 1
    term: Term = AgentTerm("BE", ())
    for b in reversed(bits):
        term = AgentTerm("B1" if b else "B0", (term,))
    return term


def encode_tree(tree: Any) -> Term:
    """Encode a binary tree (`None` = `Leaf()`, `[val, left, right]` or `(val, left, right)` = `Node/3`)."""
    if tree is None:
        return AgentTerm("Leaf", ())
    if isinstance(tree, (list, tuple)) and len(tree) == 3:
        val, left, right = tree
        return AgentTerm("Node", (encode_nat(val), encode_tree(left), encode_tree(right)))
    raise ValueError(f"Invalid Tree value: {tree!r}; expected None or (val, left, right)")


def encode_value(kind: str, value: Any) -> Term:
    """Encode a Python value according to canonical type `kind` (`Nat`, `ListNat`, `Bin`, `Tree`)."""
    if kind == "Nat":
        return encode_nat(value)
    if kind == "ListNat":
        return encode_list_nat(value)
    if kind == "Bin":
        return encode_bin(value)
    if kind == "Tree":
        return encode_tree(value)
    raise ValueError(f"Unknown PotetoNet data type: {kind!r}")


def _follow_to_principal(
    graph: NetGraph,
    from_port: Port,
    visited: set[int],
    expected_desc: str,
) -> AgentNode:
    """Follow the wire leaving `from_port` and assert it lands on an unvisited node's principal port."""
    if from_port not in graph.links:
        raise PotetoNetDecodeError(f"Dangling wire from port {from_port} while decoding {expected_desc}")
    target = graph.links[from_port]
    nid, port_idx = target
    if nid == ROOT_NODE_ID:
        raise PotetoNetDecodeError(
            f"Wire loops directly back to external root interface while decoding {expected_desc}"
        )
    if port_idx != 0:
        node = graph.nodes[nid]
        raise PotetoNetDecodeError(
            f"Expected principal port (0) of {expected_desc}, but wire connects to auxiliary "
            f"port {port_idx} of agent '{node.name}/{node.arity}'"
        )
    if nid in visited:
        node = graph.nodes[nid]
        raise PotetoNetDecodeError(
            f"Cycle detected at agent '{node.name}' while decoding {expected_desc}"
        )
    visited.add(nid)
    return graph.nodes[nid]


def _decode_nat_from(graph: NetGraph, from_port: Port, visited: set[int]) -> int:
    val = 0
    cur_port = from_port
    while True:
        node = _follow_to_principal(graph, cur_port, visited, "Nat (Z/0 or S/1)")
        if node.name == "Z" and node.arity == 0:
            return val
        if node.name == "S" and node.arity == 1:
            val += 1
            cur_port = (node.node_id, 1)
            continue
        raise PotetoNetDecodeError(
            f"Expected canonical Nat constructor 'Z/0' or 'S/1', got '{node.name}/{node.arity}'"
        )


def _decode_list_nat_from(graph: NetGraph, from_port: Port, visited: set[int]) -> list[int]:
    items: list[int] = []
    cur_port = from_port
    while True:
        node = _follow_to_principal(graph, cur_port, visited, "ListNat (Nil/0 or Cons/2)")
        if node.name == "Nil" and node.arity == 0:
            return items
        if node.name == "Cons" and node.arity == 2:
            head = _decode_nat_from(graph, (node.node_id, 1), visited)
            items.append(head)
            cur_port = (node.node_id, 2)
            continue
        raise PotetoNetDecodeError(
            f"Expected canonical ListNat constructor 'Nil/0' or 'Cons/2', got '{node.name}/{node.arity}'"
        )


def _decode_bin_from(graph: NetGraph, from_port: Port, visited: set[int]) -> int:
    bits: list[int] = []
    cur_port = from_port
    while True:
        node = _follow_to_principal(graph, cur_port, visited, "Bin (BE/0, B0/1, B1/1)")
        if node.name == "BE" and node.arity == 0:
            break
        if node.name == "B0" and node.arity == 1:
            bits.append(0)
            cur_port = (node.node_id, 1)
            continue
        if node.name == "B1" and node.arity == 1:
            bits.append(1)
            cur_port = (node.node_id, 1)
            continue
        raise PotetoNetDecodeError(
            f"Expected canonical Bin constructor 'BE/0', 'B0/1', or 'B1/1', got '{node.name}/{node.arity}'"
        )

    if bits and bits[-1] == 0:
        raise PotetoNetDecodeError(
            "Non-canonical Bin normal form: trailing 'B0(BE())' (most-significant zero bit is forbidden)"
        )
    value = 0
    for idx, bit in enumerate(bits):
        if bit:
            value |= 1 << idx
    return value


def _decode_tree_from(graph: NetGraph, from_port: Port, visited: set[int]) -> Any:
    node = _follow_to_principal(graph, from_port, visited, "Tree (Leaf/0 or Node/3)")
    if node.name == "Leaf" and node.arity == 0:
        return None
    if node.name == "Node" and node.arity == 3:
        val = _decode_nat_from(graph, (node.node_id, 1), visited)
        left = _decode_tree_from(graph, (node.node_id, 2), visited)
        right = _decode_tree_from(graph, (node.node_id, 3), visited)
        return [val, left, right]
    raise PotetoNetDecodeError(
        f"Expected canonical Tree constructor 'Leaf/0' or 'Node/3', got '{node.name}/{node.arity}'"
    )


def _finalize_decode(graph: NetGraph, visited: set[int], root_wire: str) -> None:
    if graph.wire_loops > 0:
        raise PotetoNetGarbageError(
            f"Normal form contains {graph.wire_loops} disconnected free wire loop(s)"
        )
    unvisited = set(graph.nodes.keys()) - visited
    if unvisited:
        names = sorted(graph.nodes[nid].name for nid in unvisited)
        raise PotetoNetGarbageError(
            f"Normal form contains {len(unvisited)} un-erased / unreachable node(s) "
            f"outside '{root_wire}': {names}"
        )


def decode_nat(graph: NetGraph, root_wire: str = "out") -> int:
    """Decode a strict zero-garbage canonical Peano `Nat` from `graph` at `root_wire`."""
    if root_wire not in graph.root_wires:
        raise PotetoNetDecodeError(f"Root wire {root_wire!r} not found in graph")
    visited: set[int] = set()
    val = _decode_nat_from(graph, graph.root_wires[root_wire], visited)
    _finalize_decode(graph, visited, root_wire)
    return val


def decode_list_nat(graph: NetGraph, root_wire: str = "out") -> list[int]:
    """Decode a strict zero-garbage canonical `ListNat` from `graph` at `root_wire`."""
    if root_wire not in graph.root_wires:
        raise PotetoNetDecodeError(f"Root wire {root_wire!r} not found in graph")
    visited: set[int] = set()
    val = _decode_list_nat_from(graph, graph.root_wires[root_wire], visited)
    _finalize_decode(graph, visited, root_wire)
    return val


def decode_bin(graph: NetGraph, root_wire: str = "out") -> int:
    """Decode a strict zero-garbage canonical little-endian `Bin` from `graph` at `root_wire`."""
    if root_wire not in graph.root_wires:
        raise PotetoNetDecodeError(f"Root wire {root_wire!r} not found in graph")
    visited: set[int] = set()
    val = _decode_bin_from(graph, graph.root_wires[root_wire], visited)
    _finalize_decode(graph, visited, root_wire)
    return val


def decode_tree(graph: NetGraph, root_wire: str = "out") -> Any:
    """Decode a strict zero-garbage canonical `Tree` from `graph` at `root_wire`."""
    if root_wire not in graph.root_wires:
        raise PotetoNetDecodeError(f"Root wire {root_wire!r} not found in graph")
    visited: set[int] = set()
    val = _decode_tree_from(graph, graph.root_wires[root_wire], visited)
    _finalize_decode(graph, visited, root_wire)
    return val


def decode_value(kind: str, graph: NetGraph, root_wire: str = "out") -> Any:
    """Decode a strict zero-garbage normal form of type `kind` from `graph`."""
    if kind == "Nat":
        return decode_nat(graph, root_wire=root_wire)
    if kind == "ListNat":
        return decode_list_nat(graph, root_wire=root_wire)
    if kind == "Bin":
        return decode_bin(graph, root_wire=root_wire)
    if kind == "Tree":
        return decode_tree(graph, root_wire=root_wire)
    raise ValueError(f"Unknown PotetoNet data type: {kind!r}")


# ---------------------------------------------------------------------------
# High-Level Execution & Study 01/02-Compatible Test Evaluator
# ---------------------------------------------------------------------------


def build_entry_wire_stmt(
    entry_agent: str,
    inputs: Sequence[Any],
    input_types: Sequence[str],
    root_wire: str = "out",
) -> tuple[WireStmt, ...]:
    """Build the initial wire statement connecting encoded `inputs` to `entry_agent`.

    Convention:
      - 1 input `(a,)`      -> `Solve(out) ~ enc(a);`
      - 2 inputs `(a, b)`   -> `Solve(enc(b), out) ~ enc(a);`
      - k inputs `(a1..ak)` -> `Solve(enc(a2), ..., enc(ak), out) ~ enc(a1);`
    """
    if len(inputs) != len(input_types):
        raise ValueError(
            f"Expected {len(input_types)} input(s), got {len(inputs)}"
        )
    if not inputs:
        return (WireStmt(AgentTerm(entry_agent, ()), VarTerm(root_wire)),)
    encoded = [encode_value(t, v) for t, v in zip(input_types, inputs)]
    principal_input = encoded[0]
    aux_args = tuple(encoded[1:]) + (VarTerm(root_wire),)
    return (WireStmt(AgentTerm(entry_agent, aux_args), principal_input),)


def run_net(
    source: str | Program,
    net_name: str = "main",
    output_type: str = "Nat",
    root_wire: str = "out",
    max_steps: int = 50_000,
    strategy: str = "fifo",
    seed: int = 0,
) -> tuple[Any, int]:
    """Parse, reduce a named `net` (default `main`), verify zero garbage, and decode `(value, steps)`."""
    prog = parse_program(source) if isinstance(source, str) else source
    if net_name not in prog.nets:
        raise PotetoNetRuntimeError(f"Net '{net_name}' is not defined in program")
    ndef = prog.nets[net_name]
    eff_root = root_wire if root_wire in ndef.params else (ndef.params[0] if ndef.params else root_wire)
    graph, steps, _ = reduce_net(
        prog,
        ndef,
        root_wire=eff_root,
        max_steps=max_steps,
        strategy=strategy,
        seed=seed,
        check_garbage=True,
    )
    value = decode_value(output_type, graph, root_wire=eff_root)
    return value, steps


def run_entry(
    source: str | Program,
    inputs: Sequence[Any],
    input_types: Sequence[str],
    output_type: str,
    entry_agent: str = "Solve",
    max_steps: int = 50_000,
    strategy: str = "fifo",
    seed: int = 0,
) -> tuple[Any, int]:
    """Build the initial net for `entry_agent`, reduce with zero-garbage verification, and decode."""
    prog = parse_program(source) if isinstance(source, str) else source
    stmts = build_entry_wire_stmt(entry_agent, inputs, input_types, root_wire="out")
    graph, steps, _ = reduce_net(
        prog,
        stmts,
        root_wire="out",
        max_steps=max_steps,
        strategy=strategy,
        seed=seed,
        check_garbage=True,
    )
    value = decode_value(output_type, graph, root_wire="out")
    return value, steps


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
    return bool(a == b)


def evaluate_tests(
    source: str,
    tests: Sequence[tuple[Sequence[Any], Any]],
    input_types: Sequence[str],
    output_type: str,
    entry_agent: str = "Solve",
    max_steps: int = 50_000,
    step_budget_fn: Callable[[tuple[Any, ...]], int] | None = None,
    strategy: str = "fifo",
) -> dict[str, Any]:
    """Evaluate PotetoNet `source` against `(inputs_tuple, expected)` test cases.

    Follows the Study 01/02/03 evaluation dict schema:
      `passed`, `num_passed`, `num_total`, `error_type`, `error_message`, `first_failure`, `step_counts`.
    On output mismatch, `error_type` is always `"WrongAnswer"` (never `None`).
    """
    num_total = len(tests)
    try:
        prog = parse_program(source)
        # Validate expected entry agent arity early if present
        expected_entry_arity = len(input_types)
        if entry_agent in prog.arities and prog.arities[entry_agent] != expected_entry_arity:
            raise PotetoNetRuleError(
                f"Entry agent '{entry_agent}' has arity {prog.arities[entry_agent]}, "
                f"but task requires arity {expected_entry_arity}"
            )
    except PotetoNetError as err:
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": num_total,
            "error_type": type(err).__name__,
            "error_message": str(err),
            "first_failure": None,
            "step_counts": [],
        }

    num_passed = 0
    first_failure: dict[str, Any] | None = None
    step_counts: list[int] = []

    for idx, (raw_inputs, expected) in enumerate(tests):
        inp_tuple = tuple(raw_inputs)
        inputs_snapshot = copy.deepcopy(inp_tuple)
        budget = max_steps
        if step_budget_fn is not None:
            budget = min(max_steps, int(step_budget_fn(inp_tuple)))

        try:
            actual, steps = run_entry(
                prog,
                inputs=inp_tuple,
                input_types=input_types,
                output_type=output_type,
                entry_agent=entry_agent,
                max_steps=budget,
                strategy=strategy,
            )
            step_counts.append(steps)
        except PotetoNetError as err:
            if first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "args": inputs_snapshot,
                    "expected": copy.deepcopy(expected),
                    "actual": None,
                    "error_type": type(err).__name__,
                    "error_message": str(err),
                }
            continue

        if strict_equal(actual, expected):
            num_passed += 1
        elif first_failure is None:
            first_failure = {
                "test_index": idx,
                "args": inputs_snapshot,
                "expected": copy.deepcopy(expected),
                "actual": actual,
                "error_type": "WrongAnswer",
                "error_message": f"Expected {expected!r}, got {actual!r}",
            }

    passed = num_passed == num_total
    return {
        "passed": passed,
        "num_passed": num_passed,
        "num_total": num_total,
        "error_type": None if first_failure is None else first_failure["error_type"],
        "error_message": None if first_failure is None else first_failure["error_message"],
        "first_failure": first_failure,
        "step_counts": step_counts,
    }


__all__ = [
    "PotetoNetError",
    "PotetoNetParseError",
    "PotetoNetStaticError",
    "PotetoNetLinearityError",
    "PotetoNetRuleError",
    "PotetoNetRuntimeError",
    "PotetoNetMissingRuleError",
    "PotetoNetStepLimitError",
    "PotetoNetGarbageError",
    "PotetoNetDecodeError",
    "Token",
    "Term",
    "VarTerm",
    "AgentTerm",
    "WireStmt",
    "AgentDecl",
    "RuleDef",
    "NetDef",
    "Program",
    "ROOT_NODE_ID",
    "Port",
    "AgentNode",
    "NetGraph",
    "tokenize",
    "parse_wire_statements",
    "parse_program",
    "build_initial_graph",
    "reduce_net",
    "encode_nat",
    "encode_list_nat",
    "encode_bin",
    "encode_tree",
    "encode_value",
    "decode_nat",
    "decode_list_nat",
    "decode_bin",
    "decode_tree",
    "decode_value",
    "build_entry_wire_stmt",
    "run_net",
    "run_entry",
    "strict_equal",
    "evaluate_tests",
]
