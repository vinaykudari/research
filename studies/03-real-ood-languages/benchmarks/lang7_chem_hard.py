"""Study 03 Round-3 Hardened Benchmark: `PotetoChem-Hard`
(Escalated Population Protocols & Simultaneous Multi-Output Rate-Independent CRNs).

Built directly on top of the exact multiset-BFS + iterative Tarjan-SCC verifier in
`languages/potetochem.py`, pushing past the 15k-token linear-scratchpad horizon with
6 non-textbook synthesis tasks (`pch01`..`pch06`):

  - `pch01_pop_exact_equality_5sp`       : Exact equality `a == b` (<= 5 species, zero oscillation)
  - `pch02_pop_exact_2a_eq_3b`           : Exact weighted equality `2*a == 3*b` (<= 8 species)
  - `pch03_pop_3var_sum_gt_2c`           : 3-variable linear threshold `a + b > 2*c` (<= 7 species)
  - `pch04_pop_mod5_eq_2`                : Leaderless size modulo predicate `n % 5 == 2` (<= 7 species)
  - `pch05_pop_3color_strict_plurality`  : 3-color strict plurality `a > b AND a > c` (no fan-out!)
  - `pch06_crn_3way_sort_simultaneous`   : Simultaneous 3-way sorting CRN `(LO, MID, HI) = sort(a, b, c)`

Exports:
  - `POTETOCHEM_SPEC`, `LANGUAGE_SPEC`, `LANGUAGE_NAME`
  - `SynthTask`, `SYNTH_TASKS`, `SYNTH_TASKS_BY_ID`
  - `REFERENCE_SOLUTIONS`
  - `model_check_crn_multi`
  - `get_synth_task`, `build_synth_prompt`, `evaluate_synth`, `verify_all`
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks.lang7_chem import POTETOCHEM_SPEC
from languages import potetochem as pc
from languages.potetochem import (
    ChemProgram,
    ConfluenceViolation,
    DivergenceError,
    LivelockError,
    ModelCheckResult,
    PotetoChemBudgetError,
    PotetoChemError,
    PotetoChemParseError,
    model_check_crn,
    model_check_population,
    validate_program,
)

LANGUAGE_NAME = "PotetoChem"
LANGUAGE_SPEC = POTETOCHEM_SPEC


# ---------------------------------------------------------------------------
# Multi-Output Rate-Independent CRN Model Checker (wraps potetochem BFS+SCC)
# ---------------------------------------------------------------------------


def model_check_crn_multi(
    program_or_source: str | ChemProgram,
    init_counts: dict[str, int],
    expected_outputs: dict[str, int],
    *,
    max_states: int = 60_000,
    max_molecules: int | None = None,
    max_species: int | None = None,
    max_reactions: int | None = None,
    required_species: tuple[str, ...] | list[str] = (),
    raise_on_error: bool = False,
) -> ModelCheckResult:
    """Exact multiset-BFS + Tarjan-SCC confluence & termination checker for multi-output CRNs.

    Verifies that across 100% of reachable firing orders from `init_counts`:
      1. Bounded molecule count / state space (else `DivergenceError`).
      2. Zero livelock: every bottom SCC is a single deadlocked state with 0 enabled
         reactions (else `LivelockError`).
      3. 100% simultaneous confluence: every terminal state satisfies
         `state[sp] == val` for EVERY `(sp, val)` in `expected_outputs`
         (else `ConfluenceViolation`).
    """
    req_all = tuple(dict.fromkeys((*required_species, *expected_outputs.keys())))
    prog = validate_program(
        program_or_source,
        mode="crn",
        max_species=max_species,
        max_reactions=max_reactions,
        required_species=req_all,
        out_species=None,
    )
    if not expected_outputs:
        raise ValueError("expected_outputs must map at least one output species to an int")
    for sp, val in expected_outputs.items():
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(
                f"Expected count for {sp!r} must be a non-negative int, got {val!r}"
            )

    s0 = pc._init_dict_to_tuple(prog, init_counts)
    clean_init = pc._tuple_to_dict(prog, s0)
    mol_cap = (
        max_molecules
        if max_molecules is not None
        else max(48, 8 * sum(s0) + 24)
    )
    expected_summary = ", ".join(f"{k}={v}" for k, v in expected_outputs.items())

    id_to_state, adj, parent_id, parent_rxn, div = pc._explore_state_graph(
        prog, s0, max_states=max_states, max_molecules=mol_cap
    )
    if div is not None:
        msg, trace, bad_st = div
        res = ModelCheckResult(
            passed=False,
            mode="crn",
            init_state=clean_init,
            expected=expected_summary,
            states_explored=len(id_to_state),
            violation_type="DivergenceError",
            violation_message=msg,
            counterexample_trace=trace,
            counterexample_state=pc._tuple_to_dict(prog, bad_st),
        )
        if raise_on_error:
            raise DivergenceError(msg)
        return res

    sccs, comp_id = pc._tarjan_scc_iterative(adj)
    bottom_cids = pc._find_bottom_sccs(adj, sccs, comp_id)
    out_checks = tuple((prog.species_index[sp], sp, val) for sp, val in expected_outputs.items())

    # 1. Zero livelock: every bottom SCC must be a single deadlocked state.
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
        trace = pc._reconstruct_trace(parent_id, parent_rxn, best_live_sid)
        bad_dict = pc._tuple_to_dict(prog, id_to_state[best_live_sid])
        kind = "self-loop" if best_live_size == 1 else f"cycle of {best_live_size} states"
        msg = (
            f"CRN livelock detected for init={clean_init}: entered non-terminating "
            f"bottom SCC ({kind}) at state {bad_dict}"
        )
        res = ModelCheckResult(
            passed=False,
            mode="crn",
            init_state=clean_init,
            expected=expected_summary,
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

    # 2. 100% simultaneous confluence across all designated output species.
    best_wrong_sid: int | None = None
    for sid in terminal_sids:
        st = id_to_state[sid]
        if any(st[idx] != exp_val for idx, _, exp_val in out_checks):
            if best_wrong_sid is None or sid < best_wrong_sid:
                best_wrong_sid = sid

    if best_wrong_sid is not None:
        trace = pc._reconstruct_trace(parent_id, parent_rxn, best_wrong_sid)
        bad_st = id_to_state[best_wrong_sid]
        bad_dict = pc._tuple_to_dict(prog, bad_st)
        got_summary = ", ".join(f"{sp}={bad_st[idx]}" for idx, sp, _ in out_checks)
        msg = (
            f"CRN confluence violation for init={clean_init}: terminal state {bad_dict} "
            f"has ({got_summary}), expected ({expected_summary})"
        )
        res = ModelCheckResult(
            passed=False,
            mode="crn",
            init_state=clean_init,
            expected=expected_summary,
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
        expected=expected_summary,
        states_explored=len(id_to_state),
        num_sccs=len(sccs),
        num_bottom_sccs=len(bottom_cids),
        terminal_states=len(terminal_sids),
    )


# ---------------------------------------------------------------------------
# Task Dataclass & Input Grid Generators
# ---------------------------------------------------------------------------

ExpectedVal = str | int | dict[str, int]
CaseTuple = tuple[dict[str, int], ExpectedVal]


@dataclass(frozen=True)
class SynthTask:
    task_id: str
    title: str
    mode: Literal["crn", "population"]
    description: str
    input_species: tuple[str, ...]
    out_species: str | tuple[str, ...] | None
    max_species: int
    max_reactions: int
    grid_cases: tuple[CaseTuple, ...]
    held_out_cases: tuple[CaseTuple, ...] = ()

    @property
    def id(self) -> str:
        return self.task_id

    @property
    def all_cases(self) -> tuple[CaseTuple, ...]:
        return self.grid_cases + self.held_out_cases

    @property
    def required_species(self) -> tuple[str, ...]:
        req = list(self.input_species)
        if self.mode == "crn" and self.out_species is not None:
            outs = (
                (self.out_species,)
                if isinstance(self.out_species, str)
                else self.out_species
            )
            for sp in outs:
                if sp not in req:
                    req.append(sp)
        return tuple(req)


def _pop_ab_grid(max_total: int, pred: Any) -> tuple[CaseTuple, ...]:
    cases: list[CaseTuple] = []
    for total in range(1, max_total + 1):
        for a in range(total + 1):
            b = total - a
            cases.append(({"A": a, "B": b}, "YES" if pred(a, b) else "NO"))
    return tuple(cases)


def _pop_abc_grid(max_total: int, pred: Any) -> tuple[CaseTuple, ...]:
    cases: list[CaseTuple] = []
    for total in range(1, max_total + 1):
        for a in range(total + 1):
            for b in range(total - a + 1):
                c = total - a - b
                cases.append(
                    ({"A": a, "B": b, "C": c}, "YES" if pred(a, b, c) else "NO")
                )
    return tuple(cases)


def _pop_i_grid(min_n: int, max_n: int, pred: Any) -> tuple[CaseTuple, ...]:
    return tuple(
        ({"I": n}, "YES" if pred(n) else "NO")
        for n in range(min_n, max_n + 1)
    )


def _sort3_dict(a: int, b: int, c: int) -> dict[str, int]:
    lo, mid, hi = sorted((a, b, c))
    return {"LO": lo, "MID": mid, "HI": hi}


def _crn_3d_sort_grid(max_v: int) -> tuple[CaseTuple, ...]:
    return tuple(
        ({"A": a, "B": b, "C": c}, _sort3_dict(a, b, c))
        for a in range(max_v + 1)
        for b in range(max_v + 1)
        for c in range(max_v + 1)
    )


# ---------------------------------------------------------------------------
# 6 Escalated Synthesis Tasks (`pch01` .. `pch06`)
# ---------------------------------------------------------------------------

SYNTH_TASKS: tuple[SynthTask, ...] = (
    SynthTask(
        task_id="pch01_pop_exact_equality_5sp",
        title="Population Protocol: Exact Equality (a == b, <= 5 species)",
        mode="population",
        description=(
            "Write a **2-in/2-out Population Protocol** (`mode = population`) starting with "
            "`a` agents in `A` and `b` agents in `B` (`a + b >= 1`, ZERO initial leader, "
            "all other species `0`) that **stably computes** unanimous `YES` iff **`a == b`**, "
            "and unanimous `NO` iff **`a != b`** (both `a > b` and `a < b` MUST stabilize "
            "unanimously to `NO`!).\n\n"
            "- **Budgets**: `max_species = 5`, `max_reactions = 12`, EVERY reaction strictly 2-in/2-out.\n"
            "- **Required species**: `A`, `B` (and `output YES: ...; output NO: ...;` partitioning all species).\n"
            "- **Verification**: Exhaustive Tarjan-SCC bottom-SCC check over 100% of fair "
            "meeting schedules for all `(a, b)` with `1 <= a + b <= 8` (44 pairs) PLUS "
            "held-out larger unseen pairs `(5, 5), (5, 4), (4, 5), (6, 6), (6, 5), (5, 6)`.\n"
            "- **Pitfalls**: Beware both (1) oscillation when `a != b` and residual `A`/`B` fights "
            "a passive `YES` spread, and (2) premature `NO` absorption on `(2, 2)` if one cancelled "
            "pair gets flipped to `NO` before the remaining `A` and `B` finish cancelling!"
        ),
        input_species=("A", "B"),
        out_species=None,
        max_species=5,
        max_reactions=12,
        grid_cases=_pop_ab_grid(8, lambda a, b: a == b),
        held_out_cases=tuple(
            ({"A": a, "B": b}, "YES" if a == b else "NO")
            for a, b in ((5, 5), (5, 4), (4, 5), (6, 6), (6, 5), (5, 6))
        ),
    ),
    SynthTask(
        task_id="pch02_pop_exact_2a_eq_3b",
        title="Population Protocol: Exact Weighted Equality (2*a == 3*b)",
        mode="population",
        description=(
            "Write a **2-in/2-out Population Protocol** (`mode = population`) starting with "
            "`a` agents in `A` and `b` agents in `B` (`a + b >= 1`, all other species `0`) "
            "that **stably computes** unanimous `YES` iff **`2 * a == 3 * b`** (e.g. `(3, 2)` "
            "and `(6, 4)` -> `YES`), and unanimous `NO` iff **`2 * a != 3 * b`** (both "
            "`2*a > 3*b` such as `(2, 1), (5, 3)` AND `2*a < 3*b` such as `(1, 1), (3, 4)` -> `NO`)!\n\n"
            "- **Budgets**: `max_species = 8`, `max_reactions = 32`, EVERY reaction strictly 2-in/2-out.\n"
            "- **Required species**: `A`, `B` (with `output YES/NO` partitioning all species).\n"
            "- **Verification**: Exhaustive Tarjan-SCC bottom-SCC check over 100% of fair "
            "meeting schedules for all `(a, b)` with `1 <= a + b <= 7` (35 pairs) PLUS "
            "held-out unseen pairs `(6, 4), (5, 3), (3, 4), (6, 3), (5, 4)`.\n"
            "- **Pitfalls**: Asymmetric weights `+2` vs `-3` require partial-debt intermediates "
            "whose cancellation must conserve `2*a - 3*b` with zero deadlock AND guarantee "
            "exact `YES` stabilization iff total residue reaches `0` (with zero oscillation when `2*a != 3*b`)."
        ),
        input_species=("A", "B"),
        out_species=None,
        max_species=8,
        max_reactions=32,
        grid_cases=_pop_ab_grid(7, lambda a, b: 2 * a == 3 * b),
        held_out_cases=tuple(
            ({"A": a, "B": b}, "YES" if 2 * a == 3 * b else "NO")
            for a, b in ((6, 4), (5, 3), (3, 4), (6, 3), (5, 4))
        ),
    ),
    SynthTask(
        task_id="pch03_pop_3var_sum_gt_2c",
        title="Population Protocol: 3-Variable Linear Threshold (a + b > 2*c)",
        mode="population",
        description=(
            "Write a **2-in/2-out Population Protocol** (`mode = population`) on **three** "
            "input species starting with `a` agents in `A`, `b` in `B`, and `c` in `C` "
            "(`a + b + c >= 1`, all other species `0`) that **stably computes** unanimous `YES` "
            "iff **`a + b > 2 * c`** (strict inequality!), and unanimous `NO` iff **`a + b <= 2 * c`** "
            "(in particular, exact ties like `(2, 0, 1)`, `(1, 1, 1)`, `(2, 2, 2)` MUST stabilize "
            "unanimously to `NO`!).\n\n"
            "- **Budgets**: `max_species = 7`, `max_reactions = 24`, EVERY reaction strictly 2-in/2-out.\n"
            "- **Required species**: `A`, `B`, `C` (with `output YES/NO` partitioning all species).\n"
            "- **Verification**: Exhaustive Tarjan-SCC bottom-SCC check over 100% of fair "
            "meeting schedules for all `(a, b, c)` with `1 <= a + b + c <= 5` (55 triples) PLUS "
            "held-out unseen triples `(2, 2, 2), (3, 2, 2), (2, 1, 1), (3, 1, 2), (4, 1, 2), (2, 2, 3)`."
        ),
        input_species=("A", "B", "C"),
        out_species=None,
        max_species=7,
        max_reactions=24,
        grid_cases=_pop_abc_grid(5, lambda a, b, c: a + b > 2 * c),
        held_out_cases=tuple(
            ({"A": a, "B": b, "C": c}, "YES" if a + b > 2 * c else "NO")
            for a, b, c in ((2, 2, 2), (3, 2, 2), (2, 1, 1), (3, 1, 2), (4, 1, 2), (2, 2, 3))
        ),
    ),
    SynthTask(
        task_id="pch04_pop_mod5_eq_2",
        title="Population Protocol: Leaderless Size Predicate (n % 5 == 2)",
        mode="population",
        description=(
            "Write a **2-in/2-out Population Protocol** (`mode = population`) starting with "
            "`n` **identical** agents all in initial species `I` (`n >= 1`, ZERO initial leader!) "
            "that **stably computes** unanimous `YES` iff **`n % 5 == 2`** (`n in {2, 7, 12, 17, ...}`), "
            "and unanimous `NO` otherwise (`n % 5 in {0, 1, 3, 4}`).\n\n"
            "- **Budgets**: `max_species = 7`, `max_reactions = 30`, EVERY reaction strictly 2-in/2-out.\n"
            "- **Required species**: `I` (with `output YES/NO` partitioning all species).\n"
            "- **Verification**: Exhaustive Tarjan-SCC bottom-SCC check over 100% of fair "
            "meeting schedules for all `1 <= n <= 13` PLUS held-out unseen `n in {14, 15, 17}`.\n"
            "- **Pitfalls**: With ZERO initial leader and tight `max_species = 7`, your protocol "
            "must simultaneously elect a unique leader, maintain exact residue mod 5 across every "
            "leader-leader merge, and broadcast the final leader's verdict to all followers without "
            "corrupting `n = 1` (`NO`) or `n = 2` (`YES`)!"
        ),
        input_species=("I",),
        out_species=None,
        max_species=7,
        max_reactions=30,
        grid_cases=_pop_i_grid(1, 13, lambda n: n % 5 == 2),
        held_out_cases=tuple(
            ({"I": n}, "YES" if n % 5 == 2 else "NO") for n in (14, 15, 17)
        ),
    ),
    SynthTask(
        task_id="pch05_pop_3color_strict_plurality",
        title="Population Protocol: 3-Color Strict Plurality (a > b AND a > c)",
        mode="population",
        description=(
            "Write a **2-in/2-out Population Protocol** (`mode = population`) on **three** "
            "input species starting with `a` agents in `A`, `b` in `B`, and `c` in `C` "
            "(`a + b + c >= 1`, all other species `0`) that **stably computes** unanimous `YES` "
            "iff **`a > b AND a > c`** (strict Red plurality over BOTH Green and Blue "
            "simultaneously!), and unanimous `NO` iff **`a <= b OR a <= c`** (any tie with "
            "either `B` or `C`, e.g. `(2, 2, 0)`, `(2, 0, 2)`, `(1, 1, 1)`, `(2, 2, 1)`, MUST "
            "stabilize unanimously to `NO`!).\n\n"
            "- **Budgets**: `max_species = 10`, `max_reactions = 36`, EVERY reaction strictly 2-in/2-out "
            "(NO fan-out! Every reaction consumes 2 agents and produces 2 agents).\n"
            "- **Required species**: `A`, `B`, `C` (with `output YES/NO` partitioning all species).\n"
            "- **Verification**: Exhaustive Tarjan-SCC bottom-SCC check over 100% of fair "
            "meeting schedules for all `(a, b, c)` with `1 <= a + b + c <= 5` (55 triples) PLUS "
            "held-out larger unseen triples `(3, 2, 1), (3, 2, 2), (2, 2, 2), (4, 2, 0), (3, 3, 0)`.\n"
            "- **Pitfalls**: Simply cancelling `A + B` destroys `A` so it can no longer compare "
            "against `C`! You must track joint 2D surplus `(a - b, a - c)` while ensuring partial "
            "residuals (e.g., `a = 3, b = 2, c = 0` vs `a = 2, b = 2, c = 0`) reach unanimous "
            "consensus without oscillation."
        ),
        input_species=("A", "B", "C"),
        out_species=None,
        max_species=10,
        max_reactions=36,
        grid_cases=_pop_abc_grid(5, lambda a, b, c: a > b and a > c),
        held_out_cases=tuple(
            ({"A": a, "B": b, "C": c}, "YES" if (a > b and a > c) else "NO")
            for a, b, c in ((3, 2, 1), (3, 2, 2), (2, 2, 2), (4, 2, 0), (3, 3, 0))
        ),
    ),
    SynthTask(
        task_id="pch06_crn_3way_sort_simultaneous",
        title="Rate-Independent CRN: Simultaneous 3-Way Sort (LO, MID, HI)",
        mode="crn",
        description=(
            "Write a **Rate-Independent Terminating CRN** (`mode = crn`) starting with "
            "`a` molecules of `A`, `b` of `B`, and `c` of `C` (all other species initially `0`) "
            "that terminates with **zero divergence**, **zero livelock**, and **100% confluence** "
            "across EVERY possible reaction firing order, **SIMULTANEOUSLY** producing ALL THREE "
            "sorted order statistics in three designated output species:\n\n"
            "  - `LO  = min(a, b, c)`\n"
            "  - `MID = median(a, b, c)`\n"
            "  - `HI  = max(a, b, c)`\n\n"
            "with **ZERO zero-tests**! (Other auxiliary/waste species may remain nonzero at "
            "termination, as long as NO reaction is enabled and `(LO, MID, HI) == sort(a, b, c)` "
            "in 100% of terminal states.)\n\n"
            "- **Budgets**: `max_species = 14`, `max_reactions = 16`, each reaction `1 <= LHS <= 3`, `0 <= RHS <= 3`.\n"
            "- **Required species**: `A`, `B`, `C`, `LO`, `MID`, `HI`.\n"
            "- **Verification**: Exhaustively model-checked over 100% of firing schedules for all "
            "`(a, b, c) in {0..3}^3` (64 triples) PLUS held-out larger unseen triples "
            "`(4, 2, 1), (4, 4, 2), (3, 0, 4)`.\n"
            "- **Pitfalls**: Beware both pairwise-cancellation deadlocks on `(1, 1, 1)` / `(1, 2, 1)` / `(2, 2, 2)` "
            "AND downstream race conditions between cascaded comparators!"
        ),
        input_species=("A", "B", "C"),
        out_species=("LO", "MID", "HI"),
        max_species=14,
        max_reactions=16,
        grid_cases=_crn_3d_sort_grid(3),
        held_out_cases=tuple(
            ({"A": a, "B": b, "C": c}, _sort3_dict(a, b, c))
            for a, b, c in ((4, 2, 1), (4, 4, 2), (3, 0, 4))
        ),
    ),
)

SYNTH_TASKS_BY_ID: dict[str, SynthTask] = {t.task_id: t for t in SYNTH_TASKS}


# ---------------------------------------------------------------------------
# Reference Solutions (All 6 Hard Synthesis Tasks)
# ---------------------------------------------------------------------------

REFERENCE_SOLUTIONS: dict[str, str] = {
    "pch01_pop_exact_equality_5sp": """\
// Exact equality a == b in 4 species (<= 5) and 4 reactions (<= 12).
// Every A + B cancellation produces two YES tokens (Y). Any unmatched A or B
// permanently persists and converts all Y -> N; when a == b, the final A + B
// cancellation leaves zero A/B and at least two Y, which convert all N -> Y.
species A, B, Y, N;
output YES: Y;
output NO: A, B, N;
reactions {
    A + B -> Y + Y;
    A + Y -> A + N;
    B + Y -> B + N;
    Y + N -> Y + Y;
}
""",
    "pch02_pop_exact_2a_eq_3b": """\
// Exact weighted equality 2*a == 3*b in 7 species (<= 8) and 12 reactions (<= 32).
// Weights: A=+2, P1=+1, B=-3, M2=-2, M1=-1, ZY=0 (YES), ZN=0 (NO).
// Every pos-neg reaction conserves sum(weight) = 2*a - 3*b and strictly reduces
// sum(|weight|). Exact cancellations (+2 + -2, +1 + -1) emit ZY + ZY; any
// surviving nonzero token drives all ZY -> ZN; when weight == 0, the final
// cancellation leaves zero nonzero tokens and >= 2 ZY, spreading ZY over ZN.
species A, B, P1, M1, M2, ZY, ZN;
output YES: ZY;
output NO: A, B, P1, M1, M2, ZN;
reactions {
    A + B -> M1 + ZN;
    A + M2 -> ZY + ZY;
    A + M1 -> P1 + ZN;
    P1 + B -> M2 + ZN;
    P1 + M2 -> M1 + ZN;
    P1 + M1 -> ZY + ZY;
    A + ZY -> A + ZN;
    P1 + ZY -> P1 + ZN;
    B + ZY -> B + ZN;
    M2 + ZY -> M2 + ZN;
    M1 + ZY -> M1 + ZN;
    ZY + ZN -> ZY + ZY;
}
""",
    "pch03_pop_3var_sum_gt_2c": """\
// 3-variable linear threshold a + b > 2*c in 6 species (<= 7) and 9 reactions (<= 24).
// Weights: A=+1 (YES), B=+1 (YES), C=-2 (NO), M1=-1 (NO), PY=0 (YES), PN=0 (NO).
// Ties (a + b == 2*c) cancel all active tokens into PN and break passive ties to NO.
species A, B, C, M1, PY, PN;
output YES: A, B, PY;
output NO: C, M1, PN;
reactions {
    A + C -> M1 + PN;
    B + C -> M1 + PN;
    A + M1 -> PN + PN;
    B + M1 -> PN + PN;
    A + PN -> A + PY;
    B + PN -> B + PY;
    C + PY -> C + PN;
    M1 + PY -> M1 + PN;
    PY + PN -> PN + PN;
}
""",
    "pch04_pop_mod5_eq_2": """\
// Leaderless n % 5 == 2 in 7 species (<= 7) and 20 reactions (<= 30).
// Leader species: I (1 mod 5), L2 (2 mod 5, YES), L3 (3), L4 (4), L0 (0).
// Every pairwise leader merge sums residues mod 5 and converts one agent to a follower
// (PY/PN). Once a single leader survives, it broadcasts its exact verdict to all followers.
species I, L2, L3, L4, L0, PY, PN;
output YES: L2, PY;
output NO: I, L3, L4, L0, PN;
reactions {
    I + I -> L2 + PY;
    I + L2 -> L3 + PN;
    I + L3 -> L4 + PN;
    I + L4 -> L0 + PN;
    I + L0 -> I + PN;
    L2 + L2 -> L4 + PN;
    L2 + L3 -> L0 + PN;
    L2 + L4 -> I + PN;
    L2 + L0 -> L2 + PY;
    L3 + L3 -> I + PN;
    L3 + L4 -> L2 + PY;
    L3 + L0 -> L3 + PN;
    L4 + L4 -> L3 + PN;
    L4 + L0 -> L4 + PN;
    L0 + L0 -> L0 + PN;
    L2 + PN -> L2 + PY;
    I + PY -> I + PN;
    L3 + PY -> L3 + PN;
    L4 + PY -> L4 + PN;
    L0 + PY -> L0 + PN;
}
""",
    "pch05_pop_3color_strict_plurality": """\
// 3-color strict plurality (a > b AND a > c) in 9 species (<= 10) and 24 reactions (<= 36).
// 2D conserved surplus vectors (a - b, a - c):
//   A = (+1, +1), AB_{Y,N} = (0, +1), AC_{Y,N} = (+1, 0),
//   B = (-1, 0), C = (0, -1), Z{Y,N} = (0, 0).
// Cancellation + recombination (AB + AC -> A + ZY) guarantees A >= 1 persists forever
// iff (a > b AND a > c). When A persists, A turns all AB_N, AC_N, ZN into YES states;
// when a <= b OR a <= c, all A eventually disappear while emitting NO tokens that
// dominate all passive/residual YES opinions without oscillation.
species A, B, C, AB_Y, AB_N, AC_Y, AC_N, ZY, ZN;
output YES: A, AB_Y, AC_Y, ZY;
output NO: B, C, AB_N, AC_N, ZN;
reactions {
    A + B -> AB_N + ZN;
    A + C -> AC_N + ZN;
    AB_N + C -> ZN + ZN;
    AB_Y + C -> ZN + ZN;
    AC_N + B -> ZN + ZN;
    AC_Y + B -> ZN + ZN;
    AB_N + AC_N -> A + ZY;
    AB_N + AC_Y -> A + ZY;
    AB_Y + AC_N -> A + ZY;
    AB_Y + AC_Y -> A + ZY;
    A + AB_N -> A + AB_Y;
    A + AC_N -> A + AC_Y;
    A + ZN -> A + ZY;
    B + AB_Y -> B + AB_N;
    B + ZY -> B + ZN;
    C + AC_Y -> C + AC_N;
    C + ZY -> C + ZN;
    AB_N + AB_Y -> AB_N + AB_N;
    AB_N + ZY -> AB_N + ZN;
    AC_N + AC_Y -> AC_N + AC_N;
    AC_N + ZY -> AC_N + ZN;
    ZN + AB_Y -> ZN + AB_N;
    ZN + AC_Y -> ZN + AC_N;
    ZN + ZY -> ZN + ZN;
}
""",
    "pch06_crn_3way_sort_simultaneous": """\
// Simultaneous 3-way sorting CRN in 12 species (<= 14) and 12 reactions (<= 16).
// Exact invariants at every reachable state:
//   HI  == A1 + B1 + C1 + Pab + Pbc + Pac + LO
//   MID == Pab + Pbc + Pac + LO
//   A + A1 + Pab + Pac + LO == a,  B + B1 + Pab + Pbc + LO == b,  C + C1 + Pbc + Pac + LO == c
// Strictly decreasing Lyapunov potential guarantees acyclic termination with at most
// one remaining single matching at most one remaining pair, yielding simultaneously:
//   LO = min(a, b, c),  MID = median(a, b, c),  HI = max(a, b, c).
species A, B, C, A1, B1, C1, Pab, Pbc, Pac, LO, MID, HI;
reactions {
    A -> HI + A1;
    B -> HI + B1;
    C -> HI + C1;
    A1 + B1 + HI -> Pab + MID;
    B1 + C1 + HI -> Pbc + MID;
    A1 + C1 + HI -> Pac + MID;
    Pab + C1 + HI -> LO;
    Pbc + A1 + HI -> LO;
    Pac + B1 + HI -> LO;
    Pab + Pbc + MID -> LO + B1;
    Pbc + Pac + MID -> LO + C1;
    Pac + Pab + MID -> LO + A1;
}
""",
}


# ---------------------------------------------------------------------------
# Lookup, Prompt Builder, Evaluator & Full Suite Self-Verification
# ---------------------------------------------------------------------------


def get_synth_task(task_id: str) -> SynthTask:
    """Return a PotetoChem-Hard SynthTask by ID."""
    if task_id not in SYNTH_TASKS_BY_ID:
        raise KeyError(f"Unknown PotetoChem-Hard synthesis task_id: {task_id!r}")
    return SYNTH_TASKS_BY_ID[task_id]


def build_synth_prompt(task: SynthTask) -> str:
    """Build a self-contained synthesis prompt including the 1-page PotetoChem spec."""
    mode_label = (
        "Rate-Independent Terminating CRN (`mode = crn`)"
        if task.mode == "crn"
        else "2-in/2-out Population Protocol (`mode = population`)"
    )
    return (
        f"{POTETOCHEM_SPEC}\n\n"
        f"## Synthesis Task: {task.title} (`{task.task_id}`)\n\n"
        f"**Mode**: {mode_label}\n\n"
        f"{task.description}\n\n"
        "Output ONLY valid PotetoChem source code inside a single fenced code block "
        "(```potetochem ... ```). Do not include extra commentary outside the code block."
    )


def evaluate_synth(
    task_id: str,
    source: str,
    *,
    include_hidden: bool = True,
    max_states: int = 60_000,
) -> dict[str, Any]:
    """Evaluate a candidate PotetoChem program via exhaustive multiset-BFS + Tarjan-SCC."""
    task = get_synth_task(task_id)
    cases = task.all_cases if include_hidden else task.grid_cases
    t0 = time.perf_counter()

    single_out = task.out_species if isinstance(task.out_species, str) else None
    try:
        prog: ChemProgram = validate_program(
            source,
            mode=task.mode,
            max_species=task.max_species,
            max_reactions=task.max_reactions,
            required_species=task.required_species,
            out_species=single_out,
        )
    except PotetoChemParseError as exc:
        return {
            "task_id": task_id,
            "passed": False,
            "error_type": "PotetoChemParseError",
            "error": str(exc),
            "cases_passed": 0,
            "cases_total": len(cases),
            "states_explored": 0,
            "num_species": None,
            "num_reactions": None,
            "failed_case": None,
            "counterexample_trace": None,
            "counterexample_state": None,
            "elapsed_sec": time.perf_counter() - t0,
        }
    except PotetoChemBudgetError as exc:
        return {
            "task_id": task_id,
            "passed": False,
            "error_type": "PotetoChemBudgetError",
            "error": str(exc),
            "cases_passed": 0,
            "cases_total": len(cases),
            "states_explored": 0,
            "num_species": None,
            "num_reactions": None,
            "failed_case": None,
            "counterexample_trace": None,
            "counterexample_state": None,
            "elapsed_sec": time.perf_counter() - t0,
        }
    except PotetoChemError as exc:
        return {
            "task_id": task_id,
            "passed": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "cases_passed": 0,
            "cases_total": len(cases),
            "states_explored": 0,
            "num_species": None,
            "num_reactions": None,
            "failed_case": None,
            "counterexample_trace": None,
            "counterexample_state": None,
            "elapsed_sec": time.perf_counter() - t0,
        }

    total_states = 0
    cases_passed = 0

    for init_counts, expected in cases:
        if task.mode == "crn":
            if isinstance(expected, dict):
                res: ModelCheckResult = model_check_crn_multi(
                    prog,
                    init_counts,
                    expected,
                    max_states=max_states,
                )
            else:
                assert single_out is not None and isinstance(expected, int)
                res = model_check_crn(
                    prog,
                    init_counts,
                    single_out,
                    expected,
                    max_states=max_states,
                )
        else:
            assert isinstance(expected, str)
            res = model_check_population(
                prog,
                init_counts,
                expected,
                max_states=max_states,
            )

        total_states += res.states_explored
        if not res.passed:
            return {
                "task_id": task_id,
                "passed": False,
                "error_type": res.violation_type,
                "error": res.violation_message,
                "cases_passed": cases_passed,
                "cases_total": len(cases),
                "states_explored": total_states,
                "num_species": len(prog.species),
                "num_reactions": len(prog.reactions),
                "failed_case": {"init": dict(init_counts), "expected": expected},
                "counterexample_trace": res.counterexample_trace,
                "counterexample_state": res.counterexample_state,
                "elapsed_sec": time.perf_counter() - t0,
            }
        cases_passed += 1

    return {
        "task_id": task_id,
        "passed": True,
        "error_type": None,
        "error": None,
        "cases_passed": cases_passed,
        "cases_total": len(cases),
        "states_explored": total_states,
        "num_species": len(prog.species),
        "num_reactions": len(prog.reactions),
        "failed_case": None,
        "counterexample_trace": None,
        "counterexample_state": None,
        "elapsed_sec": time.perf_counter() - t0,
    }


def verify_all(max_states: int = 60_000) -> dict[str, Any]:
    """Verify all 6 PotetoChem-Hard synthesis reference solutions over 100% of schedules."""
    t0 = time.perf_counter()
    synth_results: dict[str, dict[str, Any]] = {}
    for task in SYNTH_TASKS:
        synth_results[task.task_id] = evaluate_synth(
            task.task_id,
            REFERENCE_SOLUTIONS[task.task_id],
            include_hidden=True,
            max_states=max_states,
        )
    all_passed = all(r["passed"] for r in synth_results.values())
    return {
        "all_passed": all_passed,
        "synth": synth_results,
        "elapsed_sec": time.perf_counter() - t0,
    }


__all__ = [
    "LANGUAGE_NAME",
    "POTETOCHEM_SPEC",
    "LANGUAGE_SPEC",
    "SynthTask",
    "SYNTH_TASKS",
    "SYNTH_TASKS_BY_ID",
    "REFERENCE_SOLUTIONS",
    "model_check_crn_multi",
    "get_synth_task",
    "build_synth_prompt",
    "evaluate_synth",
    "verify_all",
]


if __name__ == "__main__":
    summary = verify_all()
    print(
        f"PotetoChem-Hard verify_all(): all_passed={summary['all_passed']} "
        f"({summary['elapsed_sec']:.3f}s)"
    )
    for tid, res in summary["synth"].items():
        print(
            f"  [SYNTH] {tid:40s} passed={res['passed']} "
            f"cases={res['cases_passed']:2d}/{res['cases_total']:2d} "
            f"sp={res['num_species']} rxn={res['num_reactions']} "
            f"states={res['states_explored']:5d} dt={res['elapsed_sec']:.3f}s "
            f"err={res['error']}"
        )
    sys.exit(0 if summary["all_passed"] else 1)
