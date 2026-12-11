"""Study 02 Final Benchmark Suite (`FrontierLang-Bench`) + Matched Python Controls.

Defines:
  - The canonical **32-task, 4-pillar OOD `FrontierLang-Bench` suite**
    (`FRONTIER_MANIFEST`, 8 tasks per pillar):
      1. `markov`     — PotetoMarkov (ordered priority string rewriting)
      2. `ca_sync`    — PotetoCA-Sync (1D synchronous lockstep cellular automata)
      3. `grid2d`     — PotetoGrid2D (2D toroidal spatial instruction-pointer grid)
      4. `deep_trace` — PotetoThon-Deep-XXL (long-horizon non-local semantics tracing)
  - The canonical **22-task Matched Python Algorithmic Control suite**
    (`PYTHON_CONTROL_TASKS`), pairing every one of the 8 `markov` tasks, all 8
    `grid2d` tasks, and the 6 fixed-point `ca_sync` tasks with pure Python 3
    algorithmic specifications sharing the EXACT `public_tests` and
    `hidden_tests` of their OOD counterparts.

All 32 OOD task objects, prompts, and evaluators are imported and delegated
directly from the verified candidate modules and `harness.screener.load_candidate_items`
with zero task duplication.
"""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from harness.screener import load_candidate_items
from languages import potetothon_deep as ptd
from languages import python_eval as py_eval

# ---------------------------------------------------------------------------
# Pillar definitions & 32-Task Core OOD Manifest
# ---------------------------------------------------------------------------

CORE_PILLARS: tuple[str, ...] = ("markov", "ca_sync", "grid2d", "deep_trace")
ALL_PILLARS: tuple[str, ...] = (*CORE_PILLARS, "python_ctrl")

PILLAR_DISPLAY_NAMES: dict[str, str] = {
    "markov": "PotetoMarkov",
    "ca_sync": "PotetoCA-Sync",
    "grid2d": "PotetoGrid2D",
    "deep_trace": "PotetoThon-Deep-XXL",
    "python_ctrl": "Python 3 Control",
}

FRONTIER_MANIFEST: dict[str, tuple[tuple[str, str], ...]] = {
    "markov": (
        ("cand_h_markov", "mk05_unary_divmod"),
        ("cand_k_markov_hard", "k01_copy_language_ww"),
        ("cand_k_markov_hard", "k02_binary_mul"),
        ("cand_k_markov_hard", "k03_sort_binary_blocks"),
        ("cand_k_markov_hard", "k05_unary_expr_eval"),
        ("cand_o_markov_ultra", "u06_roman_to_binary"),
        ("cand_o_markov_ultra", "u01_sort_words_lex"),
        ("cand_o_markov_ultra", "u04_binary_infix_eval"),
    ),
    "ca_sync": (
        ("cand_n_ca1d", "ca05_balanced_parens_ca"),
        ("cand_n_ca1d", "ca04_majority_vote"),
        ("cand_r_ca_sync", "sync03_power_of_two_len"),
        ("cand_r_ca_sync", "sync02_exact_trisection"),
        ("cand_r_ca_sync", "sync05_prime_length_ca"),
        ("cand_r_ca_sync", "sync06_anbncn_realtime"),
        ("cand_r_ca_sync", "sync01_firing_squad_fssp"),
        ("cand_r_ca_sync", "sync04_generalized_fssp"),
    ),
    "grid2d": (
        ("cand_j_grid2d_hard", "j04_life_step_2d"),
        ("cand_j_grid2d_hard", "j03_bfs_shortest_path"),
        ("cand_p_grid2d_ultra", "gu01_dijkstra_weighted"),
        ("cand_p_grid2d_ultra", "gu04_edit_distance_dp"),
        ("cand_p_grid2d_ultra", "gu02_toposort_lex_min"),
        ("cand_p_grid2d_ultra", "gu05_comp_sizes_sorted"),
        ("cand_p_grid2d_ultra", "gu03_infix_expr_eval"),
        ("cand_p_grid2d_ultra", "gu06_n_queens_blocked"),
    ),
    "deep_trace": (
        ("cand_i_deep_trace_xl", "btx04_state_machine_bytecode"),
        ("cand_i_deep_trace_xl", "btx06_grand_gauntlet_xl"),
        ("cand_q_deep_trace_xxl", "btxx04_bytecode_vm_xxl"),
        ("cand_q_deep_trace_xxl", "btxx05_mutual_coroutine_sim"),
        ("cand_q_deep_trace_xxl", "btxx02_recursive_dynamic_ledger"),
        ("cand_q_deep_trace_xxl", "btxx01_triple_thunk_cascade"),
        ("cand_q_deep_trace_xxl", "btxx06_ultimate_gauntlet_xxl"),
        ("cand_q_deep_trace_xxl", "btxx03_matrix_jensen_sweeper"),
    ),
}

_CANDIDATE_MODULE_CACHE: dict[str, Any] = {}


def _get_candidate_module(candidate_id: str) -> Any:
    mod = _CANDIDATE_MODULE_CACHE.get(candidate_id)
    if mod is None:
        mod = importlib.import_module(f"candidates.{candidate_id}")
        _CANDIDATE_MODULE_CACHE[candidate_id] = mod
    return mod


def get_ood_task(candidate_id: str, task_id: str) -> Any:
    """Return the exact original task object from its verified candidate module."""
    return _get_candidate_module(candidate_id).get_task(task_id)


# ---------------------------------------------------------------------------
# 22 Matched Python Algorithmic Control Tasks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PythonControlTask:
    """Pure Python 3 algorithmic control paired 1-to-1 with an OOD synthesis task."""

    id: str
    paired_pillar: str
    paired_candidate: str
    paired_task_id: str
    title: str
    param_name: str
    description: str
    public_tests: tuple[tuple[tuple[Any, ...], Any], ...]
    hidden_tests: tuple[tuple[tuple[Any, ...], Any], ...]
    reference_solution: str

    @property
    def all_tests(self) -> tuple[tuple[tuple[Any, ...], Any], ...]:
        return self.public_tests + self.hidden_tests


def _make_control(
    *,
    paired_pillar: str,
    paired_candidate: str,
    paired_task_id: str,
    title: str,
    param_name: str,
    description: str,
    reference_solution: str,
) -> PythonControlTask:
    paired = get_ood_task(paired_candidate, paired_task_id)
    return PythonControlTask(
        id=f"py__{paired_task_id}",
        paired_pillar=paired_pillar,
        paired_candidate=paired_candidate,
        paired_task_id=paired_task_id,
        title=title,
        param_name=param_name,
        description=description,
        public_tests=paired.public_tests,
        hidden_tests=paired.hidden_tests,
        reference_solution=reference_solution,
    )


PYTHON_CONTROL_TASKS: list[PythonControlTask] = [
    # ---- Paired with Pillar 1: markov (8 tasks, s: str -> str) ----
    _make_control(
        paired_pillar="markov",
        paired_candidate="cand_h_markov",
        paired_task_id="mk05_unary_divmod",
        title="Unary Division with Remainder (A/B -> QrR)",
        param_name="s",
        description=(
            "Given a string `s` of the form `\"A/B\"`, where `A` consists of 0 or more `'1'`s "
            "and `B` consists of 1 or more `'1'`s, compute integer division and remainder in "
            "unary and return the string `\"QrR\"`, where `Q` is `len(A) // len(B)` copies "
            "of `'1'` and `R` is `len(A) % len(B)` copies of `'1'`."
        ),
        reference_solution="""\
def solve(s: str) -> str:
    a, b = s.split("/")
    q, r = divmod(len(a), len(b))
    return "1" * q + "r" + "1" * r
""",
    ),
    _make_control(
        paired_pillar="markov",
        paired_candidate="cand_k_markov_hard",
        paired_task_id="k01_copy_language_ww",
        title="Copy Language Recognizer (ww over {a, b})",
        param_name="s",
        description=(
            "Given a string `s` consisting only of characters `'a'` and `'b'` (length 0 to 14, "
            "including `\"\"`), return `\"1\"` if and only if `s` has the exact form `w + w` "
            "for some string `w` over `{'a', 'b'}` (for example `\"\"`, `\"aa\"`, `\"abab\"`, "
            "`\"abbabb\"` -> `\"1\"`; `\"a\"`, `\"ab\"`, `\"abba\"`, `\"abaab\"` -> `\"0\"`), "
            "and return `\"0\"` otherwise."
        ),
        reference_solution="""\
def solve(s: str) -> str:
    n = len(s)
    if n % 2 != 0:
        return "0"
    half = n // 2
    return "1" if s[:half] == s[half:] else "0"
""",
    ),
    _make_control(
        paired_pillar="markov",
        paired_candidate="cand_k_markov_hard",
        paired_task_id="k02_binary_mul",
        title="Binary Multiplication (X*Y)",
        param_name="s",
        description=(
            "Given a string `s` of the form `\"X*Y\"`, where `X` and `Y` are non-empty "
            "canonical unsigned binary numbers over `{'0', '1'}` without leading zeros "
            "(except `\"0\"` itself, up to 6 bits each), return their exact product `X * Y` "
            "as a canonical unsigned binary string with no leading zeros (except `\"0\"`)."
        ),
        reference_solution="""\
def solve(s: str) -> str:
    x_str, y_str = s.split("*")
    return bin(int(x_str, 2) * int(y_str, 2))[2:]
""",
    ),
    _make_control(
        paired_pillar="markov",
        paired_candidate="cand_k_markov_hard",
        paired_task_id="k03_sort_binary_blocks",
        title="Sort Pipe-Separated Binary Numbers",
        param_name="s",
        description=(
            "Given a string `s` of 1 to 5 non-empty canonical unsigned binary numbers over "
            "`{'0', '1'}` (no leading zeros except `\"0\"`, up to 5 bits each) separated by "
            "`'|'`, return a string containing those binary numbers sorted in ascending "
            "numerical order, separated by `'|'` and preserving duplicates."
        ),
        reference_solution="""\
def solve(s: str) -> str:
    parts = s.split("|")
    parts.sort(key=lambda b: int(b, 2))
    return "|".join(parts)
""",
    ),
    _make_control(
        paired_pillar="markov",
        paired_candidate="cand_k_markov_hard",
        paired_task_id="k05_unary_expr_eval",
        title="Parenthesized Unary Arithmetic Evaluator",
        param_name="s",
        description=(
            "Given a valid parenthesized unary arithmetic expression `s` over `'1'`, `'+'`, "
            "`'*'`, `'('`, and `')'`, where every operand is a non-empty unary positive "
            "integer (`\"1\"` = 1, `\"11\"` = 2, `\"111\"` = 3, ...), `'*'` has higher "
            "precedence than `'+'`, parentheses may nest arbitrarily, and the final value is "
            "at most 40, return the exact result in unary (a string of `'1'`s whose length "
            "equals the expression's integer value)."
        ),
        reference_solution="""\
def solve(s: str) -> str:
    tokens: list[int | str] = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] == "1":
            j = i
            while j < n and s[j] == "1":
                j += 1
            tokens.append(j - i)
            i = j
        else:
            tokens.append(s[i])
            i += 1

    pos = 0

    def parse_expr() -> int:
        nonlocal pos
        val = parse_term()
        while pos < len(tokens) and tokens[pos] == "+":
            pos += 1
            val += parse_term()
        return val

    def parse_term() -> int:
        nonlocal pos
        val = parse_factor()
        while pos < len(tokens) and tokens[pos] == "*":
            pos += 1
            val *= parse_factor()
        return val

    def parse_factor() -> int:
        nonlocal pos
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            val = parse_expr()
            pos += 1
            return val
        pos += 1
        return int(tok)

    return "1" * parse_expr()
""",
    ),
    _make_control(
        paired_pillar="markov",
        paired_candidate="cand_o_markov_ultra",
        paired_task_id="u06_roman_to_binary",
        title="Subtractive Roman Numeral (1..99) to Binary",
        param_name="s",
        description=(
            "Given a valid standard Roman numeral string `s` representing an integer "
            "`1 <= N <= 99` using symbols `'I'`, `'V'`, `'X'`, `'L'`, `'C'` including all "
            "standard subtractive pairs (`IV=4`, `IX=9`, `XL=40`, `XC=90`; e.g., `\"XIV\"` "
            "-> `\"1110\"`, `\"XLII\"` -> `\"101010\"`, `\"XCIX\"` -> `\"1100011\"`), "
            "return its exact canonical unsigned binary representation."
        ),
        reference_solution="""\
def solve(s: str) -> str:
    vals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
    total = 0
    for i, ch in enumerate(s):
        v = vals[ch]
        if i + 1 < len(s) and v < vals[s[i + 1]]:
            total -= v
        else:
            total += v
    return bin(total)[2:]
""",
    ),
    _make_control(
        paired_pillar="markov",
        paired_candidate="cand_o_markov_ultra",
        paired_task_id="u01_sort_words_lex",
        title="Lexicographical Sort of Pipe-Separated Words over {a, b, c}",
        param_name="s",
        description=(
            "Given a string `s` of 1 to 5 non-empty lowercase words over `{'a', 'b', 'c'}` "
            "(each of length 1 to 5) separated by `'|'` (for example `\"cab|ab|ca|a|ba\"`), "
            "return the words sorted in standard lexicographical (dictionary) order "
            "(`\"a\" < \"ab\" < \"aba\" < \"b\" < \"ba\" < \"ca\" < \"cab\"`), separated by "
            "`'|'` and preserving duplicates."
        ),
        reference_solution="""\
def solve(s: str) -> str:
    return "|".join(sorted(s.split("|")))
""",
    ),
    _make_control(
        paired_pillar="markov",
        paired_candidate="cand_o_markov_ultra",
        paired_task_id="u04_binary_infix_eval",
        title="Parenthesized Binary Infix Arithmetic Evaluator",
        param_name="s",
        description=(
            "Given a valid parenthesized binary arithmetic expression `s` over canonical "
            "unsigned binary integers (`'0'`/`'1'`), `'+'`, `'*'`, `'('`, and `')'`, where "
            "`'*'` has higher precedence than `'+'`, parentheses may nest arbitrarily, and "
            "the final output is at most 7 bits (for example `\"(101+11)*10+1\"` -> "
            "`\"10001\"`, `\"11+10*101\"` -> `\"1101\"`), return the exact result as a "
            "canonical unsigned binary string."
        ),
        reference_solution="""\
def solve(s: str) -> str:
    tokens: list[int | str] = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] in "01":
            j = i
            while j < n and s[j] in "01":
                j += 1
            tokens.append(int(s[i:j], 2))
            i = j
        else:
            tokens.append(s[i])
            i += 1

    pos = 0

    def parse_expr() -> int:
        nonlocal pos
        val = parse_term()
        while pos < len(tokens) and tokens[pos] == "+":
            pos += 1
            val += parse_term()
        return val

    def parse_term() -> int:
        nonlocal pos
        val = parse_factor()
        while pos < len(tokens) and tokens[pos] == "*":
            pos += 1
            val *= parse_factor()
        return val

    def parse_factor() -> int:
        nonlocal pos
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            val = parse_expr()
            pos += 1
            return val
        pos += 1
        return int(tok)

    return bin(parse_expr())[2:]
""",
    ),
    # ---- Paired with Pillar 2: ca_sync (6 fixed-point tasks, s: str -> str) ----
    _make_control(
        paired_pillar="ca_sync",
        paired_candidate="cand_n_ca1d",
        paired_task_id="ca05_balanced_parens_ca",
        title="Balanced Parentheses Recognizer",
        param_name="s",
        description=(
            "Given a non-empty string `s` of length `N` (`1 <= N <= 16`) consisting only of "
            "characters `'('` and `')'`, return `\"1\" * N` (a string of `N` copies of `'1'`) "
            "if `s` is a properly balanced parentheses string, or `\"0\" * N` otherwise "
            "(for example, `\"(()())\"` -> `\"111111\"`, `\"())(\"` -> `\"0000\"`)."
        ),
        reference_solution="""\
def solve(s: str) -> str:
    depth = 0
    for ch in s:
        if ch == "(":
            depth += 1
        else:
            depth -= 1
            if depth < 0:
                return "0" * len(s)
    return ("1" if depth == 0 else "0") * len(s)
""",
    ),
    _make_control(
        paired_pillar="ca_sync",
        paired_candidate="cand_n_ca1d",
        paired_task_id="ca04_majority_vote",
        title="Exact Global Majority Vote (Odd Length)",
        param_name="s",
        description=(
            "Given a string `s` of **odd** length `N` (`1 <= N <= 15`) consisting only of "
            "`'0'` and `'1'`, return `\"1\" * N` if there are strictly more `'1'`s than "
            "`'0'`s in `s`, or `\"0\" * N` if there are strictly more `'0'`s than `'1'`s "
            "(for example, `\"10101\"` -> `\"11111\"`, `\"01001\"` -> `\"00000\"`)."
        ),
        reference_solution="""\
def solve(s: str) -> str:
    winner = "1" if s.count("1") > s.count("0") else "0"
    return winner * len(s)
""",
    ),
    _make_control(
        paired_pillar="ca_sync",
        paired_candidate="cand_r_ca_sync",
        paired_task_id="sync03_power_of_two_len",
        title="Power-of-Two String Length Recognizer",
        param_name="s",
        description=(
            "Given a string `s` of the form `\".\" * N` where `1 <= N <= 20`, return "
            "`\"Y\" * N` if `N` is an exact power of two (`1, 2, 4, 8, 16`), or `\"N\" * N` "
            "otherwise (for example, `\"....\"` -> `\"YYYY\"`, `\"......\"` -> `\"NNNNNN\"`)."
        ),
        reference_solution="""\
def solve(s: str) -> str:
    n = len(s)
    is_pow2 = n > 0 and (n & (n - 1)) == 0
    return ("Y" if is_pow2 else "N") * n
""",
    ),
    _make_control(
        paired_pillar="ca_sync",
        paired_candidate="cand_r_ca_sync",
        paired_task_id="sync02_exact_trisection",
        title="Exact String Trisection",
        param_name="s",
        description=(
            "Given a string `s` of the form `\".\" * N` where `N = 3 * k + 1` for an integer "
            "`k >= 1` (`N in {4, 7, 10, 13, 16, 19, 22}`), return a string of length `N` "
            "with `'T'` at the exact 0-based indices `k` and `2 * k`, and `'0'` at every "
            "other index (for example, `\"....\"` -> `\"0TT0\"`, `\".......\"` -> `\"00T0T00\"`)."
        ),
        reference_solution="""\
def solve(s: str) -> str:
    n = len(s)
    k = (n - 1) // 3
    out = ["0"] * n
    out[k] = "T"
    out[2 * k] = "T"
    return "".join(out)
""",
    ),
    _make_control(
        paired_pillar="ca_sync",
        paired_candidate="cand_r_ca_sync",
        paired_task_id="sync05_prime_length_ca",
        title="Prime String Length Recognizer",
        param_name="s",
        description=(
            "Given a string `s` of the form `\".\" * N` where `N >= 2`, return `\"P\" * N` "
            "if `N` is a prime number (`2, 3, 5, 7, 11, ...`), or `\"C\" * N` if `N` is "
            "composite (`4, 6, 8, 9, 10, ...`)."
        ),
        reference_solution="""\
def solve(s: str) -> str:
    n = len(s)
    if n < 2:
        return "C" * n
    d = 2
    while d * d <= n:
        if n % d == 0:
            return "C" * n
        d += 1
    return "P" * n
""",
    ),
    _make_control(
        paired_pillar="ca_sync",
        paired_candidate="cand_r_ca_sync",
        paired_task_id="sync06_anbncn_realtime",
        title="Context-Sensitive Language a^k b^k c^k Recognizer",
        param_name="s",
        description=(
            "Given a string `s` of length `N` (`3 <= N <= 18`) consisting only of characters "
            "`'a'`, `'b'`, and `'c'`, return `\"1\" * N` if and only if `s` has the exact "
            "form `a^k b^k c^k` for some integer `k >= 1`, or `\"0\" * N` otherwise "
            "(for example, `\"aabbcc\"` -> `\"111111\"`, `\"aabbbcc\"` -> `\"0000000\"`, "
            "`\"abcabc\"` -> `\"000000\"`)."
        ),
        reference_solution="""\
def solve(s: str) -> str:
    n = len(s)
    if n % 3 != 0:
        return "0" * n
    k = n // 3
    ok = k >= 1 and s == ("a" * k + "b" * k + "c" * k)
    return ("1" if ok else "0") * n
""",
    ),
    # ---- Paired with Pillar 3: grid2d (8 tasks, nums: list[int] -> list[int]) ----
    _make_control(
        paired_pillar="grid2d",
        paired_candidate="cand_j_grid2d_hard",
        paired_task_id="j04_life_step_2d",
        title="Conway's Game of Life Single Step",
        param_name="nums",
        description=(
            "Given an integer list `nums = [R, C, c_0, ..., c_{R*C-1}]` (`1 <= R, C <= 5`, "
            "each `c_k` in `{0, 1}`) representing an `R x C` binary board in row-major order, "
            "simulate exactly 1 generation of Conway's Game of Life with zero boundary outside "
            "the board (a live cell `1` survives iff it has 2 or 3 live 8-connected neighbors; "
            "a dead cell `0` becomes live iff it has exactly 3 live 8-connected neighbors). "
            "Return the `R * C` next-generation cell states `[next_c_0, ..., next_c_{R*C-1}]` "
            "in row-major order."
        ),
        reference_solution="""\
def solve(nums: list[int]) -> list[int]:
    rows, cols = nums[0], nums[1]
    board = [nums[2 + r * cols : 2 + (r + 1) * cols] for r in range(rows)]
    out: list[int] = []
    for r in range(rows):
        for c in range(cols):
            live = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        live += board[nr][nc]
            if board[r][c] == 1:
                out.append(1 if live in (2, 3) else 0)
            else:
                out.append(1 if live == 3 else 0)
    return out
""",
    ),
    _make_control(
        paired_pillar="grid2d",
        paired_candidate="cand_j_grid2d_hard",
        paired_task_id="j03_bfs_shortest_path",
        title="Unweighted Graph BFS Shortest Path",
        param_name="nums",
        description=(
            "Given an integer list `nums = [V, src, dst, E, u1, v1, ..., uE, vE]` describing "
            "an undirected unweighted graph with `V` vertices labelled `0..V-1` (`1 <= V <= 10`, "
            "`0 <= E <= 15`, `0 <= src, dst < V`; edges may include cycles, parallel edges, "
            "or self-loops), return `[shortest_edge_distance]` from `src` to `dst`, or `[-1]` "
            "if `dst` is unreachable from `src` (`src == dst` returns `[0]`)."
        ),
        reference_solution="""\
from collections import deque


def solve(nums: list[int]) -> list[int]:
    v_count, src, dst, e_count = nums[0], nums[1], nums[2], nums[3]
    if src == dst:
        return [0]
    adj: list[list[int]] = [[] for _ in range(v_count)]
    for i in range(e_count):
        u = nums[4 + 2 * i]
        v = nums[4 + 2 * i + 1]
        adj[u].append(v)
        adj[v].append(u)
    dist = [-1] * v_count
    dist[src] = 0
    q = deque([src])
    while q:
        u = q.popleft()
        for nxt in adj[u]:
            if dist[nxt] == -1:
                dist[nxt] = dist[u] + 1
                if nxt == dst:
                    return [dist[nxt]]
                q.append(nxt)
    return [-1]
""",
    ),
    _make_control(
        paired_pillar="grid2d",
        paired_candidate="cand_p_grid2d_ultra",
        paired_task_id="gu01_dijkstra_weighted",
        title="Weighted Directed Graph Shortest Path",
        param_name="nums",
        description=(
            "Given an integer list `nums = [V, src, dst, E, u1, v1, w1, ..., uE, vE, wE]` "
            "describing a directed weighted graph with `V` vertices labelled `0..V-1` "
            "(`1 <= V <= 8`, `0 <= E <= 14`, `0 <= src, dst < V`, positive integer edge "
            "weights `1 <= w_i <= 50`; directed edges `u_i -> v_i` may include cycles, "
            "parallel edges, or self-loops), return `[min_distance]` giving the minimum "
            "total edge weight of a directed path from `src` to `dst`, or `[-1]` if `dst` "
            "is unreachable from `src` (`src == dst` returns `[0]`)."
        ),
        reference_solution="""\
import heapq


def solve(nums: list[int]) -> list[int]:
    v_count, src, dst, e_count = nums[0], nums[1], nums[2], nums[3]
    if src == dst:
        return [0]
    adj: list[list[tuple[int, int]]] = [[] for _ in range(v_count)]
    for i in range(e_count):
        u = nums[4 + 3 * i]
        v = nums[4 + 3 * i + 1]
        w = nums[4 + 3 * i + 2]
        adj[u].append((v, w))
    inf = 10**18
    dist = [inf] * v_count
    dist[src] = 0
    pq: list[tuple[int, int]] = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d != dist[u]:
            continue
        if u == dst:
            return [d]
        for nxt, w in adj[u]:
            nd = d + w
            if nd < dist[nxt]:
                dist[nxt] = nd
                heapq.heappush(pq, (nd, nxt))
    return [-1]
""",
    ),
    _make_control(
        paired_pillar="grid2d",
        paired_candidate="cand_p_grid2d_ultra",
        paired_task_id="gu04_edit_distance_dp",
        title="Levenshtein Edit Distance",
        param_name="nums",
        description=(
            "Given an integer list `nums = [n, a_1, ..., a_n, m, b_1, ..., b_m]` "
            "(`0 <= n, m <= 8`), where `a` and `b` are integer sequences (elements may be "
            "negative, zero, or positive), compute the Levenshtein edit distance between "
            "`a` and `b`, where inserting an element, deleting an element, or substituting "
            "one element for another each has unit cost `1`. Return `[edit_distance]`."
        ),
        reference_solution="""\
def solve(nums: list[int]) -> list[int]:
    n = nums[0]
    a = nums[1 : 1 + n]
    m = nums[1 + n]
    b = nums[2 + n : 2 + n + m]
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev_diag = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            saved = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev_diag + cost)
            prev_diag = saved
    return [dp[m]]
""",
    ),
    _make_control(
        paired_pillar="grid2d",
        paired_candidate="cand_p_grid2d_ultra",
        paired_task_id="gu02_toposort_lex_min",
        title="Lexicographically Smallest Topological Sort",
        param_name="nums",
        description=(
            "Given an integer list `nums = [V, E, u1, v1, ..., uE, vE]` describing a "
            "directed graph with `V` vertices labelled `0..V-1` (`1 <= V <= 8`, "
            "`0 <= E <= 14`, directed edges `u_i -> v_i`, no duplicate edges), return the "
            "**lexicographically smallest** topological ordering `[v_0, ..., v_{V-1}]` "
            "(whenever multiple vertices have no remaining unsatisfied prerequisites, choose "
            "the smallest vertex ID first), or return `[-1]` if the graph contains any "
            "directed cycle (including a self-loop)."
        ),
        reference_solution="""\
import heapq


def solve(nums: list[int]) -> list[int]:
    v_count, e_count = nums[0], nums[1]
    adj: list[list[int]] = [[] for _ in range(v_count)]
    indeg = [0] * v_count
    for i in range(e_count):
        u = nums[2 + 2 * i]
        v = nums[2 + 2 * i + 1]
        adj[u].append(v)
        indeg[v] += 1
    heap = [u for u in range(v_count) if indeg[u] == 0]
    heapq.heapify(heap)
    order: list[int] = []
    while heap:
        u = heapq.heappop(heap)
        order.append(u)
        for nxt in adj[u]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, nxt)
    return order if len(order) == v_count else [-1]
""",
    ),
    _make_control(
        paired_pillar="grid2d",
        paired_candidate="cand_p_grid2d_ultra",
        paired_task_id="gu05_comp_sizes_sorted",
        title="Connected Component Sizes Sorted Ascending",
        param_name="nums",
        description=(
            "Given an integer list `nums = [V, E, u1, v1, ..., uE, vE]` describing an "
            "undirected graph with `V` vertices labelled `0..V-1` (`1 <= V <= 10`, "
            "`0 <= E <= 15`; edges may include cycles, parallel edges, or self-loops), find "
            "all connected components of the graph and return their vertex counts sorted in "
            "**ascending** order as `[sz_1, sz_2, ...]`."
        ),
        reference_solution="""\
def solve(nums: list[int]) -> list[int]:
    v_count, e_count = nums[0], nums[1]
    adj: list[list[int]] = [[] for _ in range(v_count)]
    for i in range(e_count):
        u = nums[2 + 2 * i]
        v = nums[2 + 2 * i + 1]
        adj[u].append(v)
        adj[v].append(u)
    visited = [False] * v_count
    sizes: list[int] = []
    for start in range(v_count):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        sz = 0
        while stack:
            u = stack.pop()
            sz += 1
            for nxt in adj[u]:
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append(nxt)
        sizes.append(sz)
    sizes.sort()
    return sizes
""",
    ),
    _make_control(
        paired_pillar="grid2d",
        paired_candidate="cand_p_grid2d_ultra",
        paired_task_id="gu03_infix_expr_eval",
        title="Tokenized Infix Expression Evaluator",
        param_name="nums",
        description=(
            "Given a flat integer list `nums = [t_1, ..., t_k]` encoding a valid non-empty "
            "infix integer expression with the following unambiguous token format:\n"
            "- `0, val` (2 elements): integer literal `val` (may be negative, zero, or positive)\n"
            "- `1` (1 element): binary addition operator `+`\n"
            "- `2` (1 element): binary subtraction operator `-`\n"
            "- `3` (1 element): binary multiplication operator `*`\n"
            "- `4` (1 element): left parenthesis `(`\n"
            "- `5` (1 element): right parenthesis `)`\n"
            "For example, `[0, 2, 1, 0, 3, 3, 0, 4]` encodes `2 + 3 * 4 == 14`, and "
            "`[4, 0, 2, 1, 0, 3, 5, 3, 0, 4]` encodes `(2 + 3) * 4 == 20`. Evaluate using "
            "standard precedence (`*` binds tighter than `+` and `-`), left-to-right "
            "associativity for equal-precedence operators, and arbitrary nested parentheses. "
            "Return `[result]`."
        ),
        reference_solution="""\
def solve(nums: list[int]) -> list[int]:
    tokens: list[tuple[str, int]] = []
    i = 0
    n = len(nums)
    while i < n:
        code = nums[i]
        if code == 0:
            tokens.append(("NUM", nums[i + 1]))
            i += 2
        elif code == 1:
            tokens.append(("+", 0))
            i += 1
        elif code == 2:
            tokens.append(("-", 0))
            i += 1
        elif code == 3:
            tokens.append(("*", 0))
            i += 1
        elif code == 4:
            tokens.append(("(", 0))
            i += 1
        elif code == 5:
            tokens.append((")", 0))
            i += 1
        else:
            raise ValueError(f"Unknown token code: {code}")

    pos = 0

    def parse_expr() -> int:
        nonlocal pos
        val = parse_term()
        while pos < len(tokens) and tokens[pos][0] in ("+", "-"):
            op = tokens[pos][0]
            pos += 1
            rhs = parse_term()
            val = val + rhs if op == "+" else val - rhs
        return val

    def parse_term() -> int:
        nonlocal pos
        val = parse_factor()
        while pos < len(tokens) and tokens[pos][0] == "*":
            pos += 1
            val *= parse_factor()
        return val

    def parse_factor() -> int:
        nonlocal pos
        kind, val = tokens[pos]
        if kind == "(":
            pos += 1
            inner = parse_expr()
            pos += 1
            return inner
        pos += 1
        return val

    return [parse_expr()]
""",
    ),
    _make_control(
        paired_pillar="grid2d",
        paired_candidate="cand_p_grid2d_ultra",
        paired_task_id="gu06_n_queens_blocked",
        title="Blocked N-Queens Placement Counter",
        param_name="nums",
        description=(
            "Given an integer list `nums = [n, k, r1, c1, ..., rk, ck]` where `1 <= n <= 6` "
            "is the board size and `0 <= k <= 6` is the number of blocked squares `(r_i, c_i)` "
            "(`0 <= r_i, c_i < n`; duplicate blocked coordinates simply block the same "
            "square), count the number of valid ways to place `n` queens on the `n x n` "
            "board (no two queens sharing a row, column, or diagonal) such that **no queen "
            "is placed on a blocked square**. Blocked squares only forbid placing a queen on "
            "that cell; they do not shield queens from attacking across them. Return "
            "`[num_valid_placements]`."
        ),
        reference_solution="""\
def solve(nums: list[int]) -> list[int]:
    n, k = nums[0], nums[1]
    blocked = {(nums[2 + 2 * i], nums[2 + 2 * i + 1]) for i in range(k)}
    cols: set[int] = set()
    diag1: set[int] = set()
    diag2: set[int] = set()

    def backtrack(r: int) -> int:
        if r == n:
            return 1
        total = 0
        for c in range(n):
            if (r, c) in blocked or c in cols or (r - c) in diag1 or (r + c) in diag2:
                continue
            cols.add(c)
            diag1.add(r - c)
            diag2.add(r + c)
            total += backtrack(r + 1)
            cols.remove(c)
            diag1.remove(r - c)
            diag2.remove(r + c)
        return total

    return [backtrack(0)]
""",
    ),
]

PYTHON_CONTROL_BY_ID: dict[str, PythonControlTask] = {
    t.id: t for t in PYTHON_CONTROL_TASKS
}

# Maps every task ID in the benchmark (32 OOD + 22 Python controls) to its pillar.
CORE_PILLAR_BY_TASK: dict[str, str] = {
    task_id: pillar
    for pillar, entries in FRONTIER_MANIFEST.items()
    for _cand_id, task_id in entries
}

PILLAR_BY_TASK: dict[str, str] = {
    **CORE_PILLAR_BY_TASK,
    **{t.id: "python_ctrl" for t in PYTHON_CONTROL_TASKS},
}


# ---------------------------------------------------------------------------
# Prompt Builder & Unified Suite Loader
# ---------------------------------------------------------------------------


def build_python_control_prompt(task: PythonControlTask) -> str:
    """Build a clean, pure-Python 3 prompt for a matched algorithmic control task."""
    type_name = "str" if task.param_name == "s" else "list[int]"
    sig = f"def solve({task.param_name}: {type_name}) -> {type_name}:"
    examples = "\n".join(
        f"  Example {i}: solve({', '.join(repr(a) for a in args)}) == {exp!r}"
        for i, (args, exp) in enumerate(task.public_tests, 1)
    )
    return (
        "You are an expert Python programmer. Solve the algorithmic task below strictly in standard **Python 3** "
        "(using only the Python standard library).\n"
        "Do NOT use any tools, do NOT execute code, and do NOT access files.\n\n"
        f"## Task: {task.title} (`{task.id}`)\n"
        f"Function signature: `{sig}`\n\n"
        f"{task.description}\n\n"
        f"## Public Examples\n{examples}\n\n"
        "## Output Format\n"
        "Output ONLY your complete Python 3 solution (defining `def solve(...)` and any helper functions) "
        "inside a single fenced code block:\n"
        f"```python\n{sig}\n    ...\n```\n"
    )


def _make_python_control_item(task: PythonControlTask) -> dict[str, Any]:
    all_tests = list(task.public_tests) + list(task.hidden_tests)
    return {
        "candidate": "python_ctrl",
        "pillar": "python_ctrl",
        "paired_pillar": task.paired_pillar,
        "paired_candidate": task.paired_candidate,
        "paired_task_id": task.paired_task_id,
        "kind": "synthesis",
        "task_id": task.id,
        "title": task.title,
        "prompt": build_python_control_prompt(task),
        "evaluate": lambda code, tests=all_tests: py_eval.evaluate_tests(
            code, tests, func_name="solve"
        ),
    }


def get_frontier_items(
    pillars: list[str] | None = None,
    include_python_ctrl: bool = False,
) -> list[dict[str, Any]]:
    """Return normalized benchmark items for `FrontierLang-Bench`.

    Delegates directly to `harness.screener.load_candidate_items()` for all 32
    core OOD tasks so prompts and evaluators are 100% identical to Round 2-4
    screening, and builds clean Python 3 synthesis items backed by
    `languages.python_eval.evaluate_tests` for matched `python_ctrl` tasks.

    Args:
        pillars: Optional list of pillars to include (`"markov"`, `"ca_sync"`,
            `"grid2d"`, `"deep_trace"`, and/or `"python_ctrl"`). When `None`,
            all 4 core OOD pillars are selected.
        include_python_ctrl: When `True`, append matched Python 3 control tasks
            (all 22 if `pillars is None`, or those paired with the selected
            core pillars when `pillars` is specified).
    """
    explicit_ctrl = False
    if pillars is None:
        selected_core = list(CORE_PILLARS)
    else:
        seen: set[str] = set()
        selected_core = []
        for p in pillars:
            if p not in ALL_PILLARS:
                raise ValueError(
                    f"Unknown frontier pillar: {p!r}. Valid pillars: {ALL_PILLARS}"
                )
            if p in seen:
                continue
            seen.add(p)
            if p == "python_ctrl":
                explicit_ctrl = True
            else:
                selected_core.append(p)

    # Load each needed candidate module via screener.load_candidate_items() once.
    candidate_cache: dict[str, dict[str, dict[str, Any]]] = {}
    items: list[dict[str, Any]] = []

    for pillar in selected_core:
        for cand_id, task_id in FRONTIER_MANIFEST[pillar]:
            if cand_id not in candidate_cache:
                candidate_cache[cand_id] = {
                    it["task_id"]: it for it in load_candidate_items(cand_id)
                }
            if task_id not in candidate_cache[cand_id]:
                raise KeyError(
                    f"Task {task_id!r} not found in candidate {cand_id!r}"
                )
            item = dict(candidate_cache[cand_id][task_id])
            item["pillar"] = pillar
            items.append(item)

    if explicit_ctrl or include_python_ctrl:
        if explicit_ctrl or pillars is None:
            ctrl_tasks = PYTHON_CONTROL_TASKS
        else:
            core_set = set(selected_core)
            ctrl_tasks = [t for t in PYTHON_CONTROL_TASKS if t.paired_pillar in core_set]
        for task in ctrl_tasks:
            items.append(_make_python_control_item(task))

    return items


# ---------------------------------------------------------------------------
# Full Suite Self-Verification
# ---------------------------------------------------------------------------


def verify_all(
    include_ood: bool = True,
    include_python_ctrl: bool = True,
) -> dict[str, dict[str, Any]]:
    """Verify every OOD reference/ground-truth task and/or Python control task.

    Returns a dictionary keyed by `task_id` containing pass/fail status,
    test counts, pillar, and any failure details.
    """
    report: dict[str, dict[str, Any]] = {}

    if include_ood:
        ood_items = {
            it["task_id"]: it
            for it in get_frontier_items(pillars=list(CORE_PILLARS), include_python_ctrl=False)
        }
        for pillar in CORE_PILLARS:
            for cand_id, task_id in FRONTIER_MANIFEST[pillar]:
                task = get_ood_task(cand_id, task_id)
                item = ood_items[task_id]
                if item["kind"] == "synthesis":
                    ev = item["evaluate"](task.reference_solution)
                    report[task_id] = {
                        **ev,
                        "pillar": pillar,
                        "candidate": cand_id,
                        "kind": "synthesis",
                    }
                else:
                    max_steps = 10_000 if cand_id == "cand_q_deep_trace_xxl" else 5_000
                    actual, steps = ptd.run_function_with_stats(
                        task.code,
                        task.func_name,
                        task.args,
                        max_steps=max_steps,
                    )
                    matched = ptd.strict_equal(actual, task.expected_output)
                    passed = matched and steps < max_steps
                    report[task_id] = {
                        "passed": passed,
                        "num_passed": 1 if passed else 0,
                        "num_total": 1,
                        "error_type": None if passed else "TraceVerificationError",
                        "error_message": None
                        if passed
                        else f"Expected {task.expected_output!r}, got {actual!r} (steps={steps})",
                        "steps": steps,
                        "pillar": pillar,
                        "candidate": cand_id,
                        "kind": "trace",
                    }

    if include_python_ctrl:
        for task in PYTHON_CONTROL_TASKS:
            paired = get_ood_task(task.paired_candidate, task.paired_task_id)
            tests_match = (
                task.public_tests == paired.public_tests
                and task.hidden_tests == paired.hidden_tests
            )
            ev = py_eval.evaluate_tests(
                task.reference_solution,
                task.all_tests,
                func_name="solve",
            )
            passed = bool(ev["passed"]) and tests_match
            err_type = ev["error_type"]
            err_msg = ev["error_message"]
            if not tests_match and err_type is None:
                err_type = "TestMismatchError"
                err_msg = (
                    f"Tests for {task.id} do not match paired task "
                    f"{task.paired_candidate}::{task.paired_task_id}"
                )
            report[task.id] = {
                **ev,
                "passed": passed,
                "error_type": err_type,
                "error_message": err_msg,
                "tests_match_paired": tests_match,
                "pillar": "python_ctrl",
                "paired_pillar": task.paired_pillar,
                "paired_candidate": task.paired_candidate,
                "paired_task_id": task.paired_task_id,
                "kind": "synthesis",
            }

    return report


__all__ = [
    "CORE_PILLARS",
    "ALL_PILLARS",
    "PILLAR_DISPLAY_NAMES",
    "FRONTIER_MANIFEST",
    "CORE_PILLAR_BY_TASK",
    "PILLAR_BY_TASK",
    "PythonControlTask",
    "PYTHON_CONTROL_TASKS",
    "PYTHON_CONTROL_BY_ID",
    "get_ood_task",
    "build_python_control_prompt",
    "get_frontier_items",
    "verify_all",
]
