"""PotetoFractran: Symbolic Factored Conway FRACTRAN (Ordered Priority Multiset Rewriting).

Isomorphic to John Conway's FRACTRAN over prime factorizations, expressed with
clean symbolic lowercase token names instead of prime-product arithmetic:
zero explicit arithmetic, zero zero-tests, zero ordered tape — only an unordered
multiset (bag) of non-negative token counts and top-to-bottom priority rewrite rules.

Exact semantics:
  - Machine state is a finite multiset ``bag: dict[str, int]`` mapping symbolic
    lowercase token names (``[a-z][a-z0-9_]*``) to non-negative integer counts.
  - Task execution initializes each token in ``input_tokens`` to its test input
    integer, plus a single initial control token ``start = 1`` (all other tokens
    begin at ``0``).
  - Full-line ``//`` comments (after optional leading whitespace) and blank lines
    are ignored. Inline comments are forbidden.
  - Every rule line has one of two forms:
      ``<LHS_bag> -> <RHS_bag>``    (regular rule: rewrite and restart from rule 1)
      ``<LHS_bag> ->. <RHS_bag>``   (halting rule: rewrite and halt immediately)
  - Each side is either the exact keyword ``EMPTY`` (empty multiset ``{}``) or a
    space- and/or ``*``-separated sequence of terms ``name`` or ``name^k`` with
    positive integer exponent ``k >= 1``. Repeated terms on the same side sum
    their counts (e.g., ``a a`` is equivalent to ``a^2``).
  - Program limits: at most ``MAX_RULES = 300`` rules, total token sum
    ``sum(bag.values()) <= MAX_TOKENS = 50_000`` initially and after every step,
    and at most ``DEFAULT_MAX_STEPS = 200_000`` rewrite steps.
  - Execution loop:
      1. Scan rules top-to-bottom for the FIRST rule whose ``LHS`` is contained
         in ``bag`` (``bag.get(tok, 0) >= count`` for every ``(tok, count)`` in
         ``LHS``).
      2. If no rule matches, halt immediately and return
         ``[bag.get(tok, 0) for tok in output_tokens]``.
      3. If ``steps >= max_steps``, raise ``PotetoFractranStepLimitError``.
      4. Subtract ``LHS`` from ``bag``, add ``RHS`` to ``bag``, increment
         ``steps``, and enforce total token count ``<= max_tokens`` (else raise
         ``PotetoFractranOverflowError``).
      5. If the matched rule is halting (``->.``), halt immediately and return
         ``[bag.get(tok, 0) for tok in output_tokens]``.

Public API:
  - ``parse_fractran(source: str, max_rules: int = 300) -> FractranProgram``
  - ``run_program_with_stats(program, init_bag, output_tokens, max_steps=200_000, max_tokens=50_000)``
  - ``run_fractran_with_stats(source, init_bag, output_tokens, max_steps=200_000, max_tokens=50_000)``
  - ``run_fractran(source, init_bag, output_tokens, max_steps=200_000, max_tokens=50_000) -> list[int]``
  - ``evaluate_tests(source, tests, input_tokens, output_tokens, max_steps=200_000, max_tokens=50_000) -> dict[str, Any]``
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EMPTY_KEYWORD = "EMPTY"
START_TOKEN = "start"

MAX_RULES = 300
MAX_TOKENS = 50_000
DEFAULT_MAX_STEPS = 200_000

_TOKEN_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_ARROW_RE = re.compile(r"->\.?")
_SIDE_PIECE_RE = re.compile(r"\*|[^\s*]+")


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PotetoFractranError(Exception):
    """Base exception for all PotetoFractran parse and runtime errors."""


class PotetoFractranParseError(PotetoFractranError):
    """Syntax, lexical, or rule-limit error in a PotetoFractran program."""

    def __init__(self, message: str, line: int | None = None) -> None:
        self.message = message
        self.line = line
        full = f"[line {line}] {message}" if line is not None else message
        super().__init__(full)


class PotetoFractranRuntimeError(PotetoFractranError):
    """Base exception for PotetoFractran execution errors."""


class PotetoFractranInputError(PotetoFractranRuntimeError):
    """Invalid initial bag, token list, or runtime configuration parameter."""


class PotetoFractranStepLimitError(PotetoFractranRuntimeError):
    """Execution exceeded the configured maximum rewrite step limit."""


class PotetoFractranOverflowError(PotetoFractranRuntimeError):
    """Total token count in the multiset exceeded the configured maximum."""


# ---------------------------------------------------------------------------
# AST / Compiled Program Representation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FractranRule:
    """Single symbolic FRACTRAN multiset rewrite rule."""

    lhs: tuple[tuple[str, int], ...]
    rhs: tuple[tuple[str, int], ...]
    halting: bool
    line: int

    @property
    def lhs_dict(self) -> dict[str, int]:
        return dict(self.lhs)

    @property
    def rhs_dict(self) -> dict[str, int]:
        return dict(self.rhs)


@dataclass(frozen=True)
class _CompiledRule:
    """Integer-indexed rule layout for fast inner-loop execution."""

    first_tid: int
    first_req: int
    rest_req: tuple[tuple[int, int], ...]
    deltas: tuple[tuple[int, int], ...]
    net_total_delta: int
    halting: bool


@dataclass(frozen=True)
class FractranProgram:
    """Parsed priority-ordered sequence of PotetoFractran rewrite rules."""

    rules: tuple[FractranRule, ...]
    tokens: frozenset[str]
    _token_to_id: dict[str, int]
    _id_to_token: tuple[str, ...]
    _compiled: tuple[_CompiledRule, ...]


# ---------------------------------------------------------------------------
# Validation & Parser
# ---------------------------------------------------------------------------


def _is_valid_token_name(name: Any) -> bool:
    return isinstance(name, str) and bool(_TOKEN_NAME_RE.match(name))


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _parse_multiset_side(raw: str, role: str, line_no: int) -> tuple[tuple[str, int], ...]:
    side = raw.strip()
    if not side:
        raise PotetoFractranParseError(
            f"Missing {role}; use `{EMPTY_KEYWORD}` to denote the empty multiset",
            line=line_no,
        )

    if side == EMPTY_KEYWORD:
        return ()

    pieces = _SIDE_PIECE_RE.findall(side)
    if not pieces:
        raise PotetoFractranParseError(
            f"Missing {role}; use `{EMPTY_KEYWORD}` to denote the empty multiset",
            line=line_no,
        )

    if pieces[0] == "*" or pieces[-1] == "*":
        raise PotetoFractranParseError(
            f"Malformed {role} {side!r}: unexpected leading or trailing '*'",
            line=line_no,
        )

    counts: dict[str, int] = {}
    prev_was_star = False
    for piece in pieces:
        if piece == "*":
            if prev_was_star:
                raise PotetoFractranParseError(
                    f"Malformed {role} {side!r}: consecutive '*' separators are not allowed",
                    line=line_no,
                )
            prev_was_star = True
            continue
        prev_was_star = False

        if piece == EMPTY_KEYWORD or piece.startswith(f"{EMPTY_KEYWORD}^"):
            raise PotetoFractranParseError(
                f"Malformed {role} {side!r}: `{EMPTY_KEYWORD}` must stand alone without other terms or exponents",
                line=line_no,
            )

        if "^" in piece:
            parts = piece.split("^")
            if len(parts) != 2:
                raise PotetoFractranParseError(
                    f"Malformed term {piece!r} in {role}: expected `name^k`",
                    line=line_no,
                )
            name, exp_str = parts
            if not _is_valid_token_name(name):
                raise PotetoFractranParseError(
                    f"Invalid token name {name!r} in {role}; expected lowercase identifier matching `[a-z][a-z0-9_]*`",
                    line=line_no,
                )
            if not exp_str or not exp_str.isascii() or not exp_str.isdigit():
                raise PotetoFractranParseError(
                    f"Invalid exponent {exp_str!r} in term {piece!r}; expected positive integer k >= 1",
                    line=line_no,
                )
            exp = int(exp_str)
            if exp <= 0:
                raise PotetoFractranParseError(
                    f"Exponent must be a positive integer >= 1 in term {piece!r}, got {exp}",
                    line=line_no,
                )
        else:
            name = piece
            if not _is_valid_token_name(name):
                raise PotetoFractranParseError(
                    f"Invalid token name {name!r} in {role}; expected lowercase identifier matching `[a-z][a-z0-9_]*`",
                    line=line_no,
                )
            exp = 1

        counts[name] = counts.get(name, 0) + exp

    return tuple(sorted(counts.items()))


def parse_fractran(source: str, max_rules: int = MAX_RULES) -> FractranProgram:
    """Parse PotetoFractran source code into a compiled :class:`FractranProgram`."""
    if not isinstance(source, str):
        raise PotetoFractranParseError(
            f"Source must be a string, got {type(source).__name__}"
        )
    if not _is_nonneg_int(max_rules):
        raise PotetoFractranParseError(
            f"max_rules must be a non-negative int, got {max_rules!r}"
        )

    rules: list[FractranRule] = []
    first_lhs_tokens: list[str | None] = []
    all_tokens: set[str] = set()

    for line_no, raw_line in enumerate(source.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("//"):
            continue

        if "//" in stripped:
            raise PotetoFractranParseError(
                "Inline '//' comments are not allowed; only full-line '//' comments are permitted",
                line=line_no,
            )

        matches = list(_ARROW_RE.finditer(stripped))
        if len(matches) == 0:
            raise PotetoFractranParseError(
                "Malformed rule: expected `<LHS> -> <RHS>` or `<LHS> ->. <RHS>`",
                line=line_no,
            )
        if len(matches) > 1:
            raise PotetoFractranParseError(
                "Malformed rule: multiple arrows on a single line",
                line=line_no,
            )

        m = matches[0]
        arrow = m.group(0)
        halting = arrow == "->."
        lhs_raw = stripped[: m.start()]
        rhs_raw = stripped[m.end() :]

        lhs = _parse_multiset_side(lhs_raw, "<LHS>", line_no)
        rhs = _parse_multiset_side(rhs_raw, "<RHS>", line_no)

        if len(rules) >= max_rules:
            raise PotetoFractranParseError(
                f"Program exceeds maximum rule limit ({max_rules})",
                line=line_no,
            )

        for tok, _cnt in lhs:
            all_tokens.add(tok)
        for tok, _cnt in rhs:
            all_tokens.add(tok)

        first_tok: str | None = None
        if lhs:
            raw_first = _SIDE_PIECE_RE.findall(lhs_raw.strip())[0]
            first_tok = raw_first.split("^", 1)[0]
        first_lhs_tokens.append(first_tok)
        rules.append(FractranRule(lhs=lhs, rhs=rhs, halting=halting, line=line_no))

    id_to_token = tuple(sorted(all_tokens))
    token_to_id = {tok: idx for idx, tok in enumerate(id_to_token)}

    compiled: list[_CompiledRule] = []
    for r, first_tok in zip(rules, first_lhs_tokens):
        lhs_map = dict(r.lhs)
        rhs_map = dict(r.rhs)
        if first_tok is not None:
            first_tid = token_to_id[first_tok]
            first_req = lhs_map[first_tok]
            rest_req = tuple(
                (token_to_id[tok], cnt)
                for tok, cnt in r.lhs
                if tok != first_tok
            )
        else:
            first_tid = -1
            first_req = 0
            rest_req = ()
        touched = sorted(set(lhs_map.keys()) | set(rhs_map.keys()))
        deltas_list: list[tuple[int, int]] = []
        for tok in touched:
            delta = rhs_map.get(tok, 0) - lhs_map.get(tok, 0)
            if delta != 0:
                deltas_list.append((token_to_id[tok], delta))
        net_total_delta = sum(rhs_map.values()) - sum(lhs_map.values())
        compiled.append(
            _CompiledRule(
                first_tid=first_tid,
                first_req=first_req,
                rest_req=rest_req,
                deltas=tuple(deltas_list),
                net_total_delta=net_total_delta,
                halting=r.halting,
            )
        )

    return FractranProgram(
        rules=tuple(rules),
        tokens=frozenset(all_tokens),
        _token_to_id=token_to_id,
        _id_to_token=id_to_token,
        _compiled=tuple(compiled),
    )


# ---------------------------------------------------------------------------
# Execution Engine
# ---------------------------------------------------------------------------


def _validate_runtime_args(
    init_bag: Mapping[str, int],
    output_tokens: Sequence[str],
    max_steps: int,
    max_tokens: int,
) -> tuple[dict[str, int], tuple[str, ...]]:
    if not isinstance(init_bag, Mapping):
        raise PotetoFractranInputError(
            f"init_bag must be a mapping of token -> count, got {type(init_bag).__name__}"
        )
    clean_bag: dict[str, int] = {}
    for tok, cnt in init_bag.items():
        if not _is_valid_token_name(tok):
            raise PotetoFractranInputError(
                f"Invalid token name {tok!r} in init_bag; expected `[a-z][a-z0-9_]*`"
            )
        if not _is_nonneg_int(cnt):
            raise PotetoFractranInputError(
                f"Token {tok!r} count must be a non-negative int, got {cnt!r}"
            )
        if cnt > 0:
            clean_bag[tok] = cnt

    if isinstance(output_tokens, (str, bytes)) or not isinstance(output_tokens, Sequence):
        raise PotetoFractranInputError(
            f"output_tokens must be a sequence of token names, got {type(output_tokens).__name__}"
        )
    out_tuple: list[str] = []
    for tok in output_tokens:
        if not _is_valid_token_name(tok):
            raise PotetoFractranInputError(
                f"Invalid token name {tok!r} in output_tokens; expected `[a-z][a-z0-9_]*`"
            )
        out_tuple.append(tok)

    if not _is_nonneg_int(max_steps):
        raise PotetoFractranInputError(
            f"max_steps must be a non-negative int, got {max_steps!r}"
        )
    if not _is_nonneg_int(max_tokens):
        raise PotetoFractranInputError(
            f"max_tokens must be a non-negative int, got {max_tokens!r}"
        )

    return clean_bag, tuple(out_tuple)


def _run_program_with_stats(
    program: FractranProgram,
    init_bag: Mapping[str, int],
    output_tokens: Sequence[str],
    max_steps: int = DEFAULT_MAX_STEPS,
    max_tokens: int = MAX_TOKENS,
) -> tuple[list[int], dict[str, Any]]:
    clean_bag, out_tuple = _validate_runtime_args(
        init_bag=init_bag,
        output_tokens=output_tokens,
        max_steps=max_steps,
        max_tokens=max_tokens,
    )

    token_to_id = program._token_to_id
    id_to_token = program._id_to_token
    counts = [0] * len(id_to_token)
    extra_counts: dict[str, int] = {}
    total_tokens = 0

    for tok, cnt in clean_bag.items():
        total_tokens += cnt
        tid = token_to_id.get(tok)
        if tid is not None:
            counts[tid] = cnt
        else:
            extra_counts[tok] = cnt

    max_tokens_seen = total_tokens
    if total_tokens > max_tokens:
        raise PotetoFractranOverflowError(
            f"Initial total token count {total_tokens} exceeds max_tokens ({max_tokens})"
        )

    compiled = [
        (r.first_tid, r.first_req, r.rest_req, r.deltas, r.net_total_delta, r.halting)
        for r in program._compiled
    ]
    num_rules = len(compiled)
    steps = 0
    halted_by_rule = False

    while True:
        matched = False
        for first_tid, first_req, rest_req, deltas, net_delta, halting in compiled:
            if first_tid >= 0 and counts[first_tid] < first_req:
                continue
            if rest_req:
                ok = True
                for tid, req in rest_req:
                    if counts[tid] < req:
                        ok = False
                        break
                if not ok:
                    continue
            if steps >= max_steps:
                raise PotetoFractranStepLimitError(
                    f"Exceeded maximum step limit ({max_steps})"
                )
            for tid, delta in deltas:
                counts[tid] += delta
            total_tokens += net_delta
            steps += 1
            if total_tokens > max_tokens_seen:
                max_tokens_seen = total_tokens
            if total_tokens > max_tokens:
                raise PotetoFractranOverflowError(
                    f"Total token count {total_tokens} exceeded max_tokens ({max_tokens}) at step {steps}"
                )
            if halting:
                halted_by_rule = True
                matched = False
                break
            matched = True
            break
        if not matched:
            break

    outputs: list[int] = []
    for tok in out_tuple:
        tid = token_to_id.get(tok)
        if tid is not None:
            outputs.append(counts[tid])
        else:
            outputs.append(extra_counts.get(tok, 0))

    final_bag: dict[str, int] = dict(extra_counts)
    for tid, cnt in enumerate(counts):
        if cnt > 0:
            final_bag[id_to_token[tid]] = cnt

    return outputs, {
        "steps": steps,
        "max_tokens_seen": max_tokens_seen,
        "final_total_tokens": total_tokens,
        "final_bag": final_bag,
        "halted_by_rule": halted_by_rule,
        "num_rules": num_rules,
    }


def run_program_with_stats(
    program: FractranProgram,
    init_bag: Mapping[str, int],
    output_tokens: Sequence[str],
    max_steps: int = DEFAULT_MAX_STEPS,
    max_tokens: int = MAX_TOKENS,
) -> tuple[list[int], dict[str, Any]]:
    """Execute a pre-parsed :class:`FractranProgram`, returning ``(outputs, stats)``."""
    return _run_program_with_stats(
        program=program,
        init_bag=init_bag,
        output_tokens=output_tokens,
        max_steps=max_steps,
        max_tokens=max_tokens,
    )


def run_fractran_with_stats(
    source: str,
    init_bag: Mapping[str, int],
    output_tokens: Sequence[str],
    max_steps: int = DEFAULT_MAX_STEPS,
    max_tokens: int = MAX_TOKENS,
) -> tuple[list[int], dict[str, Any]]:
    """Parse ``source`` and execute it from ``init_bag``, returning ``(outputs, stats)``."""
    program = parse_fractran(source)
    return _run_program_with_stats(
        program=program,
        init_bag=init_bag,
        output_tokens=output_tokens,
        max_steps=max_steps,
        max_tokens=max_tokens,
    )


def run_fractran(
    source: str,
    init_bag: Mapping[str, int],
    output_tokens: Sequence[str],
    max_steps: int = DEFAULT_MAX_STEPS,
    max_tokens: int = MAX_TOKENS,
) -> list[int]:
    """Parse ``source`` and execute it from ``init_bag``, returning ``[bag[tok] ...]``."""
    out, _stats = run_fractran_with_stats(
        source=source,
        init_bag=init_bag,
        output_tokens=output_tokens,
        max_steps=max_steps,
        max_tokens=max_tokens,
    )
    return out


# ---------------------------------------------------------------------------
# Study-01 / Study-02 Test Evaluator
# ---------------------------------------------------------------------------


def _validate_io_tokens(
    input_tokens: Sequence[str],
    output_tokens: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if isinstance(input_tokens, (str, bytes)) or not isinstance(input_tokens, Sequence):
        raise PotetoFractranInputError(
            f"input_tokens must be a sequence of token names, got {type(input_tokens).__name__}"
        )
    if isinstance(output_tokens, (str, bytes)) or not isinstance(output_tokens, Sequence):
        raise PotetoFractranInputError(
            f"output_tokens must be a sequence of token names, got {type(output_tokens).__name__}"
        )

    in_list: list[str] = []
    seen_in: set[str] = set()
    for tok in input_tokens:
        if not _is_valid_token_name(tok):
            raise PotetoFractranInputError(
                f"Invalid input token name {tok!r}; expected `[a-z][a-z0-9_]*`"
            )
        if tok == START_TOKEN:
            raise PotetoFractranInputError(
                f"Input token name {START_TOKEN!r} is reserved for the initial control token"
            )
        if tok in seen_in:
            raise PotetoFractranInputError(
                f"Duplicate input token name {tok!r}"
            )
        seen_in.add(tok)
        in_list.append(tok)

    out_list: list[str] = []
    for tok in output_tokens:
        if not _is_valid_token_name(tok):
            raise PotetoFractranInputError(
                f"Invalid output token name {tok!r}; expected `[a-z][a-z0-9_]*`"
            )
        out_list.append(tok)

    return tuple(in_list), tuple(out_list)


def build_init_bag(
    input_tokens: Sequence[str],
    args: Sequence[int],
) -> dict[str, int]:
    """Construct the initial task multiset from ``input_tokens``, ``args``, and ``start=1``."""
    in_tuple, _ = _validate_io_tokens(input_tokens, ())
    if isinstance(args, (str, bytes)) or not isinstance(args, Sequence) or len(args) != len(in_tuple):
        raise PotetoFractranInputError(
            f"Expected {len(in_tuple)} input integer(s) for {in_tuple!r}, got {args!r}"
        )
    bag: dict[str, int] = {START_TOKEN: 1}
    for tok, val in zip(in_tuple, args):
        if not _is_nonneg_int(val):
            raise PotetoFractranInputError(
                f"Input {tok!r} must be a non-negative int, got {val!r}"
            )
        if val > 0:
            bag[tok] = val
    return bag


def evaluate_tests(
    source: str,
    tests: Sequence[tuple[Sequence[int], Sequence[int]]],
    input_tokens: Sequence[str],
    output_tokens: Sequence[str],
    max_steps: int = DEFAULT_MAX_STEPS,
    max_tokens: int = MAX_TOKENS,
) -> dict[str, Any]:
    """Evaluate PotetoFractran ``source`` against ``((arg1, ...), [out1, ...])`` tests.

    Returns the standard Study-01 / Study-02 schema, using
    ``error_type = 'WrongAnswer'`` on output mismatch (never ``None`` when
    ``passed`` is ``False``).
    """
    in_tuple, out_tuple = _validate_io_tokens(input_tokens, output_tokens)
    num_total = len(tests)

    try:
        program = parse_fractran(source)
    except PotetoFractranError as err:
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

    for idx, (raw_args, expected) in enumerate(tests):
        args_snapshot = (
            list(raw_args)
            if isinstance(raw_args, Sequence) and not isinstance(raw_args, (str, bytes))
            else [raw_args]
        )
        try:
            init_bag = build_init_bag(in_tuple, raw_args)
        except PotetoFractranError as err:
            if first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "args": args_snapshot,
                    "expected": list(expected) if isinstance(expected, (list, tuple)) else expected,
                    "actual": None,
                    "error_type": type(err).__name__,
                    "error_message": str(err),
                }
            continue

        if (
            not isinstance(expected, (list, tuple))
            or len(expected) != len(out_tuple)
            or not all(_is_nonneg_int(v) for v in expected)
        ):
            err = PotetoFractranInputError(
                f"Test #{idx} expected output must be a sequence of {len(out_tuple)} non-negative int(s), got {expected!r}"
            )
            if first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "args": args_snapshot,
                    "expected": expected,
                    "actual": None,
                    "error_type": type(err).__name__,
                    "error_message": str(err),
                }
            continue
        expected_list = list(expected)

        try:
            actual, _stats = _run_program_with_stats(
                program=program,
                init_bag=init_bag,
                output_tokens=out_tuple,
                max_steps=max_steps,
                max_tokens=max_tokens,
            )
        except PotetoFractranError as err:
            if first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "args": args_snapshot,
                    "expected": expected_list,
                    "actual": None,
                    "error_type": type(err).__name__,
                    "error_message": str(err),
                }
            continue

        if actual == expected_list:
            num_passed += 1
        elif first_failure is None:
            first_failure = {
                "test_index": idx,
                "args": args_snapshot,
                "expected": expected_list,
                "actual": actual,
                "error_type": "WrongAnswer",
                "error_message": f"Expected {expected_list!r}, got {actual!r}",
            }

    passed = num_passed == num_total
    return {
        "passed": passed,
        "num_passed": num_passed,
        "num_total": num_total,
        "error_type": None if first_failure is None else first_failure["error_type"],
        "error_message": None if first_failure is None else first_failure["error_message"],
        "first_failure": first_failure,
    }


__all__ = [
    "EMPTY_KEYWORD",
    "START_TOKEN",
    "MAX_RULES",
    "MAX_TOKENS",
    "DEFAULT_MAX_STEPS",
    "PotetoFractranError",
    "PotetoFractranParseError",
    "PotetoFractranRuntimeError",
    "PotetoFractranInputError",
    "PotetoFractranStepLimitError",
    "PotetoFractranOverflowError",
    "FractranRule",
    "FractranProgram",
    "parse_fractran",
    "build_init_bag",
    "run_program_with_stats",
    "run_fractran_with_stats",
    "run_fractran",
    "evaluate_tests",
]
