"""PotetoMarkov: Pure Ordered Priority String-Rewriting (Markov Normal Algorithms).

Zero variables, zero loops, zero arithmetic, zero functions — computation is
expressed exclusively as a top-to-bottom priority-ordered sequence of string
substitution rules (`<LHS> -> <RHS>` or halting `<LHS> ->. <RHS>`).

Exact semantics:
  - Full-line comments begin with `//` (after optional leading whitespace).
    Blank lines are ignored. No inline comments.
  - Every other line is ONE rewrite rule:
      `<LHS> -> <RHS>`   (regular rule: rewrite and restart from rule 1)
      `<LHS> ->. <RHS>`  (halting rule: rewrite and halt immediately)
  - Whitespace separates `<LHS>`, the arrow (`->` or `->.`), and `<RHS>`.
    Spaces inside `<LHS>` or `<RHS>` are forbidden; only visible ASCII
    characters (codepoints 33..126) are permitted.
  - The exact token `EPS` denotes the empty string `""`.
  - Execution starts with `s = input_str`. On each step:
      1. Scan rules from top to bottom for the FIRST rule whose `lhs` occurs
         as a substring of `s` (`s.find(lhs) != -1`).
      2. If no rule matches, halt and return `s`.
      3. Replace ONLY the leftmost occurrence of `lhs` in `s` with `rhs`.
      4. Enforce `len(s) <= max_len` (else raise `PotetoMarkovLengthError`).
      5. If the matched rule is halting (`->.`), halt immediately and return `s`.
    If more than `max_steps` rewrites would be needed, raise
    `PotetoMarkovStepLimitError`.

Public API:
  - `parse(source: str) -> Program`
  - `run_markov(source: str, input_str: str, max_steps: int = 100_000, max_len: int = 4_000) -> str`
  - `run_markov_with_stats(source: str, input_str: str, max_steps: int = 100_000, max_len: int = 4_000) -> tuple[str, dict[str, Any]]`
  - `evaluate_tests(source: str, tests: Sequence[tuple[tuple[str], str]], max_steps: int = 100_000, max_len: int = 4_000) -> dict[str, Any]`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PotetoMarkovError(Exception):
    """Base exception for all PotetoMarkov parse and runtime errors."""


class PotetoMarkovParseError(PotetoMarkovError):
    """Syntax or lexical error in a PotetoMarkov rule file."""

    def __init__(self, message: str, line: int | None = None) -> None:
        self.message = message
        self.line = line
        full = f"[line {line}] {message}" if line is not None else message
        super().__init__(full)


class PotetoMarkovRuntimeError(PotetoMarkovError):
    """Base exception for PotetoMarkov execution errors."""


class PotetoMarkovTypeError(PotetoMarkovRuntimeError):
    """Invalid input or configuration type."""


class PotetoMarkovStepLimitError(PotetoMarkovRuntimeError):
    """Execution exceeded the configured rewrite step limit."""


class PotetoMarkovLengthError(PotetoMarkovRuntimeError):
    """Working string length exceeded the configured maximum length."""


# ---------------------------------------------------------------------------
# AST / Program Representation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    """Single Markov Normal Algorithm rewrite rule."""

    lhs: str
    rhs: str
    halting: bool
    line: int


@dataclass(frozen=True)
class Program:
    """Parsed priority-ordered sequence of Markov rewrite rules."""

    rules: tuple[Rule, ...]


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def _validate_visible_ascii(token: str, role: str, line_no: int) -> None:
    for ch in token:
        code = ord(ch)
        if code < 33 or code > 126:
            raise PotetoMarkovParseError(
                f"{role} contains non-visible-ASCII character {ch!r} (U+{code:04X}); "
                "only visible ASCII characters (0x21..0x7E) are allowed",
                line=line_no,
            )


def parse(source: str) -> Program:
    """Parse PotetoMarkov source code into a `Program`."""
    if not isinstance(source, str):
        raise PotetoMarkovParseError(
            f"Source must be a string, got {type(source).__name__}"
        )

    rules: list[Rule] = []
    for line_no, raw_line in enumerate(source.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("//"):
            continue

        parts = stripped.split()
        if len(parts) != 3:
            if len(parts) == 2 and parts[1] in ("->", "->."):
                raise PotetoMarkovParseError(
                    f"Missing <RHS> after {parts[1]!r}; use `EPS` to denote the empty string",
                    line=line_no,
                )
            if len(parts) == 2 and parts[0] in ("->", "->."):
                raise PotetoMarkovParseError(
                    f"Missing <LHS> before {parts[0]!r}; use `EPS` to denote the empty string",
                    line=line_no,
                )
            if len(parts) > 3:
                raise PotetoMarkovParseError(
                    "Malformed rule: expected exactly `<LHS> -> <RHS>` or `<LHS> ->. <RHS>` "
                    "(spaces inside <LHS>/<RHS> and inline comments are forbidden)",
                    line=line_no,
                )
            raise PotetoMarkovParseError(
                "Malformed rule: expected `<LHS> -> <RHS>` or `<LHS> ->. <RHS>` "
                "with whitespace around the arrow",
                line=line_no,
            )

        lhs_tok, arrow_tok, rhs_tok = parts
        if arrow_tok not in ("->", "->."):
            raise PotetoMarkovParseError(
                f"Invalid arrow {arrow_tok!r}; expected '->' (regular) or '->.' (halting)",
                line=line_no,
            )

        _validate_visible_ascii(lhs_tok, "<LHS>", line_no)
        _validate_visible_ascii(rhs_tok, "<RHS>", line_no)

        lhs = "" if lhs_tok == "EPS" else lhs_tok
        rhs = "" if rhs_tok == "EPS" else rhs_tok
        halting = arrow_tok == "->."
        rules.append(Rule(lhs=lhs, rhs=rhs, halting=halting, line=line_no))

    return Program(rules=tuple(rules))


# ---------------------------------------------------------------------------
# Execution Engine
# ---------------------------------------------------------------------------


def _run_program_with_stats(
    program: Program,
    input_str: str,
    max_steps: int = 100_000,
    max_len: int = 4_000,
) -> tuple[str, dict[str, Any]]:
    if not isinstance(input_str, str):
        raise PotetoMarkovTypeError(
            f"input_str must be a str, got {type(input_str).__name__}"
        )
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 0:
        raise PotetoMarkovTypeError(f"max_steps must be a non-negative int, got {max_steps!r}")
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len < 0:
        raise PotetoMarkovTypeError(f"max_len must be a non-negative int, got {max_len!r}")

    s = input_str
    max_len_seen = len(s)
    if max_len_seen > max_len:
        raise PotetoMarkovLengthError(
            f"Initial string length {max_len_seen} exceeds max_len ({max_len})"
        )

    compiled = [(r.lhs, r.rhs, r.halting, len(r.lhs)) for r in program.rules]
    num_rules = len(compiled)
    steps = 0

    while True:
        matched = False
        for lhs, rhs, halting, lhs_len in compiled:
            idx = s.find(lhs)
            if idx != -1:
                if steps >= max_steps:
                    raise PotetoMarkovStepLimitError(
                        f"Exceeded maximum step limit ({max_steps})"
                    )
                s = s[:idx] + rhs + s[idx + lhs_len :]
                steps += 1
                cur_len = len(s)
                if cur_len > max_len_seen:
                    max_len_seen = cur_len
                if cur_len > max_len:
                    raise PotetoMarkovLengthError(
                        f"String length {cur_len} exceeded max_len ({max_len}) at step {steps}"
                    )
                if halting:
                    return s, {
                        "steps": steps,
                        "max_len_seen": max_len_seen,
                        "halted_by_rule": True,
                        "num_rules": num_rules,
                    }
                matched = True
                break
        if not matched:
            return s, {
                "steps": steps,
                "max_len_seen": max_len_seen,
                "halted_by_rule": False,
                "num_rules": num_rules,
            }


def run_markov_with_stats(
    source: str,
    input_str: str,
    max_steps: int = 100_000,
    max_len: int = 4_000,
) -> tuple[str, dict[str, Any]]:
    """Parse `source` and execute it on `input_str`, returning `(output, stats)`."""
    program = parse(source)
    return _run_program_with_stats(
        program=program,
        input_str=input_str,
        max_steps=max_steps,
        max_len=max_len,
    )


def run_markov(
    source: str,
    input_str: str,
    max_steps: int = 100_000,
    max_len: int = 4_000,
) -> str:
    """Parse `source` and execute it on `input_str`, returning the final output string."""
    out, _ = run_markov_with_stats(
        source=source,
        input_str=input_str,
        max_steps=max_steps,
        max_len=max_len,
    )
    return out


# ---------------------------------------------------------------------------
# Study-01 / Study-02 Test Evaluator
# ---------------------------------------------------------------------------


def evaluate_tests(
    source: str,
    tests: Sequence[tuple[tuple[str], str]],
    max_steps: int = 100_000,
    max_len: int = 4_000,
) -> dict[str, Any]:
    """Evaluate PotetoMarkov `source` against a sequence of `((input_str,), expected_str)` tests."""
    num_total = len(tests)
    try:
        program = parse(source)
    except PotetoMarkovError as err:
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
        if isinstance(raw_args, (tuple, list)) and len(raw_args) == 1:
            input_str = raw_args[0]
            args_snapshot = [input_str]
        else:
            err = PotetoMarkovTypeError(
                f"Test #{idx} must provide a 1-tuple `(input_str,)`, got {raw_args!r}"
            )
            if first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "args": list(raw_args) if isinstance(raw_args, (tuple, list)) else [raw_args],
                    "expected": expected,
                    "actual": None,
                    "error_type": type(err).__name__,
                    "error_message": str(err),
                }
            continue

        try:
            actual, _stats = _run_program_with_stats(
                program=program,
                input_str=input_str,
                max_steps=max_steps,
                max_len=max_len,
            )
        except PotetoMarkovError as err:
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

        if isinstance(actual, str) and isinstance(expected, str) and actual == expected:
            num_passed += 1
        elif first_failure is None:
            first_failure = {
                "test_index": idx,
                "args": args_snapshot,
                "expected": expected,
                "actual": actual,
                "error_type": None,
                "error_message": None,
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
    "PotetoMarkovError",
    "PotetoMarkovParseError",
    "PotetoMarkovRuntimeError",
    "PotetoMarkovTypeError",
    "PotetoMarkovStepLimitError",
    "PotetoMarkovLengthError",
    "Rule",
    "Program",
    "parse",
    "run_markov",
    "run_markov_with_stats",
    "evaluate_tests",
]
