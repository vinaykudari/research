"""PotetoCA: 1D Synchronous Parallel Cellular Automaton Local-Rule Language.

Zero instruction pointer, zero variables, zero global memory — every cell on a
1D bounded tape of length ``N >= 1`` updates simultaneously in lockstep via a
top-to-bottom priority-ordered local 3-cell neighborhood rule table:

    <L> <C> <R> -> <N>

Exact semantics:
  - Tape cells occupy indices ``0 .. N-1``, initialized from ``input_str``.
    Out-of-bounds neighbors at indices ``-1`` and ``N`` are immutable boundary
    wall characters ``'#'``.
  - States are single visible ASCII characters (codepoints 33..126) excluding
    the three reserved syntax characters:
      - ``'#'``: boundary wall (allowed in ``<L>`` and ``<R>`` only; never ``<C>``,
        ``<N>``, or ``input_str``).
      - ``'*'``: single-cell wildcard (allowed in ``<L>``, ``<C>``, ``<R>``,
        matching ANY single character including ``'#'``; never ``<N>`` or
        ``input_str``).
      - ``'='``: keep-self output token (allowed in ``<N>`` only, meaning
        "keep current center state ``C``"; useful for priority pass-through
        rules; never a tape state).
  - Comments and blank lines: full-line comments starting with ``//`` (after
    optional leading whitespace) and blank lines are ignored. Inline comments
    are forbidden.
  - Program limits: at most ``MAX_STATES = 48`` distinct state characters
    (excluding ``'#'``, ``'*'``, ``'='``) and at most ``MAX_RULES = 400`` rules.
  - Synchronous parallel execution for tick ``t = 1 .. max_steps`` (default 500):
      1. For every cell ``i`` in ``0 .. N-1`` simultaneously (reading ONLY from
         the previous tick's ``old_tape``):
           - ``L = '#' if i == 0 else old_tape[i - 1]``
           - ``C = old_tape[i]``
           - ``R = '#' if i == N - 1 else old_tape[i + 1]``
           - Scan rules top-to-bottom; apply the FIRST matching rule, setting
             ``new_tape[i] = C if rule.out == '=' else rule.out``.
           - If no rule matches, ``new_tape[i] = C`` (default identity).
      2. If ``new_tape == old_tape``, HALT (fixed point reached) and return
         ``"".join(new_tape)``.
      3. Otherwise set ``old_tape = new_tape`` and continue.
    If no fixed point is reached within ``max_steps`` ticks, raise
    ``PotetoCAStepLimitError``.

Public API:
  - ``parse_ca(source: str, max_states: int = 48, max_rules: int = 400) -> CAProgram``
  - ``run_ca(source: str, input_str: str, max_steps: int = 500) -> str``
  - ``run_ca_with_stats(source: str, input_str: str, max_steps: int = 500) -> tuple[str, dict[str, Any]]``
  - ``evaluate_tests(source: str, tests: Sequence[tuple[tuple[str], str]], max_steps: int = 500) -> dict[str, Any]``
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WALL = "#"
WILDCARD = "*"
KEEP = "="

RESERVED_STATE_CHARS: frozenset[str] = frozenset({WALL, WILDCARD, KEEP})

MAX_STATES = 48
MAX_RULES = 400
DEFAULT_MAX_STEPS = 500


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PotetoCAError(Exception):
    """Base exception for all PotetoCA parse and runtime errors."""


class PotetoCAParseError(PotetoCAError):
    """Syntax, lexical, state-limit, or rule-limit error in a PotetoCA program."""

    def __init__(self, message: str, line: int | None = None) -> None:
        self.message = message
        self.line = line
        full = f"[line {line}] {message}" if line is not None else message
        super().__init__(full)


class PotetoCARuntimeError(PotetoCAError):
    """Base exception for PotetoCA execution errors."""


class PotetoCAInputError(PotetoCARuntimeError):
    """Invalid input tape or runtime configuration parameter."""


class PotetoCAStepLimitError(PotetoCARuntimeError):
    """Execution did not reach a fixed point within the configured tick limit."""


# ---------------------------------------------------------------------------
# Program Representation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CARule:
    """Single 3-cell neighborhood local transition rule ``<L> <C> <R> -> <N>``."""

    left: str
    center: str
    right: str
    out: str
    line: int


@dataclass(frozen=True)
class CAProgram:
    """Parsed priority-ordered PotetoCA local rule table."""

    rules: tuple[CARule, ...]
    states: frozenset[str]
    _cache: dict[tuple[str, str, str], str] = field(
        default_factory=dict, repr=False, compare=False, hash=False
    )

    def lookup(self, left: str, center: str, right: str) -> str:
        """Evaluate the first matching rule for ``(left, center, right)``."""
        key = (left, center, right)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        res = center
        for rule in self.rules:
            if (
                (rule.left == WILDCARD or rule.left == left)
                and (rule.center == WILDCARD or rule.center == center)
                and (rule.right == WILDCARD or rule.right == right)
            ):
                res = center if rule.out == KEEP else rule.out
                break
        self._cache[key] = res
        return res


# ---------------------------------------------------------------------------
# Validation & Parser
# ---------------------------------------------------------------------------


def _is_visible_ascii(ch: str) -> bool:
    code = ord(ch)
    return 33 <= code <= 126


def _validate_token_single_visible_ascii(token: str, role: str, line_no: int) -> str:
    if len(token) != 1:
        raise PotetoCAParseError(
            f"{role} must be a single character, got {token!r}",
            line=line_no,
        )
    if not _is_visible_ascii(token):
        raise PotetoCAParseError(
            f"{role} must be a visible ASCII character (0x21..0x7E), "
            f"got {token!r} (U+{ord(token):04X})",
            line=line_no,
        )
    return token


def parse_ca(
    source: str,
    max_states: int = MAX_STATES,
    max_rules: int = MAX_RULES,
) -> CAProgram:
    """Parse PotetoCA source code into a validated :class:`CAProgram`."""
    if not isinstance(source, str):
        raise PotetoCAParseError(
            f"Source must be a string, got {type(source).__name__}"
        )
    if not isinstance(max_states, int) or isinstance(max_states, bool) or max_states < 0:
        raise PotetoCAParseError(
            f"max_states must be a non-negative int, got {max_states!r}"
        )
    if not isinstance(max_rules, int) or isinstance(max_rules, bool) or max_rules < 0:
        raise PotetoCAParseError(
            f"max_rules must be a non-negative int, got {max_rules!r}"
        )

    rules: list[CARule] = []
    states: set[str] = set()

    for line_no, raw_line in enumerate(source.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("//"):
            continue

        parts = stripped.split()
        if len(parts) != 5 or parts[3] != "->":
            raise PotetoCAParseError(
                "Malformed rule: expected exact form `<L> <C> <R> -> <N>` "
                "with 5 whitespace-separated tokens (inline comments are forbidden)",
                line=line_no,
            )

        left_tok, center_tok, right_tok, _arrow_tok, out_tok = parts

        left = _validate_token_single_visible_ascii(left_tok, "<L>", line_no)
        center = _validate_token_single_visible_ascii(center_tok, "<C>", line_no)
        right = _validate_token_single_visible_ascii(right_tok, "<R>", line_no)
        out = _validate_token_single_visible_ascii(out_tok, "<N>", line_no)

        if left == KEEP:
            raise PotetoCAParseError(
                "`=` is reserved for keep-self in <N> and cannot be used in <L>",
                line=line_no,
            )
        if center == WALL:
            raise PotetoCAParseError(
                "Boundary wall `#` cannot appear in <C> (walls never update)",
                line=line_no,
            )
        if center == KEEP:
            raise PotetoCAParseError(
                "`=` is reserved for keep-self in <N> and cannot be used in <C>",
                line=line_no,
            )
        if right == KEEP:
            raise PotetoCAParseError(
                "`=` is reserved for keep-self in <N> and cannot be used in <R>",
                line=line_no,
            )
        if out == WALL:
            raise PotetoCAParseError(
                "Boundary wall `#` cannot be used as output state <N>",
                line=line_no,
            )
        if out == WILDCARD:
            raise PotetoCAParseError(
                "Wildcard `*` cannot be used as output state <N>",
                line=line_no,
            )

        for ch in (left, center, right, out):
            if ch not in RESERVED_STATE_CHARS:
                states.add(ch)

        rules.append(CARule(left=left, center=center, right=right, out=out, line=line_no))

        if len(rules) > max_rules:
            raise PotetoCAParseError(
                f"Program exceeds maximum rule limit ({max_rules} rules)",
                line=line_no,
            )
        if len(states) > max_states:
            raise PotetoCAParseError(
                f"Program exceeds maximum state limit ({max_states} distinct states)",
                line=line_no,
            )

    return CAProgram(rules=tuple(rules), states=frozenset(states))


# ---------------------------------------------------------------------------
# Synchronous Execution Engine
# ---------------------------------------------------------------------------


def _validate_input_tape(input_str: str) -> None:
    if not isinstance(input_str, str):
        raise PotetoCAInputError(
            f"input_str must be a str, got {type(input_str).__name__}"
        )
    if len(input_str) < 1:
        raise PotetoCAInputError(
            "input_str must be non-empty (tape length N >= 1)"
        )
    for idx, ch in enumerate(input_str):
        if not _is_visible_ascii(ch):
            raise PotetoCAInputError(
                f"input_str[{idx}]={ch!r} (U+{ord(ch):04X}) is not visible ASCII (0x21..0x7E)"
            )
        if ch in RESERVED_STATE_CHARS:
            raise PotetoCAInputError(
                f"input_str[{idx}]={ch!r} is a reserved PotetoCA symbol (`#`, `*`, `=`)"
            )


def _run_program_with_stats(
    program: CAProgram,
    input_str: str,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> tuple[str, dict[str, Any]]:
    _validate_input_tape(input_str)
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 0:
        raise PotetoCAInputError(
            f"max_steps must be a non-negative int, got {max_steps!r}"
        )

    tape = list(input_str)
    n = len(tape)
    cache = program._cache
    lookup = program.lookup
    num_rules = len(program.rules)
    num_states = len(program.states)

    for tick in range(1, max_steps + 1):
        new_tape = [""] * n
        changed = False
        for i in range(n):
            left = WALL if i == 0 else tape[i - 1]
            center = tape[i]
            right = WALL if i == n - 1 else tape[i + 1]
            key = (left, center, right)
            nxt = cache.get(key)
            if nxt is None:
                nxt = lookup(left, center, right)
            new_tape[i] = nxt
            if nxt != center:
                changed = True

        if not changed:
            return "".join(new_tape), {
                "steps": tick - 1,
                "ticks": tick,
                "tape_length": n,
                "num_rules": num_rules,
                "num_states": num_states,
            }
        tape = new_tape

    raise PotetoCAStepLimitError(
        f"No fixed point reached within max_steps={max_steps} ticks (tape length {n})"
    )


def run_program_with_stats(
    program: CAProgram,
    input_str: str,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> tuple[str, dict[str, Any]]:
    """Synchronously execute a pre-parsed :class:`CAProgram` on ``input_str``."""
    return _run_program_with_stats(
        program=program,
        input_str=input_str,
        max_steps=max_steps,
    )


def run_ca_with_stats(
    source: str,
    input_str: str,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> tuple[str, dict[str, Any]]:
    """Parse ``source`` and synchronously execute it on ``input_str``, returning ``(output, stats)``."""
    program = parse_ca(source)
    return _run_program_with_stats(program=program, input_str=input_str, max_steps=max_steps)


def run_ca(
    source: str,
    input_str: str,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> str:
    """Parse ``source`` and synchronously execute it on ``input_str``, returning the fixed-point tape."""
    out, _ = run_ca_with_stats(source=source, input_str=input_str, max_steps=max_steps)
    return out


# ---------------------------------------------------------------------------
# Study-01 / Study-02 Test Evaluator
# ---------------------------------------------------------------------------


def evaluate_tests(
    source: str,
    tests: Sequence[tuple[tuple[str], str]],
    max_steps: int = DEFAULT_MAX_STEPS,
) -> dict[str, Any]:
    """Evaluate PotetoCA ``source`` against ``((input_str,), expected_str)`` tests.

    Returns the standard Study-01 / Study-02 result dict, using
    ``error_type = 'WrongAnswer'`` whenever a test halts with a mismatched string.
    """
    num_total = len(tests)
    try:
        program = parse_ca(source)
    except PotetoCAError as err:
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
            err = PotetoCAInputError(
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
            )
        except PotetoCAError as err:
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

        if type(actual) is str and type(expected) is str and actual == expected:
            num_passed += 1
        elif first_failure is None:
            first_failure = {
                "test_index": idx,
                "args": args_snapshot,
                "expected": expected,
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
    }


__all__ = [
    "WALL",
    "WILDCARD",
    "KEEP",
    "RESERVED_STATE_CHARS",
    "MAX_STATES",
    "MAX_RULES",
    "DEFAULT_MAX_STEPS",
    "PotetoCAError",
    "PotetoCAParseError",
    "PotetoCARuntimeError",
    "PotetoCAInputError",
    "PotetoCAStepLimitError",
    "CARule",
    "CAProgram",
    "parse_ca",
    "run_program_with_stats",
    "run_ca",
    "run_ca_with_stats",
    "evaluate_tests",
]
