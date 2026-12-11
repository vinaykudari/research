"""PotetoSubleq: A symbolic One-Instruction-Set Computer (OISC SUBLEQ) language.

Every instruction has the single form `A B C` (with `A B` shorthand where omitted
`C` defaults to `NEXT`, i.e., `pc + 3`), stored in the same flat mutable integer
memory array as `.data` and `.zero` storage — making self-modifying code
first-class for indirect array indexing.

Memory-mapped negative constants:
- `HALT`  (-1): branching to `C = HALT` halts immediately and returns `out`.
- `IN`    (-2): reading `A = IN` pops the next integer from the input queue.
- `OUT`   (-3): writing `B = OUT` appends `mem[A]` to `out` and advances `pc + 3`.
- `INLEN` (-4): reading `A = INLEN` reads the remaining unread input count.
"""

from __future__ import annotations

import copy
import re
from collections import deque
from dataclasses import dataclass
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

HALT = -1
IN = -2
OUT = -3
INLEN = -4

BUILTIN_CONSTANTS: dict[str, int] = {
    "HALT": HALT,
    "IN": IN,
    "OUT": OUT,
    "INLEN": INLEN,
}

RESERVED_NAMES: frozenset[str] = frozenset(set(BUILTIN_CONSTANTS.keys()) | {"NEXT"})

DEFAULT_MAX_WORDS = 2048
DEFAULT_MAX_STEPS = 300_000
DEFAULT_MAX_ABS_INT = 10**18
MAX_ZERO_BLOCK = 256

_INT_RE = re.compile(r"^[+-]?\d+$")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_LABEL_OFFSET_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)([+-]\d+)$")


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PotetoSubleqError(Exception):
    """Base exception for all PotetoSubleq errors."""


class PotetoSubleqParseError(PotetoSubleqError):
    """Syntax, label, directive, or assembly error."""


class PotetoSubleqRuntimeError(PotetoSubleqError):
    """Base exception for PotetoSubleq execution errors."""


class PotetoSubleqMemoryError(PotetoSubleqRuntimeError):
    """Out-of-bounds memory access or illegal memory-mapped operand error."""


class PotetoSubleqInputError(PotetoSubleqRuntimeError):
    """Input queue exhausted or invalid input value."""


class PotetoSubleqStepLimitError(PotetoSubleqRuntimeError):
    """Execution exceeded the configured step limit."""


# ---------------------------------------------------------------------------
# Program Representation & Strict Equality
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SubleqProgram:
    """Assembled PotetoSubleq program image."""

    words: tuple[int, ...]
    labels: dict[str, int]

    @property
    def size(self) -> int:
        return len(self.words)


def strict_equal(a: Any, b: Any) -> bool:
    """Strict structural equality where bool != int."""
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(strict_equal(x, y) for x, y in zip(a, b))
    return a == b


# ---------------------------------------------------------------------------
# Two-Pass Symbolic Assembler
# ---------------------------------------------------------------------------


def _resolve_operand(
    token: str,
    labels: dict[str, int],
    *,
    line_no: int,
    next_addr: int | None,
    max_abs_int: int,
) -> int:
    """Resolve an operand token to an integer memory word."""
    if _INT_RE.match(token):
        val = int(token)
        if abs(val) > max_abs_int:
            raise PotetoSubleqParseError(
                f"Line {line_no}: integer literal {val} exceeds magnitude limit {max_abs_int}"
            )
        return val

    if token == "NEXT":
        if next_addr is None:
            raise PotetoSubleqParseError(
                f"Line {line_no}: 'NEXT' is only valid as an instruction operand"
            )
        return next_addr

    if token in BUILTIN_CONSTANTS:
        return BUILTIN_CONSTANTS[token]

    if _IDENT_RE.match(token):
        if token not in labels:
            raise PotetoSubleqParseError(
                f"Line {line_no}: undefined label {token!r}"
            )
        return labels[token]

    m = _LABEL_OFFSET_RE.match(token)
    if m:
        name, offset_str = m.group(1), m.group(2)
        if name in RESERVED_NAMES:
            raise PotetoSubleqParseError(
                f"Line {line_no}: offset syntax is not allowed on built-in constant {name!r}"
            )
        if name not in labels:
            raise PotetoSubleqParseError(
                f"Line {line_no}: undefined label {name!r} in {token!r}"
            )
        val = labels[name] + int(offset_str)
        if abs(val) > max_abs_int:
            raise PotetoSubleqParseError(
                f"Line {line_no}: resolved value {val} exceeds magnitude limit {max_abs_int}"
            )
        return val

    raise PotetoSubleqParseError(
        f"Line {line_no}: invalid operand syntax {token!r}"
    )


def assemble(
    source: str,
    max_words: int = DEFAULT_MAX_WORDS,
    max_abs_int: int = DEFAULT_MAX_ABS_INT,
) -> SubleqProgram:
    """Assemble PotetoSubleq symbolic source into a flat SubleqProgram image."""
    if not isinstance(source, str):
        raise PotetoSubleqParseError(
            f"Source must be a string, got {type(source).__name__}"
        )

    labels: dict[str, int] = {}
    # Each entry: (kind, line_no, base_addr, payload)
    # kind in {"instr", "data", "zero"}
    items: list[tuple[str, int, int, Any]] = []
    addr = 0

    for line_no, raw_line in enumerate(source.splitlines(), start=1):
        # Strip `#` comments
        code = raw_line.split("#", 1)[0].strip()
        if not code:
            continue

        tokens = code.split()
        idx = 0

        # Parse zero or more leading label definitions (`name:`)
        while idx < len(tokens) and tokens[idx].endswith(":"):
            label_tok = tokens[idx]
            label_name = label_tok[:-1]
            if not _IDENT_RE.match(label_name):
                raise PotetoSubleqParseError(
                    f"Line {line_no}: invalid label name {label_tok!r}"
                )
            if label_name in RESERVED_NAMES:
                raise PotetoSubleqParseError(
                    f"Line {line_no}: cannot use reserved name {label_name!r} as a label"
                )
            if label_name in labels:
                raise PotetoSubleqParseError(
                    f"Line {line_no}: duplicate label definition {label_name!r}"
                )
            labels[label_name] = addr
            idx += 1

        rest = tokens[idx:]
        if not rest:
            continue

        # Reject stray colons in remaining tokens
        for tok in rest:
            if ":" in tok:
                raise PotetoSubleqParseError(
                    f"Line {line_no}: unexpected ':' in token {tok!r}"
                )

        head = rest[0]
        if head.startswith("."):
            if head == ".data":
                vals = rest[1:]
                if not vals:
                    raise PotetoSubleqParseError(
                        f"Line {line_no}: '.data' requires at least one value"
                    )
                if addr + len(vals) > max_words:
                    raise PotetoSubleqParseError(
                        f"Line {line_no}: program size exceeds limit of {max_words} words"
                    )
                items.append(("data", line_no, addr, vals))
                addr += len(vals)
            elif head == ".zero":
                if len(rest) != 2 or not _INT_RE.match(rest[1]):
                    raise PotetoSubleqParseError(
                        f"Line {line_no}: '.zero' expects a single integer count N (1 <= N <= {MAX_ZERO_BLOCK})"
                    )
                count = int(rest[1])
                if count < 1 or count > MAX_ZERO_BLOCK:
                    raise PotetoSubleqParseError(
                        f"Line {line_no}: '.zero' count {count} out of range 1..{MAX_ZERO_BLOCK}"
                    )
                if addr + count > max_words:
                    raise PotetoSubleqParseError(
                        f"Line {line_no}: program size exceeds limit of {max_words} words"
                    )
                items.append(("zero", line_no, addr, count))
                addr += count
            else:
                raise PotetoSubleqParseError(
                    f"Line {line_no}: unknown directive {head!r}"
                )
        else:
            if len(rest) == 2:
                ops = [rest[0], rest[1], "NEXT"]
            elif len(rest) == 3:
                ops = [rest[0], rest[1], rest[2]]
            else:
                raise PotetoSubleqParseError(
                    f"Line {line_no}: SUBLEQ instruction requires 2 or 3 operands, got {len(rest)}"
                )
            if addr + 3 > max_words:
                raise PotetoSubleqParseError(
                    f"Line {line_no}: program size exceeds limit of {max_words} words"
                )
            items.append(("instr", line_no, addr, ops))
            addr += 3

    if addr == 0:
        raise PotetoSubleqParseError("Program is empty (0 words assembled)")

    # Pass 2: resolve all symbols into flat integer memory image
    words: list[int] = []
    for kind, line_no, base_addr, payload in items:
        if kind == "zero":
            words.extend([0] * payload)
        elif kind == "data":
            for tok in payload:
                words.append(
                    _resolve_operand(
                        tok,
                        labels,
                        line_no=line_no,
                        next_addr=None,
                        max_abs_int=max_abs_int,
                    )
                )
        elif kind == "instr":
            next_addr = base_addr + 3
            for tok in payload:
                words.append(
                    _resolve_operand(
                        tok,
                        labels,
                        line_no=line_no,
                        next_addr=next_addr,
                        max_abs_int=max_abs_int,
                    )
                )

    return SubleqProgram(words=tuple(words), labels=labels)


# ---------------------------------------------------------------------------
# Virtual Machine
# ---------------------------------------------------------------------------


def _execute_program(
    program: SubleqProgram,
    inputs: Sequence[int],
    max_steps: int = DEFAULT_MAX_STEPS,
    max_abs_int: int = DEFAULT_MAX_ABS_INT,
) -> tuple[list[int], dict[str, Any]]:
    """Execute an assembled SubleqProgram and return `(output_list, stats_dict)`."""
    if not isinstance(inputs, (list, tuple)):
        raise PotetoSubleqInputError(
            f"Inputs must be a list or tuple of ints, got {type(inputs).__name__}"
        )
    in_queue: deque[int] = deque()
    for idx, val in enumerate(inputs):
        if type(val) is not int:
            raise PotetoSubleqInputError(
                f"Input element at index {idx} must be int, got {type(val).__name__}"
            )
        if abs(val) > max_abs_int:
            raise PotetoSubleqRuntimeError(
                f"Input value at index {idx} exceeds magnitude limit {max_abs_int}"
            )
        in_queue.append(val)

    mem = list(program.words)
    mem_len = len(mem)
    pc = 0
    out: list[int] = []
    steps = 0
    mem_writes = 0

    while True:
        if pc == HALT:
            stats: dict[str, Any] = {
                "steps": steps,
                "program_words": mem_len,
                "mem_writes": mem_writes,
                "unread_inputs": len(in_queue),
                "final_pc": pc,
                "output_count": len(out),
            }
            return out, stats

        if pc < 0 or pc + 2 >= mem_len:
            raise PotetoSubleqMemoryError(
                f"PC out of bounds: pc={pc} (requires pc..pc+2 within 0..{mem_len - 1})"
            )

        steps += 1
        if steps > max_steps:
            raise PotetoSubleqStepLimitError(
                f"Step limit ({max_steps}) exceeded at pc={pc}"
            )

        a = mem[pc]
        b = mem[pc + 1]
        c = mem[pc + 2]

        # Read source value from operand A
        if a == IN:
            if not in_queue:
                raise PotetoSubleqInputError(
                    f"Input queue exhausted on IN read at pc={pc}"
                )
            src_val = in_queue.popleft()
        elif a == INLEN:
            src_val = len(in_queue)
        elif 0 <= a < mem_len:
            src_val = mem[a]
        else:
            raise PotetoSubleqMemoryError(
                f"Invalid source address A={a} at pc={pc} (memory size {mem_len})"
            )

        # Output destination B == OUT (-3): emit src_val and advance pc + 3
        if b == OUT:
            out.append(src_val)
            pc = pc + 3
            continue

        # Normal mutable memory write to B
        if b < 0 or b >= mem_len:
            raise PotetoSubleqMemoryError(
                f"Invalid destination address B={b} at pc={pc} (memory size {mem_len})"
            )

        res = mem[b] - src_val
        if abs(res) > max_abs_int:
            raise PotetoSubleqRuntimeError(
                f"Integer overflow at pc={pc}: |{res}| exceeds limit {max_abs_int}"
            )

        mem[b] = res
        mem_writes += 1

        if res <= 0:
            pc = c
        else:
            pc = pc + 3


def run_subleq_with_stats(
    source: str,
    inputs: Sequence[int],
    max_steps: int = DEFAULT_MAX_STEPS,
    max_words: int = DEFAULT_MAX_WORDS,
    max_abs_int: int = DEFAULT_MAX_ABS_INT,
) -> tuple[list[int], dict[str, Any]]:
    """Assemble and execute PotetoSubleq `source` on `inputs`, returning `(out, stats)`."""
    program = assemble(source, max_words=max_words, max_abs_int=max_abs_int)
    return _execute_program(
        program=program,
        inputs=inputs,
        max_steps=max_steps,
        max_abs_int=max_abs_int,
    )


def run_subleq(
    source: str,
    inputs: Sequence[int],
    max_steps: int = DEFAULT_MAX_STEPS,
    max_words: int = DEFAULT_MAX_WORDS,
    max_abs_int: int = DEFAULT_MAX_ABS_INT,
) -> list[int]:
    """Assemble and execute PotetoSubleq `source` on `inputs`, returning `out` list[int]."""
    out, _ = run_subleq_with_stats(
        source=source,
        inputs=inputs,
        max_steps=max_steps,
        max_words=max_words,
        max_abs_int=max_abs_int,
    )
    return out


def evaluate_tests(
    source: str,
    tests: Sequence[tuple[Sequence[Any], Any]],
    max_steps: int = DEFAULT_MAX_STEPS,
) -> dict[str, Any]:
    """Evaluate PotetoSubleq `source` against `((input_list,), expected_output_list)` tests."""
    num_total = len(tests)
    try:
        program = assemble(source)
    except PotetoSubleqError as err:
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
        args_snapshot = copy.deepcopy(list(raw_args))
        if len(raw_args) != 1:
            err = PotetoSubleqInputError(
                f"Expected single input_list argument, got {len(raw_args)} argument(s)"
            )
            if first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "args": args_snapshot,
                    "expected": copy.deepcopy(expected),
                    "actual": None,
                    "error_type": type(err).__name__,
                    "error_message": str(err),
                }
            continue

        input_list = raw_args[0]
        try:
            actual, _ = _execute_program(
                program=program,
                inputs=input_list,
                max_steps=max_steps,
            )
        except PotetoSubleqError as err:
            if first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "args": args_snapshot,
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
                "args": args_snapshot,
                "expected": copy.deepcopy(expected),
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
    "HALT",
    "IN",
    "OUT",
    "INLEN",
    "BUILTIN_CONSTANTS",
    "RESERVED_NAMES",
    "DEFAULT_MAX_WORDS",
    "DEFAULT_MAX_STEPS",
    "DEFAULT_MAX_ABS_INT",
    "MAX_ZERO_BLOCK",
    "PotetoSubleqError",
    "PotetoSubleqParseError",
    "PotetoSubleqRuntimeError",
    "PotetoSubleqMemoryError",
    "PotetoSubleqInputError",
    "PotetoSubleqStepLimitError",
    "SubleqProgram",
    "strict_equal",
    "assemble",
    "run_subleq",
    "run_subleq_with_stats",
    "evaluate_tests",
]
