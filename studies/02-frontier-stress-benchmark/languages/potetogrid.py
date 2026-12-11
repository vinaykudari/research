"""PotetoGrid2D: A 2D spatial toroidal control-flow programming language.

Programs are 2D ASCII grids (1 <= H <= 25, 1 <= W <= 60) of single-character
instructions with toroidal wrap-around, explicit visible `.` NOP cells,
directional tracks (`>`, `<`, `^`, `v`), 45-degree mirrors (`/`, `\\`),
trampolines (`#`), conditional 2D branches (`_`, `|`), an integer data stack,
three scalar registers (`A`, `B`, `C`), an infinite integer-indexed tape
(`M`, `m`), and integer stream I/O (`I`, `N`, `O`).
"""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PotetoGridError(Exception):
    """Base exception for all PotetoGrid2D errors."""


class PotetoGridParseError(PotetoGridError):
    """Grid formatting, dimension, or unknown instruction character error."""


class PotetoGridRuntimeError(PotetoGridError):
    """Base exception for PotetoGrid2D execution errors."""


class PotetoGridStackError(PotetoGridRuntimeError):
    """Stack underflow or stack overflow error."""


class PotetoGridInputError(PotetoGridRuntimeError):
    """Input queue exhausted or invalid input value."""


class PotetoGridStepLimitError(PotetoGridRuntimeError):
    """Execution exceeded the configured step limit."""


# ---------------------------------------------------------------------------
# Constants & Grid Representation
# ---------------------------------------------------------------------------

MAX_HEIGHT = 25
MAX_WIDTH = 60
DEFAULT_MAX_STEPS = 200_000
DEFAULT_MAX_STACK = 10_000
DEFAULT_MAX_ABS_INT = 10**18

VALID_INSTRUCTIONS: frozenset[str] = frozenset(
    {
        # NOP
        ".",
        " ",
        # Direction & mirrors & control
        ">",
        "<",
        "^",
        "v",
        "/",
        "\\",
        "#",
        "_",
        "|",
        "@",
        # Integer literals 0..9
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        # Stack manipulation
        ":",
        "$",
        "~",
        "o",
        "r",
        # Registers
        "A",
        "B",
        "C",
        "a",
        "b",
        "c",
        # Tape memory
        "M",
        "m",
        # Stream I/O
        "I",
        "N",
        "O",
        # Arithmetic, comparison, logic
        "+",
        "-",
        "*",
        "d",
        "%",
        "=",
        "l",
        "g",
        "!",
        "n",
    }
)


@dataclass(frozen=True)
class GridProgram:
    """Validated rectangular 2D PotetoGrid2D program."""

    rows: tuple[str, ...]
    height: int
    width: int


# ---------------------------------------------------------------------------
# Strict Equality Helper
# ---------------------------------------------------------------------------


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
# Parser
# ---------------------------------------------------------------------------


def parse_grid(source: str) -> GridProgram:
    """Parse ASCII source into a validated H x W rectangular GridProgram.

    Blank lines and lines starting with `//` are ignored. Shorter lines are
    right-padded with `.` to form an H x W rectangle (1 <= H <= 25, 1 <= W <= 60).
    """
    if not isinstance(source, str):
        raise PotetoGridParseError(
            f"Source must be a string, got {type(source).__name__}"
        )

    raw_lines = source.splitlines()
    grid_lines: list[str] = []
    for line in raw_lines:
        if line.strip() == "":
            continue
        if line.startswith("//"):
            continue
        grid_lines.append(line)

    height = len(grid_lines)
    if height < 1:
        raise PotetoGridParseError("Program grid is empty (must have at least 1 row)")
    if height > MAX_HEIGHT:
        raise PotetoGridParseError(
            f"Grid height {height} exceeds maximum allowed height {MAX_HEIGHT}"
        )

    width = max(len(line) for line in grid_lines)
    if width < 1:
        raise PotetoGridParseError("Program grid has zero width")
    if width > MAX_WIDTH:
        raise PotetoGridParseError(
            f"Grid width {width} exceeds maximum allowed width {MAX_WIDTH}"
        )

    padded_rows: list[str] = []
    for r, line in enumerate(grid_lines):
        row = line.ljust(width, ".")
        for c, ch in enumerate(row):
            if ch not in VALID_INSTRUCTIONS:
                raise PotetoGridParseError(
                    f"Row {r}, col {c}: unknown instruction character {ch!r}"
                )
        padded_rows.append(row)

    return GridProgram(rows=tuple(padded_rows), height=height, width=width)


# ---------------------------------------------------------------------------
# Interpreter / Virtual Machine
# ---------------------------------------------------------------------------


def _execute_program(
    program: GridProgram,
    inputs: Sequence[int],
    max_steps: int = DEFAULT_MAX_STEPS,
    max_stack: int = DEFAULT_MAX_STACK,
    max_abs_int: int = DEFAULT_MAX_ABS_INT,
) -> tuple[list[int], dict[str, Any]]:
    """Execute a parsed GridProgram and return `(output_list, stats_dict)`."""
    if not isinstance(inputs, (list, tuple)):
        raise PotetoGridInputError(
            f"Inputs must be a list or tuple of ints, got {type(inputs).__name__}"
        )
    in_queue: deque[int] = deque()
    for idx, val in enumerate(inputs):
        if type(val) is not int:
            raise PotetoGridInputError(
                f"Input element at index {idx} must be int, got {type(val).__name__}"
            )
        if abs(val) > max_abs_int:
            raise PotetoGridRuntimeError(
                f"Input value at index {idx} exceeds magnitude limit {max_abs_int}"
            )
        in_queue.append(val)

    rows = program.rows
    height = program.height
    width = program.width

    r = 0
    c = 0
    dr = 0
    dc = 1

    stack: list[int] = []
    regs: dict[str, int] = {"A": 0, "B": 0, "C": 0}
    tape: dict[int, int] = {}
    out: list[int] = []

    steps = 0
    active_ops = 0
    max_stack_depth = 0
    visited: set[tuple[int, int]] = set()

    def push(value: int) -> None:
        nonlocal max_stack_depth
        if abs(value) > max_abs_int:
            raise PotetoGridRuntimeError(
                f"Integer overflow: |{value}| exceeds limit {max_abs_int}"
            )
        if len(stack) >= max_stack:
            raise PotetoGridStackError(
                f"Stack overflow: depth exceeds limit {max_stack}"
            )
        stack.append(value)
        if len(stack) > max_stack_depth:
            max_stack_depth = len(stack)

    def pop(op: str) -> int:
        if not stack:
            raise PotetoGridStackError(
                f"Stack underflow on {op!r} at ({r}, {c})"
            )
        return stack.pop()

    def need(k: int, op: str) -> None:
        if len(stack) < k:
            raise PotetoGridStackError(
                f"Stack underflow on {op!r} at ({r}, {c}): "
                f"requires {k} item(s), found {len(stack)}"
            )

    while True:
        steps += 1
        if steps > max_steps:
            raise PotetoGridStepLimitError(
                f"Step limit ({max_steps}) exceeded at ({r}, {c})"
            )

        visited.add((r, c))
        op = rows[r][c]

        if op == "." or op == " ":
            pass
        else:
            active_ops += 1
            if op == "@":
                stats: dict[str, Any] = {
                    "steps": steps,
                    "active_ops": active_ops,
                    "height": height,
                    "width": width,
                    "max_stack_depth": max_stack_depth,
                    "final_stack": list(stack),
                    "final_regs": dict(regs),
                    "tape_cells_used": len(tape),
                    "unread_inputs": len(in_queue),
                    "final_pos": (r, c),
                    "unique_cells_visited": len(visited),
                }
                return out, stats
            elif op == ">":
                dr, dc = 0, 1
            elif op == "<":
                dr, dc = 0, -1
            elif op == "^":
                dr, dc = -1, 0
            elif op == "v":
                dr, dc = 1, 0
            elif op == "/":
                dr, dc = -dc, -dr
            elif op == "\\":
                dr, dc = dc, dr
            elif op == "#":
                r = (r + dr) % height
                c = (c + dc) % width
            elif op == "_":
                x = pop(op)
                dr, dc = (0, 1) if x == 0 else (0, -1)
            elif op == "|":
                x = pop(op)
                dr, dc = (1, 0) if x == 0 else (-1, 0)
            elif "0" <= op <= "9":
                push(ord(op) - 48)
            elif op == ":":
                need(1, op)
                push(stack[-1])
            elif op == "$":
                pop(op)
            elif op == "~":
                need(2, op)
                stack[-2], stack[-1] = stack[-1], stack[-2]
            elif op == "o":
                need(2, op)
                push(stack[-2])
            elif op == "r":
                need(3, op)
                a, b, cv = stack[-3], stack[-2], stack[-1]
                stack[-3], stack[-2], stack[-1] = b, cv, a
            elif op == "A" or op == "B" or op == "C":
                regs[op] = pop(op)
            elif op == "a":
                push(regs["A"])
            elif op == "b":
                push(regs["B"])
            elif op == "c":
                push(regs["C"])
            elif op == "M":
                need(2, op)
                val = stack.pop()
                addr = stack.pop()
                tape[addr] = val
            elif op == "m":
                addr = pop(op)
                push(tape.get(addr, 0))
            elif op == "I":
                if not in_queue:
                    raise PotetoGridInputError(
                        f"Input queue exhausted on 'I' at ({r}, {c})"
                    )
                push(in_queue.popleft())
            elif op == "N":
                push(len(in_queue))
            elif op == "O":
                out.append(pop(op))
            elif op == "+":
                need(2, op)
                b = stack.pop()
                a = stack.pop()
                push(a + b)
            elif op == "-":
                need(2, op)
                b = stack.pop()
                a = stack.pop()
                push(a - b)
            elif op == "*":
                need(2, op)
                b = stack.pop()
                a = stack.pop()
                push(a * b)
            elif op == "d":
                need(2, op)
                b = stack.pop()
                a = stack.pop()
                if b == 0:
                    raise PotetoGridRuntimeError(
                        f"Division by zero on 'd' at ({r}, {c})"
                    )
                push(a // b)
            elif op == "%":
                need(2, op)
                b = stack.pop()
                a = stack.pop()
                if b == 0:
                    raise PotetoGridRuntimeError(
                        f"Modulo by zero on '%' at ({r}, {c})"
                    )
                push(a % b)
            elif op == "=":
                need(2, op)
                b = stack.pop()
                a = stack.pop()
                push(1 if a == b else 0)
            elif op == "l":
                need(2, op)
                b = stack.pop()
                a = stack.pop()
                push(1 if a < b else 0)
            elif op == "g":
                need(2, op)
                b = stack.pop()
                a = stack.pop()
                push(1 if a > b else 0)
            elif op == "!":
                x = pop(op)
                push(1 if x == 0 else 0)
            elif op == "n":
                x = pop(op)
                push(-x)
            else:
                raise PotetoGridParseError(
                    f"Row {r}, col {c}: unknown instruction character {op!r}"
                )

        r = (r + dr) % height
        c = (c + dc) % width


def run_grid_with_stats(
    source: str,
    inputs: Sequence[int],
    max_steps: int = DEFAULT_MAX_STEPS,
    max_stack: int = DEFAULT_MAX_STACK,
    max_abs_int: int = DEFAULT_MAX_ABS_INT,
) -> tuple[list[int], dict[str, Any]]:
    """Parse and run PotetoGrid2D `source` on `inputs`, returning `(output, stats)`."""
    program = parse_grid(source)
    return _execute_program(
        program=program,
        inputs=inputs,
        max_steps=max_steps,
        max_stack=max_stack,
        max_abs_int=max_abs_int,
    )


def run_grid(
    source: str,
    inputs: Sequence[int],
    max_steps: int = DEFAULT_MAX_STEPS,
    max_stack: int = DEFAULT_MAX_STACK,
    max_abs_int: int = DEFAULT_MAX_ABS_INT,
) -> list[int]:
    """Parse and run PotetoGrid2D `source` on `inputs`, returning `out` list[int]."""
    out, _ = run_grid_with_stats(
        source=source,
        inputs=inputs,
        max_steps=max_steps,
        max_stack=max_stack,
        max_abs_int=max_abs_int,
    )
    return out


def evaluate_tests(
    source: str,
    tests: Sequence[tuple[Sequence[Any], Any]],
    max_steps: int = DEFAULT_MAX_STEPS,
) -> dict[str, Any]:
    """Evaluate PotetoGrid2D `source` against `((input_list,), expected_output_list)` tests."""
    num_total = len(tests)
    try:
        program = parse_grid(source)
    except PotetoGridError as err:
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
            err = PotetoGridInputError(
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
        except PotetoGridError as err:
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
    "MAX_HEIGHT",
    "MAX_WIDTH",
    "DEFAULT_MAX_STEPS",
    "DEFAULT_MAX_STACK",
    "DEFAULT_MAX_ABS_INT",
    "VALID_INSTRUCTIONS",
    "PotetoGridError",
    "PotetoGridParseError",
    "PotetoGridRuntimeError",
    "PotetoGridStackError",
    "PotetoGridInputError",
    "PotetoGridStepLimitError",
    "GridProgram",
    "strict_equal",
    "parse_grid",
    "run_grid",
    "run_grid_with_stats",
    "evaluate_tests",
]
