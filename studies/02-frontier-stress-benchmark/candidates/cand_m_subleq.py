"""Candidate M: PotetoSubleq specification and 6 verified benchmark tasks.

A symbolic One-Instruction-Set Computer (OISC `SUBLEQ` ONLY) with flat unified
code/data memory, memory-mapped I/O (`IN`, `OUT`, `INLEN`, `HALT`), and
first-class self-modifying code required for indirect array indexing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from languages import potetosubleq as sq

CANDIDATE_ID = "cand_m_subleq"
LANGUAGE_NAME = "PotetoSubleq"

POTETOSUBLEQ_SPEC: str = r"""# PotetoSubleq Language Specification (OISC `SUBLEQ`)

PotetoSubleq is a symbolic **One-Instruction-Set Computer (OISC)**: there is ONLY ONE instruction (`SUBLEQ` — *subtract and branch if less than or equal to zero*). Code and data share the **same flat mutable integer memory array `mem`**, so indirect array indexing (`arr[i]`) is performed via **self-modifying code** (patching an instruction's operand word in `mem` at runtime).

## Syntax
- Line-oriented, whitespace-separated tokens (no commas). Blank lines are ignored.
- `#` starts a comment to end of line (full-line or inline).
- **Labels**: `name:` at the start of a line (on its own line or before an instruction/directive) binds `name` to the current memory word address. Valid label names match `[A-Za-z_][A-Za-z0-9_]*` and cannot be reserved constants (`HALT`, `IN`, `OUT`, `INLEN`, `NEXT`).
- **Instruction (3 memory words)**:
  - `A B C` — emits 3 words `[A, B, C]`.
  - `A B` — shorthand for `A B NEXT`, where `NEXT` resolves to `pc + 3` (the immediately following instruction).
- **Directives**:
  - `.data v1 v2 ...` — emits literal integer words or resolved labels / label offsets / built-in constants into memory.
  - `.zero N` — emits `N` zero words (`1 <= N <= 256`).
- **Operand forms**:
  - Signed integer literals (`0`, `42`, `-1`).
  - Label names (`loop`, `arr`) or label-plus-offset (`ins+0`, `ins+1`, `ins+2`, `arr-1`) with no spaces around `+`/`-`. Because an instruction at label `L` occupies words `L+0` (operand `A`), `L+1` (operand `B`), and `L+2` (operand `C`), patching `L+0` or `L+1` modifies the instruction's source or destination address in place!
  - Built-in constants: `HALT` (`-1`), `IN` (`-2`), `OUT` (`-3`), `INLEN` (`-4`), and `NEXT` (instructions only, equals `pc + 3`).

## Execution Semantics
Execution starts at `pc = 0` with `mem` initialized to the assembled word image, `in_queue` initialized to the input `list[int]`, and `out = []`. Repeat (up to `max_steps = 300_000`, `max_words = 2048`, `max_abs_int = 10**18`):
1. If `pc == HALT` (`-1`), halt immediately and return `out` (`list[int]`).
2. Fetch `A = mem[pc]`, `B = mem[pc + 1]`, `C = mem[pc + 2]`.
3. Read source value `val` from `A`:
   - `A == IN` (`-2`): pop and return front integer from `in_queue` (error if empty).
   - `A == INLEN` (`-4`): return `len(in_queue)` (remaining unread inputs).
   - `0 <= A < len(mem)`: return `mem[A]`.
4. Write / Branch on `B`:
   - **Output (`B == OUT`, `-3`)**: append `val` to `out`, do NOT modify `mem[A]`, and **unconditionally** set `pc = pc + 3`.
   - **Normal memory (`0 <= B < len(mem)`)**: compute `mem[B] = mem[B] - val`; if `mem[B] <= 0`, set `pc = C` (jumping to `HALT` halts on the next step), else set `pc = pc + 3`.

## Tiny Working Example (Add Two Inputs)
```potetosubleq
# Read two integers [a, b] and output [a + b]
    IN neg_sum       # neg_sum = 0 - a = -a
    IN neg_sum       # neg_sum = -a - b = -(a + b)
    neg_sum sum      # sum = 0 - (-(a + b)) = a + b
    sum OUT          # append mem[sum] to out, advance pc + 3
    Z Z HALT         # 0 - 0 <= 0 -> jump to HALT (-1)

neg_sum: .data 0
sum:     .data 0
Z:       .data 0
```
"""

LANGUAGE_SPEC = POTETOSUBLEQ_SPEC


@dataclass(frozen=True)
class SubleqTask:
    """Single PotetoSubleq synthesis benchmark task for Candidate M."""

    id: str
    title: str
    description: str
    public_tests: tuple[tuple[tuple[Any, ...], Any], ...]
    hidden_tests: tuple[tuple[tuple[Any, ...], Any], ...]
    reference_solution: str

    @property
    def all_tests(self) -> tuple[tuple[tuple[Any, ...], Any], ...]:
        return self.public_tests + self.hidden_tests


# ---------------------------------------------------------------------------
# 6 Escalating PotetoSubleq Synthesis Tasks (sq01..sq06)
# ---------------------------------------------------------------------------

TASKS: list[SubleqTask] = [
    SubleqTask(
        id="sq01_max_of_three",
        title="Maximum of Three Signed Integers",
        description=(
            "Read three signed integers `[a, b, c]` from the input stream (may be negative, "
            "zero, or contain ties) and output the single-element list `[max(a, b, c)]`."
        ),
        public_tests=(
            (([3, 9, 5],), [9]),
            (([-7, -2, -11],), [-2]),
        ),
        hidden_tests=(
            (([4, 4, 4],), [4]),
            (([0, -1, -5],), [0]),
            (([100, 20, 100],), [100]),
            (([-100, 0, 50],), [50]),
            (([42, -99, 41],), [42]),
        ),
        reference_solution="""\
# Read a into m, b into x, c into y
    IN T
    T m
    T T
    IN T
    T x
    T T
    IN T
    T y

# If x > m (i.e. not x - m <= 0), set m = x
    D D
    T T
    x T
    T D
    m D check_y
    m m
    T T
    x T
    T m

check_y:
# If y > m (i.e. not y - m <= 0), set m = y
    D D
    T T
    y T
    T D
    m D done
    m m
    T T
    y T
    T m

done:
    m OUT
    Z Z HALT

m: .data 0
x: .data 0
y: .data 0
D: .data 0
T: .data 0
Z: .data 0
""",
    ),
    SubleqTask(
        id="sq02_mul_and_divmod",
        title="Integer Multiplication and Divmod",
        description=(
            "Read two integers `[a, b]` with `0 <= a <= 500` and `1 <= b <= 500`. "
            "Output `[a * b, a // b, a % b]`."
        ),
        public_tests=(
            (([17, 5],), [85, 3, 2]),
            (([0, 7],), [0, 0, 0]),
        ),
        hidden_tests=(
            (([15, 5],), [75, 3, 0]),
            (([3, 5],), [15, 0, 3]),
            (([1, 1],), [1, 1, 0]),
            (([99, 10],), [990, 9, 9]),
            (([250, 13],), [3250, 19, 3]),
        ),
        reference_solution="""\
# Read a and b
    IN T
    T a
    T T
    IN T
    T b

# Phase 1: prod = a * b via repeated addition (cnt = a down to 0)
    T T
    a T
    T cnt
mul_loop:
    Z cnt mul_done      # if cnt <= 0 -> done
    T T
    b T
    T prod              # prod += b
    ONE cnt             # cnt -= 1
    Z Z mul_loop
mul_done:
    prod OUT

# Phase 2: q = a // b, r = a % b via repeated subtraction
    T T
    a T
    T r
div_loop:
    b r div_le          # r = r - b; if r <= 0 goto div_le
    NEG1 q              # q += 1
    Z Z div_loop
div_le:
    # Here r <= 0. Check if r == 0 by computing T = -r >= 0.
    T T
    r T div_eq          # T = -r; if -r <= 0 then r == 0
    # Here r < 0: restore r = r + b and finish
    T T
    b T
    T r
    Z Z div_done
div_eq:
    NEG1 q              # exact multiple: q += 1, r is already 0
div_done:
    q OUT
    r OUT
    Z Z HALT

a:    .data 0
b:    .data 0
cnt:  .data 0
prod: .data 0
q:    .data 0
r:    .data 0
T:    .data 0
Z:    .data 0
ONE:  .data 1
NEG1: .data -1
""",
    ),
    SubleqTask(
        id="sq03_gcd_euclid",
        title="Euclidean Greatest Common Divisor",
        description=(
            "Read two positive integers `[a, b]` (`1 <= a, b <= 1000`) and output "
            "the single-element list `[gcd(a, b)]`."
        ),
        public_tests=(
            (([48, 18],), [6]),
            (([17, 13],), [1]),
        ),
        hidden_tests=(
            (([100, 25],), [25]),
            (([25, 100],), [25]),
            (([1, 500],), [1]),
            (([84, 84],), [84]),
            (([990, 315],), [45]),
        ),
        reference_solution="""\
# Read a and b
    IN T
    T a
    T T
    IN T
    T b

gcd_loop:
    # D = a - b
    D D
    T T
    a T
    T D
    b D a_le_b          # D = a - b; if a <= b goto a_le_b
    # Here a > b: set a = D
    a a
    T T
    D T
    T a
    Z Z gcd_loop

a_le_b:
    # D = a - b <= 0. Compute T = -D = b - a >= 0.
    T T
    D T gcd_done        # if b - a <= 0 then a == b -> done
    # Here b > a and T = b - a: set b = T
    b b
    D D
    T D                 # D = -T
    D b                 # b = T
    Z Z gcd_loop

gcd_done:
    a OUT
    Z Z HALT

a: .data 0
b: .data 0
D: .data 0
T: .data 0
Z: .data 0
""",
    ),
    SubleqTask(
        id="sq04_reverse_array",
        title="Reverse Variable-Length Array (Self-Modifying Indexing)",
        description=(
            "Read `[n, x0, x1, ..., x_{n-1}]` where `0 <= n <= 12` and each `x_i` is an "
            "arbitrary signed integer. Output the elements in reverse order "
            "`[x_{n-1}, ..., x1, x0]` (output `[]` when `n == 0`)."
        ),
        public_tests=(
            (([4, 10, 20, 30, 40],), [40, 30, 20, 10]),
            (([0],), []),
        ),
        hidden_tests=(
            (([1, -7],), [-7]),
            (([2, 5, -5],), [-5, 5]),
            (([5, 1, 2, 3, 2, 1],), [1, 2, 3, 2, 1]),
            (([6, -3, 0, 9, -1, 4, 8],), [8, 4, -1, 9, 0, -3]),
            (([12, 1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12],), [-12, 11, -10, 9, -8, 7, -6, 5, -4, 3, -2, 1]),
        ),
        reference_solution="""\
# Read n; halt immediately if n <= 0
    IN T
    T n
    Z n halt_now

# Phase 1: read n elements into arr[0..n-1] via self-modifying store
    T T
    n T
    T cnt
read_loop:
    Z cnt read_done
    # Patch store_ins+1 (destination operand B) to current ptr
    store_ins+1 store_ins+1
    T T
    ptr T
    T store_ins+1
    # Read input v -> T = -v, then mem[ptr] = 0 - (-v) = v
    T T
    IN T
store_ins:
    T 0                 # B word patched dynamically to ptr
    NEG1 ptr            # ptr += 1
    ONE cnt             # cnt -= 1
    Z Z read_loop

read_done:
# Phase 2: walk ptr backwards n times and emit mem[ptr] via self-modifying load
    T T
    n T
    T cnt
out_loop:
    Z cnt halt_now
    ONE ptr             # ptr -= 1
    # Patch emit_ins+0 (source operand A) to current ptr
    emit_ins+0 emit_ins+0
    T T
    ptr T
    T emit_ins+0
emit_ins:
    0 OUT               # A word patched dynamically to ptr
    ONE cnt             # cnt -= 1
    Z Z out_loop

halt_now:
    Z Z HALT

n:    .data 0
cnt:  .data 0
ptr:  .data arr
T:    .data 0
Z:    .data 0
ONE:  .data 1
NEG1: .data -1
arr:  .zero 16
""",
    ),
    SubleqTask(
        id="sq05_insertion_sort",
        title="In-Place Insertion Sort (Self-Modifying Array Access)",
        description=(
            "Read `[n, x0, x1, ..., x_{n-1}]` where `0 <= n <= 10` and each `x_i` is a "
            "signed integer (may contain negatives and duplicates). Output all `n` elements "
            "sorted in non-decreasing ascending order `[y0, ..., y_{n-1}]` (output `[]` if `n == 0`)."
        ),
        public_tests=(
            (([5, 3, 1, 4, 1, 5],), [1, 1, 3, 4, 5]),
            (([4, -2, 7, 0, -2],), [-2, -2, 0, 7]),
        ),
        hidden_tests=(
            (([0],), []),
            (([1, 42],), [42]),
            (([5, 5, 4, 3, 2, 1],), [1, 2, 3, 4, 5]),
            (([6, -10, -3, -20, -3, 0, -1],), [-20, -10, -3, -3, -1, 0]),
            (([10, 9, -5, 9, 1, 0, -5, 2, 8, -1, 6],), [-5, -5, -1, 0, 1, 2, 6, 8, 9, 9]),
        ),
        reference_solution="""\
# Read n; halt if n <= 0
    IN T
    T n
    Z n halt_now

# Phase 1: ingest n elements into arr[0..n-1]; end_ptr ends at arr + n
    T T
    n T
    T cnt
read_loop:
    Z cnt read_done
    rd_store+1 rd_store+1
    T T
    end_ptr T
    T rd_store+1
    T T
    IN T
rd_store:
    T 0
    NEG1 end_ptr        # end_ptr += 1
    ONE cnt
    Z Z read_loop

read_done:
# Phase 2: insertion sort with pointer pi from arr+1 while pi < end_ptr
outer_loop:
    # Check end_ptr - pi <= 0 -> done sorting
    D D
    T T
    end_ptr T
    T D
    pi D sort_done

    # key = mem[pi]
    ld_key+0 ld_key+0
    T T
    pi T
    T ld_key+0
    key key
    T T
ld_key:
    0 T
    T key

    # pj = pi - 1
    pj pj
    T T
    pi T
    T pj
    ONE pj

inner_loop:
    # If pj < arr (i.e., pj - (arr - 1) <= 0), break to insert_key
    D D
    T T
    pj T
    T D
    arr_m1 D insert_key

    # aj = mem[pj]
    ld_aj+0 ld_aj+0
    T T
    pj T
    T ld_aj+0
    aj aj
    T T
ld_aj:
    0 T
    T aj

    # If aj <= key (i.e., aj - key <= 0), break to insert_key
    D D
    T T
    aj T
    T D
    key D insert_key

    # mem[pj + 1] = aj
    pj1 pj1
    T T
    pj T
    T pj1
    NEG1 pj1

    sh_clr+0 sh_clr+0
    sh_clr+1 sh_clr+1
    sh_add+1 sh_add+1
    T T
    pj1 T
    T sh_clr+0
    T sh_clr+1
    T sh_add+1
sh_clr:
    0 0
    T T
    aj T
sh_add:
    T 0

    ONE pj              # pj -= 1
    Z Z inner_loop

insert_key:
    # mem[pj + 1] = key
    pj1 pj1
    T T
    pj T
    T pj1
    NEG1 pj1

    ins_clr+0 ins_clr+0
    ins_clr+1 ins_clr+1
    ins_add+1 ins_add+1
    T T
    pj1 T
    T ins_clr+0
    T ins_clr+1
    T ins_add+1
ins_clr:
    0 0
    T T
    key T
ins_add:
    T 0

    NEG1 pi             # pi += 1
    Z Z outer_loop

sort_done:
# Phase 3: output arr[0..n-1]
out_loop:
    D D
    T T
    end_ptr T
    T D
    out_ptr D halt_now

    emit_ins+0 emit_ins+0
    T T
    out_ptr T
    T emit_ins+0
emit_ins:
    0 OUT
    NEG1 out_ptr
    Z Z out_loop

halt_now:
    Z Z HALT

n:       .data 0
cnt:     .data 0
end_ptr: .data arr
pi:      .data arr+1
pj:      .data 0
pj1:     .data 0
out_ptr: .data arr
arr_m1:  .data arr-1
key:     .data 0
aj:      .data 0
D:       .data 0
T:       .data 0
Z:       .data 0
ONE:     .data 1
NEG1:    .data -1
arr:     .zero 16
""",
    ),
    SubleqTask(
        id="sq06_prefix_and_pairs",
        title="Inversion Count via Nested Indirect Indexing",
        description=(
            "Read `[n, x0, x1, ..., x_{n-1}]` where `1 <= n <= 10` and each `x_i` is a "
            "signed integer. Output `[count_of_inversions]`, the number of index pairs "
            "`(i, j)` with `0 <= i < j < n` and `x_i > x_j`."
        ),
        public_tests=(
            (([4, 3, 1, 2, 0],), [5]),
            (([5, 1, 2, 3, 4, 5],), [0]),
        ),
        hidden_tests=(
            (([1, 99],), [0]),
            (([4, 5, 5, 5, 5],), [0]),
            (([5, 5, 4, 3, 2, 1],), [10]),
            (([6, -1, -5, 3, 0, -5, 2],), [6]),
            (([10, 8, -2, 7, 7, -9, 4, 0, 12, -2, 1],), [25]),
        ),
        reference_solution="""\
# Read n and ingest n elements into arr[0..n-1]; end_ptr = arr + n
    IN T
    T n
    T T
    n T
    T cnt
read_loop:
    Z cnt read_done
    rd_store+1 rd_store+1
    T T
    end_ptr T
    T rd_store+1
    T T
    IN T
rd_store:
    T 0
    NEG1 end_ptr
    ONE cnt
    Z Z read_loop

read_done:
# Nested double-index scan: for pi in arr..end_ptr-1, for pj in pi+1..end_ptr-1
outer_loop:
    D D
    T T
    end_ptr T
    T D
    pi D done

    # ai = mem[pi]
    ld_ai+0 ld_ai+0
    T T
    pi T
    T ld_ai+0
    ai ai
    T T
ld_ai:
    0 T
    T ai

    # pj = pi + 1
    pj pj
    T T
    pi T
    T pj
    NEG1 pj

inner_loop:
    D D
    T T
    end_ptr T
    T D
    pj D next_i

    # aj = mem[pj]
    ld_aj+0 ld_aj+0
    T T
    pj T
    T ld_aj+0
    aj aj
    T T
ld_aj:
    0 T
    T aj

    # If ai > aj (i.e., not ai - aj <= 0), increment inv
    D D
    T T
    ai T
    T D
    aj D next_j
    NEG1 inv

next_j:
    NEG1 pj
    Z Z inner_loop

next_i:
    NEG1 pi
    Z Z outer_loop

done:
    inv OUT
    Z Z HALT

n:       .data 0
cnt:     .data 0
end_ptr: .data arr
pi:      .data arr
pj:      .data 0
ai:      .data 0
aj:      .data 0
inv:     .data 0
D:       .data 0
T:       .data 0
Z:       .data 0
ONE:     .data 1
NEG1:    .data -1
arr:     .zero 16
""",
    ),
]

REFERENCE_SOLUTIONS: dict[str, str] = {t.id: t.reference_solution for t in TASKS}


def get_task(task_id: str) -> SubleqTask:
    """Return a SubleqTask by its unique ID."""
    for task in TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown PotetoSubleq task id: {task_id!r}")


def verify_all(max_steps: int = sq.DEFAULT_MAX_STEPS) -> dict[str, dict[str, Any]]:
    """Verify all 6 Candidate M reference solutions against their full test suites."""
    report: dict[str, dict[str, Any]] = {}
    for task in TASKS:
        report[task.id] = sq.evaluate_tests(
            task.reference_solution,
            task.all_tests,
            max_steps=max_steps,
        )
    return report


__all__ = [
    "CANDIDATE_ID",
    "LANGUAGE_NAME",
    "POTETOSUBLEQ_SPEC",
    "LANGUAGE_SPEC",
    "SubleqTask",
    "TASKS",
    "REFERENCE_SOLUTIONS",
    "get_task",
    "verify_all",
]
