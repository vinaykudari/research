"""Candidate S: PotetoFractran specification and 6 verified benchmark tasks.

Symbolic Factored Conway FRACTRAN (Ordered Priority Multiset Rewriting):
zero explicit arithmetic, zero zero-tests, zero ordered strings/tapes — only an
unordered multiset (bag) of non-negative integer token counts transformed by a
top-to-bottom priority list of multiset rewrite rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from languages import potetofractran as pf

CANDIDATE_ID = "cand_s_fractran"
LANGUAGE_NAME = "PotetoFractran"

POTETOFRACTRAN_SPEC: str = """# PotetoFractran Language Specification (Symbolic Factored FRACTRAN)

PotetoFractran is **Conway's FRACTRAN** expressed directly in symbolic prime-exponent (multiset) notation:
- **NO variables with arithmetic operators, NO explicit zero-test (`== 0`), NO loops, NO ordered strings or arrays.**
- Computation operates on a single unordered **multiset (bag)** `bag: dict[str, int]` mapping symbolic lowercase token names to non-negative integer counts `>= 0`.
- Control flow and zero-testing emerge strictly from **top-to-bottom rule priority** (a lower-priority rule fires only when all higher-priority rules fail to match).

## Machine State & I/O Contract
- **Token names**: lowercase identifiers matching `[a-z][a-z0-9_]*` (e.g., `a`, `b`, `q`, `r`, `s1`, `tmp_x`).
- **Initialization**: Each task specifies `input_tokens` (initialized to the test's non-negative integer inputs) plus a single initial control token `start = 1`. Every other token begins at count `0`.
- **Output**: Upon halting, the runtime returns `[bag.get(tok, 0) for tok in output_tokens]`. Any leftover auxiliary tokens are ignored for output matching, though they still count toward the total-token limit.

## Syntax
- **Comments**: Full-line comments begin with `//` (after optional leading whitespace). Blank lines are ignored. Inline comments are NOT allowed.
- **Rules**: Every non-blank, non-comment line is ONE rewrite rule:
  - Regular rule: `<LHS_bag> -> <RHS_bag>` (apply rewrite, then restart scanning from rule 1)
  - Halting rule: `<LHS_bag> ->. <RHS_bag>` (apply rewrite, then halt immediately)
- **Multiset terms**: Each side is either:
  - `EMPTY` — the empty multiset `{}` (valid on `<RHS>` and as a catch-all `<LHS>`), or
  - A space- and/or `*`-separated list of terms `name` or `name^k` (for positive integer `k >= 1`), e.g.:
    - `s1 a b -> s1 c` (consume 1 `s1`, 1 `a`, 1 `b`; produce 1 `s1`, 1 `c`)
    - `s1 a^2 -> s2 out^3` or `s1 * a^2 -> s2 * out^3` (consume 1 `s1`, 2 `a`; produce 1 `s2`, 3 `out`)
    - `done ->. EMPTY` (consume 1 `done` and halt)
  - Repeating a token on the same side adds its counts (`a a` equals `a^2`).
- **Limits**: At most **300** rules, total token sum `sum(bag.values()) <= 50_000` at every step, and at most **200_000** rewrite steps.

## Execution Semantics
Repeat (up to `200_000` steps):
1. Scan rules **top-to-bottom** and pick the **FIRST** rule whose `<LHS_bag>` is contained in `bag` (`bag.get(tok, 0) >= count` for every `(tok, count)` in `<LHS_bag>`).
2. If **no** rule matches, **halt** and read `output_tokens`.
3. Subtract `<LHS_bag>` counts from `bag`, add `<RHS_bag>` counts to `bag`, and enforce `sum(bag.values()) <= 50_000`.
4. If the matched rule used `->.`, **halt immediately** and read `output_tokens`; otherwise return to step 1.

## Tiny Working Example (4 Rules: `out = min(a, b)`)
Given `input_tokens = ("a", "b")`, `output_tokens = ("out",)`, and initial `start = 1`:
```potetofractran
// Compute out = min(a, b) into 'out'
start -> loop
loop a b -> loop out
loop -> done
done ->. EMPTY
```
Trace on `a = 3, b = 5` (initial `{a: 3, b: 5, start: 1}`):
- Step 1 (`start -> loop`): `{a: 3, b: 5, loop: 1}`
- Steps 2–4 (`loop a b -> loop out` x3): `{b: 2, loop: 1, out: 3}`
- Step 5 (`loop -> done`, fires only once `a == 0` or `b == 0`): `{b: 2, done: 1, out: 3}`
- Step 6 (`done ->. EMPTY`): halts with `{b: 2, out: 3}`, returning `[bag["out"]] = [3]`.
"""

LANGUAGE_SPEC = POTETOFRACTRAN_SPEC


@dataclass(frozen=True)
class Task:
    """Single PotetoFractran synthesis benchmark task for Candidate S."""

    id: str
    title: str
    input_tokens: tuple[str, ...]
    output_tokens: tuple[str, ...]
    description: str
    public_tests: tuple[tuple[tuple[int, ...], list[int]], ...]
    hidden_tests: tuple[tuple[tuple[int, ...], list[int]], ...]
    reference_solution: str

    @property
    def params(self) -> tuple[str, ...]:
        return self.input_tokens

    @property
    def all_tests(self) -> tuple[tuple[tuple[int, ...], list[int]], ...]:
        return self.public_tests + self.hidden_tests


# ---------------------------------------------------------------------------
# 6 Escalating PotetoFractran Synthesis Tasks (fr01..fr06)
# ---------------------------------------------------------------------------

TASKS: list[Task] = [
    Task(
        id="fr01_divmod",
        title="Integer Division with Remainder (divmod)",
        input_tokens=("a", "b"),
        output_tokens=("q", "r"),
        description=(
            "Given non-negative integer `a` (`0 <= a <= 60`) and positive integer `b` "
            "(`1 <= b <= 15`) in tokens `a` and `b` (plus `start = 1`), compute integer "
            "division with remainder and halt with `q = a // b` and `r = a % b` "
            "(output `[q, r]`)."
        ),
        public_tests=(
            ((17, 5), [3, 2]),
            ((15, 5), [3, 0]),
        ),
        hidden_tests=(
            ((0, 7), [0, 0]),
            ((3, 8), [0, 3]),
            ((9, 1), [9, 0]),
            ((15, 15), [1, 0]),
            ((59, 13), [4, 7]),
        ),
        reference_solution="""\
// Enter repeated-subtraction phase
start -> sub

// Peel 1 from a and 1 from b into stashes (as_, bs)
sub a b -> sub as_ bs
// If b > 0 still remains, a hit 0 mid-subtraction: as_ holds the remainder r
sub b -> undo b
// Otherwise b == 0: full divisor subtracted -> increment q and commit
sub -> commit q

// Commit: discard peeled a-tokens (as_), restore divisor b from bs, repeat
commit as_ -> commit
commit bs -> commit b
commit -> sub

// Undo/finalize: move partial peeled a-tokens (as_) into r and halt
undo as_ -> undo r
undo ->. EMPTY""",
    ),
    Task(
        id="fr02_gcd_lcm",
        title="Greatest Common Divisor and Least Common Multiple",
        input_tokens=("a", "b"),
        output_tokens=("g", "l"),
        description=(
            "Given two positive integers `a` and `b` (`1 <= a <= 25`, `1 <= b <= 25`) "
            "in tokens `a` and `b` (plus `start = 1`), compute both their greatest common "
            "divisor and least common multiple, halting with `g = gcd(a, b)` and "
            "`l = lcm(a, b)` (output `[g, l]`)."
        ),
        public_tests=(
            ((12, 8), [4, 24]),
            ((7, 5), [1, 35]),
        ),
        hidden_tests=(
            ((1, 1), [1, 1]),
            ((9, 9), [9, 9]),
            ((6, 18), [6, 18]),
            ((18, 24), [6, 72]),
            ((25, 24), [1, 600]),
        ),
        reference_solution="""\
// Phase 1: duplicate inputs into (x, y) for GCD and (m1, m2) for product a * b
start -> copy_a
copy_a a -> copy_a x m1
copy_a -> copy_b
copy_b b -> copy_b y m2
copy_b -> mul_outer

// Phase 2: compute prod = m1 * m2 (= a * b) via repeated addition
mul_outer m1 -> mul_add
mul_outer -> gcd_cmp
mul_add m2 -> mul_add prod m2s
mul_add -> mul_rest
mul_rest m2s -> mul_rest m2
mul_rest -> mul_outer

// Phase 3: Euclidean subtraction on (x, y) -> g and divisor copy d
gcd_cmp x y -> gcd_cmp c
gcd_cmp x -> gcd_rest_y x
gcd_cmp y -> gcd_rest_x y
gcd_cmp -> gcd_copy

gcd_rest_y c -> gcd_rest_y y
gcd_rest_y -> gcd_cmp
gcd_rest_x c -> gcd_rest_x x
gcd_rest_x -> gcd_cmp

gcd_copy c -> gcd_copy g d
gcd_copy -> div_sub

// Phase 4: exact division l = prod / d (= (a * b) / gcd(a, b))
div_sub prod d -> div_sub ds
div_sub d ->. EMPTY
div_sub -> div_rest l
div_rest ds -> div_rest d
div_rest -> div_sub""",
    ),
    Task(
        id="fr03_isqrt_floor",
        title="Integer Square Root Floor (floor(sqrt(n)))",
        input_tokens=("n",),
        output_tokens=("r",),
        description=(
            "Given a non-negative integer `n` (`0 <= n <= 100`) in token `n` "
            "(plus `start = 1`), compute `r = floor(sqrt(n))` — the largest non-negative "
            "integer `r` such that `r * r <= n` — and halt with output `[r]`."
        ),
        public_tests=(
            ((15,), [3]),
            ((16,), [4]),
        ),
        hidden_tests=(
            ((0,), [0]),
            ((1,), [1]),
            ((2,), [1]),
            ((99,), [9]),
            ((100,), [10]),
        ),
        reference_solution="""\
// Subtract consecutive odd numbers odd = 1, 3, 5, ... from n; count full subtractions in r
start -> sub odd

sub n odd -> sub os
// If odd > 0 remains, n < current odd -> halt with exact floor(sqrt(n)) in r
sub odd ->. EMPTY
// Full odd subtracted -> increment r and prepare odd + 2
sub -> next_odd r odd^2

next_odd os -> next_odd odd
next_odd -> sub""",
    ),
    Task(
        id="fr04_is_prime",
        title="Primality Test via Trial Division",
        input_tokens=("n",),
        output_tokens=("ans",),
        description=(
            "Given a non-negative integer `n` (`0 <= n <= 53`) in token `n` "
            "(plus `start = 1`), determine whether `n` is a prime number. Halt with "
            "`ans = 1` if `n` is prime and `ans = 0` otherwise (output `[ans]`). "
            "Note that `0` and `1` are not prime (`[0]`), while `2` is prime (`[1]`)."
        ),
        public_tests=(
            ((7,), [1]),
            ((9,), [0]),
        ),
        hidden_tests=(
            ((0,), [0]),
            ((1,), [0]),
            ((2,), [1]),
            ((49,), [0]),
            ((53,), [1]),
        ),
        reference_solution="""\
// Base cases: if n >= 2 start trial division at d = 2; otherwise (n < 2) halt with ans = 0
start n^2 -> div_first n^2 d^2
start ->. EMPTY

// First subtraction of d from n (invariant: 2 <= d <= n)
div_first n d -> div_first ns ds
// If n > 0 still remains, d < orig_n: restore d and continue divisibility loop
div_first n -> div_rest n
// Otherwise n == 0 and d == 0: orig_n == d with no smaller divisor -> prime (ans = 1)!
div_first ->. ans

// Restore d from ds and continue subtracting d from remaining n
div_rest ds -> div_rest d
div_rest -> div_loop

// Subsequent subtractions of d from n (preserving total n in ns, total d in d + ds)
div_loop n d -> div_loop ns ds
// If d > 0 remains, n hit 0 with non-zero remainder: d does not divide orig_n
div_loop d -> next_d d
// If n > 0 remains, full d subtracted with n still positive: keep subtracting
div_loop n -> div_rest n
// Otherwise n == 0 and d == 0 after >= 2 copies of d: composite (ans = 0)!
div_loop ->. EMPTY

// Restore n from ns, restore d from ds, increment d -> d + 1, test next divisor
next_d ns -> next_d n
next_d ds -> next_d d
next_d -> div_first d""",
    ),
    Task(
        id="fr05_collatz_steps",
        title="Collatz Stopping Time and Peak Value",
        input_tokens=("n",),
        output_tokens=("steps", "peak"),
        description=(
            "Given a positive integer `n` (`1 <= n <= 20`) in token `n` (plus `start = 1`), "
            "simulate the Collatz (3x + 1) trajectory starting at `x = n`: while `x != 1`, "
            "replace `x` with `x // 2` if `x` is even or `3 * x + 1` if `x` is odd, "
            "counting each transition in `steps` and tracking the maximum value reached "
            "across the entire trajectory (including the starting value `n`) in `peak`. "
            "Halt when `x == 1` with output `[steps, peak]`."
        ),
        public_tests=(
            ((3,), [7, 16]),
            ((6,), [8, 16]),
        ),
        hidden_tests=(
            ((1,), [0, 1]),
            ((7,), [16, 52]),
            ((15,), [17, 160]),
            ((19,), [20, 88]),
            ((20,), [7, 20]),
        ),
        reference_solution="""\
// Copy input n into working register x and initial peak
start -> init
init n -> init x peak
init -> check_one

// If x >= 2, increment steps and evaluate next term; if x == 1, halt
check_one x^2 -> parity x^2 steps
check_one ->. EMPTY

// Parity check + halving via x^2 priority:
//   even x = 2h     -> next x = h (strictly below peak, no peak update needed)
//   odd  x = 2h + 1 -> next x = 3(2h + 1) + 1 = 6h + 4
parity x^2 -> parity h
parity x -> make_odd x^4
parity -> make_even

make_even h -> make_even x
make_even -> check_one

make_odd h -> make_odd x^6
make_odd -> upd_peak

// In-place peak = max(peak, x) while preserving x:
// cancel min(x, peak) into c, move max(0, x - peak) into c (so c = x, peak = max(0, peak - x)),
// then add c back to both x and peak.
upd_peak x peak -> upd_peak c
upd_peak x -> upd_peak c
upd_peak -> rest_xp
rest_xp c -> rest_xp x peak
rest_xp -> check_one""",
    ),
    Task(
        id="fr06_fib_mod",
        title="Modular Fibonacci Number (F(n) mod m)",
        input_tokens=("n", "m"),
        output_tokens=("ans",),
        description=(
            "Given non-negative integer `n` (`0 <= n <= 30`) and modulus `m` (`2 <= m <= 30`) "
            "in tokens `n` and `m` (plus `start = 1`), compute `F(n) % m` where `F(0) = 0`, "
            "`F(1) = 1`, and `F(k) = F(k - 1) + F(k - 2)`. Halt with `ans = F(n) % m` "
            "(output `[ans]`). IMPORTANT: for larger `n` (such as `n = 26..30`), unreduced "
            "`F(n)` exceeds the `50,000` total-token limit, so you MUST reduce modulo `m` "
            "at every Fibonacci step."
        ),
        public_tests=(
            ((7, 5), [3]),
            ((10, 7), [6]),
        ),
        hidden_tests=(
            ((0, 5), [0]),
            ((1, 2), [1]),
            ((12, 12), [0]),
            ((26, 23), [22]),
            ((30, 30), [20]),
        ),
        reference_solution="""\
// Initialize (a, b) = (F(0) mod m, F(1) mod m) = (0, 1) since m >= 2
start -> loop b

// Loop n times: (a, b) <- (b, (a + b) mod m)
loop n -> add_a
loop -> done

// Move a -> s, then move b -> (new a, s), giving a = old_b, b = 0, s = old_a + old_b
add_a a -> add_a s
add_a -> add_b
add_b b -> add_b a s
add_b -> mod_sub

// Reduce s modulo m into b while preserving m
mod_sub s m -> mod_sub ss ms
mod_sub m -> mod_undo m
mod_sub -> mod_commit

// Full m subtracted: discard ss, restore m from ms, check again
mod_commit ss -> mod_commit
mod_commit ms -> mod_commit m
mod_commit -> mod_sub

// Remainder found (s < m): move ss -> b, restore m from ms, continue loop
mod_undo ss -> mod_undo b
mod_undo ms -> mod_undo m
mod_undo -> loop

// Output a = F(n) mod m into ans and halt
done a -> done ans
done ->. EMPTY""",
    ),
]

REFERENCE_SOLUTIONS: dict[str, str] = {t.id: t.reference_solution for t in TASKS}


def get_task(task_id: str) -> Task:
    """Return a PotetoFractran Task by its unique ID."""
    for task in TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown PotetoFractran task id: {task_id!r}")


def build_task_prompt(task: Task) -> str:
    """Build a self-contained prompt for a Candidate S PotetoFractran task."""
    init_desc = ", ".join(f"`{tok}`" for tok in task.input_tokens)
    out_desc = ", ".join(f"`{tok}`" for tok in task.output_tokens)
    examples = "\n".join(
        f"  Example {i}: "
        + ", ".join(f"{tok}={val}" for tok, val in zip(task.input_tokens, args))
        + f" -> {list(exp)!r}"
        for i, (args, exp) in enumerate(task.public_tests, 1)
    )
    return (
        f"{POTETOFRACTRAN_SPEC}\n\n"
        f"## Task: {task.title} (`{task.id}`)\n"
        f"- Initial input tokens: {init_desc} (plus `start = 1`)\n"
        f"- Output tokens (in order): {out_desc}\n\n"
        f"{task.description}\n\n"
        f"## Public Examples\n{examples}\n"
    )


def evaluate_task(
    task_id: str,
    source: str,
    include_hidden: bool = True,
    max_steps: int = pf.DEFAULT_MAX_STEPS,
    max_tokens: int = pf.MAX_TOKENS,
) -> dict[str, Any]:
    """Evaluate a candidate PotetoFractran program against a task's tests."""
    task = get_task(task_id)
    tests = task.all_tests if include_hidden else task.public_tests
    return pf.evaluate_tests(
        source=source,
        tests=tests,
        input_tokens=task.input_tokens,
        output_tokens=task.output_tokens,
        max_steps=max_steps,
        max_tokens=max_tokens,
    )


def verify_all(
    max_steps: int = pf.DEFAULT_MAX_STEPS,
    max_tokens: int = pf.MAX_TOKENS,
) -> dict[str, dict[str, Any]]:
    """Run every PotetoFractran reference solution against all its tests and collect stats."""
    report: dict[str, dict[str, Any]] = {}
    for task in TASKS:
        res = pf.evaluate_tests(
            source=task.reference_solution,
            tests=task.all_tests,
            input_tokens=task.input_tokens,
            output_tokens=task.output_tokens,
            max_steps=max_steps,
            max_tokens=max_tokens,
        )
        max_steps_used = 0
        max_tokens_seen = 0
        num_rules = 0
        if res["passed"]:
            prog = pf.parse_fractran(task.reference_solution)
            num_rules = len(prog.rules)
            for args, _exp in task.all_tests:
                init_bag = pf.build_init_bag(task.input_tokens, args)
                _out, stats = pf.run_program_with_stats(
                    program=prog,
                    init_bag=init_bag,
                    output_tokens=task.output_tokens,
                    max_steps=max_steps,
                    max_tokens=max_tokens,
                )
                max_steps_used = max(max_steps_used, stats["steps"])
                max_tokens_seen = max(max_tokens_seen, stats["max_tokens_seen"])
        report[task.id] = {
            **res,
            "max_steps_used": max_steps_used,
            "max_tokens_seen": max_tokens_seen,
            "num_rules": num_rules,
        }
    return report


__all__ = [
    "CANDIDATE_ID",
    "LANGUAGE_NAME",
    "POTETOFRACTRAN_SPEC",
    "LANGUAGE_SPEC",
    "Task",
    "TASKS",
    "REFERENCE_SOLUTIONS",
    "get_task",
    "build_task_prompt",
    "evaluate_task",
    "verify_all",
]
