"""Candidate A: PotetoStack specification and 6 verified benchmark tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

CANDIDATE_ID = "cand_a_stack"
LANGUAGE_NAME = "PotetoStack"

POTETOSTACK_SPEC = """# PotetoStack Language Specification

PotetoStack is a pure concatenative, postfix (RPN) stack-machine language with:
- **NO named local variables**, **NO assignment**, **NO random-access stack indexing (`pick`)**, and **NO array indexing**.
- Two explicit stacks: the **Data Stack** and the **Aux Stack** (`>r`, `r>`, `r@`).
- First-class **quotations** `[ ... ]` (arbitrarily nestable code blocks) and higher-order combinators.
- Strictly immutable values: `int`, `bool` (strict: `true != 1`), `str`, immutable `list`, and `quotation`.

## Syntax
- Comments: `#` to end of line.
- Literals pushed onto the data stack:
  - Integers: `0`, `42`, `-5`
  - Booleans: `true`, `false`
  - Strings: `"abc"` (supports `\\"`, `\\\\`, `\\n`, `\\t`, `\\r`)
  - Empty list: `{}` (distinct from quotations `[ ... ]`; build lists via `cons` / `snoc`)
  - Quotations: `[ tok1 tok2 ... ]` (nested quotations allowed)
- Word definitions (top-level only, no parameter lists, mutual/self recursion allowed):
  ```
  : helper-name tok1 tok2 ... ;
  : solve tok1 tok2 ... ;
  ```
- **Entry convention**: For `solve`, input arguments are pushed onto the data stack left-to-right (so the **last** argument is on **top** of the stack). When `solve` finishes, the data stack must contain **exactly 1 value** (the return value) and the aux stack must be **empty**.

## Stack Effect Notation
`( before -- after )` shows top-of-stack on the right.

## Builtin Words

### Data Stack & Aux Stack
- `dup` `( a -- a a )`
- `drop` `( a -- )`
- `swap` `( a b -- b a )`
- `over` `( a b -- a b a )`
- `rot` `( a b c -- b c a )`
- `-rot` `( a b c -- c a b )`
- `nip` `( a b -- b )`
- `tuck` `( a b -- b a b )`
- `2dup` `( a b -- a b a b )`
- `2drop` `( a b -- )`
- `2swap` `( a b c d -- c d a b )`
- `depth` `( -- n )` — current data stack height
- `>r` `( a -- )` — pop top of data stack and push onto aux stack
- `r>` `( -- a )` — pop top of aux stack and push onto data stack
- `r@` `( -- a )` — copy top of aux stack onto data stack

### Arithmetic, Comparison, Logic (Strict Types)
- `+`, `-`, `*`, `/` (floor int div), `%` (modulo), `min`, `max` `( int int -- int )`
- `neg`, `abs` `( int -- int )`
- `=`, `!=` `( a b -- bool )` — strict structural equality (`true != 1`)
- `<`, `<=`, `>`, `>=` `( int int -- bool )` or `( str str -- bool )`
- `and`, `or` `( bool bool -- bool )`, `not` `( bool -- bool )`

### Immutable List & String Operations
- `{}` `( -- [] )` — push empty list
- `cons` `( x list -- [x, *list] )` — prepend `x` to `list`
- `snoc` `( list x -- [*list, x] )` — append `x` to `list`
- `uncons` `( [x, *xs] -- xs x )` — split non-empty list; leaves tail below head
- `unsnoc` `( [*xs, x] -- xs x )` — split non-empty list; leaves init below last
- `head` `( list -- x )`, `tail` `( list -- xs )`
- `len` `( list_or_str -- int )`, `empty?` `( list_or_str -- bool )`
- `concat` `( a b -- a+b )` — concatenate two lists or two strings
- `rev` `( seq -- reversed )` — reverse a list or string
- `str-uncons` `( s -- tail_s first_ch )` — split non-empty string; tail below first 1-char string
- `str-chars` `( s -- list_of_1char_strs )`
- `str-join` `( list_of_strs sep -- str )`
- `ord` `( ch -- int )`, `chr` `( int -- ch )`
- `int->str` `( int -- str )`, `str->int` `( str -- int )`

### Higher-Order Combinators
- `call` `( [q] -- ... )` — execute quotation
- `if` `( cond [then] [else] -- ... )` — strict `bool` condition
- `when` `( cond [then] -- ... )` — execute `[then]` iff `cond` is `true`
- `while` `( [pred] [body] -- ... )` — loop: execute `[pred]` (must push `bool`), if `true` execute `[body]` and repeat
- `dip` `( x [q] -- ... x )` — stash `x` temporarily, run `[q]`, restore `x` on top
- `bi` `( x [p] [q] -- ... )` — push `x` and run `[p]`, then push `x` and run `[q]`
- `each` `( list [q] -- ... )` — for each element `e` front-to-back, push `e` and run `[q]`
- `map` `( list [q] -- new_list )` — for each `e`, push `e` onto current stack, run `[q]` (must have net effect `( e -- e' )`), collect `e'` into `new_list`
- `filter` `( list [q] -- new_list )` — for each `e`, push `e` onto current stack, run `[q]` (must have net effect `( e -- bool )`), keep `e` iff `true`
"""

LANGUAGE_SPEC = POTETOSTACK_SPEC


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    params: tuple[str, ...]
    description: str
    public_tests: tuple[tuple[tuple[Any, ...], Any], ...]
    hidden_tests: tuple[tuple[tuple[Any, ...], Any], ...]
    reference_solution: str

    @property
    def all_tests(self) -> tuple[tuple[tuple[Any, ...], Any], ...]:
        return self.public_tests + self.hidden_tests


TASKS: list[Task] = [
    Task(
        id="sa01_rle_pairs",
        title="Run-Length Encoding Pairs",
        params=("nums",),
        description=(
            "Given a list of integers `nums` (on top of the stack), return its "
            "run-length encoding as a list of 2-element lists `[value, run_length]` "
            "for each maximal contiguous run of equal integers in order. "
            "Return `[]` when `nums` is empty."
        ),
        public_tests=(
            (([2, 2, 2, 5, 5, 2],), [[2, 3], [5, 2], [2, 1]]),
            (([7],), [[7, 1]]),
        ),
        hidden_tests=(
            (([],), []),
            (([1, 2, 3, 4],), [[1, 1], [2, 1], [3, 1], [4, 1]]),
            (([0, 0, 0, 0, 0],), [[0, 5]]),
            (([-3, -3, 4, -3, -3, -3],), [[-3, 2], [4, 1], [-3, 3]]),
            (([9, 9, 8, 8, 8, 7, 7, 9],), [[9, 2], [8, 3], [7, 2], [9, 1]]),
        ),
        reference_solution="""
# Stack invariant during each: ( acc cur_val cur_cnt )
: emit-pair  # ( acc val cnt -- acc' )
    {} cons cons snoc ;

: step-rle  # ( acc cur_val cur_cnt elem -- acc' cur_val' cur_cnt' )
    >r
    swap dup r@ =
    [ r> drop swap 1 + ]
    [ swap emit-pair r> 1 ]
    if ;

: solve  # ( nums -- pairs )
    dup empty?
    [ drop {} ]
    [
        uncons          # ( tail first )
        swap >r         # ( first )  aux: [ tail ]
        {} swap 1       # ( {} first 1 )
        r> [ step-rle ] each
        emit-pair
    ]
    if ;
""".strip(),
    ),
    Task(
        id="sa02_merge_sorted",
        title="Merge Two Sorted Lists",
        params=("a", "b"),
        description=(
            "Given two ascending-sorted lists of integers `a` and `b` "
            "(pushed left-to-right so `b` is on top of stack and `a` is beneath it), "
            "return a single ascending-sorted list containing all elements from `a` and `b` "
            "(preserving duplicates)."
        ),
        public_tests=(
            (([1, 3, 5], [2, 4, 6]), [1, 2, 3, 4, 5, 6]),
            (([1, 2, 2, 7], [2, 3, 8]), [1, 2, 2, 2, 3, 7, 8]),
        ),
        hidden_tests=(
            (([], []), []),
            (([], [-5, 0, 5]), [-5, 0, 5]),
            (([1, 4, 9], []), [1, 4, 9]),
            (([-10, -3, 0], [-4, -3, 2, 10]), [-10, -4, -3, -3, 0, 2, 10]),
            (([10, 20, 30], [1, 2, 3]), [1, 2, 3, 10, 20, 30]),
        ),
        reference_solution="""
: both-nonempty?  # ( acc a b -- acc a b bool )
    2dup empty? swap empty? or not ;

: heads-le?  # ( acc a b -- acc a b bool )
    2dup head swap head swap <= ;

: take-a  # ( acc a b -- acc' a_tail b )
    >r uncons rot swap snoc swap r> ;

: take-b  # ( acc a b -- acc' a b_tail )
    uncons >r rot r> snoc -rot ;

: solve  # ( a b -- merged )
    {} -rot
    [ both-nonempty? ]
    [ heads-le? [ take-a ] [ take-b ] if ]
    while
    concat concat ;
""".strip(),
    ),
    Task(
        id="sa03_balanced_score",
        title="Balanced Parentheses Score",
        params=("s",),
        description=(
            "Given a balanced parentheses string `s` consisting only of `'('` and `')'` "
            "(possibly empty), compute its score under the rules: "
            "`\"()\"` has score `1`, `AB` has score `A + B`, and `(A)` has score `2 * A`. "
            "An empty string has score `0`."
        ),
        public_tests=(
            (("(()(()))",), 6),
            (("()()",), 2),
        ),
        hidden_tests=(
            (("",), 0),
            (("()",), 1),
            (("(((())))",), 8),
            (("()(())((()))",), 7),
            (("((()())(()))()",), 13),
        ),
        reference_solution="""
: step-paren  # ( ... top ch -- ... top' )
    "(" =
    [ 0 ]
    [ dup 0 = [ drop 1 ] [ 2 * ] if + ]
    if ;

: solve  # ( s -- score )
    0 swap str-chars [ step-paren ] each ;
""".strip(),
    ),
    Task(
        id="sa04_partition_stable",
        title="Stable 3-Way Partition",
        params=("nums", "pivot"),
        description=(
            "Given a list of integers `nums` and an integer `pivot` "
            "(pushed left-to-right so `pivot` is on top and `nums` is below it), "
            "return a new list with all elements strictly less than `pivot`, followed by "
            "all elements equal to `pivot`, followed by all elements strictly greater than "
            "`pivot`, preserving original relative order within each group."
        ),
        public_tests=(
            (([3, 1, 2, 3, 0, 2], 2), [1, 0, 2, 2, 3, 3]),
            (([5, 1, 4, 2, 3], 3), [1, 2, 3, 5, 4]),
        ),
        hidden_tests=(
            (([], 0), []),
            (([4, 4, 4], 4), [4, 4, 4]),
            (([10, 8, 6, 4], 2), [10, 8, 6, 4]),
            (([-5, 0, -2, 3, -5, 1, 0], 0), [-5, -2, -5, 0, 0, 3, 1]),
            (([9, -1, 5, -3, 5, 2, -1, 8], 5), [-1, -3, 2, -1, 5, 5, 9, 8]),
        ),
        reference_solution="""
: solve  # ( nums pivot -- partitioned )
    >r
    dup [ r@ < ] filter swap
    dup [ r@ = ] filter swap
    [ r@ > ] filter
    r> drop
    concat concat ;
""".strip(),
    ),
    Task(
        id="sa05_poly_eval_deriv",
        title="Simultaneous Polynomial Value & Derivative",
        params=("coeffs", "x"),
        description=(
            "Given a non-empty list of integer polynomial coefficients `coeffs` "
            "in descending degree order `[a_n, a_{n-1}, ..., a_1, a_0]` representing "
            "`P(x) = a_n * x^n + ... + a_1 * x + a_0`, and an integer `x` "
            "(pushed left-to-right so `x` is on top and `coeffs` is below it), "
            "return the 2-element list `[P(x), P'(x)]`."
        ),
        public_tests=(
            (([2, -3, 0, 5], 2), [9, 12]),
            (([1, 2, 1], -3), [4, -4]),
        ),
        hidden_tests=(
            (([7], 100), [7, 0]),
            (([3, -4], 5), [11, 3]),
            (([1, 0, 0, 0], 3), [27, 27]),
            (([4, -2, 3, -1, 6], 0), [6, -1]),
            (([-1, 2, -3, 4, -5], -2), [-57, 72]),
        ),
        reference_solution="""
# Simultaneous Horner step with x kept on top of aux stack:
#   dp' = dp * x + p
#   p'  = p * x + c
: horner-step  # ( dp p c -- dp' p' )   aux: [ x ]
    rot r@ *       # ( p c dp*x )
    rot tuck +     # ( c p dp' )
    -rot           # ( dp' c p )
    r@ * + ;       # ( dp' p' )

: solve  # ( coeffs x -- [P(x), P'(x)] )
    >r
    0 0 rot
    [ horner-step ] each
    r> drop
    swap {} cons cons ;
""".strip(),
    ),
    Task(
        id="sa06_nested_sum_weighted",
        title="Depth-Weighted Nested Digit Sum",
        params=("s",),
        description=(
            "Given a string `s` containing only ASCII digits `'0'`-`'9'`, `'['`, and `']'` "
            "(with balanced brackets, possibly empty), return the sum of each single digit's "
            "integer value multiplied by `(1 + nesting_depth)`, where `nesting_depth` is the "
            "number of enclosing `[` brackets (digits outside all brackets have depth `0` and "
            "weight `1`)."
        ),
        public_tests=(
            (("1[2[3]4]5",), 27),
            (("[[5]]",), 15),
        ),
        hidden_tests=(
            (("",), 0),
            (("[[]][]",), 0),
            (("987",), 24),
            (("[1[2[3[4]]]]",), 40),
            (("0[9][8[7]6]5[4]",), 80),
        ),
        reference_solution="""
: step-char  # ( total depth ch -- total' depth' )
    dup "[" =
    [ drop 1 + ]
    [
        dup "]" =
        [ drop 1 - ]
        [
            str->int        # ( total depth digit )
            over 1 + *      # ( total depth digit*(depth+1) )
            rot + swap      # ( total' depth )
        ]
        if
    ]
    if ;

: solve  # ( s -- weighted_sum )
    0 0 rot str-chars [ step-char ] each drop ;
""".strip(),
    ),
]

REFERENCE_SOLUTIONS: dict[str, str] = {t.id: t.reference_solution for t in TASKS}

__all__ = [
    "CANDIDATE_ID",
    "LANGUAGE_NAME",
    "POTETOSTACK_SPEC",
    "LANGUAGE_SPEC",
    "Task",
    "TASKS",
    "REFERENCE_SOLUTIONS",
]
