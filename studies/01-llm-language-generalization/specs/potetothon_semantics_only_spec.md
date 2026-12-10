# PotetoThon-SemanticsOnly Formal Specification (v1.0)

PotetoThon-SemanticsOnly uses **100% standard Python syntax** (`target = expr` assignment, standard `/` float div, `//` floor div, `%` modulo, `**` power), **EXCEPT** it enforces **5 semantic inversions** relative to Python:

## The 5 Active Rules

### Rule P1: 1-Based Indexing, Inclusive Slicing, and Inclusive `range`
- Lists and strings are **1-based indexed**: `seq[1]` is the FIRST element, `seq[len(seq)]` is the LAST element.
- `seq[0]` and negative indices (like `seq[-1]`) are **INVALID** and raise `IndexError`.
- Slicing `seq[a:b]` is **1-based and INCLUSIVE of BOTH `a` and `b`** (`"abcd"[1:2]` is `"ab"`). Omitted `a` defaults to `1`; omitted `b` defaults to `len(seq)`. If `a > b`, returns empty `[]` or `""`.
- `range(n)` yields `1, 2, ..., n` (inclusive). `range(a, b)` yields `a..b` (inclusive). `range(a, b, step)` is inclusive of `b`.

### Rule P2: Inverted `if`, `elif`, and `while` Polarity
- `if cond:` executes its body ONLY when `cond` is **FALSY** (`False`, `0`, `0.0`, `""`, `[]`, `{}`, `None`).
- `elif cond:` executes ONLY when prior branches did NOT run AND `cond` is **FALSY**.
- `else:` executes ONLY when all `if`/`elif` conditions were **TRUTHY**.
- `while cond:` repeats **WHILE `cond` is FALSY** (stops as soon as `cond` becomes TRUTHY).
- Comparisons and booleans (`<`, `>`, `==`, `and`, `or`, `not`) keep standard truth values.

### Rule P5: Reversed Sequence Methods & Sorting
- `xs.append(v)` inserts `v` at the **FRONT** (index 1)! Use `xs.push(v)` to append to the **BACK**.
- `xs.pop()` removes and returns the **FIRST** element (index 1)! Use `xs.pop_back()` to pop from the **BACK**.
- `sorted(xs)` sorts **DESCENDING**! Use `sorted(xs, asc=True)` to sort **ASCENDING**.

### Rule P6: Reverse `for` Loop Iteration
- `for x in seq:` iterates from **LAST element to FIRST element**! Use `for x in reversed(seq):` to iterate front-to-back.

### Rule P7: Reversed Sequence Concatenation with `+`
- For two strings OR two lists, `a + b` produces **`b` followed by `a`** (`"hello" + "!" == "!hello"`, `[1, 2] + [3] == [3, 1, 2]`). Numeric `+` is normal addition.

## Standard Python Rules (UNCHANGED)
- Standard Python assignment: `target = expr` (no `+=` compound ops or tuple unpacking; write `total = total + x`).
- Standard Python operators: `/` (float div), `//` (floor div), `%` (modulo), `**` (power).
- No `import` statements, comprehensions, lambdas, or classes — use standard `def`, loops, conditionals, lists, and dicts.
