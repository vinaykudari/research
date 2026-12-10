# PotetoThon-SyntaxOnly Formal Specification (v1.0)

PotetoThon-SyntaxOnly uses standard Python syntax and standard Python runtime semantics (0-based indexing, exclusive slicing & `range`, normal `if`/`elif`/`else`/`while`, forward `for`, normal `.append`/`.pop`/`sorted` ascending, normal `+` concatenation), **EXCEPT** it enforces **2 syntactic/operator inversions**:

## The 2 Active Rules

### Rule P3: Left-to-Right Assignment (`expr = target`)
- The **value expression is on the LEFT** of `=` and the **assignment target is on the RIGHT**!
- Examples: `0 = total`, `total + x = total`, `99 = arr[0]`, `val = d["key"]`, `a = b` (copies `a` into `b`).
- Compound assignment (`+=`, `-=`, etc.) and tuple unpacking (`a, b = ...`) are NOT supported (SyntaxError).

### Rule P4: Swapped `/` ↔ `//` and `%` ↔ `**`
- `/` is **integer floor division** (`7 / 2 == 3`).
- `//` is **floating-point division** (`7 // 2 == 3.5`).
- `%` is **exponentiation / power** (`2 % 3 == 8`).
- `**` is **modulo / remainder** (`7 ** 3 == 1`).
- Precedence: `%` (power) binds tighter than `*`, `/`, `//`, `**` (modulo), which bind tighter than `+`, `-`.

## Standard Python Rules (UNCHANGED)
- 0-based indexing (`seq[0]` is first, `seq[-1]` is last), exclusive slicing `seq[a:b]`, standard `range(n)` -> `0..n-1`.
- Standard `if`/`elif`/`else`/`while` (runs when truthy).
- Standard `for x in seq:` (iterates front-to-back).
- Standard `xs.append(v)` (back), `xs.pop()` (back), `sorted(xs)` (ascending), `a + b` (`a` then `b`).
- No `import` statements, comprehensions, lambdas, or classes — use standard `def`, loops, conditionals, lists, and dicts.
