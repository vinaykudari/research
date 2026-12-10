# PotetoThon Formal Specification (v1.0)

PotetoThon uses Python-like indentation syntax (`def`, `if`/`elif`/`else`, `while`, `for`, `return`, `break`, `continue`, `pass`, `True`, `False`, `None`, `#` comments, lists `[]`, dicts `{}`), **EXCEPT** it enforces **7 strict inversions** relative to Python. Read every rule carefully!

## The 7 Core PotetoThon Rules

### Rule P1: 1-Based Indexing, Inclusive Slicing, and Inclusive `range`
- Lists and strings are **1-based indexed**: `seq[1]` is the FIRST element, `seq[len(seq)]` is the LAST element.
- `seq[0]` and negative indices (like `seq[-1]`) are **INVALID** and raise `IndexError`.
- Slicing `seq[a:b]` is **1-based and INCLUSIVE of BOTH `a` and `b`** (`"abcd"[1:2]` is `"ab"`).
  - Omitted `a` defaults to `1`; omitted `b` defaults to `len(seq)`.
  - If `a > b`, returns empty `[]` or `""`. Otherwise `1 <= a` and `b <= len(seq)` are required (`IndexError` if out of bounds).
- `range(n)` yields `1, 2, ..., n` (inclusive of `n`; empty if `n < 1`).
- `range(a, b)` yields `a, a+1, ..., b` (inclusive of `b`; empty if `a > b`).
- `range(a, b, step)` yields `a, a+step, ...` **inclusive of `b`** (while `<= b` if `step > 0`, `>= b` if `step < 0`).

### Rule P2: Inverted `if`, `elif`, and `while` Polarity
- `if cond:` executes its body ONLY when `cond` is **FALSY** (`False`, `0`, `0.0`, `""`, `[]`, `{}`, `None`).
- `elif cond:` executes ONLY when prior branches did NOT run AND `cond` is **FALSY**.
- `else:` executes ONLY when all `if`/`elif` conditions were **TRUTHY**.
- `while cond:` repeats **WHILE `cond` is FALSY** (stops as soon as `cond` becomes TRUTHY — i.e., `while` acts as "until").
- Note: Comparison and boolean expressions keep standard truth values (`3 < 5` is `True`, `not True` is `False`, `a == b` is `True` when equal).

### Rule P3: Left-to-Right Assignment (`expr = target`)
- The **value expression is on the LEFT** of `=` and the **assignment target is on the RIGHT**!
- Examples:
  - `0 = total` (assigns `0` to `total`)
  - `total + x = total` (updates `total`)
  - `99 = arr[1]` (assigns `99` to first element of `arr`)
  - `val = d["key"]` (sets dict entry)
  - `a = b` (copies the value of `a` into `b`!)
- Compound assignment operators (`+=`, `-=`, `*=`, etc.) and tuple unpacking (`a, b = ...`) are NOT supported (SyntaxError).

### Rule P4: Swapped `/` ↔ `//` and `%` ↔ `**`
- `/` is **integer floor division** (`7 / 2 == 3`).
- `//` is **floating-point division** (`7 // 2 == 3.5`).
- `%` is **exponentiation / power** (`2 % 3 == 8`).
- `**` is **modulo / remainder** (`7 ** 3 == 1`, standard Python remainder sign).
- Precedence: `%` (power) binds tighter than `*`, `/`, `//`, `**` (modulo), which bind tighter than `+`, `-`.

### Rule P5: Reversed Sequence Methods & Sorting
- `xs.append(v)` inserts `v` at the **FRONT** (index 1) of `xs`! To append to the **BACK**, use `xs.push(v)`.
- `xs.pop()` removes and returns the **FIRST** element (index 1) of `xs`! To pop from the **BACK**, use `xs.pop_back()`.
- `sorted(xs)` returns a new list sorted in **DESCENDING** order! To sort **ASCENDING**, use `sorted(xs, asc=True)`.

### Rule P6: Reverse `for` Loop Iteration
- `for x in seq:` iterates through `seq` **from LAST element to FIRST element**!
  - Example: `for x in [10, 20, 30]:` visits `30`, then `20`, then `10`.
  - Example: `for i in range(1, 3):` visits `3`, then `2`, then `1`.
- To iterate **front-to-back**, wrap in `reversed(...)`: `for x in reversed(seq):`.

### Rule P7: Reversed Sequence Concatenation with `+`
- For two strings OR two lists, `a + b` produces **`b` followed by `a`**!
  - Example: `"hello" + "!" == "!hello"`, `[1, 2] + [3, 4] == [3, 4, 1, 2]`.
- For numbers (`int`/`float`), `+` is normal addition (`2 + 3 == 5`).

## Supported Built-ins & Methods
- Built-ins: `len(x)`, `range(...)`, `sorted(xs)` / `sorted(xs, asc=True)`, `reversed(seq)`, `int(x)`, `float(x)`, `str(x)`, `bool(x)`, `abs(x)`, `min(a, b)` / `min(seq)`, `max(a, b)` / `max(seq)`, `sum(seq)`, `list(x)`, `dict()`, `ord(c)`, `chr(n)`, `isinstance(x, t)` (`int`, `float`, `str`, `bool`, `list`, `dict`).
- List methods: `.append(v)` (front), `.push(v)` (back), `.pop()` (front), `.pop_back()` (back), `.copy()`.
- String methods: `.split(sep)` (if `sep == ""` splits into 1-char strings; `.split()` splits on whitespace), `.join(xs)`, `.lower()`, `.upper()`, `.strip()`.
- Dict methods: `.get(k, default=None)`, `.keys()`, `.values()`, `.items()`, `.pop(k)`, `.copy()`.
- Membership: `x in coll`, `x not in coll`. Logical ops: `and`, `or`, `not`.
- No `import` statements, comprehensions, lambdas, or classes — use standard `def`, loops, conditionals, lists, and dicts.
