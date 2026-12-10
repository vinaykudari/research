# PotetoLang Formal Specification (v1.0)

PotetoLang is a standalone imperative-functional programming language with value-first dataflow bindings, prefix bracket operations, explicit mutability, strict booleans, and 1-based indexing.

## 1. Lexical & Structural Rules
- **Comments**: `;;` to end of line.
- **Statement terminator**: Every simple statement MUST end with `~` (e.g. `42 => x ~`, `yield x ~`, `push[xs | 1] ~`).
- **Blocks**: Enclosed in `<<` and `>>`. Block constructs (`craft`, `when`, `spin`, `walk`) do NOT take a trailing `~` after `>>`.
- **Argument & Element Separator**: Always `|` (pipe), NEVER `,` (comma).
- **Identifiers**: `[a-zA-Z_][a-zA-Z0-9_]*`.

## 2. Literals & Types
- **Integers**: `0`, `42`, `-7`
- **Floats**: `3.14`, `-0.5`
- **Strings**: Double-quoted `"hello"`, escapes `\n`, `\t`, `\"`, `\\`.
- **Booleans**: `yay` (true) and `nay` (false). **Strict typing**: conditions in `when`, `spin`, `both`, `either`, `flip` MUST be booleans (`yay`/`nay`), otherwise `TypeError`.
- **Null**: `nil`
- **Lists**: Curly braces with `|` separator: `{ 1 | 2 | 3 }`, empty list `{}`. **1-based indexed.**
- **Maps**: `%{ "a" => 1 | "b" => 2 }`, empty map `%{}`. Keys may be strings, ints, or bools.

## 3. Rightward Bindings & Enforced Mutability
Values ALWAYS flow left-to-right into names:
- `<expr> => name ~` : Bind **immutable** variable `name` in the current scope.
- `<expr> =>> name ~` : Declare **mutable** variable `name` in the current scope.
- `<expr> :=> name ~` : Reassign an **already-declared mutable** variable `name` (searches current and enclosing scopes).
- **Constraints**:
  - Using `:=>` on an immutable variable (including function parameters and `walk` loop variables) raises `MutabilityError`.
  - Using `:=>` on an undeclared variable raises `NameError`.
  - Declaring `=>` or `=>>` for a name already declared in the exact same block raises `RedeclareError`.

## 4. Prefix-Bracket Built-in Operations (NO Infix Operators!)
PotetoLang has **NO infix operators** (`+`, `-`, `*`, `/`, `==`, `<`, `&&`, etc. are syntax errors). Every operation uses prefix form `op[arg1 | arg2 | ...]`:

### Arithmetic (numbers only)
- `add[a | b]` (addition), `sub[a | b]` (subtraction), `mul[a | b]` (multiplication)
- `div[a | b]` (integer floor division), `fdiv[a | b]` (float division), `rem[a | b]` (modulo; same sign as `b`, Python `%` semantics)
- `pow[a | b]` (exponentiation), `neg[a]` (unary negation), `abs[a]`, `min[a | b]`, `max[a | b]`

### Comparison (return `yay` or `nay`)
- `eq[a | b]`, `neq[a | b]`, `lt[a | b]`, `le[a | b]`, `gt[a | b]`, `ge[a | b]`

### Boolean Logic (short-circuiting; operands must be booleans)
- `both[a | b]` (AND), `either[a | b]` (OR), `flip[a]` (NOT)

### Lists & Strings (ALL 1-BASED INDEXING!)
- `len[x]` : Number of elements (list), characters (string), or entries (map).
- `at[seq | i]` : 1-based element access (`1 <= i <= len[seq]`). `i < 1` or `i > len[seq]` raises `BoundsError`. For strings, returns a 1-char string.
- `put[list | i | val]` : Mutates `list` in-place at 1-based index `i`, returns `list`. Raises `BoundsError` if out of `1..len[list]`.
- `slice[seq | start | end]` : **1-based, INCLUSIVE of both `start` and `end`**. If `start > end`, returns empty `{}` or `""`. Otherwise requires `1 <= start` and `end <= len[seq]`, else `BoundsError`.
- `push[list | val]` : Appends `val` to the END of `list` in-place, returns `list`.
- `pop[list]` : Removes and returns the LAST element of `list` (`BoundsError` if empty).
- `glue[a | b]` : Concatenates two strings OR two lists, returning a new string/list.
- `has[coll | item]` : Returns `yay` if `item` is in list, substring of string, or key of map; else `nay`.
- `sort[list]` : Returns a NEW ascending-sorted copy of `list` (supports numbers, strings, or lists compared lexicographically).
- `rev[seq]` : Returns a NEW reversed copy of list or string.
- `range[start | end]` : Returns list `{start | start+1 | ... | end}` (**inclusive of `end`**; `{}` if `start > end`).
- `copy[coll]` : Returns a shallow copy of list or map.

### Maps
- `get[map | key]` : Value for `key` (raises `KeyError` if missing).
- `get_or[map | key | default]` : Value for `key` if present, else `default`.
- `set[map | key | val]` : Sets `key` to `val` in `map` in-place, returns `map`.
- `del[map | key]` : Deletes `key` from `map` in-place if present, returns `map`.
- `keys[map]` : Returns a list of keys in insertion order.

### Strings & Conversions
- `split[s | sep]` : Splits `s` by `sep`. If `sep` is `""`, returns list of 1-character strings.
- `join[list | sep]` : Joins list of strings with `sep`.
- `lower[s]`, `upper[s]`, `trim[s]`
- `ord[ch]` : Unicode code point of 1-char string. `chr[n]` : 1-char string from code point.
- `to_int[x]`, `to_float[x]`, `to_str[x]`
- `is_int[x]`, `is_str[x]`, `is_list[x]`, `is_map[x]`, `is_nil[x]` (return `yay`/`nay`).

## 5. Control Flow
- **Guard Branching (`when`)**: Evaluates guards top-to-bottom; runs ONLY the first branch whose boolean condition is `yay`. Optional wildcard `_` matches otherwise.
  ```
  when <<
      lt[x | 0] ? <<
          yield neg[x] ~
      >>
      eq[x | 0] ? <<
          yield 0 ~
      >>
      _ ? <<
          yield x ~
      >>
  >>
  ```
- **While Loop (`spin`)**: Repeats while boolean condition in `[...]` is `yay`. Supports `halt ~` (break) and `skip ~` (continue).
  ```
  1 =>> i ~
  spin [le[i | n]] <<
      add[i | 1] :=> i ~
  >>
  ```
- **For-Each Loop (`walk`)**: Iterates front-to-back over list elements, string 1-char strings, or map keys. Loop variable is immutable in each iteration. Supports `halt ~` and `skip ~`.
  ```
  walk items => item <<
      push[out | item] ~
  >>
  ```

## 6. Functions (`craft`, `call`, `yield`)
- **Definition**: `craft fname [p1 | p2] << ... >>` (zero params: `craft fname [] << ... >>`). Parameters are immutable inside the body.
- **Calling user functions**: MUST use the `call` keyword: `call fname[arg1 | arg2]` (zero args: `call fname[]`). Built-in operations NEVER use `call`.
- **Returning**: `yield <expr> ~` (or `yield ~` to return `nil`). Falling off the end returns `nil`.
- Helper functions may be defined at top level or nested inside another `craft`. Recursion is supported.
