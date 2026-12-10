"""Experiment 6: Tier-4 Long-Horizon Multi-Function Stress Test (8 complex stateful/compositional tasks).

Designed to push frontier models beyond 20-40 line single-function algorithms into 60-120 line
multi-function programs (parsers, caches, graph algorithms, interpreters, grid simulators)
where sustained adherence to PotetoLang syntax or PotetoThon's 7 inverted rules compounds with length.
"""

from __future__ import annotations

from benchmark.tasks import Task

TIER4_TASKS: list[Task] = [
    Task(
        id="t31_expr_parser",
        tier=4,
        title="Recursive-Descent Arithmetic Parser",
        params=("expr",),
        description=(
            "Given a string `expr` containing non-negative integers, spaces, parentheses `(` `)`, "
            "unary minus `-`, and binary operators `+`, `-`, `*`, `/` (where `/` is integer floor division, "
            "standard precedence `*`/`/` > `+`/`-`, left-associative), parse and evaluate `expr` and return the integer result."
        ),
        public_tests=(
            (("3 + 4 * (2 - 5) / 2",), -3),
            (("- (3 + (4 - 1) * 2)",), -9),
        ),
        hidden_tests=(
            (("42",), 42),
            (("10 - 3 - 2",), 5),
            (("20 / 3 / 2",), 3),
            (("((2 + 3) * (4 + 5)) - 10 / 3",), 42),
            (("-5 + 2 * -3",), -11),
        ),
        rules_exercised=("P1", "P2", "P3", "P4", "P5", "P6"),
    ),
    Task(
        id="t32_lru_cache_sim",
        tier=4,
        title="LRU Cache Simulator",
        params=("capacity", "ops"),
        description=(
            "Simulate a Least Recently Used (LRU) cache with positive integer `capacity`. "
            "`ops` is a list of command strings: `\"put K V\"` (insert or update integer key K with integer value V, "
            "marking K most-recently used; if size exceeds `capacity`, evict the least-recently used key) "
            "and `\"get K\"` (if K is present, mark it most-recently used and record its value; otherwise record `-1`). "
            "Return the list of recorded integers from all `\"get\"` commands in execution order."
        ),
        public_tests=(
            ((2, ["put 1 10", "put 2 20", "get 1", "put 3 30", "get 2", "put 4 40", "get 1", "get 3", "get 4"]), [10, -1, -1, 30, 40]),
            ((1, ["put 5 50", "put 6 60", "get 5", "get 6"]), [-1, 60]),
        ),
        hidden_tests=(
            ((2, ["get 1", "put 1 1", "put 1 9", "get 1"]), [-1, 9]),
            ((2, ["put 1 1", "put 2 2", "put 1 10", "put 3 3", "get 2", "get 1", "get 3"]), [-1, 10, 3]),
            ((3, ["put 1 1", "put 2 2", "put 3 3", "get 1", "put 4 4", "get 2", "get 3", "get 4", "get 1"]), [1, -1, 3, 4, 1]),
            ((2, ["put 2 1", "put 1 1", "put 2 3", "put 4 1", "get 1", "get 2"]), [-1, 3]),
            ((3, []), []),
        ),
        rules_exercised=("P1", "P2", "P3", "P5", "P6"),
    ),
    Task(
        id="t33_dijkstra_path",
        tier=4,
        title="Weighted Shortest Path (Dijkstra)",
        params=("edges", "start", "target"),
        description=(
            "Given a directed graph with non-negative integer weights as a list of `[u, v, w]` entries "
            "(where `u`, `v` are node name strings and `w >= 0` is an integer weight), a string `start`, and a string `target`, "
            "return the minimum total path weight from `start` to `target`, `0` if `start == target`, or `-1` if unreachable."
        ),
        public_tests=(
            (([["A", "B", 4], ["A", "C", 2], ["C", "B", 1], ["B", "D", 5], ["C", "D", 10]], "A", "D"), 8),
            (([["A", "B", 3], ["C", "D", 1]], "A", "D"), -1),
        ),
        hidden_tests=(
            (([], "X", "X"), 0),
            (([["A", "B", 10], ["A", "C", 1], ["C", "D", 1], ["D", "B", 1]], "A", "B"), 3),
            (([["S", "A", 0], ["A", "B", 0], ["B", "T", 5], ["S", "T", 6]], "S", "T"), 5),
            (([["A", "B", 2], ["B", "A", 1], ["B", "C", 3], ["A", "C", 10]], "A", "C"), 5),
            (([["1", "2", 7], ["1", "3", 9], ["1", "6", 14], ["2", "3", 10], ["2", "4", 15], ["3", "4", 11], ["3", "6", 2], ["4", "5", 6], ["6", "5", 9]], "1", "5"), 20),
        ),
        rules_exercised=("P1", "P2", "P3", "P5", "P6"),
    ),
    Task(
        id="t34_topo_sort_lex",
        tier=4,
        title="Lexicographically Smallest Topological Sort",
        params=("nodes", "edges"),
        description=(
            "Given a list of unique string node names `nodes` and a list of directed dependency edges `[u, v]` "
            "(meaning `u` must appear before `v`), return the lexicographically smallest valid topological ordering of all `nodes`. "
            "If the graph contains a cycle (no valid ordering exists), return an empty list `[]`."
        ),
        public_tests=(
            ((["c", "a", "b", "d"], [["b", "d"], ["a", "d"], ["c", "a"]]), ["b", "c", "a", "d"]),
            ((["a", "b"], [["a", "b"], ["b", "a"]]), []),
        ),
        hidden_tests=(
            (([], []), []),
            ((["z", "m", "a"], []), ["a", "m", "z"]),
            ((["a", "b", "c", "d"], [["a", "b"], ["b", "c"], ["c", "d"]]), ["a", "b", "c", "d"]),
            ((["a", "b", "c", "d", "e"], [["e", "a"], ["d", "b"], ["b", "c"], ["a", "c"]]), ["d", "b", "e", "a", "c"]),
            ((["a", "b", "c"], [["a", "b"], ["b", "c"], ["c", "a"]]), []),
        ),
        rules_exercised=("P1", "P2", "P3", "P5", "P6"),
    ),
    Task(
        id="t35_wildcard_match",
        tier=4,
        title="Glob Wildcard Pattern Matcher",
        params=("text", "pattern"),
        description=(
            "Given a string `text` and a glob `pattern` where `'?'` matches any single character and `'*'` "
            "matches any sequence of zero or more characters, return boolean true if `pattern` matches the entire `text`, else false."
        ),
        public_tests=(
            (("adceb", "*a*b"), True),
            (("acdcb", "a*c?b"), False),
        ),
        hidden_tests=(
            (("", ""), True),
            (("", "***"), True),
            (("", "?"), False),
            (("abefcdgiescdfimde", "ab*cd?i*de"), True),
            (("mississippi", "m??*ss*?i*pi"), False),
        ),
        rules_exercised=("P1", "P2", "P3", "P5", "P6"),
    ),
    Task(
        id="t36_text_justify",
        tier=4,
        title="Full Text Justification",
        params=("words", "max_width"),
        description=(
            "Pack non-empty list of words `words` greedily into lines of exact width `max_width` (each word has length <= `max_width`). "
            "For every line EXCEPT the last line (and any single-word line), distribute extra spaces as evenly as possible between words, "
            "assigning any remainder extra spaces one each to the leftmost gaps. "
            "For the last line or any single-word line, left-justify with single spaces between words and pad trailing spaces to `max_width`. "
            "Return the list of justified line strings."
        ),
        public_tests=(
            ((["This", "is", "an", "example", "of", "text", "justification."], 16), ["This    is    an", "example  of text", "justification.  "]),
            ((["What", "must", "be", "acknowledgment", "shall", "be"], 16), ["What   must   be", "acknowledgment  ", "shall be        "]),
        ),
        hidden_tests=(
            ((["hello"], 10), ["hello     "]),
            ((["a", "b", "c", "d"], 3), ["a b", "c d"]),
            ((["a", "b", "c", "d", "e"], 5), ["a b c", "d e  "]),
            ((["one", "two", "three", "four"], 10), ["one    two", "three four"]),
            ((["Science", "is", "what", "we", "understand", "well"], 14), ["Science     is", "what        we", "understand    ", "well          "]),
        ),
        rules_exercised=("P1", "P2", "P3", "P4", "P5", "P6", "P7"),
    ),
    Task(
        id="t37_mini_lang_eval",
        tier=4,
        title="Stateful Mini-Statement Interpreter",
        params=("stmts",),
        description=(
            "Given a list of statement strings `stmts`, execute them sequentially maintaining an integer variable environment:\n"
            "- `\"set VAR EXPR\"`: evaluate `EXPR` and store integer result in `VAR`\n"
            "- `\"if VAR > VAL add TARGET DELTA\"`: if current value of `VAR` (0 if unset) is strictly greater than integer `VAL`, add integer `DELTA` to `TARGET` (0 if unset)\n"
            "- `\"out EXPR\"`: evaluate `EXPR` and append the integer result to output list.\n"
            "`EXPR` is a space-separated left-to-right expression (no operator precedence — strictly left-to-right) of integer literals, "
            "variable names (default 0 if unset), and binary operators `+`, `-`, `*`, `/` (floor div), `%` (modulo). "
            "Return the list of integers emitted by `out` statements."
        ),
        public_tests=(
            ((["set x 10", "set y x + 5 * 2", "if y > 25 add x 7", "out x", "out y / 4"],), [17, 7]),
            ((["set a 3", "if a > 5 add a 10", "out a % 2 + 10"],), [11]),
        ),
        hidden_tests=(
            (([],), []),
            ((["out z + 5"],), [5]),
            ((["set a 10", "set a a - 3 * 4 / 5", "out a"],), [5]),
            ((["set x 1", "set y 2", "if x > 0 add y 3", "if y > 4 add x -10", "out x + y"],), [-4]),
            ((["set k 17", "out k % 5", "set k k / 3 + 1", "out k * k"],), [2, 36]),
        ),
        rules_exercised=("P1", "P2", "P3", "P4", "P5", "P6"),
    ),
    Task(
        id="t38_game_of_life_k",
        tier=4,
        title="Multi-Step Conway's Game of Life",
        params=("grid", "steps"),
        description=(
            "Given a non-empty `R x C` binary matrix `grid` (`0` = dead, `1` = alive) and non-negative integer `steps`, "
            "simulate `steps` synchronous generations of Conway's Game of Life with dead cells outside the boundary: "
            "a live cell survives iff it has 2 or 3 live 8-neighbors; a dead cell becomes alive iff it has exactly 3 live 8-neighbors. "
            "Return the resulting `R x C` matrix."
        ),
        public_tests=(
            (([[0, 1, 0], [0, 1, 0], [0, 1, 0]], 1), [[0, 0, 0], [1, 1, 1], [0, 0, 0]]),
            (([[0, 1, 0], [0, 1, 0], [0, 1, 0]], 2), [[0, 1, 0], [0, 1, 0], [0, 1, 0]]),
        ),
        hidden_tests=(
            (([[1, 1], [1, 1]], 5), [[1, 1], [1, 1]]),
            (([[1, 0, 0], [0, 1, 1], [1, 1, 0]], 0), [[1, 0, 0], [0, 1, 1], [1, 1, 0]]),
            (([[0, 1, 0, 0], [0, 0, 1, 0], [1, 1, 1, 0], [0, 0, 0, 0]], 4), [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 1, 1, 1]]),
            (([[1]], 1), [[0]]),
            (([[0, 1, 0], [0, 0, 1], [1, 1, 1], [0, 0, 0]], 1), [[0, 0, 0], [1, 0, 1], [0, 1, 1], [0, 1, 0]]),
        ),
        rules_exercised=("P1", "P2", "P3", "P5", "P6"),
    ),
]

TIER4_BY_ID: dict[str, Task] = {t.id: t for t in TIER4_TASKS}
