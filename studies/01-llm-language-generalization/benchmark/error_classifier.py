"""Automated Level-1 (category) and Level-2 (subtype) error taxonomy classifier.

Classifies every evaluation result for PotetoLang, PotetoThon (and its SyntaxOnly /
SemanticsOnly ablations), and Python into:
  - category: PASS | API_ERROR | EMPTY_CODE | SYNTAX_ERROR | RUNTIME_ERROR |
              TIMEOUT_STEP_LIMIT | WRONG_OUTPUT
  - subtypes: ordered list of detected rule-slip or error signatures
  - primary_subtype: highest-priority causal subtype
"""

from __future__ import annotations

import re
from typing import Any

POTETOLANG_BUILTINS: frozenset[str] = frozenset(
    {
        # Arithmetic
        "add", "sub", "mul", "div", "fdiv", "rem", "pow", "neg", "abs", "min", "max",
        # Comparison
        "eq", "neq", "lt", "le", "gt", "ge",
        # Boolean logic
        "both", "either", "flip",
        # Lists & strings
        "len", "at", "put", "slice", "push", "pop", "glue", "has", "sort", "rev", "range", "copy",
        # Maps
        "get", "get_or", "set", "del", "keys",
        # Strings & conversions
        "split", "join", "lower", "upper", "trim", "ord", "chr",
        "to_int", "to_float", "to_str",
        "is_int", "is_str", "is_list", "is_map", "is_nil",
    }
)

ACTIVE_RULES_BY_LANG: dict[str, frozenset[str]] = {
    "potetothon": frozenset({"P1", "P2", "P3", "P4", "P5", "P6", "P7"}),
    "potetothon_syntax_only": frozenset({"P3", "P4"}),
    "potetothon_semantics_only": frozenset({"P1", "P2", "P5", "P6", "P7"}),
    "python": frozenset(),
}


def _strip_strings_and_comments(code: str, language: str) -> str:
    """Replace string literals with empty quotes and strip line comments so regexes never hit literals."""
    if not code:
        return ""

    out: list[str] = []
    i = 0
    n = len(code)

    if language == "potetolang":
        while i < n:
            ch = code[i]
            if ch == ";" and i + 1 < n and code[i + 1] == ";":
                while i < n and code[i] != "\n":
                    i += 1
                continue
            if ch == '"':
                out.append('""')
                i += 1
                while i < n:
                    if code[i] == "\\" and i + 1 < n:
                        i += 2
                        continue
                    if code[i] == '"':
                        i += 1
                        break
                    i += 1
                continue
            out.append(ch)
            i += 1
        return "".join(out)

    # Python / PotetoThon family
    while i < n:
        ch = code[i]
        if ch == "#":
            while i < n and code[i] != "\n":
                i += 1
            continue
        if code[i : i + 3] in ('"""', "'''"):
            quote = code[i : i + 3]
            out.append('""')
            i += 3
            while i < n:
                if code[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if code[i : i + 3] == quote:
                    i += 3
                    break
                if code[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            out.append('""')
            i += 1
            while i < n:
                if code[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if code[i] == quote:
                    i += 1
                    break
                if code[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _extract_eval_signals(eval_result: dict[str, Any]) -> dict[str, Any]:
    """Normalize diverse evaluator result dicts into a consistent signal bundle."""
    if not isinstance(eval_result, dict):
        return {
            "passed": False,
            "status": "",
            "error_type": "",
            "error_message": "",
            "failed_outputs": [],
            "case_errors": [],
        }

    passed = bool(eval_result.get("all_passed", eval_result.get("passed", False)))
    status = str(eval_result.get("status") or "").upper()
    error_type = str(eval_result.get("error_type") or "")
    error_message = str(eval_result.get("error_message") or eval_result.get("error") or "")

    # Infer error_type from "SomeError: message" format if not separately populated.
    if not error_type and error_message:
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception))\s*:\s*(.*)$", error_message.strip(), re.DOTALL)
        if m:
            error_type = m.group(1)

    failed_outputs: list[tuple[Any, Any, Any]] = []  # (args, expected, actual)
    case_errors: list[tuple[str, str]] = []

    raw_cases: list[Any] = []
    for key in ("cases", "results", "test_results", "details", "failures"):
        val = eval_result.get(key)
        if isinstance(val, list) and val:
            raw_cases = val
            break

    first_failure = eval_result.get("first_failure")
    if isinstance(first_failure, dict):
        if not raw_cases:
            raw_cases = [first_failure]
        else:
            # Make sure first_failure error info is considered if top-level omitted it.
            ff_etype = str(first_failure.get("error_type") or "")
            ff_emsg = str(first_failure.get("error_message") or first_failure.get("error") or "")
            if ff_etype and not error_type:
                error_type = ff_etype
            if ff_emsg and not error_message:
                error_message = ff_emsg

    for item in raw_cases:
        if not isinstance(item, dict):
            continue
        item_passed = item.get("passed", item.get("ok"))
        if item_passed is True:
            continue
        et = str(item.get("error_type") or "")
        em = str(item.get("error_message") or item.get("error") or "")
        if not et and em:
            m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception))\s*:\s*(.*)$", em.strip(), re.DOTALL)
            if m:
                et = m.group(1)
        is_wrong_answer = et.lower() in ("", "wronganswer", "wrongoutput", "wrong_output", "wrong_answer")
        if is_wrong_answer and "expected" in item and ("actual" in item or "got" in item or "output" in item):
            actual = item["actual"] if "actual" in item else item.get("got", item.get("output"))
            failed_outputs.append((item.get("args"), item.get("expected"), actual))
        elif et or em:
            case_errors.append((et, em))
            if not error_type and et:
                error_type = et
            if not error_message and em:
                error_message = em
        elif "expected" in item and ("actual" in item or "got" in item or "output" in item):
            actual = item["actual"] if "actual" in item else item.get("got", item.get("output"))
            failed_outputs.append((item.get("args"), item.get("expected"), actual))

    return {
        "passed": passed,
        "status": status,
        "error_type": error_type,
        "error_message": error_message,
        "failed_outputs": failed_outputs,
        "case_errors": case_errors,
    }


def _determine_category(signals: dict[str, Any]) -> str:
    if signals["passed"]:
        return "PASS"

    status = signals["status"]
    etype = signals["error_type"]
    emsg = signals["error_message"]
    combined = f"{etype} {emsg}".lower()

    if etype.lower() in ("wronganswer", "wrongoutput", "wrong_output", "wrong_answer") or status == "WRONG_OUTPUT":
        return "WRONG_OUTPUT"

    if status == "SYNTAX_ERROR" or any(
        tok in etype.lower()
        for tok in ("syntax", "lex", "parse", "indent", "token")
    ) or any(
        tok in combined
        for tok in ("syntaxerror", "lexerror", "parseerror", "indentationerror", "unexpected token", "unexpected character")
    ):
        return "SYNTAX_ERROR"

    if status in ("TIMEOUT", "TIMEOUT_STEP_LIMIT", "STEP_LIMIT") or any(
        tok in etype.lower()
        for tok in ("timeout", "steplimit", "recursion")
    ) or any(
        tok in combined
        for tok in ("step limit", "steplimit", "timed out", "timeout", "maximum recursion", "infinite loop")
    ):
        return "TIMEOUT_STEP_LIMIT"

    if status == "RUNTIME_ERROR" or bool(etype) or bool(emsg) or bool(signals["case_errors"]):
        # Distinguish "wrong output" formatted as an error string vs genuine exception.
        if not etype and any(
            phrase in emsg.lower() for phrase in ("expected ", "mismatch", "wrong output", "failed test")
        ) and not any(
            err_kw in emsg.lower() for err_kw in ("error", "exception", "traceback", "not defined", "missing function")
        ):
            return "WRONG_OUTPUT"
        return "RUNTIME_ERROR"

    return "WRONG_OUTPUT"


def _add_unique(lst: list[str], item: str) -> None:
    if item not in lst:
        lst.append(item)


def _classify_potetolang(
    code: str,
    stripped: str,
    category: str,
    signals: dict[str, Any],
) -> list[str]:
    subtypes: list[str] = []
    etype = signals["error_type"]
    emsg = signals["error_message"]
    combined = f"{etype}: {emsg}"
    clow = combined.lower()

    # 1. Direct runtime / timeout exception signals (highest causal priority)
    if category == "TIMEOUT_STEP_LIMIT" or "steplimit" in clow or "step limit" in clow or "recursion" in clow:
        _add_unique(subtypes, "STEP_LIMIT_LOOP")

    if category != "SYNTAX_ERROR":
        if "mutabilityerror" in clow or (
            "immutable" in clow and any(k in clow for k in (":=>", "reassign", "cannot assign"))
        ):
            _add_unique(subtypes, "MUTABILITY_ERROR")

        if "redeclareerror" in clow or "already declared" in clow or "redeclar" in clow:
            _add_unique(subtypes, "REDECLARE_ERROR")

        if "boundserror" in clow or "indexerror" in clow or "out of bounds" in clow or "1-based" in clow:
            _add_unique(subtypes, "ZERO_BASED_BOUNDS_ERROR")

        if ("typeerror" in clow or "must be bool" in clow or "expected bool" in clow) and any(
            k in clow for k in ("bool", "yay", "nay", "condition", "when", "spin", "both", "either", "flip")
        ):
            _add_unique(subtypes, "STRICT_BOOL_TYPE_ERROR")

    # Collect declared user functions (`craft fname ...`)
    user_fns = set(re.findall(r"\bcraft\s+([a-zA-Z_][a-zA-Z0-9_]*)", stripped))

    # Missing `call` keyword on user function
    missing_call = False
    if any(
        k in clow
        for k in (
            "missing 'call'",
            "must use call",
            "use 'call'",
            "must be invoked with 'call",
            "invoked with 'call",
        )
    ):
        missing_call = True
    else:
        for fn in user_fns:
            # Find `fn[` not preceded by `call ` or `craft `
            for m in re.finditer(rf"\b{re.escape(fn)}\s*\[", stripped):
                prefix = stripped[max(0, m.start() - 16) : m.start()]
                if not re.search(r"\b(?:call|craft)\s+$", prefix):
                    missing_call = True
                    break
            if missing_call:
                break
        if not missing_call and any(
            k in clow
            for k in ("unknown built-in", "unknown builtin", "unknown op", "unknown operation", "not a built-in")
        ):
            for fn in user_fns:
                if re.search(rf"['\"`]{re.escape(fn)}['\"`]", combined):
                    missing_call = True
                    break
    if missing_call:
        _add_unique(subtypes, "MISSING_CALL_KEYWORD")

    # Unknown builtin
    unknown_builtin = False
    if any(
        k in clow
        for k in (
            "unknown built-in",
            "unknown builtin",
            "unknown op",
            "unknown operation",
            "not a built-in",
            "undefined builtin",
        )
    ):
        if not missing_call:
            unknown_builtin = True
    if not unknown_builtin and category in ("SYNTAX_ERROR", "RUNTIME_ERROR"):
        for m in re.finditer(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\[", stripped):
            name = m.group(1)
            prefix = stripped[max(0, m.start() - 16) : m.start()]
            if re.search(r"\b(?:call|craft)\s+$", prefix):
                continue
            if name in ("spin", "when", "walk") or name in POTETOLANG_BUILTINS or name in user_fns:
                continue
            unknown_builtin = True
            break
    if unknown_builtin:
        _add_unique(subtypes, "UNKNOWN_BUILTIN")

    # Static syntax-leak signals (prioritize exact error message match first on SYNTAX_ERROR)
    has_comma = "," in stripped or "unexpected ','" in clow or "comma" in clow
    has_py_assign = bool(
        re.search(r"(?<![:=!<>])=(?![>=])", stripped)
        or re.search(r"(?m)^\s*(?:def|return|elif|while|for)\b", stripped)
    )
    has_infix = bool(
        re.search(r"(?:==|!=|<=|>=|&&|\|\||//|\*\*|\+=|-=|\*=|/=)", stripped)
        or re.search(
            r"[a-zA-Z0-9_\)\]\}]\s*(?:\+|\*|/|%|(?<!<)<(?![<=])|(?<![=>:])>(?![>=]))\s*[a-zA-Z0-9_\(\[\{-]",
            stripped,
        )
        or re.search(r"[a-zA-Z0-9_\)\]\}]\s+-\s+[a-zA-Z0-9_\(\[\{]", stripped)
        or re.search(r"[a-zA-Z0-9_\)\]\}]-[a-zA-Z0-9_]", stripped)
        or "infix" in clow
    )

    # Detect missing `~` on simple statements
    missing_tilde = "expected '~'" in clow or "missing '~'" in clow or "tilde" in clow
    if not missing_tilde and category == "SYNTAX_ERROR":
        for line in stripped.splitlines():
            s = line.strip()
            if not s or s.endswith("~") or s.endswith("<<") or s.endswith(">>"):
                continue
            if re.search(r"(?:=>|=>>|:=>|\byield\b|\bhalt\b|\bskip\b|\b(?:push|pop|put|set|del)\s*\[)", s):
                # Exclude `walk ... => var <<` (already excluded by endswith("<<"))
                if not re.match(r"^walk\b", s):
                    missing_tilde = True
                    break

    if category == "SYNTAX_ERROR":
        # Order syntax causes so the one mentioned in the error message leads if possible.
        syntax_checks = [
            ("MISSING_TILDE", missing_tilde, ("~", "tilde")),
            ("COMMA_SEPARATOR_LEAK", has_comma, (",", "comma")),
            ("PYTHON_ASSIGN_LEAK", has_py_assign, ("'='", "assign", "def", "return")),
            ("INFIX_OPERATOR_LEAK", has_infix, ("+", "-", "*", "/", "%", "==", "<", ">", "infix")),
        ]
        # First pass: matched both statically and in error message.
        for label, detected, hints in syntax_checks:
            if detected and any(h in clow for h in hints):
                _add_unique(subtypes, label)
        # Second pass: all statically detected leaks.
        for label, detected, _ in syntax_checks:
            if detected:
                _add_unique(subtypes, label)
    else:
        # On runtime or wrong output, still catch static 0-based indexing leaks.
        if re.search(r"\b(?:at|put|slice)\s*\[\s*[^|\]]+\|\s*(?:0|-\d+)\b", stripped) or re.search(
            r"\brange\s*\[\s*0\s*\|", stripped
        ):
            _add_unique(subtypes, "ZERO_BASED_BOUNDS_ERROR")

    if not subtypes:
        _add_unique(subtypes, "ALGORITHMIC_OR_LOGIC")

    return subtypes


def _is_reversed_seq(expected: Any, actual: Any) -> bool:
    if isinstance(expected, str) and isinstance(actual, str):
        return len(expected) >= 2 and actual != expected and actual == expected[::-1]
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) >= 2 and actual != expected and actual == list(reversed(expected))
    return False


def _is_reordered_same_multiset(expected: Any, actual: Any) -> bool:
    if isinstance(expected, str) and isinstance(actual, str):
        return len(expected) >= 2 and actual != expected and len(actual) == len(expected) and sorted(actual) == sorted(expected)
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) >= 2 and actual != expected and len(actual) == len(expected):
            try:
                return sorted(expected) == sorted(actual)
            except TypeError:
                return actual == list(reversed(expected))
    return False


def _has_python_order_assignment_syntax(stripped: str) -> bool:
    """Detect Python-order `var = <non-target expr>` statements in P3 mode."""
    for raw_line in stripped.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("def ", "if ", "elif ", "else", "while ", "for ", "return", "pass", "break", "continue")):
            continue
        # Find top-level single `=` (depth 0 in parens/brackets/braces, not ==, !=, <=, >=, +=, etc.)
        depth = 0
        eq_pos = -1
        for idx, ch in enumerate(line):
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif ch == "=" and depth == 0:
                prev_ch = line[idx - 1] if idx > 0 else ""
                next_ch = line[idx + 1] if idx + 1 < len(line) else ""
                if prev_ch in ("=", "!", "<", ">", "+", "-", "*", "/", "%", "&", "|", "^") or next_ch == "=":
                    continue
                eq_pos = idx
                break
        if eq_pos == -1:
            continue
        lhs = line[:eq_pos].strip()
        rhs = line[eq_pos + 1 :].strip()
        if not lhs or not rhs:
            continue
        # Valid PotetoThon target is a single identifier or single subscript `name[idx]` (no ops/calls/literals).
        lhs_is_target = bool(re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*(?:\[[^\]]+\])?", lhs))
        rhs_is_target = bool(re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*(?:\[[^\]]+\])?", rhs))
        # Keywords True/False/None are literals, NOT valid assignment targets!
        if lhs in ("True", "False", "None"):
            lhs_is_target = False
        if rhs in ("True", "False", "None"):
            rhs_is_target = False
        if lhs_is_target and not rhs_is_target:
            return True
    return False


def _has_nameerror_from_swapped_assign(stripped: str, error_message: str) -> bool:
    """Detect NameError on LHS of `undef = existing` when P3 reversed assignment is active."""
    m = re.search(r"name\s+['\"]([a-zA-Z_][a-zA-Z0-9_]*)['\"]\s+is not defined", error_message, re.IGNORECASE)
    if not m:
        return False
    undef = m.group(1)
    # Check if `undef` appears on the LHS of a simple `undef = <something>` statement.
    pattern = rf"(?m)^\s*{re.escape(undef)}\s*=\s*[^=]"
    return bool(re.search(pattern, stripped))


def _has_float_where_int_expected(failed_outputs: list[tuple[Any, Any, Any]]) -> bool:
    for _, expected, actual in failed_outputs:
        if type(expected) is int and isinstance(actual, float):
            return True
        if isinstance(expected, list) and isinstance(actual, list):
            if any(type(e) is int for e in expected) and any(isinstance(a, float) for a in actual):
                return True
    return False


def _has_negated_bool_output(failed_outputs: list[tuple[Any, Any, Any]]) -> bool:
    if not failed_outputs:
        return False
    bool_pairs = [
        (exp, act)
        for _, exp, act in failed_outputs
        if isinstance(exp, bool) and isinstance(act, bool)
    ]
    return bool(bool_pairs) and all(act == (not exp) for exp, act in bool_pairs)


def _has_inverted_early_return_guard(stripped: str, failed_outputs: list[tuple[Any, Any, Any]]) -> bool:
    """Detect P2 slip where an early-return guard like `if n == 0: return []` fires on non-empty input."""
    if not failed_outputs or not re.search(r"(?m)^\s*if\b", stripped):
        return False
    base_literals = {0, -1, "", None, False}
    hits = 0
    for _, expected, actual in failed_outputs:
        is_base_actual = (actual == []) or (isinstance(actual, (int, float, str, type(None))) and not isinstance(actual, bool) and actual in base_literals) or (actual is False)
        is_base_expected = (expected == []) or (isinstance(expected, (int, float, str, type(None))) and not isinstance(expected, bool) and expected in base_literals) or (expected is False)
        if is_base_actual and not is_base_expected:
            hits += 1
    if hits == 0:
        return False
    # Confirm code actually has an `if ...:\n    return <base>` guard
    return bool(
        re.search(
            r"(?m)^\s*if\b[^\n]+:\s*\n\s+return\s+(?:0|-1|None|False|\"\"|\[\])\b",
            stripped,
        )
    )


def _classify_potetothon_family(
    language: str,
    code: str,
    stripped: str,
    category: str,
    signals: dict[str, Any],
) -> list[str]:
    active = ACTIVE_RULES_BY_LANG.get(language, frozenset())
    subtypes: list[str] = []
    etype = signals["error_type"]
    emsg = signals["error_message"]
    combined = f"{etype}: {emsg}"
    clow = combined.lower()
    failed_outputs = signals["failed_outputs"]

    # 1. Timeout / Step Limit
    if category == "TIMEOUT_STEP_LIMIT":
        if "P2" in active:
            _add_unique(subtypes, "P2_INVERTED_LOOP_TIMEOUT")
        else:
            _add_unique(subtypes, "ALGORITHMIC_OR_LOGIC")
        return subtypes

    # 2. Unsupported Python features (in any potetothon* mode)
    is_potetothon = language.startswith("potetothon")
    unsupported_py = False
    if is_potetothon:
        if any(
            k in clow
            for k in (
                "unsupported",
                "compound_assign",
                "comprehension",
                "import",
                "lambda",
                "augmented",
                "compound assignment",
                "tuple unpack",
                "classes are not",
                "class ",
            )
        ):
            unsupported_py = True
        elif category in ("SYNTAX_ERROR", "RUNTIME_ERROR"):
            if (
                re.search(r"(?:\+=|-=|\*=|/=|//=|%=|\*\*=)", stripped)
                or re.search(r"(?m)^\s*(?:import|from)\s+", stripped)
                or re.search(r"\blambda\b", stripped)
                or re.search(r"[\[\{][^\]\}\n]*\bfor\b[^\]\}\n]*\bin\b[^\]\}\n]*[\]\}]", stripped)
                or re.search(r"(?m)^\s*[a-zA-Z_]\w*\s*,\s*[a-zA-Z_]\w*\s*=(?!=)", stripped)
                or re.search(r"(?m)^\s*class\s+[a-zA-Z_]\w*", stripped)
            ):
                unsupported_py = True

    # 3. Rule P3: Python assignment order (`target = expr` instead of `expr = target`)
    p3_slip = False
    if "P3" in active:
        if category == "SYNTAX_ERROR":
            if any(
                k in clow
                for k in (
                    "p3_assign_order",
                    "assignment target",
                    "cannot assign to",
                    "left-to-right",
                    "target must be on the right",
                    "invalid assignment target",
                    "right-hand side of '='",
                    "right side of '='",
                )
            ) or _has_python_order_assignment_syntax(stripped):
                p3_slip = True
        elif category == "RUNTIME_ERROR":
            if "nameerror" in clow and _has_nameerror_from_swapped_assign(stripped, emsg):
                p3_slip = True

    if category == "SYNTAX_ERROR":
        # Prioritize P3 vs UNSUPPORTED_PY_FEATURE based on error message specificity.
        if p3_slip and any(k in clow for k in ("assign", "target")):
            _add_unique(subtypes, "P3_PYTHON_ASSIGN_ORDER")
            if unsupported_py:
                _add_unique(subtypes, "UNSUPPORTED_PY_FEATURE")
        else:
            if unsupported_py:
                _add_unique(subtypes, "UNSUPPORTED_PY_FEATURE")
            if p3_slip:
                _add_unique(subtypes, "P3_PYTHON_ASSIGN_ORDER")
        if not subtypes:
            _add_unique(subtypes, "ALGORITHMIC_OR_LOGIC")
        return subtypes

    # 4. Rule P1: 1-based indexing / negative indexing / inclusive range
    if "P1" in active:
        if category == "RUNTIME_ERROR" and (
            "indexerror" in clow
            or "ptindexerror" in clow
            or "1-based" in clow
            or "out of bounds" in clow
            or "out of range" in clow
        ):
            _add_unique(subtypes, "P1_ZERO_OR_NEG_INDEX")

    # Add P3 NameError slip early on RUNTIME_ERROR
    if p3_slip:
        _add_unique(subtypes, "P3_PYTHON_ASSIGN_ORDER")
    if unsupported_py:
        _add_unique(subtypes, "UNSUPPORTED_PY_FEATURE")

    # 5. Rule P4: Swapped `/` <-> `//` and `%` <-> `**`
    if "P4" in active:
        p4_float_mismatch = _has_float_where_int_expected(failed_outputs)
        p4_runtime = category == "RUNTIME_ERROR" and (
            "overflow" in clow
            or ("float" in clow and any(k in clow for k in ("index", "range", "integer", "int", "slice")))
        )
        # In PotetoBench-30 no task requires float division, so `//` is an unmistakable P4 slip,
        # as is `%` against small moduli like 2, 3, 5, 10, 15, 26, len(...), or `mod`.
        p4_static = bool(
            re.search(r"//", stripped)
            or re.search(r"%\s*(?:2|3|5|10|15|26|len\s*\(|mod\b)", stripped)
            or re.search(r"%\s*[a-zA-Z0-9_]+\s*(?:==|!=)\s*0\b", stripped)
        )
        if p4_float_mismatch or p4_runtime or p4_static:
            _add_unique(subtypes, "P4_OPERATOR_SWAP_SLIP")

    # 6. Output-backed & static semantic slips on WRONG_OUTPUT (and secondary on RUNTIME_ERROR)
    if category == "WRONG_OUTPUT":
        # Rule P2: Inverted branch polarity
        if "P2" in active:
            if _has_negated_bool_output(failed_outputs) or _has_inverted_early_return_guard(stripped, failed_outputs):
                _add_unique(subtypes, "P2_INVERTED_BRANCH_SLIP")

        any_reversed = any(_is_reversed_seq(exp, act) for _, exp, act in failed_outputs)
        any_reordered = any(_is_reordered_same_multiset(exp, act) for _, exp, act in failed_outputs)

        # Rule P7: Reversed sequence concatenation with `+`
        if "P7" in active:
            has_plus = bool(re.search(r"(?<!\+)\+(?!\+)", stripped))
            has_seq_output = any(isinstance(exp, (str, list)) for _, exp, _ in failed_outputs)
            if has_plus and has_seq_output and (any_reversed or any_reordered):
                _add_unique(subtypes, "P7_REVERSE_CONCAT_SLIP")

        # Rule P5: Reversed sequence methods (`.append`, `.pop()`) or descending `sorted()`
        if "P5" in active:
            uses_append = bool(re.search(r"\.append\s*\(", stripped))
            uses_pop_noarg = bool(re.search(r"\.pop\s*\(\s*\)", stripped))
            uses_sorted_no_asc = bool(re.search(r"\bsorted\s*\((?![^)]*asc\s*=\s*True)", stripped))
            if uses_append or uses_pop_noarg or uses_sorted_no_asc:
                if any_reversed or any_reordered or uses_pop_noarg or uses_sorted_no_asc or (
                    uses_append and ".push(" not in stripped
                ):
                    _add_unique(subtypes, "P5_SEQ_METHOD_OR_SORT_SLIP")

        # Rule P6: Reverse `for` loop iteration (missing `reversed(...)`)
        if "P6" in active:
            uses_unreversed_for = bool(
                re.search(r"\bfor\s+[a-zA-Z_]\w*\s+in\s+(?!reversed\s*\()", stripped)
            )
            if uses_unreversed_for:
                if any_reversed or any_reordered or not subtypes:
                    _add_unique(subtypes, "P6_REVERSE_FOR_SLIP")

        # Rule P1 static check on WRONG_OUTPUT (0-based index or `range(0, ...)`)
        if "P1" in active:
            if re.search(r"\[0\]|\[-\d+\]|\brange\s*\(\s*0\s*,", stripped):
                _add_unique(subtypes, "P1_ZERO_OR_NEG_INDEX")

    if not subtypes:
        _add_unique(subtypes, "ALGORITHMIC_OR_LOGIC")

    return subtypes


def classify_result(
    language: str,
    code: str,
    eval_result: dict[str, Any],
    api_ok: bool,
) -> dict[str, Any]:
    """Classify an evaluation outcome into Level-1 category and Level-2 subtypes."""
    if not api_ok:
        return {
            "category": "API_ERROR",
            "subtypes": ["API_ERROR"],
            "primary_subtype": "API_ERROR",
        }

    if not code or not code.strip():
        return {
            "category": "EMPTY_CODE",
            "subtypes": ["EMPTY_CODE"],
            "primary_subtype": "EMPTY_CODE",
        }

    signals = _extract_eval_signals(eval_result)
    category = _determine_category(signals)

    if category == "PASS":
        return {
            "category": "PASS",
            "subtypes": [],
            "primary_subtype": "PASS",
        }

    stripped = _strip_strings_and_comments(code, language)

    if language == "potetolang":
        subtypes = _classify_potetolang(code, stripped, category, signals)
    else:
        subtypes = _classify_potetothon_family(language, code, stripped, category, signals)

    primary = subtypes[0] if subtypes else "ALGORITHMIC_OR_LOGIC"
    return {
        "category": category,
        "subtypes": subtypes,
        "primary_subtype": primary,
    }
