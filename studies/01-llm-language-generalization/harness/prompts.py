"""Prompt construction, worked 3-shot examples, and code extraction for PotetoBench."""

from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path
from typing import Any

from benchmark.tasks import Task

ROOT_DIR = Path(__file__).resolve().parent.parent
SPECS_DIR = ROOT_DIR / "specs"

SPEC_FILES: dict[str, Path] = {
    "potetolang": SPECS_DIR / "potetolang_spec.md",
    "potetothon": SPECS_DIR / "potetothon_spec.md",
    "potetothon_syntax_only": SPECS_DIR / "potetothon_syntax_only_spec.md",
    "potetothon_semantics_only": SPECS_DIR / "potetothon_semantics_only_spec.md",
    "python": SPECS_DIR / "python_spec.md",
}

LANGUAGE_DISPLAY_NAMES: dict[str, str] = {
    "potetolang": "PotetoLang",
    "potetothon": "PotetoThon",
    "potetothon_syntax_only": "PotetoThon-SyntaxOnly",
    "potetothon_semantics_only": "PotetoThon-SemanticsOnly",
    "python": "Python 3",
}

FENCE_TAGS: dict[str, str] = {
    "potetolang": "potetolang",
    "potetothon": "potetothon",
    "potetothon_syntax_only": "potetothon",
    "potetothon_semantics_only": "potetothon",
    "python": "python",
}

_SPEC_CACHE: dict[str, str] = {}


def load_spec(language: str) -> str:
    if language not in SPEC_FILES:
        raise ValueError(
            f"Unknown language {language!r}. Valid languages: {list(SPEC_FILES)}"
        )
    if language not in _SPEC_CACHE:
        _SPEC_CACHE[language] = SPEC_FILES[language].read_text(encoding="utf-8").strip()
    return _SPEC_CACHE[language]


# =============================================================================
# 3 Worked Few-Shot Examples (strictly disjoint from all 30 tasks in tasks.py)
#   1. factorial(n): recursion, guard/inverted-if, arithmetic, return/yield
#   2. filter_even_squares(nums): 1-based indexing, loop, modulo/power, push
#   3. char_freq_top(s): string iteration, map/dict counting, sorting, concat
# =============================================================================

WORKED_EXAMPLES: dict[str, list[dict[str, Any]]] = {
    "potetolang": [
        {
            "name": "factorial",
            "description": (
                "Given a non-negative integer `n`, return `n!` (with `0! = 1`). "
                "Examples: `factorial(0) -> 1`, `factorial(5) -> 120`."
            ),
            "code": textwrap.dedent(
                """\
                craft factorial [n] <<
                    when <<
                        le[n | 1] ? <<
                            yield 1 ~
                        >>
                        _ ? <<
                            call factorial[sub[n | 1]] => prev ~
                            yield mul[n | prev] ~
                        >>
                    >>
                >>"""
            ),
        },
        {
            "name": "filter_even_squares",
            "description": (
                "Given a list of integers `nums`, return a new list containing the square of each even "
                "integer in `nums`, preserving left-to-right order. "
                "Examples: `filter_even_squares({ 1 | 2 | 3 | 4 | -6 }) -> { 4 | 16 | 36 }`, "
                "`filter_even_squares({}) -> {}`."
            ),
            "code": textwrap.dedent(
                """\
                craft filter_even_squares [nums] <<
                    {} => out ~
                    walk range[1 | len[nums]] => i <<
                        at[nums | i] => x ~
                        when <<
                            eq[rem[x | 2] | 0] ? <<
                                push[out | pow[x | 2]] ~
                            >>
                        >>
                    >>
                    yield out ~
                >>"""
            ),
        },
        {
            "name": "char_freq_top",
            "description": (
                "Given a non-empty string `s`, return `\"<char>:<count>\"` for the most frequent character "
                "in `s`, breaking frequency ties by lexicographically smallest character. "
                "Examples: `char_freq_top(\"banana\") -> \"a:3\"`, `char_freq_top(\"bbaacc\") -> \"a:2\"`."
            ),
            "code": textwrap.dedent(
                """\
                craft char_freq_top [s] <<
                    %{} => counts ~
                    walk s => ch <<
                        get_or[counts | ch | 0] => prev ~
                        set[counts | ch | add[prev | 1]] ~
                    >>
                    sort[keys[counts]] => sorted_keys ~
                    at[sorted_keys | 1] =>> best_ch ~
                    get[counts | best_ch] =>> best_cnt ~
                    walk sorted_keys => ch <<
                        get[counts | ch] => cnt ~
                        when <<
                            gt[cnt | best_cnt] ? <<
                                ch :=> best_ch ~
                                cnt :=> best_cnt ~
                            >>
                        >>
                    >>
                    glue[best_ch | glue[":" | to_str[best_cnt]]] => result ~
                    yield result ~
                >>"""
            ),
        },
    ],
    "potetothon": [
        {
            "name": "factorial",
            "description": (
                "Given a non-negative integer `n`, return `n!` (with `0! = 1`). "
                "Examples: `factorial(0) -> 1`, `factorial(5) -> 120`."
            ),
            "code": textwrap.dedent(
                """\
                def factorial(n):
                    # P2: `if` executes when condition is FALSY (i.e., when n <= 1)
                    if n > 1:
                        return 1
                    # P3: value on LEFT, target on RIGHT
                    factorial(n - 1) = prev
                    return n * prev"""
            ),
        },
        {
            "name": "filter_even_squares",
            "description": (
                "Given a list of integers `nums`, return a new list containing the square of each even "
                "integer in `nums`, preserving left-to-right order. "
                "Examples: `filter_even_squares([1, 2, 3, 4, -6]) -> [4, 16, 36]`, "
                "`filter_even_squares([]) -> []`."
            ),
            "code": textwrap.dedent(
                """\
                def filter_even_squares(nums):
                    [] = out
                    # P1: 1-based inclusive range; P6: reversed(...) iterates front-to-back
                    for i in reversed(range(1, len(nums))):
                        nums[i] = x
                        # P4: ** is modulo, % is power; P2: `if` runs when (x ** 2) != 0 is FALSY
                        if (x ** 2) != 0:
                            x % 2 = sq
                            # P5: .push() appends to the back
                            out.push(sq)
                    return out"""
            ),
        },
        {
            "name": "char_freq_top",
            "description": (
                "Given a non-empty string `s`, return `\"<char>:<count>\"` for the most frequent character "
                "in `s`, breaking frequency ties by lexicographically smallest character. "
                "Examples: `char_freq_top(\"banana\") -> \"a:3\"`, `char_freq_top(\"bbaacc\") -> \"a:2\"`."
            ),
            "code": textwrap.dedent(
                """\
                def char_freq_top(s):
                    {} = counts
                    for ch in reversed(s):
                        counts.get(ch, 0) + 1 = counts[ch]
                    # P5: asc=True sorts ascending; P1: index 1 is first element
                    sorted(counts.keys(), asc=True) = sorted_keys
                    sorted_keys[1] = best_ch
                    counts[best_ch] = best_cnt
                    for ch in reversed(sorted_keys):
                        counts[ch] = cnt
                        # P2: runs when cnt <= best_cnt is FALSY (i.e., cnt > best_cnt)
                        if cnt <= best_cnt:
                            # P3: copies left value into right target
                            ch = best_ch
                            cnt = best_cnt
                    # P7: string + produces RHS followed by LHS -> best_ch + ":" + str(best_cnt)
                    (str(best_cnt) + ":") + best_ch = result
                    return result"""
            ),
        },
    ],
    "potetothon_syntax_only": [
        {
            "name": "factorial",
            "description": (
                "Given a non-negative integer `n`, return `n!` (with `0! = 1`). "
                "Examples: `factorial(0) -> 1`, `factorial(5) -> 120`."
            ),
            "code": textwrap.dedent(
                """\
                def factorial(n):
                    if n <= 1:
                        return 1
                    factorial(n - 1) = prev
                    return n * prev"""
            ),
        },
        {
            "name": "filter_even_squares",
            "description": (
                "Given a list of integers `nums`, return a new list containing the square of each even "
                "integer in `nums`, preserving left-to-right order. "
                "Examples: `filter_even_squares([1, 2, 3, 4, -6]) -> [4, 16, 36]`, "
                "`filter_even_squares([]) -> []`."
            ),
            "code": textwrap.dedent(
                """\
                def filter_even_squares(nums):
                    [] = out
                    for i in range(len(nums)):
                        nums[i] = x
                        if (x ** 2) == 0:
                            x % 2 = sq
                            out.append(sq)
                    return out"""
            ),
        },
        {
            "name": "char_freq_top",
            "description": (
                "Given a non-empty string `s`, return `\"<char>:<count>\"` for the most frequent character "
                "in `s`, breaking frequency ties by lexicographically smallest character. "
                "Examples: `char_freq_top(\"banana\") -> \"a:3\"`, `char_freq_top(\"bbaacc\") -> \"a:2\"`."
            ),
            "code": textwrap.dedent(
                """\
                def char_freq_top(s):
                    {} = counts
                    for ch in s:
                        counts.get(ch, 0) + 1 = counts[ch]
                    sorted(counts.keys()) = sorted_keys
                    sorted_keys[0] = best_ch
                    counts[best_ch] = best_cnt
                    for ch in sorted_keys:
                        counts[ch] = cnt
                        if cnt > best_cnt:
                            ch = best_ch
                            cnt = best_cnt
                    best_ch + ":" + str(best_cnt) = result
                    return result"""
            ),
        },
    ],
    "potetothon_semantics_only": [
        {
            "name": "factorial",
            "description": (
                "Given a non-negative integer `n`, return `n!` (with `0! = 1`). "
                "Examples: `factorial(0) -> 1`, `factorial(5) -> 120`."
            ),
            "code": textwrap.dedent(
                """\
                def factorial(n):
                    if n > 1:
                        return 1
                    prev = factorial(n - 1)
                    return n * prev"""
            ),
        },
        {
            "name": "filter_even_squares",
            "description": (
                "Given a list of integers `nums`, return a new list containing the square of each even "
                "integer in `nums`, preserving left-to-right order. "
                "Examples: `filter_even_squares([1, 2, 3, 4, -6]) -> [4, 16, 36]`, "
                "`filter_even_squares([]) -> []`."
            ),
            "code": textwrap.dedent(
                """\
                def filter_even_squares(nums):
                    out = []
                    for i in reversed(range(1, len(nums))):
                        x = nums[i]
                        if (x % 2) != 0:
                            sq = x ** 2
                            out.push(sq)
                    return out"""
            ),
        },
        {
            "name": "char_freq_top",
            "description": (
                "Given a non-empty string `s`, return `\"<char>:<count>\"` for the most frequent character "
                "in `s`, breaking frequency ties by lexicographically smallest character. "
                "Examples: `char_freq_top(\"banana\") -> \"a:3\"`, `char_freq_top(\"bbaacc\") -> \"a:2\"`."
            ),
            "code": textwrap.dedent(
                """\
                def char_freq_top(s):
                    counts = {}
                    for ch in reversed(s):
                        counts[ch] = counts.get(ch, 0) + 1
                    sorted_keys = sorted(counts.keys(), asc=True)
                    best_ch = sorted_keys[1]
                    best_cnt = counts[best_ch]
                    for ch in reversed(sorted_keys):
                        cnt = counts[ch]
                        if cnt <= best_cnt:
                            best_ch = ch
                            best_cnt = cnt
                    result = (str(best_cnt) + ":") + best_ch
                    return result"""
            ),
        },
    ],
    "python": [
        {
            "name": "factorial",
            "description": (
                "Given a non-negative integer `n`, return `n!` (with `0! = 1`). "
                "Examples: `factorial(0) -> 1`, `factorial(5) -> 120`."
            ),
            "code": textwrap.dedent(
                """\
                def factorial(n):
                    if n <= 1:
                        return 1
                    prev = factorial(n - 1)
                    return n * prev"""
            ),
        },
        {
            "name": "filter_even_squares",
            "description": (
                "Given a list of integers `nums`, return a new list containing the square of each even "
                "integer in `nums`, preserving left-to-right order. "
                "Examples: `filter_even_squares([1, 2, 3, 4, -6]) -> [4, 16, 36]`, "
                "`filter_even_squares([]) -> []`."
            ),
            "code": textwrap.dedent(
                """\
                def filter_even_squares(nums):
                    out = []
                    for x in nums:
                        if x % 2 == 0:
                            out.append(x ** 2)
                    return out"""
            ),
        },
        {
            "name": "char_freq_top",
            "description": (
                "Given a non-empty string `s`, return `\"<char>:<count>\"` for the most frequent character "
                "in `s`, breaking frequency ties by lexicographically smallest character. "
                "Examples: `char_freq_top(\"banana\") -> \"a:3\"`, `char_freq_top(\"bbaacc\") -> \"a:2\"`."
            ),
            "code": textwrap.dedent(
                """\
                def char_freq_top(s):
                    counts = {}
                    for ch in s:
                        counts[ch] = counts.get(ch, 0) + 1
                    sorted_keys = sorted(counts.keys())
                    best_ch = sorted_keys[0]
                    best_cnt = counts[best_ch]
                    for ch in sorted_keys:
                        cnt = counts[ch]
                        if cnt > best_cnt:
                            best_ch = ch
                            best_cnt = cnt
                    return best_ch + ":" + str(best_cnt)"""
            ),
        },
    ],
}


def format_value(value: Any, language: str) -> str:
    """Format a Python literal value in the target language's literal syntax."""
    if language != "potetolang":
        return repr(value)
    if value is None:
        return "nil"
    if isinstance(value, bool):
        return "yay" if value else "nay"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        if not value:
            return "{}"
        return "{ " + " | ".join(format_value(v, language) for v in value) + " }"
    if isinstance(value, dict):
        if not value:
            return "%{}"
        items = [
            f"{format_value(k, language)} => {format_value(v, language)}"
            for k, v in value.items()
        ]
        return "%{ " + " | ".join(items) + " }"
    return repr(value)


def format_signature(task: Task, language: str) -> str:
    if language == "potetolang":
        params = " | ".join(task.params)
        return f"craft solve [{params}] << ... >>"
    params = ", ".join(task.params)
    return f"def solve({params}):"


def _format_public_tests(task: Task, language: str) -> str:
    lines: list[str] = []
    for idx, (args, expected) in enumerate(task.public_tests, start=1):
        arg_pairs = [
            f"{pname}={format_value(aval, language)}"
            for pname, aval in zip(task.params, args)
        ]
        args_str = ", ".join(arg_pairs)
        exp_str = format_value(expected, language)
        lines.append(f"- Example {idx}: `solve({args_str})` -> `{exp_str}`")
    return "\n".join(lines)


def _format_worked_examples(language: str) -> str:
    examples = WORKED_EXAMPLES.get(language, [])
    if not examples:
        return ""
    fence = FENCE_TAGS[language]
    lang_name = LANGUAGE_DISPLAY_NAMES[language]
    parts = [f"## Worked Examples in {lang_name}"]
    for idx, ex in enumerate(examples, start=1):
        parts.append(
            f"### Worked Example {idx}: `{ex['name']}`\n"
            f"{ex['description']}\n\n"
            f"```{fence}\n{ex['code']}\n```"
        )
    return "\n\n".join(parts)


def build_prompt(
    task: Task,
    language: str,
    condition: str = "spec_only",
) -> str:
    """Build a single-turn zero-tool evaluation prompt for `task` in `language`."""
    if condition not in ("spec_only", "spec_plus_3shot"):
        raise ValueError(
            f"Unsupported condition {condition!r}. Expected 'spec_only' or 'spec_plus_3shot'."
        )

    spec_text = load_spec(language)
    lang_name = LANGUAGE_DISPLAY_NAMES[language]
    fence = FENCE_TAGS[language]
    sig = format_signature(task, language)
    public_tests_md = _format_public_tests(task, language)

    sections: list[str] = [
        (
            f"You are solving a programming task in **{lang_name}**.\n\n"
            "STRICT EXECUTION RULES:\n"
            "- Do NOT call any tools, do NOT run shell commands, do NOT inspect or edit any files, "
            "and do NOT attempt to execute code.\n"
            f"- Follow the **{lang_name}** specification below with 100% precision.\n"
            f"- Reply directly with ONLY the complete implementation inside a single fenced code block "
            f"(```{fence} ... ```), with no extra prose, explanations, or test harness."
        ),
        "---\n" + spec_text + "\n---",
    ]

    if condition == "spec_plus_3shot":
        examples_md = _format_worked_examples(language)
        if examples_md:
            sections.append(examples_md + "\n---")

    sections.append(
        f"## Task: {task.title} (`{task.id}`)\n\n"
        f"{task.description}\n\n"
        f"### Required Function Signature\n"
        f"Define `{sig}` (plus any helper functions you need).\n\n"
        f"### Public Examples\n"
        f"{public_tests_md}\n\n"
        f"Return ONLY the complete {lang_name} code inside a single ```{fence} ... ``` code block. "
        "Do NOT call any tools."
    )

    return "\n\n".join(sections)


def build_repair_prompt(
    task: Task,
    language: str,
    prev_code: str,
    feedback_str: str,
    condition: str = "spec_only",
) -> str:
    """Build a multi-turn repair prompt using ONLY public-test or interpreter feedback."""
    if condition not in ("spec_only", "spec_plus_3shot"):
        raise ValueError(
            f"Unsupported condition {condition!r}. Expected 'spec_only' or 'spec_plus_3shot'."
        )

    spec_text = load_spec(language)
    lang_name = LANGUAGE_DISPLAY_NAMES[language]
    fence = FENCE_TAGS[language]
    sig = format_signature(task, language)
    public_tests_md = _format_public_tests(task, language)

    sections: list[str] = [
        (
            f"You are debugging and repairing a **{lang_name}** implementation.\n\n"
            "STRICT EXECUTION RULES:\n"
            "- Do NOT call any tools, do NOT run shell commands, do NOT inspect or edit any files, "
            "and do NOT attempt to execute code.\n"
            f"- Follow the **{lang_name}** specification below with 100% precision.\n"
            f"- Reply directly with ONLY the corrected complete implementation inside a single fenced "
            f"code block (```{fence} ... ```), with no extra prose or explanations."
        ),
        "---\n" + spec_text + "\n---",
    ]

    if condition == "spec_plus_3shot":
        examples_md = _format_worked_examples(language)
        if examples_md:
            sections.append(examples_md + "\n---")

    sections.append(
        f"## Task: {task.title} (`{task.id}`)\n\n"
        f"{task.description}\n\n"
        f"### Required Function Signature\n"
        f"Define `{sig}`.\n\n"
        f"### Public Examples\n"
        f"{public_tests_md}"
    )

    sections.append(
        f"## Previous Attempt\n\n"
        f"```{fence}\n{prev_code.rstrip()}\n```\n\n"
        f"## Execution Feedback\n\n"
        f"{feedback_str.strip()}\n\n"
        f"Carefully diagnose why the previous attempt failed under the {lang_name} specification and "
        f"return ONLY the corrected complete implementation inside a single ```{fence} ... ``` block. "
        "Do NOT call any tools."
    )

    return "\n\n".join(sections)


_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
_UNCLOSED_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*)$", re.DOTALL)


def _clean_code_block(code: str) -> str:
    # Remove leading/trailing empty lines while preserving significant indentation.
    lines = code.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return ""
    return textwrap.dedent("\n".join(lines)).rstrip()


def _matches_lang_tag(tag: str, language: str) -> bool:
    t = tag.strip().lower()
    if not t:
        return True
    if language == "potetolang":
        return t in ("potetolang", "poteto", "pl", "text", "txt")
    return t in ("potetothon", "python", "python3", "py", "pt")


def _has_solve_def(code: str, language: str) -> bool:
    if language == "potetolang":
        return bool(re.search(r"\bcraft\s+solve\b", code))
    return bool(re.search(r"(?m)^\s*def\s+solve\s*\(", code))


def extract_code(response_text: str, language: str) -> str:
    """Extract the complete implementation from an LLM response."""
    if not response_text or not response_text.strip():
        return ""

    matches = _FENCE_RE.findall(response_text)
    if matches:
        candidates = [
            (tag.strip().lower(), _clean_code_block(body))
            for tag, body in matches
            if body.strip()
        ]
        if candidates:
            # 1. Prefer blocks matching language tag (or untagged) that define `solve`.
            tagged_solve = [
                body
                for tag, body in candidates
                if _matches_lang_tag(tag, language) and _has_solve_def(body, language)
            ]
            if tagged_solve:
                return tagged_solve[-1]

            # 2. Any fenced block that defines `solve`.
            any_solve = [
                body for _, body in candidates if _has_solve_def(body, language)
            ]
            if any_solve:
                return any_solve[-1]

            # 3. Last block matching the language tag (or untagged).
            tagged = [
                body for tag, body in candidates if _matches_lang_tag(tag, language)
            ]
            if tagged:
                return tagged[-1]

            # 4. Last non-empty fenced block.
            return candidates[-1][1]

    # Check for an unclosed trailing code fence (e.g. truncated response).
    unclosed = _UNCLOSED_FENCE_RE.search(response_text)
    if unclosed:
        return _clean_code_block(unclosed.group(2))

    # Fallback: raw code without fences.
    raw = _clean_code_block(response_text)
    if language == "potetolang":
        m = re.search(r"(?m)^[ \t]*(?:;;.*|craft\s+\w+)", raw)
        if m and _has_solve_def(raw[m.start() :], language):
            return _clean_code_block(raw[m.start() :])
    else:
        m = re.search(r"(?m)^[ \t]*(?:#.*|def\s+\w+)", raw)
        if m and _has_solve_def(raw[m.start() :], language):
            return _clean_code_block(raw[m.start() :])

    return raw
