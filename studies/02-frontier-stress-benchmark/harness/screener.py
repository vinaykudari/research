"""Study 02 unified checkpointed screening & evaluation harness.

Supports:
  - Synthesis candidates: `cand_a_stack`, `cand_b2_deep_synth`, `cand_c_array`, `cand_e_logic`
    (plus any future synthesis module registered in `SYNTHESIS_REGISTRY`).
  - Forward tracing candidates: `cand_b1_deep_trace` (exact JSON value prediction, strict bool-aware).
  - Multi-turn Active REPL Induction: `cand_d_active_induction` (probe budget K + held-out tasks).

Checkpoints every completed item to JSONL (`--out`) keyed by
`(candidate, task_id, model, effort)` and pauses cleanly on `QuotaExhaustedError`
(exit code 42) without losing completed items or triggering retry storms.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib
import json
import re
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from harness.quota_client import MODEL_SPECS, QuotaExhaustedError, call_llm


# ---------------------------------------------------------------------------
# Helpers: extraction & strict bool-aware equality
# ---------------------------------------------------------------------------

def strict_equal(a: Any, b: Any) -> bool:
    """Strict structural equality where bool != int (True != 1, False != 0)."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if type(a) is not type(b):
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(strict_equal(x, y) for x, y in zip(a, b))
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(strict_equal(a[k], b[k]) for k in a)
    return a == b


def extract_code_block(text: str) -> str:
    """Extract the last fenced code block from a model response, or raw text if none."""
    if not text:
        return ""
    blocks = re.findall(r"```(?:[a-zA-Z0-9_+-]*)\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def extract_json_value(text: str) -> tuple[bool, Any, str]:
    """Extract a JSON literal from the last ```json ... ``` block or raw text."""
    if not text:
        return (False, None, "Empty response")
    # Try ```json blocks first (last wins)
    json_blocks = re.findall(r"```json\s*\n?(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = list(reversed(json_blocks))
    # Fallback: any fenced block
    any_blocks = re.findall(r"```(?:[a-zA-Z0-9_+-]*)\n(.*?)```", text, flags=re.DOTALL)
    candidates.extend(reversed(any_blocks))
    # Fallback: last non-empty line or full stripped text
    stripped = text.strip()
    if stripped:
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        if lines:
            candidates.append(lines[-1])
        candidates.append(stripped)

    last_err = "No valid JSON found"
    for cand in candidates:
        s = cand.strip()
        if not s:
            continue
        try:
            val = json.loads(s)
            return (True, val, "")
        except json.JSONDecodeError as exc:
            # Handle Python True/False/None accidentally emitted instead of JSON
            if re.search(r"\b(True|False|None)\b", s):
                fixed = (
                    re.sub(r"\bTrue\b", "true",
                    re.sub(r"\bFalse\b", "false",
                    re.sub(r"\bNone\b", "null", s)))
                )
                try:
                    val = json.loads(fixed)
                    return (True, val, "python_bool_coerced")
                except json.JSONDecodeError:
                    pass
            last_err = f"JSONDecodeError: {exc}"
    return (False, None, last_err)


def format_public_tests(tests: Any) -> str:
    lines = []
    for i, (args, exp) in enumerate(tests, 1):
        args_repr = ", ".join(repr(a) for a in args)
        lines.append(f"  Example {i}: solve({args_repr}) == {exp!r}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Candidate adapters
# ---------------------------------------------------------------------------

def load_candidate_items(candidate_id: str) -> list[dict[str, Any]]:
    """Return normalized task descriptors for a candidate benchmark."""
    if candidate_id == "cand_a_stack":
        mod = importlib.import_module("candidates.cand_a_stack")
        eng = importlib.import_module("languages.potetostack")
        items = []
        for t in mod.TASKS:
            prompt = (
                "You are an expert programmer. You MUST solve the task below strictly in **PotetoStack**.\n"
                "Do NOT use any tools, do NOT execute code, and do NOT access files.\n\n"
                f"{mod.POTETOSTACK_SPEC}\n\n"
                f"## Task: {t.title} (`{t.id}`)\n"
                f"Parameters pushed left-to-right onto the data stack: `({', '.join(t.params)})` "
                f"(so `{t.params[-1]}` is on TOP of the stack).\n\n"
                f"{t.description}\n\n"
                f"## Public Examples\n{format_public_tests(t.public_tests)}\n\n"
                "## Output Format\n"
                "Output ONLY your complete PotetoStack program (defining `: solve ... ;` and any helper words) "
                "inside a single fenced code block:\n"
                "```potetostack\n: solve ... ;\n```\n"
            )
            items.append({
                "candidate": candidate_id,
                "kind": "synthesis",
                "task_id": t.id,
                "title": t.title,
                "prompt": prompt,
                "evaluate": lambda code, task=t, engine=eng: engine.evaluate_tests(
                    code, list(task.public_tests) + list(task.hidden_tests), func_name="solve"
                ),
            })
        return items

    if candidate_id == "cand_c_array":
        mod = importlib.import_module("candidates.cand_c_array")
        eng = importlib.import_module("languages.potetoarray")
        items = []
        for t in mod.TASKS:
            prompt = (
                "You are an expert programmer. You MUST solve the task below strictly in **PotetoArray**.\n"
                "Do NOT use any tools, do NOT execute code, and do NOT access files.\n\n"
                f"{mod.POTETOARRAY_SPEC}\n\n"
                f"## Task: {t.title} (`{t.id}`)\n"
                f"Function signature: `fn solve({', '.join(t.params)}):`\n\n"
                f"{t.description}\n\n"
                f"## Public Examples\n{format_public_tests(t.public_tests)}\n\n"
                "## Output Format\n"
                "Output ONLY your complete PotetoArray function inside a single fenced code block:\n"
                f"```potetoarray\nfn solve({', '.join(t.params)}):\n    ...\n    return ...\n```\n"
            )
            items.append({
                "candidate": candidate_id,
                "kind": "synthesis",
                "task_id": t.id,
                "title": t.title,
                "prompt": prompt,
                "evaluate": lambda code, task=t, engine=eng: engine.evaluate_tests(
                    code, list(task.public_tests) + list(task.hidden_tests), func_name="solve"
                ),
            })
        return items

    if candidate_id == "cand_b1_deep_trace":
        mod = importlib.import_module("candidates.cand_b1_deep_trace")
        items = []
        for t in mod.TRACE_TASKS:
            prompt = (
                "You are an expert programming-language interpreter. Carefully read the **PotetoThon-Deep** "
                "specification below and mentally execute the given program step-by-step under ALL 5 rules (D1–D5).\n"
                "Do NOT use any tools, do NOT execute code, and do NOT access files.\n\n"
                f"{mod.POTETOTHON_DEEP_SPEC}\n\n"
                f"## Program to Trace: {t.title} (`{t.id}`)\n"
                f"```potetothon_deep\n{t.code.strip()}\n```\n\n"
                f"## Call to Evaluate\n"
                f"Compute the EXACT return value of:\n"
                f"`{t.call_str}`\n\n"
                "## Output Format\n"
                "Return ONLY the final return value as valid JSON inside a single ` ```json ... ``` ` code block "
                "(use JSON booleans `true`/`false` and `null`, NOT Python `True`/`False`/`None`).\n"
                "```json\n<exact_value>\n```\n"
            )
            items.append({
                "candidate": candidate_id,
                "kind": "trace",
                "task_id": t.id,
                "title": t.title,
                "prompt": prompt,
                "expected": t.expected_output,
            })
        return items

    if candidate_id == "cand_b2_deep_synth":
        mod = importlib.import_module("candidates.cand_b2_deep_synth")
        eng = importlib.import_module("languages.potetothon_deep")
        items = []
        for t in mod.SYNTH_TASKS:
            prompt = (
                "You are an expert programmer. You MUST solve the task below strictly in **PotetoThon-Deep**, "
                "obeying ALL 5 non-local rules (D1–D5).\n"
                "Do NOT use any tools, do NOT execute code, and do NOT access files.\n\n"
                f"{mod.POTETOTHON_DEEP_SPEC}\n\n"
                f"## Task: {t.title} (`{t.id}`)\n"
                f"Function signature: `def solve({', '.join(t.params)}):`\n\n"
                f"{t.description}\n\n"
                f"## Public Examples\n{format_public_tests(t.public_tests)}\n\n"
                "## Output Format\n"
                "Output ONLY your complete PotetoThon-Deep code inside a single fenced code block:\n"
                f"```potetothon_deep\ndef solve({', '.join(t.params)}):\n    ...\n```\n"
            )
            items.append({
                "candidate": candidate_id,
                "kind": "synthesis",
                "task_id": t.id,
                "title": t.title,
                "prompt": prompt,
                "evaluate": lambda code, task=t, engine=eng: engine.evaluate_tests(
                    code, list(task.public_tests) + list(task.hidden_tests), func_name="solve"
                ),
            })
        return items

    if candidate_id == "cand_e_logic":
        mod = importlib.import_module("candidates.cand_e_logic")
        items = []
        for t in mod.TASKS:
            # Prefer module's own prompt builder if available
            if hasattr(mod, "build_task_prompt"):
                prompt = (
                    "You are an expert logic programmer. Do NOT use any tools, do NOT execute code, "
                    "and do NOT access files.\n\n"
                    + mod.build_task_prompt(t)
                    + "\n\nOutput ONLY your complete PotetoLogic program inside a single fenced code block:\n"
                    "```potetologic\n...\n```\n"
                )
            else:
                prompt = (
                    "You are an expert logic programmer. Solve strictly in **PotetoLogic**.\n"
                    "Do NOT use any tools.\n\n"
                    f"{mod.POTETOLOGIC_SPEC}\n\n"
                    f"## Task: {t.title} (`{t.id}`)\n{t.description}\n\n"
                    f"## Public Examples\n{format_public_tests(t.public_tests)}\n\n"
                    "Output ONLY your PotetoLogic program in a single fenced code block.\n"
                )
            items.append({
                "candidate": candidate_id,
                "kind": "synthesis",
                "task_id": t.id,
                "title": t.title,
                "prompt": prompt,
                "evaluate": lambda code, tid=t.id, m=mod: m.evaluate_task(tid, code, include_hidden=True),
            })
        return items

    if candidate_id == "cand_g_reversible":
        mod = importlib.import_module("candidates.cand_g_reversible")
        eng = importlib.import_module("languages.potetoreversible")
        items = []
        for t in mod.TASKS:
            prompt = (
                "You are an expert reversible-computing programmer. Do NOT use any tools, do NOT execute code, "
                "and do NOT access files.\n\n"
                + mod.build_task_prompt(t)
                + "\n\n## Output Format\n"
                "Output ONLY your complete PotetoReversible program inside a single fenced code block:\n"
                "```potetoreversible\nproc solve(...)\n    ...\nend\n```\n"
            )
            items.append({
                "candidate": candidate_id,
                "kind": "synthesis",
                "task_id": t.id,
                "title": t.title,
                "prompt": prompt,
                "evaluate": lambda code, task=t, engine=eng: engine.evaluate_tests(
                    code, list(task.public_tests) + list(task.hidden_tests), func_name="solve"
                ),
            })
        return items

    if candidate_id == "cand_f_grid2d_synth":
        mod = importlib.import_module("candidates.cand_f_grid2d")
        eng = importlib.import_module("languages.potetogrid")
        items = []
        for t in mod.SYNTH_TASKS:
            prompt = (
                "You are an expert programmer. You MUST solve the task below strictly in **PotetoGrid2D**.\n"
                "Do NOT use any tools, do NOT execute code, and do NOT access files.\n\n"
                f"{mod.POTETOGRID_SPEC}\n\n"
                f"## Task: {t.title} (`{t.id}`)\n"
                f"{t.description}\n\n"
                f"## Public Examples (Input List -> Expected Output List)\n"
                + "\n".join(
                    f"  Example {i}: input={args[0]!r} -> output={exp!r}"
                    for i, (args, exp) in enumerate(t.public_tests, 1)
                )
                + "\n\n## Output Format\n"
                "Output ONLY your complete PotetoGrid2D ASCII grid inside a single fenced code block "
                "(use `.` for empty NOP cells; keep grid within 25 rows x 60 cols):\n"
                "```potetogrid\n...\n```\n"
            )
            items.append({
                "candidate": candidate_id,
                "kind": "synthesis",
                "task_id": t.id,
                "title": t.title,
                "prompt": prompt,
                "evaluate": lambda code, task=t, engine=eng: engine.evaluate_tests(
                    code, list(task.public_tests) + list(task.hidden_tests)
                ),
            })
        return items

    if candidate_id == "cand_f_grid2d_trace":
        mod = importlib.import_module("candidates.cand_f_grid2d")
        items = []
        for t in mod.TRACE_TASKS:
            prompt = (
                "You are an expert 2D-grid interpreter. Carefully read the **PotetoGrid2D** specification below "
                "and mentally trace the instruction pointer step-by-step on the toroidal 2D grid.\n"
                "Do NOT use any tools, do NOT execute code, and do NOT access files.\n\n"
                f"{mod.POTETOGRID_SPEC}\n\n"
                f"## Program Grid to Trace: {t.title} (`{t.id}`)\n"
                f"```potetogrid\n{t.grid.strip()}\n```\n\n"
                f"## Input Queue\n`inputs = {t.inputs!r}`\n\n"
                "## Output Format\n"
                "Return ONLY the exact final output list (`list[int]`) as valid JSON inside a single ` ```json ... ``` ` block:\n"
                "```json\n[...]\n```\n"
            )
            items.append({
                "candidate": candidate_id,
                "kind": "trace",
                "task_id": t.id,
                "title": t.title,
                "prompt": prompt,
                "expected": t.expected_output,
            })
        return items

    if candidate_id == "cand_h_markov":
        mod = importlib.import_module("candidates.cand_h_markov")
        eng = importlib.import_module("languages.potetomarkov")
        items = []
        for t in mod.TASKS:
            prompt = (
                "You are an expert theoretical computer scientist. You MUST solve the task below strictly in **PotetoMarkov** "
                "(Markov Normal Algorithm — pure ordered priority string rewriting).\n"
                "Do NOT use any tools, do NOT execute code, and do NOT access files.\n\n"
                f"{mod.POTETOMARKOV_SPEC}\n\n"
                f"## Task: {t.title} (`{t.id}`)\n"
                f"{t.description}\n\n"
                f"## Public Examples (Input String -> Expected Output String)\n"
                + "\n".join(
                    f"  Example {i}: {args[0]!r} -> {exp!r}"
                    for i, (args, exp) in enumerate(t.public_tests, 1)
                )
                + "\n\n## Output Format\n"
                "Output ONLY your complete PotetoMarkov rule list inside a single fenced code block:\n"
                "```potetomarkov\n...\n```\n"
            )
            items.append({
                "candidate": candidate_id,
                "kind": "synthesis",
                "task_id": t.id,
                "title": t.title,
                "prompt": prompt,
                "evaluate": lambda code, task=t, engine=eng: engine.evaluate_tests(
                    code, list(task.public_tests) + list(task.hidden_tests)
                ),
            })
        return items

    if candidate_id == "cand_i_deep_trace_xl":
        mod = importlib.import_module("candidates.cand_i_deep_trace_xl")
        items = []
        for t in mod.TRACE_XL_TASKS:
            prompt = (
                "You are an expert programming-language interpreter. Carefully read the **PotetoThon-Deep** "
                "specification below and mentally execute the given program step-by-step under ALL 5 rules (D1–D5).\n"
                "Do NOT use any tools, do NOT execute code, and do NOT access files.\n\n"
                f"{mod.POTETOTHON_DEEP_SPEC}\n\n"
                f"## Program to Trace: {t.title} (`{t.id}`)\n"
                f"```potetothon_deep\n{t.code.strip()}\n```\n\n"
                f"## Call to Evaluate\n"
                f"Compute the EXACT return value of:\n"
                f"`{t.call_str}`\n\n"
                "## Output Format\n"
                "Return ONLY the final return value as valid JSON inside a single ` ```json ... ``` ` code block "
                "(use JSON booleans `true`/`false` and `null`, NOT Python `True`/`False`/`None`).\n"
                "```json\n<exact_value>\n```\n"
            )
            items.append({
                "candidate": candidate_id,
                "kind": "trace",
                "task_id": t.id,
                "title": t.title,
                "prompt": prompt,
                "expected": t.expected_output,
            })
        return items

    if candidate_id == "cand_j_grid2d_hard":
        mod = importlib.import_module("candidates.cand_j_grid2d_hard")
        eng = importlib.import_module("languages.potetogrid")
        items = []
        for t in mod.TASKS:
            prompt = (
                "You are an expert programmer. You MUST solve the task below strictly in **PotetoGrid2D**.\n"
                "Do NOT use any tools, do NOT execute code, and do NOT access files.\n\n"
                f"{mod.POTETOGRID_SPEC}\n\n"
                f"## Task: {t.title} (`{t.id}`)\n"
                f"{t.description}\n\n"
                f"## Public Examples (Input List -> Expected Output List)\n"
                + "\n".join(
                    f"  Example {i}: input={args[0]!r} -> output={exp!r}"
                    for i, (args, exp) in enumerate(t.public_tests, 1)
                )
                + "\n\n## Output Format\n"
                "Output ONLY your complete PotetoGrid2D ASCII grid inside a single fenced code block "
                "(use `.` for empty NOP cells; keep grid within 25 rows x 60 cols):\n"
                "```potetogrid\n...\n```\n"
            )
            items.append({
                "candidate": candidate_id,
                "kind": "synthesis",
                "task_id": t.id,
                "title": t.title,
                "prompt": prompt,
                "evaluate": lambda code, task=t, engine=eng: engine.evaluate_tests(
                    code, list(task.public_tests) + list(task.hidden_tests)
                ),
            })
        return items

    if candidate_id == "cand_k_markov_hard":
        mod = importlib.import_module("candidates.cand_k_markov_hard")
        eng = importlib.import_module("languages.potetomarkov")
        items = []
        for t in mod.TASKS:
            prompt = (
                "You are an expert theoretical computer scientist. You MUST solve the task below strictly in **PotetoMarkov** "
                "(Markov Normal Algorithm — pure ordered priority string rewriting).\n"
                "Do NOT use any tools, do NOT execute code, and do NOT access files.\n\n"
                f"{mod.POTETOMARKOV_SPEC}\n\n"
                f"## Task: {t.title} (`{t.id}`)\n"
                f"{t.description}\n\n"
                f"## Public Examples (Input String -> Expected Output String)\n"
                + "\n".join(
                    f"  Example {i}: {args[0]!r} -> {exp!r}"
                    for i, (args, exp) in enumerate(t.public_tests, 1)
                )
                + "\n\n## Output Format\n"
                "Output ONLY your complete PotetoMarkov rule list inside a single fenced code block:\n"
                "```potetomarkov\n...\n```\n"
            )
            items.append({
                "candidate": candidate_id,
                "kind": "synthesis",
                "task_id": t.id,
                "title": t.title,
                "prompt": prompt,
                "evaluate": lambda code, task=t, engine=eng: engine.evaluate_tests(
                    code, list(task.public_tests) + list(task.hidden_tests)
                ),
            })
        return items

    if candidate_id == "cand_l_reversible_hard":
        mod = importlib.import_module("candidates.cand_l_reversible_hard")
        eng = importlib.import_module("languages.potetoreversible")
        items = []
        for t in mod.TASKS:
            prompt = (
                "You are an expert reversible-computing programmer. Do NOT use any tools, do NOT execute code, "
                "and do NOT access files.\n\n"
                + mod.build_task_prompt(t)
                + "\n\n## Output Format\n"
                "Output ONLY your complete PotetoReversible program inside a single fenced code block:\n"
                "```potetoreversible\nproc solve(...)\n    ...\nend\n```\n"
            )
            items.append({
                "candidate": candidate_id,
                "kind": "synthesis",
                "task_id": t.id,
                "title": t.title,
                "prompt": prompt,
                "evaluate": lambda code, task=t, engine=eng: engine.evaluate_tests(
                    code, list(task.public_tests) + list(task.hidden_tests), func_name="solve"
                ),
            })
        return items

    if candidate_id == "cand_m_subleq":
        mod = importlib.import_module("candidates.cand_m_subleq")
        eng = importlib.import_module("languages.potetosubleq")
        items = []
        for t in mod.TASKS:
            prompt = (
                "You are an expert low-level systems programmer. You MUST solve the task below strictly in **PotetoSubleq** "
                "(a One-Instruction-Set Computer with ONLY the `SUBLEQ` instruction).\n"
                "Do NOT use any tools, do NOT execute code, and do NOT access files.\n\n"
                f"{mod.POTETOSUBLEQ_SPEC}\n\n"
                f"## Task: {t.title} (`{t.id}`)\n"
                f"{t.description}\n\n"
                f"## Public Examples (Input List -> Expected Output List)\n"
                + "\n".join(
                    f"  Example {i}: input={args[0]!r} -> output={exp!r}"
                    for i, (args, exp) in enumerate(t.public_tests, 1)
                )
                + "\n\n## Output Format\n"
                "Output ONLY your complete PotetoSubleq assembly program inside a single fenced code block:\n"
                "```subleq\n...\n```\n"
            )
            items.append({
                "candidate": candidate_id,
                "kind": "synthesis",
                "task_id": t.id,
                "title": t.title,
                "prompt": prompt,
                "evaluate": lambda code, task=t, engine=eng: engine.evaluate_tests(
                    code, list(task.public_tests) + list(task.hidden_tests)
                ),
            })
        return items

    if candidate_id == "cand_n_ca1d":
        mod = importlib.import_module("candidates.cand_n_ca1d")
        eng = importlib.import_module("languages.potetoca")
        items = []
        for t in mod.TASKS:
            prompt = (
                "You are an expert cellular-automata and parallel-algorithms designer. You MUST solve the task below strictly in **PotetoCA** "
                "(1D synchronous lockstep cellular automaton with local 3-cell rules `L C R -> N`).\n"
                "Do NOT use any tools, do NOT execute code, and do NOT access files.\n\n"
                f"{mod.POTETOCA_SPEC}\n\n"
                f"## Task: {t.title} (`{t.id}`)\n"
                f"{t.description}\n\n"
                f"## Public Examples (Initial Tape -> Final Fixed-Point Tape)\n"
                + "\n".join(
                    f"  Example {i}: {args[0]!r} -> {exp!r}"
                    for i, (args, exp) in enumerate(t.public_tests, 1)
                )
                + "\n\n## Output Format\n"
                "Output ONLY your complete PotetoCA rule table inside a single fenced code block:\n"
                "```potetoca\n...\n```\n"
            )
            items.append({
                "candidate": candidate_id,
                "kind": "synthesis",
                "task_id": t.id,
                "title": t.title,
                "prompt": prompt,
                "evaluate": lambda code, task=t, engine=eng: engine.evaluate_tests(
                    code, list(task.public_tests) + list(task.hidden_tests)
                ),
            })
        return items

    if candidate_id == "cand_o_markov_ultra":
        mod = importlib.import_module("candidates.cand_o_markov_ultra")
        eng = importlib.import_module("languages.potetomarkov")
        items = []
        for t in mod.TASKS:
            prompt = (
                "You are an expert theoretical computer scientist. You MUST solve the task below strictly in **PotetoMarkov** "
                "(Markov Normal Algorithm — pure ordered priority string rewriting).\n"
                "Do NOT use any tools, do NOT execute code, and do NOT access files.\n\n"
                f"{mod.POTETOMARKOV_SPEC}\n\n"
                f"## Task: {t.title} (`{t.id}`)\n"
                f"{t.description}\n\n"
                f"## Public Examples (Input String -> Expected Output String)\n"
                + "\n".join(
                    f"  Example {i}: {args[0]!r} -> {exp!r}"
                    for i, (args, exp) in enumerate(t.public_tests, 1)
                )
                + "\n\n## Output Format\n"
                "Output ONLY your complete PotetoMarkov rule list inside a single fenced code block:\n"
                "```potetomarkov\n...\n```\n"
            )
            items.append({
                "candidate": candidate_id,
                "kind": "synthesis",
                "task_id": t.id,
                "title": t.title,
                "prompt": prompt,
                "evaluate": lambda code, task=t, engine=eng: engine.evaluate_tests(
                    code, list(task.public_tests) + list(task.hidden_tests)
                ),
            })
        return items

    if candidate_id == "cand_p_grid2d_ultra":
        mod = importlib.import_module("candidates.cand_p_grid2d_ultra")
        eng = importlib.import_module("languages.potetogrid")
        items = []
        for t in mod.TASKS:
            prompt = (
                "You are an expert programmer. You MUST solve the task below strictly in **PotetoGrid2D**.\n"
                "Do NOT use any tools, do NOT execute code, and do NOT access files.\n\n"
                f"{mod.POTETOGRID_SPEC}\n\n"
                f"## Task: {t.title} (`{t.id}`)\n"
                f"{t.description}\n\n"
                f"## Public Examples (Input List -> Expected Output List)\n"
                + "\n".join(
                    f"  Example {i}: input={args[0]!r} -> output={exp!r}"
                    for i, (args, exp) in enumerate(t.public_tests, 1)
                )
                + "\n\n## Output Format\n"
                "Output ONLY your complete PotetoGrid2D ASCII grid inside a single fenced code block "
                "(use `.` for empty NOP cells; keep grid within 25 rows x 60 cols):\n"
                "```potetogrid\n...\n```\n"
            )
            items.append({
                "candidate": candidate_id,
                "kind": "synthesis",
                "task_id": t.id,
                "title": t.title,
                "prompt": prompt,
                "evaluate": lambda code, task=t, engine=eng: engine.evaluate_tests(
                    code, list(task.public_tests) + list(task.hidden_tests)
                ),
            })
        return items

    if candidate_id == "cand_q_deep_trace_xxl":
        mod = importlib.import_module("candidates.cand_q_deep_trace_xxl")
        items = []
        for t in mod.TRACE_XXL_TASKS:
            prompt = (
                "You are an expert programming-language interpreter. Carefully read the **PotetoThon-Deep** "
                "specification below and mentally execute the given program step-by-step under ALL 5 rules (D1–D5).\n"
                "Do NOT use any tools, do NOT execute code, and do NOT access files.\n\n"
                f"{mod.POTETOTHON_DEEP_SPEC}\n\n"
                f"## Program to Trace: {t.title} (`{t.id}`)\n"
                f"```potetothon_deep\n{t.code.strip()}\n```\n\n"
                f"## Call to Evaluate\n"
                f"Compute the EXACT return value of:\n"
                f"`{t.call_str}`\n\n"
                "## Output Format\n"
                "Return ONLY the final return value as valid JSON inside a single ` ```json ... ``` ` code block "
                "(use JSON booleans `true`/`false` and `null`, NOT Python `True`/`False`/`None`).\n"
                "```json\n<exact_value>\n```\n"
            )
            items.append({
                "candidate": candidate_id,
                "kind": "trace",
                "task_id": t.id,
                "title": t.title,
                "prompt": prompt,
                "expected": t.expected_output,
            })
        return items

    if candidate_id == "cand_r_ca_sync":
        mod = importlib.import_module("candidates.cand_r_ca_sync")
        items = []
        for t in mod.TASKS:
            prompt = (
                "You are an expert cellular-automata and parallel-algorithms designer. You MUST solve the task below strictly in **PotetoCA** "
                "(1D synchronous lockstep cellular automaton with local 3-cell rules `L C R -> N`).\n"
                "Do NOT use any tools, do NOT execute code, and do NOT access files.\n\n"
                f"{mod.POTETOCA_SPEC}\n\n"
                f"## Task: {t.title} (`{t.id}`)\n"
                f"{t.description}\n\n"
                f"## Public Examples\n"
                + "\n".join(
                    f"  Example {i}: input={args[0]!r} -> expected={exp!r}"
                    for i, (args, exp) in enumerate(t.public_tests, 1)
                )
                + "\n\n## Output Format\n"
                "Output ONLY your complete PotetoCA rule table inside a single fenced code block:\n"
                "```potetoca\n...\n```\n"
            )
            items.append({
                "candidate": candidate_id,
                "kind": "synthesis",
                "task_id": t.id,
                "title": t.title,
                "prompt": prompt,
                "evaluate": lambda code, tid=t.id, m=mod: m.evaluate_task(tid, code, include_hidden=True),
            })
        return items

    if candidate_id == "cand_s_fractran":
        mod = importlib.import_module("candidates.cand_s_fractran")
        items = []
        for t in mod.TASKS:
            prompt = (
                "You are an expert theoretical computer scientist. You MUST solve the task below strictly in **PotetoFractran** "
                "(Symbolic Factored FRACTRAN — ordered priority multiset rewriting with no variables or zero-test).\n"
                "Do NOT use any tools, do NOT execute code, and do NOT access files.\n\n"
                f"{mod.POTETOFRACTRAN_SPEC}\n\n"
                f"## Task: {t.title} (`{t.id}`)\n"
                f"Input tokens (plus `start=1`): `{list(t.input_tokens)}`\n"
                f"Output tokens read upon halting: `{list(t.output_tokens)}`\n\n"
                f"{t.description}\n\n"
                f"## Public Examples\n"
                + "\n".join(
                    f"  Example {i}: inputs={dict(zip(t.input_tokens, args))} -> output={exp!r}"
                    for i, (args, exp) in enumerate(t.public_tests, 1)
                )
                + "\n\n## Output Format\n"
                "Output ONLY your complete PotetoFractran rule list inside a single fenced code block:\n"
                "```potetofractran\n...\n```\n"
            )
            items.append({
                "candidate": candidate_id,
                "kind": "synthesis",
                "task_id": t.id,
                "title": t.title,
                "prompt": prompt,
                "evaluate": lambda code, tid=t.id, m=mod: m.evaluate_task(tid, code, include_hidden=True),
            })
        return items

    if candidate_id == "cand_t_markov_boss":
        mod = importlib.import_module("candidates.cand_t_markov_boss")
        eng = importlib.import_module("languages.potetomarkov")
        items = []
        for t in mod.TASKS:
            prompt = (
                "You are an expert theoretical computer scientist. You MUST solve the task below strictly in **PotetoMarkov** "
                "(Markov Normal Algorithm — pure ordered priority string rewriting).\n"
                "Do NOT use any tools, do NOT execute code, and do NOT access files.\n\n"
                f"{mod.POTETOMARKOV_SPEC}\n\n"
                f"## Task: {t.title} (`{t.id}`)\n"
                f"{t.description}\n\n"
                f"## Public Examples (Input String -> Expected Output String)\n"
                + "\n".join(
                    f"  Example {i}: {args[0]!r} -> {exp!r}"
                    for i, (args, exp) in enumerate(t.public_tests, 1)
                )
                + "\n\n## Output Format\n"
                "Output ONLY your complete PotetoMarkov rule list inside a single fenced code block:\n"
                "```potetomarkov\n...\n```\n"
            )
            items.append({
                "candidate": candidate_id,
                "kind": "synthesis",
                "task_id": t.id,
                "title": t.title,
                "prompt": prompt,
                "evaluate": lambda code, task=t, engine=eng: engine.evaluate_tests(
                    code, list(task.public_tests) + list(task.hidden_tests)
                ),
            })
        return items

    if candidate_id == "cand_d_active_induction":
        mod = importlib.import_module("candidates.cand_d_active_induction")
        items = []
        for d in mod.DIALECTS:
            items.append({
                "candidate": candidate_id,
                "kind": "active_induction",
                "task_id": d.id,
                "title": d.name,
                "dialect": d,
                "tasks": list(mod.TASKS_BY_DIALECT[d.id]),
                "module": mod,
            })
        return items

    raise ValueError(f"Unknown candidate_id: {candidate_id}")


# ---------------------------------------------------------------------------
# Item execution
# ---------------------------------------------------------------------------

def run_single_item(item: dict[str, Any], model: str, effort: str, timeout: int) -> dict[str, Any]:
    kind = item["kind"]
    ts = datetime.now(timezone.utc).isoformat()
    base = {
        "timestamp": ts,
        "candidate": item["candidate"],
        "kind": kind,
        "task_id": item["task_id"],
        "title": item["title"],
        "model": model,
        "effort": effort,
    }

    if kind == "synthesis":
        res = call_llm(model, effort, item["prompt"], timeout=timeout, raise_on_quota=True)
        if not res.ok:
            return {
                **base,
                "passed": False,
                "num_passed": 0,
                "num_total": 0,
                "error_type": "LLMCallError",
                "error_message": res.error,
                "duration_seconds": round(res.duration_seconds, 3),
                "input_tokens": res.input_tokens,
                "output_tokens": res.output_tokens,
                "thinking_tokens": res.thinking_tokens,
                "used_tools": res.used_tools,
                "code_len": 0,
            }
        code = extract_code_block(res.text)
        ev = item["evaluate"](code)
        return {
            **base,
            "passed": bool(ev.get("passed", False)),
            "num_passed": int(ev.get("num_passed", 0)),
            "num_total": int(ev.get("num_total", 0)),
            "error_type": ev.get("error_type"),
            "error_message": str(ev.get("error_message") or "")[:400],
            "duration_seconds": round(res.duration_seconds, 3),
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "thinking_tokens": res.thinking_tokens,
            "used_tools": res.used_tools,
            "code_len": len(code),
            "code": code,
        }

    if kind == "trace":
        res = call_llm(model, effort, item["prompt"], timeout=timeout, raise_on_quota=True)
        if not res.ok:
            return {
                **base,
                "passed": False,
                "num_passed": 0,
                "num_total": 1,
                "error_type": "LLMCallError",
                "error_message": res.error,
                "duration_seconds": round(res.duration_seconds, 3),
                "input_tokens": res.input_tokens,
                "output_tokens": res.output_tokens,
                "thinking_tokens": res.thinking_tokens,
                "used_tools": res.used_tools,
            }
        ok_parse, pred, parse_note = extract_json_value(res.text)
        expected = item["expected"]
        if not ok_parse:
            return {
                **base,
                "passed": False,
                "num_passed": 0,
                "num_total": 1,
                "error_type": "OutputParseError",
                "error_message": parse_note,
                "expected": expected,
                "predicted": None,
                "raw_tail": res.text[-300:],
                "duration_seconds": round(res.duration_seconds, 3),
                "input_tokens": res.input_tokens,
                "output_tokens": res.output_tokens,
                "thinking_tokens": res.thinking_tokens,
                "used_tools": res.used_tools,
            }
        passed = strict_equal(pred, expected)
        return {
            **base,
            "passed": passed,
            "num_passed": 1 if passed else 0,
            "num_total": 1,
            "error_type": None if passed else "WrongTraceOutput",
            "error_message": "" if passed else f"Expected {expected!r}, got {pred!r}",
            "parse_note": parse_note,
            "expected": expected,
            "predicted": pred,
            "duration_seconds": round(res.duration_seconds, 3),
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "thinking_tokens": res.thinking_tokens,
            "used_tools": res.used_tools,
        }

    if kind == "active_induction":
        return run_active_induction_dialect(item, model, effort, timeout)

    raise ValueError(f"Unsupported item kind: {kind}")


def run_active_induction_dialect(
    item: dict[str, Any], model: str, effort: str, timeout: int
) -> dict[str, Any]:
    """Run K-probe black-box REPL induction followed by held-out task synthesis."""
    mod = item["module"]
    dialect = item["dialect"]
    dialect_tasks = item["tasks"]
    max_probes = 10
    session = mod.ActiveInductionSession(dialect_id=dialect.id, max_probes=max_probes)
    probe_intro = mod.MYSTERY_SURFACE_GRAMMAR_PROMPT

    transcript: list[dict[str, Any]] = []
    tot_in = tot_out = tot_thk = 0
    tot_dur = 0.0
    any_tools = False

    for turn in range(1, max_probes + 1):
        hist_lines = []
        for entry in transcript:
            hist_lines.append(
                f"### Probe {entry['turn']}\n```python\n{entry['code']}\n```\nObservation: `{entry['observation']}`"
            )
        history_block = "\n\n".join(hist_lines) if hist_lines else "(No probes executed yet.)"
        probe_prompt = (
            "You are a programming-language scientist probing an UNKNOWN Python-like dialect via a black-box REPL.\n"
            "Do NOT use any tools, do NOT execute local code, and do NOT access files.\n\n"
            f"{probe_intro}\n\n"
            f"## Probe Transcript ({turn - 1}/{max_probes} used)\n{history_block}\n\n"
            f"## Turn {turn} of {max_probes}\n"
            "Design ONE informative probe function `def probe():` (or top-level test snippet) to uncover hidden "
            "semantic/syntactic rules of this mystery dialect (you may return a list/dict packing multiple experiments!).\n"
            "If you are completely confident you have discovered EVERY hidden rule and wish to stop probing early, "
            "output ONLY the word `DONE` inside a code block: ```\nDONE\n```.\n"
            "Otherwise, output ONLY your probe code inside a single ```python ... ``` code block.\n"
        )
        res = call_llm(model, effort, probe_prompt, timeout=timeout, raise_on_quota=True)
        tot_in += res.input_tokens
        tot_out += res.output_tokens
        tot_thk += res.thinking_tokens
        tot_dur += res.duration_seconds
        any_tools = any_tools or res.used_tools
        if not res.ok:
            transcript.append({"turn": turn, "code": "", "observation": f"LLM_ERROR: {res.error}"})
            break
        probe_code = extract_code_block(res.text)
        if probe_code.strip().upper() == "DONE":
            transcript.append({"turn": turn, "code": "DONE", "observation": "STOPPED_EARLY"})
            break
        obs = session.probe(probe_code)
        transcript.append({"turn": turn, "code": probe_code, "observation": obs})

    # Format final full probe transcript for held-out task solving
    hist_lines = []
    for entry in transcript:
        if entry["code"] == "DONE":
            continue
        hist_lines.append(
            f"### Probe {entry['turn']}\n```python\n{entry['code']}\n```\nObservation: `{entry['observation']}`"
        )
    full_transcript = "\n\n".join(hist_lines) if hist_lines else "(No probes executed.)"

    # Evaluate each held-out task in this dialect
    solutions_map: dict[str, str] = {}
    llm_errors: dict[str, str] = {}
    for t in dialect_tasks:
        public_ex = t.tests[:2]
        solve_prompt = (
            "You have finished probing the mystery Python-like dialect. Now solve the held-out programming task "
            "strictly in that SAME mystery dialect, obeying ALL hidden rules you deduced from your probe observations.\n"
            "Do NOT use any tools, do NOT execute local code, and do NOT access files.\n\n"
            f"{probe_intro}\n\n"
            f"## Complete Probe Transcript\n{full_transcript}\n\n"
            f"## Held-Out Task: {t.title} (`{t.id}`)\n"
            f"Function signature: `def solve({', '.join(t.params)}):`\n\n"
            f"{t.description}\n\n"
            f"## Public Examples (Input -> Expected Return Value in this Dialect)\n"
            f"{format_public_tests(public_ex)}\n\n"
            "## Output Format\n"
            "Output ONLY your complete solution inside a single ```python ... ``` code block defining `def solve(...)`.\n"
        )
        res = call_llm(model, effort, solve_prompt, timeout=timeout, raise_on_quota=True)
        tot_in += res.input_tokens
        tot_out += res.output_tokens
        tot_thk += res.thinking_tokens
        tot_dur += res.duration_seconds
        any_tools = any_tools or res.used_tools
        if not res.ok:
            llm_errors[t.id] = res.error
            solutions_map[t.id] = ""
        else:
            solutions_map[t.id] = extract_code_block(res.text)

    eval_report = session.evaluate_submission(solutions_map)
    per_task = eval_report.get("tasks") or eval_report.get("per_task") or {}
    task_results: list[dict[str, Any]] = []
    tasks_passed = 0
    for t in dialect_tasks:
        if t.id in llm_errors:
            task_results.append({
                "subtask_id": t.id,
                "passed": False,
                "num_passed": 0,
                "num_total": len(t.tests),
                "error_type": "LLMCallError",
                "error_message": llm_errors[t.id],
            })
            continue
        ev = per_task.get(t.id)
        if ev is None:
            # Fallback direct evaluation via MysteryInterpreter
            interp = mod.MysteryInterpreter(dialect)
            ev = interp.evaluate_tests(solutions_map[t.id], list(t.tests), func_name="solve")
        ok_t = bool(ev.get("passed", False))
        if ok_t:
            tasks_passed += 1
        task_results.append({
            "subtask_id": t.id,
            "passed": ok_t,
            "num_passed": int(ev.get("num_passed", 0)),
            "num_total": int(ev.get("num_total", len(t.tests))),
            "error_type": ev.get("error_type"),
            "error_message": str(ev.get("error_message") or "")[:300],
            "code": solutions_map[t.id],
        })

    n_sub = len(dialect_tasks)
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "candidate": item["candidate"],
        "kind": "active_induction",
        "task_id": item["task_id"],
        "title": item["title"],
        "model": model,
        "effort": effort,
        "passed": (tasks_passed == n_sub and n_sub > 0),
        "num_passed": tasks_passed,
        "num_total": n_sub,
        "probes_used": session.probes_used,
        "error_type": None if tasks_passed == n_sub else "PartialOrFailedSubtasks",
        "error_message": "; ".join(
            f"{tr['subtask_id']}:{tr['error_type']}" for tr in task_results if not tr["passed"]
        )[:400],
        "duration_seconds": round(tot_dur, 3),
        "input_tokens": tot_in,
        "output_tokens": tot_out,
        "thinking_tokens": tot_thk,
        "used_tools": any_tools,
        "subtask_results": task_results,
        "probe_transcript": transcript,
    }


# ---------------------------------------------------------------------------
# Checkpoint I/O & concurrent runner
# ---------------------------------------------------------------------------

def load_completed_keys(out_path: Path) -> set[tuple[str, str, str, str]]:
    done: set[tuple[str, str, str, str]] = set()
    if not out_path.exists():
        return done
    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            # Do not treat transient LLMCallError as permanently completed
            if rec.get("error_type") == "LLMCallError":
                continue
            done.add((rec["candidate"], rec["task_id"], rec["model"], rec["effort"]))
    return done


def summarize_results(out_path: Path) -> None:
    if not out_path.exists():
        print("No results file yet.")
        return
    rows = []
    # Keep latest record per key
    latest: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                latest[(r["candidate"], r["task_id"], r["model"], r["effort"])] = r
            except json.JSONDecodeError:
                continue
    rows = list(latest.values())
    by_group: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_group[(r["model"], r["effort"], r["candidate"])].append(r)

    print("\n=== Study 02 Screening Summary ===")
    header = f"{'Model':<18} {'Eff':<6} {'Candidate':<24} {'Pass':<9} {'Rate':<7} {'SubPass':<10} {'MedThk':<8} {'MedOut':<8} {'Tools':<5}"
    print(header)
    print("-" * len(header))
    for (model, effort, cand), grp in sorted(by_group.items()):
        n = len(grp)
        p = sum(1 for r in grp if r.get("passed"))
        sp = sum(int(r.get("num_passed", 0)) for r in grp)
        st = sum(int(r.get("num_total", 0)) for r in grp)
        thks = sorted(int(r.get("thinking_tokens", 0)) for r in grp)
        outs = sorted(int(r.get("output_tokens", 0)) for r in grp)
        med_thk = thks[n // 2] if n else 0
        med_out = outs[n // 2] if n else 0
        tools = sum(1 for r in grp if r.get("used_tools"))
        print(
            f"{model:<18} {effort:<6} {cand:<24} {p:>2}/{n:<6} {100.0*p/n:5.1f}%  "
            f"{sp:>3}/{st:<6} {med_thk:<8} {med_out:<8} {tools:<5}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Study 02 unified screening harness")
    ap.add_argument("--candidates", nargs="+", required=True, help="Candidate IDs to run")
    ap.add_argument("--models", nargs="+", required=True, help="Model names (e.g. gemini-4-neon)")
    ap.add_argument("--effort", default="medium", help="Reasoning effort (low/medium/high)")
    ap.add_argument("--out", required=True, help="Checkpoint JSONL output path")
    ap.add_argument("--concurrency", type=int, default=4, help="Max concurrent calls per provider")
    ap.add_argument("--timeout", type=int, default=180, help="Per-call timeout in seconds")
    ap.add_argument("--tasks", nargs="*", default=None, help="Optional subset of task_ids")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed_keys(out_path)

    # Build work queue grouped by quota bucket so providers run independently
    work_by_bucket: dict[str, list[tuple[dict[str, Any], str, str]]] = defaultdict(list)
    for cand in args.candidates:
        items = load_candidate_items(cand)
        if args.tasks:
            want = set(args.tasks)
            items = [it for it in items if it["task_id"] in want]
        for model in args.models:
            bucket = MODEL_SPECS[model]["quota_bucket"]
            for it in items:
                key = (cand, it["task_id"], model, args.effort)
                if key in completed:
                    continue
                work_by_bucket[bucket].append((it, model, args.effort))

    total_todo = sum(len(v) for v in work_by_bucket.values())
    print(f"Loaded {len(completed)} completed records; {total_todo} jobs pending across {list(work_by_bucket.keys())}.")
    if total_todo == 0:
        summarize_results(out_path)
        return 0

    write_lock = threading.Lock()
    quota_hits: dict[str, QuotaExhaustedError] = {}
    stop_events: dict[str, threading.Event] = {b: threading.Event() for b in work_by_bucket}

    def run_bucket(bucket: str, jobs: list[tuple[dict[str, Any], str, str]]) -> None:
        stop_ev = stop_events[bucket]

        def worker(job: tuple[dict[str, Any], str, str]) -> None:
            it, model, effort = job
            if stop_ev.is_set():
                return
            try:
                rec = run_single_item(it, model, effort, args.timeout)
            except QuotaExhaustedError as qerr:
                stop_ev.set()
                with write_lock:
                    if bucket not in quota_hits:
                        quota_hits[bucket] = qerr
                        print(
                            f"\n[QUOTA_HIT] bucket={bucket} reset_seconds={qerr.reset_seconds} :: {qerr.raw_message[:200]}",
                            flush=True,
                        )
                return
            with write_lock:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                status = "PASS" if rec["passed"] else f"FAIL({rec.get('error_type')})"
                print(
                    f"[{bucket}] {model}-{effort} | {rec['candidate']}::{rec['task_id']} -> {status} "
                    f"({rec['num_passed']}/{rec['num_total']}, thk={rec.get('thinking_tokens',0)}, "
                    f"out={rec.get('output_tokens',0)}, {rec.get('duration_seconds',0):.1f}s)",
                    flush=True,
                )

        max_w = max(1, min(args.concurrency, len(jobs)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as ex:
            futs = [ex.submit(worker, j) for j in jobs]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

    # Run each quota bucket in its own outer thread so slow providers never block fast ones
    threads = [
        threading.Thread(target=run_bucket, args=(b, jobs), daemon=False)
        for b, jobs in work_by_bucket.items()
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    summarize_results(out_path)
    if quota_hits:
        print("\n=== QUOTA PAUSE REPORT ===")
        for b, err in quota_hits.items():
            print(json.dumps({"quota_bucket": b, "reset_seconds": err.reset_seconds, "message": err.raw_message[:240]}))
        return 42
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
