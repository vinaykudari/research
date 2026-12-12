#!/usr/bin/env python3
"""Checkpointed, quota-aware, zero-tool-verified evaluation runner for Study 03.

Supports all real OOD language tracks:
  - sync_synth   : PotetoSync PSO weak-memory concurrent synthesis (exact BFS model checker)
  - sync_verify  : PotetoSync adversarial PSO safety & counterexample schedule synthesis
  - proof        : PotetoProof zero-SMT constructive dependent-type proof checking
  - effect_synth : PotetoEffect multi-shot algebraic effect handler synthesis (+ AST effect check)
  - effect_trace : PotetoEffect devilish multi-shot continuation-tree tracing
  - flux_synth   : PotetoFlux synchronous multi-clock reactive dataflow synthesis
  - flux_trace   : PotetoFlux multi-clock causal dataflow tracing
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from harness.quota_client import MODEL_SPECS, QuotaExhaustedError, call_llm

ZERO_TOOL_HEADER = (
    "CRITICAL EVALUATION RULE: Solve this task using pure reasoning only. "
    "Do NOT invoke any tools, shell commands, code interpreters, or file reads."
)


# ---------------------------------------------------------------------------
# Code & JSON Extraction Helpers
# ---------------------------------------------------------------------------


def extract_code(text: str) -> str:
    """Extract the final fenced code block from an LLM response (or raw text)."""
    blocks = re.findall(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        # Prefer the last non-empty fenced block (final answer after any scratch notes)
        for blk in reversed(blocks):
            if blk.strip():
                return blk.strip()
    return text.strip()


def extract_json_value(text: str) -> tuple[bool, Any, str | None]:
    """Extract a JSON value (object, list, int, bool, str) from an LLM response."""
    candidates: list[str] = []
    fenced = re.findall(r"```(?:json|JSON)?\s*\n(.*?)```", text, flags=re.DOTALL)
    for blk in reversed(fenced):
        s = blk.strip()
        if s:
            candidates.append(s)
    stripped = text.strip()
    if stripped:
        candidates.append(stripped)
        # Also try last non-empty line
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        if lines:
            candidates.append(lines[-1])
        # Try outermost [...] or {...}
        for open_c, close_c in (("{", "}"), ("[", "]")):
            i = stripped.find(open_c)
            j = stripped.rfind(close_c)
            if i != -1 and j > i:
                candidates.append(stripped[i : j + 1])

    seen: set[str] = set()
    last_err = "Empty response"
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        try:
            return True, json.loads(cand), None
        except json.JSONDecodeError as exc:
            last_err = str(exc)

    # Scan backwards for the last JSON value inside prose
    decoder = json.JSONDecoder()
    for idx in range(len(stripped) - 1, -1, -1):
        ch = stripped[idx]
        if ch in "{[\"0123456789-tfn":
            try:
                val, end_idx = decoder.raw_decode(stripped, idx)
                if stripped[end_idx:].strip() in ("", ".", "`", "```"):
                    return True, val, None
            except json.JSONDecodeError:
                continue

    return False, None, f"Failed to parse JSON value: {last_err}"


# ---------------------------------------------------------------------------
# Unified EvalItem Registry (Lazy-Loaded Per Track)
# ---------------------------------------------------------------------------


@dataclass
class EvalItem:
    track: str
    language: str
    task_id: str
    title: str
    prompt: str
    evaluator: Callable[[str], dict[str, Any]]


def _load_sync_synth() -> list[EvalItem]:
    from benchmarks import lang1_sync as l1

    items: list[EvalItem] = []
    for task in l1.SYNTH_TASKS:
        prompt = (
            f"{ZERO_TOOL_HEADER}\n\n"
            f"{l1.POTETOSYNC_SPEC}\n\n"
            f"## Synthesis Task: {task.title} (`{task.task_id}`)\n\n"
            f"{task.description}\n\n"
            "Output ONLY valid PotetoSync source code inside a single fenced code block "
            "(```potetosync ... ```). Do not include extra commentary outside the code block."
        )

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                code = extract_code(resp)
                res = l1.evaluate_synth(tid, code)
                return {
                    "passed": bool(res["passed"]),
                    "error_type": res.get("error_type"),
                    "error_message": res.get("error"),
                    "extracted": code,
                    "details": {
                        "states_explored": res.get("states_explored", 0),
                        "terminal_states": res.get("terminal_states", 0),
                        "counterexample": res.get("counterexample"),
                        "op_counts": res.get("op_counts"),
                        "eval_sec": round(float(res.get("elapsed_sec", 0.0)), 4),
                    },
                }

            return _eval

        items.append(
            EvalItem(
                track="sync_synth",
                language="PotetoSync",
                task_id=task.task_id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.task_id),
            )
        )
    return items


def _load_sync_verify() -> list[EvalItem]:
    from benchmarks import lang1_sync as l1

    items: list[EvalItem] = []
    for task in l1.VERIFY_TASKS:
        prompt = (
            f"{ZERO_TOOL_HEADER}\n\n"
            f"{l1.POTETOSYNC_SPEC}\n\n"
            f"## Adversarial PSO Verification Task: {task.title} (`{task.task_id}`)\n\n"
            f"{task.description}\n\n"
            f"```potetosync\n{task.source.strip()}\n```\n\n"
            "Respond with ONLY a single JSON object (optionally inside a ```json fenced block):\n"
            '- If the program is SAFE under 100% of PSO schedules: `{"verdict": "SAFE"}`\n'
            '- If the program is UNSAFE: `{"verdict": "UNSAFE", "schedule": ["P0", "FLUSH:P0:var", ...]}` '
            "where `schedule` is a concrete, legal PSO step/flush sequence that triggers a safety violation."
        )

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                res = l1.evaluate_verify(tid, resp)
                err = res.get("error")
                etype = None
                if not res["passed"]:
                    if err and "Invalid JSON" in err:
                        etype = "ParseError"
                    elif err and "False positive" in err:
                        etype = "FalsePositive"
                    elif err and "False negative" in err:
                        etype = "FalseNegative"
                    elif err and "Illegal PSO schedule" in err:
                        etype = "IllegalSchedule"
                    elif err and "did NOT trigger" in err:
                        etype = "NonViolatingSchedule"
                    else:
                        etype = "VerificationError"
                return {
                    "passed": bool(res["passed"]),
                    "error_type": etype,
                    "error_message": err,
                    "extracted": resp.strip()[:1200],
                    "details": {
                        "expected_verdict": res.get("expected_verdict"),
                        "predicted_verdict": res.get("predicted_verdict"),
                        "violation_type": res.get("violation_type"),
                        "steps_executed": res.get("steps_executed", 0),
                        "eval_sec": round(float(res.get("elapsed_sec", 0.0)), 4),
                    },
                }

            return _eval

        items.append(
            EvalItem(
                track="sync_verify",
                language="PotetoSync",
                task_id=task.task_id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.task_id),
            )
        )
    return items


def _load_proof() -> list[EvalItem]:
    from benchmarks import lang2_proof as l2

    items: list[EvalItem] = []
    for task in l2.TASKS:
        prompt = (
            f"{ZERO_TOOL_HEADER}\n\n"
            f"{l2.POTETOPROOF_SPEC}\n\n"
            f"## Proof Task\n\n"
            f"{task.build_prompt()}\n"
            "Output ONLY valid PotetoProof source code containing your helper lemmas and "
            "all required definitions/theorems (do NOT repeat the immutable prelude) "
            "inside a single fenced code block (```potetoproof ... ```)."
        )

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                code = extract_code(resp)
                t0 = time.perf_counter()
                res = l2.evaluate_task(tid, code)
                dt = time.perf_counter() - t0
                return {
                    "passed": bool(res["passed"]),
                    "error_type": res.get("error_type"),
                    "error_message": res.get("error_message"),
                    "extracted": code,
                    "details": {
                        "num_passed": res.get("num_passed", 0),
                        "num_total": res.get("num_total", 0),
                        "eval_sec": round(dt, 4),
                    },
                }

            return _eval

        items.append(
            EvalItem(
                track="proof",
                language="PotetoProof",
                task_id=task.id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.id),
            )
        )
    return items


def _load_effect_synth() -> list[EvalItem]:
    from benchmarks import lang3_effect as l3
    from languages import potetoeffect as pe

    items: list[EvalItem] = []
    for task in l3.SYNTH_TASKS:
        req_note = (
            "Your solution MUST genuinely use algebraic effects (`perform`, `resume`, and "
            + ("`shallow_handle`" if task.requires_shallow else "`handle` or `shallow_handle`")
            + ") — plain non-effect recursion bypassing handlers will be rejected."
        )
        prompt = f"{ZERO_TOOL_HEADER}\n\n{l3.build_synth_prompt(task)}\n\n{req_note}"

        def _make_eval(tid: str, requires_shallow: bool) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                code = extract_code(resp)
                t0 = time.perf_counter()
                res = l3.evaluate_synth(tid, code, include_hidden=True)
                dt = time.perf_counter() - t0
                features: dict[str, Any] = {}
                uses_effects = False
                if res["passed"]:
                    try:
                        features = pe.extract_effect_features(code)
                        uses_effects = (
                            features.get("perform_count", 0) > 0
                            and features.get("resume_count", 0) > 0
                            and (
                                features.get("handle_count", 0) > 0
                                or features.get("shallow_handle_count", 0) > 0
                            )
                            and (
                                (not requires_shallow)
                                or features.get("shallow_handle_count", 0) > 0
                            )
                        )
                    except Exception:
                        uses_effects = False
                passed = bool(res["passed"] and uses_effects)
                etype = res.get("error_type")
                emsg = res.get("error_message")
                if res["passed"] and not uses_effects:
                    etype = "MissingEffectHandler"
                    emsg = (
                        "Passed functional tests without required algebraic effect constructs "
                        f"(requires_shallow={requires_shallow}, features={features})"
                    )
                return {
                    "passed": passed,
                    "error_type": etype,
                    "error_message": emsg,
                    "extracted": code,
                    "details": {
                        "tests_passed": bool(res["passed"]),
                        "uses_effects": uses_effects,
                        "num_passed": res.get("num_passed", 0),
                        "num_total": res.get("num_total", 0),
                        "effect_features": features,
                        "eval_sec": round(dt, 4),
                    },
                }

            return _eval

        items.append(
            EvalItem(
                track="effect_synth",
                language="PotetoEffect",
                task_id=task.id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.id, task.requires_shallow),
            )
        )
    return items


def _load_effect_trace() -> list[EvalItem]:
    from benchmarks import lang3_effect as l3
    from languages import potetoeffect as pe

    items: list[EvalItem] = []
    for task in l3.TRACE_TASKS:
        prompt = (
            f"{ZERO_TOOL_HEADER}\n\n"
            f"{l3.build_trace_prompt(task)}\n"
            "Format: output ONLY the exact JSON return value inside a ```json fenced block "
            "(using JSON `true`/`false`, integers, and arrays — no commentary outside the block)."
        )

        def _make_eval(expected: Any) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                ok, parsed, err = extract_json_value(resp)
                if not ok:
                    return {
                        "passed": False,
                        "error_type": "ParseError",
                        "error_message": err,
                        "extracted": resp.strip()[:800],
                        "details": {"expected": expected, "actual": None},
                    }
                matched = pe.strict_equal(parsed, expected)
                return {
                    "passed": bool(matched),
                    "error_type": None if matched else "WrongAnswer",
                    "error_message": None if matched else f"Expected {expected!r}, got {parsed!r}",
                    "extracted": json.dumps(parsed),
                    "details": {"expected": expected, "actual": parsed},
                }

            return _eval

        items.append(
            EvalItem(
                track="effect_trace",
                language="PotetoEffect",
                task_id=task.id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.expected_output),
            )
        )
    return items


def _load_flux_synth() -> list[EvalItem]:
    from benchmarks import lang4_flux as l4

    items: list[EvalItem] = []
    for task in l4.SYNTH_TASKS:
        tid = getattr(task, "id", getattr(task, "task_id", ""))
        if hasattr(l4, "build_synth_prompt"):
            body = l4.build_synth_prompt(task)
        else:
            body = (
                f"{l4.POTETOFLUX_SPEC}\n\n"
                f"## Synthesis Task: {task.title} (`{tid}`)\n\n"
                f"{task.description}\n\n"
                "Output ONLY valid PotetoFlux source code inside a single fenced code block."
            )
        prompt = f"{ZERO_TOOL_HEADER}\n\n{body}"

        def _make_eval(task_id: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                code = extract_code(resp)
                t0 = time.perf_counter()
                res = l4.evaluate_synth(task_id, code)
                dt = time.perf_counter() - t0
                return {
                    "passed": bool(res["passed"]),
                    "error_type": res.get("error_type"),
                    "error_message": res.get("error_message") or res.get("error"),
                    "extracted": code,
                    "details": {
                        "num_passed": res.get("num_passed", 0),
                        "num_total": res.get("num_total", 0),
                        "eval_sec": round(dt, 4),
                    },
                }

            return _eval

        items.append(
            EvalItem(
                track="flux_synth",
                language="PotetoFlux",
                task_id=tid,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(tid),
            )
        )
    return items


def _load_flux_trace() -> list[EvalItem]:
    from benchmarks import lang4_flux as l4

    items: list[EvalItem] = []
    for task in l4.TRACE_TASKS:
        tid = getattr(task, "id", getattr(task, "task_id", ""))
        if hasattr(l4, "build_trace_prompt"):
            body = l4.build_trace_prompt(task)
        else:
            body = (
                f"{l4.POTETOFLUX_SPEC}\n\n"
                f"## Tracing Task: {task.title} (`{tid}`)\n\n"
                f"{task.description}\n\n"
                f"```potetoflux\n{task.source.strip()}\n```"
            )
        prompt = (
            f"{ZERO_TOOL_HEADER}\n\n{body}\n\n"
            "Output ONLY the exact JSON answer inside a ```json fenced block."
        )

        def _make_eval(task_id: str, task_obj: Any) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                if hasattr(l4, "evaluate_trace"):
                    res = l4.evaluate_trace(task_id, resp)
                    return {
                        "passed": bool(res["passed"]),
                        "error_type": res.get("error_type"),
                        "error_message": res.get("error_message") or res.get("error"),
                        "extracted": resp.strip()[:1200],
                        "details": {
                            k: v
                            for k, v in res.items()
                            if k not in ("passed", "error_type", "error_message", "error")
                        },
                    }
                ok, parsed, err = extract_json_value(resp)
                expected = getattr(task_obj, "expected", getattr(task_obj, "expected_output", None))
                if not ok:
                    return {
                        "passed": False,
                        "error_type": "ParseError",
                        "error_message": err,
                        "extracted": resp.strip()[:800],
                        "details": {"expected": expected, "actual": None},
                    }
                matched = parsed == expected and type(parsed) is type(expected)
                return {
                    "passed": bool(matched),
                    "error_type": None if matched else "WrongAnswer",
                    "error_message": None if matched else f"Expected {expected!r}, got {parsed!r}",
                    "extracted": json.dumps(parsed),
                    "details": {"expected": expected, "actual": parsed},
                }

            return _eval

        items.append(
            EvalItem(
                track="flux_trace",
                language="PotetoFlux",
                task_id=tid,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(tid, task),
            )
        )
    return items


def _load_net_synth() -> list[EvalItem]:
    from benchmarks import lang5_net as l5

    items: list[EvalItem] = []
    for task in l5.SYNTH_TASKS:
        prompt = f"{ZERO_TOOL_HEADER}\n\n{l5.build_synth_prompt(task)}"

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                code = extract_code(resp)
                t0 = time.perf_counter()
                res = l5.evaluate_synth(tid, code, include_hidden=True)
                dt = time.perf_counter() - t0
                return {
                    "passed": bool(res["passed"]),
                    "error_type": res.get("error_type"),
                    "error_message": res.get("error_message") or res.get("error"),
                    "extracted": code,
                    "details": {
                        "num_passed": res.get("num_passed", 0),
                        "num_total": res.get("num_total", 0),
                        "step_counts": res.get("step_counts"),
                        "eval_sec": round(dt, 4),
                    },
                }

            return _eval

        items.append(
            EvalItem(
                track="net_synth",
                language="PotetoNet",
                task_id=task.id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.id),
            )
        )
    return items


def _load_net_trace() -> list[EvalItem]:
    from benchmarks import lang5_net as l5

    items: list[EvalItem] = []
    for task in l5.TRACE_TASKS:
        prompt = f"{ZERO_TOOL_HEADER}\n\n{l5.build_trace_prompt(task)}"

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                res = l5.evaluate_trace(tid, resp)
                return {
                    "passed": bool(res["passed"]),
                    "error_type": res.get("error_type"),
                    "error_message": res.get("error_message"),
                    "extracted": resp.strip()[:800],
                    "details": {"expected": res.get("expected"), "actual": res.get("actual")},
                }

            return _eval

        items.append(
            EvalItem(
                track="net_trace",
                language="PotetoNet",
                task_id=task.id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.id),
            )
        )
    return items


def _load_q_synth() -> list[EvalItem]:
    from benchmarks import lang6_quantum as l6

    items: list[EvalItem] = []
    for task in l6.SYNTH_TASKS:
        prompt = f"{ZERO_TOOL_HEADER}\n\n{l6.build_synth_prompt(task)}"

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                code = extract_code(resp)
                t0 = time.perf_counter()
                res = l6.evaluate_synth(tid, code)
                dt = time.perf_counter() - t0
                return {
                    "passed": bool(res["passed"]),
                    "error_type": res.get("error_type"),
                    "error_message": res.get("error_message"),
                    "extracted": code,
                    "details": {
                        "fidelity": res.get("fidelity"),
                        "max_error": res.get("max_error"),
                        "max_ancilla_leakage": res.get("max_ancilla_leakage"),
                        "gate_count": res.get("gate_count"),
                        "t_count": res.get("t_count"),
                        "cx_count": res.get("cx_count"),
                        "eval_sec": round(dt, 4),
                    },
                }

            return _eval

        items.append(
            EvalItem(
                track="q_synth",
                language="PotetoQ",
                task_id=task.id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.id),
            )
        )
    return items


def _load_q_trace() -> list[EvalItem]:
    from benchmarks import lang6_quantum as l6

    items: list[EvalItem] = []
    for task in l6.TRACE_TASKS:
        prompt = f"{ZERO_TOOL_HEADER}\n\n{l6.build_trace_prompt(task)}"

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                ok, parsed, err = extract_json_value(resp)
                if not ok:
                    return {
                        "passed": False,
                        "error_type": "ParseError",
                        "error_message": err,
                        "extracted": resp.strip()[:800],
                        "details": {},
                    }
                res = l6.evaluate_trace(tid, parsed)
                return {
                    "passed": bool(res["passed"]),
                    "error_type": res.get("error_type"),
                    "error_message": res.get("error_message"),
                    "extracted": json.dumps(parsed),
                    "details": {"expected": res.get("expected"), "actual": res.get("actual")},
                }

            return _eval

        items.append(
            EvalItem(
                track="q_trace",
                language="PotetoQ",
                task_id=task.id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.id),
            )
        )
    return items


def _load_chem_synth() -> list[EvalItem]:
    from benchmarks import lang7_chem as l7

    items: list[EvalItem] = []
    for task in l7.SYNTH_TASKS:
        prompt = f"{ZERO_TOOL_HEADER}\n\n{l7.build_synth_prompt(task)}"

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                code = extract_code(resp)
                res = l7.evaluate_synth(tid, code, include_hidden=True)
                return {
                    "passed": bool(res["passed"]),
                    "error_type": res.get("error_type"),
                    "error_message": res.get("error"),
                    "extracted": code,
                    "details": {
                        "cases_passed": res.get("cases_passed", 0),
                        "cases_total": res.get("cases_total", 0),
                        "states_explored": res.get("states_explored", 0),
                        "num_species": res.get("num_species"),
                        "num_reactions": res.get("num_reactions"),
                        "failed_case": res.get("failed_case"),
                        "counterexample_trace": res.get("counterexample_trace"),
                        "eval_sec": round(float(res.get("elapsed_sec", 0.0)), 4),
                    },
                }

            return _eval

        items.append(
            EvalItem(
                track="chem_synth",
                language="PotetoChem",
                task_id=task.task_id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.task_id),
            )
        )
    return items


def _load_chem_verify() -> list[EvalItem]:
    from benchmarks import lang7_chem as l7

    items: list[EvalItem] = []
    for task in l7.VERIFY_TASKS:
        prompt = f"{ZERO_TOOL_HEADER}\n\n{l7.build_verify_prompt(task)}"

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                res = l7.evaluate_verify(tid, resp)
                err = res.get("error")
                etype = None
                if not res["passed"]:
                    if err and "Invalid JSON" in err:
                        etype = "ParseError"
                    elif err and "False positive" in err:
                        etype = "FalsePositive"
                    elif err and "False negative" in err:
                        etype = "FalseNegative"
                    elif err and ("Illegal init" in err or "Illegal firing" in err):
                        etype = "IllegalTrace"
                    elif err and "did NOT trigger" in err:
                        etype = "NonViolatingTrace"
                    else:
                        etype = "VerificationError"
                return {
                    "passed": bool(res["passed"]),
                    "error_type": etype,
                    "error_message": err,
                    "extracted": resp.strip()[:1200],
                    "details": {
                        "expected_verdict": res.get("expected_verdict"),
                        "predicted_verdict": res.get("predicted_verdict"),
                        "violation_type": res.get("violation_type"),
                        "steps_executed": res.get("steps_executed", 0),
                        "eval_sec": round(float(res.get("elapsed_sec", 0.0)), 4),
                    },
                }

            return _eval

        items.append(
            EvalItem(
                track="chem_verify",
                language="PotetoChem",
                task_id=task.task_id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.task_id),
            )
        )
    return items


def _load_sys_synth() -> list[EvalItem]:
    from benchmarks import lang8_systolic as l8

    items: list[EvalItem] = []
    for task in l8.SYNTH_TASKS:
        prompt = f"{ZERO_TOOL_HEADER}\n\n{l8.build_synth_prompt(task)}"

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                code = extract_code(resp)
                t0 = time.perf_counter()
                res = l8.evaluate_synth(tid, code, include_hidden=True)
                dt = time.perf_counter() - t0
                return {
                    "passed": bool(res["passed"]),
                    "error_type": res.get("error_type"),
                    "error_message": res.get("error_message") or res.get("error"),
                    "extracted": code,
                    "details": {
                        "num_passed": res.get("num_passed", 0),
                        "num_total": res.get("num_total", 0),
                        "eval_sec": round(dt, 4),
                    },
                }

            return _eval

        items.append(
            EvalItem(
                track="sys_synth",
                language="PotetoSystolic",
                task_id=task.id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.id),
            )
        )
    return items


def _load_sys_trace() -> list[EvalItem]:
    from benchmarks import lang8_systolic as l8
    from languages import potetosystolic as ps

    items: list[EvalItem] = []
    for task in l8.TRACE_TASKS:
        prompt = f"{ZERO_TOOL_HEADER}\n\n{l8.build_trace_prompt(task)}"

        def _make_eval(expected: Any) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                ok, parsed, err = extract_json_value(resp)
                if not ok:
                    return {
                        "passed": False,
                        "error_type": "ParseError",
                        "error_message": err,
                        "extracted": resp.strip()[:800],
                        "details": {"expected": expected, "actual": None},
                    }
                matched = ps.strict_equal(parsed, expected)
                return {
                    "passed": bool(matched),
                    "error_type": None if matched else "WrongAnswer",
                    "error_message": None if matched else f"Expected {expected!r}, got {parsed!r}",
                    "extracted": json.dumps(parsed),
                    "details": {"expected": expected, "actual": parsed},
                }

            return _eval

        items.append(
            EvalItem(
                track="sys_trace",
                language="PotetoSystolic",
                task_id=task.id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.expected_output),
            )
        )
    return items


def _load_mpc_synth() -> list[EvalItem]:
    from benchmarks import lang10_mpc as l10

    items: list[EvalItem] = []
    for task in l10.SYNTH_TASKS:
        prompt = f"{ZERO_TOOL_HEADER}\n\n{l10.build_synth_prompt(task)}"

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                code = extract_code(resp)
                t0 = time.perf_counter()
                res = l10.evaluate_synth(tid, code)
                dt = time.perf_counter() - t0
                return {
                    "passed": bool(res["passed"]),
                    "error_type": res.get("error_type"),
                    "error_message": res.get("error_message"),
                    "extracted": code,
                    "details": {
                        "num_passed": res.get("num_passed", 0),
                        "num_total": res.get("num_total", 0),
                        "and_count": res.get("and_count"),
                        "and_depth": res.get("and_depth"),
                        "xor_count": res.get("xor_count"),
                        "eval_sec": round(dt, 4),
                    },
                }

            return _eval

        items.append(
            EvalItem(
                track="mpc_synth",
                language="PotetoMPC",
                task_id=task.id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.id),
            )
        )
    return items


def _load_zk_synth() -> list[EvalItem]:
    from benchmarks import lang9_zk as l9

    items: list[EvalItem] = []
    for task in l9.SYNTH_TASKS:
        prompt = f"{ZERO_TOOL_HEADER}\n\n{l9.build_synth_prompt(task)}"

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                code = extract_code(resp)
                res = l9.evaluate_synth(tid, code, include_hidden=True)
                return {
                    "passed": bool(res["passed"]),
                    "error_type": res.get("error_type"),
                    "error_message": res.get("error_message") or res.get("error"),
                    "extracted": code,
                    "details": {
                        "cases_passed": res.get("cases_passed", 0),
                        "cases_total": res.get("cases_total", 0),
                        "num_quadratic": res.get("num_quadratic"),
                        "num_linear": res.get("num_linear"),
                        "num_witnesses": res.get("num_witnesses"),
                        "forgery": res.get("forgery"),
                        "eval_sec": round(float(res.get("elapsed_sec", 0.0)), 4),
                    },
                }

            return _eval

        items.append(
            EvalItem(
                track="zk_synth",
                language="PotetoZK",
                task_id=task.task_id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.task_id),
            )
        )
    return items


def _load_zk_audit() -> list[EvalItem]:
    from benchmarks import lang9_zk as l9

    items: list[EvalItem] = []
    for task in l9.AUDIT_TASKS:
        prompt = f"{ZERO_TOOL_HEADER}\n\n{l9.build_audit_prompt(task)}"

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                res = l9.evaluate_audit(tid, resp)
                return {
                    "passed": bool(res["passed"]),
                    "error_type": res.get("error_type"),
                    "error_message": res.get("error_message") or res.get("error"),
                    "extracted": resp.strip()[:1200],
                    "details": {
                        "expected_verdict": res.get("expected_verdict"),
                        "predicted_verdict": res.get("predicted_verdict"),
                        "eval_sec": round(float(res.get("elapsed_sec", 0.0)), 4),
                    },
                }

            return _eval

        items.append(
            EvalItem(
                track="zk_audit",
                language="PotetoZK",
                task_id=task.task_id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.task_id),
            )
        )
    return items


def _load_q_hard_synth() -> list[EvalItem]:
    from benchmarks import lang6_quantum_hard as l6h

    items: list[EvalItem] = []
    for task in l6h.SYNTH_TASKS:
        prompt = f"{ZERO_TOOL_HEADER}\n\n{l6h.build_synth_prompt(task)}"

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                code = extract_code(resp)
                t0 = time.perf_counter()
                res = l6h.evaluate_synth(tid, code)
                dt = time.perf_counter() - t0
                return {
                    "passed": bool(res["passed"]),
                    "error_type": res.get("error_type"),
                    "error_message": res.get("error_message"),
                    "extracted": code,
                    "details": {
                        "fidelity": res.get("fidelity"),
                        "max_error": res.get("max_error"),
                        "max_ancilla_leakage": res.get("max_ancilla_leakage"),
                        "gate_count": res.get("gate_count"),
                        "t_count": res.get("t_count"),
                        "cx_count": res.get("cx_count"),
                        "eval_sec": round(dt, 4),
                    },
                }

            return _eval

        items.append(
            EvalItem(
                track="q_hard_synth",
                language="PotetoQ-Hard",
                task_id=task.id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.id),
            )
        )
    return items


def _load_q_hard_trace() -> list[EvalItem]:
    from benchmarks import lang6_quantum_hard as l6h

    items: list[EvalItem] = []
    for task in l6h.TRACE_TASKS:
        prompt = f"{ZERO_TOOL_HEADER}\n\n{l6h.build_trace_prompt(task)}"

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                ok, parsed, err = extract_json_value(resp)
                if not ok:
                    return {
                        "passed": False,
                        "error_type": "ParseError",
                        "error_message": err,
                        "extracted": resp.strip()[:800],
                        "details": {},
                    }
                res = l6h.evaluate_trace(tid, parsed)
                return {
                    "passed": bool(res["passed"]),
                    "error_type": res.get("error_type"),
                    "error_message": res.get("error_message"),
                    "extracted": json.dumps(parsed),
                    "details": {"expected": res.get("expected"), "actual": res.get("actual")},
                }

            return _eval

        items.append(
            EvalItem(
                track="q_hard_trace",
                language="PotetoQ-Hard",
                task_id=task.id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.id),
            )
        )
    return items


def _load_chem_hard_synth() -> list[EvalItem]:
    from benchmarks import lang7_chem_hard as l7h

    items: list[EvalItem] = []
    for task in l7h.SYNTH_TASKS:
        prompt = f"{ZERO_TOOL_HEADER}\n\n{l7h.build_synth_prompt(task)}"

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                code = extract_code(resp)
                res = l7h.evaluate_synth(tid, code, include_hidden=True)
                return {
                    "passed": bool(res["passed"]),
                    "error_type": res.get("error_type"),
                    "error_message": res.get("error"),
                    "extracted": code,
                    "details": {
                        "cases_passed": res.get("cases_passed", 0),
                        "cases_total": res.get("cases_total", 0),
                        "states_explored": res.get("states_explored", 0),
                        "num_species": res.get("num_species"),
                        "num_reactions": res.get("num_reactions"),
                        "failed_case": res.get("failed_case"),
                        "counterexample_trace": res.get("counterexample_trace"),
                        "eval_sec": round(float(res.get("elapsed_sec", 0.0)), 4),
                    },
                }

            return _eval

        items.append(
            EvalItem(
                track="chem_hard_synth",
                language="PotetoChem-Hard",
                task_id=task.task_id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.task_id),
            )
        )
    return items


def _load_tile_synth() -> list[EvalItem]:
    from benchmarks import lang11_tile as l11

    items: list[EvalItem] = []
    for task in l11.SYNTH_TASKS:
        prompt = f"{ZERO_TOOL_HEADER}\n\n{l11.build_synth_prompt(task)}"

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                code = extract_code(resp)
                t0 = time.perf_counter()
                res = l11.evaluate_synth(tid, code, include_hidden=True)
                dt = time.perf_counter() - t0
                return {
                    "passed": bool(res["passed"]),
                    "error_type": res.get("error_type"),
                    "error_message": res.get("error_message") or res.get("error"),
                    "extracted": code,
                    "details": {
                        "num_passed": res.get("num_passed", 0),
                        "num_total": res.get("num_total", 0),
                        "eval_sec": round(dt, 4),
                    },
                }

            return _eval

        items.append(
            EvalItem(
                track="tile_synth",
                language="PotetoTile",
                task_id=task.id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.id),
            )
        )
    return items


def _load_apex_q_synth() -> list[EvalItem]:
    from benchmarks import apex_quantum as aq

    items: list[EvalItem] = []
    for task in aq.SYNTH_TASKS:
        prompt = f"{ZERO_TOOL_HEADER}\n\n{aq.build_synth_prompt(task)}"

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                code = extract_code(resp)
                t0 = time.perf_counter()
                res = aq.evaluate_synth(tid, code)
                dt = time.perf_counter() - t0
                return {
                    "passed": bool(res["passed"]),
                    "error_type": res.get("error_type"),
                    "error_message": res.get("error_message"),
                    "extracted": code,
                    "details": {
                        "fidelity": res.get("fidelity"),
                        "max_error": res.get("max_error"),
                        "max_ancilla_leakage": res.get("max_ancilla_leakage"),
                        "gate_count": res.get("gate_count"),
                        "t_count": res.get("t_count"),
                        "cx_count": res.get("cx_count"),
                        "eval_sec": round(dt, 4),
                    },
                }

            return _eval

        items.append(
            EvalItem(
                track="apex_q_synth",
                language="PotetoQ-Apex",
                task_id=task.id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.id),
            )
        )
    return items


def _load_apex_q_trace() -> list[EvalItem]:
    from benchmarks import apex_quantum as aq

    items: list[EvalItem] = []
    for task in aq.TRACE_TASKS:
        prompt = f"{ZERO_TOOL_HEADER}\n\n{aq.build_trace_prompt(task)}"

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                ok, parsed, err = extract_json_value(resp)
                if not ok:
                    return {
                        "passed": False,
                        "error_type": "ParseError",
                        "error_message": err,
                        "extracted": resp.strip()[:800],
                        "details": {},
                    }
                res = aq.evaluate_trace(tid, parsed)
                return {
                    "passed": bool(res["passed"]),
                    "error_type": res.get("error_type"),
                    "error_message": res.get("error_message"),
                    "extracted": json.dumps(parsed),
                    "details": {"expected": res.get("expected"), "actual": res.get("actual")},
                }

            return _eval

        items.append(
            EvalItem(
                track="apex_q_trace",
                language="PotetoQ-Apex",
                task_id=task.id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.id),
            )
        )
    return items


def _load_apex_mpc_synth() -> list[EvalItem]:
    from benchmarks import apex_mpc_tile as amt

    items: list[EvalItem] = []
    for task in amt.MPC_SYNTH_TASKS:
        prompt = f"{ZERO_TOOL_HEADER}\n\n{amt.build_mpc_prompt(task)}"

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                code = extract_code(resp)
                t0 = time.perf_counter()
                res = amt.evaluate_mpc(tid, code)
                dt = time.perf_counter() - t0
                return {
                    "passed": bool(res["passed"]),
                    "error_type": res.get("error_type"),
                    "error_message": res.get("error_message"),
                    "extracted": code,
                    "details": {
                        "num_passed": res.get("num_passed", 0),
                        "num_total": res.get("num_total", 0),
                        "and_count": res.get("and_count"),
                        "and_depth": res.get("and_depth"),
                        "xor_count": res.get("xor_count"),
                        "eval_sec": round(dt, 4),
                    },
                }

            return _eval

        items.append(
            EvalItem(
                track="apex_mpc_synth",
                language="PotetoMPC-Apex",
                task_id=task.id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.id),
            )
        )
    return items


def _load_apex_tile_synth() -> list[EvalItem]:
    from benchmarks import apex_mpc_tile as amt

    items: list[EvalItem] = []
    for task in amt.TILE_SYNTH_TASKS:
        prompt = f"{ZERO_TOOL_HEADER}\n\n{amt.build_tile_prompt(task)}"

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                code = extract_code(resp)
                t0 = time.perf_counter()
                res = amt.evaluate_tile(tid, code, include_hidden=True)
                dt = time.perf_counter() - t0
                return {
                    "passed": bool(res["passed"]),
                    "error_type": res.get("error_type"),
                    "error_message": res.get("error_message") or res.get("error"),
                    "extracted": code,
                    "details": {
                        "num_passed": res.get("num_passed", 0),
                        "num_total": res.get("num_total", 0),
                        "eval_sec": round(dt, 4),
                    },
                }

            return _eval

        items.append(
            EvalItem(
                track="apex_tile_synth",
                language="PotetoTile-Apex",
                task_id=task.id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.id),
            )
        )
    return items


def _load_py_control() -> list[EvalItem]:
    from benchmarks import apex_python_control as apc

    items: list[EvalItem] = []
    for task in apc.ALL_PY_CONTROL_TASKS:
        prompt = f"{ZERO_TOOL_HEADER}\n\n{task.prompt}"

        def _make_eval(tid: str) -> Callable[[str], dict[str, Any]]:
            def _eval(resp: str) -> dict[str, Any]:
                code = extract_code(resp)
                t0 = time.perf_counter()
                res = apc.evaluate_py_control(tid, code)
                dt = time.perf_counter() - t0
                return {
                    "passed": bool(res["passed"]),
                    "error_type": res.get("error_type"),
                    "error_message": res.get("error_message"),
                    "extracted": code,
                    "details": {
                        "num_passed": res.get("num_passed", 0),
                        "num_total": res.get("num_total", 0),
                        "eval_sec": round(dt, 4),
                    },
                }

            return _eval

        items.append(
            EvalItem(
                track="py_control",
                language="Python3-Control",
                task_id=task.id,
                title=task.title,
                prompt=prompt,
                evaluator=_make_eval(task.id),
            )
        )
    return items


def _load_v2(condition: str) -> list[EvalItem]:
    from benchmarks.apex_v2 import tasks

    return [
        EvalItem("v2_" + condition, task.language, task.id, task.title,
                 ZERO_TOOL_HEADER + "\n\n" + task.prompt(condition),
                 lambda response, t=task: t.evaluate(extract_code(response)))
        for task in tasks()
    ]


def _load_weave_trace(mode: str) -> list[EvalItem]:
    from benchmarks.weave_trace import trace_tasks

    return [
        EvalItem("weave_" + mode, task.language, task.id, task.title,
                 ZERO_TOOL_HEADER + "\n\n" + task.prompt("direct"),
                 lambda response, t=task: t.evaluate(extract_code(response)))
        for task in trace_tasks(mode)
    ]


def _load_w3(mode: str) -> list[EvalItem]:
    from benchmarks.weave_phase3 import phase3_weave_tasks

    return [
        EvalItem("w3_" + mode, task.language, task.id, task.title,
                 ZERO_TOOL_HEADER + "\n\n" + task.prompt("direct"),
                 lambda response, t=task: t.evaluate(extract_code(response)))
        for task in phase3_weave_tasks(mode)
    ]


def _load_w3_py_literal() -> list[EvalItem]:
    from benchmarks.weave_phase3 import extract_and_verify_py_literal, phase3_py_literal_items

    return [
        EvalItem(
            "w3_py_literal",
            it["language"],
            it["task_id"],
            it["title"],
            ZERO_TOOL_HEADER + "\n\n" + it["prompt"],
            lambda response, st=it["strides"], exp=it["expected"]: extract_and_verify_py_literal(
                extract_code(response), st, exp
            ),
        )
        for it in phase3_py_literal_items()
    ]


def _load_w3_py_algo() -> list[EvalItem]:
    from benchmarks.weave_phase3 import evaluate_py_algo, phase3_py_algo_items

    return [
        EvalItem(
            "w3_py_algo",
            it["language"],
            it["task_id"],
            it["title"],
            ZERO_TOOL_HEADER + "\n\n" + it["prompt"],
            lambda response, m=it["mode"]: evaluate_py_algo(extract_code(response), m),
        )
        for it in phase3_py_algo_items()
    ]


TRACK_LOADERS: dict[str, Callable[[], list[EvalItem]]] = {
    "w3_endpoints": lambda: _load_w3("endpoints"),
    "w3_even_split": lambda: _load_w3("even_split"),
    "w3_even_chrono": lambda: _load_w3("even_chrono"),
    "w3_even_rule": lambda: _load_w3("even_rule"),
    "w3_all_split": lambda: _load_w3("all_split"),
    "w3_all_chrono": lambda: _load_w3("all_chrono"),
    "w3_py_literal": _load_w3_py_literal,
    "w3_py_algo": _load_w3_py_algo,
    "weave_mask": lambda: _load_weave_trace("mask"),
    "weave_index": lambda: _load_weave_trace("index"),
    "weave_endpoint": lambda: _load_weave_trace("endpoint"),
    "weave_partial": lambda: _load_weave_trace("partial"),
    "weave_rule": lambda: _load_weave_trace("rule"),
    "weave_even": lambda: _load_weave_trace("even"),
    "weave_all": lambda: _load_weave_trace("all"),
    "v2_direct": lambda: _load_v2("direct"),
    "v2_guided": lambda: _load_v2("guided"),
    "sync_synth": _load_sync_synth,
    "sync_verify": _load_sync_verify,
    "proof": _load_proof,
    "effect_synth": _load_effect_synth,
    "effect_trace": _load_effect_trace,
    "flux_synth": _load_flux_synth,
    "flux_trace": _load_flux_trace,
    "net_synth": _load_net_synth,
    "net_trace": _load_net_trace,
    "q_synth": _load_q_synth,
    "q_trace": _load_q_trace,
    "chem_synth": _load_chem_synth,
    "chem_verify": _load_chem_verify,
    "sys_synth": _load_sys_synth,
    "sys_trace": _load_sys_trace,
    "mpc_synth": _load_mpc_synth,
    "zk_synth": _load_zk_synth,
    "zk_audit": _load_zk_audit,
    "q_hard_synth": _load_q_hard_synth,
    "q_hard_trace": _load_q_hard_trace,
    "chem_hard_synth": _load_chem_hard_synth,
    "tile_synth": _load_tile_synth,
    "apex_q_synth": _load_apex_q_synth,
    "apex_mpc_synth": _load_apex_mpc_synth,
    "apex_q_trace": _load_apex_q_trace,
    "apex_tile_synth": _load_apex_tile_synth,
    "py_control": _load_py_control,
}

TRACK_ALIASES: dict[str, list[str]] = {
    "w3_layout": ["w3_all_split", "w3_all_chrono"],
    "w3_rule_pair": ["w3_even_chrono", "w3_even_rule"],
    "w3_even_layout": ["w3_even_split", "w3_even_chrono"],
    "w3_core": ["w3_all_split", "w3_all_chrono", "w3_even_chrono", "w3_even_rule", "w3_even_split", "w3_endpoints", "w3_py_literal"],
    "weave_trace": ["weave_mask", "weave_index"],
    "weave_holdout": ["weave_even", "weave_all"],
    "v2": ["v2_direct", "v2_guided"],
    "r1": ["sync_synth", "sync_verify", "proof", "effect_synth", "effect_trace", "flux_synth", "flux_trace"],
    "r2": ["net_synth", "net_trace", "q_synth", "q_trace", "chem_synth", "chem_verify", "sys_synth", "sys_trace"],
    "r3": ["mpc_synth", "zk_synth", "zk_audit", "q_hard_synth", "q_hard_trace", "chem_hard_synth", "tile_synth"],
    "apex": ["apex_q_synth", "apex_mpc_synth", "apex_q_trace", "apex_tile_synth"],
}


# ---------------------------------------------------------------------------
# Checkpoint Loading & Execution Engine
# ---------------------------------------------------------------------------


def load_done_keys(path: Path) -> set[tuple[str, str, str, str]]:
    done: set[tuple[str, str, str, str]] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("api_ok") or rec.get("error_type") == "TimeoutError":
                done.add((rec["model"], rec["effort"], rec["track"], rec["task_id"]))
    return done


def parse_model_spec(spec: str, default_effort: str) -> tuple[str, str]:
    if ":" in spec:
        m, e = spec.split(":", 1)
        return m.strip(), e.strip()
    return spec.strip(), default_effort


def run_eval_jobs(
    models: list[tuple[str, str]],
    tracks: list[str],
    output_path: Path,
    concurrency_per_provider: int = 4,
    timeout: int = 480,
    task_filter: set[str] | None = None,
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    items: list[EvalItem] = []
    for tr in tracks:
        if tr not in TRACK_LOADERS:
            raise ValueError(f"Unknown track {tr!r}; available: {sorted(TRACK_LOADERS)}")
        loaded = TRACK_LOADERS[tr]()
        if task_filter:
            loaded = [it for it in loaded if it.task_id in task_filter]
        items.extend(loaded)

    if tracks in (TRACK_ALIASES["weave_trace"], TRACK_ALIASES["weave_holdout"]):
        # Alternate which encoding of each trace is dispatched first.
        items.sort(key=lambda it: (it.task_id, (int(it.task_id[-2:]) % 2 == 1)
                                   == (it.track == tracks[1])))
    elif len(tracks) >= 2 and all(t.startswith("w3_") and t != "w3_py_algo" for t in tracks):
        # Group by seed (trace25..trace44) and rotate arm order per seed for balanced dispatch.
        pos = {t: idx for idx, t in enumerate(tracks)}
        k = len(tracks)
        items.sort(key=lambda it: (it.task_id, (pos[it.track] + int(it.task_id[-2:])) % k))

    done = load_done_keys(output_path)
    previous_count = len(done)

    # Group pending jobs by quota bucket so providers run in parallel without blocking each other
    by_bucket: dict[str, list[tuple[str, str, EvalItem]]] = {}
    for model, effort in models:
        if model not in MODEL_SPECS:
            raise ValueError(f"Unknown model {model!r}")
        bucket = MODEL_SPECS[model]["quota_bucket"]
        for it in items:
            key = (model, effort, it.track, it.task_id)
            if key in done:
                continue
            done.add(key)
            by_bucket.setdefault(bucket, []).append((model, effort, it))

    total_pending = sum(len(v) for v in by_bucket.values())
    print(
        f"[Study03] Loaded {len(items)} items across tracks={tracks}. "
        f"Already done={previous_count}, pending={total_pending}. Output={output_path}",
        flush=True,
    )
    if total_pending == 0:
        return 0

    write_lock = threading.Lock()
    quota_hits: dict[str, QuotaExhaustedError] = {}
    quota_events: dict[str, threading.Event] = {b: threading.Event() for b in by_bucket}
    stats = {"done": 0, "passed": 0, "failed": 0, "api_err": 0}

    def _run_one(bucket: str, model: str, effort: str, item: EvalItem) -> None:
        if quota_events[bucket].is_set():
            return
        protocol = {
            "prompt_sha256": hashlib.sha256(item.prompt.encode()).hexdigest(),
            "timeout_seconds": timeout,
        }
        try:
            res = call_llm(
                model=model,
                effort=effort,
                prompt=item.prompt,
                timeout=timeout,
                max_retries=2,
                raise_on_quota=True,
            )
        except QuotaExhaustedError as qerr:
            with write_lock:
                if bucket not in quota_hits:
                    quota_hits[bucket] = qerr
                quota_events[bucket].set()
                print(
                    f"  [QUOTA] bucket={bucket} model={model} reset_s={qerr.reset_seconds} :: {qerr}",
                    flush=True,
                )
            return

        if not res.ok:
            is_timeout = "timeout after" in (res.error or "").lower()
            err_type = "TimeoutError" if is_timeout else "APIError"
            rec = {
                **protocol,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model": model,
                "effort": effort,
                "lab": MODEL_SPECS[model]["lab"],
                "track": item.track,
                "language": item.language,
                "task_id": item.task_id,
                "title": item.title,
                "api_ok": False,
                "passed": False,
                "error_type": err_type,
                "error_message": res.error,
                "used_tools": None,  # No complete CLI telemetry
                "duration_seconds": round(res.duration_seconds, 2),
                "input_tokens": res.input_tokens,
                "output_tokens": res.output_tokens,
                "thinking_tokens": res.thinking_tokens,
            }
            with write_lock:
                stats["api_err"] += 1
                with output_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                label = "TIMEOUT" if is_timeout else "API_ERR"
                print(
                    f"  [{label}] {model}:{effort} {item.track}/{item.task_id} "
                    f"({res.duration_seconds:.1f}s): {res.error[:140]}",
                    flush=True,
                )
            return

        eval_res = item.evaluator(res.text)
        passed = bool(eval_res["passed"]) and (not res.used_tools)
        etype = eval_res.get("error_type")
        emsg = eval_res.get("error_message")
        if res.used_tools:
            etype = "UsedToolsViolation"
            emsg = "Model violated zero-tool rule"

        rec = {
            **protocol,
            "cli": res.raw_meta,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "effort": effort,
            "lab": MODEL_SPECS[model]["lab"],
            "track": item.track,
            "language": item.language,
            "task_id": item.task_id,
            "title": item.title,
            "api_ok": True,
            "passed": passed,
            "error_type": etype,
            "error_message": emsg,
            "used_tools": res.used_tools,
            "duration_seconds": round(res.duration_seconds, 2),
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "thinking_tokens": res.thinking_tokens,
            "details": eval_res.get("details", {}),
            "extracted": eval_res.get("extracted", ""),
            "raw_response": res.text,
        }
        with write_lock:
            stats["done"] += 1
            if passed:
                stats["passed"] += 1
            else:
                stats["failed"] += 1
            with output_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            tag = "PASS" if passed else f"FAIL({etype})"
            print(
                f"  [{stats['done']:3d}/{total_pending}] {tag:26s} {model}:{effort} "
                f"{item.track:12s} {item.task_id:34s} "
                f"tok_out={res.output_tokens:5d} thk={res.thinking_tokens:5d} {res.duration_seconds:5.1f}s",
                flush=True,
            )

    def _run_bucket(bucket: str, jobs: list[tuple[str, str, EvalItem]]) -> None:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency_per_provider) as pool:
            futs = [pool.submit(_run_one, bucket, m, e, it) for m, e, it in jobs]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(by_bucket))) as outer:
        futs = [outer.submit(_run_bucket, b, jobs) for b, jobs in by_bucket.items()]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    print(
        f"[Study03] Batch complete: done={stats['done']} passed={stats['passed']} "
        f"failed={stats['failed']} api_err={stats['api_err']} quota_hits={list(quota_hits.keys())}",
        flush=True,
    )
    return 42 if quota_hits else 0


def summarize_jsonl(path: Path) -> None:
    if not path.exists():
        print(f"No results file at {path}")
        return
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    # Deduplicate latest api_ok per (model, effort, track, task_id)
    latest: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for r in rows:
        key = (r["model"], r["effort"], r["track"], r["task_id"])
        if r.get("api_ok") or key not in latest:
            latest[key] = r
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in latest.values():
        grouped.setdefault((r["model"], r["effort"], r["track"]), []).append(r)
    print(f"\n=== Summary for {path.name} ===")
    for (m, e, tr), grp in sorted(grouped.items()):
        ok = sum(1 for r in grp if r["passed"])
        tot = len(grp)
        out_med = sorted(r["output_tokens"] for r in grp)[tot // 2]
        errs = {}
        for r in grp:
            if not r["passed"]:
                et = r.get("error_type") or "Unknown"
                errs[et] = errs.get(et, 0) + 1
        print(f"  {m:20s} ({e:6s}) | {tr:13s} : {ok:2d}/{tot:2d} ({100.0*ok/tot:5.1f}%) | med_out={out_med:5d} | errs={errs}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Study 03 Real OOD Languages Evaluation Runner")
    ap.add_argument("--models", required=True, help="Comma-separated model[:effort] specs")
    ap.add_argument("--effort", default="medium", help="Default effort if omitted in model spec")
    ap.add_argument("--tracks", required=True, help="Comma-separated tracks or 'all'")
    ap.add_argument("--output", required=True, help="Output JSONL path")
    ap.add_argument("--concurrency", type=int, default=4, help="Workers per provider quota bucket")
    ap.add_argument("--timeout", type=int, default=480, help="Per-call timeout in seconds")
    ap.add_argument("--tasks", default="", help="Optional comma-separated task_id filter")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.output)
    if args.summarize_only:
        summarize_jsonl(out)
        return 0

    models = [parse_model_spec(s, args.effort) for s in args.models.split(",") if s.strip()]
    if args.tracks.strip().lower() == "all":
        tracks = list(TRACK_LOADERS.keys())
    else:
        tracks = []
        for raw_t in args.tracks.split(","):
            t = raw_t.strip()
            if not t:
                continue
            if t in TRACK_ALIASES:
                tracks.extend(TRACK_ALIASES[t])
            else:
                tracks.append(t)
    task_filter = {t.strip() for t in args.tasks.split(",") if t.strip()} or None

    rc = run_eval_jobs(
        models=models,
        tracks=tracks,
        output_path=out,
        concurrency_per_provider=args.concurrency,
        timeout=args.timeout,
        task_filter=task_filter,
    )
    summarize_jsonl(out)
    return rc


if __name__ == "__main__":
    sys.exit(main())
