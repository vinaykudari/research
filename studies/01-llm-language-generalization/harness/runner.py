"""Checkpoint-resumable parallel evaluation and multi-turn repair runner for PotetoBench."""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from benchmark.error_classifier import classify_result
from benchmark.tasks import TASKS_BY_ID, Task
from harness.backends import ModelResponse, call_model, get_model_spec
from harness.prompts import (
    build_prompt,
    build_repair_prompt,
    extract_code,
    format_value,
)

EvaluatorFn = Callable[[str, list[tuple[tuple[Any, ...], Any]], str], dict[str, Any]]
ModelCallerFn = Callable[..., ModelResponse]


@dataclass(frozen=True)
class EvalJob:
    model: str
    effort: str
    language: str
    task_id: str
    condition: str = "spec_only"

    @property
    def key(self) -> str:
        return make_job_key(
            self.model, self.effort, self.language, self.condition, self.task_id
        )


def make_job_key(
    model: str,
    effort: str,
    language: str,
    condition: str,
    task_id: str,
) -> str:
    return f"{model}|{effort}|{language}|{condition}|{task_id}"


def make_feedback_key(
    model: str,
    effort: str,
    language: str,
    condition: str,
    task_id: str,
) -> str:
    return f"{model}|{effort}|{language}|{condition}|{task_id}|feedback"


def _json_safe(obj: Any, max_str_len: int = 1500, max_items: int = 64) -> Any:
    """Convert arbitrary Python values from untrusted code execution into safe bounded JSON."""
    if obj is None or isinstance(obj, (bool, float)):
        return obj
    if isinstance(obj, int):
        # Guard against gigantic ints (e.g. accidental exponentiation under PotetoThon P4 `%`).
        if obj.bit_length() > 1024:
            return f"<int bits={obj.bit_length()}>"
        return obj
    if isinstance(obj, str):
        if len(obj) > max_str_len:
            return obj[:max_str_len] + f"...<truncated len={len(obj)}>"
        return obj
    if isinstance(obj, (list, tuple)):
        items = [_json_safe(x, max_str_len, max_items) for x in obj[:max_items]]
        if len(obj) > max_items:
            items.append(f"...<truncated total={len(obj)}>")
        return items
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for idx, (k, v) in enumerate(obj.items()):
            if idx >= max_items:
                out["__truncated__"] = len(obj) - max_items
                break
            out[str(k)] = _json_safe(v, max_str_len, max_items)
        return out
    text = repr(obj)
    if len(text) > max_str_len:
        text = text[:max_str_len] + "..."
    return text


def default_evaluate_tests(
    code: str,
    tests: list[tuple[tuple[Any, ...], Any]],
    language: str,
) -> dict[str, Any]:
    """Dispatch test evaluation to the appropriate language interpreter/runner."""
    if not code or not code.strip():
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": len(tests),
            "status": "EMPTY_CODE",
            "error_type": "",
            "error_message": "",
            "first_failure": None,
            "cases": [],
        }

    if language == "python":
        from languages import python_runner

        return python_runner.evaluate_tests(code, tests)
    if language == "potetolang":
        from languages import potetolang

        return potetolang.evaluate_tests(code, tests)
    if language == "potetothon":
        from languages import potetothon

        return potetothon.evaluate_tests(code, tests, mode="full")
    if language == "potetothon_syntax_only":
        from languages import potetothon

        return potetothon.evaluate_tests(code, tests, mode="syntax_only")
    if language == "potetothon_semantics_only":
        from languages import potetothon

        return potetothon.evaluate_tests(code, tests, mode="semantics_only")

    raise ValueError(f"Unsupported language {language!r}")


def _normalize_eval_result(raw: dict[str, Any], expected_total: int) -> dict[str, Any]:
    """Normalize an interpreter evaluation dict into consistent fields."""
    if not isinstance(raw, dict):
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": expected_total,
            "status": "RUNTIME_ERROR",
            "error_type": "EvaluatorError",
            "error_message": f"Invalid evaluator result: {raw!r}",
            "first_failure": None,
            "cases": [],
        }

    cases: list[dict[str, Any]] = []
    for k in ("cases", "results", "test_results", "details", "failures"):
        val = raw.get(k)
        if isinstance(val, list):
            cases = [c for c in val if isinstance(c, dict)]
            break

    passed = bool(raw.get("passed", raw.get("all_passed", False)))
    num_total = int(raw.get("num_total", raw.get("total", expected_total)))
    if "num_passed" in raw:
        num_passed = int(raw["num_passed"])
    elif "passed_count" in raw:
        num_passed = int(raw["passed_count"])
    elif cases:
        num_passed = sum(1 for c in cases if c.get("passed", c.get("ok")) is True)
    else:
        num_passed = num_total if passed else 0

    first_failure = raw.get("first_failure")
    if not isinstance(first_failure, dict):
        first_failure = None
        for c in cases:
            if c.get("passed", c.get("ok")) is not True:
                first_failure = c
                break

    error_type = str(raw.get("error_type") or "")
    error_message = str(raw.get("error_message") or raw.get("error") or "")
    if first_failure:
        if not error_type and first_failure.get("error_type"):
            error_type = str(first_failure["error_type"])
        if not error_message and (first_failure.get("error_message") or first_failure.get("error")):
            error_message = str(
                first_failure.get("error_message") or first_failure.get("error")
            )

    status = str(raw.get("status") or "")
    return {
        "passed": passed,
        "num_passed": num_passed,
        "num_total": num_total,
        "status": status,
        "error_type": error_type,
        "error_message": error_message,
        "first_failure": first_failure,
        "cases": cases,
    }


def _is_compile_or_syntax_failure(norm: dict[str, Any]) -> bool:
    status = norm["status"].upper()
    etype = norm["error_type"].lower()
    emsg = norm["error_message"].lower()
    if status in ("SYNTAX_ERROR", "EMPTY_CODE"):
        return True
    if any(tok in etype for tok in ("syntax", "lex", "parse", "indent")):
        return True
    if any(tok in emsg for tok in ("syntaxerror", "lexerror", "parseerror", "indentationerror")):
        return True
    return False


def evaluate_solution(
    task: Task,
    language: str,
    code: str,
    api_ok: bool,
    evaluator_fn: EvaluatorFn | None = None,
) -> dict[str, Any]:
    """Evaluate `code` separately on public_tests and hidden_tests and classify errors."""
    eval_fn = evaluator_fn or default_evaluate_tests
    pub_tests = list(task.public_tests)
    hid_tests = list(task.hidden_tests)

    if not api_ok or not code or not code.strip():
        empty_eval = {
            "passed": False,
            "all_passed": False,
            "num_passed": 0,
            "num_total": len(pub_tests) + len(hid_tests),
            "status": "EMPTY_CODE" if api_ok else "API_ERROR",
            "error_type": "",
            "error_message": "",
            "first_failure": None,
            "cases": [],
        }
        err_cls = classify_result(language, code, empty_eval, api_ok=api_ok)
        return {
            "public_passed": False,
            "hidden_passed": False,
            "all_passed": False,
            "public_num_passed": 0,
            "public_num_total": len(pub_tests),
            "hidden_num_passed": 0,
            "hidden_num_total": len(hid_tests),
            "num_passed": 0,
            "num_total": len(pub_tests) + len(hid_tests),
            "public_eval": empty_eval,
            "hidden_eval": empty_eval,
            "combined_eval": empty_eval,
            "error_classification": err_cls,
        }

    pub_raw = eval_fn(code, pub_tests, language)
    pub_norm = _normalize_eval_result(pub_raw, len(pub_tests))

    if _is_compile_or_syntax_failure(pub_norm):
        hid_norm = {
            "passed": False,
            "num_passed": 0,
            "num_total": len(hid_tests),
            "status": pub_norm["status"] or "SYNTAX_ERROR",
            "error_type": pub_norm["error_type"],
            "error_message": pub_norm["error_message"],
            "first_failure": pub_norm["first_failure"],
            "cases": [],
        }
    else:
        hid_raw = eval_fn(code, hid_tests, language)
        hid_norm = _normalize_eval_result(hid_raw, len(hid_tests))

    pub_passed = bool(pub_norm["passed"])
    hid_passed = bool(hid_norm["passed"])
    all_passed = pub_passed and hid_passed
    num_passed = pub_norm["num_passed"] + hid_norm["num_passed"]
    num_total = pub_norm["num_total"] + hid_norm["num_total"]

    # Build combined evaluation view (prefer public failure if present, else hidden failure).
    primary_source = pub_norm if not pub_passed else hid_norm
    combined_cases = list(pub_norm["cases"]) + list(hid_norm["cases"])
    combined_eval = {
        "passed": all_passed,
        "all_passed": all_passed,
        "num_passed": num_passed,
        "num_total": num_total,
        "status": "PASS" if all_passed else primary_source["status"],
        "error_type": "" if all_passed else primary_source["error_type"],
        "error_message": "" if all_passed else primary_source["error_message"],
        "first_failure": None if all_passed else primary_source["first_failure"],
        "cases": combined_cases,
    }
    err_cls = classify_result(language, code, combined_eval, api_ok=api_ok)

    return {
        "public_passed": pub_passed,
        "hidden_passed": hid_passed,
        "all_passed": all_passed,
        "public_num_passed": pub_norm["num_passed"],
        "public_num_total": pub_norm["num_total"],
        "hidden_num_passed": hid_norm["num_passed"],
        "hidden_num_total": hid_norm["num_total"],
        "num_passed": num_passed,
        "num_total": num_total,
        "public_eval": pub_norm,
        "hidden_eval": hid_norm,
        "combined_eval": combined_eval,
        "error_classification": err_cls,
    }


def format_public_feedback(
    task: Task,
    language: str,
    code: str,
    public_eval: dict[str, Any],
) -> str:
    """Format concise, strictly public-only feedback for iterative repair turns."""
    if not code or not code.strip():
        return (
            "No code was extracted from your previous response. "
            "Please provide the complete implementation inside a single fenced code block."
        )

    etype = public_eval.get("error_type") or ""
    emsg = public_eval.get("error_message") or ""
    ff = public_eval.get("first_failure")
    if isinstance(ff, dict):
        if not etype and ff.get("error_type"):
            etype = str(ff["error_type"])
        if not emsg and (ff.get("error_message") or ff.get("error")):
            emsg = str(ff.get("error_message") or ff.get("error"))

    is_wrong_answer = etype.lower() in ("", "wronganswer", "wrongoutput", "wrong_output", "wrong_answer")
    if is_wrong_answer and isinstance(ff, dict) and "expected" in ff:
        args = ff.get("args") or ()
        arg_str = ", ".join(
            f"{p}={format_value(a, language)}" for p, a in zip(task.params, args)
        )
        expected_str = format_value(ff["expected"], language)
        actual_val = ff["actual"] if "actual" in ff else ff.get("got", ff.get("output"))
        actual_str = format_value(actual_val, language)
        return (
            f"Wrong output on public test `solve({arg_str})`:\n"
            f"- Expected: `{expected_str}`\n"
            f"- Actual:   `{actual_str}`"
        )

    if etype or emsg:
        header = f"{etype}: {emsg}" if (etype and emsg and not emsg.startswith(etype)) else (emsg or etype)
        if isinstance(ff, dict) and ff.get("args") is not None:
            args = ff["args"]
            arg_str = ", ".join(
                f"{p}={format_value(a, language)}"
                for p, a in zip(task.params, args)
            )
            return f"Failed on public test `solve({arg_str})` with error:\n`{header}`"
        return f"Failed with interpreter error:\n`{header}`"

    return (
        f"Failed public tests ({public_eval.get('num_passed', 0)}/"
        f"{public_eval.get('num_total', len(task.public_tests))} passed). "
        "Please carefully review the specification and fix all errors."
    )


def _compact_eval_detail(eval_bundle: dict[str, Any]) -> dict[str, Any]:
    comb = eval_bundle["combined_eval"]
    pub = eval_bundle["public_eval"]
    return _json_safe(
        {
            "error_type": comb.get("error_type") or "",
            "error_message": comb.get("error_message") or "",
            "first_failure": comb.get("first_failure"),
            "public_first_failure": pub.get("first_failure"),
        }
    )


def load_jsonl_records(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    records: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                records.append(json.loads(s))
    return records


def _append_jsonl_atomic(
    path: Path,
    record: dict[str, Any],
    lock: threading.Lock,
) -> None:
    line = json.dumps(_json_safe(record, max_str_len=200_000, max_items=512), ensure_ascii=False) + "\n"
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())


def _coerce_job(item: EvalJob | dict[str, Any]) -> EvalJob:
    if isinstance(item, EvalJob):
        return item
    return EvalJob(
        model=str(item["model"]),
        effort=str(item["effort"]),
        language=str(item["language"]),
        task_id=str(item["task_id"]),
        condition=str(item.get("condition", "spec_only")),
    )


def run_experiment_jobs(
    jobs: list[EvalJob | dict[str, Any]],
    output_path: str | Path,
    *,
    agy_concurrency: int = 4,
    codex_concurrency: int = 4,
    timeout: int = 180,
    max_retries: int = 3,
    model_caller: ModelCallerFn | None = None,
    evaluator_fn: EvaluatorFn | None = None,
    progress_callback: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run single-turn evaluation jobs in parallel with per-provider throttling and JSONL resume."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    coerced_jobs = [_coerce_job(j) for j in jobs]
    existing_records = load_jsonl_records(out_path)
    completed_by_key: dict[str, dict[str, Any]] = {}
    for rec in existing_records:
        k = rec.get("key") or make_job_key(
            rec["model"],
            rec["effort"],
            rec["language"],
            rec.get("condition", "spec_only"),
            rec["task_id"],
        )
        completed_by_key[k] = rec

    pending_jobs = [j for j in coerced_jobs if j.key not in completed_by_key]
    total_jobs = len(coerced_jobs)
    done_count = total_jobs - len(pending_jobs)

    if not pending_jobs:
        return [completed_by_key[j.key] for j in coerced_jobs if j.key in completed_by_key]

    caller = model_caller or call_model
    provider_sems: dict[str, threading.Semaphore] = {
        "agy": threading.Semaphore(max(1, agy_concurrency)),
        "codex": threading.Semaphore(max(1, codex_concurrency)),
    }
    write_lock = threading.Lock()
    progress_lock = threading.Lock()

    def _run_one(job: EvalJob) -> dict[str, Any]:
        spec = get_model_spec(job.model, job.effort)
        provider = spec["provider"]
        task = TASKS_BY_ID[job.task_id]
        prompt = build_prompt(task, job.language, condition=job.condition)

        sem = provider_sems[provider]
        with sem:
            resp = caller(
                job.model,
                job.effort,
                prompt,
                timeout=timeout,
                max_retries=max_retries,
            )

        code = extract_code(resp.text, job.language) if resp.ok else ""
        ev = evaluate_solution(
            task=task,
            language=job.language,
            code=code,
            api_ok=resp.ok,
            evaluator_fn=evaluator_fn,
        )
        err_cls = ev["error_classification"]

        record: dict[str, Any] = {
            "key": job.key,
            "timestamp": time.time(),
            "model": job.model,
            "lab": spec["lab"],
            "model_tier": spec["tier"],
            "provider": provider,
            "effort": job.effort,
            "language": job.language,
            "condition": job.condition,
            "task_id": task.id,
            "task_tier": task.tier,
            "public_passed": ev["public_passed"],
            "hidden_passed": ev["hidden_passed"],
            "all_passed": ev["all_passed"],
            "public_num_passed": ev["public_num_passed"],
            "public_num_total": ev["public_num_total"],
            "hidden_num_passed": ev["hidden_num_passed"],
            "hidden_num_total": ev["hidden_num_total"],
            "num_passed": ev["num_passed"],
            "num_total": ev["num_total"],
            "error_category": err_cls["category"],
            "error_primary_subtype": err_cls["primary_subtype"],
            "error_subtypes": err_cls["subtypes"],
            "error_classification": err_cls,
            "code": code,
            "api_ok": resp.ok,
            "api_error": resp.error,
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "thinking_tokens": resp.thinking_tokens,
            "duration_seconds": resp.duration_seconds,
            "used_tools": resp.used_tools,
            "raw_meta": resp.raw_meta,
            "eval_detail": _compact_eval_detail(ev),
        }
        _append_jsonl_atomic(out_path, record, write_lock)
        return record

    agy_jobs = [j for j in pending_jobs if get_model_spec(j.model, j.effort)["provider"] == "agy"]
    codex_jobs = [j for j in pending_jobs if get_model_spec(j.model, j.effort)["provider"] == "codex"]

    with (
        ThreadPoolExecutor(max_workers=max(1, agy_concurrency)) as agy_exec,
        ThreadPoolExecutor(max_workers=max(1, codex_concurrency)) as codex_exec,
    ):
        future_map = {}
        for job in agy_jobs:
            future_map[agy_exec.submit(_run_one, job)] = job
        for job in codex_jobs:
            future_map[codex_exec.submit(_run_one, job)] = job
        for fut in as_completed(future_map):
            rec = fut.result()
            completed_by_key[rec["key"]] = rec
            if progress_callback is not None:
                with progress_lock:
                    done_count += 1
                    progress_callback(done_count, total_jobs, rec)

    return [completed_by_key[j.key] for j in coerced_jobs if j.key in completed_by_key]


def run_feedback_experiment(
    turn1_records: list[dict[str, Any]] | str | Path,
    output_path: str | Path,
    *,
    models: list[str] | set[str] | None = None,
    languages: list[str] | set[str] | None = None,
    max_repair_turns: int = 2,
    agy_concurrency: int = 4,
    codex_concurrency: int = 4,
    timeout: int = 180,
    max_retries: int = 3,
    model_caller: ModelCallerFn | None = None,
    evaluator_fn: EvaluatorFn | None = None,
    progress_callback: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run iterative Turn 1 -> Turn 2 -> Turn 3 repair using ONLY public test / interpreter feedback.

    Hidden test cases are NEVER disclosed to the model. Repair stops early as soon as
    `public_passed` becomes True, while final accuracy is scored on all (public + hidden) tests.
    """
    if isinstance(turn1_records, (str, Path)):
        base_rows = load_jsonl_records(turn1_records)
    else:
        base_rows = list(turn1_records)

    model_filter = set(models) if models is not None else None
    lang_filter = set(languages) if languages is not None else None

    failed_t1: list[dict[str, Any]] = []
    for row in base_rows:
        if row.get("all_passed"):
            continue
        if model_filter is not None and row["model"] not in model_filter:
            continue
        if lang_filter is not None and row["language"] not in lang_filter:
            continue
        failed_t1.append(row)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing_rows = load_jsonl_records(out_path)
    completed_by_key: dict[str, dict[str, Any]] = {}
    for rec in existing_rows:
        k = rec.get("key") or make_feedback_key(
            rec["model"],
            rec.get("effort", "medium"),
            rec["language"],
            rec.get("condition", "spec_only"),
            rec["task_id"],
        )
        completed_by_key[k] = rec

    pending: list[tuple[str, dict[str, Any]]] = []
    for row in failed_t1:
        k = make_feedback_key(
            row["model"],
            row.get("effort", "medium"),
            row["language"],
            row.get("condition", "spec_only"),
            row["task_id"],
        )
        if k not in completed_by_key:
            pending.append((k, row))

    total_items = len(failed_t1)
    done_count = total_items - len(pending)

    if not pending:
        return list(completed_by_key.values())

    caller = model_caller or call_model
    provider_sems: dict[str, threading.Semaphore] = {
        "agy": threading.Semaphore(max(1, agy_concurrency)),
        "codex": threading.Semaphore(max(1, codex_concurrency)),
    }
    write_lock = threading.Lock()
    progress_lock = threading.Lock()

    def _run_repair_chain(fb_key: str, t1: dict[str, Any]) -> dict[str, Any]:
        model = str(t1["model"])
        effort = str(t1.get("effort", "medium"))
        language = str(t1["language"])
        condition = str(t1.get("condition", "spec_only"))
        task_id = str(t1["task_id"])
        task = TASKS_BY_ID[task_id]
        spec = get_model_spec(model, effort)
        provider = spec["provider"]

        t1_pub_passed = bool(t1.get("public_passed", False))
        t1_all_passed = bool(t1.get("all_passed", False))
        prev_code = str(t1.get("code") or "")

        turns: list[dict[str, Any]] = []
        final_pub = t1_pub_passed
        final_hid = bool(t1.get("hidden_passed", False))
        final_all = t1_all_passed
        stopped_reason = "completed_max_turns"

        # If Turn 1 already passed ALL public tests (failed only hidden tests),
        # there is no public failure to feed back — do NOT leak hidden tests!
        if t1_pub_passed:
            stopped_reason = "public_passed_on_t1"
        else:
            # Re-evaluate Turn 1 on public tests to generate clean, strictly public feedback.
            t1_ev = evaluate_solution(
                task=task,
                language=language,
                code=prev_code,
                api_ok=bool(t1.get("api_ok", True)),
                evaluator_fn=evaluator_fn,
            )
            feedback_str = format_public_feedback(
                task, language, prev_code, t1_ev["public_eval"]
            )

            for repair_step in range(1, max_repair_turns + 1):
                turn_num = repair_step + 1
                repair_prompt = build_repair_prompt(
                    task=task,
                    language=language,
                    prev_code=prev_code,
                    feedback_str=feedback_str,
                    condition=condition,
                )

                sem = provider_sems[provider]
                with sem:
                    resp = caller(
                        model,
                        effort,
                        repair_prompt,
                        timeout=timeout,
                        max_retries=max_retries,
                    )

                new_code = extract_code(resp.text, language) if resp.ok else ""
                ev = evaluate_solution(
                    task=task,
                    language=language,
                    code=new_code,
                    api_ok=resp.ok,
                    evaluator_fn=evaluator_fn,
                )
                err_cls = ev["error_classification"]

                turn_record: dict[str, Any] = {
                    "turn": turn_num,
                    "public_passed": ev["public_passed"],
                    "hidden_passed": ev["hidden_passed"],
                    "all_passed": ev["all_passed"],
                    "public_num_passed": ev["public_num_passed"],
                    "public_num_total": ev["public_num_total"],
                    "hidden_num_passed": ev["hidden_num_passed"],
                    "hidden_num_total": ev["hidden_num_total"],
                    "num_passed": ev["num_passed"],
                    "num_total": ev["num_total"],
                    "error_category": err_cls["category"],
                    "error_primary_subtype": err_cls["primary_subtype"],
                    "error_subtypes": err_cls["subtypes"],
                    "error_classification": err_cls,
                    "feedback_given": feedback_str,
                    "code": new_code,
                    "api_ok": resp.ok,
                    "api_error": resp.error,
                    "input_tokens": resp.input_tokens,
                    "output_tokens": resp.output_tokens,
                    "thinking_tokens": resp.thinking_tokens,
                    "duration_seconds": resp.duration_seconds,
                    "used_tools": resp.used_tools,
                    "raw_meta": resp.raw_meta,
                    "eval_detail": _compact_eval_detail(ev),
                }
                turns.append(turn_record)

                final_pub = ev["public_passed"]
                final_hid = ev["hidden_passed"]
                final_all = ev["all_passed"]

                if ev["public_passed"]:
                    stopped_reason = f"public_passed_on_turn_{turn_num}"
                    break

                if new_code.strip():
                    prev_code = new_code
                feedback_str = format_public_feedback(
                    task, language, new_code, ev["public_eval"]
                )

        record: dict[str, Any] = {
            "key": fb_key,
            "timestamp": time.time(),
            "model": model,
            "lab": spec["lab"],
            "model_tier": spec["tier"],
            "provider": provider,
            "effort": effort,
            "language": language,
            "condition": condition,
            "task_id": task.id,
            "task_tier": task.tier,
            "t1_public_passed": t1_pub_passed,
            "t1_all_passed": t1_all_passed,
            "t1_error_category": t1.get("error_category", ""),
            "t1_error_primary_subtype": t1.get("error_primary_subtype", ""),
            "final_public_passed": final_pub,
            "final_hidden_passed": final_hid,
            "final_all_passed": final_all,
            "stopped_reason": stopped_reason,
            "turns": turns,
        }
        _append_jsonl_atomic(out_path, record, write_lock)
        return record

    agy_pending = [(k, row) for (k, row) in pending if get_model_spec(str(row["model"]), str(row.get("effort", "medium")))["provider"] == "agy"]
    codex_pending = [(k, row) for (k, row) in pending if get_model_spec(str(row["model"]), str(row.get("effort", "medium")))["provider"] == "codex"]

    with (
        ThreadPoolExecutor(max_workers=max(1, agy_concurrency)) as agy_exec,
        ThreadPoolExecutor(max_workers=max(1, codex_concurrency)) as codex_exec,
    ):
        future_map = {}
        for k, row in agy_pending:
            future_map[agy_exec.submit(_run_repair_chain, k, row)] = k
        for k, row in codex_pending:
            future_map[codex_exec.submit(_run_repair_chain, k, row)] = k
        for fut in as_completed(future_map):
            rec = fut.result()
            completed_by_key[rec["key"]] = rec
            if progress_callback is not None:
                with progress_lock:
                    done_count += 1
                    progress_callback(done_count, total_items, rec)

    ordered_keys = [
        make_feedback_key(
            r["model"],
            r.get("effort", "medium"),
            r["language"],
            r.get("condition", "spec_only"),
            r["task_id"],
        )
        for r in failed_t1
    ]
    return [completed_by_key[k] for k in ordered_keys if k in completed_by_key]
