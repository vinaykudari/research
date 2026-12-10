"""Orchestrator for PotetoBench-30 research experiments (Pilot + Exp 1–5)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from benchmark.tasks import TASKS
from harness.backends import get_model_spec
from harness.runner import EvalJob, run_experiment_jobs, run_feedback_experiment

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

ALL_10_MODELS = [
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "gpt-6.2-sol",
    "gpt-6.1-terra",
    "gpt-6-sol",
    "gpt-6-luna",
    "gpt-5.6-luna",
]

EXP2_FEWSHOT_MODELS = [
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gpt-6.2-sol",
    "gpt-6-luna",
    "gpt-5.6-luna",
]

EXP3_LOW_MODELS = [
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
    "gpt-6.2-sol",
    "gpt-6-luna",
]

EXP3_HIGH_MODELS = [
    "gpt-6.2-sol",
    "gpt-6-luna",
    "gpt-5.6-luna",
]

EXP4_FEEDBACK_MODELS = [
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
    "gpt-6.2-sol",
    "gpt-6.1-terra",
    "gpt-6-sol",
    "gpt-6-luna",
    "gpt-5.6-luna",
]

EXP5_ISOLATION_MODELS = [
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gpt-6.2-sol",
    "gpt-6-luna",
    "gpt-5.6-luna",
]

EXP5_TASK_IDS = [
    # 7 Tier 1
    "t01_collatz_steps",
    "t02_fizzbuzz_list",
    "t03_digit_sum_even",
    "t06_count_primes",
    "t08_reverse_words",
    "t09_run_length_encode",
    "t10_power_mod_sum",
    # 7 Tier 2
    "t11_max_window_sum",
    "t12_merge_sorted",
    "t13_rotate_right",
    "t14_valid_brackets",
    "t15_caesar_cipher",
    "t17_top_k_frequent",
    "t20_group_anagram_sizes",
    # 6 Tier 3
    "t21_lis_length",
    "t23_eval_rpn",
    "t24_merge_intervals",
    "t26_spiral_order",
    "t28_bfs_shortest_path",
    "t29_longest_palindrome_substr",
]


def _filter_jobs(jobs: list[EvalJob], provider: str) -> list[EvalJob]:
    if provider == "all":
        return jobs
    return [j for j in jobs if get_model_spec(j.model, j.effort)["provider"] == provider]


def make_printer(stage_name: str, start_ts: float):
    def _cb(done: int, total: int, rec: dict) -> None:
        elapsed = time.time() - start_ts
        status = "PASS" if rec.get("all_passed", rec.get("final_all_passed")) else rec.get(
            "error_category", rec.get("stopped_reason", "FAIL")
        )
        sub = rec.get("error_primary_subtype", "")
        model = rec.get("model", "")
        lang = rec.get("language", "")
        eff = rec.get("effort", "")
        tid = rec.get("task_id", "")
        tools = " [TOOLS!]" if rec.get("used_tools") else ""
        print(
            f"[{stage_name}] {done:4d}/{total:<4d} ({elapsed:6.1f}s) "
            f"{model:<18s} {eff:<6s} {lang:<26s} {tid:<28s} -> {status} ({sub}){tools}",
            flush=True,
        )
    return _cb


def run_exp1(agy_conc: int, codex_conc: int, provider: str = "all") -> None:
    jobs = _filter_jobs(
        [
            EvalJob(model=m, effort="medium", language=lang, task_id=t.id, condition="spec_only")
            for t in TASKS
            for lang in ["python", "potetolang", "potetothon"]
            for m in ALL_10_MODELS
        ],
        provider,
    )
    t0 = time.time()
    print(f"Starting Exp 1 (Main 0-shot spec, provider={provider}): {len(jobs)} total jobs", flush=True)
    run_experiment_jobs(
        jobs,
        RESULTS_DIR / "exp1_main.jsonl",
        agy_concurrency=agy_conc,
        codex_concurrency=codex_conc,
        timeout=120,
        progress_callback=make_printer("EXP1", t0),
    )


def run_exp2(agy_conc: int, codex_conc: int, provider: str = "all") -> None:
    jobs = _filter_jobs(
        [
            EvalJob(model=m, effort="medium", language=lang, task_id=t.id, condition="spec_plus_3shot")
            for t in TASKS
            for lang in ["potetolang", "potetothon"]
            for m in EXP2_FEWSHOT_MODELS
        ],
        provider,
    )
    t0 = time.time()
    print(f"Starting Exp 2 (3-shot worked examples, provider={provider}): {len(jobs)} total jobs", flush=True)
    run_experiment_jobs(
        jobs,
        RESULTS_DIR / "exp2_fewshot.jsonl",
        agy_concurrency=agy_conc,
        codex_concurrency=codex_conc,
        timeout=120,
        progress_callback=make_printer("EXP2", t0),
    )


def run_exp3(agy_conc: int, codex_conc: int, provider: str = "all") -> None:
    jobs = _filter_jobs(
        [
            EvalJob(model=m, effort="low", language=lang, task_id=t.id, condition="spec_only")
            for t in TASKS
            for lang in ["python", "potetolang", "potetothon"]
            for m in EXP3_LOW_MODELS
        ]
        + [
            EvalJob(model=m, effort="high", language=lang, task_id=t.id, condition="spec_only")
            for t in TASKS
            for lang in ["potetolang", "potetothon"]
            for m in EXP3_HIGH_MODELS
        ],
        provider,
    )
    t0 = time.time()
    print(f"Starting Exp 3 (Effort low+high, provider={provider}): {len(jobs)} total jobs", flush=True)
    run_experiment_jobs(
        jobs,
        RESULTS_DIR / "exp3_effort.jsonl",
        agy_concurrency=agy_conc,
        codex_concurrency=codex_conc,
        timeout=200,
        progress_callback=make_printer("EXP3", t0),
    )


def run_exp4(agy_conc: int, codex_conc: int, provider: str = "all") -> None:
    models = EXP4_FEEDBACK_MODELS if provider == "all" else [
        m for m in EXP4_FEEDBACK_MODELS if get_model_spec(m, "medium")["provider"] == provider
    ]
    t0 = time.time()
    print(f"Starting Exp 4 (Closed-loop feedback Turn 1->2->3, provider={provider})", flush=True)
    run_feedback_experiment(
        turn1_records=RESULTS_DIR / "exp1_main.jsonl",
        output_path=RESULTS_DIR / "exp4_feedback.jsonl",
        models=models,
        languages=["potetolang", "potetothon"],
        max_repair_turns=2,
        agy_concurrency=agy_conc,
        codex_concurrency=codex_conc,
        timeout=120,
        progress_callback=make_printer("EXP4", t0),
    )


def run_exp5(agy_conc: int, codex_conc: int, provider: str = "all") -> None:
    jobs = _filter_jobs(
        [
            EvalJob(model=m, effort="medium", language=lang, task_id=tid, condition="spec_only")
            for tid in EXP5_TASK_IDS
            for lang in ["potetothon_syntax_only", "potetothon_semantics_only"]
            for m in EXP5_ISOLATION_MODELS
        ],
        provider,
    )
    t0 = time.time()
    print(f"Starting Exp 5 (PotetoThon rule isolation, provider={provider}): {len(jobs)} total jobs", flush=True)
    run_experiment_jobs(
        jobs,
        RESULTS_DIR / "exp5_rule_ablation.jsonl",
        agy_concurrency=agy_conc,
        codex_concurrency=codex_conc,
        timeout=120,
        progress_callback=make_printer("EXP5", t0),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PotetoBench-30 research experiments")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["exp1", "exp2", "exp3", "exp4", "exp5", "agy_ablations", "codex_ablations", "all"],
    )
    parser.add_argument("--provider", default="all", choices=["all", "agy", "codex"])
    parser.add_argument("--agy-concurrency", type=int, default=10)
    parser.add_argument("--codex-concurrency", type=int, default=10)
    args = parser.parse_args()

    if args.stage == "exp1":
        run_exp1(args.agy_concurrency, args.codex_concurrency, args.provider)
    elif args.stage == "exp2":
        run_exp2(args.agy_concurrency, args.codex_concurrency, args.provider)
    elif args.stage == "exp3":
        run_exp3(args.agy_concurrency, args.codex_concurrency, args.provider)
    elif args.stage == "exp4":
        run_exp4(args.agy_concurrency, args.codex_concurrency, args.provider)
    elif args.stage == "exp5":
        run_exp5(args.agy_concurrency, args.codex_concurrency, args.provider)
    elif args.stage == "agy_ablations":
        run_exp2(args.agy_concurrency, args.codex_concurrency, "agy")
        run_exp3(args.agy_concurrency, args.codex_concurrency, "agy")
        run_exp4(args.agy_concurrency, args.codex_concurrency, "agy")
        run_exp5(args.agy_concurrency, args.codex_concurrency, "agy")
    elif args.stage == "codex_ablations":
        run_exp2(args.agy_concurrency, args.codex_concurrency, "codex")
        run_exp3(args.agy_concurrency, args.codex_concurrency, "codex")
        run_exp4(args.agy_concurrency, args.codex_concurrency, "codex")
        run_exp5(args.agy_concurrency, args.codex_concurrency, "codex")
    elif args.stage == "all":
        run_exp1(args.agy_concurrency, args.codex_concurrency, args.provider)
        run_exp2(args.agy_concurrency, args.codex_concurrency, args.provider)
        run_exp3(args.agy_concurrency, args.codex_concurrency, args.provider)
        run_exp4(args.agy_concurrency, args.codex_concurrency, args.provider)
        run_exp5(args.agy_concurrency, args.codex_concurrency, args.provider)


if __name__ == "__main__":
    main()
