#!/usr/bin/env python3
"""Publication-grade statistical analysis for Study 03 (Real-World OOD Languages & ApexReal-Bench).

Loads all Study 03 JSONL checkpoints, deduplicates per (model, effort, track, task_id),
computes Wilson 95% CIs, exact McNemar paired accuracy tests, paired Wilcoxon signed-rank
token efficiency tests (on output_tokens for cross-lab comparability), error taxonomies,
and writes `results/study3_summary.json`.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scipy import stats as sp_stats

STUDY_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = STUDY_ROOT / "results"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return float(sp_stats.binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)


def paired_wilcoxon_p(xs: list[float], ys: list[float]) -> float | None:
    diffs = [x - y for x, y in zip(xs, ys) if x != y]
    if len(diffs) < 3:
        return None
    try:
        res = sp_stats.wilcoxon(diffs, alternative="two-sided")
        return float(res.pvalue)
    except ValueError:
        return None


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def dedup_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    latest: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for r in rows:
        key = (r["model"], r["effort"], r["track"], r["task_id"])
        prev = latest.get(key)
        if prev is None or r.get("api_ok") or not prev.get("api_ok"):
            latest[key] = r
    return list(latest.values())


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    lo, hi = wilson_ci(passed, n)
    api_ok_rows = [r for r in rows if r.get("api_ok")]
    passed_rows = [r for r in rows if r["passed"]]
    out_all = [r["output_tokens"] for r in api_ok_rows if r.get("output_tokens", 0) > 0]
    out_pass = [r["output_tokens"] for r in passed_rows if r.get("output_tokens", 0) > 0]
    thk_pass = [r["thinking_tokens"] for r in passed_rows if r.get("thinking_tokens", 0) > 0]
    dur_all = [r["duration_seconds"] for r in rows if r.get("duration_seconds", 0) > 0]
    errs = Counter(
        (r.get("error_type") or "Unknown") for r in rows if not r["passed"]
    )
    return {
        "passed": passed,
        "total": n,
        "pass_rate": round(passed / n, 4) if n else 0.0,
        "wilson_ci_95": [round(lo, 4), round(hi, 4)],
        "median_output_tokens_passed": int(round(statistics.median(out_pass))) if out_pass else 0,
        "max_output_tokens_passed": max(out_pass) if out_pass else 0,
        "median_output_tokens_api_ok": int(round(statistics.median(out_all))) if out_all else 0,
        "median_thinking_tokens_passed": int(round(statistics.median(thk_pass))) if thk_pass else 0,
        "median_duration_sec": round(statistics.median(dur_all), 2) if dur_all else 0.0,
        "used_tools_violations": sum(1 for r in rows if r.get("used_tools")),
        "errors": dict(errs),
    }


def main() -> None:
    screening_files = [
        "r1_screening.jsonl",
        "r2_screening.jsonl",
        "r3_zk.jsonl",
        "r3_mpc.jsonl",
        "r3_hard.jsonl",
        "r3_tile.jsonl",
    ]
    screening_raw: list[dict[str, Any]] = []
    for fn in screening_files:
        screening_raw.extend(load_jsonl(RESULTS_DIR / fn))
    screening_rows = dedup_rows(screening_raw)

    apex_rows = dedup_rows(load_jsonl(RESULTS_DIR / "apex_crosslab.jsonl"))
    py_rows = dedup_rows(load_jsonl(RESULTS_DIR / "apex_python_control.jsonl"))

    all_rows = screening_rows + apex_rows + py_rows
    total_tool_violations = sum(1 for r in all_rows if r.get("used_tools"))

    # 1. Screening ladder by (model:effort, track)
    scr_by_mt: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in screening_rows:
        me = f"{r['model']}:{r['effort']}"
        scr_by_mt[me][r["track"]].append(r)

    screening_summary: dict[str, Any] = {}
    for me, track_map in sorted(scr_by_mt.items()):
        all_me = [r for grp in track_map.values() for r in grp]
        screening_summary[me] = {
            "overall": summarize_group(all_me),
            "by_track": {tr: summarize_group(grp) for tr, grp in sorted(track_map.items())},
        }

    # 2. ApexReal-Bench cross-lab leaderboard
    apex_by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    apex_by_mt: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    apex_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in apex_rows:
        me = f"{r['model']}:{r['effort']}"
        apex_by_model[me].append(r)
        apex_by_mt[me][r["track"]].append(r)
        apex_by_task[r["task_id"]].append(r)

    apex_leaderboard: dict[str, Any] = {}
    for me, grp in sorted(
        apex_by_model.items(),
        key=lambda kv: (len(kv[1]) == 24, sum(1 for r in kv[1] if r["passed"]) / max(1, len(kv[1]))),
        reverse=True,
    ):
        synth12 = [r for r in grp if r["track"] in ("apex_q_synth", "apex_mpc_synth")]
        apex_leaderboard[me] = {
            "lab": grp[0]["lab"],
            "complete_24": len(grp) == 24,
            "overall": summarize_group(grp),
            "non_decomp_synth_12": summarize_group(synth12),
            "by_pillar": {tr: summarize_group(tgrp) for tr, tgrp in sorted(apex_by_mt[me].items())},
        }

    # 3. Per-task hardness across the 4 complete 24/24 models
    complete_models = [me for me, info in apex_leaderboard.items() if info["complete_24"]]
    task_hardness: dict[str, Any] = {}
    for tid, trows in sorted(apex_by_task.items()):
        c_rows = [r for r in trows if f"{r['model']}:{r['effort']}" in complete_models]
        task_hardness[tid] = {
            "track": trows[0]["track"],
            "passed_complete_models": sum(1 for r in c_rows if r["passed"]),
            "total_complete_models": len(c_rows),
            "per_model": {
                f"{r['model']}:{r['effort']}": {
                    "passed": r["passed"],
                    "error_type": r.get("error_type"),
                    "output_tokens": r.get("output_tokens", 0),
                    "duration_seconds": r.get("duration_seconds", 0.0),
                }
                for r in sorted(trows, key=lambda x: f"{x['model']}:{x['effort']}")
            },
        }

    # 4. Pairwise McNemar & Wilcoxon across the 4 complete models on ApexReal-Bench
    pairwise_tests: dict[str, Any] = {}
    idx_map = {
        (f"{r['model']}:{r['effort']}", r["task_id"]): r for r in apex_rows
    }
    all_apex_tids = sorted(apex_by_task.keys())
    for i in range(len(complete_models)):
        for j in range(i + 1, len(complete_models)):
            m1, m2 = complete_models[i], complete_models[j]
            b = c = 0
            tok1_both: list[float] = []
            tok2_both: list[float] = []
            for tid in all_apex_tids:
                r1 = idx_map.get((m1, tid))
                r2 = idx_map.get((m2, tid))
                if not r1 or not r2:
                    continue
                if r1["passed"] and not r2["passed"]:
                    b += 1
                elif r2["passed"] and not r1["passed"]:
                    c += 1
                if r1["passed"] and r2["passed"] and r1["output_tokens"] > 0 and r2["output_tokens"] > 0:
                    tok1_both.append(float(r1["output_tokens"]))
                    tok2_both.append(float(r2["output_tokens"]))
            med_ratio = (
                round(statistics.median(tok2_both) / statistics.median(tok1_both), 2)
                if tok1_both and statistics.median(tok1_both) > 0
                else None
            )
            pairwise_tests[f"{m1} vs {m2}"] = {
                "m1_only_pass": b,
                "m2_only_pass": c,
                "mcnemar_exact_p": round(exact_mcnemar_p(b, c), 6),
                "both_passed_n": len(tok1_both),
                "m1_med_out_both_passed": int(round(statistics.median(tok1_both))) if tok1_both else 0,
                "m2_med_out_both_passed": int(round(statistics.median(tok2_both))) if tok2_both else 0,
                "token_ratio_m2_over_m1": med_ratio,
                "wilcoxon_p_output_tokens": (
                    round(p, 8) if (p := paired_wilcoxon_p(tok1_both, tok2_both)) is not None else None
                ),
            }

    # 5. Matched Python 3 control summary + OOD compute tax on matched tasks
    py_by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in py_rows:
        py_by_model[f"{r['model']}:{r['effort']}"].append(r)
    py_summary = {me: summarize_group(grp) for me, grp in sorted(py_by_model.items())}

    # Matched OOD vs Python compute ratio (matching py_ta01..06 -> ta01..06 and py_qta01..06 -> qta01..06)
    ood_vs_py: dict[str, Any] = {}
    for me, grp in sorted(py_by_model.items()):
        py_toks: list[float] = []
        ood_toks: list[float] = []
        ood_pass_matched = 0
        py_pass_matched = 0
        for pr in grp:
            base_tid = pr["task_id"][3:]  # strip "py_"
            # map py_ta02_bit_sort -> ta02_boustrophedon_bit_sort_crystal by prefix
            prefix = base_tid.split("_", 1)[0] + "_"
            ar = next(
                (r for (m, tid), r in idx_map.items() if m == me and tid.startswith(prefix)),
                None,
            )
            if ar is None:
                continue
            if pr["passed"]:
                py_pass_matched += 1
            if ar["passed"]:
                ood_pass_matched += 1
            if pr["passed"] and ar["passed"] and pr["output_tokens"] > 0 and ar["output_tokens"] > 0:
                py_toks.append(float(pr["output_tokens"]))
                ood_toks.append(float(ar["output_tokens"]))
        ood_vs_py[me] = {
            "matched_pairs": len(grp),
            "py_passed": py_pass_matched,
            "ood_passed": ood_pass_matched,
            "py_med_out_tokens": int(round(statistics.median(py_toks))) if py_toks else 0,
            "ood_med_out_tokens": int(round(statistics.median(ood_toks))) if ood_toks else 0,
            "ood_over_py_token_ratio": (
                round(statistics.median(ood_toks) / statistics.median(py_toks), 2)
                if py_toks and statistics.median(py_toks) > 0
                else None
            ),
            "wilcoxon_p": (
                round(p, 8) if (p := paired_wilcoxon_p(ood_toks, py_toks)) is not None else None
            ),
        }

    # 6. Global error taxonomy across ApexReal-Bench
    apex_errors = Counter((r.get("error_type") or "Unknown") for r in apex_rows if not r["passed"])

    summary = {
        "totals": {
            "screening_evals": len(screening_rows),
            "apex_crosslab_evals": len(apex_rows),
            "python_control_evals": len(py_rows),
            "grand_total_evals": len(all_rows),
            "used_tools_violations": total_tool_violations,
        },
        "screening_r1_r3": screening_summary,
        "apex_leaderboard": apex_leaderboard,
        "apex_complete_models": complete_models,
        "apex_pairwise_tests": pairwise_tests,
        "apex_task_hardness": task_hardness,
        "apex_error_taxonomy": dict(apex_errors),
        "python_controls": py_summary,
        "ood_vs_python_matched": ood_vs_py,
    }

    out_path = RESULTS_DIR / "study3_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} ({summary['totals']['grand_total_evals']} total unique evals, tool_violations={total_tool_violations})")
    print("\n--- ApexReal-Bench Leaderboard ---")
    for me, info in apex_leaderboard.items():
        ov = info["overall"]
        s12 = info["non_decomp_synth_12"]
        tag = "COMPLETE" if info["complete_24"] else f"PARTIAL({ov['total']}/24)"
        print(
            f"  {me:28s} [{tag:13s}] Overall: {ov['passed']:2d}/{ov['total']:2d} ({100*ov['pass_rate']:5.1f}%) "
            f"| Q+MPC Synth: {s12['passed']:2d}/{s12['total']:2d} ({100*s12['pass_rate']:5.1f}%) "
            f"| med_out(pass)={ov['median_output_tokens_passed']:6d}"
        )
    print("\n--- Matched Python 3 Controls ---")
    for me, info in ood_vs_py.items():
        print(
            f"  {me:28s} Py={info['py_passed']:2d}/{info['matched_pairs']} vs OOD={info['ood_passed']:2d}/{info['matched_pairs']} "
            f"| Py med_tok={info['py_med_out_tokens']:4d} vs OOD med_tok={info['ood_med_out_tokens']:5d} "
            f"({info['ood_over_py_token_ratio']}x, p={info['wilcoxon_p']})"
        )


if __name__ == "__main__":
    main()
