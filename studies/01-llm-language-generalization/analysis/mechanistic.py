"""Mechanistic code-strategy analysis for PotetoThon & PotetoLang generated programs.

Quantifies:
  1. Spontaneous Macro-Wrapping Compensation on PotetoThon:
     - `if not (...)` / `while not (...)` usage to neutralize Rule P2 without mental De Morgan's Law
     - `for ... in reversed(...)` usage to neutralize Rule P6
     - `.push()` / `.pop_back()` / `sorted(..., asc=True)` adoption for Rule P5
  2. Correlation between macro-wrapping and Pass@1 accuracy (Fisher exact / Mann-Whitney U)
  3. Token & latency cognitive compute tax across Exp 1, Exp 5 (Syntactic Speed-Bump Paradox), and Exp 6 (Tier-4 Stress Test)
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def analyze_potetothon_strategies(jsonl_path: Path) -> dict[str, Any]:
    rows = [json.loads(l) for l in jsonl_path.open("r", encoding="utf-8") if l.strip()]
    pt_rows = [r for r in rows if r.get("language") == "potetothon"]
    per_model = defaultdict(lambda: {
        "n": 0, "pass": 0,
        "total_conds": 0, "not_wrapped_conds": 0,
        "total_fors": 0, "reversed_fors": 0,
        "uses_push": 0, "uses_append": 0,
        "uses_asc_sort": 0, "uses_bare_sort": 0,
        "programs_with_not_macro": 0,
    })

    pass_not_ratios: list[float] = []
    fail_not_ratios: list[float] = []
    pass_rev_ratios: list[float] = []
    fail_rev_ratios: list[float] = []
    table_2x2_not = [[0, 0], [0, 0]]  # [uses_not_macro][passed]

    for r in pt_rows:
        m = r["model"]
        code = r.get("code") or ""
        passed = bool(r.get("all_passed"))
        d = per_model[m]
        d["n"] += 1
        d["pass"] += int(passed)

        cond_lines = re.findall(r"(?m)^\s*(?:if|elif|while)\s+(.+):\s*(?:#.*)?$", code)
        not_conds = [c for c in cond_lines if re.match(r"not\s*\(", c.strip()) or re.match(r"not\s+", c.strip())]
        d["total_conds"] += len(cond_lines)
        d["not_wrapped_conds"] += len(not_conds)
        has_not_macro = len(not_conds) > 0
        if has_not_macro:
            d["programs_with_not_macro"] += 1
        if cond_lines:
            ratio = len(not_conds) / len(cond_lines)
            (pass_not_ratios if passed else fail_not_ratios).append(ratio)
            table_2x2_not[int(has_not_macro)][int(passed)] += 1

        for_lines = re.findall(r"(?m)^\s*for\s+.+\s+in\s+(.+):\s*(?:#.*)?$", code)
        rev_fors = [f for f in for_lines if "reversed(" in f]
        d["total_fors"] += len(for_lines)
        d["reversed_fors"] += len(rev_fors)
        if for_lines:
            rratio = len(rev_fors) / len(for_lines)
            (pass_rev_ratios if passed else fail_rev_ratios).append(rratio)

        d["uses_push"] += len(re.findall(r"\.push\s*\(", code))
        d["uses_append"] += len(re.findall(r"\.append\s*\(", code))
        d["uses_asc_sort"] += len(re.findall(r"sorted\s*\([^)]*asc\s*=\s*True", code))
        d["uses_bare_sort"] += max(0, len(re.findall(r"sorted\s*\(", code)) - len(re.findall(r"sorted\s*\([^)]*asc\s*=", code)))

    model_summary = {}
    for m, d in sorted(per_model.items()):
        model_summary[m] = {
            "pass_rate": d["pass"] / max(d["n"], 1),
            "not_wrap_rate": d["not_wrapped_conds"] / max(d["total_conds"], 1),
            "programs_with_not_macro_rate": d["programs_with_not_macro"] / max(d["n"], 1),
            "reversed_for_rate": d["reversed_fors"] / max(d["total_fors"], 1),
            "push_vs_append": f"{d['uses_push']}:{d['uses_append']}",
            "asc_vs_bare_sort": f"{d['uses_asc_sort']}:{d['uses_bare_sort']}",
            "total_conds": d["total_conds"],
            "total_fors": d["total_fors"],
        }

    # Statistical tests
    mw_not = stats.mannwhitneyu(pass_not_ratios, fail_not_ratios, alternative="two-sided") if pass_not_ratios and fail_not_ratios else None
    mw_rev = stats.mannwhitneyu(pass_rev_ratios, fail_rev_ratios, alternative="two-sided") if pass_rev_ratios and fail_rev_ratios else None
    fisher_not = stats.fisher_exact([[table_2x2_not[1][1], table_2x2_not[1][0]], [table_2x2_not[0][1], table_2x2_not[0][0]]])

    return {
        "by_model": model_summary,
        "pass_vs_fail_not_wrap": {
            "mean_pass": float(np.mean(pass_not_ratios)) if pass_not_ratios else 0.0,
            "mean_fail": float(np.mean(fail_not_ratios)) if fail_not_ratios else 0.0,
            "mannwhitney_p": float(mw_not.pvalue) if mw_not else 1.0,
            "fisher_any_not_odds_ratio": float(fisher_not.statistic),
            "fisher_any_not_p": float(fisher_not.pvalue),
        },
        "pass_vs_fail_reversed_for": {
            "mean_pass": float(np.mean(pass_rev_ratios)) if pass_rev_ratios else 0.0,
            "mean_fail": float(np.mean(fail_rev_ratios)) if fail_rev_ratios else 0.0,
            "mannwhitney_p": float(mw_rev.pvalue) if mw_rev else 1.0,
        },
    }


def analyze_exp6_tier4(jsonl_path: Path) -> dict[str, Any]:
    if not jsonl_path.exists():
        return {}
    rows = [json.loads(l) for l in jsonl_path.open("r", encoding="utf-8") if l.strip()]
    by_lang = defaultdict(list)
    by_ml = defaultdict(list)
    for r in rows:
        by_lang[r["language"]].append(r)
        by_ml[(r["model"], r["language"])].append(r)

    summary = {"by_language": {}, "by_model_language": [], "paired_wilcoxon_thinking": {}}
    for lang, lst in sorted(by_lang.items()):
        summary["by_language"][lang] = {
            "passed": sum(int(r["all_passed"]) for r in lst),
            "total": len(lst),
            "pass_rate": sum(int(r["all_passed"]) for r in lst) / len(lst),
            "median_lines": float(np.median([len((r["code"] or "").splitlines()) for r in lst])),
            "median_thinking_tokens": float(np.median([r["thinking_tokens"] for r in lst])),
            "mean_thinking_tokens": float(np.mean([r["thinking_tokens"] for r in lst])),
            "median_output_tokens": float(np.median([r["output_tokens"] for r in lst])),
            "median_tokens_per_char": float(np.median([r["output_tokens"] / max(len(r["code"] or ""), 1) for r in lst])),
            "median_duration_s": float(np.median([r["duration_seconds"] for r in lst])),
        }
    for (m, lang), lst in sorted(by_ml.items()):
        summary["by_model_language"].append({
            "model": m,
            "language": lang,
            "passed": sum(int(r["all_passed"]) for r in lst),
            "total": len(lst),
            "median_lines": float(np.median([len((r["code"] or "").splitlines()) for r in lst])),
            "median_thinking_tokens": float(np.median([r["thinking_tokens"] for r in lst])),
            "median_output_tokens": float(np.median([r["output_tokens"] for r in lst])),
            "median_tokens_per_char": float(np.median([r["output_tokens"] / max(len(r["code"] or ""), 1) for r in lst])),
            "median_duration_s": float(np.median([r["duration_seconds"] for r in lst])),
        })

    # Paired Wilcoxon on thinking_tokens & tokens_per_char across (model, task_id)
    idx_map: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for r in rows:
        idx_map[(r["model"], r["task_id"])][r["language"]] = r
    complete_keys = [k for k, d in idx_map.items() if {"python", "potetolang", "potetothon"}.issubset(d.keys())]
    if complete_keys:
        for metric_name, fn in [
            ("thinking_tokens", lambda r: r["thinking_tokens"]),
            ("tokens_per_char", lambda r: r["output_tokens"] / max(len(r["code"] or ""), 1)),
            ("duration_seconds", lambda r: r["duration_seconds"]),
        ]:
            res = {}
            for a, b in [("potetothon", "python"), ("potetolang", "python"), ("potetothon", "potetolang")]:
                va = np.array([fn(idx_map[k][a]) for k in complete_keys], dtype=float)
                vb = np.array([fn(idx_map[k][b]) for k in complete_keys], dtype=float)
                st, pv = stats.wilcoxon(va, vb) if not np.all(va == vb) else (0.0, 1.0)
                res[f"{a}_vs_{b}"] = {
                    "n": len(complete_keys),
                    "median_a": float(np.median(va)),
                    "median_b": float(np.median(vb)),
                    "ratio": float(np.median(va) / max(np.median(vb), 1e-9)),
                    "wilcoxon_stat": float(st),
                    "p_value": float(pv),
                }
            summary["paired_wilcoxon_thinking"][metric_name] = res
    return summary


def main() -> None:
    out = {
        "potetothon_strategies_exp1": analyze_potetothon_strategies(RESULTS_DIR / "exp1_main.jsonl"),
        "exp6_tier4_stress": analyze_exp6_tier4(RESULTS_DIR / "exp6_tier4_stress.jsonl"),
    }
    out_path = RESULTS_DIR / "mechanistic_summary.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["potetothon_strategies_exp1"], indent=2))
    print("\n=== EXP6 PAIRED WILCOXON ===")
    print(json.dumps(out["exp6_tier4_stress"].get("paired_wilcoxon_thinking", {}), indent=2))


if __name__ == "__main__":
    main()
