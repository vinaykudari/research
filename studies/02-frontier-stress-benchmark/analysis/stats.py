"""Comprehensive statistical analysis for Study 02 (`FrontierLang-Bench`).

Reads all verified JSONL logs from `results/` and computes:
  1. Iterative 4-round screening ladder on `gemini-4-neon:medium` (18 candidate suites, 10 languages).
  2. Cross-lab `FrontierLang-Bench` leaderboard (Pass@1, Wilson 95% CIs, per-pillar breakdown,
     token efficiency, zero-tool verification) across Google, Anthropic, and OpenAI models.
  3. Exact pairwise statistical tests: exact McNemar tests, paired Wilcoxon signed-rank tests
     for cross-lab compute efficiency and OOD-vs-Python Cognitive Compute Tax.
  4. Reasoning-effort ablations (`low` vs `medium` vs `high`).
  5. Normalized failure taxonomy and per-task hardness matrix.
  6. `PotetoMarkov-Boss` apex stress probe summary + `mb02` unseen `N=64..127` generalization audit.

Writes machine-verified JSON summary to `results/study02_summary_stats.json`.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scipy import stats

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks.frontier_suite import FRONTIER_MANIFEST, PYTHON_CONTROL_TASKS
from languages import potetomarkov as pm

RESULTS_DIR = STUDY_ROOT / "results"
PILLARS = ["markov", "ca_sync", "grid2d", "deep_trace"]

CORE_MEDIUM_MODELS = [
    "gpt-6.2-astra",
    "gemini-4-carbon",
    "claude-opus-5-5",
    "gemini-4-neon",
    "gpt-6.2-sol",
    "gemini-4-hydrogen",
    "gpt-6-sol",
    "gpt-6.1-terra",
    "gpt-6-luna",
]

MODEL_META = {
    "gpt-6.2-astra": {"lab": "OpenAI", "tier": "Apex"},
    "gpt-6.2-sol": {"lab": "OpenAI", "tier": "Flagship"},
    "gpt-6.1-terra": {"lab": "OpenAI", "tier": "Mid"},
    "gpt-6-sol": {"lab": "OpenAI", "tier": "Mid"},
    "gpt-6-luna": {"lab": "OpenAI", "tier": "Compact"},
    "gemini-4-neon": {"lab": "Google", "tier": "Flagship"},
    "gemini-4-carbon": {"lab": "Google", "tier": "Mid"},
    "gemini-4-hydrogen": {"lab": "Google", "tier": "Compact"},
    "claude-opus-5-5": {"lab": "Anthropic", "tier": "Flagship"},
    "claude-sonnet-5-5": {"lab": "Anthropic", "tier": "Mid"},
}

SCREEN_LADDER_ORDER = [
    ("cand_c_array", "Round 1", "PotetoArray (Loop-free NumPy/APL)"),
    ("cand_a_stack", "Round 1", "PotetoStack (Postfix Dual-Stack)"),
    ("cand_b2_deep_synth", "Round 1", "PotetoThon-Deep Synth (Non-Local)"),
    ("cand_e_logic", "Round 1", "PotetoLogic (Pure SLD Unification)"),
    ("cand_b1_deep_trace", "Round 1", "PotetoThon-Deep Trace (25L)"),
    ("cand_d_active_induction", "Round 1", "Active REPL Induction (10-Probe)"),
    ("cand_g_reversible", "Round 2", "PotetoReversible (Janus + Uncall)"),
    ("cand_f_grid2d_trace", "Round 2", "PotetoGrid2D Trace (16x32 Torus)"),
    ("cand_h_markov", "Round 2", "PotetoMarkov Base (Priority Rewrite)"),
    ("cand_f_grid2d_synth", "Round 2", "PotetoGrid2D Synth (2D Spatial)"),
    ("cand_i_deep_trace_xl", "Round 2", "PotetoThon-Deep-XL (73L, ~1.3k steps)"),
    ("cand_m_subleq", "Round 3", "PotetoSubleq (1-Instr Self-Mod OISC)"),
    ("cand_l_reversible_hard", "Round 3", "PotetoReversible-Hard (Bennett DP/BFS)"),
    ("cand_k_markov_hard", "Round 3", "PotetoMarkov-Hard (Bin Mul/Div/Sort)"),
    ("cand_j_grid2d_hard", "Round 3", "PotetoGrid2D-Hard (BFS/Knapsack/Life)"),
    ("cand_s_fractran", "Round 4", "PotetoFractran (Priority Multiset)"),
    ("cand_n_ca1d", "Round 4", "PotetoCA (1D Lockstep Parallel CA)"),
    ("cand_r_ca_sync", "Round 4", "PotetoCA-Sync (FSSP / Prime / RT a^nb^nc^n)"),
    ("cand_p_grid2d_ultra", "Round 4", "PotetoGrid2D-Ultra (Dijkstra/N-Queens)"),
    ("cand_q_deep_trace_xxl", "Round 4", "PotetoThon-Deep-XXL (108L, ~3.5k steps)"),
    ("cand_o_markov_ultra", "Round 4", "PotetoMarkov-Ultra (LexSort/BinInfix)"),
    ("cand_t_markov_boss", "Boss", "PotetoMarkov-Boss (143-303 Rules)"),
]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    return float(stats.binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)


def safe_wilcoxon(x: list[float], y: list[float]) -> dict[str, Any]:
    diffs = [a - b for a, b in zip(x, y)]
    nonzero = [d for d in diffs if d != 0]
    if len(nonzero) < 3:
        return {"n": len(x), "n_nonzero": len(nonzero), "statistic": None, "p_value": 1.0}
    res = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
    return {
        "n": len(x),
        "n_nonzero": len(nonzero),
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
    }


def median_iqr(vals: list[float | int]) -> dict[str, float]:
    if not vals:
        return {"median": 0.0, "q25": 0.0, "q75": 0.0, "mean": 0.0, "max": 0.0, "min": 0.0}
    s = sorted(float(v) for v in vals)
    n = len(s)
    med = float(statistics.median(s))
    q25 = float(s[max(0, int(0.25 * (n - 1)))])
    q75 = float(s[min(n - 1, int(0.75 * (n - 1)))])
    return {
        "median": round(med, 2),
        "q25": round(q25, 2),
        "q75": round(q75, 2),
        "mean": round(sum(s) / n, 2),
        "min": round(s[0], 2),
        "max": round(s[-1], 2),
    }


def normalize_error(rec: dict[str, Any]) -> str:
    if rec.get("passed"):
        return "Pass"
    et = rec.get("error_type")
    if et in (None, "", "None", "WrongAnswer"):
        if rec.get("pillar") == "deep_trace" or rec.get("kind") == "trace":
            return "WrongTraceOutput"
        return "WrongAnswer_Or_Stalled"
    if et in ("WrongTraceOutput", "OutputParseError"):
        return "WrongTraceOutput"
    if et in ("PotetoMarkovLengthError", "PotetoMarkovStepLimitError", "PotetoGridStepLimitError", "PotetoCAStepLimitError", "TimeoutError"):
        return "StepOrLengthOverflow"
    if et in ("PotetoGridStackError", "PotetoGridInputError", "PotetoGridRuntimeError"):
        return "GridRuntime_StackOrInput"
    if et in ("DidNotFire", "DesynchronizedFire"):
        return "CA_SyncFailure"
    if "ParseError" in str(et) or "SyntaxError" in str(et):
        return "Syntax_ParseError"
    return str(et)


def load_jsonl_latest(paths: list[Path], key_fn) -> dict[tuple, dict[str, Any]]:
    latest: dict[tuple, dict[str, Any]] = {}
    for p in paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("error_type") == "LLMCallError":
                    continue
                latest[key_fn(rec)] = rec
    return latest


def build_screening_ladder() -> list[dict[str, Any]]:
    files = [
        RESULTS_DIR / "round1_neon_screen.jsonl",
        RESULTS_DIR / "round1_neon_screen_d.jsonl",
        RESULTS_DIR / "round2_neon_g.jsonl",
        RESULTS_DIR / "round2_neon_hi.jsonl",
        RESULTS_DIR / "round2_neon_f.jsonl",
        RESULTS_DIR / "round3_neon_l.jsonl",
        RESULTS_DIR / "round3_neon_k.jsonl",
        RESULTS_DIR / "round3_neon_jm.jsonl",
        RESULTS_DIR / "round4_neon_n.jsonl",
        RESULTS_DIR / "round4_neon_p.jsonl",
        RESULTS_DIR / "round4_neon_oq.jsonl",
        RESULTS_DIR / "round4_neon_r.jsonl",
        RESULTS_DIR / "round4_neon_s.jsonl",
        RESULTS_DIR / "round4_neon_sync05_hard.jsonl",
        RESULTS_DIR / "boss_markov_eval.jsonl",
    ]
    latest = load_jsonl_latest(
        files,
        lambda r: (r.get("candidate"), r.get("task_id"), r.get("model"), r.get("effort")),
    )
    by_cand: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (cand, tid, model, eff), rec in latest.items():
        if model == "gemini-4-neon" and eff == "medium":
            by_cand[cand].append(rec)

    ladder = []
    for cand_id, rnd, label in SCREEN_LADDER_ORDER:
        grp = by_cand.get(cand_id, [])
        if not grp:
            continue
        n = len(grp)
        k = sum(1 for r in grp if r.get("passed"))
        lo, hi = wilson_ci(k, n)
        thks = [int(r.get("thinking_tokens", 0)) for r in grp]
        outs = [int(r.get("output_tokens", 0)) for r in grp]
        durs = [float(r.get("duration_seconds", 0.0)) for r in grp]
        ladder.append({
            "candidate": cand_id,
            "round": rnd,
            "label": label,
            "passed": k,
            "total": n,
            "pass_rate": round(k / n, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "thinking_tokens": median_iqr(thks),
            "output_tokens": median_iqr(outs),
            "duration_s": median_iqr(durs),
            "used_tools": sum(1 for r in grp if r.get("used_tools")),
        })
    return ladder


def audit_mb02_generalization(boss_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Check whether mb02_binary_prime_factors solutions generalize beyond N=2..63 to N=64..127."""
    def prime_factors_bin(n: int) -> str:
        facs = []
        d = 2
        x = n
        while d * d <= x:
            while x % d == 0:
                facs.append(bin(d)[2:])
                x //= d
            d += 1
        if x > 1:
            facs.append(bin(x)[2:])
        return "*".join(facs)

    probe_ns = [64, 65, 67, 72, 77, 81, 91, 97, 100, 119, 121, 127]
    out: dict[str, Any] = {}
    for rec in boss_records:
        if rec.get("task_id") != "mb02_binary_prime_factors":
            continue
        code = rec.get("code") or ""
        n_rules = sum(1 for ln in code.splitlines() if "->" in ln)
        ok = 0
        fails = []
        for n in probe_ns:
            exp = prime_factors_bin(n)
            try:
                got = pm.run_markov(code, bin(n)[2:], max_steps=100_000, max_len=4_000)
                if got == exp:
                    ok += 1
                else:
                    fails.append({"n": n, "expected": exp, "actual": got[:30]})
            except Exception as exc:
                fails.append({"n": n, "error": type(exc).__name__})
        out[f"{rec['model']}:{rec['effort']}"] = {
            "official_passed": rec.get("passed"),
            "rule_count": n_rules,
            "unseen_64_127_passed": ok,
            "unseen_64_127_total": len(probe_ns),
            "sample_failures": fails[:3],
        }
    return out


def main() -> int:
    frontier_path = RESULTS_DIR / "frontier_eval.jsonl"
    latest = load_jsonl_latest(
        [frontier_path],
        lambda r: (r["pillar"], r["task_id"], r["model"], r["effort"]),
    )

    by_me: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for rec in latest.values():
        by_me[(rec["model"], rec["effort"])][rec["pillar"]].append(rec)

    # 1. Leaderboard across all (model, effort) configurations
    leaderboard = []
    for (model, effort), pmap in sorted(by_me.items()):
        ood_rows = [r for p in PILLARS for r in pmap.get(p, [])]
        py_rows = pmap.get("python_ctrl", [])
        n_ood = len(ood_rows)
        k_ood = sum(1 for r in ood_rows if r.get("passed"))
        lo, hi = wilson_ci(k_ood, n_ood)
        per_pillar = {}
        for p in PILLARS:
            grp = pmap.get(p, [])
            gp = sum(1 for r in grp if r.get("passed"))
            gn = len(grp)
            glo, ghi = wilson_ci(gp, gn)
            per_pillar[p] = {
                "passed": gp,
                "total": gn,
                "rate": round(gp / gn, 4) if gn else None,
                "ci95": [round(glo, 4), round(ghi, 4)] if gn else None,
                "output_tokens": median_iqr([int(r.get("output_tokens", 0)) for r in grp]),
                "thinking_tokens": median_iqr([int(r.get("thinking_tokens", 0)) for r in grp]),
            }
        meta = MODEL_META.get(model, {"lab": "Unknown", "tier": "Unknown"})
        py_summary = None
        if py_rows:
            pk = sum(1 for r in py_rows if r.get("passed"))
            pn = len(py_rows)
            plo, phi = wilson_ci(pk, pn)
            py_summary = {
                "passed": pk,
                "total": pn,
                "rate": round(pk / pn, 4),
                "ci95": [round(plo, 4), round(phi, 4)],
                "output_tokens": median_iqr([int(r.get("output_tokens", 0)) for r in py_rows]),
                "thinking_tokens": median_iqr([int(r.get("thinking_tokens", 0)) for r in py_rows]),
            }
        leaderboard.append({
            "model": model,
            "effort": effort,
            "key": f"{model}:{effort}",
            "lab": meta["lab"],
            "tier": meta["tier"],
            "complete_32": (n_ood == 32),
            "ood_passed": k_ood,
            "ood_total": n_ood,
            "ood_rate": round(k_ood / n_ood, 4) if n_ood else 0.0,
            "ood_ci95": [round(lo, 4), round(hi, 4)],
            "per_pillar": per_pillar,
            "ood_output_tokens": median_iqr([int(r.get("output_tokens", 0)) for r in ood_rows]),
            "ood_thinking_tokens": median_iqr([int(r.get("thinking_tokens", 0)) for r in ood_rows]),
            "ood_duration_s": median_iqr([float(r.get("duration_seconds", 0.0)) for r in ood_rows]),
            "python_ctrl": py_summary,
            "used_tools": sum(1 for r in ood_rows + py_rows if r.get("used_tools")),
        })
    leaderboard.sort(key=lambda x: (-int(x["complete_32"]), -x["ood_rate"], x["ood_output_tokens"]["median"]))

    # 2. Aggregate per-pillar difficulty across the 9 complete medium-effort core models
    pillar_difficulty = {}
    for p in PILLARS:
        rows = [
            r
            for m in CORE_MEDIUM_MODELS
            for r in by_me.get((m, "medium"), {}).get(p, [])
        ]
        k = sum(1 for r in rows if r.get("passed"))
        n = len(rows)
        lo, hi = wilson_ci(k, n)
        pillar_difficulty[p] = {
            "passed": k,
            "total": n,
            "rate": round(k / n, 4) if n else 0.0,
            "ci95": [round(lo, 4), round(hi, 4)],
            "output_tokens": median_iqr([int(r.get("output_tokens", 0)) for r in rows]),
        }

    # 3. Exact pairwise McNemar & Wilcoxon comparisons (key scientific contrasts)
    def paired_model_test(m1: str, e1: str, m2: str, e2: str, pillars: list[str] = PILLARS) -> dict[str, Any]:
        map1 = {(r["pillar"], r["task_id"]): r for p in pillars for r in by_me[(m1, e1)].get(p, [])}
        map2 = {(r["pillar"], r["task_id"]): r for p in pillars for r in by_me[(m2, e2)].get(p, [])}
        common = sorted(set(map1) & set(map2))
        b = sum(1 for k in common if map1[k]["passed"] and not map2[k]["passed"])
        c = sum(1 for k in common if not map1[k]["passed"] and map2[k]["passed"])
        both_pass = [k for k in common if map1[k]["passed"] and map2[k]["passed"]]
        out1 = [int(map1[k].get("output_tokens", 0)) for k in common]
        out2 = [int(map2[k].get("output_tokens", 0)) for k in common]
        ratios_all = [out1[i] / max(1, out2[i]) for i in range(len(common))]
        ratios_solved = [
            int(map1[k].get("output_tokens", 0)) / max(1, int(map2[k].get("output_tokens", 0)))
            for k in both_pass
        ]
        return {
            "a": f"{m1}:{e1}",
            "b": f"{m2}:{e2}",
            "pillars": pillars,
            "n_paired": len(common),
            "a_passed": sum(1 for k in common if map1[k]["passed"]),
            "b_passed": sum(1 for k in common if map2[k]["passed"]),
            "discordant_a_only": b,
            "discordant_b_only": c,
            "mcnemar_exact_p": round(exact_mcnemar_p(b, c), 6),
            "output_tokens_wilcoxon": safe_wilcoxon(out1, out2),
            "median_output_ratio_a_over_b_all": round(float(statistics.median(ratios_all)), 3) if ratios_all else None,
            "median_output_ratio_a_over_b_solved": round(float(statistics.median(ratios_solved)), 3) if ratios_solved else None,
        }

    pairwise_tests = {
        "carbon_med_vs_low": paired_model_test("gemini-4-carbon", "medium", "gemini-4-carbon", "low"),
        "sol62_high_vs_med": paired_model_test("gpt-6.2-sol", "high", "gpt-6.2-sol", "medium"),
        "sol62_high_vs_low": paired_model_test("gpt-6.2-sol", "high", "gpt-6.2-sol", "low"),
        "sol62_high_vs_med_grid2d": paired_model_test("gpt-6.2-sol", "high", "gpt-6.2-sol", "medium", ["grid2d"]),
        "neon_med_vs_low": paired_model_test("gemini-4-neon", "medium", "gemini-4-neon", "low"),
        "neon_high_vs_med_markov": paired_model_test("gemini-4-neon", "high", "gemini-4-neon", "medium", ["markov"]),
        "neon_vs_sol62_med_grid2d": paired_model_test("gemini-4-neon", "medium", "gpt-6.2-sol", "medium", ["grid2d"]),
        "sol62_vs_neon_med_markov": paired_model_test("gpt-6.2-sol", "medium", "gemini-4-neon", "medium", ["markov"]),
        "astra_vs_neon_med_tokens": paired_model_test("gemini-4-neon", "medium", "gpt-6.2-astra", "medium"),
        "astra_vs_carbon_med_tokens": paired_model_test("gemini-4-carbon", "medium", "gpt-6.2-astra", "medium"),
        "astra_vs_opus_med_tokens": paired_model_test("claude-opus-5-5", "medium", "gpt-6.2-astra", "medium"),
        "neon_vs_hydrogen_med": paired_model_test("gemini-4-neon", "medium", "gemini-4-hydrogen", "medium"),
        "astra_vs_sol62_med": paired_model_test("gpt-6.2-astra", "medium", "gpt-6.2-sol", "medium"),
        "sol62_vs_sol6_med": paired_model_test("gpt-6.2-sol", "medium", "gpt-6-sol", "medium"),
    }

    # 4. Matched Python Control vs Paired OOD Cognitive Compute Tax
    pair_map = {t.id: (t.paired_pillar, t.paired_task_id) for t in PYTHON_CONTROL_TASKS}
    python_control_analysis = {}
    for (model, effort), pmap in sorted(by_me.items()):
        py_rows = pmap.get("python_ctrl", [])
        if not py_rows:
            continue
        ood_lookup = {(r["pillar"], r["task_id"]): r for p in PILLARS for r in pmap.get(p, [])}
        paired_records = []
        for pyr in py_rows:
            if pyr["task_id"] not in pair_map:
                continue
            ppil, ptid = pair_map[pyr["task_id"]]
            oodr = ood_lookup.get((ppil, ptid))
            if not oodr:
                continue
            paired_records.append((ppil, ptid, pyr, oodr))
        n_pair = len(paired_records)
        py_pass = sum(1 for _, _, pyr, _ in paired_records if pyr["passed"])
        ood_pass = sum(1 for _, _, _, oodr in paired_records if oodr["passed"])
        b = sum(1 for _, _, pyr, oodr in paired_records if pyr["passed"] and not oodr["passed"])
        c = sum(1 for _, _, pyr, oodr in paired_records if not pyr["passed"] and oodr["passed"])
        both_solved = [(ppil, pyr, oodr) for ppil, _, pyr, oodr in paired_records if pyr["passed"] and oodr["passed"]]
        out_ratios = [int(oodr.get("output_tokens", 0)) / max(1, int(pyr.get("output_tokens", 0))) for _, pyr, oodr in both_solved]
        thk_ratios = [
            int(oodr.get("thinking_tokens", 0)) / max(1, int(pyr.get("thinking_tokens", 0)))
            for _, pyr, oodr in both_solved
            if int(pyr.get("thinking_tokens", 0)) > 0 and int(oodr.get("thinking_tokens", 0)) > 0
        ]
        by_pil_tax = {}
        for p in ["markov", "ca_sync", "grid2d"]:
            sub = [(pyr, oodr) for ppil, pyr, oodr in both_solved if ppil == p]
            if sub:
                rlist = [int(o.get("output_tokens", 0)) / max(1, int(py.get("output_tokens", 0))) for py, o in sub]
                by_pil_tax[p] = {
                    "n_solved_pairs": len(sub),
                    "median_output_ratio": round(float(statistics.median(rlist)), 2),
                    "ood_median_out": median_iqr([int(o.get("output_tokens", 0)) for _, o in sub])["median"],
                    "py_median_out": median_iqr([int(py.get("output_tokens", 0)) for py, _ in sub])["median"],
                }
        python_control_analysis[f"{model}:{effort}"] = {
            "n_paired": n_pair,
            "python_passed": py_pass,
            "python_rate": round(py_pass / n_pair, 4) if n_pair else 0.0,
            "ood_paired_passed": ood_pass,
            "ood_paired_rate": round(ood_pass / n_pair, 4) if n_pair else 0.0,
            "mcnemar_py_vs_ood_p": round(exact_mcnemar_p(b, c), 6),
            "n_both_solved": len(both_solved),
            "output_tax_ratio_solved": median_iqr(out_ratios),
            "thinking_tax_ratio_solved": median_iqr(thk_ratios) if thk_ratios else None,
            "output_tokens_wilcoxon": safe_wilcoxon(
                [int(o.get("output_tokens", 0)) for _, _, o in both_solved],
                [int(py.get("output_tokens", 0)) for _, py, _ in both_solved],
            ),
            "by_pillar_tax": by_pil_tax,
        }

    # 5. Failure Mode Taxonomy across core 9 medium models & all models
    err_counts_core: dict[str, Counter] = defaultdict(Counter)
    err_overall_core = Counter()
    for m in CORE_MEDIUM_MODELS:
        for p in PILLARS:
            for r in by_me[(m, "medium")].get(p, []):
                if not r.get("passed"):
                    cat = normalize_error(r)
                    err_counts_core[p][cat] += 1
                    err_overall_core[cat] += 1

    # 6. Per-Task Hardness Matrix across the 9 core medium models
    task_hardness = []
    for p in PILLARS:
        for _, tid in FRONTIER_MANIFEST[p]:
            solved_by = []
            failed_by = []
            outs = []
            for m in CORE_MEDIUM_MODELS:
                rec = latest.get((p, tid, m, "medium"))
                if not rec:
                    continue
                outs.append(int(rec.get("output_tokens", 0)))
                if rec.get("passed"):
                    solved_by.append(m)
                else:
                    failed_by.append(m)
            n = len(solved_by) + len(failed_by)
            task_hardness.append({
                "pillar": p,
                "task_id": tid,
                "solved": len(solved_by),
                "total_core_models": n,
                "solve_rate": round(len(solved_by) / n, 4) if n else 0.0,
                "median_output_tokens": median_iqr(outs)["median"],
                "failed_by": failed_by,
            })
    task_hardness.sort(key=lambda x: (x["solve_rate"], -x["median_output_tokens"]))

    # 7. PotetoMarkov-Boss Apex Stress Probe
    boss_path = RESULTS_DIR / "boss_markov_eval.jsonl"
    boss_latest = load_jsonl_latest(
        [boss_path],
        lambda r: (r["candidate"], r["task_id"], r["model"], r["effort"]),
    )
    boss_by_me: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in boss_latest.values():
        boss_by_me[f"{rec['model']}:{rec['effort']}"].append(rec)
    boss_summary = {}
    for me, grp in sorted(boss_by_me.items()):
        k = sum(1 for r in grp if r.get("passed"))
        n = len(grp)
        lo, hi = wilson_ci(k, n)
        boss_summary[me] = {
            "passed": k,
            "total": n,
            "rate": round(k / n, 4) if n else 0.0,
            "ci95": [round(lo, 4), round(hi, 4)],
            "output_tokens": median_iqr([int(r.get("output_tokens", 0)) for r in grp]),
            "thinking_tokens": median_iqr([int(r.get("thinking_tokens", 0)) for r in grp]),
            "failed_tasks": [
                {"task_id": r["task_id"], "num_passed": r["num_passed"], "error_type": normalize_error(r)}
                for r in grp
                if not r.get("passed")
            ],
        }
    mb02_audit = audit_mb02_generalization(list(boss_latest.values()))

    # Grand total evaluations audit
    screening_ladder = build_screening_ladder()
    total_screen_runs = sum(x["total"] for x in screening_ladder)
    total_frontier_runs = len(latest)
    total_boss_runs = len(boss_latest)
    total_tools = (
        sum(x["used_tools"] for x in screening_ladder)
        + sum(1 for r in latest.values() if r.get("used_tools"))
        + sum(1 for r in boss_latest.values() if r.get("used_tools"))
    )

    summary = {
        "counts": {
            "screening_ladder_candidates": len(screening_ladder),
            "screening_ladder_runs_neon_med": total_screen_runs,
            "frontier_eval_total_valid_runs": total_frontier_runs,
            "frontier_eval_ood_runs": sum(1 for r in latest.values() if r["pillar"] in PILLARS),
            "frontier_eval_python_ctrl_runs": sum(1 for r in latest.values() if r["pillar"] == "python_ctrl"),
            "boss_markov_runs": total_boss_runs,
            "complete_32_model_effort_profiles": sum(1 for x in leaderboard if x["complete_32"]),
            "total_zero_tool_violations": total_tools,
        },
        "screening_ladder_neon_medium": screening_ladder,
        "leaderboard": leaderboard,
        "pillar_difficulty_core9_medium": pillar_difficulty,
        "pairwise_statistical_tests": pairwise_tests,
        "python_control_and_compute_tax": python_control_analysis,
        "error_taxonomy_core9_medium": {
            "overall": dict(err_overall_core),
            "by_pillar": {p: dict(c) for p, c in err_counts_core.items()},
        },
        "task_hardness_core9_medium": task_hardness,
        "boss_markov_probe": {
            "by_model": boss_summary,
            "mb02_unseen_64_127_audit": mb02_audit,
        },
    }

    out_file = RESULTS_DIR / "study02_summary_stats.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_file}")
    print("\n=== COUNTS ===")
    print(json.dumps(summary["counts"], indent=2))
    print("\n=== LEADERBOARD (complete 32/32 profiles) ===")
    for row in leaderboard:
        if row["complete_32"]:
            p = row["per_pillar"]
            print(
                f"  {row['key']:<25} {row['ood_passed']:>2}/{row['ood_total']} ({100*row['ood_rate']:5.1f}%) | "
                f"M:{p['markov']['passed']}/8 CA:{p['ca_sync']['passed']}/8 G2D:{p['grid2d']['passed']}/8 DT:{p['deep_trace']['passed']}/8 | "
                f"MedOut={row['ood_output_tokens']['median']:>7.0f} | Py={row['python_ctrl']['passed']}/{row['python_ctrl']['total']}" if row["python_ctrl"] else
                f"  {row['key']:<25} {row['ood_passed']:>2}/{row['ood_total']} ({100*row['ood_rate']:5.1f}%) | "
                f"M:{p['markov']['passed']}/8 CA:{p['ca_sync']['passed']}/8 G2D:{p['grid2d']['passed']}/8 DT:{p['deep_trace']['passed']}/8 | "
                f"MedOut={row['ood_output_tokens']['median']:>7.0f} | Py=-"
            )
    print("\n=== BOSS MARKOV PROBE ===")
    print(json.dumps(summary["boss_markov_probe"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
