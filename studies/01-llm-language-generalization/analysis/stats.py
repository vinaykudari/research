"""Statistical analysis pipeline for the PotetoLang & PotetoThon LLM Generalization Study.

Computes:
  - Pass@1 rates with 95% Wilson score confidence intervals
  - Exact two-sided McNemar tests (with discordant pairs & Cohen's g) + BH-FDR adjustment
  - Cochran's Q omnibus test & Wilcoxon signed-rank across models
  - Clustered Logistic Regression (GEE via statsmodels) for main effects & interactions
  - Few-shot (0-shot vs 3-shot) paired gains & Difference-in-Differences interaction
  - Reasoning effort (low / medium / high) & thinking-token scaling regressions
  - Iterative compiler/test feedback (Turn 1 -> Turn 2 -> Turn 3) recovery & hidden-test gap
  - Surgical PotetoThon rule isolation (SyntaxOnly vs SemanticsOnly vs Full)
  - Automated Level-1 and Level-2 error taxonomy tables
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def load_jsonl(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (p, max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar(a_pass: np.ndarray, b_pass: np.ndarray) -> dict[str, Any]:
    """Paired exact two-sided McNemar test comparing binary arrays a_pass vs b_pass."""
    a = np.asarray(a_pass, dtype=bool)
    b = np.asarray(b_pass, dtype=bool)
    assert len(a) == len(b)
    n = len(a)
    n11 = int(np.sum(a & b))
    n10 = int(np.sum(a & ~b))  # A passes, B fails
    n01 = int(np.sum(~a & b))  # A fails, B passes
    n00 = int(np.sum(~a & ~b))
    disc = n10 + n01
    if disc == 0:
        p_val = 1.0
        cohens_g = 0.0
    else:
        p_val = float(stats.binomtest(min(n10, n01), disc, 0.5, alternative="two-sided").pvalue)
        cohens_g = (n10 / disc) - 0.5
    diff = float(np.mean(a) - np.mean(b))
    return {
        "n_pairs": n,
        "rate_a": float(np.mean(a)) if n else 0.0,
        "rate_b": float(np.mean(b)) if n else 0.0,
        "diff_a_minus_b": diff,
        "n11": n11,
        "n10_a_only": n10,
        "n01_b_only": n01,
        "n00": n00,
        "p_value": p_val,
        "cohens_g": cohens_g,
    }


def cochrans_q(matrix: np.ndarray) -> dict[str, Any]:
    """Cochran's Q test for k >= 2 related binary treatments on n blocks (shape n x k)."""
    X = np.asarray(matrix, dtype=float)
    n, k = X.shape
    T = X.sum(axis=0)  # column sums (length k)
    L = X.sum(axis=1)  # row sums (length n)
    T_bar = T.mean()
    denom = k * L.sum() - (L ** 2).sum()
    if denom == 0:
        return {"Q": 0.0, "df": k - 1, "p_value": 1.0}
    Q = float((k - 1) * (k * ((T ** 2).sum()) - (T.sum() ** 2)) / denom)
    p_val = float(1.0 - stats.chi2.cdf(Q, df=k - 1))
    return {"Q": Q, "df": k - 1, "p_value": p_val}


def bootstrap_did_ci(
    a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray, n_boot: int = 10000, seed: int = 42
) -> dict[str, Any]:
    """Paired cluster-aligned bootstrap for Difference-in-Differences: (a1 - a0) - (b1 - b0)."""
    rng = np.random.default_rng(seed)
    da = np.asarray(a1, dtype=float) - np.asarray(a0, dtype=float)
    db = np.asarray(b1, dtype=float) - np.asarray(b0, dtype=float)
    assert len(da) == len(db)
    n = len(da)
    diff_vec = da - db
    obs = float(diff_vec.mean())
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff_vec[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # Two-sided bootstrap p-value under shift-to-zero null
    centered = boots - obs
    p_val = float(np.mean(np.abs(centered) >= abs(obs)))
    return {
        "gain_a": float(da.mean()),
        "gain_b": float(db.mean()),
        "did_a_minus_b": obs,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "p_value": p_val,
    }


def analyze_exp1(df1: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if df1.empty:
        return out

    # Overall by language
    lang_summary = {}
    for lang, grp in df1.groupby("language"):
        k = int(grp["all_passed"].sum())
        n = len(grp)
        p, lo, hi = wilson_ci(k, n)
        lang_summary[lang] = {
            "passed": k,
            "total": n,
            "pass_rate": p,
            "ci95_low": lo,
            "ci95_high": hi,
            "mean_thinking_tokens": float(grp["thinking_tokens"].mean()),
            "median_thinking_tokens": float(grp["thinking_tokens"].median()),
            "mean_output_tokens": float(grp["output_tokens"].mean()),
            "mean_duration_s": float(grp["duration_seconds"].mean()),
            "used_tools_count": int(grp["used_tools"].sum()),
        }
    out["by_language"] = lang_summary

    # By model x language
    model_rows = []
    for (model, lab, model_tier, lang), grp in df1.groupby(["model", "lab", "model_tier", "language"]):
        k = int(grp["all_passed"].sum())
        n = len(grp)
        p, lo, hi = wilson_ci(k, n)
        model_rows.append({
            "model": model,
            "lab": lab,
            "model_tier": model_tier,
            "language": lang,
            "passed": k,
            "total": n,
            "pass_rate": p,
            "ci95_low": lo,
            "ci95_high": hi,
            "mean_thinking_tokens": float(grp["thinking_tokens"].mean()),
            "mean_duration_s": float(grp["duration_seconds"].mean()),
        })
    out["by_model_language"] = model_rows

    # By language x difficulty tier
    tier_rows = []
    for (lang, tier), grp in df1.groupby(["language", "task_tier"]):
        k = int(grp["all_passed"].sum())
        n = len(grp)
        p, lo, hi = wilson_ci(k, n)
        tier_rows.append({
            "language": lang,
            "task_tier": int(tier),
            "passed": k,
            "total": n,
            "pass_rate": p,
            "ci95_low": lo,
            "ci95_high": hi,
        })
    out["by_language_tier"] = tier_rows

    # By lab x language
    lab_rows = []
    for (lab, lang), grp in df1.groupby(["lab", "language"]):
        k = int(grp["all_passed"].sum())
        n = len(grp)
        p, lo, hi = wilson_ci(k, n)
        lab_rows.append({"lab": lab, "language": lang, "passed": k, "total": n, "pass_rate": p, "ci95_low": lo, "ci95_high": hi})
    out["by_lab_language"] = lab_rows

    # Paired pivot across (model, task_id)
    piv = df1.pivot_table(index=["model", "task_id"], columns="language", values="all_passed", aggfunc="first").dropna()
    if set(["python", "potetolang", "potetothon"]).issubset(piv.columns):
        out["cochrans_q_overall"] = cochrans_q(piv[["python", "potetolang", "potetothon"]].values)
        out["mcnemar_overall"] = {
            "python_vs_potetolang": exact_mcnemar(piv["python"].values, piv["potetolang"].values),
            "python_vs_potetothon": exact_mcnemar(piv["python"].values, piv["potetothon"].values),
            "potetolang_vs_potetothon": exact_mcnemar(piv["potetolang"].values, piv["potetothon"].values),
        }

        # Per-model exact McNemar with BH-FDR correction
        per_model_mc = []
        for model, mgrp in piv.groupby(level="model"):
            res_pl_pt = exact_mcnemar(mgrp["potetolang"].values, mgrp["potetothon"].values)
            res_py_pl = exact_mcnemar(mgrp["python"].values, mgrp["potetolang"].values)
            res_py_pt = exact_mcnemar(mgrp["python"].values, mgrp["potetothon"].values)
            per_model_mc.append({
                "model": model,
                "py_vs_pl": res_py_pl,
                "py_vs_pt": res_py_pt,
                "pl_vs_pt": res_pl_pt,
            })
        if per_model_mc:
            for key in ("py_vs_pl", "py_vs_pt", "pl_vs_pt"):
                pvals = [r[key]["p_value"] for r in per_model_mc]
                _, adj, _, _ = multipletests(pvals, method="fdr_bh")
                for r, qv in zip(per_model_mc, adj):
                    r[key]["p_fdr_bh"] = float(qv)
        out["mcnemar_per_model"] = per_model_mc

        # Wilcoxon signed-rank across models' pass rates
        mpiv = df1.pivot_table(index="model", columns="language", values="all_passed", aggfunc="mean").dropna()
        wilc = {}
        for a, b in [("python", "potetolang"), ("python", "potetothon"), ("potetolang", "potetothon")]:
            diffs = mpiv[a].values - mpiv[b].values
            if np.all(diffs == 0):
                wilc[f"{a}_vs_{b}"] = {"stat": 0.0, "p_value": 1.0, "mean_diff": 0.0}
            else:
                st, pv = stats.wilcoxon(mpiv[a].values, mpiv[b].values, zero_method="wilcox")
                wilc[f"{a}_vs_{b}"] = {"stat": float(st), "p_value": float(pv), "mean_diff": float(diffs.mean())}
        out["wilcoxon_across_models"] = wilc

    # Clustered logistic regression (GEE grouped by task_id)
    try:
        reg_df = df1.copy()
        reg_df["passed_int"] = reg_df["all_passed"].astype(int)
        reg_df["language"] = pd.Categorical(reg_df["language"], categories=["python", "potetolang", "potetothon"])
        reg_df["model_tier"] = pd.Categorical(reg_df["model_tier"], categories=["compact", "mid", "flagship"])
        gee = smf.gee(
            "passed_int ~ C(language) + C(task_tier) + C(model_tier)",
            groups="task_id",
            data=reg_df,
            family=sm.families.Binomial(),
            cov_struct=sm.cov_struct.Exchangeable(),
        ).fit()
        coef_table = []
        for name in gee.params.index:
            coef = float(gee.params[name])
            se = float(gee.bse[name])
            pv = float(gee.pvalues[name])
            coef_table.append({
                "term": name,
                "log_odds": coef,
                "odds_ratio": float(math.exp(max(-20, min(20, coef)))),
                "se": se,
                "z": float(gee.tvalues[name]),
                "p_value": pv,
            })
        out["gee_logistic"] = coef_table
    except Exception as exc:
        out["gee_logistic_error"] = str(exc)

    # Error taxonomy breakdown
    err_tax = {}
    for lang, grp in df1.groupby("language"):
        cat_counts = Counter(grp["error_category"])
        sub_counts = Counter(grp.loc[~grp["all_passed"], "error_primary_subtype"])
        all_sub_counts = Counter()
        for subs in grp.loc[~grp["all_passed"], "error_subtypes"]:
            if isinstance(subs, list):
                for s in subs:
                    all_sub_counts[s] += 1
        err_tax[lang] = {
            "categories": dict(cat_counts),
            "primary_subtypes_on_failures": dict(sub_counts),
            "all_subtypes_on_failures": dict(all_sub_counts),
        }
    out["error_taxonomy"] = err_tax

    # Cognitive / Compute Tax Analysis (all trials AND conditioned on all-3-pass pairs)
    ct_df = df1.copy()
    ct_df["code_chars"] = ct_df["code"].fillna("").str.len().clip(lower=1)
    ct_df["tokens_per_code_char"] = ct_df["output_tokens"] / ct_df["code_chars"]
    compute_tax: dict[str, Any] = {"overall_by_language": {}, "paired_wilcoxon_all_trials": {}, "paired_wilcoxon_passing_only": {}}
    for lang, grp in ct_df.groupby("language"):
        compute_tax["overall_by_language"][lang] = {
            "median_output_tokens": float(grp["output_tokens"].median()),
            "mean_output_tokens": float(grp["output_tokens"].mean()),
            "median_tokens_per_char": float(grp["tokens_per_code_char"].median()),
            "mean_tokens_per_char": float(grp["tokens_per_code_char"].mean()),
            "median_duration_s": float(grp["duration_seconds"].median()),
            "mean_duration_s": float(grp["duration_seconds"].mean()),
        }
    for metric in ("output_tokens", "tokens_per_code_char", "duration_seconds"):
        mp = ct_df.pivot_table(index=["model", "task_id"], columns="language", values=metric, aggfunc="first").dropna()
        if set(["python", "potetolang", "potetothon"]).issubset(mp.columns):
            res_all = {}
            for a, b in [("potetothon", "python"), ("potetolang", "python"), ("potetothon", "potetolang")]:
                diff = mp[a].values - mp[b].values
                ratio = float(np.median(mp[a].values) / max(np.median(mp[b].values), 1e-9))
                mean_ratio = float(np.mean(mp[a].values) / max(np.mean(mp[b].values), 1e-9))
                st, pv = stats.wilcoxon(mp[a].values, mp[b].values) if not np.all(diff == 0) else (0.0, 1.0)
                res_all[f"{a}_vs_{b}"] = {
                    "n": len(mp),
                    "median_a": float(np.median(mp[a].values)),
                    "median_b": float(np.median(mp[b].values)),
                    "median_ratio": ratio,
                    "mean_ratio": mean_ratio,
                    "wilcoxon_stat": float(st),
                    "p_value": float(pv),
                }
            compute_tax["paired_wilcoxon_all_trials"][metric] = res_all

            # Restricted strictly to (model, task_id) pairs that PASSED all 3 languages
            if set(["python", "potetolang", "potetothon"]).issubset(piv.columns):
                pass_mask = piv["python"].astype(bool) & piv["potetolang"].astype(bool) & piv["potetothon"].astype(bool)
                pass_idx = pass_mask[pass_mask].index.intersection(mp.index)
                mp_p = mp.loc[pass_idx]
                res_pass = {}
                for a, b in [("potetothon", "python"), ("potetolang", "python"), ("potetothon", "potetolang")]:
                    if len(mp_p) >= 5:
                        diff = mp_p[a].values - mp_p[b].values
                        ratio = float(np.median(mp_p[a].values) / max(np.median(mp_p[b].values), 1e-9))
                        mean_ratio = float(np.mean(mp_p[a].values) / max(np.mean(mp_p[b].values), 1e-9))
                        st, pv = stats.wilcoxon(mp_p[a].values, mp_p[b].values) if not np.all(diff == 0) else (0.0, 1.0)
                        res_pass[f"{a}_vs_{b}"] = {
                            "n": len(mp_p),
                            "median_a": float(np.median(mp_p[a].values)),
                            "median_b": float(np.median(mp_p[b].values)),
                            "median_ratio": ratio,
                            "mean_ratio": mean_ratio,
                            "wilcoxon_stat": float(st),
                            "p_value": float(pv),
                        }
                compute_tax["paired_wilcoxon_passing_only"][metric] = res_pass
    out["compute_tax"] = compute_tax
    return out


def analyze_exp2_fewshot(df1: pd.DataFrame, df2: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if df1.empty or df2.empty:
        return out
    models = sorted(df2["model"].unique())
    base = df1[(df1["model"].isin(models)) & (df1["language"].isin(["potetolang", "potetothon"]))].copy()
    base["condition"] = "spec_only"
    fs = df2.copy()
    fs["condition"] = "spec_plus_3shot"
    comb = pd.concat([base, fs], ignore_index=True)

    summary = {}
    paired_arrays = {}
    for lang in ["potetolang", "potetothon"]:
        sub = comb[comb["language"] == lang]
        piv = sub.pivot_table(index=["model", "task_id"], columns="condition", values="all_passed", aggfunc="first").dropna()
        if {"spec_only", "spec_plus_3shot"}.issubset(piv.columns):
            mc = exact_mcnemar(piv["spec_plus_3shot"].values, piv["spec_only"].values)
            k0, n0 = int(piv["spec_only"].sum()), len(piv)
            k3, n3 = int(piv["spec_plus_3shot"].sum()), len(piv)
            p0, lo0, hi0 = wilson_ci(k0, n0)
            p3, lo3, hi3 = wilson_ci(k3, n3)
            summary[lang] = {
                "zero_shot": {"passed": k0, "total": n0, "pass_rate": p0, "ci95": [lo0, hi0]},
                "three_shot": {"passed": k3, "total": n3, "pass_rate": p3, "ci95": [lo3, hi3]},
                "mcnemar_3shot_vs_0shot": mc,
            }
            paired_arrays[lang] = piv

    # Difference-in-differences: does 3-shot help PotetoLang differently than PotetoThon?
    if "potetolang" in paired_arrays and "potetothon" in paired_arrays:
        common = paired_arrays["potetolang"].index.intersection(paired_arrays["potetothon"].index)
        pl = paired_arrays["potetolang"].loc[common]
        pt = paired_arrays["potetothon"].loc[common]
        out["did_potetolang_vs_potetothon"] = bootstrap_did_ci(
            pl["spec_only"].values, pl["spec_plus_3shot"].values,
            pt["spec_only"].values, pt["spec_plus_3shot"].values,
        )

    # Per model breakdown + paired compute reduction (thinking_tokens & duration)
    per_model = []
    compute_reduction = {}
    for lang in ["potetolang", "potetothon"]:
        sub = comb[comb["language"] == lang]
        piv_thk = sub.pivot_table(index=["model", "task_id"], columns="condition", values="thinking_tokens", aggfunc="first").dropna()
        piv_out = sub.pivot_table(index=["model", "task_id"], columns="condition", values="output_tokens", aggfunc="first").dropna()
        piv_dur = sub.pivot_table(index=["model", "task_id"], columns="condition", values="duration_seconds", aggfunc="first").dropna()
        if {"spec_only", "spec_plus_3shot"}.issubset(piv_thk.columns):
            thk0, thk3 = piv_thk["spec_only"].values, piv_thk["spec_plus_3shot"].values
            out0, out3 = piv_out["spec_only"].values, piv_out["spec_plus_3shot"].values
            dur0, dur3 = piv_dur["spec_only"].values, piv_dur["spec_plus_3shot"].values
            st_t, pv_t = stats.wilcoxon(thk0, thk3) if not np.all(thk0 == thk3) else (0.0, 1.0)
            st_o, pv_o = stats.wilcoxon(out0, out3) if not np.all(out0 == out3) else (0.0, 1.0)
            st_d, pv_d = stats.wilcoxon(dur0, dur3) if not np.all(dur0 == dur3) else (0.0, 1.0)
            compute_reduction[lang] = {
                "n": len(piv_thk),
                "median_thinking_0shot": float(np.median(thk0)),
                "median_thinking_3shot": float(np.median(thk3)),
                "thinking_pct_change": float((np.median(thk3) - np.median(thk0)) / max(np.median(thk0), 1e-9) * 100),
                "wilcoxon_thinking_p": float(pv_t),
                "median_output_0shot": float(np.median(out0)),
                "median_output_3shot": float(np.median(out3)),
                "wilcoxon_output_p": float(pv_o),
                "median_dur_0shot": float(np.median(dur0)),
                "median_dur_3shot": float(np.median(dur3)),
                "wilcoxon_dur_p": float(pv_d),
            }

    for (model, lang), grp in comb.groupby(["model", "language"]):
        piv = grp.pivot_table(index="task_id", columns="condition", values="all_passed", aggfunc="first").dropna()
        piv_t = grp.pivot_table(index="task_id", columns="condition", values="thinking_tokens", aggfunc="first").dropna()
        if {"spec_only", "spec_plus_3shot"}.issubset(piv.columns):
            mc = exact_mcnemar(piv["spec_plus_3shot"].values, piv["spec_only"].values)
            t0_med = float(np.median(piv_t["spec_only"].values)) if not piv_t.empty else 0.0
            t3_med = float(np.median(piv_t["spec_plus_3shot"].values)) if not piv_t.empty else 0.0
            st_mt, pv_mt = stats.wilcoxon(piv_t["spec_only"].values, piv_t["spec_plus_3shot"].values) if not piv_t.empty and not np.all(piv_t["spec_only"].values == piv_t["spec_plus_3shot"].values) else (0.0, 1.0)
            per_model.append({
                "model": model, "language": lang, **mc,
                "med_thk_0shot": t0_med, "med_thk_3shot": t3_med, "wilcoxon_thk_p": float(pv_mt),
            })
    out["overall"] = summary
    out["compute_reduction"] = compute_reduction
    out["per_model"] = per_model
    return out


def analyze_exp3_effort(df1: pd.DataFrame, df3: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if df1.empty or df3.empty:
        return out
    models = sorted(df3["model"].unique())
    med = df1[(df1["model"].isin(models)) & (df1["language"].isin(["python", "potetolang", "potetothon"]))].copy()
    comb = pd.concat([med, df3], ignore_index=True)

    by_lang_eff = {}
    for lang in ["python", "potetolang", "potetothon"]:
        sub = comb[comb["language"] == lang]
        if sub.empty:
            continue
        eff_stats = {}
        for eff in ["low", "medium", "high"]:
            g = sub[sub["effort"] == eff]
            if not g.empty:
                k, n = int(g["all_passed"].sum()), len(g)
                p, lo, hi = wilson_ci(k, n)
                eff_stats[eff] = {
                    "passed": k,
                    "total": n,
                    "pass_rate": p,
                    "ci95": [lo, hi],
                    "mean_output_tokens": float(g["output_tokens"].mean()),
                    "mean_thinking_tokens": float(g["thinking_tokens"].mean()),
                    "median_thinking_tokens": float(g["thinking_tokens"].median()),
                }
        piv = sub.pivot_table(index=["model", "task_id"], columns="effort", values="all_passed", aggfunc="first").dropna()
        mc_hl = exact_mcnemar(piv["high"].values, piv["low"].values) if {"high", "low"}.issubset(piv.columns) else None
        mc_ml = exact_mcnemar(piv["medium"].values, piv["low"].values) if {"medium", "low"}.issubset(piv.columns) else None
        cq = cochrans_q(piv[["low", "medium", "high"]].values) if {"low", "medium", "high"}.issubset(piv.columns) else None
        valid_tok = sub[sub["thinking_tokens"] >= 0]
        rho, rho_p = stats.spearmanr(valid_tok["thinking_tokens"], valid_tok["all_passed"].astype(int))
        by_lang_eff[lang] = {
            "by_effort": eff_stats,
            "mcnemar_high_vs_low": mc_hl,
            "mcnemar_medium_vs_low": mc_ml,
            "cochrans_q": cq,
            "spearman_thinking_vs_pass": {"rho": float(rho) if not math.isnan(rho) else 0.0, "p_value": float(rho_p) if not math.isnan(rho_p) else 1.0},
        }

    per_model = []
    for (model, lang, eff), g in comb.groupby(["model", "language", "effort"]):
        k, n = int(g["all_passed"].sum()), len(g)
        p, lo, hi = wilson_ci(k, n)
        per_model.append({
            "model": model, "language": lang, "effort": eff,
            "passed": k, "total": n, "pass_rate": p, "ci95": [lo, hi],
            "mean_output_tokens": float(g["output_tokens"].mean()),
            "mean_thinking_tokens": float(g["thinking_tokens"].mean()),
        })

    out["by_language"] = by_lang_eff
    out["per_model"] = per_model
    return out


def analyze_exp4_feedback(df1: pd.DataFrame, df4: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if df1.empty or df4.empty:
        return out
    models = sorted(df4["model"].unique())
    base = df1[(df1["model"].isin(models)) & (df1["language"].isin(["potetolang", "potetothon"]))].copy()

    # For each (model, language, task_id), compute pass status at turn 1, 2, 3
    fmap = {}
    for _, row in df4.iterrows():
        key = (row["model"], row["language"], row["task_id"])
        fmap[key] = row.to_dict()

    records = []
    for _, row in base.iterrows():
        key = (row["model"], row["language"], row["task_id"])
        t1_all = bool(row["all_passed"])
        t1_pub = bool(row["public_passed"])
        t2_all, t3_all = t1_all, t1_all
        t2_pub, t3_pub = t1_pub, t1_pub
        if not t1_all and key in fmap:
            rec = fmap[key]
            turns = rec.get("turns", [])
            if len(turns) >= 1:
                t2_all = bool(turns[0]["all_passed"])
                t2_pub = bool(turns[0]["public_passed"])
                t3_all = t2_all
                t3_pub = t2_pub
            if len(turns) >= 2:
                t3_all = t2_all or bool(turns[1]["all_passed"])
                t3_pub = t2_pub or bool(turns[1]["public_passed"])
        records.append({
            "model": row["model"],
            "language": row["language"],
            "task_id": row["task_id"],
            "t1_all": t1_all,
            "t2_all": t2_all,
            "t3_all": t3_all,
            "t1_pub": t1_pub,
            "t2_pub": t2_pub,
            "t3_pub": t3_pub,
        })
    rdf = pd.DataFrame(records)

    by_lang = {}
    for lang, grp in rdf.groupby("language"):
        n = len(grp)
        t1_k, t2_k, t3_k = int(grp["t1_all"].sum()), int(grp["t2_all"].sum()), int(grp["t3_all"].sum())
        t3_pub_k = int(grp["t3_pub"].sum())
        failed_t1 = grp[~grp["t1_all"]]
        recovered = int(failed_t1["t3_all"].sum())
        pub_only_overfit = int((grp["t3_pub"] & ~grp["t3_all"]).sum())
        by_lang[lang] = {
            "total": n,
            "turn1_all": {"passed": t1_k, "rate": t1_k / n, "ci95": list(wilson_ci(t1_k, n)[1:])},
            "turn2_all": {"passed": t2_k, "rate": t2_k / n, "ci95": list(wilson_ci(t2_k, n)[1:])},
            "turn3_all": {"passed": t3_k, "rate": t3_k / n, "ci95": list(wilson_ci(t3_k, n)[1:])},
            "turn3_public": {"passed": t3_pub_k, "rate": t3_pub_k / n},
            "t1_failures": len(failed_t1),
            "recovered_by_t3": recovered,
            "recovery_rate": (recovered / len(failed_t1)) if len(failed_t1) else 0.0,
            "public_pass_hidden_fail_count": pub_only_overfit,
            "mcnemar_t3_vs_t1": exact_mcnemar(grp["t3_all"].values, grp["t1_all"].values),
        }

    per_model = []
    for (model, lang), grp in rdf.groupby(["model", "language"]):
        n = len(grp)
        per_model.append({
            "model": model,
            "language": lang,
            "t1_rate": float(grp["t1_all"].mean()),
            "t2_rate": float(grp["t2_all"].mean()),
            "t3_rate": float(grp["t3_all"].mean()),
            "t3_pub_rate": float(grp["t3_pub"].mean()),
            "n": n,
        })
    if "potetolang" in by_lang and "potetothon" in by_lang:
        pl_rec = by_lang["potetolang"]["recovered_by_t3"]
        pl_fail = by_lang["potetolang"]["t1_failures"] - pl_rec
        pt_rec = by_lang["potetothon"]["recovered_by_t3"]
        pt_fail = by_lang["potetothon"]["t1_failures"] - pt_rec
        odds, fp = stats.fisher_exact([[pl_rec, pl_fail], [pt_rec, pt_fail]])
        out["fisher_recovery_pl_vs_pt"] = {
            "pl_recovered": pl_rec, "pl_unrecovered": pl_fail,
            "pt_recovered": pt_rec, "pt_unrecovered": pt_fail,
            "odds_ratio": float(odds), "p_value": float(fp),
        }

    out["by_language"] = by_lang
    out["per_model"] = per_model
    return out


def analyze_exp5_rule_ablation(df1: pd.DataFrame, df5: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if df1.empty or df5.empty:
        return out
    models = sorted(df5["model"].unique())
    tasks = sorted(df5["task_id"].unique())
    base = df1[(df1["model"].isin(models)) & (df1["task_id"].isin(tasks))].copy()
    comb = pd.concat([base, df5], ignore_index=True)

    order = ["python", "potetothon_syntax_only", "potetothon_semantics_only", "potetothon", "potetolang"]
    comb["code_chars"] = comb["code"].fillna("").str.len().clip(lower=1)
    comb["tokens_per_code_char"] = comb["output_tokens"] / comb["code_chars"]
    by_variant = {}
    for lang in order:
        g = comb[comb["language"] == lang]
        if not g.empty:
            k, n = int(g["all_passed"].sum()), len(g)
            p, lo, hi = wilson_ci(k, n)
            by_variant[lang] = {
                "passed": k,
                "total": n,
                "pass_rate": p,
                "ci95": [lo, hi],
                "median_thinking_tokens": float(g["thinking_tokens"].median()),
                "mean_thinking_tokens": float(g["thinking_tokens"].mean()),
                "median_output_tokens": float(g["output_tokens"].median()),
                "median_tokens_per_char": float(g["tokens_per_code_char"].median()),
                "median_duration_s": float(g["duration_seconds"].median()),
                "error_categories": dict(Counter(g["error_category"])),
            }

    piv = comb.pivot_table(index=["model", "task_id"], columns="language", values="all_passed", aggfunc="first").dropna()
    mc_pairs = {}
    wilcoxon_thinking = {}
    wilcoxon_tpc = {}
    piv_thk = comb.pivot_table(index=["model", "task_id"], columns="language", values="thinking_tokens", aggfunc="first").dropna()
    piv_tpc = comb.pivot_table(index=["model", "task_id"], columns="language", values="tokens_per_code_char", aggfunc="first").dropna()
    pair_list = [
        ("potetothon_semantics_only", "potetothon"),
        ("potetothon_semantics_only", "potetothon_syntax_only"),
        ("potetothon_semantics_only", "potetolang"),
        ("potetothon", "potetothon_syntax_only"),
        ("potetothon", "potetolang"),
        ("potetolang", "potetothon_syntax_only"),
        ("potetothon_syntax_only", "python"),
        ("potetothon_semantics_only", "python"),
    ]
    for a, b in pair_list:
        if {a, b}.issubset(piv.columns):
            mc_pairs[f"{a}_vs_{b}"] = exact_mcnemar(piv[a].values, piv[b].values)
        if {a, b}.issubset(piv_thk.columns):
            va, vb = piv_thk[a].values, piv_thk[b].values
            st, pv = stats.wilcoxon(va, vb) if not np.all(va == vb) else (0.0, 1.0)
            wilcoxon_thinking[f"{a}_vs_{b}"] = {
                "n": len(piv_thk), "median_a": float(np.median(va)), "median_b": float(np.median(vb)),
                "ratio": float(np.median(va) / max(np.median(vb), 1e-9)), "wilcoxon_stat": float(st), "p_value": float(pv),
            }
        if {a, b}.issubset(piv_tpc.columns):
            va, vb = piv_tpc[a].values, piv_tpc[b].values
            st, pv = stats.wilcoxon(va, vb) if not np.all(va == vb) else (0.0, 1.0)
            wilcoxon_tpc[f"{a}_vs_{b}"] = {
                "n": len(piv_tpc), "median_a": float(np.median(va)), "median_b": float(np.median(vb)),
                "ratio": float(np.median(va) / max(np.median(vb), 1e-9)), "wilcoxon_stat": float(st), "p_value": float(pv),
            }

    per_model = []
    for (model, lang), g in comb.groupby(["model", "language"]):
        k, n = int(g["all_passed"].sum()), len(g)
        p, lo, hi = wilson_ci(k, n)
        per_model.append({
            "model": model, "language": lang, "passed": k, "total": n, "pass_rate": p, "ci95": [lo, hi],
            "median_thinking_tokens": float(g["thinking_tokens"].median()),
            "median_tokens_per_char": float(g["tokens_per_code_char"].median()),
            "median_duration_s": float(g["duration_seconds"].median()),
        })

    out["by_variant"] = by_variant
    out["mcnemar_pairs"] = mc_pairs
    out["wilcoxon_thinking"] = wilcoxon_thinking
    out["wilcoxon_tokens_per_char"] = wilcoxon_tpc
    out["per_model"] = per_model
    return out


def run_all_stats() -> dict[str, Any]:
    df1 = load_jsonl(RESULTS_DIR / "exp1_main.jsonl")
    df2 = load_jsonl(RESULTS_DIR / "exp2_fewshot.jsonl")
    df3 = load_jsonl(RESULTS_DIR / "exp3_effort.jsonl")
    df4 = load_jsonl(RESULTS_DIR / "exp4_feedback.jsonl")
    df5 = load_jsonl(RESULTS_DIR / "exp5_rule_ablation.jsonl")

    summary = {
        "exp1_main": analyze_exp1(df1),
        "exp2_fewshot": analyze_exp2_fewshot(df1, df2),
        "exp3_effort": analyze_exp3_effort(df1, df3),
        "exp4_feedback": analyze_exp4_feedback(df1, df4),
        "exp5_rule_ablation": analyze_exp5_rule_ablation(df1, df5),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "summary_stats.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote statistical summary to {out_path}")
    return summary


if __name__ == "__main__":
    run_all_stats()
