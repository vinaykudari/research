"""Publication-grade figure generation for the PotetoLang & PotetoThon study."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.stats import RESULTS_DIR, load_jsonl, wilson_ci

import os

FIG_DIR = RESULTS_DIR / "figures"
ARTIFACT_DIR = Path(os.environ["POTETO_ARTIFACT_DIR"]) if os.environ.get("POTETO_ARTIFACT_DIR") else None

PALETTE = {
    "python": "#2563EB",
    "potetolang": "#059669",
    "potetothon": "#DC2626",
    "potetothon_syntax_only": "#F59E0B",
    "potetothon_semantics_only": "#9333EA",
}

LAB_MARKERS = {"Google": "o", "Anthropic": "s", "OpenAI": "^"}
LAB_COLORS = {"Google": "#2563EB", "Anthropic": "#D97706", "OpenAI": "#059669"}

MODEL_ORDER = [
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

MODEL_LABELS = {
    "gemini-4-neon": "Gemini 4 Neon",
    "gemini-4-carbon": "Gemini 4 Carbon",
    "gemini-4-hydrogen": "Gemini 4 Hydrogen",
    "claude-opus-5-5": "Claude Opus 5.5",
    "claude-sonnet-5-5": "Claude Sonnet 5.5",
    "gpt-6.2-sol": "GPT-6.2-Sol",
    "gpt-6.1-terra": "GPT-6.1-Terra",
    "gpt-6-sol": "GPT-6-Sol",
    "gpt-6-luna": "GPT-6-Luna",
    "gpt-5.6-luna": "GPT-5.6-Luna",
}


def setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 200,
        "savefig.dpi": 240,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
    })


def save_fig(fig: plt.Figure, filename: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / filename
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    if ARTIFACT_DIR is not None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_path, ARTIFACT_DIR / filename)
    plt.close(fig)
    return out_path


def _pos(v: float) -> float:
    return max(0.0, float(v))


def plot_fig1_main(df1: pd.DataFrame) -> None:
    if df1.empty:
        return
    models = [m for m in MODEL_ORDER if m in set(df1["model"])]
    langs = ["python", "potetolang", "potetothon"]
    lang_names = {"python": "Python (In-Dist Baseline)", "potetolang": "PotetoLang (OOD Alien)", "potetothon": "PotetoThon (Anti-Python)"}

    fig, ax = plt.subplots(figsize=(13.5, 5.6))
    x = np.arange(len(models) + 1)
    width = 0.25

    for idx, lang in enumerate(langs):
        rates, err_lo, err_hi = [], [], []
        for m in models:
            g = df1[(df1["model"] == m) & (df1["language"] == lang)]
            p, lo, hi = wilson_ci(int(g["all_passed"].sum()), len(g))
            rates.append(p * 100)
            err_lo.append(_pos((p - lo) * 100))
            err_hi.append(_pos((hi - p) * 100))
        # Aggregate
        g_all = df1[df1["language"] == lang]
        p, lo, hi = wilson_ci(int(g_all["all_passed"].sum()), len(g_all))
        rates.append(p * 100)
        err_lo.append(_pos((p - lo) * 100))
        err_hi.append(_pos((hi - p) * 100))

        offset = (idx - 1) * width
        bars = ax.bar(
            x + offset,
            rates,
            width=width * 0.92,
            color=PALETTE[lang],
            label=lang_names[lang],
            yerr=[err_lo, err_hi],
            capsize=2.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#1F2937", "alpha": 0.8},
            zorder=3,
        )
        for bar, val in zip(bars, rates):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                min(val + 2.2, 102.5),
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color="#111827",
            )

    ax.axvline(len(models) - 0.5, color="#6B7280", linestyle=":", linewidth=1.3)
    labels = [MODEL_LABELS.get(m, m) for m in models] + ["OVERALL\n(N=300)"]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=9)
    ax.set_ylabel("Pass@1 Accuracy (%) — All Public + Hidden Tests")
    ax.set_ylim(0, 118)
    ax.set_title("Experiment 1: Zero-Shot Formal-Spec Generalization Across 10 Models & 3 Labs (PotetoBench-30)", pad=28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=True)
    fig.tight_layout()
    save_fig(fig, "fig1_main_comparison.png")


def plot_fig2_tier_and_scatter(df1: pd.DataFrame) -> None:
    if df1.empty:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # Panel A: Difficulty Tier breakdown
    tiers = [1, 2, 3]
    tier_labels = ["Tier 1\nFundamentals", "Tier 2\nData Structs & Algos", "Tier 3\nAlgorithmic Reasoning"]
    for lang, label in [("python", "Python"), ("potetolang", "PotetoLang (OOD)"), ("potetothon", "PotetoThon (Anti-Python)")]:
        ys, lo_e, hi_e = [], [], []
        for t in tiers:
            g = df1[(df1["language"] == lang) & (df1["task_tier"] == t)]
            p, lo, hi = wilson_ci(int(g["all_passed"].sum()), len(g))
            ys.append(p * 100)
            lo_e.append(_pos((p - lo) * 100))
            hi_e.append(_pos((hi - p) * 100))
        ax1.errorbar(
            tiers, ys, yerr=[lo_e, hi_e], marker="o", linewidth=2.2, markersize=7,
            capsize=4, color=PALETTE[lang], label=label,
        )
        for tx, ty in zip(tiers, ys):
            ax1.annotate(f"{ty:.1f}%", (tx, ty), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color=PALETTE[lang])

    ax1.set_xticks(tiers)
    ax1.set_xticklabels(tier_labels)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Pass@1 Accuracy (%)")
    ax1.set_title("A. Generalization Decay by Task Difficulty Tier")
    ax1.legend(loc="lower left")

    # Panel B: Scatter PotetoLang vs PotetoThon per model
    models = [m for m in MODEL_ORDER if m in set(df1["model"])]
    ax2.plot([0, 100], [0, 100], linestyle="--", color="#9CA3AF", linewidth=1.2, label="Equal Performance (y = x)")
    ax2.fill_between([0, 100], [0, 0], [0, 100], color="#FEE2E2", alpha=0.28)
    ax2.fill_between([0, 100], [0, 100], [100, 100], color="#D1FAE5", alpha=0.22)
    ax2.text(65, 34, "PotetoLang > PotetoThon\n(Prior Interference Dominates)", fontsize=8.5, color="#991B1B", ha="center")
    ax2.text(28, 66, "PotetoThon > PotetoLang\n(Alien Syntax Dominates)", fontsize=8.5, color="#065F46", ha="center")

    plotted_labs = set()
    at_100 = []
    offsets = {
        "claude-opus-5-5": (-98, -3),
        "claude-sonnet-5-5": (-108, -5),
        "gpt-6-sol": (-66, 6),
        "gpt-6-luna": (8, 5),
        "gpt-5.6-luna": (8, -3),
    }
    for m in models:
        g_pl = df1[(df1["model"] == m) & (df1["language"] == "potetolang")]
        g_pt = df1[(df1["model"] == m) & (df1["language"] == "potetothon")]
        if g_pl.empty or g_pt.empty:
            continue
        lab = g_pl["lab"].iloc[0]
        xval = g_pl["all_passed"].mean() * 100
        yval = g_pt["all_passed"].mean() * 100
        lbl = lab if lab not in plotted_labs else None
        plotted_labs.add(lab)
        ax2.scatter(xval, yval, s=95, marker=LAB_MARKERS.get(lab, "o"), color=LAB_COLORS.get(lab, "#374151"), edgecolor="white", linewidth=1.0, zorder=4, label=lbl)
        if xval >= 99.9 and yval >= 99.9:
            at_100.append(MODEL_LABELS.get(m, m))
        else:
            dx, dy = offsets.get(m, (6, 4))
            ax2.annotate(MODEL_LABELS.get(m, m), (xval, yval), textcoords="offset points", xytext=(dx, dy), fontsize=8.0, fontweight="bold")
    if at_100:
        ax2.annotate(
            "5 Models at (100%, 100%):\nGemini 4 (Neon/Carbon/Hydrogen),\nGPT-6.2-Sol, GPT-6.1-Terra",
            xy=(99.5, 99.5),
            xytext=(42, 92),
            fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#6B7280", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#374151", lw=1.1),
        )

    ax2.set_xlim(0, 106)
    ax2.set_ylim(-4, 110)
    ax2.set_xlabel("PotetoLang Pass@1 (%) — OOD Alien Language")
    ax2.set_ylabel("PotetoThon Pass@1 (%) — Anti-Python")
    ax2.set_title("B. Alien OOD Syntax vs. Pretraining Prior Interference")
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.tight_layout()
    save_fig(fig, "fig2_difficulty_and_interference.png")


def plot_fig3_error_taxonomy(df1: pd.DataFrame) -> None:
    if df1.empty:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Panel A: Level-1 outcomes stacked bar
    cats = ["PASS", "WRONG_OUTPUT", "RUNTIME_ERROR", "SYNTAX_ERROR", "TIMEOUT_STEP_LIMIT", "EMPTY_OR_API"]
    cat_colors = {
        "PASS": "#10B981",
        "WRONG_OUTPUT": "#F59E0B",
        "RUNTIME_ERROR": "#EF4444",
        "SYNTAX_ERROR": "#7C3AED",
        "TIMEOUT_STEP_LIMIT": "#1F2937",
        "EMPTY_OR_API": "#9CA3AF",
    }
    langs = ["python", "potetolang", "potetothon"]
    lang_labels = ["Python", "PotetoLang", "PotetoThon"]
    bottoms = np.zeros(len(langs))
    for cat in cats:
        vals = []
        for lang in langs:
            g = df1[df1["language"] == lang]
            if cat == "EMPTY_OR_API":
                c = g["error_category"].isin(["API_ERROR", "EMPTY_CODE"]).sum()
            else:
                c = (g["error_category"] == cat).sum()
            vals.append(c / max(len(g), 1) * 100)
        vals = np.array(vals)
        ax1.bar(lang_labels, vals, bottom=bottoms, color=cat_colors[cat], label=cat.replace("_", " ").title(), width=0.55)
        for i, v in enumerate(vals):
            if v >= 5.5:
                ax1.text(i, bottoms[i] + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        bottoms += vals

    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Share of All Evaluations (%)")
    ax1.set_title("A. Execution Outcome Distribution (N=300/lang)", pad=28)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, fontsize=7.8)

    # Panel B: Top Level-2 failure root causes for PotetoThon & PotetoLang
    pt_fails = df1[(df1["language"] == "potetothon") & (~df1["all_passed"])]
    pl_fails = df1[(df1["language"] == "potetolang") & (~df1["all_passed"])]
    pt_c = Counter(pt_fails["error_primary_subtype"])
    pl_c = Counter(pl_fails["error_primary_subtype"])

    top_items = []
    for k, v in pt_c.most_common(7):
        top_items.append((f"[PT] {k}", v, PALETTE["potetothon"]))
    for k, v in pl_c.most_common(6):
        top_items.append((f"[PL] {k}", v, PALETTE["potetolang"]))
    top_items.reverse()

    if top_items:
        labels_b = [x[0] for x in top_items]
        counts_b = [x[1] for x in top_items]
        colors_b = [x[2] for x in top_items]
        bars = ax2.barh(labels_b, counts_b, color=colors_b, alpha=0.88)
        for bar, cnt in zip(bars, counts_b):
            ax2.text(cnt + 0.6, bar.get_y() + bar.get_height() / 2, str(cnt), va="center", fontsize=8.5, fontweight="bold")
    ax2.set_xlabel("Number of Failed Trials (Primary Root Cause)")
    ax2.set_title("B. Primary Failure Root-Cause Attribution (PT vs. PL)")

    fig.tight_layout()
    save_fig(fig, "fig3_error_taxonomy.png")


def plot_fig4_fewshot_and_effort(df1: pd.DataFrame, df2: pd.DataFrame, df3: pd.DataFrame) -> None:
    if df2.empty and df3.empty:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # Panel A: Exp 2 — Thinking-Token Reduction from 3-Shot Worked Examples (all 100% pass)
    if not df2.empty:
        models2 = [m for m in MODEL_ORDER if m in set(df2["model"])]
        base2 = df1[df1["model"].isin(models2)]
        x = np.arange(len(models2) + 1)
        w = 0.19
        series = [
            ("potetolang", base2, "#6EE7B7", "PotetoLang (0-shot)"),
            ("potetolang", df2, "#059669", "PotetoLang (3-shot)"),
            ("potetothon", base2, "#FCA5A5", "PotetoThon (0-shot)"),
            ("potetothon", df2, "#DC2626", "PotetoThon (3-shot)"),
        ]
        for idx, (lang, src, color, lbl) in enumerate(series):
            vals = []
            for m in models2:
                g = src[(src["model"] == m) & (src["language"] == lang)]
                vals.append(float(g["thinking_tokens"].median()) if len(g) else 0.0)
            g_all = src[src["language"] == lang]
            vals.append(float(g_all["thinking_tokens"].median()) if len(g_all) else 0.0)
            bars = ax1.bar(x + (idx - 1.5) * w, vals, width=w * 0.92, color=color, label=lbl, zorder=3)
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v + 45, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax1.axvline(len(models2) - 0.5, color="#6B7280", linestyle=":", linewidth=1.2)
        ax1.set_xticks(x)
        ax1.set_xticklabels([MODEL_LABELS.get(m, m) for m in models2] + ["AGGREGATE\n(N=90/lang)"], rotation=15, ha="right", fontsize=8.8)
        ax1.set_ylim(0, 3650)
        ax1.set_ylabel("Median Thinking Tokens (All 100% Pass)")
        ax1.set_title("A. Exp 2: 3-Shot Worked Examples Reduce Deliberation Cost")
        ax1.legend(loc="upper right", ncol=2, fontsize=8)

    # Panel B: Exp 3 — Reasoning Effort Scaling (Low / Medium / High) — Median Thinking Tokens
    if not df3.empty:
        models3 = [m for m in MODEL_ORDER if m in set(df3["model"])]
        med3 = df1[(df1["model"].isin(models3)) & (df1["language"].isin(["python", "potetolang", "potetothon"]))]
        comb3 = pd.concat([med3, df3], ignore_index=True)
        effs = ["low", "medium", "high"]
        for lang, lbl, use_effs in [
            ("python", "Python (Control)", ["low", "medium"]),
            ("potetolang", "PotetoLang (OOD Alien)", effs),
            ("potetothon", "PotetoThon (Anti-Python)", effs),
        ]:
            exs, meds, q25s, q75s = [], [], [], []
            for e in use_effs:
                g = comb3[(comb3["language"] == lang) & (comb3["effort"] == e)]
                if g.empty:
                    continue
                arr = g["thinking_tokens"].values
                m_val = float(np.median(arr))
                exs.append(effs.index(e))
                meds.append(m_val)
                q25s.append(m_val - float(np.percentile(arr, 25)))
                q75s.append(float(np.percentile(arr, 75)) - m_val)
            if not exs:
                continue
            ax2.errorbar(
                exs, meds, yerr=[q25s, q75s], marker="o", linewidth=2.5, markersize=8,
                capsize=4, color=PALETTE[lang], label=lbl,
            )
            for tx, ty in zip(exs, meds):
                ax2.annotate(f"{ty:.0f}", (tx, ty), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.8, fontweight="bold", color=PALETTE[lang])

        ax2.set_xticks([0, 1, 2])
        ax2.set_xticklabels(["Low Effort\n(100% Pass)", "Medium Effort\n(100% Pass)", "High Effort\n(100% Pass)"])
        ax2.set_ylabel("Median Thinking Tokens (IQR Error Bars)")
        ax2.set_title("B. Exp 3: Thinking-Token Scaling by Effort (Gemini 4 Family)")
        ax2.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    save_fig(fig, "fig4_fewshot_and_effort.png")


def plot_fig5_feedback_recovery(summary: dict) -> None:
    exp4 = summary.get("exp4_feedback", {})
    by_lang = exp4.get("by_language", {})
    per_model = exp4.get("per_model", [])
    if not by_lang:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0))
    turns = [1, 2, 3]

    # Panel A: Aggregate trajectory
    for lang, lbl in [("potetolang", "PotetoLang (OOD)"), ("potetothon", "PotetoThon (Anti-Python)")]:
        if lang not in by_lang:
            continue
        d = by_lang[lang]
        ys = [d["turn1_all"]["rate"] * 100, d["turn2_all"]["rate"] * 100, d["turn3_all"]["rate"] * 100]
        lo = [_pos((d[f"turn{t}_all"]["rate"] - d[f"turn{t}_all"]["ci95"][0]) * 100) for t in turns]
        hi = [_pos((d[f"turn{t}_all"]["ci95"][1] - d[f"turn{t}_all"]["rate"]) * 100) for t in turns]
        ax1.errorbar(turns, ys, yerr=[lo, hi], marker="o", linewidth=2.6, markersize=8, capsize=4, color=PALETTE[lang], label=f"{lbl} — All Tests")
        ax1.scatter([3], [d["turn3_public"]["rate"] * 100], marker="D", s=70, edgecolor=PALETTE[lang], facecolor="white", linewidth=2, zorder=5, label=f"{lbl} — Public Only (T3)")
        for tx, ty in zip(turns, ys):
            ax1.annotate(f"{ty:.1f}%", (tx, ty), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, fontweight="bold", color=PALETTE[lang])

    ax1.set_xticks(turns)
    ax1.set_xticklabels(["Turn 1\n(0-shot)", "Turn 2\n(+1 Repair)", "Turn 3\n(+2 Repairs)"])
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Cumulative Pass Rate (%)")
    ax1.set_title("A. Closed-Loop Compiler & Public-Test Feedback Recovery")
    ax1.legend(loc="lower right", fontsize=8)

    # Panel B: Per-model Turn 1 -> Turn 3 Dumbbell / Bar gain
    pm_df = pd.DataFrame(per_model)
    if not pm_df.empty:
        models = [m for m in MODEL_ORDER if m in set(pm_df["model"])]
        y_pos = np.arange(len(models))
        for offset, lang, lbl in [(-0.16, "potetolang", "PotetoLang"), (0.16, "potetothon", "PotetoThon")]:
            for i, m in enumerate(models):
                r = pm_df[(pm_df["model"] == m) & (pm_df["language"] == lang)]
                if r.empty:
                    continue
                t1 = r["t1_rate"].iloc[0] * 100
                t3 = r["t3_rate"].iloc[0] * 100
                ax2.plot([t1, t3], [i + offset, i + offset], color=PALETTE[lang], linewidth=2.5, alpha=0.85)
                ax2.scatter([t1], [i + offset], color="white", edgecolor=PALETTE[lang], s=55, linewidth=2, zorder=4, label=f"{lbl} Turn 1" if i == 0 else None)
                ax2.scatter([t3], [i + offset], color=PALETTE[lang], s=65, zorder=5, label=f"{lbl} Turn 3" if i == 0 else None)
                ax2.text(t3 + 1.5, i + offset, f"+{t3 - t1:.0f}pp", va="center", fontsize=7.8, color=PALETTE[lang], fontweight="bold")
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([MODEL_LABELS.get(m, m) for m in models], fontsize=9)
        ax2.set_xlim(-3, 118)
        ax2.set_ylim(-0.55, len(models) - 0.35)
        ax2.set_xlabel("Cumulative Pass Rate (%) — All Public + Hidden Tests")
        ax2.set_title("B. Per-Model Recovery (Turn 1 ○ → Turn 3 ●)", pad=26)
        ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=7.8, ncol=2)

    fig.tight_layout()
    save_fig(fig, "fig5_feedback_recovery.png")


def plot_fig6_rule_isolation(summary: dict, df1: pd.DataFrame, df5: pd.DataFrame, df6: pd.DataFrame) -> None:
    if df5.empty:
        return
    models5 = sorted(df5["model"].unique())
    tasks5 = sorted(df5["task_id"].unique())
    base5 = df1[(df1["model"].isin(models5)) & (df1["task_id"].isin(tasks5))].copy()
    comb5 = pd.concat([base5, df5], ignore_index=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.3), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Exp 5 — Syntactic Speed-Bump Paradox (Median Thinking Tokens across 5-dialect spectrum)
    order = [
        ("python", "Python\n(0 Rules)"),
        ("potetothon_syntax_only", "PotetoThon\nSyntax-Only\n(P3+P4)"),
        ("potetolang", "PotetoLang\nAlien OOD\n(Zero Prior)"),
        ("potetothon", "PotetoThon\nFull\n(All 7 Rules)"),
        ("potetothon_semantics_only", "PotetoThon\nSemantics-Only\n(5 Rules, Py Syntax)"),
    ]
    xs = np.arange(len(order))
    meds, q25s, q75s, colors = [], [], [], []
    for k, _ in order:
        arr = comb5[comb5["language"] == k]["thinking_tokens"].values
        m_val = float(np.median(arr)) if len(arr) else 0.0
        meds.append(m_val)
        q25s.append(m_val - float(np.percentile(arr, 25)) if len(arr) else 0.0)
        q75s.append(float(np.percentile(arr, 75)) - m_val if len(arr) else 0.0)
        colors.append(PALETTE[k])

    bars = ax1.bar(xs, meds, color=colors, width=0.58, yerr=[q25s, q75s], capsize=4, error_kw={"elinewidth": 1.2, "ecolor": "#111827"}, zorder=3)
    for bar, v, hi in zip(bars, meds, q75s):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + hi + 70, f"{v:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl in order], fontsize=8.6)
    ax1.set_ylim(0, 4050)
    ax1.set_ylabel("Median Thinking Tokens (IQR Bars; 98–100% Pass)")
    ax1.set_title(f"A. Exp 5: Syntactic vs. Semantic Interference Tax (N={len(models5)*len(tasks5)}/dialect)")

    # Panel B: Exp 6 — Tier-4 Long-Horizon Multi-Function Stress Test (8 ~100-line programs)
    if not df6.empty:
        langs6 = [("python", "Python\n(~42 lines)"), ("potetolang", "PotetoLang\n(~100 lines)"), ("potetothon", "PotetoThon\n(~50 lines)")]
        x6 = np.arange(len(langs6))
        m6, l6, h6, c6 = [], [], [], []
        for k, _ in langs6:
            arr = df6[df6["language"] == k]["thinking_tokens"].values
            mv = float(np.median(arr))
            m6.append(mv)
            l6.append(mv - float(np.percentile(arr, 25)))
            h6.append(float(np.percentile(arr, 75)) - mv)
            c6.append(PALETTE[k])
        bars6 = ax2.bar(x6, m6, color=c6, width=0.55, yerr=[l6, h6], capsize=4, error_kw={"elinewidth": 1.2, "ecolor": "#111827"}, zorder=3)
        for bar, v, hi, (k, _) in zip(bars6, m6, h6, langs6):
            tpc = float((df6[df6["language"] == k]["output_tokens"] / df6[df6["language"] == k]["code"].str.len().clip(lower=1)).median())
            ax2.text(bar.get_x() + bar.get_width() / 2, v + hi + 160, f"{v:.0f}\n({tpc:.2f} tok/ch)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax2.set_xticks(x6)
        ax2.set_xticklabels([lbl for _, lbl in langs6], fontsize=9)
        ax2.set_ylim(0, 8250)
        ax2.set_ylabel("Median Thinking Tokens (All 24/24 Pass)")
        ax2.set_title("B. Exp 6: Tier-4 Long-Horizon Stress Test (N=24/lang)")

    fig.tight_layout()
    save_fig(fig, "fig6_rule_isolation_spectrum.png")


def plot_fig7_compute_tax(df1: pd.DataFrame) -> None:
    if df1.empty:
        return
    ct = df1.copy()
    ct["code_chars"] = ct["code"].fillna("").str.len().clip(lower=1)
    ct["tokens_per_char"] = ct["output_tokens"] / ct["code_chars"]
    piv_pass = ct.pivot_table(index=["model", "task_id"], columns="language", values="all_passed", aggfunc="first").dropna()
    if not set(["python", "potetolang", "potetothon"]).issubset(piv_pass.columns):
        return
    all3 = piv_pass["python"].astype(bool) & piv_pass["potetolang"].astype(bool) & piv_pass["potetothon"].astype(bool)
    pass_keys = set(all3[all3].index)
    ct_pass = ct[ct.set_index(["model", "task_id"]).index.isin(pass_keys)]
    if ct_pass.empty:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))
    langs = ["python", "potetolang", "potetothon"]
    labels = ["Python\n(Baseline)", "PotetoLang\n(OOD Alien)", "PotetoThon\n(Anti-Python)"]

    # Panel A: Output tokens per code char (normalized cognitive overhead) on passing trials
    data_tpc = [ct_pass[ct_pass["language"] == l]["tokens_per_char"].values for l in langs]
    bp1 = ax1.boxplot(data_tpc, patch_artist=True, showfliers=False, widths=0.52)
    for patch, l in zip(bp1["boxes"], langs):
        patch.set_facecolor(PALETTE[l])
        patch.set_alpha(0.75)
    for med in bp1["medians"]:
        med.set_color("#111827")
        med.set_linewidth(2.0)
    for i, arr in enumerate(data_tpc, start=1):
        ax1.text(i, float(np.median(arr)) * 1.08 + 0.05, f"med={np.median(arr):.2f}", ha="center", fontsize=8.8, fontweight="bold")
    ax1.set_xticks([1, 2, 3])
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Output+Thinking Tokens per Code Character")
    ax1.set_title(f"A. Hidden Cognitive Compute Tax on Passing Trials (N={len(pass_keys)} pairs)")

    # Panel B: Median wall-clock latency ratio vs Python by model
    models = [m for m in MODEL_ORDER if m in set(ct_pass["model"])]
    pl_ratios, pt_ratios, valid_m = [], [], []
    for m in models:
        gm = ct_pass[ct_pass["model"] == m]
        py_med = gm[gm["language"] == "python"]["output_tokens"].median()
        pl_med = gm[gm["language"] == "potetolang"]["output_tokens"].median()
        pt_med = gm[gm["language"] == "potetothon"]["output_tokens"].median()
        if pd.notna(py_med) and py_med > 0 and pd.notna(pl_med) and pd.notna(pt_med):
            valid_m.append(MODEL_LABELS.get(m, m))
            pl_ratios.append(pl_med / py_med)
            pt_ratios.append(pt_med / py_med)
    if valid_m:
        y = np.arange(len(valid_m))
        h = 0.36
        ax2.axvline(1.0, color="#6B7280", linestyle="--", linewidth=1.2)
        ax2.barh(y - h / 2, pl_ratios, height=h, color=PALETTE["potetolang"], label="PotetoLang / Python")
        ax2.barh(y + h / 2, pt_ratios, height=h, color=PALETTE["potetothon"], label="PotetoThon / Python")
        for i, (r1, r2) in enumerate(zip(pl_ratios, pt_ratios)):
            ax2.text(r1 + 0.08, i - h / 2, f"{r1:.1f}x", va="center", fontsize=8, color=PALETTE["potetolang"], fontweight="bold")
            ax2.text(r2 + 0.08, i + h / 2, f"{r2:.1f}x", va="center", fontsize=8, color=PALETTE["potetothon"], fontweight="bold")
        ax2.set_yticks(y)
        ax2.set_yticklabels(valid_m, fontsize=8.8)
        ax2.set_xlim(0, 7.6)
        ax2.set_xlabel("Median Output+Thinking Token Multiplier Relative to Python (1.0x)")
        ax2.set_title("B. Per-Model Token Multiplier on Identical Solved Tasks")
        ax2.legend(loc="center right", bbox_to_anchor=(0.98, 0.70), fontsize=8.5)

    fig.tight_layout()
    save_fig(fig, "fig7_cognitive_compute_tax.png")


def generate_all_plots() -> None:
    setup_style()
    summary_path = RESULTS_DIR / "summary_stats.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    df1 = load_jsonl(RESULTS_DIR / "exp1_main.jsonl")
    df2 = load_jsonl(RESULTS_DIR / "exp2_fewshot.jsonl")
    df3 = load_jsonl(RESULTS_DIR / "exp3_effort.jsonl")
    df5 = load_jsonl(RESULTS_DIR / "exp5_rule_ablation.jsonl")
    df6 = load_jsonl(RESULTS_DIR / "exp6_tier4_stress.jsonl")

    plot_fig1_main(df1)
    plot_fig2_tier_and_scatter(df1)
    plot_fig3_error_taxonomy(df1)
    plot_fig4_fewshot_and_effort(df1, df2, df3)
    plot_fig5_feedback_recovery(summary)
    plot_fig6_rule_isolation(summary, df1, df5, df6)
    plot_fig7_compute_tax(df1)
    if ARTIFACT_DIR is not None:
        print(f"Generated figures in {FIG_DIR} and copied to {ARTIFACT_DIR}")
    else:
        print(f"Generated figures in {FIG_DIR}")


if __name__ == "__main__":
    generate_all_plots()
