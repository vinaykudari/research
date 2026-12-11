"""Generate publication-grade figures for Study 02 (`FrontierLang-Bench`).

Reads verified aggregates from `results/study02_summary_stats.json` and raw
JSONL traces for exact per-task distributions, writing 6 high-DPI PNG figures
into `figures/`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STUDY_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = STUDY_ROOT / "results"
FIG_DIR = STUDY_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

LAB_COLORS = {
    "Google": "#1A73E8",
    "OpenAI": "#10A37F",
    "Anthropic": "#D97706",
}

PILLAR_LABELS = {
    "markov": "PotetoMarkov\n(Priority Rewrite)",
    "ca_sync": "PotetoCA-Sync\n(Parallel CA)",
    "grid2d": "PotetoGrid2D\n(2D Spatial)",
    "deep_trace": "PotetoThon-Deep\n(Non-Local Trace)",
}

PILLAR_SHORT = {
    "markov": "Markov",
    "ca_sync": "CA-Sync",
    "grid2d": "Grid2D",
    "deep_trace": "Deep-Trace",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
})


def load_stats() -> dict[str, Any]:
    return json.loads((RESULTS_DIR / "study02_summary_stats.json").read_text(encoding="utf-8"))


def fig1_screening_ladder(data: dict[str, Any]) -> None:
    # Exclude multi-turn Active Induction from single-turn token ladder (annotate in caption)
    rows = [
        r for r in data["screening_ladder_neon_medium"]
        if r["candidate"] != "cand_d_active_induction"
    ]
    rows.sort(key=lambda r: r["thinking_tokens"]["median"])

    labels = [f"{r['label']} [{r['round']}]" for r in rows]
    meds = [r["thinking_tokens"]["median"] / 1000.0 for r in rows]
    q25 = [max(0.0, (r["thinking_tokens"]["median"] - r["thinking_tokens"]["q25"]) / 1000.0) for r in rows]
    q75 = [max(0.0, (r["thinking_tokens"]["q75"] - r["thinking_tokens"]["median"]) / 1000.0) for r in rows]
    colors = ["#DC2626" if r["pass_rate"] < 1.0 else "#1A73E8" for r in rows]

    fig, ax = plt.subplots(figsize=(11.5, 8.2))
    y = np.arange(len(rows))
    ax.barh(y, meds, color=colors, alpha=0.85, height=0.68, edgecolor="#1F2937", linewidth=0.5)
    ax.errorbar(meds, y, xerr=[q25, q75], fmt="none", ecolor="#111827", elinewidth=1.2, capsize=2.5)

    for i, r in enumerate(rows):
        pr = int(round(100 * r["pass_rate"]))
        txt_x = max(meds[i] + q75[i], meds[i]) + 0.45
        badge = f"{r['passed']}/{r['total']} ({pr}%)"
        weight = "bold" if r["pass_rate"] < 1.0 else "normal"
        col = "#B91C1C" if r["pass_rate"] < 1.0 else "#374151"
        ax.text(txt_x, i, f"{meds[i]:.1f}k  |  {badge}", va="center", ha="left", fontsize=8.8, color=col, fontweight=weight)

    ax.axvline(23.0, color="#DC2626", linestyle="--", linewidth=1.3, alpha=0.8)
    ax.text(23.3, 1.3, "~23k token phase\ntransition on Neon", color="#B91C1C", fontsize=9, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.set_xlabel("Median Thinking Tokens on gemini-4-neon:medium (thousands, error bars = IQR)")
    fig.suptitle("Study 02 Iterative Screening Ladder on gemini-4-neon:medium (21 Single-Turn Suites, 10 Languages)", fontsize=11.5, fontweight="bold", y=0.985)
    ax.set_xlim(0, max(m + e for m, e in zip(meds, q75)) + 10.5)
    ax.grid(axis="x", linestyle=":", alpha=0.45)

    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#1A73E8", alpha=0.85, label="100% Pass@1 (Saturated on Neon-med)"),
        Patch(facecolor="#DC2626", alpha=0.85, label="<100% Pass@1 (Neon-med Broken)"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, fontsize=9)
    fig.text(
        0.01, 0.005,
        "Note: Multi-turn Active REPL Induction (10 probes/dialect) also achieved 4/4 (12/12 subtasks) at 58.3k median thinking tokens; omitted for single-turn scale.",
        fontsize=8, color="#4B5563",
    )
    plt.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(FIG_DIR / "fig1_screening_ladder.png", dpi=220)
    plt.close(fig)


def fig2_crosslab_leaderboard(data: dict[str, Any]) -> None:
    # Select the 9 core medium models plus gpt-6.2-sol:high
    want = {
        ("gpt-6.2-astra", "medium"),
        ("gemini-4-carbon", "medium"),
        ("claude-opus-5-5", "medium"),
        ("gpt-6.2-sol", "high"),
        ("gemini-4-neon", "medium"),
        ("gpt-6.2-sol", "medium"),
        ("gemini-4-hydrogen", "medium"),
        ("gpt-6-sol", "medium"),
        ("gpt-6.1-terra", "medium"),
        ("gpt-6-luna", "medium"),
    }
    rows = [r for r in data["leaderboard"] if (r["model"], r["effort"]) in want]
    rows.sort(key=lambda r: (r["ood_rate"], -r["ood_output_tokens"]["median"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    y = np.arange(len(rows))
    rates = [100.0 * r["ood_rate"] for r in rows]
    err_lo = [max(0.0, 100.0 * (r["ood_rate"] - r["ood_ci95"][0])) for r in rows]
    err_hi = [max(0.0, 100.0 * (r["ood_ci95"][1] - r["ood_rate"])) for r in rows]
    colors = [LAB_COLORS.get(r["lab"], "#6B7280") for r in rows]
    ylabels = [f"{r['model']} ({r['effort']})" for r in rows]

    ax1.barh(y, rates, color=colors, alpha=0.88, height=0.66, edgecolor="#1F2937", linewidth=0.6)
    ax1.errorbar(rates, y, xerr=[err_lo, err_hi], fmt="none", ecolor="#111827", elinewidth=1.2, capsize=3)
    for i, r in enumerate(rows):
        if rates[i] >= 90:
            x_in = max(6.0, rates[i] - err_lo[i] - 2.5)
            ax1.text(x_in, i, f"{r['ood_passed']}/32 ({rates[i]:.1f}%)", va="center", ha="right", color="white", fontweight="bold", fontsize=8.8)
        else:
            x_pos = min(102.0, rates[i] + err_hi[i] + 1.5)
            ax1.text(x_pos, i, f"{r['ood_passed']}/32 ({rates[i]:.1f}%)", va="center", ha="left", color="#111827", fontweight="bold", fontsize=8.8)

    ax1.set_yticks(y)
    ax1.set_yticklabels(ylabels, fontsize=9.5)
    ax1.set_xlim(0, 112)
    ax1.set_xlabel("Overall Pass@1 on FrontierLang-Bench (%, 32 Tasks, Wilson 95% CI)")
    ax1.set_title("A. Cross-Lab Leaderboard (Zero Tools)")
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    from matplotlib.patches import Patch
    ax1.legend(
        handles=[Patch(facecolor=c, label=lab) for lab, c in LAB_COLORS.items()],
        loc="lower right", frameon=True, fontsize=9,
    )

    # Heatmap on right panel (same row order, top-down flipped to match barh!)
    pillars = ["markov", "ca_sync", "grid2d", "deep_trace"]
    mat = np.zeros((len(rows), 4))
    for i, r in enumerate(rows):
        for j, p in enumerate(pillars):
            mat[i, j] = 100.0 * (r["per_pillar"][p]["rate"] or 0.0)

    im = ax2.imshow(mat, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto", origin="lower")
    for i, r in enumerate(rows):
        for j, p in enumerate(pillars):
            k = r["per_pillar"][p]["passed"]
            n = r["per_pillar"][p]["total"]
            pct = mat[i, j]
            txt_col = "white" if (pct < 30 or pct > 82) else "#111827"
            ax2.text(j, i, f"{k}/{n}\n({pct:.0f}%)", ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_col)

    ax2.set_xticks(range(4))
    ax2.set_xticklabels([PILLAR_SHORT[p] for p in pillars], fontsize=9.5)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_title("B. Per-Pillar Pass@1 & Double Dissociation")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Pillar Pass@1 (%)")

    plt.suptitle("FrontierLang-Bench: Cross-Lab Out-of-Distribution Programming Language Generalization", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG_DIR / "fig2_crosslab_leaderboard.png", dpi=220)
    plt.close(fig)


def fig3_compute_efficiency_pareto(data: dict[str, Any]) -> None:
    rows = [r for r in data["leaderboard"] if r["complete_32"] and r["ood_output_tokens"]["median"] > 0]
    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    by_key = {r["key"]: r for r in rows}

    # Draw effort arrows first
    effort_chains = [
        ("gemini-4-carbon", ["low", "medium"], "#1A73E8"),
        ("gemini-4-neon", ["low", "medium"], "#2563EB"),
        ("gpt-6.2-sol", ["low", "medium", "high"], "#059669"),
    ]
    for model, effs, col in effort_chains:
        pts = [by_key[f"{model}:{e}"] for e in effs if f"{model}:{e}" in by_key]
        for a, b in zip(pts, pts[1:]):
            ax.annotate(
                "",
                xy=(b["ood_output_tokens"]["median"], 100.0 * b["ood_rate"]),
                xytext=(a["ood_output_tokens"]["median"], 100.0 * a["ood_rate"]),
                arrowprops=dict(arrowstyle="->", color=col, lw=1.8, linestyle="--", alpha=0.75, shrinkA=6, shrinkB=6),
            )

    markers = {"low": "v", "medium": "o", "high": "^"}
    offsets = {
        "gpt-6.2-astra:medium": (10, -14),
        "gemini-4-carbon:medium": (12, 0),
        "claude-opus-5-5:medium": (-55, 13),
        "gpt-6.2-sol:high": (-98, -10),
        "gemini-4-neon:medium": (12, -10),
        "gemini-4-neon:low": (-52, -28),
        "gpt-6.2-sol:medium": (10, -14),
        "gpt-6.2-sol:low": (-62, 8),
        "gemini-4-hydrogen:medium": (10, -4),
        "gemini-4-carbon:low": (10, -4),
        "gpt-6-sol:medium": (10, -4),
        "gpt-6.1-terra:medium": (10, -4),
        "gpt-6-luna:medium": (10, 5),
    }

    for r in rows:
        x = max(50.0, r["ood_output_tokens"]["median"])
        y = 100.0 * r["ood_rate"]
        col = LAB_COLORS.get(r["lab"], "#6B7280")
        mk = markers.get(r["effort"], "o")
        ax.scatter(x, y, s=110, color=col, marker=mk, edgecolor="#111827", linewidth=0.9, zorder=5)
        dx, dy = offsets.get(r["key"], (8, 4))
        x_lbl = f"{x/1000:.1f}k" if x >= 500 else f"{x:.0f}"
        lbl = f"{r['model']}:{r['effort']}\n({y:.0f}%, {x_lbl})"
        ax.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.2, color="#111827", fontweight="bold" if y >= 87 else "normal")

    ax.set_xscale("log")
    ax.set_xlim(50, 145000)
    ax.set_ylim(-6, 110)
    ax.set_xlabel("Median Total Output Tokens per OOD Task (Log Scale; Includes Reasoning/Thinking Tokens)")
    ax.set_ylabel("FrontierLang-Bench Overall Pass@1 (%)")
    ax.set_title("Compute-Accuracy Pareto Frontier: 9x–20x Cross-Lab Output Token Gap")
    ax.grid(True, which="both", linestyle=":", alpha=0.45)

    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=LAB_COLORS["OpenAI"], markeredgecolor="#111", markersize=9, label="OpenAI"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=LAB_COLORS["Google"], markeredgecolor="#111", markersize=9, label="Google"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=LAB_COLORS["Anthropic"], markeredgecolor="#111", markersize=9, label="Anthropic"),
        Line2D([0], [0], marker="v", color="w", markerfacecolor="#6B7280", markeredgecolor="#111", markersize=8, label="low effort"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#6B7280", markeredgecolor="#111", markersize=8, label="medium effort"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#6B7280", markeredgecolor="#111", markersize=8, label="high effort"),
    ]
    ax.legend(handles=handles, loc="lower right", ncol=2, frameon=True, fontsize=8.8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_compute_efficiency_pareto.png", dpi=220)
    plt.close(fig)


def fig4_python_control_and_tax(data: dict[str, Any]) -> None:
    py_map = data["python_control_and_compute_tax"]
    order = [
        "gpt-6.2-astra:medium",
        "gemini-4-carbon:medium",
        "gemini-4-neon:medium",
        "gpt-6.2-sol:medium",
        "gemini-4-hydrogen:medium",
    ]
    models = [m for m in order if m in py_map]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))

    # Left: Paired Pass@1 Python vs OOD
    x = np.arange(len(models))
    w = 0.36
    py_rates = [100.0 * py_map[m]["python_rate"] for m in models]
    ood_rates = [100.0 * py_map[m]["ood_paired_rate"] for m in models]

    b1 = ax1.bar(x - w / 2, py_rates, width=w, label="Matched Python Control", color="#64748B", edgecolor="#1F2937", linewidth=0.6)
    b2 = ax1.bar(x + w / 2, ood_rates, width=w, label="Paired OOD Synthesis (Markov+CA+Grid2D)", color="#2563EB", edgecolor="#1F2937", linewidth=0.6)
    for rect, m in zip(b1, models):
        n = py_map[m]["n_paired"]
        k = py_map[m]["python_passed"]
        ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5, f"{k}/{n}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#334155")
    for rect, m in zip(b2, models):
        n = py_map[m]["n_paired"]
        k = py_map[m]["ood_paired_passed"]
        ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5, f"{k}/{n}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1D4ED8")

    short_labels = [m.replace(":medium", "") for m in models]
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, rotation=16, ha="right", fontsize=9)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Pass@1 on Identical Paired Algorithms (%)")
    ax1.set_title("A. Algorithmic Control: 100% Python vs. OOD Drop")
    ax1.legend(loc="lower left", frameon=True, fontsize=8.8)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Right: Paired Output Token Compute Tax Ratio by Pillar (solved pairs only)
    pillars = ["markov", "ca_sync", "grid2d"]
    p_colors = {"markov": "#DC2626", "ca_sync": "#D97706", "grid2d": "#059669"}
    w2 = 0.25
    for idx, p in enumerate(pillars):
        vals = [py_map[m]["by_pillar_tax"].get(p, {}).get("median_output_ratio", 0.0) for m in models]
        pos = x + (idx - 1) * w2
        bars = ax2.bar(pos, vals, width=w2, label=PILLAR_SHORT[p], color=p_colors[p], alpha=0.88, edgecolor="#1F2937", linewidth=0.5)
        for rect, v in zip(bars, vals):
            if v > 0:
                ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.8, f"{v:.0f}x", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax2.axhline(1.0, color="#111827", linestyle="--", linewidth=1.0, alpha=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, rotation=16, ha="right", fontsize=9)
    ax2.set_ylabel("Median Output Token Ratio (OOD / Python, Solved Pairs)")
    ax2.set_title("B. Cognitive Compute Tax Multiplier by Paradigm")
    ax2.legend(loc="upper right", frameon=True, fontsize=8.8)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    plt.suptitle("Paired Algorithmic Control: Failures & 8x–54x Token Inflation Stem Purely from Language Paradigm", fontsize=12.5, fontweight="bold", y=0.99)
    fig.text(
        0.01, 0.005,
        "Note: gpt-6.2-sol Python control covered 12/22 paired tasks (Markov + CA-Sync) before OpenAI 5h quota pause; its Grid2D paired ratio is omitted.",
        fontsize=8, color="#4B5563",
    )
    plt.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(FIG_DIR / "fig4_python_control_and_tax.png", dpi=220)
    plt.close(fig)


def fig5_effort_ablation_and_boss(data: dict[str, Any]) -> None:
    lb = {r["key"]: r for r in data["leaderboard"]}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))

    # Left: Pillar-level effort scaling for carbon (low->med), sol-6.2 (low->med->high), neon (low->med->high on markov)
    groups = [
        ("Carbon\n(low)", lb.get("gemini-4-carbon:low")),
        ("Carbon\n(med)", lb.get("gemini-4-carbon:medium")),
        ("GPT-6.2-Sol\n(low)", lb.get("gpt-6.2-sol:low")),
        ("GPT-6.2-Sol\n(med)", lb.get("gpt-6.2-sol:medium")),
        ("GPT-6.2-Sol\n(high)", lb.get("gpt-6.2-sol:high")),
        ("Neon\n(low)", lb.get("gemini-4-neon:low")),
        ("Neon\n(med)", lb.get("gemini-4-neon:medium")),
    ]
    groups = [(lbl, r) for lbl, r in groups if r is not None]
    x = np.arange(len(groups))
    pillars = ["markov", "ca_sync", "grid2d", "deep_trace"]
    p_cols = {"markov": "#DC2626", "ca_sync": "#D97706", "grid2d": "#059669", "deep_trace": "#2563EB"}
    w = 0.19
    for idx, p in enumerate(pillars):
        vals = [100.0 * (r["per_pillar"][p]["rate"] or 0.0) for _, r in groups]
        ax1.bar(x + (idx - 1.5) * w, vals, width=w, label=PILLAR_SHORT[p], color=p_cols[p], alpha=0.88, edgecolor="#1F2937", linewidth=0.45)

    # Add Neon:high markov bar if available
    if "gemini-4-neon:high" in lb and lb["gemini-4-neon:high"]["per_pillar"]["markov"]["total"] > 0:
        nh = lb["gemini-4-neon:high"]["per_pillar"]["markov"]
        ax1.annotate(
            f"Neon:high Markov:\n{nh['passed']}/{nh['total']} ({100*nh['rate']:.0f}%)",
            xy=(len(groups) - 1 - 1.5 * w, 100 * (groups[-1][1]["per_pillar"]["markov"]["rate"] or 0) + 1.5),
            xytext=(len(groups) - 1.55, 111),
            fontsize=8.2, fontweight="bold", color="#991B1B",
            arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.1),
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups], fontsize=8.8)
    ax1.set_ylim(0, 128)
    ax1.set_ylabel("Pillar Pass@1 (%)")
    ax1.set_title("A. Compute-Bounded Generalization Across Effort Tiers")
    ax1.legend(loc="upper left", ncol=2, frameon=True, fontsize=8.2)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Right: PotetoMarkov-Boss Apex Probe
    boss = data["boss_markov_probe"]["by_model"]
    mb02 = data["boss_markov_probe"]["mb02_unseen_64_127_audit"]
    b_order = [
        "gpt-6.2-astra:medium",
        "gemini-4-carbon:medium",
        "gemini-4-neon:medium",
        "gpt-6.2-sol:medium",
    ]
    b_keys = [k for k in b_order if k in boss]
    bx = np.arange(len(b_keys))
    brates = [100.0 * boss[k]["rate"] for k in b_keys]
    blo = [max(0.0, 100.0 * (boss[k]["rate"] - boss[k]["ci95"][0])) for k in b_keys]
    bhi = [max(0.0, 100.0 * (boss[k]["ci95"][1] - boss[k]["rate"])) for k in b_keys]
    bcols = [LAB_COLORS["OpenAI"] if "gpt" in k else LAB_COLORS["Google"] for k in b_keys]

    ax2.bar(bx, brates, width=0.52, color=bcols, alpha=0.88, edgecolor="#1F2937", linewidth=0.7)
    ax2.errorbar(bx, brates, yerr=[blo, bhi], fmt="none", ecolor="#111827", elinewidth=1.2, capsize=3)
    for i, k in enumerate(b_keys):
        b = boss[k]
        aud = mb02.get(k, {})
        gen_txt = f"\nmb02 unseen: {aud.get('unseen_64_127_passed','?')}/{aud.get('unseen_64_127_total','?')}" if aud else ""
        ax2.text(
            i,
            min(106.0, brates[i] + bhi[i] + 2.0),
            f"{b['passed']}/{b['total']} ({brates[i]:.0f}%)\nmed {b['output_tokens']['median']/1000:.1f}k out{gen_txt}",
            ha="center", va="bottom", fontsize=8.2, fontweight="bold",
        )

    ax2.set_xticks(bx)
    ax2.set_xticklabels([k.replace(":medium", "") for k in b_keys], fontsize=9.2)
    ax2.set_ylim(0, 126)
    ax2.set_ylabel("PotetoMarkov-Boss Pass@1 (%, 6 Tasks, Wilson 95% CI)")
    ax2.set_title("B. PotetoMarkov-Boss (143–303 Rules) & OOD Extrapolation")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_effort_ablation_and_boss.png", dpi=220)
    plt.close(fig)


def fig6_error_taxonomy_and_hardness(data: dict[str, Any]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Left: Stacked failure taxonomy by pillar (9 core medium models)
    by_p = data["error_taxonomy_core9_medium"]["by_pillar"]
    pillars = ["markov", "ca_sync", "grid2d", "deep_trace"]
    cats = [
        ("WrongAnswer_Or_Stalled", "Wrong Answer / Stalled", "#DC2626"),
        ("StepOrLengthOverflow", "Step / Length Overflow", "#F59E0B"),
        ("GridRuntime_StackOrInput", "Grid2D Stack / Input Error", "#10B981"),
        ("WrongTraceOutput", "Wrong Trace Output", "#2563EB"),
        ("CA_SyncFailure", "CA Sync / DidNotFire", "#8B5CF6"),
        ("Syntax_ParseError", "Syntax / Parse Error", "#6B7280"),
    ]
    x = np.arange(len(pillars))
    bottom = np.zeros(len(pillars))
    totals = np.array([sum(by_p.get(p, {}).values()) for p in pillars], dtype=float)

    for cat_key, cat_lbl, col in cats:
        counts = np.array([by_p.get(p, {}).get(cat_key, 0) for p in pillars], dtype=float)
        pcts = np.where(totals > 0, 100.0 * counts / totals, 0.0)
        ax1.bar(x, pcts, bottom=bottom, width=0.58, label=cat_lbl, color=col, alpha=0.88, edgecolor="white", linewidth=0.6)
        for i, (cnt, pct) in enumerate(zip(counts, pcts)):
            if pct >= 10:
                ax1.text(i, bottom[i] + pct / 2, f"{int(cnt)}\n({pct:.0f}%)", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        bottom += pcts

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{PILLAR_SHORT[p]}\n(n={int(totals[i])} fails)" for i, p in enumerate(pillars)], fontsize=9)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Share of Failures Across 9 Core Models (%)")
    ax1.set_title("A. Failure Mode Signatures by Paradigm")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, fontsize=8.3)

    # Right: Top 12 hardest individual tasks across 9 core medium models
    hard = data["task_hardness_core9_medium"][:12]
    hard = list(reversed(hard))
    hy = np.arange(len(hard))
    p_cols = {"markov": "#DC2626", "ca_sync": "#D97706", "grid2d": "#059669", "deep_trace": "#2563EB"}
    h_rates = [100.0 * t["solve_rate"] for t in hard]
    h_cols = [p_cols[t["pillar"]] for t in hard]
    h_lbls = [f"[{PILLAR_SHORT[t['pillar']]}] {t['task_id']}" for t in hard]

    ax2.barh(hy, h_rates, color=h_cols, alpha=0.85, height=0.68, edgecolor="#1F2937", linewidth=0.5)
    for i, t in enumerate(hard):
        ax2.text(h_rates[i] + 1.5, i, f"{t['solved']}/{t['total_core_models']} ({h_rates[i]:.0f}%)", va="center", ha="left", fontsize=8.5, fontweight="bold")
    ax2.set_yticks(hy)
    ax2.set_yticklabels(h_lbls, fontsize=8.4)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Pass@1 Across 9 Core Medium Models (%)")
    ax2.set_title("B. 12 Hardest Tasks in FrontierLang-Bench")
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig6_error_taxonomy_and_hardness.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    data = load_stats()
    fig1_screening_ladder(data)
    fig2_crosslab_leaderboard(data)
    fig3_compute_efficiency_pareto(data)
    fig4_python_control_and_tax(data)
    fig5_effort_ablation_and_boss(data)
    fig6_error_taxonomy_and_hardness(data)
    print(f"Generated 6 figures in {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
