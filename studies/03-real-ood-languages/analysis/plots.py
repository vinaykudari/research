#!/usr/bin/env python3
"""Generate publication-quality figures for Study 03 (Real-World OOD Languages & ApexReal-Bench)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STUDY_ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = STUDY_ROOT / "results" / "study3_summary.json"
FIG_DIR = STUDY_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

LAB_COLORS = {
    "OpenAI": "#10a37f",
    "Google": "#4285f4",
    "Anthropic": "#d97706",
}


def fig1_escalation_ladder(data: dict) -> None:
    """11-Language Escalation Ladder on gemini-4-neon:medium (Pass@1 vs Median/Max Output Tokens)."""
    neon_scr = data["screening_r1_r3"]["gemini-4-neon:medium"]["by_track"]
    neon_apex = data["apex_leaderboard"]["gemini-4-neon:medium"]["by_pillar"]

    rows = [
        ("R1: PotetoSync (Verify)", neon_scr["sync_verify"], "R1"),
        ("R1: PotetoFlux (Synth)", neon_scr["flux_synth"], "R1"),
        ("R1: PotetoFlux (Trace)", neon_scr["flux_trace"], "R1"),
        ("R1: PotetoEffect (Trace)", neon_scr["effect_trace"], "R1"),
        ("R1: PotetoSync (Synth)", neon_scr["sync_synth"], "R1"),
        ("R1: PotetoProof (Zero-SMT)", neon_scr["proof"], "R1"),
        ("R1: PotetoEffect (Synth)", neon_scr["effect_synth"], "R1"),
        ("R2: PotetoZK (Audit)", neon_scr["zk_audit"], "R2"),
        ("R2: PotetoChem (Verify)", neon_scr["chem_verify"], "R2"),
        ("R2: PotetoZK (Synth)", neon_scr["zk_synth"], "R2"),
        ("R2: PotetoNet (Trace)", neon_scr["net_trace"], "R2"),
        ("R2: PotetoQ (Synth)", neon_scr["q_synth"], "R2"),
        ("R2: PotetoNet (Synth)", neon_scr["net_synth"], "R2"),
        ("R2: PotetoSystolic (Synth)", neon_scr["sys_synth"], "R2"),
        ("R2: PotetoSystolic (Trace)", neon_scr["sys_trace"], "R2"),
        ("R2: PotetoChem (Synth)", neon_scr["chem_synth"], "R2"),
        ("R2: PotetoQ (Trace)", neon_scr["q_trace"], "R2"),
        ("R3: PotetoChem-Hard (Synth)", neon_scr["chem_hard_synth"], "R3"),
        ("R3: PotetoQ-Hard (Synth)", neon_scr["q_hard_synth"], "R3"),
        ("R3: PotetoTile (aTAM)", neon_scr["tile_synth"], "R3"),
        ("R3: PotetoMPC (FHE/MPC)", neon_scr["mpc_synth"], "R3"),
        ("R3: PotetoQ-Hard (Trace)", neon_scr["q_hard_trace"], "R3"),
        ("APEX: PotetoTile-Apex", neon_apex["apex_tile_synth"], "APEX"),
        ("APEX: PotetoQTrace-Apex", neon_apex["apex_q_trace"], "APEX"),
        ("APEX: PotetoQ-Apex Synth", neon_apex["apex_q_synth"], "APEX"),
        ("APEX: PotetoMPC-Apex Synth", neon_apex["apex_mpc_synth"], "APEX"),
    ]

    tier_colors = {"R1": "#64748b", "R2": "#3b82f6", "R3": "#f59e0b", "APEX": "#dc2626"}
    labels = [r[0] for r in rows]
    med_toks = [r[1]["median_output_tokens_passed"] / 1000.0 for r in rows]
    max_toks = [r[1]["max_output_tokens_passed"] / 1000.0 for r in rows]
    pass_rates = [100.0 * r[1]["pass_rate"] for r in rows]
    colors = [tier_colors[r[2]] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 8.2), sharey=True, gridspec_kw={"width_ratios": [1.0, 1.5]})
    y = np.arange(len(rows))

    # Left: Pass@1
    ax1.barh(y, pass_rates, color=colors, alpha=0.88, edgecolor="#1e293b", linewidth=0.5)
    ax1.set_xlim(0, 118)
    ax1.set_xlabel("Pass@1 Accuracy (%)")
    ax1.set_title("A. Pass@1 (gemini-4-neon:medium)")
    ax1.axvline(100, color="#94a3b8", linestyle="--", linewidth=0.8)
    for i, (pr, r) in enumerate(zip(pass_rates, rows)):
        txt = f"{r[1]['passed']}/{r[1]['total']} ({pr:.0f}%)"
        ax1.text(pr + 1.5, i, txt, va="center", fontsize=8.5, fontweight="bold" if pr < 100 else "normal")

    # Right: Median & Max Output Tokens (k)
    ax2.barh(y, med_toks, color=colors, alpha=0.85, edgecolor="#1e293b", linewidth=0.5, label="Median (passed)")
    ax2.scatter(max_toks, y, color="#111827", s=26, zorder=5, label="Max single task (passed)")
    for i, (m, mx) in enumerate(zip(med_toks, max_toks)):
        ax2.plot([m, mx], [i, i], color="#475569", linewidth=1.0, zorder=4)
        ax2.text(mx + 1.2, i, f"{mx:.1f}k", va="center", fontsize=8.0, color="#334155")
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Output + Thinking Tokens (thousands)")
    ax2.set_title("B. Reasoning Compute Explosion Across 11 Real Languages")
    ax2.legend(loc="upper right", frameon=True, fontsize=9)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.invert_yaxis()

    # Legend for tiers
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=tier_colors["R1"], label="Round 1: Classical Real PLs (100%)"),
        Patch(facecolor=tier_colors["R2"], label="Round 2: Exotic/ZK Real PLs (100%)"),
        Patch(facecolor=tier_colors["R3"], label="Round 3: Hardened Substrates (70k-92k cliff)"),
        Patch(facecolor=tier_colors["APEX"], label="ApexReal-Bench: Non-Decomposable Breakdown"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.99), frameon=True, fontsize=9.2)
    fig.suptitle("Study 03: From 100% Generalization Across 11 Real Languages to the Non-Decomposable Substrate Wall",
                 y=1.03, fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = FIG_DIR / "fig1_11lang_escalation_ladder.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def fig2_apex_crosslab_breakdown(data: dict) -> None:
    """3-Lab ApexReal-Bench Leaderboard & Pillar Heatmap + Matched Python Control."""
    lb = data["apex_leaderboard"]
    complete = data["apex_complete_models"]
    pillars = [
        ("apex_q_synth", "PotetoQ-Apex\nSynth (6)"),
        ("apex_mpc_synth", "PotetoMPC-Apex\nSynth (6)"),
        ("apex_q_trace", "PotetoQ-Apex\nTrace (6)"),
        ("apex_tile_synth", "PotetoTile-Apex\nSynth (6)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6), gridspec_kw={"width_ratios": [1.15, 1.25]})

    # Left: Overall & Non-Decomposable Synth (12) bar chart with Wilson 95% CIs
    models_plot = complete + ["gemini-4-carbon:medium*"]
    x = np.arange(len(complete))
    w = 0.34
    ov_rates = [100 * lb[m]["overall"]["pass_rate"] for m in complete]
    ov_lo = [max(0.0, 100 * (lb[m]["overall"]["pass_rate"] - lb[m]["overall"]["wilson_ci_95"][0])) for m in complete]
    ov_hi = [max(0.0, 100 * (lb[m]["overall"]["wilson_ci_95"][1] - lb[m]["overall"]["pass_rate"])) for m in complete]

    s12_rates = [100 * lb[m]["non_decomp_synth_12"]["pass_rate"] for m in complete]
    s12_lo = [max(0.0, 100 * (lb[m]["non_decomp_synth_12"]["pass_rate"] - lb[m]["non_decomp_synth_12"]["wilson_ci_95"][0])) for m in complete]
    s12_hi = [max(0.0, 100 * (lb[m]["non_decomp_synth_12"]["wilson_ci_95"][1] - lb[m]["non_decomp_synth_12"]["pass_rate"])) for m in complete]

    bar_colors = [LAB_COLORS[lb[m]["lab"]] for m in complete]
    ax1.bar(x - w / 2, ov_rates, width=w, color=bar_colors, alpha=0.92, edgecolor="#1e293b",
            yerr=[ov_lo, ov_hi], capsize=4, label="All 24 ApexReal Tasks")
    ax1.bar(x + w / 2, s12_rates, width=w, color=bar_colors, alpha=0.45, hatch="//", edgecolor="#1e293b",
            yerr=[s12_lo, s12_hi], capsize=4, label="Non-Decomp Synth (Q+MPC, 12)")

    for i, (r1, r2) in enumerate(zip(ov_rates, s12_rates)):
        ax1.text(i - w / 2, r1 + ov_hi[i] + 2.0, f"{r1:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax1.text(i + w / 2, r2 + s12_hi[i] + 2.0, f"{r2:.1f}%", ha="center", va="bottom", fontsize=8.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([m.replace(":medium", "\n(medium)") for m in complete], fontsize=9.2)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Pass@1 Accuracy (%) with Wilson 95% CI")
    ax1.set_title("A. 3-Lab Complete ApexReal-Bench Leaderboard (N=24)")
    ax1.axhline(100, color="#64748b", linestyle=":", linewidth=1.0, label="Matched Python 3 Control (30/30 = 100%)")
    ax1.legend(loc="lower left", frameon=True, fontsize=8.5)

    # Right: Pillar Heatmap including partial Carbon & Sol annotated clearly
    hm_models = complete + ["gemini-4-carbon:medium", "gpt-6.2-sol:medium"]
    mat = np.full((len(hm_models), len(pillars)), np.nan)
    ann = [["" for _ in pillars] for _ in hm_models]
    for r_idx, m in enumerate(hm_models):
        bp = lb[m]["by_pillar"]
        for c_idx, (pk, _) in enumerate(pillars):
            if pk in bp:
                info = bp[pk]
                mat[r_idx, c_idx] = 100.0 * info["pass_rate"]
                ann[r_idx][c_idx] = f"{info['passed']}/{info['total']}\n({100*info['pass_rate']:.0f}%)"
            else:
                ann[r_idx][c_idx] = "quota"

    cmap = plt.cm.RdYlGn.copy()
    cmap.set_bad(color="#e2e8f0")
    im = ax2.imshow(mat, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for r_idx in range(len(hm_models)):
        for c_idx in range(len(pillars)):
            val = mat[r_idx, c_idx]
            txt_color = "white" if (not np.isnan(val) and (val < 30 or val > 88)) else "#0f172a"
            ax2.text(c_idx, r_idx, ann[r_idx][c_idx], ha="center", va="center",
                     fontsize=9.2, fontweight="bold" if not np.isnan(val) else "normal", color=txt_color)

    ax2.set_xticks(np.arange(len(pillars)))
    ax2.set_xticklabels([p[1] for p in pillars], fontsize=9.2)
    ax2.set_yticks(np.arange(len(hm_models)))
    ylabels = [m.replace(":medium", "") + ("" if lb[m]["complete_24"] else " (partial)") for m in hm_models]
    ax2.set_yticklabels(ylabels, fontsize=9.2)
    ax2.set_title("B. Per-Pillar Pass@1 Breakdown Across All 6 Evaluated Models")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.03)
    cbar.set_label("Pass@1 (%)")

    fig.suptitle("ApexReal-Bench: Cross-Lab Collapse on Non-Decomposable Real-World Languages (Zero Tools)",
                 y=1.02, fontsize=13.0, fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "fig2_apex_crosslab_breakdown.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def fig3_compute_pareto_and_errors(data: dict) -> None:
    """Compute-Efficiency Pareto Frontier + ApexReal-Bench Error Taxonomy & Task Hardness."""
    lb = data["apex_leaderboard"]
    complete = data["apex_complete_models"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.15, 1.1]})

    # Left: Pareto Frontier (log median output tokens on passed tasks vs overall Pass@1)
    for m in complete:
        ov = lb[m]["overall"]
        tok = ov["median_output_tokens_passed"]
        acc = 100.0 * ov["pass_rate"]
        col = LAB_COLORS[lb[m]["lab"]]
        ax1.scatter(tok, acc, s=190, color=col, edgecolor="#0f172a", linewidth=1.2, zorder=5)
        offset = {
            "gpt-6.2-astra:medium": (1.65, -8.5),
            "gemini-4-neon:medium": (0.68, 7.0),
            "claude-opus-5-5:medium": (0.58, 7.5),
            "claude-sonnet-5-5:medium": (0.62, -9.5),
        }[m]
        ax1.annotate(
            f"{m.replace(':medium', '')}\n{acc:.1f}% | {tok:,} tok",
            xy=(tok, acc),
            xytext=(tok * offset[0], acc + offset[1]),
            fontsize=8.8,
            fontweight="bold",
            ha="center",
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.8),
        )

    ax1.set_xscale("log")
    ax1.set_xlim(700, 60000)
    ax1.set_ylim(35, 105)
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.set_xlabel("Median Output Tokens on Passed Tasks (log scale)")
    ax1.set_ylabel("ApexReal-Bench Overall Pass@1 (%)")
    ax1.set_title("A. Compute-Efficiency Frontier (10.6x-21.0x Astra Gap)")

    # Right: Per-task pass count across the 4 complete models on the 12 hardest Apex tasks
    th = data["apex_task_hardness"]
    hard_items = sorted(
        [(tid, info) for tid, info in th.items() if info["passed_complete_models"] < 4],
        key=lambda kv: (kv[1]["passed_complete_models"], kv[0]),
    )
    t_labels = [tid.replace("_", " ").replace(" crystal", "").replace(" scrambled", "")[:29] for tid, _ in hard_items]
    t_counts = [info["passed_complete_models"] for _, info in hard_items]
    t_colors = ["#dc2626" if c == 0 else ("#f97316" if c == 1 else ("#eab308" if c == 2 else "#3b82f6")) for c in t_counts]

    y = np.arange(len(hard_items))
    ax2.barh(y, t_counts, color=t_colors, alpha=0.88, edgecolor="#1e293b", linewidth=0.6)
    ax2.set_yticks(y)
    ax2.set_yticklabels(t_labels, fontsize=8.7)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 4.6)
    ax2.set_xticks([0, 1, 2, 3, 4])
    ax2.set_xlabel("Models Passing (out of 4 Complete Models)")
    ax2.set_title("B. Hardest Unsolved / Partially Solved ApexReal Tasks")
    for i, c in enumerate(t_counts):
        ax2.text(c + 0.08, i, f"{c}/4", va="center", fontsize=9.0, fontweight="bold")

    fig.suptitle("Study 03: Efficiency Asymmetry and Exact Task-Level Failure Profile",
                 y=1.02, fontsize=13.0, fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "fig3_compute_pareto_and_errors.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    fig1_escalation_ladder(data)
    fig2_apex_crosslab_breakdown(data)
    fig3_compute_pareto_and_errors(data)


if __name__ == "__main__":
    main()
