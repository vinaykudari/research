"""Generate publication-grade Phase 3 figures from results/phase3_summary.json.

Produces:
  - figures/fig5_weave_mechanistic_crosslab.png
  - figures/fig6_two_regime_crosslab_wall.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

INK = "#152d44"
GREY = "#4a5d70"
LIGHT_GRID = "#dce4ec"
PAPER = "#f8fafc"
ASTRA_BLUE = "#1d6fa5"
NEON_TEAL = "#0a8775"
OPUS_CORAL = "#c85a32"


def plot_fig5_weave_mechanistic(summary: dict) -> None:
    w3 = summary["weave_phase3"]
    py_ctrl = summary["python_controls"]
    astra_p = w3["profiles"].get("gpt-6.3-astra:medium", {})
    neon_p = w3["profiles"].get("gemini-4-neon:medium", {})
    contrasts = w3.get("astra_contrasts", {})
    cl = w3.get("cross_lab_contrasts", {})

    arm_spec = [
        ("w3_py_algo", "Python 3\nAlgorithmic Solver", True),
        ("w3_all_chrono", "All 6 Stages\n(Chronological)", False),
        ("w3_all_split", "All 6 Stages\n(Target at Top)", False),
        ("w3_even_rule", "Stages 2 & 4\n+ Decode Rule", False),
        ("w3_endpoints", "Endpoints Only\n(No Hints)", False),
        ("w3_py_literal", "Python 3 Literal\n(Stages 2 & 4)", False),
        ("w3_even_chrono", "Stages 2 & 4\n(Chronological)", False),
        ("w3_even_split", "Stages 2 & 4\n(Target at Top)", False),
    ]

    labels = [lbl for _, lbl, _ in arm_spec]
    y = np.arange(len(arm_spec))

    def _get_stats(prof_dict: dict, prof_name: str, key: str, is_algo: bool):
        d = py_ctrl.get(prof_name, {}).get(key) if is_algo else prof_dict.get(key)
        if not d or d["n"] == 0:
            return None
        pct = 100.0 * d["passed"] / d["n"]
        lo, hi = d["wilson95"]
        err_lo = max(0.0, pct - 100.0 * lo)
        err_hi = max(0.0, 100.0 * hi - pct)
        return pct, err_lo, err_hi, d["passed"], d["n"], d.get("median_output_tokens_returned")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.6, 7.2), gridspec_kw={"width_ratios": [1.32, 1.05]}, facecolor=PAPER
    )
    fig.subplots_adjust(left=0.14, right=0.97, top=0.81, bottom=0.16, wspace=0.22)

    # Panel A: Horizontal grouped bars (Pass@1 + Wilson 95% CI)
    ax1.set_facecolor("white")
    h = 0.36
    for idx, (key, _, is_algo) in enumerate(arm_spec):
        a = _get_stats(astra_p, "gpt-6.3-astra:medium", key, is_algo)
        n = _get_stats(neon_p, "gemini-4-neon:medium", key, is_algo)
        if a is not None:
            pct, elo, ehi, k, tot, _ = a
            ax1.barh(idx + h / 2, pct, height=h, color=ASTRA_BLUE, alpha=0.92,
                     label="gpt-6.3-astra:medium (N=20)" if idx == 0 else "")
            ax1.errorbar(pct, idx + h / 2, xerr=[[elo], [ehi]], fmt="none",
                         ecolor=INK, elinewidth=1.1, capsize=2.8, alpha=0.75)
            ax1.text(min(102.5, pct + ehi + 1.8), idx + h / 2, f"{k}/{tot} ({pct:.0f}%)",
                     va="center", ha="left", fontsize=8.6, color=INK, fontweight="bold")
        if n is not None:
            pct, elo, ehi, k, tot, _ = n
            ax1.barh(idx - h / 2, pct, height=h, color=NEON_TEAL, alpha=0.92,
                     label=f"gemini-4-neon:medium (N={tot})" if idx == 1 else "")
            ax1.errorbar(pct, idx - h / 2, xerr=[[elo], [ehi]], fmt="none",
                         ecolor=INK, elinewidth=1.1, capsize=2.8, alpha=0.75)
            ax1.text(min(102.5, pct + ehi + 1.8), idx - h / 2, f"{k}/{tot} ({pct:.0f}%)",
                     va="center", ha="left", fontsize=8.6, color=NEON_TEAL, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.3, color=INK)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 128)
    ax1.set_xlabel("Exact Pass@1 (%)  [95% Wilson CI]", fontsize=10, color=INK, fontweight="bold")
    ax1.set_title("A. Controlled PotetoWeave Arms & Python Controls", fontsize=11.5,
                  color=INK, fontweight="bold", loc="left", pad=28)
    ax1.grid(axis="x", color=LIGHT_GRID, linestyle="--", linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), frameon=True,
               facecolor="white", edgecolor=LIGHT_GRID, fontsize=8.8, ncol=2)

    # Panel B: Reasoning Compute (log tokens) vs Exact Pass@1 across arms
    ax2.set_facecolor("white")
    astra_points = [
        ("w3_all_chrono", "All-Chrono", (10, -3)),
        ("w3_all_split", "All-Split", (10, -3)),
        ("w3_even_rule", "Even+Rule", (10, -2)),
        ("w3_endpoints", "Endpoints", (-8, 11)),
        ("w3_py_literal", "Py-Literal", (-58, -3)),
        ("w3_even_chrono", "Even-Chrono", (-72, -3)),
        ("w3_even_split", "Even-Split", (10, -4)),
    ]
    for key, sname, (dx, dy) in astra_points:
        if key in astra_p and astra_p[key].get("median_output_tokens_returned"):
            tok = astra_p[key]["median_output_tokens_returned"]
            pct = astra_p[key]["pct"]
            ax2.scatter(tok, pct, s=90, color=ASTRA_BLUE, edgecolor="white", linewidth=1.2, zorder=4)
            ax2.annotate(sname, (tok, pct), xytext=(dx, dy), textcoords="offset points",
                         fontsize=8.3, color=ASTRA_BLUE, fontweight="bold")

    # Neon points sit cleanly on y=100% from 8.2k to 20.4k tokens; stagger labels with crisp leader lines
    neon_points = [
        ("w3_all_split", "All-Split (8.2k)", (3200, 86)),
        ("w3_all_chrono", "All-Chrono (8.2k)", (2600, 111)),
        ("w3_even_rule", "Even+Rule (10.5k)", (9200, 77)),
        ("w3_even_chrono", "Even-Chrono (13.9k)", (26000, 111)),
        ("w3_py_literal", "Py-Literal (14.6k)", (16500, 67)),
        ("w3_endpoints", "Endpoints (20.4k)", (31000, 86)),
    ]
    for key, sname, (tx, ty) in neon_points:
        if key in neon_p and neon_p[key].get("median_output_tokens_returned"):
            tok = neon_p[key]["median_output_tokens_returned"]
            pct = neon_p[key]["pct"]
            ax2.scatter(tok, pct, s=90, marker="D", color=NEON_TEAL, edgecolor="white", linewidth=1.2, zorder=5)
            ax2.annotate(
                sname, xy=(tok, pct), xytext=(tx, ty), textcoords="data",
                fontsize=7.9, color=NEON_TEAL, fontweight="bold", ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color=NEON_TEAL, lw=0.8, alpha=0.65),
            )

    # Highlight Astra's Partial-Hint Trap (Endpoints -> Even-Split)
    if "w3_endpoints" in astra_p and "w3_even_split" in astra_p:
        x0, y0 = astra_p["w3_endpoints"]["median_output_tokens_returned"], astra_p["w3_endpoints"]["pct"]
        x1, y1 = astra_p["w3_even_split"]["median_output_tokens_returned"], astra_p["w3_even_split"]["pct"]
        ax2.annotate(
            "", xy=(x1 * 1.15, y1 + 4), xytext=(x0 * 0.90, y0 - 4),
            arrowprops=dict(arrowstyle="->", color=OPUS_CORAL, lw=1.9, ls="--"),
        )
        ax2.text(2600, 31, "Partial-Hint Trap\n(-3.1× tokens,\n-40pp pass)",
                 fontsize=8.3, color=OPUS_CORAL, fontweight="bold", ha="center",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f0", edgecolor="#e6b8a2", lw=0.8))

    ax2.set_xscale("log")
    ax2.set_xlim(95, 72000)
    ax2.set_ylim(-5, 119)
    ax2.set_xlabel("Median Output Tokens (log scale)", fontsize=10, color=INK, fontweight="bold")
    ax2.set_ylabel("Exact Pass@1 (%)", fontsize=10, color=INK, fontweight="bold")
    ax2.set_title("B. 13×–53× Cross-Lab Reasoning Compute Chasm", fontsize=11.5,
                  color=INK, fontweight="bold", loc="left", pad=28)
    ax2.grid(True, which="major", color=LIGHT_GRID, linestyle="--", linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Clean footer summarizing pre-registered paired tests without obstructing any bars
    c_rule = contrasts.get("w3_even_chrono__vs__w3_even_rule", {})
    c_trap = contrasts.get("w3_endpoints__vs__w3_even_split", {})
    c_lay = contrasts.get("w3_all_split__vs__w3_all_chrono", {})
    c_cl = cl.get("w3_even_chrono", {})
    footer = (
        f"Pre-registered exact paired tests — Astra 6.3 (N=20): "
        f"Rule jump 25%→70% (McNemar p={c_rule.get('p', 1):.3f}, MILP flips p={c_rule.get('repair_cost', {}).get('p', 1):.4f}, BH q={c_rule.get('repair_cost', {}).get('q_bh', 1):.3f})  |  "
        f"Hint trap 55%→15% (p={c_trap.get('p', 1):.3f})  |  "
        f"Layout fix 75%→100% (p={c_lay.get('p', 1):.3f}, 5–0)\n"
        f"Cross-lab (N=10 shared seeds): Neon 10/10 vs Astra 6.3 2/10 on Stages 2 & 4 chronological "
        f"(McNemar p={c_cl.get('p', 1):.4f}, BH q={c_cl.get('q_bh', 1):.4f}); hints monotonically cut Neon tokens 20.4k→13.9k→10.5k→8.2k at 100% pass."
    )
    fig.text(0.5, 0.032, footer, fontsize=8.4, color=GREY, ha="center", va="bottom", linespacing=1.45)

    fig.suptitle(
        "PotetoWeave Phase 3: Premature Commitment vs. Cross-Lab Long-CoT Execution (Fresh Seeds 62964–62983)",
        fontsize=13.5, fontweight="bold", color=INK, y=0.955,
    )
    fig.text(
        0.5, 0.905,
        "Both models write 100% general Python solvers (20/20 unseen networks). Partial-trace failure is model-specific short-CoT calibration, not universal.",
        fontsize=9.6, color=GREY, ha="center",
    )
    out = FIGURES / "fig5_weave_mechanistic_crosslab.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig6_two_regime_wall(summary: dict) -> None:
    apex_lb = summary["unified_apex"]["leaderboard"]
    v2 = summary["v2_crosslab"]["profiles"]
    high_wall = summary.get("high_effort_wall", {})

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.6, 7.1), gridspec_kw={"width_ratios": [1.18, 1.02]}, facecolor=PAPER
    )
    fig.subplots_adjust(left=0.14, right=0.97, top=0.76, bottom=0.15, wspace=0.24)

    # Panel A: Complete 6-Model, 3-Lab ApexReal-Bench Stacked Breakdown (N=24)
    ax1.set_facecolor("white")
    order = [
        ("gpt-6.2-astra:medium", "GPT-6.2 Astra\n(OpenAI)"),
        ("gemini-4-neon:medium", "Gemini 4 Neon\n(Google)"),
        ("gpt-6.3-astra:medium", "GPT-6.3 Astra\n(OpenAI)"),
        ("gemini-4-carbon:medium", "Gemini 4 Carbon\n(Google)"),
        ("claude-opus-5-5:medium", "Claude Opus 5.5\n(Anthropic)"),
        ("claude-sonnet-5-5:medium", "Claude Sonnet 5.5\n(Anthropic)"),
    ]
    pillars = [
        ("apex_q_synth", "PotetoQ Synth (6)", "#1b4965"),
        ("apex_mpc_synth", "PotetoMPC Synth (6)", "#2c7da0"),
        ("apex_q_trace", "PotetoQ Trace (6)", "#62b6cb"),
        ("apex_tile_synth", "PotetoTile Synth (6)", "#bee9e8"),
    ]
    y = np.arange(len(order))
    lefts = np.zeros(len(order))
    for pkey, plabel, pcol in pillars:
        vals = np.array([apex_lb[m]["by_track"][pkey]["passed"] for m, _ in order], dtype=float)
        ax1.barh(y, vals, left=lefts, height=0.56, color=pcol, edgecolor="white", linewidth=0.9, label=plabel)
        for i, v in enumerate(vals):
            if v >= 2:
                txt_col = "white" if pkey in ("apex_q_synth", "apex_mpc_synth") else INK
                ax1.text(lefts[i] + v / 2, i, f"{int(v)}", ha="center", va="center",
                         fontsize=9, fontweight="bold", color=txt_col)
        lefts += vals

    for i, (m, _) in enumerate(order):
        tot = apex_lb[m]["overall"]["passed"]
        pct = apex_lb[m]["overall"]["pct"]
        tok = apex_lb[m]["overall"]["median_output_tokens_returned"]
        tok_s = f"{tok/1000:.1f}k" if tok and tok >= 1000 else f"{tok}"
        ax1.text(tot + 0.45, i, f"{tot}/24 ({pct:.1f}%) · {tok_s} tok",
                 va="center", ha="left", fontsize=8.8, fontweight="bold", color=INK)

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in order], fontsize=9.2, color=INK)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 33.5)
    ax1.set_xticks([0, 6, 12, 18, 24])
    ax1.set_xlabel("Tasks Passed (out of 24)", fontsize=10, color=INK, fontweight="bold")
    ax1.set_title("A. Complete 6-Model, 3-Lab ApexReal-Bench (medium)", fontsize=11.3,
                  color=INK, fontweight="bold", loc="left", pad=46)
    ax1.grid(axis="x", color=LIGHT_GRID, linestyle="--", linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), frameon=True,
               facecolor="white", edgecolor=LIGHT_GRID, fontsize=8.3, ncol=2)

    # Panel B: Cross-Lab Double Dissociation on Astra 6.3's 6 New Synthesis Languages (v2)
    ax2.set_facecolor("white")
    langs = ["PotetoSuperopt", "PotetoTap", "PotetoPipe", "PotetoWeave", "PotetoCAM", "PotetoRelay"]
    short_l = ["Superopt\n(ARX S256)", "Tap\n(FIR DAG)", "Pipe\n(Mod Sched)", "Weave\n(SIMD Swap)", "CAM\n(TCAM)", "Relay\n(FSM Min)"]
    x = np.arange(len(langs))
    w = 0.19

    a_dir = [v2["gpt-6.3-astra:medium"]["by_language"][l]["direct"]["passed"] for l in langs]
    a_gui = [v2["gpt-6.3-astra:medium"]["by_language"][l]["guided"]["passed"] for l in langs]
    n_dir = [v2["gemini-4-neon:medium"]["by_language"][l]["direct"]["passed"] for l in langs]
    n_gui = [v2["gemini-4-neon:medium"]["by_language"][l]["guided"]["passed"] for l in langs]

    ax2.bar(x - 1.5 * w, a_dir, width=w, color="#8ecae6", edgecolor=ASTRA_BLUE, lw=1.0, label="Astra 6.3 Direct (17/24)")
    ax2.bar(x - 0.5 * w, a_gui, width=w, color=ASTRA_BLUE, edgecolor=INK, lw=0.8, label="Astra 6.3 Guided (17/24)")
    ax2.bar(x + 0.5 * w, n_dir, width=w, color="#99e2d8", edgecolor=NEON_TEAL, lw=1.0, label="Neon Direct (16/24)")
    ax2.bar(x + 1.5 * w, n_gui, width=w, color=NEON_TEAL, edgecolor=INK, lw=0.8, label="Neon Guided (23/24)")

    for i, l in enumerate(langs):
        if a_gui[i] < a_dir[i]:
            ax2.annotate(f"{a_gui[i]-a_dir[i]}", (x[i] - 0.5 * w, a_gui[i] + 0.10),
                         ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=OPUS_CORAL)

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_l, fontsize=8.8, color=INK)
    ax2.set_ylim(0, 4.45)
    ax2.set_yticks([0, 1, 2, 3, 4])
    ax2.set_ylabel("Tasks Passed (out of 4)", fontsize=10, color=INK, fontweight="bold")
    ax2.set_title("B. Six New Synthesis Languages: Direct vs. Guided (180s)", fontsize=11.3,
                  color=INK, fontweight="bold", loc="left", pad=46)
    ax2.grid(axis="y", color=LIGHT_GRID, linestyle="--", linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), frameon=True,
               facecolor="white", edgecolor=LIGHT_GRID, fontsize=8.3, ncol=2)

    tot_h = sum(d["n"] for d in high_wall.values()) if high_wall else 0
    ok_h = sum(d["passed"] for d in high_wall.values()) if high_wall else 0
    footer = (
        f"Universal Non-Decomposable Wall persists even at gemini-4-neon:high (rescue {ok_h}/{tot_h}): "
        f"qa02 (0/8 across all models & effort tiers), ma03/ma04/ma06 (0/3 at 600s), arx02–04 (0/3 at 300s), tap04 & wv04.\n"
        f"Cross-lab v2_guided: Neon 23/24 vs Astra 6.3 17/24 (McNemar p=0.031, 25× tokens); "
        f"ApexReal-Bench: GPT-6.2 Astra 23/24 vs GPT-6.3 Astra 16/24 (McNemar p=0.016)."
    )
    fig.text(0.5, 0.025, footer, fontsize=8.4, color=GREY, ha="center", va="bottom", linespacing=1.45)

    fig.suptitle(
        "Two Regimes of Frontier Failure: Short-CoT Hint Regressions vs. Universal Non-Decomposable Walls",
        fontsize=13.5, fontweight="bold", color=INK, y=0.955,
    )
    fig.text(
        0.5, 0.905,
        "Across 932 audited zero-tool evaluations (17 real-world OOD languages), only non-decomposable global synthesis breaks all frontier labs.",
        fontsize=9.6, color=GREY, ha="center",
    )
    out = FIGURES / "fig6_two_regime_crosslab_wall.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    summary = json.loads((RESULTS / "phase3_summary.json").read_text(encoding="utf-8"))
    plot_fig5_weave_mechanistic(summary)
    plot_fig6_two_regime_wall(summary)
