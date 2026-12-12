"""Render the per-instance PotetoWeave audit from the replayed scores."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
INK = "#152d44"
GREY = "#495e70"
TEAL = "#076c64"
PAPER = "#f5f8fa"


def panel(ax, profile, rows, title):
    ax.set(xlim=(-5.1, 14), ylim=(len(rows) + .2, -1.8))
    ax.axis("off")
    ax.text(-5, -1.3, title, weight="bold", color=INK, fontsize=13)
    ids = sorted(profile["tracks"][rows[0][0]]["tasks"])
    for i, k in enumerate(ids):
        ax.text(i + .5, -.26, k[-2:], color=GREY, ha="center", fontsize=10)
    ax.text(13, -.26, "Pass", ha="center", color=GREY, fontsize=10)
    for y, (track, name) in enumerate(rows):
        result = profile["tracks"][track]
        ax.text(-5, y+.5, name, va="center", color=INK, fontsize=11)
        ax.text(13, y+.5, f"{result['passed']}/{result['n']}", ha="center", va="center",
                color=INK, fontsize=11, weight="bold")
        for x, k in enumerate(ids):
            status = result["tasks"][k]
            if status == "pass":
                label, bg, fg = "OK", TEAL, "white"
            elif status == "WrongAnswer":
                flips = profile["routing"][track][k]["minimum_flips"]
                label, bg, fg = str(flips), "#ffdfbd", "#753d1f"
            else:
                label, bg, fg = "T" if status == "TimeoutError" else "?", "#dadee7", GREY
            ax.add_patch(Rectangle((x+.035, y+.04), .93, .92, color=bg, lw=0))
            ax.text(x+.5, y+.5, label, ha="center", va="center", color=fg, weight="bold", fontsize=10)


def plot():
    profiles = json.loads((ROOT / "results/v2_summary.json").read_text())["profiles"]
    fig, axes = plt.subplots(2, 1, figsize=(11.4, 6.6), gridspec_kw={"height_ratios": [7, 4]},
                             facecolor=PAPER)
    fig.subplots_adjust(left=.04, right=.97, top=.865, bottom=.12, hspace=.11)
    fig.text(.045, .927, "PotetoWeave   /   Routing 32 lanes through six stages",
             color=INK, fontsize=18, weight="bold")
    panel(axes[0], profiles["gpt-6.3-astra:low"], [
        ("weave_endpoint", "Endpoints only"), ("weave_partial", "Every second stage"),
        ("weave_rule", "Every second + rule"), ("weave_mask", "All stages, masks"),
        ("weave_index", "All stages, indices")], "A    Astra 6.3 low effort     /     Exploratory networks")
    panel(axes[1], profiles["gpt-6.3-astra:medium"], [
        ("weave_even", "Every second stage"), ("weave_all", "All stages")],
        "B    Astra 6.3 medium effort     /     Fresh networks, optional intermediate rows")
    fig.text(.045, .063, "Each column is one network. OK indicates an exact solution. Orange cells give the minimum switch flips",
             fontsize=10, color=GREY)
    fig.text(.045, .032, "needed to reach any program with the right final permutation. All routing attempts finished within 180 seconds.",
             fontsize=10, color=GREY)
    fig.savefig(ROOT / "figures/fig4_weave.png", dpi=150)


if __name__ == "__main__":
    plot()
