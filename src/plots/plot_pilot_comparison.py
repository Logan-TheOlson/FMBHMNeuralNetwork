"""A-only vs A+E pilot comparison figure (12k and 60k windows, original labels) for slides.

    python src/plots/plot_pilot_comparison.py            # writes results/figures/a_vs_ae_pilot.png
Reads results/compare_results.json (12k, run 1) and results/compare_results_large.json (60k).
"""
import json

import matplotlib.pyplot as plt
import numpy as np

A_COL, AE_COL, INK, MUTE, GRID = "#6EA8F0", "#B9A6EA", "#1F2A37", "#6B7280", "#E5E7EB"
DAYS = ["0-1 d", "1-3 d", "3-7 d", "7-15 d", "15-30 d"]


def load(path):
    a, ae = json.load(open(path))
    return a, ae, lambda m: [100 * v for v in m["tpr_by_days_pre_merger"].values()]


def bars(ax, labels, a, ae, fmt, ylim, ylabel=None):
    x = np.arange(len(labels))
    w = 0.36
    for off, vals, col, name in ((-w / 2, a, A_COL, "A only"), (w / 2, ae, AE_COL, "A + E")):
        b = ax.bar(x + off, vals, w, color=col, label=name, zorder=3)
        for r, v in zip(b, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + (ylim[1] - ylim[0]) * 0.015, fmt(v),
                    ha="center", va="bottom", fontsize=11, color=INK, fontweight="medium")
    ax.set_xticks(x, labels)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, labelsize=11, labelcolor=MUTE)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTE, fontsize=11)


def main():
    a12, ae12, d12 = load("results/compare_results.json")
    a60, ae60, d60 = load("results/compare_results_large.json")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.6), gridspec_kw=dict(width_ratios=[0.8, 1.1, 1.1]))
    fig.patch.set_facecolor("white")

    ax = axes[0]
    bars(ax, ["12k\nwindows", "60k\nwindows"], [a12["auc"], a60["auc"]], [ae12["auc"], ae60["auc"]],
         lambda v: f"{v:.2f}", (0.5, 0.88), "AUC")
    ax.set_title("AUC by training size", loc="left", fontsize=14, color=INK, fontweight="bold", pad=14)
    ax.set_xlabel("Training windows", color=MUTE, fontsize=11, labelpad=8)

    panels = ((axes[1], "12k training windows", a12, ae12, d12),
              (axes[2], "60k training windows", a60, ae60, d60))
    for ax, title, a, ae, days in panels:
        bars(ax, DAYS, days(a), days(ae), lambda v: f"{v:.0f}", (0, 100))
        ax.set_title(title, loc="left", fontsize=14, color=INK, fontweight="bold", pad=14)
        ax.set_xlabel("Days before merger", color=MUTE, fontsize=11, labelpad=8)
        h, _ = ax.get_legend_handles_labels()
        ax.legend(h, ["A only", "A + E"], loc="upper right", frameon=False, fontsize=12, labelcolor=INK)
    axes[1].set_ylabel("Signals detected (%)", color=MUTE, fontsize=11)

    fig.tight_layout()
    fig.savefig("results/figures/a_vs_ae_pilot.png", dpi=200, facecolor="white")
    fig.savefig("results/figures/a_vs_ae_pilot.pdf", facecolor="white")   # vector, text embedded
    plt.rcParams["svg.fonttype"] = "path"            # outline the text so it looks identical everywhere
    fig.savefig("results/figures/a_vs_ae_pilot.svg", facecolor="white")
    print("wrote results/figures/a_vs_ae_pilot.png and .svg")


if __name__ == "__main__":
    main()
