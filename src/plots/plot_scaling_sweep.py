"""AUC by training size for A only and A+E on the Canny-labelled data (slides).

    python src/plots/plot_scaling_sweep.py    # writes results/figures/auc_by_size.png and .svg
Reads results/scaling_summary.json.
"""
import json

import matplotlib.pyplot as plt
import numpy as np

A_COL, AE_COL, INK, MUTE, GRID = "#6EA8F0", "#B9A6EA", "#1F2A37", "#6B7280", "#E5E7EB"
SIZES = ["50k", "150k", "500k", "5M"]


def panel(ax, runs, key, title, ylim):
    x, w = np.arange(len(SIZES)), 0.36
    for off, model, col in ((-w / 2, "A", A_COL), (w / 2, "A+E", AE_COL)):
        for i, size in enumerate(SIZES):
            if model not in runs[size]:
                continue
            v = runs[size][model][key]
            ax.bar(i + off, v, w, color=col, zorder=3, label=("A only" if model == "A" else "A + E") if i == 0 or (model == "A+E" and size == "50k") else None)
            ax.text(i + off, v + 0.006, f"{v:.2f}", ha="center", va="bottom", fontsize=11, color=INK)
    ax.set_xticks(x, [f"{s}\nwindows" for s in SIZES])
    ax.set_ylim(*ylim)
    ax.set_yticks(np.arange(0.5, 0.701, 0.05))
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, labelsize=11, labelcolor=MUTE)
    ax.set_ylabel("AUC", color=MUTE, fontsize=11)
    ax.set_title(title, loc="left", fontsize=14, color=INK, fontweight="bold", pad=14)
    ax.set_xlabel("Training windows", color=MUTE, fontsize=11, labelpad=8)


def main():
    runs = json.load(open("results/scaling_summary.json"))["runs"]
    fig, a0 = plt.subplots(1, 1, figsize=(7.5, 5.6))
    fig.patch.set_facecolor("white")
    panel(a0, runs, "auc_all", "", (0.5, 0.7))
    h, l = a0.get_legend_handles_labels()
    a0.legend(h, l, loc="upper left", frameon=False, fontsize=12, labelcolor=INK)
    fig.tight_layout()
    fig.savefig("results/figures/auc_by_size.png", dpi=200, facecolor="white")
    fig.savefig("results/figures/auc_by_size.pdf", facecolor="white")   # vector, text embedded
    plt.rcParams["svg.fonttype"] = "path"
    fig.savefig("results/figures/auc_by_size.svg", facecolor="white")
    print("wrote results/figures/auc_by_size.png and .svg")


if __name__ == "__main__":
    main()
