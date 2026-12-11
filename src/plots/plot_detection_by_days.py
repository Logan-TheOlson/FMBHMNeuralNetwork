"""Detection rate by days before merger, A only vs A+E, 500k-window (100-shard) models, for slides.

    python src/plots/plot_detection_by_days.py   # writes results/figures/detection_by_days_500k.png/.svg/.pdf
Reads results/detection_by_days_500k.json: % of signal windows scored above the threshold that gives
0.1% false alarms on noise windows,.
"""
import json

import matplotlib.pyplot as plt
import numpy as np

A_COL, AE_COL, INK, MUTE, GRID = "#6EA8F0", "#B9A6EA", "#1F2A37", "#6B7280", "#E5E7EB"


def panel(ax, bins, runs, key, title):
    x, w = np.arange(len(bins)), 0.36
    for off, model, col, name in ((-w / 2, "A", A_COL, "A only"), (w / 2, "A+E", AE_COL, "A + E")):
        vals = runs[model][key]
        for r, v in zip(ax.bar(x + off, vals, w, color=col, label=name, zorder=3), vals):
            ax.text(r.get_x() + r.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom",
                    fontsize=11, color=INK)
    ax.set_xticks(x, bins)
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, labelsize=11, labelcolor=MUTE)
    ax.set_ylabel("Signals detected (%)", color=MUTE, fontsize=11)
    ax.set_xlabel("Days before merger", color=MUTE, fontsize=11, labelpad=8)
    ax.set_title(title, loc="left", fontsize=14, color=INK, fontweight="bold", pad=14)


def main():
    d = json.load(open("results/detection_by_days_500k.json"))
    fig, a0 = plt.subplots(1, 1, figsize=(7.5, 5.6))
    fig.patch.set_facecolor("white")
    panel(a0, d["bins"], d["runs"], "all", "")
    a0.legend(loc="upper right", frameon=False, fontsize=12, labelcolor=INK)
    fig.tight_layout()
    stem = "results/figures/detection_by_days_500k"
    fig.savefig(stem + ".png", dpi=200, facecolor="white")
    fig.savefig(stem + ".pdf", facecolor="white")
    plt.rcParams["svg.fonttype"] = "path"
    fig.savefig(stem + ".svg", facecolor="white")
    print("wrote", stem + ".png/.svg/.pdf")


if __name__ == "__main__":
    main()
