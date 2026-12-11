"""A+E runs on the Canny-labelled data (100 shards vs full 250k) for slides.

    python src/plots/plot_scaling_runs.py     # writes results/figures/ae_scaling.png and .svg
Reads results/subset100_alldist.json and results/full250k_AE.json (15-20 Gpc test set).
"""
import json

import matplotlib.pyplot as plt
import numpy as np

INK, MUTE, GRID = "#1F2A37", "#6B7280", "#E5E7EB"
C_SMALL, C_FULL = "#C9BAF0", "#7C5CD6"                 # light and deep lavender
DAYS = ["0-1 d", "1-3 d", "3-7 d", "7-15 d", "15-30 d"]


def style(ax, ylim, ylabel=None):
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, labelsize=11, labelcolor=MUTE)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTE, fontsize=11)


def label(ax, bars, vals, fmt, top):
    for r, v in zip(bars, vals):
        ax.text(r.get_x() + r.get_width() / 2, v + top * 0.015, fmt(v), ha="center", va="bottom",
                fontsize=11, color=INK)


def main():
    small = json.load(open("results/subset100_alldist.json"))["models"][0]
    full = json.load(open("results/full250k_AE.json"))["models"][0]
    names = ["500k windows\n(100 shards)", "5M windows\n(full set)"]

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw=dict(width_ratios=[0.8, 1.4]))
    fig.patch.set_facecolor("white")

    aucs = [small["auc"], full["auc"]]
    b = a0.bar(np.arange(2), aucs, 0.55, color=[C_SMALL, C_FULL], zorder=3)
    label(a0, b, aucs, lambda v: f"{v:.3f}", 0.38)
    a0.set_xticks(np.arange(2), names)
    style(a0, (0.5, 0.88), "AUC")
    a0.set_title("AUC by training size", loc="left", fontsize=14, color=INK, fontweight="bold", pad=14)

    x, w = np.arange(len(DAYS)), 0.36
    for off, m, col, name in ((-w / 2, small, C_SMALL, "500k windows"), (w / 2, full, C_FULL, "5M windows")):
        vals = [100 * v for v in m["tpr_by_days_pre_merger"].values()]
        label(a1, a1.bar(x + off, vals, w, color=col, label=name, zorder=3), vals, lambda v: f"{v:.0f}", 100)
    a1.set_xticks(x, DAYS)
    a1.set_xlabel("Days before merger", color=MUTE, fontsize=11, labelpad=8)
    style(a1, (0, 100), "Signals detected (%)")
    a1.legend(loc="upper right", frameon=False, fontsize=12, labelcolor=INK)
    a1.set_title("Detection by days before merger", loc="left", fontsize=14, color=INK,
                 fontweight="bold", pad=14)

    fig.tight_layout()
    fig.savefig("results/figures/ae_scaling.png", dpi=200, facecolor="white")
    fig.savefig("results/figures/ae_scaling.pdf", facecolor="white")   # vector, text embedded
    plt.rcParams["svg.fonttype"] = "path"
    fig.savefig("results/figures/ae_scaling.svg", facecolor="white")
    print("wrote results/figures/ae_scaling.png and .svg")


if __name__ == "__main__":
    main()
