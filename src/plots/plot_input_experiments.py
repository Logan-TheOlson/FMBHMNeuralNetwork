"""Presentation figures for the input-channel experiments and the other attempted improvements.

    python src/plots/plot_input_experiments.py
writes results/figures/{inputs_auc,inputs_by_days,not_helped,what_moves_auc}.{png,pdf,svg}
Reads results/input_*.json, width_*.json, subset100_*.json, epochs16_100shards.json, scaling_summary.json.
Every number is a single run (100 shards, 4 epochs unless stated); run-to-run noise is about +-0.003 AUC.
"""
import json

import matplotlib.pyplot as plt
import numpy as np

INK, MUTE, GRID = "#1F2A37", "#6B7280", "#E5E7EB"
NOISE = 0.003
OUT = "results/figures"

# key, label, colour (Okabe-Ito based)
INPUTS = [("AE", "A + E (baseline)", "#6B7280"), ("AES", "+ short FFT", "#009E73"),
          ("AEL", "+ long FFT", "#0072B2"), ("AELS", "+ long + short", "#56B4E9"),
          ("AEX", "+ cross-spectrum", "#D55E00"), ("AEXS", "+ cross + short", "#E69F00"),
          ("AELX", "+ long + cross", "#CC79A7"), ("AELXS", "+ long + cross + short", "#7B5EA7")]


def load(name):
    m = json.load(open(f"results/{name}.json"))["models"]
    return list(m.values())[0] if isinstance(m, dict) else m[0]


def style(ax, grid="y"):
    ax.grid(axis=grid, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left" if grid == "y" else "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom" if grid == "y" else "left"].set_color(GRID)
    ax.tick_params(axis="both", length=0, labelsize=12, labelcolor=MUTE)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png", dpi=200, facecolor="white")
    fig.savefig(f"{OUT}/{name}.pdf", facecolor="white")
    plt.rcParams["svg.fonttype"] = "path"
    fig.savefig(f"{OUT}/{name}.svg", facecolor="white")
    plt.close(fig)
    print("wrote", f"{OUT}/{name}.png")


def dot_rows(ax, rows, base, xlim, xlabel, ticks):
    """rows: (label, auc, colour); horizontal dot plot with the baseline and its noise band."""
    y = np.arange(len(rows))[::-1]
    ax.axvspan(base - NOISE, base + NOISE, color=GRID, zorder=1, label=f"baseline $\\pm${NOISE} (run-to-run noise)")
    ax.axvline(base, color=MUTE, lw=1.5, ls="--", zorder=2)
    for yi, (lab, v, col) in zip(y, rows):
        ax.scatter(v, yi, s=170, color=col, zorder=3)
        left = v <= base + 1e-9          # keep labels off the dashed baseline
        ax.text(v - 0.0015 if left else v + 0.0015, yi, f"{v:.3f}", va="center",
                ha="right" if left else "left", fontsize=12, color=INK, zorder=5)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks)
    ax.set_xlabel(xlabel, color=MUTE, fontsize=12, labelpad=8)
    ax.tick_params(axis="y", labelsize=13, labelcolor=INK)
    style(ax, "x")
    ax.grid(axis="x", color=GRID, zorder=0)
    ax.grid(axis="y", visible=False)


def fig_inputs_auc():
    rows = [(lab, load(f"input_{k}")["auc"], col) for k, lab, col in INPUTS]
    fig, ax = plt.subplots(figsize=(9, 5.6))
    dot_rows(ax, rows, rows[0][1], (0.615, 0.65), "AUC (500k training windows, 4 epochs)", np.arange(0.62, 0.651, 0.01))
    ax.legend(loc="upper right", frameon=False, fontsize=11, labelcolor=INK)
    save(fig, "inputs_auc")


def fig_inputs_by_days():
    keys = ["AE", "AEL", "AEX", "AELXS"]
    names = {k: l for k, l, _ in INPUTS}
    cols = {k: c for k, _, c in INPUTS}
    r = {k: load(f"input_{k}")["tpr_by_days_pre_merger"] for k in keys}
    bins = list(r["AE"].keys())
    labels = ["0–1", "1–3", "3–7", "7–15", "15–30"]
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    x, w = np.arange(len(bins)), 0.2
    for i, k in enumerate(keys):
        v = np.array([r[k][b] for b in bins]) * 100
        ax.bar(x + (i - 1.5) * w, v, w, color=cols[k], zorder=3, label=names[k])
        for xi, vi in zip(x + (i - 1.5) * w, v):
            ax.text(xi, vi + 1.2, f"{vi:.0f}", ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xticks(x, labels)
    ax.set_xlabel("Days before merger", color=MUTE, fontsize=12, labelpad=8)
    ax.set_ylabel("Signals detected at 0.1% false alarms (%)", color=MUTE, fontsize=12)
    ax.set_ylim(0, 100)
    style(ax)
    ax.legend(loc="upper right", frameon=False, fontsize=12, labelcolor=INK)
    save(fig, "inputs_by_days")


def fig_not_helped():
    base = load("subset100_alldist")["auc"]
    widths = [("32/32/16", "width_32_32_16"), ("64/64/32 (baseline)", None), ("128/128/64", "width_128_128_64"),
              ("256/256/128", "width_256_256_128"), ("512/512/256", "width_512_512_256")]
    rows = []
    for lab, n in widths:
        r = load(n) if n else load("subset100_alldist")
        rows.append((f"Dense {lab}: {r['n_params'] / 1e6:.1f}M params", r["auc"], "#6B7280" if n is None else "#4C86E0"))
    rows.append(("16 epochs instead of 4", load("epochs16_100shards")["auc"], "#009E73"))
    rows.append(("Train on closer mergers (≤10 days)", load("subset100_days10")["auc"], "#D55E00"))
    rows.append(("Cross-entropy loss, visible signals", load("subset100_bce_snr8")["auc"], "#CC79A7"))
    fig, ax = plt.subplots(figsize=(10, 5.8))
    dot_rows(ax, rows, base, (0.615, 0.65), "AUC (500k training windows, A + E)", np.arange(0.62, 0.651, 0.01))
    ax.legend(loc="upper right", frameon=False, fontsize=11, labelcolor=INK)
    save(fig, "not_helped")


def fig_architecture():
    """AUC against network size for the dense-layer width sweep (A + E, 100 shards, 4 epochs)."""
    runs = [("32/32/16", "width_32_32_16"), ("64/64/32", "subset100_alldist"), ("128/128/64", "width_128_128_64"),
            ("256/256/128", "width_256_256_128"), ("512/512/256", "width_512_512_256")]
    pts = [(lab, load(n)["n_params"] / 1e6, load(n)["auc"]) for lab, n in runs]
    base = pts[1][2]
    fig, ax = plt.subplots(figsize=(9, 5.6))
    ax.axhspan(base - NOISE, base + NOISE, color=GRID, zorder=1, label=f"baseline $\\pm${NOISE} (run-to-run noise)")
    ax.axhline(base, color=MUTE, lw=1.5, ls="--", zorder=2)
    ax.plot([p[1] for p in pts], [p[2] for p in pts], color="#4C86E0", lw=2, zorder=3)
    for lab, n, a in pts:
        ax.scatter(n, a, s=170, color="#6B7280" if a == base else "#4C86E0", zorder=4)
        ax.annotate(f"{a:.3f}", (n, a), textcoords="offset points", xytext=(0, 16), ha="center",
                    fontsize=12, color=INK)
    ax.set_xscale("log")
    ax.set_xticks([0.7, 1.2, 2.3, 4.4, 8.9], ["0.7M", "1.2M", "2.3M", "4.4M", "8.9M"])
    ax.minorticks_off()
    ax.set_xlim(0.5, 13)
    ax.set_ylim(0.612, 0.64)
    ax.set_xlabel("Network parameters", color=MUTE, fontsize=12, labelpad=8)
    ax.set_ylabel("AUC (A + E, 500k training windows)", color=MUTE, fontsize=12)
    style(ax)
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.legend(loc="lower right", frameon=False, fontsize=11, labelcolor=INK)
    save(fig, "auc_vs_architecture")


def fig_what_moves():
    sc = json.load(open("results/scaling_summary.json"))["runs"]
    base = load("input_AE")["auc"]
    items = [("10× more data (500k → 5M)", sc["5M"]["A+E"]["auc_all"] - sc["500k"]["A+E"]["auc_all"], "#0072B2"),
             ("Adding the E channel (500k)", sc["500k"]["A+E"]["auc_all"] - sc["500k"]["A"]["auc_all"], "#0072B2"),
             ("Long-FFT channels", load("input_AEL")["auc"] - base, "#009E73"),
             ("Long + cross + short", load("input_AELXS")["auc"] - base, "#009E73"),
             ("Cross-spectrum channels", load("input_AEX")["auc"] - base, "#009E73"),
             ("Wider dense layers (best)", max(load(f"width_{w}")["auc"] for w in ("32_32_16", "128_128_64", "256_256_128", "512_512_256")) - base, "#9CA3AF"),
             ("16 epochs instead of 4", load("epochs16_100shards")["auc"] - base, "#9CA3AF")]
    items.sort(key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(10, 5.6))
    y = np.arange(len(items))
    ax.barh(y, [t[1] for t in items], color=[t[2] for t in items], zorder=3, height=0.62)
    for yi, (_, v, _) in zip(y, items):
        ax.text(v + 0.0008, yi, f"{v:+.3f}", va="center", ha="left", fontsize=12, color=INK)
    ax.axvspan(-NOISE, NOISE, color=GRID, zorder=1)
    ax.set_yticks(y, [t[0] for t in items])
    ax.tick_params(axis="y", labelsize=13, labelcolor=INK)
    ax.set_xlim(-0.006, 0.037)
    ax.set_xlabel("Change in AUC (grey band: run-to-run noise)", color=MUTE, fontsize=12, labelpad=8)
    style(ax, "x")
    ax.grid(axis="x", color=GRID, zorder=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=h, label=l) for h, l in (("#0072B2", "Data and detector channels"), ("#009E73", "Input images"),
                                                            ("#9CA3AF", "Network and training"))],
              loc="lower right", frameon=False, fontsize=11, labelcolor=INK)
    save(fig, "what_moves_auc")


if __name__ == "__main__":
    fig_inputs_auc()
    fig_inputs_by_days()
    fig_not_helped()
    fig_what_moves()
    fig_architecture()
